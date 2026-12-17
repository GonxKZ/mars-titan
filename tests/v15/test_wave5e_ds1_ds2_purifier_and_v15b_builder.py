#!/usr/bin/env python3
"""First-Principles Test Suite for Wave 5E DS1+DS2 Surgical Purifier & `.v15b` Builder.

Tests all 5 pillars + Priority-Zero seals + ambient `autocast(bfloat16)` + `6/6` non-vacuous Z3
proofs + deterministic Hypothesis property tests + LIVE `/tmp` end-to-end Mode-A `.v15b` Active-CSR
build & `0-ULP` roundtrip across real `US` (`15,300` cap), `CN` (`5,318` cap, PIT CNY->USD FX!),
and `CRYPTO` (`431` cap, `min_assets=2` + bitpack mask!), cleaning `/tmp` cleanly on exit!
"""

from __future__ import annotations

import ast
import importlib
import math
import pathlib
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

_TORCH_PRELOADED: bool = "torch" in sys.modules
w5e: Any = importlib.import_module(
    "mars_titan.v15.data_pipeline.wave5e_ds1_ds2_purifier_and_v15b_builder"
)
_MOD_IMPORTED_TORCH: bool = (not _TORCH_PRELOADED) and ("torch" in sys.modules)
_MOD_PATH = pathlib.Path(w5e.__file__).resolve()
_SEALED_ROOT = pathlib.Path(
    "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed",
)


def _make_panel(
    n_t: int,
    n_a: int,
    *,
    start_day: int = 16000,
    seed: int = 505,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ep = np.arange(start_day, start_day + n_t, dtype=np.int64)
    r = rng.normal(0.0, 0.015, size=(n_t, n_a))
    cl = np.empty((n_t, n_a), dtype=np.float64)
    op = np.empty((n_t, n_a), dtype=np.float64)
    cl[0] = rng.uniform(15.0, 80.0, size=n_a)
    op[0] = cl[0] * np.exp(rng.normal(0.0, 0.002, size=n_a))
    for t in range(1, n_t):
        cl[t] = cl[t - 1] * np.exp(r[t])
        op[t] = cl[t - 1] * np.exp(rng.normal(0.0, 0.003, size=n_a))
    hi = np.maximum(op, cl) * 1.01
    lo = np.minimum(op, cl) * 0.99
    vol = rng.uniform(1e4, 5e5, size=(n_t, n_a))
    dv = vol * cl
    adv = dv.copy()
    act = np.ones((n_t, n_a), dtype=np.bool_)
    tv = np.ones((n_t, n_a), dtype=np.bool_)
    ty = rng.normal(0.0, 0.01, size=(n_t, n_a))
    qf = np.zeros((n_t, n_a), dtype=np.uint16)
    return {
        "ep": ep,
        "op": op,
        "hi": hi,
        "lo": lo,
        "cl": cl,
        "vr": vol,
        "va": vol.copy(),
        "dv": dv,
        "adv": adv,
        "act": act,
        "tv": tv,
        "ty": ty,
        "qf": qf,
    }


# ---------------------------------------------------------------------------
# T01: Zero Top-Level Torch, AST Purity, 36+ Source Firewall, & Mode-A Seals
# ---------------------------------------------------------------------------


def test_01_ast_purity_zero_torch_36plus_firewall_and_mode_a_seals() -> None:
    assert not _MOD_IMPORTED_TORCH, "Importing wave5e must NEVER load torch"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-W",
            "error",
            "-c",
            (
                "import sys; "
                "from mars_titan.v15.data_pipeline import "
                "wave5e_ds1_ds2_purifier_and_v15b_builder as m; "
                "assert 'torch' not in sys.modules; print('PURE_NUMPY_OK=1')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "PURE_NUMPY_OK=1" in proc.stdout

    tree = ast.parse(_MOD_PATH.read_text(encoding="utf-8"), filename=str(_MOD_PATH))
    assert [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    top_torch: list[int] = []
    for n in tree.body:
        names = [a.name for a in n.names] if isinstance(n, ast.Import) else []
        hit_imp = any(nm.startswith("torch") for nm in names)
        hit_frm = isinstance(n, ast.ImportFrom) and (n.module or "").startswith("torch")
        if hit_imp or hit_frm:
            top_torch.append(n.lineno)
    assert top_torch == []

    # Clean canonical Mode-A sources pass (including Tier-A blocks/CRYPTO/intraday_10tf_v2!)
    ok_srcs = w5e.validate_wave5e_source_names(
        (
            "dataset_v14_complete/panels/US",
            "dataset_v14_complete/panels/CN",
            "dataset_v14_complete/store/CRYPTO/modern",
            "blocks/CRYPTO/intraday_10tf_v2",
            "century_purified/US",
            "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet",
        )
    )
    assert len(ok_srcs) == 6

    # 38 hostile source names ALL blocked fail-closed!
    hostile_sources = [
        "../secret",
        "%2e%2e/secret",
        "%25" * 18 + "6dode_b.parquet",
        "\uff052e\uff052e/x",
        "\uff4d\uff4f\uff44\uff45\uff3f\uff42.parquet",
        "bad\x00file",
        "bad%00file",
        "mode_b_2024.parquet",
        "mode-b.parquet",
        "modeb2024.parquet",
        "holdout_2024_purified.parquet",
        "holdout2021.parquet",
        "lake_2024_us.parquet",
        "lake-2024.parquet",
        "reserve_2006_2009.parquet",
        "reserve2007.parquet",
        "2007reserve.parquet",
        "data/reserve/us.parquet",
        "preds_eval_2021.parquet",
        "eval2021.parquet",
        "2021eval.parquet",
        "us_eval.parquet",
        "eval_holdout.parquet",
        "post_2020_returns.parquet",
        "post-2023.parquet",
        "post_2024.parquet",
        "scaler_train.json",
        "scaler-train.json",
        "omni_5fam_blend.parquet",
        "finra_cnms_short.parquet",
        "finra_shortflow.parquet",
        "quantmind_v15_dual_mask_csr_US.parquet",
        "blocks/US/intraday_10tf_v2",
        "blocks/CN/intraday_10tf_v2",
        "data/intraday_10tf.parquet",
        "crypto_1m_causal_prefix_fp64.parquet",
        "binance_um_funding_per_symbol.parquet",
        "price_raw.npy",
        "price-raw.npy",
        "fred_ANFCI.parquet",
        "fred_NFCI.parquet",
        "static_gics.parquet",
        "static_sic.parquet",
        "amex_panel.parquet",
        "finrpt_cn.parquet",
        "em_cn_buybacks_outcome.parquet",
    ]
    assert len(hostile_sources) >= 36
    for bad in hostile_sources:
        with pytest.raises((w5e.Wave5ESealError, w5e.Wave5EContractError)):
            w5e.validate_wave5e_source_names((bad,))

    # Mode-A epoch seals + full-sequence Reserve-bridging rejection + Config.__post_init__
    with pytest.raises(w5e.Wave5ESealError):
        w5e.validate_mode_a_epochs_5e(
            np.array([16000, 16001], dtype=np.int64), forbid_reserve=False
        )
    for bad_ep in (
        np.array([-16072, 16000], dtype=np.int64),
        np.array([13148, 13149], dtype=np.int64),
        np.array([14609, 14610], dtype=np.int64),
        np.array([18627, 18628], dtype=np.int64),
        np.array([18000, 19723], dtype=np.int64),
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_mode_a_epochs_5e(bad_ep)
    # Full-sequence Reserve-bridging rejection
    with pytest.raises(w5e.Wave5ESealError):
        w5e.validate_mode_a_epochs_5e(
            np.array([13140, 13148, 14610, 14615], dtype=np.int64),
            forbid_reserve_bridging=True,
        )
    # Config.__post_init__ fails closed immediately on invalid market / reserve day / banned source
    with pytest.raises(w5e.Wave5EContractError):
        w5e.Wave5EPurifierConfig(market="EU")
    with pytest.raises(w5e.Wave5ESealError):
        w5e.Wave5EPurifierConfig(max_allowed_day=18628)
    with pytest.raises(w5e.Wave5ESealError):
        w5e.Wave5EPurifierConfig(source_names=("scaler_train.json",))

    # Strict #1934 + ambient autocast(bfloat16) torch guard
    torch = pytest.importorskip("torch")
    x32 = torch.tensor([-0.0, 1.5, -2.25], dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
        y32 = w5e.enforce_fp32_fp64_autocast_off_torch(x32, enabled=True)
        y_off = w5e.enforce_fp32_fp64_autocast_off_torch(x32, enabled=False)
    assert y32.dtype == torch.float32 and y_off.dtype == torch.float32
    assert torch.equal(y_off.view(torch.int32), x32.view(torch.int32))
    with pytest.raises(w5e.Wave5EPrecisionError):
        w5e.enforce_fp32_fp64_autocast_off_torch(x32.to(torch.float16), enabled=False)
    with pytest.raises(w5e.Wave5EPrecisionError):
        w5e.enforce_fp32_fp64_autocast_off_torch(x32.to(torch.bfloat16), enabled=True)


# ---------------------------------------------------------------------------
# T02: US DS2 Surgical Purification (3 Repairs, 0x8610 Scrub, Bit11/12 Keep, Vasicek, 0-ULP OFF)
# ---------------------------------------------------------------------------


def test_02_us_ds2_surgical_repairs_0x8610_vasicek_and_zero_ulp_off() -> None:
    p = _make_panel(25, 6, start_day=16000, seed=101)
    # Set bit 4 (0x0010 glitch), bit 11 (0x0800 shock), bit 12 (0x1000 delist), bit 0 (0x0001)
    p["qf"][5, 0] = np.uint16(1 << 4)  # glitch -> MUST scrub!
    p["qf"][5, 1] = np.uint16(1 << 9)  # glitch -> MUST scrub!
    p["qf"][5, 2] = np.uint16(1 << 10)  # glitch -> MUST scrub!
    p["qf"][5, 3] = np.uint16(1 << 15)  # glitch -> MUST scrub!
    p["qf"][6, 0] = np.uint16(1 << 11)  # genuine shock -> MUST PRESERVE!
    p["qf"][6, 1] = np.uint16(1 << 12)  # bankruptcy/delisting -> MUST PRESERVE!
    p["qf"][6, 2] = np.uint16((1 << 11) | (1 << 12))  # both -> MUST PRESERVE!
    p["qf"][6, 3] = np.uint16(
        w5e.US_BANNED_PROVENANCE_FEATURE_MASK & (~(1 << 15)),
    )  # 0x41A1
    # Simulate IPO asset col 4 missing target_valid_mask on days 8..15 -> Vasicek MUST rescue!
    p["tv"][8:16, 4] = False
    p["ty"][8:16, 4] = 0.0
    # Simulate BRK-A col 5 inactive on day 12 -> backfill restores it!
    p["act"][12, 5] = False
    p["cl"][12, 5] = np.nan

    res = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        fep_brka_repairs=[
            {
                "day_int": int(p["ep"][3]),
                "col_idx": 0,
                "vol_raw_after": 933.0,
                "vol_adj_after": 933.0,
                "dollar_vol_raw_after": 29557.5,
                "adv_usd_after": 29557.5,
            }
        ],
        brk_post2018_backfill=[
            {
                "day_int": int(p["ep"][12]),
                "col_idx": 5,
                "open_adj": 296400.0,
                "high_adj": 298145.0,
                "low_adj": 291640.0,
                "close_adj": 295041.0,
                "vol_raw": 281.0,
                "vol_adj": 281.0,
                "dollar_vol_raw": 82906521.0,
                "adv_usd_causal_20d": 86332224.0,
            }
        ],
        untraded_vol_repairs=[
            {"day_int": int(p["ep"][4]), "col_idx": 1, "vol_adj_after": 0.0},
        ],
        stale_close_pairs=[(int(p["ep"][10]), 2)],
    )
    assert res.enabled
    # All 3 repairs applied
    assert res.vol_raw[3, 0] == 933.0 and res.adv_usd[3, 0] == 29557.5
    assert bool(res.active_mask[12, 5]) and res.close_adj[12, 5] == 295041.0
    assert res.vol_adj[4, 1] == 0.0
    # 0x8610 scrubbed across ALL 3 bars (t-2, t-1, t = 3..5), bit 11/12 kept,
    # forward-halt stale_close at t_s=10 preserves clean t_s-2=8 and masks (t_s-1, t_s)=(9, 10)!
    assert np.all(~res.target_valid_mask[3:6, :4])
    assert np.all(res.target_valid_mask[6, :3])
    assert bool(res.target_valid_mask[8, 2])
    assert np.all(~res.target_valid_mask[9:11, 2])
    # Causal Vasicek rescued clean IPO cells on col 4 (days 8..15)!
    assert int(np.sum(res.target_valid_mask[8:16, 4])) >= 6
    assert res.receipt["vasicek_rescued_net"] >= 6
    assert np.all(res.fm8_partition_ids == 17)

    # Strict prefix causality of Vasicek rescue: mutating t >= 15 leaves t < 13 0-ULP identical!
    op_fut = p["op"].copy()
    cl_fut = p["cl"].copy()
    op_fut[15:] *= 2.5
    cl_fut[15:] *= 2.5
    tv_v1, ty_v1, b_v1, _ = w5e.causal_vasicek_ipo_label_rescue_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        close_adj=p["cl"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
    )
    tv_v2, ty_v2, b_v2, _ = w5e.causal_vasicek_ipo_label_rescue_fp64(
        session_epochs=p["ep"],
        open_adj=op_fut,
        close_adj=cl_fut,
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
    )
    assert np.array_equal(b_v1[:15].view(np.uint64), b_v2[:15].view(np.uint64))
    assert np.array_equal(tv_v1[:13], tv_v2[:13])
    assert np.array_equal(ty_v1[:13].view(np.uint64), ty_v2[:13].view(np.uint64))

    # Also verify Wave 5B/5C/5D auditor hostile firewall vectors + 0 clean Mode-A FPs!
    for extra_bad in (
        "~/secret/train.parquet",
        "~root/secret/train.parquet",
        "data/test_2024.parquet",
        "data/test-2021.parquet",
        "data/mode2024b.parquet",
        "data/mode2019b.parquet",
        "data/optionmetrics_us.parquet",
        "data/polygon_quotes.parquet",
        "data/taq_trades.parquet",
        "data/bloomberg_bars.parquet",
        "data/refinitiv_feed.parquet",
        "data/tier_b_panel.parquet",
        "data/tierc_panel.parquet",
        "data/scaler_v15_train.json",
        "data/2006/train.parquet",
        "data/oos_data.parquet",
        "data/val_2022.parquet",
        "data/2023_split.parquet",
        "data/" + "%25" * 20 + "6d6f64655f62.parquet",
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_wave5e_source_names((extra_bad,))
    assert w5e.validate_wave5e_source_names(("data/test_2017_cal.parquet",)) == (
        "data/test_2017_cal.parquet",
    )

    # 3. enabled=False preserves literal -0.0 0-ULP bits AND still validates #1934 FP16!
    op_neg0 = p["op"].astype(np.float32)
    op_neg0[0, 0] = np.float32(-0.0)
    ty_neg0 = p["ty"].copy()
    ty_neg0[0, 0] = np.float64(-0.0)
    res_off = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=op_neg0,
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=ty_neg0,
        quality_flags_u16=p["qf"],
        config=w5e.Wave5EPurifierConfig(enabled=False, market="US"),
    )
    assert not res_off.enabled
    assert np.array_equal(res_off.open_adj.view(np.uint32), op_neg0.view(np.uint32))
    assert np.array_equal(res_off.target_y.view(np.uint64), ty_neg0.view(np.uint64))
    with pytest.raises(w5e.Wave5EPrecisionError):
        w5e.apply_us_ds2_surgical_purification_fp64(
            session_epochs=p["ep"],
            open_adj=p["op"].astype(np.float16),
            high_adj=p["hi"],
            low_adj=p["lo"],
            close_adj=p["cl"],
            vol_raw=p["vr"],
            vol_adj=p["va"],
            dollar_vol_raw=p["dv"],
            adv_usd=p["adv"],
            active_mask=p["act"],
            target_valid_mask=p["tv"],
            target_y=p["ty"],
            quality_flags_u16=p["qf"],
            config=w5e.Wave5EPurifierConfig(enabled=False, market="US"),
        )


# ---------------------------------------------------------------------------
# T03: CN DS2 Surgical Purification (PIT CNY->USD FX, ±10%/±20% Limits, 5 PIT Funds)
# ---------------------------------------------------------------------------


def test_03_cn_ds2_pit_fx_limits_t1_open_lock_and_5_pit_fundamentals() -> None:
    # Span ChiNext 18498 reform!
    ep = np.array([18495, 18496, 18497, 18498, 18499, 18500], dtype=np.int64)
    tickers = ["000001.SZ", "300001.SZ", "688001.SH"]  # Main(35), ChiNext(38), STAR(39)
    n_t, n_a = ep.size, len(tickers)
    op = np.full((n_t, n_a), 100.0, dtype=np.float64)
    hi = np.full((n_t, n_a), 101.0, dtype=np.float64)
    lo = np.full((n_t, n_a), 99.0, dtype=np.float64)
    cl = np.full((n_t, n_a), 100.0, dtype=np.float64)
    # t=1 (18496, pre-reform): flat +10% lock on all 3 -> hits 35 & 38, NOT 39 (20%)!
    op[1] = hi[1] = lo[1] = cl[1] = 110.0
    # t=2 (18497): normal
    op[2] = hi[2] = lo[2] = cl[2] = 110.0
    # t=3 (18498, ChiNext 20% reform day): +10% flat hits ONLY Main(35), not ChiNext/STAR!
    op[3] = hi[3] = lo[3] = cl[3] = 121.0
    # t=4 (18499): +20% open then afternoon zhaban (L=C=130) -> 09:30 open-lock stays True!
    op[4] = hi[4] = 121.0 * 1.20
    lo[4] = cl[4] = 130.0
    adv_cny = np.full(
        (n_t, n_a),
        70_000_000.0,
        dtype=np.float64,
    )  # 70M CNY -> ~10M USD!
    act = np.ones((n_t, n_a), dtype=np.bool_)
    tv = np.ones((n_t, n_a), dtype=np.bool_)
    ty = np.zeros((n_t, n_a), dtype=np.float64)
    # Strictly PIT FX: 7.0 on 18494, 6.8 on 18498 (future 18505=10.0 must have 0 effect!)
    fx_d = np.array([18494, 18498, 18505], dtype=np.int64)
    fx_v = np.array([7.0, 6.8, 10.0], dtype=np.float64)
    pit_f = {
        fn: np.full((n_t, n_a), 0.05 * (i + 1), dtype=np.float64)
        for i, fn in enumerate(w5e.CN_PIT_FUNDAMENTAL_NAMES)
    }

    res = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        adv_cny=adv_cny,
        active_mask=act,
        target_valid_mask=tv,
        target_y=ty,
        fx_avail_days=fx_d,
        fx_cny_per_usd=fx_v,
        pit_fundamentals=pit_f,
        tickers=tickers,
        stale_close_pairs=[(18497, 0)],
    )
    assert list(res.fm8_partition_ids.tolist()) == [35, 35, 35]
    # Verify BSE 30% board limit & ChiNext 302* still emit canonical FM-8 = 35!
    lim_bse, fm8_bse = w5e.infer_cn_board_limit_pct_fp64(
        session_epochs=ep,
        tickers=["000001.SZ", "302001.SZ", "688001.SH", "430047.BJ"],
        n_assets=4,
    )
    assert list(fm8_bse.tolist()) == [35, 35, 35, 35]
    assert math.isclose(float(lim_bse[0, 1]), 0.10) and math.isclose(
        float(lim_bse[3, 1]),
        0.20,
    )
    assert math.isclose(float(lim_bse[0, 3]), 0.30)
    # 09:30 CST open-lock MUST be independent of same-day 15:00 CST hi/lo/cl (0 lookahead!)
    hi_nan, lo_nan, cl_nan = hi.copy(), lo.copy(), cl.copy()
    hi_nan[4] = np.nan
    lo_nan[4] = np.nan
    cl_nan[4] = np.nan
    lim_3, _ = w5e.infer_cn_board_limit_pct_fp64(session_epochs=ep, tickers=tickers)
    phys_0930 = w5e.compute_cn_limit_physics_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi_nan,
        low_adj=lo_nan,
        close_adj=cl_nan,
        active_mask=act,
        board_limit_pct=lim_3,
    )
    assert list(phys_0930["cn_open_locked_0930"][4].tolist()) == [True, True, True]
    # Strictly UTC-causal PIT FX (`[W2-P0-03]`): CN closes at 07:00 UTC while FRED publishes at
    # 13:30-15:00 UTC => strict `fx_avail_day < ep[t]`! Thus `18498` (6.8) is NOT yet available
    # on t=3 (`ep=18498`, stays 7.0), takes effect on t=4 (`ep=18499`), and `18505` (10.0) has 0!
    assert math.isclose(float(res.adv_usd_true[0, 0]), 10_000_000.0, rel_tol=1e-12)
    assert math.isclose(float(res.adv_usd_true[3, 0]), 10_000_000.0, rel_tol=1e-12)
    assert math.isclose(
        float(res.adv_usd_true[4, 0]),
        70_000_000.0 / 6.8,
        rel_tol=1e-12,
    )
    assert res.receipt["fx_receipt"]["utc_strict_causality"] is True
    # Limit-hit & ChiNext 18498 reform exactness
    assert list(res.cn_limit_hit[1].tolist()) == [True, True, False]
    assert list(res.cn_limit_locked_flat[1].tolist()) == [True, True, False]
    assert list(res.cn_limit_hit[3].tolist()) == [True, False, False]
    # 09:30 CST open-lock on zhaban day t=4 (all 3 opened +20% >= 0.95*lim, zero lookahead!)
    assert list(res.cn_open_locked_0930[4].tolist()) == [True, True, True]
    assert list(res.cn_t1_open_locked_eval[3].tolist()) == [True, True, True]
    # Stale-close masked & all 5 CN PIT fundamentals populated!
    assert not bool(res.target_valid_mask[2, 0])
    assert res.pit_fundamentals_5.shape == (n_t, n_a, 5)
    assert math.isclose(float(res.pit_fundamentals_5[0, 0, 4]), 0.25, abs_tol=1e-6)

    # Missing PIT FX strictly BEFORE earliest session fails closed (including same-day 18495!)
    for bad_fx_days in (
        np.array([18495, 18498], dtype=np.int64),
        np.array([18496, 18498], dtype=np.int64),
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.convert_cn_adv_cny_to_usd_pit_fp64(
                session_epochs=ep,
                adv_cny=adv_cny,
                fx_avail_days=bad_fx_days,
                fx_cny_per_usd=np.array([7.0, 6.8], dtype=np.float64),
            )
    # Mode-B FX fails closed even when enabled=False!
    with pytest.raises(w5e.Wave5ESealError):
        w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=ep,
            adv_cny=adv_cny,
            fx_avail_days=np.array([18494, 19723], dtype=np.int64),
            fx_cny_per_usd=np.array([7.0, 7.1], dtype=np.float64),
            enabled=False,
        )


# ---------------------------------------------------------------------------
# T04: CRYPTO DS2 Surgical Purification (25-Col Repair, 14-Col Prune, Bitpack, min=2)
# ---------------------------------------------------------------------------


def test_04_crypto_ds2_25col_repair_14col_prune_bitpack_and_min2() -> None:
    ep = np.array([16330, 16331, 16332, 16333, 17600, 17601], dtype=np.int64)
    # Early 2014 BTC/ETH have only 2 assets -> min_assets_req=2 MUST keep them (drops 1-asset row)!
    cnts = np.array([1, 2, 2, 3, 45, 50], dtype=np.int64)
    breadth_dead: dict[str, np.ndarray] = {}
    repaired_25: dict[str, np.ndarray] = {}
    for c in w5e.CRYPTO_REPAIRED_25_COLS:
        breadth_dead[c] = np.full(ep.size, np.nan, dtype=np.float64)
        repaired_25[c] = np.linspace(0.1, 0.6, ep.size, dtype=np.float64)
    derivs: dict[str, np.ndarray] = {}
    for c in w5e.CRYPTO_DEAD_DISCOVERY_COLS_14:
        derivs[c] = np.full(ep.size, np.nan, dtype=np.float64)
    # Even if a dead col has finite TRAIN+DEV values, explicit 14-col prune kills it!
    derivs["w2_cry_1m_vwap_close_sp"][1] = 0.05
    derivs["w2_cry_1m_vwap_close_sp"][-2:] = 0.05
    derivs["w2_cry_1m_rough_h"][1] = 0.42
    derivs["w2_cry_1m_rough_h"][-2:] = 0.42
    derivs["w2_cry_core20_hhi"] = np.linspace(0.2, 0.5, ep.size, dtype=np.float64)
    # Bitpacked mask: 6 bits packed in uint8 little-endian: 0b00101011 = 43 -> [T, T, F, T, F, T]
    packed = np.array([[43], [0], [63]], dtype=np.uint8)

    res = w5e.apply_crypto_ds2_surgical_purification_fp64(
        session_epochs=ep,
        session_asset_counts=cnts,
        breadth_cols_map=breadth_dead,
        repaired_25_map=repaired_25,
        derivs_overlay_map=derivs,
        packed_block_masks={"intraday_10tf_v2": (packed, 6)},
    )
    assert res.enabled
    assert res.session_epochs.size == 5  # Dropped 1-asset row, kept all 2..50!
    assert res.receipt["sessions_early_2_to_3_rescued"] == 3
    assert res.receipt["repaired_25_applied"] == 25
    for c in w5e.CRYPTO_REPAIRED_25_COLS:
        assert np.all(np.isfinite(res.repaired_ohlcv_25[c]))
    # ALL 14 dead cols (incl. w2_cry_1m_vwap_close_sp & w2_cry_1m_rough_h) pruned!
    assert set(w5e.CRYPTO_DEAD_DISCOVERY_COLS_14).issubset(
        set(res.receipt["dead_cols_pruned"]),
    )
    assert list(res.pruned_overlay_cols.keys()) == ["w2_cry_core20_hhi"]
    # Exact bitpack unpack verification
    u_mask = res.unpacked_block_masks["intraday_10tf_v2"]
    assert u_mask.shape == (3, 6) and u_mask.dtype == np.bool_
    assert list(u_mask[0].tolist()) == [True, True, False, True, False, True]
    assert list(u_mask[1].tolist()) == [False] * 6
    assert list(u_mask[2].tolist()) == [True] * 6


# ---------------------------------------------------------------------------
# T05: DS1 Century (CRSP 74 FM-8=18, id==0, __bcast, Parity, CN 9846, DNF, 1m Guards)
# ---------------------------------------------------------------------------


def test_05_ds1_century_crsp74_id0_bcast_parity_cn9846_dnf_and_1m_guards() -> None:
    # 1. DS1 US: CRSP 15400..15473 -> FM-8 18, asset_id == 0 preserved as FM-8 17, __bcast decoded!
    ep_us = np.array([-15890, -15889, 10955], dtype=np.int64)
    rp_us = np.array([0, 3, 6, 9], dtype=np.int64)
    aids_us = np.array(
        [0, 15399, 15400, 15467, 15468, 15473, 15474, 0, 20000],
        dtype=np.int64,
    )
    raw_empty_tv = np.zeros((9, 0), dtype=np.bool_)
    bcast_tv = np.array([[True], [False], [True]], dtype=np.bool_)
    res_us = w5e.apply_ds1_century_surgical_purification_fp64(
        market="US",
        session_epochs=ep_us,
        session_row_ptr=rp_us,
        asset_ids=aids_us,
        raw_target_valid_mask=raw_empty_tv,
        bcast_target_valid_mask=bcast_tv,
    )
    assert list(res_us.fm8_partition_ids.tolist()) == [
        17,
        17,
        18,
        18,
        18,
        18,
        17,
        17,
        17,
    ]
    assert res_us.receipt["asset_id_zero_preserved"] == 2
    assert res_us.receipt["crsp_74_fm8_18_rows"] == 4
    assert list(res_us.target_valid_mask.tolist()) == [
        True,
        True,
        True,
        False,
        False,
        False,
        True,
        True,
        True,
    ]

    # 2. DS1 CN: 1996-12-16 (9846) ±10% regime flag + cn_fm8_mcclellan_repaired orphan Sat mask
    ep_cn = np.array([9844, 9845, 9846, 9847], dtype=np.int64)
    rp_cn = np.array([0, 2, 4, 6, 8], dtype=np.int64)
    aids_cn = np.array([0, 1, 0, 2, 0, 3, 0, 4], dtype=np.int64)
    mcc = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    orph = np.array([1, 0, 0, 0], dtype=np.int64)
    res_cn = w5e.apply_ds1_century_surgical_purification_fp64(
        market="CN",
        session_epochs=ep_cn,
        session_row_ptr=rp_cn,
        asset_ids=aids_cn,
        raw_target_valid_mask=np.ones((8, 1), dtype=np.bool_),
        cn_mcclellan_repaired=mcc,
        cn_orphan_weekend_i8=orph,
    )
    assert res_cn.cn_10pct_regime_flag is not None
    assert list(res_cn.cn_10pct_regime_flag.tolist()) == [False, False, True, True]
    assert res_cn.cn_mcclellan_repaired is not None and np.isnan(
        res_cn.cn_mcclellan_repaired[0],
    )
    assert res_cn.receipt["asset_id_zero_preserved"] == 4
    assert res_cn.receipt["cn_orphan_weekends_masked"] == 1

    # 3. DS1/DS2 >= 2000 0-ULP parity check + loo_dvw_count float64 vs int64 alignment!
    ep1 = np.array([10955, 10959, 10960, 14610], dtype=np.int64)
    ep2 = np.array([10959, 10960, 14610], dtype=np.int64)
    ds1_c = {
        "mkt_ret_ew": np.array([0.01, 0.02, -0.01, 0.005], dtype=np.float64),
        "loo_dvw_count": np.array([np.nan, 2500.0, 2510.0, 5000.0], dtype=np.float64),
    }
    ds2_c = {
        "mkt_ret_ew": np.array([0.02, -0.01, 0.005], dtype=np.float64),
        "loo_dvw_count": np.array([2500, 2510, 5000], dtype=np.int64),
    }
    par = w5e.check_ds1_ds2_derived_index_parity_fp64(
        ds1_c,
        ds2_c,
        ds1_epochs=ep1,
        ds2_epochs=ep2,
    )
    assert par["zero_ulp_parity"] is True and par["common_sessions"] == 3
    assert par["loo_dvw_count_aligned_int64"] is True
    # Divergent DS2 value MUST flip zero_ulp_parity to False!
    ds2_bad = {
        "mkt_ret_ew": np.array([0.02 + 1e-9, -0.01, 0.005], dtype=np.float64),
        "loo_dvw_count": np.array([2500, 2510, 5000], dtype=np.int64),
    }
    par_bad = w5e.check_ds1_ds2_derived_index_parity_fp64(
        ds1_c,
        ds2_bad,
        ds1_epochs=ep1,
        ds2_epochs=ep2,
    )
    assert par_bad["zero_ulp_parity"] is False
    assert "mkt_ret_ew" in par_bad["divergent_cols"]
    # DS1 market mismatch fail-closed + smuggled US/crypto intraday_10tf_v2 blocked!
    with pytest.raises(w5e.Wave5EContractError):
        w5e.apply_ds1_century_surgical_purification_fp64(
            market="US",
            session_epochs=ep_cn,
            session_row_ptr=rp_cn,
            asset_ids=aids_cn,
            raw_target_valid_mask=np.ones((8, 1), dtype=np.bool_),
            config=w5e.Wave5EPurifierConfig(
                market="CN",
                source_names=("century_purified/CN",),
            ),
        )
    with pytest.raises(w5e.Wave5ESealError):
        w5e.validate_wave5e_source_names(("blocks/US/crypto/intraday_10tf_v2",))

    # 4. Mode-A DNF filter strictly excludes Reserve (13149..14609), EVAL, and Mode-B
    dnf = w5e.build_mode_a_dnf_filter_5e("session_epoch_day", max_allowed_day=18627)
    assert len(dnf) == 2
    assert dnf[0] == [
        ("session_epoch_day", ">=", -16071),
        ("session_epoch_day", "<=", 13148),
    ]
    assert dnf[1] == [
        ("session_epoch_day", ">=", 14610),
        ("session_epoch_day", "<=", 18627),
    ]

    # 5. 1m micro-guards: bv <= rv, close_window == -1 mask, stale checkpoint mask!
    g1m = w5e.sanitize_1m_micro_guards_fp64(
        session_epochs=np.array([16000, 16001, 16002, 16003], dtype=np.int64),
        mean_rv_1m=np.array([0.01, 0.01, 0.02, 0.02], dtype=np.float64),
        mean_bv_1m=np.array(
            [0.015, 0.008, 0.01, 0.01],
            dtype=np.float64,
        ),  # t=0 bv > rv overshoot!
        close_window_avail_ts_ns=np.array(
            [100, -1, 200, 300],
            dtype=np.int64,
        ),  # t=1 cw == -1!
        is_stale_checkpoint=np.array(
            [False, False, True, False],
            dtype=np.bool_,
        ),  # t=2 stale!
    )
    assert g1m["bv_overshoot_repaired_count"] == 1
    assert g1m["close_window_masked_count"] == 2
    assert float(g1m["bv_capped"][0]) == 0.01
    assert float(g1m["bv_ratio_1m"][0]) <= 1.0
    assert np.isnan(g1m["bv_ratio_1m"][1]) and np.isnan(g1m["bv_ratio_1m"][2])
    assert math.isclose(float(g1m["bv_ratio_1m"][3]), 0.5, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# T06: Trading-Calendar Maturity Seal, Titans Cap & Distinct Hash Guard
# ---------------------------------------------------------------------------


def test_06_maturity_seal_titans_cap_and_distinct_panel_hashes() -> None:
    ep = np.array([17146, 17147, 17148, 17149, 17150, 17151], dtype=np.int64)
    mat0, ok = w5e.build_trading_calendar_mat_day_h4_0(ep)
    assert np.all(mat0 >= ep + 2)
    assert list(mat0[:4].tolist()) == [17148, 17149, 17150, 17151]
    assert list(ok.tolist()) == [True, True, True, True, False, False]

    # Clamped Titans table caps (#1673 §6.2)
    assert w5e.compute_clamped_titans_cap_5e(15300, 11602, market="US") == 15300
    assert w5e.compute_clamped_titans_cap_5e(5318, 4268, market="CN") == 5318
    assert w5e.compute_clamped_titans_cap_5e(431, 195, market="CRYPTO") == 431
    assert w5e.compute_clamped_titans_cap_5e(64, 180, market="US") == 256

    # Pairwise distinct panel_sha256 guard catches silent CN -> US fallback (#1656!)
    w5e.verify_pairwise_distinct_panel_hashes_5e(
        {"US": "aa", "CN": "bb", "CRYPTO": "cc"},
    )
    with pytest.raises(w5e.Wave5ESealError):
        w5e.verify_pairwise_distinct_panel_hashes_5e(
            {"US": "same_hash", "CN": "same_hash"},
        )

    # Reject mat_day_h4_0 < cur_day + 2 AND cross-array Reserve bridging fail-closed!
    with tempfile.TemporaryDirectory(prefix="w5e_bad_mat_") as td:
        ep2 = np.array([17148, 17149], dtype=np.int64)
        with pytest.raises(w5e.Wave5ESealError):
            w5e.build_active_csr_v15b_slab_5e(
                out_path=pathlib.Path(td) / "bad.v15b",
                market="US",
                era="DS2",
                breadth=10,
                day_int=ep2,
                row_ptr=np.array([0, 2, 4], dtype=np.int64),
                col_idx=np.array([0, 1, 0, 1], dtype=np.int32),
                asset_ids=np.array([1, 2, 1, 2], dtype=np.int64),
                fm8_partition_ids=np.array([17, 17, 17, 17], dtype=np.int64),
                prices=np.zeros((4, 16), dtype=np.float32),
                channel_a_features=np.zeros((4, 15), dtype=np.float32),
                channel_b_features=np.zeros((4, 12), dtype=np.float32),
                channel_c_features=np.zeros((4, 5), dtype=np.float32),
                adv_usd=np.ones(4, dtype=np.float32),
                realized_vol=np.full(4, 0.02, dtype=np.float32),
                modality_mask=np.ones((4, 5), dtype=np.float32),
                target_returns=np.zeros(4, dtype=np.float32),
                target_valid_mask=np.ones(4, dtype=np.bool_),
                mat_day_h4_0=np.array(
                    [17149, 17150],
                    dtype=np.int64,
                ),  # Clamped < cur+2!
            )
        with pytest.raises(w5e.Wave5ESealError):
            w5e.build_active_csr_v15b_slab_5e(
                out_path=pathlib.Path(td) / "bridge.v15b",
                market="US",
                era="DS2",
                breadth=10,
                day_int=np.array([14610, 14611], dtype=np.int64),
                row_ptr=np.array([0, 2, 4], dtype=np.int64),
                col_idx=np.array([0, 1, 0, 1], dtype=np.int32),
                asset_ids=np.array([1, 2, 1, 2], dtype=np.int64),
                fm8_partition_ids=np.array([17, 17, 17, 17], dtype=np.int64),
                prices=np.zeros((4, 16), dtype=np.float32),
                channel_a_features=np.zeros((4, 15), dtype=np.float32),
                channel_b_features=np.zeros((4, 12), dtype=np.float32),
                channel_c_features=np.zeros((4, 5), dtype=np.float32),
                adv_usd=np.ones(4, dtype=np.float32),
                realized_vol=np.full(4, 0.02, dtype=np.float32),
                modality_mask=np.ones((4, 5), dtype=np.float32),
                target_returns=np.zeros(4, dtype=np.float32),
                target_valid_mask=np.ones(4, dtype=np.bool_),
                mat_day_h4_0=np.array([14612, 14613], dtype=np.int64),
                actual_train_end_day=13148,
            )


# ---------------------------------------------------------------------------
# T07: 6/6 Non-Vacuous Z3 5.5.0 Formal SMT Proofs
# ---------------------------------------------------------------------------


def test_07_z3_non_vacuous_formal_proofs() -> None:
    pytest.importorskip("z3")
    res = w5e.run_z3_wave5e_formal_proofs()
    assert len(res) >= 8
    for name, rec in res.items():
        assert rec["premises_sat"] is True, f"Vacuous premises in {name}"
        assert rec["negation_unsat"] is True, f"Counterexample in {name}"
        assert rec["passed"] is True


# ---------------------------------------------------------------------------
# T08: Deterministic Hypothesis Property Tests (`derandomize=True, database=None`)
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    adv_cny=st.floats(
        min_value=1e3,
        max_value=1e11,
        allow_nan=False,
        allow_infinity=False,
    ),
    fx=st.floats(min_value=5.5, max_value=9.0, allow_nan=False, allow_infinity=False),
    aid=st.integers(min_value=0, max_value=37114),
    qf_val=st.integers(min_value=0, max_value=65535),
)
def test_08_hypothesis_fx_crsp74_and_0x8610_invariants(
    adv_cny: float, fx: float, aid: int, qf_val: int
) -> None:
    # 1. PIT FX exact division & strict positivity
    ep = np.array([17000, 17001], dtype=np.int64)
    adv_u, _, _ = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
        session_epochs=ep,
        adv_cny=np.array([[adv_cny], [adv_cny]], dtype=np.float64),
        fx_avail_days=np.array([16999], dtype=np.int64),
        fx_cny_per_usd=np.array([fx], dtype=np.float64),
    )
    assert adv_u[0, 0] > 0.0 and adv_u[0, 0] < adv_cny
    assert math.isclose(float(adv_u[0, 0]), adv_cny / fx, rel_tol=1e-12)

    # 2. DS1 CRSP 74 classification invariant
    fm8 = int(w5e.classify_ds1_us_fm8_74(np.array([aid], dtype=np.int64))[0])
    assert fm8 == (18 if 15400 <= aid <= 15473 else 17)

    # 3. 0x8610 bitmask invariant: bit 11/12 alone NEVER scrubbed!
    tv_out, _ = w5e.scrub_us_quality_flags_0x8610(
        np.array([[qf_val]], dtype=np.uint16), np.array([[True]], dtype=np.bool_)
    )
    expected_ok = (qf_val & w5e.US_VENDOR_GLITCH_SCRUB_MASK) == 0
    assert bool(tv_out[0, 0]) is expected_ok


# ---------------------------------------------------------------------------
# T09: LIVE `/tmp` End-to-End Sealed Mode-A Build & Roundtrip (`US 15300`, `CN 5318`, `CRYPTO 431`)
# ---------------------------------------------------------------------------


def test_09_live_tmp_sealed_mode_a_v15b_active_csr_roundtrip_us_cn_crypto() -> None:
    us_ep_p = _SEALED_ROOT / "dataset_v14_complete/panels/US/session_epochs.npy"
    if not us_ep_p.exists():
        pytest.skip("Sealed Mode-A corpus not mounted in this environment")

    with tempfile.TemporaryDirectory(prefix="w5e_live_v15b_") as td:
        td_p = pathlib.Path(td)
        rec_us, meta_us = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_live_csr.v15b",
            n_train_sessions=6,
            n_dev_sessions=6,
        )
        rec_cn, meta_cn = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="CN",
            out_path=td_p / "cn_live_csr.v15b",
            n_train_sessions=6,
            n_dev_sessions=6,
        )
        rec_cry, meta_cry = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="CRYPTO",
            out_path=td_p / "crypto_live_csr.v15b",
            n_train_sessions=6,
            n_dev_sessions=6,
        )

        # Verify ALL 3 markets: 64B aligned, 0-ULP roundtrip, clamped Titans cap, legal FM-8!
        for rec, exp_b, exp_fm8 in (
            (rec_us, 15300, {17}),
            (rec_cn, 5318, {35}),
            (rec_cry, 431, {52, 53}),
        ):
            assert rec.aligned_64b is True
            assert rec.zero_ulp_roundtrip is True
            assert rec.breadth == exp_b
            assert rec.titans_table_cap <= exp_b
            assert rec.nnz_total > 0
            assert set(rec.fm8_codes_present).issubset(exp_fm8)
        assert rec_cn.fm8_codes_present == (35,)

        # CN smoking-gun FX conversion verified LIVE on real panels/CN (`~6.4..7.0x` CNY -> USD!)
        assert 5.5 < meta_cn["adv_cny_to_usd_ratio"] < 8.5
        assert meta_cn["adv_true_usd_median"] < meta_cn["adv_raw_cny_median"] / 5.5
        # CRYPTO early 2-asset sessions rescued, real purifier wired & bitpack unpacked!
        assert meta_cry["crypto_early_2_asset_sessions"] == 6
        assert meta_cry["unpacked_10tf_bits"] == 6
        assert meta_cry["perp_only_fm8_53_universe_count"] == 15
        assert meta_cry["purifier_receipt"]["repaired_25_applied"] == 25
        # TRAIN-capped materialization (`max_allowed_day=TRAIN_END_EPOCH_DAY`) works cleanly!
        rec_us_tr, _ = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_train_only.v15b",
            n_train_sessions=4,
            n_dev_sessions=4,
            max_allowed_day=w5e.TRAIN_END_EPOCH_DAY,
        )
        assert rec_us_tr.zero_ulp_roundtrip and rec_us_tr.n_sessions == 4
        # Live compatibility with run_wave3d._materialize_mode_a_splits_from_v15b_slab (US/CN/CRY)!
        run_w3d_p = pathlib.Path(
            "/home/gonzalo/mars-titan/scripts/run_wave3d_5family_mastery_campaign.py"
        )
        if run_w3d_p.exists():
            import importlib.util as _ilu

            import torch as _torch

            v15b_mod = w5e._import_v15b_module()
            spec_w3d = _ilu.spec_from_file_location("run_w3d_compat", run_w3d_p)
            assert spec_w3d is not None and spec_w3d.loader is not None
            w3d = _ilu.module_from_spec(spec_w3d)
            sys.modules["run_w3d_compat"] = w3d
            spec_w3d.loader.exec_module(w3d)
            for mkt_k, rec_m, b_m in (
                ("US", rec_us, 15300),
                ("CN", rec_cn, 5318),
                ("CRYPTO", rec_cry, 431),
            ):
                cfg_w3d = w3d.Wave3DCampaignConfig(
                    market=mkt_k,
                    hardware_profile="g4_pro6000_96g",
                    breadth=b_m,
                    max_train_sessions=6,
                    max_dev_sessions=6,
                )
                with v15b_mod.V15BMmapSlab.open(
                    rec_m.path,
                    verify_payload_sha256=True,
                    max_allowed_day=w5e.DEV_END_EPOCH_DAY,
                ) as slab_m:
                    splits_m, _ = w3d._materialize_mode_a_splits_from_v15b_slab(
                        slab_m,
                        cfg_w3d,
                        v15b_receipt={"market": mkt_k},
                        np_mod=np,
                        torch_mod=_torch,
                    )
                assert len(splits_m["train"]) == 6 and len(splits_m["dev"]) == 6
                # Full-calendar mat_day_h4_0 ensures ZERO wipeout on final 2 TRAIN sessions!
                assert int(splits_m["train"][-1]["target_valid_mask"].sum().item()) > 0
        # Pairwise distinct US != CN != CRYPTO panel_sha256!
        w5e.verify_pairwise_distinct_panel_hashes_5e(
            {
                "US": rec_us.panel_sha256,
                "CN": rec_cn.panel_sha256,
                "CRYPTO": rec_cry.panel_sha256,
            }
        )
        assert meta_us["purifier_receipt"]["enabled"] is True

    # Also verify real DS1 US chunk_00001 __bcast + CRSP 74 + id==0 & real Mode-A DNF + DS1/DS2!
    ds1_us_dir = _SEALED_ROOT / "century_purified/US/chunk_00001"
    if (ds1_us_dir / "target_valid_mask__bcast.npy").exists():
        bcast = np.array(
            np.load(ds1_us_dir / "target_valid_mask__bcast.npy", mmap_mode="r")[:4],
            dtype=np.bool_,
        )
        raw_e = np.zeros((12, 0), dtype=np.bool_)
        dec = w5e.decode_bcast_or_array_5e(
            raw_array=raw_e,
            bcast_array=bcast,
            session_row_ptr=np.array([0, 3, 6, 9, 12], dtype=np.int64),
        )
        assert dec.shape == (12,) and dec.dtype == np.bool_

    # Live Mode-A DNF read on real 1m parquet (which contains Reserve + EVAL on disk!): 0 leaks!
    p1m = (
        _SEALED_ROOT
        / "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024"
        / "market_session_1m_rescued_fp64.parquet"
    )
    if p1m.exists():
        t1m = w5e.read_parquet_mode_a_dnf_5e(
            p1m,
            day_col="session_epoch_day",
            columns=["market", "close_window_avail_ts_ns"],
            max_allowed_day=w5e.DEV_END_EPOCH_DAY,
        )
        d1m = np.asarray(
            t1m["session_epoch_day"].to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        assert d1m.size > 0
        assert int(d1m.max()) <= w5e.DEV_END_EPOCH_DAY
        r_lo, r_hi = w5e.RESERVE_START_EPOCH_DAY, w5e.RESERVE_END_EPOCH_DAY
        assert not bool(np.any((d1m >= r_lo) & (d1m <= r_hi)))

    # Live real-disk DS1 continuous vs DS2 modern >= 2000 0-ULP derived-index parity (Mode-A DNF)!
    p_cont = (
        _SEALED_ROOT
        / "v15_clean_data_layer/modeA_pre2024/derived_indices"
        / "us_continuous_1926_2023_derived_indices.parquet"
    )
    p_mod = (
        _SEALED_ROOT
        / "v15_clean_data_layer/modeA_pre2024/derived_indices"
        / "us_modern_2000_2023_derived_indices.parquet"
    )
    if p_cont.exists() and p_mod.exists():
        t_c = w5e.read_parquet_mode_a_dnf_5e(
            p_cont,
            day_col="session_epoch",
            columns=["mkt_ret_ew", "loo_dvw_count"],
            min_allowed_day=10957,
            max_allowed_day=w5e.DEV_END_EPOCH_DAY,
        )
        t_m = w5e.read_parquet_mode_a_dnf_5e(
            p_mod,
            day_col="session_epoch",
            columns=["mkt_ret_ew", "loo_dvw_count"],
            min_allowed_day=10957,
            max_allowed_day=w5e.DEV_END_EPOCH_DAY,
        )
        ep_c = np.asarray(
            t_c["session_epoch"].to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        ep_m = np.asarray(
            t_m["session_epoch"].to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        par_live = w5e.check_ds1_ds2_derived_index_parity_fp64(
            {
                "mkt_ret_ew": np.asarray(
                    t_c["mkt_ret_ew"].to_numpy(zero_copy_only=False), dtype=np.float64
                ),
                "loo_dvw_count": np.asarray(
                    t_c["loo_dvw_count"].to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                ),
            },
            {
                "mkt_ret_ew": np.asarray(
                    t_m["mkt_ret_ew"].to_numpy(zero_copy_only=False), dtype=np.float64
                ),
                "loo_dvw_count": np.asarray(
                    t_m["loo_dvw_count"].to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                ),
            },
            ds1_epochs=ep_c,
            ds2_epochs=ep_m,
        )
        assert par_live["zero_ulp_parity"] is True
        assert par_live["common_sessions"] >= 4000
        assert par_live["loo_dvw_count_aligned_int64"] is True


# ---------------------------------------------------------------------------
# T10: R2 Hostile Seal/Integrity Regressions + All 9 Carbon Surviving Mutant Killers
# ---------------------------------------------------------------------------


def test_10_r2_hostile_seal_integrity_and_all_9_carbon_mutant_killers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Extended source firewall (Neon P1-03 + Carbon P1-01) + 0 clean Mode-A FPs!
    for bad in (
        "intraday_traj_v2",
        "blocks/intraday_traj_v2",
        "blocks/CRYPTO/intraday_traj_v2",
        ".",
        "./train.parquet",
        "a/./b.parquet",
        "/abs/path/train.parquet",
        "C:/abs/train.parquet",
        "data/2024/train.parquet",
        "data/us_2024_bars.parquet",
        "data/cn_2025_daily.parquet",
        "data/2026_crypto.parquet",
        "2021evalv2.parquet",
        "sector_taxonomy.parquet",
        "company_tickers.json",
        "fund_compact_us.parquet",
        "crypto_20sym.parquet",
        "funding_per_symbol.parquet",
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_wave5e_source_names((bad,))
    assert w5e.validate_wave5e_source_names(
        (
            "blocks/CRYPTO/intraday_10tf_v2",
            "v15_clean_data_layer/modeA_pre2024/a.parquet",
        )
    ) == (
        "blocks/CRYPTO/intraday_10tf_v2",
        "v15_clean_data_layer/modeA_pre2024/a.parquet",
    )

    # 2. Carbon M09: MaskedArray strictly rejected across validators & parity!
    ma_i = np.ma.array([16000, 16001], mask=[False, False], dtype=np.int64)
    with pytest.raises(w5e.Wave5ESealError):
        w5e.validate_mode_a_epochs_5e(ma_i)

    # 3. Carbon M01: Post-DNF seal check catches poisoned parquet table with Reserve/EVAL rows!
    import pyarrow as pa
    import pyarrow.parquet as pq

    bad_tbl = pa.table({"day_int": pa.array([13500, 18628], type=pa.int64())})
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: bad_tbl)
    with pytest.raises(w5e.Wave5ESealError):
        w5e.read_parquet_mode_a_dnf_5e(
            "/tmp/fake_modeA_pre2024.parquet", day_col="day_int", max_allowed_day=18627
        )
    monkeypatch.undo()

    # 4. Carbon M03: filter_strict_pit_fx_rows_5e rejects is_strict_pit_eligible=False rows!
    f_d, f_v = w5e.filter_strict_pit_fx_rows_5e(
        np.array([17000, 17001, 17002], dtype=np.int64),
        np.array([6.5, 99.0, 6.8], dtype=np.float64),
        np.array([True, False, True], dtype=np.bool_),
    )
    assert list(f_d.tolist()) == [17000, 17002] and list(f_v.tolist()) == [6.5, 6.8]

    # 5. Stale-close resurrection (US & CN, legacy tv=False) + t+2 0x8610 Vasicek exclusion +
    #    robust np.median + gap moment reset (Carbon M08 + M10 + Neon P0-03/P0-04)!
    p = _make_panel(24, 6, start_day=16000, seed=77)
    p["tv"][:, 4] = False  # IPO column starting tv=False
    # Put a 100x 0x0010 glitch at (9, 0) & at (9, 3) (t+2 relative to t=7!)
    p["op"][9, 0] = 1e6
    p["qf"][9, 0] = np.uint16(1 << 4)
    p["op"][9, 3] = 1e6
    p["qf"][9, 3] = np.uint16(1 << 4)
    p["tv"][7, 3] = False
    # Stale-close on legacy tv=False cell (16007, 4) -> MUST stay False after Vasicek!
    res_us = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        stale_close_pairs=[(int(p["ep"][7]), 4)],
    )
    assert not bool(res_us.target_valid_mask[7, 4])  # No stale-close resurrection!
    assert not bool(res_us.target_valid_mask[7, 3])  # No t+2 0x8610 glitch rescue!
    # Robust median + exclude_mask kept innocent IPO cell (8, 4) finite & tiny (< 1.0)!
    assert bool(res_us.target_valid_mask[8, 4])
    assert abs(float(res_us.target_y[8, 4])) < 1.0

    # US repair #1934 strict float check BEFORE enabled=False!
    with pytest.raises(w5e.Wave5EPrecisionError):
        w5e.apply_us_ds2_surgical_purification_fp64(
            session_epochs=p["ep"],
            open_adj=p["op"],
            high_adj=p["hi"],
            low_adj=p["lo"],
            close_adj=p["cl"],
            vol_raw=p["vr"],
            vol_adj=p["va"],
            dollar_vol_raw=p["dv"],
            adv_usd=p["adv"],
            active_mask=p["act"],
            target_valid_mask=p["tv"],
            target_y=p["ty"],
            quality_flags_u16=p["qf"],
            fep_brka_repairs=[
                {
                    "day_int": int(p["ep"][2]),
                    "col_idx": 0,
                    "vol_raw_after": np.float16(10.0),
                }
            ],
            config=w5e.Wave5EPurifierConfig(enabled=False, market="US"),
        )

    # Carbon M08: Vasicek gap moment reset across > 30d gap resets cnt -> betas == 1.0 & no rescue!
    ep_gap = np.concatenate(
        [
            np.arange(16000, 16010, dtype=np.int64),
            np.arange(16050, 16060, dtype=np.int64),
        ]
    )
    pg = _make_panel(20, 5, start_day=16000, seed=55)
    pg["tv"][:, 4] = False
    tv_g, _, _, _ = w5e.causal_vasicek_ipo_label_rescue_fp64(
        session_epochs=ep_gap,
        open_adj=pg["op"],
        close_adj=pg["cl"],
        active_mask=pg["act"],
        target_valid_mask=pg["tv"],
        target_y=pg["ty"],
        min_obs=5,
        gap_reset_days=30,
    )
    assert not bool(tv_g[10, 4]) and not bool(tv_g[13, 4]) and bool(tv_g[15, 4])

    # Carbon M10 + Neon P0-03 (CN): CN stale-close cell stays False AND excluded at t+2!
    p_cn = _make_panel(16, 4, start_day=18490, seed=33)
    p_cn["tv"][8, 2] = False
    p_cn["tv"][8, 1] = False
    p_cn["op"][10, 1] = 1e6  # Stale-close bar at t+2 MUST NOT rescue (8, 1)!
    res_cn_st = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=p_cn["ep"],
        open_adj=p_cn["op"],
        high_adj=p_cn["hi"],
        low_adj=p_cn["lo"],
        close_adj=p_cn["cl"],
        adv_cny=p_cn["adv"],
        active_mask=p_cn["act"],
        target_valid_mask=p_cn["tv"],
        target_y=p_cn["ty"],
        fx_avail_days=np.array([18488, 18495, 18502], dtype=np.int64),
        fx_cny_per_usd=np.array([7.0, 7.0, 7.0], dtype=np.float64),
        tickers=["000001.SZ", "300001.SZ", "688001.SH", "430047.BJ"],
        stale_close_pairs=[
            (int(p_cn["ep"][8]), 2),
            (int(p_cn["ep"][9]), 1),
            (int(p_cn["ep"][10]), 1),
        ],
    )
    assert not bool(res_cn_st.target_valid_mask[8, 2])
    assert not bool(res_cn_st.target_valid_mask[8, 1])
    assert not bool(res_cn_st.target_valid_mask[9, 1])

    # 6. CRYPTO & DS1 & 1m enabled=False exact float32(-0.0) preservation + container checks!
    f32_neg = np.array([-0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    ep4 = np.array([16393, 16394, 16395, 16396], dtype=np.int64)
    cry_off = w5e.apply_crypto_ds2_surgical_purification_fp64(
        session_epochs=ep4,
        session_asset_counts=np.array([2, 2, 2, 2], dtype=np.int64),
        breadth_cols_map={"vol_pk_med_ann": f32_neg},
        repaired_25_map={"vol_pk_med_ann": f32_neg},
        derivs_overlay_map={"w2_cry_core20_hhi": f32_neg},
        config=w5e.Wave5EPurifierConfig(
            enabled=False,
            market="CRYPTO",
            source_names=("dataset_v14_complete/store/CRYPTO/modern",),
        ),
    )
    assert cry_off.repaired_ohlcv_25["vol_pk_med_ann"].dtype == np.float32
    assert np.array_equal(
        cry_off.repaired_ohlcv_25["vol_pk_med_ann"].view(np.uint32),
        f32_neg.view(np.uint32),
    )
    # Non-Mapping packed_block_masks & <2 valid sessions fail closed even when enabled=False!
    with pytest.raises(w5e.Wave5EContractError):
        w5e.apply_crypto_ds2_surgical_purification_fp64(
            session_epochs=ep4,
            session_asset_counts=np.array([2, 2, 2, 2], dtype=np.int64),
            breadth_cols_map={"a": f32_neg},
            repaired_25_map={"a": f32_neg},
            derivs_overlay_map={"b": f32_neg},
            packed_block_masks=[("bad", (np.zeros((2, 1), dtype=np.uint8), 6))],  # type: ignore[arg-type]
            config=w5e.Wave5EPurifierConfig(
                enabled=False,
                market="CRYPTO",
                source_names=("dataset_v14_complete/store/CRYPTO/modern",),
            ),
        )
    # CRYPTO FM-8 52 vs 53 helper
    assert list(
        w5e.classify_crypto_fm8_52_53(np.array([0, 1, 67, 2], dtype=np.int64)).tolist()
    ) == [
        53,
        52,
        53,
        52,
    ]
    # DS1 & 1m enabled=False exact float32(-0.0) preservation
    ds1_off = w5e.apply_ds1_century_surgical_purification_fp64(
        market="CN",
        session_epochs=np.array([9844, 9845, 9846, 9847], dtype=np.int64),
        session_row_ptr=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        asset_ids=np.array([0, 1, 2, 3], dtype=np.int64),
        raw_target_valid_mask=np.ones((4, 1), dtype=np.bool_),
        cn_mcclellan_repaired=f32_neg,
        config=w5e.Wave5EPurifierConfig(
            enabled=False, market="CN", source_names=("century_purified/CN",)
        ),
    )
    assert ds1_off.cn_mcclellan_repaired is not None
    assert ds1_off.cn_mcclellan_repaired.dtype == np.float32
    assert np.array_equal(
        ds1_off.cn_mcclellan_repaired.view(np.uint32),
        f32_neg.view(np.uint32),
    )
    m1_off = w5e.sanitize_1m_micro_guards_fp64(
        session_epochs=ep4,
        mean_rv_1m=f32_neg,
        mean_bv_1m=f32_neg,
        close_window_avail_ts_ns=np.array([10, 20, 30, 40], dtype=np.int64),
        enabled=False,
    )
    assert m1_off["bv_capped"].dtype == np.float32  # type: ignore[union-attr]
    assert np.array_equal(m1_off["bv_capped"].view(np.uint32), f32_neg.view(np.uint32))  # type: ignore[union-attr]

    # 7. Carbon P0-03: parity empty/inf/float16/NaN==0 + decode_bcast shape mismatch!
    with pytest.raises(w5e.Wave5EContractError):
        w5e.check_ds1_ds2_derived_index_parity_fp64(
            {"mkt_ret_ew": np.array([0.1, 0.2], dtype=np.float64)},
            {"mkt_ret_ew": np.array([-0.9, -0.8], dtype=np.float64)},
            ds1_epochs=np.array([11000, 11001], dtype=np.int64),
            ds2_epochs=np.array([12000, 12001], dtype=np.int64),
        )
    par_inf = w5e.check_ds1_ds2_derived_index_parity_fp64(
        {"mkt_ret_ew": np.array([np.inf, -np.inf, 0.01], dtype=np.float64)},
        {"mkt_ret_ew": np.array([np.nan, np.inf, 0.01], dtype=np.float64)},
        ds1_epochs=np.array([11000, 11001, 11002], dtype=np.int64),
        ds2_epochs=np.array([11000, 11001, 11002], dtype=np.int64),
    )
    assert par_inf["zero_ulp_parity"] is False
    with pytest.raises(w5e.Wave5EPrecisionError):
        w5e.check_ds1_ds2_derived_index_parity_fp64(
            {"loo_dvw_count": np.array([np.nan, 100.0], dtype=np.float16)},
            {"loo_dvw_count": np.array([0, 100], dtype=np.int64)},
            ds1_epochs=np.array([11000, 11001], dtype=np.int64),
            ds2_epochs=np.array([11000, 11001], dtype=np.int64),
        )
    with pytest.raises(w5e.Wave5EContractError):
        w5e.decode_bcast_or_array_5e(
            raw_array=np.ones((7, 1), dtype=np.bool_),
            bcast_array=np.ones(3, dtype=np.bool_),
            session_row_ptr=np.array([0, 3, 6, 9], dtype=np.int64),
        )

    # 8. Neon P0-01 + Carbon P0-01 + M04 + M05 + M06: build_active_csr_v15b_slab_5e seals!
    def _base_csr(td_p: pathlib.Path, **over: Any) -> Any:
        kw: dict[str, Any] = {
            "out_path": td_p / "x.v15b",
            "market": "US",
            "era": "DS2",
            "breadth": 10,
            "day_int": np.array([17140, 17141], dtype=np.int64),
            "row_ptr": np.array([0, 2, 4], dtype=np.int64),
            "col_idx": np.array([0, 1, 0, 1], dtype=np.int32),
            "asset_ids": np.array([1, 2, 1, 2], dtype=np.int64),
            "fm8_partition_ids": np.array([17, 17, 17, 17], dtype=np.int64),
            "prices": np.zeros((4, 16), dtype=np.float32),
            "channel_a_features": np.zeros((4, 15), dtype=np.float32),
            "channel_b_features": np.zeros((4, 12), dtype=np.float32),
            "channel_c_features": np.zeros((4, 5), dtype=np.float32),
            "adv_usd": np.ones(4, dtype=np.float32),
            "realized_vol": np.full(4, 0.02, dtype=np.float32),
            "modality_mask": np.ones((4, 5), dtype=np.float32),
            "target_returns": np.zeros(4, dtype=np.float32),
            "target_valid_mask": np.ones(4, dtype=np.bool_),
            "mat_day_h4_0": np.array([17142, 17143], dtype=np.int64),
        }
        kw.update(over)
        return w5e.build_active_csr_v15b_slab_5e(**kw)

    with tempfile.TemporaryDirectory(prefix="w5e_r2_seals_") as td:
        td_p = pathlib.Path(td)
        # Core key overwrite blocked (extra_cpu_eval & extra_gpu_neural)
        with pytest.raises(w5e.Wave5EContractError):
            _base_csr(
                td_p,
                extra_cpu_eval={
                    "mat_day_h4_0": np.array([19999, 20000], dtype=np.int64),
                },
            )
        with pytest.raises(w5e.Wave5EContractError):
            _base_csr(
                td_p,
                extra_gpu_neural={"fm8_partition_ids": np.full(4, 99, dtype=np.int64)},
            )
        # Banned US 0xC1A1 / quality_flags provenance blocked from gpu_neural!
        with pytest.raises(w5e.Wave5ESealError):
            _base_csr(
                td_p,
                extra_gpu_neural={
                    "quality_flags_u16": np.full(4, 0xC1A1, dtype=np.uint16),
                },
            )
        # MaskedArray & uint64 overflow in extra arrays blocked!
        with pytest.raises(w5e.Wave5ESealError):
            _base_csr(
                td_p,
                extra_gpu_neural={"m_b": np.ma.array([True] * 4, dtype=np.bool_)},
            )
        with pytest.raises(w5e.Wave5EContractError):
            _base_csr(
                td_p,
                extra_gpu_neural={
                    "u64": np.array([(1 << 63) + 5] * 4, dtype=np.uint64),
                },
            )
        # Active target maturing in EVAL (>18627) or Reserve (13149..14609) or Reserve-bridge (M05)!
        with pytest.raises(w5e.Wave5ESealError):
            _base_csr(
                td_p,
                day_int=np.array([18626, 18627], dtype=np.int64),
                mat_day_h4_0=np.array([18628, 18629], dtype=np.int64),
            )
        with pytest.raises(w5e.Wave5ESealError):
            _base_csr(
                td_p,
                day_int=np.array([13147, 13148], dtype=np.int64),
                mat_day_h4_0=np.array([13149, 13150], dtype=np.int64),
                actual_train_end_day=13148,
            )
        with pytest.raises(w5e.Wave5ESealError):
            _base_csr(
                td_p,
                day_int=np.array([13146, 13147], dtype=np.int64),
                mat_day_h4_0=np.array([14610, 14611], dtype=np.int64),
                actual_train_end_day=13147,
            )
        # Non-finite GPU/target, FP32 overflow (M06), & unsorted col_idx (M04)!
        px_inf = np.zeros((4, 16), dtype=np.float32)
        px_inf[0, 0] = np.inf
        with pytest.raises(w5e.Wave5EContractError):
            _base_csr(td_p, prices=px_inf)
        with pytest.raises(w5e.Wave5EContractError):
            _base_csr(
                td_p,
                target_returns=np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32),
            )
        px_ovf = np.zeros((4, 16), dtype=np.float64)
        px_ovf[0, 0] = 1e300
        with pytest.raises(w5e.Wave5EPrecisionError):
            _base_csr(td_p, prices=px_ovf)
        with pytest.raises(w5e.Wave5EContractError):
            _base_csr(td_p, col_idx=np.array([1, 0, 0, 1], dtype=np.int32))


def test_13_fep_brka_quarantined_nan_fail_closed_and_non_quarantined_rejected() -> None:
    """Catch 1: FLAG_*_QUARANTINED NaNs quarantine fail-closed; non-quarantined NaNs still raise."""
    p = _make_panel(16, 6, start_day=17000, seed=1313)
    # Seed non-zero finite values at target cells (r=4, c=1) and (r=5, c=2)
    p["tv"][:, :] = True
    p["act"][:, :] = True
    p["vr"][4, 1] = 2.8e9
    p["adv"][5, 2] = 1.6e8
    # Also test Vasicek rescue exclusion: mark tv=False at r=6, c=2? Check r=4,c=1 and r=5,c=2!
    quar_recs = [
        {
            "day_int": int(p["ep"][4]),
            "col_idx": 1,
            "flag_code": "FLAG_BAD_VOLUME_QUARANTINED",
            "vol_raw_after": float("nan"),
            "vol_adj_after": float("nan"),
            "dollar_vol_raw_after": float("nan"),
            "adv_usd_after": float("nan"),
        },
        {
            "day_int": int(p["ep"][5]),
            "col_idx": 2,
            "status": "FLAG_BRKB_POSTSPLIT_VOL_QUARANTINED",
            "vol_raw_after": float("nan"),
            "vol_adj_after": None,
            "dollar_vol_raw_after": float("nan"),
            "adv_usd_after": float("nan"),
        },
        {
            "day_int": int(p["ep"][3]),
            "col_idx": 0,
            "flag_code": "FLAG_WIKI_ROUNDLOT_DIV100",
            "vol_raw_after": 933.0,
            "vol_adj_after": 933.0,
            "dollar_vol_raw_after": 29557.5,
            "adv_usd_after": 29557.5,
        },
    ]

    res = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        fep_brka_repairs=quar_recs,
    )
    assert res.receipt["fep_brka_applied"] == 1
    assert res.receipt["fep_brka_quarantined"] == 2
    assert res.vol_raw[3, 0] == 933.0
    # Quarantined cells MUST be masked inactive + non-target + zeroed (ZERO NaN leakage!)
    for r_q, c_q in ((4, 1), (5, 2)):
        assert not bool(res.active_mask[r_q, c_q])
        assert not bool(res.target_valid_mask[r_q, c_q])
        assert res.vol_raw[r_q, c_q] == 0.0
        assert res.vol_adj[r_q, c_q] == 0.0
        assert res.dollar_vol_raw[r_q, c_q] == 0.0
        assert res.adv_usd[r_q, c_q] == 0.0
    assert bool(np.all(np.isfinite(res.vol_raw)))
    assert bool(np.all(np.isfinite(res.vol_adj)))
    assert bool(np.all(np.isfinite(res.dollar_vol_raw)))
    assert bool(np.all(np.isfinite(res.adv_usd)))

    # Non-quarantined NaN (including FLAG_WIKI_ROUNDLOT_DIV100 or missing flag_code) MUST raise!
    for bad_flag in (None, "FLAG_WIKI_ROUNDLOT_DIV100", "FLAG_BAD_VOLUME_ADV20_RECOMPUTED"):
        bad_rec: dict[str, object] = {
            "day_int": int(p["ep"][4]),
            "col_idx": 1,
            "vol_raw_after": float("nan"),
        }
        if bad_flag is not None:
            bad_rec["flag_code"] = bad_flag
        with pytest.raises(w5e.Wave5EContractError):
            w5e.apply_us_ds2_surgical_purification_fp64(
                session_epochs=p["ep"],
                open_adj=p["op"],
                high_adj=p["hi"],
                low_adj=p["lo"],
                close_adj=p["cl"],
                vol_raw=p["vr"],
                vol_adj=p["va"],
                dollar_vol_raw=p["dv"],
                adv_usd=p["adv"],
                active_mask=p["act"],
                target_valid_mask=p["tv"],
                target_y=p["ty"],
                quality_flags_u16=p["qf"],
                fep_brka_repairs=[bad_rec],
            )

    # Even on a QUARANTINED row, +/-Inf and float16 MUST still fail closed!
    with pytest.raises(w5e.Wave5EContractError):
        w5e.apply_us_ds2_surgical_purification_fp64(
            session_epochs=p["ep"],
            open_adj=p["op"],
            high_adj=p["hi"],
            low_adj=p["lo"],
            close_adj=p["cl"],
            vol_raw=p["vr"],
            vol_adj=p["va"],
            dollar_vol_raw=p["dv"],
            adv_usd=p["adv"],
            active_mask=p["act"],
            target_valid_mask=p["tv"],
            target_y=p["ty"],
            quality_flags_u16=p["qf"],
            fep_brka_repairs=[
                {
                    "day_int": int(p["ep"][4]),
                    "col_idx": 1,
                    "flag_code": "FLAG_BAD_VOLUME_QUARANTINED",
                    "vol_raw_after": float("inf"),
                }
            ],
        )
    with pytest.raises(w5e.Wave5EPrecisionError):
        w5e.apply_us_ds2_surgical_purification_fp64(
            session_epochs=p["ep"],
            open_adj=p["op"],
            high_adj=p["hi"],
            low_adj=p["lo"],
            close_adj=p["cl"],
            vol_raw=p["vr"],
            vol_adj=p["va"],
            dollar_vol_raw=p["dv"],
            adv_usd=p["adv"],
            active_mask=p["act"],
            target_valid_mask=p["tv"],
            target_y=p["ty"],
            quality_flags_u16=p["qf"],
            fep_brka_repairs=[
                {
                    "day_int": int(p["ep"][4]),
                    "col_idx": 1,
                    "flag_code": "FLAG_BAD_VOLUME_QUARANTINED",
                    "vol_raw_after": np.float16("nan"),
                }
            ],
        )

    # Real Mode-A parquet witness: all 10 quarantined rows in 2010-2011 load & quarantine cleanly!
    rep_pq = _SEALED_ROOT / "wave2_overlays/repairs/us_panel_fep_brka_vol_repairs_modeA.parquet"
    if rep_pq.exists():
        tbl = w5e.read_parquet_mode_a_dnf_5e(
            rep_pq,
            day_col="session_date",
            columns=[
                "col_idx",
                "vol_raw_after",
                "vol_adj_after",
                "dollar_vol_raw_after",
                "adv_usd_after",
                "flag_code",
            ],
            max_allowed_day=w5e.DEV_END_EPOCH_DAY,
            min_allowed_day=14610,
            is_iso_date_str=True,
        )
        d_map = tbl.to_pydict()
        real_quar = [
            {
                "day_int": w5e.iso_date_to_epoch_day(str(d_map["session_date"][i])),
                "col_idx": i % 6,
                "vol_raw_after": d_map["vol_raw_after"][i],
                "vol_adj_after": d_map["vol_adj_after"][i],
                "dollar_vol_raw_after": d_map["dollar_vol_raw_after"][i],
                "adv_usd_after": d_map["adv_usd_after"][i],
                "flag_code": d_map["flag_code"][i],
            }
            for i in range(tbl.num_rows)
            if "QUARANTINED" in str(d_map["flag_code"][i]).upper()
        ]
        assert len(real_quar) == 10
        ep_q = np.array(sorted({int(r["day_int"]) for r in real_quar}), dtype=np.int64)
        pq_p = _make_panel(ep_q.size, 6, start_day=int(ep_q[0]), seed=1314)
        pq_p["ep"] = ep_q
        res_real = w5e.apply_us_ds2_surgical_purification_fp64(
            session_epochs=pq_p["ep"],
            open_adj=pq_p["op"],
            high_adj=pq_p["hi"],
            low_adj=pq_p["lo"],
            close_adj=pq_p["cl"],
            vol_raw=pq_p["vr"],
            vol_adj=pq_p["va"],
            dollar_vol_raw=pq_p["dv"],
            adv_usd=pq_p["adv"],
            active_mask=pq_p["act"],
            target_valid_mask=pq_p["tv"],
            target_y=pq_p["ty"],
            quality_flags_u16=pq_p["qf"],
            fep_brka_repairs=real_quar,
        )
        assert res_real.receipt["fep_brka_quarantined"] == 10
        assert bool(np.all(np.isfinite(res_real.adv_usd)))


def test_14_preflight_512m_budget_and_chunked_streaming_fp32_checks() -> None:
    """Catch 2: 512M cap admits 251M US prices while rejecting >512M and streaming NaN/overflow."""
    assert w5e.DEFAULT_MAX_PREFLIGHT_ELEMENTS == 536_870_912
    # Zero-copy 0-stride broadcast views are exact `np.ndarray` and allocate 0 extra RAM!
    us_full_view = np.broadcast_to(np.float32(1.0), (251_290_480,))
    shape_ok, dt_ok = w5e._inspect_ndarray_strict(us_full_view, "us_prices_251m", mode="float")
    assert shape_ok == (251_290_480,) and dt_ok == np.dtype(np.float32)

    over_cap_view = np.broadcast_to(np.float32(1.0), (536_870_913,))
    with pytest.raises(w5e.Wave5EContractError, match="ELEMENT_BUDGET_EXCEEDED"):
        w5e._inspect_ndarray_strict(over_cap_view, "over_512m", mode="float")

    # Chunked streaming check catches NaN/Inf/overflow placed past the 8M-element chunk boundary!
    n_multi = w5e._STREAM_CHECK_CHUNK_ELEMENTS + 17
    arr_ok = np.zeros(n_multi, dtype=np.float32)
    out_ok = w5e._safe_fp32(arr_ok, "multi_ok", require_finite=True)
    assert out_ok.shape == (n_multi,) and out_ok.dtype == np.float32

    arr_nan = np.zeros(n_multi, dtype=np.float32)
    arr_nan[-1] = np.float32(np.nan)
    with pytest.raises(w5e.Wave5EContractError, match="NON_FINITE_GPU_NEURAL_ARRAY"):
        w5e._safe_fp32(arr_nan, "multi_nan", require_finite=True)

    arr_ovf = np.zeros(n_multi, dtype=np.float64)
    arr_ovf[-1] = 1.0e300
    with pytest.raises(w5e.Wave5EPrecisionError, match="FP32_OVERFLOW"):
        w5e._safe_fp32(arr_ovf, "multi_ovf", require_finite=True)


# ---------------------------------------------------------------------------
# T15: Uniform H_O2O, SMBK/BOFIL Stub-Quote Cleaner, 3-Bar 0x8610, Corrupt OHLC, ETF FM-8=22
# ---------------------------------------------------------------------------


def test_15_uniform_h_o2o_stub_quote_cleaner_3bar_0x8610_and_corrupt_ohlc_quarantine() -> None:
    p = _make_panel(26, 8, start_day=16800, seed=1515)
    # 1. Poison legacy target_y with clipped C2C sentinel 0.35 -> uniform H_O2O MUST replace it!
    p["ty"][:, :] = 0.35
    # 2. Inject real SMBK-style unflagged (qf=0x0) $199,999.98 stub-quote open on bar s=15, col=3
    #    while close remains continuous (~$15.55); mark t=13 as IPO (tv=False) AND t=14 as tv=True!
    p["op"][15, 3] = 199_999.984375
    p["hi"][15, 3] = 199_999.984375
    p["tv"][13, 3] = False
    # 3. Inject 0x8610 glitch on bar s=11, col=1 (t=9, 10, 11 must ALL be scrubbed!)
    p["qf"][11, 1] = np.uint16(1 << 4)
    # 4. Inject genuine -85% bit 11|12 shock on bar s=18, col=2 (open & close co-move -> KEPT!)
    p["op"][18:, 2] *= 0.15
    p["hi"][18:, 2] *= 0.15
    p["lo"][18:, 2] *= 0.15
    p["cl"][18:, 2] *= 0.15
    p["qf"][18, 2] = np.uint16((1 << 11) | (1 << 12))
    # 5. Inject active corrupt OHLC: NaN on (6, 4) and inverted lo > hi on (7, 5)
    p["op"][6, 4] = np.nan
    p["lo"][7, 5] = p["hi"][7, 5] + 5.0
    # 6. Simulate delisting exit after t=19 on col=6 (~act[20:] with Shumway dlret=-0.30 at t=19)
    #    AND unmatured ~act[21] ghost on col=7 (no dlret -> MUST be masked False!)
    p["act"][20:, 6] = False
    p["act"][21:, 7] = False
    dlret = np.full_like(p["ty"], np.nan)
    dlret[19, 6] = -0.30

    tickers = ["AAPL", "MSFT", "TSLA", "SMBK", "NVDA", "META", "SPY", "QQQ"]
    res = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        tickers=tickers,
        us_etf_tickers=w5e.US_CORE_ETF_TICKERS,
        delist_terminal_dlret=dlret,
    )
    # Uniform pure log H_O2O replaced legacy 0.35 clipped C2C across clean bars!
    assert bool(res.target_valid_mask[2, 0])
    assert abs(float(res.target_y[2, 0]) - 0.35) > 0.1
    assert res.receipt["uniform_o2o_computed"] > 0
    # SMBK stub-quote open on s=15 masks ONLY {13, 14, 15}; clean bars of SMBK stay active & valid!
    assert res.receipt["stub_quote_open_quarantined"] >= 1
    assert np.all(~res.target_valid_mask[13:16, 3])
    assert bool(res.active_mask[10, 3]) and bool(res.target_valid_mask[10, 3])
    assert bool(res.active_mask[16, 3]) and bool(res.target_valid_mask[16, 3])
    assert float(np.max(np.abs(res.target_y))) < 5.0  # Zero +12,986x spike anywhere!
    # 3-bar 0x8610 scrub catches t-2=9, t-1=10, t=11 (and preserves t=12)!
    assert np.all(~res.target_valid_mask[9:12, 1])
    assert bool(res.target_valid_mask[12, 1])
    assert res.receipt["scrub_0x8610"]["scrubbed_0x8610_t1_t2_count"] >= 2
    # Genuine -85% bit 11|12 co-moving crash is PRESERVED!
    assert bool(res.target_valid_mask[18, 2])
    # Active corrupt OHLC surgically quarantined (0 NaN leaked!)
    assert not bool(res.active_mask[6, 4]) and not bool(res.target_valid_mask[6, 4])
    assert not bool(res.active_mask[7, 5]) and not bool(res.target_valid_mask[7, 5])
    assert bool(np.all(np.isfinite(res.open_adj[res.active_mask])))
    assert bool(np.all(np.isfinite(res.high_adj[res.active_mask])))
    assert bool(np.all(np.isfinite(res.low_adj[res.active_mask])))
    assert bool(np.all(np.isfinite(res.close_adj[res.active_mask])))
    # Unmatured ~act[t+2] masked False (col 7 at t=19); Shumway terminal dlret settled (col 6 t=19)!
    assert not bool(res.target_valid_mask[19, 7])
    assert bool(res.target_valid_mask[19, 6])
    assert res.receipt["shumway_terminal_settled"] == 1
    # US ETF FM-8 = 22 isolated alongside FM-8 = 17!
    assert list(res.fm8_partition_ids.tolist()) == [17, 17, 17, 17, 17, 17, 22, 22]
    assert res.receipt["fm8_etf_22_count"] == 2
    # Mutating ETF cols (FM-8=22) MUST leave stock cols (FM-8=17) 0-ULP identical!
    op_etf_shock = p["op"].copy()
    cl_etf_shock = p["cl"].copy()
    op_etf_shock[:, 6:] *= 1.35
    cl_etf_shock[:, 6:] *= 1.35
    res_etf = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=op_etf_shock,
        high_adj=p["hi"] * np.where(np.arange(8) >= 6, 1.35, 1.0),
        low_adj=p["lo"] * np.where(np.arange(8) >= 6, 1.35, 1.0),
        close_adj=cl_etf_shock,
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        tickers=tickers,
        us_etf_tickers=w5e.US_CORE_ETF_TICKERS,
        delist_terminal_dlret=dlret,
    )
    assert np.array_equal(
        res.target_y[:, :6].view(np.uint64), res_etf.target_y[:, :6].view(np.uint64)
    )

    # Causal partial-feed guard catches -38% outage (US 2019-08-23 / 2019-09-17) with 0 lookahead!
    ep_pf = np.arange(18120, 18145, dtype=np.int64)
    cnts_pf = np.full(ep_pf.size, 7650, dtype=np.int64)
    cnts_pf[11] = 4732  # 2019-08-23 exact active count (-38.1%)
    flg1, rat1 = w5e.compute_causal_session_active_ratio_guard_5e(
        session_epochs=ep_pf, active_counts=cnts_pf
    )
    assert bool(flg1[11]) and rat1[11] < 0.70 and not bool(np.any(flg1[:11]))
    cnts_pf2 = cnts_pf.copy()
    cnts_pf2[15:] = 100
    flg2, rat2 = w5e.compute_causal_session_active_ratio_guard_5e(
        session_epochs=ep_pf, active_counts=cnts_pf2
    )
    assert np.array_equal(flg1[:15], flg2[:15])
    assert np.array_equal(rat1[:15].view(np.uint64), rat2[:15].view(np.uint64))


# ---------------------------------------------------------------------------
# T16: Terminal Boundaries, Hardened CN FX + dvol USD, Default Bridging Seal, DS1 CN RV Rescue
# ---------------------------------------------------------------------------


def test_16_terminal_boundaries_hardened_cn_fx_dvol_usd_firewall_and_ds1_cn_rv_rescue() -> None:
    # 1. Terminal boundary sessions (18626..18627 & 13147..13148) cleanly clamp with sess_ok=False!
    ep_dev_end = np.array([18623, 18624, 18625, 18626, 18627], dtype=np.int64)
    mat_d, ok_d = w5e.build_trading_calendar_mat_day_h4_0(ep_dev_end)
    assert list(mat_d.tolist()) == [18625, 18626, 18627, 18627, 18627]
    assert list(ok_d.tolist()) == [True, True, True, False, False]

    ep_pre_end = np.array([13144, 13145, 13146, 13147, 13148], dtype=np.int64)
    mat_p, ok_p = w5e.build_trading_calendar_mat_day_h4_0(ep_pre_end)
    assert list(mat_p.tolist()) == [13146, 13147, 13148, 13148, 13148]
    assert list(ok_p.tolist()) == [True, True, True, False, False]

    # build_active_csr_v15b_slab_5e accepts terminal clamped sentinel ONLY when tv==False!
    with tempfile.TemporaryDirectory(prefix="w5e_term_") as td:
        td_p = pathlib.Path(td)
        tv_ok = np.array(
            [True, True, True, True, True, True, False, False, False, False], dtype=np.bool_
        )
        rec_t = w5e.build_active_csr_v15b_slab_5e(
            out_path=td_p / "term_ok.v15b",
            market="US",
            era="DS2",
            breadth=10,
            day_int=ep_dev_end,
            row_ptr=np.array([0, 2, 4, 6, 8, 10], dtype=np.int64),
            col_idx=np.tile(np.array([0, 1], dtype=np.int32), 5),
            asset_ids=np.tile(np.array([1, 2], dtype=np.int64), 5),
            fm8_partition_ids=np.full(10, 17, dtype=np.int64),
            prices=np.ones((10, 16), dtype=np.float32),
            channel_a_features=np.ones((10, 15), dtype=np.float32),
            channel_b_features=np.ones((10, 12), dtype=np.float32),
            channel_c_features=np.ones((10, 5), dtype=np.float32),
            adv_usd=np.ones(10, dtype=np.float32),
            realized_vol=np.full(10, 0.02, dtype=np.float32),
            modality_mask=np.ones((10, 5), dtype=np.float32),
            target_returns=np.zeros(10, dtype=np.float32),
            target_valid_mask=tv_ok,
            mat_day_h4_0=mat_d,
            actual_train_end_day=17149,
        )
        assert rec_t.zero_ulp_roundtrip and rec_t.n_sessions == 5
        # Active target on terminal clamped sentinel STILL fails closed!
        tv_bad = tv_ok.copy()
        tv_bad[-1] = True
        with pytest.raises(w5e.Wave5ESealError, match="INVALID_H_O2O_MATURITY_DAY"):
            w5e.build_active_csr_v15b_slab_5e(
                out_path=td_p / "term_bad.v15b",
                market="US",
                era="DS2",
                breadth=10,
                day_int=ep_dev_end,
                row_ptr=np.array([0, 2, 4, 6, 8, 10], dtype=np.int64),
                col_idx=np.tile(np.array([0, 1], dtype=np.int32), 5),
                asset_ids=np.tile(np.array([1, 2], dtype=np.int64), 5),
                fm8_partition_ids=np.full(10, 17, dtype=np.int64),
                prices=np.ones((10, 16), dtype=np.float32),
                channel_a_features=np.ones((10, 15), dtype=np.float32),
                channel_b_features=np.ones((10, 12), dtype=np.float32),
                channel_c_features=np.ones((10, 5), dtype=np.float32),
                adv_usd=np.ones(10, dtype=np.float32),
                realized_vol=np.full(10, 0.02, dtype=np.float32),
                modality_mask=np.ones((10, 5), dtype=np.float32),
                target_returns=np.zeros(10, dtype=np.float32),
                target_valid_mask=tv_bad,
                mat_day_h4_0=mat_d,
                actual_train_end_day=17149,
            )

    # 2. Hardened CN PIT FX guards (reject EVAL >18627, fx=1.0 raw CNY, lag >10d) + dollar_vol USD!
    ep_fx = np.array([17000, 17001, 17002], dtype=np.int64)
    adv_cny = np.full((3, 2), 70_000_000.0, dtype=np.float64)
    with pytest.raises(w5e.Wave5ESealError, match="EVAL_OR_CAP_FX_BREACH"):
        w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=ep_fx,
            adv_cny=adv_cny,
            fx_avail_days=np.array([16999, 19000], dtype=np.int64),
            fx_cny_per_usd=np.array([6.8, 7.0], dtype=np.float64),
        )
    with pytest.raises(w5e.Wave5ESealError, match="UNPHYSICAL_CNY_FX_RATE"):
        w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=ep_fx,
            adv_cny=adv_cny,
            fx_avail_days=np.array([16999], dtype=np.int64),
            fx_cny_per_usd=np.array([1.0], dtype=np.float64),
        )
    with pytest.raises(w5e.Wave5ESealError, match="STALE_PIT_FX_BREACH"):
        w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=ep_fx,
            adv_cny=adv_cny,
            fx_avail_days=np.array([16985], dtype=np.int64),
            fx_cny_per_usd=np.array([6.8], dtype=np.float64),
        )
    p_cn = _make_panel(8, 3, start_day=17000, seed=1616)
    p_cn["dv"][:, :] = 35_000_000.0
    p_cn["op"][3, 1] = np.nan  # Active corrupt OHLC on CN quarantined cleanly!
    cn_res = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=p_cn["ep"],
        open_adj=p_cn["op"],
        high_adj=p_cn["hi"],
        low_adj=p_cn["lo"],
        close_adj=p_cn["cl"],
        adv_cny=p_cn["adv"],
        dollar_vol_cny=p_cn["dv"],
        active_mask=p_cn["act"],
        target_valid_mask=p_cn["tv"],
        target_y=p_cn["ty"],
        fx_avail_days=np.array([16999, 17004], dtype=np.int64),
        fx_cny_per_usd=np.array([7.0, 7.0], dtype=np.float64),
        tickers=["000001.SZ", "300001.SZ", "688001.SH"],
    )
    assert cn_res.dollar_vol_usd_true is not None
    assert math.isclose(float(cn_res.dollar_vol_usd_true[0, 0]), 5_000_000.0, rel_tol=1e-12)
    assert cn_res.active_mask is not None and not bool(cn_res.active_mask[3, 1])
    assert cn_res.receipt["corrupt_ohlc_quarantined"] == 1

    # 3. Default forbid_reserve_bridging=True + compact date & epoch-day firewall!
    with pytest.raises(w5e.Wave5ESealError, match="RESERVE_BRIDGING_BREACH"):
        w5e.validate_mode_a_epochs_5e(np.array([13148, 14610], dtype=np.int64))
    for bad_src in (
        "data/us_20240102.parquet",
        "data/cn_20210104.parquet",
        "data/res_20080915.parquet",
        "data/day_18628.parquet",
        "data/day19723.parquet",
        "data/epoch_13500.parquet",
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_wave5e_source_names((bad_src,))
    assert w5e.validate_wave5e_source_names(
        ("data/us_20161214.parquet", "data/day_17149.parquet", "data/day_18627.parquet")
    ) == ("data/us_20161214.parquet", "data/day_17149.parquet", "data/day_18627.parquet")

    # 4. DS1 CN causal 21d realized_vol rescue + strict 0-ULP prefix causality!
    rng = np.random.default_rng(2026)
    n_t_ds1, n_a_ds1 = 35, 4
    ep_ds1 = np.arange(9840, 9840 + n_t_ds1, dtype=np.int64)
    rp_ds1 = np.arange(0, (n_t_ds1 + 1) * n_a_ds1, n_a_ds1, dtype=np.int64)
    aids_ds1 = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), n_t_ds1)
    rets_ds1 = rng.normal(0.0, 0.03, size=n_t_ds1 * n_a_ds1)
    tv_ds1 = np.ones(n_t_ds1 * n_a_ds1, dtype=np.bool_)
    rv1, rec_rv = w5e.repair_ds1_cn_realized_vol_causal_fp64(
        session_epochs=ep_ds1,
        session_row_ptr=rp_ds1,
        asset_ids=aids_ds1,
        target_returns=rets_ds1,
        target_valid_mask=tv_ds1,
    )
    assert rec_rv["empirical_21d_rows"] > 0 and bool(np.all(np.isfinite(rv1)))
    # Mutating returns at t >= 19 (unmatured at t <= 20!) MUST leave rv[:21] 0-ULP identical!
    rets_mut = rets_ds1.copy()
    rets_mut[19 * n_a_ds1 :] *= 100.0
    rv2, _ = w5e.repair_ds1_cn_realized_vol_causal_fp64(
        session_epochs=ep_ds1,
        session_row_ptr=rp_ds1,
        asset_ids=aids_ds1,
        target_returns=rets_mut,
        target_valid_mask=tv_ds1,
    )
    assert np.array_equal(rv1[: 21 * n_a_ds1].view(np.uint64), rv2[: 21 * n_a_ds1].view(np.uint64))
    assert w5e.get_market_universe_cap_5e("US", era="DS1_1926_1999_MODE_A") == 26745
    assert w5e.get_market_universe_cap_5e("CN", era="DS1_1992_1999_MODE_A") == 923


# ---------------------------------------------------------------------------
# T17: LIVE Real Non-Stub Features, Truthful Modality, CAL 2017, Pre-Reserve, CRYPTO 10tf & DS1
# ---------------------------------------------------------------------------


def test_17_live_real_features_truthful_modality_cal2017_prereserve_crypto_10tf_and_ds1_v15b() -> (
    None
):
    us_ep_p = _SEALED_ROOT / "dataset_v14_complete/panels/US/session_epochs.npy"
    if not us_ep_p.exists():
        pytest.skip("Sealed Mode-A corpus not mounted in this environment")
    v15b_mod = w5e._import_v15b_module()

    with tempfile.TemporaryDirectory(prefix="w5e_slice3_live_") as td:
        td_p = pathlib.Path(td)

        # 1. US DS2 with pre-Reserve 2000-2005 + TRAIN + CAL 2017 + DEV + US ETF FM-8=22!
        rec_us, meta_us = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_full_slice.v15b",
            n_train_sessions=4,
            n_dev_sessions=4,
            n_cal_sessions=4,
            n_pre_reserve_sessions=4,
            include_cal_2017=True,
            include_pre_reserve_ds2=True,
            classify_us_etfs_fm8_22=True,
        )
        assert rec_us.aligned_64b and rec_us.zero_ulp_roundtrip
        assert meta_us["n_pre_reserve_sessions"] == 4 and meta_us["n_cal_2017_sessions"] == 4
        assert set(rec_us.fm8_codes_present) == {17, 22}
        with v15b_mod.V15BMmapSlab.open(
            rec_us.path, verify_payload_sha256=True, max_allowed_day=w5e.DEV_END_EPOCH_DAY
        ) as slab_u:
            ep_u = slab_u.array("day_int")
            assert not bool(np.any((ep_u >= 13149) & (ep_u <= 14609)))
            seg_u = slab_u.array("is_segment_start")
            assert bool(seg_u[0]) and bool(seg_u[4])  # Post-Reserve boundary marked!
            # Zero stub-zero channels: ALL 4 feature tensors have real live non-zero data!
            assert bool(np.any(slab_u.array("prices")[:, 4:] != 0.0))
            assert bool(np.any(slab_u.array("channel_a_features")[:, 2:] != 0.0))
            assert bool(np.any(slab_u.array("channel_b_features") != 0.0))
            assert bool(np.any(slab_u.array("channel_c_features") != 0.0))

        # 2. CRYPTO DS2: live non-zero channel_c (20 live TRAIN cols!) + aligned intraday_10tf_v2!
        rec_cry, meta_cry = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="CRYPTO",
            out_path=td_p / "cry_full_slice.v15b",
            n_train_sessions=4,
            n_dev_sessions=4,
            n_cal_sessions=4,
            include_cal_2017=True,
        )
        assert rec_cry.aligned_64b and rec_cry.zero_ulp_roundtrip
        assert meta_cry["n_cal_2017_sessions"] == 4
        assert len(meta_cry["live_channel_c_cols"]) == 5
        with v15b_mod.V15BMmapSlab.open(
            rec_cry.path, verify_payload_sha256=True, max_allowed_day=w5e.DEV_END_EPOCH_DAY
        ) as slab_c:
            cc_c = slab_c.array("channel_c_features")
            assert bool(np.any(cc_c != 0.0)), "CRYPTO channel_c MUST NOT be all-zero!"
            tf_f = slab_c.array("intraday_10tf_v2_features")
            tf_m = slab_c.array("intraday_10tf_v2_mask")
            mm_c = slab_c.array("modality_mask")
            assert tf_f.shape == (rec_cry.nnz_total, 96) and tf_f.dtype == np.float32
            assert tf_m.shape == (rec_cry.nnz_total, 6) and tf_m.dtype == np.uint8
            assert bool(np.any(tf_f != 0.0))
            # Truthful modality_mask[:, 4] matches aligned 10tf validity bit-for-bit!
            assert np.array_equal(mm_c[:, 4] > 0.5, np.any(tf_m > 0, axis=1))

        # 3. DS1_US (26,745 cap, FM-8 {17, 18}, id==0!) & DS1_CN (923 cap, real 21d RV rescue!)
        rec_d1_us, meta_d1_us = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="DS1_US",
            out_path=td_p / "ds1_us_slice.v15b",
            n_train_sessions=4,
            n_dev_sessions=4,
        )
        assert rec_d1_us.aligned_64b and rec_d1_us.zero_ulp_roundtrip
        assert rec_d1_us.breadth == 26745
        assert set(rec_d1_us.fm8_codes_present).issubset({17, 18})
        assert 18 in rec_d1_us.fm8_codes_present
        assert meta_d1_us["modality_coverage_means"][4] == 0.0  # Truthful pre-1m slot!

        rec_d1_cn, meta_d1_cn = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="DS1_CN",
            out_path=td_p / "ds1_cn_slice.v15b",
            n_train_sessions=4,
            n_dev_sessions=4,
        )
        assert rec_d1_cn.aligned_64b and rec_d1_cn.zero_ulp_roundtrip
        assert rec_d1_cn.breadth == 923 and rec_d1_cn.fm8_codes_present == (35,)
        assert meta_d1_cn["purifier_receipt"]["cn_realized_vol_rescued"] is True
        with v15b_mod.V15BMmapSlab.open(
            rec_d1_cn.path, verify_payload_sha256=True, max_allowed_day=w5e.DEV_END_EPOCH_DAY
        ) as slab_d1c:
            px_d1c = slab_d1c.array("prices")
            rv_d1c = slab_d1c.array("realized_vol")
            # Proves fabricated |prices[:, 5]|*0.02+0.01 (MAE=7.99e-10) is GONE!
            synth_mae = float(np.mean(np.abs(rv_d1c - (np.abs(px_d1c[:, 5]) * 0.02 + 0.01))))
            assert synth_mae > 1e-4
            assert float(np.mean(slab_d1c.array("modality_mask")[:, 4])) == 0.0


def test_18_r3_stale_close_shumway_43_of_43_and_hostile_firewall_matrix() -> None:
    """[R2-P1-1] & [R2-P1-3] regression: forward-halt stale_mask vs Shumway + 30-vector firewall."""
    # ------------------------------------------------------------------
    # 1. [R2-P1-1] Synthetic US: stale_mask forward-halt vs Shumway + corrupt bar separation
    # ------------------------------------------------------------------
    p = _make_panel(24, 6, start_day=16790, seed=181)
    dl = np.full((24, 6), np.nan, dtype=np.float64)

    # Col 1: genuine delisting at t_s=12 overlapping stale_close:
    # t_s-2=10 stays clean, t_s-1=11 masked, t_s=12 Shumway-settled!
    p["act"][13:, 1] = False
    dl[12, 1] = -0.55
    # Col 2: non-delisted stale_close at t_s=12 -> t_s-2=10 clean, (t_s-1, t_s)=(11, 12) False!
    # Col 3: hostile stray dlret=-0.30 on NON-exiting active stale_close bar
    # MUST stay False at (11, 12)!
    dl[12, 3] = -0.30
    # Col 4: price-corrupt 0x8610 glitch at t_s=12 + exit + dlret -> ALL 3 bars (10, 11, 12) False!
    p["qf"][12, 4] = np.uint16(1 << 4)
    p["act"][13:, 4] = False
    dl[12, 4] = -0.55

    stale_syn = [
        (int(p["ep"][12]), 1),
        (int(p["ep"][12]), 2),
        (int(p["ep"][12]), 3),
        (int(p["ep"][12]), 4),
    ]
    res = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        stale_close_pairs=stale_syn,
        delist_terminal_dlret=dl,
    )
    # Col 1: clean t_s-2=10 preserved, t_s-1=11 masked, t_s=12 Shumway-settled!
    assert bool(res.target_valid_mask[10, 1])
    assert not bool(res.target_valid_mask[11, 1])
    assert bool(res.target_valid_mask[12, 1])
    assert math.isfinite(float(res.target_y[12, 1])) and float(res.target_y[12, 1]) < -0.5
    assert res.receipt["shumway_terminal_settled"] == 1
    # Col 2: clean t_s-2=10 preserved, (11, 12) forward-halt masked & target_y zeroed!
    assert bool(res.target_valid_mask[10, 2])
    assert np.all(~res.target_valid_mask[11:13, 2])
    assert np.all(res.target_y[11:13, 2] == 0.0)
    # Col 3: non-exiting active stale bar MUST NOT be exempted by stray dlret!
    assert bool(res.target_valid_mask[10, 3])
    assert np.all(~res.target_valid_mask[11:13, 3])
    # Col 4: price-corrupt 0x8610 bar at t_s=12 masks ALL 3 bars (10, 11, 12) & never settles!
    assert np.all(~res.target_valid_mask[10:13, 4])

    # Exact 0-ULP prefix causality: mutating t >= 18 leaves t <= 15 bit-identical!
    op_fut = p["op"].copy()
    cl_fut = p["cl"].copy()
    op_fut[18:] *= 2.25
    cl_fut[18:] *= 2.25
    res_fut = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=op_fut,
        high_adj=p["hi"] * np.where(np.arange(24)[:, None] >= 18, 2.25, 1.0),
        low_adj=p["lo"] * np.where(np.arange(24)[:, None] >= 18, 2.25, 1.0),
        close_adj=cl_fut,
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        stale_close_pairs=stale_syn,
        delist_terminal_dlret=dl,
    )
    assert np.array_equal(res.target_valid_mask[:16], res_fut.target_valid_mask[:16])
    assert np.array_equal(res.target_y[:16], res_fut.target_y[:16])

    # Synthetic CN: stale_close preserves clean t_s-2=8 while masking forward-halt (9, 10)!
    p_cn = _make_panel(16, 4, start_day=18490, seed=182)
    res_cn = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=p_cn["ep"],
        open_adj=p_cn["op"],
        high_adj=p_cn["hi"],
        low_adj=p_cn["lo"],
        close_adj=p_cn["cl"],
        adv_cny=p_cn["adv"],
        active_mask=p_cn["act"],
        target_valid_mask=p_cn["tv"],
        target_y=p_cn["ty"],
        fx_avail_days=np.array([18488, 18495, 18502], dtype=np.int64),
        fx_cny_per_usd=np.array([7.0, 7.0, 7.0], dtype=np.float64),
        tickers=["000001.SZ", "300001.SZ", "688001.SH", "430047.BJ"],
        stale_close_pairs=[(int(p_cn["ep"][10]), 2)],
    )
    assert bool(res_cn.target_valid_mask[8, 2])
    assert np.all(~res_cn.target_valid_mask[9:11, 2])

    # ------------------------------------------------------------------
    # 2. [R2-P1-3] Full 30-vector hostile source firewall matrix + canonical Mode-A allowlist
    # ------------------------------------------------------------------
    hostile_sources = (
        "panel_2021.parquet",
        "panel_2022.parquet",
        "panel_2023.parquet",
        "us_2000_2023.parquet",
        "snap_202106.parquet",
        "snap_200706.parquet",
        "slice_18999.npy",
        "slice_13500.npy",
        "blocks/CRYPTO/intraday_traj_v2",
        "data/20240102.parquet",
        "d20240102.parquet",
        "day_18628.parquet",
        "day19723.parquet",
        "intraday_traj_v2",
        "blocks/US/intraday_traj_v2",
        "intraday__traj__v2",
        "US/intraday_10tf_v2",
        "CN/intraday_10tf_v2",
        "blocks/US/intraday_10tf_v2",
        "blocks/CN/intraday_10tf_v2",
        "intraday_10tf_v2",
        "intraday__10tf_v2",
        "intraday10tf_v2",
        "mycrypto/intraday_10tf_v2",
        "mode_b/a.parquet",
        "scaler_train.json",
        "reserve_2006/a.parquet",
        "eval_holdout/a.parquet",
        "quantmind_csr/a.parquet",
        "finra_regsho/a.parquet",
    )
    for bad_src in hostile_sources:
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_wave5e_source_names((bad_src,))
    # Public source firewall has ZERO exemption for *_2023_derived_indices; DNF reader rejects
    # poisoned parent dirs & non-PIT macro files even when suffix matches!
    with pytest.raises(w5e.Wave5ESealError):
        w5e.validate_wave5e_source_names(
            (
                "v15_clean_data_layer/modeA_pre2024/derived_indices/"
                "us_continuous_1926_2023_derived_indices.parquet",
            )
        )
    with pytest.raises(w5e.Wave5ESealError):
        w5e.read_parquet_mode_a_dnf_5e(
            "/tmp/2022/v15_clean_data_layer/modeA_pre2024/derived_indices/"
            "us_continuous_1926_2023_derived_indices.parquet",
            day_col="session_epoch",
        )
    with pytest.raises(w5e.Wave5ESealError):
        w5e.read_parquet_mode_a_dnf_5e(
            "/tmp/us_2000_2023.parquet",
            day_col="session_epoch",
        )

    canonical_mode_a_sources = (
        "v15_clean_data_layer/modeA_pre2024/a.parquet",
        "blocks/CRYPTO/intraday_10tf_v2",
        "panels/US/2010_2020.parquet",
        "century_purified/US/chunk_00001.parquet",
        "slice_17149.npy",
        "slice_18627.npy",
        "data/test_2017_cal.parquet",
    )
    assert w5e.validate_wave5e_source_names(canonical_mode_a_sources) == canonical_mode_a_sources

    # ------------------------------------------------------------------
    # 3. [R2-P1-1] + [W2-P0-01] Live Sealed Mode-A US Delisting Verification:
    #    - 16790..16884: 3/3 truly terminal exits (`BARK`/`RENT`/`RJET`) settle 100% while all
    #      40/40 interior surviving-stock gaps are strictly rejected (`tv=False`, `0` fake dlret!)
    #    - 17459..17485 (2017-10-20..11-15): >=10 truly terminal exits overlapping `stale_close`
    #      settle 100%, preserving clean `t_s - 2` and masking `t_s - 1`!
    # ------------------------------------------------------------------
    p_us = _SEALED_ROOT / "dataset_v14_complete" / "panels" / "US"
    if _SEALED_ROOT.exists() and (p_us / "session_epochs.npy").exists():
        ep_all = np.asarray(np.load(p_us / "session_epochs.npy", mmap_mode="r"), dtype=np.int64)
        mm_act_all = np.load(p_us / "active_mask.npy", mmap_mode="r")
        panel_fad_ma = w5e.compute_mode_a_final_active_days_5e(
            ep_all, mm_act_all, max_allowed_day=w5e.DEV_END_EPOCH_DAY
        )
        idx = np.flatnonzero((ep_all >= 16790) & (ep_all <= 16884))
        ep_w = np.array(ep_all[idx], dtype=np.int64)
        ep_set = set(ep_w.tolist())
        day_to_row = {int(ep_w[i]): i for i in range(len(ep_w))}

        op_w = np.array(np.load(p_us / "open_adj.npy", mmap_mode="r")[idx], dtype=np.float64)
        hi_w = np.array(np.load(p_us / "high_adj.npy", mmap_mode="r")[idx], dtype=np.float64)
        lo_w = np.array(np.load(p_us / "low_adj.npy", mmap_mode="r")[idx], dtype=np.float64)
        cl_w = np.array(np.load(p_us / "close_adj.npy", mmap_mode="r")[idx], dtype=np.float64)
        vr_w = np.array(np.load(p_us / "vol_raw.npy", mmap_mode="r")[idx], dtype=np.float64)
        va_w = np.array(np.load(p_us / "vol_adj.npy", mmap_mode="r")[idx], dtype=np.float64)
        dv_w = np.array(np.load(p_us / "dollar_vol_raw.npy", mmap_mode="r")[idx], dtype=np.float64)
        adv_w = np.array(np.load(p_us / "adv_usd.npy", mmap_mode="r")[idx], dtype=np.float64)
        act_w = np.array(mm_act_all[idx], dtype=np.bool_)
        tv_w = np.array(np.load(p_us / "target_valid_mask.npy", mmap_mode="r")[idx], dtype=np.bool_)
        ty_w = np.array(np.load(p_us / "target_y.npy", mmap_mode="r")[idx], dtype=np.float64)
        qf_w = np.array(
            np.load(p_us / "quality_flags_u16.npy", mmap_mode="r")[idx], dtype=np.uint16
        )

        ov_dir = _SEALED_ROOT / "v15_clean_data_layer" / "full_dataset_overlays"
        t_st = w5e.read_parquet_mode_a_dnf_5e(
            ov_dir / "stale_close_quarantine_mask.parquet",
            day_col="decision_day_int",
            columns=["market", "legacy_asset_id", "quarantine_target_valid"],
            max_allowed_day=16884,
            min_allowed_day=16790,
        )
        stale_w = [
            (int(d_v), int(c_v))
            for m_v, d_v, c_v, q_v in zip(
                t_st["market"].to_pylist(),
                t_st["decision_day_int"].to_pylist(),
                t_st["legacy_asset_id"].to_pylist(),
                t_st["quarantine_target_valid"].to_pylist(),
                strict=True,
            )
            if m_v == "US" and bool(q_v) and int(d_v) in ep_set
        ]

        t_dl = w5e.read_parquet_mode_a_dnf_5e(
            ov_dir / "delisting_quarantine_overlay.parquet",
            day_col="last_traded_date",
            columns=["legacy_asset_id", "dlret_calibrated_prior"],
            max_allowed_day=16884,
            min_allowed_day=16790,
            is_iso_date_str=True,
        )
        dl_w = np.full(ty_w.shape, np.nan, dtype=np.float64)
        term_rc_w: list[tuple[int, int]] = []
        inter_rc_w: list[tuple[int, int]] = []
        for ds_i, aid_i, rv_i in zip(
            t_dl["last_traded_date"].to_pylist(),
            t_dl["legacy_asset_id"].to_pylist(),
            t_dl["dlret_calibrated_prior"].to_pylist(),
            strict=True,
        ):
            if ds_i is None or aid_i is None or rv_i is None:
                continue
            d_i = w5e.iso_date_to_epoch_day(str(ds_i))
            c_i = int(aid_i)
            rv_f = float(rv_i)
            if (
                d_i in day_to_row
                and 0 <= c_i < act_w.shape[1]
                and bool(act_w[day_to_row[d_i], c_i])
                and math.isfinite(rv_f)
                and -1.0 < rv_f <= 5.0
            ):
                r_i = day_to_row[d_i]
                dl_w[r_i, c_i] = rv_f
                if int(panel_fad_ma[c_i]) == d_i:
                    term_rc_w.append((r_i, c_i))
                else:
                    inter_rc_w.append((r_i, c_i))

        assert int(np.sum(np.isfinite(dl_w))) == 43
        assert len(term_rc_w) == 3 and len(inter_rc_w) == 40
        res_real = w5e.apply_us_ds2_surgical_purification_fp64(
            session_epochs=ep_w,
            open_adj=op_w,
            high_adj=hi_w,
            low_adj=lo_w,
            close_adj=cl_w,
            vol_raw=vr_w,
            vol_adj=va_w,
            dollar_vol_raw=dv_w,
            adv_usd=adv_w,
            active_mask=act_w,
            target_valid_mask=tv_w,
            target_y=ty_w,
            quality_flags_u16=qf_w,
            stale_close_pairs=stale_w,
            delist_terminal_dlret=dl_w,
            panel_final_active_day=panel_fad_ma,
        )
        assert res_real.receipt["shumway_terminal_settled"] == 3
        assert res_real.receipt["shumway_interior_gap_rejected"] == 40
        assert int(np.sum(res_real.target_valid_mask & np.isfinite(dl_w))) == 3
        for r_i, c_i in term_rc_w:
            assert bool(res_real.target_valid_mask[r_i, c_i])
            assert math.isfinite(float(res_real.target_y[r_i, c_i]))
        for r_i, c_i in inter_rc_w:
            assert not bool(res_real.target_valid_mask[r_i, c_i])
            assert float(res_real.target_y[r_i, c_i]) == 0.0

        # Live 2017-10-20..2017-11-15: truly terminal exits overlapping `stale_close` settle 100%!
        idx_17 = np.flatnonzero((ep_all >= 17459) & (ep_all <= 17485))
        ep_17 = np.array(ep_all[idx_17], dtype=np.int64)
        ep17_set = set(ep_17.tolist())
        d2r_17 = {int(ep_17[i]): i for i in range(len(ep_17))}
        act_17 = np.array(mm_act_all[idx_17], dtype=np.bool_)
        qf_17 = np.array(
            np.load(p_us / "quality_flags_u16.npy", mmap_mode="r")[idx_17], dtype=np.uint16
        )
        t_st17 = w5e.read_parquet_mode_a_dnf_5e(
            ov_dir / "stale_close_quarantine_mask.parquet",
            day_col="decision_day_int",
            columns=["market", "legacy_asset_id", "quarantine_target_valid"],
            max_allowed_day=17485,
            min_allowed_day=17459,
        )
        stale_17 = [
            (int(d_v), int(c_v))
            for m_v, d_v, c_v, q_v in zip(
                t_st17["market"].to_pylist(),
                t_st17["decision_day_int"].to_pylist(),
                t_st17["legacy_asset_id"].to_pylist(),
                t_st17["quarantine_target_valid"].to_pylist(),
                strict=True,
            )
            if m_v == "US" and bool(q_v) and int(d_v) in ep17_set
        ]
        stale_17_set = set(stale_17)
        t_dl17 = w5e.read_parquet_mode_a_dnf_5e(
            ov_dir / "delisting_quarantine_overlay.parquet",
            day_col="last_traded_date",
            columns=["legacy_asset_id", "dlret_calibrated_prior"],
            max_allowed_day=17485,
            min_allowed_day=17459,
            is_iso_date_str=True,
        )
        dl_17 = np.full(act_17.shape, np.nan, dtype=np.float64)
        term_ov_17: list[tuple[int, int]] = []
        for ds_i, aid_i, rv_i in zip(
            t_dl17["last_traded_date"].to_pylist(),
            t_dl17["legacy_asset_id"].to_pylist(),
            t_dl17["dlret_calibrated_prior"].to_pylist(),
            strict=True,
        ):
            if ds_i is None or aid_i is None or rv_i is None:
                continue
            d_i = w5e.iso_date_to_epoch_day(str(ds_i))
            c_i = int(aid_i)
            rv_f = float(rv_i)
            if (
                d_i in d2r_17
                and 0 <= c_i < act_17.shape[1]
                and bool(act_17[d2r_17[d_i], c_i])
                and math.isfinite(rv_f)
                and -1.0 < rv_f <= 5.0
            ):
                r_i = d2r_17[d_i]
                dl_17[r_i, c_i] = rv_f
                if int(panel_fad_ma[c_i]) == d_i and (d_i, c_i) in stale_17_set:
                    term_ov_17.append((r_i, c_i))
        assert len(term_ov_17) >= 10
        res_17 = w5e.apply_us_ds2_surgical_purification_fp64(
            session_epochs=ep_17,
            open_adj=np.array(
                np.load(p_us / "open_adj.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            high_adj=np.array(
                np.load(p_us / "high_adj.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            low_adj=np.array(
                np.load(p_us / "low_adj.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            close_adj=np.array(
                np.load(p_us / "close_adj.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            vol_raw=np.array(
                np.load(p_us / "vol_raw.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            vol_adj=np.array(
                np.load(p_us / "vol_adj.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            dollar_vol_raw=np.array(
                np.load(p_us / "dollar_vol_raw.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            adv_usd=np.array(
                np.load(p_us / "adv_usd.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            active_mask=act_17,
            target_valid_mask=np.array(
                np.load(p_us / "target_valid_mask.npy", mmap_mode="r")[idx_17], dtype=np.bool_
            ),
            target_y=np.array(
                np.load(p_us / "target_y.npy", mmap_mode="r")[idx_17], dtype=np.float64
            ),
            quality_flags_u16=qf_17,
            stale_close_pairs=stale_17,
            delist_terminal_dlret=dl_17,
            panel_final_active_day=panel_fad_ma,
        )
        for r_i, c_i in term_ov_17:
            assert bool(res_17.target_valid_mask[r_i, c_i])
            assert math.isfinite(float(res_17.target_y[r_i, c_i]))
            assert not bool(res_17.target_valid_mask[r_i - 1, c_i])
            if (
                r_i >= 2
                and bool(np.all(act_17[r_i - 2 : r_i + 1, c_i]))
                and not bool(
                    np.any(
                        (qf_17[r_i - 2 : r_i + 1, c_i] & np.uint16(w5e.US_VENDOR_GLITCH_SCRUB_MASK))
                        != 0
                    )
                )
            ):
                assert bool(res_17.target_valid_mask[r_i - 2, c_i])


def test_19_r3_1926_ds1_canonical_bcast_alignment_and_prealloc_memory_safety() -> None:
    """[1926-P0-04] & [1926-P1-04] regression: canonical broadcast_cols scatter + bounded RAM."""
    import json as _json

    # ------------------------------------------------------------------
    # 1. Direct unit & fail-closed checks on DS1 canonical reconstructors
    # ------------------------------------------------------------------
    km_c0 = {"asset_cols": [], "broadcast_cols": [0, 1, 10, 11], "width": 18, "dtype": "<f4"}
    km_c1 = {
        "asset_cols": [],
        "broadcast_cols": [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11],
        "width": 18,
        "dtype": "<f4",
    }
    km_c2 = {"asset_cols": [], "broadcast_cols": list(range(12)), "width": 18, "dtype": "<f4"}

    bc0 = np.array([-1.25, 0.85, -0.20, -0.01], dtype=np.float32)
    c0_full, p0_full = w5e.reconstruct_ds1_bcast_session_row_fp64(
        bc0, key_meta=km_c0, key_name="macro"
    )
    assert c0_full.shape == (18,) and p0_full.shape == (18,)
    assert math.isclose(float(c0_full[0]), -1.25, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(float(c0_full[1]), 0.85, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(float(c0_full[10]), -0.20, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(float(c0_full[11]), -0.01, rel_tol=0.0, abs_tol=1e-6)
    assert bool(np.all(np.isnan(c0_full[2:10]))) and bool(np.all(~p0_full[2:10]))
    assert bool(np.all(np.isnan(c0_full[12:]))) and bool(np.all(~p0_full[12:]))

    c0_4, p0_4 = w5e.reconstruct_ds1_bcast_session_row_fp64(
        bc0, key_meta=km_c0, key_name="macro", target_cols=(0, 1, 2, 3)
    )
    assert list(p0_4.tolist()) == [True, True, False, False]
    assert math.isnan(float(c0_4[2])) and math.isnan(float(c0_4[3]))

    # high_snr_context canonical reconstruction: absent col 4 MUST stay NaN (never shift col 5!)
    km_hs_missing4 = {
        "asset_cols": [5, 6, 7],
        "broadcast_cols": [0, 1],
        "width": 8,
        "dtype": "<f4",
    }
    hs_out, hs_pres = w5e.reconstruct_ds1_canonical_key_slice_fp64(
        np.array([[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]], dtype=np.float32),
        key_meta=km_hs_missing4,
        bcast_row=np.array([1.5, -2.5], dtype=np.float32),
        key_name="high_snr_context",
        target_cols=(0, 1, 2, 4, 5),
    )
    assert list(hs_pres.tolist()) == [True, True, False, False, True]
    assert bool(np.all(np.isnan(hs_out[:, 2]))) and bool(np.all(np.isnan(hs_out[:, 3])))
    assert np.allclose(hs_out[:, 4], [9.0, 6.0])

    # Fail-closed checks: width mismatch, overlapping cols, float16, MaskedArray
    with pytest.raises(w5e.Wave5EContractError):
        w5e.reconstruct_ds1_bcast_session_row_fp64(
            np.array([1.0, 2.0], dtype=np.float32), key_meta=km_c0, key_name="macro"
        )
    with pytest.raises(w5e.Wave5EContractError):
        w5e.reconstruct_ds1_canonical_key_slice_fp64(
            np.zeros((2, 1), dtype=np.float32),
            key_meta={"asset_cols": [0], "broadcast_cols": [0], "width": 4},
            bcast_row=np.zeros(1, dtype=np.float32),
        )
    with pytest.raises(w5e.Wave5EPrecisionError):
        w5e.reconstruct_ds1_bcast_session_row_fp64(
            np.zeros(4, dtype=np.float16), key_meta=km_c0, key_name="macro"
        )
    with pytest.raises(w5e.Wave5ESealError):
        w5e.reconstruct_ds1_bcast_session_row_fp64(
            np.ma.array(bc0, mask=[False, False, False, False]),
            key_meta=km_c0,
            key_name="macro",
        )

    # [1926-P1-04] Zero-copy _safe_fp32 on contiguous all-finite float32 + NaN fail-closed!
    a32 = np.ones((64, 16), dtype=np.float32)
    assert w5e._safe_fp32(a32, "zcopy_ok", require_finite=True) is a32
    a32_nan = a32.copy()
    a32_nan[17, 3] = np.float32(np.nan)
    with pytest.raises(w5e.Wave5EContractError, match="NON_FINITE_GPU_NEURAL_ARRAY"):
        w5e._safe_fp32(a32_nan, "zcopy_nan", require_finite=True)

    # ------------------------------------------------------------------
    # 2. Synthetic 3-chunk century_purified/US fixture spanning all 3 macro layouts
    # ------------------------------------------------------------------
    v15b_mod = w5e._import_v15b_module()
    with tempfile.TemporaryDirectory(prefix="w5e_ds1_3layout_") as td:
        root_s = pathlib.Path(td)
        ds1_u = root_s / "century_purified" / "US"
        ds1_u.mkdir(parents=True)
        n_a_s = 3
        aids_day = np.array([0, 10, 15400], dtype=np.int64)
        chunk_specs = [
            (0, [-15890, -15889, -15888], km_c0, [0, 1], True),
            (1, [-1, 1, 2], km_c1, [0, 1, 2, 3], False),
            (2, [9864, 9865, 9866], km_c2, [0, 1, 2, 3], False),
        ]
        manifest_chunks: list[dict[str, object]] = []
        manifest_sessions: list[list[int]] = []
        expected_cb4_by_day: dict[int, list[float]] = {}
        expected_hs4_by_day: dict[int, list[float]] = {}
        for cid, days_c, km_m, hs_bcols, use_tv_bcast in chunk_specs:
            chd = ds1_u / f"chunk_{cid:05d}"
            chd.mkdir(parents=True)
            n_s_c = len(days_c)
            n_r_c = n_s_c * n_a_s
            np.save(chd / "asset_ids.npy", np.tile(aids_day, n_s_c))
            np.save(chd / "prices.npy", np.full((n_r_c, 7), 0.25 + 0.1 * cid, dtype=np.float32))
            np.save(chd / "physics_v4.npy", np.full((n_r_c, 7), 0.05, dtype=np.float32))
            np.save(chd / "exposures.npy", np.full((n_r_c, 4), 0.10, dtype=np.float32))
            np.save(chd / "realized_vol.npy", np.full((n_r_c, 1), 0.02, dtype=np.float32))
            np.save(chd / "target_returns.npy", np.full((n_r_c, 1), 0.01, dtype=np.float32))
            np.save(chd / "adv_usd.npy", np.empty((n_r_c, 0), dtype=np.float32))
            np.save(chd / "adv_usd__bcast.npy", np.full((n_s_c, 1), 1.0e7, dtype=np.float32))
            if use_tv_bcast:
                np.save(chd / "target_valid_mask.npy", np.empty((n_r_c, 0), dtype=np.bool_))
                np.save(chd / "target_valid_mask__bcast.npy", np.ones((n_s_c, 1), dtype=np.bool_))
            else:
                np.save(chd / "target_valid_mask.npy", np.ones((n_r_c, 1), dtype=np.bool_))

            bcols_m = km_m["broadcast_cols"]
            mac_bc = np.zeros((n_s_c, len(bcols_m)), dtype=np.float32)
            hs_bc = np.zeros((n_s_c, len(hs_bcols)), dtype=np.float32)
            hs_raw = np.zeros((n_r_c, 4), dtype=np.float32)
            for s_i, d_val in enumerate(days_c):
                if cid == 0:
                    # cols [0, 1, 10, 11]: put huge distinctive sentinels in cols 10 & 11!
                    mac_bc[s_i] = np.array([1.25 + s_i, -0.75, 99.5, -88.5], dtype=np.float32)
                    expected_cb4_by_day[d_val] = [float(np.float32(1.25 + s_i)), -0.75, 0.0, 0.0]
                    hs_bc[s_i] = mac_bc[s_i, :2]
                else:
                    row_vals = np.arange(len(bcols_m), dtype=np.float32) * 0.25 + (cid * 10 + s_i)
                    mac_bc[s_i] = row_vals
                    expected_cb4_by_day[d_val] = [float(x) for x in row_vals[:4].tolist()]
                    hs_bc[s_i] = row_vals[:4]
                st_r, en_r = s_i * n_a_s, (s_i + 1) * n_a_s
                hs_c4 = np.array([0.5 + cid + 0.01 * s_i, 0.6 + cid, 0.7 + cid], dtype=np.float32)
                hs_raw[st_r:en_r, 0] = hs_c4
                expected_hs4_by_day[d_val] = [float(x) for x in hs_c4.tolist()]
                manifest_sessions.append([cid, st_r, en_r, d_val])

            np.save(chd / "macro.npy", np.empty((n_r_c, 0), dtype=np.float32))
            np.save(chd / "macro__bcast.npy", mac_bc)
            np.save(chd / "high_snr_context.npy", hs_raw)
            np.save(chd / "high_snr_context__bcast.npy", hs_bc)
            manifest_chunks.append(
                {
                    "dir": f"chunk_{cid:05d}",
                    "keys": {
                        "prices": {"support": [0, 1, 2, 3, 4, 5, 6], "width": 24, "dtype": "<f4"},
                        "physics_v4": {
                            "asset_cols": [0, 1, 2, 3, 4, 5, 6],
                            "broadcast_cols": [],
                            "width": 253,
                            "dtype": "<f4",
                        },
                        "adv_usd": {
                            "asset_cols": [],
                            "broadcast_cols": [0],
                            "width": 1,
                            "dtype": "<f4",
                        },
                        "exposures": {"support": "all", "width": 4, "dtype": "<f4"},
                        "macro": km_m,
                        "high_snr_context": {
                            "asset_cols": [4, 5, 6, 7],
                            "broadcast_cols": hs_bcols,
                            "width": 8,
                            "dtype": "<f4",
                        },
                    },
                }
            )
        (ds1_u / "manifest.json").write_text(
            _json.dumps(
                {"chunks": manifest_chunks, "sessions": manifest_sessions}, allow_nan=False
            ),
            encoding="utf-8",
        )
        out_syn = root_s / "ds1_syn_3layout.v15b"
        rec_syn, meta_syn = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=root_s,
            market="DS1_US",
            out_path=out_syn,
            full_mode_a=True,
        )
        assert rec_syn.aligned_64b and rec_syn.zero_ulp_roundtrip
        assert meta_syn["ds1_macro_era_absent_sessions"] == 3
        assert len(meta_syn["ds1_macro_bcast_layouts_seen"]) == 3
        with v15b_mod.V15BMmapSlab.open(
            out_syn, verify_payload_sha256=True, max_allowed_day=w5e.DEV_END_EPOCH_DAY
        ) as slab_s:
            ep_s = slab_s.array("day_int")
            rp_s = slab_s.array("row_ptr")
            cb_s = slab_s.array("channel_b_features")
            cc_s = slab_s.array("channel_c_features")
            for s_idx in range(ep_s.size):
                d_v = int(ep_s[s_idx])
                r0_s, r1_s = int(rp_s[s_idx]), int(rp_s[s_idx + 1])
                exp4 = np.array(expected_cb4_by_day[d_v], dtype=np.float32)
                for rr in range(r0_s, r1_s):
                    assert np.array_equal(cb_s[rr, :4], exp4)
                assert np.array_equal(
                    cc_s[r0_s:r1_s, 4], np.array(expected_hs4_by_day[d_v], dtype=np.float32)
                )

    # ------------------------------------------------------------------
    # 3. Live Sealed `century_purified/US` chunk_00003 -> chunk_00004 -> chunk_00033
    # ------------------------------------------------------------------
    ds1_live = _SEALED_ROOT / "century_purified" / "US"
    if _SEALED_ROOT.exists() and (ds1_live / "manifest.json").exists():
        man_l = _json.loads((ds1_live / "manifest.json").read_text(encoding="utf-8"))
        sess_l = man_l["sessions"]
        chunks_l = man_l["chunks"]
        idx_c4 = next(i for i, s in enumerate(sess_l) if int(s[0]) == 4)
        idx_c33 = next(i for i, s in enumerate(sess_l) if int(s[0]) == 33)

        # Direct memmap reconstruction check across all 3 real disk layouts
        bc_c3_last = np.load(ds1_live / "chunk_00003/macro__bcast.npy", mmap_mode="r")[-1]
        bc_c4_first = np.load(ds1_live / "chunk_00004/macro__bcast.npy", mmap_mode="r")[0]
        bc_c33_first = np.load(ds1_live / "chunk_00033/macro__bcast.npy", mmap_mode="r")[0]
        m3, p3 = w5e.reconstruct_ds1_bcast_session_row_fp64(
            bc_c3_last, key_meta=chunks_l[3]["keys"]["macro"], key_name="macro"
        )
        m4, p4 = w5e.reconstruct_ds1_bcast_session_row_fp64(
            bc_c4_first, key_meta=chunks_l[4]["keys"]["macro"], key_name="macro"
        )
        m33, p33 = w5e.reconstruct_ds1_bcast_session_row_fp64(
            bc_c33_first, key_meta=chunks_l[33]["keys"]["macro"], key_name="macro"
        )
        assert list(p3[:4].tolist()) == [True, True, False, False]
        assert bool(np.all(np.isnan(m3[2:10]))) and bool(p3[10]) and bool(p3[11])
        assert list(p4[:4].tolist()) == [True, True, True, True] and (not bool(p4[9]))
        assert bool(np.all(p33[:12]))

        # Live .v15b slab straddling chunk_00003 -> chunk_00004 AND chunk_00032 -> chunk_00033!
        with tempfile.TemporaryDirectory(prefix="w5e_ds1_live_bcast_") as td_l:
            out_34 = pathlib.Path(td_l) / "live_c3_c4.v15b"
            rec_34, meta_34 = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="DS1_US",
                out_path=out_34,
                n_train_sessions=4,
                n_dev_sessions=4,
                ds1_session_start_idx=idx_c4 - 4,
            )
            assert rec_34.aligned_64b and rec_34.zero_ulp_roundtrip
            assert meta_34["ds1_macro_era_absent_sessions"] == 4
            with v15b_mod.V15BMmapSlab.open(
                out_34, verify_payload_sha256=True, max_allowed_day=w5e.DEV_END_EPOCH_DAY
            ) as slab_34:
                rp_34 = slab_34.array("row_ptr")
                cb_34 = slab_34.array("channel_b_features")
                r_c3 = int(rp_34[3])
                r_c4 = int(rp_34[4])
                bc3_f32 = np.asarray(bc_c3_last, dtype=np.float32)
                bc4_f32 = np.asarray(bc_c4_first, dtype=np.float32)
                assert np.array_equal(cb_34[r_c3, :2], bc3_f32[:2])
                assert np.array_equal(cb_34[r_c3, 2:4], np.zeros(2, dtype=np.float32))
                assert not np.array_equal(cb_34[r_c3, 2:4], bc3_f32[2:4])
                assert np.array_equal(cb_34[r_c4, :4], bc4_f32[:4])

            out_3233 = pathlib.Path(td_l) / "live_c32_c33.v15b"
            rec_3233, meta_3233 = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="DS1_US",
                out_path=out_3233,
                n_train_sessions=4,
                n_dev_sessions=4,
                ds1_session_start_idx=idx_c33 - 4,
            )
            assert rec_3233.aligned_64b and rec_3233.zero_ulp_roundtrip
            assert meta_3233["ds1_macro_era_absent_sessions"] == 0
            with v15b_mod.V15BMmapSlab.open(
                out_3233, verify_payload_sha256=True, max_allowed_day=w5e.DEV_END_EPOCH_DAY
            ) as slab_3233:
                rp_3233 = slab_3233.array("row_ptr")
                cb_3233 = slab_3233.array("channel_b_features")
                r_c33 = int(rp_3233[4])
                assert np.array_equal(
                    cb_3233[r_c33, :4], np.asarray(bc_c33_first, dtype=np.float32)[:4]
                )


def test_20_r3_duckdb_data_bugs_01_to_04_synthetic_and_live_closures() -> None:
    """[DATA-BUG-01..04] regression: DS1 US RV, 0x0800/10x US spikes, CN 2015 halts & Y2K seam."""
    # ------------------------------------------------------------------
    # 1. [DATA-BUG-01] DS1 US causal 21d RV rescue with strict FM-8=18 vs FM-8=17 isolation!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(202601)
    n_t_d, n_a_d = 32, 6
    ep_d = np.arange(5000, 5000 + n_t_d, dtype=np.int64)
    rp_d = np.arange(0, (n_t_d + 1) * n_a_d, n_a_d, dtype=np.int64)
    # 3 FM-8=17 single stocks (high vol 0.05) + 3 FM-8=18 CRSP portfolios (low vol 0.01)
    aids_day = np.array([0, 10, 20, 15400, 15401, 15402], dtype=np.int64)
    aids_d = np.tile(aids_day, n_t_d)
    rets_2d = np.column_stack(
        [
            rng.normal(0.0, 0.05, size=(n_t_d, 3)),
            rng.normal(0.0, 0.01, size=(n_t_d, 3)),
        ]
    )
    tv_2d = np.ones((n_t_d, n_a_d), dtype=np.bool_)
    # Keep col 2 (FM-8=17) & col 5 (FM-8=18) unmatured until day 25 to test per-FM-8 CS median!
    tv_2d[:25, 2] = False
    tv_2d[:25, 5] = False
    raw_fab_rv = np.full(n_t_d * n_a_d, 0.01, dtype=np.float64)
    res_d1u = w5e.apply_ds1_century_surgical_purification_fp64(
        market="US",
        session_epochs=ep_d,
        session_row_ptr=rp_d,
        asset_ids=aids_d,
        raw_target_valid_mask=tv_2d.reshape(-1),
        target_returns=rets_2d.reshape(-1),
        raw_realized_vol=raw_fab_rv,
    )
    assert res_d1u.receipt["us_realized_vol_rescued"] is True
    assert res_d1u.receipt["ds1_realized_vol_rescued"] is True
    assert res_d1u.realized_vol_repaired is not None
    rv_2d = res_d1u.realized_vol_repaired.reshape(n_t_d, n_a_d)
    assert bool(np.all(np.isfinite(rv_2d)))
    # At day 20, IPO col 2 (FM-8=17) MUST get FM-8=17 median (~0.05), NOT FM-8=18 (~0.01)!
    assert float(rv_2d[20, 2]) > 0.025
    assert float(rv_2d[20, 5]) < 0.020
    # 0-ULP prefix causality: mutating t >= 18 leaves rv[:20] bit-identical!
    rets_mut = rets_2d.copy()
    rets_mut[18:] *= 50.0
    rv_m1, _ = w5e.repair_ds1_realized_vol_causal_fp64(
        session_epochs=ep_d,
        session_row_ptr=rp_d,
        asset_ids=aids_d,
        target_returns=rets_2d.reshape(-1),
        target_valid_mask=tv_2d.reshape(-1),
        fm8_partition_ids=res_d1u.fm8_partition_ids,
    )
    rv_m2, _ = w5e.repair_ds1_realized_vol_causal_fp64(
        session_epochs=ep_d,
        session_row_ptr=rp_d,
        asset_ids=aids_d,
        target_returns=rets_mut.reshape(-1),
        target_valid_mask=tv_2d.reshape(-1),
        fm8_partition_ids=res_d1u.fm8_partition_ids,
    )
    assert np.array_equal(rv_m1[: 20 * n_a_d].view(np.uint64), rv_m2[: 20 * n_a_d].view(np.uint64))

    # ------------------------------------------------------------------
    # 2. [DATA-BUG-02] Synthetic 0x0800 rev-split + 10x-20x bracketed stub-open vs 0x1800/squeeze
    # ------------------------------------------------------------------
    p = _make_panel(24, 6, start_day=16000, seed=202)
    # Col 0: unadjusted 0x0800-only +20x overnight reverse split at t=12
    p["op"][12:, 0] *= 20.0
    p["hi"][12:, 0] *= 20.0
    p["lo"][12:, 0] *= 20.0
    p["cl"][12:, 0] *= 20.0
    p["qf"][12, 0] = np.uint16(0x0800)
    # Col 1: unflagged (qf=0) 13x isolated downward bracketed stub-open at t=12 (calm close!)
    p["cl"][12, 1] = p["cl"][11, 1] * 1.02
    p["op"][12, 1] = p["cl"][11, 1] / 13.0
    p["lo"][12, 1] = min(p["lo"][12, 1], p["op"][12, 1])
    p["hi"][12, 1] = max(p["hi"][12, 1], p["cl"][12, 1])
    # Col 2: genuine 0x1800 -90% bankruptcy crash at t=12 -> MUST BE PRESERVED!
    p["op"][12:, 2] *= 0.10
    p["hi"][12:, 2] *= 0.10
    p["lo"][12:, 2] *= 0.10
    p["cl"][12:, 2] *= 0.10
    p["qf"][12, 2] = np.uint16(0x1800)
    # Col 3: genuine 0x0800 intraday squeeze (opens flat 1.05x, closes 7x) -> MUST BE PRESERVED!
    p["op"][12, 3] = p["cl"][11, 3] * 1.05
    p["cl"][12, 3] = p["cl"][11, 3] * 7.0
    p["hi"][12, 3] = p["cl"][12, 3]
    p["lo"][12, 3] = p["op"][12, 3]
    p["qf"][12, 3] = np.uint16(0x0800)

    res_u = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
    )
    assert res_u.receipt["reverse_split_0x0800_quarantined"] >= 1
    assert res_u.receipt["stub_quote_open_quarantined"] >= 1
    # Col 0 (0x0800 rev-split) & Col 1 (13x stub-open): 3-bar masked, 0 active assets dropped!
    assert np.all(~res_u.target_valid_mask[10:13, 0]) and bool(res_u.active_mask[12, 0])
    assert np.all(~res_u.target_valid_mask[10:13, 1]) and bool(res_u.active_mask[12, 1])
    # Col 2 (0x1800 bankruptcy) & Col 3 (intraday squeeze): PRESERVED!
    assert bool(res_u.target_valid_mask[10, 2])
    assert bool(res_u.target_valid_mask[10, 3])

    # ------------------------------------------------------------------
    # 3. [DATA-BUG-03] CN July-2015 gradual multi-day halts NOT flagged; 1-day cliff & <0.30 flagged
    # ------------------------------------------------------------------
    ep_cn15 = np.arange(16610, 16632, dtype=np.int64)
    cnt_cn15 = np.full(ep_cn15.size, 2326, dtype=np.int64)
    cnt_cn15[13:18] = np.array([2019, 1467, 1341, 1397, 1751], dtype=np.int64)
    flg_cn15, _ = w5e.compute_causal_session_active_ratio_guard_5e(
        session_epochs=ep_cn15, active_counts=cnt_cn15
    )
    assert not bool(np.any(flg_cn15))
    # Severe < 0.30 collapse MUST still be flagged even after a prior dip!
    cnt_sev = cnt_cn15.copy()
    cnt_sev[16] = 500
    flg_sev, _ = w5e.compute_causal_session_active_ratio_guard_5e(
        session_epochs=ep_cn15, active_counts=cnt_sev
    )
    assert bool(flg_sev[16]) and np.array_equal(flg_cn15[:16], flg_sev[:16])

    # ------------------------------------------------------------------
    # 4. [DATA-BUG-04] Derived-indices Y2K seam guard + loo_dvw_count int64 + US 2000-01-03 repair
    # ------------------------------------------------------------------
    ep_seam = np.array([10955, 10956, 10959, 10960], dtype=np.int64)
    n_act_seam = np.array([9520, 9388, 0, 2145], dtype=np.int64)
    san_u, rec_su = w5e.sanitize_derived_indices_seam_5e(
        session_epochs=ep_seam,
        n_active=n_act_seam,
        cols={
            "mcclellan_osc": np.array([14.84, 31.19, 0.0, -28.36], dtype=np.float64),
            "mkt_ret_ew": np.array([0.004, 0.014, np.nan, -0.021], dtype=np.float64),
            "cs_dispersion": np.array([0.052, 0.053, np.nan, 0.052], dtype=np.float64),
            "cs_skew": np.array([0.99, 1.22, np.nan, 8.64], dtype=np.float64),
            "loo_dvw_count": np.array([np.nan, np.nan, 0.0, 2145.0], dtype=np.float64),
        },
        us_seam_2000_repair={
            "session_epoch": 10959,
            "after_cs_ret_mean": -0.009214,
            "after_cs_ret_std": 0.061423,
            "after_cs_ret_skew": 5.032922,
        },
    )
    assert rec_su["zero_active_seam_rows_guarded"] == 1
    assert rec_su["mcclellan_zero_resets_cured"] == 1
    assert rec_su["loo_dvw_count_normalized_int64"] is True
    assert math.isclose(float(san_u["mcclellan_osc"][2]), 31.19, abs_tol=1e-12)
    assert math.isclose(float(san_u["mkt_ret_ew"][2]), -0.009214, abs_tol=1e-12)
    assert math.isclose(float(san_u["cs_dispersion"][2]), 0.061423, abs_tol=1e-12)
    assert san_u["loo_dvw_count"].dtype == np.int64
    assert list(san_u["loo_dvw_count_valid"].tolist()) == [False, False, False, True]
    assert int(san_u["loo_dvw_count"][3]) == 2145
    # Fractional loo_dvw_count rejected fail-closed!
    with pytest.raises(w5e.Wave5EContractError):
        w5e.sanitize_derived_indices_seam_5e(
            session_epochs=ep_seam,
            n_active=n_act_seam,
            cols={"loo_dvw_count": np.array([np.nan, np.nan, 0.0, 2145.5], dtype=np.float64)},
        )

    # ------------------------------------------------------------------
    # 5. Live Sealed Mode-A Disk Verification Across All 4 Bugs
    # ------------------------------------------------------------------
    p_us = _SEALED_ROOT / "dataset_v14_complete" / "panels" / "US"
    p_cn = _SEALED_ROOT / "dataset_v14_complete" / "panels" / "CN"
    if _SEALED_ROOT.exists() and (p_us / "session_epochs.npy").exists():
        # Bug 01 live DS1_US: fabricated realized_vol CURED!
        v15b_mod = w5e._import_v15b_module()
        with tempfile.TemporaryDirectory(prefix="w5e_bug01_t20_") as td_b:
            out_u1 = pathlib.Path(td_b) / "ds1_us_t20.v15b"
            _, meta_u1 = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="DS1_US",
                out_path=out_u1,
                n_train_sessions=4,
                n_dev_sessions=4,
            )
            assert meta_u1["purifier_receipt"]["us_realized_vol_rescued"] is True
            with v15b_mod.V15BMmapSlab.open(
                out_u1, verify_payload_sha256=True, max_allowed_day=w5e.DEV_END_EPOCH_DAY
            ) as slab_u1:
                px_u1 = slab_u1.array("prices")
                rv_u1 = slab_u1.array("realized_vol")
                mae_u1 = float(np.mean(np.abs(rv_u1 - (np.abs(px_u1[:, 5]) * 0.02 + 0.01))))
                assert mae_u1 > 1e-4

        # Bug 02 live panels/US: NETE, TAM, TOMZ, USIO, EDIG quarantined; GTAT & VTL preserved!
        ep_us = np.asarray(np.load(p_us / "session_epochs.npy", mmap_mode="r"), dtype=np.int64)
        ep_to_r = {int(d): i for i, d in enumerate(ep_us.tolist())}
        for ref_iso, col_i, should_mask in (
            ("2012-10-03", 11079, True),  # NETE +67.2x 0x800 rev-split
            ("2013-04-18", 13897, True),  # TAM +66.0x 0x800 rev-split
            ("2012-07-30", 14171, True),  # TOMZ 15.3x qf=0 stub-open
            ("2011-03-18", 14521, True),  # USIO 13.8x qf=0 stub-open
            ("2002-02-07", 7070, True),  # EDIG 11.1x qf=0 stub-open
            ("2014-10-07", 8427, False),  # GTAT 0x1800 bankruptcy (PRESERVE!)
            ("2018-09-12", 14776, False),  # VTL 0x1800 bankruptcy (PRESERVE!)
        ):
            r_ref = ep_to_r[w5e.iso_date_to_epoch_day(ref_iso)]
            sl = slice(max(0, r_ref - 10), min(ep_us.size, r_ref + 5))
            cols_s = sorted({col_i, *range(24)})
            c_pos = cols_s.index(col_i)
            res_live = w5e.apply_us_ds2_surgical_purification_fp64(
                session_epochs=np.array(ep_us[sl], dtype=np.int64),
                open_adj=np.array(
                    np.load(p_us / "open_adj.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                high_adj=np.array(
                    np.load(p_us / "high_adj.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                low_adj=np.array(
                    np.load(p_us / "low_adj.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                close_adj=np.array(
                    np.load(p_us / "close_adj.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                vol_raw=np.array(
                    np.load(p_us / "vol_raw.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                vol_adj=np.array(
                    np.load(p_us / "vol_adj.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                dollar_vol_raw=np.array(
                    np.load(p_us / "dollar_vol_raw.npy", mmap_mode="r")[sl][:, cols_s],
                    dtype=np.float64,
                ),
                adv_usd=np.array(
                    np.load(p_us / "adv_usd.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                active_mask=np.array(
                    np.load(p_us / "active_mask.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.bool_
                ),
                target_valid_mask=np.array(
                    np.load(p_us / "target_valid_mask.npy", mmap_mode="r")[sl][:, cols_s],
                    dtype=np.bool_,
                ),
                target_y=np.array(
                    np.load(p_us / "target_y.npy", mmap_mode="r")[sl][:, cols_s], dtype=np.float64
                ),
                quality_flags_u16=np.array(
                    np.load(p_us / "quality_flags_u16.npy", mmap_mode="r")[sl][:, cols_s],
                    dtype=np.uint16,
                ),
            )
            loc_r = r_ref - sl.start
            assert bool(res_live.active_mask[loc_r, c_pos])
            if should_mask:
                assert not bool(res_live.target_valid_mask[loc_r - 2, c_pos])
            else:
                assert bool(res_live.target_valid_mask[loc_r - 2, c_pos])

        # Bug 03 live panels/CN 2015-07-08..10 (0 FPs) & panels/US 2019-08-23/09-17 (2/2 caught!)
        if (p_cn / "session_epochs.npy").exists():
            ep_cn = np.asarray(np.load(p_cn / "session_epochs.npy", mmap_mode="r"), dtype=np.int64)
            idx_c15 = np.flatnonzero((ep_cn >= 16585) & (ep_cn <= 16650))
            cnt_c15 = np.sum(
                np.load(p_cn / "active_mask.npy", mmap_mode="r")[idx_c15], axis=1, dtype=np.int64
            )
            flg_c15, _ = w5e.compute_causal_session_active_ratio_guard_5e(
                session_epochs=ep_cn[idx_c15], active_counts=cnt_c15
            )
            assert not bool(np.any(flg_c15))
        idx_u19 = np.flatnonzero((ep_us >= 18090) & (ep_us <= 18175))
        cnt_u19 = np.sum(
            np.load(p_us / "active_mask.npy", mmap_mode="r")[idx_u19], axis=1, dtype=np.int64
        )
        flg_u19, _ = w5e.compute_causal_session_active_ratio_guard_5e(
            session_epochs=ep_us[idx_u19], active_counts=cnt_u19
        )
        assert ep_us[idx_u19][flg_u19].tolist() == [18131, 18156]

        # Bug 04 live us_fm8_seam_repaired_2000_modeA.parquet + derived_indices seam
        seam_live = w5e.load_us_fm8_seam_repaired_2000_5e(_SEALED_ROOT)
        assert seam_live is not None and seam_live["session_epoch"] == 10959
        d_p = (
            _SEALED_ROOT
            / "v15_clean_data_layer/modeA_pre2024/derived_indices"
            / "us_continuous_1926_2023_derived_indices.parquet"
        )
        if d_p.exists():
            t_d = w5e.read_parquet_mode_a_dnf_5e(
                d_p,
                day_col="session_epoch",
                columns=[
                    "n_active",
                    "mkt_ret_ew",
                    "cs_dispersion",
                    "mcclellan_osc",
                    "loo_dvw_count",
                ],
                min_allowed_day=10954,
                max_allowed_day=10962,
            )
            ep_dl = np.asarray(t_d["session_epoch"].to_numpy(zero_copy_only=False), dtype=np.int64)
            san_dl, rec_dl = w5e.sanitize_derived_indices_seam_5e(
                session_epochs=ep_dl,
                n_active=np.asarray(t_d["n_active"].to_numpy(zero_copy_only=False), dtype=np.int64),
                cols={
                    k: np.asarray(t_d[k].to_numpy(zero_copy_only=False), dtype=np.float64)
                    for k in ("mkt_ret_ew", "cs_dispersion", "mcclellan_osc", "loo_dvw_count")
                },
                us_seam_2000_repair=seam_live,
            )
            zi_l = int(np.flatnonzero(ep_dl == 10959)[0])
            assert rec_dl["mcclellan_zero_resets_cured"] == 1
            assert float(san_dl["mcclellan_osc"][zi_l]) > 30.0
            assert math.isclose(
                float(san_dl["cs_dispersion"][zi_l]), seam_live["after_cs_ret_std"], abs_tol=1e-12
            )


# ---------------------------------------------------------------------------
# T21: #1913 Window-2 (`continuous_expanding`) + [W2-P0-01] + [W2-P0-03]
#      + [W2-P1-01] (6.0x Stub-Open) + [W2-P1-02] (GFC BRK-A DNF) + Wave 5D!
# ---------------------------------------------------------------------------


def test_21_w2_continuous_expanding_gfc_shumway_utc_fx_6x_stub_and_brka() -> None:
    """Permanent regression proving all 5 `#1913` Window-2 & GFC closures end-to-end."""
    pm_cont = w5e.PROTOCOL_MODE_CONTINUOUS_EXPANDING_5E
    pm_seal = w5e.PROTOCOL_MODE_RESERVE_SEALED_5E

    # ------------------------------------------------------------------
    # 1. Window-2 `protocol_mode` fail-closed contract & source firewall
    # ------------------------------------------------------------------
    for bad_pm in ("invalid_mode", "mode_b", "", None, True, 42):
        with pytest.raises(w5e.Wave5ESealError, match="INVALID_PROTOCOL_MODE"):
            w5e.validate_mode_a_epochs_5e(
                np.array([17000, 17001], dtype=np.int64), protocol_mode=bad_pm
            )
        with pytest.raises(w5e.Wave5ESealError, match="INVALID_PROTOCOL_MODE"):
            w5e.build_mode_a_dnf_filter_5e("day_int", protocol_mode=bad_pm)
        with pytest.raises(w5e.Wave5ESealError, match="INVALID_PROTOCOL_MODE"):
            w5e.Wave5EPurifierConfig(market="US", protocol_mode=bad_pm)

    # Continuous epochs [-16071..18627] incl. 2006-2009 pass under `continuous_expanding`
    # while STILL rejecting Reserve under default `mode_a_reserve_sealed`!
    ep_span = np.array([-16071, 13148, 13149, 14083, 14609, 14610, 18627], dtype=np.int64)
    assert np.array_equal(w5e.validate_mode_a_epochs_5e(ep_span, protocol_mode=pm_cont), ep_span)
    with pytest.raises(w5e.Wave5ESealError, match="RESERVE_2006_2009_SEAL_BREACH"):
        w5e.validate_mode_a_epochs_5e(ep_span, protocol_mode=pm_seal)

    # STILL 100% FAIL-CLOSED on < -16071, EVAL > 18627, and Mode B >= 19723 in Window 2!
    for bad_ep in (
        np.array([-16072, 13149], dtype=np.int64),
        np.array([13149, 18628], dtype=np.int64),
        np.array([13149, 19723], dtype=np.int64),
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_mode_a_epochs_5e(bad_ep, protocol_mode=pm_cont)

    # Source firewall: `continuous_expanding` allows 2006..2009 & 13149..14609 ONLY,
    # STILL banning 2021..2029 / EVAL / Mode B / scaler_train / intraday_traj / US|CN 10tf!
    gfc_srcs = ("panels/US/2008_gfc.parquet", "data/us_20080915.parquet", "slice_13500.npy")
    assert w5e.validate_wave5e_source_names(gfc_srcs, protocol_mode=pm_cont) == gfc_srcs
    for s_gfc in gfc_srcs:
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_wave5e_source_names((s_gfc,), protocol_mode=pm_seal)
    for still_banned in (
        "panel_2021.parquet",
        "panel_2024.parquet",
        "slice_18628.npy",
        "slice_19723.npy",
        "mode_b/a.parquet",
        "eval_holdout/a.parquet",
        "scaler_train.json",
        "blocks/CRYPTO/intraday_traj_v2",
        "blocks/US/intraday_10tf_v2",
        "blocks/CN/intraday_10tf_v2",
        "reserve_2006/a.parquet",
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_wave5e_source_names((still_banned,), protocol_mode=pm_cont)

    # Single continuous DNF clause under `continuous_expanding` vs 2-clause Reserve-split default
    dnf_cont = w5e.build_mode_a_dnf_filter_5e("day_int", protocol_mode=pm_cont)
    dnf_seal = w5e.build_mode_a_dnf_filter_5e("day_int", protocol_mode=pm_seal)
    assert len(dnf_cont) == 1 and dnf_cont[0] == [
        ("day_int", ">=", w5e.MIN_MODE_A_EPOCH_DAY),
        ("day_int", "<=", w5e.DEV_END_EPOCH_DAY),
    ]
    assert len(dnf_seal) == 2

    # ------------------------------------------------------------------
    # 2. [W2-P0-01] Synthetic interior-gap vs truly-terminal Shumway proof
    # ------------------------------------------------------------------
    p = _make_panel(40, 5, start_day=13160, seed=2101)
    dl = np.full((40, 5), np.nan, dtype=np.float64)
    # Col 1: interior 25-day illiquidity gap (inactive t=6..30, resumes t=31) -> MUST NOT settle!
    p["act"][6:31, 1] = False
    dl[5, 1] = -0.55
    # Col 2: truly terminal exit at t=5 (act[6:]=False, final_active_day==ep[5]) -> MUST settle!
    p["act"][6:, 2] = False
    dl[5, 2] = -0.55
    # Col 3: inactive after t=5 in this slice, BUT resumes later in Mode-A panel (`ep[-1]+100`)!
    p["act"][6:, 3] = False
    dl[5, 3] = -0.55
    panel_fad_syn = np.array(
        [
            int(p["ep"][-1]),
            int(p["ep"][-1]),
            int(p["ep"][5]),
            int(p["ep"][-1]) + 100,
            int(p["ep"][-1]),
        ],
        dtype=np.int64,
    )
    res_syn = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=p["ep"],
        open_adj=p["op"],
        high_adj=p["hi"],
        low_adj=p["lo"],
        close_adj=p["cl"],
        vol_raw=p["vr"],
        vol_adj=p["va"],
        dollar_vol_raw=p["dv"],
        adv_usd=p["adv"],
        active_mask=p["act"],
        target_valid_mask=p["tv"],
        target_y=p["ty"],
        quality_flags_u16=p["qf"],
        stale_close_pairs=[(int(p["ep"][5]), 1), (int(p["ep"][5]), 2), (int(p["ep"][5]), 3)],
        delist_terminal_dlret=dl,
        panel_final_active_day=panel_fad_syn,
        protocol_mode=pm_cont,
    )
    assert not bool(res_syn.target_valid_mask[5, 1]) and float(res_syn.target_y[5, 1]) == 0.0
    assert bool(res_syn.target_valid_mask[5, 2]) and float(res_syn.target_y[5, 2]) < -0.5
    assert not bool(res_syn.target_valid_mask[5, 3]) and float(res_syn.target_y[5, 3]) == 0.0
    assert res_syn.receipt["shumway_terminal_settled"] == 1
    assert res_syn.receipt["shumway_interior_gap_rejected"] == 2

    # Fail-closed rejection if `panel_final_active_day` peeks into EVAL (18628) or Mode B (19723)!
    for bad_fad in (18628, 19723):
        fad_poison = panel_fad_syn.copy()
        fad_poison[0] = bad_fad
        with pytest.raises(w5e.Wave5ESealError):
            w5e.apply_us_ds2_surgical_purification_fp64(
                session_epochs=p["ep"],
                open_adj=p["op"],
                high_adj=p["hi"],
                low_adj=p["lo"],
                close_adj=p["cl"],
                vol_raw=p["vr"],
                vol_adj=p["va"],
                dollar_vol_raw=p["dv"],
                adv_usd=p["adv"],
                active_mask=p["act"],
                target_valid_mask=p["tv"],
                target_y=p["ty"],
                quality_flags_u16=p["qf"],
                panel_final_active_day=fad_poison,
                protocol_mode=pm_cont,
            )

    # ------------------------------------------------------------------
    # 3. [W2-P0-03] Synthetic strict UTC nanosecond CN FX causality (07:00 < 14:30 UTC!)
    # ------------------------------------------------------------------
    ep_cn_s = np.array([14080, 14081, 14082], dtype=np.int64)
    adv_cn_s = np.full((3, 2), 68_000_000.0, dtype=np.float64)
    fx_d_s = np.array([14079, 14080, 14081], dtype=np.int64)
    fx_v_s = np.array([6.80, 6.85, 6.90], dtype=np.float64)
    fx_ts_s = fx_d_s * w5e.DAY_NS + int(14.5 * 3_600_000_000_000)  # 14:30 UTC FRED release!
    adv_u_ts, fx_m_ts, rec_ts = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
        session_epochs=ep_cn_s,
        adv_cny=adv_cn_s,
        fx_avail_days=fx_d_s,
        fx_cny_per_usd=fx_v_s,
        fx_avail_ts_ns=fx_ts_s,
        protocol_mode=pm_cont,
    )
    adv_u_day, fx_m_day, rec_day = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
        session_epochs=ep_cn_s,
        adv_cny=adv_cn_s,
        fx_avail_days=fx_d_s,
        fx_cny_per_usd=fx_v_s,
        protocol_mode=pm_cont,
    )
    # 0-ULP identity between UTC ns join & strict `fx_avail_day < ep[t]` day join!
    assert np.array_equal(fx_m_ts.view(np.uint64), fx_m_day.view(np.uint64))
    assert np.array_equal(adv_u_ts.view(np.uint64), adv_u_day.view(np.uint64))
    assert fx_m_ts.tolist() == [6.80, 6.85, 6.90]
    assert rec_ts["used_utc_ts_ns"] is True and rec_day["used_utc_ts_ns"] is False
    assert rec_ts["utc_strict_causality"] is True and rec_day["min_pit_lag_days"] == 1

    # ------------------------------------------------------------------
    # 4. Live Sealed Mode-A GFC (2006-2009) Proofs + Wave 5D Roundtrip!
    # ------------------------------------------------------------------
    p_us = _SEALED_ROOT / "dataset_v14_complete" / "panels" / "US"
    p_cn = _SEALED_ROOT / "dataset_v14_complete" / "panels" / "CN"
    if not (_SEALED_ROOT.exists() and (p_us / "session_epochs.npy").exists()):
        return

    # 4a. [W2-P1-02] GFC BRK-A DNF wiring: 1,007/1,007 rows loaded in Window 2 vs 0 in Window 1!
    fep_p = _SEALED_ROOT / "wave2_overlays/repairs/us_panel_fep_brka_vol_repairs_modeA.parquet"
    t_fep_w2 = w5e.read_parquet_mode_a_dnf_5e(
        fep_p,
        day_col="session_date",
        columns=["col_idx", "vol_raw_after", "flag_code"],
        min_allowed_day=w5e.RESERVE_START_EPOCH_DAY,
        max_allowed_day=w5e.RESERVE_END_EPOCH_DAY,
        is_iso_date_str=True,
        protocol_mode=pm_cont,
    )
    assert t_fep_w2.num_rows == 1007
    t_fep_w1 = w5e.read_parquet_mode_a_dnf_5e(
        fep_p,
        day_col="session_date",
        columns=["col_idx"],
        max_allowed_day=w5e.DEV_END_EPOCH_DAY,
        is_iso_date_str=True,
        protocol_mode=pm_seal,
    )
    w1_days = [w5e.iso_date_to_epoch_day(str(d)) for d in t_fep_w1["session_date"].to_pylist()]
    assert not any(w5e.RESERVE_START_EPOCH_DAY <= d <= w5e.RESERVE_END_EPOCH_DAY for d in w1_days)

    # 4b. [W2-P0-01] Live GFC BCDA (col=427) 2006-01-20..2006-04-20 -> 0 fake Shumway injections!
    ep_us_all = np.asarray(np.load(p_us / "session_epochs.npy", mmap_mode="r"), dtype=np.int64)
    mm_act_us = np.load(p_us / "active_mask.npy", mmap_mode="r")
    panel_fad_w2 = w5e.compute_mode_a_final_active_days_5e(
        ep_us_all, mm_act_us, max_allowed_day=w5e.DEV_END_EPOCH_DAY, protocol_mode=pm_cont
    )
    assert int(panel_fad_w2[427]) == w5e.DEV_END_EPOCH_DAY  # BCDA traded through 2020-12-31!
    idx_bcda = np.flatnonzero((ep_us_all >= 13168) & (ep_us_all <= 13258))
    ep_bcda = np.array(ep_us_all[idx_bcda], dtype=np.int64)
    d2r_bcda = {int(ep_bcda[i]): i for i in range(ep_bcda.size)}
    act_bcda = np.array(mm_act_us[idx_bcda], dtype=np.bool_)
    ov_dir = _SEALED_ROOT / "v15_clean_data_layer" / "full_dataset_overlays"
    t_dl_bcda = w5e.read_parquet_mode_a_dnf_5e(
        ov_dir / "delisting_quarantine_overlay.parquet",
        day_col="last_traded_date",
        columns=["legacy_asset_id", "dlret_calibrated_prior"],
        min_allowed_day=13168,
        max_allowed_day=13258,
        is_iso_date_str=True,
        protocol_mode=pm_cont,
    )
    dl_bcda = np.full(act_bcda.shape, np.nan, dtype=np.float64)
    for ds_i, aid_i, rv_i in zip(
        t_dl_bcda["last_traded_date"].to_pylist(),
        t_dl_bcda["legacy_asset_id"].to_pylist(),
        t_dl_bcda["dlret_calibrated_prior"].to_pylist(),
        strict=True,
    ):
        if ds_i is None or aid_i is None or rv_i is None:
            continue
        d_i = w5e.iso_date_to_epoch_day(str(ds_i))
        c_i = int(aid_i)
        rv_f = float(rv_i)
        if d_i in d2r_bcda and 0 <= c_i < act_bcda.shape[1] and math.isfinite(rv_f):
            dl_bcda[d2r_bcda[d_i], c_i] = rv_f
    assert np.isfinite(dl_bcda[d2r_bcda[13180], 427])  # 2006-02-01 BCDA fake -0.55 prior
    assert np.isfinite(dl_bcda[d2r_bcda[13244], 427])  # 2006-04-06 BCDA fake -0.55 prior
    res_bcda = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=ep_bcda,
        open_adj=np.array(
            np.load(p_us / "open_adj.npy", mmap_mode="r")[idx_bcda], dtype=np.float64
        ),
        high_adj=np.array(
            np.load(p_us / "high_adj.npy", mmap_mode="r")[idx_bcda], dtype=np.float64
        ),
        low_adj=np.array(np.load(p_us / "low_adj.npy", mmap_mode="r")[idx_bcda], dtype=np.float64),
        close_adj=np.array(
            np.load(p_us / "close_adj.npy", mmap_mode="r")[idx_bcda], dtype=np.float64
        ),
        vol_raw=np.array(np.load(p_us / "vol_raw.npy", mmap_mode="r")[idx_bcda], dtype=np.float64),
        vol_adj=np.array(np.load(p_us / "vol_adj.npy", mmap_mode="r")[idx_bcda], dtype=np.float64),
        dollar_vol_raw=np.array(
            np.load(p_us / "dollar_vol_raw.npy", mmap_mode="r")[idx_bcda], dtype=np.float64
        ),
        adv_usd=np.array(np.load(p_us / "adv_usd.npy", mmap_mode="r")[idx_bcda], dtype=np.float64),
        active_mask=act_bcda,
        target_valid_mask=np.array(
            np.load(p_us / "target_valid_mask.npy", mmap_mode="r")[idx_bcda], dtype=np.bool_
        ),
        target_y=np.array(
            np.load(p_us / "target_y.npy", mmap_mode="r")[idx_bcda], dtype=np.float64
        ),
        quality_flags_u16=np.array(
            np.load(p_us / "quality_flags_u16.npy", mmap_mode="r")[idx_bcda], dtype=np.uint16
        ),
        delist_terminal_dlret=dl_bcda,
        panel_final_active_day=panel_fad_w2,
        protocol_mode=pm_cont,
    )
    assert res_bcda.receipt["shumway_terminal_settled"] == 0
    assert res_bcda.receipt["shumway_interior_gap_rejected"] >= 2
    assert not bool(res_bcda.target_valid_mask[d2r_bcda[13180], 427])
    assert not bool(res_bcda.target_valid_mask[d2r_bcda[13244], 427])
    assert float(res_bcda.target_y[d2r_bcda[13180], 427]) == 0.0
    assert float(res_bcda.target_y[d2r_bcda[13244], 427]) == 0.0

    # 4c. [W2-P1-01] Live 6.0x bracketed stub-open: OPRX/PTN/GLPW 3/3 caught + XTLB preserved!
    idx_stub = np.flatnonzero((ep_us_all >= 14080) & (ep_us_all <= 14205))
    ep_stub = np.array(ep_us_all[idx_stub], dtype=np.int64)
    d2r_stub = {int(ep_stub[i]): i for i in range(ep_stub.size)}
    op_stub = np.array(np.load(p_us / "open_adj.npy", mmap_mode="r")[idx_stub], dtype=np.float64)
    cl_stub = np.array(np.load(p_us / "close_adj.npy", mmap_mode="r")[idx_stub], dtype=np.float64)
    act_stub = np.array(mm_act_us[idx_stub], dtype=np.bool_)
    m_stub6 = w5e.detect_stub_quote_open_spikes_fp64(
        session_epochs=ep_stub,
        open_adj=op_stub,
        close_adj=cl_stub,
        active_mask=act_stub,
        protocol_mode=pm_cont,
    )
    assert bool(m_stub6[d2r_stub[14083], 2818])  # OPRX 2008-07-23 (8.20x)
    assert bool(m_stub6[d2r_stub[14154], 3129])  # PTN  2008-10-02 (7.00x / 6.56x)
    assert bool(m_stub6[d2r_stub[14181], 8234])  # GLPW 2008-10-29 (10.0x / 8.00x)
    assert not bool(m_stub6[d2r_stub[14201], 4164])  # XTLB 2008-11-18 (-3.055 genuine shock!)

    # 4d. [W2-P0-03] Live CN strict UTC FX: 0-ULP vs cn_adv_usd_true_fp64_modeA across GFC + 2010!
    if (p_cn / "session_epochs.npy").exists():
        ep_cn_all = np.asarray(np.load(p_cn / "session_epochs.npy", mmap_mode="r"), dtype=np.int64)
        ep_cn_gfc = ep_cn_all[(ep_cn_all >= 13149) & (ep_cn_all <= 14615)]  # 973 GFC + 2010-01-04!
        fx_p = (
            _SEALED_ROOT / "v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXCHUS.parquet"
        )
        t_fx = w5e.read_parquet_mode_a_dnf_5e(
            fx_p,
            day_col="avail_date",
            columns=["value", "is_strict_pit_eligible", "avail_ts_ns"],
            max_allowed_day=14615,
            is_iso_date_str=True,
            protocol_mode=pm_cont,
        )
        fx_d_l, fx_v_l, fx_ts_l = w5e._filter_strict_pit_fx_rows_with_ts_5e(
            np.array(
                [w5e.iso_date_to_epoch_day(str(x)) for x in t_fx["avail_date"].to_pylist()],
                dtype=np.int64,
            ),
            np.asarray(t_fx["value"].to_numpy(zero_copy_only=False), dtype=np.float64),
            np.asarray(
                t_fx["is_strict_pit_eligible"].to_numpy(zero_copy_only=False), dtype=np.bool_
            ),
            np.asarray(t_fx["avail_ts_ns"].to_numpy(zero_copy_only=False), dtype=np.int64),
        )
        dummy_adv = np.full(ep_cn_gfc.size, 1_000_000.0, dtype=np.float64)
        _, fx_live_ts, rec_live_ts = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=ep_cn_gfc,
            adv_cny=dummy_adv,
            fx_avail_days=fx_d_l,
            fx_cny_per_usd=fx_v_l,
            fx_avail_ts_ns=fx_ts_l,
            protocol_mode=pm_cont,
        )
        _, fx_live_day, _ = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=ep_cn_gfc,
            adv_cny=dummy_adv,
            fx_avail_days=fx_d_l,
            fx_cny_per_usd=fx_v_l,
            protocol_mode=pm_cont,
        )
        assert np.array_equal(fx_live_ts.view(np.uint64), fx_live_day.view(np.uint64))
        assert rec_live_ts["max_pit_lag_days"] == 4
        cn_ref_p = _SEALED_ROOT / "wave2_overlays/repairs/cn_adv_usd_true_fp64_modeA.parquet"
        t_cn_ref = w5e.read_parquet_mode_a_dnf_5e(
            cn_ref_p,
            day_col="session_date",
            columns=["dexchus_pit"],
            min_allowed_day=13149,
            max_allowed_day=14615,
            is_iso_date_str=True,
            protocol_mode=pm_cont,
        )
        ref_map = {
            w5e.iso_date_to_epoch_day(str(ds)): float(v)
            for ds, v in zip(
                t_cn_ref["session_date"].to_pylist(),
                t_cn_ref["dexchus_pit"].to_pylist(),
                strict=True,
            )
        }
        ref_vec = np.array([ref_map[int(d)] for d in ep_cn_gfc.tolist()], dtype=np.float64)
        assert np.array_equal(fx_live_ts.view(np.uint64), ref_vec.view(np.uint64))

    # 4e. Live Window-2 `continuous_expanding` `.v15b` materialization (US & CN GFC)
    #     -> `#1902` Wave 3C `V15BMmapSlab` + Wave 5D `ActiveCSRZeroCopyStreamer5D` roundtrip!
    v15b_mod = w5e._import_v15b_module()
    w5d_mod = importlib.import_module(
        "mars_titan.ops.wave5d_blackwell_baremetal_zerocopy_and_profiler"
    )
    with tempfile.TemporaryDirectory(prefix="w5e_w2_gfc_") as td:
        td_p = pathlib.Path(td)
        # US GFC window covering OPRX (14083) & live BRK-A (col=5507) GFC vol repairs!
        rec_us_w2, meta_us_w2 = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_gfc_w2.v15b",
            ds2_day_range=(14080, 14090),
            protocol_mode=pm_cont,
        )
        assert rec_us_w2.aligned_64b and rec_us_w2.zero_ulp_roundtrip
        assert rec_us_w2.protocol_mode == pm_cont
        assert meta_us_w2["protocol_mode"] == pm_cont
        assert meta_us_w2["n_gfc_2006_2009_sessions"] >= 7
        assert meta_us_w2["purifier_receipt"]["fep_brka_applied"] > 0
        assert meta_us_w2["purifier_receipt"]["stub_quote_open_quarantined"] >= 1
        assert meta_us_w2["purifier_receipt"]["shumway_terminal_settled"] == 0

        with v15b_mod.V15BMmapSlab.open(
            rec_us_w2.path, verify_payload_sha256=True, protocol_mode=pm_cont
        ) as slab_u2:
            assert slab_u2.provenance.protocol_mode == pm_cont
            assert slab_u2.provenance.reserve_excluded is False
            assert (slab_u2.flags & v15b_mod.V15B_FLAG_CONTINUOUS_EXPANDING) != 0
        # Opening Window-2 slab under sealed mode MUST fail closed!
        with pytest.raises(v15b_mod.V15BSealError):
            v15b_mod.V15BMmapSlab.open(
                rec_us_w2.path, verify_payload_sha256=True, protocol_mode=pm_seal
            )
        # Wave 5D ActiveCSRZeroCopyStreamer5D auto-propagates `continuous_expanding`!
        with w5d_mod.ActiveCSRZeroCopyStreamer5D(
            rec_us_w2.path,
            cfg=w5d_mod.ActiveCSRZeroCopyConfig5D(requested_breadth=1024),
        ) as st_us:
            assert st_us.protocol_mode == pm_cont
            assert st_us.is_segment_start is None
            s0 = st_us.slice_session(0)
            assert w5e.RESERVE_START_EPOCH_DAY <= s0.epoch_day <= w5e.RESERVE_END_EPOCH_DAY
            assert s0.n_active > 0

        # CN continuous_expanding seamlessly crossing 2009-12-31 (14609) -> 2010-01-04 (14613)!
        if (p_cn / "session_epochs.npy").exists():
            rec_cn_w2, meta_cn_w2 = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="CN",
                out_path=td_p / "cn_gfc_w2.v15b",
                ds2_day_range=(14605, 14618),
                protocol_mode=pm_cont,
            )
            assert rec_cn_w2.aligned_64b and rec_cn_w2.zero_ulp_roundtrip
            assert rec_cn_w2.protocol_mode == pm_cont
            assert meta_cn_w2["n_gfc_2006_2009_sessions"] >= 2
            assert meta_cn_w2["purifier_receipt"]["fx_receipt"]["utc_strict_causality"] is True
            assert meta_cn_w2["purifier_receipt"]["fx_receipt"]["used_utc_ts_ns"] is True
            assert 5.5 < meta_cn_w2["adv_cny_to_usd_ratio"] < 8.5
            with w5d_mod.ActiveCSRZeroCopyStreamer5D(
                rec_cn_w2.path,
                cfg=w5d_mod.ActiveCSRZeroCopyConfig5D(requested_breadth=512),
            ) as st_cn:
                assert st_cn.protocol_mode == pm_cont
                assert st_cn.is_segment_start is None
                ep_streamed = [st_cn.slice_session(i).epoch_day for i in range(st_cn.n_sessions)]
                assert 14609 in ep_streamed and 14613 in ep_streamed

            # [R3-P0-1] Legacy mode_a_reserve_sealed CN early-2010 (14614..14640) MUST NOT pull
            # 14613 back into ep_ext via seg_valid_pool (would hit lag=1466d STALE_PIT_FX_BREACH)!
            rec_cn_s14, meta_cn_s14 = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="CN",
                out_path=td_p / "cn_sealed_14614_14640.v15b",
                ds2_day_range=(14614, 14640),
                protocol_mode=pm_seal,
            )
            assert rec_cn_s14.aligned_64b and rec_cn_s14.zero_ulp_roundtrip
            assert rec_cn_s14.protocol_mode == pm_seal
            assert meta_cn_s14["n_gfc_2006_2009_sessions"] == 0
            with v15b_mod.V15BMmapSlab.open(
                rec_cn_s14.path, verify_payload_sha256=True, protocol_mode=pm_seal
            ) as slab_cn_s14:
                ep_s14 = slab_cn_s14.array("day_int").tolist()
                assert 14613 not in ep_s14 and 14614 in ep_s14

        # EVAL (> 18627) & Mode B (>= 19723) STILL fail closed under `continuous_expanding`!
        for bad_cap in (18628, 19723):
            with pytest.raises(w5e.Wave5ESealError):
                w5e.materialize_sealed_slice_to_v15b_5e(
                    sealed_root=_SEALED_ROOT,
                    market="US",
                    out_path=td_p / f"bad_{bad_cap}.v15b",
                    ds2_day_range=(14080, 14090),
                    max_allowed_day=bad_cap,
                    protocol_mode=pm_cont,
                )


# ---------------------------------------------------------------------------
# T22: [W3-D1-D2] `.v15b` v2 Multimodal Stack, Two-Clock PIT, GFC20 & Schema
# ---------------------------------------------------------------------------


def test_22_w3_v15b_v2_multimodal_d1_d2_two_clock_gfc_and_schema() -> None:
    """Hyper-exhaustive First-Principles verification of Wave W3 (`[D1]` + `[D2]`):

    1. Fail-closed feature_profile, Zero-GFC, ZERO_TRAIN_TRAPS, quarantined crypto blocks,
       `em_cn_buybacks_outcome`, `scaler_train.json`, missing schema, & `10/10` Z3 proofs.
    2. Pure-NumPy FP64 `0-ULP` prefix causality, FM-8 isolation, exact FM-8 zero-mean
       bilinear centering, causal 63d factor beta recovery, & synthetic adversarial
       EastMoney Two-Clock PIT trap killer (`.SS`->6-digit, future `END_DATE`, post-close ts).
    3. `0-ULP` backward compatibility for default `v15_48` + LIVE on-disk `.v15b` v2
       (`P=114` unified) across `US`, `CN`, `CRYPTO`, `DS1_US`, `DS1_CN`, both
       `mode_a_reserve_sealed` and `continuous_expanding` Window-2 GFC, with TOC JSON
       `feature_schema_v2` verification & Wave 5D zero-copy streaming!
    """
    pm_seal = w5e.PROTOCOL_MODE_RESERVE_SEALED_5E
    pm_cont = w5e.PROTOCOL_MODE_CONTINUOUS_EXPANDING_5E
    fp_48 = w5e.FEATURE_PROFILE_V15_48
    fp_v2 = w5e.FEATURE_PROFILE_V15_V2_MULTIMODAL

    # ------------------------------------------------------------------
    # 1. Fail-Closed Guards, Banned Cols/Sources, & 10/10 Z3 Proofs
    # ------------------------------------------------------------------
    assert w5e.validate_feature_profile_5e(fp_48) == fp_48
    assert w5e.validate_feature_profile_5e(fp_v2) == fp_v2
    for bad_prof in ("v15_v3", "v2", "", None, 48, True):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_feature_profile_5e(bad_prof)

    # All 3 Zero-GFC cols, all 3 quarantined crypto blocks, ZERO_TRAIN_TRAPS, & 0xC1A1 banned
    for bad_col in (
        *w5e.V15B_V2_ZERO_GFC_BANNED_COLS_3,
        "ta_stat_factor_v14_c0",
        "crypto_context_v2_beta",
        "crypto_asset_derivs_v14_oi",
        "w2_us_1m_pa_open_imb",
        "w2_cboe_vix1d_close",
        "w2_nyfed_sofr_rate",
        "w2_cn_star50_ret21d",
        "w2_cn_1m_smart_money",
        "w2_cry_dvol_btc",
        "w2_cry_dvol_eth",
        "w2_cry_fng_val",
        "w2_gdelt_tone_mean",
        "w2_cry_btc_vrp_30d",
        "w2_cry_1m_rough_h",
        "quality_flags_u16",
        "provenance_0xc1a1",
        # [W3-CARBON-P1-04] Explicit survivorship / delist column names MUST fail closed!
        "is_delisted",
        "delisted_flag",
        "delisting_date",
        "survivor_bias",
        "survivorship_score",
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_v15b_v2_feature_columns_5e(["px_r_c2c_1d", bad_col])

    with pytest.raises(w5e.Wave5EContractError):
        w5e.validate_v15b_v2_feature_columns_5e(["px_r_c2c_1d", "px_r_c2c_1d"])

    # [W3-P1-03] Missing/None/tampered schema_sha256 & forged metadata MUST fail closed!
    valid_sch = w5e.build_v15b_v2_feature_schema_metadata_5e(
        market="US",
        era="DS2_TEST",
        enable_market_goldmines=True,
        prices_names=w5e.V15B_V2_PRICES_16_NAMES[:2],
        channel_a_names=w5e.V15B_V2_CHANNEL_A_BASE_15_NAMES[:2],
        channel_b_names=w5e.MACRO_SHILLER_GOLD_COLS_11[:2],
        channel_c_names=w5e.US_W2_PHYSICS_COLS_5[:2],
    )
    for forged_sch in (
        dict(valid_sch, schema_sha256="0" * 64),
        {k: v for k, v in valid_sch.items() if k != "schema_sha256"},
        dict(valid_sch, schema_sha256=None),
        dict(valid_sch, col_group_id=[0, 8, 1, 1, 6, 6, 5, 5]),
        dict(valid_sch, total_feature_dim=999),
        dict(valid_sch, tensor_slices={"prices": [0, 999]}),
        dict(valid_sch, feature_profile=fp_48),
        dict(valid_sch, market="FAKE_MKT"),
        dict(valid_sch, semantic_group_names=["ONLY_ONE"]),
        dict(valid_sch, schema_version="v0_forged"),
    ):
        with pytest.raises(w5e.Wave5EContractError):
            w5e._validate_feature_schema_v2_payload_5e(
                forged_sch, px_dim=2, ca_dim=2, cb_dim=2, cc_dim=2, expected_market="US"
            )
    with pytest.raises(w5e.Wave5EContractError):
        w5e._validate_feature_schema_v2_payload_5e(
            valid_sch, px_dim=2, ca_dim=2, cb_dim=2, cc_dim=2, expected_market="CN"
        )

    for bad_src in (
        "blocks/CRYPTO/ta_stat_factor_v14",
        "blocks/CRYPTO/crypto_context_v2",
        "blocks/CRYPTO/crypto_asset_derivs_v14",
        "em_cn_buybacks_outcome.parquet",
        "blocks/CRYPTO/quant34_v2/scaler_train.json",
    ):
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_wave5e_source_names((bad_src,))

    # build_active_csr_v15b_slab_5e MUST fail closed when v2 lacks feature_schema_v2
    with tempfile.TemporaryDirectory(prefix="w5e_v2_fc_") as td_fc:
        z_ep = np.array([17000, 17001], dtype=np.int64)
        z_rp = np.array([0, 2, 4], dtype=np.int64)
        z_ci = np.array([0, 1, 0, 1], dtype=np.int64)
        z_fm = np.array([17, 17, 17, 17], dtype=np.int64)
        with pytest.raises(w5e.Wave5EContractError):
            w5e.build_active_csr_v15b_slab_5e(
                out_path=pathlib.Path(td_fc) / "no_schema.v15b",
                market="US",
                era="DS2_TEST",
                breadth=16,
                day_int=z_ep,
                row_ptr=z_rp,
                col_idx=z_ci,
                asset_ids=z_ci,
                fm8_partition_ids=z_fm,
                prices=np.zeros((4, 16), dtype=np.float64),
                channel_a_features=np.zeros((4, 49), dtype=np.float64),
                channel_b_features=np.zeros((4, 24), dtype=np.float64),
                channel_c_features=np.zeros((4, 25), dtype=np.float64),
                adv_usd=np.full(4, 1e6, dtype=np.float64),
                realized_vol=np.full(4, 0.02, dtype=np.float64),
                modality_mask=np.ones((4, 5), dtype=np.float64),
                target_returns=np.zeros(4, dtype=np.float64),
                target_valid_mask=np.ones(4, dtype=np.bool_),
                mat_day_h4_0=np.array([17002, 17003], dtype=np.int64),
                actual_train_end_day=17001,
                feature_profile=fp_v2,
                feature_schema_v2=None,
            )

    z3_rep = w5e.run_z3_wave5e_formal_proofs()
    assert len(z3_rep) == 10
    assert all(bool(v["passed"]) and bool(v["premises_sat"]) for v in z3_rep.values())
    assert z3_rep["Z3_W5E_T9_cn_eastmoney_two_clock_pit_separation"]["passed"] is True
    assert z3_rep["Z3_W5E_T10_fm8_bilinear_exact_zero_mean"]["passed"] is True

    # ------------------------------------------------------------------
    # 2. Pure-NumPy Causality, FM-8 Isolation, Zero-Mean, & Two-Clock PIT
    # ------------------------------------------------------------------
    # 2a. CHANNEL_A_43 extra28: 0-ULP prefix causality + FM-8 isolation + GFC Window-2!
    n_t_s, n_a_s = 45, 24
    pan_a = _make_panel(n_t_s, n_a_s, start_day=14060, seed=707)
    fm8_s = np.array([17 if i < 12 else 18 for i in range(n_a_s)], dtype=np.int64)
    rng_s = np.random.default_rng(709)
    m1_rs = rng_s.uniform(0.0005, 0.005, size=n_t_s)
    m1_jv = rng_s.uniform(0.05, 0.35, size=n_t_s)
    ex_full, aux_full = w5e.compute_wave5e_channel_a_43_extra28_fp64(
        session_epochs=pan_a["ep"],
        open_adj=pan_a["op"],
        high_adj=pan_a["hi"],
        low_adj=pan_a["lo"],
        close_adj=pan_a["cl"],
        dollar_vol_raw=pan_a["dv"],
        active_mask=pan_a["act"],
        fm8_partition_ids=fm8_s,
        m1_roll_spread=m1_rs,
        m1_jv_share=m1_jv,
        pca_window=20,
        pca_k=4,
        pca_stride=5,
        protocol_mode=pm_cont,
    )
    assert ex_full.shape == (n_t_s, n_a_s, 28) and aux_full.shape == (n_t_s, n_a_s, 6)
    assert bool(np.all(np.isfinite(ex_full))) and bool(np.all(np.isfinite(aux_full)))
    assert float(np.std(ex_full[-1])) > 0.05

    # Prefix causality: mutating ALL rows > t_cut changes <= t_cut by 0 ULP!
    t_cut = 30
    op_mut = pan_a["op"].copy()
    hi_mut = pan_a["hi"].copy()
    lo_mut = pan_a["lo"].copy()
    cl_mut = pan_a["cl"].copy()
    dv_mut = pan_a["dv"].copy()
    rs_mut = m1_rs.copy()
    jv_mut = m1_jv.copy()
    op_mut[t_cut + 1 :] *= 3.7
    hi_mut[t_cut + 1 :] *= 4.1
    lo_mut[t_cut + 1 :] *= 0.2
    cl_mut[t_cut + 1 :] *= 5.3
    dv_mut[t_cut + 1 :] *= 19.0
    rs_mut[t_cut + 1 :] = 0.25
    jv_mut[t_cut + 1 :] = 0.99
    ex_mut, aux_mut = w5e.compute_wave5e_channel_a_43_extra28_fp64(
        session_epochs=pan_a["ep"],
        open_adj=op_mut,
        high_adj=hi_mut,
        low_adj=lo_mut,
        close_adj=cl_mut,
        dollar_vol_raw=dv_mut,
        active_mask=pan_a["act"],
        fm8_partition_ids=fm8_s,
        m1_roll_spread=rs_mut,
        m1_jv_share=jv_mut,
        pca_window=20,
        pca_k=4,
        pca_stride=5,
        protocol_mode=pm_cont,
    )
    assert np.array_equal(ex_full[: t_cut + 1].view(np.uint64), ex_mut[: t_cut + 1].view(np.uint64))
    assert np.array_equal(
        aux_full[: t_cut + 1].view(np.uint64), aux_mut[: t_cut + 1].view(np.uint64)
    )

    # FM-8 isolation: corrupting partition 18 changes partition 17 by literal 0 ULP!
    cl_iso = pan_a["cl"].copy()
    op_iso = pan_a["op"].copy()
    hi_iso = pan_a["hi"].copy()
    lo_iso = pan_a["lo"].copy()
    dv_iso = pan_a["dv"].copy()
    cl_iso[:, 12:] *= 1e4
    op_iso[:, 12:] *= 1e4
    hi_iso[:, 12:] *= 1e4
    lo_iso[:, 12:] *= 1e4
    dv_iso[:, 12:] *= 1e6
    ex_iso, aux_iso = w5e.compute_wave5e_channel_a_43_extra28_fp64(
        session_epochs=pan_a["ep"],
        open_adj=op_iso,
        high_adj=hi_iso,
        low_adj=lo_iso,
        close_adj=cl_iso,
        dollar_vol_raw=dv_iso,
        active_mask=pan_a["act"],
        fm8_partition_ids=fm8_s,
        m1_roll_spread=m1_rs,
        m1_jv_share=m1_jv,
        pca_window=20,
        pca_k=4,
        pca_stride=5,
        protocol_mode=pm_cont,
    )
    assert np.array_equal(ex_full[:, :12, :].view(np.uint64), ex_iso[:, :12, :].view(np.uint64))
    assert np.array_equal(aux_full[:, :12, :].view(np.uint64), aux_iso[:, :12, :].view(np.uint64))

    # emit_mask matches full computation 0-ULP on emitted rows!
    em_mask = np.zeros(n_t_s, dtype=np.bool_)
    em_mask[35:] = True
    ex_em, aux_em = w5e.compute_wave5e_channel_a_43_extra28_fp64(
        session_epochs=pan_a["ep"],
        open_adj=pan_a["op"],
        high_adj=pan_a["hi"],
        low_adj=pan_a["lo"],
        close_adj=pan_a["cl"],
        dollar_vol_raw=pan_a["dv"],
        active_mask=pan_a["act"],
        fm8_partition_ids=fm8_s,
        m1_roll_spread=m1_rs,
        m1_jv_share=m1_jv,
        emit_mask=em_mask,
        pca_window=20,
        pca_k=4,
        pca_stride=5,
        protocol_mode=pm_cont,
    )
    assert np.array_equal(ex_em.view(np.uint64), ex_full[35:].view(np.uint64))
    assert np.array_equal(aux_em.view(np.uint64), aux_full[35:].view(np.uint64))

    # 2b. FM-8 centered bilinear interactions: exact zero-mean per partition + 0-ULP isolation!
    reg_s = rng_s.normal(0.0, 1.5, size=(n_t_s, 6))
    bil_s = w5e.compute_fm8_centered_bilinear_interactions_fp64(
        asset_signals=aux_full,
        regime_scalars=reg_s,
        active_mask=pan_a["act"],
        fm8_partition_ids=fm8_s,
    )
    assert bil_s.shape == (n_t_s, n_a_s, 6) and bool(np.all(np.isfinite(bil_s)))
    for t_i in range(n_t_s):
        for pid in (17, 18):
            m_p = fm8_s == pid
            means_p = np.abs(np.mean(bil_s[t_i, m_p, :], axis=0))
            assert float(np.max(means_p)) < 1e-12
    aux_iso2 = aux_full.copy()
    aux_iso2[:, 12:, :] += 999.0
    bil_iso2 = w5e.compute_fm8_centered_bilinear_interactions_fp64(
        asset_signals=aux_iso2,
        regime_scalars=reg_s,
        active_mask=pan_a["act"],
        fm8_partition_ids=fm8_s,
    )
    assert np.array_equal(bil_s[:, :12, :].view(np.uint64), bil_iso2[:, :12, :].view(np.uint64))

    # 2c. Causal 63d factor betas (dense + CSR): 0-ULP prefix causality + true beta recovery!
    n_tb = 140
    ep_b = np.arange(16000, 16000 + n_tb, dtype=np.int64)
    f_b = rng_s.normal(0.0, 0.015, size=(n_tb, 2))
    r_b = np.zeros((n_tb, 3), dtype=np.float64)
    r_b[:, 0] = 1.5 * f_b[:, 0] - 0.8 * f_b[:, 1] + rng_s.normal(0.0, 0.002, size=n_tb)
    r_b[:, 1] = -0.7 * f_b[:, 0] + 1.2 * f_b[:, 1] + rng_s.normal(0.0, 0.002, size=n_tb)
    r_b[:, 2] = rng_s.normal(0.0, 0.01, size=n_tb)
    act_b = np.ones((n_tb, 3), dtype=np.bool_)
    betas_d = w5e.compute_causal_63d_factor_betas_fp64(
        session_epochs=ep_b, asset_returns=r_b, active_mask=act_b, factor_returns=f_b
    )
    assert betas_d.shape == (n_tb, 3, 2) and bool(np.all(np.isfinite(betas_d)))
    assert abs(float(betas_d[-1, 0, 0]) - 1.5) < 0.25
    assert abs(float(betas_d[-1, 0, 1]) - (-0.8)) < 0.25
    assert abs(float(betas_d[-1, 1, 0]) - (-0.7)) < 0.25
    assert abs(float(betas_d[-1, 1, 1]) - 1.2) < 0.25
    r_b_mut = r_b.copy()
    f_b_mut = f_b.copy()
    r_b_mut[90:] = 9.0
    f_b_mut[90:] = -5.0
    betas_mut = w5e.compute_causal_63d_factor_betas_fp64(
        session_epochs=ep_b, asset_returns=r_b_mut, active_mask=act_b, factor_returns=f_b_mut
    )
    assert np.array_equal(betas_d[:90].view(np.uint64), betas_mut[:90].view(np.uint64))
    rp_csr = np.arange(0, (n_tb + 1) * 3, 3, dtype=np.int64)
    aids_csr = np.tile(np.array([10, 20, 30], dtype=np.int64), n_tb)
    rets_csr = r_b.reshape(-1)
    tv_csr = np.ones(n_tb * 3, dtype=np.bool_)
    betas_csr = w5e.compute_causal_63d_factor_betas_csr_fp64(
        session_epochs=ep_b,
        session_row_ptr=rp_csr,
        asset_ids=aids_csr,
        target_returns=rets_csr,
        target_valid_mask=tv_csr,
        factor_returns=f_b,
    )
    assert betas_csr.shape == (n_tb * 3, 2) and bool(np.all(np.isfinite(betas_csr)))
    # Ingests matured t-2 => last session matches dense beta at t = n_tb - 3!
    assert np.allclose(betas_csr[-3:], betas_d[-3], rtol=0.0, atol=1e-12)

    # [W3-P2-01] Verify exact sym_on_id_spread_21d = mean(r_co) - mean(r_oc) = mean(r_c2c - 2*r_oc)!
    # Construct 15d panel with r_co = +0.02 (asset 0), +0.00 (asset 1), r_oc = +0.015 (asset 0),
    # -0.015 (asset 1): asset 0 has r_co - r_oc = +0.005 (positive), asset 1 has +0.015 (larger)!
    ep_on = np.arange(16500, 16515, dtype=np.int64)
    cl_on = np.ones((15, 4), dtype=np.float64) * 50.0
    op_on = np.ones((15, 4), dtype=np.float64) * 50.0
    r_co_vec = np.array([0.02, 0.00, 0.01, -0.01], dtype=np.float64)
    r_oc_vec = np.array([0.015, -0.015, 0.00, 0.00], dtype=np.float64)
    for t_o in range(1, 15):
        op_on[t_o] = cl_on[t_o - 1] * np.exp(r_co_vec)
        cl_on[t_o] = op_on[t_o] * np.exp(r_oc_vec)
    ex_on, _ = w5e.compute_wave5e_channel_a_43_extra28_fp64(
        session_epochs=ep_on,
        open_adj=op_on,
        high_adj=np.maximum(op_on, cl_on) * 1.005,
        low_adj=np.minimum(op_on, cl_on) * 0.995,
        close_adj=cl_on,
        dollar_vol_raw=np.full((15, 4), 1e6, dtype=np.float64),
        active_mask=np.ones((15, 4), dtype=np.bool_),
        fm8_partition_ids=np.full(4, 17, dtype=np.int64),
        pca_window=10,
        pca_k=2,
        pca_stride=5,
        protocol_mode=pm_seal,
    )
    # True r_co - r_oc = [+0.005, +0.015, +0.010, -0.010] => asset 1 > asset 2 > asset 0 > asset 3!
    # (Buggy sum(r_c2c)-sum(r_oc) = r_co gave asset 0 > asset 2 > asset 1 > asset 3!)
    on_id_last = ex_on[-1, :, 10]
    assert float(on_id_last[1]) > float(on_id_last[2]) > float(on_id_last[0]) > float(on_id_last[3])

    # [W3-P2-02] CSR factor betas reject invalid halflife <= 0 (Wave5EContractError, NOT ZeroDiv!)
    with pytest.raises(w5e.Wave5EContractError):
        w5e.compute_causal_63d_factor_betas_csr_fp64(
            session_epochs=ep_b,
            session_row_ptr=rp_csr,
            asset_ids=aids_csr,
            target_returns=rets_csr,
            target_valid_mask=tv_csr,
            factor_returns=f_b,
            halflife=0.0,
        )
    # [W3-P0-01] Event-driven (obs_day, avail_day = obs_day + 1) recovers exact +1.5 / -0.8 betas
    # with ZERO off-by-1 shift & fail-closed lookahead seal (obs_day > avail_day -> SealError)!
    with pytest.raises(w5e.Wave5ESealError):
        w5e.compute_causal_63d_factor_betas_fp64(
            session_epochs=ep_b,
            asset_returns=r_b,
            active_mask=act_b,
            factor_events=[(ep_b[:5] + 1, ep_b[:5], f_b[:5, 0])],
        )
    # [W3-CARBON-R2-P0-02] Reserve obs_day=14609 (2009-12-31) with post-Reserve avail_day=14613
    # MUST fail closed under mode_a_reserve_sealed!
    ep_post_res = np.arange(14613, 14620, dtype=np.int64)
    with pytest.raises(w5e.Wave5ESealError):
        w5e.compute_causal_63d_factor_betas_fp64(
            session_epochs=ep_post_res,
            asset_returns=np.zeros((ep_post_res.size, 2), dtype=np.float64),
            active_mask=np.ones((ep_post_res.size, 2), dtype=np.bool_),
            factor_events=[
                (
                    np.array([14609], dtype=np.int64),
                    np.array([14613], dtype=np.int64),
                    np.array([0.01], dtype=np.float64),
                )
            ],
            protocol_mode=pm_seal,
        )
    ev_lag1 = [
        (ep_b[:-1], ep_b[1:], f_b[:-1, 0]),
        (ep_b[:-1], ep_b[1:], f_b[:-1, 1]),
    ]
    betas_ev_d = w5e.compute_causal_63d_factor_betas_fp64(
        session_epochs=ep_b, asset_returns=r_b, active_mask=act_b, factor_events=ev_lag1
    )
    assert abs(float(betas_ev_d[-1, 0, 0]) - 1.5) < 0.25
    assert abs(float(betas_ev_d[-1, 0, 1]) - (-0.8)) < 0.25
    betas_ev_csr = w5e.compute_causal_63d_factor_betas_csr_fp64(
        session_epochs=ep_b,
        session_row_ptr=rp_csr,
        asset_ids=aids_csr,
        target_returns=rets_csr,
        target_valid_mask=tv_csr,
        factor_events=ev_lag1,
        returns_are_contemporaneous=True,
    )
    assert np.allclose(betas_ev_csr[-3:], betas_ev_d[-1], rtol=0.0, atol=1e-12)

    # 2d. Synthetic Adversarial CN EastMoney Two-Clock PIT Trap Killer (`#1971`)!
    import datetime as _dt

    def _d2iso(day_int: int) -> str:
        return (_dt.date(1970, 1, 1) + _dt.timedelta(days=int(day_int))).isoformat()

    d0 = 17100
    ep_em = np.arange(d0, d0 + 12, dtype=np.int64)
    day_ns = int(w5e.DAY_NS)
    ts_pre = int(1.5 * 3600 * 1_000_000_000)  # 01:30 UTC (< 07:00 UTC CN close)
    ts_post = int(14.0 * 3600 * 1_000_000_000)  # 14:00 UTC (> 07:00 UTC CN close -> next day!)
    sc_rows = [
        # Row A: Realized on d0 -> Clock 1 = 0.40
        {
            "SECURITY_CODE": "600000",
            "END_DATE": _d2iso(d0),
            "avail_date": _d2iso(d0),
            "avail_ts_ns": d0 * day_ns + ts_pre,
            "TOTAL_SHARES": 1_000_000.0,
            "UNLIMITED_SHARES": 400_000.0,
            "LIMITED_SHARES": 600_000.0,
            "UNLIMITED_RATIO": 0.40,
            "LIMITED_RATIO": 0.60,
            "STATE_SHARE_RATIO": 0.25,
        },
        # Row B: Future IPO lockup unlock (END_DATE = d0+10 > d0) -> MUST NOT enter Clock 1 on d0!
        # MUST populate Clock 2 upcoming 21d unlock overhang (+0.45) on d0..d0+9, clear on d0+10!
        {
            "SECURITY_CODE": "600000",
            "END_DATE": _d2iso(d0 + 10),
            "avail_date": _d2iso(d0),
            "avail_ts_ns": d0 * day_ns + ts_pre,
            "TOTAL_SHARES": 1_000_000.0,
            "UNLIMITED_SHARES": 850_000.0,
            "LIMITED_SHARES": 150_000.0,
            "UNLIMITED_RATIO": 0.85,
            "LIMITED_RATIO": 0.15,
            "STATE_SHARE_RATIO": 0.25,
        },
        # Row C: Post-close announcement on d0+2 (14:00 UTC > 07:00 UTC) -> delayed to d0+3!
        {
            "SECURITY_CODE": "600000",
            "END_DATE": _d2iso(d0 + 2),
            "avail_date": _d2iso(d0 + 2),
            "avail_ts_ns": (d0 + 2) * day_ns + ts_post,
            "TOTAL_SHARES": 1_000_000.0,
            "UNLIMITED_SHARES": 500_000.0,
            "LIMITED_SHARES": 500_000.0,
            "UNLIMITED_RATIO": 0.50,
            "LIMITED_RATIO": 0.50,
            "STATE_SHARE_RATIO": 0.25,
        },
        # Row D: Far-future unlock (d0+40 > d0+21) -> NEVER enters Clock 1 or Clock 2 on d0..d0+11!
        {
            "SECURITY_CODE": "600000",
            "END_DATE": _d2iso(d0 + 40),
            "avail_date": _d2iso(d0),
            "avail_ts_ns": d0 * day_ns + ts_pre,
            "TOTAL_SHARES": 1_000_000.0,
            "UNLIMITED_SHARES": 990_000.0,
            "LIMITED_SHARES": 10_000.0,
            "UNLIMITED_RATIO": 0.99,
            "LIMITED_RATIO": 0.01,
            "STATE_SHARE_RATIO": 0.10,
        },
        # Row E: Corrupt TOTAL_SHARES=NaN row on d0+5 MUST NOT wipe valid Clock-1 state!
        {
            "SECURITY_CODE": "600000",
            "END_DATE": _d2iso(d0 + 5),
            "avail_date": _d2iso(d0 + 5),
            "avail_ts_ns": (d0 + 5) * day_ns + ts_pre,
            "TOTAL_SHARES": float("nan"),
            "UNLIMITED_SHARES": float("nan"),
            "LIMITED_SHARES": float("nan"),
            "LIMITED_STATE_SHARES": float("nan"),
        },
    ]
    div_rows = [
        {
            "SECURITY_CODE": "600000",
            "avail_date": _d2iso(d0 + 1),
            "avail_ts_ns": (d0 + 1) * day_ns + ts_pre,
            "DIVIDENT_RATIO": 0.04,
            "PRETAX_BONUS_RMB": 2.0,
        }
    ]
    em_out, em_rec = w5e.compute_cn_eastmoney_two_clock_pit_fp64(
        session_epochs=ep_em,
        tickers=("600000.SS", "000001.SZ"),
        share_capital_rows=sc_rows,
        dividend_rows=div_rows,
    )
    assert em_out.shape == (12, 2, 8)
    assert em_rec["matched_tickers"] == 1
    assert em_rec["future_end_date_rows_separated"] == 2
    assert em_rec["late_ts_delayed_next_day"] == 1
    # Day 0: Clock 1 = 0.40 (NOT 0.85!), Clock 2 = +0.45 overhang, has_unlock = 1.0, div = 0.0
    assert math.isclose(float(em_out[0, 0, 0]), 0.40, abs_tol=1e-12)
    assert math.isclose(float(em_out[0, 0, 1]), 0.60, abs_tol=1e-12)
    assert math.isclose(float(em_out[0, 0, 5]), 0.45, abs_tol=1e-12)
    assert math.isclose(float(em_out[0, 0, 6]), 1.0, abs_tol=1e-12)
    assert float(em_out[0, 0, 7]) == 0.0
    # Day 1: PIT dividend arrives (`0.04`)!
    assert math.isclose(float(em_out[1, 0, 7]), 0.04, abs_tol=1e-12)
    # Day 2: Row C announced at 14:00 UTC > 07:00 UTC -> Clock 1 MUST STILL BE 0.40!
    assert math.isclose(float(em_out[2, 0, 0]), 0.40, abs_tol=1e-12)
    # Day 3: Row C takes effect -> Clock 1 = 0.50, Clock 2 overhang adjusts to 0.85 - 0.50 = 0.35!
    assert math.isclose(float(em_out[3, 0, 0]), 0.50, abs_tol=1e-12)
    assert math.isclose(float(em_out[3, 0, 5]), 0.35, abs_tol=1e-12)
    # Day 5: Corrupt TOTAL_SHARES=NaN row MUST NOT wipe valid Clock-1 state (stays 0.50)!
    assert math.isclose(float(em_out[5, 0, 0]), 0.50, abs_tol=1e-12)
    # Day 10 (`END_DATE == d0+10`): Row B becomes realized Clock 1 = 0.85, Clock 2 clears to 0.0!
    assert math.isclose(float(em_out[10, 0, 0]), 0.85, abs_tol=1e-12)
    assert float(em_out[10, 0, 5]) == 0.0 and float(em_out[10, 0, 6]) == 0.0
    # Unmatched ticker stays exact 0.0!
    assert float(np.max(np.abs(em_out[:, 1, :]))) == 0.0

    # ------------------------------------------------------------------
    # 3. LIVE On-Disk `.v15b` v2 Verification Across ALL 5 Domains
    # ------------------------------------------------------------------
    p_us = _SEALED_ROOT / "dataset_v14_complete/panels/US"
    if not (p_us / "session_epochs.npy").exists():
        return

    v15b_mod = w5e._import_v15b_module()
    w5d_mod = importlib.import_module(
        "mars_titan.ops.wave5d_blackwell_baremetal_zerocopy_and_profiler"
    )

    def _verify_v2_schema_in_slab(
        slab: Any,
        *,
        expected_p: int,
        expected_dims: tuple[int, int, int, int],
        expected_market: str,
        expected_gold: bool,
    ) -> dict[str, Any]:
        meta = slab.toc["metadata"]
        assert meta["feature_profile"] == fp_v2
        assert meta["enable_market_goldmines"] is expected_gold
        sch = meta["feature_schema_v2"]
        assert sch["feature_profile"] == fp_v2
        assert sch["market"] == expected_market
        assert int(sch["total_feature_dim"]) == expected_p
        assert len(sch["col_names"]) == expected_p
        assert len(sch["col_group_id"]) == expected_p
        assert len(sch["is_modern_overlay"]) == expected_p
        assert all(isinstance(g, int) and 0 <= g <= 7 for g in sch["col_group_id"])
        assert all(isinstance(b, bool) for b in sch["is_modern_overlay"])
        w5e.validate_v15b_v2_feature_columns_5e(sch["col_names"])
        px_d, ca_d, cb_d, cc_d = expected_dims
        assert slab.array("prices").shape[1] == px_d
        assert slab.array("channel_a_features").shape[1] == ca_d
        assert slab.array("channel_b_features").shape[1] == cb_d
        assert slab.array("channel_c_features").shape[1] == cc_d
        for arr_k in ("prices", "channel_a_features", "channel_b_features", "channel_c_features"):
            assert bool(np.all(np.isfinite(slab.array(arr_k))))
        return sch

    with tempfile.TemporaryDirectory(prefix="w5e_w3_v2_live_") as td:
        td_p = pathlib.Path(td)

        # 3a. 0-ULP Backward Compatibility (`v15_48` default == explicit `v15_48`)
        rec_48_def, _ = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_48_def.v15b",
            ds2_day_range=(17200, 17210),
            protocol_mode=pm_seal,
        )
        rec_48_exp, _ = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_48_exp.v15b",
            ds2_day_range=(17200, 17210),
            protocol_mode=pm_seal,
            feature_profile=fp_48,
        )
        assert rec_48_def.feature_profile == fp_48 and rec_48_def.total_feature_dim == 48
        assert rec_48_def.payload_sha256 == rec_48_exp.payload_sha256
        assert rec_48_def.cache_key_sha256 == rec_48_exp.cache_key_sha256
        with v15b_mod.V15BMmapSlab.open(
            rec_48_def.path, verify_payload_sha256=True, protocol_mode=pm_seal
        ) as s48:
            assert "feature_schema_v2" not in s48.toc["metadata"]

        # 3b. Live US DS2 v2 in Window-2 GFC (`continuous_expanding`, 2008-07-20..2008-07-30)!
        rec_us_gfc, meta_us_gfc = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_v2_gfc.v15b",
            ds2_day_range=(14080, 14090),
            protocol_mode=pm_cont,
            feature_profile=fp_v2,
            enable_market_goldmines=True,
        )
        assert rec_us_gfc.aligned_64b and rec_us_gfc.zero_ulp_roundtrip
        assert rec_us_gfc.feature_profile == fp_v2 and rec_us_gfc.total_feature_dim == 114
        assert rec_us_gfc.feature_schema_sha256 == meta_us_gfc["feature_schema_v2"]["schema_sha256"]
        assert meta_us_gfc["n_gfc_2006_2009_sessions"] >= 7
        with v15b_mod.V15BMmapSlab.open(
            rec_us_gfc.path, verify_payload_sha256=True, protocol_mode=pm_cont
        ) as s_ug:
            _verify_v2_schema_in_slab(
                s_ug,
                expected_p=114,
                expected_dims=(16, 49, 24, 25),
                expected_market="US",
                expected_gold=True,
            )
            ca_ug = np.asarray(s_ug.array("channel_a_features"), dtype=np.float64)
            cb_ug = np.asarray(s_ug.array("channel_b_features"), dtype=np.float64)
            cc_ug = np.asarray(s_ug.array("channel_c_features"), dtype=np.float64)
            rp_ug = np.asarray(s_ug.array("row_ptr"), dtype=np.int64)
            fm_ug = np.asarray(s_ug.array("fm8_partition_ids"), dtype=np.int64)
            # ALL 20/20 GFC context cols live non-zero in 2008 GFC!
            assert int(np.sum(np.any(cc_ug[:, 5:25] != 0.0, axis=0))) == 20
            # Live US 63d factor/rate/credit betas (clean obs_date-aligned KF + DGS10 + BAA-AAA!)
            assert int(np.sum(np.any(cb_ug[:, 12:18] != 0.0, axis=0))) == 6
            assert float(np.mean(cb_ug[:, 12])) > 0.70  # True ~+0.94 market beta (NOT -0.006!)
            assert float(np.mean(cb_ug[:, 16])) > 0.40  # True positive DGS10 rate beta!
            assert float(np.mean(cb_ug[:, 17])) < -0.05  # True negative BAA-AAA credit beta!
            # Live CHANNEL_A_43 extra28!
            assert int(np.sum(np.any(ca_ug[:, 15:43] != 0.0, axis=0))) >= 26
            # Exact FM-8 near-zero mean on bilinear cols (FP32 precision < 5e-4)!
            for s_i in range(int(rp_ug.size - 1)):
                r0, r1 = int(rp_ug[s_i]), int(rp_ug[s_i + 1])
                fm_r = fm_ug[r0:r1]
                for pid in np.unique(fm_r).tolist():
                    m_p = fm_r == int(pid)
                    if int(m_p.sum()) >= 4:
                        assert (
                            float(np.max(np.abs(np.mean(ca_ug[r0:r1][m_p, 43:49], axis=0)))) < 5e-4
                        )
                        assert (
                            float(np.max(np.abs(np.mean(cb_ug[r0:r1][m_p, 18:24], axis=0)))) < 5e-4
                        )

        # Wave 5D Zero-Copy Streamer reads `.v15b` v2 (`P=114`) cleanly!
        with w5d_mod.ActiveCSRZeroCopyStreamer5D(
            rec_us_gfc.path,
            cfg=w5d_mod.ActiveCSRZeroCopyConfig5D(requested_breadth=1024),
        ) as st_ug:
            assert st_ug.protocol_mode == pm_cont
            sl0 = st_ug.slice_session(0)
            assert sl0.arrays["channel_a_features"].shape[1] == 49
            assert sl0.arrays["channel_b_features"].shape[1] == 24
            assert sl0.arrays["channel_c_features"].shape[1] == 25

        # US v2 with enable_market_goldmines=False -> P=102 & distinct cache_key!
        rec_us_ng, _ = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_v2_nogold.v15b",
            ds2_day_range=(17200, 17208),
            protocol_mode=pm_seal,
            feature_profile=fp_v2,
            enable_market_goldmines=False,
        )
        assert rec_us_ng.total_feature_dim == 102
        assert rec_us_ng.cache_key_sha256 != rec_48_def.cache_key_sha256
        with v15b_mod.V15BMmapSlab.open(
            rec_us_ng.path, verify_payload_sha256=True, protocol_mode=pm_seal
        ) as s_ung:
            _verify_v2_schema_in_slab(
                s_ung,
                expected_p=102,
                expected_dims=(16, 49, 12, 25),
                expected_market="US",
                expected_gold=False,
            )

        # 3c. Live CN DS2 v2 (`continuous_expanding` GFC crossing 2009->2010 + EastMoney Two-Clock!)
        p_cn = _SEALED_ROOT / "dataset_v14_complete/panels/CN"
        if (p_cn / "session_epochs.npy").exists():
            rec_cn_v2, meta_cn_v2 = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="CN",
                out_path=td_p / "cn_v2_gfc.v15b",
                ds2_day_range=(14605, 14618),
                protocol_mode=pm_cont,
                feature_profile=fp_v2,
                enable_market_goldmines=True,
            )
            assert rec_cn_v2.aligned_64b and rec_cn_v2.zero_ulp_roundtrip
            assert rec_cn_v2.total_feature_dim == 114
            assert 5.5 < meta_cn_v2["adv_cny_to_usd_ratio"] < 8.5
            em_recs = meta_cn_v2["cn_eastmoney_two_clock_receipts"]
            assert len(em_recs) >= 1
            em_r0 = em_recs[0]
            assert em_r0["matched_tickers"] > 1000
            assert em_r0["future_end_date_rows_separated"] > 10000
            assert em_r0["clock1_tickers_active"] > 500
            assert em_r0["clock2_tickers_with_upcoming_21d_unlock"] > 0
            assert em_r0["dividend_tickers_active"] > 500
            with v15b_mod.V15BMmapSlab.open(
                rec_cn_v2.path, verify_payload_sha256=True, protocol_mode=pm_cont
            ) as s_cn2:
                _verify_v2_schema_in_slab(
                    s_cn2,
                    expected_p=114,
                    expected_dims=(16, 49, 24, 25),
                    expected_market="CN",
                    expected_gold=True,
                )
                cb_cn = np.asarray(s_cn2.array("channel_b_features"), dtype=np.float64)
                cc_cn = np.asarray(s_cn2.array("channel_c_features"), dtype=np.float64)
                # Live EastMoney Two-Clock cols (cb[:, 12:20]) & CN 63d betas (cb[:, 20:24])!
                assert int(np.sum(np.any(cb_cn[:, 12:20] != 0.0, axis=0))) >= 7
                assert int(np.sum(np.any(cb_cn[:, 20:24] != 0.0, axis=0))) == 4
                assert float(np.mean(cb_cn[:, 20])) > 0.80  # True ~+0.98 CN market beta!
                assert float(np.mean(cb_cn[:, 23])) > 0.02  # Clean US->CN lag1 transmission!
                # ALL 20/20 CN GFC context cols live non-zero!
                assert int(np.sum(np.any(cc_cn[:, 5:25] != 0.0, axis=0))) == 20

        # 3d. Live CRYPTO DS2 v2 (`quant34_v2` 32/32 raw + `rep25` 25/25 + `btc_oc` 20/20 = P=114!)
        p_cry = _SEALED_ROOT / "dataset_v14_complete/store/CRYPTO/modern/manifest.json"
        if p_cry.exists():
            rec_cry_v2, meta_cry_v2 = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="CRYPTO",
                out_path=td_p / "crypto_v2.v15b",
                n_train_sessions=140,
                n_cal_sessions=4,
                n_dev_sessions=4,
                protocol_mode=pm_seal,
                feature_profile=fp_v2,
                enable_market_goldmines=True,
            )
            assert rec_cry_v2.aligned_64b and rec_cry_v2.zero_ulp_roundtrip
            assert rec_cry_v2.total_feature_dim == 114
            q34_r = meta_cry_v2["crypto_quant34_v2_receipt"]
            assert q34_r["raw_nonfinite_count"] == 0
            assert q34_r["scaler_train_touched"] is False
            assert q34_r["n_cols"] == 32
            assert q34_r["matched_rows"] > 0
            assert q34_r["banned_blocks_excluded"] == list(w5e.V15B_V2_QUARANTINED_CRYPTO_BLOCKS_3)
            with v15b_mod.V15BMmapSlab.open(
                rec_cry_v2.path, verify_payload_sha256=True, protocol_mode=pm_seal
            ) as s_cr2:
                _verify_v2_schema_in_slab(
                    s_cr2,
                    expected_p=114,
                    expected_dims=(16, 53, 25, 20),
                    expected_market="CRYPTO",
                    expected_gold=True,
                )
                assert any(a["name"] == "quant34_v2_mask" for a in s_cr2.toc["arrays"])
                assert s_cr2.array("quant34_v2_mask").shape == (rec_cry_v2.nnz_total, 32)
                ca_cr = np.asarray(s_cr2.array("channel_a_features"), dtype=np.float64)
                cb_cr = np.asarray(s_cr2.array("channel_b_features"), dtype=np.float64)
                cc_cr = np.asarray(s_cr2.array("channel_c_features"), dtype=np.float64)
                assert int(np.sum(np.any(ca_cr[:, 15:47] != 0.0, axis=0))) >= 24
                # All 25 rep25 (23+ live on early-2014 slice) & 20/20 live TRAIN derivs/onchain!
                assert int(np.sum(np.any(cb_cr != 0.0, axis=0))) >= 23
                assert int(np.sum(np.any(cc_cr != 0.0, axis=0))) == 20

        # 3e. Live Century DS1_US (`1988` post-1986) & DS1_CN (`1994`) v2 (`P=114` exact parity!)
        p_ds1_us = _SEALED_ROOT / "century_purified/US/manifest.json"
        if p_ds1_us.exists():
            rec_d1u, meta_d1u = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="DS1_US",
                out_path=td_p / "ds1_us_v2.v15b",
                n_train_sessions=40,
                n_dev_sessions=40,
                ds1_session_start_idx=16700,
                protocol_mode=pm_seal,
                feature_profile=fp_v2,
                enable_market_goldmines=True,
            )
            assert rec_d1u.aligned_64b and rec_d1u.zero_ulp_roundtrip
            assert rec_d1u.total_feature_dim == 114
            with v15b_mod.V15BMmapSlab.open(
                rec_d1u.path, verify_payload_sha256=True, protocol_mode=pm_seal
            ) as s_d1u:
                sch_d1u = _verify_v2_schema_in_slab(
                    s_d1u,
                    expected_p=114,
                    expected_dims=(16, 49, 24, 25),
                    expected_market="US",
                    expected_gold=True,
                )
                mat_d1u = np.concatenate(
                    [
                        np.asarray(s_d1u.array("prices"), dtype=np.float64),
                        np.asarray(s_d1u.array("channel_a_features"), dtype=np.float64),
                        np.asarray(s_d1u.array("channel_b_features"), dtype=np.float64),
                        np.asarray(s_d1u.array("channel_c_features"), dtype=np.float64),
                    ],
                    axis=1,
                )
                # [W3-P1-02] ZERO false-False & ZERO false-True across ALL 114 columns of DS1_US!
                for j_c, (c_nm, is_m) in enumerate(
                    zip(sch_d1u["col_names"], sch_d1u["is_modern_overlay"], strict=True)
                ):
                    is_nz = bool(np.any(mat_d1u[:, j_c] != 0.0))
                    assert is_nz != is_m, f"DS1_US is_modern_overlay lie on {c_nm}: nz={is_nz}"
                cb_d1u = np.asarray(s_d1u.array("channel_b_features"), dtype=np.float64)
                cc_d1u = np.asarray(s_d1u.array("channel_c_features"), dtype=np.float64)
                # [W3-CARBON-P0-02] Unhedged backward-return beta_63d_mktrf > 0.35 (NOT ~0.0006!)
                b_mkt_d1u = cb_d1u[:, 12]
                assert float(np.mean(b_mkt_d1u[b_mkt_d1u != 0.0])) > 0.35
                assert int(np.sum(np.any(cb_d1u[:, 12:18] != 0.0, axis=0))) == 6
                assert int(np.sum(np.any(cc_d1u[:, 17:25] != 0.0, axis=0))) >= 6

        p_ds1_cn = _SEALED_ROOT / "century_purified/CN/manifest.json"
        if p_ds1_cn.exists():
            rec_d1c, _ = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="DS1_CN",
                out_path=td_p / "ds1_cn_v2.v15b",
                n_train_sessions=40,
                n_dev_sessions=40,
                ds1_session_start_idx=400,
                protocol_mode=pm_seal,
                feature_profile=fp_v2,
                enable_market_goldmines=True,
            )
            assert rec_d1c.aligned_64b and rec_d1c.zero_ulp_roundtrip
            assert rec_d1c.total_feature_dim == 114
            with v15b_mod.V15BMmapSlab.open(
                rec_d1c.path, verify_payload_sha256=True, protocol_mode=pm_seal
            ) as s_d1c:
                sch_d1c = _verify_v2_schema_in_slab(
                    s_d1c,
                    expected_p=114,
                    expected_dims=(16, 49, 24, 25),
                    expected_market="CN",
                    expected_gold=True,
                )
                # [W3-P1-01] Honest CN DS2 slot-parity schema names (ZERO US beta/ALFRED mislabel!)
                assert sch_d1c["col_names"][16 + 49 + 12 : 16 + 49 + 24] == list(
                    (*w5e.V15B_V2_CN_EASTMONEY_8_NAMES, *w5e.V15B_V2_CN_BETAS_4_NAMES)
                )
                mat_d1c = np.concatenate(
                    [
                        np.asarray(s_d1c.array("prices"), dtype=np.float64),
                        np.asarray(s_d1c.array("channel_a_features"), dtype=np.float64),
                        np.asarray(s_d1c.array("channel_b_features"), dtype=np.float64),
                        np.asarray(s_d1c.array("channel_c_features"), dtype=np.float64),
                    ],
                    axis=1,
                )
                # [W3-P1-02] ZERO false-False & ZERO false-True across ALL 114 columns of DS1_CN!
                for j_c, (c_nm, is_m) in enumerate(
                    zip(sch_d1c["col_names"], sch_d1c["is_modern_overlay"], strict=True)
                ):
                    is_nz = bool(np.any(mat_d1c[:, j_c] != 0.0))
                    assert is_nz != is_m, f"DS1_CN is_modern_overlay lie on {c_nm}: nz={is_nz}"
                cb_d1c = np.asarray(s_d1c.array("channel_b_features"), dtype=np.float64)
                b_cn_mkt = cb_d1c[:, 20]
                assert float(np.mean(b_cn_mkt[b_cn_mkt != 0.0])) > 0.80

        # 3f. [W3-R2-P0-01] & [W3-CARBON-R2-P0-02] Sealed 2010 Post-Reserve Boundary Regression!
        # Must NOT crash with RESERVE_2006_2009_SEAL_BREACH[min_allowed_day] AND must emit ZERO
        # obs_day in [13149..14609] and ZERO DGS10/BAA-AAA diffs on obs_day == 14613!
        ep_span_res = np.array(
            [13145, 13146, 13147, 14613, 14614, 14615, 14616, 14617, 14620], dtype=np.int64
        )
        ev_span, _ = w5e._load_us_century_factor_events_and_alfred_5e(
            sealed_root=_SEALED_ROOT,
            ep_target=ep_span_res,
            max_allowed_day=14620,
            load_alfred=False,
            protocol_mode=pm_seal,
        )
        for j_e, (od_e, ad_e, _) in enumerate(ev_span):
            assert not bool(
                np.any((od_e >= w5e.RESERVE_START_EPOCH_DAY) & (od_e <= w5e.RESERVE_END_EPOCH_DAY))
            ), f"Reserve obs_day leaked in factor {j_e}"
            assert not bool(
                np.any((ad_e >= w5e.RESERVE_START_EPOCH_DAY) & (ad_e <= w5e.RESERVE_END_EPOCH_DAY))
            ), f"Reserve avail_day leaked in factor {j_e}"
        # DGS10 (4) & BAA-AAA (5) MUST emit ZERO diffs on 2010-01-04 (14613) under sealed mode!
        assert 14613 not in set(ev_span[4][0].tolist())
        assert 14613 not in set(ev_span[5][0].tolist())

        # Live sealed post-Reserve 2010 US (14613..14635) & CN (14614..14640) v2 materializations!
        rec_us_2010s, _ = w5e.materialize_sealed_slice_to_v15b_5e(
            sealed_root=_SEALED_ROOT,
            market="US",
            out_path=td_p / "us_v2_2010_sealed.v15b",
            ds2_day_range=(14613, 14635),
            protocol_mode=pm_seal,
            feature_profile=fp_v2,
            enable_market_goldmines=True,
        )
        assert rec_us_2010s.aligned_64b and rec_us_2010s.zero_ulp_roundtrip
        assert rec_us_2010s.total_feature_dim == 114
        if (p_cn / "session_epochs.npy").exists():
            rec_cn_2010s, _ = w5e.materialize_sealed_slice_to_v15b_5e(
                sealed_root=_SEALED_ROOT,
                market="CN",
                out_path=td_p / "cn_v2_2010_sealed.v15b",
                ds2_day_range=(14614, 14640),
                protocol_mode=pm_seal,
                feature_profile=fp_v2,
                enable_market_goldmines=True,
            )
            assert rec_cn_2010s.aligned_64b and rec_cn_2010s.zero_ulp_roundtrip
            assert rec_cn_2010s.total_feature_dim == 114

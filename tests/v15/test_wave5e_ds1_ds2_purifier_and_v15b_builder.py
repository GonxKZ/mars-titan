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
        stale_close_pairs=[(int(p["ep"][7]), 2)],
    )
    assert res.enabled
    # All 3 repairs applied
    assert res.vol_raw[3, 0] == 933.0 and res.adv_usd[3, 0] == 29557.5
    assert bool(res.active_mask[12, 5]) and res.close_adj[12, 5] == 295041.0
    assert res.vol_adj[4, 1] == 0.0
    # 0x8610 scrubbed, bit 11 & bit 12 strictly preserved, stale-close masked!
    assert np.all(~res.target_valid_mask[5, :4])
    assert np.all(res.target_valid_mask[6, :3])
    assert not bool(res.target_valid_mask[7, 2])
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
    # Exact PIT CNY->USD conversion: 70M / 7.0 = 10M on t=0..2; 70M / 6.8 on t=3..5!
    assert math.isclose(float(res.adv_usd_true[0, 0]), 10_000_000.0, rel_tol=1e-12)
    assert math.isclose(
        float(res.adv_usd_true[3, 0]),
        70_000_000.0 / 6.8,
        rel_tol=1e-12,
    )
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

    # Missing PIT FX before earliest session fails closed!
    with pytest.raises(w5e.Wave5ESealError):
        w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=ep,
            adv_cny=adv_cny,
            fx_avail_days=np.array([18496, 18498], dtype=np.int64),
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
    assert len(res) >= 6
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
            "blocks/CRYPTO/intraday_traj_v2",
            "v15_clean_data_layer/modeA_pre2024/a.parquet",
        )
    ) == (
        "blocks/CRYPTO/intraday_traj_v2",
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
        fx_avail_days=np.array([18480], dtype=np.int64),
        fx_cny_per_usd=np.array([7.0], dtype=np.float64),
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

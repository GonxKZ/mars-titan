#!/usr/bin/env python3
"""Hostile CPU test suite for Wave 3N — Zero-Gap Frontier Micro-Upgrades (F1..F5)."""

from __future__ import annotations

import ast
import math
import pathlib
import re
from typing import Any
from urllib.parse import quote

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.v15.families import (
    wave3n_frontier_calibration_cautious_oplora_5families as w3n,
)

_MOD_PATH = pathlib.Path(w3n.__file__).resolve()

_HOT_METHODS = {
    "forward",
    "_compute_fp64",
    "_weighted_quantile_fp64",
    "combine",
    "project_pair",
    "step",
    "project_gradient",
    "adaptive_ttt_lrs",
    "hope_memory_step",
    "rotate_so2",
    "update_router_bias_",
    "_etd_phi_weights_fp64",
    "_tabicl_col_encode",
    "_mmr_declustered_retrieve",
}


class _Dummy(nn.Module):
    def __init__(self, family_id: str, *, use_family_attr: bool = False) -> None:
        super().__init__()
        if use_family_attr:
            self.family = family_id
        else:
            self.family_id = family_id
        self.proj = nn.Linear(16, 16)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def _bits(t: Tensor) -> Tensor:
    return t.view(torch.int64) if t.dtype == torch.float64 else t.view(torch.int32)


class _SyncSpy:
    def __init__(
        self,
        mp: pytest.MonkeyPatch,
        methods: tuple[str, ...] = ("item", "tolist", "numpy", "__bool__", "cpu"),
    ) -> None:
        self.calls: list[str] = []
        for name in methods:
            orig = getattr(torch.Tensor, name)

            def _wrap(
                self_t: Tensor,
                *a: Any,
                _o: Any = orig,
                _n: str = name,
                **k: Any,
            ) -> Any:
                self.calls.append(_n)
                return _o(self_t, *a, **k)

            mp.setattr(torch.Tensor, name, _wrap)


# ---------------------------------------------------------------------------
# 1. Static purity, zero asserts, zero banned tokens, zero hot-path host syncs
# ---------------------------------------------------------------------------


def test_01_static_purity_and_zero_hot_path_syncs() -> None:
    raw = _MOD_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in raw
    src = raw.decode("utf-8")
    banned_cloud = "|".join(
        [
            "co" + "lab",
            "kag" + "gle",
            "run" + "pod",
            "vast" + r"\.ai",
            "modal" + r"\.com",
        ]
    )
    assert re.search(banned_cloud, src, re.IGNORECASE) is None
    tree = ast.parse(src)
    assert [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    banned = {
        "half",
        "bfloat16",
        "float16",
        "scatter_add_",
        "index_add_",
        "float8_e4m3fn",
    }
    attrs = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
    assert [a for a in attrs if a in banned] == []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            for nm in names:
                assert "wave3" not in nm and not nm.startswith("mars_titan")
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _HOT_METHODS:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in (
                    "item",
                    "tolist",
                    "numpy",
                    "cpu",
                ):
                    offenders.append(f"{node.name}:{sub.attr}")
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "bool"
                ):
                    offenders.append(f"{node.name}:bool()")
    assert offenders == [], offenders


# ---------------------------------------------------------------------------
# 2. Seven non-vacuous universal Z3 5.5.0 SMT proofs
# ---------------------------------------------------------------------------


def test_02_z3_seven_non_vacuous_universal_proofs() -> None:
    proofs = w3n.run_z3_wave3n_formal_proofs()
    assert len(proofs) == 7
    for name, rec in proofs.items():
        assert rec == {"premises": "sat", "negation": "unsat", "proved": True}, name


# ---------------------------------------------------------------------------
# 3. Mode-A + full-sequence Reserve-bridging seals & 38-attack firewall
# ---------------------------------------------------------------------------


def test_03_mode_a_reserve_bridge_seals_and_38_attack_firewall() -> None:
    assert w3n.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    w3n.validate_mode_a_epochs_3n(np.array([-16071, 0, 13148], dtype=np.int64))
    w3n.validate_mode_a_epochs_3n(np.array([14610, 17149, 18627], dtype=np.int64))
    for bad in (
        [-16072],
        [13149],
        [14000],
        [14609],
        [18628],
        [19722],
        [19723],
        [13148, 14610],
        [14610, 13148],
        [13140, 14620],
    ):
        with pytest.raises(w3n.Wave3NSealError):
            w3n.validate_mode_a_epochs_3n(np.array(bad, dtype=np.int64))
    with pytest.raises(w3n.Wave3NSealError, match="MODE_B"):
        w3n.validate_mode_a_epochs_3n(np.array([19723], dtype=np.int64))
    # Origin + mat_days Reserve-spanning rejected
    with pytest.raises(w3n.Wave3NSealError):
        w3n.validate_mode_a_epochs_3n(
            np.array([13140, 13145], dtype=np.int64),
            mat_days=np.array([13146, 14615], dtype=np.int64),
        )
    # Config __post_init__ fail-closed
    with pytest.raises(w3n.Wave3NFamilyError):
        w3n.Wave3NConfig(family_id="F99")
    with pytest.raises(w3n.Wave3NContractError):
        w3n.Wave3NConfig(active_fm8_codes=(19,))
    with pytest.raises(w3n.Wave3NContractError):
        w3n.Wave3NConfig(latent_dim=7)

    enc20 = "mode_b"
    for _ in range(20):
        enc20 = quote(enc20, safe="")
    nested = "%" + "25" * 19 + "2e%2e/eval.parquet"
    attacks = [
        "data/price-raw/us.parquet",
        "data/price_raw/us.parquet",
        "static-gics.parquet",
        "static-sic.parquet",
        "x_rescued-fp32.parquet",
        "data/rescued-fp-32.parquet",
        "per-asset-session-rescued.parquet",
        "preds-eval_F1.parquet",
        "data/\u200bmode_a.parquet",
        "data/ev\u200bal.parquet",
        "data/res\u200berve.parquet",
        "data/\u00e9val.parquet",
        "data/fin\x7fra.parquet",
        "data/%7fmode_a.parquet",
        "data/%e2%80%8beval.parquet",
        "../secrets/mode_a.parquet",
        "data/./train.parquet",
        "~/secret.parquet",
        "data/" + enc20 + ".parquet",
        nested,
        "data/2021eval.parquet",
        "data/2021evalv2.parquet",
        "data/2007reserve.parquet",
        "scaler_train.json",
        "scaler-train.json",
        "intraday_10tf.parquet",
        "intraday_10tf_v2.parquet",
        "mode-b/us.parquet",
        "eval2021.parquet",
        "reserve2007.parquet",
        "holdout_2024.parquet",
        "omni_5fam.parquet",
        "\uff4d\uff4f\uff44\uff45\uff3f\uff42.parquet",
        "data/\x07bell.parquet",
        "data/a\x00b.parquet",
        "C:\\..\\x.parquet",
        "data/finra_cnms.parquet",
        "ext/quantmind_v1.parquet",
        "data/eval1.parquet",
        "data/reserve2.parquet",
        "data/post_2023.parquet",
        "data/post_2024.parquet",
        "~root/secret/train.parquet",
        "data/test_2024.parquet",
        "data/optionmetrics_us.parquet",
        "data/polygon_quotes.parquet",
        "data/taq_trades.parquet",
        "data/bloomberg_bars.parquet",
        "data/refinitiv_tick.parquet",
        "data/tier_b_panel.parquet",
        "data/tier-c/daily.parquet",
        "data/post_2021.parquet",
        "data/mode2024b.parquet",
        "data/~user/train.parquet",
        "C:\\Users\\gonzalo\\~\\panel.parquet",
        "data/2006_2009/us_daily.parquet",
        "data/2021_2023/us_daily.parquet",
        "data/oos_panel.parquet",
        "data/val_2022.parquet",
        "data/validation_split.parquet",
        "data/wrds/crsp_daily.parquet",
        "data/compustat/fundq.parquet",
        "data/sec_edgar/filings.parquet",
        "data/databento/xnas.parquet",
        "data/tiingo/eod.parquet",
        "data/yahoo_finance/spy.parquet",
    ]
    assert len(attacks) >= 64
    with pytest.raises(w3n.Wave3NPrecisionError):
        w3n.RegimeWeightedCRC3N(alpha=np.float16(0.1))  # type: ignore[arg-type]
    for a in attacks:
        with pytest.raises(w3n.Wave3NSealError):
            w3n.validate_source_firewall_3n(a)
    clean = (
        "sealed_v15_mode_a_wave3n",
        "market_session_1m_rescued_fp64.parquet",
        "reports/evaluate_plan.json",
        "us_10yr_daily.parquet",
        "top10_equities_daily.parquet",
        "data/test_2017_cal.parquet",
        "data/backtest_2019_dev.parquet",
        "data/post_2010_recovery.parquet",
    )
    assert w3n.validate_source_firewall_3n(clean) == clean


# ---------------------------------------------------------------------------
# 4. Pillar 1: Pre-Rank Energy Score + Regime-Weighted CRC + Causal FracDiff
# ---------------------------------------------------------------------------


def test_04_prerank_energy_score_crc_and_causal_fracdiff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    mh = w3n.MultivariatePreRankEnergyScore3N(estimator="nrg", w_prerank=0.5)
    sc = torch.randn(2, 10, 4, 4, dtype=torch.float64, requires_grad=True)
    tg = torch.randn(2, 10, 4, dtype=torch.float64)
    sg = torch.rand(2, 10, dtype=torch.float64) + 0.05
    pid = torch.tensor(
        [[17, 17, 17, 17, 17, 35, 35, 35, 35, -1]] * 2,
        dtype=torch.int64,
    )
    # 0-ULP 2^k scale equivariance + zero host syncs (on _compute_fp64)
    o1 = mh(sc, tg, sg, pid)
    o2 = mh(sc * 128.0, tg * 128.0, sg * 128.0, pid)
    assert torch.equal(_bits(o1["total"]), _bits(o2["total"]))
    assert float(o1["energy_mh"].detach()) >= -1e-12
    assert float(o1["prerank"].detach()) >= 0.0
    # FM-8 isolation: shocking CN=35 leaves US=17 u_prerank bit-exact identical
    tg_cn = tg.clone()
    tg_cn[:, 5:9] += 1e4
    o_cn = mh(sc, tg_cn, sg, pid)
    assert torch.equal(_bits(o1["u_prerank"][:, :5]), _bits(o_cn["u_prerank"][:, :5]))
    # NaN-masked row + collapsed identical scenarios -> finite loss & 0 NaN grads + autocast 0-ULP
    sc_nan = torch.zeros(2, 10, 4, 4, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        sc_nan[0, 9] = float("nan")
    tg32 = torch.zeros(2, 10, 4, dtype=torch.float32)
    sg32 = torch.ones(2, 10, dtype=torch.float32)
    vm = torch.ones(2, 10, dtype=torch.bool)
    vm[0, 9] = False
    ref32 = mh(sc_nan, tg32, sg32, pid, valid_mask=vm)["total"]
    spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        amb32 = mh(sc_nan, tg32, sg32, pid, valid_mask=vm)["total"]
    assert spy.calls == []
    monkeypatch.undo()
    assert torch.equal(_bits(ref32), _bits(amb32))
    amb32.backward()
    assert sc_nan.grad is not None and bool(torch.isfinite(sc_nan.grad).all())
    # N = 0 edge case + Mode-B maturity seal + enabled=False 0.0
    o_n0 = mh(
        torch.zeros(1, 0, 4, 4, dtype=torch.float64),
        torch.zeros(1, 0, 4, dtype=torch.float64),
        torch.zeros(1, 0, dtype=torch.float64),
        torch.zeros(1, 0, dtype=torch.int64),
    )
    assert float(o_n0["total"].detach()) == 0.0
    with pytest.raises(w3n.Wave3NSealError):
        mh(
            sc,
            tg,
            sg,
            pid,
            target_mat_day=torch.full((2, 10, 4), 17000),
            cutoff_day=19723,
        )
    # Pre-filter Mode-A domain seal: EVAL/Mode-B timestamps rejected even when > cutoff_day!
    tmd_leak = torch.full((2, 10, 4), 17000, dtype=torch.int64)
    tmd_leak[0, 0, 2] = 18700
    tmd_leak[0, 0, 3] = 19725
    with pytest.raises(w3n.Wave3NSealError):
        mh(sc, tg, sg, pid, target_mat_day=tmd_leak, cutoff_day=17500)
    mh_off = w3n.MultivariatePreRankEnergyScore3N(enabled=False)
    assert float(mh_off(sc, tg, sg, pid)["total"]) == 0.0
    # Regime-Weighted CRC: Day-1 crisis widening + future-residual 0-ULP immunity + Mode-B seal
    crc = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=0.5)
    h_res = torch.tensor([0.01] * 15 + [0.20] * 15 + [999.0] * 5, dtype=torch.float64)
    h_reg = torch.cat(
        [torch.zeros(15, 2), torch.full((15, 2), 3.0), torch.zeros(5, 2)],
    ).to(torch.float64)
    h_days = torch.tensor(
        list(range(17000, 17030)) + [17050, 17051, 17052, 17053, 17054],
    )
    q_calm, ess_calm = crc(
        h_res,
        h_reg,
        h_days,
        torch.zeros(2, dtype=torch.float64),
        17050,
    )
    q_crisis, _ = crc(
        h_res,
        h_reg,
        h_days,
        torch.full((2,), 3.0, dtype=torch.float64),
        17050,
    )
    assert float(q_crisis) > 10.0 * float(q_calm) and float(ess_calm) > 1.0
    h_res_fut = h_res.clone()
    h_res_fut[30:] = float("nan")
    q_calm2, _ = crc(
        h_res_fut,
        h_reg,
        h_days,
        torch.zeros(2, dtype=torch.float64),
        17050,
    )
    assert torch.equal(_bits(q_calm), _bits(q_calm2))
    with pytest.raises(w3n.Wave3NSealError):
        crc(h_res, h_reg, h_days, torch.zeros(2, dtype=torch.float64), 19723)
    # CRC pre-filter Mode-A domain seal + negative residual & zero-matured cold-start guards
    with pytest.raises(w3n.Wave3NSealError):
        crc(
            torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
            torch.zeros(3, 2, dtype=torch.float64),
            torch.tensor([17000, 18700, 19725], dtype=torch.int64),
            torch.zeros(2, dtype=torch.float64),
            17500,
        )
    with pytest.raises(w3n.Wave3NContractError):
        crc(
            torch.tensor([-0.5, 0.1, 0.2], dtype=torch.float64),
            torch.zeros(3, 2, dtype=torch.float64),
            torch.tensor([17000, 17001, 17002], dtype=torch.int64),
            torch.zeros(2, dtype=torch.float64),
            17050,
        )
    with pytest.raises(w3n.Wave3NContractError):
        crc(
            torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
            torch.zeros(3, 2, dtype=torch.float64),
            torch.tensor([17010, 17011, 17012], dtype=torch.int64),
            torch.zeros(2, dtype=torch.float64),
            17005,
        )
    # Causal FracDiff: 0-ULP future immunity, d=0/OFF -0.0 identity, & TRAIN-only d* fit
    xf = torch.randn(2, 32, 5, dtype=torch.float64)
    xf[0, 0, 0] = -0.0
    assert torch.equal(_bits(w3n.causal_fracdiff_3n(xf, d=0.0)), _bits(xf))
    assert torch.equal(
        _bits(w3n.CausalFracDiff3N(d=0.35, enabled=False)(xf)),
        _bits(xf),
    )
    xf_fut = xf.clone()
    xf_fut[:, 18:] += 1e5
    assert torch.equal(
        _bits(w3n.causal_fracdiff_3n(xf, d=0.35)[:, :18]),
        _bits(w3n.causal_fracdiff_3n(xf_fut, d=0.35)[:, :18]),
    )
    rng = np.random.default_rng(7)
    rw = np.cumsum(rng.standard_normal(120))
    d_star = w3n.fit_causal_fracdiff_d_star_fp64(
        rw,
        np.arange(16000, 16120, dtype=np.int64),
    )
    assert 0.15 <= d_star <= 0.45
    with pytest.raises(w3n.Wave3NSealError):
        w3n.fit_causal_fracdiff_d_star_fp64(rw, np.arange(19700, 19820, dtype=np.int64))
    # #1934 strict FP32/FP64 in fit_causal_fracdiff_d_star_fp64 (reject fp16/bool/int/masked/mv)
    ep_ok = np.arange(16000, 16120, dtype=np.int64)
    for bad_series in (
        rw.astype(np.float16),
        np.ones(120, dtype=np.bool_),
        np.arange(120, dtype=np.int64),
        np.ma.masked_array(rw, mask=np.zeros(120, dtype=bool)),
        memoryview(rw),
    ):
        with pytest.raises(w3n.Wave3NPrecisionError):
            w3n.fit_causal_fracdiff_d_star_fp64(bad_series, ep_ok)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Pillar 2: >=50-Step Aux-Only FAMO + Return-Protected CAGrad + Stage Gate
# ---------------------------------------------------------------------------


def test_05_ema_aux_famo_return_cagrad_and_5check_stage_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Forbids ema_window < 50 AND forbids return tasks inside FAMO (#1668 Theorem 2.1)
    with pytest.raises(w3n.Wave3NContractError):
        w3n.EMAAuxOnlyFAMO3N(("vol_5d", "amihud_5d"), ema_window=10)
    for bad_name in ("return", "ret", "alpha", "id1", "on1", "target_return"):
        with pytest.raises(w3n.Wave3NContractError):
            w3n.EMAAuxOnlyFAMO3N(("vol_5d", bad_name), ema_window=50)
    famo = w3n.EMAAuxOnlyFAMO3N(
        ("vol_5d", "dv_5d", "amihud_5d"),
        ema_window=50,
        w_min=0.10,
    )
    assert abs(float(famo.weights().sum()) - 1.0) < 1e-12
    famo.eval()
    l_snap = famo.logits.clone()
    famo.update_ema_(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    assert torch.equal(_bits(famo.logits), _bits(l_snap))  # .eval() 0-ULP immutable
    famo.train()
    famo.update_ema_(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    famo.update_ema_(torch.tensor([0.5, 2.0, 3.0], dtype=torch.float64))
    w_after = famo.weights()
    assert bool((w_after >= 0.10 - 1e-12).all())
    assert abs(float(w_after.sum()) - 1.0) < 1e-12
    # Return-Protected SharedExpertCAGrad: <d_safe, g_ret> >= ||g_ret||^2 + grad_accum + 0 syncs
    cag = w3n.ReturnProtectedSharedExpertCAGrad3N(lambda_aux=0.8)
    gr = torch.tensor([1.5, -0.5, 0.25], dtype=torch.float64)
    ga = torch.tensor(
        [-10.0, 3.0, -4.0],
        dtype=torch.float64,
    )  # conflicting auxiliary grad
    g_prev = torch.tensor([0.1, 0.2, -0.3], dtype=torch.float64)
    spy = _SyncSpy(monkeypatch)
    d_safe = cag.project_pair(gr, ga)
    d_acc = cag.project_pair(gr, ga, g_prev=g_prev)
    assert spy.calls == []
    monkeypatch.undo()
    assert float((d_safe * gr).sum()) >= float((gr * gr).sum()) - 1e-12
    assert float((d_acc - (g_prev + d_safe)).abs().max()) < 1e-15
    gr_nz = torch.tensor([-0.0, 1.0], dtype=torch.float64)
    assert torch.equal(
        _bits(
            w3n.ReturnProtectedSharedExpertCAGrad3N(enabled=False).project_pair(
                gr_nz,
                ga[:2],
            ),
        ),
        _bits(gr_nz),
    )
    # 5-Check Fail-Closed CAL Pareto Stage Gate + WiSE-FT 0-ULP -0.0 rollback
    gate = w3n.Wave5CALParetoStageGate3N(min_universe=3110)
    prev_m = w3n.CALStageMetrics3N(
        jepa_cal=2.0,
        crps_pl=0.0100,
        mse_vol_std=1.000,
        hac_dm_t=0.0,
        cal_slope=1.00,
        ece_10bin=0.020,
        rankic_cs=0.020,
        dir_mcc=0.030,
        bal_acc=0.515,
        kkt_net_utility=0.50,
        white_noise_turnover=0.0,
        n_universe=3110,
    )
    good_m = w3n.CALStageMetrics3N(
        jepa_cal=2.015,
        crps_pl=0.0098,
        mse_vol_std=0.998,
        hac_dm_t=1.20,
        cal_slope=1.02,
        ece_10bin=0.019,
        rankic_cs=0.024,
        dir_mcc=0.035,
        bal_acc=0.520,
        kkt_net_utility=0.62,
        white_noise_turnover=0.0,
        n_universe=3110,
    )
    cal_days = np.arange(17150, 17500, dtype=np.int64)
    v_ok = gate.evaluate(
        pretrain_jepa_cal=2.0,
        prev=prev_m,
        cand=good_m,
        cal_days=cal_days,
        cal_end_day=17531,
    )
    assert v_ok["passed"] is True and v_ok["alpha_star"] == 1.0
    # Failing ANY single check snaps alpha_star -> 0.0
    bad_jepa = w3n.CALStageMetrics3N(
        **{**good_m.__dict__, "jepa_cal": 2.05},
    )  # +2.5% drift
    bad_slope = w3n.CALStageMetrics3N(**{**good_m.__dict__, "cal_slope": 1.35})
    bad_bal = w3n.CALStageMetrics3N(**{**good_m.__dict__, "bal_acc": 0.500})
    bad_wn = w3n.CALStageMetrics3N(**{**good_m.__dict__, "white_noise_turnover": 0.01})
    for bm in (bad_jepa, bad_slope, bad_bal, bad_wn):
        vb = gate.evaluate(
            pretrain_jepa_cal=2.0,
            prev=prev_m,
            cand=bm,
            cal_days=cal_days,
            cal_end_day=17531,
        )
        assert vb["passed"] is False and vb["alpha_star"] == 0.0
    # Rejects silent N=256 truncation AND DEV peek (> cal_end_day)
    trunc_m = w3n.CALStageMetrics3N(**{**good_m.__dict__, "n_universe": 256})
    with pytest.raises(w3n.Wave3NContractError):
        gate.evaluate(
            pretrain_jepa_cal=2.0,
            prev=prev_m,
            cand=trunc_m,
            cal_days=cal_days,
            cal_end_day=17531,
        )
    with pytest.raises(w3n.Wave3NSealError):
        gate.evaluate(
            pretrain_jepa_cal=2.0,
            prev=prev_m,
            cand=good_m,
            cal_days=np.arange(17500, 17600, dtype=np.int64),
            cal_end_day=17531,
        )
    # Rejects pre-2017 DS1/TRAIN epochs masquerading as CAL (< cal_start_day=17150)
    with pytest.raises(w3n.Wave3NSealError):
        gate.evaluate(
            pretrain_jepa_cal=2.0,
            prev=prev_m,
            cand=good_m,
            cal_days=np.array([-10000, -9999], dtype=np.int64),
            cal_end_day=17531,
        )
    # WiSE-FT alpha_star=0.0 is literal 0-ULP -0.0 rollback
    s_prev = {"w": torch.tensor([-0.0, 1.5], dtype=torch.float64)}
    s_cand = {"w": torch.tensor([0.5, -2.0], dtype=torch.float64)}
    s_rb = w3n.wise_ft_interpolate_state_dict(s_prev, s_cand, 0.0)
    assert torch.equal(_bits(s_rb["w"]), _bits(s_prev["w"]))


# ---------------------------------------------------------------------------
# 6. Pillar 3: DampedCautiousNorMuonSF3N (FP32 buf, CWD, KMZ, ReDo, SF)
# ---------------------------------------------------------------------------


def test_06_damped_cautious_normuon_fp32_buf_cwd_kmz_redo_and_sf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(1)
    # Strict FP32 persistent buffer <= 12.05 B/param (fixes #1668 FP64 bloat!)
    w32 = nn.Parameter(torch.randn(128, 128, dtype=torch.float32))
    b32 = nn.Parameter(torch.randn(128, dtype=torch.float32))
    opt32 = w3n.DampedCautiousNorMuonSF3N(
        [w32, b32],
        lr=5e-2,
        adam_lr=1e-2,
        weight_decay=1e-2,
        p_active=500_000_000,
        n_eff=8_440_000.0,
        cautious_wd=True,
        schedule_free_beta=0.0,
    )
    assert opt32.effective_wd > 1e-2  # KMZ scaling kicked in
    w32.grad = torch.randn_like(w32)
    b32.grad = torch.randn_like(b32)
    spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
    opt32.step()
    assert spy.calls == []
    monkeypatch.undo()
    assert opt32.state[w32]["buf"].dtype == torch.float32
    assert opt32.state[b32]["m"].dtype == torch.float32
    assert opt32.persistent_state_bytes_per_param() <= 12.15
    # CWD sign-alignment: coordinates where upd * w < 0 receive ZERO weight decay
    p_cwd = nn.Parameter(torch.tensor([-2.0, 2.0], dtype=torch.float64))
    p_cwd.grad = torch.tensor([1.0, 1.0], dtype=torch.float64)
    opt_cwd = w3n.DampedCautiousNorMuonSF3N(
        [p_cwd], lr=0.1, adam_lr=0.1, weight_decay=0.5, cautious_wd=True
    )
    opt_cwd.step()
    # Coord 0: u*w = -2 < 0 (no WD -> -2.1); coord 1: u*w = +2 > 0 (WD applied!)
    assert abs(float(p_cwd.detach()[0]) - (-2.1)) < 1e-6
    assert float(p_cwd.detach()[1]) < 1.9 - 0.05
    # 2D Muon CWD: diag([-2, +2]) with grad=I -> [0,0] has u*w<0 (0 WD), [1,1] has u*w>0 (WD!)
    w2_cwd = nn.Parameter(torch.diag(torch.tensor([-2.0, 2.0], dtype=torch.float64)))
    w2_nowd = nn.Parameter(w2_cwd.detach().clone())
    w2_cwd.grad = torch.eye(2, dtype=torch.float64)
    w2_nowd.grad = torch.eye(2, dtype=torch.float64)
    w3n.DampedCautiousNorMuonSF3N(
        [w2_cwd],
        lr=0.1,
        weight_decay=0.5,
        cautious_wd=True,
    ).step()
    w3n.DampedCautiousNorMuonSF3N(
        [w2_nowd],
        lr=0.1,
        weight_decay=0.0,
        cautious_wd=True,
    ).step()
    assert abs(float(w2_cwd.detach()[0, 0]) - float(w2_nowd.detach()[0, 0])) < 1e-12
    assert float(w2_cwd.detach()[1, 1]) < float(w2_nowd.detach()[1, 1]) - 0.05
    # ReDo surgical reset: Step-1 zero-init guard blocks step < 2, activates at step >= 2
    w_step1 = w32.detach().clone()
    scores = torch.ones(128, dtype=torch.float32)
    scores[0] = 0.001
    dormant_s1 = opt32.surgical_redo_reset_(w32, scores, dormant_ratio=0.05, seed=9)
    assert not bool(dormant_s1.any())
    assert torch.equal(_bits(w32.detach()), _bits(w_step1))
    # Advance to step 2 -> ReDo resets ONLY row 0 + zeros buf, preserves rows 1: 0-ULP
    w32.grad = torch.randn_like(w32)
    b32.grad = torch.randn_like(b32)
    opt32.step()
    w_before = w32.detach().clone()
    dormant = opt32.surgical_redo_reset_(w32, scores, dormant_ratio=0.05, seed=9)
    assert bool(dormant[0]) and not bool(dormant[1:].any())
    assert not torch.equal(w32.detach()[0], w_before[0])
    assert torch.equal(_bits(w32.detach()[1:]), _bits(w_before[1:]))
    assert float(opt32.state[w32]["buf"][0].abs().max()) == 0.0
    # Schedule-Free eval_params_ / train_params_ bit-exact roundtrip + eval-mode guard + sfb effect
    p_sf = nn.Parameter(torch.randn(8, 8, dtype=torch.float64))
    opt_sf = w3n.DampedCautiousNorMuonSF3N([p_sf], lr=0.05, schedule_free_beta=0.9)
    for _ in range(3):
        p_sf.grad = torch.randn_like(p_sf)
        opt_sf.step()
    y_snap = p_sf.detach().clone()
    opt_sf.eval_params_()
    assert not torch.equal(p_sf.detach(), y_snap)
    p_sf.grad = torch.randn_like(p_sf)
    with pytest.raises(w3n.Wave3NContractError):
        opt_sf.step()
    with pytest.raises(w3n.Wave3NContractError):
        opt_sf.surgical_redo_reset_(p_sf, torch.ones(8, dtype=torch.float64))
    opt_sf.train_params_()
    assert torch.equal(_bits(p_sf.detach()), _bits(y_snap))
    # Distinct schedule_free_beta (0.05 vs 0.95) produce distinct eval & train trajectories
    p_a = nn.Parameter(torch.randn(6, 6, dtype=torch.float64))
    p_b = nn.Parameter(p_a.detach().clone())
    oa = w3n.DampedCautiousNorMuonSF3N([p_a], lr=0.05, schedule_free_beta=0.05)
    ob = w3n.DampedCautiousNorMuonSF3N([p_b], lr=0.05, schedule_free_beta=0.95)
    for step_i in range(6):
        g_step = torch.randn(6, 6, dtype=torch.float64) * (1.0 + 0.2 * step_i)
        p_a.grad = g_step.clone()
        p_b.grad = g_step.clone()
        oa.step()
        ob.step()
    assert float((p_a.detach() - p_b.detach()).abs().max()) > 1e-4
    oa.eval_params_()
    ob.eval_params_()
    assert float((p_a.detach() - p_b.detach()).abs().max()) > 1e-4
    oa.train_params_()
    ob.train_params_()
    # enabled=False -> 0-ULP untouched; #1934 rejects fp16
    p_off = nn.Parameter(torch.randn(8, 8, dtype=torch.float64))
    p_off_snap = p_off.detach().clone()
    opt_off = w3n.DampedCautiousNorMuonSF3N([p_off], enabled=False)
    p_off.grad = torch.randn_like(p_off)
    opt_off.step()
    assert torch.equal(_bits(p_off.detach()), _bits(p_off_snap))
    with pytest.raises(w3n.Wave3NPrecisionError):
        w3n.DampedCautiousNorMuonSF3N(
            [nn.Parameter(torch.zeros(4, 4, dtype=torch.float16))],
        )


# ---------------------------------------------------------------------------
# 7. Pillar 4: OPLoRA Top-r Pretrain Null-Space Consolidation
# ---------------------------------------------------------------------------


def test_07_oplora_top_r_null_space_consolidation_and_odd_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(2)
    # Works on odd non-power-of-2 width D_in = 65
    acts = torch.randn(128, 65, dtype=torch.float64)
    vr = w3n.fit_pretrain_subspace_fp64(
        acts, rank_frac=0.10, train_epochs=np.arange(16000, 16128, dtype=np.int64)
    )
    assert vr.shape == (65, 7)  # ceil(0.10 * 65) = 7
    assert float((vr.T @ vr - torch.eye(7, dtype=torch.float64)).abs().max()) < 1e-12
    opl = w3n.OPLoRANullSpaceConsolidator3N(vr, eps_null=0.02)
    g_raw = torch.randn(16, 65, dtype=torch.float64)
    g_core = (g_raw @ vr) @ vr.T
    g_perp = g_raw - g_core
    spy = _SyncSpy(monkeypatch)
    g_safe = opl.project_gradient(g_raw)
    assert spy.calls == []
    monkeypatch.undo()
    # Exact attenuation eps_null on core + exact 100% plasticity on orthogonal complement
    assert float(((g_safe @ vr) - 0.02 * (g_raw @ vr)).abs().max()) < 1e-12
    assert float((opl.project_gradient(g_perp) - g_perp).abs().max()) < 1e-12
    assert float(g_safe.pow(2).sum()) <= float(g_raw.pow(2).sum()) + 1e-12
    # enabled=False -> 0-ULP -0.0 passthrough; Mode-B train_epochs rejected; fp16 rejected
    g_nz = g_raw.clone()
    g_nz[0, 0] = -0.0
    assert torch.equal(
        _bits(
            w3n.OPLoRANullSpaceConsolidator3N(vr, enabled=False).project_gradient(g_nz),
        ),
        _bits(g_nz),
    )
    with pytest.raises(w3n.Wave3NSealError):
        w3n.fit_pretrain_subspace_fp64(
            acts,
            train_epochs=np.arange(19700, 19828, dtype=np.int64),
        )
    with pytest.raises(w3n.Wave3NPrecisionError):
        opl.project_gradient(torch.zeros(4, 65, dtype=torch.float16))
    # Underdetermined N < D_in uses thin SVD + caps rank to numerical rank (0 nullspace frozen!)
    acts_ud = torch.randn(8, 512, dtype=torch.float64)
    vr_ud = w3n.fit_pretrain_subspace_fp64(acts_ud, rank_frac=0.10)
    assert vr_ud.shape == (512, 8)
    assert float(torch.linalg.svdvals(acts_ud @ vr_ud).min()) > 0.1
    with pytest.raises(w3n.Wave3NContractError):
        w3n.fit_pretrain_subspace_fp64(torch.zeros(16, 32, dtype=torch.float64))


# ---------------------------------------------------------------------------
# 8. Pillar 5: Five Strictly Standalone Family Upgrades (F1..F5, #419)
# ---------------------------------------------------------------------------


def test_08_f1_f2_f3_standalone_causality_kv_shared_ptrs_and_eval_immutability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(3)
    # F1: Qwen3 G1 causality + Hope 3-clock TTT-E2E mat_day < cur_day & ordered LRs
    f1 = w3n.F1G1GateHopeTTT3N(16, n_heads=2, dtype=torch.float64)
    x = torch.randn(2, 10, 16, dtype=torch.float64)
    spy = _SyncSpy(monkeypatch)
    y1 = f1(x)
    assert spy.calls == []
    monkeypatch.undo()
    xf = x.clone()
    xf[:, 6:] += 1e5
    assert torch.equal(_bits(y1[:, :6]), _bits(f1(xf)[:, :6]))
    lrs = f1.adaptive_ttt_lrs(x)
    assert bool((lrs[..., 0] >= lrs[..., 1]).all()) and bool(
        (lrs[..., 1] >= lrs[..., 2]).all(),
    )
    mems = tuple(torch.randn(2, 6, 16, dtype=torch.float64) for _ in range(3))
    mems[0][0, 0, 0] = -0.0
    v = torch.randn(2, 6, 16, dtype=torch.float64)
    # Immature mat_day >= cur_day -> 0-ULP untouched
    m_imm = f1.hope_memory_step(
        mems,
        v,
        torch.full((2, 6), 5.0, dtype=torch.float64),
        torch.full((2, 6), 17100),
        17100,
    )
    assert all(torch.equal(_bits(m_imm[k]), _bits(mems[k])) for k in range(3))
    with pytest.raises(w3n.Wave3NSealError):
        f1.hope_memory_step(
            mems,
            v,
            torch.full((2, 6), 5.0, dtype=torch.float64),
            torch.full((2, 6), 17000),
            19723,
        )
    # Pre-filter Mode-A domain seal on F1 hope_memory_step (Mode-B rejected even when > cur_day)
    md_mb = torch.full((2, 6), 17000, dtype=torch.int64)
    md_mb[0, 1] = 19725
    with pytest.raises(w3n.Wave3NSealError):
        f1.hope_memory_step(
            mems,
            v,
            torch.full((2, 6), 5.0, dtype=torch.float64),
            md_mb,
            17500,
        )
    # F2: vol-clock SO(2) unitary norm, full d//2 omega0 grads, dt==0 guard, panel FM-8 isolation
    with pytest.raises(w3n.Wave3NContractError):
        w3n.F2VolClockMamba3MIMO3N.rotate_so2(
            torch.zeros(2, 4, 3, dtype=torch.float64),
            torch.zeros(2, 4, dtype=torch.float64),
        )
    with pytest.raises(w3n.Wave3NContractError):
        w3n.F2VolClockMamba3MIMO3N.rotate_so2(
            torch.zeros(2, 4, 2, dtype=torch.float64),
            torch.zeros(2, 5, dtype=torch.float64),
        )
    f2 = w3n.F2VolClockMamba3MIMO3N(
        16,
        mimo_rank=4,
        unitary_mode=True,
        dtype=torch.float64,
    )
    dv = torch.rand(2, 10, dtype=torch.float64) + 0.1
    y2 = f2(x, dv)
    y2.pow(2).mean().backward()
    assert f2.omega0.grad is not None and bool((f2.omega0.grad.abs() > 0).all())
    dv_z = dv.clone()
    dv_z[:, 3] = 0.0
    x_p = x.clone()
    x_p[:, 3] += 1e4
    assert torch.equal(_bits(f2(x, dv_z)[:, 4:]), _bits(f2(x_p, dv_z)[:, 4:]))
    xp = torch.randn(1, 3, 6, 16, dtype=torch.float64)
    pid_p = torch.tensor([[17, 35, -1]], dtype=torch.int64)
    with pytest.raises(w3n.Wave3NContractError):
        f2(xp, dtau_vol=torch.ones(18, 1, dtype=torch.float64))
    # F3: Ouro depth-entropy reg + T-LoopFormer independent KV + shared Q/O/FFN ptrs + .eval() bias
    f3 = w3n.F3OuroTLoopFormerMoE3N(
        16,
        n_heads=2,
        n_experts=4,
        max_passes=3,
        dtype=torch.float64,
    )
    assert len(f3.pass_kv) == 3
    assert f3.pass_kv[0].weight.data_ptr() != f3.pass_kv[1].weight.data_ptr()
    r3 = f3(x)
    assert len(r3["per_pass"]) == 3 and len(r3["kv_cache"]) == 3
    assert float(r3["depth_entropy_reg"].detach()) >= 0.0
    f3.eval()
    rb0 = f3.router_bias.clone()
    f3.update_router_bias_(r3["router_probs"].detach())
    assert torch.equal(_bits(f3.router_bias), _bits(rb0))
    f3.train()
    f3.update_router_bias_(r3["router_probs"].detach())
    assert not torch.equal(f3.router_bias, rb0)
    # FM-8 panel isolation on F3: shocking -1 padded asset leaves depth_reg & router_bias 0-ULP!
    xp_shock = xp.clone()
    xp_shock[0, 2] += 500.0
    f3.train()
    rb_base = f3.router_bias.clone()
    r3_a = f3(xp, fm8_partition_ids=pid_p)
    r3_b = f3(xp_shock, fm8_partition_ids=pid_p)
    assert torch.equal(
        _bits(r3_a["depth_entropy_reg"]),
        _bits(r3_b["depth_entropy_reg"]),
    )
    assert float(r3_a["router_probs"][0, 2].detach().abs().max()) == 0.0
    f3.update_router_bias_(r3_a["router_probs"].detach())
    rb_a = f3.router_bias.clone()
    with torch.no_grad():
        f3.router_bias.copy_(rb_base)
    f3.update_router_bias_(r3_b["router_probs"].detach())
    assert torch.equal(_bits(rb_a), _bits(f3.router_bias))
    r3_p = f3(xp, fm8_partition_ids=pid_p)["out"]
    xp_cn = xp.clone()
    xp_cn[:, 1] += 1e4
    assert torch.equal(
        _bits(r3_p[:, 0]),
        _bits(f3(xp_cn, fm8_partition_ids=pid_p)["out"][:, 0]),
    )
    assert torch.equal(_bits(r3_p[:, 2]), _bits(xp[:, 2]))


def test_09_f4_etd4rk_cfc_psgd_and_f5_tabicl_thinking_mmr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(4)
    # F4: Unified CfC + ETD4RK exact dt=0 -0.0 identity, smooth Taylor transition, PSGD-Kron
    f4 = w3n.F4UnifiedCfCETD4RKPSGD3N(16, dtype=torch.float64)
    h4 = torch.randn(2, 5, 16, dtype=torch.float64)
    h4[0, 0, 0] = -0.0
    xt = torch.randn_like(h4)
    z0 = torch.zeros(2, 5, dtype=torch.float64)
    spy = _SyncSpy(monkeypatch)
    out0 = f4(h4, xt, z0, z0)
    out_small = f4(h4, xt, torch.full_like(z0, 1e-4), torch.full_like(z0, 1e-4))
    out_large = f4(h4, xt, torch.full_like(z0, 20.0), torch.full_like(z0, 10.0))
    assert spy.calls == []
    monkeypatch.undo()
    assert torch.equal(_bits(out0), _bits(h4))
    assert bool(torch.isfinite(out_small).all()) and bool(
        torch.isfinite(out_large).all(),
    )
    # Verify exact ETD4RK identity f1 + 2*f2 + f3 == phi1(z) across Taylor & large-|z| boundary
    for z_val in (-1e-6, -5e-4, -0.249, -0.251, -0.5, -5.0):
        zt = torch.tensor([z_val], dtype=torch.float64)
        _, wf1, wf2, wf3 = f4._etd_phi_weights_fp64(zt)
        phi1_exact = float(torch.expm1(zt) / zt)
        assert abs(float(wf1 + 2.0 * wf2 + wf3) - phi1_exact) < 1e-11
    # PSGD-Kron SPD preconditioning preserves non-negative inner product <G, P_L G P_R> >= 0
    g4 = torch.randn(16, 32, dtype=torch.float64)
    pg4 = f4.precondition_nlin_grad(g4)
    assert float((g4 * pg4).sum()) >= 0.0
    # F5: TabICL col-then-row (works on odd D=65 too!), thinking rows, & >= min_day_gap MMR
    f5 = w3n.F5TabICLThinkingMMR3N(
        16, top_k=4, n_thinking_rows=2, min_day_gap=5, dtype=torch.float64
    )
    q5 = torch.randn(1, 3, 16, dtype=torch.float64)
    q5[0, 1, 0] = -0.0
    qp5 = torch.tensor([[17, 17, 35]], dtype=torch.int64)
    bk = torch.randn(14, 16, dtype=torch.float64)
    bv = torch.randn(14, 16, dtype=torch.float64)
    # Crisis cluster at 17000..17003 + separated days + future days >= 17050
    bd = torch.tensor(
        [
            17000,
            17001,
            17002,
            17003,
            17010,
            17011,
            17020,
            17021,
            17030,
            17031,
            17040,
            17041,
            17050,
            17060,
        ],
        dtype=torch.int64,
    )
    bp = torch.tensor([17] * 10 + [35, 35, 17, 35], dtype=torch.int64)
    qvm = torch.tensor([[True, False, True]], dtype=torch.bool)
    o5, sidx = f5(q5, qp5, bk, bv, bd, bp, 17050, query_valid_mask=qvm)
    # Invalid query row 1 untouched 0-ULP -0.0
    assert torch.equal(_bits(o5[:, 1]), _bits(q5[:, 1]))
    # Retrieved days for row 0 all < 17050, partition 17, AND pairwise gap >= 5!
    chosen = [int(bd[i]) for i in sidx[0, 0].tolist() if i >= 0]
    assert len(chosen) == 4 and all(d < 17050 for d in chosen)
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            assert abs(chosen[i] - chosen[j]) >= 5
    # Foreign partition 35 mutation leaves partition 17 output bit-exact
    bk_f, bv_f = bk.clone(), bv.clone()
    bk_f[[10, 11, 13]] += 1e5
    bv_f[[10, 11, 13]] -= 1e5
    o5_f, _ = f5(q5, qp5, bk_f, bv_f, bd, bp, 17050, query_valid_mask=qvm)
    assert torch.equal(_bits(o5[:, 0]), _bits(o5_f[:, 0]))
    # Odd width D=65 & N=0 edge case work cleanly
    f5_odd = w3n.F5TabICLThinkingMMR3N(65, top_k=2, min_day_gap=3, dtype=torch.float64)
    o_odd, _ = f5_odd(
        torch.randn(1, 0, 65, dtype=torch.float64),
        torch.zeros(1, 0, dtype=torch.int64),
        torch.randn(4, 65, dtype=torch.float64),
        torch.randn(4, 65, dtype=torch.float64),
        torch.tensor([17000, 17005, 17010, 17015]),
        torch.tensor([17, 17, 17, 17]),
        17050,
    )
    assert o_odd.shape == (1, 0, 65)
    # Pre-filter Mode-A domain seal on F5 bank_days (Reserve/EVAL/Mode-B rejected even > cur_day)
    for bad_bd, cd_t in (
        ([17000, 17010, 18700, 19725], 17500),
        ([13000, 13010, 13500, 19725], 13100),
    ):
        with pytest.raises(w3n.Wave3NSealError):
            f5_odd(
                torch.randn(1, 1, 65, dtype=torch.float64),
                torch.tensor([[17]], dtype=torch.int64),
                torch.randn(4, 65, dtype=torch.float64),
                torch.randn(4, 65, dtype=torch.float64),
                torch.tensor(bad_bd, dtype=torch.int64),
                torch.tensor([17, 17, 17, 17], dtype=torch.int64),
                cd_t,
            )


# ---------------------------------------------------------------------------
# 10. Pillar 6: #419 Attach, #1934 Both Model & Module, Arbitrary D=5128, Gradcheck
# ---------------------------------------------------------------------------


def test_10_attach_419_1934_arbitrary_d5128_and_fp64_gradcheck() -> None:
    # FP64 gradcheck on sign_preserving_add & pre-scaled _safe_norm across [1e-300..1e200]
    b_g = torch.randn(4, dtype=torch.float64, requires_grad=True)
    d_g = torch.randn(4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(w3n.sign_preserving_add, (b_g, d_g))
    for dt_t, mag in (
        (torch.float64, 1e-300),
        (torch.float32, 1e-25),
        (torch.float64, 1e200),
    ):
        vx = torch.tensor([mag, 0.0], dtype=dt_t, requires_grad=True)
        nx = w3n._safe_norm(vx, dim=-1)
        assert bool(torch.isfinite(nx)) and abs(float(nx.detach()) - mag) <= 1e-6 * mag
        nx.backward()
        assert vx.grad is not None and abs(float(vx.grad[0]) - 1.0) < 1e-6
    # Attach lifecycle + fork_rng isolation + #419 (.family & .family_id) + #1934 (model & module)
    x = torch.randn(3, 16)
    for fid in w3n.ALLOWED_FAMILIES:
        m = _Dummy(fid)
        y0 = m(x)
        n0 = len(list(m.parameters()))
        rng0 = torch.get_rng_state()
        h_off = w3n.attach_wave3n_frontier_engine(m, family_id=fid, enabled=False)
        assert not h_off.is_attached and len(list(m.parameters())) == n0
        assert torch.equal(_bits(m(x)), _bits(y0))
        h_on = w3n.attach_wave3n_frontier_engine(
            m, family_id=fid, config=w3n.Wave3NConfig(family_id=fid, latent_dim=16)
        )
        assert torch.equal(torch.get_rng_state(), rng0)  # zero global RNG clobber
        assert h_on.is_attached and len(list(m.parameters())) > n0
        assert torch.equal(_bits(m(x)), _bits(y0))
        with pytest.raises(w3n.Wave3NContractError):
            w3n.attach_wave3n_frontier_engine(m, family_id=fid)
        h_on.remove()
        h_on.remove()
        assert len(list(m.parameters())) == n0 and not hasattr(m, "w3n_frontier")
    # Fail-closed #419 on BOTH .family_id AND .family for BOTH model AND module even when OFF
    for use_fam in (False, True):
        for en in (False, True):
            mod_bad = _Dummy("F2", use_family_attr=use_fam)
            with pytest.raises(w3n.Wave3NFamilyError):
                w3n.attach_wave3n_frontier_engine(
                    _Dummy("F1"), family_id="F1", module=mod_bad, enabled=en
                )
            with pytest.raises(w3n.Wave3NFamilyError):
                w3n.attach_wave3n_frontier_engine(
                    _Dummy("F1", use_family_attr=use_fam), family_id="F2", enabled=en
                )
    # Fail-closed #1934 on BOTH model AND pre-built module
    m16 = _Dummy("F3")
    m16.proj.weight.data = m16.proj.weight.data.to(torch.float16)
    with pytest.raises(w3n.Wave3NPrecisionError):
        w3n.attach_wave3n_frontier_engine(m16, family_id="F3", enabled=False)
    bad_mod = nn.Linear(16, 16, dtype=torch.float16)
    with pytest.raises(w3n.Wave3NPrecisionError):
        w3n.attach_wave3n_frontier_engine(
            _Dummy("F3"), family_id="F3", module=bad_mod, enabled=False
        )
    # Arbitrary non-power-of-2 D = 5128 = 8 * 641 + D = 24
    for fid in w3n.ALLOWED_FAMILIES:
        cfg5128 = w3n.Wave3NConfig(family_id=fid, latent_dim=5128, n_heads=8)
        assert cfg5128.latent_dim == 5128
        m24 = w3n.build_family_frontier_module_3n(
            w3n.Wave3NConfig(family_id=fid, latent_dim=24, n_heads=4),
            dtype=torch.float32,
        )
        assert m24.d == 24


# ---------------------------------------------------------------------------
# 11. Deterministic Hypothesis properties + 10/10 certification gates
# ---------------------------------------------------------------------------


@settings(max_examples=30, derandomize=True, database=None)
@given(
    base=st.floats(allow_nan=False, width=64),
    neg_zero=st.booleans(),
)
def test_11a_hypothesis_sign_preserving_add_zero_delta(
    base: float,
    neg_zero: bool,
) -> None:
    b = torch.tensor([-0.0, base], dtype=torch.float64)
    d = torch.tensor([0.0, -0.0 if neg_zero else 0.0], dtype=torch.float64)
    assert torch.equal(_bits(w3n.sign_preserving_add(b, d)), _bits(b))


@settings(max_examples=30, derandomize=True, database=None)
@given(
    gr=st.lists(st.floats(-20.0, 20.0, allow_nan=False), min_size=4, max_size=4),
    ga=st.lists(st.floats(-20.0, 20.0, allow_nan=False), min_size=4, max_size=4),
    lam=st.floats(0.0, 5.0, allow_nan=False),
)
def test_11b_hypothesis_return_protected_cagrad_non_interference(
    gr: list[float], ga: list[float], lam: float
) -> None:
    cag = w3n.ReturnProtectedSharedExpertCAGrad3N(lambda_aux=lam)
    t_gr = torch.tensor(gr, dtype=torch.float64)
    t_ga = torch.tensor(ga, dtype=torch.float64)
    ds = cag.project_pair(t_gr, t_ga)
    assert float((ds * t_gr).sum()) >= float((t_gr * t_gr).sum()) - 1e-9


def test_11c_certification_gates_all_pass() -> None:
    res = w3n.run_wave3n_certification_gates(run_z3=True)
    assert res["all_passed"] is True, res["gates"]
    assert len(res["gates"]) == 10 and len(res["z3_proofs"]) == 7


def test_12_crc_unspoofable_ess_nan_grad_strict_cwd_mup_eigh_and_qknorm() -> None:
    """Regression for CARBON/NEON-IMP-P1-01/02, eigh 1e-13, MUP-P0-02/03/06 in Wave 3N."""
    # 1. CARBON/NEON-IMP-P1-01: Kish ESS>=100 can NEVER be spoofed when w_inf collapses onto r_max!
    crc_ext = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=0.5)
    m_pts = 200
    h_res = torch.full((m_pts,), 0.10, dtype=torch.float64)
    h_res[-1] = 99.0
    h_reg = torch.zeros(m_pts, 2, dtype=torch.float64)
    h_days = torch.arange(16800, 16800 + m_pts, dtype=torch.int64)
    diag_ext = crc_ext(
        h_res,
        h_reg,
        h_days,
        torch.tensor([3.0, 3.0], dtype=torch.float64),
        17050,
        return_diagnostics=True,
    )
    assert isinstance(diag_ext, dict)
    assert float(diag_ext["w_inf"]) > 0.999999
    assert float(diag_ext["w_sum"]) < 1e-10
    assert float(diag_ext["effective_sample_size"]) < 1e-10
    # Neon #1825 moderate OOD shift (dist_sq=10, bandwidth=1.0 -> w_inf=0.426 >> alpha=0.10)
    crc_mod = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=1.0)
    diag_mod = crc_mod(
        h_res,
        h_reg,
        h_days,
        torch.tensor([math.sqrt(10.0), 0.0], dtype=torch.float64),
        17050,
        return_diagnostics=True,
    )
    assert isinstance(diag_mod, dict)
    assert float(diag_mod["w_inf"]) > 0.40
    assert float(diag_mod["q_hat"]) == pytest.approx(99.0, abs=1e-12)
    assert float(diag_mod["effective_sample_size"]) < 1.0  # NEVER spoofs ESS >= 100!

    # 2. CARBON/NEON-IMP-P1-02: fail-closed non-finite p.grad + strict > 0.0 CWD
    p_nan = nn.Parameter(torch.full((4, 4), 1.0, dtype=torch.float64))
    p_nan_snap = p_nan.detach().clone()
    opt_nan = w3n.DampedCautiousNorMuonSF3N([p_nan], lr=0.1, weight_decay=0.5, cautious_wd=True)
    p_nan.grad = torch.full_like(p_nan, float("nan"))
    with pytest.raises(w3n.Wave3NContractError):
        opt_nan.step()
    assert torch.equal(_bits(p_nan.detach()), _bits(p_nan_snap))
    p_nan.grad = torch.full_like(p_nan, float("inf"))
    with pytest.raises(w3n.Wave3NContractError):
        opt_nan.step()
    assert torch.equal(_bits(p_nan.detach()), _bits(p_nan_snap))
    # Strict (upd * w64 > 0.0): exact zero grad MUST apply 0.0 decay on BOTH 2D Muon and 1D AdamW!
    p_z2 = nn.Parameter(torch.full((4, 4), 2.0, dtype=torch.float64))
    p_z1 = nn.Parameter(torch.full((4,), 2.0, dtype=torch.float64))
    z2_snap, z1_snap = p_z2.detach().clone(), p_z1.detach().clone()
    opt_z = w3n.DampedCautiousNorMuonSF3N(
        [p_z2, p_z1], lr=0.1, adam_lr=0.1, weight_decay=0.5, cautious_wd=True
    )
    p_z2.grad = torch.zeros_like(p_z2)
    p_z1.grad = torch.zeros_like(p_z1)
    opt_z.step()
    assert torch.equal(_bits(p_z2.detach()), _bits(z2_snap))
    assert torch.equal(_bits(p_z1.detach()), _bits(z1_snap))

    # 3. MUP-P0-02 & MUP-P0-03: param_groups dicts + use_muon + exact Spectral muP sqrt(rows/cols)
    w_hid = nn.Parameter(torch.randn(16, 16, dtype=torch.float64))
    w_ro = nn.Parameter(torch.randn(4, 64, dtype=torch.float64))
    opt_pg = w3n.DampedCautiousNorMuonSF3N(
        [
            {"params": [w_hid], "lr": 3e-3, "weight_decay": 1e-2, "use_muon": True},
            {"params": [w_ro], "lr": 1e-4, "weight_decay": 1e-2, "use_muon": False},
        ],
        lr=3e-3,
        adam_lr=1e-3,
    )
    w_hid.grad = torch.randn_like(w_hid)
    w_ro.grad = torch.randn_like(w_ro)
    opt_pg.step()
    assert "buf" in opt_pg.state[w_hid]
    assert "buf" not in opt_pg.state[w_ro] and "m" in opt_pg.state[w_ro]
    with pytest.raises(w3n.Wave3NPrecisionError):
        w3n.DampedCautiousNorMuonSF3N(
            [{"params": [nn.Parameter(torch.zeros(4, 4, dtype=torch.float16))], "use_muon": False}]
        )
    # Exact sqrt(rows/cols) invariance across D = 64..1024 for [4, D]
    rms_list: list[float] = []
    for width in (64, 256, 1024):
        ww = nn.Parameter(torch.zeros(4, width, dtype=torch.float64))
        gu = torch.ones(4, 1, dtype=torch.float64) / 2.0
        gv = torch.ones(1, width, dtype=torch.float64) / math.sqrt(float(width))
        ww.grad = gu @ gv
        w3n.DampedCautiousNorMuonSF3N(
            [ww], lr=1e-2, momentum=0.0, weight_decay=0.0, spectral_damping=0.0
        ).step()
        dy = ww.detach() @ torch.ones(width, dtype=torch.float64)
        rms_list.append(float(torch.sqrt((dy * dy).mean()).item()))
    assert max(rms_list) / min(rms_list) < 1.05
    assert rms_list[-1] < 0.015

    # 4. eigh rank threshold 1e-13: rank-3 matrix with N>=D_in rejects FP64 roundoff noise evecs!
    torch.manual_seed(123)
    basis_3 = torch.randn(64, 3, dtype=torch.float64)
    proj_3 = torch.randn(3, 16, dtype=torch.float64)
    acts_r3 = basis_3 @ proj_3
    vr_r3 = w3n.fit_pretrain_subspace_fp64(acts_r3, rank_frac=0.50)
    assert vr_r3.shape == (16, 3)

    # 5. MUP-P0-06: QKNorm + 8.0/head_dim + softcap(30) when head_dim > 128 in F1 & F3
    f1_hi = w3n.F1G1GateHopeTTT3N(256, n_heads=1, dtype=torch.float64)
    f3_hi = w3n.F3OuroTLoopFormerMoE3N(
        256, n_heads=1, n_experts=2, max_passes=2, dtype=torch.float64
    )
    x_hi = torch.randn(1, 8, 256, dtype=torch.float64) * 20.0
    x_fut = x_hi.clone()
    x_fut[:, 5:] += 1e4
    y1_a, y1_b = f1_hi(x_hi), f1_hi(x_fut)
    assert bool(torch.isfinite(y1_a).all())
    assert torch.equal(_bits(y1_a[:, :5]), _bits(y1_b[:, :5]))
    y3_a, y3_b = f3_hi(x_hi)["out"], f3_hi(x_fut)["out"]
    assert bool(torch.isfinite(y3_a).all())
    assert torch.equal(_bits(y3_a[:, :5]), _bits(y3_b[:, :5]))


def test_w2c_wave3n_window2_continuous_expanding_and_p2_2_adam_lr_wd() -> None:
    """W2-C: continuous_expanding in wave3n + #1847 P2-2 adam_lr-only param_group WD parity."""
    # 1. Default mode_a_reserve_sealed unchanged; unknown protocol_mode fails closed
    with pytest.raises(w3n.Wave3NSealError, match="RESERVE_BREACH"):
        w3n.validate_mode_a_epochs_3n(np.array([13149, 14609], dtype=np.int64))
    with pytest.raises(w3n.Wave3NSealError, match="INVALID_PROTOCOL_MODE"):
        w3n.validate_mode_a_epochs_3n(np.array([17150], dtype=np.int64), protocol_mode="bogus")

    # 2. continuous_expanding allows 1926 -> 2006..2009 -> 2015..2017 -> 2020
    cont = np.array([-16071, 0, 13148, 13149, 13800, 14609, 14610, 16436, 18627], dtype=np.int64)
    ep = w3n.validate_mode_a_epochs_3n(
        cont, require_strictly_increasing=True, protocol_mode="continuous_expanding"
    )
    assert np.array_equal(ep, cont)
    for bad_d in (-16072, 18628, 19723):
        with pytest.raises(w3n.Wave3NSealError):
            w3n.validate_mode_a_epochs_3n(
                np.array([bad_d], dtype=np.int64), protocol_mode="continuous_expanding"
            )

    # 3. RegimeWeightedCRC3N under continuous_expanding uses pre-2006 & 2006..2009 history
    crc_w2 = w3n.RegimeWeightedCRC3N(
        alpha=0.10, bandwidth=1.0, protocol_mode="continuous_expanding"
    )
    h_days = torch.tensor([-16071, 13148, 13149, 13800, 14609, 14610, 17531], dtype=torch.int64)
    h_res = torch.linspace(0.01, 0.07, steps=h_days.numel(), dtype=torch.float64)
    h_reg = torch.zeros((h_days.numel(), 2), dtype=torch.float64)
    c_reg = torch.zeros((2,), dtype=torch.float64)
    q_hat, ess = crc_w2(h_res, h_reg, h_days, c_reg, cur_day=18627)
    assert bool(torch.isfinite(q_hat))
    # All 7 matured history points contribute (w_sum == 7.0 -> ess = 7 * 7/8 = 6.125!)
    assert float(ess.item()) == pytest.approx(7.0 * (7.0 / 8.0), rel=1e-6)
    with pytest.raises(w3n.Wave3NSealError, match="EVAL_BREACH"):
        crc_w2(h_res, h_reg, h_days, c_reg, cur_day=18628)

    # 4. #1847 P2-2: param_group with use_muon=False & adam_lr only (no 'lr') mirrors lr=adam_lr
    #    so AS6-08 adam_wd == wd (NEVER inflated 60x by top-level Muon lr=3e-2)!
    p_a = torch.nn.Parameter(torch.full((4,), 2.0, dtype=torch.float64))
    p_b = torch.nn.Parameter(torch.full((4,), 2.0, dtype=torch.float64))
    opt_only_alr = w3n.DampedCautiousNorMuonSF3N(
        [{"params": [p_a], "use_muon": False, "adam_lr": 5e-4}],
        lr=3e-2,
        adam_lr=1e-3,
        weight_decay=0.05,
        cautious_wd=False,
        schedule_free_beta=0.0,
    )
    opt_explicit_both = w3n.DampedCautiousNorMuonSF3N(
        [{"params": [p_b], "use_muon": False, "lr": 5e-4, "adam_lr": 5e-4}],
        lr=3e-2,
        adam_lr=1e-3,
        weight_decay=0.05,
        cautious_wd=False,
        schedule_free_beta=0.0,
    )
    assert opt_only_alr.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert opt_only_alr.param_groups[0]["adam_lr"] == pytest.approx(5e-4)
    p_a.grad = torch.full((4,), 0.1, dtype=torch.float64)
    p_b.grad = torch.full((4,), 0.1, dtype=torch.float64)
    opt_only_alr.step()
    opt_explicit_both.step()
    assert torch.equal(_bits(p_a.detach()), _bits(p_b.detach()))


# ---------------------------------------------------------------------------
# 14. W0-A (`#1995`) Permanent Tests: PSR-CL, Primal Lead-EMA, Polar Express,
#     F4 D=256..8192 (<20 MiB) + Fixed ETD4RK, F2 ExpFOH, Log-Domain CRC ESS
# ---------------------------------------------------------------------------


def test_w0a_1_psr_cl_500step_fp32_polar_express_drift_and_no_redo_bias_rebirth() -> None:
    """Prove PSR-CL holds V_r drift < 1e-6 over 500 strict-FP32 Polar Express steps + NO-ReDo."""
    from mars_titan.v15.families import wave3f_f4_f5_baremetal_speedups as w3f

    # Exact bit-for-bit coefficient parity with wave3f_f4_f5_baremetal_speedups:64-72
    assert w3n.POLAR_EXPRESS_COEFFS_5 == w3f.POLAR_EXPRESS_COEFFS_5

    gen = torch.Generator(device="cpu").manual_seed(202611)
    d_out, d_in, r = 32, 64, 8
    q_in, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=gen, dtype=torch.float64))
    vr = q_in[:, :r].contiguous()

    # 1. OPLoRA 0-ULP legacy OFF parity vs enable_psr_cl=True exact eps_pre=0.0
    opl_off = w3n.OPLoRANullSpaceConsolidator3N(vr, eps_null=0.02, enable_psr_cl=False)
    opl_on = w3n.OPLoRANullSpaceConsolidator3N(vr, eps_null=0.02, enable_psr_cl=True)
    g_test = torch.randn(d_out, d_in, generator=gen, dtype=torch.float32)
    g_off = opl_off.project_gradient(g_test)
    g_on = opl_on.project_gradient(g_test)
    g_on_helper = w3n.project_grad_exact_nullspace_fp64(g_test, vr)
    assert torch.equal(_bits(g_on), _bits(g_on_helper))
    # Legacy retains 0.02 along V_r; PSR-CL annihilates to machine zero
    assert float(torch.linalg.norm(g_off.to(torch.float64) @ vr)) > 1e-3
    assert float(torch.linalg.norm(g_on.to(torch.float64) @ vr)) < 1e-6

    # 2. NP-CWD exact 0.0 drift along span(V_r)
    w_cwd = torch.randn(d_out, d_in, generator=gen, dtype=torch.float64)
    u_cwd = torch.randn(d_out, d_in, generator=gen, dtype=torch.float64)
    w_after = w3n.apply_null_protected_cwd_fp64(w_cwd, u_cwd, vr, lr_wd=0.05)
    assert float(torch.linalg.norm((w_after - w_cwd) @ vr)) < 1e-14

    # 3. 500 strict-FP32 steps: PSR-CL x Polar Express holds V_r rel drift < 1e-6!
    w_init = torch.randn(d_out, d_in, generator=gen, dtype=torch.float32) * 0.2
    p_psr = nn.Parameter(w_init.clone())
    p_leg = nn.Parameter(w_init.clone())
    opt_psr = w3n.DampedCautiousNorMuonSF3N(
        [p_psr],
        lr=1e-2,
        weight_decay=5e-2,
        cautious_wd=True,
        enable_psr_cl=True,
        use_polar_express_fp32=True,
        oplora_bases={p_psr: vr},
    )
    opt_leg = w3n.DampedCautiousNorMuonSF3N(
        [p_leg],
        lr=1e-2,
        weight_decay=5e-2,
        cautious_wd=True,
        enable_psr_cl=False,
        use_polar_express_fp32=True,
    )
    vr_norm0 = float(torch.linalg.norm(w_init.to(torch.float64) @ vr))
    for _ in range(500):
        g_raw = torch.randn(d_out, d_in, generator=gen, dtype=torch.float32)
        p_psr.grad = g_raw.clone()
        p_leg.grad = opl_off.project_gradient(g_raw)
        opt_psr.step()
        opt_leg.step()
    drift_psr = (
        float(torch.linalg.norm((p_psr.detach().to(torch.float64) - w_init.to(torch.float64)) @ vr))
        / vr_norm0
    )
    drift_leg = (
        float(torch.linalg.norm((p_leg.detach().to(torch.float64) - w_init.to(torch.float64)) @ vr))
        / vr_norm0
    )
    assert drift_psr < 1e-6, f"PSR-CL 500-step FP32 drift={drift_psr:.3e} >= 1e-6"
    assert drift_leg > 0.10, f"expected legacy pre-polar Polar Express breach, got {drift_leg:.4f}"

    # 4. Bias-Cleared Zero-Shock SwiGLU NO-ReDo ([CARBON-T8-04]): 0 shock, 0 V_r drift, rebirth!
    torch.manual_seed(20261201)
    h_dim = 16
    fc_up = nn.Linear(d_in, 2 * h_dim, bias=True, dtype=torch.float64)
    fc_dn = nn.Linear(h_dim, d_out, bias=False, dtype=torch.float64)
    with torch.no_grad():
        # Kill unit j=0 via extreme negative gate bias (-45.0 -> silu(-45) ~ -1e-18)
        fc_up.bias[h_dim + 0] = -45.0
        fc_up.bias[0] = -45.0
    x_probe = torch.randn(8, d_in, generator=gen, dtype=torch.float64)

    def _swiglu(x_t: Tensor) -> Tensor:
        uv = fc_up(x_t)
        u_v, g_v = uv[:, :h_dim], uv[:, h_dim:]
        return fc_dn(u_v * torch.nn.functional.silu(g_v))

    y_before = _swiglu(x_probe).detach().clone()
    wu_vr_before = (fc_up.weight.detach() @ vr).clone()
    dorm = torch.zeros(h_dim, dtype=torch.bool)
    dorm[0] = True
    w3n.no_redo_orthogonal_swiglu_reset_(
        fc_up.weight, fc_dn.weight, dorm, fc_up_bias=fc_up.bias, basis_vr=vr, seed=77
    )
    # Zero forward shock & exact 0 V_r drift
    y_after = _swiglu(x_probe)
    assert float((y_after.detach() - y_before).abs().max().item()) < 1e-13
    assert float(torch.linalg.norm(fc_up.weight.detach() @ vr - wu_vr_before).item()) < 1e-14
    assert float(fc_up.bias.detach()[0].item()) == 0.0
    assert float(fc_up.bias.detach()[h_dim].item()) == 0.0
    assert float(fc_dn.weight.detach()[:, 0].abs().max().item()) == 0.0
    # Next-step gradient on fc_down[:, 0] wakes strongly (> 1e-2, vs < 1e-12 when bias stays -35!)
    loss_rebirth = (y_after**2).mean()
    loss_rebirth.backward()
    assert fc_dn.weight.grad is not None
    assert float(fc_dn.weight.grad[:, 0].norm().item()) > 1e-2


def test_w0a_2_primal_lead_ema_stationary_unbiased_and_fp32_drift_cure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove Primal Lead-EMA cures ck->0.10, FP32 quantization drift, and raw BEMA overshoot."""
    torch.manual_seed(202612)
    # 1. Exact 0-ULP OFF parity when use_primal_lead_ema=False
    p0 = nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    p1 = nn.Parameter(p0.detach().clone())
    o0 = w3n.DampedCautiousNorMuonSF3N([p0], lr=1e-2, schedule_free_beta=0.9)
    o1 = w3n.DampedCautiousNorMuonSF3N(
        [p1], lr=1e-2, schedule_free_beta=0.9, use_primal_lead_ema=False
    )
    g0 = torch.randn_like(p0)
    p0.grad, p1.grad = g0.clone(), g0.clone()
    o0.step()
    o1.step()
    assert torch.equal(_bits(p0.detach()), _bits(p1.detach()))

    # 2. Stationary-unbiased Primal Lead-EMA vs raw BEMA overshoot & legacy SF FP32 drift
    # Converged target w* = 2.0, starting from w0 = 0.0, 200 noisy stationary steps around w*
    w_star = torch.full((32,), 2.0, dtype=torch.float32)
    p_ple = nn.Parameter(torch.zeros(32, dtype=torch.float32))
    p_sf = nn.Parameter(torch.zeros(32, dtype=torch.float32))
    opt_ple = w3n.DampedCautiousNorMuonSF3N(
        [p_ple],
        lr=0.1,
        adam_lr=0.1,
        weight_decay=0.0,
        use_primal_lead_ema=True,
        lead_ema_kappa=0.6,
        lead_ema_alpha0=0.25,
        lead_ema_rho=0.4,
    )
    opt_sf = w3n.DampedCautiousNorMuonSF3N(
        [p_sf], lr=0.1, adam_lr=0.1, weight_decay=0.0, schedule_free_beta=0.90
    )
    gen = torch.Generator(device="cpu").manual_seed(99)
    spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
    for _ in range(200):
        noise = 0.05 * torch.randn(32, generator=gen, dtype=torch.float32)
        p_ple.grad = (p_ple.detach() - w_star) + noise
        p_sf.grad = (p_sf.detach() - w_star) + noise
        opt_ple.step()
        opt_sf.step()
    assert spy.calls == []
    monkeypatch.undo()
    assert "z_primal" in opt_ple.state[p_ple]
    assert opt_ple.state[p_ple]["z_primal"].dtype == torch.float32
    # Compare stationary MSE: Primal Lead-EMA (m + a*(z - m)) vs raw BEMA (m + a*(z - z0))
    theta_ple = opt_ple.compute_primal_lead_eval_fp64(p_ple)
    m64 = opt_ple.state[p_ple]["x_polyak"].to(torch.float64)
    z64 = opt_ple.state[p_ple]["z_primal"].to(torch.float64)
    a_t = 0.25 * (201.0**-0.4)
    theta_raw_bema = m64 + a_t * (z64 - 0.0)
    mse_ple = float(((theta_ple - w_star.to(torch.float64)) ** 2).mean())
    mse_raw_bema = float(((theta_raw_bema - w_star.to(torch.float64)) ** 2).mean())
    assert mse_ple < 0.25 * mse_raw_bema
    # eval_params_() / train_params_() bit-exact roundtrip
    train_snap = p_ple.detach().clone()
    opt_ple.eval_params_()
    assert torch.allclose(p_ple.detach().to(torch.float64), theta_ple, atol=1e-6)
    opt_ple.train_params_()
    assert torch.equal(_bits(p_ple.detach()), _bits(train_snap))


def test_w0a_3_polar_express_batched_fp32_cushioned_and_d256_to_d8192(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cushioned Polar Express FP32 stability, D=5128 conv, batching, & D=256..8192."""
    # 1. Uncushioned quintic trap (1 + 1e-5)*I stays finite & accurate in strict FP32
    eye_ov = torch.eye(32, dtype=torch.float32) * (1.0 + 1e-5)
    orth_ov = w3n.polar_express_fp32(eye_ov, steps=5, cushion=1.01)
    assert bool(torch.isfinite(orth_ov).all())
    assert float((orth_ov - torch.eye(32, dtype=torch.float32)).abs().max()) < 1e-3

    # 2. Cures 3.18x D=5128 singular-value under-convergence (1/sqrt(5128) -> ~1.0 vs 0.315)
    s_5128 = 1.0 / math.sqrt(5128.0)
    # Construct 2x2 diagonal with singular values [1.0, s_5128] (normalized frob ~ 1.0)
    m_cond = torch.diag(torch.tensor([1.0, s_5128], dtype=torch.float32))
    pe_out = w3n.polar_express_fp32(m_cond, steps=5, cushion=1.01)
    ns_out = w3n.newton_schulz_monotone_damped_fp64(m_cond, steps=5, damping=0.0)
    assert float(pe_out[1, 1]) > 0.99
    assert float(ns_out[1, 1]) < 0.35

    # 3. Shape-bucketed batched Polar Express matches single calls with 0 host syncs
    gen = torch.Generator(device="cpu").manual_seed(202613)
    m1 = torch.randn(32, 32, generator=gen, dtype=torch.float32)
    m2 = torch.randn(32, 32, generator=gen, dtype=torch.float32)
    m3 = torch.randn(16, 48, generator=gen, dtype=torch.float32)
    spy = _SyncSpy(monkeypatch)
    b_res = w3n.polar_express_batched_fp32([m1, m2, m3], steps=5)
    assert spy.calls == []
    monkeypatch.undo()
    for orig, b_o in zip((m1, m2, m3), b_res, strict=True):
        s_o = w3n.polar_express_fp32(orig, steps=5)
        assert torch.allclose(b_o, s_o, atol=1e-5, rtol=1e-5)

    # 4. Explicit D = 256, 1024, 5128, 8192 rectangular strict-FP32 scaling (zero O(D^2) blowup!)
    for d_wide in (256, 1024, 5128, 8192):
        g_wide = torch.randn(16, d_wide, generator=gen, dtype=torch.float32)
        u_wide = w3n.polar_express_fp32(g_wide, steps=5)
        assert u_wide.shape == (16, d_wide) and u_wide.dtype == torch.float32
        assert bool(torch.isfinite(u_wide).all())
        gram_u = u_wide @ u_wide.T
        assert float((gram_u - torch.eye(16, dtype=torch.float32)).abs().max()) < 2e-2


def test_w0a_4_f4_d256_to_d8192_ram_under_20mib_and_fixed_etd4rk_accuracy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify F4 D=256..8192 (<20 MiB at D=8192, 0 O(D^2) bombs) + fixed ETD4RK stiff accuracy."""
    # 1. Explicit D = 256, 1024, 5128, 8192 RAM & forward/precondition verification
    torch.manual_seed(202614)
    gen = torch.Generator(device="cpu").manual_seed(202614)
    for d_dim in (256, 1024, 5128, 8192):
        f4_d = w3n.F4UnifiedCfCETD4RKPSGD3N(
            d_dim, dtype=torch.float32, enable_fixed_etd4rk_dispatch=True
        )
        total_bytes = sum(p.numel() * p.element_size() for p in f4_d.parameters()) + sum(
            b.numel() * b.element_size() for b in f4_d.buffers()
        )
        ram_mib = total_bytes / (1024.0 * 1024.0)
        if d_dim > 512:
            assert f4_d.kron_ql.ndim == 1 and f4_d.kron_qr.ndim == 1
            assert ram_mib < 20.0, f"F4 D={d_dim} RAM={ram_mib:.2f} MiB >= 20 MiB!"
        h_t = torch.randn(1, 2, d_dim, generator=gen, dtype=torch.float32)
        h_t[0, 0, 0] = -0.0
        x_t = torch.randn(1, 2, d_dim, generator=gen, dtype=torch.float32)
        z0 = torch.zeros(1, 2, dtype=torch.float32)
        out0 = f4_d(h_t, x_t, z0, z0)
        assert torch.equal(_bits(out0), _bits(h_t))
        out1 = f4_d(h_t, x_t, torch.full_like(z0, 1.5), torch.full_like(z0, 2.0))
        assert bool(torch.isfinite(out1).all())
        if d_dim > 512:
            assert f4_d.nlin_in is not None and f4_d.nlin_out is not None
            pg_in = f4_d.precondition_nlin_grad(torch.randn_like(f4_d.nlin_in.weight))
            pg_out = f4_d.precondition_nlin_grad(torch.randn_like(f4_d.nlin_out.weight))
            assert bool(torch.isfinite(pg_in).all()) and bool(torch.isfinite(pg_out).all())

    # 2. Exact stiff crash ODE accuracy: fixed ETD4RK (flipped sign + 2 substeps + c_F<=0.75)
    #    crushes legacy inverted-sign CfC fallback on stiff expo=2.0 & expo=15.0!
    f4_fix = w3n.F4UnifiedCfCETD4RKPSGD3N(
        16,
        tau_min=1.0,
        tau_max=2.0,
        stiff_thresh=0.5,
        dtype=torch.float64,
        enable_fixed_etd4rk_dispatch=True,
        etd_substeps=2,
        max_forcing_spectral_norm=0.75,
    )
    f4_leg = w3n.F4UnifiedCfCETD4RKPSGD3N(
        16,
        tau_min=1.0,
        tau_max=2.0,
        stiff_thresh=0.5,
        dtype=torch.float64,
        enable_fixed_etd4rk_dispatch=False,
    )
    with torch.no_grad():
        # Set moderate contractive h-block (||W_h||_2 ~ 0.65 <= 0.75) shared identically
        assert f4_fix.nlin_fc is not None and f4_leg.nlin_fc is not None
        w_init = torch.randn(16, 32, generator=gen, dtype=torch.float64) * 0.15
        # Scale h-block strictly to 0.65 so BOTH branches solve the exact same ODE
        wh = w_init[:, :16]
        wh = wh * (0.65 / float(torch.linalg.matrix_norm(wh, ord=2)))
        w_init[:, :16] = wh
        f4_fix.nlin_fc.weight.copy_(w_init)
        f4_fix.nlin_fc.bias.zero_()
        f4_leg.load_state_dict(f4_fix.state_dict())

    h0 = torch.randn(4, 16, generator=gen, dtype=torch.float64)
    x0 = torch.randn(4, 16, generator=gen, dtype=torch.float64)
    # Reference exact 128-substep ETD4RK solution of dh/ds = -rate * (h - u(h, x))
    f4_ref = w3n.F4UnifiedCfCETD4RKPSGD3N(
        16,
        tau_min=1.0,
        tau_max=2.0,
        stiff_thresh=0.5,
        dtype=torch.float64,
        enable_fixed_etd4rk_dispatch=True,
        etd_substeps=128,
        max_forcing_spectral_norm=0.75,
    )
    f4_ref.load_state_dict(f4_fix.state_dict())
    for dt_val in (3.0, 18.0):  # expo ~ 2.0 and ~ 12.0+ (stiff crash regime!)
        dt_t = torch.full((4,), dt_val, dtype=torch.float64)
        dv_t = torch.zeros((4,), dtype=torch.float64)
        spy = _SyncSpy(monkeypatch)
        y_fix = f4_fix(h0, x0, dt_t, dv_t)
        assert spy.calls == []
        monkeypatch.undo()
        y_leg = f4_leg(h0, x0, dt_t, dv_t)
        y_ref = f4_ref(h0, x0, dt_t, dv_t)
        err_fix = float((y_fix - y_ref).abs().max().item())
        err_leg = float((y_leg - y_ref).abs().max().item())
        assert err_fix < 2e-3, f"stiff dt={dt_val}: err_fix={err_fix:.3e}"
        assert err_leg / max(err_fix, 1e-15) > 200.0, (
            f"stiff dt={dt_val}: ratio={err_leg / max(err_fix, 1e-15):.1f}x"
        )


def test_w0a_5_f2_exact_expfoh_so2_and_crc_log_domain_ess_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify F2 ExpFOH exact complex phi1/phi2 vs >100x crash blowup & CRC log-domain ESS floor."""
    # 1. Exact complex phi1/phi2 accuracy across Taylor (<0.25) and closed-form (>=0.25)
    for lam_v, om_v in (
        (0.0, 0.0),
        (1e-6, 1e-5),
        (0.05, 0.15),
        (0.05, 0.6),
        (0.45, 5.4),
        (1.25, 15.0),
    ):
        lt = torch.tensor([lam_v], dtype=torch.float64)
        ot = torch.tensor([om_v], dtype=torch.float64)
        p1r, p1i, p2r, p2i = w3n.F2VolClockMamba3MIMO3N._expfoh_phi12_fp64(lt, ot)
        if lam_v == 0.0 and om_v == 0.0:
            assert abs(float(p1r) - 1.0) < 1e-15 and abs(float(p2r) - 0.5) < 1e-15
        else:
            zc = complex(-lam_v, om_v)
            if abs(zc) < 0.25:
                # Cancellation-free 20-term reference series (avoids cmath.exp(z)-1 cancellation!)
                p1_ex = sum((zc**k) / math.factorial(k + 1) for k in range(20))
                p2_ex = sum((zc**k) / math.factorial(k + 2) for k in range(20))
            else:
                import cmath

                p1_ex = (cmath.exp(zc) - 1.0) / zc
                p2_ex = (p1_ex - 1.0) / zc
            assert abs(complex(float(p1r), float(p1i)) - p1_ex) < 1e-13
            assert abs(complex(float(p2r), float(p2i)) - p2_ex) < 1e-13

    # 2. Exact First-Order-Hold (FOH) proof + [BUG-T6-03] unbounded trapezoidal crash/gap blowup
    torch.manual_seed(202615)
    gen = torch.Generator(device="cpu").manual_seed(202615)
    f2_off = w3n.F2VolClockMamba3MIMO3N(16, dtype=torch.float64, use_exact_expfoh_so2=False)
    f2_on = w3n.F2VolClockMamba3MIMO3N(
        16, dtype=torch.float64, use_exact_expfoh_so2=True, secular_decay_floor=1.0 / 25200.0
    )
    f2_on.load_state_dict(f2_off.state_dict())
    # Verify dt=25 & dt=100 crash shocks stay O(1)-bounded under ExpFOH vs O(dt) trapezoidal spike
    x_seq = torch.randn(2, 4, 16, generator=gen, dtype=torch.float64)
    dt_crash = torch.tensor([[1.0, 9.0, 25.0, 100.0], [1.0, 1.0, 25.0, 100.0]], dtype=torch.float64)
    spy = _SyncSpy(monkeypatch)
    y_exp = f2_on(x_seq, dtau_vol=dt_crash)
    assert spy.calls == []
    monkeypatch.undo()
    y_trap = f2_off(x_seq, dtau_vol=dt_crash)
    assert bool(torch.isfinite(y_exp).all())
    assert float((y_exp.detach()[:, 2] - x_seq[:, 2]).norm().item()) < 0.50 * float(
        (y_trap.detach()[:, 2] - x_seq[:, 2]).norm().item()
    )
    assert float((y_exp.detach()[:, 3] - x_seq[:, 3]).norm().item()) < 0.15 * float(
        (y_trap.detach()[:, 3] - x_seq[:, 3]).norm().item()
    )
    # Exact analytical single-oscillator proofs:
    # (a) Universal O(1) anti-aliasing bound |dt * phi1(z)| <= 2 / hypot(lam, om) for ALL dt > 0,
    #     whereas legacy trapezoidal grows unboundedly as O(dt):
    #     - Holiday gap (dt=9, lam=0.05, om=0.6): trap/ExpFOH > 5x
    #     - Resonant 5-sigma vol-clock crash (dt=25, lam=0.01, om=8*pi/25): trap/ExpFOH > 100x!
    for lam_b, om_b, dt_b, min_blowup in (
        (0.05, 0.6, 9.0, 5.0),
        (0.01, 8.0 * math.pi / 25.0, 25.0, 100.0),
        (0.05, 0.6, 250.0, 40.0),
    ):
        p1r_b, p1i_b, _, _ = w3n.F2VolClockMamba3MIMO3N._expfoh_phi12_fp64(
            torch.tensor([lam_b * dt_b], dtype=torch.float64),
            torch.tensor([om_b * dt_b], dtype=torch.float64),
        )
        expfoh_mag = dt_b * math.hypot(float(p1r_b.item()), float(p1i_b.item()))
        assert expfoh_mag <= (2.0 / math.hypot(lam_b, om_b)) + 1e-12
        a_b = math.exp(-lam_b * dt_b)
        trap_re = 0.5 * dt_b * (a_b * math.cos(om_b * dt_b) + 1.0)
        trap_im = 0.5 * dt_b * (a_b * math.sin(om_b * dt_b))
        trap_mag = math.hypot(trap_re, trap_im)
        assert trap_mag / expfoh_mag > min_blowup
    # (b) Exact FOH linear-ramp ODE check: dz/ds = (-lam + i*om)*z + u0 + (s/dt)*(u1 - u0)
    lam_r, om_r, dt_r = 0.08, 0.45, 7.0
    u0_c, u1_c = complex(1.2, -0.7), complex(-0.4, 1.5)
    p1r_r, p1i_r, p2r_r, p2i_r = w3n.F2VolClockMamba3MIMO3N._expfoh_phi12_fp64(
        torch.tensor([lam_r * dt_r], dtype=torch.float64),
        torch.tensor([om_r * dt_r], dtype=torch.float64),
    )
    p1_c = complex(float(p1r_r.item()), float(p1i_r.item()))
    p2_c = complex(float(p2r_r.item()), float(p2i_r.item()))
    z_foh = dt_r * ((p1_c - p2_c) * u0_c + p2_c * u1_c)
    # Fine 4000-step RK4 reference of exact continuous linear-ramp ODE
    mu_c = complex(-lam_r, om_r)
    n_rk = 4000
    h_rk = dt_r / n_rk
    z_rk = 0.0 + 0.0j
    for ki in range(n_rk):
        t0 = ki * h_rk
        t1 = (ki + 0.5) * h_rk
        t2 = (ki + 1.0) * h_rk
        u_a = u0_c + (t0 / dt_r) * (u1_c - u0_c)
        u_m = u0_c + (t1 / dt_r) * (u1_c - u0_c)
        u_b = u0_c + (t2 / dt_r) * (u1_c - u0_c)
        k1 = mu_c * z_rk + u_a
        k2 = mu_c * (z_rk + 0.5 * h_rk * k1) + u_m
        k3 = mu_c * (z_rk + 0.5 * h_rk * k2) + u_m
        k4 = mu_c * (z_rk + h_rk * k3) + u_b
        z_rk = z_rk + (h_rk / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    assert abs(z_foh - z_rk) < 1e-11

    # 3. RegimeWeightedCRC3N log-domain kNN ESS floor: cures ESS=0 underflow at dist=50 & 1e4!
    m_pts = 100
    h_res = torch.linspace(0.05, 0.50, m_pts, dtype=torch.float64)
    h_reg = torch.zeros(m_pts, 4, dtype=torch.float64)
    h_days = torch.arange(16800, 16800 + m_pts, dtype=torch.int64)
    crc_off = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=0.5, use_log_domain_ess_floor=False)
    crc_on = w3n.RegimeWeightedCRC3N(
        alpha=0.10, bandwidth=0.5, use_log_domain_ess_floor=True, knn_min_neighbors=16
    )
    for ood_dist in (50.0, 1e4):
        c_ood = torch.tensor([[ood_dist, 0.0, 0.0, 0.0]], dtype=torch.float64)
        d_off = crc_off(h_res, h_reg, h_days, c_ood, 17050, return_diagnostics=True)
        spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
        d_on = crc_on(h_res, h_reg, h_days, c_ood, 17050, return_diagnostics=True)
        assert spy.calls == []
        monkeypatch.undo()
        assert float(d_off["effective_sample_size"]) == 0.0
        assert float(d_on["effective_sample_size"]) >= 4.0
        assert float(d_on["w_sum"]) >= 8.0
        assert bool(torch.isfinite(d_on["q_hat"]).all())
        assert float(d_on["q_hat"]) > float(h_res.quantile(0.90))


def test_w0a_6_r2_adamw_psrcl_fullrank_redo_3probe_f4_and_sf_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 regressions (#2009/#2010): AdamW PSR-CL, full-rank NO-ReDo, 3-probe F4, SF fail-closed."""
    torch.manual_seed(202616)
    gen = torch.Generator(device="cpu").manual_seed(202616)

    # 1. [W0A-P1-1] 500-step FP32 PSR-CL on 2D AdamW (use_muon=False, ROLE_READOUT_HEAD, & [1, D])
    d_in, d_out, rank = 32, 16, 4
    acts = torch.randn(96, d_in, generator=gen, dtype=torch.float64)
    vr = w3n.fit_pretrain_subspace_fp64(acts, rank_frac=0.125, min_rank=rank)
    for use_cwd_flag in (True, False):
        p_nomuon = nn.Parameter(torch.randn(d_out, d_in, generator=gen, dtype=torch.float32))
        p_head = nn.Parameter(torch.randn(d_out, d_in, generator=gen, dtype=torch.float32))
        p_head._v15_param_role = "ROLE_READOUT_HEAD"  # type: ignore[attr-defined]
        p_1row = nn.Parameter(torch.randn(1, d_in, generator=gen, dtype=torch.float32))
        w0_map = {
            p_nomuon: (p_nomuon.detach().to(torch.float64) @ vr).clone(),
            p_head: (p_head.detach().to(torch.float64) @ vr).clone(),
            p_1row: (p_1row.detach().to(torch.float64) @ vr).clone(),
        }
        opt = w3n.DampedCautiousNorMuonSF3N(
            [
                {"params": [p_nomuon], "use_muon": False, "lr": 1e-2, "adam_lr": 1e-2},
                {"params": [p_head, p_1row], "lr": 1e-2, "adam_lr": 1e-2},
            ],
            weight_decay=5e-2,
            cautious_wd=use_cwd_flag,
            enable_psr_cl=True,
            use_primal_lead_ema=True,
            oplora_bases={p_nomuon: vr, p_head: vr, p_1row: vr},
        )
        for _ in range(500):
            p_nomuon.grad = torch.randn(d_out, d_in, generator=gen, dtype=torch.float32)
            p_head.grad = torch.randn(d_out, d_in, generator=gen, dtype=torch.float32)
            p_1row.grad = torch.randn(1, d_in, generator=gen, dtype=torch.float32)
            opt.step()
        for prm, w0_vr in w0_map.items():
            d_tr = float(((prm.detach().to(torch.float64) @ vr) - w0_vr).norm() / w0_vr.norm())
            assert d_tr < 1e-6, f"AdamW PSR-CL train drift={d_tr:.3e} >= 1e-6 (cwd={use_cwd_flag})"
        opt.eval_params_()
        for prm, w0_vr in w0_map.items():
            d_ev = float(((prm.detach().to(torch.float64) @ vr) - w0_vr).norm() / w0_vr.norm())
            assert d_ev < 1e-6, f"AdamW PSR-CL eval drift={d_ev:.3e} >= 1e-6 (cwd={use_cwd_flag})"
        opt.train_params_()

    # 2. [W0A-P1-2] Full-rank r == D_in & fresh in span(V_r) across ALL 3 NO-ReDo helpers (<1e-14!)
    for d_r, r_r, force_in_span in ((64, 64, False), (512, 512, False), (64, 8, True)):
        q_full, _ = torch.linalg.qr(torch.randn(d_r, d_r, generator=gen, dtype=torch.float64))
        vr_r = q_full[:, :r_r].contiguous()
        h_r = 8
        fc_u = nn.Parameter(torch.randn(2 * h_r, d_r, generator=gen, dtype=torch.float64))
        fc_d = nn.Parameter(torch.randn(4, h_r, generator=gen, dtype=torch.float64))
        wu_vr0 = (fc_u.detach() @ vr_r).clone()
        dorm_r = torch.ones(h_r, dtype=torch.bool)
        w3n.no_redo_orthogonal_swiglu_reset_(fc_u, fc_d, dorm_r, basis_vr=vr_r, seed=11)
        assert (
            float(torch.linalg.norm(fc_u.detach() @ vr_r - wu_vr0) / torch.linalg.norm(wu_vr0))
            < 1e-14
        )

        p_opt = nn.Parameter(torch.randn(h_r, d_r, generator=gen, dtype=torch.float64))
        po_vr0 = (p_opt.detach() @ vr_r).clone()
        opt_r = w3n.DampedCautiousNorMuonSF3N(
            [p_opt], enable_psr_cl=True, oplora_bases={p_opt: vr_r}
        )
        opt_r.state[p_opt]["step"] = 3
        scores = torch.zeros(h_r, dtype=torch.float64)
        scores[-1] = 10.0
        opt_r.surgical_redo_reset_(p_opt, scores, basis_vr=vr_r, seed=13)
        assert (
            float(torch.linalg.norm(p_opt.detach() @ vr_r - po_vr0) / torch.linalg.norm(po_vr0))
            < 1e-14
        )

        cons = w3n.OPLoRANullSpaceConsolidator3N(vr_r, enable_psr_cl=True)
        w_src = torch.randn(h_r, d_r, generator=gen, dtype=torch.float64)
        f_raw = torch.randn(h_r, d_r, generator=gen, dtype=torch.float64)
        if force_in_span:
            f_raw = (f_raw @ vr_r) @ vr_r.T
        w_out = cons.project_redo_rows_orthogonal(w_src, f_raw, torch.ones(h_r, dtype=torch.bool))
        assert (
            float(torch.linalg.norm((w_out - w_src) @ vr_r) / torch.linalg.norm(w_src @ vr_r))
            < 1e-14
        )

    # 3. [W0A-P1-3] F4 3-probe spectral norm catches adversarial W_h orthogonal to v_cos & v_sin!
    def _make_orth_vec(dim: int) -> Tensor:
        idx = torch.arange(1, dim + 1, dtype=torch.float64)
        v1 = torch.cos(idx * 1.618033988749895)
        v1 = v1 / v1.norm()
        v2 = torch.sin(idx * 2.718281828459045)
        v2 = v2 - (v2 @ v1) * v1
        v2 = v2 / v2.norm()
        vo = torch.randn(dim, generator=gen, dtype=torch.float64)
        vo = vo - (vo @ v1) * v1 - (vo @ v2) * v2
        return vo / vo.norm()

    # 3a. Dense D=16 adversarial rank-1 W_h = 50 * u @ v_orth^T
    f4_dense = w3n.F4UnifiedCfCETD4RKPSGD3N(
        16, dtype=torch.float64, enable_fixed_etd4rk_dispatch=True, max_forcing_spectral_norm=0.75
    )
    vo16 = _make_orth_vec(16)
    u16 = torch.randn(16, generator=gen, dtype=torch.float64)
    u16 = u16 / u16.norm()
    with torch.no_grad():
        assert f4_dense.nlin_fc is not None
        f4_dense.nlin_fc.weight.zero_()
        f4_dense.nlin_fc.weight[:, :16].copy_(50.0 * torch.outer(u16, vo16))
        f4_dense.nlin_fc.bias.zero_()
    spy = _SyncSpy(monkeypatch)
    hs_dense = f4_dense._h_block_spectral_scale_fp64(torch.device("cpu"))
    assert spy.calls == []
    monkeypatch.undo()
    assert abs(float(hs_dense.item()) - (0.75 / 50.0)) < 1e-6

    # 3b. LRA D=520 adversarial rank-1 AND cancelling-column W_o W_{i,h}
    f4_lra = w3n.F4UnifiedCfCETD4RKPSGD3N(
        520, dtype=torch.float64, enable_fixed_etd4rk_dispatch=True, max_forcing_spectral_norm=0.75
    )
    vo520 = _make_orth_vec(520)
    u520 = torch.randn(520, generator=gen, dtype=torch.float64)
    u520 = u520 / u520.norm()
    u_cancel = torch.randn(520, generator=gen, dtype=torch.float64)
    u_cancel = u_cancel / u_cancel.norm()
    v_cancel = torch.randn(520, generator=gen, dtype=torch.float64)
    v_cancel = v_cancel / v_cancel.norm()
    with torch.no_grad():
        assert f4_lra.nlin_in is not None and f4_lra.nlin_out is not None
        f4_lra.nlin_in.weight.zero_()
        f4_lra.nlin_out.weight.zero_()
        # Slots 0 & 1 cancel identically (100*u*v^T - 100*u*v^T = 0); slot 2 has 50*u520*vo520^T!
        f4_lra.nlin_out.weight[:, 0].copy_(100.0 * u_cancel)
        f4_lra.nlin_in.weight[0, :520].copy_(v_cancel)
        f4_lra.nlin_out.weight[:, 1].copy_(-100.0 * u_cancel)
        f4_lra.nlin_in.weight[1, :520].copy_(v_cancel)
        f4_lra.nlin_out.weight[:, 2].copy_(50.0 * u520)
        f4_lra.nlin_in.weight[2, :520].copy_(vo520)
    spy = _SyncSpy(monkeypatch)
    hs_lra = f4_lra._h_block_spectral_scale_fp64(torch.device("cpu"))
    assert spy.calls == []
    monkeypatch.undo()
    assert abs(float(hs_lra.item()) - (0.75 / 50.0)) < 1e-6
    # Zero W_h returns exact 1.0 finite
    with torch.no_grad():
        f4_lra.nlin_in.weight.zero_()
        f4_lra.nlin_out.weight.zero_()
    assert float(f4_lra._h_block_spectral_scale_fp64(torch.device("cpu")).item()) == 1.0

    # 4. [W0A-P2-1] Fail-closed enable_psr_cl=True + schedule_free_beta > 0 without Primal Lead-EMA
    p_sf = nn.Parameter(torch.randn(8, 8, generator=gen, dtype=torch.float32))
    with pytest.raises(w3n.Wave3NContractError, match="use_primal_lead_ema"):
        w3n.DampedCautiousNorMuonSF3N(
            [p_sf], enable_psr_cl=True, schedule_free_beta=0.9, use_primal_lead_ema=False
        )
    with pytest.raises(w3n.Wave3NContractError, match="use_primal_lead_ema"):
        w3n.DampedCautiousNorMuonSF3N(
            [{"params": [p_sf], "schedule_free_beta": 0.9}],
            enable_psr_cl=True,
            use_primal_lead_ema=False,
        )
    # Dynamic param_group mutation fails closed atomically without mutating weight or state
    opt_dyn = w3n.DampedCautiousNorMuonSF3N(
        [p_sf], enable_psr_cl=True, schedule_free_beta=0.0, use_primal_lead_ema=False
    )
    snap_sf = p_sf.detach().clone()
    opt_dyn.param_groups[0]["schedule_free_beta"] = 0.9
    p_sf.grad = torch.randn_like(p_sf)
    with pytest.raises(w3n.Wave3NContractError, match="use_primal_lead_ema"):
        opt_dyn.step()
    assert torch.equal(_bits(p_sf.detach()), _bits(snap_sf))
    assert len(opt_dyn.state) == 0
    # Valid combination: enable_psr_cl=True + schedule_free_beta=0.9 + use_primal_lead_ema=True!
    opt_ok = w3n.DampedCautiousNorMuonSF3N(
        [p_sf], enable_psr_cl=True, schedule_free_beta=0.9, use_primal_lead_ema=True
    )
    p_sf.grad = torch.randn_like(p_sf)
    opt_ok.step()
    assert "z_primal" in opt_ok.state[p_sf]

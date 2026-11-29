#!/usr/bin/env python3
"""FM-8 Isolated CRYPTO 24/7 SOTA Arena (V12.5 MARS-TITAN vs ALL 12 External SOTA Rivals).

100% REAL data (`0%` synthetic), strict `< 2024-01-01` seal (`max_day < 19723`, virgin 2024
holdout untouched), strict IEEE `FP32` (`allow_tf32=False, autocast=False`), `periods_per_year=365`.

Builds causal 36-feature daily microstructure + multi-horizon + taker-flow + 8h perpetual funding
session panels across 80 liquid non-leveraged spot USDT majors (`2014-09-17 .. 2023-12-31`), then
trains head-to-head on the EXACT SAME `train/val/cal/eval` splits:
  - MARS-TITAN V12.5 (`BASE_NO_INNOV`, `SYMPLECTIC_FISHER_NOJEPA`, `SYMPLECTIC_FISHER_MCJEPA_S`,
    `MOE_LOOP_WIDE_MCJEPA`) + `V12_PARETO_APEX`
  - ALL 12 External SOTA Rivals (`Zero`, `Ridge`, `Boosting`, `DLinear`, `LSTM`, `GRU`,
    `CompactTransformer`, `MASTER_CrossStock`, `iTransformer`, `PatchTST`, `TimeMixer`,
    `MambaStock`) using the exact canonical `mars_titan.models.baselines.master_cross_stock_sota`.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet  # noqa: E402

from mars_titan.models.baselines.master_cross_stock_sota import (  # noqa: E402
    QUANTILE_LEVELS_9,
    BaselineTrainConfig,
    BoostingCrossSectionBaseline,
    RidgeCrossSectionBaseline,
    ZeroBaseline,
    _rank_ic_np,
    extract_session_feature_tensors,
    train_pytorch_baseline_on_splits,
)
from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (  # noqa: E402
    OrthogonalDualPathSymplecticNet,
    dualpath_linear_aux_loss,
    get_dualpath_param_groups,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    FinanceFAMO,
    StrictFP32MultiTaskLosses,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (  # noqa: E402
    CompletePScalingLawConfig,
    FactoredCautiousAdamWFP32,
    MarsTitanScalableMoELoopNet,
    MCJEPAPretrainerV12,
    compute_completep_param_groups,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)

PRE_2024_DAY_LIMIT: int = 19723  # 2024-01-01 UTC epoch day
_Z_Q9 = np.array(
    [-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326], dtype=np.float32
)


def _iso_to_epoch_day(date_str: str) -> int:
    d = datetime.date.fromisoformat(str(date_str)[:10])
    return (d - datetime.date(1970, 1, 1)).days


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    c = np.cumsum(np.r_[0.0, x])
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / float(i - lo + 1)
    return out


def _rolling_std(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(x, 0.03, dtype=np.float64)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        seg = x[lo : i + 1]
        out[i] = float(np.std(seg)) if len(seg) >= 2 else 0.03
    return np.clip(out, 0.005, 0.40)


def _rolling_max(x: np.ndarray, w: int) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    for i in range(len(x)):
        out[i] = float(np.max(x[max(0, i - w + 1) : i + 1]))
    return out


def _rolling_min(x: np.ndarray, w: int) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    for i in range(len(x)):
        out[i] = float(np.min(x[max(0, i - w + 1) : i + 1]))
    return out


def build_crypto_24x7_causal_sessions(
    crypto_pre2024_root: Path,
    *,
    min_assets_per_session: int = 20,
    eval_sessions: int = 240,
    cal_sessions: int = 80,
    val_sessions: int = 120,
) -> dict[str, Any]:
    """Build strictly causal, zero-lookahead, `< 2024-01-01` Crypto 24/7 session splits."""
    p_1d = crypto_pre2024_root / "CRYPTO" / "precios_multiresolucion" / "1d" / "all_days.parquet"
    p_fund = crypto_pre2024_root / "CRYPTO" / "derivados" / "funding_rate_pre2024.parquet"
    if not p_1d.is_file():
        raise FileNotFoundError(f"Missing real pre2024 crypto daily parquet: {p_1d}")

    tbl = pq.read_table(str(p_1d))
    rows = tbl.to_pylist()

    # Aggregate 8h perpetual funding rates strictly by (symbol, session_date)
    fund_daily: dict[tuple[str, str], float] = {}
    if p_fund.is_file():
        ftbl = pq.read_table(str(p_fund))
        for r in ftbl.to_pylist():
            sd = str(r["session_date"])[:10]
            if sd >= "2024-01-01":
                raise RuntimeError(f"2024 seal violation in crypto funding: {sd}")
            key = (str(r["symbol"]), sd)
            fund_daily[key] = fund_daily.get(key, 0.0) + float(r.get("funding_rate") or 0.0)

    # Group daily rows by symbol & sort chronologically
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        sd = str(r["session_date"])[:10]
        if sd >= "2024-01-01":
            raise RuntimeError(f"2024 seal violation in crypto daily parquet: {sd}")
        by_sym.setdefault(str(r["symbol"]), []).append(r)

    for sym in by_sym:
        by_sym[sym].sort(key=lambda x: str(x["session_date"]))

    # Extract BTC daily return series for strictly causal rolling BTC-beta & macro context
    btc_ret_by_date: dict[str, float] = {}
    if "BTCUSDT" in by_sym:
        b_rows = by_sym["BTCUSDT"]
        for i in range(1, len(b_rows)):
            c0 = float(b_rows[i - 1]["close"])
            c1 = float(b_rows[i]["close"])
            if c0 > 0.0:
                btc_ret_by_date[str(b_rows[i]["session_date"])[:10]] = (c1 - c0) / c0

    sym_to_id = {s: idx for idx, s in enumerate(sorted(by_sym.keys()))}
    by_date: dict[str, list[dict[str, Any]]] = {}

    for sym, s_rows in sorted(by_sym.items()):
        n = len(s_rows)
        if n < 100:
            continue
        dates = [str(r["session_date"])[:10] for r in s_rows]
        op = np.array([max(float(r["open"]), 1e-12) for r in s_rows], dtype=np.float64)
        hi = np.array([max(float(r["high"]), 1e-12) for r in s_rows], dtype=np.float64)
        lo = np.array([max(float(r["low"]), 1e-12) for r in s_rows], dtype=np.float64)
        cl = np.array([max(float(r["close"]), 1e-12) for r in s_rows], dtype=np.float64)
        qv = np.array(
            [max(float(r.get("quote_volume") or 0.0), 0.0) for r in s_rows], dtype=np.float64
        )
        nt = np.array([max(float(r.get("n_trades") or 0.0), 0.0) for r in s_rows], dtype=np.float64)
        tbr = np.array(
            [
                float(r.get("taker_buy_ratio") if r.get("taker_buy_ratio") is not None else 0.5)
                for r in s_rows
            ],
            dtype=np.float64,
        )
        has_t = np.array(
            [1.0 if r.get("has_taker_flow") else 0.0 for r in s_rows], dtype=np.float64
        )
        f_arr = np.array([fund_daily.get((sym, d), 0.0) for d in dates], dtype=np.float64)
        f_obs = np.array([1.0 if (sym, d) in fund_daily else 0.0 for d in dates], dtype=np.float64)
        btc_r = np.array([btc_ret_by_date.get(d, 0.0) for d in dates], dtype=np.float64)

        ret1 = np.zeros(n, dtype=np.float64)
        ret1[1:] = (cl[1:] - cl[:-1]) / cl[:-1]
        ret1 = np.clip(ret1, -0.80, 3.00)

        def _lag_ret(k: int, _cl: np.ndarray = cl, _n: int = n) -> np.ndarray:
            out = np.zeros(_n, dtype=np.float64)
            if _n > k:
                out[k:] = (_cl[k:] - _cl[:-k]) / _cl[:-k]
            return np.clip(out, -0.90, 5.0)

        r2, r3, r5, r7, r14, r21, r30, r60, r90 = (
            _lag_ret(2),
            _lag_ret(3),
            _lag_ret(5),
            _lag_ret(7),
            _lag_ret(14),
            _lag_ret(21),
            _lag_ret(30),
            _lag_ret(60),
            _lag_ret(90),
        )
        v5, v14, v30, v60 = (
            _rolling_std(ret1, 5),
            _rolling_std(ret1, 14),
            _rolling_std(ret1, 30),
            _rolling_std(ret1, 60),
        )
        gk_range = np.log(np.maximum(hi / lo, 1.0))
        body = (cl - op) / cl
        up_sh = (hi - np.maximum(op, cl)) / cl
        dn_sh = (np.minimum(op, cl) - lo) / cl
        vol_ratio = np.clip(v5 / np.maximum(v30, 1e-4), 0.1, 5.0)

        tbr_c = tbr - 0.5
        tbr_7 = _rolling_mean(tbr_c, 7)
        tbr_d = tbr_c - tbr_7
        lqv = np.log1p(qv)
        lqv_z = lqv - _rolling_mean(lqv, 30)
        lnt = np.log1p(nt)
        lnt_z = lnt - _rolling_mean(lnt, 30)
        amihud = np.abs(ret1) / np.maximum(lqv, 1.0)

        f_7 = _rolling_mean(f_arr, 7)
        f_d = f_arr - f_7

        h30 = _rolling_max(hi, 30)
        l30 = _rolling_min(lo, 30)
        dist_h30 = (cl / np.maximum(h30, 1e-12)) - 1.0
        dist_l30 = (cl / np.maximum(l30, 1e-12)) - 1.0
        up_m = _rolling_mean(np.maximum(ret1, 0.0), 14)
        dn_m = _rolling_mean(np.maximum(-ret1, 0.0), 14)
        rsi14 = (up_m / np.maximum(up_m + dn_m, 1e-8)) - 0.5

        # Strictly causal 30d rolling BTC beta & residual return
        beta_btc = np.ones(n, dtype=np.float64)
        for i in range(30, n):
            seg_a = ret1[i - 29 : i + 1]
            seg_b = btc_r[i - 29 : i + 1]
            vb = float(np.var(seg_b))
            if vb > 1e-10:
                cov = float(np.mean((seg_a - seg_a.mean()) * (seg_b - seg_b.mean())))
                beta_btc[i] = float(np.clip(cov / vb, -2.0, 4.0))
        resid_ret = ret1 - beta_btc * btc_r
        rev_inter = ret1 * vol_ratio

        adv30 = _rolling_mean(qv, 30)

        # Sample i predicts strictly future return (cl[i+1] - cl[i]) / cl[i].
        # Verify dates[i+1] is strictly next day (< 2024-01-01) so zero lookahead.
        for i in range(90, n - 1):
            d_curr = _iso_to_epoch_day(dates[i])
            d_next = _iso_to_epoch_day(dates[i + 1])
            if d_next >= PRE_2024_DAY_LIMIT or (d_next - d_curr) != 1:
                continue
            y_next = (cl[i + 1] - cl[i]) / cl[i]
            if not math.isfinite(y_next) or adv30[i] < 1e4:
                continue
            dow = datetime.date.fromisoformat(dates[i]).weekday()
            feat = np.array(
                [
                    ret1[i],
                    r2[i],
                    r3[i],
                    r5[i],
                    r7[i],
                    r14[i],
                    r21[i],
                    r30[i],
                    r60[i],
                    r90[i],
                    v5[i],
                    v14[i],
                    v30[i],
                    v60[i],
                    gk_range[i],
                    body[i],
                    up_sh[i],
                    dn_sh[i],
                    vol_ratio[i],
                    tbr_c[i],
                    tbr_7[i],
                    tbr_d[i],
                    lqv_z[i],
                    lnt_z[i],
                    amihud[i],
                    has_t[i],
                    f_arr[i] * 1e3,
                    f_7[i] * 1e3,
                    f_d[i] * 1e3,
                    f_obs[i],
                    dist_h30[i],
                    dist_l30[i],
                    rsi14[i],
                    resid_ret[i],
                    rev_inter[i],
                    math.sin(2.0 * math.pi * dow / 7.0),
                    math.cos(2.0 * math.pi * dow / 7.0),
                    beta_btc[i],
                ],
                dtype=np.float32,
            )
            by_date.setdefault(dates[i], []).append(
                {
                    "aid": sym_to_id[sym],
                    "feat": np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0),
                    "y": float(y_next),
                    "vol": float(v14[i]),
                    "adv": float(max(adv30[i], 1e4)),
                    "exp": np.array(
                        [
                            math.log1p(max(adv30[i], 1e4)),
                            float(v14[i]),
                            float(r30[i]),
                            float(beta_btc[i]),
                        ],
                        dtype=np.float32,
                    ),
                    "ret1": float(ret1[i]),
                    "fund": float(f_arr[i] * 1e3),
                }
            )

    # Assemble chronological session dicts (strictly cross-sectionally standardized per day t)
    sessions: list[dict[str, torch.Tensor]] = []
    for sd in sorted(by_date.keys()):
        items = by_date[sd]
        if len(items) < min_assets_per_session:
            continue
        items.sort(key=lambda x: x["aid"])
        day_i = _iso_to_epoch_day(sd)
        if day_i >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(f"2024 seal violation at session {sd}")

        x_raw = np.stack([it["feat"] for it in items], axis=0).astype(np.float32)
        # Causal per-session cross-sectional z-score within day t.
        cs_mean = np.mean(x_raw, axis=0, keepdims=True)
        cs_std = np.std(x_raw, axis=0, keepdims=True)
        x_cs = np.clip((x_raw - cs_mean) / np.where(cs_std > 1e-6, cs_std, 1.0), -5.0, 5.0)
        x_full = np.concatenate([np.clip(x_raw, -10.0, 10.0), x_cs], axis=-1).astype(np.float32)

        y_arr = np.array([it["y"] for it in items], dtype=np.float32)
        vol_arr = np.array([it["vol"] for it in items], dtype=np.float32)
        adv_arr = np.array([it["adv"] for it in items], dtype=np.float32)
        exp_arr = np.stack([it["exp"] for it in items], axis=0).astype(np.float32)
        aid_arr = np.array([it["aid"] for it in items], dtype=np.int64)

        # Strictly causal market macro vector from day t observations only
        r1_vec = np.array([it["ret1"] for it in items], dtype=np.float32)
        f_vec = np.array([it["fund"] for it in items], dtype=np.float32)
        macro_v = np.array(
            [
                float(np.mean(r1_vec)),
                float(np.std(r1_vec)),
                float(np.mean(r1_vec > 0.0) - 0.5),
                float(np.median(vol_arr)),
                float(np.mean(f_vec)),
                float(np.std(f_vec)),
                float(btc_ret_by_date.get(sd, 0.0)),
                float(len(items)) / 80.0,
            ],
            dtype=np.float32,
        )

        sessions.append(
            {
                "prices": torch.from_numpy(x_full),
                "macro": torch.from_numpy(macro_v),
                "target_returns": torch.from_numpy(y_arr[:, None]),
                "realized_vol": torch.from_numpy(vol_arr),
                "adv_usd": torch.from_numpy(adv_arr),
                "exposures": torch.from_numpy(exp_arr),
                "asset_ids": torch.from_numpy(aid_arr),
                "day_int": torch.tensor(day_i, dtype=torch.int64),
            }
        )

    tot = len(sessions)
    min_need = eval_sessions + cal_sessions + val_sessions + 200
    if tot < min_need:
        raise RuntimeError(f"Insufficient crypto sessions ({tot} < {min_need})")

    ev_s = sessions[-eval_sessions:]
    cal_s = sessions[-(eval_sessions + cal_sessions) : -eval_sessions]
    val_s = sessions[
        -(eval_sessions + cal_sessions + val_sessions) : -(eval_sessions + cal_sessions)
    ]
    tr_s = sessions[: -(eval_sessions + cal_sessions + val_sessions)]

    return {
        "train": tr_s,
        "val": val_s,
        "cal": cal_s,
        "eval": ev_s,
        "summary": {
            "total_sessions": tot,
            "train_sessions": len(tr_s),
            "val_sessions": len(val_s),
            "cal_sessions": len(cal_s),
            "eval_sessions": len(ev_s),
            "d_in": int(tr_s[0]["prices"].shape[-1]),
            "d_macro": int(tr_s[0]["macro"].shape[-1]),
            "eval_max_day": int(ev_s[-1]["day_int"].item()),
            "eval_n_obs": sum(int(s["target_returns"].shape[0]) for s in ev_s),
        },
    }


def _flatten_split_for_tabular(
    sessions: list[dict[str, torch.Tensor]],
) -> dict[str, np.ndarray]:
    xs, ys, vols, advs, exps, aids, days = [], [], [], [], [], [], []
    bounds: list[tuple[int, int]] = []
    off = 0
    for s in sessions:
        x_t, _ = extract_session_feature_tensors(s, device="cpu")
        xn = x_t.numpy().astype(np.float32)
        yn = s["target_returns"][:, 0].numpy().astype(np.float32)
        n = len(yn)
        xs.append(xn)
        ys.append(yn)
        vols.append(s["realized_vol"].numpy().astype(np.float32))
        advs.append(s["adv_usd"].numpy().astype(np.float32))
        exps.append(s["exposures"].numpy().astype(np.float32))
        aids.append(s["asset_ids"].numpy().astype(np.int64))
        days.append(np.full(n, int(s["day_int"].item()), dtype=np.int64))
        bounds.append((off, off + n))
        off += n
    return {
        "x": np.concatenate(xs, axis=0),
        "y": np.concatenate(ys, axis=0),
        "vol": np.concatenate(vols, axis=0),
        "adv": np.concatenate(advs, axis=0),
        "exp": np.concatenate(exps, axis=0),
        "aid": np.concatenate(aids, axis=0),
        "day": np.concatenate(days, axis=0),
        "bounds": np.asarray(bounds, dtype=np.int64),
    }


def _save_crypto_npz(
    path: Path,
    *,
    cal_arr: dict[str, np.ndarray],
    ev_arr: dict[str, np.ndarray],
    model_id: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "market": np.array("CRYPTO"),
        "champion_id": np.array(model_id),
        "precision": np.array("fp32_strict"),
        "quantile_levels": np.asarray(QUANTILE_LEVELS_9, dtype=np.float32),
    }
    for prefix, arr in (("cal", cal_arr), ("ev", ev_arr)):
        for k in ("pred", "y", "q", "vol", "adv", "exp", "aid", "day", "bounds"):
            if k in arr and arr[k] is not None:
                payload[f"{prefix}_{k}"] = arr[k]
        if "prob_up" in arr and arr["prob_up"] is not None:
            payload[f"{prefix}_prob_up"] = arr["prob_up"]
        if "conf" in arr and arr["conf"] is not None:
            payload[f"{prefix}_conf"] = arr["conf"]
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp, path)


def _eval_mars_net(
    model: torch.nn.Module,
    sessions: list[dict[str, torch.Tensor]],
    *,
    device: torch.device,
) -> tuple[float, dict[str, np.ndarray]]:
    model.eval()
    preds, ys, qs, probs, vols, advs, exps, aids, days, confs = (
        [],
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
    bounds: list[tuple[int, int]] = []
    ics: list[float] = []
    off = 0
    with torch.no_grad():
        for s in sessions:
            x = s["prices"].to(device=device, dtype=torch.float32)
            mac = s["macro"].to(device=device, dtype=torch.float32)
            out = model(x, macro=mac)
            p_np = torch.nan_to_num(out["y_hat"], nan=0.0).cpu().numpy().astype(np.float32)
            q_np = (
                torch.sort(torch.nan_to_num(out["quantiles"], nan=0.0), dim=-1)
                .values.cpu()
                .numpy()
                .astype(np.float32)
            )
            pr_np = (
                torch.sigmoid(torch.nan_to_num(out["dir_logit"], nan=0.0).clamp(-12.0, 12.0))
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            c_np = (1.0 - 0.5 * out["p_noise"]).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
            y_np = s["target_returns"][:, 0].numpy().astype(np.float32)
            n = len(p_np)
            preds.append(p_np)
            ys.append(y_np)
            qs.append(q_np)
            probs.append(pr_np)
            vols.append(s["realized_vol"].numpy().astype(np.float32))
            advs.append(s["adv_usd"].numpy().astype(np.float32))
            exps.append(s["exposures"].numpy().astype(np.float32))
            aids.append(s["asset_ids"].numpy().astype(np.int64))
            days.append(np.full(n, int(s["day_int"].item()), dtype=np.int64))
            confs.append(c_np)
            bounds.append((off, off + n))
            off += n
            ics.append(_rank_ic_np(p_np, y_np))
    return float(np.mean(ics)), {
        "pred": np.concatenate(preds),
        "y": np.concatenate(ys),
        "q": np.concatenate(qs, axis=0),
        "prob_up": np.concatenate(probs),
        "vol": np.concatenate(vols),
        "adv": np.concatenate(advs),
        "exp": np.concatenate(exps, axis=0),
        "aid": np.concatenate(aids),
        "day": np.concatenate(days),
        "bounds": np.asarray(bounds, dtype=np.int64),
        "conf": np.concatenate(confs),
    }


def _train_mars_crypto_model(
    *,
    tag: str,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    mcjepa_epochs: int,
    max_epochs: int,
    splits: dict[str, Any],
    out_npz: Path,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if mcjepa_epochs > 0 and isinstance(model, MarsTitanScalableMoELoopNet):
        pre = MCJEPAPretrainerV12(model, k_factors=8, mask_ratio=0.25).to(device)
        p_opt = FactoredCautiousAdamWFP32(
            [p for p in pre.parameters() if p.requires_grad], lr=3e-4, weight_decay=5e-4
        )
        j_sess = splits["train"][:-5]
        for _ in range(mcjepa_epochs):
            pre.train()
            p_opt.zero_grad(set_to_none=True)
            for idx_s, s in enumerate(j_sess):
                x = s["prices"].to(device=device, dtype=torch.float32)
                mac = s["macro"].to(device=device, dtype=torch.float32)
                l_j = pre.forward_pretrain_step(x, macro=mac)["total_loss"]
                if torch.isfinite(l_j):
                    (l_j / 8.0).backward()
                if (idx_s + 1) % 8 == 0 or (idx_s + 1) == len(j_sess):
                    torch.nn.utils.clip_grad_norm_(pre.parameters(), 1.0)
                    p_opt.step()
                    p_opt.zero_grad(set_to_none=True)
                    pre.update_ema()
        del pre, p_opt

    crit = StrictFP32MultiTaskLosses().to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)
    best_ic = -1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        buf_tl: list[torch.Tensor] = []
        for idx_s, s in enumerate(splits["train"]):
            x = s["prices"].to(device=device, dtype=torch.float32)
            mac = s["macro"].to(device=device, dtype=torch.float32)
            y1 = s["target_returns"][:, 0].to(device=device, dtype=torch.float32)
            out = model(x, macro=mac)
            tl = crit(out, y1)
            loss = famo.combine_losses(tl) + 0.005 * out["gib_loss"]
            if not torch.isfinite(loss):
                continue
            (loss / 8.0).backward()
            buf_tl.append(tl.detach())
            if len(buf_tl) >= 8 or (idx_s + 1) == len(splits["train"]):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                famo.update_logits(torch.stack(buf_tl).mean(dim=0))
                buf_tl.clear()
        val_ic, _ = _eval_mars_net(model, splits["val"], device=device)
        if val_ic > best_ic:
            best_ic = val_ic
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep >= 4 and no_imp >= 3:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    _, cal_arr = _eval_mars_net(model, splits["cal"], device=device)
    ev_ic, ev_arr = _eval_mars_net(model, splits["eval"], device=device)
    _save_crypto_npz(out_npz, cal_arr=cal_arr, ev_arr=ev_arr, model_id=tag)
    print(
        f"[CRYPTO-ARENA][MARS] {tag:<32} | val_IC={best_ic:+.5f} raw_ev_IC={ev_ic:+.5f} "
        f"wall={time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {"model_id": tag, "val_ic": round(best_ic, 5), "raw_ev_ic": round(ev_ic, 5)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FM-8 Real Crypto 24/7 SOTA Arena (V12.5)")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument("--dry-run-data", action="store_true")
    ns = p.parse_args(argv)
    phase2_dir = Path(ns.phase2_dir)
    crypto_root = phase2_dir / "crypto_24x7_pre2024_v12_majors"
    out_dir = phase2_dir / "crypto_24x7_sota_arena_v12_5"
    npz_dir = out_dir / "npz" / "CRYPTO"
    npz_dir.mkdir(parents=True, exist_ok=True)

    splits = build_crypto_24x7_causal_sessions(crypto_root)
    print(f"[CRYPTO-ARENA][DATA] {splits['summary']}", flush=True)
    if ns.dry_run_data:
        return 0

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bw = build_blackwell_profile(
        "dgx_gb10" if dev.type == "cuda" else "cpu", precision="fp32_strict"
    )
    apply_blackwell_fp32_profile(bw)

    d_in = int(splits["summary"]["d_in"])
    d_macro = int(splits["summary"]["d_macro"])
    n_obs = sum(int(s["target_returns"].shape[0]) for s in splits["train"])

    logs: list[dict[str, Any]] = []

    # --- 1. Train MARS-TITAN V12 / V12.5 Family Models on Crypto 24/7 ---
    cfg_base = CompletePScalingLawConfig(
        d_model=256,
        d_ff_shared=384,
        d_ff_expert=384,
        n_layers=3,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        use_symplectic_loop=False,
        use_fisher_shrinkage=False,
    )
    cfg_s = CompletePScalingLawConfig(
        d_model=256,
        d_ff_shared=384,
        d_ff_expert=384,
        n_layers=3,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )
    cfg_wide = CompletePScalingLawConfig(
        d_model=384,
        d_ff_shared=512,
        d_ff_expert=512,
        n_layers=4,
        n_loops=2,
        n_shared_experts=2,
        n_routed_experts=10,
        top_k=2,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )

    for tag, cfg, j_ep, seed in (
        ("V12_5_BASE_NO_INNOV", cfg_base, 0, 42),
        ("V12_5_SYMPLECTIC_FISHER_NOJEPA", cfg_s, 0, 42),
        ("V12_5_SYMPLECTIC_FISHER_MCJEPA_S", cfg_s, 3, 42),
        ("V12_5_MOE_LOOP_WIDE_MCJEPA", cfg_wide, 3, 101),
    ):
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        net = MarsTitanScalableMoELoopNet(d_in=d_in, d_macro=d_macro, cfg=cfg, drop_path=0.05).to(
            device=dev, dtype=torch.float32
        )
        groups, _ = compute_completep_param_groups(net, n_train_obs=n_obs)
        opt = FactoredCautiousAdamWFP32(groups, lr=cfg.base_lr)
        logs.append(
            _train_mars_crypto_model(
                tag=tag,
                model=net,
                opt=opt,
                mcjepa_epochs=j_ep,
                max_epochs=10,
                splits=splits,
                out_npz=npz_dir / f"MARS_TITAN__{tag}.npz",
                device=dev,
            )
        )
        del net, opt
        gc.collect()

    # V12.6 Orthogonal Dual-Path Symplectic MoE + Causal Streaming Memory Bank on Crypto 24/7
    torch.manual_seed(42)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(42)
    net_dp = OrthogonalDualPathSymplecticNet(
        d_in=d_in, d_macro=d_macro, cfg=cfg_s, d_mem_proj=24, drop_path=0.04
    ).to(device=dev, dtype=torch.float32)
    opt_dp = FactoredCautiousAdamWFP32(
        get_dualpath_param_groups(net_dp, base_lr=3.5e-4, deep_wd=5e-4, linear_wd=2e-2), lr=3.5e-4
    )
    crit_dp = StrictFP32MultiTaskLosses().to(dev)
    famo_dp = FinanceFAMO(n_tasks=6, device=dev, lr=0.015, ema_decay=0.90)
    t_dp0 = time.monotonic()
    best_dp_ic = -1e9
    best_dp_sd = {k: v.detach().cpu().clone() for k, v in net_dp.state_dict().items()}
    no_imp_dp = 0

    def _eval_dp_crypto(mdl, sess_list, warmup_list):
        mdl.eval()
        bk = mdl.init_memory_bank()
        with torch.no_grad():
            for sw in warmup_list[-25:]:
                _ = mdl(
                    sw["prices"].to(device=dev, dtype=torch.float32),
                    macro=sw["macro"].to(device=dev, dtype=torch.float32),
                    asset_ids=sw["asset_ids"].to(device=dev),
                    mem_bank=bk,
                )
            ps, ys, qs, prs, vs, as_, es, ids, ds, cs = [], [], [], [], [], [], [], [], [], []
            bds, ics_l, off_i = [], [], 0
            for ss in sess_list:
                o = mdl(
                    ss["prices"].to(device=dev, dtype=torch.float32),
                    macro=ss["macro"].to(device=dev, dtype=torch.float32),
                    asset_ids=ss["asset_ids"].to(device=dev),
                    mem_bank=bk,
                )
                pn = torch.nan_to_num(o["y_hat"], nan=0.0).cpu().numpy().astype(np.float32)
                qn = (
                    torch.sort(torch.nan_to_num(o["quantiles"], nan=0.0), dim=-1)
                    .values.cpu()
                    .numpy()
                    .astype(np.float32)
                )
                prn = (
                    torch.sigmoid(torch.nan_to_num(o["dir_logit"], nan=0.0).clamp(-12.0, 12.0))
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                cn = (1.0 - 0.5 * o["p_noise"]).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
                yn = ss["target_returns"][:, 0].numpy().astype(np.float32)
                n_r = len(pn)
                ps.append(pn)
                ys.append(yn)
                qs.append(qn)
                prs.append(prn)
                vs.append(ss["realized_vol"].numpy().astype(np.float32))
                as_.append(ss["adv_usd"].numpy().astype(np.float32))
                es.append(ss["exposures"].numpy().astype(np.float32))
                ids.append(ss["asset_ids"].numpy().astype(np.int64))
                ds.append(np.full(n_r, int(ss["day_int"].item()), dtype=np.int64))
                cs.append(cn)
                bds.append((off_i, off_i + n_r))
                off_i += n_r
                ics_l.append(_rank_ic_np(pn, yn))
        return float(np.mean(ics_l)), {
            "pred": np.concatenate(ps),
            "y": np.concatenate(ys),
            "q": np.concatenate(qs, axis=0),
            "prob_up": np.concatenate(prs),
            "vol": np.concatenate(vs),
            "adv": np.concatenate(as_),
            "exp": np.concatenate(es, axis=0),
            "aid": np.concatenate(ids),
            "day": np.concatenate(ds),
            "bounds": np.asarray(bds, dtype=np.int64),
            "conf": np.concatenate(cs),
        }

    for ep in range(1, 11):
        net_dp.train()
        bk = net_dp.init_memory_bank()
        opt_dp.zero_grad(set_to_none=True)
        buf_tl = []
        for idx_s, ss in enumerate(splits["train"]):
            o = net_dp(
                ss["prices"].to(device=dev, dtype=torch.float32),
                macro=ss["macro"].to(device=dev, dtype=torch.float32),
                asset_ids=ss["asset_ids"].to(device=dev),
                mem_bank=bk,
            )
            y1 = ss["target_returns"][:, 0].to(device=dev, dtype=torch.float32)
            tl = crit_dp(o, y1)
            loss_dp = (
                famo_dp.combine_losses(tl)
                + 0.65 * dualpath_linear_aux_loss(o["y_lin"], y1)
                + 0.005 * o["gib_loss"]
            )
            if torch.isfinite(loss_dp):
                (loss_dp / 8.0).backward()
                buf_tl.append(tl.detach())
            if len(buf_tl) >= 8 or (idx_s + 1) == len(splits["train"]):
                torch.nn.utils.clip_grad_norm_(net_dp.parameters(), 1.0)
                opt_dp.step()
                opt_dp.zero_grad(set_to_none=True)
                if buf_tl:
                    famo_dp.update_logits(torch.stack(buf_tl).mean(dim=0))
                    buf_tl.clear()
        v_ic, _ = _eval_dp_crypto(net_dp, splits["val"], splits["train"])
        if v_ic > best_dp_ic:
            best_dp_ic = v_ic
            best_dp_sd = {k: v.detach().cpu().clone() for k, v in net_dp.state_dict().items()}
            no_imp_dp = 0
        else:
            no_imp_dp += 1
        if ep >= 4 and no_imp_dp >= 3:
            break
    net_dp.load_state_dict({k: v.to(dev) for k, v in best_dp_sd.items()})
    _, cal_dp = _eval_dp_crypto(net_dp, splits["cal"], splits["val"])
    ev_dp_ic, ev_dp = _eval_dp_crypto(net_dp, splits["eval"], splits["cal"])
    _save_crypto_npz(
        npz_dir / "MARS_TITAN__V12_6_DUALPATH_ORTHO_SYMP.npz",
        cal_arr=cal_dp,
        ev_arr=ev_dp,
        model_id="V12_6_DUALPATH_ORTHO_SYMP",
    )
    print(
        f"[CRYPTO-ARENA][MARS] {'V12_6_DUALPATH_ORTHO_SYMP':<32} | val_IC={best_dp_ic:+.5f} "
        f"raw_ev_IC={ev_dp_ic:+.5f} wall={time.monotonic() - t_dp0:.1f}s",
        flush=True,
    )
    logs.append(
        {
            "model_id": "V12_6_DUALPATH_ORTHO_SYMP",
            "val_ic": round(best_dp_ic, 5),
            "raw_ev_ic": round(ev_dp_ic, 5),
        }
    )
    del net_dp, opt_dp
    gc.collect()

    # V12 Pareto Apex (CausalMarketAwareFactorCascade + DecomposedFactorAlphaHead)
    torch.manual_seed(42)
    net_v12 = MarsTitanV12ParetoApexNet(
        d_in=d_in, d_macro=d_macro, d_model=256, d_ff=768, n_layers=4
    ).to(device=dev, dtype=torch.float32)
    opt_v12 = FactoredCautiousAdamWFP32(net_v12.parameters(), lr=3e-4, weight_decay=5e-4)
    logs.append(
        _train_mars_crypto_model(
            tag="V12_PARETO_APEX",
            model=net_v12,
            opt=opt_v12,
            mcjepa_epochs=0,
            max_epochs=10,
            splits=splits,
            out_npz=npz_dir / "MARS_TITAN__V12_PARETO_APEX.npz",
            device=dev,
        )
    )
    del net_v12, opt_v12
    gc.collect()

    # --- 2. Train ALL 12 External SOTA Rivals on the 100% IDENTICAL Crypto 24/7 Splits ---
    tr_tab = _flatten_split_for_tabular(splits["train"])
    va_tab = _flatten_split_for_tabular(splits["val"])
    ca_tab = _flatten_split_for_tabular(splits["cal"])
    ev_tab = _flatten_split_for_tabular(splits["eval"])

    def _pack_tab(tab: dict[str, np.ndarray], pred: np.ndarray) -> dict[str, np.ndarray]:
        sig = np.maximum(tab["vol"], 0.01)
        q = pred[:, None] + sig[:, None] * _Z_Q9[None, :]
        return {
            "pred": pred.astype(np.float32),
            "y": tab["y"],
            "q": q.astype(np.float32),
            "vol": tab["vol"],
            "adv": tab["adv"],
            "exp": tab["exp"],
            "aid": tab["aid"],
            "day": tab["day"],
            "bounds": tab["bounds"],
        }

    for r_name, mdl in (
        ("Zero", ZeroBaseline()),
        ("Ridge", RidgeCrossSectionBaseline()),
        ("Boosting", BoostingCrossSectionBaseline(seed=42)),
    ):
        t0 = time.monotonic()
        if r_name == "Zero":
            mdl.fit()
        else:
            mdl.fit(
                tr_tab["x"],
                tr_tab["y"],
                [(int(a), int(b)) for a, b in tr_tab["bounds"]],
                va_tab["x"],
                va_tab["y"],
                [(int(a), int(b)) for a, b in va_tab["bounds"]],
            )
        p_cal = mdl.predict(ca_tab["x"])
        p_ev = mdl.predict(ev_tab["x"])
        _save_crypto_npz(
            npz_dir / f"RIVAL__{r_name}.npz",
            cal_arr=_pack_tab(ca_tab, p_cal),
            ev_arr=_pack_tab(ev_tab, p_ev),
            model_id=r_name,
        )
        ev_ic = float(
            np.mean([_rank_ic_np(p_ev[lo:hi], ev_tab["y"][lo:hi]) for lo, hi in ev_tab["bounds"]])
        )
        print(
            f"[CRYPTO-ARENA][RIVAL] {r_name:<31} | raw_ev_IC={ev_ic:+.5f} "
            f"wall={time.monotonic() - t0:.1f}s",
            flush=True,
        )
        logs.append({"model_id": r_name, "raw_ev_ic": round(ev_ic, 5)})

    py_rivals = (
        "DLinear",
        "LSTM",
        "GRU",
        "CompactTransformer",
        "MASTER_CrossStock",
        "iTransformer",
        "PatchTST",
        "TimeMixer",
        "MambaStock",
    )
    tcfg = BaselineTrainConfig(epochs=8, lr=8e-4, weight_decay=1e-3, seed=42)
    for r_name in py_rivals:
        t0 = time.monotonic()
        res = train_pytorch_baseline_on_splits(
            r_name,
            splits,
            device=dev,
            d_model=128,
            max_seq_len=8,
            train_cfg=tcfg,
            lr_grid=(5e-4, 1e-3),
        )
        _save_crypto_npz(
            npz_dir / f"RIVAL__{r_name}.npz",
            cal_arr=res["cal_arr"],
            ev_arr=res["ev_arr"],
            model_id=r_name,
        )
        ev_ic = float(
            np.mean(
                [
                    _rank_ic_np(res["ev_arr"]["pred"][lo:hi], res["ev_arr"]["y"][lo:hi])
                    for lo, hi in res["ev_arr"]["bounds"]
                ]
            )
        )
        print(
            f"[CRYPTO-ARENA][RIVAL] {r_name:<31} | val_IC={res['val_rank_ic']:+.5f} "
            f"raw_ev_IC={ev_ic:+.5f} wall={time.monotonic() - t0:.1f}s",
            flush=True,
        )
        logs.append({"model_id": r_name, "raw_ev_ic": round(ev_ic, 5)})
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    out_gz = out_dir / "crypto_24x7_sota_arena_summary_fp32.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "data_summary": splits["summary"],
                "runs": logs,
            },
            fh,
            indent=2,
            sort_keys=True,
        )
    print(f"[CRYPTO-ARENA][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

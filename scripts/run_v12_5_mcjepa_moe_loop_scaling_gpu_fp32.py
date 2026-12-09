#!/usr/bin/env python3
"""MARS-TITAN V12.5 GPU Scaling Ladder & MC-JEPA Pre-Training Proof (Strict IEEE FP32).

Trains on NVIDIA DGX GB10 (`sm_121`, `allow_tf32=False`, `autocast=False`, `< 2024` seal):
1. Causal `MC-JEPA + FactorGCL` pre-training proof (`mcjepa=3` vs `mcjepa=0` control) on
   100% ALL sessions of `CN v10_continuo_1926` (`4,730` sessions) and `US v10_modern_2000`
   (`1,607` sessions x `4,213` stocks).
2. Monotonic Sparse MoE + Recursive Loops + CompleteP scaling ladder (`24M` -> `130M` -> `1.05B`
   total Sparse MoE+Loops trained with `FactoredCautiousAdamWFP32` + `MC-JEPA` + `FinanceFAMO`).
3. Fair Re-Audit of `MARS_TITAN_GRAND_V12_5_ENSEMBLE` (combining ALL 5 families + `3MEM` +
   `OMNI` + `500M`/`1B` + `V12_PARETO` + `V12.5_MOE_LOOP_MCJEPA`) head-to-head against ALL 12
   external SOTA rivals under the IDENTICAL `cal`-only Mehler-bounded V12.5 Conformal Aligner!
"""

from __future__ import annotations

import argparse
import dataclasses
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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_dgx_10h_full_dataset_large_models_fp32 import (  # noqa: E402
    _audit_full_metrics,
    _load_full_unreduced_splits,
    _run_aligned_posttraining_from_parent_npz,
    _sha256_file,
    _snapshot_gpu_vram,
)
from run_dgx_500m_1b_all_sessions_fp32 import _extract_session_x  # noqa: E402
from run_v12_pareto_arena_and_gpu_train_fp32 import (  # noqa: E402
    _extract_macro,
    _run_fair_sota_arena,
)

from mars_titan.models.baselines.master_cross_stock_sota import (  # noqa: E402
    QUANTILE_LEVELS_9,
    _rank_ic_np,
)
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (  # noqa: E402
    AdaptiveConvergenceConfig,
    AdaptiveLearningConvergenceController,
    HiddenRankFloorRegularizer,
    _cross_sectional_rank_ic_tensor,
    compute_val_composite_score,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    FinanceFAMO,
    MoELoadBiasAccumulator,
    StrictFP32MultiTaskLosses,
    assert_npz_strictly_pre_2024,
    assert_splits_strictly_pre_2024,
    build_v14_swa_tracker,
    clip_grad_norm_decoupled,
    compute_eval_icir_and_crps,
    deployed_cross_sectional_alpha,
    deployed_point_prediction,
    extract_pre2024_session_day,
    extract_realized_vol_tensor,
    load_state_dict_inplace_cpu,
    rescale_partial_batch_grads,
    split_pre_calibration_param_group,
    swa_state_dict_cpu,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (  # noqa: E402
    CompletePScalingLawConfig,
    FactoredCautiousAdamWFP32,
    MarsTitanScalableMoELoopNet,
    MCJEPAPretrainerV12,
    build_7b_moe_loop_blueprint,
    compute_completep_param_groups,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)

_V12_H2D_KEYS: tuple[str, ...] = (
    "prices",
    "fundamentals",
    "macro",
    "news",
    "charts",
    "physics_v4",
    "modality_mask",
    "target_returns",
    "horizon_mask",
    "target_valid_mask",
)


def _v12_cpu_y_ok(
    sess: dict[str, Any],
    *,
    max_abs_y: float | None = None,
) -> tuple[torch.Tensor | None, int]:
    """Compute target validity mask on CPU (0 GPU syncs) before staging H2D."""
    tr = sess.get("target_returns")
    if not isinstance(tr, torch.Tensor) or tr.ndim < 2 or tr.is_cuda:
        return None, -1
    y1 = tr[:, 0]
    y_ok = torch.isfinite(y1)
    if max_abs_y is not None:
        y_ok = y_ok & (y1.abs() <= float(max_abs_y))
    hm = sess.get("horizon_mask")
    if isinstance(hm, torch.Tensor) and int(hm.shape[0]) == int(y1.shape[0]) and not hm.is_cuda:
        y_ok = y_ok & (hm[:, 0] > 0.5)
    tv_m = sess.get("target_valid_mask")
    if (
        isinstance(tv_m, torch.Tensor)
        and int(tv_m.numel()) == int(y1.shape[0])
        and not tv_m.is_cuda
    ):
        y_ok = y_ok & tv_m.to(dtype=torch.bool).reshape(-1)
    return y_ok, int(y_ok.sum().item())


def _count_valid_train_sessions(
    sessions: Any,
    *,
    min_valid: int = 16,
    max_abs_y: float | None = None,
) -> list[bool]:
    """Compute per-session validity flags matching `_iter_v12_sessions_h2d` (fast on stores)."""
    n_sess = len(sessions)
    if n_sess == 0:
        return []
    parts = getattr(sessions, "_parts", None)
    if parts is not None:
        flags: list[bool] = []
        for store, ix in parts:
            sess_tbl = getattr(store, "_sessions", None)
            chunk_fn = getattr(store, "_chunk", None)
            if sess_tbl is None or not callable(chunk_fn):
                flags = []
                break
            for raw_i in ix.tolist():
                srow = sess_tbl[int(raw_i)]
                cid, lo, hi = int(srow[0]), int(srow[1]), int(srow[2])
                if (hi - lo) < min_valid:
                    flags.append(False)
                    continue
                arrays = chunk_fn(cid)["arrays"]
                tr_a = arrays.get("target_returns")
                if tr_a is None or tr_a.ndim < 2:
                    flags.append(True)
                    continue
                y1_np = np.asarray(tr_a[lo:hi, 0], dtype=np.float32)
                ok = np.isfinite(y1_np)
                if max_abs_y is not None:
                    ok &= np.abs(y1_np) <= float(max_abs_y)
                hm_a = arrays.get("horizon_mask")
                if hm_a is not None and hm_a.ndim >= 2:
                    ok &= np.asarray(hm_a[lo:hi, 0]) > 0.5
                tv_a = arrays.get("target_valid_mask")
                if tv_a is not None:
                    ok &= np.asarray(tv_a[lo:hi], dtype=bool).reshape(-1)
                flags.append(int(ok.sum()) >= min_valid)
        if len(flags) == n_sess:
            return flags

    flags = []
    for sess in sessions:
        _, n_ok = _v12_cpu_y_ok(sess, max_abs_y=max_abs_y)
        flags.append(n_ok < 0 or n_ok >= min_valid)
    return flags


def _v12_cpu_inv_count(sess: dict[str, Any]) -> int:
    """Decision-time investable count on CPU (`is_investable_liq`, zero label lookahead)."""
    inv_s = sess.get("is_investable_liq")
    if isinstance(inv_s, torch.Tensor):
        return int(inv_s.detach().bool().sum().item())
    tr = sess.get("target_returns")
    if isinstance(tr, torch.Tensor) and tr.ndim >= 1:
        return int(tr.shape[0])
    return -1


def _count_investable_train_sessions(
    sessions: Any,
    *,
    min_investable: int = 16,
) -> list[bool]:
    """Return per-session decision-time investable flags (ZERO future-label lookahead!)."""
    n_sess = len(sessions)
    if n_sess == 0:
        return []
    parts = getattr(sessions, "_parts", None)
    if parts is not None:
        flags: list[bool] = []
        for store, ix in parts:
            sess_tbl = getattr(store, "_sessions", None)
            chunk_fn = getattr(store, "_chunk", None)
            if sess_tbl is None or not callable(chunk_fn):
                flags = []
                break
            for raw_i in ix.tolist():
                srow = sess_tbl[int(raw_i)]
                cid, lo, hi = int(srow[0]), int(srow[1]), int(srow[2])
                if (hi - lo) < min_investable:
                    flags.append(False)
                    continue
                arrays = chunk_fn(cid)["arrays"]
                inv_a = arrays.get("is_investable_liq")
                if inv_a is None:
                    flags.append(True)
                    continue
                n_inv = int(np.asarray(inv_a[lo:hi], dtype=bool).reshape(-1).sum())
                flags.append(n_inv >= min_investable)
        if len(flags) == n_sess:
            return flags

    flags = []
    for sess in sessions:
        n_inv = _v12_cpu_inv_count(sess)
        flags.append(n_inv < 0 or n_inv >= min_investable)
    return flags


def _iter_v12_sessions_h2d(
    sessions: Any,
    device: torch.device,
    *,
    keys: tuple[str, ...] = _V12_H2D_KEYS,
    min_valid: int = 0,
    min_investable: int = 0,
    max_abs_y: float | None = None,
    enrich_cpu_fn: Any = None,
) -> Any:
    """Lazy O(2-session) double-buffered pinned H2D streamer for V12 loops (never materializes)."""
    if device.type != "cuda":
        src_it = iter(sessions)
        try:
            for sess in src_it:
                if min_investable > 0:
                    n_inv = _v12_cpu_inv_count(sess)
                    if n_inv >= 0 and n_inv < min_investable:
                        continue
                out = sess
                if min_valid > 0:
                    y_ok_c, n_ok = _v12_cpu_y_ok(sess, max_abs_y=max_abs_y)
                    if n_ok >= 0 and n_ok < min_valid:
                        continue
                    if y_ok_c is not None:
                        out = dict(sess)
                        out["_precomputed_y_ok"] = y_ok_c
                if enrich_cpu_fn is not None:
                    out = enrich_cpu_fn(out)
                yield out
        finally:
            close_fn = getattr(src_it, "close", None)
            if callable(close_fn):
                close_fn()
        return

    def _filtered_iter() -> Any:
        src_it = iter(sessions)
        try:
            for sess in src_it:
                if min_investable > 0:
                    n_inv = _v12_cpu_inv_count(sess)
                    if n_inv >= 0 and n_inv < min_investable:
                        continue
                out = sess
                if min_valid > 0:
                    y_ok_c, n_ok = _v12_cpu_y_ok(sess, max_abs_y=max_abs_y)
                    if n_ok >= 0 and n_ok < min_valid:
                        continue
                    if y_ok_c is not None:
                        out = dict(sess)
                        out["_precomputed_y_ok"] = y_ok_c
                if enrich_cpu_fn is not None:
                    out = enrich_cpu_fn(out)
                yield out
        finally:
            close_fn = getattr(src_it, "close", None)
            if callable(close_fn):
                close_fn()

    it = _filtered_iter()
    try:
        first = next(it)
    except StopIteration:
        it.close()
        return
    except BaseException:
        it.close()
        raise

    stream = torch.cuda.Stream(device=device)
    staging_slabs: list[dict[tuple[str, torch.dtype], torch.Tensor]] = [{}, {}]
    slot_events = [torch.cuda.Event(), torch.cuda.Event()]
    slot_in_flight = [False, False]
    use_keys = (*keys, "_precomputed_y_ok")

    def _stage(batch: dict[str, Any], slot: int) -> dict[str, Any]:
        if slot_in_flight[slot]:
            slot_events[slot].synchronize()
            slot_in_flight[slot] = False
        out_gpu: dict[str, Any] = {}
        slabs = staging_slabs[slot]
        for k in use_keys:
            v = batch.get(k)
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                if not v.is_cuda:
                    need = int(v.numel())
                    skey = (k, v.dtype)
                    slab = slabs.get(skey)
                    if slab is None or int(slab.numel()) < need:
                        cap = max(need, int(need * 1.25) + 1, 1)
                        slab = torch.empty((cap,), dtype=v.dtype, pin_memory=True)
                        slabs[skey] = slab
                    view = slab[:need].view(v.shape)
                    view.copy_(v, non_blocking=False)
                    out_gpu[k] = view.to(device, non_blocking=True)
                else:
                    out_gpu[k] = v.to(device, non_blocking=True)
            else:
                out_gpu[k] = v
        slot_events[slot].record(stream)
        slot_in_flight[slot] = True
        return out_gpu

    try:
        with torch.cuda.stream(stream):
            nxt = _stage(first, 0)
        idx = 0
        while True:
            cur_stream = torch.cuda.current_stream(device)
            cur_stream.wait_stream(stream)
            cur = nxt
            for v in cur.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur_stream)
            try:
                following = next(it)
            except StopIteration:
                yield cur
                return
            idx += 1
            with torch.cuda.stream(stream):
                nxt = _stage(following, idx & 1)
            yield cur
    finally:
        # Drain in-flight async H2D DMA on early break / JobPaused / exception before
        # pinned `staging_slabs` are garbage-collected AND close upstream prefetch iterator!
        try:
            for s in (0, 1):
                if slot_in_flight[s]:
                    slot_events[s].synchronize()
                    slot_in_flight[s] = False
            stream.synchronize()
        finally:
            it.close()


def _eval_moe_split(
    model: MarsTitanScalableMoELoopNet,
    sessions: list[dict[str, torch.Tensor]],
    *,
    device: torch.device,
    market: str = "US",
    metrics_only: bool = False,
) -> dict[str, Any]:
    model.eval()
    preds_l, alphas_l, ys_l, qs_l, probs_l = [], [], [], [], []
    vols_l, advs_l, exps_l, aids_l, days_l, confs_l = [], [], [], [], [], []
    tvs_l, invs_l, is_crypto_l = [], [], []
    bounds_l: list[tuple[int, int]] = []
    ics: list[float] = []
    offset = 0
    raw_nan_count = 0
    raw_q_nan_count = 0
    raw_prob_nan_count = 0
    pb_sum = 0.0
    obs_cnt = 0
    crps_bad = False
    n_scored_obs = 0
    n_q = len(QUANTILE_LEVELS_9)
    taus_f64 = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
    default_is_crypto = str(market).upper() == "CRYPTO"
    d2h_buf: torch.Tensor | None = None

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
        for s in sessions:
            x = _extract_session_x(s, device)
            mac = _extract_macro(s, device)
            out = model(x, macro=mac)
            p_raw = deployed_point_prediction(out).detach().float()
            a_raw = deployed_cross_sectional_alpha(out).detach().float()
            q_raw = out["quantiles"].detach().float()
            if q_raw.ndim != 2 or int(q_raw.shape[1]) != n_q:
                raise ValueError(
                    f"Expected quantile head shape [N, {n_q}], got {tuple(q_raw.shape)}"
                )
            if "prob_up" in out:
                pr_raw = out["prob_up"].detach().float()
            else:
                pr_raw = torch.sigmoid(out["dir_logit"].detach().to(dtype=torch.float64)).to(
                    dtype=torch.float32
                )

            # Single coalesced D2H transfer per session (replaces 5 separate host syncs!)
            if metrics_only:
                packed_gpu = torch.cat(
                    (p_raw.unsqueeze(-1), a_raw.unsqueeze(-1), pr_raw.unsqueeze(-1), q_raw), dim=-1
                )
            else:
                c_raw = (1.0 - 0.5 * out["p_noise"]).clamp(0.0, 1.0).detach().float()
                packed_gpu = torch.cat(
                    (
                        p_raw.unsqueeze(-1),
                        a_raw.unsqueeze(-1),
                        pr_raw.unsqueeze(-1),
                        c_raw.unsqueeze(-1),
                        q_raw,
                    ),
                    dim=-1,
                )
            n = int(packed_gpu.shape[0])
            n_cols = int(packed_gpu.shape[1])
            if device.type == "cuda" and n > 0:
                if d2h_buf is None or int(d2h_buf.shape[0]) < n or int(d2h_buf.shape[1]) != n_cols:
                    cap_n = max(n, int(n * 1.25) + 1)
                    d2h_buf = torch.empty((cap_n, n_cols), dtype=torch.float32, pin_memory=True)
                d2h_view = d2h_buf[:n]
                d2h_view.copy_(packed_gpu, non_blocking=False)
                packed_np = d2h_view.numpy()
            else:
                packed_np = packed_gpu.cpu().numpy().astype(np.float32, copy=False)

            # Owning copies (`copy=True`) prevent reusable pinned `d2h_buf` from overwriting
            # retained singleton (`N=1`) slices across subsequent sessions!
            p_np = np.array(packed_np[:, 0], dtype=np.float32, copy=True, order="C")
            a_np = np.array(packed_np[:, 1], dtype=np.float32, copy=True, order="C")
            pr_raw_np = np.array(packed_np[:, 2], dtype=np.float32, copy=True, order="C")
            q_off = 3 if metrics_only else 4
            q_raw_np = np.array(
                packed_np[:, q_off : q_off + n_q], dtype=np.float32, copy=True, order="C"
            )

            p_fin = np.isfinite(p_np) & np.isfinite(a_np)
            raw_nan_count += int((~p_fin).sum())
            q_fin = np.isfinite(q_raw_np).all(axis=-1)
            raw_q_nan_count += int((~q_fin).sum())
            q_np = q_raw_np.copy()
            if np.any(q_fin):
                q_np[q_fin] = np.sort(q_np[q_fin], axis=-1)

            pr_ok = np.isfinite(pr_raw_np) & (pr_raw_np >= 0.0) & (pr_raw_np <= 1.0)
            raw_prob_nan_count += int((~pr_ok).sum())

            y_np = s["target_returns"][:, 0].numpy().astype(np.float32)
            tv_np = np.isfinite(y_np)
            hm_s = s.get("horizon_mask")
            if isinstance(hm_s, torch.Tensor) and hm_s.ndim >= 2 and int(hm_s.shape[0]) == n:
                tv_np &= hm_s[:, 0].detach().cpu().numpy() > 0.5
            tv_s = s.get("target_valid_mask")
            if isinstance(tv_s, torch.Tensor) and int(tv_s.numel()) == n:
                tv_np &= tv_s.detach().cpu().numpy().astype(bool).reshape(-1)
            y_clean = np.where(tv_np, y_np, np.float32(0.0)).astype(np.float32)
            d_i = extract_pre2024_session_day(s, context="v12_5_eval")

            ic_ok = tv_np & p_fin
            if int(ic_ok.sum()) >= 2:
                ics.append(_rank_ic_np(a_np[ic_ok], y_clean[ic_ok]))

            if metrics_only:
                n_scored_obs += int(tv_np.sum())
                if not crps_bad:
                    q64 = np.asarray(q_np, dtype=np.float64)
                    y64 = np.asarray(y_clean, dtype=np.float64)
                    if q64.ndim == 2 and int(q64.shape[-1]) == n_q:
                        scored = tv_np & np.isfinite(y64)
                        q_fin64 = np.isfinite(q64).all(axis=-1)
                        if np.any(scored & ~q_fin64):
                            crps_bad = True
                        else:
                            n_fin = int(scored.sum())
                            if n_fin > 0:
                                diff = y64[scored][:, None] - q64[scored]
                                pb = np.maximum(
                                    taus_f64[None, :] * diff, (taus_f64[None, :] - 1.0) * diff
                                )
                                pb_sum += float(np.sum(np.mean(pb, axis=-1)))
                                obs_cnt += n_fin
                continue

            pr_np = np.where(
                pr_ok, np.clip(pr_raw_np, np.float32(1e-7), np.float32(1.0 - 1e-7)), pr_raw_np
            ).astype(np.float32)
            c_np = np.array(packed_np[:, 3], dtype=np.float32, copy=True, order="C")
            inv_s = s.get("is_investable_liq")
            inv_np = (
                inv_s.detach().cpu().numpy().astype(bool).reshape(-1)
                if isinstance(inv_s, torch.Tensor) and int(inv_s.numel()) == n
                else np.ones(n, dtype=bool)
            )
            inv_np = inv_np & p_fin
            ic_s = s.get("is_crypto")
            ic_np = (
                ic_s.detach().cpu().numpy().astype(bool).reshape(-1)
                if isinstance(ic_s, torch.Tensor) and int(ic_s.numel()) == n
                else (
                    np.asarray(ic_s, dtype=bool).reshape(-1)
                    if ic_s is not None and int(np.asarray(ic_s).size) == n
                    else np.full(n, default_is_crypto, dtype=bool)
                )
            )
            preds_l.append(p_np)
            alphas_l.append(a_np)
            ys_l.append(y_clean)
            tvs_l.append(tv_np)
            invs_l.append(inv_np)
            is_crypto_l.append(ic_np)
            qs_l.append(q_np)
            probs_l.append(pr_np)
            vols_l.append(s["realized_vol"].numpy().astype(np.float32))
            advs_l.append(s["adv_usd"].numpy().astype(np.float32))
            exps_l.append(s["exposures"].numpy().astype(np.float32))
            aids_l.append(s["asset_ids"].numpy().astype(np.int64))
            days_l.append(np.full(n, d_i, dtype=np.int64))
            confs_l.append(c_np)
            bounds_l.append((offset, offset + n))
            offset += n

    if metrics_only:
        ic_fin = [float(v) for v in ics if np.isfinite(v)]
        ic_m = float(np.mean(ic_fin)) if ic_fin else 0.0
        ic_sd = float(np.std(ic_fin, ddof=1)) if len(ic_fin) >= 2 else 0.0
        icir = float(ic_m / ic_sd) if ic_sd > 1e-12 else 0.0
        crps = (
            float("nan")
            if crps_bad
            else ((2.0 * pb_sum / float(obs_cnt)) if obs_cnt > 0 else float("nan"))
        )
        return {
            "rank_ic": float(np.mean(ics)) if ics else 0.0,
            "icir": float(icir),
            "crps": float(crps),
            "n_scored_obs": n_scored_obs,
            "raw_nan_count": raw_nan_count,
            "raw_q_nan_count": raw_q_nan_count,
            "raw_prob_nan_count": raw_prob_nan_count,
            "arr": None,
        }

    icir, crps = compute_eval_icir_and_crps(ics, ys_l, qs_l, tvs_l)
    n_scored_obs = int(sum(int(tv.sum()) for tv in tvs_l))
    if not preds_l:
        arr_out: dict[str, Any] = {
            "pred": np.zeros(0, dtype=np.float32),
            "alpha_cs": np.zeros(0, dtype=np.float32),
            "y": np.zeros(0, dtype=np.float32),
            "q": np.zeros((0, len(QUANTILE_LEVELS_9)), dtype=np.float32),
            "prob_up": np.zeros(0, dtype=np.float32),
            "vol": np.zeros(0, dtype=np.float32),
            "adv": np.zeros(0, dtype=np.float32),
            "exp": np.zeros((0, 0), dtype=np.float32),
            "aid": np.zeros(0, dtype=np.int64),
            "day": np.zeros(0, dtype=np.int64),
            "bounds": np.zeros((0, 2), dtype=np.int64),
            "conf": np.zeros(0, dtype=np.float32),
            "target_valid": np.zeros(0, dtype=bool),
            "investable": np.zeros(0, dtype=bool),
            "is_crypto": np.zeros(0, dtype=bool),
            "raw_nan_count": raw_nan_count,
            "raw_q_nan_count": raw_q_nan_count,
            "quantile_levels": QUANTILE_LEVELS_9,
        }
    else:
        arr_out = {
            "pred": np.concatenate(preds_l),
            "alpha_cs": np.concatenate(alphas_l),
            "y": np.concatenate(ys_l),
            "q": np.concatenate(qs_l, axis=0),
            "prob_up": np.concatenate(probs_l),
            "vol": np.concatenate(vols_l),
            "adv": np.concatenate(advs_l),
            "exp": np.concatenate(exps_l, axis=0),
            "aid": np.concatenate(aids_l),
            "day": np.concatenate(days_l),
            "bounds": np.asarray(bounds_l, dtype=np.int64),
            "conf": np.concatenate(confs_l),
            "target_valid": np.concatenate(tvs_l),
            "investable": np.concatenate(invs_l),
            "is_crypto": np.concatenate(is_crypto_l),
            "raw_nan_count": raw_nan_count,
            "raw_q_nan_count": raw_q_nan_count,
            "quantile_levels": QUANTILE_LEVELS_9,
        }
    return {
        "rank_ic": float(np.mean(ics)) if ics else 0.0,
        "icir": icir,
        "crps": crps,
        "n_scored_obs": n_scored_obs,
        "raw_nan_count": raw_nan_count,
        "raw_q_nan_count": raw_q_nan_count,
        "raw_prob_nan_count": raw_prob_nan_count,
        "arr": arr_out,
    }


def _train_one_v12_5(
    *,
    tag: str,
    market: str,
    dataset_arm: str,
    cfg: CompletePScalingLawConfig,
    mcjepa_epochs: int,
    min_epochs: int,
    max_epochs: int,
    patience: int,
    pool_sessions: int,
    splits: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    hooks: Any | None = None,
    use_adaptive_wsd: bool = False,
    warmdown_epochs: int = 3,
    overfit_gap_patience: int = 3,
    min_abs_erank: float = 1.005,
    min_erank_ratio: float = 0.0,
    pre_scale_align: bool = False,
    pre_proper_prob_head: bool = False,
    vol_equivariant_tail: bool = False,
    gpu_ema_max_params: int = 250_000_000,
) -> tuple[Path, dict[str, Any]]:
    """Train one V12.5 configuration and write its pre and post-training prediction files.

    seed and hooks are optional and leave the default path unchanged. hooks is the campaign
    object (mars_titan.training.campaign_v13.v12.V12Hooks): it receives the model, every loss
    with its components, each finished epoch (to checkpoint, pause or stop) and restores a
    paused run. With hooks, mcjepa_epochs is a ceiling and the hooks end pre-training.
    """
    import train_and_certify_5families_fp32 as s6

    rid = f"v12_5__{tag}__{market}__{dataset_arm}__jepa{mcjepa_epochs}__s{seed}"
    pre_npz = out_dir / "npz" / market / f"{rid}.npz"
    post_npz = out_dir / "npz" / market / f"{rid}__posttrain_aligned.npz"
    ckpt_p = out_dir / "checkpoints" / f"{rid}.best.pt"
    cfg_p = out_dir / "checkpoints" / f"{rid}.config.json"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)

    # Enforce strict <2024 seal BEFORE any cached-NPZ early return (even when splits is None)!
    if splits is not None:
        assert_splits_strictly_pre_2024(splits)

    # Automatic fail-safe resume: reuse already-completed canonical NPZs from prior run
    if hooks is None and pre_npz.is_file() and post_npz.is_file():
        assert_npz_strictly_pre_2024(pre_npz)
        assert_npz_strictly_pre_2024(post_npz)
        pre_m = _audit_full_metrics(pre_npz, market=market)
        post_m = _audit_full_metrics(post_npz, market=market)
        print(
            f"[V12.5][RESUME-SKIP] {rid} | PRE IC={pre_m['oos_rank_ic']} "
            f"POST IC={post_m['oos_rank_ic']} ECE={post_m['oos_ece']}",
            flush=True,
        )
        return pre_npz, {
            "record_id": rid,
            "tag": tag,
            "market": market,
            "dataset_arm": dataset_arm,
            "mcjepa_epochs": mcjepa_epochs,
            "resumed_from_existing_npz": True,
            "pretrain_metrics": pre_m,
            "posttrain_metrics": post_m,
            "pre_npz_sha256": _sha256_file(pre_npz),
            "post_npz_sha256": _sha256_file(post_npz),
        }

    if splits is None:
        raise ValueError(f"splits is required for {rid} when cached NPZs are absent")

    s0 = splits["train"][0]
    d_in = int(_extract_session_x(s0, torch.device("cpu")).shape[-1])
    mac0 = _extract_macro(s0, torch.device("cpu"))
    d_macro = int(mac0.shape[-1]) if mac0 is not None else 0
    n_rows = getattr(splits["train"], "n_rows", None)  # lazy stores know it without a data pass
    n_obs = (
        int(n_rows())
        if callable(n_rows)
        else sum(int(s["target_returns"].shape[0]) for s in splits["train"])
    )

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tmp_net = MarsTitanScalableMoELoopNet(d_in=d_in, d_macro=d_macro, cfg=cfg, drop_path=0.0)
    _, active_p = tmp_net.count_total_and_active_params()
    reg = cfg.adaptive_regularization(active_params=active_p, n_train_obs=n_obs)
    del tmp_net

    model = MarsTitanScalableMoELoopNet(
        d_in=d_in, d_macro=d_macro, cfg=cfg, drop_path=reg["drop_path"]
    ).to(device=device, dtype=torch.float32)
    if pre_scale_align or pre_proper_prob_head:
        model.head.enable_pre_calibration(
            pre_scale_align=bool(pre_scale_align),
            pre_proper_prob_head=bool(pre_proper_prob_head),
        )
    groups, p_diag = compute_completep_param_groups(model, n_train_obs=n_obs)
    if pre_scale_align or pre_proper_prob_head:
        groups = split_pre_calibration_param_group(model, groups, cal_lr=5e-3)
    if hooks is not None:
        hooks.on_model(model, rid=rid, diag=p_diag)

    total_params_exact = sum(p.numel() for p in model.parameters())
    swa_mode_planned = (
        (
            "causal_weight_ema"
            if total_params_exact <= int(gpu_ema_max_params)
            else "cpu_epoch_boundary_swa"
        )
        if use_adaptive_wsd
        else "disabled"
    )
    v14_flags: dict[str, Any] = {
        "use_adaptive_wsd": bool(use_adaptive_wsd),
        "warmdown_epochs": int(warmdown_epochs),
        "overfit_gap_patience": int(overfit_gap_patience),
        "min_abs_erank": float(min_abs_erank),
        "min_erank_ratio": float(min_erank_ratio),
        "warmup_epoch_frac": 0.25 if use_adaptive_wsd else 0.0,
        "vol_equivariant_tail": bool(vol_equivariant_tail),
        "pre_scale_align": bool(pre_scale_align),
        "pre_proper_prob_head": bool(pre_proper_prob_head),
        "swa_mode": swa_mode_planned,
    }

    cfg_dict = dataclasses.asdict(cfg)
    cfg_payload = {
        "trainer": "v12_5",
        "record_id": rid,
        "tag": tag,
        "market": market,
        "dataset_arm": dataset_arm,
        "seed": int(seed),
        "d_in": int(d_in),
        "d_macro": int(d_macro),
        "mcjepa_epochs": int(mcjepa_epochs),
        "min_epochs": int(min_epochs),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "pool_sessions": int(pool_sessions),
        "drop_path": float(reg["drop_path"]),
        "model_config": cfg_dict,
        "adaptive_regularization": {k: float(v) for k, v in reg.items()},
        "precision": "fp32_strict",
        **v14_flags,
    }
    cfg_text = json.dumps(cfg_payload, indent=2, sort_keys=True) + "\n"
    cfg_tmp = cfg_p.with_name(cfg_p.name + ".tmp")
    cfg_tmp.write_text(cfg_text, encoding="utf-8")
    os.replace(cfg_tmp, cfg_p)
    if hooks is not None and getattr(hooks, "ckpt_dir", None) is not None:
        hook_cfg = Path(hooks.ckpt_dir) / "config.json"
        hook_cfg.parent.mkdir(parents=True, exist_ok=True)
        hook_tmp = hook_cfg.with_name(hook_cfg.name + ".tmp")
        hook_tmp.write_text(cfg_text, encoding="utf-8")
        os.replace(hook_tmp, hook_cfg)

    print(
        f"[V12.5][START] {rid} | total={p_diag['total_params_m']}M "
        f"active={p_diag['active_params_m']}M eff_depth={int(p_diag['effective_depth'])} "
        f"wd={p_diag['weight_decay']} dp={p_diag['drop_path']} jepa_ep={mcjepa_epochs} "
        f"wsd={use_adaptive_wsd} swa={swa_mode_planned}",
        flush=True,
    )
    t0 = time.monotonic()

    # Stage A: Zero-label, zero-test-leakage MC-JEPA + FactorGCL Self-Supervised Pre-Training!
    jepa_losses_log: list[float] = []
    if mcjepa_epochs > 0 and not (hooks is not None and hooks.skip_pretrain(model)):
        pretrainer = MCJEPAPretrainerV12(model, k_factors=12, mask_ratio=0.25).to(device)
        pre_opt = FactoredCautiousAdamWFP32(
            [p for p in pretrainer.parameters() if p.requires_grad],
            lr=min(p_diag["lr_hidden"] * 1.5, 4e-4),
            weight_decay=p_diag["weight_decay"],
        )
        # Purge last 5 sessions of train from InfoNCE boundary for strict embargo hygiene
        jepa_sess = splits["train"][:-5] if len(splits["train"]) > 20 else splits["train"]
        jepa_keys = (
            "prices",
            "fundamentals",
            "macro",
            "news",
            "charts",
            "physics_v4",
            "modality_mask",
        )
        jepa_moe_acc = MoELoadBiasAccumulator(model)
        try:
            for jep in range(1, mcjepa_epochs + 1):
                pretrainer.train()
                ep_t0 = time.monotonic()
                pre_opt.zero_grad(set_to_none=True)
                jepa_moe_acc.reset()
                acc_l_t = torch.zeros((), device=device, dtype=torch.float32)
                n_ok_t = torch.zeros((), device=device, dtype=torch.float32)
                win_j_loss_ok = torch.ones((), device=device, dtype=torch.bool)
                pooled_n = 0
                for sess in _iter_v12_sessions_h2d(jepa_sess, device, keys=jepa_keys):
                    x = _extract_session_x(sess, device)
                    mac = _extract_macro(sess, device)
                    with (
                        torch.amp.autocast(device_type=device.type, enabled=False),
                        jepa_moe_acc.capture_forward(),
                    ):
                        p_out = pretrainer.forward_pretrain_step(x, macro=mac)
                    loss_j = p_out["total_loss"]
                    if hooks is not None:
                        hooks.on_loss("pretrain", loss_j, p_out)
                    (loss_j / float(pool_sessions)).backward()
                    l_det = loss_j.detach().float()
                    l_ok = torch.isfinite(l_det).all()
                    if isinstance(p_out.get("mc_jepa_loss"), torch.Tensor):
                        l_ok = l_ok & torch.isfinite(p_out["mc_jepa_loss"].detach().float()).all()
                    win_j_loss_ok = win_j_loss_ok & l_ok
                    acc_l_t = acc_l_t + torch.where(l_ok, l_det, 0.0)
                    n_ok_t = n_ok_t + l_ok.to(dtype=torch.float32)
                    pooled_n += 1
                    if pooled_n >= pool_sessions:
                        j_gn = torch.nn.utils.clip_grad_norm_(
                            pretrainer.parameters(), 1.0, error_if_nonfinite=False
                        )
                        j_gn_ok = (
                            torch.isfinite(j_gn.detach()).all()
                            if isinstance(j_gn, torch.Tensor)
                            else torch.full(
                                (), math.isfinite(float(j_gn)), device=device, dtype=torch.bool
                            )
                        )
                        j_ok = bool((win_j_loss_ok & j_gn_ok).item())
                        if j_ok:
                            pre_opt.step()
                            pre_opt.zero_grad(set_to_none=True)
                            jepa_moe_acc.step_and_reset(step_ok=True)
                            pretrainer.update_ema()
                        else:
                            pre_opt.zero_grad(set_to_none=True)
                            jepa_moe_acc.reset()
                        win_j_loss_ok = torch.ones((), device=device, dtype=torch.bool)
                        pooled_n = 0
                if pooled_n > 0:
                    rescale_partial_batch_grads(
                        pretrainer.parameters(),
                        batch_count=pooled_n,
                        pool_sessions=pool_sessions,
                    )
                    j_gn = torch.nn.utils.clip_grad_norm_(
                        pretrainer.parameters(), 1.0, error_if_nonfinite=False
                    )
                    j_gn_ok = (
                        torch.isfinite(j_gn.detach()).all()
                        if isinstance(j_gn, torch.Tensor)
                        else torch.full(
                            (), math.isfinite(float(j_gn)), device=device, dtype=torch.bool
                        )
                    )
                    j_ok = bool((win_j_loss_ok & j_gn_ok).item())
                    if j_ok:
                        pre_opt.step()
                        pre_opt.zero_grad(set_to_none=True)
                        jepa_moe_acc.step_and_reset(step_ok=True)
                        pretrainer.update_ema()
                    else:
                        pre_opt.zero_grad(set_to_none=True)
                        jepa_moe_acc.reset()
                n_ok_v = float(n_ok_t.item())
                mean_jl = float(acc_l_t.item()) / n_ok_v if n_ok_v > 0.0 else float("nan")
                jepa_losses_log.append(round(mean_jl, 5))
                vs = _snapshot_gpu_vram(device)
                print(
                    f"[V12.5][MC-JEPA EP {jep}/{mcjepa_epochs}] {rid} | loss={mean_jl:.4f} "
                    f"wall={time.monotonic() - ep_t0:.1f}s "
                    f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB",
                    flush=True,
                )
                if hooks is not None and hooks.on_pretrain_epoch(jep, mean_jl, pretrainer, model):
                    break
        finally:
            jepa_moe_acc.close()
        del pretrainer, pre_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if hooks is not None:
            hooks.on_pretrain_end(model, jepa_losses_log)

    # Stage B: Multi-Task Strict-FP32 Supervised Fine-Tuning with FinanceFAMO + FactoredCautious
    opt = FactoredCautiousAdamWFP32(groups, lr=cfg.base_lr)
    crit = StrictFP32MultiTaskLosses(vol_equivariant_tail=bool(vol_equivariant_tail)).to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)

    train_s = splits["train"]
    max_abs_y = 5.0 if vol_equivariant_tail else None
    if use_adaptive_wsd:
        valid_flags = _count_valid_train_sessions(train_s, min_valid=16, max_abs_y=max_abs_y)
        n_valid_train = sum(valid_flags)
    else:
        n_valid_train = len(train_s)
    steps_per_epoch = max(1, math.ceil(n_valid_train / max(1, int(pool_sessions))))
    warmup_steps_ep1 = max(1, int(round(0.25 * float(steps_per_epoch))))

    conv_ctrl: AdaptiveLearningConvergenceController | None = None
    weight_ema: Any = None
    swa_mode = "disabled"
    rank_probe: HiddenRankFloorRegularizer | None = None
    until_ep: int | None = None
    if use_adaptive_wsd:
        until_ep = getattr(hooks, "until_epoch", None) if hooks is not None else None
        # Ladder Rung Guard: candidates pausing at rung boundaries stay at constant LR;
        # ONLY the surviving winner (until_epoch is None) enters WSD warmdown!
        eff_min_ep = (
            max(int(min_epochs), int(until_ep) + 1)
            if until_ep is not None
            else max(1, int(min_epochs))
        )
        eff_max_ep = max(1, int(max_epochs))
        conv_ctrl = AdaptiveLearningConvergenceController(
            AdaptiveConvergenceConfig(
                min_epochs=eff_min_ep,
                max_epochs=eff_max_ep,
                patience=max(1, int(patience)),
                warmdown_epochs=max(0, int(warmdown_epochs)),
                overfit_gap_patience=max(1, int(overfit_gap_patience)),
                min_abs_erank=float(min_abs_erank),
                min_erank_ratio=float(min_erank_ratio),
            ),
            optimizer=opt,
        )
        weight_ema, swa_mode = build_v14_swa_tracker(
            model, gpu_ema_max_params=gpu_ema_max_params, decay=0.99
        )
    if use_adaptive_wsd or hooks is not None:
        rank_probe = HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0).to(device)
    is_cpu_swa = swa_mode == "cpu_epoch_boundary_swa"

    best_val_ic = -1e9
    best_val_score = float("-inf")
    best_ep = 0
    has_valid_best_ckpt = False
    best_ckpt_sha256 = ""
    no_imp = 0
    epochs_ran = 0
    start_ep = 1
    stop_reason = "max_epochs"
    opt_steps_done = 0
    wd_step_cur = 0
    actual_steps_per_epoch = steps_per_epoch
    wd_total_steps = max(1, max(1, int(warmdown_epochs)) * actual_steps_per_epoch)
    if hooks is not None:
        resumed = hooks.on_train_start(model, opt, famo)
        if resumed:
            start_ep = int(resumed["next_epoch"])
            best_val_ic = float(resumed["best_val_ic"])
            best_val_score = float(resumed.get("best_val_score", best_val_ic))
            best_ep = int(resumed["best_epoch"])
            no_imp = int(resumed["no_improve"])
            epochs_ran = start_ep - 1
            if conv_ctrl is not None and isinstance(resumed.get("conv_ctrl_state"), dict):
                conv_ctrl.load_state_dict(resumed["conv_ctrl_state"], optimizer=opt)
                if until_ep is not None:
                    conv_ctrl.enforce_rung_min_epochs(int(until_ep), optimizer=opt)
                if not conv_ctrl.in_warmdown and (
                    getattr(conv_ctrl, "_stale_warmdown_cleared", False)
                    or conv_ctrl.epochs_run < conv_ctrl.effective_min_epochs
                ):
                    conv_ctrl.restore_base_optimizer_hyperparams(opt)
                if conv_ctrl.should_stop:
                    start_ep = max_epochs + 1
                    stop_reason = str(conv_ctrl.stop_reason or "converged_after_wsd_warmdown")
            w_st = resumed.get("weight_ema_state")
            if weight_ema is not None and isinstance(w_st, dict):
                w_kind = w_st.get("kind")
                if w_kind is None or str(w_kind) == swa_mode:
                    if not (
                        swa_mode == "cpu_epoch_boundary_swa"
                        and int(w_st.get("swa_count", 0) or 0) == 0
                        and int(w_st.get("num_updates", 0) or 0) > 0
                    ):
                        weight_ema.load_state_dict(w_st)
            saved_sha = ""
            if isinstance(resumed.get("extra_state"), dict):
                ex = resumed["extra_state"]
                opt_steps_done = int(ex.get("opt_steps_done", 0))
                wd_step_cur = int(ex.get("wd_step_cur", 0))
                actual_steps_per_epoch = max(
                    1, int(ex.get("actual_steps_per_epoch", actual_steps_per_epoch))
                )
                wd_total_steps = max(1, int(ex.get("wd_total_steps", wd_total_steps)))
                saved_sha = str(ex.get("best_ckpt_sha256", "") or "")
            best_ckpt_sha256 = saved_sha
            has_valid_best_ckpt = bool(
                best_ep > 0
                and ckpt_p.is_file()
                and ((not saved_sha) or _sha256_file(ckpt_p) == saved_sha)
            )

    v125_keys = (*_V12_H2D_KEYS, "realized_vol") if vol_equivariant_tail else _V12_H2D_KEYS
    moe_acc: MoELoadBiasAccumulator | None = MoELoadBiasAccumulator(model)

    try:
        for ep in range(start_ep, max_epochs + 1):
            model.train()
            ep_t0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            if moe_acc is not None:
                moe_acc.reset()
            buf_tl: list[torch.Tensor] = []
            ep_started_in_warmdown = bool(conv_ctrl is not None and conv_ctrl.in_warmdown)
            if conv_ctrl is not None and ep >= 2 and not conv_ctrl.in_warmdown:
                conv_ctrl.restore_base_optimizer_hyperparams(opt)

            step_in_ep = 0
            ep_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_loss_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_ic_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_ic_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_er_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_er_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_gn_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_gn_cnt = torch.zeros((), device=device, dtype=torch.float32)

            for sess in _iter_v12_sessions_h2d(
                train_s, device, keys=v125_keys, min_valid=16, max_abs_y=max_abs_y
            ):
                x = _extract_session_x(sess, device)
                mac = _extract_macro(sess, device)
                y1 = sess["target_returns"][:, 0].to(
                    device=device, dtype=torch.float32, non_blocking=True
                )
                y_ok = sess.get("_precomputed_y_ok")
                if not isinstance(y_ok, torch.Tensor):
                    hm = sess.get("horizon_mask")
                    y_ok = torch.isfinite(y1)
                    if max_abs_y is not None:
                        y_ok = y_ok & (y1.abs() <= max_abs_y)
                    if isinstance(hm, torch.Tensor) and int(hm.shape[0]) == int(y1.shape[0]):
                        y_ok = y_ok & (hm[:, 0].to(device=device, non_blocking=True) > 0.5)
                    tv_m = sess.get("target_valid_mask")
                    if isinstance(tv_m, torch.Tensor) and int(tv_m.numel()) == int(y1.shape[0]):
                        y_ok = y_ok & tv_m.to(
                            device=device, dtype=torch.bool, non_blocking=True
                        ).reshape(-1)
                    if int(y_ok.sum()) < 16:
                        continue
                y1_tr = (
                    torch.where(y_ok, y1, 0.0)
                    if vol_equivariant_tail
                    else torch.where(y_ok, y1.clamp(-0.50, 0.50), 0.0)
                )
                sv = (
                    extract_realized_vol_tensor(sess, device, expected_len=int(y1.shape[0]))
                    if vol_equivariant_tail
                    else None
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    if moe_acc is not None:
                        with moe_acc.capture_forward():
                            out = model(x, macro=mac)
                    else:
                        out = model(x, macro=mac)
                tl = crit(out, y1_tr, mask=y_ok, sigma_vol=sv)
                loss = famo.combine_losses(tl) + 0.005 * out["gib_loss"]
                loss_comps: dict[str, Any] = {"task_losses": tl, "gib_loss": out["gib_loss"]}
                if pre_scale_align or pre_proper_prob_head:
                    pcal = crit.pre_calibration_losses(out, y1_tr, mask=y_ok, sigma_vol=sv)
                    loss = loss + pcal["total"]
                    if pre_scale_align:
                        loss_comps["scale_align"] = pcal["scale_loss"]
                    if pre_proper_prob_head:
                        loss_comps["proper_prob"] = pcal["prob_loss"]
                if hooks is not None:
                    hooks.on_loss("train", loss, loss_comps)
                with torch.no_grad():
                    ld = loss.detach().float()
                    l_ok = (
                        torch.isfinite(ld).all()
                        & torch.isfinite(tl.detach()).all()
                        & torch.isfinite(out["gib_loss"].detach()).all()
                    )
                    if not buf_tl:
                        win_loss_ok = l_ok
                        win_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
                        win_loss_cnt = torch.zeros((), device=device, dtype=torch.float32)
                        win_ic_sum = torch.zeros((), device=device, dtype=torch.float32)
                        win_ic_cnt = torch.zeros((), device=device, dtype=torch.float32)
                        win_er_sum = torch.zeros((), device=device, dtype=torch.float32)
                        win_er_cnt = torch.zeros((), device=device, dtype=torch.float32)
                    else:
                        win_loss_ok = win_loss_ok & l_ok
                if use_adaptive_wsd or hooks is not None:
                    with torch.no_grad():
                        win_loss_sum = win_loss_sum + torch.where(l_ok, ld, 0.0)
                        win_loss_cnt = win_loss_cnt + l_ok.to(dtype=torch.float32)
                        p_det = deployed_cross_sectional_alpha(out).detach().float()
                        ic_v, act_v = _cross_sectional_rank_ic_tensor(
                            p_det.unsqueeze(0),
                            y1_tr.detach().float().unsqueeze(0),
                            valid_mask=y_ok.unsqueeze(0),
                        )
                        act_f = act_v.to(dtype=torch.float32).sum()
                        win_ic_sum = win_ic_sum + (ic_v * act_v.to(dtype=torch.float32)).sum()
                        win_ic_cnt = win_ic_cnt + act_f
                        lat_h = out.get("latent_h")
                        if (
                            rank_probe is not None
                            and isinstance(lat_h, torch.Tensor)
                            and lat_h.ndim >= 2
                            and int(lat_h.shape[0]) >= 4
                        ):
                            rp_out = rank_probe(lat_h.detach(), valid_mask=y_ok, rank_only=True)
                            er_v = rp_out["participation_rank"]
                            er_ok = (
                                torch.isfinite(er_v)
                                & (er_v >= 0.0)
                                & (rp_out["active_rows"] >= 4.0)
                            )
                            win_er_sum = win_er_sum + torch.where(er_ok, er_v, 0.0)
                            win_er_cnt = win_er_cnt + er_ok.to(dtype=torch.float32)
                (loss / float(pool_sessions)).backward()
                buf_tl.append(tl.detach())
                if len(buf_tl) >= pool_sessions:
                    g_norm = (
                        clip_grad_norm_decoupled(model, 1.0)
                        if (use_adaptive_wsd or pre_scale_align or pre_proper_prob_head)
                        else torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 1.0, error_if_nonfinite=False
                        )
                    )
                    g_ok_t = (
                        torch.isfinite(g_norm.detach()).all()
                        if isinstance(g_norm, torch.Tensor)
                        else torch.full(
                            (), math.isfinite(float(g_norm)), device=device, dtype=torch.bool
                        )
                    )
                    step_ok = bool((win_loss_ok & g_ok_t).item())
                    if step_ok:
                        if use_adaptive_wsd or hooks is not None:
                            ep_loss_sum = ep_loss_sum + win_loss_sum
                            ep_loss_cnt = ep_loss_cnt + win_loss_cnt
                            ep_ic_sum = ep_ic_sum + win_ic_sum
                            ep_ic_cnt = ep_ic_cnt + win_ic_cnt
                            ep_er_sum = ep_er_sum + win_er_sum
                            ep_er_cnt = ep_er_cnt + win_er_cnt
                            if isinstance(g_norm, torch.Tensor):
                                gf = g_norm.detach().float()
                                g_ok = torch.isfinite(gf)
                                ep_gn_sum = ep_gn_sum + torch.where(g_ok, gf, 0.0)
                                ep_gn_cnt = ep_gn_cnt + g_ok.to(dtype=torch.float32)
                        if conv_ctrl is not None:
                            if conv_ctrl.in_warmdown:
                                conv_ctrl.step_warmdown_optimizer(
                                    opt,
                                    step_in_warmdown=wd_step_cur,
                                    total_warmdown_steps=wd_total_steps,
                                )
                                wd_step_cur += 1
                            elif ep == 1:
                                conv_ctrl.apply_linear_warmup_to_optimizer(
                                    opt,
                                    step_in_warmup=step_in_ep,
                                    total_warmup_steps=warmup_steps_ep1,
                                )
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        if moe_acc is not None:
                            moe_acc.step_and_reset(step_ok=True)
                        else:
                            model.step_moe_load_biases()
                        if weight_ema is not None and not is_cpu_swa:
                            weight_ema.update(step_idx=opt_steps_done)
                        opt_steps_done += 1
                        step_in_ep += 1
                        mean_tl = torch.stack(buf_tl).mean(dim=0)
                        if bool(torch.isfinite(mean_tl).all()):
                            famo.update_logits(mean_tl)
                    else:
                        opt.zero_grad(set_to_none=True)
                        if moe_acc is not None:
                            moe_acc.reset()
                    buf_tl.clear()
            if buf_tl:
                rescale_partial_batch_grads(
                    model.parameters(),
                    batch_count=len(buf_tl),
                    pool_sessions=pool_sessions,
                )
                g_norm = (
                    clip_grad_norm_decoupled(model, 1.0)
                    if (use_adaptive_wsd or pre_scale_align or pre_proper_prob_head)
                    else torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=False
                    )
                )
                g_ok_t = (
                    torch.isfinite(g_norm.detach()).all()
                    if isinstance(g_norm, torch.Tensor)
                    else torch.full(
                        (), math.isfinite(float(g_norm)), device=device, dtype=torch.bool
                    )
                )
                step_ok = bool((win_loss_ok & g_ok_t).item())
                if step_ok:
                    if use_adaptive_wsd or hooks is not None:
                        ep_loss_sum = ep_loss_sum + win_loss_sum
                        ep_loss_cnt = ep_loss_cnt + win_loss_cnt
                        ep_ic_sum = ep_ic_sum + win_ic_sum
                        ep_ic_cnt = ep_ic_cnt + win_ic_cnt
                        ep_er_sum = ep_er_sum + win_er_sum
                        ep_er_cnt = ep_er_cnt + win_er_cnt
                        if isinstance(g_norm, torch.Tensor):
                            gf = g_norm.detach().float()
                            g_ok = torch.isfinite(gf)
                            ep_gn_sum = ep_gn_sum + torch.where(g_ok, gf, 0.0)
                            ep_gn_cnt = ep_gn_cnt + g_ok.to(dtype=torch.float32)
                    if conv_ctrl is not None:
                        if conv_ctrl.in_warmdown:
                            conv_ctrl.step_warmdown_optimizer(
                                opt,
                                step_in_warmdown=wd_step_cur,
                                total_warmdown_steps=wd_total_steps,
                            )
                            wd_step_cur += 1
                        elif ep == 1:
                            conv_ctrl.apply_linear_warmup_to_optimizer(
                                opt,
                                step_in_warmup=step_in_ep,
                                total_warmup_steps=warmup_steps_ep1,
                            )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if moe_acc is not None:
                        moe_acc.step_and_reset(step_ok=True)
                    else:
                        model.step_moe_load_biases()
                    if weight_ema is not None and not is_cpu_swa:
                        weight_ema.update(step_idx=opt_steps_done)
                    opt_steps_done += 1
                    step_in_ep += 1
                    mean_tl = torch.stack(buf_tl).mean(dim=0)
                    if bool(torch.isfinite(mean_tl).all()):
                        famo.update_logits(mean_tl)
                else:
                    opt.zero_grad(set_to_none=True)
                    if moe_acc is not None:
                        moe_acc.reset()
                buf_tl.clear()

            if step_in_ep > 0:
                actual_steps_per_epoch = int(step_in_ep)
            if is_cpu_swa and ep_started_in_warmdown and step_in_ep > 0 and weight_ema is not None:
                weight_ema.update()

            epochs_ran = ep
            val_r = _eval_moe_split(
                model, splits["val"], device=device, market=market, metrics_only=True
            )
            val_has_nan = (
                int(val_r.get("raw_nan_count", 0)) > 0
                or int(val_r.get("raw_q_nan_count", 0)) > 0
                or int(val_r.get("raw_prob_nan_count", 0)) > 0
            )
            val_crps_raw = float("nan") if val_has_nan else float(val_r.get("crps", float("nan")))
            val_invalid = (
                val_has_nan
                or int(val_r.get("n_scored_obs", 0)) <= 0
                or (not math.isfinite(val_crps_raw))
            )
            val_ic = float("nan") if val_invalid else float(val_r["rank_ic"])
            val_icir = 0.0 if val_invalid else float(val_r.get("icir", 0.0))
            val_crps = val_crps_raw if (not val_invalid) else None
            vs = _snapshot_gpu_vram(device)

            ep_train_loss: float | None = None
            ep_train_ic: float | None = None
            ep_erank: float | None = None
            ep_gnorm: float | None = None
            if conv_ctrl is not None or hooks is not None:
                # Single epoch-end D2H read for live train_rank_ic, train_loss, eRank, grad_norm
                st_vec = (
                    torch.stack(
                        [
                            ep_loss_sum,
                            ep_loss_cnt,
                            ep_ic_sum,
                            ep_ic_cnt,
                            ep_er_sum,
                            ep_er_cnt,
                            ep_gn_sum,
                            ep_gn_cnt,
                        ]
                    )
                    .cpu()
                    .tolist()
                )
                ep_train_loss = st_vec[0] / st_vec[1] if st_vec[1] > 0.0 else None
                ep_train_ic = st_vec[2] / st_vec[3] if st_vec[3] > 0.0 else None
                ep_erank = st_vec[4] / st_vec[5] if st_vec[5] > 0.0 else None
                ep_gnorm = st_vec[6] / st_vec[7] if st_vec[7] > 0.0 else None

            if conv_ctrl is not None:
                ctrl_out = conv_ctrl.step_epoch(
                    val_rank_ic=val_ic,
                    val_icir=val_icir,
                    val_crps=val_crps,
                    train_rank_ic=ep_train_ic,
                    train_loss=ep_train_loss,
                    grad_norm=ep_gnorm,
                    erank=ep_erank,
                    hidden_dim=int(cfg.d_model),
                    val_score_override=float("nan") if val_invalid else None,
                    steps_in_epoch=step_in_ep,
                )
                val_score = float(ctrl_out["val_score"])
                no_imp = int(conv_ctrl.no_improve_epochs)
                if (
                    (not val_invalid)
                    and (step_in_ep > 0)
                    and (ctrl_out["is_best_epoch"] or not has_valid_best_ckpt)
                ):
                    best_val_score = val_score
                    best_val_ic = val_ic
                    best_ep = ep
                    tmp = ckpt_p.with_suffix(".pt.tmp")
                    torch.save(model.state_dict(), tmp)
                    os.replace(tmp, ckpt_p)
                    best_ckpt_sha256 = _sha256_file(ckpt_p)
                    has_valid_best_ckpt = True
                if ctrl_out["warmdown_just_started"]:
                    if weight_ema is not None and not is_cpu_swa:
                        weight_ema.swa_start_step = opt_steps_done
                    wd_total_steps = max(
                        1, max(1, int(warmdown_epochs)) * max(1, actual_steps_per_epoch)
                    )
                    wd_step_cur = 0
                print(
                    f"[V12.5][EP {ep}] {rid} | val_IC={val_ic:.5f} score={val_score:.5f} "
                    f"phase={conv_ctrl.phase} lr_m={conv_ctrl._last_lr_mult:.3f} "
                    f"wall={time.monotonic() - ep_t0:.1f}s "
                    f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB",
                    flush=True,
                )
                converged = bool(ctrl_out["should_stop"])
                pause = hooks is not None and hooks.on_epoch_end(
                    epoch=ep,
                    val_ic=val_ic,
                    best_val_ic=best_val_ic,
                    best_epoch=best_ep,
                    no_improve=no_imp,
                    converged=converged,
                    model=model,
                    optimizer=opt,
                    famo=famo,
                    val_score=val_score,
                    best_val_score=best_val_score,
                    train_loss=ep_train_loss,
                    grad_norm=ep_gnorm,
                    erank=ep_erank,
                    val_crps=val_crps,
                    lr_mult=float(conv_ctrl._last_lr_mult),
                    conv_ctrl_state=conv_ctrl.state_dict(),
                    weight_ema_state=swa_state_dict_cpu(weight_ema),
                    extra_state=dict(
                        opt_steps_done=int(opt_steps_done),
                        wd_step_cur=int(wd_step_cur),
                        wd_total_steps=int(wd_total_steps),
                        actual_steps_per_epoch=int(actual_steps_per_epoch),
                        best_ckpt_sha256=best_ckpt_sha256,
                    ),
                    epoch_extra=dict(
                        val_icir=val_icir,
                        train_rank_ic=ep_train_ic,
                        steps_executed=int(step_in_ep),
                        phase=str(conv_ctrl.phase),
                        in_warmdown=bool(conv_ctrl.in_warmdown),
                        wd_mult=float(conv_ctrl._last_wd_mult),
                        overfit_gap_strikes=int(conv_ctrl.overfit_gap_strikes),
                        erank_collapse_strikes=int(conv_ctrl.erank_collapse_strikes),
                    ),
                )
                if converged:
                    stop_reason = str(ctrl_out["stop_reason"] or "converged_after_wsd_warmdown")
                    break
                if pause:
                    stop_reason = "paused"
                    break
            else:
                ep_sec = time.monotonic() - ep_t0
                print(
                    f"[V12.5][EP {ep}] {rid} | val_IC={val_ic:.5f} wall={ep_sec:.1f}s "
                    f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB",
                    flush=True,
                )
                if (not val_invalid) and (step_in_ep > 0) and val_ic > best_val_ic:
                    best_val_ic = val_ic
                    best_val_score = val_ic
                    best_ep = ep
                    no_imp = 0
                    tmp = ckpt_p.with_suffix(".pt.tmp")
                    torch.save(model.state_dict(), tmp)
                    os.replace(tmp, ckpt_p)
                    best_ckpt_sha256 = _sha256_file(ckpt_p)
                    has_valid_best_ckpt = True
                else:
                    no_imp += 1
                converged = ep >= min_epochs and no_imp >= patience
                pause = hooks is not None and hooks.on_epoch_end(
                    epoch=ep,
                    val_ic=val_ic,
                    best_val_ic=best_val_ic,
                    best_epoch=best_ep,
                    no_improve=no_imp,
                    converged=converged,
                    model=model,
                    optimizer=opt,
                    famo=famo,
                    train_loss=ep_train_loss,
                    grad_norm=ep_gnorm,
                    erank=ep_erank,
                    val_crps=val_crps,
                    lr_mult=1.0,
                    extra_state=dict(best_ckpt_sha256=best_ckpt_sha256),
                    epoch_extra=dict(
                        val_icir=val_icir,
                        train_rank_ic=ep_train_ic,
                        steps_executed=int(step_in_ep),
                        phase="fixed",
                    ),
                )
                if converged:
                    stop_reason = "patience"
                    break
                if pause:
                    stop_reason = "paused"
                    break
    finally:
        if moe_acc is not None:
            moe_acc.close()

    if has_valid_best_ckpt and ckpt_p.is_file():
        load_state_dict_inplace_cpu(
            model, ckpt_p, allow_missing_pre_cal=bool(pre_scale_align or pre_proper_prob_head)
        )

    selected_weights_source = "best_val"
    has_swa_candidate = weight_ema is not None and (
        weight_ema.swa_count > 0
        if swa_mode == "cpu_epoch_boundary_swa"
        else weight_ema.num_updates > 0
    )
    if use_adaptive_wsd and stop_reason != "paused" and has_swa_candidate:
        with weight_ema.average_parameters():
            val_ema = _eval_moe_split(
                model, splits["val"], device=device, market=market, metrics_only=True
            )
        ema_has_nan = (
            int(val_ema.get("raw_nan_count", 0)) > 0
            or int(val_ema.get("raw_q_nan_count", 0)) > 0
            or int(val_ema.get("raw_prob_nan_count", 0)) > 0
        )
        ema_crps_r = float("nan") if ema_has_nan else float(val_ema.get("crps", float("nan")))
        ema_invalid = (
            ema_has_nan
            or int(val_ema.get("n_scored_obs", 0)) <= 0
            or (not math.isfinite(ema_crps_r))
        )
        ema_score = (
            float("nan")
            if ema_invalid
            else compute_val_composite_score(
                float(val_ema["rank_ic"]),
                val_icir=float(val_ema.get("icir", 0.0)),
                val_crps=ema_crps_r,
            )
        )
        if (
            (not ema_invalid)
            and math.isfinite(ema_score)
            and (ema_score >= best_val_score or not has_valid_best_ckpt)
        ):
            weight_ema.swap_to_ema()
            best_val_score = float(ema_score)
            best_val_ic = float(val_ema["rank_ic"])
            selected_weights_source = swa_mode
            tmp = ckpt_p.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, ckpt_p)
            has_valid_best_ckpt = True

    if not has_valid_best_ckpt or not ckpt_p.is_file():
        raise RuntimeError(
            f"Zero valid finite validation checkpoints saved for {rid}; "
            "refusing to export unvalidated live weights."
        )

    cal_r = _eval_moe_split(model, splits["cal"], device=device, market=market)
    ev_r = _eval_moe_split(model, splits["eval"], device=device, market=market)
    regime = "CN_2013" if market == "CN" else ("CRYPTO_2017" if market == "CRYPTO" else "US_2013")
    s6.save_canonical_20key_npz(
        pre_npz,
        cal_arr=cal_r["arr"],
        ev_arr=ev_r["arr"],
        market=market,
        regime=regime,
        champion_id=f"MARS_TITAN_V12_5_{tag}",
        record_id=rid,
        precision="fp32_strict",
    )
    pre_m = _audit_full_metrics(pre_npz, market=market)
    post_res = _run_aligned_posttraining_from_parent_npz(
        pre_npz,
        post_npz,
        market=market,
        regime=regime,
        champion_id=f"MARS_TITAN_V12_5_{tag}",
        record_id=f"{rid}__posttrain_aligned",
    )
    vs_end = _snapshot_gpu_vram(device)
    rec = {
        "record_id": rid,
        "tag": tag,
        "market": market,
        "dataset_arm": dataset_arm,
        "mcjepa_epochs": mcjepa_epochs,
        "mcjepa_losses": jepa_losses_log,
        "train_sessions": len(splits["train"]),
        "epochs_ran": epochs_ran,
        "best_val_epoch": best_ep,
        "val_rank_ic": round(best_val_ic, 5),
        "best_val_score": round(
            best_val_score if math.isfinite(best_val_score) else best_val_ic, 5
        ),
        "selected_val_score": float(
            best_val_score if math.isfinite(best_val_score) else best_val_ic
        ),
        "selected_weights_source": selected_weights_source,
        "wall_sec": round(time.monotonic() - t0, 2),
        **p_diag,
        **vs_end,
        "pretrain_metrics": pre_m,
        "posttrain_metrics": post_res["metrics"],
        "posttrain_cfg": post_res["selected_posttrain_cfg"],
        "pre_npz_sha256": _sha256_file(pre_npz),
        "post_npz_sha256": post_res["npz_sha256"],
        "ckpt_sha256": _sha256_file(ckpt_p),
        "config": cfg_dict,
        "config_path": str(cfg_p),
        "v14_pre_upgrades": {**v14_flags, "selected_weights_source": selected_weights_source},
    }
    if conv_ctrl is not None:
        rec["convergence_telemetry"] = conv_ctrl.telemetry()
    if hooks is not None:
        rec["seed"] = seed
        rec["stop_reason"] = stop_reason
        rec["pre_npz_path"] = str(pre_npz)
        rec["post_npz_path"] = str(post_res["npz_path"])
        rec["ckpt_path"] = str(ckpt_p)
    pm = post_res["metrics"]
    print(
        f"[V12.5][DONE] {rid} | PRE: IC={pre_m['oos_rank_ic']} F1={pre_m['oos_f1_pos']} "
        f"MCC={pre_m['oos_mcc']} | POST: IC={pm['oos_rank_ic']} F1={pm['oos_f1_pos']} "
        f"MCC={pm['oos_mcc']} ECE={pm['oos_ece']} CRPS={pm['oos_crps']} "
        f"SR1={pm['oos_sr_1x']} SR2={pm['oos_sr_2x']} SessMAE={pm['oos_session_mae']}",
        flush=True,
    )
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pre_npz, rec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MARS-TITAN V12.5 MoE+Loops+MC-JEPA Scaling Proof")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument(
        "--out-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/v12_5_mcjepa_moe_loop_fp32",
    )
    p.add_argument(
        "--hardware",
        default="dgx_gb10",
        choices=("dgx_gb10", "rtx_pro_6000"),
        help="strict-FP32 hardware profile applied when a GPU is present",
    )
    ns = p.parse_args(argv)
    phase2_dir = Path(ns.phase2_dir)
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bw = build_blackwell_profile(
        ns.hardware if dev.type == "cuda" else "cpu", precision="fp32_strict"
    )
    apply_blackwell_fp32_profile(bw)

    cfg_s_base = CompletePScalingLawConfig(
        d_model=384,
        d_ff_shared=512,
        d_ff_expert=512,
        n_layers=3,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        use_symplectic_loop=False,
        use_fisher_shrinkage=False,
    )
    cfg_s = CompletePScalingLawConfig(
        d_model=384,
        d_ff_shared=512,
        d_ff_expert=512,
        n_layers=3,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )
    cfg_m = CompletePScalingLawConfig(
        d_model=768,
        d_ff_shared=1024,
        d_ff_expert=1024,
        n_layers=4,
        n_loops=2,
        n_shared_experts=2,
        n_routed_experts=12,
        top_k=2,
        use_grad_ckpt=True,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )

    records: list[dict[str, Any]] = []
    extra_by_mkt: dict[str, list[tuple[str, Path]]] = {"CN": [], "US": []}

    # Include V12 Pareto pre-NPZs if present
    v12_dir = phase2_dir / "v12_pareto_arena_fp32" / "npz"
    for mkt in ("CN", "US"):
        if (v12_dir / mkt).is_dir():
            for fp in sorted((v12_dir / mkt).glob("v12_pareto__*__s42.npz")):
                extra_by_mkt[mkt].append((f"V12_{fp.stem}", fp))

    # 1. CN `v10_continuo_1926` (4,730 sessions): isolated math variations + MC-JEPA + Scale M
    cn_splits = _load_full_unreduced_splits(
        market="CN", dataset_arm="v10_continuo_1926", phase2_dir=phase2_dir
    )
    for tag, cfg, j_ep in (
        ("VAR_BASE_NO_INNOV", cfg_s_base, 0),
        ("VAR_SYMPLECTIC_FISHER_NOJEPA", cfg_s, 0),
        ("VAR_SYMPLECTIC_FISHER_MCJEPA_S", cfg_s, 2),
        ("VAR_SYMPLECTIC_FISHER_MCJEPA_M", cfg_m, 2),
    ):
        np_p, rec = _train_one_v12_5(
            tag=tag,
            market="CN",
            dataset_arm="v10_continuo_1926",
            cfg=cfg,
            mcjepa_epochs=j_ep,
            min_epochs=3,
            max_epochs=10,
            patience=3,
            pool_sessions=8,
            splits=cn_splits,
            out_dir=out_dir,
            device=dev,
        )
        records.append(rec)
        extra_by_mkt["CN"].append((f"V12_5_{tag}", np_p))
    del cn_splits
    gc.collect()

    # 2. US `v10_modern_2000` (1,607 x 4,213!): MC-JEPA + Scale S & M MoE+Loop
    us_splits = _load_full_unreduced_splits(
        market="US", dataset_arm="v10_modern_2000", phase2_dir=phase2_dir
    )
    for tag, cfg, j_ep in (
        ("MOE_LOOP_S_MCJEPA", cfg_s, 2),
        ("MOE_LOOP_M_MCJEPA", cfg_m, 2),
    ):
        np_p, rec = _train_one_v12_5(
            tag=tag,
            market="US",
            dataset_arm="v10_modern_2000",
            cfg=cfg,
            mcjepa_epochs=j_ep,
            min_epochs=3,
            max_epochs=10,
            patience=3,
            pool_sessions=8,
            splits=us_splits,
            out_dir=out_dir,
            device=dev,
        )
        records.append(rec)
        extra_by_mkt["US"].append((f"V12_5_{tag}", np_p))
    del us_splits
    gc.collect()

    # 3. Fair Final Head-to-Head SOTA Arena (CN & US) with Mehler-bounded V12.5 Aligner
    arena_all: list[dict[str, Any]] = []
    for mkt in ("CN", "US"):
        arena_all.extend(
            _run_fair_sota_arena(
                market=mkt,
                phase2_dir=phase2_dir,
                v12_pre_npzs=extra_by_mkt[mkt],
                out_dir=out_dir,
            )
        )

    out_gz = out_dir / "v12_5_mcjepa_moe_loop_results_fp32.json.gz"
    payload = {
        "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "blueprint_7b_moe_loop_fp32": build_7b_moe_loop_blueprint(),
        "v12_5_runs": records,
        "fair_sota_arena": arena_all,
    }
    tmp = out_gz.with_suffix(".json.gz.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(tmp, out_gz)
    print(f"[V12.5][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

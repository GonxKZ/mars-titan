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
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    FinanceFAMO,
    StrictFP32MultiTaskLosses,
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


def _v12_cpu_y_ok(sess: dict[str, Any]) -> tuple[torch.Tensor | None, int]:
    """Compute target validity mask on CPU (0 GPU syncs) before staging H2D."""
    tr = sess.get("target_returns")
    if not isinstance(tr, torch.Tensor) or tr.ndim < 2 or tr.is_cuda:
        return None, -1
    y1 = tr[:, 0]
    y_ok = torch.isfinite(y1)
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


def _iter_v12_sessions_h2d(
    sessions: Any,
    device: torch.device,
    *,
    keys: tuple[str, ...] = _V12_H2D_KEYS,
    min_valid: int = 0,
) -> Any:
    """Lazy O(2-session) double-buffered pinned H2D streamer for V12 loops (never materializes)."""
    if device.type != "cuda":
        for sess in sessions:
            if min_valid > 0:
                y_ok_c, n_ok = _v12_cpu_y_ok(sess)
                if n_ok >= 0 and n_ok < min_valid:
                    continue
                if y_ok_c is not None:
                    out = dict(sess)
                    out["_precomputed_y_ok"] = y_ok_c
                    yield out
                    continue
            yield sess
        return

    def _filtered_iter() -> Any:
        for sess in sessions:
            if min_valid > 0:
                y_ok_c, n_ok = _v12_cpu_y_ok(sess)
                if n_ok >= 0 and n_ok < min_valid:
                    continue
                if y_ok_c is not None:
                    out = dict(sess)
                    out["_precomputed_y_ok"] = y_ok_c
                    yield out
                    continue
            yield sess

    it = _filtered_iter()
    try:
        first = next(it)
    except StopIteration:
        return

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
        # pinned `staging_slabs` are garbage-collected (prevents CUDA use-after-free).
        for s in (0, 1):
            if slot_in_flight[s]:
                slot_events[s].synchronize()
                slot_in_flight[s] = False
        stream.synchronize()


def _eval_moe_split(
    model: MarsTitanScalableMoELoopNet,
    sessions: list[dict[str, torch.Tensor]],
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    preds_l, ys_l, qs_l, probs_l = [], [], [], []
    vols_l, advs_l, exps_l, aids_l, days_l, confs_l = [], [], [], [], [], []
    tvs_l, invs_l, is_crypto_l = [], [], []
    bounds_l: list[tuple[int, int]] = []
    ics: list[float] = []
    offset = 0
    raw_nan_count = 0

    with torch.no_grad():
        for s in sessions:
            x = _extract_session_x(s, device)
            mac = _extract_macro(s, device)
            out = model(x, macro=mac)
            p_raw = out["y_hat"]
            raw_nan_count += int((~torch.isfinite(p_raw)).sum().item())
            p_np = torch.nan_to_num(p_raw, nan=0.0).cpu().numpy().astype(np.float32)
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
            tv_np = np.isfinite(y_np)
            hm_s = s.get("horizon_mask")
            if isinstance(hm_s, torch.Tensor) and hm_s.ndim >= 2 and int(hm_s.shape[0]) == n:
                tv_np &= hm_s[:, 0].detach().cpu().numpy() > 0.5
            tv_s = s.get("target_valid_mask")
            if isinstance(tv_s, torch.Tensor) and int(tv_s.numel()) == n:
                tv_np &= tv_s.detach().cpu().numpy().astype(bool).reshape(-1)
            inv_s = s.get("is_investable_liq")
            inv_np = (
                inv_s.detach().cpu().numpy().astype(bool).reshape(-1)
                if isinstance(inv_s, torch.Tensor) and int(inv_s.numel()) == n
                else np.ones(n, dtype=bool)
            )
            ic_s = s.get("is_crypto")
            ic_np = (
                ic_s.detach().cpu().numpy().astype(bool).reshape(-1)
                if isinstance(ic_s, torch.Tensor) and int(ic_s.numel()) == n
                else (
                    np.asarray(ic_s, dtype=bool).reshape(-1)
                    if ic_s is not None and int(np.asarray(ic_s).size) == n
                    else np.zeros(n, dtype=bool)
                )
            )
            y_clean = np.where(tv_np, y_np, np.float32(0.0)).astype(np.float32)
            preds_l.append(p_np)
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
            d_i = (
                int(s["day_int"].item())
                if isinstance(s["day_int"], torch.Tensor)
                else int(s["day_int"])
            )
            days_l.append(np.full(n, d_i, dtype=np.int64))
            confs_l.append(c_np)
            bounds_l.append((offset, offset + n))
            offset += n
            if int(tv_np.sum()) >= 2:
                ics.append(_rank_ic_np(p_np[tv_np], y_clean[tv_np]))

    return {
        "rank_ic": float(np.mean(ics)) if ics else 0.0,
        "raw_nan_count": raw_nan_count,
        "arr": {
            "pred": np.concatenate(preds_l),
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
            "quantile_levels": QUANTILE_LEVELS_9,
        },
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

    # Automatic fail-safe resume: reuse already-completed canonical NPZs from prior run
    if hooks is None and pre_npz.is_file() and post_npz.is_file():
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
    groups, p_diag = compute_completep_param_groups(model, n_train_obs=n_obs)
    if hooks is not None:
        hooks.on_model(model, rid=rid, diag=p_diag)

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
        f"wd={p_diag['weight_decay']} dp={p_diag['drop_path']} jepa_ep={mcjepa_epochs}",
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
        for jep in range(1, mcjepa_epochs + 1):
            pretrainer.train()
            ep_t0 = time.monotonic()
            pre_opt.zero_grad(set_to_none=True)
            acc_l_t = torch.zeros((), device=device, dtype=torch.float32)
            n_ok_t = torch.zeros((), device=device, dtype=torch.float32)
            pooled_n = 0
            for sess in _iter_v12_sessions_h2d(jepa_sess, device, keys=jepa_keys):
                x = _extract_session_x(sess, device)
                mac = _extract_macro(sess, device)
                p_out = pretrainer.forward_pretrain_step(x, macro=mac)
                loss_j = p_out["total_loss"]
                if hooks is not None:
                    hooks.on_loss("pretrain", loss_j, p_out)
                # Zero per-session host syncs: FactoredCautiousAdamWFP32 guards nonfinite grads
                (loss_j / float(pool_sessions)).backward()
                l_det = loss_j.detach().float()
                l_ok = torch.isfinite(l_det)
                acc_l_t = acc_l_t + torch.where(l_ok, l_det, 0.0)
                n_ok_t = n_ok_t + l_ok.to(dtype=torch.float32)
                pooled_n += 1
                if pooled_n >= pool_sessions:
                    torch.nn.utils.clip_grad_norm_(pretrainer.parameters(), 1.0)
                    pre_opt.step()
                    pre_opt.zero_grad(set_to_none=True)
                    model.step_moe_load_biases()
                    pretrainer.update_ema()
                    pooled_n = 0
            if pooled_n > 0:
                torch.nn.utils.clip_grad_norm_(pretrainer.parameters(), 1.0)
                pre_opt.step()
                pre_opt.zero_grad(set_to_none=True)
                model.step_moe_load_biases()
                pretrainer.update_ema()
            mean_jl = float((acc_l_t / n_ok_t.clamp_min(1.0)).item())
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
        del pretrainer, pre_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if hooks is not None:
            hooks.on_pretrain_end(model, jepa_losses_log)

    # Stage B: Multi-Task Strict-FP32 Supervised Fine-Tuning with FinanceFAMO + FactoredCautious
    opt = FactoredCautiousAdamWFP32(groups, lr=cfg.base_lr)
    crit = StrictFP32MultiTaskLosses().to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)

    best_val_ic = -1e9
    best_ep = 0
    no_imp = 0
    epochs_ran = 0
    train_s = splits["train"]
    start_ep = 1
    stop_reason = "max_epochs"
    if hooks is not None:
        resumed = hooks.on_train_start(model, opt, famo)
        if resumed:
            start_ep = int(resumed["next_epoch"])
            best_val_ic = float(resumed["best_val_ic"])
            best_ep = int(resumed["best_epoch"])
            no_imp = int(resumed["no_improve"])
            epochs_ran = start_ep - 1

    for ep in range(start_ep, max_epochs + 1):
        model.train()
        ep_t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        buf_tl: list[torch.Tensor] = []
        for sess in _iter_v12_sessions_h2d(train_s, device, min_valid=16):
            x = _extract_session_x(sess, device)
            mac = _extract_macro(sess, device)
            y1 = sess["target_returns"][:, 0].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            y_ok = sess.get("_precomputed_y_ok")
            if not isinstance(y_ok, torch.Tensor):
                hm = sess.get("horizon_mask")
                y_ok = torch.isfinite(y1)
                if isinstance(hm, torch.Tensor) and int(hm.shape[0]) == int(y1.shape[0]):
                    y_ok = y_ok & (hm[:, 0].to(device=device, non_blocking=True) > 0.5)
                tv_m = sess.get("target_valid_mask")
                if isinstance(tv_m, torch.Tensor) and int(tv_m.numel()) == int(y1.shape[0]):
                    y_ok = y_ok & tv_m.to(
                        device=device, dtype=torch.bool, non_blocking=True
                    ).reshape(-1)
                if int(y_ok.sum()) < 16:
                    continue
            y1_tr = torch.where(y_ok, y1.clamp(-0.50, 0.50), 0.0)
            out = model(x, macro=mac)
            tl = crit(out, y1_tr, mask=y_ok)
            loss = famo.combine_losses(tl) + 0.005 * out["gib_loss"]
            if hooks is not None:
                hooks.on_loss("train", loss, {"task_losses": tl, "gib_loss": out["gib_loss"]})
            (loss / float(pool_sessions)).backward()
            buf_tl.append(tl.detach())
            if len(buf_tl) >= pool_sessions:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                model.step_moe_load_biases()
                mean_tl = torch.stack(buf_tl).mean(dim=0)
                if bool(torch.isfinite(mean_tl).all()):
                    famo.update_logits(mean_tl)
                buf_tl.clear()
        if buf_tl:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.step_moe_load_biases()
            mean_tl = torch.stack(buf_tl).mean(dim=0)
            if bool(torch.isfinite(mean_tl).all()):
                famo.update_logits(mean_tl)
            buf_tl.clear()

        epochs_ran = ep
        val_r = _eval_moe_split(model, splits["val"], device=device)
        val_ic = float(val_r["rank_ic"])
        vs = _snapshot_gpu_vram(device)
        print(
            f"[V12.5][EP {ep}] {rid} | val_IC={val_ic:.5f} wall={time.monotonic() - ep_t0:.1f}s "
            f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB",
            flush=True,
        )
        if val_ic > best_val_ic:
            best_val_ic = val_ic
            best_ep = ep
            no_imp = 0
            tmp = ckpt_p.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, ckpt_p)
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
        )
        if converged:
            stop_reason = "patience"
            break
        if pause:
            stop_reason = "paused"
            break

    if ckpt_p.is_file():
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))

    cal_r = _eval_moe_split(model, splits["cal"], device=device)
    ev_r = _eval_moe_split(model, splits["eval"], device=device)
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
    }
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

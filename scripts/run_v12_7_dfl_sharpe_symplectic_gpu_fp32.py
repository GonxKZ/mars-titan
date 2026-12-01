#!/usr/bin/env python3
"""MARS-TITAN V12.7 Decision-Focused Differentiable Net-Sharpe Symplectic Trainer (Strict FP32).

Trains `MarsTitanV12ParetoApexNet` AND `MarsTitanScalableMoELoopNet` (with Symplectic Leapfrog
+ Exact Student-t Fisher EB) jointly with our V12.7 **Decision-Focused End-to-End Differentiable
Portfolio Net-Sharpe & Turnover Loss (`DecisionFocusedNetSharpeLoss`)** + `Huber + RankIC +
SoftMCC + SoftF1 + 9-Q Pinball + Student-t NLL` on chronological 12-session windows!

Directly bridges the Loss-Metric Mismatch on CN (`v10_modern_2000`, `v10_continuo_1926`) and US
(`v10_modern_2000`), saving canonical NPZs into `v12_7_dfl_sharpe_fp32/npz/{CN,US}`!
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
import torch.nn.functional as F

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
    MarsTitanV12ParetoApexNet,
    _eval_v12_split,
    _extract_macro,
)

from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (  # noqa: E402
    DecisionFocusedNetSharpeLoss,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    FinanceFAMO,
    StrictFP32MultiTaskLosses,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (  # noqa: E402
    CompletePScalingLawConfig,
    FactoredCautiousAdamWFP32,
    MarsTitanScalableMoELoopNet,
    compute_completep_param_groups,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)

_V13_ARM = {"v10_modern_2000": "v13_moderno_2000", "v10_continuo_1926": "v13_continuo_1926"}
_DEFAULT_TRIALS: tuple[tuple[str, str, str], ...] = (
    ("PARETO_APEX", "CN", "v10_modern_2000"),
    ("SYMP_MOE", "CN", "v10_modern_2000"),
    ("PARETO_APEX", "CN", "v10_continuo_1926"),
    ("PARETO_APEX", "US", "v10_modern_2000"),
)


def _train_dfl_model(
    *,
    arch: str,
    market: str,
    dataset_arm: str,
    phase2_dir: Path,
    out_dir: Path,
    device: torch.device,
    window_sessions: int = 12,
    max_epochs: int = 10,
    seed: int = 42,
    data_root: Path | None = None,
    blocks: str = "verified",
    min_epochs: int = 4,
    patience: int = 3,
    splits: dict[str, Any] | None = None,
    hooks: Any | None = None,
) -> dict[str, Any]:
    import train_and_certify_5families_fp32 as s6

    # v13: every session of the full history, read lazily from the session store; the arm names
    # of the reference loader map one to one onto the v13 arms.
    arm_tag = dataset_arm
    if splits is not None:
        arm_tag = str(splits.get("dataset_arm", dataset_arm))
    elif data_root is not None:
        arm_tag = _V13_ARM.get(dataset_arm, dataset_arm)
    rid = f"v12_7__DFL_SHARPE_{arch}__{market}__{arm_tag}__s{seed}"
    pre_npz = out_dir / "npz" / market / f"{rid}.npz"
    post_npz = out_dir / "npz" / market / f"{rid}__posttrain_aligned.npz"
    ckpt_p = out_dir / "checkpoints" / f"{rid}.best.pt"
    cfg_p = out_dir / "checkpoints" / f"{rid}.config.json"
    rec_p = out_dir / "records" / f"{rid}.json"
    tel_p = out_dir / "telemetry" / f"{rid}.jsonl"
    for d_mk in (ckpt_p.parent, rec_p.parent, tel_p.parent):
        d_mk.mkdir(parents=True, exist_ok=True)
    if hooks is None and rec_p.is_file() and pre_npz.is_file() and post_npz.is_file():
        print(f"[V12.7-DFL][SKIP] {rid} already complete (resume)", flush=True)
        return json.loads(rec_p.read_text(encoding="utf-8"))

    if splits is not None:
        pass  # sessions already loaded and fingerprinted by the caller (campaign launcher)
    elif data_root is not None:
        from mars_titan.data.dataset_v13 import build_block_transforms, load_v13_splits

        if blocks == "none":
            transforms: list[Any] = []
        elif blocks == "verified":
            transforms = list(build_block_transforms(market, data_root))
        else:
            names = [b.strip() for b in blocks.split(",") if b.strip()]
            transforms = list(build_block_transforms(market, data_root, names))
        splits = load_v13_splits(market, arm_tag, data_root, transforms=transforms)
    else:
        splits = _load_full_unreduced_splits(
            market=market, dataset_arm=dataset_arm, phase2_dir=phase2_dir
        )
    s0 = splits["train"][0]
    d_in = int(_extract_session_x(s0, torch.device("cpu")).shape[-1])
    mac0 = _extract_macro(s0, torch.device("cpu"))
    d_macro = int(mac0.shape[-1]) if mac0 is not None else 0
    if hasattr(splits["train"], "n_rows"):
        n_obs = int(splits["train"].n_rows())
    else:
        n_obs = sum(int(s["target_returns"].shape[0]) for s in splits["train"])

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if arch == "PARETO_APEX":
        model: torch.nn.Module = MarsTitanV12ParetoApexNet(
            d_in=d_in, d_macro=d_macro, d_model=384, d_ff=1152, n_layers=4
        ).to(device=device, dtype=torch.float32)
        opt = FactoredCautiousAdamWFP32(model.parameters(), lr=2.5e-4, weight_decay=3e-4)
        model_cfg: dict[str, Any] = {
            "arch": "PARETO_APEX",
            "d_in": int(d_in),
            "d_macro": int(d_macro),
            "d_model": 384,
            "d_ff": 1152,
            "n_layers": 4,
            "lr": 2.5e-4,
            "weight_decay": 3e-4,
        }
    else:
        cfg = CompletePScalingLawConfig(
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
        model = MarsTitanScalableMoELoopNet(d_in=d_in, d_macro=d_macro, cfg=cfg, drop_path=0.03).to(
            device=device, dtype=torch.float32
        )
        groups, _ = compute_completep_param_groups(model, n_train_obs=n_obs)
        opt = FactoredCautiousAdamWFP32(groups, lr=cfg.base_lr)
        model_cfg = {
            "arch": arch,
            "d_in": int(d_in),
            "d_macro": int(d_macro),
            **dataclasses.asdict(cfg),
            "drop_path": 0.03,
        }

    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    crit = StrictFP32MultiTaskLosses().to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)
    # Realistic market-specific differentiable turnover cost rate (CN includes stamp duty!)
    dfl = DecisionFocusedNetSharpeLoss(
        cost_rate=0.0020 if market == "CN" else 0.0010,
        sortino_weight=0.35,
        return_weight=25.0,
        neutralize_factors=True,
    ).to(device)

    cfg_payload = {
        "trainer": "v12_7",
        "record_id": rid,
        "arch": arch,
        "market": market,
        "dataset_arm": arm_tag,
        "seed": int(seed),
        "d_in": int(d_in),
        "d_macro": int(d_macro),
        "window_sessions": int(window_sessions),
        "min_epochs": int(min_epochs),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "dfl_cost_rate": float(dfl.cost_rate),
        "dfl_sortino_weight": 0.35,
        "dfl_return_weight": 25.0,
        "dfl_neutralize_factors": True,
        "model_config": model_cfg,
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
        f"[V12.7-DFL][START] {rid} | params={n_params_m}M train_sess={len(splits['train'])} "
        f"window={window_sessions} cost_rate={dfl.cost_rate}",
        flush=True,
    )
    t0 = time.monotonic()
    best_val_score = -1e9
    best_val_ic = -1e9
    best_ep = 0
    no_imp = 0
    start_ep = 1
    epochs_ran = 0
    stop_reason = "max_epochs"
    if hooks is not None:
        hooks.on_model(model, rid=rid, diag={"total_params_m": n_params_m})
        resumed = hooks.on_train_start(model, opt, famo)
        if resumed:
            start_ep = int(resumed["next_epoch"])
            best_val_ic = float(resumed["best_val_ic"])
            best_val_score = float(resumed.get("best_val_score", best_val_ic))
            best_ep = int(resumed["best_epoch"])
            no_imp = int(resumed["no_improve"])
            epochs_ran = start_ep - 1

    train_s = splits["train"]
    n_tr = len(train_s)

    ep_cap = int(max_epochs) if int(max_epochs) > 0 else 1_000_000  # <= 0: patience decides
    for ep in range(start_ep, ep_cap + 1):
        model.train()
        ep_t0 = time.monotonic()
        from run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 import (
            _V12_H2D_KEYS,
            _iter_v12_sessions_h2d,
        )

        v127_keys = (*_V12_H2D_KEYS, "asset_ids", "exposures")
        ep_loss_t: list[torch.Tensor] = []
        ep_dfl_t: list[torch.Tensor] = []
        ep_gnorm_t: list[torch.Tensor] = []
        ep_skipped = 0
        # Process strictly chronological contiguous windows so turnover t-1 -> t is EXACT!
        for start in range(0, n_tr, window_sessions):
            chunk = train_s[start : start + window_sessions]
            if len(chunk) < 4:
                continue
            opt.zero_grad(set_to_none=True)
            w_preds, w_ys, w_aids, w_exps, w_masks = [], [], [], [], []
            tl_acc = []
            gib_acc = []
            huber_acc = []

            for sess in _iter_v12_sessions_h2d(chunk, device, keys=v127_keys, min_valid=16):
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
                tl_acc.append(tl)
                gib_acc.append(out["gib_loss"])
                # Zero-sync masked Huber anchor matching F.huber_loss(y_hat[y_ok], y1_tr[y_ok])
                y_ok_f = y_ok.to(dtype=torch.float32)
                huber_el = F.huber_loss(out["y_hat"], y1_tr, reduction="none", delta=0.02)
                huber_acc.append((huber_el * y_ok_f).sum() / y_ok_f.sum().clamp_min(1.0))
                w_preds.append(out["y_hat"])
                w_ys.append(y1_tr)
                w_aids.append(sess["asset_ids"].to(device=device, non_blocking=True))
                w_exps.append(
                    sess["exposures"].to(device=device, dtype=torch.float32, non_blocking=True)
                )
                w_masks.append(y_ok)

            if len(w_preds) < 3:
                continue
            dfl_out = dfl.forward_window(w_preds, w_ys, w_aids, w_exps, w_masks)
            mean_tl = torch.stack(tl_acc).mean(dim=0)
            loss_mt = famo.combine_losses(mean_tl)
            huber_mean = torch.stack(huber_acc).mean()
            gib_mean = torch.stack(gib_acc).mean()
            loss_tot = loss_mt + 0.45 * dfl_out["loss"] + 2.0 * huber_mean + 0.005 * gib_mean
            if hooks is not None:
                hooks.on_loss(
                    "train",
                    loss_tot,
                    {
                        "task_losses": mean_tl,
                        "dfl_loss": dfl_out["loss"],
                        "huber_anchor": huber_mean,
                        "gib_loss": gib_mean,
                    },
                )
            loss_tot.backward()
            g_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss_t.append(loss_tot.detach().float())
            ep_dfl_t.append(dfl_out["loss"].detach().float())
            ep_gnorm_t.append(g_norm.detach().float())
            if hasattr(model, "step_moe_load_biases"):
                model.step_moe_load_biases()
            mean_tl_det = mean_tl.detach()
            if bool(torch.isfinite(mean_tl_det).all()):
                famo.update_logits(mean_tl_det)

        # Single epoch-end transfer for telemetry lists (eliminates 3*n_windows host syncs/epoch!)
        if ep_loss_t:
            l_vals = torch.stack(ep_loss_t).cpu().tolist()
            d_vals = torch.stack(ep_dfl_t).cpu().tolist()
            g_vals = torch.stack(ep_gnorm_t).cpu().tolist()
            ep_loss = [v for v in l_vals if np.isfinite(v)]
            ep_dfl = [v for v in d_vals if np.isfinite(v)]
            ep_gnorm = [v for v in g_vals if np.isfinite(v)]
            ep_skipped = len(l_vals) - len(ep_loss)
        else:
            ep_loss, ep_dfl, ep_gnorm = [], [], []

        # Evaluate strictly on `val` (combined Rank-IC + DFL Net-Sharpe validation score!)
        val_r = _eval_v12_split(model, splits["val"], device=device)
        val_ic = float(val_r["rank_ic"])
        # Quick causal `val` net-1x Sharpe proxy for val selection (ZERO test leakage!)
        va = val_r["arr"]
        p_v, y_v, aid_v, bd_v = va["pred"], va["y"], va["aid"], va["bounds"]
        tv_v = va.get("target_valid")
        rets_v = []
        prev_w: dict[int, float] = {}
        for lo, hi in bd_v:
            ps = p_v[lo:hi].astype(np.float64)
            ys = y_v[lo:hi].astype(np.float64)
            ids = aid_v[lo:hi].tolist()
            if tv_v is not None:
                m_s = np.asarray(tv_v[lo:hi], dtype=bool)
                if int(m_s.sum()) < 2:
                    continue
                ps = ps[m_s]
                ys = ys[m_s]
                ids = [ids[k] for k in np.nonzero(m_s)[0].tolist()]
            z = ps - float(np.mean(ps))
            l1 = float(np.sum(np.abs(z)))
            w = z / l1 if l1 > 1e-12 else np.zeros_like(z)
            to = sum(abs(float(w[j]) - prev_w.get(int(ids[j]), 0.0)) for j in range(len(ids)))
            prev_w = {int(ids[j]): float(w[j]) for j in range(len(ids))}
            rets_v.append(float(np.dot(w, ys)) - dfl.cost_rate * to)
        rv = np.asarray(rets_v, dtype=np.float64)
        val_sr = (
            float(np.mean(rv) / max(float(np.std(rv, ddof=1)), 1e-8) * np.sqrt(252.0))
            if len(rv) >= 5
            else 0.0
        )
        val_score = 30.0 * val_ic + 0.5 * val_sr
        vs = _snapshot_gpu_vram(device)
        print(
            f"[V12.7-DFL][EP {ep}] {rid} | val_IC={val_ic:.5f} val_SR={val_sr:+.2f} "
            f"wall={time.monotonic() - ep_t0:.1f}s "
            f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB",
            flush=True,
        )
        epochs_ran = ep
        improved = val_score > best_val_score
        if improved:
            best_val_score = val_score
            best_val_ic = val_ic
            best_ep = ep
            no_imp = 0
            tmp = ckpt_p.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, ckpt_p)
        else:
            no_imp += 1
        with tel_p.open("a", encoding="utf-8") as tel_fh:
            tel_fh.write(
                json.dumps(
                    {
                        "record_id": rid,
                        "epoch": ep,
                        "steps": len(ep_loss),
                        "steps_skipped_nonfinite": ep_skipped,
                        "train_loss_mean": float(np.mean(ep_loss)) if ep_loss else None,
                        "train_dfl_loss_mean": float(np.mean(ep_dfl)) if ep_dfl else None,
                        "grad_norm_mean": float(np.mean(ep_gnorm)) if ep_gnorm else None,
                        "grad_norm_p95": float(np.quantile(ep_gnorm, 0.95)) if ep_gnorm else None,
                        "grad_norm_max": float(np.max(ep_gnorm)) if ep_gnorm else None,
                        "val_rank_ic": val_ic,
                        "val_net_sharpe": val_sr,
                        "val_score": val_score,
                        "improved": bool(improved),
                        "epochs_without_improvement": no_imp,
                        "epoch_wall_sec": round(time.monotonic() - ep_t0, 2),
                        "vram_peak_alloc_mb": vs["vram_peak_alloc_mb"],
                        "vram_peak_reserved_mb": vs["vram_peak_reserved_mb"],
                    }
                )
                + "\n"
            )
        converged = ep >= int(min_epochs) and no_imp >= int(patience)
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
        )
        if converged:
            stop_reason = "patience"
            break
        if pause:
            stop_reason = "paused"
            break

    if ckpt_p.is_file():
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))

    cal_r = _eval_v12_split(model, splits["cal"], device=device)
    ev_r = _eval_v12_split(model, splits["eval"], device=device)
    regime = "CN_2013" if market == "CN" else ("CRYPTO_2017" if market == "CRYPTO" else "US_2013")
    s6.save_canonical_20key_npz(
        pre_npz,
        cal_arr=cal_r["arr"],
        ev_arr=ev_r["arr"],
        market=market,
        regime=regime,
        champion_id=f"MARS_TITAN_V12_7_DFL_{arch}",
        record_id=rid,
        precision="fp32_strict",
    )
    pre_m = _audit_full_metrics(pre_npz, market=market)
    post_res = _run_aligned_posttraining_from_parent_npz(
        pre_npz,
        post_npz,
        market=market,
        regime=regime,
        champion_id=f"MARS_TITAN_V12_7_DFL_{arch}",
        record_id=f"{rid}__posttrain_aligned",
    )
    pm = post_res["metrics"]
    print(
        f"[V12.7-DFL][DONE] {rid} | PRE: IC={pre_m['oos_rank_ic']} SR1={pre_m['oos_sr_1x']} "
        f"| POST: IC={pm['oos_rank_ic']} F1={pm['oos_f1_pos']} MCC={pm['oos_mcc']} "
        f"ECE={pm['oos_ece']} CRPS={pm['oos_crps']} SR1={pm['oos_sr_1x']} "
        f"SR2={pm['oos_sr_2x']} DD1={pm['oos_max_dd_1x']} SessMAE={pm['oos_session_mae']}",
        flush=True,
    )
    rec = {
        "record_id": rid,
        "arch": arch,
        "market": market,
        "dataset_arm": dataset_arm,
        "params_m": n_params_m,
        "best_val_ic": round(best_val_ic, 5),
        "best_val_score": round(best_val_score, 5),
        "best_val_epoch": int(best_ep),
        "epochs_run": int(epochs_ran),
        "stop_reason": stop_reason,
        "train_sessions": int(n_tr),
        "train_rows": int(n_obs),
        "input_dim": int(d_in),
        "dataset_sha256": str(splits.get("dataset_sha256", "")),
        "enrichment_mode": str(splits.get("enrichment_mode", "")),
        "blocks": sorted((splits.get("block_layout") or {}).keys()),
        "purge_sessions": splits.get("purge_sessions"),
        "wall_sec": round(time.monotonic() - t0, 2),
        "pretrain_metrics": pre_m,
        "posttrain_metrics": pm,
        "pre_npz_sha256": _sha256_file(pre_npz),
        "post_npz_sha256": post_res["npz_sha256"],
        "config": model_cfg,
        "config_path": str(cfg_p),
    }
    if hooks is not None:
        rec["seed"] = seed
        rec["pre_npz_path"] = str(pre_npz)
        rec["post_npz_path"] = str(post_res["npz_path"])
        rec["ckpt_path"] = str(ckpt_p)
    tmp_rec = rec_p.with_suffix(".json.tmp")
    tmp_rec.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_rec, rec_p)
    del model, opt, splits
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MARS-TITAN V12.7 DFL Net-Sharpe Symplectic GPU")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument(
        "--out-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/v12_7_dfl_sharpe_fp32",
    )
    p.add_argument(
        "--data-root",
        default="",
        help="v13 dataset root (store/, blocks/, grid/); empty = reference 2.100-session panels",
    )
    p.add_argument("--blocks", default="verified", help="verified | none | comma list")
    p.add_argument(
        "--trials",
        default="",
        help="comma list ARCH:MARKET:ARM (default: the four trials of the original script)",
    )
    p.add_argument("--max-epochs", type=int, default=10, help="<= 0: no cap, patience decides")
    p.add_argument("--min-epochs", type=int, default=4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--hardware", default="auto", choices=("auto", "dgx_gb10", "rtx_pro_6000", "cpu")
    )
    ns = p.parse_args(argv)
    phase2_dir = Path(ns.phase2_dir)
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(ns.data_root) if ns.data_root else None
    trials = (
        tuple(tuple(t.strip().split(":")) for t in ns.trials.split(",") if t.strip())
        if ns.trials
        else _DEFAULT_TRIALS
    )
    for t in trials:
        if len(t) != 3 or t[0] not in ("PARETO_APEX", "SYMP_MOE") or t[1] not in ("CN", "US"):
            raise SystemExit(f"invalid trial {t!r}; expected ARCH:MARKET:ARM")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if ns.hardware != "auto":
        hw = ns.hardware
    elif dev.type != "cuda":
        hw = "cpu"
    else:
        hw = "rtx_pro_6000" if "RTX" in torch.cuda.get_device_name(0).upper() else "dgx_gb10"
    bw = build_blackwell_profile(hw, precision="fp32_strict")
    apply_blackwell_fp32_profile(bw)

    recs = []
    for arch, mkt, arm in trials:
        recs.append(
            _train_dfl_model(
                arch=arch,
                market=mkt,
                dataset_arm=arm,
                phase2_dir=phase2_dir,
                out_dir=out_dir,
                device=dev,
                window_sessions=12,
                max_epochs=ns.max_epochs,
                seed=ns.seed,
                data_root=data_root,
                blocks=ns.blocks,
                min_epochs=ns.min_epochs,
                patience=ns.patience,
            )
        )

    out_gz = out_dir / "v12_7_dfl_sharpe_results_fp32.json.gz"
    tmp_gz = out_dir / "v12_7_dfl_sharpe_results_fp32.json.gz.tmp"
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
                "runs": recs,
            },
            fh,
            indent=2,
            sort_keys=True,
        )
    os.replace(tmp_gz, out_gz)
    print(f"[V12.7-DFL][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

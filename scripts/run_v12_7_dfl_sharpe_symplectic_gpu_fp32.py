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
) -> dict[str, Any]:
    import train_and_certify_5families_fp32 as s6

    rid = f"v12_7__DFL_SHARPE_{arch}__{market}__{dataset_arm}__s{seed}"
    pre_npz = out_dir / "npz" / market / f"{rid}.npz"
    post_npz = out_dir / "npz" / market / f"{rid}__posttrain_aligned.npz"
    ckpt_p = out_dir / "checkpoints" / f"{rid}.best.pt"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)

    splits = _load_full_unreduced_splits(
        market=market, dataset_arm=dataset_arm, phase2_dir=phase2_dir
    )
    s0 = splits["train"][0]
    d_in = int(_extract_session_x(s0, torch.device("cpu")).shape[-1])
    mac0 = _extract_macro(s0, torch.device("cpu"))
    d_macro = int(mac0.shape[-1]) if mac0 is not None else 0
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

    print(
        f"[V12.7-DFL][START] {rid} | params={n_params_m}M train_sess={len(splits['train'])} "
        f"window={window_sessions} cost_rate={dfl.cost_rate}",
        flush=True,
    )
    t0 = time.monotonic()
    best_val_score = -1e9
    best_val_ic = -1e9
    no_imp = 0

    train_s = splits["train"]
    n_tr = len(train_s)

    for ep in range(1, max_epochs + 1):
        model.train()
        ep_t0 = time.monotonic()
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

            for sess in chunk:
                x = _extract_session_x(sess, device)
                mac = _extract_macro(sess, device)
                y1 = sess["target_returns"][:, 0].to(device=device, dtype=torch.float32)
                hm = sess.get("horizon_mask")
                y_ok = torch.isfinite(y1)
                if isinstance(hm, torch.Tensor) and int(hm.shape[0]) == int(y1.shape[0]):
                    y_ok = y_ok & (hm[:, 0].to(device=device) > 0.5)
                if int(y_ok.sum()) < 16:
                    continue
                out = model(x, macro=mac)
                tl = crit(out, y1, mask=y_ok)
                tl_acc.append(tl)
                gib_acc.append(out["gib_loss"])
                # Explicit magnitude-aligned Huber anchor keeping MAE/RMSE/R2 razor sharp!
                huber_acc.append(F.huber_loss(out["y_hat"][y_ok], y1[y_ok], delta=0.02))
                w_preds.append(out["y_hat"])
                w_ys.append(y1)
                w_aids.append(sess["asset_ids"].to(device=device))
                w_exps.append(sess["exposures"].to(device=device, dtype=torch.float32))
                w_masks.append(y_ok)

            if len(w_preds) < 3:
                continue
            dfl_out = dfl.forward_window(w_preds, w_ys, w_aids, w_exps, w_masks)
            mean_tl = torch.stack(tl_acc).mean(dim=0)
            loss_mt = famo.combine_losses(mean_tl)
            loss_tot = (
                loss_mt
                + 0.45 * dfl_out["loss"]
                + 2.0 * torch.stack(huber_acc).mean()
                + 0.005 * torch.stack(gib_acc).mean()
            )
            if not torch.isfinite(loss_tot):
                continue
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if hasattr(model, "step_moe_load_biases"):
                model.step_moe_load_biases()
            famo.update_logits(mean_tl.detach())

        # Evaluate strictly on `val` (combined Rank-IC + DFL Net-Sharpe validation score!)
        val_r = _eval_v12_split(model, splits["val"], device=device)
        val_ic = float(val_r["rank_ic"])
        # Quick causal `val` net-1x Sharpe proxy for val selection (ZERO test leakage!)
        va = val_r["arr"]
        p_v, y_v, aid_v, bd_v = va["pred"], va["y"], va["aid"], va["bounds"]
        rets_v = []
        prev_w: dict[int, float] = {}
        for lo, hi in bd_v:
            ps = p_v[lo:hi].astype(np.float64)
            ys = y_v[lo:hi].astype(np.float64)
            ids = aid_v[lo:hi].tolist()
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
        if val_score > best_val_score:
            best_val_score = val_score
            best_val_ic = val_ic
            no_imp = 0
            tmp = ckpt_p.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, ckpt_p)
        else:
            no_imp += 1
        if ep >= 4 and no_imp >= 3:
            break

    if ckpt_p.is_file():
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))

    cal_r = _eval_v12_split(model, splits["cal"], device=device)
    ev_r = _eval_v12_split(model, splits["eval"], device=device)
    regime = "CN_2013" if market == "CN" else "US_2013"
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
        "wall_sec": round(time.monotonic() - t0, 2),
        "pretrain_metrics": pre_m,
        "posttrain_metrics": pm,
        "pre_npz_sha256": _sha256_file(pre_npz),
        "post_npz_sha256": post_res["npz_sha256"],
    }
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
    ns = p.parse_args(argv)
    phase2_dir = Path(ns.phase2_dir)
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bw = build_blackwell_profile(
        "dgx_gb10" if dev.type == "cuda" else "cpu", precision="fp32_strict"
    )
    apply_blackwell_fp32_profile(bw)

    recs = []
    for arch, mkt, arm in (
        ("PARETO_APEX", "CN", "v10_modern_2000"),
        ("SYMP_MOE", "CN", "v10_modern_2000"),
        ("PARETO_APEX", "CN", "v10_continuo_1926"),
        ("PARETO_APEX", "US", "v10_modern_2000"),
    ):
        recs.append(
            _train_dfl_model(
                arch=arch,
                market=mkt,
                dataset_arm=arm,
                phase2_dir=phase2_dir,
                out_dir=out_dir,
                device=dev,
                window_sessions=12,
                max_epochs=10,
                seed=42,
            )
        )

    out_gz = out_dir / "v12_7_dfl_sharpe_results_fp32.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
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
    print(f"[V12.7-DFL][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

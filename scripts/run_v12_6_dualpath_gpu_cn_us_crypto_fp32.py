#!/usr/bin/env python3
"""MARS-TITAN V12.6 Orthogonal Dual-Path Symplectic MoE GPU Trainer (CN + US, Strict FP32).

Trains `OrthogonalDualPathSymplecticNet` (CausalMultiScaleAssetMemoryBank + L2-Linear Microstructure
Path orthogonalized via exact Gram-Schmidt against Symplectic Leapfrog MoE + Cross-Stock Factor
Cascade + Exact Student-t Fisher EB + FinanceFAMO) on 100% ALL unreduced sessions:
  1. CN `v10_modern_2000` (1,606 sessions)
  2. CN `v10_continuo_1926` (4,730 sessions)
  3. US `v10_modern_2000` (1,607 sessions x 4,213 stocks)
Strict IEEE `FP32` (`allow_tf32=False, autocast=False`, `< 2024` seal), saving canonical NPZs into
`scratch/phase2_lab/v12_6_dualpath_fp32/npz/{CN,US}` for exact Master 42-Metric Arena stacking!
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
from run_v12_pareto_arena_and_gpu_train_fp32 import _extract_macro  # noqa: E402

from mars_titan.models.baselines.master_cross_stock_sota import (  # noqa: E402
    QUANTILE_LEVELS_9,
    _rank_ic_np,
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
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)


def _eval_dualpath_split(
    model: OrthogonalDualPathSymplecticNet,
    sessions: list[dict[str, torch.Tensor]],
    *,
    device: torch.device,
    warmup_sessions: list[dict[str, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    model.eval()
    bank = model.init_memory_bank()
    # Strictly causal warmup on immediately preceding sessions (< split start)
    with torch.no_grad():
        if warmup_sessions:
            for s in warmup_sessions[-25:]:
                x = _extract_session_x(s, device)
                mac = _extract_macro(s, device)
                aid = s["asset_ids"].to(device=device)
                _ = model(x, macro=mac, asset_ids=aid, mem_bank=bank)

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
        tvs, invs, is_cryptos = [], [], []
        bounds: list[tuple[int, int]] = []
        ics: list[float] = []
        off = 0
        raw_nan_count = 0

        for s in sessions:
            x = _extract_session_x(s, device)
            mac = _extract_macro(s, device)
            aid_t = s["asset_ids"].to(device=device)
            out = model(x, macro=mac, asset_ids=aid_t, mem_bank=bank)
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
            preds.append(p_np)
            ys.append(y_clean)
            tvs.append(tv_np)
            invs.append(inv_np)
            is_cryptos.append(ic_np)
            qs.append(q_np)
            probs.append(pr_np)
            vols.append(s["realized_vol"].numpy().astype(np.float32))
            advs.append(s["adv_usd"].numpy().astype(np.float32))
            exps.append(s["exposures"].numpy().astype(np.float32))
            aids.append(s["asset_ids"].numpy().astype(np.int64))
            d_i = (
                int(s["day_int"].item())
                if isinstance(s["day_int"], torch.Tensor)
                else int(s["day_int"])
            )
            days.append(np.full(n, d_i, dtype=np.int64))
            confs.append(c_np)
            bounds.append((off, off + n))
            off += n
            if int(tv_np.sum()) >= 2:
                ics.append(_rank_ic_np(p_np[tv_np], y_clean[tv_np]))

    return {
        "rank_ic": float(np.mean(ics)) if ics else 0.0,
        "raw_nan_count": raw_nan_count,
        "arr": {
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
            "target_valid": np.concatenate(tvs),
            "investable": np.concatenate(invs),
            "is_crypto": np.concatenate(is_cryptos),
            "raw_nan_count": raw_nan_count,
            "quantile_levels": QUANTILE_LEVELS_9,
        },
    }


def _train_one_dualpath(
    *,
    market: str,
    dataset_arm: str,
    phase2_dir: Path,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    max_epochs: int = 8,
    pool_sessions: int = 8,
    splits: dict[str, Any] | None = None,
    cfg: CompletePScalingLawConfig | None = None,
    min_epochs: int = 3,
    patience: int = 3,
    hooks: Any | None = None,
) -> dict[str, Any]:
    """Train the V12.6 dual-path net and write its pre and post-training prediction files.

    splits, cfg, min_epochs, patience and hooks are optional and leave the default path
    unchanged: without them the sessions come from phase2_dir, the size is the D=256 reference
    and the run stops as before. hooks is the campaign object (see
    mars_titan.training.campaign_v13.v12.V12Hooks) for telemetry, checkpoints and clean pauses.
    """
    import train_and_certify_5families_fp32 as s6

    rid = f"v12_6__DUALPATH_ORTHO_SYMP__{market}__{dataset_arm}__s{seed}"
    pre_npz = out_dir / "npz" / market / f"{rid}.npz"
    post_npz = out_dir / "npz" / market / f"{rid}__posttrain_aligned.npz"
    ckpt_p = out_dir / "checkpoints" / f"{rid}.best.pt"
    cfg_p = out_dir / "checkpoints" / f"{rid}.config.json"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)

    if splits is None:
        splits = _load_full_unreduced_splits(
            market=market, dataset_arm=dataset_arm, phase2_dir=phase2_dir
        )
    s0 = splits["train"][0]
    d_in = int(_extract_session_x(s0, torch.device("cpu")).shape[-1])
    mac0 = _extract_macro(s0, torch.device("cpu"))
    d_macro = int(mac0.shape[-1]) if mac0 is not None else 0

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if cfg is None:
        cfg = CompletePScalingLawConfig(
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
    model = OrthogonalDualPathSymplecticNet(
        d_in=d_in, d_macro=d_macro, cfg=cfg, d_mem_proj=32, drop_path=0.04
    ).to(device=device, dtype=torch.float32)
    tot_p, act_p = model.count_total_and_active_params()
    groups = get_dualpath_param_groups(model, base_lr=3.5e-4, deep_wd=5e-4, linear_wd=2e-2)
    opt = FactoredCautiousAdamWFP32(groups, lr=3.5e-4)
    crit = StrictFP32MultiTaskLosses().to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)

    print(
        f"[V12.6][START] {rid} | total={tot_p / 1e6:.2f}M active={act_p / 1e6:.2f}M "
        f"train_sess={len(splits['train'])} d_in={d_in} d_macro={d_macro}",
        flush=True,
    )
    t0 = time.monotonic()
    best_val_ic = -1e9
    best_ep = 0
    no_imp = 0
    start_ep = 1
    stop_reason = "max_epochs"
    if hooks is not None:
        hooks.on_model(model, rid=rid, diag={"total_params_m": tot_p / 1e6})
        resumed = hooks.on_train_start(model, opt, famo)
        if resumed:
            start_ep = int(resumed["next_epoch"])
            best_val_ic = float(resumed["best_val_ic"])
            best_ep = int(resumed["best_epoch"])
            no_imp = int(resumed["no_improve"])

    cfg_dict = dataclasses.asdict(cfg)
    cfg_payload = {
        "trainer": "v12_6",
        "record_id": rid,
        "market": market,
        "dataset_arm": dataset_arm,
        "seed": int(seed),
        "d_in": int(d_in),
        "d_macro": int(d_macro),
        "d_mem_proj": 32,
        "drop_path": 0.04,
        "base_lr": 3.5e-4,
        "deep_wd": 5e-4,
        "linear_wd": 2e-2,
        "min_epochs": int(min_epochs),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "pool_sessions": int(pool_sessions),
        "model_config": cfg_dict,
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

    for ep in range(start_ep, max_epochs + 1):
        model.train()
        bank = model.init_memory_bank()
        ep_t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        buf_tl: list[torch.Tensor] = []

        from run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 import (
            _V12_H2D_KEYS,
            _iter_v12_sessions_h2d,
        )

        v126_keys = (*_V12_H2D_KEYS, "asset_ids")
        for sess in _iter_v12_sessions_h2d(splits["train"], device, keys=v126_keys, min_valid=16):
            x = _extract_session_x(sess, device)
            mac = _extract_macro(sess, device)
            aid = sess["asset_ids"].to(device=device, non_blocking=True)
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
            out = model(x, macro=mac, asset_ids=aid, mem_bank=bank)
            tl = crit(out, y1_tr, mask=y_ok)
            lin_aux = dualpath_linear_aux_loss(out["y_lin"], y1_tr, mask=y_ok)
            loss = famo.combine_losses(tl) + 0.65 * lin_aux + 0.005 * out["gib_loss"]
            if hooks is not None:
                hooks.on_loss(
                    "train",
                    loss,
                    {"task_losses": tl, "linear_aux": lin_aux, "gib_loss": out["gib_loss"]},
                )
            (loss / float(pool_sessions)).backward()
            buf_tl.append(tl.detach())
            if len(buf_tl) >= pool_sessions:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                mean_tl = torch.stack(buf_tl).mean(dim=0)
                if bool(torch.isfinite(mean_tl).all()):
                    famo.update_logits(mean_tl)
                buf_tl.clear()
        if buf_tl:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            mean_tl = torch.stack(buf_tl).mean(dim=0)
            if bool(torch.isfinite(mean_tl).all()):
                famo.update_logits(mean_tl)
            buf_tl.clear()

        val_r = _eval_dualpath_split(
            model, splits["val"], device=device, warmup_sessions=splits["train"]
        )
        val_ic = float(val_r["rank_ic"])
        vs = _snapshot_gpu_vram(device)
        print(
            f"[V12.6][EP {ep}] {rid} | val_IC={val_ic:.5f} wall={time.monotonic() - ep_t0:.1f}s "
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

    cal_r = _eval_dualpath_split(model, splits["cal"], device=device, warmup_sessions=splits["val"])
    ev_r = _eval_dualpath_split(model, splits["eval"], device=device, warmup_sessions=splits["cal"])
    regime = "CN_2013" if market == "CN" else ("CRYPTO_2017" if market == "CRYPTO" else "US_2013")
    s6.save_canonical_20key_npz(
        pre_npz,
        cal_arr=cal_r["arr"],
        ev_arr=ev_r["arr"],
        market=market,
        regime=regime,
        champion_id="MARS_TITAN_V12_6_DUALPATH_SYMPLECTIC",
        record_id=rid,
        precision="fp32_strict",
    )
    pre_m = _audit_full_metrics(pre_npz, market=market)
    post_res = _run_aligned_posttraining_from_parent_npz(
        pre_npz,
        post_npz,
        market=market,
        regime=regime,
        champion_id="MARS_TITAN_V12_6_DUALPATH_SYMPLECTIC",
        record_id=f"{rid}__posttrain_aligned",
    )
    pm = post_res["metrics"]
    print(
        f"[V12.6][DONE] {rid} | PRE: IC={pre_m['oos_rank_ic']} F1={pre_m['oos_f1_pos']} "
        f"MCC={pre_m['oos_mcc']} | POST: IC={pm['oos_rank_ic']} F1={pm['oos_f1_pos']} "
        f"MCC={pm['oos_mcc']} ECE={pm['oos_ece']} CRPS={pm['oos_crps']} "
        f"SR1={pm['oos_sr_1x']} SR2={pm['oos_sr_2x']} SessMAE={pm['oos_session_mae']}",
        flush=True,
    )
    rec = {
        "record_id": rid,
        "market": market,
        "dataset_arm": dataset_arm,
        "seed": seed,
        "total_params_m": round(tot_p / 1e6, 3),
        "active_params_m": round(act_p / 1e6, 3),
        "best_val_epoch": best_ep,
        "val_rank_ic": round(best_val_ic, 5),
        "wall_sec": round(time.monotonic() - t0, 2),
        "pretrain_metrics": pre_m,
        "posttrain_metrics": pm,
        "pre_npz_sha256": _sha256_file(pre_npz),
        "post_npz_sha256": post_res["npz_sha256"],
        "config": cfg_dict,
        "config_path": str(cfg_p),
    }
    if hooks is not None:
        rec["stop_reason"] = stop_reason
        rec["pre_npz_path"] = str(pre_npz)
        rec["post_npz_path"] = str(post_res["npz_path"])
        rec["ckpt_path"] = str(ckpt_p)
    del model, opt, splits
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MARS-TITAN V12.6 Dual-Path Orthogonal Symplectic GPU")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument(
        "--out-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/v12_6_dualpath_fp32",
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

    recs = []
    for mkt, arm, seed in (
        ("CN", "v10_modern_2000", 42),
        ("CN", "v10_continuo_1926", 42),
        ("US", "v10_modern_2000", 42),
    ):
        recs.append(
            _train_one_dualpath(
                market=mkt,
                dataset_arm=arm,
                phase2_dir=phase2_dir,
                out_dir=out_dir,
                device=dev,
                seed=seed,
                max_epochs=8,
            )
        )

    out_gz = out_dir / "v12_6_dualpath_results_fp32.json.gz"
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
    print(f"[V12.6][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

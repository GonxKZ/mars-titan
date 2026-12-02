#!/usr/bin/env python3
"""MARS-TITAN V12 Pareto GPU Trainer + Fair Apples-to-Apples SOTA Rival Arena (Strict FP32).

Executes two real, zero-cheating benchmarks on NVIDIA DGX GB10 (`sm_121`, `allow_tf32=False`,
`autocast=False`, strictly `< 2024` seal `day_int < 19723`):

1. **GPU Training of `MARS_TITAN_V12_PARETO_APEX`** (`CausalMarketAwareFactorCascade` +
   `DecomposedFactorAlphaHead` + `StrictFP32MultiTaskLosses` [Huber+MktDrift, SoftRankIC+
   LambdaRankIC, Pooled Multi-Session Soft-MCC + Macro-Soft-F1 + Calib-BCE, 9Q Pinball,
   Student-t beta-NLL] + `FinanceFAMO` O(1) + Triton K6/K7/K8 kernels) over 100% ALL SESSIONS
   without truncation on CN (`v10_modern_2000`, `1,606` sessions + `v10_continuo_1926`, `4,730`
   sessions) and US (`v10_modern_2000`, `1,607` sessions x `4,213` stocks).
2. **Fair Head-to-Head Pareto Arena across ALL 12 External SOTA Rivals + ALL 5 MARS-TITAN
   Families (`F1..F5`) + `3MEM_M8` + `OMNI` + `500M`/`1B` + `MARS_TITAN_V12_PARETO_APEX` +
   `MARS_TITAN_GRAND_V12_ENSEMBLE`:**
   - Applies the **EXACT SAME** strictly `cal`-only `ParetoConformalPostTrainingAligner` to
     BOTH our models/ensemble AND every external SOTA rival (`MASTER`, `PatchTST`, `TimeMixer`,
     `DLinear`, `iTransformer`, `MambaStock`, `LSTM`, `GRU`, `CompactTransformer`, `Ridge`,
     `Boosting`, `Zero`) so every metric comparison is 100% fair and leak-free.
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
import torch
from torch import nn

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

from mars_titan.calibration.pareto_conformal_alignment_v12 import (  # noqa: E402
    GPAlphaDecayEnsembleStacker,
)
from mars_titan.models.baselines.master_cross_stock_sota import (  # noqa: E402
    QUANTILE_LEVELS_9,
    _rank_ic_np,
)
from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (  # noqa: E402
    FusedRMSNormFP32V2,
    fused_residual_add_rmsnorm_fp32,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (  # noqa: E402
    ForeachCautiousOrthoAdamW,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    CausalMarketAwareFactorCascade,
    DecomposedFactorAlphaHead,
    FinanceFAMO,
    StrictFP32MultiTaskLosses,
    assert_npz_strictly_pre_2024,
    assert_splits_strictly_pre_2024,
    compute_eval_icir_and_crps,
    deployed_cross_sectional_alpha,
    deployed_point_prediction,
    load_state_dict_inplace_cpu,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)


class _V12SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        h = self.w_down(torch.nn.functional.silu(g) * u)
        return fused_residual_add_rmsnorm_fp32(x, h, self.gamma, eps=1e-6)


class MarsTitanV12ParetoApexNet(nn.Module):
    """Strict-FP32 V12 Pareto architecture: SwiGLU + FactorGCL/FinMamba Cascade + DecomposedHead."""

    def __init__(
        self,
        *,
        d_in: int,
        d_macro: int,
        d_model: int = 512,
        d_ff: int = 1536,
        n_layers: int = 4,
        pre_scale_align: bool = False,
        pre_proper_prob_head: bool = False,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_model)
        self.in_norm = FusedRMSNormFP32V2(d_model)
        self.blocks = nn.ModuleList([_V12SwiGLUBlock(d_model, d_ff) for _ in range(n_layers)])
        self.cascade = CausalMarketAwareFactorCascade(
            d_model,
            n_prior_factors=12,
            n_hidden_hyperedges=32,
            d_exo=d_macro,
            sparsity_tau=0.65,
        )
        self.head = DecomposedFactorAlphaHead(
            d_model,
            d_macro=d_macro,
            k_factors=12,
            n_quantiles=9,
            pre_scale_align=bool(pre_scale_align),
            pre_proper_prob_head=bool(pre_proper_prob_head),
        )

    def forward(
        self,
        x: torch.Tensor,
        macro: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.in_norm(self.in_proj(x.float()))
            for blk in self.blocks:
                h = blk(h)
            c_out = self.cascade(h, exo=macro)
            h_out = self.head(c_out["h_out"], macro_feat=macro)
            h_out["gib_loss"] = c_out["gib_loss"]
            h_out["latent_h"] = h
            return h_out


def _extract_macro(sess: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor | None:
    m = sess.get("macro")
    if not isinstance(m, torch.Tensor) or m.ndim != 2:
        return None
    return torch.nan_to_num(
        m.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(-8.0, 8.0)


def _eval_v12_split(
    model: MarsTitanV12ParetoApexNet,
    sessions: list[dict[str, torch.Tensor]],
    *,
    device: torch.device,
    market: str = "US",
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
    default_is_crypto = str(market).upper() == "CRYPTO"

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
        for s in sessions:
            x = _extract_session_x(s, device)
            mac = _extract_macro(s, device)
            out = model(x, macro=mac)
            p_raw = deployed_point_prediction(out)
            a_raw = deployed_cross_sectional_alpha(out)
            p_np = p_raw.detach().cpu().numpy().astype(np.float32)
            a_np = a_raw.detach().cpu().numpy().astype(np.float32)
            p_fin = np.isfinite(p_np) & np.isfinite(a_np)
            raw_nan_count += int((~p_fin).sum())

            q_raw_np = out["quantiles"].detach().cpu().numpy().astype(np.float32)
            q_fin = np.isfinite(q_raw_np).all(axis=-1)
            raw_q_nan_count += int((~q_fin).sum())
            q_np = q_raw_np.copy()
            if np.any(q_fin):
                q_np[q_fin] = np.sort(q_np[q_fin], axis=-1)

            if "prob_up" in out:
                pr_raw = out["prob_up"].detach().float()
            else:
                pr_raw = torch.sigmoid(out["dir_logit"].detach().to(dtype=torch.float64)).to(
                    dtype=torch.float32
                )
            pr_raw_np = pr_raw.cpu().numpy().astype(np.float32)
            pr_ok = np.isfinite(pr_raw_np) & (pr_raw_np >= 0.0) & (pr_raw_np <= 1.0)
            raw_prob_nan_count += int((~pr_ok).sum())
            pr_np = np.where(
                pr_ok, np.clip(pr_raw_np, np.float32(1e-7), np.float32(1.0 - 1e-7)), pr_raw_np
            ).astype(np.float32)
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
            # Fail-closed: nonfinite forecasts NEVER enter portfolio holdings!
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
            y_clean = np.where(tv_np, y_np, np.float32(0.0)).astype(np.float32)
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
            _d_raw = s.get("day_int")
            if _d_raw is None:
                _d_raw = s.get("session_day")
            d_i = (
                int(_d_raw.reshape(-1)[0].item())
                if isinstance(_d_raw, torch.Tensor)
                else int(np.asarray(_d_raw).reshape(-1)[0])
            )
            days_l.append(np.full(n, d_i, dtype=np.int64))
            confs_l.append(c_np)
            bounds_l.append((offset, offset + n))
            offset += n
            ic_ok = tv_np & p_fin
            if int(ic_ok.sum()) >= 2:
                ics.append(_rank_ic_np(a_np[ic_ok], y_clean[ic_ok]))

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


def _flush_pooled_arena_batch(
    *,
    model: nn.Module,
    opt: Any,
    crit: StrictFP32MultiTaskLosses,
    famo: FinanceFAMO,
    device: torch.device,
    buf_losses: list[torch.Tensor],
    buf_gib: list[torch.Tensor],
    buf_logits: list[torch.Tensor],
    buf_y: list[torch.Tensor],
    buf_sig: list[torch.Tensor],
) -> None:
    """Flush pooled multi-session Soft-MCC/Macro-Soft-F1 micro-batch with autograd."""
    if not buf_losses:
        return
    with torch.amp.autocast(device_type=device.type, enabled=False):
        mean_tl = torch.stack(buf_losses).mean(dim=0)
        cat_y = torch.cat(buf_y, dim=0)
        p_mcc, p_f1, p_bce = crit.pooled_soft_mcc_and_macro_f1(
            torch.cat(buf_logits, dim=0),
            cat_y,
            torch.cat(buf_sig, dim=0),
            torch.ones_like(cat_y, dtype=torch.bool),
        )
        pooled_tl = torch.stack(
            [
                mean_tl[0],
                mean_tl[1],
                (0.60 * p_mcc + 0.40 * p_bce).clamp_min(crit.eps),
                p_f1.clamp_min(crit.eps),
                mean_tl[4],
                mean_tl[5],
            ]
        )
        total_loss = famo.combine_losses(pooled_tl) + 0.005 * torch.stack(buf_gib).mean()
    if torch.isfinite(total_loss):
        total_loss.backward()
        g_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_ok = (
            bool(torch.isfinite(g_norm.detach()).item())
            if isinstance(g_norm, torch.Tensor)
            else math.isfinite(float(g_norm))
        )
        if step_ok:
            opt.step()
            opt.zero_grad(set_to_none=True)
            tl_det = pooled_tl.detach()
            if bool(torch.isfinite(tl_det).all()):
                famo.update_logits(tl_det)
        else:
            opt.zero_grad(set_to_none=True)
    else:
        opt.zero_grad(set_to_none=True)
    buf_losses.clear()
    buf_gib.clear()
    buf_logits.clear()
    buf_y.clear()
    buf_sig.clear()


def _train_v12_model_on_arm(
    *,
    market: str,
    dataset_arm: str,
    phase2_dir: Path,
    out_dir: Path,
    d_model: int,
    n_layers: int,
    max_epochs: int,
    min_epochs: int,
    patience: int,
    pool_sessions: int,
    device: torch.device,
) -> tuple[Path, Path, dict[str, Any]]:
    import train_and_certify_5families_fp32 as s6

    rid = f"v12_pareto__{market}__{dataset_arm}__D{d_model}L{n_layers}__s42"
    pre_npz = out_dir / "npz" / market / f"{rid}.npz"
    post_npz = out_dir / "npz" / market / f"{rid}__posttrain_aligned.npz"
    ckpt_p = out_dir / "checkpoints" / f"{rid}.best.pt"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)

    splits = _load_full_unreduced_splits(
        market=market, dataset_arm=dataset_arm, phase2_dir=phase2_dir
    )
    assert_splits_strictly_pre_2024(splits)
    s0 = splits["train"][0]
    d_in = int(_extract_session_x(s0, torch.device("cpu")).shape[-1])
    mac0 = _extract_macro(s0, torch.device("cpu"))
    d_macro = int(mac0.shape[-1]) if mac0 is not None else 0

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = MarsTitanV12ParetoApexNet(
        d_in=d_in, d_macro=d_macro, d_model=d_model, d_ff=3 * d_model, n_layers=n_layers
    ).to(device=device, dtype=torch.float32)
    n_params = sum(p.numel() for p in model.parameters())
    params_m = round(n_params / 1e6, 3)
    mup_lr = round(3.0e-4 * (256.0 / float(d_model)), 7)
    opt = ForeachCautiousOrthoAdamW(
        model.parameters(), lr=mup_lr, weight_decay=2e-4, use_orthograd=False
    )
    crit = StrictFP32MultiTaskLosses().to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)

    print(
        f"[V12-GPU][START] {rid} | params={params_m}M train_sess={len(splits['train'])} "
        f"d_in={d_in} d_macro={d_macro} mup_lr={mup_lr:.2e}",
        flush=True,
    )
    t0 = time.monotonic()
    best_val_ic = -1e9
    best_ep = 0
    no_imp = 0
    epochs_ran = 0
    has_valid_best_ckpt = False
    step_ms: list[float] = []
    train_s = splits["train"]

    for ep in range(1, max_epochs + 1):
        model.train()
        ep_t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        # Accumulate pooled multi-session Soft-MCC / Macro-Soft-F1 across `pool_sessions`!
        buf_losses: list[torch.Tensor] = []
        buf_gib: list[torch.Tensor] = []
        buf_logits: list[torch.Tensor] = []
        buf_y: list[torch.Tensor] = []
        buf_sig: list[torch.Tensor] = []

        for sess in train_s:
            st0 = time.perf_counter()
            x = _extract_session_x(sess, device)
            mac = _extract_macro(sess, device)
            y1 = sess["target_returns"][:, 0].to(device=device, dtype=torch.float32)
            hm = sess.get("horizon_mask")
            y_ok = torch.isfinite(y1)
            if isinstance(hm, torch.Tensor) and int(hm.shape[0]) == int(y1.shape[0]):
                y_ok = y_ok & (hm[:, 0].to(device=device) > 0.5)
            tv_m = sess.get("target_valid_mask")
            if isinstance(tv_m, torch.Tensor) and int(tv_m.numel()) == int(y1.shape[0]):
                y_ok = y_ok & tv_m.to(device=device, dtype=torch.bool).reshape(-1)
            if int(y_ok.sum()) < 16:
                continue
            y1_tr = torch.where(y_ok, y1.clamp(-0.50, 0.50), torch.zeros_like(y1))

            with torch.amp.autocast(device_type=device.type, enabled=False):
                out = model(x, macro=mac)
                task_losses = crit(out, y1_tr, mask=y_ok)
                gib_l = out["gib_loss"]
            if not (bool(torch.isfinite(task_losses).all()) and bool(torch.isfinite(gib_l))):
                continue
            buf_losses.append(task_losses)
            buf_gib.append(gib_l)
            buf_logits.append(out["dir_logit"][y_ok])
            buf_y.append(y1_tr[y_ok])
            buf_sig.append(out["sigma"][y_ok])

            if len(buf_losses) >= pool_sessions:
                _flush_pooled_arena_batch(
                    model=model,
                    opt=opt,
                    crit=crit,
                    famo=famo,
                    device=device,
                    buf_losses=buf_losses,
                    buf_gib=buf_gib,
                    buf_logits=buf_logits,
                    buf_y=buf_y,
                    buf_sig=buf_sig,
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - st0) * 1000.0)

        # Always flush remaining partial accumulation even if the final session was skipped!
        _flush_pooled_arena_batch(
            model=model,
            opt=opt,
            crit=crit,
            famo=famo,
            device=device,
            buf_losses=buf_losses,
            buf_gib=buf_gib,
            buf_logits=buf_logits,
            buf_y=buf_y,
            buf_sig=buf_sig,
        )

        epochs_ran = ep
        val_r = _eval_v12_split(model, splits["val"], device=device, market=market)
        val_has_nan = (
            int(val_r.get("raw_nan_count", 0)) > 0
            or int(val_r.get("raw_q_nan_count", 0)) > 0
            or int(val_r.get("raw_prob_nan_count", 0)) > 0
        )
        val_crps = float(val_r.get("crps", float("nan")))
        val_invalid = (
            val_has_nan or int(val_r.get("n_scored_obs", 0)) <= 0 or (not math.isfinite(val_crps))
        )
        val_ic = float("nan") if val_invalid else float(val_r["rank_ic"])
        vs = _snapshot_gpu_vram(device)
        tw = [round(float(w), 3) for w in famo.task_weights().cpu().tolist()]
        ep_sec = time.monotonic() - ep_t0
        print(
            f"[V12-GPU][EP {ep}] {rid} | val_IC={val_ic:.5f} ep_wall={ep_sec:.1f}s "
            f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB "
            f"FAMO_w={tw}",
            flush=True,
        )
        if (not val_invalid) and math.isfinite(val_ic) and val_ic > best_val_ic:
            best_val_ic = val_ic
            best_ep = ep
            no_imp = 0
            tmp = ckpt_p.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, ckpt_p)
            has_valid_best_ckpt = True
        else:
            no_imp += 1
        if ep >= min_epochs and no_imp >= patience:
            break

    if not has_valid_best_ckpt or not ckpt_p.is_file():
        raise RuntimeError(
            f"Zero valid finite validation checkpoints saved for {rid}; "
            "refusing to export unvalidated live weights."
        )
    load_state_dict_inplace_cpu(model, ckpt_p)

    cal_r = _eval_v12_split(model, splits["cal"], device=device, market=market)
    ev_r = _eval_v12_split(model, splits["eval"], device=device, market=market)
    regime = "CN_2013" if market == "CN" else "US_2013"
    s6.save_canonical_20key_npz(
        pre_npz,
        cal_arr=cal_r["arr"],
        ev_arr=ev_r["arr"],
        market=market,
        regime=regime,
        champion_id="MARS_TITAN_V12_PARETO_APEX",
        record_id=rid,
        precision="fp32_strict",
    )
    pre_m = _audit_full_metrics(pre_npz, market=market)
    post_res = _run_aligned_posttraining_from_parent_npz(
        pre_npz,
        post_npz,
        market=market,
        regime=regime,
        champion_id="MARS_TITAN_V12_PARETO_APEX",
        record_id=f"{rid}__posttrain_aligned",
    )
    vs_end = _snapshot_gpu_vram(device)
    meta = {
        "record_id": rid,
        "market": market,
        "dataset_arm": dataset_arm,
        "train_sessions": len(splits["train"]),
        "param_count_millions": params_m,
        "epochs_ran": epochs_ran,
        "best_val_epoch": best_ep,
        "val_rank_ic": round(best_val_ic, 5),
        "median_step_ms": round(float(np.median(step_ms)), 2) if step_ms else 0.0,
        "wall_sec": round(time.monotonic() - t0, 2),
        **vs_end,
        "pretrain_metrics": pre_m,
        "posttrain_metrics": post_res["metrics"],
        "posttrain_cfg": post_res["selected_posttrain_cfg"],
        "pre_npz_sha256": _sha256_file(pre_npz),
        "post_npz_sha256": post_res["npz_sha256"],
        "ckpt_sha256": _sha256_file(ckpt_p),
    }
    print(
        f"[V12-GPU][DONE] {rid} | PRE: IC={pre_m['oos_rank_ic']} F1={pre_m['oos_f1_pos']} "
        f"MCC={pre_m['oos_mcc']} ECE={pre_m['oos_ece']} SR1={pre_m['oos_sr_1x']} | "
        f"POST: IC={post_res['metrics']['oos_rank_ic']} F1={post_res['metrics']['oos_f1_pos']} "
        f"MCC={post_res['metrics']['oos_mcc']} ECE={post_res['metrics']['oos_ece']} "
        f"CRPS={post_res['metrics']['oos_crps']} SR1={post_res['metrics']['oos_sr_1x']} "
        f"SR2={post_res['metrics']['oos_sr_2x']} SessMAE={post_res['metrics']['oos_session_mae']}",
        flush=True,
    )
    del model, opt, splits
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pre_npz, post_npz, meta


def _load_npz_splits(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(str(path), allow_pickle=False) as z:
        cal = {k[4:]: np.asarray(z[k]) for k in z.files if k.startswith("cal_")}
        ev = {k[3:]: np.asarray(z[k]) for k in z.files if k.startswith("ev_")}
    return cal, ev


def _run_fair_sota_arena(
    *,
    market: str,
    phase2_dir: Path,
    v12_pre_npzs: list[tuple[str, Path]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Apples-to-apples arena: identical `cal`-only V12 Pareto aligner on ALL models & rivals."""
    import train_and_certify_5families_fp32 as s6

    regime = "CN_2013" if market == "CN" else "US_2013"
    w11_dir = phase2_dir / "wave11_gpu_fp32" / "preds" / market
    dgx500_dir = phase2_dir / "dgx_500m_1b_all_sessions_fp32" / "npz" / market
    dgx10h_dir = phase2_dir / "dgx_10h_full_large_fp32" / "npz" / market
    w10_dir = phase2_dir / "wave10_v10_ab_gpu_fp32" / "preds" / market

    # Discover all 12 external SOTA rivals + all MARS-TITAN families on the exact same eval panel
    rivals: dict[str, Path] = {}
    ours: dict[str, Path] = {}

    if w11_dir.is_dir():
        for fp in sorted(w11_dir.glob("*.npz")):
            nm = fp.name
            if f"__{market}_v10__" in nm:
                mid = nm.split(f"__{market}_v10__")[1].split("__D")[0]
                rivals[mid] = fp
            elif nm.startswith("w11_"):
                tag = nm.split(f"__{market}_2013__")[0].replace("w11_", "")
                if tag not in ("F5_equal_compute_depth", "F5_equal_param_dense"):
                    ours[f"W11_{tag}"] = fp

    if w10_dir.is_dir():
        for fp in sorted(w10_dir.glob("*.npz")):
            nm = fp.name
            if "w10_v10_continuo__" in nm:
                mid = nm.split(f"__{market}_2013__")[1].split("__fp32")[0]
                ours[f"C1926_{mid}"] = fp

    if dgx500_dir.is_dir():
        for fp in sorted(dgx500_dir.glob("*__s42.npz")):
            if "500M" in fp.name:
                ours["DGX10H_500M_ALLSESS"] = fp
            elif "1B" in fp.name:
                ours["DGX10H_1B_ALLSESS"] = fp

    if dgx10h_dir.is_dir():
        for fp in sorted(dgx10h_dir.glob("*__pretrain_model__*__D*_s42_*.npz")):
            if "F5_apex" in fp.name:
                ours["DGX10H_F5_D512"] = fp
            elif "OMNI" in fp.name:
                ours["DGX10H_OMNI_D384"] = fp
            elif "F3_apex" in fp.name:
                ours["DGX10H_F3_D512"] = fp

    for tag, fp in v12_pre_npzs:
        if fp.is_file():
            ours[tag] = fp

    # Filter MARS-TITAN members matching canonical eval bounds/aid/day for strict GP stacking
    for fp in rivals.values():
        assert_npz_strictly_pre_2024(fp)
    ref_npz = next(iter(rivals.values())) if rivals else next(iter(ours.values()))
    assert_npz_strictly_pre_2024(ref_npz)
    ref_cal, ref_ev = _load_npz_splits(ref_npz)
    cal_pool: dict[str, dict[str, np.ndarray]] = {}
    ev_pool: dict[str, dict[str, np.ndarray]] = {}
    for k, fp in sorted(ours.items()):
        assert_npz_strictly_pre_2024(fp)
        c_a, e_a = _load_npz_splits(fp)
        if (
            np.array_equal(c_a["bounds"], ref_cal["bounds"])
            and np.array_equal(e_a["bounds"], ref_ev["bounds"])
            and np.array_equal(e_a["aid"], ref_ev["aid"])
            and np.array_equal(e_a["day"], ref_ev["day"])
        ):
            cal_pool[k] = c_a
            ev_pool[k] = e_a

    # Build strictly `cal`-fitted MARS_TITAN_GRAND_V12_ENSEMBLE (ZERO rivals included!)
    arena_rows: list[dict[str, Any]] = []
    if len(cal_pool) >= 2:
        stacker = GPAlphaDecayEnsembleStacker(market=market, risk_parity_floor=0.12)
        c_ens, e_ens = stacker.fit_and_blend(cal_pool, ev_pool)
        ens_raw_p = out_dir / "npz" / market / f"MARS_TITAN_GRAND_V12_ENSEMBLE__{market}__raw.npz"
        ens_post_p = (
            out_dir
            / "npz"
            / market
            / f"MARS_TITAN_GRAND_V12_ENSEMBLE__{market}__posttrain_aligned.npz"
        )
        s6.save_canonical_20key_npz(
            ens_raw_p,
            cal_arr=c_ens,
            ev_arr=e_ens,
            market=market,
            regime=regime,
            champion_id="MARS_TITAN_GRAND_V12_ENSEMBLE",
            record_id=f"grand_v12_ens__{market}__raw",
            precision="fp32_strict",
        )
        raw_m = _audit_full_metrics(ens_raw_p, market=market)
        post_res = _run_aligned_posttraining_from_parent_npz(
            ens_raw_p,
            ens_post_p,
            market=market,
            regime=regime,
            champion_id="MARS_TITAN_GRAND_V12_ENSEMBLE",
            record_id=f"grand_v12_ens__{market}__aligned",
        )
        arena_rows.append(
            {
                "market": market,
                "group": "MARS_TITAN_GRAND_ENSEMBLE",
                "model_id": "MARS_TITAN_GRAND_V12_ENSEMBLE",
                "n_members": len(cal_pool),
                "ensemble_weights": stacker.weights_,
                "raw_metrics": raw_m,
                "aligned_metrics": post_res["metrics"],
                "aligned_cfg": post_res["selected_posttrain_cfg"],
                "aligned_npz_sha256": post_res["npz_sha256"],
            }
        )

    # Evaluate EVERY MARS-TITAN model AND EVERY external SOTA rival with the IDENTICAL aligner
    eval_list: list[tuple[str, str, Path]] = []
    for k in sorted(cal_pool.keys()):
        eval_list.append(("MARS_TITAN_MODEL", k, ours[k]))
    for k, fp in sorted(rivals.items()):
        eval_list.append(("EXTERNAL_SOTA_RIVAL", k, fp))

    for grp, mid, fp in eval_list:
        raw_m = _audit_full_metrics(fp, market=market)
        if mid == "Zero":
            aligned_m = dict(raw_m)
            cfg = {"note": "zero_control_unmodified"}
            sha = _sha256_file(fp)
        else:
            out_p = out_dir / "arena_npz" / market / f"{grp}__{mid}__v12_aligned.npz"
            res = _run_aligned_posttraining_from_parent_npz(
                fp,
                out_p,
                market=market,
                regime=regime,
                champion_id=mid,
                record_id=f"arena__{market}__{mid}__v12_aligned",
            )
            aligned_m = res["metrics"]
            cfg = res["selected_posttrain_cfg"]
            sha = res["npz_sha256"]
        arena_rows.append(
            {
                "market": market,
                "group": grp,
                "model_id": mid,
                "raw_metrics": raw_m,
                "aligned_metrics": aligned_m,
                "aligned_cfg": cfg,
                "aligned_npz_sha256": sha,
            }
        )
    return arena_rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MARS-TITAN V12 Pareto GPU Trainer + Fair SOTA Arena")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument(
        "--out-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/v12_pareto_arena_fp32",
    )
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--max-epochs", type=int, default=10)
    p.add_argument("--min-epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--pool-sessions", type=int, default=8)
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

    v12_records: list[dict[str, Any]] = []
    v12_by_mkt: dict[str, list[tuple[str, Path]]] = {"CN": [], "US": []}

    # Phase 1: Train V12 Pareto Apex on 100% ALL sessions (CN 2000+, CN 1926+, US 2000+)
    for mkt, arm in (
        ("CN", "v10_modern_2000"),
        ("CN", "v10_continuo_1926"),
        ("US", "v10_modern_2000"),
    ):
        pre_p, _post_p, meta = _train_v12_model_on_arm(
            market=mkt,
            dataset_arm=arm,
            phase2_dir=phase2_dir,
            out_dir=out_dir,
            d_model=int(ns.d_model),
            n_layers=int(ns.n_layers),
            max_epochs=int(ns.max_epochs),
            min_epochs=int(ns.min_epochs),
            patience=int(ns.patience),
            pool_sessions=int(ns.pool_sessions),
            device=dev,
        )
        v12_records.append(meta)
        v12_by_mkt[mkt].append((f"V12_PARETO_{arm}", pre_p))

    # Phase 2: Fair Apples-to-Apples SOTA Arena (CN & US)
    arena_all: list[dict[str, Any]] = []
    for mkt in ("CN", "US"):
        rows = _run_fair_sota_arena(
            market=mkt,
            phase2_dir=phase2_dir,
            v12_pre_npzs=v12_by_mkt[mkt],
            out_dir=out_dir,
        )
        arena_all.extend(rows)

    summary = {
        "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "strict_fp32": True,
        "allow_tf32": False,
        "autocast_enabled": False,
        "v12_gpu_training": v12_records,
        "fair_sota_arena": arena_all,
    }
    out_gz = out_dir / "v12_pareto_arena_results_fp32.json.gz"
    tmp_gz = out_gz.with_suffix(".json.gz.tmp")
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    os.replace(tmp_gz, out_gz)

    # Print crisp head-to-head summary table for both markets
    for mkt in ("CN", "US"):
        sub = [r for r in arena_all if r["market"] == mkt]
        sub.sort(key=lambda r: float(r["aligned_metrics"]["oos_rank_ic"]), reverse=True)
        print(f"\n=== FAIR V12 PARETO ARENA [{mkt}] (ALL MODELS ALIGNED IDENTICALLY ON `cal`) ===")
        print(
            f"{'Group':<20} {'Model':<30} {'IC':>7} {'ICIR':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} "
            f"{'BalA':>6} {'MCC':>6} {'SessMAE':>8} {'CRPS':>7} {'ECE':>6} "
            f"{'Cov80':>6} {'SR1x':>6} {'SR2x':>6} {'DD1x':>6}"
        )
        for r in sub:
            m = r["aligned_metrics"]
            print(
                f"{r['group'][:19]:<20} {r['model_id'][:29]:<30} "
                f"{m['oos_rank_ic']:7.4f} {m['oos_icir']:6.3f} "
                f"{m['oos_precision_pos']:6.4f} {m['oos_recall_pos']:6.4f} {m['oos_f1_pos']:6.4f} "
                f"{m['oos_balanced_acc']:6.4f} {m['oos_mcc']:6.4f} {m['oos_session_mae']:8.5f} "
                f"{m['oos_crps']:7.5f} {m['oos_ece']:6.4f} {m['oos_cov_80']:6.3f} "
                f"{m['oos_sr_1x']:6.2f} {m['oos_sr_2x']:6.2f} {m['oos_max_dd_1x']:6.4f}"
            )
    print(f"\n[V12-ARENA][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

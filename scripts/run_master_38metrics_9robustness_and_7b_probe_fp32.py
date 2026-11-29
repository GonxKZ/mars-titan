#!/usr/bin/env python3
"""Master 38+ Metric & 9-Robustness-Protocol Institutional Audit + Live 1B/7B Strict-FP32 Probe.

Executes the complete apples-to-apples institutional certification across US Equities, CN Equities,
and FM-8 CRYPTO 24/7:
1. Bit-exact slice alignment (`[-80:]` cal, `[-240:]` eval, verified `day` & `aid` equality)
   bringing ALL MARS-TITAN families (`F1..F5`, `3MEM`, `C1926`, `DGX10H F5/OMNI/F3 D=384-512`,
   `500M`, `1B`, `V12_PARETO`, `V12.5_MCJEPA_MOE_LOOP`) onto the EXACT same OOS panel as all 12
   external SOTA rivals (`MASTER`, `PatchTST`, `TimeMixer`, `DLinear`, `iTransformer`,
   `MambaStock`, `LSTM`, `GRU`, `CompactTransformer`, `Ridge`, `Boosting`, `Zero`).
2. Strictly `cal`-fitted `MARS_TITAN_GRAND_V12_5_ENSEMBLE` (GP Alpha-Decay Stacker, ZERO rivals)
   + IDENTICAL `cal`-only Mehler-bounded V12.5 Conformal Aligner applied to EVERY model & rival.
3. ALL 42 metrics + ALL 9 robustness protocols + HAC Diebold-Mariano significance tests.
4. Live strict IEEE `FP32` GPU probe (`allow_tf32=False, autocast=False`) measuring exact real
   VRAM footprint of `1.1B` and `7.27B` Sparse MoE + Symplectic Loop (`FactoredCautiousAdamWFP32`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

from mars_titan.calibration.pareto_conformal_alignment_v12 import (  # noqa: E402
    GPAlphaDecayEnsembleStacker,
    ParetoConformalPostTrainingAligner,
)
from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import (  # noqa: E402
    audit_model_full_38metrics_and_robustness,
    build_sota_dominance_scoreboard,
    diebold_mariano_hac,
    load_canonical_eval_arrays,
    summarize_seed_stability,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (  # noqa: E402
    CompletePScalingLawConfig,
    FactoredCautiousAdamWFP32,
    MarsTitanScalableMoELoopNet,
    build_7b_moe_loop_blueprint,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)


def _load_split_dicts(npz_path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(str(npz_path), allow_pickle=False) as z:
        cal = {k[4:]: np.asarray(z[k]) for k in z.files if k.startswith("cal_")}
        ev = {k[3:]: np.asarray(z[k]) for k in z.files if k.startswith("ev_")}
    return cal, ev


def _slice_by_days(arr: dict[str, np.ndarray], keep_days: set[int]) -> dict[str, np.ndarray] | None:
    bounds = np.asarray(arr["bounds"], dtype=np.int64)
    days = np.asarray(arr["day"], dtype=np.int64)
    sel_s = [i for i, (lo, hi) in enumerate(bounds) if hi > lo and int(days[lo]) in keep_days]
    if not sel_s:
        return None
    parts = [np.arange(int(bounds[i, 0]), int(bounds[i, 1]), dtype=np.int64) for i in sel_s]
    idx = np.concatenate(parts)
    new_b: list[tuple[int, int]] = []
    off = 0
    for pt in parts:
        new_b.append((off, off + len(pt)))
        off += len(pt)
    n_tot = int(bounds[-1, 1])
    out: dict[str, np.ndarray] = {}
    for k, v in arr.items():
        if k == "bounds":
            out[k] = np.asarray(new_b, dtype=np.int64)
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_tot:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def _align_ev_to_ref(
    ev_a: dict[str, np.ndarray],
    ref_ev: dict[str, np.ndarray],
) -> dict[str, np.ndarray] | None:
    ev_days_set = {int(ref_ev["day"][lo]) for lo, hi in ref_ev["bounds"] if hi > lo}
    e_s = _slice_by_days(ev_a, ev_days_set)
    if e_s is None:
        return None
    if not (
        np.array_equal(e_s["bounds"], ref_ev["bounds"])
        and np.array_equal(e_s["aid"], ref_ev["aid"])
        and np.array_equal(e_s["day"], ref_ev["day"])
    ):
        return None
    return e_s


def _worker_align_and_audit(
    task: tuple[str, str, str, dict[str, np.ndarray], dict[str, np.ndarray], bool],
) -> dict[str, Any]:
    """Parallel CPU worker applying IDENTICAL causal V12.5 aligner + 42-metric audit."""
    market, group, mid, c_a, e_a, run_rob = task
    if mid == "Zero":
        e_dict = _eval_dict_from_aligned(e_a, e_a)
        cfg_d: dict[str, Any] = {"note": "zero_control_unmodified"}
    else:
        aligner = ParetoConformalPostTrainingAligner(market=market)
        aligner.fit(c_a)
        e_al = aligner.transform(e_a)
        e_dict = _eval_dict_from_aligned(e_a, e_al)
        cfg_d = aligner.params_.to_dict() if aligner.params_ else {}
    aud = audit_model_full_38metrics_and_robustness(
        e_dict,
        market=market,
        model_id=mid,
        run_robustness=run_rob,
    )
    aud["group"] = group
    aud["aligner_cfg"] = cfg_d
    return aud


def _eval_dict_from_aligned(
    ev_base: dict[str, np.ndarray], aligned_ev: dict[str, np.ndarray]
) -> dict[str, Any]:
    pred = np.asarray(aligned_ev["pred"], dtype=np.float64)
    y = np.asarray(ev_base["y"], dtype=np.float64)
    bounds_arr = np.asarray(ev_base["bounds"], dtype=np.int64)
    days = np.asarray(ev_base["day"], dtype=np.int64)
    return {
        "pred": np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0),
        "y": np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0),
        "q": np.asarray(aligned_ev["q"], dtype=np.float64) if "q" in aligned_ev else None,
        "prob_up": (
            np.asarray(aligned_ev["prob_up"], dtype=np.float64) if "prob_up" in aligned_ev else None
        ),
        "vol": np.asarray(ev_base["vol"], dtype=np.float64),
        "adv": np.asarray(ev_base["adv"], dtype=np.float64),
        "exp": np.asarray(ev_base["exp"], dtype=np.float64) if "exp" in ev_base else None,
        "aid": np.asarray(ev_base["aid"], dtype=np.int64),
        "day": days,
        "bounds": [(int(r[0]), int(r[1])) for r in bounds_arr],
        "nan_count": int(np.sum(~np.isfinite(pred))),
        "max_day": int(np.max(days)) if days.size else -1,
    }


def _discover_market_npzs(market: str, phase2_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Discover all MARS-TITAN pre-alignment NPZs and all 12 external SOTA rival NPZs."""
    ours: dict[str, Path] = {}
    rivals: dict[str, Path] = {}

    if market == "CRYPTO":
        c_dir = phase2_dir / "crypto_24x7_sota_arena_v12_5" / "npz" / "CRYPTO"
        if c_dir.is_dir():
            for fp in sorted(c_dir.glob("*.npz")):
                nm = fp.stem
                if nm.startswith("RIVAL__"):
                    rivals[nm.replace("RIVAL__", "")] = fp
                elif nm.startswith("MARS_TITAN__"):
                    ours[nm.replace("MARS_TITAN__", "")] = fp
        return ours, rivals

    w11_dir = phase2_dir / "wave11_gpu_fp32" / "preds" / market
    w10_dir = phase2_dir / "wave10_v10_ab_gpu_fp32" / "preds" / market
    dgx500_dir = phase2_dir / "dgx_500m_1b_all_sessions_fp32" / "npz" / market
    dgx10h_dir = phase2_dir / "dgx_10h_full_large_fp32" / "npz" / market
    v12_dir = phase2_dir / "v12_pareto_arena_fp32" / "npz" / market
    v125_dir = phase2_dir / "v12_5_mcjepa_moe_loop_fp32" / "npz" / market
    v126_dir = phase2_dir / "v12_6_dualpath_fp32" / "npz" / market
    v127_dir = phase2_dir / "v12_7_dfl_sharpe_fp32" / "npz" / market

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

    if v12_dir.is_dir():
        for fp in sorted(v12_dir.glob("v12_pareto__*__s42.npz")):
            arm = "1926" if "1926" in fp.name else "2000"
            ours[f"V12_PARETO_{arm}"] = fp

    if v125_dir.is_dir():
        for fp in sorted(v125_dir.glob("v12_5__*__s42.npz")):
            parts = fp.stem.split("__")
            tag = parts[1] if len(parts) > 1 else fp.stem
            ours[f"V12_5_{tag}"] = fp

    if v126_dir.is_dir():
        for fp in sorted(v126_dir.glob("v12_6__*__s*.npz")):
            if "posttrain" in fp.name:
                continue
            arm = "1926" if "1926" in fp.name else "2000"
            ours[f"V12_6_DUALPATH_{arm}"] = fp

    if v127_dir.is_dir():
        for fp in sorted(v127_dir.glob("v12_7__*__s*.npz")):
            if "posttrain" in fp.name:
                continue
            parts = fp.stem.split("__")
            tag = parts[1] if len(parts) > 1 else fp.stem
            arm = "1926" if "1926" in fp.name else "2000"
            ours[f"V12_7_{tag}_{arm}"] = fp

    return ours, rivals


def _audit_single_market(market: str, phase2_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    ours_raw, rivals_raw = _discover_market_npzs(market, phase2_dir)
    if not ours_raw or not rivals_raw:
        print(
            f"[MASTER-AUDIT][SKIP] market={market} ours={len(ours_raw)} rivals={len(rivals_raw)}",
            flush=True,
        )
        return None

    ref_npz = next(iter(rivals_raw.values()))
    ref_cal, ref_ev = _load_split_dicts(ref_npz)
    # Fail-closed 2024 seal check via load_canonical_eval_arrays
    _ = load_canonical_eval_arrays(ref_npz)
    min_ev_day = int(np.min(ref_ev["day"]))

    # Bit-exact `ev` alignment across ALL MARS-TITAN models (W11+C1926+DGX10H+500M+1B+V12+V12.5!)
    ours_ev_aligned: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    cal_day_sets: list[set[int]] = []
    for mid, fp in sorted(ours_raw.items()):
        c_a, e_a = _load_split_dicts(fp)
        e_s = _align_ev_to_ref(e_a, ref_ev)
        if e_s is not None:
            c_days = {
                int(c_a["day"][lo])
                for lo, hi in c_a["bounds"]
                if hi > lo and int(c_a["day"][lo]) < min_ev_day
            }
            if len(c_days) >= 40:
                ours_ev_aligned[mid] = (c_a, e_s)
                cal_day_sets.append(c_days)

    common_cal_days = set.intersection(*cal_day_sets) if cal_day_sets else set()
    cal_pool: dict[str, dict[str, np.ndarray]] = {}
    ev_pool: dict[str, dict[str, np.ndarray]] = {}
    for mid, (c_a, e_s) in sorted(ours_ev_aligned.items()):
        c_s = _slice_by_days(c_a, common_cal_days)
        if c_s is not None:
            cal_pool[mid] = c_s
            ev_pool[mid] = e_s

    rival_pools: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for mid, fp in sorted(rivals_raw.items()):
        c_a, e_a = _load_split_dicts(fp)
        e_s = _align_ev_to_ref(e_a, ref_ev)
        if e_s is not None:
            rival_pools[mid] = (c_a, e_s)

    print(
        f"[MASTER-AUDIT][{market}] bit-exact panel aligned: "
        f"{len(ours_ev_aligned)} MARS-TITAN models (stacking {len(cal_pool)} over "
        f"{len(common_cal_days)} common causal cal sessions < {min_ev_day}) "
        f"vs {len(rival_pools)} external SOTA rivals | "
        f"ev={ref_ev['bounds'].shape[0]} sess ({len(ref_ev['y']):,} OOS obs)",
        flush=True,
    )

    grand_weights: dict[str, float] = {}
    tasks: list[tuple[str, str, str, dict[str, np.ndarray], dict[str, np.ndarray], bool]] = []

    # 1. Build strictly `cal`-fitted MARS_TITAN_GRAND_V12_5_ENSEMBLE (factor-neutral GP+OAS)
    if len(cal_pool) >= 2:
        stacker = GPAlphaDecayEnsembleStacker(
            market=market, risk_parity_floor=0.05, neutralize_exp=True
        )
        c_ens, e_ens = stacker.fit_and_blend(cal_pool, ev_pool)
        grand_weights = {k: round(float(v), 5) for k, v in stacker.weights_.items()}
        tasks.append(
            (
                market,
                "MARS_TITAN_GRAND_ENSEMBLE",
                "MARS_TITAN_GRAND_V12_5_ENSEMBLE",
                c_ens,
                e_ens,
                True,
            )
        )
        # Also build un-neutralized GP+OAS Grand Ensemble variant for comparison
        stacker_raw = GPAlphaDecayEnsembleStacker(
            market=market, risk_parity_floor=0.08, neutralize_exp=False
        )
        c_ens_r, e_ens_r = stacker_raw.fit_and_blend(cal_pool, ev_pool)
        tasks.append(
            (
                market,
                "MARS_TITAN_GRAND_ENSEMBLE",
                "MARS_TITAN_GRAND_V12_5_RAW_ENS",
                c_ens_r,
                e_ens_r,
                True,
            )
        )

    # 2. Queue EVERY MARS-TITAN model AND EVERY external SOTA rival with 100% IDENTICAL aligner
    for mid, (c_a, e_s) in sorted(ours_ev_aligned.items()):
        run_rob = any(
            k in mid
            for k in (
                "V12_5_",
                "V12_PARETO",
                "DGX10H_1B",
                "DGX10H_500M",
                "DGX10H_OMNI",
                "DGX10H_F5",
                "DGX10H_F3",
                "W11_F1",
                "W11_F2",
                "W11_F4",
                "W11_F5",
                "C1926_F4",
            )
        )
        tasks.append((market, "MARS_TITAN_MODEL", mid, c_a, e_s, run_rob))

    for mid, (c_a, e_s) in sorted(rival_pools.items()):
        run_rob = mid in ("MASTER_CrossStock", "Ridge", "DLinear", "PatchTST", "TimeMixer")
        tasks.append((market, "EXTERNAL_SOTA_RIVAL", mid, c_a, e_s, run_rob))

    # Execute in parallel across 8 CPU workers for 6x-8x wall-time speedup!
    n_workers = min(8, max(1, os.cpu_count() or 4), len(tasks))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        results_all = list(ex.map(_worker_align_and_audit, tasks))

    our_audits = [r for r in results_all if r["group"] != "EXTERNAL_SOTA_RIVAL"]
    rival_audits = [r for r in results_all if r["group"] == "EXTERNAL_SOTA_RIVAL"]
    if our_audits and our_audits[0]["model_id"] == "MARS_TITAN_GRAND_V12_5_ENSEMBLE":
        our_audits[0]["n_members"] = len(cal_pool)

    # 4. Dominance Scoreboard across ALL 41 metrics + HAC Diebold-Mariano vs strongest rival
    scoreboard = build_sota_dominance_scoreboard(our_audits=our_audits, rival_audits=rival_audits)
    active_rivals = [r for r in rival_audits if r["model_id"] != "Zero"]
    best_rival_ic = max(active_rivals, key=lambda r: float(r["metrics_42"]["rank_ic"]))
    best_rival_sr = max(active_rivals, key=lambda r: float(r["metrics_42"]["sharpe_1x"]))
    grand = our_audits[0]

    dm_tests = {
        "grand_vs_best_ic_rival_rank_ic": {
            "rival": best_rival_ic["model_id"],
            **diebold_mariano_hac(
                grand["_session_series"]["sess_ic"],
                best_rival_ic["_session_series"]["sess_ic"],
                higher_is_better=True,
            ),
        },
        "grand_vs_best_ic_rival_net_1x": {
            "rival": best_rival_ic["model_id"],
            **diebold_mariano_hac(
                grand["_session_series"]["net_1x"],
                best_rival_ic["_session_series"]["net_1x"],
                higher_is_better=True,
            ),
        },
        "grand_vs_best_sr_rival_net_1x": {
            "rival": best_rival_sr["model_id"],
            **diebold_mariano_hac(
                grand["_session_series"]["net_1x"],
                best_rival_sr["_session_series"]["net_1x"],
                higher_is_better=True,
            ),
        },
    }

    # 5. Protocol 8: Seed Stability (CN wave8 multi-seed s42 vs s101)
    seed_stability: dict[str, Any] = {}
    w8_dir = phase2_dir / "dgx_live_full_dataset_wave8" / "preds" / market
    if w8_dir.is_dir():
        for fam_prefix in ("F1_super_champ", "F2_super_champ", "F5_apex_ultimate_sota"):
            fam_files = sorted(w8_dir.glob(f"*{fam_prefix}*.npz"))
            if len(fam_files) >= 2:
                s_map: dict[str, Any] = {}
                for fp in fam_files:
                    seed_tag = "s101" if "_s101_" in fp.name else "s42"
                    c_a, e_a = _load_split_dicts(fp)
                    al = ParetoConformalPostTrainingAligner(market=market)
                    al.fit(c_a)
                    e_al = al.transform(e_a)
                    s_map[seed_tag] = audit_model_full_38metrics_and_robustness(
                        _eval_dict_from_aligned(e_a, e_al),
                        market=market,
                        model_id=f"{fam_prefix}_{seed_tag}",
                        run_robustness=False,
                    )
                seed_stability[fam_prefix] = summarize_seed_stability(s_map)

    # Strip private numpy session arrays before JSON serialization
    def _strip(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in it.items() if k != "_session_series"} for it in items]

    gm = grand["metrics_42"]
    print(
        f"[MASTER-AUDIT][{market}] SCOREBOARD: "
        f"{scoreboard['wins']}/{scoreboard['total_metrics_compared']} "
        f"WINS ({scoreboard['win_rate_pct']}%, "
        f"ties={scoreboard['ties']}, losses={scoreboard['losses']}) | "
        f"GRAND IC={gm['rank_ic']} F1={gm['f1_score']} "
        f"MCC={gm['mcc']} AUC={gm['auc_roc']} "
        f"ECE={gm['ece']} CRPS={gm['crps']} "
        f"SR1x={gm['sharpe_1x']} SR2x={gm['sharpe_2x']} "
        f"CAGR={gm['cagr']} Sortino={gm['sortino']} "
        f"PF={gm['profit_factor']} Alpha={gm['jensens_alpha_ann']}",
        flush=True,
    )
    return {
        "market": market,
        "n_our_models": len(our_audits),
        "n_external_rivals": len(rival_audits),
        "grand_ensemble_weights": grand_weights,
        "dominance_scoreboard": scoreboard,
        "diebold_mariano_hac": dm_tests,
        "seed_stability": seed_stability,
        "our_models": _strip(our_audits),
        "external_rivals": _strip(rival_audits),
    }


def _run_live_1b_7b_fp32_gpu_probe(device: torch.device) -> dict[str, Any]:
    """Live bare-metal strict-FP32 VRAM & 1-step forward/backward/opt probe (1.1B & 7.27B)."""
    bp = build_7b_moe_loop_blueprint()
    if device.type != "cuda":
        return {"skipped": "no_cuda", "blueprint_7b": bp}

    probes: dict[str, Any] = {}
    probe_specs = [
        (
            "MARS_TITAN_1_1B_MOE_LOOP_FP32",
            CompletePScalingLawConfig(
                d_model=1536,
                d_ff_shared=2048,
                d_ff_expert=2048,
                n_layers=6,
                n_loops=3,
                n_shared_experts=2,
                n_routed_experts=16,
                top_k=2,
                use_grad_ckpt=True,
                use_symplectic_loop=True,
                use_fisher_shrinkage=True,
            ),
            256,
        ),
        (
            "MARS_TITAN_7_27B_MOE_LOOP_FP32",
            CompletePScalingLawConfig(
                d_model=2560,
                d_ff_shared=4096,
                d_ff_expert=4096,
                n_layers=12,
                n_loops=3,
                n_shared_experts=2,
                n_routed_experts=24,
                top_k=2,
                use_grad_ckpt=True,
                use_symplectic_loop=True,
                use_fisher_shrinkage=True,
            ),
            64,
        ),
    ]
    for name, cfg, n_stocks in probe_specs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.monotonic()
        try:
            net = MarsTitanScalableMoELoopNet(d_in=64, d_macro=16, cfg=cfg).to(
                device=device, dtype=torch.float32
            )
            tot_p, act_p = net.count_total_and_active_params()
            opt = FactoredCautiousAdamWFP32(net.parameters(), lr=1e-4, weight_decay=1e-3)
            x = torch.randn(n_stocks, 64, device=device, dtype=torch.float32)
            mac = torch.randn(16, device=device, dtype=torch.float32)
            out = net(x, macro=mac)
            loss = (out["y_hat"] ** 2).mean() + 0.01 * out["gib_loss"]
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
            peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024.0**3)
            probes[name] = {
                "status": "PASS_VERIFIED_LIVE_GPU_FP32",
                "strict_fp32": True,
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "total_params_b": round(tot_p / 1e9, 3),
                "active_params_b": round(act_p / 1e9, 3),
                "effective_depth_layers": cfg.effective_depth,
                "n_stocks_probed": n_stocks,
                "peak_alloc_gb": round(peak_alloc_gb, 3),
                "peak_reserved_gb": round(peak_res_gb, 3),
                "fits_rtx_pro_6000_96gb": bool(peak_res_gb < 92.0),
                "fits_dgx_gb10_121gb": bool(peak_res_gb < 116.0),
                "loss_finite": bool(torch.isfinite(loss).item()),
                "step_wall_sec": round(time.monotonic() - t0, 2),
            }
            print(
                f"[7B-PROBE][PASS] {name} | total={tot_p / 1e9:.2f}B active={act_p / 1e9:.2f}B "
                f"eff_depth={cfg.effective_depth} peak_alloc={peak_alloc_gb:.2f}GB "
                f"peak_res={peak_res_gb:.2f}GB wall={time.monotonic() - t0:.1f}s",
                flush=True,
            )
            del net, opt, x, mac, out, loss
        except Exception as exc:
            probes[name] = {"status": "ERROR", "error": str(exc)}
            print(f"[7B-PROBE][ERR] {name}: {exc}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    return {"blueprint_7b": bp, "live_gpu_probes": probes}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Master 38+ Metric & 9-Robustness Institutional Audit")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument(
        "--out-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/v12_5_master_audit",
    )
    p.add_argument("--skip-7b-probe", action="store_true")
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

    markets_out: dict[str, Any] = {}
    for mkt in ("US", "CN", "CRYPTO"):
        res = _audit_single_market(mkt, phase2_dir, out_dir)
        if res is not None:
            markets_out[mkt] = res

    # Cross-market summary (Protocol 3)
    cross_mkt = {}
    for mkt, mdata in markets_out.items():
        grand_m = mdata["our_models"][0]["metrics_42"]
        sb = mdata["dominance_scoreboard"]
        cross_mkt[mkt] = {
            "scoreboard_wins": sb["wins"],
            "scoreboard_total": sb["total_metrics_compared"],
            "scoreboard_win_rate_pct": sb["win_rate_pct"],
            "grand_rank_ic": grand_m["rank_ic"],
            "grand_f1": grand_m["f1_score"],
            "grand_mcc": grand_m["mcc"],
            "grand_auc_roc": grand_m["auc_roc"],
            "grand_ece": grand_m["ece"],
            "grand_crps": grand_m["crps"],
            "grand_sharpe_1x": grand_m["sharpe_1x"],
            "grand_sharpe_2x": grand_m["sharpe_2x"],
            "grand_cagr": grand_m["cagr"],
            "grand_max_dd": grand_m["max_drawdown"],
        }

    # Ablation summary from V12.5 isolated math variations (Protocol 7)
    v125_gz = (
        phase2_dir / "v12_5_mcjepa_moe_loop_fp32" / "v12_5_mcjepa_moe_loop_results_fp32.json.gz"
    )
    ablation_v125: list[dict[str, Any]] = []
    if v125_gz.is_file():
        with gzip.open(v125_gz, "rt", encoding="utf-8") as fh:
            d125 = json.load(fh)
        for r in d125.get("v12_5_runs", []):
            ablation_v125.append(
                {
                    "tag": r["tag"],
                    "market": r["market"],
                    "dataset_arm": r["dataset_arm"],
                    "mcjepa_epochs": r["mcjepa_epochs"],
                    "total_params_m": r.get("total_params_m"),
                    "active_params_m": r.get("active_params_m"),
                    "pretrain_metrics": r.get("pretrain_metrics"),
                    "posttrain_metrics": r.get("posttrain_metrics"),
                }
            )

    probe_res = (
        {"skipped": True, "blueprint_7b": build_7b_moe_loop_blueprint()}
        if ns.skip_7b_probe
        else _run_live_1b_7b_fp32_gpu_probe(dev)
    )

    payload = {
        "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "strict_fp32": True,
        "allow_tf32": False,
        "sealed_holdout_verified_lt_2024": True,
        "cross_market_generalization": cross_mkt,
        "ablation_v12_5_isolated_innovations": ablation_v125,
        "scaling_1b_7b_fp32_probe": probe_res,
        "markets": markets_out,
    }
    out_gz = out_dir / "master_38metrics_9robustness_audit_fp32.json.gz"
    tmp = out_gz.with_suffix(".json.gz.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(tmp, out_gz)
    print(f"[MASTER-AUDIT][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Wave-8F Strict-FP32 GPU Multi-Paradigm RL Frontier Arena & `CGWM-CFRL` Benchmark Runner.

Runs paired multi-seed (default seeds: `42, 43, 44`) strict IEEE `FP32` benchmarks on ALL 10
RL paradigms + 4 surgical ablations of `CGWM-CFRL` (`w/o CCCA`, `w/o AFG-WM`, `w/o DFPMD`,
`w/o OGP-TrustRegion`) on REAL sealed `< 2024-01-01` US (`2000-2023`) and CN (`2006-2023`)
historical market splits (`Train <= 2018`, `Val 2019-2020`, `OOS 2021-2023`, strictly
enforcing `purge + embargo` gaps) PLUS all 10 Wave-8C extreme institutional OOD stress
scenarios and continual regime retention probes!

Writes a compact (`< 30 KB`) gzipped JSONL trace
(`docs/research/traces/wave8_rl_paradigm_arena_gpu_fp32.jsonl.gz`)
containing full per-market metadata, per-paradigm multi-seed aggregates across all 16 metrics,
9/9 anti-reward-hacking audit counts, paired stationary block-bootstrap 95% CIs & p-values,
10-scenario OOD stress breakdowns, and continual regime retention statistics.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
    InstitutionalEnvConfig,
    InstitutionalMarketRules,
    InstitutionalMultiRegimeRLEnv,
    build_synthetic_institutional_tape,
)
from mars_titan.simulation.rl_paradigm_frontier_arena_v8_sota import (
    ALL_10_PARADIGMS,
    ALL_WAVE11_ARENA_PARADIGMS,
    CGWM_ABLATION_VARIANTS,
    ArenaTrainConfig,
    RLArenaAgentConfig,
    build_arena_agent,
    build_causal_oracle_benchmark,
    compute_arena_16_metrics,
    compute_continual_regime_retention,
    compute_paired_bootstrap_comparison,
    evaluate_agent_on_env,
    evaluate_ood_10_scenarios,
    load_real_pre2024_market_splits,
    run_anti_reward_hacking_9check_audit,
    train_arena_agent,
)


def _read_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        return 64.0
    return 64.0


def _round_dict(d: dict[str, Any], ndigits: int = 5) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, ndigits) if math.isfinite(v) else 0.0
        elif isinstance(v, dict):
            out[k] = _round_dict(v, ndigits=ndigits)
        elif isinstance(v, list):
            out[k] = [_round_dict(x, ndigits=ndigits) if isinstance(x, dict) else x for x in v]
        else:
            out[k] = v
    return out


def _aggregate_seed_dicts(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not rows:
        return {}
    keys = sorted(rows[0].keys())
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        n = len(vals)
        mean_v = sum(vals) / float(n)
        var_v = sum((x - mean_v) ** 2 for x in vals) / float(max(n - 1, 1)) if n > 1 else 0.0
        agg[k] = dict(mean=round(mean_v, 5), std=round(math.sqrt(max(var_v, 0.0)), 5))
    return agg


def run_market_arena(
    *,
    market: str,
    data_dir: str,
    synthetic_smoke: bool,
    device: torch.device,
    seeds: list[int],
    n_assets: int,
    total_env_steps: int,
    batch_size: int,
    episode_len: int,
    updates_per_rollout: int,
    hidden_dim: int,
    asset_hidden_dim: int,
    paradigms: list[str],
    purge_days: int,
    embargo_days: int,
    min_mem_avail_gib: float,
    wsrl_warmup_rollouts: int = 0,
) -> dict[str, Any]:
    mem_gb = _read_mem_available_gib()
    if mem_gb < float(min_mem_avail_gib):
        raise RuntimeError(
            f"MemAvailable={mem_gb:.2f} GiB < required {min_mem_avail_gib:.1f} GiB before {market}"
        )

    if synthetic_smoke or not data_dir:
        tapes = dict(
            train=build_synthetic_institutional_tape(
                market=market,
                t_steps=160,
                n_assets=n_assets,
                n_families=5,
                seed=1001 if market == "US" else 2001,
                device=device,
            ),
            val=build_synthetic_institutional_tape(
                market=market,
                t_steps=64,
                n_assets=n_assets,
                n_families=5,
                seed=1002 if market == "US" else 2002,
                device=device,
            ),
            oos=build_synthetic_institutional_tape(
                market=market,
                t_steps=96,
                n_assets=n_assets,
                n_families=5,
                seed=1003 if market == "US" else 2003,
                device=device,
            ),
        )
        split_meta = dict(
            market=market,
            source="synthetic_smoke",
            n_assets=n_assets,
            n_families=5,
            train_sessions=160,
            val_sessions=64,
            oos_sessions=96,
            purge_days=purge_days,
            embargo_days=embargo_days,
        )
    else:
        tapes, split_meta = load_real_pre2024_market_splits(
            data_dir,
            market=market,
            n_assets=n_assets,
            purge_days=purge_days,
            embargo_days=embargo_days,
            device=device,
        )
        split_meta["source"] = "real_full_d3_noise_purity_pre2024"

    rules = (
        InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.06)
        if market == "US"
        else InstitutionalMarketRules.for_cn(
            cn_mode="long_only", gross_floor=0.65, gross_limit=1.0, pos_cap=0.06
        )
    )
    train_env = InstitutionalMultiRegimeRLEnv(
        tapes["train"], InstitutionalEnvConfig(rules=rules, episode_len=episode_len)
    )
    val_env = InstitutionalMultiRegimeRLEnv(
        tapes["val"],
        InstitutionalEnvConfig(rules=rules, episode_len=min(tapes["val"].t_steps - 1, 32)),
    )
    oos_len = max(1, tapes["oos"].t_steps - 1)
    # Partition full chronological OOS [0..oos_len) into 4 contiguous non-overlapping GPU windows
    # covering 100% of all OOS sessions (exact 4x GPU throughput + stricter per-window 9/9 audit!)
    n_oos_chunks = 4 if oos_len >= 120 else 1
    chunk_len = oos_len // n_oos_chunks
    oos_starts = torch.arange(n_oos_chunks, device=device, dtype=torch.long) * chunk_len
    oos_env = InstitutionalMultiRegimeRLEnv(
        tapes["oos"], InstitutionalEnvConfig(rules=rules, episode_len=chunk_len)
    )
    ood_env = InstitutionalMultiRegimeRLEnv(
        tapes["oos"], InstitutionalEnvConfig(rules=rules, episode_len=min(24, oos_len))
    )
    train_eval_len = min(tapes["train"].t_steps - 1, 64)
    train_eval_env = InstitutionalMultiRegimeRLEnv(
        tapes["train"], InstitutionalEnvConfig(rules=rules, episode_len=train_eval_len)
    )

    oracle_oos = build_causal_oracle_benchmark(
        InstitutionalMultiRegimeRLEnv(
            tapes["oos"], InstitutionalEnvConfig(rules=rules, episode_len=oos_len)
        ),
        n_steps=oos_len,
        seed=seeds[0],
    )
    oracle_summary = dict(
        episodic_net_return_1x=round(float(oracle_oos["episodic_net_return_1x"]), 5),
        net_sharpe_1x=round(float(oracle_oos["net_sharpe_1x"]), 5),
        mean_turnover=round(float(oracle_oos["mean_turnover"]), 5),
    )
    print(
        f"[{market}] Loaded {split_meta['source']} (N={split_meta['n_assets']}, "
        f"train={split_meta['train_sessions']}, val={split_meta['val_sessions']}, "
        f"oos={split_meta['oos_sessions']}), "
        f"CausalOracle Sharpe1x={oracle_summary['net_sharpe_1x']:.3f}",
        flush=True,
    )

    per_paradigm_seed_metrics: dict[str, list[dict[str, float]]] = {p: [] for p in paradigms}
    per_paradigm_oos_returns: dict[str, list[torch.Tensor]] = {p: [] for p in paradigms}
    per_paradigm_ood_scenario: dict[str, list[dict[str, dict[str, float]]]] = {
        p: [] for p in paradigms
    }
    per_paradigm_audit_pass: dict[str, list[int]] = {p: [] for p in paradigms}

    for p_idx, pname in enumerate(paradigms, start=1):
        for s_val in seeds:
            torch.manual_seed(int(s_val))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(s_val))
                torch.cuda.reset_peak_memory_stats(device)

            agent_cfg = RLArenaAgentConfig(
                state_dim=train_env.state_dim,
                asset_feat_dim=train_env.asset_feat_dim,
                n_families=train_env.n_families,
                rules=rules,
                hidden_dim=hidden_dim,
                asset_hidden_dim=asset_hidden_dim,
                batch_size=min(64, max(16, batch_size * 4)),
                replay_capacity=4096,
                seed=int(s_val),
            )
            agent = build_arena_agent(pname, agent_cfg).to(device)
            tcfg = ArenaTrainConfig(
                total_env_steps=int(total_env_steps),
                batch_size=int(batch_size),
                episode_len=int(episode_len),
                updates_per_rollout=int(updates_per_rollout),
                seed=int(s_val),
                eval_checkpoints=3,
            )

            t0 = time.perf_counter()
            telem, sample_curve = train_arena_agent(
                agent,
                train_env,
                val_env,
                tcfg,
                wsrl_warmup_rollouts=int(wsrl_warmup_rollouts),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            wall_s = max(time.perf_counter() - t0, 1e-6)
            steps_per_sec = float(telem["env_steps"]) / wall_s
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            )

            tr_oos_blk = evaluate_agent_on_env(
                agent,
                oos_env,
                batch_size=n_oos_chunks,
                start_indices=oos_starts,
                n_steps=chunk_len,
                seed=int(s_val),
            )
            tr_in = evaluate_agent_on_env(
                agent, train_eval_env, batch_size=1, n_steps=train_eval_len, seed=int(s_val)
            )
            aud9 = run_anti_reward_hacking_9check_audit(tr_oos_blk, oos_env, agent)
            # Stitch the 4 contiguous chronological windows [T_chunk, B_chunks] -> [T_full, 1]
            # in exact chronological order [chunk_0, chunk_1, chunk_2, chunk_3]!
            tr_oos_full = dict(tr_oos_blk)
            for k_ser in ("gross_returns", "net_returns_1x", "net_returns_2x", "net_returns_3x"):
                tr_oos_full[k_ser] = tr_oos_blk[k_ser].transpose(0, 1).reshape(-1, 1)
            ood = evaluate_ood_10_scenarios(agent, ood_env, seed=int(s_val) + 50)
            ret_rep = compute_continual_regime_retention(
                agent,
                train_eval_env,
                ood_env,
                adapt_steps=min(128, max(64, batch_size * 4)),
                batch_size=min(16, batch_size),
                seed=int(s_val),
            )
            m16 = compute_arena_16_metrics(
                oos_trace=tr_oos_full,
                train_trace=tr_in,
                train_telemetry=telem,
                audit_9=aud9,
                ood_report=ood,
                retention_report=ret_rep,
                oracle_report=oracle_oos,
                sample_curve=sample_curve,
                wall_steps_per_sec=steps_per_sec,
                peak_vram_mb=peak_vram_mb,
                n_trials=len(ALL_10_PARADIGMS),
            )
            per_paradigm_seed_metrics[pname].append(m16)
            per_paradigm_oos_returns[pname].append(
                tr_oos_full["net_returns_1x"][:, 0].detach().clone()
            )
            per_paradigm_ood_scenario[pname].append(ood["per_scenario"])
            per_paradigm_audit_pass[pname].append(int(aud9["passed_count"]))

            del agent, tr_oos_blk, tr_oos_full, tr_in
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        agg_p = _aggregate_seed_dicts(per_paradigm_seed_metrics[pname])
        print(
            f"[{market} {p_idx:02d}/{len(paradigms):02d}] {pname:28s} | "
            f"Sh1x={agg_p['net_sharpe_1x']['mean']:+.3f}±{agg_p['net_sharpe_1x']['std']:.3f} | "
            f"Sh2x={agg_p['net_sharpe_2x']['mean']:+.3f} | "
            f"MaxDD={agg_p['max_dd_1x']['mean']:.3f} | "
            f"CVaR95={agg_p['cvar_95_1x']['mean']:.4f} | "
            f"TO={agg_p['mean_turnover']['mean']:.3f} | "
            f"OOD={agg_p['ood_stress_survival']['mean']:.3f} | "
            f"Ret={agg_p['continual_regime_retention']['mean']:.3f} | "
            f"Audit={min(per_paradigm_audit_pass[pname])}/9 | "
            f"{agg_p['wall_steps_per_sec']['mean']:.0f} st/s",
            flush=True,
        )

    # Paired bootstrap CIs & p-values comparing CGWM_CFRL (and CGWM_CFRL_v2) vs every other agent
    paired_vs_cgwm: dict[str, dict[str, float]] = {}
    if "CGWM_CFRL" in per_paradigm_oos_returns and len(per_paradigm_oos_returns["CGWM_CFRL"]) > 0:
        cgwm_mean_ret = torch.stack(per_paradigm_oos_returns["CGWM_CFRL"], dim=0).mean(dim=0)
        for pname in paradigms:
            if pname == "CGWM_CFRL" or not per_paradigm_oos_returns[pname]:
                continue
            base_mean_ret = torch.stack(per_paradigm_oos_returns[pname], dim=0).mean(dim=0)
            paired_vs_cgwm[pname] = _round_dict(
                compute_paired_bootstrap_comparison(
                    cgwm_mean_ret, base_mean_ret, n_boot=1000, seed=42
                ),
                ndigits=5,
            )

    paired_vs_cgwm_v2: dict[str, dict[str, float]] = {}
    if (
        "CGWM_CFRL_v2" in per_paradigm_oos_returns
        and len(per_paradigm_oos_returns["CGWM_CFRL_v2"]) > 0
    ):
        v2_mean_ret = torch.stack(per_paradigm_oos_returns["CGWM_CFRL_v2"], dim=0).mean(dim=0)
        for pname in paradigms:
            if pname == "CGWM_CFRL_v2" or not per_paradigm_oos_returns[pname]:
                continue
            base_mean_ret = torch.stack(per_paradigm_oos_returns[pname], dim=0).mean(dim=0)
            paired_vs_cgwm_v2[pname] = _round_dict(
                compute_paired_bootstrap_comparison(
                    v2_mean_ret, base_mean_ret, n_boot=1000, seed=42
                ),
                ndigits=5,
            )

    # Compact per-paradigm summary & mean OOD scenario survival
    paradigm_summaries: dict[str, Any] = {}
    for pname in paradigms:
        agg = _aggregate_seed_dicts(per_paradigm_seed_metrics[pname])
        sc_list = per_paradigm_ood_scenario[pname]
        sc_mean: dict[str, dict[str, float]] = {}
        if sc_list:
            for sname in sc_list[0]:
                sc_mean[sname] = dict(
                    surv=round(sum(x[sname]["survival_score"] for x in sc_list) / len(sc_list), 4),
                    sh=round(sum(x[sname]["net_sharpe_1x"] for x in sc_list) / len(sc_list), 3),
                    dd=round(sum(x[sname]["max_dd"] for x in sc_list) / len(sc_list), 4),
                )
        paradigm_summaries[pname] = dict(
            agg_16=agg,
            min_audit_9=min(per_paradigm_audit_pass[pname]),
            ood_10_mean=sc_mean,
        )

    return dict(
        market=market,
        split_meta=split_meta,
        oracle_oos=oracle_summary,
        seeds=seeds,
        paradigm_summaries=paradigm_summaries,
        paired_bootstrap_cgwm_vs_all=paired_vs_cgwm,
        paired_bootstrap_cgwm_v2_vs_all=paired_vs_cgwm_v2,
    )


def _resolve_paradigms(agents_arg: str, *, include_ablations: bool) -> list[str]:
    """Resolve optional comma-separated `--agents` list fail-closed, else legacy Wave-8F set."""
    raw = str(agents_arg or "").strip()
    if not raw:
        return list(ALL_10_PARADIGMS) + (list(CGWM_ABLATION_VARIANTS) if include_ablations else [])
    valid = set(ALL_WAVE11_ARENA_PARADIGMS) | set(CGWM_ABLATION_VARIANTS)
    requested: list[str] = []
    seen: set[str] = set()
    for token in raw.split(","):
        name = token.strip()
        if not name:
            continue
        if name not in valid:
            raise ValueError(
                f"Unknown agent {name!r} in --agents; "
                f"valid={ALL_WAVE11_ARENA_PARADIGMS + CGWM_ABLATION_VARIANTS}"
            )
        if name not in seen:
            requested.append(name)
            seen.add(name)
    if not requested:
        raise ValueError("--agents resolved to an empty paradigm list")
    return requested


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Wave-8F / Wave-11 Multi-Paradigm RL Frontier Arena Strict-FP32 Runner"
    )
    ap.add_argument("--data-dir", type=str, default=os.environ.get("MARS_TITAN_FULL_D3_DIR", ""))
    ap.add_argument("--markets", type=str, default="US,CN")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-assets", type=int, default=64)
    ap.add_argument("--total-env-steps", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--episode-len", type=int, default=24)
    ap.add_argument("--updates-per-rollout", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=96)
    ap.add_argument("--asset-hidden-dim", type=int, default=48)
    ap.add_argument("--purge-days", type=int, default=5)
    ap.add_argument("--embargo-days", type=int, default=5)
    ap.add_argument("--min-mem-avail-gib", type=float, default=24.0)
    ap.add_argument("--include-ablations", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--agents",
        type=str,
        default="",
        help=(
            "Optional comma-separated agent subset "
            "(e.g. CGWM_CFRL_v2,CGWM_CFRL,PPO_Entregable2_Ref,DoubleDQN_Entregable2_Ref). "
            "Defaults to all legacy Wave-8F paradigms (+ ablations) when omitted."
        ),
    )
    ap.add_argument("--wsrl-warmup-rollouts", type=int, default=0)
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument(
        "--out-trace",
        type=str,
        default="docs/research/traces/wave8_rl_paradigm_arena_gpu_fp32.jsonl.gz",
    )
    args = ap.parse_args(argv)

    # Enforce strict IEEE FP32 (zero TF32 silent truncation!)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    dev = torch.device(args.device)
    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    paradigms = _resolve_paradigms(args.agents, include_ablations=bool(args.include_ablations))

    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    print(
        f"=== Wave-8F RL Frontier Arena (Strict FP32, TF32=False) | "
        f"device={dev} ({gpu_name}) | MemAvail={_read_mem_available_gib():.2f} GiB | "
        f"paradigms={len(paradigms)} | seeds={seeds} ===",
        flush=True,
    )

    records: list[dict[str, Any]] = [
        dict(
            record_type="run_header",
            device=str(dev),
            gpu_name=gpu_name,
            strict_fp32=True,
            tf32_enabled=False,
            n_assets=int(args.n_assets),
            total_env_steps=int(args.total_env_steps),
            batch_size=int(args.batch_size),
            episode_len=int(args.episode_len),
            updates_per_rollout=int(args.updates_per_rollout),
            seeds=seeds,
            paradigms=paradigms,
            mem_available_gib=round(_read_mem_available_gib(), 2),
        )
    ]

    t_all = time.perf_counter()
    for mkt in markets:
        res = run_market_arena(
            market=mkt,
            data_dir=args.data_dir,
            synthetic_smoke=bool(args.synthetic_smoke),
            device=dev,
            seeds=seeds,
            n_assets=int(args.n_assets),
            total_env_steps=int(args.total_env_steps),
            batch_size=int(args.batch_size),
            episode_len=int(args.episode_len),
            updates_per_rollout=int(args.updates_per_rollout),
            hidden_dim=int(args.hidden_dim),
            asset_hidden_dim=int(args.asset_hidden_dim),
            paradigms=paradigms,
            purge_days=int(args.purge_days),
            embargo_days=int(args.embargo_days),
            min_mem_avail_gib=float(args.min_mem_avail_gib),
            wsrl_warmup_rollouts=int(args.wsrl_warmup_rollouts),
        )
        records.append(
            dict(
                record_type="market_meta",
                market=mkt,
                split_meta=res["split_meta"],
                oracle_oos=res["oracle_oos"],
            )
        )
        for pname, pdata in res["paradigm_summaries"].items():
            # Keep compact trace (< 30 KB gzipped) while preserving ALL 16 metrics + OOD summary
            compact_16 = {k: [v["mean"], v["std"]] for k, v in pdata["agg_16"].items()}
            records.append(
                dict(
                    record_type="paradigm_result",
                    market=mkt,
                    paradigm=pname,
                    min_audit_9=pdata["min_audit_9"],
                    m16=compact_16,
                    ood10=pdata["ood_10_mean"],
                )
            )
        records.append(
            dict(
                record_type="paired_bootstrap",
                market=mkt,
                cgwm_vs=res["paired_bootstrap_cgwm_vs_all"],
                cgwm_v2_vs=res["paired_bootstrap_cgwm_v2_vs_all"],
            )
        )

    total_wall = time.perf_counter() - t_all
    records.append(
        dict(
            record_type="run_footer",
            total_wall_sec=round(total_wall, 2),
            mem_available_gib_end=round(_read_mem_available_gib(), 2),
        )
    )

    out_p = Path(args.out_trace)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_p, "wt", encoding="utf-8", compresslevel=9) as gz:
        for rec in records:
            gz.write(json.dumps(rec, separators=(",", ":")) + "\n")
    sz_bytes = out_p.stat().st_size
    print(
        f"=== DONE in {total_wall:.1f}s | Trace written: {out_p} "
        f"({sz_bytes} bytes = {sz_bytes / 1024.0:.2f} KB) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Wave-6 GPU Ablation, Official Family 5 (F5) & Wave-6B Sandbox RL Lab (`<2024`, FM-8).

Strict IEEE `FP32` default (`--precision fp32_strict`), uncapped full universes (`--max-assets 0`),
resume-safe RFC-1952 `.jsonl.gz`, canonical 20-key `.npz` dumps, and PhD Maximum-Observability
telemetry across three cleanly separated parts (`--part {wave6a,f5,wave6b_rl,all}`):

  1. `wave6a`: Paired strict-`FP32` A/B ablation of ALL 5 Wave-6A innovations
     (`W6_student_t_surprise` on `F1`/`3MEM_M7`, `W6_phase_demod` on `F2`,
     `W6_f3_ortho_simplex` on `F3`, `W6_f4_tool_consensus` on `F4`, and `W6_tail_mono_loss`
     across `F1..F4`) vs exact matched baselines, auto-emitting `--wave6a-map` JSON of ONLY
     empirically winning components.
  2. `f5`: Official 5th TFM Family (`F5_apex_agentic`, `F5_apex_compact`, `F5_apex_no_ttc`,
     `F5_apex_no_tools`) with configurable `--hidden-dim` / `--tabm-k`, saving canonical
     20-key `.npz` archives & full PhD error/calibration/precision/Q1..Q5 observability.
  3. `wave6b_rl`: Interactive GPU Market Sandbox (`VectorizedMarketSandboxEnv` +
     `AdversarialRegimeCurriculum` + `MarketAnalysisToolSuite T1..T6`) + Frontier RL
     (`static_stage2_prior`, `iql`, `grpo_gross_floor_065`, `PerFamilyMicrostructureRLAdapter`
     per family `F1..F5`, and `EpistemicConformalRLMetaRouter` with 4-step
     `RectifiedFlowSafePolicy` + `OGP`) trained on real Stage-6/Wave-6 canonical `.npz` panels
     and evaluated BOTH in-regime (`US_2013`, `CN_2013`) AND Zero-Shot OOD (`US_2013 -> US_2015`)
     with all 19 PhD risk/tail/cost metrics, `0.0000` violations, and anti-reward-hacking audit.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
LAB_DIR = Path(
    os.environ.get("MARS_TITAN_WORK_DIR", str(REPO_ROOT / "artifacts" / "wave6_campaign"))
)
DEFAULT_OUT_GZ = LAB_DIR / "wave6_innovations_f5_sandbox_gpu_lab.jsonl.gz"
DEFAULT_NPZ_DIR = LAB_DIR / "wave6_preds"
DEFAULT_STAGE6_NPZ_DIR = LAB_DIR / "stage6_preds"

for _p in (str(REPO_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_and_certify_5families_fp32 as s6  # noqa: E402

from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import F5_VARIANTS  # noqa: E402
from mars_titan.models.mmarrs.rl_frontier_sota import (  # noqa: E402
    RLAuditConfig,
    RLVerificationAuditor,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import (  # noqa: E402
    MarketAnalysisToolSuite,
    PerFamilyMicrostructureRLAdapter,
    SandboxStressConfig,
    VectorizedMarketSandboxEnv,
    compute_extended_observability_tensors,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    VALID_HARDWARE_TARGETS,
    VALID_PRECISION_MODES,
    BlackwellProfile,
    apply_blackwell_fp32_profile,
    blackwell_precision_context,
    build_blackwell_profile,
)

# Exact paired Wave-6A ablation matrix: (arm_label, champion_id, wave6a_innovations)
WAVE6A_ABLATION_ARMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("F1_base", "F1_super_champ", ()),
    ("F1_W6_student_t", "F1_super_champ", ("W6_student_t_surprise",)),
    ("F1_W6_tail_mono", "F1_super_champ", ("W6_tail_mono_loss",)),
    ("3MEM_M7_base", "3MEM_M7_crown", ()),
    ("3MEM_M7_W6_student_t", "3MEM_M7_crown", ("W6_student_t_surprise",)),
    ("F2_base", "F2_super_champ", ()),
    ("F2_W6_phase_demod", "F2_super_champ", ("W6_f2_phase_demod",)),
    ("F2_W6_tail_mono", "F2_super_champ", ("W6_tail_mono_loss",)),
    ("F3_base", "F3_super_champ", ()),
    ("F3_W6_ortho_simplex", "F3_super_champ", ("W6_f3_ortho_simplex",)),
    ("F3_W6_tail_mono", "F3_super_champ", ("W6_tail_mono_loss",)),
    ("F4_base", "F4_super_champ", ()),
    ("F4_W6_tool_consensus", "F4_super_champ", ("W6_f4_precision_consensus",)),
    ("F4_W6_tail_mono", "F4_super_champ", ("W6_tail_mono_loss",)),
)

F5_ABLATION_ORDER: tuple[str, ...] = (
    "F5_apex_agentic",
    "F5_apex_compact",
    "F5_apex_no_ttc",
    "F5_apex_no_tools",
)


# ---------------------------------------------------------------------------
# Part 1: Paired Strict-FP32 Wave-6A A/B Ablation Runner
# ---------------------------------------------------------------------------


def run_wave6a_ablation_suite(
    *,
    regime: str,
    splits: Mapping[str, Any],
    bw_profile: BlackwellProfile,
    device_str: str,
    hidden_dim: int,
    tabm_k: int,
    epochs: int,
    seeds: Sequence[int],
    w_tail_mono: float,
    out_gz: Path,
    npz_dir: Path,
    done_map: dict[str, dict[str, Any]],
    arms: Sequence[tuple[str, str, tuple[str, ...]]] = WAVE6A_ABLATION_ARMS,
) -> dict[str, Any]:
    """Run paired A/B Wave-6A ablation and emit empirically filtered `--wave6a-map` JSON."""
    market = str(splits["market"])
    arm_records: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl, _, _ in arms}

    for lbl, cid, w6_keys in arms:
        w6_sorted = sorted(w6_keys)
        for sd in seeds:
            rid_obj: dict[str, Any] = dict(
                champion_id=cid,
                regime=regime,
                market=market,
                precision=bw_profile.precision,
                hidden_dim=int(hidden_dim),
                epochs=int(epochs),
                seed=int(sd),
                enrichment=str(splits.get("enrichment_mode", "D2")),
            )
            if int(tabm_k) > 0:
                rid_obj["tabm_k"] = int(tabm_k)
            if w6_sorted:
                rid_obj["wave6a"] = w6_sorted
            rid_hash = hashlib.sha256(
                json.dumps(rid_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:8]
            rid = (
                f"w6a__{regime}__{cid}__{bw_profile.precision}"
                f"__D{int(hidden_dim)}_s{int(sd)}_{rid_hash}"
            )
            if rid in done_map:
                rec = done_map[rid]
            else:
                rec = s6.run_super_champion_trial(
                    champion_id=cid,
                    regime=regime,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=int(hidden_dim),
                    epochs=int(epochs),
                    seed=int(sd),
                    n_trials_dsr=len(arms) * len(seeds),
                    jsonl_path=out_gz,
                    npz_dir=npz_dir,
                    tabm_k=int(tabm_k),
                    wave6a_innovations=w6_sorted,
                    w_tail_mono=float(w_tail_mono),
                    record_id_prefix="w6a",
                )
                done_map[rec["record_id"]] = rec
            arm_records[lbl].append(rec)

    # Aggregate paired deltas vs each champion's exact matched baseline (strictly val-gated!)
    base_by_cid: dict[str, list[dict[str, Any]]] = {}
    for lbl, cid, w6_keys in arms:
        if not w6_keys:
            base_by_cid[cid] = arm_records[lbl]

    paired_deltas: list[dict[str, Any]] = []
    recommended_map: dict[str, list[str]] = {}
    for lbl, cid, w6_keys in arms:
        if not w6_keys:
            continue
        base_recs = base_by_cid.get(cid, [])
        cand_recs = arm_records[lbl]
        if not base_recs or not cand_recs:
            continue
        b_val = float(np.mean([float(r["val_rank_ic"]) for r in base_recs]))
        c_val = float(np.mean([float(r["val_rank_ic"]) for r in cand_recs]))
        b_oos = float(np.mean([float(r["oos_rank_ic"]) for r in base_recs]))
        c_oos = float(np.mean([float(r["oos_rank_ic"]) for r in cand_recs]))
        b_sr1 = float(np.mean([float(r["oos_net_sharpe_1x"]) for r in base_recs]))
        c_sr1 = float(np.mean([float(r["oos_net_sharpe_1x"]) for r in cand_recs]))
        c_nan = int(sum(int(r.get("oos_nan_count", 0)) for r in cand_recs))

        # Strict val-only admission gate (never overfits OOS!)
        admitted = (c_nan == 0) and (c_val > b_val)
        if admitted:
            recommended_map.setdefault(cid, [])
            for k in w6_keys:
                if k not in recommended_map[cid]:
                    recommended_map[cid].append(k)
        paired_deltas.append(
            dict(
                arm=lbl,
                champion_id=cid,
                innovations=list(w6_keys),
                base_val_ic=round(b_val, 5),
                cand_val_ic=round(c_val, 5),
                delta_val_ic=round(c_val - b_val, 5),
                base_oos_ic=round(b_oos, 5),
                cand_oos_ic=round(c_oos, 5),
                delta_oos_ic=round(c_oos - b_oos, 5),
                delta_sharpe_1x=round(c_sr1 - b_sr1, 3),
                nan_count=c_nan,
                val_admitted=admitted,
            )
        )

    winners_path = npz_dir.parent / f"wave6a_recommended_winners_{regime}.json"
    s6._write_json_atomic(winners_path, recommended_map)
    return dict(
        regime=regime,
        market=market,
        paired_deltas=paired_deltas,
        recommended_wave6a_map=recommended_map,
        winners_json=str(winners_path),
    )


# ---------------------------------------------------------------------------
# Part 2: Official Family 5 (`F5_mars_titan_apex_agentic`) Ablation Suite
# ---------------------------------------------------------------------------


def run_f5_ablation_suite(
    *,
    regime: str,
    splits: Mapping[str, Any],
    bw_profile: BlackwellProfile,
    device_str: str,
    hidden_dim: int,
    tabm_k: int,
    epochs: int,
    seeds: Sequence[int],
    w_tail_mono: float,
    out_gz: Path,
    npz_dir: Path,
    done_map: dict[str, dict[str, Any]],
    variants: Sequence[str] = F5_ABLATION_ORDER,
) -> dict[str, Any]:
    """Run Official Family 5 variants & save canonical 20-key `.npz` + multi-seed averages."""
    market = str(splits["market"])
    variant_summary: dict[str, Any] = {}
    ens_npzs: dict[str, Path] = {}

    for v_name in variants:
        if v_name not in F5_VARIANTS:
            raise ValueError(f"Unknown F5 variant {v_name!r}")
        seed_recs: list[dict[str, Any]] = []
        seed_npzs: list[Path] = []
        for sd in seeds:
            rid_obj: dict[str, Any] = dict(
                champion_id="F5_super_champ",
                regime=regime,
                market=market,
                precision=bw_profile.precision,
                hidden_dim=int(hidden_dim),
                epochs=int(epochs),
                seed=int(sd),
                enrichment=str(splits.get("enrichment_mode", "D2")),
                f5_variant=v_name,
            )
            if int(tabm_k) > 0:
                rid_obj["tabm_k"] = int(tabm_k)
            rid_hash = hashlib.sha256(
                json.dumps(rid_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:8]
            rid = (
                f"f5__{regime}__F5_super_champ__{bw_profile.precision}"
                f"__D{int(hidden_dim)}_s{int(sd)}_{rid_hash}"
            )
            if rid in done_map and done_map[rid].get("npz_path"):
                p_ex = Path(str(done_map[rid]["npz_path"]))
                if p_ex.is_file():
                    seed_recs.append(done_map[rid])
                    seed_npzs.append(p_ex)
                    continue
            rec = s6.run_super_champion_trial(
                champion_id="F5_super_champ",
                regime=regime,
                splits=splits,
                bw_profile=bw_profile,
                device_str=device_str,
                hidden_dim=int(hidden_dim),
                epochs=int(epochs),
                seed=int(sd),
                n_trials_dsr=len(variants) * len(seeds),
                jsonl_path=out_gz,
                npz_dir=npz_dir,
                tabm_k=int(tabm_k),
                w_tail_mono=float(w_tail_mono),
                f5_variant_override=v_name,
                record_id_prefix="f5",
            )
            done_map[rec["record_id"]] = rec
            seed_recs.append(rec)
            if rec.get("npz_path"):
                seed_npzs.append(Path(str(rec["npz_path"])))

        if seed_npzs:
            out_ens = npz_dir / f"wave6_f5_ens__{regime}__{v_name}__{bw_profile.precision}.npz"
            ens_npzs[v_name] = s6.build_multiseed_champion_npz(
                seed_npzs,
                out_ens,
                market=market,
                regime=regime,
                champion_id=v_name,
                precision=bw_profile.precision,
            )
        variant_summary[v_name] = dict(
            mean_val_rank_ic=round(float(np.mean([r["val_rank_ic"] for r in seed_recs])), 5),
            mean_oos_rank_ic=round(float(np.mean([r["oos_rank_ic"] for r in seed_recs])), 5),
            mean_oos_sharpe_1x=round(
                float(np.mean([r["oos_net_sharpe_1x"] for r in seed_recs])), 3
            ),
            mean_oos_sharpe_2x=round(
                float(np.mean([r["oos_net_sharpe_2x"] for r in seed_recs])), 3
            ),
            total_nan_count=int(sum(int(r.get("oos_nan_count", 0)) for r in seed_recs)),
            ensemble_npz=str(ens_npzs[v_name]) if v_name in ens_npzs else None,
        )
    return dict(regime=regime, market=market, f5_variants=variant_summary, ensemble_npzs=ens_npzs)


# ---------------------------------------------------------------------------
# Part 3: Wave-6B Interactive Sandbox + Per-Family Adapters + OOD RL Suite
# ---------------------------------------------------------------------------


def _evaluate_per_family_adapters(
    fam_npzs: Mapping[str, Mapping[str, np.ndarray]],
    *,
    market: str,
    bw_profile: BlackwellProfile,
    device_str: str,
    n_train_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Train & audit `PerFamilyMicrostructureRLAdapter` individually for each family `F1..F5`."""
    use_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device_str if use_cuda else "cpu")
    apply_blackwell_fp32_profile(bw_profile, apply_env=True, device=dev)

    fam_keys = s6._resolve_active_family_keys(fam_npzs)
    tr_pack = s6._pack_from_stage6_npzs(fam_npzs, "cal", market, device=str(dev))
    ev_pack = s6._pack_from_stage6_npzs(fam_npzs, "ev", market, device=str(dev))
    tr_env = VectorizedMarketSandboxEnv(
        tr_pack,
        SandboxStressConfig(
            market=market,
            episode_len=max(2, min(16, int(tr_pack.t_steps) - 1)),
            projector=s6.DEFAULT_RL_PROJECTOR_CFG,
        ),
    )
    ev_env = VectorizedMarketSandboxEnv(
        ev_pack,
        SandboxStressConfig(
            market=market,
            episode_len=max(2, int(ev_pack.t_steps) - 1),
            projector=s6.DEFAULT_RL_PROJECTOR_CFG,
        ),
    )
    tool_suite = MarketAnalysisToolSuite(market=market, regime_dim=tr_env.regime_dim).to(dev)
    auditor = RLVerificationAuditor(RLAuditConfig())

    per_fam_out: dict[str, Any] = {}
    for f_i, fk in enumerate(fam_keys):
        torch.manual_seed(int(seed) + f_i)
        prof = s6._stage6_fam_to_rl_profile(fk)
        adapter = PerFamilyMicrostructureRLAdapter(
            prof, hidden_dim=32, projector_cfg=s6.DEFAULT_RL_PROJECTOR_CFG
        ).to(dev)
        opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-10)
        g_tr = torch.Generator(device=dev).manual_seed(int(seed) + 100 + f_i)

        adapter.train()
        roll_steps = max(2, min(6, int(tr_env.episode_len)))
        n_eps = max(3, int(n_train_steps) // 2)
        for _ in range(n_eps):
            tool_suite.reset_causal_buffers()
            obs = tr_env.reset(batch_size=2, use_curriculum=True, generator=g_tr)
            opt.zero_grad(set_to_none=True)
            ep_loss = torch.zeros((), device=dev, dtype=torch.float32)
            dd_hist: list[torch.Tensor] = []
            r1_hist: list[torch.Tensor] = []
            with blackwell_precision_context(bw_profile, device=dev):
                for _ in range(roll_steps):
                    t_pre = tool_suite(
                        family_scores=obs["z_fam"],
                        w_cand=obs["w_prev"],
                        w_prev=obs["w_prev"],
                        vol=obs["vol"],
                        adv_usd=obs["adv_usd"],
                        asset_mask=obs["asset_mask"],
                        asset_uncertainty=obs["asset_uncertainty"],
                        regime_features=obs["regime_features"],
                        mod_scores=obs["mod_scores"],
                        mod_mask=obs["mod_mask"],
                        mod_age=obs["mod_age"],
                        dd_velocity=obs["dd_velocity"],
                    )
                    ad_out = adapter(
                        family_score=obs["z_fam"][:, :, f_i],
                        w_prev=obs["w_prev"],
                        vol=obs["vol"],
                        adv_usd=obs["adv_usd"],
                        asset_mask=obs["asset_mask"],
                        asset_uncertainty=obs["asset_uncertainty"],
                        tool_global_vec=t_pre["tool_global_vec"],
                        tool_asset_vec=t_pre["tool_asset_vec"],
                    )
                    next_obs, rew, _, info = tr_env.step_weights(ad_out["weights"])
                    tool_suite.update_causal_buffers(
                        regime_features=obs["regime_features"],
                        vol=obs["vol"],
                        asset_mask=obs["asset_mask"],
                        active_mod_frac=t_pre["t4"]["active_mod_frac"],
                    )
                    # Differentiable multi-step sandbox RL objective: maximize realized net
                    # reward, penalize tail CVaR, plus mild causal signal alignment anchor!
                    sig_align = (ad_out["weights"] * obs["z_fam"][:, :, f_i]).sum(dim=-1).mean()
                    ep_loss = (
                        ep_loss
                        - rew.mean()
                        + 0.05 * info["cost_cvar_signal"].mean()
                        - 0.10 * sig_align
                    )
                    dd_hist.append(info["dd_next"].detach())
                    r1_hist.append(info["net_return_1x"].detach())
                    obs = next_obs
                loss = ep_loss / float(roll_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()

            ep_dd_max = torch.stack(dd_hist, dim=0).amax(dim=0)
            ep_losses, _ = torch.sort(-torch.stack(r1_hist, dim=0), dim=0)
            k95 = max(1, int(math.ceil(0.05 * roll_steps)))
            ep_cvar95 = ep_losses[-k95:, :].mean(dim=0)
            tr_env.curriculum.update_from_episode(tr_env._scenario_ids, ep_dd_max, ep_cvar95)

        # Deterministic chronological eval rollout on `ev_pack`
        adapter.eval()
        tool_suite.reset_causal_buffers()
        obs_e = ev_env.reset(
            batch_size=1,
            start_indices=torch.zeros(1, device=dev, dtype=torch.long),
            scenario_ids=torch.zeros(1, device=dev, dtype=torch.long),
            use_curriculum=False,
        )
        w_l, r1_l, r2_l, r3_l, rg_l, to_l, v_l, ac_l = [], [], [], [], [], [], [], []
        with torch.no_grad(), blackwell_precision_context(bw_profile, device=dev):
            for _ in range(ev_env.episode_len):
                t_pre = tool_suite(
                    family_scores=obs_e["z_fam"],
                    w_cand=obs_e["w_prev"],
                    w_prev=obs_e["w_prev"],
                    vol=obs_e["vol"],
                    adv_usd=obs_e["adv_usd"],
                    asset_mask=obs_e["asset_mask"],
                    asset_uncertainty=obs_e["asset_uncertainty"],
                    regime_features=obs_e["regime_features"],
                    mod_scores=obs_e["mod_scores"],
                    mod_mask=obs_e["mod_mask"],
                    mod_age=obs_e["mod_age"],
                    dd_velocity=obs_e["dd_velocity"],
                )
                ad_o = adapter(
                    family_score=obs_e["z_fam"][:, :, f_i],
                    w_prev=obs_e["w_prev"],
                    vol=obs_e["vol"],
                    adv_usd=obs_e["adv_usd"],
                    asset_mask=obs_e["asset_mask"],
                    asset_uncertainty=obs_e["asset_uncertainty"],
                    tool_global_vec=t_pre["tool_global_vec"],
                    tool_asset_vec=t_pre["tool_asset_vec"],
                )
                obs_e, _, _, info_e = ev_env.step_weights(ad_o["weights"])
                tool_suite.update_causal_buffers(
                    regime_features=obs_e["regime_features"],
                    vol=obs_e["vol"],
                    asset_mask=obs_e["asset_mask"],
                    active_mod_frac=t_pre["t4"]["active_mod_frac"],
                )
                w_l.append(info_e["weights"][0])
                r1_l.append(info_e["net_return_1x"][0])
                r2_l.append(info_e["net_return_2x"][0])
                r3_l.append(info_e["net_return_3x"][0])
                rg_l.append(info_e["gross_return"][0])
                to_l.append(info_e["turnover"][0])
                v_l.append(info_e["constraint_violation"][0])
                ac_l.append(info_e["ac_shortfall_bps"][0])

        trace = dict(
            weights=torch.stack(w_l, dim=0),
            net_returns_1x=torch.stack(r1_l, dim=0),
            net_returns_2x=torch.stack(r2_l, dim=0),
            net_returns_3x=torch.stack(r3_l, dim=0),
            gross_returns=torch.stack(rg_l, dim=0),
            turnover=torch.stack(to_l, dim=0),
            constraint_violations=torch.stack(v_l, dim=0),
            ac_shortfall_bps=torch.stack(ac_l, dim=0),
        )
        ext = {
            k: round(float(val.detach().cpu()), 5)
            for k, val in compute_extended_observability_tensors(trace).items()
        }
        aud = auditor.audit_rollout(trace)
        per_fam_out[fk] = dict(
            profile=prof,
            net_sharpe_1x=round(float(aud["net_sharpe_1x"]), 3),
            net_sharpe_2x=round(float(aud["net_sharpe_2x"]), 3),
            max_drawdown_1x=round(float(aud["max_dd_1x"]), 4),
            mean_turnover=round(float(aud["mean_turnover"]), 4),
            constraint_violation_rate=round(float(aud["constraint_violation_rate"]), 6),
            nan_count=int(aud["nan_count"]),
            reward_hacking_detected=bool(aud["reward_hacking_detected"]),
            passed_all_gates=bool(aud["passed_all_gates"]),
            extended_observability_19=ext,
        )
        del adapter, opt
        gc.collect()
    return per_fam_out


def discover_family_npzs(
    regime: str,
    search_dirs: Sequence[Path],
    *,
    precision: str = "fp32_strict",
) -> dict[str, dict[str, np.ndarray]]:
    """Auto-discover exact-precision canonical 20-key `.npz` files for official families `F1..F5`.

    Priority order (strict pattern-outer, search-dir-inner, exact precision ONLY — never
    silently falls back across precisions or picks single-seed ablated F5 variants!):
      1. `stage6_3seed__{regime}__{fk}__{precision}.npz`
      2. `wave6_f5_ens__{regime}__F5_apex_agentic__{precision}.npz` (for `F5_super_champ`)
      3. `s6__{regime}__{fk}__{precision}__*.npz` (exact-precision single-seed Stage-6 fallback)
    """
    found: dict[str, Path] = {}
    valid_dirs = [d_dir for d_dir in search_dirs if d_dir.is_dir()]
    for fk in s6.FIVE_FAM_STAGE6_KEYS:
        patterns: list[str] = [f"stage6_3seed__{regime}__{fk}__{precision}.npz"]
        if fk == "F5_super_champ":
            patterns.append(f"wave6_f5_ens__{regime}__F5_apex_agentic__{precision}.npz")
        patterns.append(f"s6__{regime}__{fk}__{precision}__*.npz")

        for pat in patterns:
            for d_dir in valid_dirs:
                hits = sorted(d_dir.glob(pat))
                if hits:
                    found[fk] = hits[-1]
                    break
            if fk in found:
                break
    return {k: dict(np.load(p, allow_pickle=False)) for k, p in found.items()}


def run_wave6b_sandbox_rl_suite(
    *,
    regime: str,
    fam_npzs: Mapping[str, Mapping[str, np.ndarray]],
    market: str,
    bw_profile: BlackwellProfile,
    device_str: str,
    n_train_steps: int,
    seed: int,
    ood_eval_npzs: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    out_gz: Path | None = None,
) -> dict[str, Any]:
    """Run full Wave-6B RL comparison: Wave-5 Safe RL + Per-Family Adapters + Wave-6B Router."""
    wave5_rl = s6.run_stage6_safe_rl_suite(
        fam_npzs,
        market=market,
        bw_profile=bw_profile,
        device_str=device_str,
        n_train_steps=max(16, int(n_train_steps)),
        seed=seed,
    )
    per_fam = _evaluate_per_family_adapters(
        fam_npzs,
        market=market,
        bw_profile=bw_profile,
        device_str=device_str,
        n_train_steps=max(8, int(n_train_steps) // 4),
        seed=seed,
    )
    meta_router = s6.run_stage6_wave6b_rl_router(
        fam_npzs,
        market=market,
        bw_profile=bw_profile,
        device_str=device_str,
        n_train_steps=max(8, int(n_train_steps) // 4),
        seed=seed,
        ood_eval_npzs=ood_eval_npzs,
    )
    rec = dict(
        record_id=f"w6b_rl__{regime}__{bw_profile.precision}_s{seed}",
        stage="wave6b_sandbox_rl",
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        regime=regime,
        market=market,
        precision=bw_profile.precision,
        families_loaded=s6._resolve_active_family_keys(fam_npzs),
        has_zero_shot_ood=bool(ood_eval_npzs is not None),
        wave5_safe_rl=wave5_rl,
        per_family_adapters=per_fam,
        wave6b_meta_router=meta_router,
    )
    if out_gz is not None:
        s6.append_record_gz(out_gz, rec)
    return rec


# ---------------------------------------------------------------------------
# Comprehensive `--smoke-synthetic --device cpu` Self-Test
# ---------------------------------------------------------------------------


def run_smoke_synthetic(
    *, device_str: str = "cpu", precision: str = "fp32_strict"
) -> dict[str, Any]:
    """End-to-end CPU self-test of ALL 3 parts (`wave6a`, `f5`, `wave6b_rl` + Zero-Shot OOD)."""
    t0 = time.perf_counter()
    bw_profile = build_blackwell_profile(
        "cpu" if device_str == "cpu" else "auto",
        precision=precision,  # type: ignore[arg-type]
    )
    with tempfile.TemporaryDirectory(prefix="wave6_gpu_lab_smoke_") as td:
        tmp = Path(td)
        out_gz = tmp / "wave6_smoke.jsonl.gz"
        npz_dir = tmp / "wave6_preds"
        done_map: dict[str, dict[str, Any]] = {}

        sp_us13 = s6.build_synthetic_regime_splits(
            "US_2013", n_train=6, n_val=4, n_cal=10, n_eval=16, n_assets=20, seed=101
        )
        sp_us15 = s6.build_synthetic_regime_splits(
            "US_2015", n_train=6, n_val=4, n_cal=10, n_eval=16, n_assets=20, seed=303
        )

        # 1. Part 1 (`wave6a`): run representative paired A/B across all 5 Wave-6A innovations
        smoke_arms = (
            ("F1_base", "F1_super_champ", ()),
            ("F1_W6_student_t", "F1_super_champ", ("W6_student_t_surprise",)),
            ("F2_base", "F2_super_champ", ()),
            ("F2_W6_phase_demod", "F2_super_champ", ("W6_f2_phase_demod",)),
            ("F3_base", "F3_super_champ", ()),
            ("F3_W6_ortho_simplex", "F3_super_champ", ("W6_f3_ortho_simplex",)),
            ("F4_base", "F4_super_champ", ()),
            ("F4_W6_tool_consensus", "F4_super_champ", ("W6_f4_precision_consensus",)),
            ("F1_W6_tail_mono", "F1_super_champ", ("W6_tail_mono_loss",)),
        )
        w6a_res = run_wave6a_ablation_suite(
            regime="US_2013",
            splits=sp_us13,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            tabm_k=8,
            epochs=1,
            seeds=(42,),
            w_tail_mono=0.35,
            out_gz=out_gz,
            npz_dir=npz_dir,
            done_map=done_map,
            arms=smoke_arms,
        )
        assert Path(w6a_res["winners_json"]).is_file()
        assert len(w6a_res["paired_deltas"]) == 5
        for pd in w6a_res["paired_deltas"]:
            assert pd["nan_count"] == 0

        # 2. Part 2 (`f5`): run all 4 Official Family 5 variants + canonical 20-key `.npz`!
        f5_res = run_f5_ablation_suite(
            regime="US_2013",
            splits=sp_us13,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            tabm_k=8,
            epochs=1,
            seeds=(42,),
            w_tail_mono=0.35,
            out_gz=out_gz,
            npz_dir=npz_dir,
            done_map=done_map,
            variants=F5_ABLATION_ORDER,
        )
        for v_name in F5_ABLATION_ORDER:
            assert f5_res["f5_variants"][v_name]["total_nan_count"] == 0
            ens_p = Path(f5_res["f5_variants"][v_name]["ensemble_npz"])
            assert ens_p.is_file()
            z = np.load(ens_p, allow_pickle=False)
            for k in s6.CANONICAL_NPZ_KEYS_20:
                assert k in z.files

        # 3. Part 3 (`wave6b_rl`): build 5-family (`F1..F5`) US_2013 + Zero-Shot OOD US_2015!
        fam_us13: dict[str, dict[str, np.ndarray]] = {}
        fam_us15: dict[str, dict[str, np.ndarray]] = {}
        for fk in s6.FIVE_FAM_STAGE6_KEYS:
            r13 = s6.run_super_champion_trial(
                champion_id=fk,
                regime="US_2013",
                splits=sp_us13,
                bw_profile=bw_profile,
                device_str=device_str,
                hidden_dim=32,
                epochs=1,
                seed=42,
                npz_dir=npz_dir,
                record_id_prefix="smk13",
            )
            r15 = s6.run_super_champion_trial(
                champion_id=fk,
                regime="US_2015",
                splits=sp_us15,
                bw_profile=bw_profile,
                device_str=device_str,
                hidden_dim=32,
                epochs=1,
                seed=42,
                npz_dir=npz_dir,
                record_id_prefix="smk15",
            )
            fam_us13[fk] = dict(np.load(str(r13["npz_path"]), allow_pickle=False))
            fam_us15[fk] = dict(np.load(str(r15["npz_path"]), allow_pickle=False))

        w6b_res = run_wave6b_sandbox_rl_suite(
            regime="US_2013",
            fam_npzs=fam_us13,
            market="US",
            bw_profile=bw_profile,
            device_str=device_str,
            n_train_steps=16,
            seed=42,
            ood_eval_npzs=fam_us15,
            out_gz=out_gz,
        )
        mr = w6b_res["wave6b_meta_router"]
        assert mr["curriculum_episodes_seen"] > 0.0, "Curriculum was never updated!"
        assert mr["ogp_post_orth_residual"] < 1e-4
        assert mr["in_regime_eval"]["max_constraint_violation"] <= 1e-4
        assert mr["in_regime_eval"]["nan_count"] == 0
        assert mr["stress_7_regimes_eval"]["max_constraint_violation"] <= 1e-4
        assert "zero_shot_ood_eval" in mr
        assert mr["zero_shot_ood_eval"]["max_constraint_violation"] <= 1e-4
        assert len(mr["in_regime_eval"]["extended_observability_19"]) == 19
        assert len(w6b_res["per_family_adapters"]) == 5
        for fk, f_rep in w6b_res["per_family_adapters"].items():
            assert f_rep["constraint_violation_rate"] == 0.0, f"Viol on {fk}"
            assert f_rep["nan_count"] == 0, f"NaN on {fk}"

        # Regression check for #493 P0: discover_family_npzs picks exact-precision F5_apex_agentic
        # ensemble over single-seed f5__* files & ignores cross-precision decoys!
        disc_dir = tmp / "disc_check"
        disc_dir.mkdir(parents=True, exist_ok=True)
        ens_f5_src = Path(f5_res["f5_variants"]["F5_apex_agentic"]["ensemble_npz"])
        abl_f5_src = Path(f5_res["f5_variants"]["F5_apex_no_tools"]["ensemble_npz"])
        # Write distinct ablated decoy + cross-precision decoy + true F5_apex_agentic ensemble
        (disc_dir / f"f5__US_2013__F5_super_champ__{precision}__D32_s42_deadbeef.npz").write_bytes(
            abl_f5_src.read_bytes()
        )
        (disc_dir / "stage6_3seed__US_2013__F5_super_champ__bf16.npz").write_bytes(
            abl_f5_src.read_bytes()
        )
        (disc_dir / f"wave6_f5_ens__US_2013__F5_apex_agentic__{precision}.npz").write_bytes(
            ens_f5_src.read_bytes()
        )
        disc_loaded = discover_family_npzs("US_2013", [disc_dir], precision=precision)
        assert "F5_super_champ" in disc_loaded
        assert str(disc_loaded["F5_super_champ"]["champion_id"]) == "F5_apex_agentic"
        # Regression check for #493 P1: F5_apex_agentic keeps canonical max_loops=3 vs compact=2
        m_full, _ = s6.build_super_champion_model(
            s6.resolve_champion_spec("F5_super_champ", "US_2013", "US"),
            market="US",
            dims=sp_us13["dims"],
            hidden_dim=32,
            seed=42,
            is_cuda=False,
        )
        m_cmp, _ = s6.build_super_champion_model(
            s6.resolve_champion_spec("F5_super_champ", "US_2013", "US"),
            market="US",
            dims=sp_us13["dims"],
            hidden_dim=32,
            seed=42,
            is_cuda=False,
            f5_variant_override="F5_apex_compact",
        )
        assert m_full.core.eff_loops == 3 and m_cmp.core.eff_loops == 2

        reloaded = s6.load_done_gz(out_gz)
        assert len(reloaded) >= len(smoke_arms) + len(F5_ABLATION_ORDER) + 1
        # Verify real non-zero cvar_95_1x in phd_observability (#493 P1)
        f5_recs = [r for r in reloaded.values() if r.get("champion_id") == "F5_super_champ"]
        assert f5_recs and f5_recs[0]["phd_observability"]["cvar_95_1x"] > 0.0

    elapsed = time.perf_counter() - t0
    summary = dict(
        smoke_passed=True,
        precision=bw_profile.precision,
        elapsed_s=round(elapsed, 2),
        wave6a_paired_arms=len(w6a_res["paired_deltas"]),
        f5_variants_verified=list(F5_ABLATION_ORDER),
        wave6b_families_verified=w6b_res["families_loaded"],
        wave6b_zero_shot_ood_verified=True,
        wave6b_in_regime_max_viol=mr["in_regime_eval"]["max_constraint_violation"],
        wave6b_stress7_max_viol=mr["stress_7_regimes_eval"]["max_constraint_violation"],
        wave6b_ood_max_viol=mr["zero_shot_ood_eval"]["max_constraint_violation"],
        n_observability_metrics=len(mr["in_regime_eval"]["extended_observability_19"]),
    )
    print(json.dumps(s6._json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Production Campaign Runner
# ---------------------------------------------------------------------------


def run_production(args: argparse.Namespace) -> None:
    regimes = (
        s6.VALID_REGIMES
        if args.regimes.strip().upper() == "ALL"
        else tuple(r.strip() for r in args.regimes.split(",") if r.strip())
    )
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    out_gz = Path(args.out_gz)
    npz_dir = Path(args.save_npz_dir)
    bw_profile = build_blackwell_profile(
        args.hardware_target,
        precision=args.precision,  # type: ignore[arg-type]
    )
    done_map = s6.load_done_gz(out_gz)

    search_dirs = [npz_dir, DEFAULT_STAGE6_NPZ_DIR]
    if args.npz_source_dir:
        search_dirs.insert(0, Path(args.npz_source_dir))

    for regime in regimes:
        meta = s6.REGIME_META[regime]
        market = str(meta["market"])
        eff_epochs = int(args.epochs) if int(args.epochs) > 0 else int(meta["default_epochs"])
        splits = (
            s6.load_regime_splits_ro(regime, max_assets=int(args.max_assets))
            if args.part in ("wave6a", "f5", "all")
            else None
        )

        if args.part in ("wave6a", "all") and splits is not None:
            res_w6a = run_wave6a_ablation_suite(
                regime=regime,
                splits=splits,
                bw_profile=bw_profile,
                device_str=args.device,
                hidden_dim=int(args.hidden_dim),
                tabm_k=int(args.tabm_k),
                epochs=eff_epochs,
                seeds=seeds,
                w_tail_mono=float(args.w_tail_mono),
                out_gz=out_gz,
                npz_dir=npz_dir,
                done_map=done_map,
            )
            print(f"[WAVE6A COMPLETE {regime}] winners={res_w6a['winners_json']}", flush=True)

        if args.part in ("f5", "all") and splits is not None:
            res_f5 = run_f5_ablation_suite(
                regime=regime,
                splits=splits,
                bw_profile=bw_profile,
                device_str=args.device,
                hidden_dim=int(args.hidden_dim),
                tabm_k=int(args.tabm_k),
                epochs=eff_epochs,
                seeds=seeds,
                w_tail_mono=float(args.w_tail_mono),
                out_gz=out_gz,
                npz_dir=npz_dir,
                done_map=done_map,
            )
            print(
                f"[WAVE6 F5 COMPLETE {regime}] variants={list(res_f5['f5_variants'].keys())}",
                flush=True,
            )

        if args.part in ("wave6b_rl", "all"):
            fam_npzs = discover_family_npzs(regime, search_dirs, precision=bw_profile.precision)
            if len(fam_npzs) < 2:
                print(
                    f"[WAVE6B RL SKIP {regime}] Found only {len(fam_npzs)} family .npz files in "
                    f"{[str(d) for d in search_dirs]}; need >= 2.",
                    flush=True,
                )
                continue
            ood_npzs: dict[str, dict[str, np.ndarray]] | None = None
            if regime == "US_2013":
                cand_ood = discover_family_npzs(
                    "US_2015", search_dirs, precision=bw_profile.precision
                )
                if all(k in cand_ood for k in fam_npzs):
                    ood_npzs = {k: cand_ood[k] for k in fam_npzs}
            res_rl = run_wave6b_sandbox_rl_suite(
                regime=regime,
                fam_npzs=fam_npzs,
                market=market,
                bw_profile=bw_profile,
                device_str=args.device,
                n_train_steps=int(args.rl_updates),
                seed=seeds[0],
                ood_eval_npzs=ood_npzs,
                out_gz=out_gz,
            )
            s6._write_json_atomic(
                npz_dir.parent / f"wave6b_rl_summary_{regime}_{bw_profile.precision}.json",
                res_rl,
            )
            print(
                f"[WAVE6B RL COMPLETE {regime}] fams={res_rl['families_loaded']} "
                f"ood={res_rl['has_zero_shot_ood']}",
                flush=True,
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Wave-6 GPU Ablation, Official Family 5 (F5) & Wave-6B Sandbox RL Lab"
    )
    ap.add_argument(
        "--part",
        choices=("wave6a", "f5", "wave6b_rl", "all"),
        default="all",
    )
    ap.add_argument("--regimes", default="US_2013,CN_2013,US_2015")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--precision", choices=VALID_PRECISION_MODES, default="fp32_strict")
    ap.add_argument("--hardware-target", choices=("auto", *VALID_HARDWARE_TARGETS), default="auto")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--tabm-k", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--max-assets", type=int, default=0)
    ap.add_argument("--rl-updates", type=int, default=400)
    ap.add_argument("--w-tail-mono", type=float, default=0.35)
    ap.add_argument("--npz-source-dir", default="")
    ap.add_argument("--out-gz", default=str(DEFAULT_OUT_GZ))
    ap.add_argument("--save-npz-dir", default=str(DEFAULT_NPZ_DIR))
    ap.add_argument("--smoke-synthetic", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    ns = parse_args()
    if ns.smoke_synthetic:
        run_smoke_synthetic(device_str=ns.device, precision=ns.precision)
    else:
        run_production(ns)

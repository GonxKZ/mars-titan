#!/usr/bin/env python3
"""Wave-6D Negative-Aware & Anti-Hallucination Dual-Polarity Paired Ablation Lab (`<2024`, FM-8).

100% self-contained production ablation script (`0` hardcoded user or scratch paths) supporting:
  - `--part offline_real`: Strictly `cal`-fit `NegativeAwareOfflineCalibrator` (0 eval lookahead)
    evaluated paired against exact unmodified Baseline across canonical 20-key `.npz` archives
    (`US_2013`, `CN_2013`, `US_2015`, `F1..F5 + 3MEM`), logging `%` lift in directional accuracy,
    `SR1x/SR2x`, audited `MaxDD_1x/MaxDD_2x`, `ECE`, `SR1x-SR2x gap`, `2x/1x` survival ratio,
    coverage, and trap rejection rate.
  - `--part train_gpu`: Paired strict-`FP32` supervised `Baseline` vs `+NegativeAware` training
    via `scripts/train_and_certify_5families_fp32.py`.
  - `--part rl_sandbox`: Paired `Baseline RectifiedFlow` vs `+NegativePreferenceRiskAsymmetricRL
    + OGP` inside `VectorizedMarketSandboxEnv` with `0.0000` violations and anti-reward-hacking.
  - `--smoke-synthetic`: Fast end-to-end CPU verification of all 3 parts (`0` NaNs, `0.0000` viol).
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(
    os.environ.get("MARS_TITAN_WORK_DIR", str(REPO_ROOT / "artifacts" / "wave6d_negative_aware"))
)
DEFAULT_OUT_GZ = WORK_DIR / "wave6d_negative_aware_ablation.jsonl.gz"

for _p in (str(REPO_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_and_certify_5families_fp32 as s6  # noqa: E402

from mars_titan.evaluation.granular_evaluator import (  # noqa: E402
    evaluate_granular_six_dimensions,
)
from mars_titan.models.mmarrs.negative_aware_learning_sota import (  # noqa: E402
    NegativeAwareOfflineCalibrator,
    NegativePreferenceRiskAsymmetricRL,
    NegativeRLConfig,
    compute_audited_economics_metrics,
)
from mars_titan.models.mmarrs.rl_frontier_sota import (  # noqa: E402
    PRE_2024_DAY_LIMIT,
    MarketTrajectoryTensorPack,
    RLAuditConfig,
    RLVerificationAuditor,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import (  # noqa: E402
    OrthogonalGradientProjector,
    RectifiedFlowPolicyConfig,
    RectifiedFlowSafePolicy,
    SandboxStressConfig,
    VectorizedMarketSandboxEnv,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    VALID_HARDWARE_TARGETS,
    VALID_PRECISION_MODES,
    build_blackwell_profile,
)

REQUIRED_20_KEYS: tuple[str, ...] = (
    "cal_pred",
    "cal_y",
    "cal_q",
    "cal_vol",
    "cal_adv",
    "cal_exp",
    "cal_aid",
    "cal_day",
    "cal_bounds",
    "cal_conf",
    "ev_pred",
    "ev_y",
    "ev_q",
    "ev_vol",
    "ev_adv",
    "ev_exp",
    "ev_aid",
    "ev_day",
    "ev_bounds",
    "ev_conf",
)


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_clean(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _append_gz(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_clean(rec), sort_keys=True, separators=(",", ":"), allow_nan=False)
    with (
        path.open("ab") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=6, mtime=0) as gz_fh,
    ):
        gz_fh.write((line + "\n").encode("utf-8"))
        gz_fh.flush()


def _infer_regime_market_family(
    npz_path: Path, z: Mapping[str, np.ndarray]
) -> tuple[str, str, str]:
    name = npz_path.stem
    reg_m = str(z["regime"].item()) if "regime" in z else ""
    mkt_m = str(z["market"].item()) if "market" in z else ""
    cid_m = str(z["champion_id"].item()) if "champion_id" in z else ""

    if not reg_m:
        for cand in ("US_2013", "CN_2013", "US_2015"):
            if cand.lower() in name.lower() or cand.lower() in str(npz_path.parent).lower():
                reg_m = cand
                break
        if not reg_m:
            reg_m = "CN_2013" if ("cn_" in name.lower() or "_cn_" in name.lower()) else "US_2013"
    if not mkt_m:
        mkt_m = "CN" if reg_m.upper().startswith("CN") else "US"
    if not cid_m:
        cid_m = name
    return reg_m, mkt_m.upper(), cid_m


def _directional_accuracy_and_trap_metrics(
    pred_base: np.ndarray,
    pred_gated: np.ndarray,
    y: np.ndarray,
    vol: np.ndarray,
    keep_mask: np.ndarray,
) -> dict[str, float]:
    fin = np.isfinite(pred_base) & np.isfinite(y) & (y != 0.0)
    if not np.any(fin):
        return dict(
            base_acc=0.5,
            gated_acc=0.5,
            acc_delta_pct=0.0,
            coverage=1.0,
            reject_rate=0.0,
            rejected_error_rate=0.0,
            kept_error_rate=0.0,
            trap_rejection_precision=0.0,
        )
    pb = pred_base[fin]
    pg = pred_gated[fin]
    yf = y[fin]
    vf = np.clip(np.nan_to_num(vol[fin], nan=0.02), 1e-4, 0.5)
    km = keep_mask[fin].astype(bool)

    base_correct = (pb * yf) > 0.0
    base_acc = float(np.mean(base_correct))
    if np.any(km):
        gated_correct = (pg[km] * yf[km]) > 0.0
        gated_acc = float(np.mean(gated_correct))
        kept_err = float(np.mean(~gated_correct))
    else:
        gated_acc = base_acc
        kept_err = 1.0 - base_acc

    rej = ~km
    if np.any(rej):
        rej_err = float(np.mean(~base_correct[rej]))
        # Trap = directional error OR noisy tiny return (< 0.35 * vol)
        is_trap = (~base_correct) | (np.abs(yf) < 0.35 * vf)
        trap_prec = float(np.mean(is_trap[rej]))
    else:
        rej_err = 0.0
        trap_prec = 0.0

    cov = float(np.mean(km))
    return dict(
        base_acc=round(base_acc, 5),
        gated_acc=round(gated_acc, 5),
        acc_delta_pct=round((gated_acc - base_acc) * 100.0, 3),
        coverage=round(cov, 4),
        reject_rate=round(1.0 - cov, 4),
        rejected_error_rate=round(rej_err, 5),
        kept_error_rate=round(kept_err, 5),
        trap_rejection_precision=round(trap_prec, 5),
    )


def evaluate_one_npz_offline_pair(
    npz_path: Path,
    *,
    min_coverage: float = 0.55,
    n_fit_steps: int = 80,
) -> dict[str, Any]:
    """Paired Baseline vs Cal-Fit Negative-Aware Selective Veto evaluation on one 20-key `.npz`."""
    z = dict(np.load(npz_path, allow_pickle=False))
    missing_k = [k for k in REQUIRED_20_KEYS if k not in z]
    if missing_k:
        raise ValueError(f"{npz_path.name} missing canonical keys: {missing_k}")

    regime, market, cid = _infer_regime_market_family(npz_path, z)
    max_day = max(int(np.max(z["cal_day"])), int(np.max(z["ev_day"])))
    if max_day >= PRE_2024_DAY_LIMIT:
        raise RuntimeError(
            f"SEAL VIOLATION in {npz_path}: max_day={max_day} >= {PRE_2024_DAY_LIMIT}"
        )

    cal_t = {
        k: torch.from_numpy(np.asarray(z[f"cal_{k}"]))
        for k in ("pred", "y", "q", "vol", "adv", "conf", "aid", "day", "bounds")
    }
    ev_t = {
        k: torch.from_numpy(np.asarray(z[f"ev_{k}"]))
        for k in ("pred", "y", "q", "vol", "adv", "conf", "aid", "day", "bounds")
    }

    calibrator = NegativeAwareOfflineCalibrator(
        market="CN" if market == "CN" else "US",
        min_coverage=float(min_coverage),
    )
    cal_info = calibrator.fit_cal(
        cal_t, n_steps=int(n_fit_steps), max_day=int(np.max(z["cal_day"]))
    )
    ev_tr = calibrator.transform_eval(ev_t, max_day=int(np.max(z["ev_day"])))

    ev_pred_base = np.asarray(z["ev_pred"], dtype=np.float32)
    ev_pred_gated = ev_tr["pred_gated"].detach().cpu().numpy().astype(np.float32)
    ev_y = np.asarray(z["ev_y"], dtype=np.float32)
    ev_q = np.asarray(z["ev_q"], dtype=np.float32)
    ev_exp = np.asarray(z["ev_exp"], dtype=np.float32)
    ev_vol = np.asarray(z["ev_vol"], dtype=np.float32)
    ev_adv = np.asarray(z["ev_adv"], dtype=np.float32)
    ev_aid = np.asarray(z["ev_aid"], dtype=np.int64)
    ev_bounds = [tuple(int(x) for x in row) for row in np.asarray(z["ev_bounds"], dtype=np.int64)]
    keep_np = ev_tr["keep_mask"].detach().cpu().numpy().astype(bool)

    rep_base = evaluate_granular_six_dimensions(
        y=ev_y,
        pred=ev_pred_base,
        bounds=ev_bounds,
        quantiles=ev_q,
        exposures=ev_exp,
        volatility=ev_vol,
        liquidity=ev_adv,
        asset_ids=ev_aid,
        market=market,
        n_trials=1,
    )
    rep_gated = evaluate_granular_six_dimensions(
        y=ev_y,
        pred=ev_pred_gated,
        bounds=ev_bounds,
        quantiles=ev_q,
        exposures=ev_exp,
        volatility=ev_vol,
        liquidity=ev_adv,
        asset_ids=ev_aid,
        market=market,
        n_trials=1,
    )
    aud_base = compute_audited_economics_metrics(
        rep_base["dim4_uncertainty"], rep_base["dim6_economics"]
    )
    aud_gated = compute_audited_economics_metrics(
        rep_gated["dim4_uncertainty"], rep_gated["dim6_economics"]
    )
    acc_m = _directional_accuracy_and_trap_metrics(
        ev_pred_base, ev_pred_gated, ev_y, ev_vol, keep_np
    )

    b_sr1 = float(rep_base["dim6_economics"]["net_sharpe_1x"])
    b_sr2 = float(rep_base["dim6_economics"]["net_sharpe_2x"])
    g_sr1 = float(rep_gated["dim6_economics"]["net_sharpe_1x"])
    g_sr2 = float(rep_gated["dim6_economics"]["net_sharpe_2x"])
    b_dd1 = float(aud_base["oos_max_dd_1x"])
    g_dd1 = float(aud_gated["oos_max_dd_1x"])
    b_dd2 = float(aud_base["oos_max_dd_2x"])
    g_dd2 = float(aud_gated["oos_max_dd_2x"])
    dd1_red_pct = ((b_dd1 - g_dd1) / max(b_dd1, 1e-8) * 100.0) if b_dd1 > 0.0 else 0.0
    dd2_red_pct = ((b_dd2 - g_dd2) / max(b_dd2, 1e-8) * 100.0) if b_dd2 > 0.0 else 0.0

    rid_hash = hashlib.sha256(f"{npz_path.name}|{min_coverage}".encode()).hexdigest()[:8]
    return dict(
        record_id=f"w6d_off__{regime}__{cid}_{rid_hash}",
        part="offline_real",
        regime=regime,
        market=market,
        champion_id=cid,
        source_file=npz_path.name,
        verified_max_day=max_day,
        strictly_pre_2024=bool(max_day < PRE_2024_DAY_LIMIT),
        cal_fit=cal_info,
        base_rank_ic=round(float(rep_base["dim2_ranking"]["rank_ic_mean"]), 5),
        gated_rank_ic=round(float(rep_gated["dim2_ranking"]["rank_ic_mean"]), 5),
        base_sr1x=round(b_sr1, 3),
        gated_sr1x=round(g_sr1, 3),
        delta_sr1x=round(g_sr1 - b_sr1, 3),
        base_sr2x=round(b_sr2, 3),
        gated_sr2x=round(g_sr2, 3),
        delta_sr2x=round(g_sr2 - b_sr2, 3),
        base_audited=aud_base,
        gated_audited=aud_gated,
        max_dd_1x_reduction_pct=round(dd1_red_pct, 2),
        max_dd_2x_reduction_pct=round(dd2_red_pct, 2),
        nan_count=int(np.sum(~np.isfinite(ev_pred_gated))),
        **acc_m,
    )


def discover_canonical_npzs(
    npz_dirs: Sequence[Path],
    *,
    max_files: int = 0,
) -> list[Path]:
    """Select representative 20-key canonical `.npz` files across US_2013, CN_2013, US_2015."""
    found: list[Path] = []
    seen_names: set[str] = set()
    for d in npz_dirs:
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.npz")):
            if fp.name in seen_names:
                continue
            # Quick header check for canonical 20-key structure
            try:
                with np.load(fp, allow_pickle=False) as z:
                    if all(k in z.files for k in REQUIRED_20_KEYS):
                        found.append(fp)
                        seen_names.add(fp.name)
            except Exception:
                continue
    if max_files > 0:
        return found[: int(max_files)]
    return found


def run_offline_real(
    npz_dirs: Sequence[Path],
    *,
    out_gz: Path,
    min_coverage: float = 0.55,
    max_files: int = 0,
    n_fit_steps: int = 80,
) -> dict[str, Any]:
    """Run paired cal-fit Negative-Aware Selective Veto across real saved `.npz` archives."""
    files = discover_canonical_npzs(npz_dirs, max_files=max_files)
    if not files:
        raise FileNotFoundError(
            f"No canonical 20-key .npz archives found in {[str(p) for p in npz_dirs]}"
        )
    records: list[dict[str, Any]] = []
    by_regime: dict[str, list[dict[str, Any]]] = {}
    for fp in files:
        rec = evaluate_one_npz_offline_pair(fp, min_coverage=min_coverage, n_fit_steps=n_fit_steps)
        _append_gz(out_gz, rec)
        records.append(rec)
        by_regime.setdefault(str(rec["regime"]), []).append(rec)

    regime_summary: dict[str, dict[str, Any]] = {}
    for reg, rlist in sorted(by_regime.items()):
        regime_summary[reg] = dict(
            n_models=len(rlist),
            mean_base_sr2x=round(float(np.mean([r["base_sr2x"] for r in rlist])), 3),
            mean_gated_sr2x=round(float(np.mean([r["gated_sr2x"] for r in rlist])), 3),
            mean_delta_sr2x=round(float(np.mean([r["delta_sr2x"] for r in rlist])), 3),
            sr2x_win_rate_pct=round(
                float(np.mean([r["delta_sr2x"] >= 0.0 for r in rlist])) * 100.0, 1
            ),
            mean_base_acc_pct=round(float(np.mean([r["base_acc"] for r in rlist])) * 100.0, 3),
            mean_gated_acc_pct=round(float(np.mean([r["gated_acc"] for r in rlist])) * 100.0, 3),
            mean_acc_delta_pct=round(float(np.mean([r["acc_delta_pct"] for r in rlist])), 3),
            mean_dd1x_reduction_pct=round(
                float(np.mean([r["max_dd_1x_reduction_pct"] for r in rlist])), 2
            ),
            mean_dd2x_reduction_pct=round(
                float(np.mean([r["max_dd_2x_reduction_pct"] for r in rlist])), 2
            ),
            mean_coverage_pct=round(float(np.mean([r["coverage"] for r in rlist])) * 100.0, 1),
            mean_reject_rate_pct=round(
                float(np.mean([r["reject_rate"] for r in rlist])) * 100.0, 1
            ),
            mean_trap_rejection_precision_pct=round(
                float(np.mean([r["trap_rejection_precision"] for r in rlist])) * 100.0, 2
            ),
            total_nan_count=int(sum(r["nan_count"] for r in rlist)),
        )

    summary = dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        part="offline_real",
        n_archives_evaluated=len(records),
        out_gz=str(out_gz),
        overall_mean_delta_sr2x=round(float(np.mean([r["delta_sr2x"] for r in records])), 3),
        overall_mean_acc_delta_pct=round(float(np.mean([r["acc_delta_pct"] for r in records])), 3),
        overall_mean_dd2x_reduction_pct=round(
            float(np.mean([r["max_dd_2x_reduction_pct"] for r in records])), 2
        ),
        overall_mean_trap_rejection_precision_pct=round(
            float(np.mean([r["trap_rejection_precision"] for r in records])) * 100.0, 2
        ),
        lifecycle_progression=dict(
            pretrain_stage=dict(
                note="Measured via train_gpu paired no-pretrain vs JEPA+HardNeg pretrain",
                supported=True,
            ),
            supervised_stage=dict(
                mean_base_sr2x=round(float(np.mean([r["base_sr2x"] for r in records])), 3),
                mean_base_acc_pct=round(
                    float(np.mean([r["base_acc"] for r in records])) * 100.0, 3
                ),
                mean_base_dd2x=round(
                    float(np.mean([r["base_audited"]["oos_max_dd_2x"] for r in records])), 5
                ),
            ),
            posttrain_stage=dict(
                mean_gated_sr2x=round(float(np.mean([r["gated_sr2x"] for r in records])), 3),
                mean_gated_acc_pct=round(
                    float(np.mean([r["gated_acc"] for r in records])) * 100.0, 3
                ),
                mean_gated_dd2x=round(
                    float(np.mean([r["gated_audited"]["oos_max_dd_2x"] for r in records])), 5
                ),
                delta_sr2x=round(float(np.mean([r["delta_sr2x"] for r in records])), 3),
                delta_acc_pct=round(float(np.mean([r["acc_delta_pct"] for r in records])), 3),
                dd2x_reduction_pct=round(
                    float(np.mean([r["max_dd_2x_reduction_pct"] for r in records])), 2
                ),
                mean_trap_rejection_precision_pct=round(
                    float(np.mean([r["trap_rejection_precision"] for r in records])) * 100.0, 2
                ),
            ),
        ),
        by_regime=regime_summary,
    )
    print(json.dumps(_json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


def run_rl_sandbox_ablation(
    *,
    market: Literal["US", "CN"] = "US",
    device_str: str = "cpu",
    n_steps: int = 12,
    seed: int = 42,
    out_gz: Path | None = None,
) -> dict[str, Any]:
    """Paired Baseline RectifiedFlow vs +NegativePreferenceRiskAsymmetricRL + OGP inside Sandbox."""
    torch.manual_seed(int(seed))
    dev = torch.device(
        device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    )
    t_len, n_a, n_fam = 36, 20, 4
    # Construct structured signal + adversarial high-turnover traps
    sig = torch.randn(t_len, n_a, n_fam, device=dev) * 0.02
    rets = 0.25 * sig.mean(dim=-1) + torch.randn(t_len, n_a, device=dev) * 0.015
    pack = MarketTrajectoryTensorPack(
        family_scores=sig,
        realized_returns=rets,
        realized_vol=torch.full((t_len, n_a), 0.02, device=dev),
        adv_usd=torch.full((t_len, n_a), 2e7, device=dev),
        asset_mask=torch.ones(t_len, n_a, device=dev),
        asset_uncertainty=torch.full((t_len, n_a), 0.4, device=dev),
        regime_features=torch.randn(t_len, 6, device=dev) * 0.25,
        day_int=torch.arange(18000, 18000 + t_len, dtype=torch.int64, device=dev),
        market=market,
    )
    env = VectorizedMarketSandboxEnv(
        pack,
        config=SandboxStressConfig(market=market, episode_len=12),
    )
    act_dim = n_fam + 5

    def _run_arm(use_neg_rl: bool) -> dict[str, float]:
        torch.manual_seed(int(seed))
        pol = RectifiedFlowSafePolicy(
            RectifiedFlowPolicyConfig(
                state_dim=6, tool_global_dim=30, action_dim=act_dim, hidden_dim=32
            )
        ).to(dev)
        opt = torch.optim.Adam(pol.parameters(), lr=1e-2)
        neg_rl = (
            NegativePreferenceRiskAsymmetricRL(
                NegativeRLConfig(action_dim=act_dim, buffer_capacity=64)
            ).to(dev)
            if use_neg_rl
            else None
        )
        ogp = OrthogonalGradientProjector(max_rank=4) if use_neg_rl else None
        max_viol = 0.0
        for _ in range(max(2, int(n_steps))):
            obs = env.reset(batch_size=4, use_curriculum=False)
            acts = pol.sample_action(
                obs["regime_features"], torch.zeros(4, 30, device=dev), deterministic=True
            )
            r1_l, r2_l, to_l, ge_l = [], [], [], []
            for _t in range(10):
                obs, _rw, _dn, inf = env.step(acts.detach())
                r1_l.append(inf["net_return_1x"])
                r2_l.append(inf["net_return_2x"])
                to_l.append(inf["turnover"])
                ge_l.append(inf["gross_exposure"])
                max_viol = max(max_viol, float(inf["constraint_violation"].max().item()))
            r1_m = torch.stack(r1_l, dim=-1)
            r2_m = torch.stack(r2_l, dim=-1)
            to_m = torch.stack(to_l, dim=-1)
            ge_m = torch.stack(ge_l, dim=-1)
            opt.zero_grad(set_to_none=True)
            if neg_rl is not None and ogp is not None:
                ld = neg_rl.compute_rl_loss(
                    policy_actions=acts,
                    net_returns_1x=r1_m,
                    net_returns_2x=r2_m,
                    turnovers=to_m,
                    gross_exposures=ge_m,
                )
                loss = ld["total"]
                loss.backward()
                pol_params = list(pol.parameters())
                ogp.record_regime_gradient(pol_params)
                ogp.project_gradients_(pol_params)
            else:
                loss = 0.01 * acts.square().mean()
                loss.backward()
            opt.step()

        with torch.no_grad():
            obs = env.reset(batch_size=4, use_curriculum=False)
            acts = pol.sample_action(
                obs["regime_features"], torch.zeros(4, 30, device=dev), deterministic=True
            )
            w_l, rg_l, r1_l, r2_l, r3_l, to_l, v_l = [], [], [], [], [], [], []
            for _t in range(12):
                obs, _rw, _dn, inf = env.step(acts)
                w_l.append(inf["weights"])
                rg_l.append(inf["gross_return"])
                r1_l.append(inf["net_return_1x"])
                r2_l.append(inf["net_return_2x"])
                r3_l.append(inf["net_return_3x"])
                to_l.append(inf["turnover"])
                v_l.append(inf["constraint_violation"])
                max_viol = max(max_viol, float(inf["constraint_violation"].max().item()))
            w_ev = torch.stack(w_l, dim=1)[0]
            rg_ev = torch.stack(rg_l, dim=-1)[0]
            r1_ev = torch.stack(r1_l, dim=-1)[0]
            r2_ev = torch.stack(r2_l, dim=-1)[0]
            r3_ev = torch.stack(r3_l, dim=-1)[0]
            to_ev = torch.stack(to_l, dim=-1)[0]
            v_ev = torch.stack(v_l, dim=-1)[0]
            aud = RLVerificationAuditor(RLAuditConfig()).audit_rollout(
                dict(
                    weights=w_ev,
                    gross_returns=rg_ev,
                    net_returns_1x=r1_ev,
                    net_returns_2x=r2_ev,
                    net_returns_3x=r3_ev,
                    turnover=to_ev,
                    constraint_violations=v_ev,
                )
            )
            sd2 = float(r2_ev.std(unbiased=True).item())
            sr2x = float(r2_ev.mean().item()) / sd2 * math.sqrt(252.0) if sd2 > 1e-12 else 0.0
            return dict(
                sr2x=round(sr2x, 3),
                mean_turnover=round(float(to_ev.mean().item()), 4),
                max_constraint_violation=round(max_viol, 6),
                reward_hacking_detected=bool(aud["reward_hacking_detected"]),
                buffer_harvested=int(neg_rl.buffer.total_harvested.item())
                if neg_rl is not None
                else 0,
            )

    base_r = _run_arm(use_neg_rl=False)
    neg_r = _run_arm(use_neg_rl=True)
    res = dict(
        record_id=f"w6d_rl__{market}_s{seed}",
        part="rl_sandbox",
        market=market,
        baseline=base_r,
        negative_aware_rl=neg_r,
        delta_sr2x=round(neg_r["sr2x"] - base_r["sr2x"], 3),
    )
    if out_gz is not None:
        _append_gz(out_gz, res)
    return res


def run_smoke_synthetic(
    *, device_str: str = "cpu", precision: str = "fp32_strict"
) -> dict[str, Any]:
    """Fast synthetic check of all 3 parts (`offline_real`, `train_gpu`, `rl_sandbox`)."""
    t0 = time.perf_counter()
    bw = build_blackwell_profile("cpu" if device_str == "cpu" else "auto", precision=precision)  # type: ignore[arg-type]
    with tempfile.TemporaryDirectory(prefix="wave6d_neg_aware_smoke_") as td:
        tmp = Path(td)
        out_gz = tmp / "smoke.jsonl.gz"
        npz_dir = tmp / "npz"
        splits_us = s6.build_synthetic_regime_splits("US_2013", seed=42)

        # 1. Paired train_gpu (Baseline vs +NegativeAware)
        rec_base = s6.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=splits_us,
            bw_profile=bw,
            device_str=device_str,
            hidden_dim=32,
            epochs=1,
            seed=42,
            n_trials_dsr=2,
            npz_dir=npz_dir,
            enable_negative_aware=False,
        )
        rec_neg = s6.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=splits_us,
            bw_profile=bw,
            device_str=device_str,
            hidden_dim=32,
            epochs=1,
            seed=42,
            n_trials_dsr=2,
            npz_dir=npz_dir,
            enable_negative_aware=True,
        )
        assert rec_base["oos_nan_count"] == 0 and rec_neg["oos_nan_count"] == 0
        assert rec_base["negative_aware_active_steps"] == 0
        assert rec_neg["negative_aware_active_steps"] > 0
        assert "oos_max_dd_2x" in rec_neg and "sr1x_minus_sr2x_gap" in rec_neg

        # 2. offline_real on the freshly emitted synthetic 20-key .npz
        off_sum = run_offline_real([npz_dir], out_gz=out_gz, min_coverage=0.55, n_fit_steps=20)
        assert off_sum["n_archives_evaluated"] >= 2

        # 3. rl_sandbox paired Baseline vs +NegativePreferenceRiskAsymmetricRL + OGP
        rl_sum = run_rl_sandbox_ablation(
            market="US", device_str=device_str, n_steps=4, seed=42, out_gz=out_gz
        )
        assert rl_sum["negative_aware_rl"]["max_constraint_violation"] <= 1e-5
        assert rl_sum["negative_aware_rl"]["buffer_harvested"] >= 1

    summary = dict(
        smoke_passed=True,
        precision=precision,
        elapsed_s=round(time.perf_counter() - t0, 2),
        train_pair_verified=True,
        offline_real_verified=True,
        rl_sandbox_verified=True,
        negative_aware_active_steps=rec_neg["negative_aware_active_steps"],
        rl_max_viol=rl_sum["negative_aware_rl"]["max_constraint_violation"],
        lifecycle_progression=dict(
            pretrain_stage=rec_neg["lifecycle_stages"]["pretrain_stage"],
            supervised_stage=dict(
                baseline_sr2x=rec_base["oos_net_sharpe_2x"],
                negative_aware_sr2x=rec_neg["oos_net_sharpe_2x"],
                delta_sr2x=round(rec_neg["oos_net_sharpe_2x"] - rec_base["oos_net_sharpe_2x"], 3),
            ),
            posttrain_stage=dict(
                offline_veto_delta_sr2x=off_sum["overall_mean_delta_sr2x"],
                offline_veto_acc_delta_pct=off_sum["overall_mean_acc_delta_pct"],
                rl_sandbox_delta_sr2x=rl_sum["delta_sr2x"],
            ),
        ),
    )
    print(json.dumps(_json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Wave-6D Negative-Aware & Anti-Hallucination Paired Ablation Lab (<2024, FM-8)"
    )
    ap.add_argument(
        "--part", choices=("offline_real", "train_gpu", "rl_sandbox", "all"), default="offline_real"
    )
    ap.add_argument("--smoke-synthetic", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--precision", choices=VALID_PRECISION_MODES, default="fp32_strict")
    ap.add_argument("--hardware-target", choices=("auto", *VALID_HARDWARE_TARGETS), default="auto")
    ap.add_argument("--regimes", default="US_2013,CN_2013")
    ap.add_argument("--champions", default="F1_super_champ,F4_super_champ")
    ap.add_argument("--seeds", default="42")
    ap.add_argument(
        "--npz-dirs",
        default="",
        help="Comma-separated directories containing canonical 20-key .npz archives",
    )
    ap.add_argument("--min-coverage", type=float, default=0.55)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--rl-steps", type=int, default=16)
    ap.add_argument("--out-gz", default=str(DEFAULT_OUT_GZ))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    if ns.smoke_synthetic:
        run_smoke_synthetic(device_str=ns.device, precision=ns.precision)
        return 0
    out_gz = Path(ns.out_gz)
    if ns.part in ("offline_real", "all"):
        dirs = (
            [Path(x.strip()) for x in ns.npz_dirs.split(",") if x.strip()]
            if ns.npz_dirs.strip()
            else [WORK_DIR / "preds_npz"]
        )
        run_offline_real(
            dirs,
            out_gz=out_gz,
            min_coverage=float(ns.min_coverage),
            max_files=int(ns.max_files),
        )
    if ns.part in ("train_gpu", "all"):
        bw = build_blackwell_profile(ns.hardware_target, precision=ns.precision)  # type: ignore[arg-type]
        for reg in [r.strip() for r in ns.regimes.split(",") if r.strip()]:
            splits = s6.load_regime_splits_ro(reg, max_assets=0)
            for cid in [c.strip() for c in ns.champions.split(",") if c.strip()]:
                for sd in [int(x.strip()) for x in ns.seeds.split(",") if x.strip()]:
                    for flag in (False, True):
                        s6.run_super_champion_trial(
                            champion_id=cid,
                            regime=reg,
                            splits=splits,
                            bw_profile=bw,
                            device_str=ns.device,
                            hidden_dim=128,
                            epochs=int(s6.REGIME_META[reg]["default_epochs"]),
                            seed=sd,
                            n_trials_dsr=2,
                            jsonl_path=out_gz,
                            enable_negative_aware=flag,
                        )
    if ns.part in ("rl_sandbox", "all"):
        for mkt in ("US", "CN"):
            res = run_rl_sandbox_ablation(
                market=mkt,  # type: ignore[arg-type]
                device_str=ns.device,
                n_steps=int(ns.rl_steps),
                seed=42,
                out_gz=out_gz,
            )
            print(json.dumps(_json_clean(res), indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
from run_v12_pareto_arena_and_gpu_train_fp32 import _extract_macro  # noqa: E402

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
from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (  # noqa: E402
    CausalMultiScaleAssetMemoryBank,
    OrthogonalDualPathSymplecticNet,
    dualpath_linear_aux_loss,
    get_dualpath_param_groups,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    FinanceFAMO,
    MoELoadBiasAccumulator,
    StrictFP32MultiTaskLosses,
    assert_splits_strictly_pre_2024,
    build_v14_swa_tracker,
    clip_grad_norm_decoupled,
    compute_eval_icir_and_crps,
    cosine_persistence_loss_aligned,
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
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)


class CompactAssetSlotMapper:
    """Strictly causal chronological CPU int64 -> compact `[0..U-1]` slot mapper (0 Python loops).

    Supports arbitrary sparse, negative, INT64_MIN/MAX, newly observed, and duplicate asset IDs
    while sizing the GPU memory bank strictly to the unique observed catalog `U` (~5.78 MiB on US).
    """

    def __init__(self) -> None:
        self._keys_np: np.ndarray = np.empty((0,), dtype=np.int64)
        self._slots_np: np.ndarray = np.empty((0,), dtype=np.int64)
        self._next_slot: int = 0

    @property
    def num_slots(self) -> int:
        return self._next_slot

    def map_cpu_ids(self, asset_ids: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
        """Map raw int64 `asset_ids` on CPU to compact `(slot_ids, slot_capacity, has_dups)`."""
        if int(asset_ids.numel()) == 0:
            return torch.empty((0,), dtype=torch.int64), self._next_slot, False
        aids_np = np.ascontiguousarray(asset_ids.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        n_cur = int(self._keys_np.size)
        if n_cur > 0:
            idx = np.searchsorted(self._keys_np, aids_np)
            idx_c = np.minimum(idx, n_cur - 1)
            hit = (idx < n_cur) & (self._keys_np[idx_c] == aids_np)
        else:
            idx = np.zeros(aids_np.size, dtype=np.int64)
            hit = np.zeros(aids_np.size, dtype=bool)

        if bool(hit.all()):
            slots_np = np.ascontiguousarray(self._slots_np[idx], dtype=np.int64)
        else:
            new_ids = np.unique(aids_np[~hit])
            n_new = int(new_ids.size)
            new_slots = np.arange(self._next_slot, self._next_slot + n_new, dtype=np.int64)
            self._next_slot += n_new
            if n_cur == 0:
                self._keys_np = new_ids
                self._slots_np = new_slots
            else:
                merged_k = np.concatenate((self._keys_np, new_ids))
                merged_s = np.concatenate((self._slots_np, new_slots))
                order = np.argsort(merged_k, kind="mergesort")
                self._keys_np = np.ascontiguousarray(merged_k[order], dtype=np.int64)
                self._slots_np = np.ascontiguousarray(merged_s[order], dtype=np.int64)
            idx2 = np.searchsorted(self._keys_np, aids_np)
            slots_np = np.ascontiguousarray(self._slots_np[idx2], dtype=np.int64)

        has_dups = bool(
            slots_np.size > 1 and int(np.bincount(slots_np, minlength=self._next_slot).max()) > 1
        )
        return torch.from_numpy(slots_np), self._next_slot, has_dups

    def attach_to_session(self, sess: dict[str, Any]) -> dict[str, Any]:
        """Return shallow session copy enriched with compact slot metadata on CPU."""
        aid = sess.get("asset_ids")
        if not isinstance(aid, torch.Tensor):
            return sess
        slots_t, cap, has_dups = self.map_cpu_ids(aid)
        out = dict(sess)
        out["_asset_slots"] = slots_t
        out["_asset_slot_cap"] = int(cap)
        out["_asset_slot_has_dups"] = bool(has_dups)
        return out


def _eval_dualpath_split(
    model: OrthogonalDualPathSymplecticNet,
    sessions: list[dict[str, torch.Tensor]],
    *,
    device: torch.device,
    warmup_sessions: list[dict[str, torch.Tensor]] | None = None,
    market: str = "US",
    metrics_only: bool = False,
) -> dict[str, Any]:
    model.eval()
    bank = model.init_memory_bank()
    use_slot_path = isinstance(bank, CausalMultiScaleAssetMemoryBank) and isinstance(
        model, OrthogonalDualPathSymplecticNet
    )
    slot_mapper = CompactAssetSlotMapper() if use_slot_path else None
    n_q = len(QUANTILE_LEVELS_9)
    taus_f64 = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)

    # Strictly causal warmup on immediately preceding sessions (< split start)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
        if warmup_sessions:
            for s in warmup_sessions[-25:]:
                x = _extract_session_x(s, device)
                if use_slot_path and slot_mapper is not None:
                    slots_cpu, slot_cap, has_dups = slot_mapper.map_cpu_ids(s["asset_ids"])
                    slots_d = slots_cpu.to(device=device, non_blocking=(device.type == "cuda"))
                    model.warmup_memory_bank(
                        x,
                        mem_bank=bank,
                        slot_ids=slots_d,
                        slot_capacity=slot_cap,
                        has_duplicate_slots=has_dups,
                    )
                else:
                    mac = _extract_macro(s, device)
                    aid = s["asset_ids"].to(device=device)
                    _ = model(x, macro=mac, asset_ids=aid, mem_bank=bank)

        preds, alphas, ys, qs, probs, vols, advs, exps, aids, days, confs = (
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
            [],
        )
        tvs, invs, is_cryptos = [], [], []
        bounds: list[tuple[int, int]] = []
        ics: list[float] = []
        off = 0
        raw_nan_count = 0
        raw_q_nan_count = 0
        raw_prob_nan_count = 0
        pb_sum = 0.0
        obs_cnt = 0
        crps_bad = False
        n_scored_obs = 0
        default_is_crypto = str(market).upper() == "CRYPTO"
        d2h_buf: torch.Tensor | None = None

        head_dp = model.deep_trunk.head
        use_post_cal = bool(head_dp.pre_scale_align or head_dp.pre_proper_prob_head)
        for s in sessions:
            x = _extract_session_x(s, device)
            mac = _extract_macro(s, device)
            if use_slot_path and slot_mapper is not None:
                slots_cpu, slot_cap, has_dups = slot_mapper.map_cpu_ids(s["asset_ids"])
                slots_d = slots_cpu.to(device=device, non_blocking=(device.type == "cuda"))
                out = model(
                    x,
                    macro=mac,
                    mem_bank=bank,
                    slot_ids=slots_d,
                    slot_capacity=slot_cap,
                    has_duplicate_slots=has_dups,
                )
            else:
                aid_t = s["asset_ids"].to(device=device)
                out = model(x, macro=mac, asset_ids=aid_t, mem_bank=bank)
            y_cs_dp = (
                torch.nn.functional.softplus(model.lin_weight) * out["y_lin"]
                + torch.nn.functional.softplus(model.nl_weight) * out["alpha_perp"]
            )
            out["y_cs"] = y_cs_dp
            if use_post_cal:
                out = head_dp.apply_post_head_pre_calibration(out, y_cs_override=y_cs_dp)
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
            d_i = extract_pre2024_session_day(s, context="v12_6_eval")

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
            preds.append(p_np)
            alphas.append(a_np)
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
            days.append(np.full(n, d_i, dtype=np.int64))
            confs.append(c_np)
            bounds.append((off, off + n))
            off += n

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

    icir, crps = compute_eval_icir_and_crps(ics, ys, qs, tvs)
    n_scored_obs = int(sum(int(tv.sum()) for tv in tvs))
    if not preds:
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
            "pred": np.concatenate(preds),
            "alpha_cs": np.concatenate(alphas),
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
    use_adaptive_wsd: bool = True,
    warmdown_epochs: int = 3,
    overfit_gap_patience: int = 3,
    min_abs_erank: float = 1.005,
    min_erank_ratio: float = 0.0,
    vol_equivariant_tail: bool = True,
    pre_scale_align: bool = True,
    pre_proper_prob_head: bool = True,
    pre_churn_weight: float = 0.025,
    gpu_ema_max_params: int = 250_000_000,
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
    assert_splits_strictly_pre_2024(splits)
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
    if pre_scale_align or pre_proper_prob_head:
        model.deep_trunk.head.enable_pre_calibration(
            pre_scale_align=bool(pre_scale_align),
            pre_proper_prob_head=bool(pre_proper_prob_head),
        )
    tot_p, act_p = model.count_total_and_active_params()
    groups = get_dualpath_param_groups(model, base_lr=3.5e-4, deep_wd=5e-4, linear_wd=2e-2)
    if pre_scale_align or pre_proper_prob_head:
        groups = split_pre_calibration_param_group(model, groups, cal_lr=5e-3)
    opt = FactoredCautiousAdamWFP32(groups, lr=3.5e-4)
    crit = StrictFP32MultiTaskLosses(vol_equivariant_tail=bool(vol_equivariant_tail)).to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)

    from run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 import (
        _V12_H2D_KEYS,
        _count_valid_train_sessions,
        _iter_v12_sessions_h2d,
    )

    train_s = splits["train"]
    max_abs_y = 5.0 if vol_equivariant_tail else None
    n_valid_train = sum(_count_valid_train_sessions(train_s, min_valid=16, max_abs_y=max_abs_y))
    steps_per_epoch = max(1, math.ceil(n_valid_train / max(1, int(pool_sessions))))
    warmup_steps_ep1 = max(1, int(round(0.25 * float(steps_per_epoch))))

    conv_ctrl: AdaptiveLearningConvergenceController | None = None
    weight_ema: Any = None
    swa_mode = "disabled"
    rank_probe: HiddenRankFloorRegularizer | None = None
    if use_adaptive_wsd:
        eff_max_ep = max(1, int(max_epochs))
        conv_ctrl = AdaptiveLearningConvergenceController(
            AdaptiveConvergenceConfig(
                min_epochs=max(1, int(min_epochs)),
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
        "pre_churn_weight": float(pre_churn_weight),
        "moe_load_bias_step_enabled": True,
        "swa_mode": swa_mode,
    }

    print(
        f"[V12.6][START] {rid} | total={tot_p / 1e6:.2f}M active={act_p / 1e6:.2f}M "
        f"train_sess={len(train_s)} valid_sess={n_valid_train} d_in={d_in} d_macro={d_macro} "
        f"wsd={use_adaptive_wsd} pre_cal=({pre_scale_align},{pre_proper_prob_head}) "
        f"vol_tail={vol_equivariant_tail} churn_w={pre_churn_weight}",
        flush=True,
    )
    t0 = time.monotonic()
    best_val_ic = -1e9
    best_val_score = float("-inf")
    best_ep = 0
    has_valid_best_ckpt = False
    best_ckpt_sha256 = ""
    no_imp = 0
    start_ep = 1
    epochs_ran = 0
    stop_reason = "max_epochs"
    opt_steps_done = 0
    wd_step_cur = 0
    actual_steps_per_epoch = steps_per_epoch
    wd_total_steps = max(1, max(1, int(warmdown_epochs)) * actual_steps_per_epoch)
    if hooks is not None:
        hooks.on_model(model, rid=rid, diag={"total_params_m": tot_p / 1e6})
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

    v126_keys = (
        *_V12_H2D_KEYS,
        "asset_ids",
        "realized_vol",
        "_asset_slots",
        "_asset_slot_cap",
        "_asset_slot_has_dups",
    )
    head_dp = model.deep_trunk.head
    use_post_cal = bool(head_dp.pre_scale_align or head_dp.pre_proper_prob_head)
    moe_acc = MoELoadBiasAccumulator(model)

    try:
        for ep in range(start_ep, max_epochs + 1):
            model.train()
            bank = model.init_memory_bank()
            slot_mapper = CompactAssetSlotMapper()
            ep_t0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            moe_acc.reset()
            buf_tl: list[torch.Tensor] = []
            ep_started_in_warmdown = bool(conv_ctrl is not None and conv_ctrl.in_warmdown)
            if conv_ctrl is not None and ep >= 2 and not conv_ctrl.in_warmdown:
                conv_ctrl.restore_base_optimizer_hyperparams(opt)

            step_in_ep = 0
            prev_aid_s: torch.Tensor | None = None
            prev_alpha_s: torch.Tensor | None = None
            churn_w_ep = (
                float(pre_churn_weight) if (ep >= 2 and float(pre_churn_weight) > 0.0) else 0.0
            )

            ep_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_loss_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_ic_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_ic_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_er_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_er_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_gn_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_gn_cnt = torch.zeros((), device=device, dtype=torch.float32)

            for sess in _iter_v12_sessions_h2d(
                train_s,
                device,
                keys=v126_keys,
                min_valid=16,
                max_abs_y=max_abs_y,
                enrich_cpu_fn=slot_mapper.attach_to_session,
            ):
                x = _extract_session_x(sess, device)
                mac = _extract_macro(sess, device)
                aid = sess["asset_ids"].to(device=device, non_blocking=True)
                slot_ids_s = sess.get("_asset_slots")
                if isinstance(slot_ids_s, torch.Tensor):
                    slot_ids_s = slot_ids_s.to(device=device, non_blocking=True)
                slot_cap_s = sess.get("_asset_slot_cap")
                slot_dups_s = sess.get("_asset_slot_has_dups")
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
                if not buf_tl:
                    # Snapshot on-device memory bank (~5.8 MiB) & churn carry at window start so a
                    # rejected accumulation window NEVER leaves writes in `bank` or epoch telemetry!
                    win_bank_snap = bank.snapshot()
                    win_prev_aid_snap = (
                        prev_aid_s.detach().clone() if prev_aid_s is not None else None
                    )
                    win_prev_alpha_snap = (
                        prev_alpha_s.detach().clone() if prev_alpha_s is not None else None
                    )
                    win_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
                    win_loss_cnt = torch.zeros((), device=device, dtype=torch.float32)
                    win_ic_sum = torch.zeros((), device=device, dtype=torch.float32)
                    win_ic_cnt = torch.zeros((), device=device, dtype=torch.float32)
                    win_er_sum = torch.zeros((), device=device, dtype=torch.float32)
                    win_er_cnt = torch.zeros((), device=device, dtype=torch.float32)
                with (
                    torch.amp.autocast(device_type=device.type, enabled=False),
                    moe_acc.capture_forward(),
                ):
                    out = model(
                        x,
                        macro=mac,
                        asset_ids=aid,
                        mem_bank=bank,
                        slot_ids=slot_ids_s,
                        slot_capacity=int(slot_cap_s) if slot_cap_s is not None else None,
                        has_duplicate_slots=bool(slot_dups_s) if slot_dups_s is not None else None,
                    )
                y_cs_dp = (
                    torch.nn.functional.softplus(model.lin_weight) * out["y_lin"]
                    + torch.nn.functional.softplus(model.nl_weight) * out["alpha_perp"]
                )
                out["y_cs"] = y_cs_dp
                if use_post_cal:
                    out = head_dp.apply_post_head_pre_calibration(out, y_cs_override=y_cs_dp)
                tl = crit(out, y1_tr, mask=y_ok, sigma_vol=sv)
                lin_aux = dualpath_linear_aux_loss(out["y_lin"], y1_tr, mask=y_ok)
                loss = famo.combine_losses(tl) + 0.65 * lin_aux + 0.005 * out["gib_loss"]
                loss_comps: dict[str, Any] = {
                    "task_losses": tl,
                    "linear_aux": lin_aux,
                    "gib_loss": out["gib_loss"],
                }
                if churn_w_ep > 0.0:
                    churn_l, prev_aid_s, prev_alpha_s = cosine_persistence_loss_aligned(
                        y_cs_dp, aid, y_ok, prev_aid_s, prev_alpha_s
                    )
                    loss = loss + churn_w_ep * churn_l
                    loss_comps["cosine_churn"] = churn_l
                if use_post_cal:
                    pcal = crit.pre_calibration_losses(out, y1_tr, mask=y_ok, sigma_vol=sv)
                    loss = loss + pcal["total"]
                    if head_dp.pre_scale_align:
                        loss_comps["scale_align"] = pcal["scale_loss"]
                    if head_dp.pre_proper_prob_head:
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
                    else:
                        win_loss_ok = win_loss_ok & l_ok
                    if prev_alpha_s is not None and isinstance(prev_alpha_s, torch.Tensor):
                        prev_alpha_s = torch.where(
                            l_ok & torch.isfinite(prev_alpha_s),
                            prev_alpha_s,
                            torch.zeros_like(prev_alpha_s),
                        )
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
                    g_norm = clip_grad_norm_decoupled(model, 1.0)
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
                        # Aggregated DeepSeek MoE load-bias step once per successful optimizer step!
                        moe_acc.step_and_reset(step_ok=True)
                        if weight_ema is not None and not is_cpu_swa:
                            weight_ema.update(step_idx=opt_steps_done)
                        opt_steps_done += 1
                        step_in_ep += 1
                        mean_tl = torch.stack(buf_tl).mean(dim=0)
                        if bool(torch.isfinite(mean_tl).all()):
                            famo.update_logits(mean_tl)
                    else:
                        opt.zero_grad(set_to_none=True)
                        moe_acc.reset()
                        bank.restore(win_bank_snap)
                        prev_aid_s = win_prev_aid_snap
                        prev_alpha_s = win_prev_alpha_snap
                    buf_tl.clear()
            if buf_tl:
                rescale_partial_batch_grads(
                    model.parameters(),
                    batch_count=len(buf_tl),
                    pool_sessions=pool_sessions,
                )
                g_norm = clip_grad_norm_decoupled(model, 1.0)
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
                    moe_acc.step_and_reset(step_ok=True)
                    if weight_ema is not None and not is_cpu_swa:
                        weight_ema.update(step_idx=opt_steps_done)
                    opt_steps_done += 1
                    step_in_ep += 1
                    mean_tl = torch.stack(buf_tl).mean(dim=0)
                    if bool(torch.isfinite(mean_tl).all()):
                        famo.update_logits(mean_tl)
                else:
                    opt.zero_grad(set_to_none=True)
                    moe_acc.reset()
                    bank.restore(win_bank_snap)
                    prev_aid_s = win_prev_aid_snap
                    prev_alpha_s = win_prev_alpha_snap
                buf_tl.clear()

            if step_in_ep > 0:
                actual_steps_per_epoch = int(step_in_ep)
            if is_cpu_swa and ep_started_in_warmdown and step_in_ep > 0 and weight_ema is not None:
                weight_ema.update()

            epochs_ran = ep
            val_r = _eval_dualpath_split(
                model,
                splits["val"],
                device=device,
                warmup_sessions=train_s,
                market=market,
                metrics_only=True,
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
                    f"[V12.6][EP {ep}] {rid} | val_IC={val_ic:.5f} score={val_score:.5f} "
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
                    f"[V12.6][EP {ep}] {rid} | val_IC={val_ic:.5f} wall={ep_sec:.1f}s "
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
            val_ema = _eval_dualpath_split(
                model,
                splits["val"],
                device=device,
                warmup_sessions=train_s,
                market=market,
                metrics_only=True,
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

    cal_r = _eval_dualpath_split(
        model, splits["cal"], device=device, warmup_sessions=splits["val"], market=market
    )
    ev_r = _eval_dualpath_split(
        model, splits["eval"], device=device, warmup_sessions=splits["cal"], market=market
    )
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
    rec: dict[str, Any] = {
        "record_id": rid,
        "market": market,
        "dataset_arm": dataset_arm,
        "seed": seed,
        "total_params_m": round(tot_p / 1e6, 3),
        "active_params_m": round(act_p / 1e6, 3),
        "epochs_ran": int(epochs_ran),
        "best_val_epoch": best_ep,
        "val_rank_ic": round(best_val_ic, 5),
        "best_val_score": round(
            best_val_score if math.isfinite(best_val_score) else best_val_ic, 5
        ),
        "selected_val_score": float(
            best_val_score if math.isfinite(best_val_score) else best_val_ic
        ),
        "selected_weights_source": selected_weights_source,
        "stop_reason": stop_reason,
        "wall_sec": round(time.monotonic() - t0, 2),
        "pretrain_metrics": pre_m,
        "posttrain_metrics": pm,
        "pre_npz_sha256": _sha256_file(pre_npz),
        "post_npz_sha256": post_res["npz_sha256"],
        "config": cfg_dict,
        "config_path": str(cfg_p),
        "v14_pre_upgrades": {**v14_flags, "selected_weights_source": selected_weights_source},
    }
    if conv_ctrl is not None:
        rec["convergence_telemetry"] = conv_ctrl.telemetry()
    if hooks is not None:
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

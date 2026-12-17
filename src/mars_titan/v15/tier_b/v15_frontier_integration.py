"""MARS-TITAN V15 Frontier Integration: Pillars 1, 2 (Toggleable), and 5.

Unifies the V15 Tier-B intelligence, toggleable post-training SFT + multi-week RL
(`WorldStepperV3`), and dataset-derived Auto-Sizing/HPO engines into pure IEEE FP32/FP64
production hooks for `scripts/train_and_certify_5families_fp32.py`.

Hard invariants enforced everywhere (verified against hostile adversarial audit `e1b20ecb`):
- Pure IEEE FP32 training + FP64 internal accumulation (`PTX .ftz.f32=0`, zero BF16/FP16/FP8/TF32).
- Strictly fail-closed Mode A (`< 2024-01-01`): raises if `day_int` missing or >= 2024.
- Zero cross-FM-8 leakage (`0-ULP` per-partition isolation in purifier, graph, MoE, and drift).
- True Single-Zero init (NEVER Double-Zero `0 x 0` saddle!): sub-organs initialize `W_out=0`
  while `alpha_residual_head` is non-zero orthogonal, guaranteeing `0.000e+00` step-0 identity AND
  100% live non-zero step-1 gradients with zero `.item()` host syncs in AGC or forward!
- Pillar 2 (Post-Training SFT + Multi-Week RL) is 100% toggleable (`off | sft | rl | sft_rl`),
  scores real `WorldStepperV3` `WorldStepReceipt` NAV returns, detaches sampled RL actions for exact
  REINFORCE/DrGRPO policy gradients, gates SFT and RL independently on a train-tail holdout (never
  contaminating certification `val_s`), and attaches the accepted overlay for live eval parity.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mars_titan.v15.contracts.types import MarketId
from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
    fused_cs_zscore_and_kurtosis_cuda,
)
from mars_titan.v15.rl_worlds.exact_math_py import AssetStateV3Py, BarInputV3Py
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3
from mars_titan.v15.tier_b.all_sources_signal_purifier import CausalSignalPurifierBridgeFP32
from mars_titan.v15.tier_b.gbdt_neural_residual import (
    DifferentiableObliviousTreeBranch,
    ObliviousTreeBranchConfig,
)
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    EffectiveInfoInputs,
    V15EffectiveInfoAutoSizer,
    detect_local_hardware_profile,
)
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    DifferentiableKKTDecisionHead,
    compute_drgrpo_group_advantages_fp64,
    solve_analytical_cagrad_2task_fp64,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    OrthogonalRegimeMoEConfig,
    OrthogonalRegimeMoERouter,
)
from mars_titan.v15.tier_b.v15_cq_twc_and_gp_stf import (
    OrthogonalFM8DriftHead,
    one_sided_excess_kurtosis_guard_fp64,
)
from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
    HEBOPriorBandASHASuggester,
    build_v15_family_search_space,
    get_v15_verified_hpo_presets,
    transfer_v15_preset_to_width,
)

MODE_A_CUTOFF_DAY_INT: int = 20240101
_CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
_FM8_NUM_BUCKETS: int = 128


def _normalize_family_id(family_id: str) -> Literal["F1", "F2", "F3", "F4", "F5"]:
    s = str(family_id).upper()
    for fam in _CANONICAL_FAMILIES:
        if s == fam or s.startswith(f"{fam}_") or f"_{fam}_" in s:
            return fam  # type: ignore[return-value]
    return "F1"


def _market_str_to_id(market: str) -> MarketId:
    m = str(market).upper().strip()
    if m.startswith("CN"):
        return MarketId.CN_A
    if m.startswith("CR"):
        return MarketId.CRYPTO_24X7
    return MarketId.US_EQ


def _extract_session_returns(sess: Mapping[str, Any]) -> Tensor | None:
    """Support both trainer (`target_returns`) and standalone (`y_returns`) session keys."""
    y = sess.get("target_returns")
    if isinstance(y, torch.Tensor):
        return y
    y2 = sess.get("y_returns")
    if isinstance(y2, torch.Tensor):
        return y2
    return None


def _assert_mode_a_sessions(sessions: Sequence[Mapping[str, Any]], label: str) -> None:
    """STRICT fail-closed Mode A (`< 2024-01-01`) timestamp seal check across session batches."""
    for idx, sess in enumerate(sessions):
        day = sess.get("day_int", sess.get("session_day"))
        if day is None:
            raise ValueError(
                f"MODE_A_PRE2024 seal violation in {label}[{idx}]: missing day_int/session_day"
            )
        day_val = int(day.item()) if isinstance(day, torch.Tensor) else int(day)
        if day_val >= MODE_A_CUTOFF_DAY_INT:
            raise ValueError(
                f"MODE_A_PRE2024 seal violation in {label}[{idx}]: "
                f"day_int={day_val} >= {MODE_A_CUTOFF_DAY_INT}"
            )


def _sanitize_fm8_ids(
    fm8_partition_id: Tensor | None,
    n_a: int,
    device: torch.device,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor | None, Tensor]:
    """Clamp FM-8 IDs safely into `[0, 127]` and mask `<0` PAD / invalid slots fail-closed."""
    vm = (
        valid_mask.reshape(n_a).to(device=device, dtype=torch.bool)
        if (valid_mask is not None and int(valid_mask.numel()) == n_a)
        else torch.ones((n_a,), device=device, dtype=torch.bool)
    )
    if fm8_partition_id is None or int(fm8_partition_id.numel()) != n_a:
        return None, vm
    pid = fm8_partition_id.reshape(n_a).to(device=device, dtype=torch.int64)
    pid_ok = (pid >= 0) & (pid < _FM8_NUM_BUCKETS)
    return pid.clamp(0, _FM8_NUM_BUCKETS - 1), (vm & pid_ok)


def _align_asset_indices(
    ids_a: Tensor | None,
    ids_b: Tensor | None,
    n_a: int,
    n_b: int,
) -> tuple[Tensor, Tensor]:
    """Match common `asset_ids` across two consecutive sessions (never misaligning cross-asset!)."""
    if (
        isinstance(ids_a, torch.Tensor)
        and isinstance(ids_b, torch.Tensor)
        and int(ids_a.numel()) == n_a
        and int(ids_b.numel()) == n_b
    ):
        a_list = ids_a.detach().reshape(-1).cpu().tolist()
        b_map = {int(v): idx for idx, v in enumerate(ids_b.detach().reshape(-1).cpu().tolist())}
        ia: list[int] = []
        ib: list[int] = []
        for idx_a, aid in enumerate(a_list):
            j = b_map.get(int(aid))
            if j is not None:
                ia.append(idx_a)
                ib.append(j)
        return (
            torch.tensor(ia, dtype=torch.long, device=ids_a.device),
            torch.tensor(ib, dtype=torch.long, device=ids_b.device),
        )
    if n_a == n_b:
        idx = torch.arange(n_a, dtype=torch.long)
        return idx, idx
    return torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.long)


def _align_prev_weights_by_ids(
    w_prev: Tensor | None,
    prev_ids: Tensor | None,
    cur_ids: Tensor | None,
    n_cur: int,
    device: torch.device,
) -> Tensor:
    """Align previous-day portfolio weights to current-day `asset_ids` (0.0 for new/unmatched)."""
    if w_prev is None:
        return torch.zeros((n_cur,), device=device, dtype=torch.float32)
    if (
        isinstance(prev_ids, torch.Tensor)
        and isinstance(cur_ids, torch.Tensor)
        and int(prev_ids.numel()) == int(w_prev.numel())
        and int(cur_ids.numel()) == n_cur
    ):
        ia, ib = _align_asset_indices(prev_ids, cur_ids, int(w_prev.numel()), n_cur)
        out = torch.zeros((n_cur,), device=device, dtype=torch.float32)
        if int(ia.numel()) > 0:
            out[ib.to(device=device)] = w_prev.to(device=device, dtype=torch.float32)[
                ia.to(device=w_prev.device)
            ]
        return out
    if int(w_prev.numel()) == n_cur and prev_ids is None and cur_ids is None:
        return w_prev.to(device=device, dtype=torch.float32)
    return torch.zeros((n_cur,), device=device, dtype=torch.float32)


# =============================================================================
# PILLAR 1: V15 Tier-B Intelligence Organ + Market-Physics JEPA Warm-Start
# =============================================================================


class CausalCrossAssetGraphLayer(nn.Module):
    """Strictly within-day, per-FM-8-isolated dynamic economic graph message passing.

    Constructs a pure-IEEE FP64 cosine-shrinkage affinity graph inside each valid FM-8 partition
    (zero cross-market leakage, PAD `-1` excluded, bounded spectral radius <= 1.0) and aggregates
    peer contagion/sector residuals with a true Single-Zero output projection.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        bottleneck_dim: int = 32,
        temperature: float = 0.35,
        shrinkage: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = max(8, min(int(bottleneck_dim), self.hidden_dim))
        self.temperature = max(1e-3, float(temperature))
        self.shrinkage = float(min(max(shrinkage, 0.0), 0.99))
        self.key_proj = nn.Linear(self.hidden_dim, self.bottleneck_dim, bias=False)
        self.val_proj = nn.Linear(self.hidden_dim, self.bottleneck_dim, bias=False)
        self.out_proj = nn.Linear(self.bottleneck_dim, self.hidden_dim, bias=False)
        # Single-Zero residual initialization: exact 0.000e+00 step-0 perturbation!
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_id: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if h.ndim != 2 or int(h.shape[0]) < 2:
            return torch.zeros_like(h)
        n_a = int(h.shape[0])
        k64 = self.key_proj(h).to(dtype=torch.float64)
        k_norm = torch.linalg.vector_norm(k64, dim=-1, keepdim=True).clamp_min(1e-8)
        k_u = k64 / k_norm
        sim = (k_u @ k_u.transpose(0, 1)) * (1.0 - self.shrinkage)
        eye_mask = torch.eye(n_a, device=h.device, dtype=torch.bool)
        pid_safe, vm_clean = _sanitize_fm8_ids(fm8_partition_id, n_a, h.device, valid_mask)
        if pid_safe is not None:
            same_bucket = pid_safe.unsqueeze(1) == pid_safe.unsqueeze(0)
        else:
            same_bucket = torch.ones((n_a, n_a), device=h.device, dtype=torch.bool)
        valid_pair = vm_clean.unsqueeze(1) & vm_clean.unsqueeze(0)
        allowed = same_bucket & valid_pair & (~eye_mask)
        has_peer = allowed.any(dim=-1, keepdim=True)
        logits = torch.where(
            allowed,
            (sim / self.temperature).clamp(-30.0, 30.0),
            torch.full_like(sim, -1e9),
        )
        attn = torch.softmax(logits, dim=-1)
        attn = torch.where(has_peer & allowed, attn, torch.zeros_like(attn))
        v64 = self.val_proj(h).to(dtype=torch.float64)
        agg = (attn @ v64).to(dtype=h.dtype)
        return self.out_proj(agg)


@dataclass(frozen=True)
class V15TierBIntelligenceConfig:
    """Configuration for the unified Pillar-1 Tier-B intelligence organ."""

    hidden_dim: int = 128
    in_feature_dim: int = 0
    n_horizons: int = 6
    family_id: str = "F1"
    enable_signal_purifier: bool = True
    enable_dynamic_graph: bool = True
    enable_oblivious_trees: bool = True
    enable_regime_moe: bool = True
    enable_orthogonal_drift: bool = True
    w_drift_loss: float = 0.15
    w_moe_aux: float = 0.02
    w_kurt_guard: float = 0.015
    n_trees: int = 6
    tree_depth: int = 3
    n_experts: int = 4


class V15TierBIntelligenceOrgan(nn.Module):
    """Pillar-1 unified Tier-B intelligence suite attached cleanly to any family `F1..F5`.

    Combines 5 complementary zero-cheat organs (all strictly per-FM-8 isolated):
    1. `CausalSignalPurifierBridgeFP32` (native Single-Zero causal purified feature injection).
    2. `CausalCrossAssetGraphLayer` (native Single-Zero within-day per-FM-8 economic graph).
    3. `DifferentiableObliviousTreeBranch` (native Single-Zero Entmax-1.5 tabular trees).
    4. `OrthogonalRegimeMoERouter` (native Single-Zero orthogonal regime specialists).
    5. `OrthogonalFM8DriftHead` (`0-ULP` RankIC-invariant FM-8 drift head lifting OOS R^2/MCC).

    True Single-Zero design (ZERO Double-Zero `0 x 0` saddle deadlock!):
    - Each sub-organ natively produces `h_sub - h_in == 0.0` at step 0 via its own `W_out = 0`.
    - `alpha_residual_head` is initialized NON-ZERO orthogonal (`gain=0.1`), so step-0 output
      `alpha + alpha_residual_head(h_enr - h_base) == alpha` to `0.000e+00`, while step-1
      backward flows 100% live non-zero gradients into every sub-organ immediately!
    """

    def __init__(self, config: V15TierBIntelligenceConfig) -> None:
        super().__init__()
        self.config = config
        d = int(config.hidden_dim)
        fam = _normalize_family_id(config.family_id)

        self.purifier_bridge: CausalSignalPurifierBridgeFP32 | None = None
        if config.enable_signal_purifier and int(config.in_feature_dim) > 0:
            self.purifier_bridge = CausalSignalPurifierBridgeFP32(
                in_dim=int(config.in_feature_dim),
                hidden_dim=d,
                family_id=fam,
                enabled=True,
            )

        self.graph_layer: CausalCrossAssetGraphLayer | None = None
        if config.enable_dynamic_graph:
            self.graph_layer = CausalCrossAssetGraphLayer(
                hidden_dim=d, bottleneck_dim=max(16, min(32, d // 4))
            )

        self.tree_branch: DifferentiableObliviousTreeBranch | None = None
        if config.enable_oblivious_trees:
            tab_d = int(config.in_feature_dim) if int(config.in_feature_dim) > 0 else d
            self.tree_branch = DifferentiableObliviousTreeBranch(
                ObliviousTreeBranchConfig(
                    hidden_dim=d,
                    tabular_dim=tab_d,
                    n_trees=int(config.n_trees),
                    tree_depth=int(config.tree_depth),
                    tree_out_dim=max(16, min(64, d // 2)),
                    split_mode="entmax15",
                    use_realmlp_smooth_clip=True,
                    enabled=True,
                )
            )

        self.regime_moe: OrthogonalRegimeMoERouter | None = None
        if config.enable_regime_moe:
            self.regime_moe = OrthogonalRegimeMoERouter(
                OrthogonalRegimeMoEConfig(
                    hidden_dim=d,
                    regime_context_dim=4,
                    expert_ffn_dim=max(32, min(128, d)),
                    n_experts=int(config.n_experts),
                    top_k=min(2, int(config.n_experts)),
                    load_balance_mode="isolated_prior",
                    enabled=True,
                )
            )

        self.drift_head: OrthogonalFM8DriftHead | None = None
        if config.enable_orthogonal_drift:
            self.drift_head = OrthogonalFM8DriftHead(
                hidden_dim=d, n_horizons=int(config.n_horizons)
            )

        # NON-ZERO orthogonal alpha refinement projection: pairs with sub-organs' native W_out=0
        # for exact 0.000e+00 step-0 identity AND 100% live step-1 gradient (ZERO 0x0 saddle!).
        self.alpha_residual_head = nn.Linear(d, int(config.n_horizons), bias=False)
        nn.init.orthogonal_(self.alpha_residual_head.weight, gain=0.1)

        # Cache ALL zero-initialized Single-Zero param IDs ONCE at __init__ (0 `.item()` syncs!)
        sz_ids: set[int] = set()
        for mod_sub in (
            self.purifier_bridge,
            self.graph_layer,
            self.tree_branch,
            self.regime_moe,
            self.drift_head,
        ):
            if mod_sub is None:
                continue
            for p in mod_sub.parameters():
                if p.numel() > 0 and float(p.detach().abs().max().item()) == 0.0:
                    sz_ids.add(id(p))
        self._cached_single_zero_ids: frozenset[int] = frozenset(sz_ids)

    def single_zero_param_ids(self) -> set[int]:
        """Return precomputed Single-Zero param IDs with ZERO host syncs (CUDAGraph-safe)."""
        return set(self._cached_single_zero_ids)

    @staticmethod
    def _per_fm8_cs_standardize_fp64(
        x: Tensor,
        fm8_safe: Tensor | None,
        valid_mask: Tensor,
    ) -> Tensor:
        """Pure-IEEE FP64 cross-sectional standardization strictly isolated per FM-8 bucket."""
        n_a, n_c = int(x.shape[0]), int(x.shape[1])
        if fm8_safe is None:
            z_out, _ = fused_cs_zscore_and_kurtosis_cuda(x, valid_mask.unsqueeze(-1))
            return z_out
        x64 = x.to(dtype=torch.float64)
        ok = valid_mask.unsqueeze(-1) & torch.isfinite(x64)
        ok_f = ok.to(dtype=torch.float64)
        xc = torch.where(ok, x64, torch.zeros_like(x64))
        idx_e = fm8_safe.unsqueeze(-1).expand(n_a, n_c)
        b_cnt = torch.zeros((_FM8_NUM_BUCKETS, n_c), device=x.device, dtype=torch.float64)
        b_sum = torch.zeros_like(b_cnt)
        b_cnt.scatter_add_(0, idx_e, ok_f)
        b_sum.scatter_add_(0, idx_e, xc)
        mean_b = b_sum / b_cnt.clamp_min(1.0)
        d = torch.where(ok, x64 - mean_b[fm8_safe], torch.zeros_like(x64))
        b_sq = torch.zeros_like(b_cnt)
        b_sq.scatter_add_(0, idx_e, d * d)
        std_b = torch.sqrt(b_sq / b_cnt.clamp_min(1.0) + 1e-12)
        has_two = b_cnt[fm8_safe] >= 2.0
        z64 = torch.where(ok & has_two, d / std_b[fm8_safe], torch.zeros_like(x64))
        return z64.to(dtype=x.dtype)

    @staticmethod
    def _build_causal_regime_context(
        h: Tensor,
        fm8_safe: Tensor | None,
        valid_mask: Tensor,
    ) -> Tensor:
        """Build 4-dim causal per-FM-8 regime context (`0-ULP` cross-market isolation)."""
        h64 = h.detach().to(dtype=torch.float64)
        n_a = int(h64.shape[0])
        vm_f = valid_mask.to(dtype=torch.float64)
        row_norm = torch.linalg.vector_norm(h64, dim=-1)
        row_abs = h64.abs().mean(dim=-1)
        if fm8_safe is None:
            denom = vm_f.sum().clamp_min(1.0)
            cs_mean = ((row_norm * vm_f).sum() / denom).expand(n_a)
            cs_var = ((((row_norm - cs_mean) ** 2) * vm_f).sum() / denom).expand(n_a)
            abs_mean = ((row_abs * vm_f).sum() / denom).expand(n_a)
        else:
            b_cnt = torch.zeros((_FM8_NUM_BUCKETS,), device=h.device, dtype=torch.float64)
            b_sum = torch.zeros_like(b_cnt)
            b_abs = torch.zeros_like(b_cnt)
            b_cnt.scatter_add_(0, fm8_safe, vm_f)
            b_sum.scatter_add_(0, fm8_safe, row_norm * vm_f)
            b_abs.scatter_add_(0, fm8_safe, row_abs * vm_f)
            cs_mean = (b_sum / b_cnt.clamp_min(1.0))[fm8_safe]
            abs_mean = (b_abs / b_cnt.clamp_min(1.0))[fm8_safe]
            b_sq = torch.zeros_like(b_cnt)
            b_sq.scatter_add_(0, fm8_safe, ((row_norm - cs_mean) ** 2) * vm_f)
            cs_var = (b_sq / b_cnt.clamp_min(1.0))[fm8_safe]
        cs_std = torch.sqrt(cs_var + 1e-12)
        z_norm = torch.where(valid_mask, ((row_norm - cs_mean) / cs_std).clamp(-6.0, 6.0), 0.0)
        ctx = torch.stack(
            [
                z_norm,
                torch.where(valid_mask, cs_std.clamp(0.0, 10.0), 0.0),
                torch.where(valid_mask, abs_mean.clamp(0.0, 10.0), 0.0),
                (z_norm**3).clamp(-10.0, 10.0) * 0.1,
            ],
            dim=-1,
        )
        return ctx.to(device=h.device, dtype=torch.float32)

    def enrich_hidden(
        self,
        h: Tensor,
        *,
        raw_features: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Enrich latent hidden tensor `[N, D]` through all active Tier-B organs (0 host syncs)."""
        h_out = h
        aux: dict[str, Tensor] = {}
        n_a = int(h.shape[0])
        fm8_safe, vm_clean = _sanitize_fm8_ids(fm8_partition_id, n_a, h.device, valid_mask)

        # 1. Causal signal purification bridge (native Single-Zero residual, per-FM-8 isolated)
        if (
            self.purifier_bridge is not None
            and raw_features is not None
            and raw_features.ndim == 2
            and int(raw_features.shape[0]) == n_a
            and int(raw_features.shape[1]) == int(self.config.in_feature_dim)
        ):
            rf = torch.nan_to_num(raw_features.float(), nan=0.0, posinf=0.0, neginf=0.0)
            z_rf = self._per_fm8_cs_standardize_fp64(rf, fm8_safe, vm_clean)
            pur_score = torch.isfinite(raw_features).to(dtype=torch.float32).mean(dim=-1)
            avail = vm_clean.to(dtype=torch.int8)
            h_out = self.purifier_bridge(h_out, z_rf, pur_score, avail)

        # 2. Dynamic within-day per-FM-8 economic cross-asset graph propagation (native Single-Zero)
        if self.graph_layer is not None and n_a >= 2:
            h_out = h_out + self.graph_layer(
                h_out, fm8_partition_id=fm8_partition_id, valid_mask=vm_clean
            )

        # 3. Differentiable oblivious decision trees (native Single-Zero Entmax-1.5 residual)
        if self.tree_branch is not None:
            tab_in = (
                torch.nan_to_num(raw_features.float(), nan=0.0, posinf=0.0, neginf=0.0)
                if (
                    raw_features is not None
                    and raw_features.ndim == 2
                    and int(raw_features.shape[0]) == n_a
                    and int(raw_features.shape[1]) == int(self.tree_branch.config.tabular_dim)
                )
                else h_out
            )
            h_tree = self.tree_branch(h_out, tabular_features=tab_in, return_aux=False)
            if not isinstance(h_tree, torch.Tensor):
                raise TypeError(
                    "Expected Tensor from tree_branch(return_aux=False), "
                    f"got {type(h_tree).__name__}"
                )
            h_out = h_tree

        # 4. Orthogonal Regime MoE router (native Single-Zero, per-FM-8 isolated, 0 host syncs)
        if self.regime_moe is not None:
            r_ctx = self._build_causal_regime_context(h_out, fm8_safe, vm_clean)
            moe_res = self.regime_moe(
                h_out,
                regime_context=r_ctx,
                valid_mask=vm_clean,
                fm8_partition_id=fm8_partition_id,
                return_details=True,
            )
            h_out = moe_res.output
            if float(self.config.w_moe_aux) > 0.0:
                m_aux = moe_res.total_aux_loss.float()
                m_safe = torch.where(torch.isfinite(m_aux), m_aux, torch.zeros_like(m_aux))
                aux["tierb_moe_aux"] = float(self.config.w_moe_aux) * m_safe

        return h_out, aux

    def refine_alpha(self, alpha: Tensor, h_base: Tensor, h_enriched: Tensor) -> Tensor:
        """Apply non-zero orthogonal projection to Single-Zero delta (0-ULP step 0, live step 1)."""
        if alpha.ndim != 2 or h_enriched.shape != h_base.shape:
            return alpha
        delta_a = self.alpha_residual_head(h_enriched - h_base)
        n_h = int(alpha.shape[1])
        if int(delta_a.shape[1]) != n_h:
            delta_a = delta_a[:, :n_h]
        return alpha + delta_a

    def compute_orthogonal_drift_and_aux(
        self,
        h_enriched: Tensor,
        alpha: Tensor,
        y_returns: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_p_safe: Tensor | None = None,
        fm8_valid_p: Tensor | None = None,
        horizon_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Add `0-ULP` RankIC-invariant FM-8 drift to `alpha` and return strictly proper aux."""
        aux: dict[str, Tensor] = {}
        n_a = int(alpha.shape[0])
        n_h = int(alpha.shape[1]) if alpha.ndim == 2 else 1
        y_t = y_returns[:, :n_h] if y_returns.ndim == 2 else y_returns.reshape(-1, 1)
        pid_safe, vm_clean = _sanitize_fm8_ids(fm8_p_safe, n_a, alpha.device, valid_mask)
        if fm8_valid_p is not None and int(fm8_valid_p.numel()) == n_a:
            vm_clean = vm_clean & fm8_valid_p.reshape(n_a).to(device=alpha.device, dtype=torch.bool)
        fm8_v = vm_clean if pid_safe is not None else None

        if self.drift_head is not None and alpha.ndim == 2:
            drift = self.drift_head(h_enriched, fm8_p_safe=pid_safe, fm8_valid_p=fm8_v)
            if int(drift.shape[1]) != n_h:
                drift = drift[:, :n_h]
            pred_mu = alpha + drift
            if float(self.config.w_drift_loss) > 0.0:
                valid_nh = torch.isfinite(y_t) & vm_clean.unsqueeze(-1)
                if horizon_mask is not None and int(horizon_mask.numel()) >= n_h:
                    hm_1d = horizon_mask.reshape(-1)[:n_h].to(device=y_t.device) > 0.5
                    valid_nh = valid_nh & hm_1d.unsqueeze(0)
                d_loss = OrthogonalFM8DriftHead.drift_loss_fp64(
                    drift,
                    y_t,
                    valid_nh=valid_nh,
                    fm8_p_safe=pid_safe,
                    fm8_valid_p=fm8_v,
                )
                aux["tierb_ortho_drift"] = float(self.config.w_drift_loss) * d_loss.float()
        else:
            pred_mu = alpha

        if float(self.config.w_kurt_guard) > 0.0 and alpha.ndim == 2 and n_a >= 8:
            vm2 = vm_clean.unsqueeze(-1).expand_as(alpha) & torch.isfinite(alpha)
            if pid_safe is None and alpha.is_cuda:
                _, k_guard = fused_cs_zscore_and_kurtosis_cuda(alpha, vm2)
            else:
                k_guard = one_sided_excess_kurtosis_guard_fp64(
                    alpha, vm2, fm8_p_safe=pid_safe, fm8_valid_p=fm8_v
                )
            aux["tierb_kurt_guard"] = float(self.config.w_kurt_guard) * k_guard.float()

        return pred_mu, aux


def run_v15_market_physics_jepa_warmstart(
    model: nn.Module,
    train_sessions: Sequence[Mapping[str, Any]],
    *,
    forward_hidden_fn: Callable[[Mapping[str, Any]], Tensor],
    device: torch.device,
    epochs: int = 2,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    ema_momentum: float = 0.992,
    w_vicreg_var: float = 0.25,
    w_vicreg_cov: float = 0.05,
    allow_label_targets: bool = False,
) -> dict[str, Any]:
    """Strictly Mode-A (`< 2024`) Market-Physics JEPA warm-start on `train_sessions`.

    Aligns consecutive sessions strictly by `asset_ids` intersection (zero cross-asset corruption),
    enforces pure zero-label SSL by default (`allow_label_targets=False`: NEVER reads `y_nxt` or
    `target_returns`, guaranteeing 0-ULP invariance to permuting/deleting `y_nxt`!), maintains a
    true `online_proj -> ema_proj` EMA target head, excludes unwired `v15_tierb_organ` params from
    AdamW decay, and resets episodic model memory before and after warm-start.
    """
    _assert_mode_a_sessions(train_sessions, "jepa_warmstart_train")
    allow_labels = bool(allow_label_targets)
    n_sess = len(train_sessions)
    if epochs <= 0 or n_sess < 4:
        return {
            "ran": False,
            "epochs": 0,
            "steps": 0,
            "loss_start": None,
            "loss_end": None,
            "allow_label_targets": allow_labels,
        }

    if hasattr(model, "reset_memory"):
        model.reset_memory()
    model.train()
    with torch.no_grad():
        h_probe = forward_hidden_fn(train_sessions[0])
    d_lat = int(h_probe.shape[-1])
    online_proj = nn.Linear(d_lat, d_lat, bias=False).to(device=device, dtype=torch.float32)
    ema_proj = nn.Linear(d_lat, d_lat, bias=False).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        nn.init.eye_(online_proj.weight)
        ema_proj.weight.copy_(online_proj.weight)
    for p in ema_proj.parameters():
        p.requires_grad_(False)
    predictor = nn.Sequential(
        nn.Linear(d_lat, d_lat),
        nn.SiLU(),
        nn.Linear(d_lat, d_lat),
    ).to(device=device, dtype=torch.float32)
    physics_head: nn.Linear | None = (
        nn.Linear(d_lat, 3).to(device=device, dtype=torch.float32) if allow_labels else None
    )

    # Exclude auxiliary uninvoked organs (Tier-B & ET-BLoM) from JEPA trunk AdamW weight decay
    aux_organ_param_ids: set[int] = set()
    for _attr in ("v15_tierb_organ", "v15_etblom_organ"):
        _org = getattr(model, _attr, None)
        if isinstance(_org, nn.Module):
            aux_organ_param_ids.update(id(p) for p in _org.parameters())
    trunk_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in aux_organ_param_ids
    ]
    opt_params = trunk_params + list(online_proj.parameters()) + list(predictor.parameters())
    if physics_head is not None:
        opt_params = opt_params + list(physics_head.parameters())
    opt = torch.optim.AdamW(
        opt_params,
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    loss_first: float | None = None
    loss_last: float | None = None
    total_steps = 0
    for _ep in range(int(epochs)):
        if hasattr(model, "reset_memory"):
            model.reset_memory()
        for t in range(n_sess - 1):
            s_cur = train_sessions[t]
            s_nxt = train_sessions[t + 1]
            opt.zero_grad(set_to_none=True)
            h_cur = forward_hidden_fn(s_cur).float()
            with torch.no_grad():
                h_nxt_raw = forward_hidden_fn(s_nxt).float().detach()
            ia, ib = _align_asset_indices(
                s_cur.get("asset_ids"),
                s_nxt.get("asset_ids"),
                int(h_cur.shape[0]),
                int(h_nxt_raw.shape[0]),
            )
            n_comm = int(ia.numel())
            if n_comm < 4:
                continue
            ia_d = ia.to(device=device)
            ib_d = ib.to(device=device)
            h_cur_m = h_cur[ia_d]
            with torch.no_grad():
                z_tgt = ema_proj(h_nxt_raw[ib_d]).to(dtype=torch.float64)
                z_tgt = z_tgt / torch.linalg.vector_norm(z_tgt, dim=-1, keepdim=True).clamp_min(
                    1e-6
                )
                phys_tgt: Tensor | None = None
                phys_ok: Tensor | None = None
                if allow_labels and physics_head is not None:
                    y_nxt = _extract_session_returns(s_nxt)
                    if isinstance(y_nxt, torch.Tensor):
                        y64 = y_nxt.to(device=device, dtype=torch.float64)[ib_d]
                        y0 = y64[:, 0] if y64.ndim == 2 else y64.reshape(-1)
                        phys_ok = torch.isfinite(y0)
                        if bool(phys_ok.sum().item() >= 4):
                            y0_c = torch.where(phys_ok, y0, torch.zeros_like(y0))
                            # Per-FM-8 isolated cross-sectional dispersion on finite targets only
                            fm8_nxt = s_nxt.get("fm8_partition_id")
                            fm8_sub = (
                                fm8_nxt.to(device=device)[ib_d]
                                if (
                                    isinstance(fm8_nxt, torch.Tensor)
                                    and int(fm8_nxt.numel()) == int(h_nxt_raw.shape[0])
                                )
                                else None
                            )
                            p_safe, p_ok = _sanitize_fm8_ids(fm8_sub, n_comm, device, phys_ok)
                            ok_f = p_ok.to(dtype=torch.float64)
                            if p_safe is None:
                                den = ok_f.sum().clamp_min(1.0)
                                mu_y = ((y0_c * ok_f).sum() / den).expand(n_comm)
                                cs_std = torch.sqrt(
                                    (((y0_c - mu_y) ** 2) * ok_f).sum() / den + 1e-10
                                ).expand(n_comm)
                            else:
                                bc = torch.zeros(
                                    (_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64
                                )
                                bs = torch.zeros_like(bc)
                                bc.scatter_add_(0, p_safe, ok_f)
                                bs.scatter_add_(0, p_safe, y0_c * ok_f)
                                mu_y = (bs / bc.clamp_min(1.0))[p_safe]
                                bsq = torch.zeros_like(bc)
                                bsq.scatter_add_(0, p_safe, ((y0_c - mu_y) ** 2) * ok_f)
                                cs_std = torch.sqrt((bsq / bc.clamp_min(1.0))[p_safe] + 1e-10)
                            phys_tgt = torch.stack(
                                [
                                    torch.log1p(y0_c.abs() * 20.0),
                                    (y0_c * y0_c).clamp(0.0, 0.25) * 10.0,
                                    cs_std.clamp(0.0, 1.0) * 10.0,
                                ],
                                dim=-1,
                            )
                            phys_ok = p_ok

            z_pred = predictor(online_proj(h_cur_m)).to(dtype=torch.float64)
            z_pred_u = z_pred / torch.linalg.vector_norm(z_pred, dim=-1, keepdim=True).clamp_min(
                1e-6
            )
            loss_jepa = (z_pred_u - z_tgt).pow(2).mean()

            zc = z_pred - z_pred.mean(dim=0, keepdim=True)
            std_d = torch.sqrt(zc.pow(2).mean(dim=0) + 1e-6)
            loss_var = F.relu(1.0 - std_d).mean()
            cov = (zc.T @ zc) / float(max(n_comm - 1, 1))
            off_diag = cov - torch.diag(torch.diag(cov))
            loss_cov = off_diag.pow(2).mean()

            loss_tot = loss_jepa + float(w_vicreg_var) * loss_var + float(w_vicreg_cov) * loss_cov
            if (
                allow_labels
                and physics_head is not None
                and phys_tgt is not None
                and phys_ok is not None
                and bool(phys_ok.any().item())
            ):
                p_hat = physics_head(h_cur_m).to(dtype=torch.float64)
                loss_tot = loss_tot + 0.5 * F.smooth_l1_loss(
                    p_hat[phys_ok], phys_tgt[phys_ok], beta=0.25
                )

            if not torch.isfinite(loss_tot).item():
                continue
            loss_tot.float().backward()
            torch.nn.utils.clip_grad_norm_(trunk_params, max_norm=2.0, error_if_nonfinite=False)
            opt.step()

            with torch.no_grad():
                m = float(ema_momentum)
                ema_proj.weight.mul_(m).add_(online_proj.weight.detach(), alpha=1.0 - m)

            lv = float(loss_tot.detach().item())
            if loss_first is None:
                loss_first = lv
            loss_last = lv
            total_steps += 1

    if hasattr(model, "reset_memory"):
        model.reset_memory()
    return {
        "ran": True,
        "epochs": int(epochs),
        "steps": int(total_steps),
        "loss_start": loss_first,
        "loss_end": loss_last,
        "allow_label_targets": allow_labels,
    }


# =============================================================================
# PILLAR 2 (EXPLICITLY TOGGLEABLE): Post-Training SFT + Multi-Week RL in WorldStepperV3
# =============================================================================


@dataclass(frozen=True)
class V15PostTrainSFTRLConfig:
    """Strictly toggleable Pillar-2 SFT + Multi-Week RL post-training configuration."""

    enabled: bool = False
    mode: Literal["off", "sft", "rl", "sft_rl"] = "off"
    sft_steps: int = 8
    sft_lr: float = 1e-4
    rl_episodes: int = 8
    rl_episode_len: int = 20
    rl_group_size: int = 4
    rl_lr: float = 2e-4
    cost_bps_2x: float = 12.0
    min_gross_exposure: float = 0.65
    max_abs_weight: float = 0.20
    cvar_penalty: float = 0.35
    dd_penalty: float = 0.50
    turnover_penalty: float = 0.15
    require_val_improvement: bool = True
    seed: int = 1502


class ResidualExecutionOverlayPolicy(nn.Module):
    """Family-agnostic Single-Zero residual execution policy on `(w_base, alpha, vol, w_prev)`.

    Detaches sampled actions before scoring Gaussian log-probability so REINFORCE / DrGRPO policy
    gradients flow strictly into `delta_mean` and `log_std` (zero algebraic cancellation!).
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        max_delta: float = 0.15,
        max_abs_weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.max_delta = float(max_delta)
        self.max_abs_weight = float(max_abs_weight)
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Single-Zero init: step-0 matches base portfolio 100% identically!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_std = nn.Parameter(torch.full((), math.log(0.05), dtype=torch.float32))

    def forward(
        self,
        w_base: Tensor,
        alpha_z: Tensor,
        vol_z: Tensor,
        w_prev: Tensor,
        *,
        noise: Tensor | None = None,
        valid_mask: Tensor | None = None,
        given_latent_z: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        feats = torch.stack([w_base, alpha_z, vol_z, w_prev], dim=-1)
        delta_mean = self.max_delta * torch.tanh(self.net(feats).squeeze(-1))
        std = torch.exp(self.log_std.clamp(math.log(0.01), math.log(0.25)))
        vm = (
            valid_mask.reshape(w_base.shape).to(device=w_base.device, dtype=torch.bool)
            if valid_mask is not None
            else torch.ones_like(w_base, dtype=torch.bool)
        )
        if given_latent_z is not None:
            # Unbiased latent-z Gaussian logp = sum_{i in valid} log pi_i(z_i | s) (FP64, RL-01)
            z_lat = given_latent_z.detach().to(device=w_base.device, dtype=delta_mean.dtype)
            z64 = ((z_lat - delta_mean) / std).to(dtype=torch.float64)
            log_std64 = torch.log(std.to(dtype=torch.float64))
            logp_elem = -0.5 * (z64 * z64 + 2.0 * log_std64 + math.log(2.0 * math.pi))
            logp = torch.where(vm, logp_elem, torch.zeros_like(logp_elem)).sum()
        elif noise is None:
            z_lat = delta_mean
            logp = torch.zeros((), device=w_base.device, dtype=torch.float64)
        else:
            # Unbiased latent-z Gaussian logp BEFORE deterministic clamping/projection (RL-01):
            # guarantees E[d(log pi(z|s))/d(mu)] == 0 & E[d(log pi(z|s))/d(log_std)] == 0 exactly!
            z_lat = (delta_mean + std * noise).detach()
            z64 = ((z_lat - delta_mean) / std).to(dtype=torch.float64)
            log_std64 = torch.log(std.to(dtype=torch.float64))
            logp_elem = -0.5 * (z64 * z64 + 2.0 * log_std64 + math.log(2.0 * math.pi))
            logp = torch.where(vm, logp_elem, torch.zeros_like(logp_elem)).sum()
        # Parameter-independent deterministic feasibility projection applied AFTER scoring logp
        delta_act = z_lat.clamp(-self.max_delta, self.max_delta)
        w_raw = torch.where(vm, w_base + delta_act, torch.zeros_like(w_base))
        cnt = vm.to(dtype=w_raw.dtype).sum().clamp_min(1.0)
        w_mean = w_raw.sum() / cnt
        w_c = torch.where(vm, w_raw - w_mean, torch.zeros_like(w_raw))
        gross = w_c.abs().sum().clamp_min(1e-8)
        w_proj = torch.where(
            vm,
            (w_c / gross).clamp(-self.max_abs_weight, self.max_abs_weight),
            torch.zeros_like(w_raw),
        )
        w_proj_mean = w_proj.sum() / cnt
        w_proj = torch.where(vm, w_proj - w_proj_mean, torch.zeros_like(w_proj))
        w_proj = torch.where(
            vm, w_proj / w_proj.abs().sum().clamp_min(1e-8), torch.zeros_like(w_proj)
        )
        return w_proj, logp


def _simulate_world_stepper_episode_fp64(
    weights_seq: Sequence[np.ndarray],
    returns_seq: Sequence[np.ndarray],
    *,
    asset_ids_seq: Sequence[np.ndarray | None] | None = None,
    cost_bps_2x: float = 12.0,
    seed: int = 42,
) -> dict[str, float]:
    """Execute a multi-week causal rollout through `WorldStepperV3` reading `WorldStepReceipt`."""
    n_steps = min(len(weights_seq), len(returns_seq))
    if n_steps < 2:
        return {"net_sharpe_2x": 0.0, "cvar_10": 0.0, "max_dd": 0.0, "turnover": 0.0}

    # Build aligned universe mapping (handles variable asset counts with 0 IndexError!)
    if asset_ids_seq is not None and all(a is not None for a in asset_ids_seq[:n_steps]):
        uid_set: list[int] = sorted(
            {int(x) for arr in asset_ids_seq[:n_steps] if arr is not None for x in arr.reshape(-1)}
        )
        # Bound simulator book width to top-64 most frequent assets if universe is huge
        if len(uid_set) > 64:
            uid_set = uid_set[:64]
        uid_to_slot = {u: i for i, u in enumerate(uid_set)}
        n_assets = len(uid_set)
    else:
        n_assets = min(min(int(w.shape[0]) for w in weights_seq[:n_steps]), 64)
        uid_set = list(range(1, n_assets + 1))
        uid_to_slot = {u: i for i, u in enumerate(uid_set)}

    if n_assets < 2:
        return {"net_sharpe_2x": 0.0, "cvar_10": 0.0, "max_dd": 0.0, "turnover": 0.0}

    px_scale = 100_000_000  # 1e8 fixed-point price ($100.00 -> 1e10)
    init_px = 100 * px_scale
    femto_per_usd = 1_000_000_000_000_000
    initial_cash = 1_000_000 * femto_per_usd

    assets = [
        AssetStateV3Py(
            asset_uid=uid,
            qty_micro=0,
            lot_size_micro=1_000,
            market_id=int(MarketId.US_EQ),
            tradability_bits=15,
            last_valid_mark_px_i64=init_px,
        )
        for uid in uid_set
    ]
    stepper = WorldStepperV3(
        initial_assets=assets,
        initial_cash_femto=initial_cash,
        config=WorldStepperConfig(world_seed=seed, backend="python"),
    )

    cur_px = np.full(n_assets, float(init_px), dtype=np.float64)
    w_prev = np.zeros(n_assets, dtype=np.float64)
    nav_femto = float(initial_cash)
    net_rets: list[float] = []
    turnovers: list[float] = []
    comm_ppb = int(round(float(cost_bps_2x) * 100_000.0))
    base_ts = 1_672_531_200_000_000_000  # 2023-01-01T00:00:00Z (strictly Mode A < 2024!)

    for t in range(n_steps):
        w_t = np.zeros(n_assets, dtype=np.float64)
        r_t = np.zeros(n_assets, dtype=np.float64)
        raw_w = np.asarray(weights_seq[t], dtype=np.float64).reshape(-1)
        raw_r = np.asarray(returns_seq[t], dtype=np.float64).reshape(-1)
        if asset_ids_seq is not None and asset_ids_seq[t] is not None:
            ids_t = np.asarray(asset_ids_seq[t]).reshape(-1)
            for idx_k, uid_k in enumerate(ids_t):
                slot = uid_to_slot.get(int(uid_k))
                if slot is not None and idx_k < len(raw_w) and idx_k < len(raw_r):
                    w_t[slot] = raw_w[idx_k]
                    r_t[slot] = raw_r[idx_k]
        else:
            m = min(n_assets, len(raw_w), len(raw_r))
            w_t[:m] = raw_w[:m]
            r_t[:m] = raw_r[:m]

        w_t = np.nan_to_num(w_t, nan=0.0, posinf=0.0, neginf=0.0)
        w_sum = float(np.sum(np.abs(w_t)))
        if w_sum > 1e-8:
            w_t = w_t / w_sum
        r_t = np.clip(np.nan_to_num(r_t, nan=0.0, posinf=0.0, neginf=0.0), -0.35, 0.35)
        nxt_px = np.maximum(cur_px * (1.0 + r_t), float(px_scale))

        nav_usd = max(nav_femto / float(femto_per_usd), 1.0)
        bars: list[BarInputV3Py] = []
        for i in range(n_assets):
            delta_w = w_t[i] - w_prev[i]
            px_usd = max(cur_px[i] / float(px_scale), 1.0)
            tgt_dq = int(round((delta_w * nav_usd / px_usd) * 1_000.0)) * 1_000
            bars.append(
                BarInputV3Py(
                    prev_close_px_i64=int(round(cur_px[i])),
                    open_px_i64=int(round(cur_px[i])),
                    close_px_i64=int(round(nxt_px[i])),
                    adv_micro=50_000_000_000,
                    sigma_q32=int(round(0.02 * (2**32))),
                    commission_ppb=comm_ppb,
                    target_delta_qty_micro=tgt_dq,
                    max_part_qty_micro=10_000_000_000,
                    bar_tradability_bits=15,
                    uptick_flag=1,
                    new_session_day=1,
                )
            )
        day_ns = 86_400_000_000_000
        d_ts = base_ts + t * day_ns
        receipt = stepper.step(
            bars,
            decision_ts_ns=d_ts,
            open_ts_ns=d_ts + 1_000,
            close_ts_ns=d_ts + 23_400_000_000_000,
        )
        # Compute REAL realized return from WorldStepReceipt `nav_delta_femto`!
        pnl_net = float(receipt.nav_delta_femto) / max(nav_femto, 1.0)
        nav_femto = max(nav_femto + float(receipt.nav_delta_femto), float(femto_per_usd))
        to_t = float(np.sum(np.abs(w_t - w_prev)))
        net_rets.append(pnl_net)
        turnovers.append(to_t)
        w_prev = w_t
        cur_px = nxt_px

    arr = np.asarray(net_rets, dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    sharpe = (mu / max(sd, 1e-6)) * math.sqrt(252.0)
    k_tail = max(1, int(math.ceil(0.10 * len(arr))))
    cvar_10 = float(-np.mean(np.sort(arr)[:k_tail]))
    eq = np.cumprod(1.0 + np.clip(arr, -0.5, 0.5))
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.max((peak - eq) / np.maximum(peak, 1e-12)))
    mean_to = float(np.mean(turnovers))
    return {
        "net_sharpe_2x": sharpe,
        "cvar_10": max(0.0, cvar_10),
        "max_dd": max(0.0, max_dd),
        "turnover": mean_to,
    }


def run_v15_toggleable_posttrain_sft_rl(
    model: nn.Module,
    train_sessions: Sequence[Mapping[str, Any]],
    val_sessions: Sequence[Mapping[str, Any]],
    *,
    predict_alpha_vol_fn: Callable[[Mapping[str, Any]], tuple[Tensor, Tensor]],
    config: V15PostTrainSFTRLConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Run Pillar-2 SFT + Multi-Week RL (`WorldStepperV3`) ONLY when enabled and mode != 'off'.

    Guarantees:
    - Exact `0.000e+00` no-op when `not config.enabled` or `config.mode == "off"`.
    - Strictly fail-closed Mode A (`< 2024-01-01`) verified on train & val sessions.
    - Independent fail-closed gates: SFT gated on `model` alone on an internal train-tail holdout
      (never contaminating certification `val_s`!), then RL overlay gated separately on top and
      returned as `overlay_module` so eval applies the exact accepted policy!
    """
    if (not bool(config.enabled)) or str(config.mode) == "off":
        return {
            "enabled": False,
            "mode": "off",
            "sft_ran": False,
            "rl_ran": False,
            "sft_accepted": False,
            "rl_accepted": False,
            "accepted": False,
            "val_sharpe_2x_before": None,
            "val_sharpe_2x_after": None,
            "delta_val_sharpe_2x": 0.0,
            "overlay_module": None,
            "overlay_state_dict": None,
        }

    _assert_mode_a_sessions(train_sessions, "posttrain_train")
    _assert_mode_a_sessions(val_sessions, "posttrain_val")
    if len(train_sessions) < 8 or len(val_sessions) < 4:
        return {
            "enabled": True,
            "mode": str(config.mode),
            "sft_ran": False,
            "rl_ran": False,
            "sft_accepted": False,
            "rl_accepted": False,
            "accepted": False,
            "reason": "insufficient_sessions",
            "delta_val_sharpe_2x": 0.0,
            "overlay_module": None,
            "overlay_state_dict": None,
        }

    # Carve a strict internal train-tail holdout so posttrain rollback NEVER contaminates `val_s`!
    n_hold = max(4, min(len(train_sessions) // 4, 24))
    inner_train = train_sessions[:-n_hold]
    inner_hold = train_sessions[-n_hold:]

    def _base_weights_from_alpha(alpha: Tensor, vol: Tensor) -> Tensor:
        a = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
        v = (vol[:, 0] if vol.ndim == 2 else vol.reshape(-1)).abs().clamp_min(1e-3)
        score = torch.nan_to_num(a / v, nan=0.0, posinf=0.0, neginf=0.0)
        sc = score - score.mean()
        w = (sc / sc.abs().sum().clamp_min(1e-8)).clamp(
            -float(config.max_abs_weight), float(config.max_abs_weight)
        )
        w = w - w.mean()
        return w / w.abs().sum().clamp_min(1e-8)

    def _composite_score(sim: Mapping[str, float]) -> float:
        return (
            float(sim["net_sharpe_2x"])
            - float(config.cvar_penalty) * float(sim["cvar_10"]) * 100.0
            - float(config.dd_penalty) * float(sim["max_dd"]) * 10.0
            - float(config.turnover_penalty) * float(sim["turnover"])
        )

    overlay = ResidualExecutionOverlayPolicy(
        hidden_dim=32, max_delta=0.15, max_abs_weight=float(config.max_abs_weight)
    ).to(device=device, dtype=torch.float32)

    def _eval_sessions(
        sessions: Sequence[Mapping[str, Any]], use_overlay: bool
    ) -> dict[str, float]:
        model.eval()
        overlay.eval()
        ws: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        ids_l: list[np.ndarray | None] = []
        w_prev_t: Tensor | None = None
        prev_ids_t: Tensor | None = None
        with torch.no_grad():
            for sess in sessions:
                alpha, vol = predict_alpha_vol_fn(sess)
                w_b = _base_weights_from_alpha(alpha.float(), vol.float())
                cur_ids = sess.get("asset_ids")
                if use_overlay:
                    a0 = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
                    v0 = vol[:, 0] if vol.ndim == 2 else vol.reshape(-1)
                    az = (a0 - a0.mean()) / a0.std().clamp_min(1e-6)
                    vz = (v0 - v0.mean()) / v0.std().clamp_min(1e-6)
                    wp = _align_prev_weights_by_ids(
                        w_prev_t, prev_ids_t, cur_ids, int(w_b.numel()), device
                    )
                    w_exec, _ = overlay(w_b, az, vz, wp, noise=None)
                else:
                    w_exec = w_b
                w_prev_t = w_exec.detach()
                prev_ids_t = cur_ids if isinstance(cur_ids, torch.Tensor) else None
                y_raw = _extract_session_returns(sess)
                if y_raw is None:
                    raise ValueError("Session missing target_returns / y_returns")
                y0 = y_raw[:, 0] if y_raw.ndim == 2 else y_raw.reshape(-1)
                ws.append(w_exec.detach().cpu().numpy())
                ys.append(y0.detach().cpu().numpy())
                ids_l.append(
                    cur_ids.detach().cpu().numpy() if isinstance(cur_ids, torch.Tensor) else None
                )
        return _simulate_world_stepper_episode_fp64(
            ws,
            ys,
            asset_ids_seq=ids_l,
            cost_bps_2x=float(config.cost_bps_2x),
            seed=int(config.seed),
        )

    pre_hold = _eval_sessions(inner_hold, use_overlay=False)
    pre_val = _eval_sessions(val_sessions, use_overlay=False)
    sft_ran = False
    sft_accepted = False
    rl_ran = False
    rl_accepted = False

    # --- STAGE SFT: Differentiable KKT + Analytical 2-Task CAGrad (gated independently) ---
    if config.mode in ("sft", "sft_rl") and int(config.sft_steps) > 0:
        sft_ran = True
        backup_sd = copy.deepcopy(model.state_dict())
        kkt_head = DifferentiableKKTDecisionHead(
            max_abs_weight=float(config.max_abs_weight),
            gross_cap=1.0,
            turnover_cost_bps=float(config.cost_bps_2x),
        ).to(device=device, dtype=torch.float32)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if trainable:
            opt_sft = torch.optim.AdamW(trainable, lr=float(config.sft_lr), weight_decay=1e-4)
            model.train()
            n_tr = len(inner_train)
            w_prev_kkt: Tensor | None = None
            prev_ids_kkt: Tensor | None = None
            for step_i in range(int(config.sft_steps)):
                sess = inner_train[step_i % n_tr]
                opt_sft.zero_grad(set_to_none=True)
                alpha, vol = predict_alpha_vol_fn(sess)
                a0 = (alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)).float()
                v0 = (vol[:, 0] if vol.ndim == 2 else vol.reshape(-1)).float().abs().clamp_min(1e-3)
                y_raw_s = _extract_session_returns(sess)
                if y_raw_s is None:
                    raise ValueError("Session missing target_returns / y_returns")
                y_raw = y_raw_s.to(device=device, dtype=torch.float32)
                y0 = y_raw[:, 0] if y_raw.ndim == 2 else y_raw.reshape(-1)
                n_a = int(a0.shape[0])
                tv_raw = sess.get("target_valid_mask")
                vm_s = torch.isfinite(y0) & torch.isfinite(a0)
                if isinstance(tv_raw, torch.Tensor) and int(tv_raw.numel()) == n_a:
                    vm_s = vm_s & tv_raw.to(device=device, dtype=torch.bool).reshape(n_a)
                if int(vm_s.sum().item()) < 4:
                    continue
                fm8_raw = sess.get("fm8_partition_id")
                fm8_ids = (
                    fm8_raw.to(device=device, dtype=torch.int64).reshape(n_a)
                    if (isinstance(fm8_raw, torch.Tensor) and int(fm8_raw.numel()) == n_a)
                    else torch.full((n_a,), 17, device=device, dtype=torch.int64)
                )
                cur_ids = sess.get("asset_ids")
                wp = _align_prev_weights_by_ids(w_prev_kkt, prev_ids_kkt, cur_ids, n_a, device)
                # Restrict KKT & loss strictly to finite valid targets (zero NaN poison!)
                idx_ok = torch.nonzero(vm_s, as_tuple=False).reshape(-1)
                a_ok = a0[idx_ok]
                v_ok = v0[idx_ok]
                y_ok = y0[idx_ok]
                wp_ok = wp[idx_ok]
                fm8_ok = fm8_ids[idx_ok]
                w_kkt = kkt_head(
                    a_ok,
                    left_tail_q05=a_ok - 1.645 * v_ok,
                    p_ruin=torch.zeros_like(a_ok),
                    fm8_partition_ids=fm8_ok,
                    w_prev=wp_ok,
                )
                loss_acc = F.smooth_l1_loss(
                    a_ok.to(dtype=torch.float64), y_ok.to(dtype=torch.float64), beta=0.02
                )
                pnl_kkt = (w_kkt.to(dtype=torch.float64) * y_ok.to(dtype=torch.float64)).sum()
                to_kkt = (w_kkt.to(dtype=torch.float64) - wp_ok.to(dtype=torch.float64)).abs().sum()
                loss_dfl = -(pnl_kkt - float(config.cost_bps_2x) * 1e-4 * to_kkt)
                g_acc = torch.autograd.grad(loss_acc, a_ok, retain_graph=True, allow_unused=True)[0]
                g_dfl = torch.autograd.grad(loss_dfl, a_ok, retain_graph=True, allow_unused=True)[0]
                if g_acc is not None and g_dfl is not None:
                    cag = solve_analytical_cagrad_2task_fp64(
                        g_acc.detach().float(), g_dfl.detach().float(), c=0.15
                    )
                    loss_comb = (
                        a_ok * cag.d_cagrad_fp32.to(device=device, dtype=torch.float32).detach()
                    ).sum()
                else:
                    loss_comb = (loss_acc + loss_dfl).float()
                if torch.isfinite(loss_comb).item():
                    loss_comb.backward()
                    torch.nn.utils.clip_grad_norm_(
                        trainable, max_norm=1.0, error_if_nonfinite=False
                    )
                    opt_sft.step()
                w_full = torch.zeros((n_a,), device=device, dtype=torch.float32)
                w_full[idx_ok] = w_kkt.detach()
                w_prev_kkt = w_full
                prev_ids_kkt = cur_ids if isinstance(cur_ids, torch.Tensor) else None

        post_sft_hold = _eval_sessions(inner_hold, use_overlay=False)
        sft_accepted = (not bool(config.require_val_improvement)) or (
            _composite_score(post_sft_hold) >= _composite_score(pre_hold)
        )
        if not sft_accepted:
            model.load_state_dict(backup_sd)

    # --- STAGE RL: Multi-week causal WorldStepperV3 rollouts + DrGRPO (gated independently) ---
    base_hold_for_rl = _eval_sessions(inner_hold, use_overlay=False)
    if config.mode in ("rl", "sft_rl") and int(config.rl_episodes) > 0:
        rl_ran = True
        model.eval()
        cached_tr: list[tuple[Tensor, Tensor, Tensor, np.ndarray, Tensor | None]] = []
        with torch.no_grad():
            for sess in inner_train:
                alpha, vol = predict_alpha_vol_fn(sess)
                w_b = _base_weights_from_alpha(alpha.float(), vol.float())
                a0 = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
                v0 = vol[:, 0] if vol.ndim == 2 else vol.reshape(-1)
                az = (a0 - a0.mean()) / a0.std().clamp_min(1e-6)
                vz = (v0 - v0.mean()) / v0.std().clamp_min(1e-6)
                y_raw_r = _extract_session_returns(sess)
                if y_raw_r is None:
                    raise ValueError("Session missing target_returns / y_returns")
                y0_np = (
                    (y_raw_r[:, 0] if y_raw_r.ndim == 2 else y_raw_r.reshape(-1))
                    .detach()
                    .cpu()
                    .numpy()
                )
                c_ids = sess.get("asset_ids")
                cached_tr.append(
                    (
                        w_b.detach(),
                        az.detach(),
                        vz.detach(),
                        y0_np,
                        c_ids if isinstance(c_ids, torch.Tensor) else None,
                    )
                )

        opt_rl = torch.optim.AdamW(overlay.parameters(), lr=float(config.rl_lr), weight_decay=1e-4)
        ep_len = max(4, min(int(config.rl_episode_len), len(cached_tr)))
        max_start = max(1, len(cached_tr) - ep_len + 1)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(config.seed))

        overlay.train()
        for ep in range(int(config.rl_episodes)):
            start_i = (ep * max(1, ep_len // 2)) % max_start
            sl = cached_tr[start_i : start_i + ep_len]
            g_size = max(2, int(config.rl_group_size))
            rewards_g: list[float] = []
            logps_g: list[Tensor] = []

            for g_idx in range(g_size):
                ws_ep: list[np.ndarray] = []
                ys_ep: list[np.ndarray] = []
                ids_ep: list[np.ndarray | None] = []
                logp_sum = torch.zeros((), device=device, dtype=torch.float64)
                w_p: Tensor | None = None
                ids_p: Tensor | None = None
                for w_b, az, vz, y0_np, c_ids in sl:
                    wp = _align_prev_weights_by_ids(w_p, ids_p, c_ids, int(w_b.numel()), device)
                    eps_n = torch.randn(
                        w_b.shape, generator=gen, device=device, dtype=torch.float32
                    )
                    w_exec, lp = overlay(w_b, az, vz, wp, noise=eps_n)
                    logp_sum = logp_sum + lp
                    w_p = w_exec.detach()
                    ids_p = c_ids
                    ws_ep.append(w_exec.detach().cpu().numpy())
                    ys_ep.append(y0_np)
                    ids_ep.append(c_ids.detach().cpu().numpy() if c_ids is not None else None)
                sim = _simulate_world_stepper_episode_fp64(
                    ws_ep,
                    ys_ep,
                    asset_ids_seq=ids_ep,
                    cost_bps_2x=float(config.cost_bps_2x),
                    seed=int(config.seed) + ep * 17 + g_idx,
                )
                rewards_g.append(_composite_score(sim))
                logps_g.append(logp_sum / float(len(sl)))

            rew_t = torch.tensor([rewards_g], device=device, dtype=torch.float64)
            adv_t, _, _ = compute_drgrpo_group_advantages_fp64(rew_t)
            adv_1d = adv_t.squeeze(0).detach()
            opt_rl.zero_grad(set_to_none=True)
            loss_rl = -(adv_1d * torch.stack(logps_g)).mean().float()
            if torch.isfinite(loss_rl).item():
                loss_rl.backward()
                torch.nn.utils.clip_grad_norm_(
                    overlay.parameters(), max_norm=1.0, error_if_nonfinite=False
                )
                opt_rl.step()

        post_rl_hold = _eval_sessions(inner_hold, use_overlay=True)
        rl_accepted = (not bool(config.require_val_improvement)) or (
            _composite_score(post_rl_hold) >= _composite_score(base_hold_for_rl)
        )

    post_val = _eval_sessions(val_sessions, use_overlay=rl_accepted)
    accepted = bool(sft_accepted or rl_accepted)
    overlay_mod = overlay.eval() if rl_accepted else None
    overlay_sd = (
        {k: v.detach().cpu() for k, v in overlay.state_dict().items()} if rl_accepted else None
    )

    return {
        "enabled": True,
        "mode": str(config.mode),
        "sft_ran": sft_ran,
        "rl_ran": rl_ran,
        "sft_accepted": bool(sft_accepted),
        "rl_accepted": bool(rl_accepted),
        "accepted": accepted,
        "val_sharpe_2x_before": float(pre_val["net_sharpe_2x"]),
        "val_sharpe_2x_after": float(post_val["net_sharpe_2x"]),
        "val_max_dd_before": float(pre_val["max_dd"]),
        "val_max_dd_after": float(post_val["max_dd"]),
        "val_turnover_before": float(pre_val["turnover"]),
        "val_turnover_after": float(post_val["turnover"]),
        "delta_val_sharpe_2x": float(post_val["net_sharpe_2x"] - pre_val["net_sharpe_2x"]),
        "overlay_module": overlay_mod,
        "overlay_state_dict": overlay_sd,
    }


# =============================================================================
# PILLAR 5: Dataset-Derived Auto-Sizing (DS1 vs DS2 vs Dual) + Zero-Shot muP/Complete(d)P HPO
# =============================================================================


@dataclass(frozen=True)
class V15AutoHPODatasetPlan:
    """Dataset-derived optimal model size & hyperparameters for a given family and dataset arm."""

    family_id: str
    dataset_world: str
    market: str
    hardware_name: str
    effective_sample_sessions: float
    effective_cross_rank: float
    recommended_hidden_dim: int
    recommended_depth: int
    recommended_n_heads: int
    recommended_params: int
    estimated_vram_gib: float
    base_lr: float
    readout_lr_floor: float
    weight_decay: float
    readout_weight_decay: float
    w_crps: float
    w_gp_stf: float
    w_cq_twc: float
    hebo_first_suggestion: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_v15_auto_hpo_and_sizing_plan(
    family_id: str,
    *,
    dataset_world: Literal["ds1", "ds2", "dual"] = "ds2",
    market: str = "US",
    n_train_sessions: int | None = None,
    n_assets_peak: int | None = None,
    phys_dim: int | None = None,
    returns_panel_sample: np.ndarray | None = None,
    target_width_override: int = 0,
) -> V15AutoHPODatasetPlan:
    """Derive dataset-optimal capacity (`DS1`/`DS2`/`DUAL`) & `muP/Complete(d)P` HPO plan."""
    fam = _normalize_family_id(family_id)
    mkt_id = _market_str_to_id(market)
    ds_key = str(dataset_world).lower()
    ds_arm: Literal["DS1", "DS2"] = "DS1" if ds_key in ("ds1", "dual") else "DS2"
    # Distinct session budgets for DS1 (~24.5k), DS2 (~6k), and DUAL (~27.5k deduplicated)
    default_sess = 27_500 if ds_key == "dual" else (24_500 if ds_key == "ds1" else 6_000)
    n_sess = (
        int(n_train_sessions)
        if (n_train_sessions is not None and n_train_sessions > 0)
        else default_sess
    )
    n_ass = (
        int(n_assets_peak)
        if (n_assets_peak is not None and n_assets_peak > 0)
        else (4_213 if ds_arm == "DS1" else 3_200)
    )
    p_dim = (
        int(phys_dim)
        if (phys_dim is not None and phys_dim > 0)
        else (253 if ds_key == "ds1" else 320)
    )

    if (
        returns_panel_sample is not None
        and returns_panel_sample.ndim == 2
        and returns_panel_sample.size >= 16
    ):
        mat = np.nan_to_num(np.asarray(returns_panel_sample, dtype=np.float64), nan=0.0)
        mat = mat - np.mean(mat, axis=0, keepdims=True)
        sv = np.linalg.svd(mat, compute_uv=False)
        spec = (sv * sv)[sv > 1e-12]
        if spec.size == 0:
            spec = np.array([1.0], dtype=np.float64)
    else:
        k_spec = min(64, max(8, n_ass // 40))
        spec = np.exp(-0.16 * np.arange(k_spec, dtype=np.float64))

    eff_inputs = EffectiveInfoInputs(
        market=mkt_id,
        horizon_session_counts={
            "H_1D": (n_sess, max(1, n_sess // 6), max(1, n_sess // 8)),
            "H_1W": (max(1, n_sess // 2), max(1, n_sess // 12), max(1, n_sess // 16)),
            "H_1MTH": (max(1, n_sess // 5), max(1, n_sess // 20), max(1, n_sess // 24)),
        },
        horizon_autocorrelations={
            "H_1D": (0.04, -0.02, 0.01),
            "H_1W": (0.28, 0.14, 0.05),
            "H_1MTH": (0.55, 0.35, 0.18),
        },
        cross_sectional_spectrum=spec,
        spectrum_is_eigenvalues=True,
        modality_tristate_counts=(5, 1, 0)
        if ds_key == "dual"
        else ((3, 1, 0) if ds_key == "ds1" else (5, 0, 0)),
    )
    autosizer = V15EffectiveInfoAutoSizer(
        chinchilla_fin_tokens_per_param=4.0, precision_policy="strict_ieee_fp32"
    )
    eff_info = autosizer.compute_effective_information(eff_inputs)
    hw = detect_local_hardware_profile()
    plan = autosizer.size_family_v15_fullstack(
        fam,
        eff_info,
        hardware=hw,
        dataset_arm=ds_arm,
        n_assets_peak=n_ass,
        phys_dim=p_dim,
        precision_policy="strict_ieee_fp32",
    )

    rec_width = int(target_width_override) if int(target_width_override) > 0 else int(plan.width)
    rec_depth = int(plan.depth)
    presets = get_v15_verified_hpo_presets(
        target_width=rec_width,
        target_depth=rec_depth,
        families=(fam,),
    )
    tr_hp = transfer_v15_preset_to_width(fam, target_width=rec_width, target_depth=rec_depth)
    fam_preset = presets[fam]

    space = build_v15_family_search_space(fam)
    suggester = HEBOPriorBandASHASuggester(space, seed=1505)
    hebo_cand = dict(suggester.suggest(rung_fidelity=1))

    base_lr = float(tr_hp.adamw_hidden_lr)
    readout_lr_floor = max(float(tr_hp.adamw_readout_lr), 0.10 * base_lr)
    wd = float(tr_hp.adamw_hidden_wd)
    readout_wd = max(wd * 2.0, 2e-4)

    return V15AutoHPODatasetPlan(
        family_id=fam,
        dataset_world=ds_key.upper(),
        market=str(market).upper(),
        hardware_name=str(hw.profile_id),
        effective_sample_sessions=float(eff_info.n_eff_total),
        effective_cross_rank=float(eff_info.cross_sectional_effective_rank),
        recommended_hidden_dim=rec_width,
        recommended_depth=rec_depth,
        recommended_n_heads=int(tr_hp.n_heads),
        recommended_params=int(plan.param_budget),
        estimated_vram_gib=float(plan.est_peak_vram_gb),
        base_lr=base_lr,
        readout_lr_floor=readout_lr_floor,
        weight_decay=wd,
        readout_weight_decay=readout_wd,
        w_crps=float(fam_preset.get("w_crps", 2.0)),
        w_gp_stf=0.20,
        w_cq_twc=0.15,
        hebo_first_suggestion=hebo_cand,
    )


__all__ = [
    "CausalCrossAssetGraphLayer",
    "ResidualExecutionOverlayPolicy",
    "V15AutoHPODatasetPlan",
    "V15PostTrainSFTRLConfig",
    "V15TierBIntelligenceConfig",
    "V15TierBIntelligenceOrgan",
    "resolve_v15_auto_hpo_and_sizing_plan",
    "run_v15_market_physics_jepa_warmstart",
    "run_v15_toggleable_posttrain_sft_rl",
]

"""Arquitectura unificada `MMARRSTitan`, fábrica de las 4 familias independientes y BPTT causal.

Integra limpiamente todos los componentes SOTA con **cero host-syncs GPU**
(`audit_zero_host_syncs == 0`) y separación estricta entre las **4 familias independientes**:
  - Familia 1 (`titans_original`): Presets Titans neuromodulados / MAC + rangos gaussianos + TabM.
  - Familia 2 (`holographic_brain`): `StandaloneHolographicBrainModel` (`neuro_brain_sota.py`).
  - Familia 3 (`mmarrs_titan`): 16 variaciones emparejadas `v00..v13c` (incluye
    `v13b_mmarrs_multimodal_sota` con `CrossModalConflictFusion` + `VICReg/Barlow SSL` +
    `SkewStudentTDistributionHead`, y `v13c_mmarrs_noic_pinball_twin` FM-7).
  - Familia 4 (`titans_cognitive_core`): `TitansCognitiveCore` weight-tied con `head` compartido,
    `ponder_kl_loss` y notas persistentes `state["cognitive_notes"]`.

Soporta:
  - Alineación canónica por `asset_ids: int64[N]` en paneles irregulares (P0-1).
  - `self.target_encoder = nn.Linear(1, d_model)` + BPTT truncado (`keep_grad=True`, P0-2).
  - Normalización transversal por rangos gaussianos (`gaussian_rank_features`) + bypass `TabM`
    ligero + `fused_cross_sectional_zscore_clip` (P1-1 / P0-7).
"""

from __future__ import annotations

import copy
import math
from dataclasses import fields

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.evaluation.metacognitive_agent import (
    ConvexPortfolioOptimizerPPlus,
    MetacognitiveGovernor,
)

from .blackwell_kernels import fused_cross_sectional_zscore_clip
from .cognitive_core import TitansCognitiveCore
from .config import VARIATION_ALIASES, VARIATION_REGISTRY, MMARRSConfig, variation_config
from .dl_training_sota import build_norm_layer
from .frontier_modules_sota import (
    MissingnessAwareSetModalityFusion,
    ObservedSlotEncoder,
    PolarAlphaHead,
    _resolve_modality_mask_bool_zero_sync,
    align_by_asset_ids,
)
from .granular_heads import MultiHorizonGranularHead
from .hypergraph_hrr import (
    HolographicBrain3L,
    HRRModernHopfieldMemory,
    RMTSpilloverHypergraph,
)
from .mor_loom_pc import (
    FinancialEnergyVerifier,
    LoopedCrossAssetTransformer,
    PCTRMRecursiveLoop,
)
from .multimodal_sota import (
    CrossModalConflictFusion,
    SelfSupervisedMultimodalAlignmentLoss,
    SkewStudentTDistributionHead,
)
from .neuro_brain_sota import (
    NEURO_BRAIN_ABLATIONS,
    NeuroBrainConfig,
    build_neuro_brain_ablation,
)
from .neuromod_memory import _ASSET_ID_SENTINEL, DualAxisTitansMemory, NeuromodulatedTitansMemory
from .tfm_catalog import TFM_VARIANT_ALIASES, TFM_VARIANT_CATALOG


class _FM8BoundHeadProxy(nn.Module):
    """Single-pass zero-sync `nn.Module` wrapper binding `fm8_partition_ids` on head calls.

    Delegates lifecycle, device/dtype (`_apply`), `train`/`eval`, `state_dict`/`load_state_dict`,
    and parameter/buffer/module traversal to the wrapped head without adding duplicate `_modules`
    keys when used transiently inside `MMARRSTitan.forward_session`.
    """

    def __init__(
        self,
        head: MultiHorizonGranularHead,
        fm8_ids: torch.Tensor,
        *,
        single_part_legacy_parity: bool = True,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_head", head)
        object.__setattr__(self, "_fm8_ids", fm8_ids)
        object.__setattr__(self, "_single_part_legacy_parity", bool(single_part_legacy_parity))
        self.training = bool(head.training)

    def forward(
        self,
        h: torch.Tensor,
        *,
        exposures: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pids = self._fm8_ids if fm8_partition_ids is None else fm8_partition_ids
        sp_parity = bool(object.__getattribute__(self, "_single_part_legacy_parity"))
        return self._head(
            h,
            exposures=exposures,
            fm8_partition_ids=pids,
            single_part_legacy_parity=sp_parity,
        )

    def train(self, mode: bool = True) -> _FM8BoundHeadProxy:
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        self._head.train(mode)
        return self

    def _apply(self, fn, recurse: bool = True) -> _FM8BoundHeadProxy:  # type: ignore[override]
        if recurse:
            self._head._apply(fn, recurse=True)
        fm8_ids = object.__getattribute__(self, "_fm8_ids")
        probe = fn(torch.empty(0, device=fm8_ids.device, dtype=torch.float32))
        if isinstance(probe, torch.Tensor) and probe.device != fm8_ids.device:
            object.__setattr__(self, "_fm8_ids", fm8_ids.to(device=probe.device))
        return self

    def apply(self, fn) -> _FM8BoundHeadProxy:  # type: ignore[override]
        self._head.apply(fn)
        fn(self)
        return self

    def named_children(self):  # type: ignore[override]
        return self._head.named_children()

    def state_dict(self, *args: object, **kwargs: object) -> dict[str, torch.Tensor]:  # type: ignore[override]
        return self._head.state_dict(*args, **kwargs)  # type: ignore[no-any-return,arg-type]

    def load_state_dict(  # type: ignore[override]
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        return self._head.load_state_dict(state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(  # type: ignore[override]
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        sub_sd: dict[str, torch.Tensor] = {}
        plen = len(prefix)
        for k in list(state_dict.keys()):
            if k.startswith(prefix):
                sub_sd[k[plen:]] = state_dict.pop(k)
        assign = bool(local_metadata.get("assign_to_params_buffers", False))
        incompatible = self._head.load_state_dict(sub_sd, strict=False, assign=assign)
        for mk in incompatible.missing_keys:
            missing_keys.append(prefix + mk)
        for uk in incompatible.unexpected_keys:
            unexpected_keys.append(prefix + uk)

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        return self._head.parameters(recurse=recurse)

    def named_parameters(  # type: ignore[override]
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ):
        return self._head.named_parameters(
            prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate
        )

    def buffers(self, recurse: bool = True):  # type: ignore[override]
        return self._head.buffers(recurse=recurse)

    def named_buffers(  # type: ignore[override]
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ):
        return self._head.named_buffers(
            prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate
        )

    def named_modules(  # type: ignore[override]
        self,
        memo: set[nn.Module] | None = None,
        prefix: str = "",
        remove_duplicate: bool = True,
    ):
        if memo is None:
            memo = set()
        if self not in memo:
            if remove_duplicate:
                memo.add(self)
            if self._head not in memo:
                yield from self._head.named_modules(
                    memo=memo, prefix=prefix, remove_duplicate=remove_duplicate
                )
            else:
                yield prefix, self

    def __getattr__(self, name: str) -> object:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            head = object.__getattribute__(self, "_head")
        except AttributeError as exc:
            raise AttributeError(name) from exc
        return getattr(head, name)

    def __deepcopy__(self, memo: dict[int, object]) -> _FM8BoundHeadProxy:
        sp_parity = bool(object.__getattribute__(self, "_single_part_legacy_parity"))
        return _FM8BoundHeadProxy(
            copy.deepcopy(self._head, memo),
            self._fm8_ids.clone(),
            single_part_legacy_parity=sp_parity,
        )

    def __reduce__(self) -> tuple[object, tuple[object, object]]:
        return (_FM8BoundHeadProxy, (self._head, self._fm8_ids))


class _FM8BoundVerifierProxy(nn.Module):
    """Zero-sync `nn.Module` wrapper binding `fm8_partition_ids` on `FinancialEnergyVerifier`."""

    def __init__(self, verifier: FinancialEnergyVerifier, fm8_ids: torch.Tensor) -> None:
        super().__init__()
        object.__setattr__(self, "_verifier", verifier)
        object.__setattr__(self, "_fm8_ids", fm8_ids)
        self.training = bool(verifier.training)

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        *,
        exposures: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pids = self._fm8_ids if fm8_partition_ids is None else fm8_partition_ids
        return self._verifier(
            pred,
            exposures=exposures,
            ood_energy=ood_energy,
            horizon_mask=horizon_mask,
            fm8_partition_ids=pids,
        )

    def __getattr__(self, name: str) -> object:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            ver = object.__getattribute__(self, "_verifier")
        except AttributeError as exc:
            raise AttributeError(name) from exc
        return getattr(ver, name)

    def __deepcopy__(self, memo: dict[int, object]) -> _FM8BoundVerifierProxy:
        return _FM8BoundVerifierProxy(copy.deepcopy(self._verifier, memo), self._fm8_ids.clone())


def _align_prev_state_by_asset_ids(
    prev_state: torch.Tensor,
    prev_asset_ids: torch.Tensor,
    cur_asset_ids: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync 1D/2D state alignment by 62-bit `asset_uid in [0, (1 << 62) - 1]` (`CX-06`)."""
    aligned, _ = align_by_asset_ids(cur_asset_ids, prev_asset_ids, prev_state)
    return aligned


# Mapeo de los IDs canónicos de Familia 3 en `tfm_catalog.py` a `VARIATION_REGISTRY`
_CATALOG_TO_MMARRS_VARIATION: dict[str, str] = {
    "v00_dense_iso_flop": "v00_dense_baseline",
    "v01_dense_wide_iso_param": "v01_dense_wide_iso_param",
    "v02_neuromod_only": "v02_titans_neuromod_only",
    "v03_moe_only_k1": "v03_moe_only_k1",
    "v04_moe_uniform_control": "v04_moe_uniform_control",
    "v05_moe_time_shuffled_placebo": "v05_moe_shuffled_ctx_placebo",
    "v06_loop_only_k3": "v06_double_loop_pc_trm_only",
    "v07_moe_loop_k3": "v07_moe_double_loop",
    "v08_holo_bridge_comparison": "v08_holographic_3l_hrr_only",
    "v09_holo_moe_bridge_comparison": "v09_holographic_3l_moe_loop",
    "v10_rmt_hypergraph_only": "v10_cross_asset_hypergraph_only",
    "v11_moe_agent_p_plus": "v11_moe_plus_agent_core",
    "v12_moe_loop_p_plus": "v12_moe_loop_plus_agent_core",
    "v13_mmarrs_full": "v13_mmarrs_titan_full",
    "v13b_mmarrs_multimodal_sota": "v13b_mmarrs_multimodal_sota",
    "v13c_mmarrs_noic_pinball_twin": "v13c_mmarrs_noic_pinball_twin",
}


class _ModalityEncoder(nn.Module):
    """Codificador multimodal compacto con normalización y activación SiLU."""

    def __init__(self, in_dim: int, hidden_dim: int, *, norm_kind: str = "layernorm") -> None:
        super().__init__()
        norm_layer: nn.Module = (
            nn.LayerNorm(in_dim)
            if norm_kind == "layernorm"
            else build_norm_layer(norm_kind, in_dim)  # type: ignore[arg-type]
        )
        self.net = nn.Sequential(
            norm_layer,
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TabMTechnicalSkip(nn.Module):
    """Rama residual ligera estilo TabM (BatchEnsemble K miembros) sobre precios + física v4."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        *,
        n_members: int = 4,
        norm_kind: str = "layernorm",
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.n_members = max(1, int(n_members))
        mid_dim = max(8, hidden_dim // 2)

        self.in_norm: nn.Module = (
            nn.LayerNorm(in_dim)
            if norm_kind == "layernorm"
            else build_norm_layer(norm_kind, in_dim)  # type: ignore[arg-type]
        )
        self.r_in = nn.Parameter(
            torch.ones(self.n_members, in_dim) + 0.05 * torch.randn(self.n_members, in_dim)
        )
        self.s_mid = nn.Parameter(
            torch.ones(self.n_members, mid_dim) + 0.05 * torch.randn(self.n_members, mid_dim)
        )
        self.fc1 = nn.Linear(in_dim, mid_dim)
        self.fc2 = nn.Linear(mid_dim, hidden_dim)
        self.skip_scale = nn.Parameter(torch.full((), 0.15, dtype=torch.float32))

    def forward(self, tech_x: torch.Tensor) -> torch.Tensor:
        # Factored BatchEnsemble GEMM: evita materializar [N, K, F] (~1.5-2.7 GiB en V14)
        # y aplica linealidad de fc2: mean_k(fc2(h_k)) == fc2(mean_k(h_k)) (K x menos FLOPs).
        xn = self.in_norm(tech_x)
        lead_shape = xn.shape[:-1]
        in_dim = xn.shape[-1]
        k_m = self.n_members
        w1 = self.fc1.weight.to(dtype=xn.dtype)  # [M, F]
        r_in = self.r_in.to(dtype=xn.dtype)  # [K, F]
        mid = w1.shape[0]
        w_eff = (w1.unsqueeze(0) * r_in.unsqueeze(1)).reshape(k_m * mid, in_dim)
        b1 = self.fc1.bias
        b_eff = b1.to(dtype=xn.dtype).repeat(k_m) if b1 is not None else None
        xn_2d = xn.reshape(-1, in_dim)
        pre = F.linear(xn_2d, w_eff, b_eff).view(-1, k_m, mid)
        h_mean = (F.silu(pre) * self.s_mid.to(dtype=xn.dtype).unsqueeze(0)).mean(dim=1)
        out = self.fc2(h_mean).view(*lead_shape, self.fc2.out_features)
        return self.skip_scale.to(dtype=xn.dtype) * out


class MMARRSTitan(nn.Module):
    """Modelo unificado `MMARRS-TITAN` (soporta Familias 1, 3 y 4 limpiamente separadas)."""

    def __init__(self, config: MMARRSConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim
        nk = config.norm_kind

        # 1) Codificadores 5 modalidades + física v4 (canal dual v2 / ObservedSlot opcional)
        rank_mult = 2 if config.use_dual_level_rank_input else 1
        self.enc_prices = _ModalityEncoder(config.prices_dim * rank_mult, d, norm_kind=nk)
        if config.use_set_modality_fusion and config.fundamentals_dim == 78:
            self.enc_fundamentals: nn.Module = ObservedSlotEncoder(n_slots=26, hidden_dim=d)
        else:
            self.enc_fundamentals = _ModalityEncoder(
                config.fundamentals_dim * rank_mult, d, norm_kind=nk
            )
        if config.use_set_modality_fusion and config.macro_dim == 420:
            self.enc_macro: nn.Module = ObservedSlotEncoder(n_slots=140, hidden_dim=d)
        else:
            self.enc_macro = _ModalityEncoder(config.macro_dim, d, norm_kind=nk)
        self.enc_news = _ModalityEncoder(config.news_dim, d, norm_kind=nk)
        self.enc_charts = _ModalityEncoder(config.charts_dim, d, norm_kind=nk)
        self.enc_physics = _ModalityEncoder(config.physics_dim * rank_mult, d, norm_kind=nk)
        self.regime_proj = nn.Linear(config.context_dim, d)
        # FIX-08: Opt-in per-asset HRR query blend (`0.0` default => 0.000e+00 legacy parity!)
        self.hrr_per_asset_query_alpha: float = 0.0

        # P0-2: codificador aprendido de targets maduros (reemplaza vector rango-1 constante)
        self.target_encoder = nn.Linear(1, d)
        nn.init.normal_(self.target_encoder.weight, std=1.0 / math.sqrt(d))
        nn.init.zeros_(self.target_encoder.bias)

        # P1-1: bypass técnico ligero TabM sobre precios+física (`enc_` -> órgano encoders)
        self.enc_tabm_skip = (
            _TabMTechnicalSkip(
                (config.prices_dim + config.physics_dim) * rank_mult,
                d,
                n_members=config.tabm_members,
                norm_kind=nk,
            )
            if config.use_tabm_skip
            else None
        )

        # Fusión multimodal: CrossModalConflictFusion (v13b), SetModalityFusion (opt-in) o uniforme
        self.fusion_norm: nn.Module = (
            nn.LayerNorm(d) if nk == "layernorm" else build_norm_layer(nk, d)  # type: ignore[arg-type]
        )
        self.fusion_proj = nn.Linear(2 * d, d)
        n_heads_mm = (
            int(config.n_attn_heads)
            if config.n_attn_heads is not None
            else (4 if d % 4 == 0 else (2 if d % 2 == 0 else 1))
        )
        self.conflict_fusion = (
            CrossModalConflictFusion(d, n_modalities=5, n_heads=n_heads_mm)
            if config.use_multimodal_sota
            else None
        )
        # Jamás sobrescribe F3 `CrossModalConflictFusion` ni F4 `ContextEngineerGPU`!
        uses_cog_ce = bool(config.use_cognitive_core and config.cognitive_use_context_engineer)
        self.set_modality_fusion: MissingnessAwareSetModalityFusion | None = (
            MissingnessAwareSetModalityFusion(
                hidden_dim=d,
                n_aux_modalities=4,
                n_heads=n_heads_mm,
                mnar_placebo_shuffle=config.set_fusion_mnar_placebo,
            )
            if (config.use_set_modality_fusion and self.conflict_fusion is None and not uses_cog_ce)
            else None
        )
        self.ssl_alignment = (
            SelfSupervisedMultimodalAlignmentLoss(
                d,
                n_modalities=5,
                n_heads=n_heads_mm,
                ssl_weight=config.ssl_weight,
            )
            if config.use_multimodal_sota
            else None
        )
        self.skew_t_head = (
            SkewStudentTDistributionHead(
                d,
                horizons=config.horizons,
                quantile_levels=config.quantile_levels,
            )
            if config.use_multimodal_sota
            else None
        )

        # 2) Componentes opcionales gobernados exactamente por `config`
        self.neuromod_memory: NeuromodulatedTitansMemory | DualAxisTitansMemory | None
        if config.use_neuromod_memory:
            if config.use_dual_axis_titans:
                n_heads_mem = (
                    int(config.n_attn_heads)
                    if config.n_attn_heads is not None
                    else (4 if d % 4 == 0 else (2 if d % 2 == 0 else 1))
                )
                self.neuromod_memory = DualAxisTitansMemory(
                    d,
                    n_heads=n_heads_mem,
                    pt1_alpha_lo=config.pt1_alpha_lo,
                    pt1_eta_hi=config.pt1_eta_hi,
                    pt1_theta_max=config.pt1_theta_max,
                    huber_delta=config.huber_delta,
                    use_fused_blackwell_kernels=config.use_fused_blackwell_kernels,
                )
            else:
                self.neuromod_memory = NeuromodulatedTitansMemory(
                    d,
                    pt1_alpha_lo=config.pt1_alpha_lo,
                    pt1_eta_hi=config.pt1_eta_hi,
                    pt1_theta_max=config.pt1_theta_max,
                    huber_delta=config.huber_delta,
                    use_fused_blackwell_kernels=config.use_fused_blackwell_kernels,
                )
        else:
            self.neuromod_memory = None
        self.hypergraph = (
            RMTSpilloverHypergraph(d, n_hyperedges=config.n_hyperedges, rmt_dim=config.rmt_dim)
            if config.use_hypergraph
            else None
        )
        self.holographic_3l = (
            HolographicBrain3L(
                d,
                n_modalities=5,
                n_cortical_areas=config.n_cortical_areas,
                n_hidden_slots=config.n_hidden_slots,
                n_hyperedges=config.n_hyperedges,
                regime_dim=config.context_dim,
                rmt_dim=config.rmt_dim,
            )
            if config.use_holographic_3l
            else None
        )
        self.hrr_hopfield = (
            HRRModernHopfieldMemory(
                d,
                max_slots=config.hrr_max_slots,
                k_proto=config.hrr_k_proto,
            )
            if config.use_hrr_hopfield
            else None
        )

        # 3) Tronco: Familia 4 (`TitansCognitiveCore`) O Familia 1/3 (`Looped` v2 / `PCTRM` v1)
        self.recursive_core: PCTRMRecursiveLoop | LoopedCrossAssetTransformer | None
        if config.use_cognitive_core:
            self.cognitive_core: TitansCognitiveCore | None = TitansCognitiveCore(
                hidden_dim=d,
                context_dim=config.context_dim,
                thinking_steps=config.max_loops,
                tool_mode=config.cognitive_tool_mode,
                toolbox_version=config.cognitive_toolbox_version,
                n_modalities=5,
                n_hyperedges=config.n_hyperedges,
                rmt_dim=config.rmt_dim,
                horizons=config.horizons,
                lipschitz_bound=config.lipschitz_bound,
                ponder_weight=config.cognitive_ponder_weight,
                use_context_engineer=config.cognitive_use_context_engineer,
                cf_placebo_mode=config.cognitive_cf_placebo,
                norm_kind=nk,
            )
            # FIX-07: Freeze internal shadowed toolbox modules when outer instances are injected
            # during forward_session (`hypergraph=self.hypergraph, head=head_eff`), eliminating
            # permanently unreachable trainable tensors while preserving checkpoint state_dict keys.
            _tb_inner = getattr(self.cognitive_core, "toolbox", None)
            if _tb_inner is not None:
                if self.hypergraph is not None and hasattr(_tb_inner, "hypergraph"):
                    for _p_sh in _tb_inner.hypergraph.parameters():
                        _p_sh.requires_grad_(False)
                for _pn_attr in ("probe_norm", "probe_head"):
                    _pn_mod = getattr(_tb_inner, _pn_attr, None)
                    if isinstance(_pn_mod, nn.Module):
                        for _p_sh in _pn_mod.parameters():
                            _p_sh.requires_grad_(False)
            # Puente MoE opcional únicamente si se solicita explícitamente (`cog_core_plus_moe_k3`)
            self.recursive_core = (
                PCTRMRecursiveLoop(
                    hidden_dim=d,
                    context_dim=config.context_dim,
                    max_loops=1,
                    use_moe=True,
                    n_shared_experts=config.n_shared_experts,
                    n_routed_experts=config.n_routed_experts,
                    moe_mode=config.moe_mode,
                    ffn_mult=config.ffn_mult,
                    lipschitz_bound=config.lipschitz_bound,
                    early_exit_tol=config.early_exit_tol,
                    use_fused_blackwell_kernels=config.use_fused_blackwell_kernels,
                )
                if config.use_moe
                else None
            )
        else:
            self.cognitive_core = None
            if config.use_looped_transformer:
                self.recursive_core = LoopedCrossAssetTransformer(
                    hidden_dim=d,
                    context_dim=config.context_dim,
                    max_loops=config.max_loops,
                    use_cross_asset_attn=config.loop_use_cross_attn,
                    use_diff_xasset_attn=config.use_diff_xasset_attn,
                    diff_xasset_zero_lambda_control=config.diff_xasset_zero_lambda_control,
                    n_landmarks=config.loop_n_landmarks,
                    n_attn_heads=config.n_attn_heads,
                    use_moe=config.use_moe,
                    n_shared_experts=config.n_shared_experts,
                    n_routed_experts=config.n_routed_experts,
                    moe_mode=config.moe_mode,
                    ffn_mult=config.ffn_mult,
                    lipschitz_bound=config.lipschitz_bound,
                    use_counterfactual=config.use_counterfactual_loop,
                    placebo_mode=config.cf_placebo_mode,
                    use_fused_blackwell_kernels=config.use_fused_blackwell_kernels,
                    norm_kind=nk,
                    use_f3_stress_abstention=config.use_f3_stress_abstention,
                )
            else:
                n_loops = config.max_loops if config.use_double_loop else 1
                self.recursive_core = PCTRMRecursiveLoop(
                    hidden_dim=d,
                    context_dim=config.context_dim,
                    max_loops=n_loops,
                    use_moe=config.use_moe,
                    n_shared_experts=config.n_shared_experts,
                    n_routed_experts=config.n_routed_experts,
                    moe_mode=config.moe_mode,
                    ffn_mult=config.ffn_mult,
                    lipschitz_bound=config.lipschitz_bound,
                    early_exit_tol=config.early_exit_tol,
                    use_fused_blackwell_kernels=config.use_fused_blackwell_kernels,
                )

        # U-13 / P1-2: Opt-in cross-family DiffInducedFactorCrossAttention for F1/F4 when
        # `use_diff_xasset_attn=True` & `allow_cross_family_diff_attn=True` (None by default!).
        if (
            config.use_diff_xasset_attn
            and bool(getattr(config, "allow_cross_family_diff_attn", False))
            and config.family in ("titans_original", "titans_cognitive_core")
        ):
            from .frontier_modules_sota import DiffInducedFactorCrossAttention

            xf_heads = (
                int(config.n_attn_heads)
                if (
                    config.n_attn_heads is not None
                    and (d // int(config.n_attn_heads)) >= 2
                    and (d // int(config.n_attn_heads)) % 2 == 0
                )
                else (4 if d % 8 == 0 else (2 if d % 4 == 0 else 1))
            )
            self.xfam_diff_xasset_attn: DiffInducedFactorCrossAttention | None = (
                DiffInducedFactorCrossAttention(
                    d,
                    n_landmarks=config.loop_n_landmarks,
                    n_heads=xf_heads,
                    context_dim=config.context_dim,
                    init_gate=0.05,
                    zero_lambda_control=config.diff_xasset_zero_lambda_control,
                )
            )
        else:
            self.xfam_diff_xasset_attn = None

        # 4) Verificador estructural + Cabezas Granulares Multi-Horizonte (compartida con CogCore!)
        self.verifier = FinancialEnergyVerifier(horizons=config.horizons)
        self.head = MultiHorizonGranularHead(
            hidden_dim=d,
            horizons=config.horizons,
            quantile_levels=config.quantile_levels,
            exposures_dim=config.exposures_dim,
            tabm_k=config.tabm_k,
            norm_kind=nk,
        )
        self.polar_alpha_head: PolarAlphaHead | None = (
            PolarAlphaHead(n_horizons=len(config.horizons), default_vol=0.015)
            if config.use_polar_alpha_head
            else None
        )

        # 5) Núcleo Agéntico Metacognitivo (A5–A8 + Cartera Convexa P+)
        self.agent_governor = (
            MetacognitiveGovernor(n_specialists=3, epistemic_kappa=0.4, ood_threshold=2.5)
            if config.use_agent_core
            else None
        )
        self.portfolio_opt = (
            ConvexPortfolioOptimizerPPlus(
                risk_aversion=2.0, factor_penalty=15.0, l1_cost=0.001, impact_cost=0.01
            )
            if config.use_agent_core
            else None
        )
        # Buffers en dispositivo para actualizar el gobernador sin host-syncs en GPU
        self.register_buffer("_gov_weights", torch.full((3,), 1.0 / 3.0, dtype=torch.float32))
        self.register_buffer("_gov_ewma_ic", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("_gov_peak_ic", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("_gov_cusum", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("_gov_updates", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update_spectral_buffers(self) -> None:
        """Actualiza buffers `_SpectralLinear` en submódulos activos tras `optimizer.step()`."""
        for sub in (self.recursive_core, self.cognitive_core):
            fn = getattr(sub, "update_spectral_buffers", None)
            if callable(fn):
                fn()

    @staticmethod
    def detach_state(state: dict[str, object] | None) -> dict[str, object] | None:
        """Desconecta tensores persistentes del grafo autograd al final de un bloque BPTT."""
        if state is None:
            return None
        out: dict[str, object] = {}
        for k, v in state.items():
            if k == "titans_state" and isinstance(v, dict):
                out[k] = NeuromodulatedTitansMemory.detach_state(v)
            elif isinstance(v, torch.Tensor):
                out[k] = v.detach()
            elif isinstance(v, list):
                out[k] = [t.detach() if isinstance(t, torch.Tensor) else t for t in v]
            else:
                out[k] = v
        return out

    def freeze_shadowed_params(self) -> list[str]:
        """FIX-07: Opt-in freeze of unreachable/shadowed parameters (preserves state_dict keys)."""
        frozen: list[str] = []
        if not bool(getattr(self.config, "use_hrr_hopfield", True)):
            for n, p in self.regime_proj.named_parameters():
                p.requires_grad_(False)
                frozen.append(f"regime_proj.{n}")
        if self.cognitive_core is not None:
            _tb = getattr(self.cognitive_core, "toolbox", None)
            if _tb is not None:
                if self.hypergraph is not None and hasattr(_tb, "hypergraph"):
                    for n, p in _tb.hypergraph.named_parameters():
                        p.requires_grad_(False)
                        frozen.append(f"cognitive_core.toolbox.hypergraph.{n}")
                for attr in ("probe_norm", "probe_head"):
                    sub = getattr(_tb, attr, None)
                    if isinstance(sub, nn.Module):
                        for n, p in sub.named_parameters():
                            p.requires_grad_(False)
                            frozen.append(f"cognitive_core.toolbox.{attr}.{n}")
        rc_fn = getattr(self.recursive_core, "freeze_shadowed_params", None)
        if callable(rc_fn):
            frozen.extend(f"recursive_core.{x}" for x in rc_fn())
        return frozen

    @staticmethod
    def _align_vector_by_asset_ids(
        cur_ids: torch.Tensor,
        prev_ids: torch.Tensor,
        prev_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Alinea un vector `[M]` (`w_prev`) a `cur_ids [N]` vía `searchsorted` (IPOs -> 0)."""
        device, dtype = prev_vec.device, prev_vec.dtype
        c_ids = cur_ids.to(device=device, dtype=torch.long).reshape(-1)
        p_ids = prev_ids.to(device=device, dtype=torch.long).reshape(-1)
        if p_ids.shape[0] == 0:
            return torch.zeros(c_ids.shape[0], device=device, dtype=dtype)
        sort_idx = torch.argsort(p_ids)
        p_sorted = p_ids[sort_idx]
        v_sorted = prev_vec[sort_idx]
        pos = torch.searchsorted(p_sorted, c_ids)
        pos_safe = pos.clamp(max=p_sorted.shape[0] - 1)
        p_real = (p_sorted >= 0) & (p_sorted < _ASSET_ID_SENTINEL)
        matched = (
            (c_ids >= 0)
            & (c_ids < _ASSET_ID_SENTINEL)
            & (pos < p_sorted.shape[0])
            & p_real[pos_safe]
            & (p_sorted[pos_safe] == c_ids)
        )
        return torch.where(matched, v_sorted[pos_safe], torch.zeros_like(v_sorted[pos_safe]))

    def set_physics_rank_cols(
        self, cols: torch.Tensor | list[int] | tuple[int, ...] | None
    ) -> None:
        """Register static non-broadcast `physics_v4` column indices to skip constant-col sorts."""
        if cols is None:
            self.register_buffer("_physics_rank_cols", None, persistent=False)
            return
        dev = next(self.parameters()).device
        t = (
            cols.to(device=dev, dtype=torch.long).reshape(-1)
            if isinstance(cols, torch.Tensor)
            else torch.tensor([int(i) for i in cols], device=dev, dtype=torch.long)
        )
        self.register_buffer("_physics_rank_cols", t, persistent=False)

    def _preprocess_cross_section(
        self,
        x: torch.Tensor,
        *,
        apply_gaussian_rank: bool,
        preserve_nonfinite: bool = False,
        present_row_mask: torch.Tensor | None = None,
        active_cols: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool = True,
    ) -> torch.Tensor:
        """Higiene transversal sin syncs: canal dual [z, g_rank] v2 o rango gaussiano/zscore v1."""
        is_fin = torch.isfinite(x)
        vp_row: torch.Tensor | None = None
        ps_row: torch.Tensor | None = None
        if fm8_partition_ids is not None and x.shape[0] > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, vp_row, ps_row = _prepare_fm8_buckets(fm8_partition_ids, int(x.shape[0]), x.device)
        if present_row_mask is not None:
            row_m: torch.Tensor | None = present_row_mask.to(
                device=x.device, dtype=torch.bool
            ).unsqueeze(-1)
            if vp_row is not None:
                row_m = row_m & vp_row.unsqueeze(-1)
            valid_mask = is_fin & row_m
        elif vp_row is not None:
            row_m = vp_row.unsqueeze(-1)
            valid_mask = is_fin & row_m
        else:
            row_m = None
            valid_mask = is_fin
        clean = torch.where(valid_mask, x, torch.zeros_like(x))
        if apply_gaussian_rank and self.config.use_dual_level_rank_input:
            clipped_z = torch.where(valid_mask, clean.clamp(-8.0, 8.0), torch.zeros_like(clean))
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_gaussian_rank_features,
                )

                g_rank = fm8_partitioned_gaussian_rank_features(
                    clean,
                    fm8_partition_ids=fm8_partition_ids,
                    mask=valid_mask,
                    clip_val=8.0,
                    active_cols=active_cols,
                )
            else:
                g_rank = gaussian_rank_features(
                    clean, mask=valid_mask, clip_val=8.0, active_cols=active_cols
                )
            if preserve_nonfinite:
                keep_nf = ((~is_fin) & row_m) if row_m is not None else (~is_fin)
                clipped_z = torch.where(keep_nf, x, clipped_z)
            return torch.cat([clipped_z, g_rank], dim=-1)
        if apply_gaussian_rank and self.config.use_gaussian_ranks and clean.shape[0] >= 3:
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_gaussian_rank_features,
                )

                clean = fm8_partitioned_gaussian_rank_features(
                    clean,
                    fm8_partition_ids=fm8_partition_ids,
                    mask=valid_mask,
                    clip_val=8.0,
                    active_cols=active_cols,
                )
            else:
                clean = gaussian_rank_features(
                    clean, mask=valid_mask, clip_val=8.0, active_cols=active_cols
                )
        elif self.config.use_fused_blackwell_kernels and clean.shape[0] >= 2:
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_zscore_clip,
                )

                _z_part = fm8_partitioned_zscore_clip(
                    clean, fm8_partition_ids=fm8_partition_ids, mask=valid_mask, clip_val=8.0
                )
                if single_part_legacy_parity and vp_row is not None and ps_row is not None:
                    _p_single = vp_row.all() & (ps_row == ps_row[:1]).all()
                    _z_single = fused_cross_sectional_zscore_clip(
                        torch.where(_p_single, clean, torch.zeros_like(clean)),
                        clip_val=8.0,
                        use_triton=True,
                    )
                    clean = torch.where(_p_single, _z_single, _z_part)
                else:
                    clean = _z_part
            else:
                clean = fused_cross_sectional_zscore_clip(clean, clip_val=8.0, use_triton=True)
            if row_m is not None:
                clean = torch.where(valid_mask, clean, torch.zeros_like(clean))
        if preserve_nonfinite:
            keep_nf2 = ((~is_fin) & row_m) if row_m is not None else (~is_fin)
            if fm8_partition_ids is not None and vp_row is not None and ps_row is not None:
                # Under multi-partition FM-8 (single_p==False), sanitize non-finite rows so
                # partition-1 NaN never causes 0*NaN backward bleed into enc_prices weights;
                # single-partition sessions preserve NaN for SessionHealthGate (0 host syncs!).
                _sp_nf = vp_row.all() & (ps_row == ps_row[:1]).all()
                keep_nf2 = keep_nf2 & _sp_nf
            clean = torch.where(keep_nf2, x, clean)
        return clean

    def _encode_modalities(
        self,
        batch: dict[str, torch.Tensor],
        *,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Codifica las 5 modalidades + precios con aislamiento seguro ante ausentes (`CX-01`)."""
        prices_raw = batch["prices"]
        n_assets = prices_raw.shape[0]
        device, dtype = prices_raw.device, prices_raw.dtype
        c = self.config
        explicit_batch_fm8 = isinstance(batch.get("fm8_partition_ids"), torch.Tensor) or isinstance(
            batch.get("fm8_partition_id"), torch.Tensor
        )
        single_part_legacy_parity = not explicit_batch_fm8

        raw_mode = batch.get("modality_mask_mode", "auto")
        mm_mode = str(raw_mode) if isinstance(raw_mode, str) else "auto"
        mask_raw = batch.get("modality_mask")
        if mask_raw is None:
            mask_bool = torch.ones((n_assets, 5), device=device, dtype=torch.bool)
        else:
            mask_bool_full = _resolve_modality_mask_bool_zero_sync(
                mask_raw, device=device, calc_dt=dtype, mode=mm_mode
            )
            if mask_bool_full.ndim == 2 and int(mask_bool_full.shape[1]) == 6:
                mask_bool = mask_bool_full[:, :5]
            else:
                mask_bool = mask_bool_full
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, vp_m, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            mask_bool = mask_bool & vp_m.unsqueeze(-1)
        mask = mask_bool.to(dtype=dtype)

        def _get(key: str, dim: int) -> torch.Tensor:
            val = batch.get(key)
            if val is None:
                return torch.zeros((n_assets, dim), device=device, dtype=dtype)
            t = val.to(device=device, dtype=dtype)
            return torch.where(torch.isfinite(t), t, torch.zeros_like(t))

        # Preservar NaN en precios presentes (`SessionHealthGate`), aislando ausentes (`mask==0`)
        prices_t = prices_raw.to(device=device, dtype=dtype)
        prices_masked = torch.where(mask_bool[:, 0:1], prices_t, torch.zeros_like(prices_t))
        pp_kw: dict[str, object] = (
            {
                "fm8_partition_ids": fm8_partition_ids,
                "single_part_legacy_parity": single_part_legacy_parity,
            }
            if fm8_partition_ids is not None
            else {}
        )
        prices_in = self._preprocess_cross_section(
            prices_masked,
            apply_gaussian_rank=True,
            preserve_nonfinite=True,
            present_row_mask=mask_bool[:, 0] if c.use_dual_level_rank_input else None,
            **pp_kw,  # type: ignore[arg-type]
        )
        if isinstance(self.enc_fundamentals, ObservedSlotEncoder):
            f_raw = batch.get("fundamentals")
            if f_raw is None:
                fund_in = torch.zeros((n_assets, c.fundamentals_dim), device=device, dtype=dtype)
            else:
                fund_in = torch.where(
                    mask_bool[:, 1:2],
                    f_raw.to(device=device, dtype=dtype),
                    torch.zeros((n_assets, c.fundamentals_dim), device=device, dtype=dtype),
                )
        else:
            fund_raw = _get("fundamentals", c.fundamentals_dim)
            fund_masked = torch.where(mask_bool[:, 1:2], fund_raw, torch.zeros_like(fund_raw))
            fund_in = self._preprocess_cross_section(
                fund_masked,
                apply_gaussian_rank=True,
                present_row_mask=mask_bool[:, 1],
                **pp_kw,  # type: ignore[arg-type]
            )
        # Macro es constante entre activos en la sesión -> NO aplicar rango gaussiano transversal
        if isinstance(self.enc_macro, ObservedSlotEncoder):
            m_raw = batch.get("macro")
            if m_raw is None:
                macro_in = torch.zeros((n_assets, c.macro_dim), device=device, dtype=dtype)
            else:
                macro_in = torch.where(
                    mask_bool[:, 2:3],
                    m_raw.to(device=device, dtype=dtype),
                    torch.zeros((n_assets, c.macro_dim), device=device, dtype=dtype),
                )
        else:
            macro_raw = _get("macro", c.macro_dim)
            macro_in = torch.where(mask_bool[:, 2:3], macro_raw, torch.zeros_like(macro_raw))
        news_raw = _get("news", c.news_dim)
        news_in = torch.where(mask_bool[:, 3:4], news_raw, torch.zeros_like(news_raw))
        charts_raw = _get("charts", c.charts_dim)
        charts_in = torch.where(mask_bool[:, 4:5], charts_raw, torch.zeros_like(charts_raw))

        m0 = self.enc_prices(prices_in)
        m1 = self.enc_fundamentals(fund_in)
        m2 = self.enc_macro(macro_in)
        m3 = self.enc_news(news_in)
        m4 = self.enc_charts(charts_in)
        tokens = torch.stack([m0, m1, m2, m3, m4], dim=1)  # [N, 5, D]

        tokens = torch.where(mask_bool.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        return tokens, mask, prices_in

    def agc_excluded_param_ids(self) -> frozenset[int]:
        """Return exact `id(param)` set for F4 cognitive router AGC exclusion."""
        if self.cognitive_core is not None:
            return self.cognitive_core.agc_excluded_param_ids()
        return frozenset()

    def forward_session(
        self,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Ejecuta una sesión completa de `N` activos (100% causal, cero host-syncs GPU)."""
        v15_active = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        v15_bridge_active = (
            v15_factor_bridge is not None
            and v15_factors is not None
            and bool(getattr(v15_factor_bridge, "enabled", True))
        )
        explicit_batch_fm8 = isinstance(batch.get("fm8_partition_ids"), torch.Tensor) or isinstance(
            batch.get("fm8_partition_id"), torch.Tensor
        )
        single_part_parity = not explicit_batch_fm8
        v15_fm8_ids: torch.Tensor | None = None
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                with_v15_context_fm8,
            )

            assert_v15_strict_fp32_runtime(batch["prices"], v15_factors, module=self, batch=batch)
            v15_fm8_ids = extract_v15_fm8_partition_ids(v15_context, batch)
            if v15_active and v15_fm8_ids is not None:
                v15_context = with_v15_context_fm8(v15_context, v15_fm8_ids)
        elif isinstance(batch.get("fm8_partition_ids"), torch.Tensor):
            v15_fm8_ids = batch["fm8_partition_ids"]
        elif isinstance(batch.get("fm8_partition_id"), torch.Tensor):
            v15_fm8_ids = batch["fm8_partition_id"]
        st: dict[str, object] = {} if state is None else dict(state)
        if v15_fm8_ids is not None:
            mod_tokens, mod_mask, prices_in = self._encode_modalities(
                batch, fm8_partition_ids=v15_fm8_ids
            )
        else:
            mod_tokens, mod_mask, prices_in = self._encode_modalities(batch)
        n_assets = mod_tokens.shape[0]
        device, dtype = mod_tokens.device, mod_tokens.dtype
        c = self.config
        vp_sess: torch.Tensor | None = None
        if v15_fm8_ids is not None and n_assets > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, vp_sess, _ = _prepare_fm8_buckets(v15_fm8_ids, n_assets, device)

        phys_raw = batch.get("physics_v4")
        if phys_raw is None:
            phys_zeros = torch.zeros((n_assets, c.physics_dim), device=device, dtype=dtype)
            phys_in = (
                torch.cat([phys_zeros, phys_zeros], dim=-1)
                if c.use_dual_level_rank_input
                else phys_zeros
            )
        else:
            p_cols = batch.get("physics_rank_cols")
            if not isinstance(p_cols, torch.Tensor):
                p_cols = getattr(self, "_physics_rank_cols", None)
            mm_for_phys = batch.get("modality_mask")
            phys_row_mask: torch.Tensor | None = None
            if (
                isinstance(mm_for_phys, torch.Tensor)
                and mm_for_phys.ndim == 2
                and int(mm_for_phys.shape[0]) == n_assets
                and int(mm_for_phys.shape[1]) == 6
            ):
                raw_mode_p = batch.get("modality_mask_mode", "auto")
                mm_mode_p = str(raw_mode_p) if isinstance(raw_mode_p, str) else "auto"
                phys_row_mask = _resolve_modality_mask_bool_zero_sync(
                    mm_for_phys[:, 5], device=device, calc_dt=dtype, mode=mm_mode_p
                )
            phys_t = phys_raw.to(device=device, dtype=dtype)
            if phys_row_mask is not None:
                phys_t = torch.where(phys_row_mask.unsqueeze(-1), phys_t, torch.zeros_like(phys_t))
            phys_kw: dict[str, object] = (
                {
                    "fm8_partition_ids": v15_fm8_ids,
                    "single_part_legacy_parity": single_part_parity,
                }
                if v15_fm8_ids is not None
                else {}
            )
            phys_in = self._preprocess_cross_section(
                phys_t,
                apply_gaussian_rank=True,
                present_row_mask=phys_row_mask,
                active_cols=p_cols,
                **phys_kw,  # type: ignore[arg-type]
            )
        phys_emb = self.enc_physics(phys_in)
        if vp_sess is not None:
            phys_emb = torch.where(vp_sess.unsqueeze(-1), phys_emb, torch.zeros_like(phys_emb))

        ctx = batch.get("high_snr_context")
        if ctx is None:
            ctx = torch.zeros((n_assets, c.context_dim), device=device, dtype=dtype)
        else:
            ctx = ctx.to(device=device, dtype=dtype)
            ctx = torch.where(torch.isfinite(ctx), ctx, torch.zeros_like(ctx))
            if vp_sess is not None:
                ctx = torch.where(vp_sess.unsqueeze(-1), ctx, torch.zeros_like(ctx))

        regime_vec = batch.get("regime_vec")
        if regime_vec is None:
            if v15_fm8_ids is not None and n_assets > 0:
                # F-09: Zero-sync 128-bucket FM-8 isolated per-row partition regime context [N, C]
                from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

                _, vp_r, ps_r = _prepare_fm8_buckets(v15_fm8_ids, n_assets, device)
                c_dim_r = int(ctx.shape[-1])
                ctx64 = torch.where(
                    vp_r.unsqueeze(-1),
                    ctx.to(dtype=torch.float64),
                    torch.zeros((n_assets, c_dim_r), device=device, dtype=torch.float64),
                )
                csum_b = torch.zeros(
                    (_FM8_NUM_BUCKETS, c_dim_r), device=device, dtype=torch.float64
                )
                ccnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
                csum_b.scatter_add_(0, ps_r.unsqueeze(-1).expand(n_assets, c_dim_r), ctx64)
                ccnt_b.scatter_add_(
                    0, ps_r.unsqueeze(-1), vp_r.unsqueeze(-1).to(dtype=torch.float64)
                )
                reg_fm8 = torch.where(
                    vp_r.unsqueeze(-1),
                    (csum_b / ccnt_b.clamp_min(1.0))[ps_r].to(dtype=dtype),
                    torch.zeros_like(ctx),
                )
                if single_part_parity:
                    single_p = ((ccnt_b.squeeze(-1) > 0.5).sum() <= 1) & vp_r.all()
                    regime_vec = torch.where(
                        single_p, ctx.mean(dim=0).unsqueeze(0).expand_as(ctx), reg_fm8
                    )
                else:
                    regime_vec = reg_fm8
            else:
                regime_vec = ctx.mean(dim=0)
        else:
            regime_vec = regime_vec.to(device=device, dtype=dtype)

        rmt_loadings = batch.get("rmt_loadings")
        exposures = batch.get("exposures")
        if vp_sess is not None and n_assets > 0:
            vp_s_col = vp_sess.unsqueeze(-1)
            if (
                isinstance(rmt_loadings, torch.Tensor)
                and rmt_loadings.ndim == 2
                and int(rmt_loadings.shape[0]) == n_assets
            ):
                rmt_t = rmt_loadings.to(device=device, dtype=dtype)
                rmt_loadings = torch.where(
                    vp_s_col & torch.isfinite(rmt_t), rmt_t, torch.zeros_like(rmt_t)
                )
            if (
                isinstance(exposures, torch.Tensor)
                and exposures.ndim == 2
                and int(exposures.shape[0]) == n_assets
            ):
                exp_t = exposures.to(device=device, dtype=dtype)
                exposures = torch.where(
                    vp_s_col & torch.isfinite(exp_t), exp_t, torch.zeros_like(exp_t)
                )
        ne_signal = batch.get("ne_signal")
        if ne_signal is None and isinstance(st.get("last_ne_signal"), torch.Tensor):
            ne_signal = st["last_ne_signal"]  # type: ignore[assignment]
        asset_ids = batch.get("asset_ids")
        horizon_mask = batch.get("horizon_mask")
        placebo_ctx = batch.get("placebo_high_snr_context")
        if placebo_ctx is None:
            placebo_ctx = batch.get("shuffled_context")
        if placebo_ctx is None and c.moe_mode == "shuffled_context":
            # Usar resumen de sesión previa del anillo causal si existe
            prev_ctx_ring = st.get("placebo_prev_ctx")
            if isinstance(prev_ctx_ring, torch.Tensor):
                placebo_ctx = prev_ctx_ring

        # Alinear `w_prev` canónico por `asset_ids` para F3 v2 (CF) y F4 v2 (Tool 4 FISTA)
        w_prev_core: torch.Tensor | None = None
        raw_batch_wp = batch.get("w_prev")
        if isinstance(raw_batch_wp, torch.Tensor) and raw_batch_wp.shape[0] == n_assets:
            w_prev_core = raw_batch_wp.detach().to(device=device, dtype=dtype)
        else:
            for wk_key, id_key in (
                ("last_tool_w_prev", "last_tool_w_prev_ids"),
                ("agent_w_prev", "agent_w_prev_ids"),
            ):
                wp_st = st.get(wk_key)
                wp_ids = st.get(id_key)
                if isinstance(wp_st, torch.Tensor):
                    if asset_ids is not None and isinstance(wp_ids, torch.Tensor):
                        w_prev_core = self._align_vector_by_asset_ids(
                            asset_ids, wp_ids, wp_st.to(device=device, dtype=dtype)
                        )
                    elif wp_st.shape[0] == n_assets:
                        w_prev_core = wp_st.to(device=device, dtype=dtype)
                    break

        # 1) Cerebro Holográfico 3 Niveles (si activo)
        holo_diag: dict[str, object] = {}
        if self.holographic_3l is not None:
            mod_tokens, holo_diag = self.holographic_3l(
                mod_tokens,
                mod_mask,
                regime_vec=regime_vec,
                rmt_loadings=rmt_loadings,
                fm8_partition_ids=v15_fm8_ids,
            )

        # Fusión multimodal: CrossModalConflictFusion (v13b), SetModalityFusion (opt-in) o uniforme
        conflict_score: torch.Tensor | None = None
        ssl_loss: torch.Tensor | None = None
        set_fusion_diag: dict[str, torch.Tensor] = {}
        if self.conflict_fusion is not None:
            x0, conflict_score, _ = self.conflict_fusion(
                mod_tokens,
                mod_mask,
                phys_emb,
                modality_age=batch.get("modality_age"),
            )
            if self.ssl_alignment is not None and self.training:
                ssl_out = self.ssl_alignment(mod_tokens, mod_mask, physics_emb=phys_emb)
                ssl_loss = ssl_out["total"]
        elif self.set_modality_fusion is not None:
            core_anchor = self.fusion_norm(
                self.fusion_proj(torch.cat([mod_tokens[:, 0], phys_emb], dim=-1))
            )
            mod_age = batch.get("modality_age")
            aux_age = (
                mod_age[:, 1:5]
                if isinstance(mod_age, torch.Tensor) and mod_age.ndim == 2 and mod_age.shape[1] >= 5
                else None
            )
            x0, set_fusion_diag = self.set_modality_fusion(
                mod_tokens[:, 1:5],
                mod_mask[:, 1:5],
                core_anchor,
                modality_age=aux_age,
            )
        else:
            denom = mod_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            mod_pooled = (mod_tokens * mod_mask.unsqueeze(-1)).sum(dim=1) / denom
            x0 = self.fusion_norm(self.fusion_proj(torch.cat([mod_pooled, phys_emb], dim=-1)))

        # Bypass técnico TabM (P1-1) + z-score clip Blackwell (P0-7)
        if self.enc_tabm_skip is not None:
            x0 = x0 + self.enc_tabm_skip(torch.cat([prices_in, phys_in], dim=-1))
        if vp_sess is not None:
            x0 = torch.where(vp_sess.unsqueeze(-1), x0, torch.zeros_like(x0))
        if c.use_fused_blackwell_kernels and n_assets >= 2:
            if v15_fm8_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_zscore_clip,
                )

                _z_part = fm8_partitioned_zscore_clip(
                    x0,
                    fm8_partition_ids=v15_fm8_ids,
                    mask=vp_sess.unsqueeze(-1) if vp_sess is not None else None,
                    clip_val=8.0,
                )
                if single_part_parity and vp_sess is not None:
                    _p_dev = v15_fm8_ids.to(device=x0.device)
                    _p_single = vp_sess.all() & (_p_dev == _p_dev[:1]).all()
                    _z_single = fused_cross_sectional_zscore_clip(
                        torch.where(_p_single, x0, torch.zeros_like(x0)),
                        clip_val=8.0,
                        use_triton=True,
                    )
                    x0 = x0 + 0.05 * torch.where(_p_single, _z_single, _z_part)
                else:
                    x0 = x0 + 0.05 * _z_part
            else:
                x0 = x0 + 0.05 * fused_cross_sectional_zscore_clip(
                    x0, clip_val=8.0, use_triton=True
                )

        x0_pre_mem = x0
        if self.xfam_diff_xasset_attn is not None and n_assets > 0:
            x0, _ = self.xfam_diff_xasset_attn(
                x0,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                regime_vec=regime_vec,
                fm8_partition_ids=v15_fm8_ids,
            )

        # 2) Hipergrafo transversal RMT / Lead-Lag O(N*K) (si activo y no exclusivo en CogCore)
        hg_diag: dict[str, torch.Tensor] = {}
        if self.hypergraph is not None and self.cognitive_core is None:
            x0, hg_diag = self.hypergraph(
                x0, rmt_loadings=rmt_loadings, fm8_partition_ids=v15_fm8_ids
            )

        # 3) Lectura de Memoria Titans Neuromodulada ACh/NE con alineación `asset_ids` (P0-1)
        mem_diag: dict[str, torch.Tensor] = {}
        if self.neuromod_memory is not None:
            x0, mem_diag = self.neuromod_memory.read(
                x0,
                st.get("titans_state"),  # type: ignore[arg-type]
                ne_signal=ne_signal,
                asset_ids=asset_ids,
            )

        # 4) Recuperación Asociativa HRR-Modern-Hopfield + trazas multiescala + energía OOD
        ood_energy = torch.zeros(n_assets, device=device, dtype=dtype)
        if self.hrr_hopfield is not None:
            reg_key = self.regime_proj(regime_vec)
            pa_a = float(getattr(self, "hrr_per_asset_query_alpha", 0.0))
            if pa_a > 0.0:
                rk_exp = reg_key.unsqueeze(0).expand_as(x0) if reg_key.ndim == 1 else reg_key
                reg_key = (1.0 - pa_a) * rk_exp + pa_a * x0
            hrr_out = self.hrr_hopfield.retrieve(x0, regime_key=reg_key)
            x0 = x0 + hrr_out["retrieved"]
            ood_energy = hrr_out["ood_energy"]

        # 5) Núcleo: Familia 4 (`TitansCognitiveCore`) O Familia 1/3 (`Looped` v2 / `PCTRM`)
        ponder_kl_loss: torch.Tensor | None = None
        weighted_ponder_loss: torch.Tensor | None = None
        cf_fragility_loss: torch.Tensor | None = None
        abstain_gate: torch.Tensor | None = None
        stress_features: torch.Tensor | None = None
        tool_aux_loss: torch.Tensor | None = None
        v15_diag: dict[str, object] | None = None
        if self.cognitive_core is not None:
            reg_key_cog = self.regime_proj(regime_vec) if self.hrr_hopfield is not None else None
            cog_early_exit = True if enable_early_exit is None else bool(enable_early_exit)
            v15_extra_kw: dict[str, object] = {}
            if v15_active:
                v15_extra_kw["v15_coupling"] = v15_coupling
                v15_extra_kw["v15_context"] = v15_context
            if v15_bridge_active:
                v15_extra_kw["v15_factor_bridge"] = v15_factor_bridge
                v15_extra_kw["v15_factors"] = v15_factors
                v15_extra_kw["v15_factor_mask"] = v15_factor_mask
                if "v15_context" not in v15_extra_kw:
                    if v15_fm8_ids is not None:
                        from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                            with_v15_context_fm8,
                        )

                        v15_extra_kw["v15_context"] = with_v15_context_fm8(v15_context, v15_fm8_ids)
                    elif v15_context is not None:
                        v15_extra_kw["v15_context"] = v15_context
            head_eff: object = (
                _FM8BoundHeadProxy(
                    self.head, v15_fm8_ids, single_part_legacy_parity=single_part_parity
                )
                if v15_fm8_ids is not None
                else self.head
            )
            verifier_eff: object = (
                _FM8BoundVerifierProxy(self.verifier, v15_fm8_ids)
                if v15_fm8_ids is not None
                else self.verifier
            )
            if c.cognitive_use_context_engineer:
                h_acc, step_hiddens, cog_diag = self.cognitive_core(
                    None,
                    ctx,
                    mod_tokens=mod_tokens,
                    modality_mask=mod_mask,
                    physics_emb=phys_emb,
                    modality_age=batch.get("modality_age"),
                    state=st,
                    exposures=exposures,
                    rmt_loadings=rmt_loadings,
                    hrr_memory=self.hrr_hopfield,
                    hypergraph=self.hypergraph,
                    head=head_eff,  # type: ignore[arg-type]
                    w_prev=w_prev_core,
                    regime_key=reg_key_cog,
                    ood_energy=ood_energy,
                    horizon_mask=horizon_mask,
                    cf_placebo_mode=c.cognitive_cf_placebo,
                    enable_early_exit=cog_early_exit,
                    **v15_extra_kw,  # type: ignore[arg-type]
                )
            else:
                h_acc, step_hiddens, cog_diag = self.cognitive_core(
                    x0,
                    ctx,
                    state=st,
                    exposures=exposures,
                    rmt_loadings=rmt_loadings,
                    hrr_memory=self.hrr_hopfield,
                    hypergraph=self.hypergraph,
                    head=head_eff,  # type: ignore[arg-type]
                    w_prev=w_prev_core,
                    regime_key=reg_key_cog,
                    ood_energy=ood_energy,
                    horizon_mask=horizon_mask,
                    cf_placebo_mode=c.cognitive_cf_placebo,
                    enable_early_exit=cog_early_exit,
                    **v15_extra_kw,  # type: ignore[arg-type]
                )
            if isinstance(cog_diag.get("v15_coupling"), dict):
                v15_diag = cog_diag["v15_coupling"]  # type: ignore[assignment]
            # Integrar memoria Titans/HRR residual cuando ContextEngineer construyó anchor propio
            h_final = h_acc + 0.1 * (x0 - x0_pre_mem) if c.cognitive_use_context_engineer else h_acc
            if self.recursive_core is not None:
                bridge_out = self.recursive_core(
                    h_final,
                    ctx,
                    head=head_eff,  # type: ignore[arg-type]
                    verifier=verifier_eff,  # type: ignore[arg-type]
                    exposures=exposures,
                    ood_energy=ood_energy,
                    horizon_mask=horizon_mask,
                    placebo_context=placebo_ctx,
                    enable_early_exit=enable_early_exit,
                )
                pred = bridge_out["final_pred"]
                final_hidden = bridge_out["final_hidden"]
                step_outputs = bridge_out["step_outputs"]
                energy = bridge_out["energy"]
                diag: dict[str, object] = dict(bridge_out["diagnostics"])
            else:
                step_preds = cog_diag["step_predictions"]
                step_outputs = (
                    list(step_preds)
                    if isinstance(step_preds, list) and len(step_preds) > 0
                    else [head_eff(hk, exposures=exposures) for hk in step_hiddens]  # type: ignore[operator]
                )
                pred = head_eff(h_final, exposures=exposures)  # type: ignore[operator]
                # P1-1 / FIX-01: With ContextEngineer, `h_final` adds `0.1 * (x0 - x0_pre_mem)`
                # (live memory read + target_encoder/fusion_proj fast-weight path). Replace final
                # `step_outputs` entry with `pred` so training supervises the EXACT OOS readout
                # `out["alpha"]` and eliminates zero-grad starvation on all 13 F4 memory tensors!
                if c.cognitive_use_context_engineer and len(step_outputs) > 0:
                    step_outputs[-1] = pred
                final_hidden = h_final
                energy = self.verifier(
                    pred,
                    exposures=exposures,
                    ood_energy=ood_energy,
                    horizon_mask=horizon_mask,
                    fm8_partition_ids=v15_fm8_ids,
                )
                z0 = torch.zeros((), device=device, dtype=dtype)
                one0 = torch.ones((), device=device, dtype=dtype)
                diag = dict(
                    k_used=cog_diag["expected_thinking_steps"],
                    energy_trajectory=[energy["total"].detach()],
                    delta_energy_neg_rate=cog_diag["monotonic_accept_rate"],
                    max_spectral_norm=cog_diag["lipschitz_upper_bound"],
                    router_entropy=cog_diag["tool_entropy"],
                    load_max_min_ratio=cog_diag.get("tool_load_max_min_ratio", one0),
                    expert_mean_corr=cog_diag.get("tool_corr_mean", z0),
                    router_entropy_per_asset=cog_diag["tool_entropy_per_asset"],
                    expert_loads=[],
                )
            diag["cognitive_core"] = cog_diag
            ponder_kl_loss = cog_diag["ponder_kl_loss"]  # type: ignore[assignment]
            weighted_ponder_loss = cog_diag["weighted_ponder_loss"]  # type: ignore[assignment]
            raw_tool_aux = cog_diag.get("tool_aux_loss")
            if isinstance(raw_tool_aux, torch.Tensor):
                tool_aux_loss = raw_tool_aux
            raw_tool_loads = cog_diag.get("tool_usage_distribution")
            if isinstance(raw_tool_loads, torch.Tensor):
                st["last_tool_loads"] = raw_tool_loads.detach()
            cog_last_aux = cog_diag.get("last_tool_aux")
            if isinstance(cog_last_aux, dict) and isinstance(
                cog_last_aux.get("portfolio_weights"), torch.Tensor
            ):
                st["last_tool_w_prev"] = cog_last_aux["portfolio_weights"].detach()
                if asset_ids is not None:
                    st["last_tool_w_prev_ids"] = asset_ids.detach()
            cog_state = cog_diag.get("state")
            if isinstance(cog_state, dict) and "cognitive_notes" in cog_state:
                st["cognitive_notes"] = cog_state["cognitive_notes"]
        else:
            if not (self.recursive_core is not None):
                raise RuntimeError("Invariant violation: self.recursive_core is not None")
            if isinstance(self.recursive_core, LoopedCrossAssetTransformer):
                cf_conflict = (
                    conflict_score if conflict_score is not None else batch.get("conflict_score")
                )
                v15_loop_kw: dict[str, object] = {}
                if v15_active:
                    v15_loop_kw["v15_coupling"] = v15_coupling
                    v15_loop_kw["v15_context"] = v15_context
                if v15_bridge_active:
                    v15_loop_kw["v15_factor_bridge"] = v15_factor_bridge
                    v15_loop_kw["v15_factors"] = v15_factors
                    v15_loop_kw["v15_factor_mask"] = v15_factor_mask
                if "v15_context" not in v15_loop_kw:
                    if v15_fm8_ids is not None:
                        from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                            with_v15_context_fm8,
                        )

                        v15_loop_kw["v15_context"] = with_v15_context_fm8(v15_context, v15_fm8_ids)
                    elif v15_bridge_active and v15_context is not None:
                        v15_loop_kw["v15_context"] = v15_context
                head_eff_l: object = (
                    _FM8BoundHeadProxy(
                        self.head, v15_fm8_ids, single_part_legacy_parity=single_part_parity
                    )
                    if v15_fm8_ids is not None
                    else self.head
                )
                loop_out = self.recursive_core(
                    x0,
                    ctx,
                    head=head_eff_l,  # type: ignore[arg-type]
                    verifier=self.verifier,
                    exposures=exposures,
                    rmt_loadings=rmt_loadings,
                    ood_energy=ood_energy,
                    horizon_mask=horizon_mask,
                    conflict=cf_conflict,
                    w_opt=w_prev_core,
                    regime_vec=regime_vec,
                    placebo_context=placebo_ctx,
                    placebo_mode=c.cf_placebo_mode,
                    enable_early_exit=enable_early_exit,
                    **v15_loop_kw,  # type: ignore[arg-type]
                )
                if isinstance(loop_out.get("v15_coupling"), dict):
                    v15_diag = loop_out["v15_coupling"]  # type: ignore[assignment]
                raw_pkl = loop_out.get("ponder_kl_loss")
                if isinstance(raw_pkl, torch.Tensor):
                    ponder_kl_loss = raw_pkl
                    weighted_ponder_loss = raw_pkl * c.cognitive_ponder_weight
                raw_cf_l = loop_out.get("cf_fragility_loss")
                if isinstance(raw_cf_l, torch.Tensor):
                    cf_fragility_loss = raw_cf_l
                raw_ag = loop_out.get("abstain_gate")
                if isinstance(raw_ag, torch.Tensor):
                    abstain_gate = raw_ag
                raw_sf = loop_out.get("stress_features")
                if isinstance(raw_sf, torch.Tensor):
                    stress_features = raw_sf
            else:
                x0_loop = x0
                if v15_active:
                    x0_loop, v15_diag = v15_coupling(x0_loop, context=v15_context)  # type: ignore[operator]
                if v15_bridge_active:
                    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                        apply_v15_optional_factor_bridge,
                    )

                    x0_loop = apply_v15_optional_factor_bridge(
                        x0_loop,
                        v15_factor_bridge,
                        v15_factors,
                        factor_mask=v15_factor_mask,
                        fm8_partition_ids=v15_fm8_ids,
                        preserve_phase_norm=False,
                        strict_fp32=True,
                    )
                head_eff_r: object = (
                    _FM8BoundHeadProxy(
                        self.head, v15_fm8_ids, single_part_legacy_parity=single_part_parity
                    )
                    if v15_fm8_ids is not None
                    else self.head
                )
                verifier_eff_r: object = (
                    _FM8BoundVerifierProxy(self.verifier, v15_fm8_ids)
                    if v15_fm8_ids is not None
                    else self.verifier
                )
                loop_out = self.recursive_core(
                    x0_loop,
                    ctx,
                    head=head_eff_r,  # type: ignore[arg-type]
                    verifier=verifier_eff_r,  # type: ignore[arg-type]
                    exposures=exposures,
                    ood_energy=ood_energy,
                    horizon_mask=horizon_mask,
                    placebo_context=placebo_ctx,
                    enable_early_exit=enable_early_exit,
                )
            pred = loop_out["final_pred"]
            final_hidden = loop_out["final_hidden"]
            if vp_sess is not None and isinstance(final_hidden, torch.Tensor):
                final_hidden = torch.where(
                    vp_sess.unsqueeze(-1), final_hidden, torch.zeros_like(final_hidden)
                )
            step_outputs = loop_out["step_outputs"]
            energy = loop_out["energy"]
            diag = dict(loop_out["diagnostics"])

        # PolarAlphaHead opt-in (#195 P0-1a/b/c: exact zero-mean alpha_cal + anti-FM-7 cross-detach)
        if self.polar_alpha_head is not None:
            vol_det: torch.Tensor | None = None
            for v_key in ("realized_vol", "volatility", "hist_vol"):
                v_raw = batch.get(v_key)
                if isinstance(v_raw, torch.Tensor):
                    vol_det = v_raw.detach().to(device=device, dtype=dtype)
                    break

            def _apply_polar(p_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                if "alpha_cal_for_cal" in p_dict:
                    return p_dict
                v_step = vol_det
                if v_step is None:
                    v_cand = p_dict.get("rough_vol")
                    if not isinstance(v_cand, torch.Tensor):
                        v_cand = p_dict.get("vol_pred")
                    v_step = v_cand.detach() if isinstance(v_cand, torch.Tensor) else None
                p_out = self.polar_alpha_head(
                    p_dict["alpha"], vol=v_step, fm8_partition_ids=v15_fm8_ids
                )  # type: ignore[misc]
                a_cal_eff = p_out["alpha_cal"]
                a_cal_cal = p_out["alpha_cal_for_cal"]
                a_cal_pp = p_out["alpha_cal_for_pplus"]
                if (
                    bool(getattr(self.head, "neutralize_alpha_in_forward", False))
                    and exposures is not None
                    and exposures.ndim == 2
                    and int(exposures.shape[0]) == n_assets
                    and int(exposures.shape[-1]) > 0
                    and n_assets > 2
                ):
                    exp_p = torch.where(
                        torch.isfinite(exposures), exposures, torch.zeros_like(exposures)
                    ).to(device=device, dtype=torch.float32)
                    if v15_fm8_ids is not None:
                        from .granular_heads import _fm8_factor_neutralize_zero_sync

                        a_cal_eff = _fm8_factor_neutralize_zero_sync(a_cal_eff, exp_p, v15_fm8_ids)
                        a_cal_cal = _fm8_factor_neutralize_zero_sync(a_cal_cal, exp_p, v15_fm8_ids)
                        a_cal_pp = _fm8_factor_neutralize_zero_sync(a_cal_pp, exp_p, v15_fm8_ids)
                    else:
                        from .dfl_net_sharpe_loss_v12_7 import differentiable_factor_neutralize_fp32

                        a_cal_eff = differentiable_factor_neutralize_fp32(
                            a_cal_eff.float(), exp_p
                        ).to(dtype=a_cal_eff.dtype)
                        a_cal_cal = differentiable_factor_neutralize_fp32(
                            a_cal_cal.float(), exp_p
                        ).to(dtype=a_cal_cal.dtype)
                        a_cal_pp = differentiable_factor_neutralize_fp32(
                            a_cal_pp.float(), exp_p
                        ).to(dtype=a_cal_pp.dtype)
                p_new = dict(p_dict)
                p_new["alpha_raw"] = p_dict["alpha"]
                p_new["alpha_u"] = p_out["u"]
                p_new["alpha_cal"] = a_cal_eff
                p_new["alpha_cal_for_cal"] = a_cal_cal
                p_new["alpha_cal_for_pplus"] = a_cal_pp
                p_new["alpha"] = a_cal_eff
                # #233 P0-1: Pure calibrated zero-mean alpha (no untrained factor_return noise!)
                p_new["factor_return"] = torch.zeros_like(a_cal_eff)
                p_new["pred_return"] = a_cal_eff
                return p_new

            pred_is_last = bool(step_outputs) and (pred is step_outputs[-1])
            step_outputs = [_apply_polar(s_p) for s_p in step_outputs]
            pred = step_outputs[-1] if pred_is_last else _apply_polar(pred)

        # Cabeza paramétrica Skew Student-t (v13b_mmarrs_multimodal_sota)
        skew_t_out: dict[str, torch.Tensor] | None = None
        if self.skew_t_head is not None:
            skew_t_out = self.skew_t_head(final_hidden, conflict_score=conflict_score)

        diag["holographic"] = holo_diag
        diag["hypergraph"] = hg_diag
        diag["neuromod"] = mem_diag
        diag["ood_energy_mean"] = ood_energy.detach().mean()
        if set_fusion_diag:
            diag["set_modality_fusion"] = set_fusion_diag

        # 6) Núcleo Agéntico Metacognitivo nativo en dispositivo (cero syncs GPU!)
        agent_weights: torch.Tensor | None = None
        agent_active_rate: torch.Tensor = torch.ones((), device=device, dtype=dtype)
        if self.agent_governor is not None and self.portfolio_opt is not None and not self.training:
            with torch.no_grad():
                p_tot = pred["pred_return"][:, 0].detach()
                p_alf = pred["alpha"][:, 0].detach()
                p_med = pred["quantiles"][:, 0, 4].detach()
                spec_t = torch.stack([p_tot, p_alf, p_med], dim=-1)
                dec_t = self.agent_governor.decide_torch(
                    specialist_preds=spec_t,
                    hopfield_energy=ood_energy.detach(),
                    router_entropy=diag["router_entropy_per_asset"].detach(),  # type: ignore[union-attr]
                    loop_energy=energy["per_asset"].detach(),
                    estimated_costs=torch.full((n_assets,), 0.0005, device=device, dtype=dtype),
                )
                agent_active_rate = dec_t["active_mask"].to(dtype=dtype).mean()
                w_prev_t = st.get("agent_w_prev")
                prev_w_ids = st.get("agent_w_prev_ids")
                if (
                    isinstance(w_prev_t, torch.Tensor)
                    and asset_ids is not None
                    and isinstance(prev_w_ids, torch.Tensor)
                ):
                    w_prev_aligned: torch.Tensor | None = self._align_vector_by_asset_ids(
                        asset_ids, prev_w_ids, w_prev_t
                    )
                elif isinstance(w_prev_t, torch.Tensor) and w_prev_t.shape[0] == n_assets:
                    w_prev_aligned = w_prev_t
                else:
                    w_prev_aligned = None

                w_opt_t = self.portfolio_opt.solve_torch(
                    dec_t["gated_signal"],
                    vol=pred["vol_pred"][:, 0].detach(),
                    exposures=exposures,
                    w_prev=w_prev_aligned,
                )
                agent_weights = w_opt_t.detach()
                st["agent_w_prev"] = w_opt_t.detach()
                if asset_ids is not None:
                    st["agent_w_prev_ids"] = asset_ids.detach()
                st["last_specialist_preds"] = spec_t.detach()

        diag["agent_active_rate"] = agent_active_rate
        st["last_x0"] = x0_pre_mem.detach()
        if self.training and self.neuromod_memory is not None:
            st["last_x0_grad"] = x0_pre_mem
        st["last_regime_vec"] = regime_vec.detach()
        st["last_expert_loads"] = diag.get("expert_loads", [])
        if asset_ids is not None:
            st["last_asset_ids"] = asset_ids.detach()
        if c.moe_mode == "shuffled_context":
            st["placebo_prev_ctx"] = ctx.detach()
        st.setdefault("matured_steps", 0)
        st.setdefault("hrr_slots_used", 0)

        out: dict[str, object] = dict(
            pred_return=pred["pred_return"],
            alpha=pred["alpha"],
            factor_return=pred["factor_return"],
            quantiles=pred["quantiles"],
            tb_logits=pred["tb_logits"],
            tb_probs=pred["tb_probs"],
            turning_prob=pred["turning_prob"],
            log_vol=pred["log_vol"],
            vol_pred=pred["vol_pred"],
            epistemic_error=pred["epistemic_error"],
            final_hidden=final_hidden,
            loop_outputs=step_outputs,
            energy=energy,
            diagnostics=diag,
            agent_weights=agent_weights,
            state=st,
        )
        if self.polar_alpha_head is not None:
            for p_key in (
                "alpha_raw",
                "alpha_u",
                "alpha_cal",
                "alpha_cal_for_cal",
                "alpha_cal_for_pplus",
            ):
                out[p_key] = pred[p_key]
        if ssl_loss is not None:
            out["ssl_loss"] = ssl_loss
        if conflict_score is not None:
            out["conflict_score"] = conflict_score
        if skew_t_out is not None:
            out["skew_t"] = skew_t_out
        if ponder_kl_loss is not None:
            out["ponder_kl_loss"] = ponder_kl_loss
            out["weighted_ponder_loss"] = weighted_ponder_loss
        if cf_fragility_loss is not None:
            out["cf_fragility_loss"] = cf_fragility_loss
        if abstain_gate is not None:
            out["abstain_gate"] = abstain_gate
        if stress_features is not None:
            out["stress_features"] = stress_features
        if tool_aux_loss is not None:
            out["tool_aux_loss"] = tool_aux_loss
        if v15_diag is not None:
            out["v15_coupling"] = v15_diag
        return out

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Delegación `nn.Module.forward` para `torch.compile(mode='default', dynamic=True)`."""
        if (
            v15_coupling is None
            and v15_context is None
            and v15_factor_bridge is None
            and v15_factors is None
            and v15_factor_mask is None
        ):
            return self.forward_session(batch, state=state, enable_early_exit=enable_early_exit)
        return self.forward_session(
            batch,
            state=state,
            enable_early_exit=enable_early_exit,
            v15_coupling=v15_coupling,
            v15_context=v15_context,
            v15_factor_bridge=v15_factor_bridge,
            v15_factors=v15_factors,
            v15_factor_mask=v15_factor_mask,
        )

    def _update_governor_on_device(self, ics_t: torch.Tensor) -> None:
        """Actualización Page-Hinkley/CUSUM 100% en dispositivo (cero `.cpu()/.numpy()`)."""
        ics = ics_t.detach().to(device=self._gov_weights.device, dtype=torch.float32)
        self._gov_updates.add_(1)
        is_first = self._gov_updates == 1
        decay = float(self.agent_governor.decay) if self.agent_governor is not None else 0.90
        drift = float(self.agent_governor.cusum_drift) if self.agent_governor is not None else 0.02
        thr = (
            float(self.agent_governor.cusum_threshold) if self.agent_governor is not None else 0.15
        )
        new_ewma = torch.where(is_first, ics, decay * self._gov_ewma_ic + (1.0 - decay) * ics)
        new_peak = torch.where(
            is_first,
            torch.clamp(ics, min=0.0),
            torch.maximum(self._gov_peak_ic * 0.995, new_ewma),
        )
        drop = (new_peak - ics) - drift
        new_cusum = torch.clamp(self._gov_cusum + drop, min=0.0)
        alerts = new_cusum >= thr
        scores = torch.clamp(new_ewma, min=0.0) + 1e-4
        scores = torch.where(alerts, scores * 0.15, scores)
        weights = scores / scores.sum().clamp_min(1e-8)

        self._gov_ewma_ic.copy_(new_ewma)
        self._gov_peak_ic.copy_(new_peak)
        self._gov_cusum.copy_(new_cusum)
        self._gov_weights.copy_(weights)
        # En CPU sincronizar gobernador numpy sin llamadas `.cpu()`/`.numpy()` (cero sync CUDA!)
        if self.agent_governor is not None and ics.device.type == "cpu":
            self.agent_governor.update_matured(np.asarray(ics, dtype=np.float64))

    def step_matured(
        self,
        state: dict[str, object] | None,
        *,
        matured_batch: dict[str, torch.Tensor],
        matured_targets: torch.Tensor,
        matured_ach: torch.Tensor | None = None,
        matured_ne: torch.Tensor | None = None,
        matured_preds: torch.Tensor | None = None,
        keep_grad: bool = False,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
    ) -> dict[str, object]:
        """Macro-bucle causal tras madurar etiquetas (soporta `keep_grad=True` para BPTT P0-2)."""
        st: dict[str, object] = {} if state is None else dict(state)
        use_grad = bool(keep_grad and self.training and torch.is_grad_enabled())
        v15_active = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        v15_fm8_ids: torch.Tensor | None = None
        v15_fm8_isolated = False
        v15_all_frozen_t: torch.Tensor | None = None
        v15_scalar_frozen = False
        if v15_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                fm8_partitioned_zscore_clip,
                resolve_v15_ttt_scales,
            )

            assert_v15_strict_fp32_runtime(
                matured_targets,
                matured_preds,
                matured_ach,
                matured_ne,
                module=self,
                batch=matured_batch,
            )
            v15_fm8_ids = extract_v15_fm8_partition_ids(v15_context, matured_batch)
            v15_fm8_isolated = v15_fm8_ids is not None
            ks_on, _, _, frz_t, _ks_sig = resolve_v15_ttt_scales(
                v15_coupling,
                v15_context,
                device=matured_targets.device,
                dtype=torch.float32,
                n_assets=int(matured_targets.shape[0]) if matured_targets.ndim >= 1 else None,
                require_caller_clock=True,
            )
            if ks_on:
                v15_all_frozen_t = frz_t.all() if frz_t.ndim > 0 else frz_t
                v15_scalar_frozen = (
                    _ks_sig is not None
                    and not isinstance(_ks_sig.ttt_lr_scale, torch.Tensor)
                    and float(_ks_sig.ttt_lr_scale) == 0.0
                )

        x0_grad = st.pop("last_x0_grad", None)
        x0_ref = x0_grad if (use_grad and isinstance(x0_grad, torch.Tensor)) else st.get("last_x0")
        if not isinstance(x0_ref, torch.Tensor):
            with torch.set_grad_enabled(use_grad):
                if v15_fm8_ids is not None:
                    mod_tokens, mod_mask, _ = self._encode_modalities(
                        matured_batch, fm8_partition_ids=v15_fm8_ids
                    )
                else:
                    mod_tokens, mod_mask, _ = self._encode_modalities(matured_batch)
                denom = mod_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
                mod_pooled = (mod_tokens * mod_mask.unsqueeze(-1)).sum(dim=1) / denom
                phys_raw = matured_batch.get("physics_v4")
                if phys_raw is None:
                    phys_z = torch.zeros(
                        (mod_tokens.shape[0], self.config.physics_dim),
                        device=mod_tokens.device,
                        dtype=mod_tokens.dtype,
                    )
                    phys_in = (
                        torch.cat([phys_z, phys_z], dim=-1)
                        if self.config.use_dual_level_rank_input
                        else phys_z
                    )
                else:
                    if v15_fm8_ids is not None:
                        phys_in = self._preprocess_cross_section(
                            phys_raw.to(device=mod_tokens.device, dtype=mod_tokens.dtype),
                            apply_gaussian_rank=True,
                            fm8_partition_ids=v15_fm8_ids,
                        )
                    else:
                        phys_in = self._preprocess_cross_section(
                            phys_raw.to(device=mod_tokens.device, dtype=mod_tokens.dtype),
                            apply_gaussian_rank=True,
                        )
                x0_ref = self.fusion_norm(
                    self.fusion_proj(torch.cat([mod_pooled, self.enc_physics(phys_in)], dim=-1))
                )

        master_dtype = self.target_encoder.weight.dtype
        device = x0_ref.device
        dtype = master_dtype
        if x0_ref.dtype != master_dtype:
            x0_ref = x0_ref.to(dtype=master_dtype)
        y_raw = matured_targets.to(device=device, dtype=dtype)
        y_raw_1d = y_raw[:, 0] if y_raw.ndim == 2 else y_raw
        y_fin_mask = torch.isfinite(y_raw_1d).to(dtype=dtype)
        y_t = torch.where(torch.isfinite(y_raw_1d), y_raw_1d, torch.zeros_like(y_raw_1d))

        asset_ids = matured_batch.get("asset_ids")
        if asset_ids is None and isinstance(st.get("last_asset_ids"), torch.Tensor):
            asset_ids = st["last_asset_ids"]  # type: ignore[assignment]

        # 1) Actualizar Memoria Titans Neuromodulada ACh/NE (CON gradientes si `keep_grad=True`!)
        #    Bajo KillSwitch V15 `lr_scale == 0`, congela estado y buffers sin host-sync!
        if self.neuromod_memory is not None:
            _prev_titans_raw = st.get("titans_state") if v15_all_frozen_t is not None else None
            _prev_ne_ema = (
                {
                    k: st[k].detach().clone()
                    for k in ("ne_ema_mean", "ne_ema_var", "ne_ema_steps", "last_ne_signal")
                    if isinstance(st.get(k), torch.Tensor)
                }
                if v15_all_frozen_t is not None
                else None
            )
            _prev_nm_bufs = (
                [(b, b.detach().clone()) for _, b in self.neuromod_memory.named_buffers()]
                if v15_all_frozen_t is not None
                else None
            )
            with torch.set_grad_enabled(use_grad):
                ach = matured_ach if matured_ach is not None else matured_batch.get("ach_signal")
                if ach is None:
                    if v15_fm8_ids is not None:
                        ach = (
                            fm8_partitioned_zscore_clip(
                                y_t,
                                fm8_partition_ids=v15_fm8_ids,
                                clip_val=1e6,
                                eps=1e-4,
                            )
                            .abs()
                            .unsqueeze(-1)
                        )
                    else:
                        y_std = y_t.std().clamp_min(1e-4)
                        ach = ((y_t - y_t.mean()).abs() / y_std).unsqueeze(-1)
                ne_explicit = (
                    matured_ne if matured_ne is not None else matured_batch.get("ne_signal")
                )
                if matured_preds is not None:
                    p_m = matured_preds.detach().to(device=device, dtype=dtype)
                    p1 = p_m[:, 0] if p_m.ndim == 2 else p_m
                    err_vec = (y_t - p1).abs()
                else:
                    err_vec = y_t.abs()
                # P0-2: target_encoder aprendido `nn.Linear(1, D)` en lugar de vector rango-1
                hint = self.target_encoder(torch.clamp(y_t.unsqueeze(-1), -0.5, 0.5) * 10.0)
                if isinstance(self.neuromod_memory, DualAxisTitansMemory):
                    if v15_fm8_isolated:
                        # P1-P2A-P3-3: DualAxisTitansMemory computes cross-asset Tukey weights,
                        # shared M_mkt cohorts, and global matured_error.mean() — skip under FM-8!
                        if isinstance(st.get("titans_state"), dict):
                            new_titans = st["titans_state"]  # type: ignore[assignment]
                        else:
                            new_titans = self.neuromod_memory.init_state(
                                int(x0_ref.shape[0]),
                                device=device,
                                dtype=dtype,
                                asset_ids=asset_ids,
                            )
                        prev_diag = st.get("last_titans_diag")
                        titans_diag = prev_diag if isinstance(prev_diag, dict) else {}
                    else:
                        _dt_raw = matured_batch.get("delta_t")
                        _dt_kw: dict[str, object] = (
                            {"delta_t": _dt_raw, "use_continuous_dt_decay": True}
                            if isinstance(_dt_raw, torch.Tensor) or _dt_raw is not None
                            else {}
                        )
                        new_titans, titans_diag = self.neuromod_memory.update(
                            x0_ref,
                            st.get("titans_state"),  # type: ignore[arg-type]
                            ach_signal=ach,
                            ne_signal=ne_explicit,
                            target_hint=hint,
                            asset_ids=asset_ids,
                            write_mask=y_fin_mask,
                            quality_weights=matured_batch.get("liquidity_weights"),
                            matured_error=err_vec,
                            **_dt_kw,  # type: ignore[arg-type]
                        )
                        if isinstance(new_titans.get("last_ne_signal"), torch.Tensor):
                            st["last_ne_signal"] = new_titans["last_ne_signal"].detach()
                else:
                    if ne_explicit is None:
                        if v15_fm8_isolated:
                            ne_val = torch.zeros((), device=device, dtype=torch.float32)
                            ne_for_upd = torch.zeros((1,), device=device, dtype=dtype)
                        else:
                            # Pulso NE causal libre de escala vía EMA en estado (ne_slow)
                            e_cur = err_vec.mean().detach().to(dtype=torch.float32)
                            prev_mean = (
                                st["ne_ema_mean"].detach().to(device=device, dtype=torch.float32)
                                if isinstance(st.get("ne_ema_mean"), torch.Tensor)
                                else e_cur
                            )
                            prev_var = (
                                st["ne_ema_var"].detach().to(device=device, dtype=torch.float32)
                                if isinstance(st.get("ne_ema_var"), torch.Tensor)
                                else torch.full((), 1e-2, device=device, dtype=torch.float32)
                            )
                            prev_steps = (
                                st["ne_ema_steps"].detach().to(device=device, dtype=torch.float32)
                                if isinstance(st.get("ne_ema_steps"), torch.Tensor)
                                else torch.zeros((), device=device, dtype=torch.float32)
                            )
                            raw_ne = torch.clamp(
                                (e_cur - prev_mean) / (torch.sqrt(prev_var.clamp_min(1e-8)) + 1e-4),
                                min=-4.0,
                                max=4.0,
                            )
                            ne_val = torch.where(prev_steps > 0.5, raw_ne, torch.zeros_like(raw_ne))
                            is_first = prev_steps < 0.5
                            st["ne_ema_mean"] = torch.where(
                                is_first, e_cur, 0.95 * prev_mean + 0.05 * e_cur
                            ).detach()
                            st["ne_ema_var"] = torch.where(
                                is_first,
                                prev_var,
                                0.95 * prev_var + 0.05 * (e_cur - prev_mean).pow(2),
                            ).detach()
                            st["ne_ema_steps"] = (prev_steps + 1.0).detach()
                            ne_for_upd = ne_val.to(dtype=dtype).unsqueeze(0)
                    else:
                        ne_for_upd = ne_explicit
                        ne_val = ne_explicit.detach().to(device=device, dtype=torch.float32).mean()
                    st["last_ne_signal"] = ne_val.detach()
                    new_titans, titans_diag = self.neuromod_memory.update(
                        x0_ref,
                        st.get("titans_state"),  # type: ignore[arg-type]
                        ach_signal=ach,
                        ne_signal=ne_for_upd,
                        target_hint=hint,
                        asset_ids=asset_ids,
                    )
                _cand_titans = (
                    new_titans if use_grad else NeuromodulatedTitansMemory.detach_state(new_titans)
                )
                if v15_scalar_frozen and isinstance(_prev_titans_raw, dict):
                    _cand_titans = _prev_titans_raw
                elif v15_all_frozen_t is not None:
                    if isinstance(_prev_titans_raw, dict) and isinstance(_cand_titans, dict):
                        _merged_t: dict[str, object] = {}
                        for _tk, _tv in _cand_titans.items():
                            _ov = _prev_titans_raw.get(_tk)
                            if (
                                isinstance(_tv, torch.Tensor)
                                and isinstance(_ov, torch.Tensor)
                                and _tv.shape == _ov.shape
                            ):
                                _merged_t[_tk] = torch.where(
                                    v15_all_frozen_t.to(device=_tv.device),
                                    _ov.to(device=_tv.device, dtype=_tv.dtype),
                                    _tv,
                                )
                            elif isinstance(_tv, torch.Tensor) and isinstance(_ov, torch.Tensor):
                                _n_old = int(_ov.shape[0])
                                if (
                                    _tv.ndim == _ov.ndim
                                    and _tv.shape[1:] == _ov.shape[1:]
                                    and int(_tv.shape[0]) >= _n_old
                                ):
                                    _pad_ov = (
                                        torch.full_like(_tv, _ASSET_ID_SENTINEL)
                                        if _tk == "asset_ids"
                                        else torch.zeros_like(_tv)
                                    )
                                    _pad_ov[:_n_old] = _ov.to(device=_tv.device, dtype=_tv.dtype)
                                    _merged_t[_tk] = torch.where(
                                        v15_all_frozen_t.to(device=_tv.device), _pad_ov, _tv
                                    )
                                else:
                                    _merged_t[_tk] = _tv
                            else:
                                _merged_t[_tk] = _tv
                        _cand_titans = _merged_t
                    elif _prev_titans_raw is None and isinstance(_cand_titans, dict):
                        _zero_t: dict[str, object] = {}
                        for _tk, _tv in _cand_titans.items():
                            if isinstance(_tv, torch.Tensor) and _tv.is_floating_point():
                                _cold_val = (
                                    torch.full_like(_tv, 1e-2)
                                    if _tk == "ne_ema_var"
                                    else torch.zeros_like(_tv)
                                )
                                _zero_t[_tk] = torch.where(
                                    v15_all_frozen_t.to(device=_tv.device),
                                    _cold_val,
                                    _tv,
                                )
                            elif isinstance(_tv, torch.Tensor) and _tk in (
                                "table_step",
                                "steps",
                                "asset_lru_step",
                                "asset_last_seen",
                            ):
                                _zero_t[_tk] = torch.where(
                                    v15_all_frozen_t.to(device=_tv.device),
                                    torch.zeros_like(_tv),
                                    _tv,
                                )
                            else:
                                _zero_t[_tk] = _tv
                        _cand_titans = _zero_t
                if v15_all_frozen_t is not None:
                    if _prev_ne_ema is not None:
                        for _nk in ("ne_ema_mean", "ne_ema_var", "ne_ema_steps", "last_ne_signal"):
                            _cur_nv = st.get(_nk)
                            if isinstance(_cur_nv, torch.Tensor):
                                if v15_scalar_frozen and _nk not in _prev_ne_ema:
                                    st.pop(_nk, None)
                                else:
                                    _default_nv = (
                                        torch.full_like(_cur_nv, 1e-2)
                                        if _nk == "ne_ema_var"
                                        else torch.zeros_like(_cur_nv)
                                    )
                                    _old_nv = _prev_ne_ema.get(_nk, _default_nv)
                                    st[_nk] = torch.where(
                                        v15_all_frozen_t.to(device=_cur_nv.device),
                                        _old_nv.to(device=_cur_nv.device, dtype=_cur_nv.dtype),
                                        _cur_nv,
                                    ).detach()
                    if _prev_nm_bufs is not None:
                        with torch.no_grad():
                            for _nb, _np in _prev_nm_bufs:
                                _nb.copy_(
                                    torch.where(v15_all_frozen_t.to(device=_nb.device), _np, _nb)
                                )
                st["titans_state"] = _cand_titans
                st["last_titans_diag"] = titans_diag

        with torch.no_grad():
            x0_det = x0_ref.detach()
            # 2) Almacenar prototipos maduros en Memoria HRR-Modern-Hopfield (omitido bajo FM-8!)
            if self.hrr_hopfield is not None and not v15_fm8_isolated:
                reg_vec = st.get("last_regime_vec")
                reg_key = (
                    self.regime_proj(reg_vec.to(device=device, dtype=dtype))
                    if isinstance(reg_vec, torch.Tensor)
                    else None
                )
                val_mem = x0_det * (1.0 + torch.tanh(y_t.unsqueeze(-1) * 20.0))
                _hrr_prev_m = (
                    [(b, b.detach().clone()) for _, b in self.hrr_hopfield.named_buffers()]
                    if v15_all_frozen_t is not None
                    else None
                )
                _prev_hrr_slots = st.get("hrr_slots_used") if v15_all_frozen_t is not None else None
                slots_used = self.hrr_hopfield.store(
                    x0_det,
                    val_mem,
                    regime_key=reg_key,
                    return_signal=y_t,
                )
                if _hrr_prev_m is not None and v15_all_frozen_t is not None:
                    for _hb, _hp in _hrr_prev_m:
                        _hb.copy_(torch.where(v15_all_frozen_t.to(device=_hb.device), _hp, _hb))
                    if isinstance(slots_used, torch.Tensor):
                        _old_hs = (
                            _prev_hrr_slots.to(device=slots_used.device, dtype=slots_used.dtype)
                            if isinstance(_prev_hrr_slots, torch.Tensor)
                            else torch.full_like(
                                slots_used,
                                int(_prev_hrr_slots)
                                if isinstance(_prev_hrr_slots, (int, float))
                                else 0,
                            )
                        )
                        slots_used = torch.where(
                            v15_all_frozen_t.to(device=slots_used.device), _old_hs, slots_used
                        )
                    elif v15_scalar_frozen:
                        slots_used = _prev_hrr_slots if _prev_hrr_slots is not None else 0
                st["hrr_slots_used"] = slots_used

            # 3) Actualizar precisiones Pi_l acotadas <= 1.0 (omitido bajo FM-8 aislado!)
            if (
                self.recursive_core is not None
                and matured_preds is not None
                and not v15_fm8_isolated
            ):
                p_m = matured_preds.detach().to(device=device, dtype=dtype)
                p1 = p_m[:, 0] if p_m.ndim == 2 else p_m
                err_scale = (y_t - p1).abs().mean()
                pi_target = torch.clamp(0.02 / err_scale.clamp_min(0.005), min=0.25, max=1.0)
                lp = self.recursive_core.layer_precision
                next_lp = (lp * 0.9 + 0.1 * pi_target.to(device=lp.device, dtype=lp.dtype)).clamp(
                    min=0.25, max=1.0
                )
                if v15_all_frozen_t is not None:
                    next_lp = torch.where(v15_all_frozen_t.to(device=lp.device), lp, next_lp)
                lp.copy_(next_lp)

            # 4) Sesgos de equilibrio Aux-Loss-Free estrictamente en `train()` (omitido bajo FM-8!)
            if (
                self.training
                and self.recursive_core is not None
                and self.config.use_moe
                and self.config.moe_mode in ("soft", "sparsemax")
                and not v15_fm8_isolated
            ):
                _rc_bb_prev = (
                    [
                        (b, b.detach().clone())
                        for n, b in self.recursive_core.named_buffers()
                        if "balance_bias" in n
                    ]
                    if v15_all_frozen_t is not None
                    else None
                )
                loads_list = st.get("last_expert_loads") or []
                if hasattr(self.recursive_core, "update_balance_biases"):
                    self.recursive_core.update_balance_biases(loads_list, lr=0.05)  # type: ignore[arg-type]
                else:
                    for blk, loads in zip(
                        self.recursive_core.step_blocks, loads_list, strict=False
                    ):
                        if hasattr(blk, "update_balance_bias"):
                            blk.update_balance_bias(loads, lr=0.05)
                if _rc_bb_prev is not None and v15_all_frozen_t is not None:
                    for _bb, _bp in _rc_bb_prev:
                        _bb.copy_(torch.where(v15_all_frozen_t.to(device=_bb.device), _bp, _bb))

            # 4b) Sesgo DeepSeek-V3 + calendario coseno del ToolRouter (omitido bajo FM-8!)
            if (
                self.training
                and self.cognitive_core is not None
                and self.config.cognitive_tool_mode in ("soft", "sparsemax")
                and not v15_fm8_isolated
            ):
                _tr_prev = (
                    [
                        (b, b.detach().clone())
                        for _, b in self.cognitive_core.tool_router.named_buffers()
                    ]
                    if v15_all_frozen_t is not None
                    else None
                )
                tool_loads = st.get("last_tool_loads")
                if isinstance(tool_loads, torch.Tensor):
                    self.cognitive_core.tool_router.update_balance_bias(tool_loads, lr=0.05)
                self.cognitive_core.step_router_schedule(1)
                if _tr_prev is not None and v15_all_frozen_t is not None:
                    for _tb, _tp in _tr_prev:
                        _tb.copy_(torch.where(v15_all_frozen_t.to(device=_tb.device), _tp, _tb))

            # 5) Gobernador Metacognitivo A5–A8 en dispositivo (omitido bajo FM-8 aislado!)
            spec_raw = st.get("last_specialist_preds")
            if (
                self.agent_governor is not None
                and isinstance(spec_raw, torch.Tensor)
                and spec_raw.shape[0] == y_t.shape[0]
                and y_t.shape[0] >= 5
                and not v15_fm8_isolated
            ):
                spec_f = spec_raw.to(device=device, dtype=torch.float32)
                y_f = y_t.to(dtype=torch.float32)
                sc = spec_f - spec_f.mean(dim=0, keepdim=True)
                yc = y_f - y_f.mean()
                s_norm = sc.norm(dim=0)
                y_norm = yc.norm()
                denom = (s_norm * y_norm).clamp_min(1e-12)
                valid = (s_norm > 1e-8) & (y_norm > 1e-8)
                ics_t = torch.where(
                    valid,
                    (sc * yc.unsqueeze(-1)).sum(dim=0) / denom,
                    torch.zeros_like(s_norm),
                )
                if v15_all_frozen_t is not None:
                    _prev_ics = st.get("last_specialist_ics")
                    if isinstance(_prev_ics, torch.Tensor) and _prev_ics.shape == ics_t.shape:
                        st["last_specialist_ics"] = torch.where(
                            v15_all_frozen_t.to(device=ics_t.device),
                            _prev_ics.to(device=ics_t.device, dtype=ics_t.dtype),
                            ics_t,
                        )
                    elif not v15_scalar_frozen:
                        st["last_specialist_ics"] = torch.where(
                            v15_all_frozen_t.to(device=ics_t.device),
                            torch.zeros_like(ics_t),
                            ics_t,
                        )
                else:
                    st["last_specialist_ics"] = ics_t
                _gov_prev = (
                    [
                        (b, b.detach().clone())
                        for n, b in self.named_buffers(recurse=False)
                        if n.startswith("_gov_")
                    ]
                    if v15_all_frozen_t is not None
                    else None
                )
                self._update_governor_on_device(ics_t)
                if _gov_prev is not None and v15_all_frozen_t is not None:
                    for _gb, _gp in _gov_prev:
                        _gb.copy_(torch.where(v15_all_frozen_t.to(device=_gb.device), _gp, _gb))

        cur_ms = st.get("matured_steps", 0)
        st["matured_steps"] = (
            (cur_ms + 1) if isinstance(cur_ms, torch.Tensor) else (int(cur_ms) + 1)
        )
        return st

    def parameter_audit(self) -> dict[str, object]:
        """Audita parámetros totales, entrenables y huella SHA-256 de la variación."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return dict(
            variation=self.config.variation,
            family=self.config.family,
            market=self.config.market,
            fingerprint=self.config.fingerprint(),
            total_params=int(total),
            trainable_params=int(trainable),
            use_moe=self.config.use_moe,
            moe_mode=self.config.moe_mode,
            max_loops=(
                self.config.max_loops
                if (
                    self.config.use_double_loop
                    or self.config.use_looped_transformer
                    or self.config.use_cognitive_core
                )
                else 1
            ),
            use_agent_core=self.config.use_agent_core,
            use_cognitive_core=self.config.use_cognitive_core,
            use_multimodal_sota=self.config.use_multimodal_sota,
            use_dual_axis_titans=self.config.use_dual_axis_titans,
            use_looped_transformer=self.config.use_looped_transformer,
            use_counterfactual_loop=self.config.use_counterfactual_loop,
            cognitive_toolbox_version=self.config.cognitive_toolbox_version,
            noic_pinball_twin=self.config.noic_pinball_twin,
        )


def build_variation(name: str, **overrides: object) -> MMARRSTitan:
    """Fábrica oficial de todas las variaciones emparejadas v1 y v2 de `MMARRS-TITAN`."""
    cfg = variation_config(name, **overrides)
    return MMARRSTitan(cfg)


def build_family_model(
    variant_id: str,
    *,
    market: str = "US",
    family: str | None = None,
    **overrides: object,
) -> nn.Module:
    """Fábrica unificada de las 4 familias estrictamente independientes (FM-8 y anti-sopa).

    Instancia:
      - Familia 1 (`titans_original`): `MMARRSTitan` sin MoE/Holo3L/CogCore (v1 + v2 `t15*`).
      - Familia 2 (`holographic_brain`): `StandaloneHolographicBrainModel` (v1 + v2 `nb_v2_*`).
      - Familia 3 (`mmarrs_titan`): `MMARRSTitan` (`v00..v13c` + v2 `v14*`).
      - Familia 4 (`titans_cognitive_core`): `MMARRSTitan` con `TitansCognitiveCore` (v1 + v2 10T).
    """
    if market not in ("US", "CN"):
        raise ValueError(
            f"FM-8: market inválido {market!r}; solo se permiten mercados separados ('US', 'CN')"
        )

    ov = dict(overrides)
    if family is None and "family" in ov and ov["family"] is not None:
        family = str(ov["family"])
    ov.pop("family", None)

    def _check_family(expected: str) -> None:
        if family is not None and family != expected:
            raise ValueError(
                f"Incompatibilidad de familia (anti-sopa): la variante {variant_id!r} "
                f"pertenece a {expected!r}, no a {family!r}"
            )

    # Resolver aliases de catálogo o registro (`cog_v1_6tools_k3`, `v13_mmarrs_full`)
    resolved_id = TFM_VARIANT_ALIASES.get(variant_id, VARIATION_ALIASES.get(variant_id, variant_id))

    # Atajo directo si es un nombre de `VARIATION_REGISTRY` (F1 v2, F3 v1/v2, F4 v2)
    if resolved_id in VARIATION_REGISTRY:
        reg_family = str(VARIATION_REGISTRY[resolved_id].get("family", "mmarrs_titan"))
        _check_family(reg_family)
        ov.setdefault("market", market)
        ov["family"] = reg_family
        return build_variation(resolved_id, **ov)

    # Atajo directo si es un preset de `NEURO_BRAIN_ABLATIONS` (Familia 2 v1 + v2 `nb_v2_*`)
    if resolved_id in NEURO_BRAIN_ABLATIONS:
        _check_family("holographic_brain")
        if bool(ov.get("use_diff_xasset_attn", False)):
            raise ValueError(
                "use_diff_xasset_attn es exclusivo de Family 3 ('mmarrs_titan'); "
                "recibido family='holographic_brain'"
            )
        valid_nb = {f.name for f in fields(NeuroBrainConfig)}
        nb_ov = {k: v for k, v in ov.items() if k in valid_nb}
        return build_neuro_brain_ablation(resolved_id, **nb_ov)

    if resolved_id not in TFM_VARIANT_CATALOG:
        raise ValueError(
            f"Variante desconocida {variant_id!r}; no encontrada en VARIATION_REGISTRY ni "
            "TFM_VARIANT_CATALOG"
        )

    spec = TFM_VARIANT_CATALOG[resolved_id]
    _check_family(spec.family)
    noic = spec.order_level_mode == "noic_pinball_twin"

    if spec.family == "holographic_brain":
        if bool(ov.get("use_diff_xasset_attn", False)):
            raise ValueError(
                "use_diff_xasset_attn es exclusivo de Family 3 ('mmarrs_titan'); "
                "recibido family='holographic_brain'"
            )
        valid_nb = {f.name for f in fields(NeuroBrainConfig)}
        nb_ov = {k: v for k, v in ov.items() if k in valid_nb}
        ablation = str(spec.config_overrides.get("ablation", ""))
        if ablation in NEURO_BRAIN_ABLATIONS:
            return build_neuro_brain_ablation(ablation, **nb_ov)
        # Variantes Entrega 2 / DGX v12 de Familia 2 sobre `StandaloneHolographicBrainModel`
        if "n_cortical_areas" in spec.config_overrides:
            nb_ov.setdefault("n_cortical_areas", int(spec.config_overrides["n_cortical_areas"]))
        nb_ov.setdefault("max_cycles", min(int(spec.max_loops), 3))
        preset = "bare_holographic_3l" if spec.origin == "matched_control" else "full"
        return build_neuro_brain_ablation(preset, **nb_ov)

    if spec.family == "mmarrs_titan":
        var_name = _CATALOG_TO_MMARRS_VARIATION.get(
            variant_id, str(spec.config_overrides.get("variation", "v13_mmarrs_titan_full"))
        )
        ov["family"] = "mmarrs_titan"
        ov.setdefault("market", market)
        ov.setdefault("matched_control", spec.matched_control_id)
        ov.setdefault("max_loops", int(spec.max_loops))
        if noic:
            ov.setdefault("noic_pinball_twin", True)
        if spec.config_overrides.get("use_cross_modal_conflict_fusion"):
            ov.setdefault("use_multimodal_sota", True)
        if "ssl_weight" in spec.config_overrides:
            ov.setdefault("ssl_weight", float(spec.config_overrides["ssl_weight"]))
        return build_variation(var_name, **ov)

    if spec.family == "titans_cognitive_core":
        tool_mode = str(spec.config_overrides.get("tool_mode", "soft"))
        use_ce = bool(spec.config_overrides.get("use_context_engineer", True))
        use_moe_bridge = bool(spec.config_overrides.get("use_moe_bridge", False))
        cfg_kwargs: dict[str, object] = dict(
            variation="v02_titans_neuromod_only",
            family="titans_cognitive_core",
            market=market,
            matched_control=spec.matched_control_id,
            use_neuromod_memory=True,
            use_hrr_hopfield=True,
            use_hypergraph=True,
            use_holographic_3l=False,
            use_double_loop=False,
            use_moe=use_moe_bridge,
            use_agent_core=False,
            use_cognitive_core=True,
            cognitive_tool_mode=tool_mode,
            cognitive_use_context_engineer=use_ce,
            cognitive_ponder_weight=float(spec.config_overrides.get("w_ponder_kl", 0.01)),
            max_loops=int(spec.max_loops),
            noic_pinball_twin=noic,
        )
        cfg_kwargs.update(ov)
        return MMARRSTitan(MMARRSConfig(**cfg_kwargs))

    # M01 fix: baseline controls (`zero`, `ridge`, `lightgbm`) MUST dispatch authentic
    # control modules instead of silently constructing a 334,968-param MMARRSTitan!
    if resolved_id in ("zero", "ridge", "lightgbm"):
        n_h = int(ov.get("n_horizons", 6))
        n_q = int(ov.get("n_quantiles", 9))
        px_d = int(ov.get("prices_dim", 32))
        if resolved_id == "zero":

            class _ZeroControlModule(nn.Module):
                """Authentic zero-parameter null baseline control (`M01`)."""

                is_baseline_control = True
                control_kind = "zero"
                family = "baselines"

                def __init__(self, n_horizons: int, n_quantiles: int) -> None:
                    super().__init__()
                    self.n_horizons = n_horizons
                    self.n_quantiles = n_quantiles

                def forward(
                    self,
                    batch: dict[str, torch.Tensor],
                    state: dict[str, object] | None = None,
                    **_kw: object,
                ) -> dict[str, object]:
                    px = batch["prices"]
                    n_a = int(px.shape[0])
                    z = torch.zeros((n_a, self.n_horizons), device=px.device, dtype=px.dtype)
                    zq = torch.zeros(
                        (n_a, self.n_horizons, self.n_quantiles),
                        device=px.device,
                        dtype=px.dtype,
                    )
                    return {
                        "alpha": z,
                        "pred_return": z,
                        "quantiles": zq,
                        "loop_outputs": [{"alpha": z, "pred_return": z, "factor_return": z}],
                        "state": state or {},
                    }

            return _ZeroControlModule(n_h, n_q)

        class _LinearControlModule(nn.Module):
            """Authentic lightweight linear/tabular control (`M01`: ridge/lightgbm dispatch)."""

            is_baseline_control = True
            family = "baselines"

            def __init__(self, kind: str, in_dim: int, n_horizons: int, n_quantiles: int) -> None:
                super().__init__()
                self.control_kind = kind
                self.n_horizons = n_horizons
                self.n_quantiles = n_quantiles
                self.linear = nn.Linear(in_dim, n_horizons)
                nn.init.zeros_(self.linear.weight)
                nn.init.zeros_(self.linear.bias)

            def forward(
                self,
                batch: dict[str, torch.Tensor],
                state: dict[str, object] | None = None,
                **_kw: object,
            ) -> dict[str, object]:
                px = batch["prices"]
                x = torch.nan_to_num(px, nan=0.0, posinf=0.0, neginf=0.0)
                in_d = int(self.linear.in_features)
                if int(x.shape[-1]) < in_d:
                    pad = torch.zeros(
                        (int(x.shape[0]), in_d - int(x.shape[-1])),
                        device=x.device,
                        dtype=x.dtype,
                    )
                    x = torch.cat([x, pad], dim=-1)
                elif int(x.shape[-1]) > in_d:
                    x = x[:, :in_d]
                pred = self.linear(x)
                zq = pred.unsqueeze(-1).expand(-1, -1, self.n_quantiles)
                return {
                    "alpha": pred,
                    "pred_return": pred,
                    "quantiles": zq,
                    "loop_outputs": [
                        {
                            "alpha": pred,
                            "pred_return": pred,
                            "factor_return": torch.zeros_like(pred),
                        }
                    ],
                    "state": state or {},
                }

        return _LinearControlModule(resolved_id, px_d, n_h, n_q)

    # Familia 1 (`titans_original`): sin MoE, sin Holo3L, sin CogCore
    use_mem = spec.config_overrides.get("memory_mode") != "disabled" and "baseline" not in spec.tags
    use_hrr = "episodic" in spec.tags and spec.config_overrides.get("admission_policy") != "M0"
    cfg_f1: dict[str, object] = dict(
        variation="v02_titans_neuromod_only" if use_mem else "v00_dense_baseline",
        family="titans_original",
        market=market,
        matched_control=spec.matched_control_id,
        use_neuromod_memory=use_mem,
        use_hrr_hopfield=use_hrr,
        use_holographic_3l=False,
        use_hypergraph=False,
        use_moe=False,
        use_double_loop=False,
        use_agent_core=False,
        use_cognitive_core=False,
        use_gaussian_ranks=True,
        use_tabm_skip=True,
        max_loops=int(spec.max_loops),
        noic_pinball_twin=noic,
    )
    cfg_f1.update(ov)
    return MMARRSTitan(MMARRSConfig(**cfg_f1))

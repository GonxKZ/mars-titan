"""V15 5-Family Model Adapter Registry & Factory (`F1`–`F5` x `dataset_1926` / `dataset_2000`).

Provides the complete additive-first wrapper, registry, factory, and checkpoint serialization
contract uniting all 5 MARS-TITAN model families across both historical century (`dataset_1926`)
and modern multi-market (`dataset_2000`) eras without modifying a single existing V14 training
script or model file:

- ``F1``: Titans / LMM fast-weight memory family (``titans_original`` / ``F1_apex_synthesis`` /
  ``TitansMAC`` / ``MMARRSTitan``, evolutionary variant ``3MEM_M8_apex_synthesis``).
- ``F2``: Holonic / Complex-Phase & Temporal Sequence family (``holographic_brain`` /
  ``F2_holonic_apex`` / ``StandaloneHolographicBrainModel`` / ``PatchTSTSOTA`` /
  ``MambaStockSOTA``, ``preserve_phase_norm=True``).
- ``F3``: MoE / Temporal-Spatial Cross-Asset family (``mmarrs_titan`` / ``F3_apex_synthesis`` /
  ``MMARRSTitan`` / ``MarsTitanScalableMoELoopNet``, variants ``V12.5`` / ``V12.6`` / ``V12.7``).
- ``F4``: Cognitive Router / GNN / Cross-Asset Tool-Routing family (``titans_cognitive_core`` /
  ``F4_apex_synthesis`` / ``F4_arsenal32`` / ``TitansCognitiveCore``, ``agc_mode="exclude_f4"``).
- ``F5``: World-Model / RL-Hybrid / Agentic Apex family (``f5_apex_agentic`` /
  ``F5_apex_synthesis`` / ``MarsTitanF5ApexAgentic``, ``agc_mode="exclude_f4"``).

Every wrapped model attaches ``DatasetEraAdapter`` + ``DualSSABridge`` + ``UnifiedHorizonHead``
additively around any backbone with:
- ``enabled=False => 0.000e+00`` bit-exact identity (outputs, hidden state, RNG untouched).
- Single-Zero ``W_out=0`` initialization => ``0.000e+00`` initial residual perturbation.
- Fail-closed checkpoint metadata verification (``v15_schema_version``, ``family_id``,
  ``dataset_era``, ``mode`` — strictly blocking Mode B checkpoints from loading into Mode A!).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections import OrderedDict, deque
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dataclass_fields
from dataclasses import replace as dc_replace
from enum import Enum
from types import (
    BuiltinFunctionType,
    BuiltinMethodType,
    FunctionType,
    MappingProxyType,
    MethodType,
    ModuleType,
)
from typing import Any

import torch
from torch import Tensor, nn

from mars_titan.v15.families.dataset_era_adapter import (
    CANONICAL_MODALITY_STREAMS,
    ERA_ABSENT_FLAG,
    INTRADAY_STREAM_IDX,
    V15_FAMILIES_SCHEMA_VERSION,
    DataMode,
    DatasetEra,
    DatasetEraAdapter,
    DatasetEraAdapterConfig,
    MarketId,
    TypedEraBatch,
    _assert_float_ieee_tensor,
    _assert_int_tensor,
    _assert_no_autocast_active,
    _is_cuda_capturing,
    _record_or_raise_device_flag,
    columns_have_invariant_identity,
    infer_era_presence_and_reason,
    parse_data_mode,
    parse_dataset_era,
)
from mars_titan.v15.families.dual_ssa_bridge import (
    DualSSABridge,
    DualSSABridgeConfig,
    DualSSATrace,
)
from mars_titan.v15.families.unified_horizon_head import (
    EPS_RUIN_DEFAULT,
    NUM_CANONICAL_HORIZONS,
    SUPPORTED_HORIZON_COUNTS,
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
    UnifiedHorizonOutput,
    fp64_safe_rmsnorm,
)
from mars_titan.v15.kernels.ssa_cross_sectional import CausalLeadLagRingBuffer

# ---------------------------------------------------------------------------
# Canonical 5-Family Specifications Grounded in Existing src/mars_titan/
# ---------------------------------------------------------------------------

CANONICAL_FAMILY_IDS: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")


@dataclass(frozen=True, slots=True)
class FamilySpec:
    """Immutable architecture & adapter specification for one of the 5 core V15 families."""

    family_id: str
    display_name: str
    v14_family_name: str
    champion_id: str
    backbone_classes: tuple[str, ...]
    evolutionary_variants: tuple[str, ...]
    aliases: tuple[str, ...]
    agc_mode: str
    default_hidden_dim: int
    default_n_heads: int
    default_n_kv_heads: int
    use_temporal_ssa: bool
    use_cross_sectional_ssa: bool
    preserve_phase_norm: bool
    requires_maturity_memory_queue: bool
    reset_fast_memory_on_transfer: bool
    supported_eras: tuple[DatasetEra, ...] = (DatasetEra.DATASET_1926, DatasetEra.DATASET_2000)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "display_name": self.display_name,
            "v14_family_name": self.v14_family_name,
            "champion_id": self.champion_id,
            "backbone_classes": list(self.backbone_classes),
            "evolutionary_variants": list(self.evolutionary_variants),
            "agc_mode": self.agc_mode,
            "preserve_phase_norm": self.preserve_phase_norm,
            "requires_maturity_memory_queue": self.requires_maturity_memory_queue,
            "supported_eras": [era.value for era in self.supported_eras],
        }


FAMILY_REGISTRY: dict[str, FamilySpec] = {
    "F1": FamilySpec(
        family_id="F1",
        display_name="F1 Titans / LMM Fast-Weight Memory",
        v14_family_name="titans_original",
        champion_id="F1_apex_synthesis",
        backbone_classes=("TitansMAC", "MMARRSTitan", "MarsTitan3Mem"),
        evolutionary_variants=("F1_super_champ", "3MEM_M8_apex_synthesis", "3MEM_M7_crown"),
        aliases=(
            "f1",
            "f1_apex_synthesis",
            "f1_super_champ",
            "titans_original",
            "titans",
            "titans_lmm",
            "mars_titan_3mem",
            "3mem_m8",
            "3mem_m8_apex_synthesis",
        ),
        agc_mode="all",
        default_hidden_dim=128,
        default_n_heads=4,
        default_n_kv_heads=2,
        use_temporal_ssa=True,
        use_cross_sectional_ssa=True,
        preserve_phase_norm=False,
        requires_maturity_memory_queue=True,
        reset_fast_memory_on_transfer=True,
    ),
    "F2": FamilySpec(
        family_id="F2",
        display_name="F2 Holonic Phase Tower / PatchTST-Mamba Temporal",
        v14_family_name="holographic_brain",
        champion_id="F2_holonic_apex",
        backbone_classes=("StandaloneHolographicBrainModel", "PatchTSTSOTA", "MambaStockSOTA"),
        evolutionary_variants=("F2_super_champ", "F2_holonic_multiscale", "F2_apex_synthesis"),
        aliases=(
            "f2",
            "f2_holonic_apex",
            "f2_apex_synthesis",
            "f2_super_champ",
            "f2_holonic_multiscale",
            "holographic_brain",
            "holonic",
            "patchtst_mamba",
        ),
        agc_mode="all",
        default_hidden_dim=128,
        default_n_heads=4,
        default_n_kv_heads=2,
        use_temporal_ssa=True,
        use_cross_sectional_ssa=True,
        preserve_phase_norm=True,
        requires_maturity_memory_queue=False,
        reset_fast_memory_on_transfer=False,
    ),
    "F3": FamilySpec(
        family_id="F3",
        display_name="F3 MoE / Temporal-Spatial Cross-Asset Loops",
        v14_family_name="mmarrs_titan",
        champion_id="F3_apex_synthesis",
        backbone_classes=("MMARRSTitan", "MarsTitanScalableMoELoopNet"),
        evolutionary_variants=("F3_super_champ", "V12.5", "V12.6", "V12.7"),
        aliases=(
            "f3",
            "f3_apex_synthesis",
            "f3_super_champ",
            "mmarrs_titan",
            "moe_temporal_spatial",
            "v12.5",
            "v12.6",
            "v12.7",
        ),
        agc_mode="all",
        default_hidden_dim=128,
        default_n_heads=4,
        default_n_kv_heads=2,
        use_temporal_ssa=True,
        use_cross_sectional_ssa=True,
        preserve_phase_norm=False,
        requires_maturity_memory_queue=False,
        reset_fast_memory_on_transfer=False,
    ),
    "F4": FamilySpec(
        family_id="F4",
        display_name="F4 Cognitive Tool Router / GNN Cross-Asset",
        v14_family_name="titans_cognitive_core",
        champion_id="F4_apex_synthesis",
        backbone_classes=("TitansCognitiveCore",),
        evolutionary_variants=("F4_super_champ", "F4_arsenal32"),
        aliases=(
            "f4",
            "f4_apex_synthesis",
            "f4_super_champ",
            "f4_arsenal32",
            "titans_cognitive_core",
            "cognitive_core",
            "gnn_cross_asset",
        ),
        agc_mode="exclude_f4",
        default_hidden_dim=128,
        default_n_heads=4,
        default_n_kv_heads=2,
        use_temporal_ssa=True,
        use_cross_sectional_ssa=True,
        preserve_phase_norm=False,
        requires_maturity_memory_queue=False,
        reset_fast_memory_on_transfer=False,
    ),
    "F5": FamilySpec(
        family_id="F5",
        display_name="F5 World-Model / RL-Hybrid / Agentic Apex",
        v14_family_name="f5_apex_agentic",
        champion_id="F5_apex_synthesis",
        backbone_classes=("MarsTitanF5ApexAgentic", "MarsTitanOmni5FamilyApex"),
        evolutionary_variants=(
            "F5_super_champ",
            "F5_apex_ultimate_sota",
            "F5_apex_noise_disentangled",
            "OMNI_5FAM_APEX",
        ),
        aliases=(
            "f5",
            "f5_apex_synthesis",
            "f5_super_champ",
            "f5_apex_agentic",
            "f5_apex_ultimate_sota",
            "world_model_rl_hybrid",
            "omni_5fam_apex",
        ),
        agc_mode="exclude_f4",
        default_hidden_dim=128,
        default_n_heads=4,
        default_n_kv_heads=2,
        use_temporal_ssa=True,
        use_cross_sectional_ssa=True,
        preserve_phase_norm=False,
        requires_maturity_memory_queue=True,
        reset_fast_memory_on_transfer=True,
    ),
}

_FAMILY_ALIAS_INDEX: dict[str, str] = {}
for _fid, _spec in FAMILY_REGISTRY.items():
    _FAMILY_ALIAS_INDEX[_fid.lower()] = _fid
    for _alias in _spec.aliases:
        _FAMILY_ALIAS_INDEX[_alias.lower()] = _fid
# Canonical 5-family meta-ensemble aliases (resolved to F5 trunk; F6 remains strictly rejected).
_FAMILY_ALIAS_INDEX["apex_agentic"] = "F5"
_FAMILY_ALIAS_INDEX["omni_5fam"] = "F5"
_FAMILY_ALIAS_INDEX["omni_5fam_apex"] = "F5"
_FAMILY_ALIAS_INDEX["mars_titan_omni_5fam_apex"] = "F5"


def resolve_family_id(family: str) -> str:
    """Resolve any canonical family code or V14 alias into ``'F1'..'F5'`` fail-closed."""
    key = str(family).strip().lower()
    if key not in _FAMILY_ALIAS_INDEX:
        raise ValueError(
            f"Unknown family identifier {family!r}; expected one of {CANONICAL_FAMILY_IDS} "
            "or a registered V14 alias"
        )
    return _FAMILY_ALIAS_INDEX[key]


def get_family_spec(family: str) -> FamilySpec:
    """Return the immutable ``FamilySpec`` for any canonical family ID or alias."""
    return FAMILY_REGISTRY[resolve_family_id(family)]


def list_family_dataset_matrix() -> list[tuple[str, DatasetEra]]:
    """Return the canonical ``5 families x 2 datasets = 10`` matrix configurations."""
    return [
        (fid, era)
        for fid in CANONICAL_FAMILY_IDS
        for era in (DatasetEra.DATASET_1926, DatasetEra.DATASET_2000)
    ]


# ---------------------------------------------------------------------------
# Family-Faithful Standalone Reference Backbones (Zero-Stub, Causal & FM-8 Safe)
# ---------------------------------------------------------------------------


class _FamilyReferenceBackbone(nn.Module):
    """Lightweight deterministic family-faithful reference backbone for CPU tests & E2E pipelines.

    Strictly causal along ``T`` and strictly point-wise along ``N`` (zero unauthorized cross-market
    mixing across assets!) with overflow-safe FP64 RMSNorm input conditioning.
    """

    def __init__(
        self,
        *,
        family_id: str,
        feature_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.family_id = resolve_family_id(family_id)
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)

        self.in_norm_w = nn.Parameter(torch.ones(self.feature_dim, dtype=torch.float32))
        self.in_proj = nn.Linear(self.feature_dim, self.hidden_dim, dtype=torch.float32)

        if self.family_id == "F1":
            # Fast-weight gated surprise residual (Titans / LMM style)
            self.mem_gate = nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)
            self.mem_val = nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)
        elif self.family_id == "F2":
            # Causal depthwise temporal filter + unitary-like phase rotation gate (Holonic / Mamba)
            self.causal_conv = nn.Conv1d(
                self.hidden_dim, self.hidden_dim, kernel_size=3, groups=self.hidden_dim, padding=0
            )
            self.phase_angle: nn.Linear | None = (
                nn.Linear(self.hidden_dim, self.hidden_dim // 2, dtype=torch.float32)
                if self.hidden_dim >= 2
                else None
            )
        elif self.family_id == "F3":
            # Sparse 4-expert gated MoE block (MMARRS-TITAN / V12.5 style)
            self.n_experts = 4
            self.moe_router = nn.Linear(self.hidden_dim, self.n_experts, dtype=torch.float32)
            self.experts = nn.ModuleList(
                [
                    nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)
                    for _ in range(self.n_experts)
                ]
            )
        elif self.family_id == "F4":
            # Cognitive tool router with `router_` named parameter for `agc_mode="exclude_f4"`
            self.n_tools = 4
            self.router_tool_gate = nn.Linear(self.hidden_dim, self.n_tools, dtype=torch.float32)
            self.tool_bank = nn.ModuleList(
                [
                    nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)
                    for _ in range(self.n_tools)
                ]
            )
        elif self.family_id == "F5":
            # Pre-TTC regime-gated world-model transition block (F5 Agentic Apex style)
            self.router_pre_ttc_gate = nn.Linear(self.hidden_dim, 1, dtype=torch.float32)
            self.world_step = nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)
            self.critic_proj = nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)

        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)

    def forward(self, features: Tensor | Mapping[str, Tensor]) -> dict[str, Tensor]:
        x_raw = features["features"] if isinstance(features, Mapping) else features
        orig_dtype = x_raw.dtype
        x_norm = fp64_safe_rmsnorm(x_raw, self.in_norm_w).to(dtype=torch.float32)
        h = torch.tanh(self.in_proj(x_norm))

        if self.family_id == "F1":
            gate = torch.sigmoid(self.mem_gate(h))
            h = h + gate * torch.tanh(self.mem_val(h))
        elif self.family_id == "F2":
            # Strict causal left-padding along temporal axis (if rank >= 3)
            if h.numel() == 0:
                h_conv = h
            elif h.ndim == 4:
                b, t, n, d = h.shape
                # (B, T, N, D) -> (B*N, D, T)
                h_seq = h.permute(0, 2, 3, 1).contiguous().view(b * n, d, t)
                h_pad = nn.functional.pad(h_seq, (2, 0))
                h_conv = self.causal_conv(h_pad).view(b, n, d, t).permute(0, 3, 1, 2).contiguous()
            elif h.ndim == 3:
                t, n, d = h.shape
                h_seq = h.permute(1, 2, 0).contiguous()
                h_pad = nn.functional.pad(h_seq, (2, 0))
                h_conv = self.causal_conv(h_pad).permute(2, 0, 1).contiguous()
            else:
                h_conv = h
            # Exact orthogonal 2D planar phase rotation preserving norm (identity on D == 1)
            if self.phase_angle is None:
                h = h_conv
            else:
                half = self.hidden_dim // 2
                theta = self.phase_angle(h_conv)
                cos_t = torch.cos(theta)
                sin_t = torch.sin(theta)
                h_re = h_conv[..., :half]
                h_im = h_conv[..., half : 2 * half]
                rot_re = h_re * cos_t - h_im * sin_t
                rot_im = h_re * sin_t + h_im * cos_t
                if self.hidden_dim % 2 == 1:
                    h = torch.cat([rot_re, rot_im, h_conv[..., -1:]], dim=-1)
                else:
                    h = torch.cat([rot_re, rot_im], dim=-1)
        elif self.family_id == "F3":
            probs = torch.softmax(self.moe_router(h), dim=-1)
            exp_stack = torch.stack(
                [torch.nn.functional.silu(ex(h)) for ex in self.experts], dim=-2
            )
            h = h + (probs.unsqueeze(-1) * exp_stack).sum(dim=-2)
        elif self.family_id == "F4":
            weights = torch.softmax(self.router_tool_gate(h), dim=-1)
            tool_stack = torch.stack([torch.tanh(tl(h)) for tl in self.tool_bank], dim=-2)
            h = h + (weights.unsqueeze(-1) * tool_stack).sum(dim=-2)
        elif self.family_id == "F5":
            ttc_gate = torch.sigmoid(self.router_pre_ttc_gate(h))
            h = (
                h
                + ttc_gate * torch.tanh(self.world_step(h))
                + (1.0 - ttc_gate) * torch.tanh(self.critic_proj(h))
            )

        final_hidden = self.out_proj(h).to(dtype=orig_dtype)
        return {"final_hidden": final_hidden}


def build_reference_backbone(
    family_id: str,
    *,
    feature_dim: int,
    hidden_dim: int = 128,
    seed: int | None = None,
) -> nn.Module:
    """Build a clean, deterministic, family-faithful reference backbone for ``F1``–``F5``."""
    fid = resolve_family_id(family_id)
    if seed is not None:
        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork_devices):
            # Seed ONLY the forked CPU default_generator (NEVER global torch.manual_seed which
            # mutates CUDA generator state!)
            torch.default_generator.manual_seed(int(seed))
            return _FamilyReferenceBackbone(
                family_id=fid, feature_dim=feature_dim, hidden_dim=hidden_dim
            )
    return _FamilyReferenceBackbone(family_id=fid, feature_dim=feature_dim, hidden_dim=hidden_dim)


# ---------------------------------------------------------------------------
# Additive-First V15FamilyAdapterWrapper
# ---------------------------------------------------------------------------


def _lift_tensor_to_4d(x: Tensor) -> tuple[Tensor, int]:
    """Lift a rank-2 ``(N, C)``, rank-3 ``(T, N, C)``, or rank-4 ``(B, T, N, C)`` tensor to 4D."""
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0), 2
    if x.ndim == 3:
        return x.unsqueeze(0), 3
    if x.ndim == 4:
        return x, 4
    raise ValueError(f"Expected tensor of rank 2, 3, or 4; got shape {tuple(x.shape)}")


def _restore_tensor_rank(x_4d: Tensor, orig_ndim: int) -> Tensor:
    """Restore rank-4 ``(B, T, N, C)`` tensor back to original rank 2, 3, or 4."""
    if orig_ndim == 2:
        return x_4d.squeeze(0).squeeze(0)
    if orig_ndim == 3:
        return x_4d.squeeze(0)
    return x_4d


def _unpack_backbone_output(
    backbone_out: Any,
    hidden_dim: int,
) -> tuple[Tensor, tuple[Any, ...], Any]:
    """Extract ``(hidden, aux_outputs, native_state)`` from Tensor, Mapping, or tuple/list.

    Supports every real V14/V15 family interface:
    - Raw ``Tensor[..., D]``
    - ``Mapping`` with ``final_hidden`` / ``h_agentic`` / ``h_clean`` / ``hidden`` / ``latent``
      (``MMARRSTitan``, ``StandaloneHolographicBrainModel``, ``MarsTitanF5ApexAgentic``)
    - 2-tuple ``(output, MACState)`` (``TitansMAC``)
    - 3-tuple ``(final_hidden, step_hiddens, diag)`` (``TitansCognitiveCore``)
    """
    if isinstance(backbone_out, Tensor):
        if backbone_out.ndim < 2 or int(backbone_out.shape[-1]) != hidden_dim:
            raise ValueError(
                f"Backbone tensor shape {tuple(backbone_out.shape)} incompatible with "
                f"hidden_dim={hidden_dim}"
            )
        return backbone_out, (), None

    if isinstance(backbone_out, Mapping):
        for key in ("final_hidden", "h_agentic", "h_clean", "hidden", "latent"):
            cand = backbone_out.get(key)
            if isinstance(cand, Tensor) and cand.ndim >= 2 and int(cand.shape[-1]) == hidden_dim:
                return cand, (), backbone_out.get("state")
        raise KeyError(
            f"Backbone mapping output lacks a hidden tensor with dim={hidden_dim}; "
            f"keys={sorted(backbone_out.keys())}"
        )

    if isinstance(backbone_out, (tuple, list)):
        if len(backbone_out) == 0:
            raise ValueError("Backbone returned an empty tuple/list")
        first = backbone_out[0]
        tail = tuple(backbone_out[1:])
        if isinstance(first, Tensor) and first.ndim >= 2 and int(first.shape[-1]) == hidden_dim:
            # Preserve MACState (2-tuple) or opaque state object cleanly alongside aux tuple
            native_state: Any = None
            if len(tail) == 1 and not isinstance(tail[0], (Tensor, list, dict)):
                native_state = tail[0]
            elif len(tail) >= 1 and not isinstance(tail[0], (Tensor, list, dict, tuple)):
                native_state = tail[0]
            return first, tail, native_state
        if isinstance(first, Mapping):
            h, sub_aux, state = _unpack_backbone_output(first, hidden_dim)
            return h, (*sub_aux, *tail), state
        raise ValueError(
            f"Backbone tuple/list first element {type(first).__name__} does not contain a "
            f"hidden tensor with dim={hidden_dim}"
        )

    raise TypeError(
        f"Unsupported backbone output type {type(backbone_out).__name__}; "
        "expected Tensor, Mapping, or tuple/list"
    )


def _extract_backbone_hidden(backbone_out: Any, hidden_dim: int) -> Tensor:
    """Extract the hidden state tensor from a raw ``Tensor``, ``Mapping``, or tuple/list output."""
    hidden, _, _ = _unpack_backbone_output(backbone_out, hidden_dim)
    return hidden


def _compute_semantic_config_sha256(semantic_cfg: Mapping[str, Any]) -> str:
    """Compute canonical deterministic SHA-256 hex digest of a semantic config dictionary."""
    return hashlib.sha256(
        json.dumps(semantic_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


_IGNORED_BACKBONE_ATTRS: frozenset[str] = frozenset(
    {
        "training",
        "T_destination",
        "call_super_init",
        "dump_patches",
        "requires_grad",
    }
)
_IGNORED_BACKBONE_ATTR_PREFIXES: tuple[str, ...] = ("_", "last_", "cached_", "running_")
_IGNORED_BACKBONE_ATTR_SUFFIXES: tuple[str, ...] = (
    "_cache",
    "_diag",
    "_stats",
    "_counter",
    "_step",
)


def _serialize_semantic_value(val: Any, *, depth: int = 0) -> tuple[bool, Any]:
    """Deterministically serialize scalar/enum/tuple/dataclass backbone hyperparameters."""
    if depth > 4:
        return False, None
    if val is None or isinstance(val, (bool, int, str)):
        return True, val
    if isinstance(val, float):
        if math.isnan(val):
            return True, "NaN"
        if math.isinf(val):
            return True, "+Inf" if val > 0 else "-Inf"
        return True, val
    if isinstance(val, Enum):
        return True, f"{type(val).__name__}.{val.name}"
    if isinstance(val, (tuple, list)):
        if len(val) > 64:
            return False, None
        items: list[Any] = []
        for elem in val:
            ok, enc = _serialize_semantic_value(elem, depth=depth + 1)
            if not ok:
                return False, None
            items.append(enc)
        return True, items
    if is_dataclass(val) and not isinstance(val, type):
        out_dc: dict[str, Any] = {}
        for f in dataclass_fields(val):
            if f.name.startswith("_"):
                continue
            ok, enc = _serialize_semantic_value(getattr(val, f.name), depth=depth + 1)
            if ok:
                out_dc[f.name] = enc
        return True, out_dc
    if isinstance(val, Mapping):
        if len(val) > 64:
            return False, None
        out_m: dict[str, Any] = {}
        for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, (str, int)):
                return False, None
            ok, enc = _serialize_semantic_value(v, depth=depth + 1)
            if not ok:
                return False, None
            out_m[str(k)] = enc
        return True, out_m
    return False, None


def _extract_backbone_semantic_config(backbone: nn.Module) -> dict[str, Any]:
    """Extract deterministic behavior-affecting hyperparameters from any real backbone module.

    Captures class identity, ``.config`` dataclass/object fields, and public scalar/enum/tuple
    hyperparameters (e.g., ``TitansCognitiveCore.ponder_weight``, ``thinking_steps``,
    ``lipschitz_bound``, ``MACConfig``, ``MarsTitanF5Config``) while ignoring tensors,
    submodules, ``training`` mode, and private runtime caches.
    """
    modules_cfg: list[dict[str, Any]] = []
    seen_ids: dict[int, str] = {}
    for mod_name, mod in backbone.named_modules(remove_duplicate=False):
        canonical_name = mod_name or "<root>"
        mod_id = id(mod)
        shared_ref = seen_ids.get(mod_id)
        if shared_ref is None:
            seen_ids[mod_id] = canonical_name
        attrs: dict[str, Any] = {}
        cfg_obj = getattr(mod, "config", None)
        if cfg_obj is not None and not isinstance(cfg_obj, (Tensor, nn.Module)):
            ok_cfg, enc_cfg = _serialize_semantic_value(cfg_obj, depth=0)
            if ok_cfg:
                attrs["config"] = enc_cfg
            elif hasattr(cfg_obj, "__dict__"):
                sub_cfg: dict[str, Any] = {}
                for k_c, v_c in sorted(cfg_obj.__dict__.items()):
                    if k_c.startswith("_"):
                        continue
                    ok_v, enc_v = _serialize_semantic_value(v_c, depth=1)
                    if ok_v:
                        sub_cfg[k_c] = enc_v
                if sub_cfg:
                    attrs["config"] = sub_cfg

        for attr_k, attr_v in sorted(mod.__dict__.items()):
            if attr_k in _IGNORED_BACKBONE_ATTRS or attr_k == "config":
                continue
            if attr_k.startswith(_IGNORED_BACKBONE_ATTR_PREFIXES) or attr_k.endswith(
                _IGNORED_BACKBONE_ATTR_SUFFIXES
            ):
                continue
            if isinstance(attr_v, (Tensor, nn.Module)):
                continue
            ok_a, enc_a = _serialize_semantic_value(attr_v, depth=0)
            if ok_a:
                attrs[attr_k] = enc_a

        # Preserve exact execution order AND shared-module occurrences (remove_duplicate=False)
        # so swapped or re-ordered shared children (e.g. S,T,S,T vs S,T,T,S) ALWAYS produce
        # distinct SHA-256 digests!
        entry_mod: dict[str, Any] = {
            "name": canonical_name,
            "class": f"{type(mod).__module__}.{type(mod).__qualname__}",
            "attrs": attrs,
        }
        if shared_ref is not None:
            entry_mod["shared_ref"] = shared_ref
        modules_cfg.append(entry_mod)

    return {
        "backbone_class": f"{type(backbone).__module__}.{type(backbone).__qualname__}",
        "modules": modules_cfg,
    }


def _is_asset_first_segment_tensor(
    backbone_input: Any,
    backbone: nn.Module,
    *,
    b: int,
    t: int,
    n: int,
) -> bool:
    """Detect unambiguous asset-first single-decision segment tensors ``(N, S, F)`` (TitansMAC).

    Restricted strictly to native TitansMAC/memory-segment backbones so non-MAC panel backbones
    (F2–F5) receiving equivalent rank-3 views ``(N, 1, F)`` NEVER trigger segment rank overrides.
    """
    if not isinstance(backbone_input, Tensor) or backbone_input.ndim != 3:
        return False
    is_mac_backbone = type(backbone).__name__ == "TitansMAC" or (
        hasattr(backbone, "initial_state") and hasattr(backbone, "memory")
    )
    if not is_mac_backbone:
        return False
    if b != 1 or t != 1 or int(backbone_input.shape[0]) != n:
        return False
    if n > 1:
        return True
    return True


def _has_multi_step_temporal_axis(
    tensor: Tensor | None,
    *,
    is_4d_stream: bool = False,
    allow_asset_1d: bool = False,
    n_cand: int = 1,
    allow_2d_1n: bool = False,
) -> bool:
    """Return True if an auxiliary metadata/clock tensor explicitly encodes ``T > 1`` timesteps."""
    if tensor is None:
        return False
    if is_4d_stream:
        if tensor.ndim == 4:
            return int(tensor.shape[1]) > 1
        if tensor.ndim == 3:
            return int(tensor.shape[0]) > 1
        return False
    if tensor.ndim == 3:
        return int(tensor.shape[1]) > 1
    if tensor.ndim == 2:
        if allow_asset_1d:
            return int(tensor.shape[0]) > 1
        if int(tensor.shape[0]) > 1:
            return True
        if int(tensor.shape[1]) > 1:
            # Align with dataset_era_adapter.py:345: 2D (1, N) is (T=1, N) when single-step T=1
            # is already pinned by decision_ts_ns or when segment width != N!
            return not (allow_2d_1n and int(tensor.shape[1]) == n_cand)
        return False
    if tensor.ndim == 1 and not allow_asset_1d:
        return int(tensor.shape[0]) > 1
    return False


def _is_single_decision_clock(
    decision_ts_ns: Tensor | None,
    asset_uid: Tensor | None,
    *,
    n_cand: int,
    s_cand: int | None = None,
    is_native_mac: bool = False,
    public_avail_ts_ns: Tensor | None = None,
    label_avail_ts_ns: Tensor | None = None,
    market_id: Tensor | None = None,
    instrument_type: Tensor | None = None,
    listing_epoch_id: Tensor | None = None,
    presence_flags: Tensor | None = None,
    absent_reason: Tensor | None = None,
) -> bool:
    """Return True iff all supplied clocks/metadata unambiguously encode ``(1, 1, n_cand)``."""
    if decision_ts_ns is None or asset_uid is None:
        return False
    uid_ok = (
        (asset_uid.ndim == 0 and n_cand == 1)
        or (asset_uid.ndim == 1 and int(asset_uid.shape[0]) == n_cand)
        or (asset_uid.ndim == 2 and tuple(asset_uid.shape) == (1, n_cand))
        or (asset_uid.ndim == 3 and tuple(asset_uid.shape) == (1, 1, n_cand))
    )
    if not uid_ok:
        return False
    dec_pins_t1 = (
        decision_ts_ns.ndim == 3
        and int(decision_ts_ns.shape[0]) == 1
        and int(decision_ts_ns.shape[1]) == 1
        and int(decision_ts_ns.shape[2]) in (1, n_cand)
    )
    allow_2d_1n = dec_pins_t1 or (s_cand is not None and s_cand != n_cand) or is_native_mac
    # If ANY auxiliary clock or metadata tensor explicitly carries T > 1 timesteps (e.g.
    # public_avail_ts_ns of shape (1, 2, 2)), treat the 3D input as a temporal panel (T, N, D)!
    if _has_multi_step_temporal_axis(public_avail_ts_ns, n_cand=n_cand, allow_2d_1n=allow_2d_1n):
        return False
    if label_avail_ts_ns is not None and _has_multi_step_temporal_axis(
        label_avail_ts_ns,
        is_4d_stream=(label_avail_ts_ns.ndim == 4),
        n_cand=n_cand,
        allow_2d_1n=allow_2d_1n,
    ):
        return False
    if (
        _has_multi_step_temporal_axis(market_id, allow_asset_1d=True)
        or _has_multi_step_temporal_axis(instrument_type, allow_asset_1d=True)
        or _has_multi_step_temporal_axis(listing_epoch_id, allow_asset_1d=True)
        or _has_multi_step_temporal_axis(presence_flags, is_4d_stream=True)
        or _has_multi_step_temporal_axis(absent_reason, is_4d_stream=True)
    ):
        return False
    if decision_ts_ns.ndim == 0:
        return True
    if decision_ts_ns.ndim == 1:
        return int(decision_ts_ns.shape[0]) == 1
    if decision_ts_ns.ndim == 2:
        if tuple(decision_ts_ns.shape) == (1, 1):
            return True
        # Align with dataset_era_adapter.py:345: on unambiguous MAC segment (N, S, F) where
        # s_cand != n_cand OR backbone is native TitansMAC (which ONLY takes (N, S, F)),
        # 2D (1, N) unambiguously encodes (T=1, N) single-decision clocks!
        return ((s_cand is not None and s_cand != n_cand) or is_native_mac) and tuple(
            decision_ts_ns.shape
        ) == (1, n_cand)
    if dec_pins_t1:
        return True
    return False


def _tensors_equal_exact(cand: Tensor, auth: Tensor) -> bool:
    """Compare ``cand`` vs ``auth`` with ZERO precision loss (float/int/complex safe)."""
    if cand.shape != auth.shape:
        return False
    a = cand.detach()
    b = auth.detach().to(device=a.device)
    if a.is_complex() or b.is_complex():
        if not (a.is_complex() and b.is_complex()):
            return False
        common_c = torch.result_type(a, b)
        return bool(torch.equal(a.to(dtype=common_c), b.to(dtype=common_c)))
    if (a.dtype == torch.bool) != (b.dtype == torch.bool):
        return False
    if a.dtype == b.dtype:
        return bool(torch.equal(a, b))
    if a.is_floating_point() and b.is_floating_point():
        common = torch.result_type(a, b)
        return bool(torch.equal(a.to(dtype=common), b.to(dtype=common)))
    if (not a.is_floating_point()) and (not b.is_floating_point()):
        if a.dtype == torch.uint64 or b.dtype == torch.uint64:
            return False
        return bool(torch.equal(a.to(dtype=torch.int64), b.to(dtype=torch.int64)))
    # Mixed integer vs float: NEVER cast int64 down to float32/float64 (which rounds 2^24+1 /
    # 2^53+1!). Every finite integral float64 in [-2^63, +2^63) converts EXACTLY to int64!
    if a.dtype == torch.uint64 or b.dtype == torch.uint64:
        return False
    int_t, flt_t = (b.to(torch.int64), a) if a.is_floating_point() else (a.to(torch.int64), b)
    flt_64 = flt_t.to(dtype=torch.float64)
    if not bool(torch.isfinite(flt_64).all().item()):
        return False
    if not bool(torch.equal(flt_64, torch.trunc(flt_64))):
        return False
    if not bool(
        ((flt_64 >= -9223372036854775808.0) & (flt_64 < 9223372036854775808.0)).all().item()
    ):
        return False
    return bool(torch.equal(int_t, flt_64.to(dtype=torch.int64)))


def _rebuild_mapping(orig: Mapping[Any, Any], rebuilt: dict[Any, Any]) -> Mapping[Any, Any]:
    """Preserve read-only ``MappingProxyType`` wrappers when recursively rebuilding mappings."""
    if isinstance(orig, MappingProxyType):
        return MappingProxyType(rebuilt)
    return rebuilt


_KNOWN_UNARY_ASSET_MAPPING_KEYS: frozenset[str] = frozenset(
    {
        "features",
        "prices",
        "fundamentals",
        "fundamentals_obs_mask",
        "macro",
        "macro_obs_mask",
        "news",
        "charts",
        "physics",
        "physics_v4",
        "context",
        "high_snr_context",
        "exposures",
        "rmt_loadings",
        "modality_mask",
        "modality_present",
        "modality_age",
        "asset_ids",
        "liquidity_weights",
        "w_prev",
        "adv_usd",
        "horizon_mask",
        "ne_signal",
        "ach_signal",
        "conflict_score",
    }
)

_KNOWN_SESSION_LEVEL_MAPPING_KEYS: frozenset[str] = frozenset(
    {
        "regime_vec",
        "physics_rank_cols",
    }
)

_WRAPPER_STATE_META_KEYS: frozenset[str] = frozenset(
    {
        "fm8_partition_states",
        "fm8_cutoff_states",
    }
)

_SESSION_LEVEL_STATE_KEYS: frozenset[str] = frozenset(
    {
        "last_regime_vec",
        "last_tool_loads",
        "mem_3_state",
        "last_mem_update_diag",
    }
)

# Mapping from V14 Mapping batch keys to canonical V15 modality stream indices
_V14_KEY_TO_STREAM_IDX: dict[str, int] = {
    "prices": 0,  # prices_daily
    "fundamentals": 4,  # fundamentals_pit
    "fundamentals_obs_mask": 4,  # fundamentals_pit
    "macro": 3,  # macro_pit
    "macro_obs_mask": 3,  # macro_pit
    "news": 5,  # news_events
    "charts": INTRADAY_STREAM_IDX,  # intraday_1m
}

# Mapping from V14 5-slot modality_mask column index -> canonical V15 stream index
_V14_MOD_MASK_SLOT_TO_STREAM_IDX: tuple[tuple[int, int], ...] = (
    (0, 0),  # prices -> prices_daily
    (1, 4),  # fundamentals -> fundamentals_pit
    (2, 3),  # macro -> macro_pit
    (3, 5),  # news -> news_events
    (4, INTRADAY_STREAM_IDX),  # charts -> intraday_1m
)


@dataclass(frozen=True)
class _TrackedDictStateRecord:
    """Immutable provenance record bound by SHA-256 content digest (zero tensor strong refs)."""

    entity_keys: tuple[tuple[int, int, int, int] | None, ...]
    dec_ts: tuple[int | None, ...]
    valid_parts: frozenset[int]
    partition_columns: tuple[tuple[int, tuple[int, ...]], ...] = ()
    cutoff_elig_columns: tuple[tuple[int, tuple[tuple[int, tuple[int, ...]], ...]], ...] = ()


def _tensor_raw_bytes(t: Tensor) -> bytes:
    """Extract deterministic dtype-agnostic raw bytes of a Tensor without numpy dependency."""
    t_cpu = t.detach().cpu().contiguous()
    nbytes = int(t_cpu.numel()) * int(t_cpu.element_size())
    if nbytes == 0:
        return b""
    start = int(t_cpu.storage_offset()) * int(t_cpu.element_size())
    return bytes(t_cpu.untyped_storage()[start : start + nbytes])


def _state_content_digest(
    obj: Any,
    *,
    exclude_keys: frozenset[str] = frozenset(),
) -> bytes:
    """Compute a tamper-evident SHA-256 content digest over a state dict/tree."""
    hasher = hashlib.sha256()

    def _feed(val: Any, top_level: bool = False) -> None:
        if val is None:
            hasher.update(b"N;")
            return
        if isinstance(val, bool):
            hasher.update(b"B1;" if val else b"B0;")
            return
        if isinstance(val, int):
            hasher.update(f"I:{val};".encode())
            return
        if isinstance(val, float):
            hasher.update(f"F:{val!r};".encode())
            return
        if isinstance(val, str):
            raw = val.encode("utf-8")
            hasher.update(f"S:{len(raw)}:".encode() + raw + b";")
            return
        if isinstance(val, bytes):
            hasher.update(f"Y:{len(val)}:".encode() + val + b";")
            return
        if isinstance(val, Enum):
            hasher.update(f"E:{type(val).__qualname__}:{val.value!r};".encode())
            return
        if isinstance(val, Tensor):
            raw = _tensor_raw_bytes(val)
            hasher.update(
                f"T:{str(val.dtype)}:{tuple(val.shape)}:{len(raw)}:".encode() + raw + b";"
            )
            return
        if isinstance(val, Mapping):
            keys = sorted(
                (k for k in val.keys() if not (top_level and k in exclude_keys)),
                key=lambda x: (type(x).__qualname__, str(x)),
            )
            hasher.update(f"M:{len(keys)}[".encode())
            for k in keys:
                _feed(k, top_level=False)
                _feed(val[k], top_level=False)
            hasher.update(b"];")
            return
        if isinstance(val, (tuple, list, deque)):
            tag = b"U" if isinstance(val, tuple) else (b"Q" if isinstance(val, deque) else b"L")
            hasher.update(tag + f":{len(val)}[".encode())
            for item in val:
                _feed(item, top_level=False)
            hasher.update(b"];")
            return
        if isinstance(val, (set, frozenset)):
            tag = b"F" if isinstance(val, frozenset) else b"X"
            item_digests = sorted(_state_content_digest(item) for item in val)
            hasher.update(tag + f":{len(item_digests)}[".encode())
            for d_item in item_digests:
                hasher.update(d_item)
            hasher.update(b"];")
            return
        if is_dataclass(val) and not isinstance(val, type):
            flds = dataclass_fields(val)
            hasher.update(f"D:{type(val).__qualname__}:{len(flds)}[".encode())
            for f in flds:
                _feed(f.name, top_level=False)
                _feed(getattr(val, f.name), top_level=False)
            hasher.update(b"];")
            return
        hasher.update(f"O:{type(val).__qualname__}:{id(val)};".encode())

    _feed(obj, top_level=True)
    return hasher.digest()


def _partition_market_name(part_id: int) -> str:
    """Resolve canonical market string ('US' / 'CN' / 'CRYPTO') from an FM-8 partition id."""
    mkt_code = int(part_id) // 16
    if mkt_code == int(MarketId.CN):
        return "CN"
    if mkt_code == int(MarketId.CRYPTO):
        return "CRYPTO"
    return "US"


def _apply_partition_market_tag(sub_out: Any, part_id: int) -> Any:
    """Ensure partition outputs carry their authoritative FM-8 market tag (e.g. CN 15bps cost)."""
    if not isinstance(sub_out, Mapping):
        return sub_out
    mkt_name = _partition_market_name(part_id)
    out_copy = dict(sub_out)
    if "extreme_noise_market" in out_copy:
        out_copy["extreme_noise_market"] = mkt_name
    out_copy["fm8_market_name"] = mkt_name
    return out_copy


def _sanitize_mapping_by_era_presence(
    backbone_input: Mapping[str, Any],
    typed_batch: TypedEraBatch,
    backbone: nn.Module,
) -> dict[str, Any]:
    """Zero structurally ``[ERA_ABSENT]=-1`` modalities before backbone execution across ALL (B,T).

    Computes full 8-stream canonical availability from ``infer_era_presence_and_reason`` intersected
    with ``typed_batch.presence_flags`` (so even ``num_modality_streams < 5`` enforces full era
    honesty on ``fundamentals`` / ``news`` / ``charts``!), supports ALL accepted layouts
    (``(B,T,N,...)``, ``(T,N,...)``, ``(1,1,N,...)``, ``(1,N,...)``, ``(N,...)``), and sanitizes
    ``modality_mask``, ``modality_present``, AND ``modality_age``.
    """
    b, t, n = typed_batch.shape_btn
    vm = typed_batch.valid_mask  # (B, T, N)
    inferred_pres_8, _ = infer_era_presence_and_reason(
        dataset_era=typed_batch.dataset_era,
        decision_ts_ns=typed_batch.decision_ts_ns,
        market_id=typed_batch.market_id,
        instrument_type=typed_batch.instrument_type,
        valid_mask=vm,
    )
    pres_explicit = typed_batch.presence_flags  # (B, T, N, M)
    num_m = int(pres_explicit.shape[-1])
    avail_8 = vm.unsqueeze(-1) & (inferred_pres_8 != ERA_ABSENT_FLAG)
    if num_m > 0:
        m_cmp = min(num_m, int(avail_8.shape[-1]))
        avail_8 = avail_8.clone()
        avail_8[..., :m_cmp] &= pres_explicit[..., :m_cmp] != ERA_ABSENT_FLAG

    def _align_btn_mask(val: Tensor, mask_btn: Tensor) -> Tensor | None:
        if val.ndim >= 3 and tuple(val.shape[:3]) == (b, t, n):
            return mask_btn.view(b, t, n, *([1] * (val.ndim - 3)))
        if b == 1 and val.ndim >= 2 and tuple(val.shape[:2]) == (t, n):
            return mask_btn[0].view(t, n, *([1] * (val.ndim - 2)))
        if b == 1 and t == 1 and val.ndim >= 3 and tuple(val.shape[:3]) == (1, 1, n):
            return mask_btn[0, 0].view(1, 1, n, *([1] * (val.ndim - 3)))
        if b == 1 and t == 1 and val.ndim >= 2 and tuple(val.shape[:2]) == (1, n):
            return mask_btn[0, 0].view(1, n, *([1] * (val.ndim - 2)))
        if val.ndim >= 1 and int(val.shape[0]) == n:
            return mask_btn.all(dim=(0, 1)).view(n, *([1] * (val.ndim - 1)))
        return None

    capturing = _is_cuda_capturing(avail_8.device)

    def _sanitize_5slot_tensor(mod_t: Tensor, *, is_presence_mask: bool = False) -> Tensor:
        if mod_t.ndim < 2:
            return mod_t
        spatial = tuple(mod_t.shape[:-1])
        if not (
            spatial == (b, t, n)
            or (b == 1 and spatial == (t, n))
            or (b == 1 and t == 1 and spatial in ((1, 1, n), (1, n)))
            or spatial == (n,)
        ):
            return mod_t
        # F-10: Signed-integer tri-state EraTag {-1: ERA_ABSENT, 0: STALE_PIT, +1: FRESH}
        # MUST map via (mod_t >= 0) so 0 = STALE_PIT remains ACTIVE (1.0), never erased by > 0.5!
        if is_presence_mask and mod_t.dtype in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            _record_or_raise_device_flag(
                ((mod_t < -1) | (mod_t > 1)).any(),
                "INVALID TRI-STATE EraTag modality_mask: "
                "signed integer entries must be in {-1, 0, +1}",
                check_finite=not capturing,
            )
            mod_new = (mod_t >= 0).to(dtype=torch.float32)
        elif is_presence_mask and mod_t.dtype == torch.uint8:
            # #2700 #13: validate binary uint8 modality_mask entries strictly in {0, 1}
            _record_or_raise_device_flag(
                (mod_t > 1).any(),
                "INVALID uint8 modality_mask: entries must be binary in {0, 1}",
                check_finite=not capturing,
            )
            mod_new = mod_t.to(dtype=torch.float32)
        elif is_presence_mask and mod_t.dtype in tuple(
            dt
            for nm in ("uint16", "uint32", "uint64")
            if (dt := getattr(torch, nm, None)) is not None
        ):
            raise TypeError(
                f"INVALID modality_mask dtype {mod_t.dtype}: unsigned int > uint8 is forbidden"
            )
        else:
            mod_new = mod_t.clone()
        n_slots = int(mod_new.shape[-1])
        for slot_i, stream_idx in _V14_MOD_MASK_SLOT_TO_STREAM_IDX:
            if slot_i < n_slots:
                row_ok = avail_8[..., stream_idx]
                if capturing or not bool(row_ok.all().item()):
                    if spatial == (b, t, n):
                        m_slot = row_ok
                    elif b == 1 and spatial == (t, n):
                        m_slot = row_ok[0]
                    elif b == 1 and t == 1 and spatial == (1, 1, n):
                        m_slot = row_ok[0, 0].view(1, 1, n)
                    elif b == 1 and t == 1 and spatial == (1, n):
                        m_slot = row_ok[0, 0].view(1, n)
                    else:
                        m_slot = row_ok.all(dim=(0, 1))
                    m_slot = m_slot.to(device=mod_new.device)
                    mod_new[..., slot_i] = torch.where(
                        m_slot, mod_new[..., slot_i], torch.zeros_like(mod_new[..., slot_i])
                    )
        return mod_new

    sanitized: dict[str, Any] = dict(backbone_input)
    any_era_absent_for_v14 = capturing

    for key, stream_idx in _V14_KEY_TO_STREAM_IDX.items():
        row_ok = avail_8[..., stream_idx]
        if capturing or not bool(row_ok.all().item()):
            any_era_absent_for_v14 = True
            val = sanitized.get(key)
            if isinstance(val, Tensor):
                m_exp = _align_btn_mask(val, row_ok)
                if m_exp is not None:
                    sanitized[key] = torch.where(
                        m_exp.to(device=val.device), val, torch.zeros_like(val)
                    )

    # Sanitize modality_mask, modality_present, AND modality_age across all accepted layouts!
    for mod_key in ("modality_mask", "modality_present", "modality_age"):
        mod_val = sanitized.get(mod_key)
        if isinstance(mod_val, Tensor):
            sanitized[mod_key] = _sanitize_5slot_tensor(
                mod_val,
                is_presence_mask=(mod_key in ("modality_mask", "modality_present")),
            )

    # Synthesize explicit modality_mask suppression whenever omitted on native V14 modality models
    has_mm = isinstance(sanitized.get("modality_mask"), Tensor)
    is_native_mod_bb = hasattr(backbone, "_encode_modalities") or hasattr(
        getattr(backbone, "core", None), "_encode_modalities"
    )
    if (
        not has_mm
        and is_native_mod_bb
        and any_era_absent_for_v14
        and isinstance(sanitized.get("prices"), Tensor)
    ):
        p_ref = sanitized["prices"]
        if not isinstance(p_ref, Tensor):
            raise TypeError(f"Expected prices to be torch.Tensor, got {type(p_ref).__name__}")
        mm_synth = torch.ones((*p_ref.shape[:-1], 5), device=p_ref.device, dtype=p_ref.dtype)
        sanitized["modality_mask"] = _sanitize_5slot_tensor(mm_synth, is_presence_mask=True)

    # Bind authoritative 62-bit asset_uid into native V14 F5/3MEM backbones when caller omitted
    # `asset_ids`, preventing positional weight fallback AND stamping exact UIDs into mem_3_state!
    if (
        b == 1
        and t == 1
        and "asset_ids" not in sanitized
        and "prices" in sanitized
        and isinstance(sanitized["prices"], Tensor)
        and (
            hasattr(backbone, "step_matured")
            or hasattr(getattr(backbone, "core", None), "step_matured")
        )
    ):
        sanitized["asset_ids"] = typed_batch.asset_uid[0, 0].to(device=sanitized["prices"].device)

    return sanitized


def _assert_no_ambiguous_tail_asset_axis(
    obj: Tensor,
    *,
    asset_dim: int,
    n: int,
    b: int,
    t: int,
    strict_kwargs: bool,
) -> None:
    """Fail closed if a kwarg tensor carries another axis of size N > 1 after ``asset_dim``."""
    if not strict_kwargs or n <= 1:
        return
    if n in obj.shape[asset_dim + 1 :]:
        raise ValueError(
            f"AMBIGUOUS ASSET KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
            f"multiple axes of size N={n} (after asset_dim={asset_dim}) for panel shape "
            f"(B={b}, T={t}, N={n}); pairwise [..., N, N] vs feature axis F={n} cannot be "
            "safely disambiguated without cross-asset leakage risk"
        )


def _is_spatial_broadcast_tensor(obj: Tensor) -> bool:
    """Return True iff every leading dimension is 1 (explicit ``(1, ..., 1, F)`` broadcast)."""
    return obj.ndim >= 2 and all(int(s) == 1 for s in obj.shape[:-1])


# Canonical step-mutable buffer tokens (incl. CE-CARBON-7 "balance_bias" for mor_loom_pc &
# cognitive_core; _snapshot_backbone_mutable_state snapshots ALL buffers unconditionally).
STEP_MUTABLE_BUFFER_TOKENS: tuple[str, ...] = (
    "balance_bias",
    "tool_balance_bias",
    "running_mean",
    "running_var",
    "num_batches_tracked",
    "step_counter",
    "ema_",
)

_PYTORCH_INTERNAL_MODULE_ATTRS: frozenset[str] = frozenset(
    {
        "_buffers",
        "_parameters",
        "_modules",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_non_persistent_buffers_set",
        "_is_full_backward_hook",
        "_compiled_call_impl",
        "training",
    }
)


_SLOT_UNSET: Any = object()


def _iter_object_slot_names(obj: Any) -> tuple[str, ...]:
    """Collect declared ``__slots__`` attribute names across the MRO of ``type(obj)``."""
    names: list[str] = []
    seen_n: set[str] = set()
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__")
        if not slots:
            continue
        if isinstance(slots, str):
            slots_iter = (slots,)
        else:
            slots_iter = tuple(slots)
        for s_name in slots_iter:
            if isinstance(s_name, str) and s_name not in ("__dict__", "__weakref__"):
                if s_name.startswith("__") and not s_name.endswith("__"):
                    s_name = f"_{cls.__name__.lstrip('_')}{s_name}"
                if s_name not in seen_n:
                    seen_n.add(s_name)
                    names.append(s_name)
    return tuple(names)


_OPAQUE_CALLABLE_TYPES: tuple[type, ...] = (
    FunctionType,
    BuiltinFunctionType,
    MethodType,
    BuiltinMethodType,
)


def _is_snapshotable_custom_object(val: Any) -> bool:
    """Return True iff ``val`` is a mutable non-Module, non-function custom Python object."""
    if val is None or isinstance(
        val,
        (
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            Enum,
            range,
            Tensor,
            nn.Module,
            nn.Parameter,
            type,
            ModuleType,
            MappingProxyType,
            torch.dtype,
            torch.device,
            torch.layout,
            torch.memory_format,
            *_OPAQUE_CALLABLE_TYPES,
        ),
    ):
        return False
    return hasattr(val, "__dict__") or bool(_iter_object_slot_names(val))


def _clone_mutable_state_val(
    val: Any,
    active_path: set[int],
    memo: dict[tuple[int, bool], Any],
    *,
    in_hashed_container: bool = False,
) -> tuple[bool, Any]:
    """Snapshot tensors, scalars, containers, DAGs, and mutable custom objects safely.

    Opaque immutable values (``torch.relu``, ``torch.device``, ``nn.Module``, ``nn.Parameter``)
    are preserved by identity inside containers WITHOUT aborting sibling entries, shared
    non-cyclic DAGs are snapshotted via ``memo``, true reference cycles stay cycle-safe via
    ``active_path``, and mutable tensors nested inside ``set``/``frozenset`` (including inside
    tuples/frozen dataclasses/nested frozensets) are snapshotted for identity-preserving in-place
    restoration.
    """
    if val is None or isinstance(
        val,
        (
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            Enum,
            range,
            torch.dtype,
            torch.device,
            torch.layout,
            torch.memory_format,
        ),
    ):
        return True, ("imm", val)
    if isinstance(val, (nn.Parameter, nn.Module, type, ModuleType, *_OPAQUE_CALLABLE_TYPES)):
        return True, ("opaque", val)
    if isinstance(val, Tensor):
        if in_hashed_container:
            return True, ("tensor_inplace", val, val.detach().clone())
        return True, ("tensor", val.detach().clone())

    obj_id = id(val)
    memo_key = (obj_id, in_hashed_container)
    if memo_key in memo:
        return True, memo[memo_key]
    if obj_id in active_path:
        return True, ("opaque", val)

    if isinstance(val, dict):
        active_path.add(obj_id)
        try:
            cloned_entries: list[tuple[Any, Any, Any]] = []
            for k, v in val.items():
                _, ck = _clone_mutable_state_val(k, active_path, memo, in_hashed_container=True)
                _, cv = _clone_mutable_state_val(
                    v, active_path, memo, in_hashed_container=in_hashed_container
                )
                cloned_entries.append((k, ck, cv))
            node: Any = ("dict", val, cloned_entries)
            memo[memo_key] = node
            return True, node
        finally:
            active_path.discard(obj_id)
    if isinstance(val, list):
        active_path.add(obj_id)
        try:
            cloned_l = [
                _clone_mutable_state_val(
                    item, active_path, memo, in_hashed_container=in_hashed_container
                )[1]
                for item in val
            ]
            node = ("list", val, cloned_l)
            memo[memo_key] = node
            return True, node
        finally:
            active_path.discard(obj_id)
    if isinstance(val, deque):
        active_path.add(obj_id)
        try:
            cloned_dq = [
                _clone_mutable_state_val(
                    item, active_path, memo, in_hashed_container=in_hashed_container
                )[1]
                for item in val
            ]
            node = ("deque", val, cloned_dq)
            memo[memo_key] = node
            return True, node
        finally:
            active_path.discard(obj_id)
    if isinstance(val, tuple):
        active_path.add(obj_id)
        try:
            cloned_t = tuple(
                _clone_mutable_state_val(
                    item, active_path, memo, in_hashed_container=in_hashed_container
                )[1]
                for item in val
            )
            node = ("tuple_inplace" if in_hashed_container else "tuple", val, cloned_t)
            memo[memo_key] = node
            return True, node
        finally:
            active_path.discard(obj_id)
    if isinstance(val, set):
        active_path.add(obj_id)
        try:
            cloned_elems = [
                _clone_mutable_state_val(item, active_path, memo, in_hashed_container=True)[1]
                for item in val
            ]
            node = ("set", val, (set(val), cloned_elems))
            memo[memo_key] = node
            return True, node
        finally:
            active_path.discard(obj_id)
    if isinstance(val, frozenset):
        active_path.add(obj_id)
        try:
            cloned_elems = [
                _clone_mutable_state_val(item, active_path, memo, in_hashed_container=True)[1]
                for item in val
            ]
            node = ("frozenset", val, cloned_elems)
            memo[memo_key] = node
            return True, node
        finally:
            active_path.discard(obj_id)
    if isinstance(val, bytearray):
        node = ("bytearray", val, bytes(val))
        memo[memo_key] = node
        return True, node
    if _is_snapshotable_custom_object(val):
        active_path.add(obj_id)
        try:
            dict_snap: dict[str, Any] | None = None
            orig_dict_keys: frozenset[str] = frozenset()
            if hasattr(val, "__dict__") and isinstance(val.__dict__, dict):
                orig_dict_keys = frozenset(val.__dict__.keys())
                dict_snap = {
                    k: _clone_mutable_state_val(
                        v, active_path, memo, in_hashed_container=in_hashed_container
                    )[1]
                    for k, v in val.__dict__.items()
                }
            slot_names = _iter_object_slot_names(val)
            slot_snap: list[tuple[str, Any]] = []
            for s_name in slot_names:
                try:
                    s_val = getattr(val, s_name)
                except AttributeError:
                    slot_snap.append((s_name, _SLOT_UNSET))
                else:
                    slot_snap.append(
                        (
                            s_name,
                            _clone_mutable_state_val(
                                s_val,
                                active_path,
                                memo,
                                in_hashed_container=in_hashed_container,
                            )[1],
                        )
                    )
            node = ("obj", val, (dict_snap, orig_dict_keys, tuple(slot_snap)))
            memo[memo_key] = node
            return True, node
        finally:
            active_path.discard(obj_id)
    return True, ("opaque", val)


def _restore_mutable_state_val(saved: Any, restored_memo: dict[tuple[int, str], Any]) -> Any:
    """Restore a snapshotted value, resetting containers & mutable objects in-place cleanly."""
    if not (isinstance(saved, tuple) and len(saved) >= 2 and isinstance(saved[0], str)):
        return saved
    kind = saved[0]
    if kind in ("imm", "opaque"):
        return saved[1]
    if kind == "tensor":
        return saved[1].clone()
    _, orig_ref, payload = saved
    memo_key = (id(orig_ref), kind)
    if memo_key in restored_memo:
        return restored_memo[memo_key]
    if kind == "dict":
        restored_memo[memo_key] = orig_ref
        orig_ref.clear()
        for orig_k, ck, cv in payload:
            _restore_mutable_state_val(ck, restored_memo)
            orig_ref[orig_k] = _restore_mutable_state_val(cv, restored_memo)
        return orig_ref
    if kind == "list":
        restored_memo[memo_key] = orig_ref
        orig_ref[:] = [_restore_mutable_state_val(item, restored_memo) for item in payload]
        return orig_ref
    if kind == "deque":
        restored_memo[memo_key] = orig_ref
        orig_ref.clear()
        orig_ref.extend(_restore_mutable_state_val(item, restored_memo) for item in payload)
        return orig_ref
    if kind == "tuple":
        rebuilt_items = tuple(_restore_mutable_state_val(item, restored_memo) for item in payload)
        if type(orig_ref) is not tuple and hasattr(orig_ref, "_fields"):
            res = type(orig_ref)(*rebuilt_items)
        else:
            res = rebuilt_items
        restored_memo[memo_key] = res
        return res
    if kind == "tuple_inplace":
        restored_memo[memo_key] = orig_ref
        for item in payload:
            _restore_mutable_state_val(item, restored_memo)
        return orig_ref
    if kind == "tensor_inplace":
        restored_memo[memo_key] = orig_ref
        with torch.no_grad():
            orig_ref.copy_(payload)
        return orig_ref
    if kind == "set":
        restored_memo[memo_key] = orig_ref
        orig_members, elem_snaps = payload
        for e_snap in elem_snaps:
            _restore_mutable_state_val(e_snap, restored_memo)
        orig_ref.clear()
        orig_ref.update(orig_members)
        return orig_ref
    if kind == "frozenset":
        restored_memo[memo_key] = orig_ref
        for e_snap in payload:
            _restore_mutable_state_val(e_snap, restored_memo)
        return orig_ref
    if kind == "bytearray":
        restored_memo[memo_key] = orig_ref
        orig_ref[:] = payload
        return orig_ref
    if kind == "obj":
        restored_memo[memo_key] = orig_ref
        dict_snap, orig_dict_keys, slot_snap = payload
        if dict_snap is not None and hasattr(orig_ref, "__dict__"):
            for extra_k in list(orig_ref.__dict__.keys()):
                if extra_k not in orig_dict_keys:
                    del orig_ref.__dict__[extra_k]
            for k, v in dict_snap.items():
                orig_ref.__dict__[k] = _restore_mutable_state_val(v, restored_memo)
        for s_name, s_saved in slot_snap:
            if s_saved is _SLOT_UNSET:
                with suppress(AttributeError, TypeError):
                    object.__delattr__(orig_ref, s_name)
            else:
                with suppress(AttributeError, TypeError):
                    object.__setattr__(
                        orig_ref, s_name, _restore_mutable_state_val(s_saved, restored_memo)
                    )
        return orig_ref
    return orig_ref


def _snapshot_backbone_mutable_state(
    backbone: nn.Module,
) -> tuple[
    list[tuple[nn.Module, str, Tensor | None]],
    list[tuple[nn.Module, str, Any]],
    list[tuple[nn.Module, frozenset[str], frozenset[str]]],
]:
    """Snapshot buffers (incl. None), tensor/scalar/container/object attrs, and initial key sets."""
    buf_snap: list[tuple[nn.Module, str, Tensor | None]] = []
    attr_snap: list[tuple[nn.Module, str, Any]] = []
    key_snap: list[tuple[nn.Module, frozenset[str], frozenset[str]]] = []
    memo: dict[tuple[int, bool], Any] = {}
    for mod in backbone.modules():
        key_snap.append((mod, frozenset(mod._buffers.keys()), frozenset(mod.__dict__.keys())))
        for buf_name, buf_val in mod._buffers.items():
            if buf_val is None:
                buf_snap.append((mod, buf_name, None))
            elif isinstance(buf_val, Tensor):
                buf_snap.append((mod, buf_name, buf_val.detach().clone()))
        for attr_name, attr_val in mod.__dict__.items():
            if attr_name in _PYTORCH_INTERNAL_MODULE_ATTRS:
                continue
            if isinstance(attr_val, (nn.Parameter, nn.Module)):
                continue
            ok, cloned = _clone_mutable_state_val(attr_val, set(), memo)
            if ok:
                attr_snap.append((mod, attr_name, cloned))
    return buf_snap, attr_snap, key_snap


def _restore_backbone_mutable_state(
    snapshot: tuple[
        list[tuple[nn.Module, str, Tensor | None]],
        list[tuple[nn.Module, str, Any]],
        list[tuple[nn.Module, frozenset[str], frozenset[str]]],
    ],
) -> None:
    """Restore mutable backbone state (buffers, None attrs, nested dict/list/object caches)."""
    buf_snap, attr_snap, key_snap = snapshot
    restored_memo: dict[tuple[int, str], Any] = {}
    for mod, orig_buf_keys, orig_dict_keys in key_snap:
        for extra_bk in list(mod._buffers.keys()):
            if extra_bk not in orig_buf_keys:
                del mod._buffers[extra_bk]
        for extra_dk in list(mod.__dict__.keys()):
            if extra_dk not in orig_dict_keys and extra_dk not in _PYTORCH_INTERNAL_MODULE_ATTRS:
                del mod.__dict__[extra_dk]
    for mod, buf_name, saved in buf_snap:
        mod._buffers[buf_name] = None if saved is None else saved.clone()
    for mod, attr_name, saved in attr_snap:
        mod.__dict__[attr_name] = _restore_mutable_state_val(saved, restored_memo)


def _is_exact_initial_native_state(backbone: nn.Module, obj: Any) -> bool:
    """Return True iff ``obj`` matches ``backbone.initial_state(1)`` bit-for-bit on ALL fields.

    Verifies ``weights``, ``levels`` (multiscale PT5 copies of initial weights!), ``momentum``,
    ``steps == 0``, ``convolution``, ``modulation`` (plasticity history), and ``config_id``.
    Rejects forged zero-step states carrying foreign fast weights while accepting multiscale MAC!
    """
    if not hasattr(backbone, "initial_state"):
        return False
    mem = obj.memory if hasattr(obj, "memory") else obj
    steps = getattr(mem, "steps", None)
    if not isinstance(steps, Tensor) or steps.ndim != 1 or int(steps.shape[0]) < 1:
        return False
    if not bool((steps == 0).all().item()):
        return False
    n_rows = int(steps.shape[0])
    try:
        with torch.no_grad():
            ref = backbone.initial_state(1, differentiable=False)
    except Exception:
        return False

    def _trees_match_broadcast(cur: Any, ref_1: Any) -> bool:
        if isinstance(cur, Tensor) and isinstance(ref_1, Tensor):
            if cur.ndim != ref_1.ndim or cur.shape[1:] != ref_1.shape[1:]:
                return False
            if int(cur.shape[0]) != n_rows:
                return False
            exp_ref = ref_1.detach().to(device=cur.device).expand_as(cur)
            return bool(torch.equal(cur.detach(), exp_ref))
        if isinstance(cur, (tuple, list)) and isinstance(ref_1, (tuple, list)):
            if len(cur) != len(ref_1):
                return False
            return all(_trees_match_broadcast(a, b) for a, b in zip(cur, ref_1, strict=True))
        if is_dataclass(cur) and is_dataclass(ref_1) and type(cur) is type(ref_1):
            return all(
                _trees_match_broadcast(getattr(cur, f.name), getattr(ref_1, f.name))
                for f in dataclass_fields(cur)
            )
        return bool(cur == ref_1)

    return _trees_match_broadcast(obj, ref)


def _contains_tensor(obj: Any, _seen: set[int] | None = None) -> bool:
    """Return True iff ``obj`` is a Tensor or contains any nested Tensor (incl. set/deque/obj)."""
    if isinstance(obj, Tensor):
        return True
    if obj is None or isinstance(
        obj,
        (
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            Enum,
            type,
            ModuleType,
            nn.Module,
            nn.Parameter,
        ),
    ):
        return False
    seen = set() if _seen is None else _seen
    obj_id = id(obj)
    if obj_id in seen:
        return False
    seen.add(obj_id)
    if isinstance(obj, Mapping):
        return any(_contains_tensor(v, seen) for v in obj.values())
    if isinstance(obj, (tuple, list, set, frozenset, deque)):
        return any(_contains_tensor(v, seen) for v in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return any(_contains_tensor(getattr(obj, f.name), seen) for f in dataclass_fields(obj))
    if not isinstance(obj, _OPAQUE_CALLABLE_TYPES):
        if hasattr(obj, "__dict__") and isinstance(obj.__dict__, dict):
            if any(_contains_tensor(v, seen) for v in obj.__dict__.values()):
                return True
        for s_name in _iter_object_slot_names(obj):
            if hasattr(obj, s_name) and _contains_tensor(getattr(obj, s_name), seen):
                return True
    return False


def _is_known_native_state_dataclass(obj: Any) -> bool:
    """Return True iff ``obj`` is a known per-asset Titans state dataclass (axis-0 = N)."""
    if not (is_dataclass(obj) and not isinstance(obj, type)):
        return False
    cls = type(obj)
    return cls.__name__ in ("MACState", "NeuralMemoryState", "MemoryState") and (
        cls.__module__.startswith("mars_titan.models.titans")
    )


@dataclass(frozen=True)
class PanelAlignedKwarg:
    """Explicit typed wrapper declaring canonical ``(B|1, T|1, N, ...)`` panel kwarg layout.

    Required when passing arbitrary per-asset tensor kwargs on panels where ``T == N`` or
    ``B == N`` (where raw untyped tensors fail closed to prevent pairwise ``(B|1, N, N, E)`` /
    ``(N, H, N, E)`` cross-asset leakage). Validated for exact leading ``(B|1, T|1, N)`` dims,
    tail-axis ``3:`` ambiguity, pure IEEE FP32/FP64 dtype, and finiteness, sliced causally, and
    unwrapped to a plain ``Tensor`` before invoking ``self.backbone``.
    """

    tensor: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.tensor, Tensor):
            raise TypeError(
                f"PanelAlignedKwarg.tensor must be a torch.Tensor, got {type(self.tensor).__name__}"
            )
        if self.tensor.ndim < 3:
            raise ValueError(
                "MALFORMED PanelAlignedKwarg: tensor must have ndim >= 3 for explicit "
                f"(B|1, T|1, N, ...) layout, got shape {tuple(self.tensor.shape)}"
            )
        if self.tensor.is_floating_point():
            _assert_float_ieee_tensor(self.tensor, name="PanelAlignedKwarg.tensor")
        if self.tensor.is_floating_point() or self.tensor.is_complex():
            _record_or_raise_device_flag(
                ~torch.isfinite(self.tensor).all(),
                "NON-FINITE PanelAlignedKwarg: tensor contains NaN or Inf values",
                bit=1,
                check_finite=None,
            )


def _validate_and_unwrap_panel_aligned(
    obj: PanelAlignedKwarg,
    *,
    b: int,
    t: int,
    n: int,
    invariant_cols: bool,
    check_finite: bool | None = None,
    out_err_flag: Tensor | None = None,
) -> Tensor:
    """Validate ``PanelAlignedKwarg`` layout, tail axes, dtype & finiteness and return Tensor."""
    raw = getattr(obj, "tensor", None)
    if not isinstance(raw, Tensor):
        raise TypeError(
            f"MALFORMED PanelAlignedKwarg: expected torch.Tensor payload, got {type(raw).__name__}"
        )
    if raw.ndim < 3:
        raise ValueError(
            "MALFORMED PanelAlignedKwarg: tensor must have ndim >= 3 for explicit "
            f"(B|1, T|1, N, ...) layout, got shape {tuple(raw.shape)}"
        )
    if raw.is_floating_point():
        _assert_float_ieee_tensor(raw, name="PanelAlignedKwarg.tensor")
    if raw.is_floating_point() or raw.is_complex():
        eff_check = False if _is_cuda_capturing(raw.device) else check_finite
        _record_or_raise_device_flag(
            ~torch.isfinite(raw).all(),
            "NON-FINITE PanelAlignedKwarg: tensor contains NaN or Inf values",
            out_err_flag=out_err_flag,
            bit=1,
            check_finite=eff_check,
        )
    if not (int(raw.shape[0]) in (b, 1) and int(raw.shape[1]) in (t, 1) and int(raw.shape[2]) == n):
        raise ValueError(
            f"MALFORMED PanelAlignedKwarg: tensor shape {tuple(raw.shape)} does not match "
            f"explicit leading (B={b}|1, T={t}|1, N={n}, ...) layout"
        )
    if t > 1 and int(raw.shape[1]) == 1 and not invariant_cols:
        raise ValueError(
            f"SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION: PanelAlignedKwarg tensor "
            f"{tuple(raw.shape)} broadcasts across time on non-invariant panel "
            f"(B={b}, T={t}, N={n}); pass PanelAlignedKwarg with explicit (B|1, T, N, ...) shape"
        )
    _assert_no_ambiguous_tail_asset_axis(raw, asset_dim=2, n=n, b=b, t=t, strict_kwargs=True)
    return raw


def _contains_panel_aligned(obj: Any, _seen: set[int] | None = None) -> bool:
    """Return True iff ``obj`` is or contains any ``PanelAlignedKwarg`` instance."""
    if isinstance(obj, PanelAlignedKwarg):
        return True
    if obj is None or isinstance(
        obj,
        (
            Tensor,
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            Enum,
            type,
            ModuleType,
            nn.Module,
            nn.Parameter,
        ),
    ):
        return False
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if isinstance(obj, Mapping):
        return any(_contains_panel_aligned(v, seen) for v in obj.values())
    if isinstance(obj, (tuple, list, set, frozenset, deque)):
        return any(_contains_panel_aligned(v, seen) for v in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return any(
            _contains_panel_aligned(getattr(obj, f.name), seen) for f in dataclass_fields(obj)
        )
    if not isinstance(obj, _OPAQUE_CALLABLE_TYPES):
        if hasattr(obj, "__dict__") and isinstance(obj.__dict__, dict):
            if any(_contains_panel_aligned(v, seen) for v in obj.__dict__.values()):
                return True
        for s_name in _iter_object_slot_names(obj):
            if hasattr(obj, s_name) and _contains_panel_aligned(getattr(obj, s_name), seen):
                return True
    return False


def _unwrap_panel_aligned_tree(
    obj: Any,
    *,
    b: int,
    t: int,
    n: int,
    invariant_cols: bool,
) -> Any:
    """Validate and unwrap ``PanelAlignedKwarg`` leaves to plain Tensors for fast/padding paths."""
    if isinstance(obj, PanelAlignedKwarg):
        return _validate_and_unwrap_panel_aligned(obj, b=b, t=t, n=n, invariant_cols=invariant_cols)
    if isinstance(obj, tuple):
        return tuple(
            _unwrap_panel_aligned_tree(x, b=b, t=t, n=n, invariant_cols=invariant_cols) for x in obj
        )
    if isinstance(obj, list):
        return [
            _unwrap_panel_aligned_tree(x, b=b, t=t, n=n, invariant_cols=invariant_cols) for x in obj
        ]
    if isinstance(obj, Mapping):
        if not any(_contains_panel_aligned(v) for v in obj.values()):
            return obj
        rebuilt = {
            k: _unwrap_panel_aligned_tree(v, b=b, t=t, n=n, invariant_cols=invariant_cols)
            for k, v in obj.items()
        }
        return _rebuild_mapping(obj, rebuilt)
    if (
        is_dataclass(obj)
        and not isinstance(obj, type)
        and not _is_known_native_state_dataclass(obj)
    ):
        if not _contains_panel_aligned(obj):
            return obj
        rebuilt_dc = {
            f.name: _unwrap_panel_aligned_tree(
                getattr(obj, f.name), b=b, t=t, n=n, invariant_cols=invariant_cols
            )
            for f in dataclass_fields(obj)
        }
        return type(obj)(**rebuilt_dc)
    if _contains_panel_aligned(obj):
        raise ValueError(
            f"UNSUPPORTED TENSOR-BEARING KWARG CONTAINER: {type(obj).__name__} containing "
            "PanelAlignedKwarg cannot be safely unwrapped; pass PanelAlignedKwarg directly or "
            "inside plain dict/list/tuple/dataclass containers"
        )
    return obj


def _unwrap_panel_aligned_passthrough(obj: Any) -> Any:
    """Unwrap ``PanelAlignedKwarg`` leaves to raw Tensors on ``enabled=False`` passthrough."""
    if isinstance(obj, PanelAlignedKwarg):
        return obj.tensor
    if not _contains_panel_aligned(obj):
        return obj
    if isinstance(obj, tuple):
        return tuple(_unwrap_panel_aligned_passthrough(x) for x in obj)
    if isinstance(obj, list):
        return [_unwrap_panel_aligned_passthrough(x) for x in obj]
    if isinstance(obj, Mapping):
        rebuilt = {k: _unwrap_panel_aligned_passthrough(v) for k, v in obj.items()}
        return _rebuild_mapping(obj, rebuilt)
    if (
        is_dataclass(obj)
        and not isinstance(obj, type)
        and not _is_known_native_state_dataclass(obj)
    ):
        rebuilt_dc = {
            f.name: _unwrap_panel_aligned_passthrough(getattr(obj, f.name))
            for f in dataclass_fields(obj)
        }
        return type(obj)(**rebuilt_dc)
    return obj


def _has_multiple_asset_axes(obj: Tensor, n: int) -> bool:
    """Return True iff ``n > 1`` and ``obj`` has >= 2 axes of size ``n`` (adjacent or separated)."""
    if n <= 1 or obj.ndim < 2:
        return False
    return sum(1 for s in obj.shape if int(s) == n) >= 2


def _idx_on_device(idx: Tensor, device: torch.device) -> Tensor:
    """Avoid redundant ``Tensor.to(device)`` calls when index tensor is already on ``device``."""
    return idx if idx.device == device else idx.to(device)


def _slice_asset_tree(
    obj: Any,
    col_idx: Tensor,
    n_assets: int,
    *,
    strict_kwargs: bool = False,
) -> Any:
    """Slice asset-indexed tensors (``(N, ...)``, ``(1, N, ...)``, ``(1, 1, N, ...)``) in trees."""
    if isinstance(obj, PanelAlignedKwarg):
        raw = _validate_and_unwrap_panel_aligned(obj, b=1, t=1, n=n_assets, invariant_cols=True)
        return raw.index_select(2, _idx_on_device(col_idx, raw.device))
    if isinstance(obj, Tensor):
        if strict_kwargs and _has_multiple_asset_axes(obj, n_assets):
            raise ValueError(
                f"AMBIGUOUS ASSET KWARG LAYOUT: tensor {tuple(obj.shape)} contains >= 2 axes "
                f"of size N={n_assets} (adjacent or separated) for single-session N={n_assets}; "
                "cannot safely disambiguate pairwise/multi-axis asset tensors without cross-asset "
                "leakage"
            )
        if (
            obj.ndim >= 3
            and int(obj.shape[0]) == 1
            and int(obj.shape[1]) == 1
            and int(obj.shape[2]) == n_assets
        ):
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=2, n=n_assets, b=1, t=1, strict_kwargs=strict_kwargs
            )
            return obj.index_select(2, col_idx.to(obj.device))
        if obj.ndim >= 2 and int(obj.shape[0]) == 1 and int(obj.shape[1]) == n_assets:
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=1, n=n_assets, b=1, t=1, strict_kwargs=strict_kwargs
            )
            return obj.index_select(1, col_idx.to(obj.device))
        if obj.ndim >= 1 and int(obj.shape[0]) == n_assets:
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=0, n=n_assets, b=1, t=1, strict_kwargs=strict_kwargs
            )
            return obj.index_select(0, col_idx.to(obj.device))
        if (
            strict_kwargs
            and n_assets > 1
            and n_assets in obj.shape
            and not _is_spatial_broadcast_tensor(obj)
        ):
            raise ValueError(
                f"AMBIGUOUS ASSET KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
                f"asset axis size N={n_assets} in an unsupported layout for single-session "
                f"N={n_assets}; pass explicit (N, ...), (1, N, ...), or (1, 1, N, ...) layout"
            )
        return obj
    if isinstance(obj, tuple):
        return tuple(
            _slice_asset_tree(x, col_idx, n_assets, strict_kwargs=strict_kwargs) for x in obj
        )
    if isinstance(obj, list):
        return [_slice_asset_tree(x, col_idx, n_assets, strict_kwargs=strict_kwargs) for x in obj]
    if isinstance(obj, Mapping):
        rebuilt_m = {
            k: _slice_asset_tree(v, col_idx, n_assets, strict_kwargs=strict_kwargs)
            for k, v in obj.items()
        }
        return _rebuild_mapping(obj, rebuilt_m)
    if is_dataclass(obj) and not isinstance(obj, type):
        # Known native per-asset Titans states (MACState / MemoryState) store per-asset weights
        # of shape (N, D, D) with axis 0 = asset batch N even when N == D!
        child_strict = False if _is_known_native_state_dataclass(obj) else strict_kwargs
        rebuilt = {
            f.name: _slice_asset_tree(
                getattr(obj, f.name), col_idx, n_assets, strict_kwargs=child_strict
            )
            for f in dataclass_fields(obj)
        }
        return type(obj)(**rebuilt)
    if strict_kwargs and _contains_tensor(obj):
        raise ValueError(
            f"UNSUPPORTED TENSOR-BEARING KWARG CONTAINER: {type(obj).__name__} containing "
            "Tensors cannot be safely partitioned across FM-8 markets; pass Tensors directly or "
            "inside plain dict/list/tuple/dataclass containers"
        )
    return obj


def _slice_state_dict(
    state_obj: Mapping[str, Any],
    col_idx: Tensor,
    n_assets: int,
) -> dict[str, Any]:
    """Slice per-asset tensors in a state dict while preserving ``_SESSION_LEVEL_STATE_KEYS``."""
    sliced: dict[str, Any] = {}
    for sk, sv in state_obj.items():
        if sk in _WRAPPER_STATE_META_KEYS:
            continue
        if sk in _SESSION_LEVEL_STATE_KEYS:
            sliced[sk] = sv
        else:
            sliced[sk] = _slice_asset_tree(sv, col_idx, n_assets, strict_kwargs=False)
    return sliced


def _assert_no_ambiguous_1d_axis(
    obj: Tensor,
    *,
    b: int,
    t: int,
    n: int,
    strict_kwargs: bool,
) -> None:
    """Fail closed if a 1D tensor matches >= 2 active panel axes among {B, T, N}."""
    if not strict_kwargs or obj.ndim != 1:
        return
    s0 = int(obj.shape[0])
    matches = [ax for ax, sz in (("B", b), ("T", t), ("N", n)) if sz > 1 and s0 == sz]
    if len(matches) >= 2:
        raise ValueError(
            f"AMBIGUOUS 1D KWARG LAYOUT: tensor {tuple(obj.shape)} collides across panel axes "
            f"{matches} on panel shape (B={b}, T={t}, N={n}); pass explicit (B|1, T|1, N, ...) "
            "or (B|1, T|1, 1, ...) layout"
        )


def _slice_panel_tree(
    obj: Any,
    col_idx: Tensor,
    *,
    b: int,
    t: int,
    n: int,
    orig_ndim: int,
    batch_idx: int | None = None,
    time_len: int | None = None,
    strict_kwargs: bool = True,
    strict_spatial_axes: bool | None = None,
    invariant_cols: bool = True,
) -> Any:
    """Slice asset-indexed tensors (including ``(B|1, T|1, N, ...)`` broadcast) in panel trees."""
    spatial_strict = strict_kwargs if strict_spatial_axes is None else bool(strict_spatial_axes)
    if isinstance(obj, PanelAlignedKwarg):
        raw = _validate_and_unwrap_panel_aligned(obj, b=b, t=t, n=n, invariant_cols=invariant_cols)
        sub = (
            raw[batch_idx : batch_idx + 1]
            if (batch_idx is not None and int(raw.shape[0]) == b and b > 1)
            else raw
        )
        if time_len is not None and int(sub.shape[1]) == t and t > 1:
            sub = sub[:, :time_len]
        return sub.index_select(2, _idx_on_device(col_idx, sub.device))
    if isinstance(obj, Tensor):
        _assert_no_ambiguous_1d_axis(obj, b=b, t=t, n=n, strict_kwargs=spatial_strict)
        if strict_kwargs and _has_multiple_asset_axes(obj, n):
            raise ValueError(
                f"AMBIGUOUS ASSET KWARG LAYOUT: tensor {tuple(obj.shape)} contains >= 2 axes "
                f"of size N={n} (adjacent or separated) on panel shape (B={b}, T={t}, N={n}); "
                "cannot safely disambiguate pairwise/multi-axis asset tensors without cross-asset "
                "leakage — wrap in PanelAlignedKwarg(tensor) for explicit (B|1, T|1, N, ...) "
                "alignment when T == N or B == N"
            )
        # 1. Canonical full / time-broadcast (B|1, T|1, N, ...) layout
        if (
            obj.ndim >= 3
            and int(obj.shape[0]) in (b, 1)
            and int(obj.shape[1]) in (t, 1)
            and int(obj.shape[2]) == n
            and (t > 1 or orig_ndim == 4 or obj.ndim >= 4 or int(obj.shape[1]) != n)
        ):
            if t > 1 and int(obj.shape[1]) == 1 and not invariant_cols:
                raise ValueError(
                    f"SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION: tensor {tuple(obj.shape)} "
                    f"broadcasts across time on non-invariant panel (B={b}, T={t}, N={n}); "
                    "pass explicit (B|1, T, N, ...) alignment (or wrap in "
                    "PanelAlignedKwarg(tensor) when T == N or B == N)"
                )
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=2, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            sub = (
                obj[batch_idx : batch_idx + 1]
                if (batch_idx is not None and int(obj.shape[0]) == b and b > 1)
                else obj
            )
            if time_len is not None and int(sub.shape[1]) == t and t > 1:
                sub = sub[:, :time_len]
            return sub.index_select(2, col_idx.to(sub.device))
        # 2. Batch and/or temporal broadcast without N-axis (4D+ (B|1, T|1, 1, ...)):
        # STRICTLY require obj.ndim >= 4 so 3D right-aligned tensors like (2, 1, 1) (temporal T=2)
        # or (1, 2, 1) (ambiguous T==N) NEVER match batch/temporal 4D slots!
        if (
            obj.ndim >= 4
            and int(obj.shape[0]) in (b, 1)
            and int(obj.shape[1]) in (t, 1)
            and int(obj.shape[2]) == 1
            and ((b > 1 and int(obj.shape[0]) == b) or (t > 1 and int(obj.shape[1]) == t))
        ):
            sub = (
                obj[batch_idx : batch_idx + 1]
                if (batch_idx is not None and b > 1 and int(obj.shape[0]) == b)
                else obj
            )
            if time_len is not None and t > 1 and int(sub.shape[1]) == t:
                sub = sub[:, :time_len]
            return sub
        # 3. 3D/2D (T|1, N, ...) layout
        if (
            obj.ndim >= 2
            and int(obj.shape[0]) in (t, 1)
            and int(obj.shape[1]) == n
            and (orig_ndim >= 3 or t > 1 or int(obj.shape[0]) == 1)
        ):
            if (
                spatial_strict
                and t > 1
                and t == n
                and int(obj.shape[0]) == 1
                and obj.ndim in (2, 3)
            ):
                raise ValueError(
                    f"AMBIGUOUS TEMPORAL/ASSET KWARG LAYOUT: tensor {tuple(obj.shape)} is "
                    f"ambiguous between (1, T={t}, ...) and (1, N={n}, ...) on panel "
                    f"(B={b}, T={t}, N={n})"
                )
            if spatial_strict and b > 1 and t > 1 and b == t and int(obj.shape[0]) == t:
                raise ValueError(
                    f"AMBIGUOUS BATCH/TEMPORAL KWARG LAYOUT: tensor {tuple(obj.shape)} is "
                    f"ambiguous between (B={b}, N={n}, ...) and (T={t}, N={n}, ...) on panel "
                    f"(B={b}, T={t}, N={n}); pass explicit 4D (B|1, T|1, N, ...) layout"
                )
            if t > 1 and int(obj.shape[0]) == 1 and not invariant_cols:
                raise ValueError(
                    f"SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION: tensor {tuple(obj.shape)} "
                    f"broadcasts across time on non-invariant panel (B={b}, T={t}, N={n}); "
                    "pass explicit (B|1, T, N, ...) alignment (or wrap in "
                    "PanelAlignedKwarg(tensor) when T == N or B == N)"
                )
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=1, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            sub = (
                obj[:time_len]
                if (time_len is not None and int(obj.shape[0]) == t and t > 1)
                else obj
            )
            return sub.index_select(1, col_idx.to(sub.device))
        # 4. 3D temporal broadcast (T, 1, ...) — in PyTorch right-aligned broadcast against
        # (B, T, N, F), a 3D (T, 1, F) aligns strictly with (T, N=1, F) EVEN WHEN T == N or B == T!
        if t > 1 and obj.ndim == 3 and int(obj.shape[0]) == t and int(obj.shape[1]) == 1:
            return obj[:time_len] if time_len is not None else obj
        # 5. 2D (B|1, T) temporal broadcast (ONLY when T != N)
        if (
            t > 1
            and obj.ndim == 2
            and int(obj.shape[0]) in (b, 1)
            and int(obj.shape[1]) == t
            and t != n
        ):
            sub = (
                obj[batch_idx : batch_idx + 1]
                if (batch_idx is not None and b > 1 and int(obj.shape[0]) == b)
                else obj
            )
            return sub[:, :time_len] if time_len is not None else sub
        # 6. 2D (B, 1) batch broadcast & 1D (T,) / (B,)
        if (
            b > 1
            and obj.ndim == 2
            and int(obj.shape[0]) == b
            and int(obj.shape[1]) == 1
            and b != n
            and b != t
        ):
            return obj[batch_idx : batch_idx + 1] if batch_idx is not None else obj
        if t > 1 and obj.ndim == 1 and int(obj.shape[0]) == t and t != n and t != b:
            return obj[:time_len] if time_len is not None else obj
        if b > 1 and obj.ndim == 1 and int(obj.shape[0]) == b and b != n and b != t:
            return obj[batch_idx : batch_idx + 1] if batch_idx is not None else obj
        # 7. Leading asset (N, ...) layout (ONLY when unambiguous w.r.t. T and B)
        if obj.ndim >= 1 and int(obj.shape[0]) == n:
            if spatial_strict and ((t > 1 and t == n) or (b > 1 and b == n)):
                raise ValueError(
                    f"AMBIGUOUS BATCH/TEMPORAL/ASSET KWARG LAYOUT: tensor {tuple(obj.shape)} "
                    f"has ambiguous leading axis {n} on panel shape (B={b}, T={t}, N={n})"
                )
            if t > 1 and not invariant_cols:
                raise ValueError(
                    f"SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION: tensor {tuple(obj.shape)} "
                    f"lacks a time axis on a non-invariant-column panel (B={b}, T={t}, N={n}); "
                    "pass explicit (B|1, T, N, ...) alignment (or wrap in "
                    "PanelAlignedKwarg(tensor) when T == N or B == N)"
                )
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=0, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            return obj.index_select(0, col_idx.to(obj.device))
        if spatial_strict and n > 1 and n in obj.shape and not _is_spatial_broadcast_tensor(obj):
            raise ValueError(
                f"AMBIGUOUS ASSET KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
                f"asset axis size N={n} in an unsupported layout for panel shape "
                f"(B={b}, T={t}, N={n}); pass explicit (B|1, T|1, N, ...), (T|1, N, ...), "
                "or (N, ...) layout"
            )
        if (
            spatial_strict
            and t > 1
            and (
                (obj.ndim == 1 and int(obj.shape[0]) == t)
                or (obj.ndim >= 2 and t in obj.shape[:-1])
            )
        ):
            raise ValueError(
                f"AMBIGUOUS TEMPORAL KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
                f"temporal axis size T={t} in an unsupported layout for panel shape "
                f"(B={b}, T={t}, N={n})"
            )
        if (
            spatial_strict
            and b > 1
            and (
                (obj.ndim == 1 and int(obj.shape[0]) == b)
                or (obj.ndim >= 2 and b in obj.shape[:-1])
            )
        ):
            raise ValueError(
                f"AMBIGUOUS BATCH KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
                f"batch axis size B={b} in an unsupported layout for panel shape "
                f"(B={b}, T={t}, N={n})"
            )
        return obj
    if isinstance(obj, tuple):
        return tuple(
            _slice_panel_tree(
                x,
                col_idx,
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                batch_idx=batch_idx,
                time_len=time_len,
                strict_kwargs=strict_kwargs,
                strict_spatial_axes=spatial_strict,
                invariant_cols=invariant_cols,
            )
            for x in obj
        )
    if isinstance(obj, list):
        return [
            _slice_panel_tree(
                x,
                col_idx,
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                batch_idx=batch_idx,
                time_len=time_len,
                strict_kwargs=strict_kwargs,
                strict_spatial_axes=spatial_strict,
                invariant_cols=invariant_cols,
            )
            for x in obj
        ]
    if isinstance(obj, Mapping):
        rebuilt_m = {
            k: _slice_panel_tree(
                v,
                col_idx,
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                batch_idx=batch_idx,
                time_len=time_len,
                strict_kwargs=strict_kwargs,
                strict_spatial_axes=spatial_strict,
                invariant_cols=invariant_cols,
            )
            for k, v in obj.items()
        }
        return _rebuild_mapping(obj, rebuilt_m)
    if is_dataclass(obj) and not isinstance(obj, type):
        is_native = _is_known_native_state_dataclass(obj)
        child_strict = False if is_native else strict_kwargs
        child_spatial = False if is_native else spatial_strict
        rebuilt = {
            f.name: _slice_panel_tree(
                getattr(obj, f.name),
                col_idx,
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                batch_idx=batch_idx,
                time_len=time_len,
                strict_kwargs=child_strict,
                strict_spatial_axes=child_spatial,
                invariant_cols=invariant_cols,
            )
            for f in dataclass_fields(obj)
        }
        return type(obj)(**rebuilt)
    if spatial_strict and _contains_tensor(obj):
        raise ValueError(
            f"UNSUPPORTED TENSOR-BEARING KWARG CONTAINER: {type(obj).__name__} containing "
            "Tensors cannot be safely partitioned across FM-8 markets, timesteps, or batch items; "
            "pass Tensors directly or inside plain dict/list/tuple/dataclass containers"
        )
    return obj


def _gather_prefix_tree(
    obj: Any,
    *,
    b: int,
    t: int,
    n: int,
    orig_ndim: int,
    invariant_cols: bool,
    b_idx: int,
    t_len: int,
    elig_col_t: Tensor,
    src_flat_t: Tensor,
    dst_flat_t: Tensor,
    k_el: int,
    strict_kwargs: bool = True,
    strict_spatial_axes: bool | None = None,
) -> Any:
    """Strictly causal per-(b_i, 0..t_i, p, d_cut) active-universe gather across Tensor/Mapping."""
    spatial_strict = strict_kwargs if strict_spatial_axes is None else bool(strict_spatial_axes)
    if isinstance(obj, PanelAlignedKwarg):
        raw = _validate_and_unwrap_panel_aligned(obj, b=b, t=t, n=n, invariant_cols=invariant_cols)
        b_src = 0 if int(raw.shape[0]) == 1 else b_idx
        if int(raw.shape[1]) == t:
            tail = raw.shape[3:]
            flat = raw[b_src].reshape(t * n, *tail)
            b_off = b_idx * t * n
            src_rel = _idx_on_device(src_flat_t - b_off, raw.device)
            out_f = flat.new_zeros((t_len * k_el, *tail)).index_put(
                (_idx_on_device(dst_flat_t, raw.device),),
                flat.index_select(0, src_rel),
            )
            return out_f.view(1, t_len, k_el, *tail)
        return raw[b_src : b_src + 1].index_select(2, _idx_on_device(elig_col_t, raw.device))
    if isinstance(obj, Tensor):
        _assert_no_ambiguous_1d_axis(obj, b=b, t=t, n=n, strict_kwargs=spatial_strict)
        if strict_kwargs and _has_multiple_asset_axes(obj, n):
            raise ValueError(
                f"AMBIGUOUS ASSET KWARG LAYOUT: tensor {tuple(obj.shape)} contains >= 2 axes "
                f"of size N={n} (adjacent or separated) on panel shape (B={b}, T={t}, N={n}); "
                "cannot safely disambiguate pairwise/multi-axis asset tensors without cross-asset "
                "leakage — wrap in PanelAlignedKwarg(tensor) for explicit (B|1, T|1, N, ...) "
                "alignment when T == N or B == N"
            )
        # 1. Canonical full (B|1, T, N, ...) layout — (1, T, N) with t > 1 ALWAYS slices as
        #    (B=1, T, N) for known unary Mapping keys regardless of orig_ndim!
        if (
            obj.ndim >= 3
            and int(obj.shape[0]) in (b, 1)
            and int(obj.shape[1]) == t
            and int(obj.shape[2]) == n
            and (t > 1 or orig_ndim == 4 or obj.ndim >= 4 or int(obj.shape[1]) != n)
        ):
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=2, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            tail = obj.shape[3:]
            b_src = 0 if int(obj.shape[0]) == 1 else b_idx
            flat = obj[b_src].reshape(t * n, *tail)
            b_off = b_idx * t * n
            src_rel = (src_flat_t - b_off).to(obj.device)
            out_f = flat.new_zeros((t_len * k_el, *tail)).index_put(
                (dst_flat_t.to(obj.device),),
                flat.index_select(0, src_rel),
            )
            return out_f.view(1, t_len, k_el, *tail)
        # 2. Time-broadcast (B|1, 1, N, ...) layout — FORBIDDEN on swapped-column panels!
        if (
            t > 1
            and obj.ndim >= 3
            and int(obj.shape[0]) in (b, 1)
            and int(obj.shape[1]) == 1
            and int(obj.shape[2]) == n
        ):
            if not invariant_cols:
                raise ValueError(
                    f"SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION: tensor {tuple(obj.shape)} "
                    f"broadcasts across time on non-invariant panel (B={b}, T={t}, N={n}); "
                    "pass explicit (B|1, T, N, ...) alignment (or wrap in "
                    "PanelAlignedKwarg(tensor) when T == N or B == N)"
                )
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=2, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            b_src = 0 if int(obj.shape[0]) == 1 else b_idx
            return obj[b_src : b_src + 1].index_select(2, elig_col_t.to(obj.device))
        # 3. 4D+ batch/temporal broadcast without N-axis ((B|1, T|1, 1, ...))
        if (
            obj.ndim >= 4
            and int(obj.shape[0]) in (b, 1)
            and int(obj.shape[1]) in (t, 1)
            and int(obj.shape[2]) == 1
            and ((b > 1 and int(obj.shape[0]) == b) or (t > 1 and int(obj.shape[1]) == t))
        ):
            sub = obj[b_idx : b_idx + 1] if (b > 1 and int(obj.shape[0]) == b) else obj
            if t > 1 and int(sub.shape[1]) == t:
                sub = sub[:, :t_len]
            return sub
        # 4. 3D/2D (T, N, ...) layout — reject BOTH 2D & 3D when B == T > 1!
        if obj.ndim >= 2 and tuple(obj.shape[:2]) == (t, n) and (orig_ndim >= 3 or t > 1):
            if spatial_strict and b > 1 and t > 1 and b == t:
                raise ValueError(
                    f"AMBIGUOUS BATCH/TEMPORAL KWARG LAYOUT: tensor {tuple(obj.shape)} is "
                    f"ambiguous between (B={b}, N={n}, ...) and (T={t}, N={n}, ...) on panel "
                    f"(B={b}, T={t}, N={n}); pass explicit 4D (B|1, T|1, N, ...) layout"
                )
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=1, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            tail = obj.shape[2:]
            flat = obj.reshape(t * n, *tail)
            b_off = b_idx * t * n
            src_rel = (src_flat_t - b_off).to(obj.device)
            out_f = flat.new_zeros((t_len * k_el, *tail)).index_put(
                (dst_flat_t.to(obj.device),),
                flat.index_select(0, src_rel),
            )
            return out_f.view(t_len, k_el, *tail)
        # 5. Time-broadcast (1, N, ...) layout — fail closed on T == N AND on swapped columns!
        if t > 1 and obj.ndim in (2, 3) and int(obj.shape[0]) == 1 and int(obj.shape[1]) == n:
            if spatial_strict and t == n:
                raise ValueError(
                    f"AMBIGUOUS TEMPORAL/ASSET KWARG LAYOUT: tensor {tuple(obj.shape)} is "
                    f"ambiguous between (1, T={t}, ...) and (1, N={n}, ...) on panel "
                    f"(B={b}, T={t}, N={n})"
                )
            if not invariant_cols:
                raise ValueError(
                    f"SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION: tensor {tuple(obj.shape)} "
                    f"broadcasts across time on non-invariant panel (B={b}, T={t}, N={n}); "
                    "pass explicit (B|1, T, N, ...) alignment (or wrap in "
                    "PanelAlignedKwarg(tensor) when T == N or B == N)"
                )
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=1, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            return obj.index_select(1, elig_col_t.to(obj.device))
        # 6. 3D temporal broadcast (T, 1, ...) — in PyTorch right-aligned broadcast against
        # (B, T, N, F), a 3D (T, 1, F) aligns strictly with (T, N=1, F) EVEN WHEN T == N or B == T!
        if t > 1 and obj.ndim == 3 and int(obj.shape[0]) == t and int(obj.shape[1]) == 1:
            return obj[:t_len]
        # 2D (B|1, T) temporal broadcast (ONLY when T != N)
        if (
            t > 1
            and obj.ndim == 2
            and int(obj.shape[0]) in (b, 1)
            and int(obj.shape[1]) == t
            and t != n
        ):
            sub = obj[b_idx : b_idx + 1] if (b > 1 and int(obj.shape[0]) == b) else obj
            return sub[:, :t_len]
        if (
            b > 1
            and obj.ndim == 2
            and int(obj.shape[0]) == b
            and int(obj.shape[1]) == 1
            and b != n
            and b != t
        ):
            return obj[b_idx : b_idx + 1]
        if t > 1 and obj.ndim == 1 and int(obj.shape[0]) == t and t != n and t != b:
            return obj[:t_len]
        if b > 1 and obj.ndim == 1 and int(obj.shape[0]) == b and b != n and b != t:
            return obj[b_idx : b_idx + 1]
        # 7. Leading asset (N, ...) layout (ONLY when unambiguous w.r.t. T and B AND invariant_cols)
        if obj.ndim >= 1 and int(obj.shape[0]) == n:
            if spatial_strict and ((t > 1 and t == n) or (b > 1 and b == n)):
                raise ValueError(
                    f"AMBIGUOUS BATCH/TEMPORAL/ASSET KWARG LAYOUT: tensor {tuple(obj.shape)} "
                    f"has ambiguous leading axis {n} on panel shape (B={b}, T={t}, N={n})"
                )
            if t > 1 and not invariant_cols:
                raise ValueError(
                    f"SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION: tensor {tuple(obj.shape)} "
                    f"lacks a time axis on a non-invariant-column panel (B={b}, T={t}, N={n}); "
                    "pass explicit (B|1, T, N, ...) alignment (or wrap in "
                    "PanelAlignedKwarg(tensor) when T == N or B == N)"
                )
            _assert_no_ambiguous_tail_asset_axis(
                obj, asset_dim=0, n=n, b=b, t=t, strict_kwargs=strict_kwargs
            )
            return obj.index_select(0, elig_col_t.to(obj.device))
        # 8. Fail-closed ambiguity guards for unmatched tensors carrying N, T, or B (incl. 1D!)
        if spatial_strict and n > 1 and n in obj.shape and not _is_spatial_broadcast_tensor(obj):
            raise ValueError(
                f"AMBIGUOUS ASSET KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
                f"asset axis size N={n} in an unsupported layout for panel shape "
                f"(B={b}, T={t}, N={n}); pass explicit (B|1, T|1, N, ...), (T|1, N, ...), "
                "or (N, ...) layout"
            )
        if (
            spatial_strict
            and t > 1
            and (
                (obj.ndim == 1 and int(obj.shape[0]) == t)
                or (obj.ndim >= 2 and t in obj.shape[:-1])
            )
        ):
            raise ValueError(
                f"AMBIGUOUS TEMPORAL KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
                f"temporal axis size T={t} in an unsupported layout for panel shape "
                f"(B={b}, T={t}, N={n})"
            )
        if (
            spatial_strict
            and b > 1
            and (
                (obj.ndim == 1 and int(obj.shape[0]) == b)
                or (obj.ndim >= 2 and b in obj.shape[:-1])
            )
        ):
            raise ValueError(
                f"AMBIGUOUS BATCH KWARG LAYOUT: tensor of shape {tuple(obj.shape)} contains "
                f"batch axis size B={b} in an unsupported layout for panel shape "
                f"(B={b}, T={t}, N={n})"
            )
        return obj
    if isinstance(obj, tuple):
        return tuple(
            _gather_prefix_tree(
                x,
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                invariant_cols=invariant_cols,
                b_idx=b_idx,
                t_len=t_len,
                elig_col_t=elig_col_t,
                src_flat_t=src_flat_t,
                dst_flat_t=dst_flat_t,
                k_el=k_el,
                strict_kwargs=strict_kwargs,
                strict_spatial_axes=spatial_strict,
            )
            for x in obj
        )
    if isinstance(obj, list):
        return [
            _gather_prefix_tree(
                x,
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                invariant_cols=invariant_cols,
                b_idx=b_idx,
                t_len=t_len,
                elig_col_t=elig_col_t,
                src_flat_t=src_flat_t,
                dst_flat_t=dst_flat_t,
                k_el=k_el,
                strict_kwargs=strict_kwargs,
                strict_spatial_axes=spatial_strict,
            )
            for x in obj
        ]
    if isinstance(obj, Mapping):
        rebuilt_m = {
            k_d: _gather_prefix_tree(
                v_d,
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                invariant_cols=invariant_cols,
                b_idx=b_idx,
                t_len=t_len,
                elig_col_t=elig_col_t,
                src_flat_t=src_flat_t,
                dst_flat_t=dst_flat_t,
                k_el=k_el,
                strict_kwargs=strict_kwargs,
                strict_spatial_axes=spatial_strict,
            )
            for k_d, v_d in obj.items()
        }
        return _rebuild_mapping(obj, rebuilt_m)
    if is_dataclass(obj) and not isinstance(obj, type):
        is_native = _is_known_native_state_dataclass(obj)
        child_strict = False if is_native else strict_kwargs
        child_spatial = False if is_native else spatial_strict
        rebuilt = {
            f.name: _gather_prefix_tree(
                getattr(obj, f.name),
                b=b,
                t=t,
                n=n,
                orig_ndim=orig_ndim,
                invariant_cols=invariant_cols,
                b_idx=b_idx,
                t_len=t_len,
                elig_col_t=elig_col_t,
                src_flat_t=src_flat_t,
                dst_flat_t=dst_flat_t,
                k_el=k_el,
                strict_kwargs=child_strict,
                strict_spatial_axes=child_spatial,
            )
            for f in dataclass_fields(obj)
        }
        return type(obj)(**rebuilt)
    if spatial_strict and _contains_tensor(obj):
        raise ValueError(
            f"UNSUPPORTED TENSOR-BEARING KWARG CONTAINER: {type(obj).__name__} containing "
            "Tensors cannot be safely partitioned across FM-8 markets, timesteps, or batch items; "
            "pass Tensors directly or inside plain dict/list/tuple/dataclass containers"
        )
    return obj


def _has_unequal_cross_asset_clocks(
    dec_ts: Tensor,
    pub_ts: Tensor,
    fm8_p: Tensor,
    vm: Tensor,
) -> bool:
    """Return True iff any (b, t, fm8_part) slice has distinct decision clocks or pub > min(dec)."""
    b, t, _ = dec_ts.shape
    for b_i in range(b):
        for t_i in range(t):
            v_row = vm[b_i, t_i]
            if int(v_row.sum().item()) <= 1:
                continue
            p_row = fm8_p[b_i, t_i][v_row]
            d_row = dec_ts[b_i, t_i][v_row]
            a_row = pub_ts[b_i, t_i][v_row]
            for part_val in torch.unique(p_row).tolist():
                in_p = p_row == part_val
                if int(in_p.sum().item()) <= 1:
                    continue
                d_min = int(d_row[in_p].min().item())
                d_max = int(d_row[in_p].max().item())
                if int(a_row[in_p].max().item()) > d_min or d_min < d_max:
                    return True
    return False


def _stitch_value_across_partitions(
    vals: list[Any],
    part_cols: list[Tensor],
    *,
    n: int,
    orig_ndim: int,
    preserve_session_state: bool = False,
    parent_key: str | None = None,
) -> tuple[bool, Any]:
    """Recursively stitch tensors, scalar aux losses, loop_outputs lists, and state dicts."""
    first = vals[0]
    if preserve_session_state and parent_key in _SESSION_LEVEL_STATE_KEYS:
        if all(isinstance(v, Tensor) and v.shape == first.shape for v in vals):
            return True, vals[-1]
        if isinstance(first, Mapping) and all(isinstance(v, Mapping) for v in vals):
            return True, vals[-1]
    if all(isinstance(v, Tensor) for v in vals):
        # 0-D scalar tensors (e.g. router_z_loss, f5_ortho_loss): differentiable mean across parts
        if first.ndim == 0 and all(v.ndim == 0 for v in vals):
            if first.is_floating_point():
                return True, torch.stack([v.to(first.device) for v in vals]).mean()
            return True, first
        asset_dim = 0 if orig_ndim == 2 else (1 if orig_ndim == 3 else 2)
        if first.ndim <= asset_dim:
            return False, None
        tail_shape = first.shape[asset_dim + 1 :]
        head_shape = first.shape[:asset_dim]
        if not all(
            v.ndim == first.ndim
            and v.shape[:asset_dim] == head_shape
            and v.shape[asset_dim + 1 :] == tail_shape
            and int(v.shape[asset_dim]) == len(pc)
            for v, pc in zip(vals, part_cols, strict=True)
        ):
            return False, None
        full_shape = (*head_shape, n, *tail_shape)
        stitched = first.new_zeros(full_shape)
        for v, pc in zip(vals, part_cols, strict=True):
            idx_shape = [1] * v.ndim
            idx_shape[asset_dim] = len(pc)
            idx_exp = pc.to(v.device).view(*idx_shape).expand_as(v)
            stitched = stitched.scatter(asset_dim, idx_exp, v)
        return True, stitched

    if isinstance(first, list) and all(isinstance(v, list) and len(v) == len(first) for v in vals):
        stitched_list: list[Any] = []
        for idx in range(len(first)):
            ok, item = _stitch_value_across_partitions(
                [v[idx] for v in vals],
                part_cols,
                n=n,
                orig_ndim=orig_ndim,
                preserve_session_state=preserve_session_state,
            )
            if not ok:
                return False, None
            stitched_list.append(item)
        return True, stitched_list

    if isinstance(first, Mapping) and all(isinstance(v, Mapping) for v in vals):
        common_k = set(first.keys())
        for v in vals[1:]:
            common_k &= set(v.keys())
        sub_merged: dict[str, Any] = {}
        for sk in sorted(common_k):
            ok, sval = _stitch_value_across_partitions(
                [v[sk] for v in vals],
                part_cols,
                n=n,
                orig_ndim=orig_ndim,
                preserve_session_state=preserve_session_state,
                parent_key=str(sk),
            )
            if ok:
                sub_merged[sk] = sval
        return True, sub_merged

    if first is None or isinstance(first, (str, bytes, bool, int, float, Enum)):
        if all(type(v) is type(first) and v == first for v in vals[1:]):
            return True, first
    return False, None


def _stitch_mapping_outputs(
    part_outputs: dict[int, Any],
    part_cols: list[Tensor],
    *,
    b: int,
    t: int,
    n: int,
    orig_ndim: int,
    h_base: Tensor,
    preserve_session_state: bool = False,
    omit_cross_market_loop_outputs: bool = False,
) -> dict[str, Any]:
    """Stitch asset-aligned Tensors, ``loop_outputs`` (single-market only), and ``state`` dicts."""
    merged: dict[str, Any] = {
        "final_hidden": h_base,
        "fm8_partition_outputs": part_outputs,
    }
    ordered_outs = list(part_outputs.values())
    if not ordered_outs or not all(isinstance(o, Mapping) for o in ordered_outs):
        return merged

    common_keys = set(ordered_outs[0].keys())
    for o in ordered_outs[1:]:
        common_keys &= set(o.keys())
    common_keys.discard("final_hidden")
    if omit_cross_market_loop_outputs:
        common_keys.discard("loop_outputs")

    for k in sorted(common_keys):
        vals = [o[k] for o in ordered_outs]
        ok, stitched = _stitch_value_across_partitions(
            vals,
            part_cols,
            n=n,
            orig_ndim=orig_ndim,
            preserve_session_state=(preserve_session_state or k == "state")
            and not omit_cross_market_loop_outputs,
            parent_key=str(k),
        )
        if ok:
            if k == "state" and isinstance(stitched, dict):
                stitched["fm8_partition_states"] = {
                    pk: po["state"] for pk, po in part_outputs.items() if "state" in po
                }
            merged[k] = stitched
    return merged


def _reassemble_asset_tree(
    part_objs: list[Any],
    part_cols: list[Tensor],
    n_assets: int,
) -> Any:
    """Reassemble partitioned asset-axis trees (e.g. ``MACState``, ``step_hiddens``) to ``N``."""
    first = part_objs[0]
    if isinstance(first, Tensor):
        if first.ndim >= 1 and all(
            isinstance(po, Tensor) and po.ndim == first.ndim and int(po.shape[0]) == len(pc)
            for po, pc in zip(part_objs, part_cols, strict=True)
        ):
            out = first.new_zeros((n_assets, *first.shape[1:]))
            for po, pc in zip(part_objs, part_cols, strict=True):
                out = out.index_put((pc.to(po.device),), po)
            return out
        return first
    if isinstance(first, tuple):
        if all(isinstance(po, tuple) and len(po) == len(first) for po in part_objs):
            return tuple(
                _reassemble_asset_tree([po[i] for po in part_objs], part_cols, n_assets)
                for i in range(len(first))
            )
        return part_objs
    if isinstance(first, list):
        if all(isinstance(po, list) and len(po) == len(first) for po in part_objs):
            return [
                _reassemble_asset_tree([po[i] for po in part_objs], part_cols, n_assets)
                for i in range(len(first))
            ]
        return part_objs
    if is_dataclass(first) and not isinstance(first, type):
        if all(type(po) is type(first) for po in part_objs):
            rebuilt = {
                f.name: _reassemble_asset_tree(
                    [getattr(po, f.name) for po in part_objs], part_cols, n_assets
                )
                for f in dataclass_fields(first)
            }
            return type(first)(**rebuilt)
    if first is None or isinstance(first, (str, bytes, bool, int, float, Enum)):
        if all(type(po) is type(first) and po == first for po in part_objs[1:]):
            return first
    return part_objs


@dataclass(frozen=True)
class V15AdapterWrapperConfig:
    """Complete configuration for ``V15FamilyAdapterWrapper``."""

    family_id: str
    dataset_era: DatasetEra = DatasetEra.DATASET_2000
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    hidden_dim: int = 128
    n_horizons: int = NUM_CANONICAL_HORIZONS
    num_modality_streams: int = len(CANONICAL_MODALITY_STREAMS)
    strict_single_market: bool = False
    strict_single_instrument_type: bool = False
    enforce_invariant_columns: bool = False
    reject_any_nonfinite: bool = True
    partition_backbone_by_fm8: bool = True
    temporal_identity_policy: str = "realign"
    n_heads: int | None = None
    n_kv_heads: int | None = None
    use_temporal_ssa: bool | None = None
    use_cross_sectional_ssa: bool | None = None
    cs_n_landmarks: int = 16
    cs_k_peer: int = 16
    cs_k_lead: int = 16
    cs_d_idx: int = 16
    cs_block_size: int = 64
    cs_dense_threshold: int = 512
    cs_g_land_floor: float = 0.10
    t_block_size: int = 32
    t_top_k_blocks: int = 4
    t_window_size: int = 64
    t_dense_threshold: int = 1024
    t_g_cmp_floor: float = 0.10
    softcap: float = 30.0
    eps_ruin: float = EPS_RUIN_DEFAULT
    log_return_bound: float = 6.0
    delta_scale: float = 0.25
    min_quantile_step: float = 1e-4
    delta_softcap: float = 20.0
    expm1_log_clamp: float = 10.0
    vr_min: float = 0.25
    vr_max: float = 4.0
    adapter_init_seed: int | None = None
    max_tracked_states: int | None = 4096
    enabled: bool = True
    wave3c_enabled: bool = False
    wave3d_enabled: bool = False
    wave3e_sft_enabled: bool = False
    wave3f_enabled: bool = False
    wave3g_plasticity_enabled: bool = False
    wave3h_heads_enabled: bool = False
    wave4b_rl_head_enabled: bool = False
    wave4c_cvar_iqn_enabled: bool = False

    def __post_init__(self) -> None:
        fid = resolve_family_id(self.family_id)
        era = parse_dataset_era(self.dataset_era)
        mode = parse_data_mode(self.data_mode)
        object.__setattr__(self, "family_id", fid)
        object.__setattr__(self, "dataset_era", era)
        object.__setattr__(self, "data_mode", mode)
        if (
            isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim < 1
        ):
            raise ValueError(f"hidden_dim must be int >= 1, got {self.hidden_dim!r}")
        if (
            isinstance(self.n_horizons, bool)
            or not isinstance(self.n_horizons, int)
            or self.n_horizons not in SUPPORTED_HORIZON_COUNTS
        ):
            raise ValueError(
                f"n_horizons must be one of {SUPPORTED_HORIZON_COUNTS}, got {self.n_horizons!r}"
            )
        if self.temporal_identity_policy not in ("realign", "reject"):
            raise ValueError(
                "temporal_identity_policy must be 'realign' or 'reject', "
                f"got {self.temporal_identity_policy!r}"
            )
        if self.max_tracked_states is not None and (
            isinstance(self.max_tracked_states, bool)
            or not isinstance(self.max_tracked_states, int)
            or self.max_tracked_states < 1
        ):
            raise ValueError(
                f"max_tracked_states must be int >= 1 or None, got {self.max_tracked_states!r}"
            )


class V15FamilyAdapterWrapper(nn.Module):
    """Additive-first V15 wrapper uniting EraAdapter, DualSSABridge, and UnifiedHorizonHead.

    Wraps any existing V14 or reference backbone without altering or replacing its internal
    modules:
    - Adapter submodule construction is isolated inside ``torch.random.fork_rng`` so wrapping
      a backbone never perturbs global PyTorch RNG state.
    - ``enabled=False`` delegates directly to ``self.backbone(...)`` with literal ``0.000e+00``
      diff in outputs, RNG state, and V15 gradients.
    - ``enabled=True`` re-validates typed batches fail-closed, executes ``self.backbone`` with
      optional pre-backbone ``FM-8`` partitioning + temporal track alignment, applies Single-Zero
      ``[ERA_ABSENT]`` + Dual-Axis ``T-SSA``/``CS-SSA``, and decodes 10/12 horizons x 19 quantiles.
    """

    def __init__(
        self,
        backbone: nn.Module,
        config: V15AdapterWrapperConfig,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.family_id = config.family_id
        self.family_spec = FAMILY_REGISTRY[self.family_id]
        self.dataset_era = config.dataset_era
        self.data_mode = config.data_mode
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.enabled = bool(config.enabled)

        era_cfg = DatasetEraAdapterConfig(
            dataset_era=self.dataset_era,
            data_mode=self.data_mode,
            hidden_dim=self.hidden_dim,
            num_modality_streams=config.num_modality_streams,
            strict_single_market=config.strict_single_market,
            strict_single_instrument_type=config.strict_single_instrument_type,
            enforce_invariant_columns=config.enforce_invariant_columns,
            reject_any_nonfinite=config.reject_any_nonfinite,
            enabled=self.enabled,
        )

        n_heads = (
            self.family_spec.default_n_heads if config.n_heads is None else int(config.n_heads)
        )
        n_kv_heads = (
            self.family_spec.default_n_kv_heads
            if config.n_kv_heads is None
            else int(config.n_kv_heads)
        )
        use_t = (
            self.family_spec.use_temporal_ssa
            if config.use_temporal_ssa is None
            else bool(config.use_temporal_ssa)
        )
        use_cs = (
            self.family_spec.use_cross_sectional_ssa
            if config.use_cross_sectional_ssa is None
            else bool(config.use_cross_sectional_ssa)
        )
        ssa_cfg = DualSSABridgeConfig(
            hidden_dim=self.hidden_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            use_temporal_ssa=use_t,
            use_cross_sectional_ssa=use_cs,
            t_block_size=config.t_block_size,
            t_top_k_blocks=config.t_top_k_blocks,
            t_window_size=config.t_window_size,
            t_dense_threshold=config.t_dense_threshold,
            t_g_cmp_floor=config.t_g_cmp_floor,
            cs_n_landmarks=config.cs_n_landmarks,
            cs_k_peer=config.cs_k_peer,
            cs_k_lead=config.cs_k_lead,
            cs_d_idx=config.cs_d_idx,
            cs_block_size=config.cs_block_size,
            cs_dense_threshold=config.cs_dense_threshold,
            cs_g_land_floor=config.cs_g_land_floor,
            preserve_phase_norm=self.family_spec.preserve_phase_norm,
            softcap=config.softcap,
            temporal_identity_policy=config.temporal_identity_policy,
            enabled=self.enabled,
        )

        head_cfg = UnifiedHorizonHeadConfig(
            hidden_dim=self.hidden_dim,
            n_horizons=self.n_horizons,
            eps_ruin=config.eps_ruin,
            log_return_bound=config.log_return_bound,
            delta_scale=config.delta_scale,
            min_quantile_step=config.min_quantile_step,
            delta_softcap=config.delta_softcap,
            expm1_log_clamp=config.expm1_log_clamp,
            vr_min=config.vr_min,
            vr_max=config.vr_max,
        )

        # Isolate ALL V15 adapter weight initialization from global CPU & accelerator RNG so
        # constructing a wrapper never alters seeded backbone execution (even when seeded).
        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork_devices):
            if config.adapter_init_seed is not None:
                # Seed ONLY the forked CPU default_generator (NEVER torch.manual_seed which
                # touches accelerator device RNGs!).
                torch.default_generator.manual_seed(int(config.adapter_init_seed))
            self.era_adapter = DatasetEraAdapter(era_cfg)
            self.ssa_bridge = DualSSABridge(ssa_cfg)
            self.horizon_head = UnifiedHorizonHead(head_cfg)
        # Tamper-evident SHA-256 content-digest LRU provenance registries (zero tensor strong refs;
        # detects in-place tensor/dict mutation on BOTH MACState and dict states, authorizes
        # copy_state() / detach_state() / wrapper.step_matured(), and stays bounded on long runs!).
        self._mac_state_by_digest: OrderedDict[
            bytes,
            tuple[tuple[tuple[int, int, int, int] | None, ...], tuple[int | None, ...]],
        ] = OrderedDict()
        self._tracked_dict_by_full_digest: OrderedDict[bytes, _TrackedDictStateRecord] = (
            OrderedDict()
        )

    def reset_state_provenance(self) -> None:
        """Clear bounded SHA-256 state provenance registries (e.g. at epoch boundaries)."""
        self._mac_state_by_digest.clear()
        self._tracked_dict_by_full_digest.clear()

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.enabled = flag
        self.era_adapter.set_enabled(flag)
        self.ssa_bridge.set_enabled(flag)

    def v15_submodules(self) -> tuple[nn.Module, nn.Module, nn.Module]:
        return (self.era_adapter, self.ssa_bridge, self.horizon_head)

    def parameter_summary(self) -> dict[str, int]:
        """Return exact parameter counts broken down by backbone and each V15 adapter component."""

        def _count(mod: nn.Module, trainable_only: bool = False) -> int:
            return sum(
                p.numel() for p in mod.parameters() if (not trainable_only or p.requires_grad)
            )

        bb_tot = _count(self.backbone, False)
        bb_tr = _count(self.backbone, True)
        era_tot = _count(self.era_adapter, False)
        ssa_tot = _count(self.ssa_bridge, False)
        head_tot = _count(self.horizon_head, False)
        v15_tot = era_tot + ssa_tot + head_tot
        v15_tr = (
            _count(self.era_adapter, True)
            + _count(self.ssa_bridge, True)
            + _count(self.horizon_head, True)
        )
        return {
            "backbone_total": bb_tot,
            "backbone_trainable": bb_tr,
            "v15_era_adapter": era_tot,
            "v15_dual_ssa": ssa_tot,
            "v15_horizon_head": head_tot,
            "v15_total": v15_tot,
            "v15_trainable": v15_tr,
            "grand_total": bb_tot + v15_tot,
        }

    def semantic_config_dict(self) -> dict[str, Any]:
        """Return complete behavior-affecting config dict hashed into ``config_sha256``."""
        return {
            "v15_schema_version": V15_FAMILIES_SCHEMA_VERSION,
            "family_id": self.family_id,
            "v14_family_name": self.family_spec.v14_family_name,
            "champion_id": self.family_spec.champion_id,
            "dataset_era": self.dataset_era.value,
            "mode": self.data_mode.value,
            "hidden_dim": self.hidden_dim,
            "n_horizons": self.n_horizons,
            "horizon_slots": list(self.horizon_head.horizon_names),
            "horizon_ids": [int(h) for h in self.horizon_head.horizon_ids],
            "quantile_levels": [float(q) for q in self.horizon_head.config.quantile_levels],
            "eps_ruin": float(self.horizon_head.config.eps_ruin),
            "log_return_bound": float(self.horizon_head.config.log_return_bound),
            "delta_scale": float(self.horizon_head.config.delta_scale),
            "min_quantile_step": float(self.horizon_head.config.min_quantile_step),
            "delta_softcap": float(self.horizon_head.config.delta_softcap),
            "expm1_log_clamp": float(self.horizon_head.config.expm1_log_clamp),
            "vr_min": float(self.horizon_head.config.vr_min),
            "vr_max": float(self.horizon_head.config.vr_max),
            "num_modality_streams": int(self.era_adapter.config.num_modality_streams),
            "strict_single_market": bool(self.era_adapter.config.strict_single_market),
            "strict_single_instrument_type": bool(
                self.era_adapter.config.strict_single_instrument_type
            ),
            "enforce_invariant_columns": bool(self.era_adapter.config.enforce_invariant_columns),
            "reject_any_nonfinite": bool(self.era_adapter.config.reject_any_nonfinite),
            "partition_backbone_by_fm8": bool(self.config.partition_backbone_by_fm8),
            "temporal_identity_policy": str(self.ssa_bridge.temporal_identity_policy),
            "n_heads": int(self.ssa_bridge.n_heads),
            "n_kv_heads": int(self.ssa_bridge.n_kv_heads),
            "use_temporal_ssa": bool(self.ssa_bridge.use_temporal_ssa),
            "use_cross_sectional_ssa": bool(self.ssa_bridge.use_cross_sectional_ssa),
            "t_block_size": int(self.ssa_bridge.config.t_block_size),
            "t_top_k_blocks": int(self.ssa_bridge.config.t_top_k_blocks),
            "t_window_size": int(self.ssa_bridge.config.t_window_size),
            "t_dense_threshold": int(self.ssa_bridge.config.t_dense_threshold),
            "t_g_cmp_floor": float(self.ssa_bridge.config.t_g_cmp_floor),
            "cs_n_landmarks": int(self.ssa_bridge.config.cs_n_landmarks),
            "cs_k_peer": int(self.ssa_bridge.config.cs_k_peer),
            "cs_k_lead": int(self.ssa_bridge.config.cs_k_lead),
            "cs_d_idx": int(self.ssa_bridge.config.cs_d_idx),
            "cs_block_size": int(self.ssa_bridge.config.cs_block_size),
            "cs_dense_threshold": int(self.ssa_bridge.config.cs_dense_threshold),
            "cs_g_land_floor": float(self.ssa_bridge.config.cs_g_land_floor),
            "softcap": float(self.ssa_bridge.config.softcap),
            "use_pre_norm": bool(self.ssa_bridge.use_pre_norm),
            "preserve_phase_norm": bool(self.ssa_bridge.preserve_phase_norm),
            "agc_mode": self.family_spec.agc_mode,
            "backbone_semantic_config": _extract_backbone_semantic_config(self.backbone),
        }

    def checkpoint_metadata(self) -> dict[str, Any]:
        """Emit canonical V15 serialization metadata with complete semantic SHA-256 digest."""
        sem_cfg = self.semantic_config_dict()
        digest = _compute_semantic_config_sha256(sem_cfg)
        return {
            "v15_schema_version": sem_cfg["v15_schema_version"],
            "family_id": sem_cfg["family_id"],
            "v14_family_name": sem_cfg["v14_family_name"],
            "champion_id": sem_cfg["champion_id"],
            "dataset_era": sem_cfg["dataset_era"],
            "mode": sem_cfg["mode"],
            "hidden_dim": sem_cfg["hidden_dim"],
            "n_horizons": sem_cfg["n_horizons"],
            "horizon_slots": list(sem_cfg["horizon_slots"]),
            "horizon_ids": list(sem_cfg["horizon_ids"]),
            "enabled": self.enabled,
            "preserve_phase_norm": sem_cfg["preserve_phase_norm"],
            "agc_mode": sem_cfg["agc_mode"],
            "semantic_config": sem_cfg,
            "config_sha256": digest,
            "parameter_counts": self.parameter_summary(),
            "family_spec": self.family_spec.to_metadata_dict(),
        }

    def state_dict_with_metadata(self) -> dict[str, Any]:
        """Serialize model weights together with canonical V15 schema/family/era/mode metadata."""
        return {
            "v15_metadata": self.checkpoint_metadata(),
            "state_dict": self.state_dict(),
        }

    def load_state_dict_with_metadata(
        self,
        payload: Mapping[str, Any],
        *,
        strict: bool = True,
    ) -> Any:
        """Fail-closed checkpoint loader validating complete metadata, slot order, seal, and SHA."""
        meta = payload.get("v15_metadata")
        if not isinstance(meta, Mapping):
            raise ValueError("Checkpoint payload missing required 'v15_metadata' dictionary")

        required_keys = (
            "v15_schema_version",
            "family_id",
            "dataset_era",
            "mode",
            "n_horizons",
            "horizon_slots",
            "horizon_ids",
            "semantic_config",
            "config_sha256",
        )
        for req_k in required_keys:
            if req_k not in meta:
                raise ValueError(
                    f"Checkpoint metadata missing required field {req_k!r}; refusing unsafe load"
                )

        if meta["v15_schema_version"] != V15_FAMILIES_SCHEMA_VERSION:
            raise ValueError(
                f"Schema mismatch: checkpoint={meta['v15_schema_version']!r} != "
                f"expected={V15_FAMILIES_SCHEMA_VERSION!r}"
            )
        if meta["family_id"] != self.family_id:
            raise ValueError(
                f"Family mismatch: checkpoint={meta['family_id']!r} != wrapper={self.family_id!r}"
            )
        if meta["dataset_era"] != self.dataset_era.value:
            raise ValueError(
                f"Dataset era mismatch: checkpoint={meta['dataset_era']!r} != "
                f"wrapper={self.dataset_era.value!r}"
            )

        ckpt_mode = parse_data_mode(meta["mode"])
        # Defense-in-depth: NEVER allow loading a Mode B (>=2024) checkpoint into sealed Mode A!
        if self.data_mode == DataMode.MODE_A_PRE2024 and ckpt_mode != DataMode.MODE_A_PRE2024:
            raise ValueError(
                "MODE_A_PRE2024 SEAL VIOLATION: refusing to load MODE_B_LIVE_T0 checkpoint "
                "into a sealed MODE_A_PRE2024 model"
            )

        ckpt_n_h = meta["n_horizons"]
        if (
            isinstance(ckpt_n_h, bool)
            or not isinstance(ckpt_n_h, int)
            or ckpt_n_h != self.n_horizons
        ):
            raise ValueError(
                f"Horizon count mismatch: checkpoint={ckpt_n_h!r} != wrapper={self.n_horizons!r}"
            )

        ckpt_slots = meta["horizon_slots"]
        expected_slots = list(self.horizon_head.horizon_names)
        if not isinstance(ckpt_slots, (list, tuple)) or list(ckpt_slots) != expected_slots:
            raise ValueError(
                f"Horizon slot order mismatch: checkpoint={ckpt_slots!r} != "
                f"expected={expected_slots!r}"
            )

        ckpt_hids = meta["horizon_ids"]
        expected_hids = [int(h) for h in self.horizon_head.horizon_ids]
        if (
            not isinstance(ckpt_hids, (list, tuple))
            or any(isinstance(x, bool) or not isinstance(x, int) for x in ckpt_hids)
            or list(ckpt_hids) != expected_hids
        ):
            raise ValueError(
                f"Horizon wire IDs mismatch: checkpoint={ckpt_hids!r} != expected={expected_hids!r}"
            )

        ckpt_sem = meta["semantic_config"]
        if not isinstance(ckpt_sem, Mapping):
            raise ValueError("Checkpoint 'semantic_config' must be a Mapping")
        # Cross-verify top-level metadata fields agree 100% with semantic_config (no contradiction!)
        for mirror_k in (
            "v15_schema_version",
            "family_id",
            "dataset_era",
            "mode",
            "n_horizons",
            "horizon_slots",
            "horizon_ids",
        ):
            top_v = list(meta[mirror_k]) if isinstance(meta[mirror_k], tuple) else meta[mirror_k]
            sem_v = ckpt_sem.get(mirror_k)
            if top_v != sem_v:
                raise ValueError(
                    f"CHECKPOINT METADATA CONTRADICTION: top-level {mirror_k}={top_v!r} != "
                    f"semantic_config[{mirror_k!r}]={sem_v!r}"
                )
        ckpt_sha = meta["config_sha256"]
        if not isinstance(ckpt_sha, str) or len(ckpt_sha) != 64:
            raise ValueError(f"Invalid checkpoint config_sha256: {ckpt_sha!r}")

        recomputed_ckpt_sha = _compute_semantic_config_sha256(ckpt_sem)
        if recomputed_ckpt_sha != ckpt_sha:
            raise ValueError(
                "CHECKPOINT METADATA INTEGRITY VIOLATION: config_sha256 does not match "
                f"semantic_config (recorded={ckpt_sha}, recomputed={recomputed_ckpt_sha})"
            )

        expected_sem = self.semantic_config_dict()
        # Allow clean Mode A -> Mode B promotion while still verifying every other semantic knob
        comparable_ckpt_sem = dict(ckpt_sem)
        comparable_expected_sem = dict(expected_sem)
        if self.data_mode == DataMode.MODE_B_LIVE_T0 and ckpt_mode == DataMode.MODE_A_PRE2024:
            comparable_ckpt_sem["mode"] = self.data_mode.value

        if comparable_ckpt_sem != comparable_expected_sem:
            diffs = {
                k: (comparable_ckpt_sem.get(k), comparable_expected_sem.get(k))
                for k in sorted(set(comparable_ckpt_sem) | set(comparable_expected_sem))
                if comparable_ckpt_sem.get(k) != comparable_expected_sem.get(k)
            }
            raise ValueError(
                f"CHECKPOINT SEMANTIC CONFIG MISMATCH: refusing to load incompatible config "
                f"diffs={diffs}"
            )

        if self.data_mode == ckpt_mode:
            expected_sha = _compute_semantic_config_sha256(expected_sem)
            if ckpt_sha != expected_sha:
                raise ValueError(
                    f"CHECKPOINT DIGEST MISMATCH: checkpoint={ckpt_sha} != expected={expected_sha}"
                )

        sd = payload.get("state_dict")
        if not isinstance(sd, Mapping):
            raise ValueError("Checkpoint payload missing 'state_dict'")
        return self.load_state_dict(sd, strict=strict)

    def _prepare_for_feature_compare(
        self,
        cand: Tensor,
        valid_mask: Tensor,
        *,
        reject_nonfinite: bool,
        name: str,
    ) -> Tensor:
        """Check finiteness and sanitize ONLY padded non-finite entries when allowed."""
        if not (cand.is_floating_point() or cand.is_complex()):
            return cand
        fin = torch.isfinite(cand)
        if bool(fin.all().item()):
            return cand
        if reject_nonfinite:
            raise ValueError(f"NON-FINITE {name} tensor passed to wrapper")
        vm_dev = valid_mask.to(device=cand.device, dtype=torch.bool)
        vm_exp = vm_dev.unsqueeze(-1).expand_as(cand)
        if bool(((~fin) & vm_exp).any().item()):
            raise ValueError(f"NON-FINITE active values in {name} tensor passed to wrapper")
        return torch.where(fin, cand, torch.zeros_like(cand))

    def _validate_backbone_input_matches_batch(
        self,
        backbone_input: Any,
        typed_batch: TypedEraBatch,
        *,
        explicit_features: Tensor | None = None,
    ) -> None:
        """Fail closed if a prebuilt ``typed_batch`` does not align with ``backbone_input``."""
        b, t, n = typed_batch.shape_btn
        f_dim = int(typed_batch.features.shape[-1])
        reject_nonfinite = bool(self.era_adapter.config.reject_any_nonfinite)
        vm = typed_batch.valid_mask
        # Sanitize padded non-finite entries on BOTH sides when reject_any_nonfinite=False so
        # prebuilt batches containing padded NaNs compare cleanly against their own raw inputs!
        auth_feat_4d = self._prepare_for_feature_compare(
            typed_batch.features, vm, reject_nonfinite=reject_nonfinite, name="typed_batch.features"
        )

        if explicit_features is not None:
            if _is_asset_first_segment_tensor(explicit_features, self.backbone, b=b, t=t, n=n):
                if explicit_features.is_floating_point() or explicit_features.is_complex():
                    fin_ef = torch.isfinite(explicit_features)
                    if not bool(fin_ef.all().item()):
                        if reject_nonfinite:
                            raise ValueError(
                                "NON-FINITE explicit features tensor passed to wrapper"
                            )
                        vm_ef = vm[0, 0].to(device=explicit_features.device).view(n, 1, 1)
                        if bool(((~fin_ef) & vm_ef).any().item()):
                            raise ValueError(
                                "NON-FINITE active values in explicit segment features"
                            )
                ef_last = self._prepare_for_feature_compare(
                    explicit_features[:, -1, :],
                    vm[0, 0],
                    reject_nonfinite=reject_nonfinite,
                    name="explicit features",
                )
                if int(ef_last.shape[-1]) != f_dim or not _tensors_equal_exact(
                    ef_last,
                    auth_feat_4d[0, 0],
                ):
                    raise ValueError(
                        "PREBUILT BATCH MISMATCH: explicit segment features[:, -1, :] differs "
                        "from typed_batch.features"
                    )
            else:
                feat_4d, _ = _lift_tensor_to_4d(explicit_features)
                if feat_4d.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: features spatial shape "
                        f"{tuple(feat_4d.shape[:3])} != typed_batch {typed_batch.shape_btn}"
                    )
                feat_cmp = self._prepare_for_feature_compare(
                    feat_4d, vm, reject_nonfinite=reject_nonfinite, name="explicit features"
                )
                if int(feat_cmp.shape[-1]) != f_dim or not _tensors_equal_exact(
                    feat_cmp,
                    auth_feat_4d,
                ):
                    raise ValueError(
                        "PREBUILT BATCH MISMATCH: explicit features tensor differs from "
                        "typed_batch.features"
                    )

        if isinstance(backbone_input, Tensor):
            if backbone_input.ndim not in (2, 3, 4):
                raise ValueError(
                    f"PREBUILT BATCH MISMATCH: backbone_input has unsupported rank "
                    f"{backbone_input.ndim} (shape {tuple(backbone_input.shape)}); expected rank "
                    f"2, 3, or 4 matching typed_batch {typed_batch.shape_btn}"
                )
            # Unambiguous asset-first single-decision segment detection (works even for N==S!)
            is_asset_first_segment = _is_asset_first_segment_tensor(
                backbone_input, self.backbone, b=b, t=t, n=n
            )
            if is_asset_first_segment:
                if backbone_input.is_floating_point() or backbone_input.is_complex():
                    fin_seg = torch.isfinite(backbone_input)
                    if not bool(fin_seg.all().item()):
                        if reject_nonfinite:
                            raise ValueError("NON-FINITE backbone_input tensor passed to wrapper")
                        vm_seg = vm[0, 0].to(device=backbone_input.device).view(n, 1, 1)
                        if bool(((~fin_seg) & vm_seg).any().item()):
                            raise ValueError(
                                "NON-FINITE active values in segment backbone_input tensor"
                            )
                seg_last = self._prepare_for_feature_compare(
                    backbone_input[:, -1, :],
                    vm[0, 0],
                    reject_nonfinite=reject_nonfinite,
                    name="backbone_input",
                )
                if int(seg_last.shape[-1]) != f_dim or not _tensors_equal_exact(
                    seg_last,
                    auth_feat_4d[0, 0],
                ):
                    raise ValueError(
                        "PREBUILT BATCH MISMATCH: segment backbone_input[:, -1, :] does not "
                        "match typed_batch.features"
                    )
            else:
                in_4d, _ = _lift_tensor_to_4d(backbone_input)
                if in_4d.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: backbone_input spatial shape "
                        f"{tuple(in_4d.shape[:3])} != typed_batch {typed_batch.shape_btn}"
                    )
                in_cmp = self._prepare_for_feature_compare(
                    in_4d, vm, reject_nonfinite=reject_nonfinite, name="backbone_input"
                )
                if int(in_cmp.shape[-1]) != f_dim or not _tensors_equal_exact(
                    in_cmp,
                    auth_feat_4d,
                ):
                    raise ValueError(
                        "PREBUILT BATCH MISMATCH: backbone_input tensor does not match "
                        "typed_batch.features"
                    )
        elif isinstance(backbone_input, Mapping):

            def _check_nested_finiteness(
                val: Any, path_str: str, _seen: set[int] | None = None
            ) -> None:
                if isinstance(val, Tensor):
                    if not (val.is_floating_point() or val.is_complex()):
                        return
                    if bool(torch.isfinite(val).all().item()):
                        return
                    if reject_nonfinite:
                        raise ValueError(f"NON-FINITE tensor in {path_str} passed to wrapper")
                    fin_m = torch.isfinite(val)
                    vm_dev = vm.to(device=val.device)
                    if val.ndim == 0:
                        if bool(vm_dev.any().item()):
                            raise ValueError(
                                f"NON-FINITE active values in {path_str} passed to wrapper"
                            )
                        return
                    if val.ndim >= 3 and tuple(val.shape[:3]) == (b, t, n):
                        vm_align = vm_dev.view(b, t, n, *([1] * (val.ndim - 3)))
                    elif b == 1 and val.ndim >= 2 and tuple(val.shape[:2]) == (t, n):
                        vm_align = vm_dev[0].view(t, n, *([1] * (val.ndim - 2)))
                    elif b == 1 and t == 1 and val.ndim >= 3 and tuple(val.shape[:3]) == (1, 1, n):
                        vm_align = vm_dev[0, 0].view(1, 1, n, *([1] * (val.ndim - 3)))
                    elif b == 1 and t == 1 and val.ndim >= 2 and tuple(val.shape[:2]) == (1, n):
                        vm_align = vm_dev[0, 0].view(1, n, *([1] * (val.ndim - 2)))
                    elif int(val.shape[0]) == n:
                        vm_align = vm_dev.any(dim=(0, 1)).view(n, *([1] * (val.ndim - 1)))
                    else:
                        vm_align = torch.ones_like(fin_m, dtype=torch.bool)
                    if bool(((~fin_m) & vm_align).any().item()):
                        raise ValueError(
                            f"NON-FINITE active values in {path_str} passed to wrapper"
                        )
                    return
                if isinstance(val, float):
                    if not math.isfinite(val):
                        raise ValueError(
                            f"NON-FINITE scalar in {path_str} passed to wrapper: {val!r}"
                        )
                    return
                if isinstance(val, complex):
                    if not (math.isfinite(val.real) and math.isfinite(val.imag)):
                        raise ValueError(
                            f"NON-FINITE complex scalar in {path_str} passed to wrapper: {val!r}"
                        )
                    return
                if val is None or isinstance(
                    val,
                    (
                        bool,
                        int,
                        str,
                        bytes,
                        Enum,
                        type,
                        ModuleType,
                        nn.Module,
                        nn.Parameter,
                    ),
                ):
                    return
                seen = set() if _seen is None else _seen
                obj_id = id(val)
                if obj_id in seen:
                    return
                seen.add(obj_id)
                if isinstance(val, Mapping):
                    for sk, sv in val.items():
                        _check_nested_finiteness(sv, f"{path_str}[{sk!r}]", seen)
                    return
                if isinstance(val, (tuple, list, set, frozenset, deque)):
                    for idx_i, item in enumerate(val):
                        _check_nested_finiteness(item, f"{path_str}[{idx_i}]", seen)
                    return
                if is_dataclass(val) and not isinstance(val, type):
                    for f_dc in dataclass_fields(val):
                        _check_nested_finiteness(
                            getattr(val, f_dc.name), f"{path_str}.{f_dc.name}", seen
                        )
                    return
                if not isinstance(val, _OPAQUE_CALLABLE_TYPES):
                    if hasattr(val, "__dict__") and isinstance(val.__dict__, dict):
                        for attr_k, attr_v in val.__dict__.items():
                            _check_nested_finiteness(attr_v, f"{path_str}.{attr_k}", seen)
                    for s_name in _iter_object_slot_names(val):
                        if hasattr(val, s_name):
                            _check_nested_finiteness(
                                getattr(val, s_name), f"{path_str}.{s_name}", seen
                            )

            # 1. Recursively validate active finiteness across ALL Mapping values (incl. set/obj!)
            #    BEFORE enforcing the strict positive schema allowlist so active NaN never hides!
            for k_map, v_map in backbone_input.items():
                _check_nested_finiteness(v_map, f"backbone_input[{k_map!r}]")
                # 2. Strict positive schema allowlist: EVERY key MUST be in verified V14/V15 schema
                #    and EVERY value MUST be None, Tensor, or scalar primitive (never set/obj/dict!)
                is_known_key = (
                    k_map in _KNOWN_UNARY_ASSET_MAPPING_KEYS
                    or k_map in _KNOWN_SESSION_LEVEL_MAPPING_KEYS
                )
                if not is_known_key:
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: unauthorized Mapping key {k_map!r} "
                        "is outside the verified V14/V15 modality schema"
                    )
                if v_map is not None and not isinstance(v_map, (Tensor, bool, int, float, str)):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: Mapping key {k_map!r} must map directly to a "
                        f"Tensor or scalar primitive, not {type(v_map).__name__}"
                    )
                if not isinstance(v_map, Tensor) or v_map.ndim == 0:
                    continue
                if k_map in _KNOWN_SESSION_LEVEL_MAPPING_KEYS:
                    if v_map.ndim != 1:
                        raise ValueError(
                            f"PREBUILT BATCH MISMATCH: session-level key {k_map!r} must be 1D, "
                            f"got shape {tuple(v_map.shape)}"
                        )
                    continue
                if k_map == "horizon_mask" and v_map.ndim == 1:
                    continue
                if b == 1 and t == 1:
                    valid_shape = (
                        int(v_map.shape[0]) == n
                        or (v_map.ndim >= 2 and tuple(v_map.shape[:2]) == (1, n))
                        or (v_map.ndim >= 3 and tuple(v_map.shape[:3]) == (1, 1, n))
                    )
                else:
                    valid_shape = (
                        (v_map.ndim >= 3 and tuple(v_map.shape[:3]) == (b, t, n))
                        or (b == 1 and v_map.ndim >= 2 and tuple(v_map.shape[:2]) == (t, n))
                        or (
                            int(v_map.shape[0]) == n
                            and not (b > 1 and b == n)
                            and not (t > 1 and t == n)
                        )
                    )
                if not valid_shape:
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: backbone_input[{k_map!r}] shape "
                        f"{tuple(v_map.shape)} incompatible with "
                        f"typed_batch {typed_batch.shape_btn}"
                    )

            # 3. Whenever Mapping includes `asset_ids`, enforce exact WHOLE-TENSOR equality with
            # authoritative typed_batch.asset_uid (including padding rows == -1!).
            if "asset_ids" in backbone_input and backbone_input["asset_ids"] is not None:
                aid_in = backbone_input["asset_ids"]
                if not isinstance(aid_in, Tensor):
                    raise ValueError(
                        "PREBUILT BATCH MISMATCH: backbone_input['asset_ids'] must be a signed "
                        f"integer Tensor, got {type(aid_in).__name__}"
                    )
                aid_i64 = _assert_int_tensor(aid_in, "backbone_input['asset_ids']").to(
                    device=typed_batch.asset_uid.device
                )
                if aid_i64.shape == (n,) and b == 1 and t == 1:
                    aid_cmp = aid_i64.view(1, 1, n)
                elif aid_i64.shape == (1, n) and b == 1 and t == 1:
                    aid_cmp = aid_i64.view(1, 1, n)
                elif aid_i64.shape == (t, n) and b == 1:
                    aid_cmp = aid_i64.view(1, t, n)
                elif aid_i64.shape == (b, t, n):
                    aid_cmp = aid_i64
                else:
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: backbone_input['asset_ids'] shape "
                        f"{tuple(aid_i64.shape)} incompatible with "
                        f"typed_batch {typed_batch.shape_btn}"
                    )
                if not bool(torch.equal(aid_cmp, typed_batch.asset_uid)):
                    raise ValueError(
                        "PREBUILT BATCH MISMATCH: backbone_input['asset_ids'] disagrees with "
                        "typed_batch.asset_uid (all rows incl. padding -1 must match exactly)"
                    )

            # 4. Enforce exact promoted-precision alignment between EVERY present primary key
            # ("features", "prices") and typed_batch.features!
            matched_primary = False
            for key in ("features", "prices"):
                if key not in backbone_input:
                    continue
                cand = backbone_input[key]
                if not isinstance(cand, Tensor):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: backbone_input[{key!r}] must be a Tensor, "
                        f"got {type(cand).__name__}"
                    )
                if cand.ndim not in (2, 3, 4):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: backbone_input[{key!r}] has unsupported "
                        f"rank {cand.ndim} (shape {tuple(cand.shape)}); expected rank 2, 3, "
                        f"or 4 matching typed_batch {typed_batch.shape_btn}"
                    )
                c_4d, _ = _lift_tensor_to_4d(cand)
                if c_4d.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: backbone_input[{key!r}] spatial shape "
                        f"{tuple(c_4d.shape[:3])} != typed_batch {typed_batch.shape_btn}"
                    )
                c_cmp = self._prepare_for_feature_compare(
                    c_4d, vm, reject_nonfinite=reject_nonfinite, name=f"backbone_input[{key!r}]"
                )
                if int(c_cmp.shape[-1]) != f_dim or not _tensors_equal_exact(
                    c_cmp,
                    auth_feat_4d,
                ):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: backbone_input[{key!r}] does not match "
                        "typed_batch.features"
                    )
                matched_primary = True
            if not matched_primary:
                raise ValueError(
                    "PREBUILT BATCH MISMATCH: Mapping backbone_input lacks verifiable "
                    "'features' or 'prices' tensor matching typed_batch.features"
                )
        else:
            raise ValueError(
                f"PREBUILT BATCH MISMATCH: unsupported backbone_input type "
                f"{type(backbone_input).__name__}; expected Tensor or Mapping matching typed_batch"
            )

    def _enforce_lru_cap(self, reg: OrderedDict[bytes, Any]) -> None:
        cap = self.config.max_tracked_states
        if cap is not None:
            while len(reg) > cap:
                reg.popitem(last=False)

    def _record_mac_state(
        self,
        state_obj: Any,
        entity_keys: tuple[tuple[int, int, int, int] | None, ...],
        dec_ts: tuple[int | None, ...],
    ) -> None:
        """Record tamper-evident SHA-256 content-bound provenance for a native MACState."""
        digest = _state_content_digest(state_obj)
        self._mac_state_by_digest[digest] = (entity_keys, dec_ts)
        self._mac_state_by_digest.move_to_end(digest)
        self._enforce_lru_cap(self._mac_state_by_digest)

    def _lookup_mac_state(
        self, state_obj: Any
    ) -> tuple[tuple[tuple[int, int, int, int] | None, ...], tuple[int | None, ...]] | None:
        """Look up native MACState provenance by SHA-256 content digest (supports copy_state)."""
        digest = _state_content_digest(state_obj)
        rec = self._mac_state_by_digest.get(digest)
        if rec is not None:
            self._mac_state_by_digest.move_to_end(digest)
        return rec

    def _record_dict_state(
        self,
        state_obj: Mapping[str, Any],
        entity_keys: tuple[tuple[int, int, int, int] | None, ...],
        dec_ts: tuple[int | None, ...],
        valid_parts: frozenset[int],
        *,
        partition_columns: tuple[tuple[int, tuple[int, ...]], ...] = (),
        cutoff_elig_columns: tuple[tuple[int, tuple[tuple[int, tuple[int, ...]], ...]], ...] = (),
    ) -> None:
        """Record tamper-evident SHA-256 content-bound provenance for an emitted state dict."""
        if not partition_columns and len(valid_parts) == 1:
            p0 = next(iter(valid_parts))
            cols0 = tuple(i for i, ek in enumerate(entity_keys) if ek is not None)
            partition_columns = ((p0, cols0),)
        if not cutoff_elig_columns and len(valid_parts) == 1:
            p0 = next(iter(valid_parts))
            cols0 = tuple(i for i, ek in enumerate(entity_keys) if ek is not None)
            active_d = [dec_ts[i] for i in cols0 if dec_ts[i] is not None]
            if active_d:
                cutoff_elig_columns = ((p0, ((max(active_d), cols0),)),)
        full_d = _state_content_digest(state_obj)
        rec = _TrackedDictStateRecord(
            entity_keys=entity_keys,
            dec_ts=dec_ts,
            valid_parts=valid_parts,
            partition_columns=partition_columns,
            cutoff_elig_columns=cutoff_elig_columns,
        )
        self._tracked_dict_by_full_digest[full_d] = rec
        self._tracked_dict_by_full_digest.move_to_end(full_d)
        self._enforce_lru_cap(self._tracked_dict_by_full_digest)

    def _resolve_dict_state_record(
        self, state_obj: Mapping[str, Any]
    ) -> _TrackedDictStateRecord | None:
        """Resolve & verify exact SHA-256 content-digest provenance (zero forged backdoors)."""
        if len(state_obj) == 0:
            return None
        full_d = _state_content_digest(state_obj)
        rec = self._tracked_dict_by_full_digest.get(full_d)
        if rec is not None:
            self._tracked_dict_by_full_digest.move_to_end(full_d)
            return rec
        raise ValueError(
            "UNTRACKED NON-INITIAL STATE DICT VIOLATION: refusing untracked or tampered non-empty "
            "dict state without verified FM-8 partition, entity, and decision clock provenance "
            "(use wrapper.step_matured(...) for causal maturation)"
        )

    def _validate_dict_state(
        self,
        state_obj: Mapping[str, Any],
        *,
        cur_keys: tuple[tuple[int, int, int, int] | None, ...],
        cur_dec_ts: tuple[int | None, ...],
        cur_parts: frozenset[int],
    ) -> _TrackedDictStateRecord | None:
        """Fail closed on cross-market, cross-entity, backward-time, tampered, or untracked dict."""
        rec = self._resolve_dict_state_record(state_obj)
        if rec is None:
            return None
        if cur_parts != rec.valid_parts:
            raise ValueError(
                f"FM-8 CROSS-MARKET STATE REUSE VIOLATION: state from partitions "
                f"{sorted(rec.valid_parts)} cannot be reused on partitions {sorted(cur_parts)}"
            )
        if cur_keys != rec.entity_keys:
            raise ValueError(
                "STATE ENTITY MISMATCH: dict state entities do not match current batch entities; "
                "refusing positional weight carryover across distinct/reordered assets"
            )
        for col_i, ck in enumerate(cur_keys):
            if ck is None:
                continue
            prev_d = rec.dec_ts[col_i]
            cur_d = cur_dec_ts[col_i]
            if prev_d is not None and cur_d is not None and cur_d < prev_d:
                raise ValueError(
                    f"STATE TEMPORAL CAUSALITY VIOLATION: entity {ck} dict state from "
                    f"decision_ts_ns={prev_d} reused at earlier decision_ts_ns={cur_d}"
                )
        return rec

    def _select_causal_dict_state_for_cutoff(
        self,
        state_obj: Mapping[str, Any],
        *,
        rec: _TrackedDictStateRecord | None,
        part_id: int,
        d_cut: int,
        part_idx: list[int],
        elig_cols: list[int],
        n_total: int,
        dev: torch.device,
    ) -> Mapping[str, Any]:
        """Select a strictly causal (``prev_cut <= d_cut``) per-FM8-partition dict state."""
        if len(state_obj) == 0:
            return {}
        n_p = len(part_idx)
        fm8_cut_sts = state_obj.get("fm8_cutoff_states")
        if isinstance(fm8_cut_sts, Mapping) and part_id in fm8_cut_sts:
            cut_map = fm8_cut_sts[part_id]
            if isinstance(cut_map, Mapping) and cut_map:
                eligible_prev_cuts = [int(c) for c in cut_map.keys() if int(c) <= int(d_cut)]
                if not eligible_prev_cuts:
                    return {}
                best_cut = max(eligible_prev_cuts)
                raw_cut_st = cut_map[best_cut]
                clean_cut_st = {
                    sk: sv for sk, sv in raw_cut_st.items() if sk not in _WRAPPER_STATE_META_KEYS
                }
                prev_elig: tuple[int, ...] | None = None
                if rec is not None:
                    cut_elig_by_p = dict(rec.cutoff_elig_columns)
                    if part_id in cut_elig_by_p:
                        prev_elig = dict(cut_elig_by_p[part_id]).get(best_cut)
                if prev_elig is None or list(prev_elig) == elig_cols:
                    return clean_cut_st
                prev_pos = {col_i: pos for pos, col_i in enumerate(prev_elig)}
                if all(col_i in prev_pos for col_i in elig_cols):
                    sel_t = torch.tensor(
                        [prev_pos[col_i] for col_i in elig_cols], dtype=torch.long, device=dev
                    )
                    return _slice_state_dict(clean_cut_st, sel_t, len(prev_elig))
                # Newly entered asset not in prev_elig: keep causal session keys from clean_cut_st
                # and zero-align per-asset tensors strictly from prev_elig (ZERO future leak!).
                n_prev = len(prev_elig)
                aligned_st: dict[str, Any] = {}
                for sk, sv in clean_cut_st.items():
                    if (
                        sk not in _SESSION_LEVEL_STATE_KEYS
                        and isinstance(sv, Tensor)
                        and sv.ndim >= 1
                        and int(sv.shape[0]) == n_prev
                    ):
                        buf = sv.new_zeros((len(elig_cols), *sv.shape[1:]))
                        dst_i = [idx for idx, c in enumerate(elig_cols) if c in prev_pos]
                        src_i = [prev_pos[c] for c in elig_cols if c in prev_pos]
                        if dst_i:
                            buf = buf.index_put(
                                (torch.tensor(dst_i, dtype=torch.long, device=sv.device),),
                                sv.index_select(
                                    0, torch.tensor(src_i, dtype=torch.long, device=sv.device)
                                ),
                            )
                        aligned_st[sk] = buf
                    else:
                        aligned_st[sk] = sv
                return aligned_st

        fm8_sts = state_obj.get("fm8_partition_states")
        if isinstance(fm8_sts, Mapping) and part_id in fm8_sts:
            part_st = {
                sk: sv for sk, sv in fm8_sts[part_id].items() if sk not in _WRAPPER_STATE_META_KEYS
            }
            if len(elig_cols) == n_p:
                return part_st
            elig_local_t = torch.tensor(
                [part_idx.index(i) for i in elig_cols],
                dtype=torch.long,
                device=dev,
            )
            return _slice_state_dict(part_st, elig_local_t, n_p)

        sub_st = {sk: sv for sk, sv in state_obj.items() if sk not in _WRAPPER_STATE_META_KEYS}
        elig_t = torch.tensor(elig_cols, dtype=torch.long, device=dev)
        return _slice_state_dict(sub_st, elig_t, n_total)

    @staticmethod
    def detach_state(state: Any) -> Any:
        """Recursively detach all Tensors across arbitrary nested state depth (preserves SHA-256).

        Works for multi-market/unequal-clock F5/F3 dict states (detaching deeply nested
        ``fm8_partition_states`` & ``fm8_cutoff_states``) AND native Titans ``MACState``
        dataclasses without invalidating SHA-256 provenance digests!
        """
        if state is None:
            return None
        if isinstance(state, Tensor):
            return state.detach()
        if isinstance(state, Mapping):
            rebuilt = {k: V15FamilyAdapterWrapper.detach_state(v) for k, v in state.items()}
            return _rebuild_mapping(state, rebuilt)
        if isinstance(state, list):
            return [V15FamilyAdapterWrapper.detach_state(item) for item in state]
        if isinstance(state, tuple):
            items = tuple(V15FamilyAdapterWrapper.detach_state(item) for item in state)
            if type(state) is not tuple and hasattr(state, "_fields"):
                return type(state)(*items)
            return items
        if is_dataclass(state) and not isinstance(state, type):
            rebuilt_dc = {
                f.name: V15FamilyAdapterWrapper.detach_state(getattr(state, f.name))
                for f in dataclass_fields(state)
            }
            return type(state)(**rebuilt_dc)
        return state

    def step_matured(
        self,
        state: Mapping[str, Any] | None,
        *,
        matured_batch: Mapping[str, Any] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        matured_ach: Tensor | None = None,
        matured_ne: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        **extra_kwargs: Any,
    ) -> dict[str, Any]:
        """Execute strictly FM-8-isolated & cutoff-causal ``step_matured`` with SHA-256 tracking.

        When ``self.enabled=False``, delegates directly to ``self.backbone.step_matured(...)``.
        When ``self.enabled=True``, verifies exact SHA-256 provenance of ``state``, enforces strict
        IEEE FP32/FP64 & finiteness on matured tensors/batches/kwargs, executes maturation
        independently per FM-8 partition and per causal cutoff bucket ONLY over rows with
        ``decision_ts_ns <= d_cut`` (never feeding future-decision targets backward even when
        ``pub < dec``!), slices ``extra_kwargs`` cleanly, updates ``fm8_partition_states``,
        ``fm8_cutoff_states``, and top-level fields, and registers fresh exact SHA-256 digests.
        """
        _assert_no_autocast_active("V15FamilyAdapterWrapper.step_matured")
        if not hasattr(self.backbone, "step_matured"):
            raise TypeError(
                f"Wrapped backbone {type(self.backbone).__name__} does not implement step_matured()"
            )
        bb_step_fn = self.backbone.step_matured
        sig = inspect.signature(bb_step_fn)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        accepted_params = set(sig.parameters.keys())

        if not self.enabled:
            call_kw: dict[str, Any] = {"matured_targets": matured_targets, **extra_kwargs}
            for k_opt, v_opt in (
                ("matured_batch", matured_batch),
                ("matured_preds", matured_preds),
                ("matured_ach", matured_ach),
                ("matured_ne", matured_ne),
                ("asset_ids", asset_ids),
                ("keep_grad", keep_grad),
            ):
                if v_opt is not None or k_opt == "keep_grad":
                    if accepts_var_kw or k_opt in accepted_params:
                        call_kw[k_opt] = v_opt
            if any(_contains_panel_aligned(v) for v in call_kw.values()):
                call_kw = {k: _unwrap_panel_aligned_passthrough(v) for k, v in call_kw.items()}
            return bb_step_fn(state, **call_kw)  # type: ignore[return-value]

        if not isinstance(state, Mapping) or len(state) == 0:
            raise ValueError(
                "UNTRACKED NON-INITIAL STATE DICT VIOLATION: wrapper.step_matured requires a "
                "tracked non-empty state dict emitted by wrapper.forward()"
            )
        out_err_flag_m: Tensor | None = extra_kwargs.pop("out_err_flag", None)
        rec = self._resolve_dict_state_record(state)
        if rec is None:
            raise RuntimeError("Internal invariant violation: tracked state record is None")
        n_total = len(rec.entity_keys)
        active_cols = [i for i, ek in enumerate(rec.entity_keys) if ek is not None]
        reject_nonfinite = bool(self.config.reject_any_nonfinite)

        # Strict #1934 pure IEEE FP32/FP64 + finiteness enforcement on matured_targets
        matured_targets = _assert_float_ieee_tensor(matured_targets, "matured_targets")
        if matured_targets.ndim < 1 or int(matured_targets.shape[0]) != n_total:
            raise ValueError(
                f"matured_targets shape {tuple(matured_targets.shape)} incompatible with "
                f"tracked state asset count N={n_total}"
            )

        def _assert_matured_tensor_finite(t_val: Tensor, name: str) -> None:
            if not (t_val.is_floating_point() or t_val.is_complex()):
                return
            if reject_nonfinite:
                _record_or_raise_device_flag(
                    ~torch.isfinite(t_val).all(),
                    f"NON-FINITE MATURED INPUT: {name} contains NaN/Inf",
                    out_err_flag=out_err_flag_m,
                    bit=1,
                )
                return
            if not active_cols:
                return
            if t_val.ndim >= 1 and int(t_val.shape[0]) == n_total:
                act_t = t_val.index_select(
                    0, torch.tensor(active_cols, dtype=torch.long, device=t_val.device)
                )
            else:
                act_t = t_val
            _record_or_raise_device_flag(
                ~torch.isfinite(act_t).all(),
                f"NON-FINITE MATURED INPUT: active rows in {name} contain NaN/Inf",
                out_err_flag=out_err_flag_m,
                bit=2,
            )

        def _assert_matured_tree_finite(
            val: Any, path_str: str, _seen: set[int] | None = None
        ) -> None:
            if isinstance(val, Tensor):
                if val.is_floating_point():
                    _assert_float_ieee_tensor(val, path_str)
                _assert_matured_tensor_finite(val, path_str)
                return
            if isinstance(val, float):
                if not math.isfinite(val):
                    raise ValueError(f"NON-FINITE scalar in {path_str}: {val!r}")
                return
            if isinstance(val, complex):
                if not (math.isfinite(val.real) and math.isfinite(val.imag)):
                    raise ValueError(f"NON-FINITE complex scalar in {path_str}: {val!r}")
                return
            if val is None or isinstance(
                val, (bool, int, str, bytes, Enum, type, ModuleType, nn.Module, nn.Parameter)
            ):
                return
            seen = set() if _seen is None else _seen
            oid = id(val)
            if oid in seen:
                return
            seen.add(oid)
            if isinstance(val, Mapping):
                for sk, sv in val.items():
                    _assert_matured_tree_finite(sv, f"{path_str}[{sk!r}]", seen)
            elif isinstance(val, (tuple, list, set, frozenset, deque)):
                for idx_i, item in enumerate(val):
                    _assert_matured_tree_finite(item, f"{path_str}[{idx_i}]", seen)
            elif is_dataclass(val) and not isinstance(val, type):
                for f_dc in dataclass_fields(val):
                    _assert_matured_tree_finite(
                        getattr(val, f_dc.name), f"{path_str}.{f_dc.name}", seen
                    )
            elif not isinstance(val, _OPAQUE_CALLABLE_TYPES):
                if hasattr(val, "__dict__") and isinstance(val.__dict__, dict):
                    for ak, av in val.__dict__.items():
                        _assert_matured_tree_finite(av, f"{path_str}.{ak}", seen)
                for s_name in _iter_object_slot_names(val):
                    if hasattr(val, s_name):
                        _assert_matured_tree_finite(
                            getattr(val, s_name), f"{path_str}.{s_name}", seen
                        )

        _assert_matured_tensor_finite(matured_targets, "matured_targets")
        for opt_name, opt_val in (
            ("matured_preds", matured_preds),
            ("matured_ach", matured_ach),
            ("matured_ne", matured_ne),
        ):
            if opt_val is not None:
                _assert_float_ieee_tensor(opt_val, opt_name)
                _assert_matured_tensor_finite(opt_val, opt_name)

        auth_uid_list = [ek[2] if ek is not None else -1 for ek in rec.entity_keys]
        auth_aids = torch.tensor(auth_uid_list, dtype=torch.int64, device=matured_targets.device)
        if asset_ids is not None:
            aid_chk = _assert_int_tensor(asset_ids, "asset_ids").to(device=matured_targets.device)
            if aid_chk.shape != (n_total,):
                raise ValueError(
                    f"asset_ids shape {tuple(aid_chk.shape)} != tracked state ({n_total},)"
                )
            if not bool(torch.equal(aid_chk, auth_aids)):
                raise ValueError(
                    "STATE ENTITY MISMATCH: asset_ids passed to wrapper.step_matured disagree "
                    "with tracked state entity provenance"
                )

        if matured_batch is not None:
            if not isinstance(matured_batch, Mapping):
                raise TypeError(
                    f"matured_batch must be a Mapping or None, got {type(matured_batch).__name__}"
                )
            for k_mb, v_mb in matured_batch.items():
                _assert_matured_tree_finite(v_mb, f"matured_batch[{k_mb!r}]")
                is_known_mb = (
                    k_mb in _KNOWN_UNARY_ASSET_MAPPING_KEYS
                    or k_mb in _KNOWN_SESSION_LEVEL_MAPPING_KEYS
                )
                if not is_known_mb:
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: unauthorized matured_batch key {k_mb!r} "
                        "is outside the verified V14/V15 modality schema"
                    )
                if v_mb is not None and not isinstance(v_mb, (Tensor, bool, int, float, str)):
                    raise ValueError(
                        f"PREBUILT BATCH MISMATCH: matured_batch[{k_mb!r}] must map directly to "
                        f"a Tensor or scalar primitive, not {type(v_mb).__name__}"
                    )
                if isinstance(v_mb, Tensor) and v_mb.ndim >= 1:
                    if k_mb in _KNOWN_SESSION_LEVEL_MAPPING_KEYS:
                        if v_mb.ndim != 1:
                            raise ValueError(
                                f"PREBUILT BATCH MISMATCH: matured_batch[{k_mb!r}] must be 1D, "
                                f"got shape {tuple(v_mb.shape)}"
                            )
                    elif not (k_mb == "horizon_mask" and v_mb.ndim == 1):
                        if int(v_mb.shape[0]) != n_total:
                            raise ValueError(
                                f"PREBUILT BATCH MISMATCH: matured_batch[{k_mb!r}] shape "
                                f"{tuple(v_mb.shape)} incompatible with tracked state N={n_total}"
                            )
            if "asset_ids" in matured_batch and matured_batch["asset_ids"] is not None:
                mb_aid = matured_batch["asset_ids"]
                if not isinstance(mb_aid, Tensor):
                    raise ValueError(
                        "PREBUILT BATCH MISMATCH: matured_batch['asset_ids'] must be a signed "
                        f"integer Tensor, got {type(mb_aid).__name__}"
                    )
                mb_aid_i64 = _assert_int_tensor(mb_aid, "matured_batch['asset_ids']").to(
                    device=matured_targets.device
                )
                if mb_aid_i64.shape != (n_total,) or not bool(torch.equal(mb_aid_i64, auth_aids)):
                    raise ValueError(
                        "STATE ENTITY MISMATCH: matured_batch['asset_ids'] disagrees with "
                        "tracked state entity provenance"
                    )

        for k_ex, v_ex in extra_kwargs.items():
            _assert_matured_tree_finite(v_ex, f"extra_kwargs[{k_ex!r}]")
            self._assert_no_nested_non_initial_native_states(v_ex, b=1, t=1)

        def _slice_opt_tensor(t_opt: Tensor | None, col_t: Tensor) -> Tensor | None:
            if t_opt is None:
                return None
            if t_opt.ndim == 0:
                return t_opt
            valid_opt_shape = (
                int(t_opt.shape[0]) == n_total
                or (t_opt.ndim >= 2 and tuple(t_opt.shape[:2]) == (1, n_total))
                or (t_opt.ndim >= 3 and tuple(t_opt.shape[:3]) == (1, 1, n_total))
            )
            if not valid_opt_shape:
                raise ValueError(
                    f"MATURED TENSOR SHAPE MISMATCH: optional matured tensor shape "
                    f"{tuple(t_opt.shape)} incompatible with tracked state N={n_total}"
                )
            return _slice_asset_tree(t_opt, col_t, n_total, strict_kwargs=False)

        def _slice_matured_batch(
            mb: Mapping[str, Any] | None, col_t: Tensor, sub_aids: Tensor
        ) -> dict[str, Any] | None:
            if mb is None:
                return None
            out_mb: dict[str, Any] = {}
            for k_mb, v_mb in mb.items():
                if k_mb in _KNOWN_SESSION_LEVEL_MAPPING_KEYS or (
                    k_mb == "horizon_mask" and isinstance(v_mb, Tensor) and v_mb.ndim == 1
                ):
                    out_mb[k_mb] = v_mb
                else:
                    out_mb[k_mb] = _slice_asset_tree(v_mb, col_t, n_total, strict_kwargs=False)
            if "asset_ids" not in out_mb:
                out_mb["asset_ids"] = sub_aids
            return out_mb

        def _invoke_sub_step_matured(
            src_st: Mapping[str, Any],
            cols_tuple: tuple[int, ...],
            cutoff_ts: int,
        ) -> tuple[dict[str, Any], tuple[int, ...]]:
            # P0-1: NEVER feed targets for rows with decision_ts_ns > cutoff_ts into cut_dict_p[d_c]
            # (even if those peers were public earlier via pub_ts <= cutoff_ts < dec_ts!).
            causal_local = [
                loc_i
                for loc_i, g_i in enumerate(cols_tuple)
                if rec.dec_ts[g_i] is None or rec.dec_ts[g_i] <= cutoff_ts
            ]
            causal_cols = tuple(cols_tuple[loc_i] for loc_i in causal_local)
            clean_st = {sk: sv for sk, sv in src_st.items() if sk not in _WRAPPER_STATE_META_KEYS}
            if not causal_cols:
                return clean_st, ()
            if len(causal_local) != len(cols_tuple):
                loc_t = torch.tensor(causal_local, dtype=torch.long, device=matured_targets.device)
                clean_st = _slice_state_dict(clean_st, loc_t, len(cols_tuple))
            col_t = torch.tensor(list(causal_cols), dtype=torch.long, device=matured_targets.device)
            sub_aids = auth_aids.index_select(0, col_t)
            # P0-2: Slice EVERY value in extra_kwargs strictly per partition/cutoff!
            sliced_extra = {
                k_ex: _slice_asset_tree(v_ex, col_t, n_total, strict_kwargs=True)
                for k_ex, v_ex in extra_kwargs.items()
            }
            sub_kw: dict[str, Any] = {
                "matured_targets": matured_targets.index_select(0, col_t),
                **sliced_extra,
            }
            sub_mb = _slice_matured_batch(matured_batch, col_t, sub_aids)
            if sub_mb is not None and (accepts_var_kw or "matured_batch" in accepted_params):
                sub_kw["matured_batch"] = sub_mb
            for k_opt, t_opt in (
                ("matured_preds", _slice_opt_tensor(matured_preds, col_t)),
                ("matured_ach", _slice_opt_tensor(matured_ach, col_t)),
                ("matured_ne", _slice_opt_tensor(matured_ne, col_t)),
                ("asset_ids", sub_aids),
            ):
                if t_opt is not None and (accepts_var_kw or k_opt in accepted_params):
                    sub_kw[k_opt] = t_opt
            if accepts_var_kw or "keep_grad" in accepted_params:
                sub_kw["keep_grad"] = keep_grad
            res_st = bb_step_fn(clean_st, **sub_kw)
            if not isinstance(res_st, Mapping):
                raise TypeError(
                    f"backbone.step_matured must return a Mapping, got {type(res_st).__name__}"
                )
            return dict(res_st), causal_cols

        part_cols_map = dict(rec.partition_columns)
        cut_elig_map = dict(rec.cutoff_elig_columns)
        sorted_parts = sorted(rec.valid_parts)
        fm8_part_sts_in = state.get("fm8_partition_states")
        fm8_cut_sts_in = state.get("fm8_cutoff_states")

        total_buckets = sum(max(1, len(cut_elig_map.get(p, ()))) for p in sorted_parts)
        bb_snap = (
            _snapshot_backbone_mutable_state(self.backbone)
            if (len(sorted_parts) > 1 or total_buckets > 1)
            else None
        )
        new_part_states: dict[int, dict[str, Any]] = {}
        new_cutoff_states: dict[int, dict[int, dict[str, Any]]] = {}
        new_cutoff_elig_meta: list[tuple[int, tuple[tuple[int, tuple[int, ...]], ...]]] = []
        try:
            for p in sorted_parts:
                p_cols = part_cols_map.get(p, tuple(active_cols))
                p_cuts = cut_elig_map.get(p, ())
                if not p_cuts:
                    p_dec = [rec.dec_ts[i] for i in p_cols if rec.dec_ts[i] is not None]
                    p_cuts = ((max(p_dec) if p_dec else 0, p_cols),)
                if len(p_cuts) == 1:
                    d_c0, elig_c0 = p_cuts[0]
                    if (
                        isinstance(fm8_cut_sts_in, Mapping)
                        and isinstance(fm8_cut_sts_in.get(p), Mapping)
                        and d_c0 in fm8_cut_sts_in[p]
                    ):
                        src_st = fm8_cut_sts_in[p][d_c0]
                    elif isinstance(fm8_part_sts_in, Mapping) and p in fm8_part_sts_in:
                        src_st = fm8_part_sts_in[p]
                    else:
                        src_st = state
                    if bb_snap is not None:
                        _restore_backbone_mutable_state(bb_snap)
                    st_p_new, causal_c0 = _invoke_sub_step_matured(src_st, elig_c0, d_c0)
                    new_part_states[p] = st_p_new
                    new_cutoff_states[p] = {d_c0: st_p_new}
                    new_cutoff_elig_meta.append((p, ((d_c0, causal_c0),)))
                else:
                    cut_dict_p: dict[int, dict[str, Any]] = {}
                    cut_elig_p_new: list[tuple[int, tuple[int, ...]]] = []
                    for d_c, elig_c in p_cuts:
                        if (
                            isinstance(fm8_cut_sts_in, Mapping)
                            and isinstance(fm8_cut_sts_in.get(p), Mapping)
                            and d_c in fm8_cut_sts_in[p]
                        ):
                            src_c = fm8_cut_sts_in[p][d_c]
                        elif isinstance(fm8_part_sts_in, Mapping) and p in fm8_part_sts_in:
                            src_c = fm8_part_sts_in[p]
                        else:
                            src_c = state
                        if bb_snap is not None:
                            _restore_backbone_mutable_state(bb_snap)
                        cut_st_new, causal_c = _invoke_sub_step_matured(src_c, elig_c, d_c)
                        cut_dict_p[d_c] = cut_st_new
                        cut_elig_p_new.append((d_c, causal_c))
                    new_cutoff_states[p] = cut_dict_p
                    new_cutoff_elig_meta.append((p, tuple(cut_elig_p_new)))
                    latest_cut_st = cut_dict_p[p_cuts[-1][0]]
                    if isinstance(fm8_part_sts_in, Mapping) and isinstance(
                        fm8_part_sts_in.get(p), Mapping
                    ):
                        base_p = {
                            sk: sv
                            for sk, sv in fm8_part_sts_in[p].items()
                            if sk not in _WRAPPER_STATE_META_KEYS
                        }
                    else:
                        base_p = {
                            sk: sv for sk, sv in state.items() if sk not in _WRAPPER_STATE_META_KEYS
                        }
                    base_p.pop("last_x0_grad", None)
                    for mk in ("mem_3_state", "matured_steps", "last_mem_update_diag"):
                        if mk in latest_cut_st:
                            base_p[mk] = latest_cut_st[mk]
                    base_p["fm8_cutoff_states"] = {p: cut_dict_p}
                    new_part_states[p] = base_p
        finally:
            if bb_snap is not None:
                _restore_backbone_mutable_state(bb_snap)

        if len(sorted_parts) == 1 and len(new_cutoff_states[sorted_parts[0]]) == 1:
            p0 = sorted_parts[0]
            st_next = dict(new_part_states[p0])
            if "fm8_partition_states" in state:
                st_next["fm8_partition_states"] = {p0: new_part_states[p0]}
            if "fm8_cutoff_states" in state:
                st_next["fm8_cutoff_states"] = {p0: new_cutoff_states[p0]}
        else:
            st_next = {sk: sv for sk, sv in state.items() if sk not in _WRAPPER_STATE_META_KEYS}
            st_next.pop("last_x0_grad", None)
            if len(sorted_parts) == 1:
                p0 = sorted_parts[0]
                for mk in ("mem_3_state", "matured_steps", "last_mem_update_diag"):
                    if mk in new_part_states[p0]:
                        st_next[mk] = new_part_states[p0][mk]
            else:
                st_next.pop("mem_3_state", None)
                st_next.pop("last_mem_update_diag", None)
                ms_vals = [
                    new_part_states[p].get("matured_steps")
                    for p in sorted_parts
                    if "matured_steps" in new_part_states[p]
                ]
                if len(ms_vals) == len(sorted_parts) and all(v == ms_vals[0] for v in ms_vals):
                    st_next["matured_steps"] = ms_vals[0]
            st_next["fm8_partition_states"] = new_part_states
            st_next["fm8_cutoff_states"] = new_cutoff_states

        # Register fresh SHA-256 provenance for BOTH stitched state AND every partition sub-state!
        new_cut_meta_tuple = tuple(new_cutoff_elig_meta)
        new_cut_meta_map = dict(new_cut_meta_tuple)
        self._record_dict_state(
            st_next,
            rec.entity_keys,
            rec.dec_ts,
            rec.valid_parts,
            partition_columns=rec.partition_columns,
            cutoff_elig_columns=new_cut_meta_tuple,
        )
        for p in sorted_parts:
            p_cols = part_cols_map.get(p, tuple(active_cols))
            p_ek = tuple(rec.entity_keys[i] for i in p_cols)
            p_dt = tuple(rec.dec_ts[i] for i in p_cols)
            local_pos = {g_i: l_i for l_i, g_i in enumerate(p_cols)}
            p_cuts_local = tuple(
                (d_c, tuple(local_pos[g_i] for g_i in elig_c if g_i in local_pos))
                for d_c, elig_c in new_cut_meta_map.get(p, ())
            )
            self._record_dict_state(
                new_part_states[p],
                p_ek,
                p_dt,
                frozenset({p}),
                partition_columns=((p, tuple(range(len(p_cols)))),),
                cutoff_elig_columns=((p, p_cuts_local),) if p_cuts_local else (),
            )
        return st_next

    def _assert_no_nested_non_initial_native_states(
        self,
        obj: Any,
        *,
        b: int,
        t: int,
        _seen: set[int] | None = None,
    ) -> None:
        """Fail closed on ANY nested non-initial native state across ALL containers & objects."""
        if _is_known_native_state_dataclass(obj):
            if _is_exact_initial_native_state(self.backbone, obj):
                return
            raise ValueError(
                "UNTRACKED NON-INITIAL MAC_STATE VIOLATION: nested non-initial native state is "
                f"forbidden on panel (B={b}, T={t}); pass tracked MACState directly at top level"
            )
        if obj is None or isinstance(
            obj,
            (
                Tensor,
                bool,
                int,
                float,
                complex,
                str,
                bytes,
                Enum,
                type,
                ModuleType,
                nn.Module,
                nn.Parameter,
            ),
        ):
            return
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, Mapping):
            for sv in obj.values():
                self._assert_no_nested_non_initial_native_states(sv, b=b, t=t, _seen=seen)
            return
        if isinstance(obj, (tuple, list, set, frozenset, deque)):
            for item in obj:
                self._assert_no_nested_non_initial_native_states(item, b=b, t=t, _seen=seen)
            return
        if is_dataclass(obj) and not isinstance(obj, type):
            for f_dc in dataclass_fields(obj):
                self._assert_no_nested_non_initial_native_states(
                    getattr(obj, f_dc.name), b=b, t=t, _seen=seen
                )
            return
        if not isinstance(obj, _OPAQUE_CALLABLE_TYPES):
            if hasattr(obj, "__dict__") and isinstance(obj.__dict__, dict):
                for av in obj.__dict__.values():
                    self._assert_no_nested_non_initial_native_states(av, b=b, t=t, _seen=seen)
            for s_name in _iter_object_slot_names(obj):
                if hasattr(obj, s_name):
                    self._assert_no_nested_non_initial_native_states(
                        getattr(obj, s_name), b=b, t=t, _seen=seen
                    )

    def _remap_native_state_by_entity_keys(
        self,
        obj: Any,
        *,
        cur_keys: tuple[tuple[int, int, int, int] | None, ...],
        cur_dec_ts: tuple[int | None, ...],
        backbone_kwargs: Mapping[str, Any],
    ) -> tuple[Any, tuple[int | None, ...] | None]:
        """Validate SHA-256 provenance/causality & remap ``MACState`` by ``(mkt,inst,uid,ep)``."""
        if not _is_known_native_state_dataclass(obj):
            return obj, None
        prev_rec = self._lookup_mac_state(obj)
        if prev_rec is None:
            if _is_exact_initial_native_state(self.backbone, obj):
                return obj, tuple(None for _ in cur_keys)
            raise ValueError(
                "UNTRACKED NON-INITIAL MAC_STATE VIOLATION: refusing untracked or tampered "
                "non-initial native state (SHA-256 digest unrecognized and does not match "
                "backbone.initial_state)"
            )
        prev_keys, prev_dec_ts = prev_rec
        prev_index = {k: idx for idx, k in enumerate(prev_keys) if k is not None}
        aligned_prev_dec: list[int | None] = []
        for col_i, ck in enumerate(cur_keys):
            if ck is not None and ck in prev_index:
                prev_d = prev_dec_ts[prev_index[ck]]
                cur_d = cur_dec_ts[col_i]
                if prev_d is not None and cur_d is not None and cur_d < prev_d:
                    raise ValueError(
                        f"MAC_STATE TEMPORAL CAUSALITY VIOLATION: entity {ck} state from "
                        f"decision_ts_ns={prev_d} reused at earlier decision_ts_ns={cur_d}"
                    )
                aligned_prev_dec.append(prev_d)
            else:
                aligned_prev_dec.append(None)
        if prev_keys == cur_keys:
            return obj, tuple(aligned_prev_dec)
        n_cur = len(cur_keys)
        n_prev = len(prev_keys)
        diff_flag = bool(backbone_kwargs.get("differentiable", False))
        if not diff_flag and hasattr(obj, "memory") and hasattr(obj.memory, "weights"):
            diff_flag = any(isinstance(w, Tensor) and w.requires_grad for w in obj.memory.weights)
        per_col_states: list[Any] = []
        per_col_indices: list[Tensor] = []
        for col_i, ck in enumerate(cur_keys):
            if ck is not None and ck in prev_index:
                p_idx = torch.tensor([prev_index[ck]], dtype=torch.long)
                per_col_states.append(_slice_asset_tree(obj, p_idx, n_prev, strict_kwargs=False))
            else:
                if not hasattr(self.backbone, "initial_state"):
                    raise ValueError(
                        f"MAC_STATE IDENTITY MISMATCH: entity {ck} not found in tracked state "
                        "and backbone lacks initial_state()"
                    )
                fresh_1 = self.backbone.initial_state(1, differentiable=diff_flag)
                per_col_states.append(fresh_1)
            per_col_indices.append(torch.tensor([col_i], dtype=torch.long))
        return _reassemble_asset_tree(per_col_states, per_col_indices, n_cur), tuple(
            aligned_prev_dec
        )

    def _run_backbone_with_fm8_isolation(
        self,
        backbone_input: Any,
        backbone_args: tuple[Any, ...],
        backbone_kwargs: dict[str, Any],
        typed_batch: TypedEraBatch,
    ) -> tuple[Any, Tensor, tuple[Any, ...], Any]:
        """Run ``self.backbone`` with hard pre-backbone ``FM-8``, clock, & track isolation.

        Enforces three non-negotiable pre-backbone causal invariants:
        1. **FM-8 hard partitioning:** multi-``(market_id, instrument_type)`` batches are ALWAYS
           partitioned before ``self.backbone`` (``partition_backbone_by_fm8=False`` fails closed
           on multi-partition batches!).
        2. **Causal cross-asset clocks (`2B-P0-2`):** whenever assets in a same-market slice carry
           unequal clocks (``max(public_avail_ts_ns) > min(decision_ts_ns)``), queries are grouped
           by ``decision_ts_ns`` cutoff ``d_cut`` and see ONLY peers with ``public_avail <= d_cut``.
        3. **Active-universe-only temporal prefixes (`2B-P0-2`):** whenever columns swap across
           dates or new listings/delistings alter the active set across ``T``, each timestep
           ``t_i`` executes strictly over its active eligible universe on prefix ``0..t_i`` (never
           zero-padding future-listed assets into earlier session averages!).
        """
        b, t, n = typed_batch.shape_btn
        vm = typed_batch.valid_mask
        fm8_p = typed_batch.fm8_partition_id
        uid = typed_batch.asset_uid
        mkt = typed_batch.market_id
        inst = typed_batch.instrument_type
        ep = typed_batch.effective_listing_epoch_id
        dec_ts = typed_batch.decision_ts_ns
        pub_ts = (
            dec_ts if typed_batch.public_avail_ts_ns is None else typed_batch.public_avail_ts_ns
        )

        valid_parts = sorted({int(v) for v in fm8_p[vm].detach().cpu().tolist()})
        if len(valid_parts) > 1 and not self.config.partition_backbone_by_fm8:
            raise ValueError(
                "FM-8 ISOLATION VIOLATION: partition_backbone_by_fm8=False is forbidden on "
                f"multi-partition batches (found {len(valid_parts)} partitions: {valid_parts})"
            )

        if len(valid_parts) == 0:
            # All-masked panel: validate ANY passed native OR dict state BEFORE returning early
            # (never silently discard untracked/tampered states on all-padding calls!).
            dev = typed_batch.features.device
            dtype = typed_batch.features.dtype
            if (
                _is_asset_first_segment_tensor(backbone_input, self.backbone, b=b, t=t, n=n)
                and int(typed_batch.original_ndim) != 4
            ):
                h_zero = torch.zeros((n, self.hidden_dim), dtype=dtype, device=dev)
            else:
                orig_ndim = int(typed_batch.original_ndim)
                h_zero = _restore_tensor_rank(
                    torch.zeros((b, t, n, self.hidden_dim), dtype=dtype, device=dev),
                    orig_ndim,
                )
            preserved_state: Any = None
            for arg in backbone_args:
                if _is_known_native_state_dataclass(arg):
                    if self._lookup_mac_state(arg) is None and not _is_exact_initial_native_state(
                        self.backbone, arg
                    ):
                        raise ValueError(
                            "UNTRACKED NON-INITIAL MAC_STATE VIOLATION: refusing untracked "
                            "non-initial native state on all-padding call"
                        )
                    if preserved_state is None:
                        preserved_state = arg
                else:
                    self._assert_no_nested_non_initial_native_states(arg, b=b, t=t)
                    _unwrap_panel_aligned_tree(arg, b=b, t=t, n=n, invariant_cols=True)
                    if isinstance(backbone_input, Mapping) and isinstance(arg, Mapping):
                        self._resolve_dict_state_record(arg)
            for k_kw, val in backbone_kwargs.items():
                if _is_known_native_state_dataclass(val):
                    if self._lookup_mac_state(val) is None and not _is_exact_initial_native_state(
                        self.backbone, val
                    ):
                        raise ValueError(
                            "UNTRACKED NON-INITIAL MAC_STATE VIOLATION: refusing untracked "
                            "non-initial native state on all-padding call"
                        )
                    if preserved_state is None:
                        preserved_state = val
                else:
                    self._assert_no_nested_non_initial_native_states(val, b=b, t=t)
                    _unwrap_panel_aligned_tree(val, b=b, t=t, n=n, invariant_cols=True)
                    if k_kw == "state" and isinstance(val, Mapping):
                        self._resolve_dict_state_record(val)
            return {"final_hidden": h_zero}, h_zero, (), preserved_state

        # Validate ALL incoming dict & native states UNCONDITIONALLY for EVERY (B, T)!
        cur_entity_keys: tuple[tuple[int, int, int, int] | None, ...] | None = None
        cur_dec_ts: tuple[int | None, ...] | None = None
        cur_parts_set = frozenset(valid_parts)
        incoming_state_dec_ts: tuple[int | None, ...] | None = None
        incoming_dict_state_rec: _TrackedDictStateRecord | None = None

        if b == 1 and t == 1:
            cur_entity_keys = tuple(
                (
                    int(mkt[0, 0, i].item()),
                    int(inst[0, 0, i].item()),
                    int(uid[0, 0, i].item()),
                    int(ep[0, 0, i].item()),
                )
                if bool(vm[0, 0, i].item())
                else None
                for i in range(n)
            )
            cur_dec_ts = tuple(
                int(dec_ts[0, 0, i].item()) if bool(vm[0, 0, i].item()) else None for i in range(n)
            )
            if isinstance(backbone_input, Mapping):
                for arg in backbone_args:
                    if isinstance(arg, Mapping):
                        rec_d = self._validate_dict_state(
                            arg,
                            cur_keys=cur_entity_keys,
                            cur_dec_ts=cur_dec_ts,
                            cur_parts=cur_parts_set,
                        )
                        if rec_d is not None:
                            incoming_state_dec_ts = rec_d.dec_ts
                            incoming_dict_state_rec = rec_d
            st_kw = backbone_kwargs.get("state")
            if isinstance(st_kw, Mapping):
                rec_d = self._validate_dict_state(
                    st_kw,
                    cur_keys=cur_entity_keys,
                    cur_dec_ts=cur_dec_ts,
                    cur_parts=cur_parts_set,
                )
                if rec_d is not None:
                    incoming_state_dec_ts = rec_d.dec_ts
                    incoming_dict_state_rec = rec_d
            remapped_args: list[Any] = []
            for a in backbone_args:
                ra, mac_prev_d = self._remap_native_state_by_entity_keys(
                    a,
                    cur_keys=cur_entity_keys,
                    cur_dec_ts=cur_dec_ts,
                    backbone_kwargs=backbone_kwargs,
                )
                if mac_prev_d is not None:
                    incoming_state_dec_ts = mac_prev_d
                remapped_args.append(ra)
            backbone_args = tuple(remapped_args)
            remapped_kw: dict[str, Any] = {}
            for k, v in backbone_kwargs.items():
                rv, mac_prev_d = self._remap_native_state_by_entity_keys(
                    v,
                    cur_keys=cur_entity_keys,
                    cur_dec_ts=cur_dec_ts,
                    backbone_kwargs=backbone_kwargs,
                )
                if mac_prev_d is not None:
                    incoming_state_dec_ts = mac_prev_d
                remapped_kw[k] = rv
            backbone_kwargs = remapped_kw
            for a in backbone_args:
                if not _is_known_native_state_dataclass(a):
                    self._assert_no_nested_non_initial_native_states(a, b=b, t=t)
            for v in backbone_kwargs.values():
                if not _is_known_native_state_dataclass(v):
                    self._assert_no_nested_non_initial_native_states(v, b=b, t=t)
        else:
            # Multi-batch / multi-step panels (b > 1 or t > 1): fail closed on ANY non-empty dict
            # state or ANY non-exact-initial native MACState (incl. nested or forged zero-step!).
            for arg in backbone_args:
                self._assert_no_nested_non_initial_native_states(arg, b=b, t=t)
                if (
                    isinstance(backbone_input, Mapping)
                    and isinstance(arg, Mapping)
                    and len(arg) > 0
                ):
                    raise ValueError(
                        "UNTRACKED NON-INITIAL STATE DICT VIOLATION: non-empty dict state is "
                        f"forbidden on multi-step/multi-batch panel (B={b}, T={t})"
                    )
            for k_kw, v_kw in backbone_kwargs.items():
                self._assert_no_nested_non_initial_native_states(v_kw, b=b, t=t)
                if k_kw == "state" and isinstance(v_kw, Mapping) and len(v_kw) > 0:
                    raise ValueError(
                        "UNTRACKED NON-INITIAL STATE DICT VIOLATION: non-empty dict state is "
                        f"forbidden on multi-step/multi-batch panel (B={b}, T={t})"
                    )

        # Enforce structural [ERA_ABSENT]=-1 zeroing & modality_mask suppression on Mapping inputs
        eff_backbone_input = (
            _sanitize_mapping_by_era_presence(backbone_input, typed_batch, self.backbone)
            if isinstance(backbone_input, Mapping)
            else backbone_input
        )

        invariant_cols = (t <= 1) or columns_have_invariant_identity(uid, mkt, inst, ep, vm)
        active_set_constant = (t <= 1) or bool((vm == vm[:, 0:1, :]).all().item())
        all_valid = bool(vm.all().item())
        unequal_clocks = _has_unequal_cross_asset_clocks(dec_ts, pub_ts, fm8_p, vm)
        is_seg_tensor = _is_asset_first_segment_tensor(
            eff_backbone_input, self.backbone, b=b, t=t, n=n
        )
        # Check P0-11 peer-state causality even on single-partition sessions: if an incoming
        # continuation state has ANY row whose prior decision_ts > another query's cutoff,
        # force unequal-clock cutoff partitioning so every cutoff checks peer state clocks!
        has_future_peer_state = False
        if (
            b == 1
            and t == 1
            and incoming_state_dec_ts is not None
            and any(d is not None for d in incoming_state_dec_ts)
        ):
            active_prev = [
                incoming_state_dec_ts[i]
                for i in range(n)
                if bool(vm[0, 0, i].item()) and incoming_state_dec_ts[i] is not None
            ]
            active_cur_d = [
                int(dec_ts[0, 0, i].item()) for i in range(n) if bool(vm[0, 0, i].item())
            ]
            if active_prev and active_cur_d and max(active_prev) > min(active_cur_d):
                has_future_peer_state = True
                unequal_clocks = True

        # Snapshot ALL mutable backbone buffers & tensor/container state BEFORE EVERY enabled call
        bb_state_snap = _snapshot_backbone_mutable_state(self.backbone)
        try:
            # Fast single-partition path STRICTLY when single-step & single-batch (b == 1, t == 1)
            # across ALL input types (both Tensor AND Mapping!); ANY b > 1 or t > 1 panel routes
            # through strict per-(b_i, t_i, p, d_cut) prefix isolation so NO reducing backbone can
            # EVER leak across batch items or future timesteps!
            can_use_fast_single_part = (
                len(valid_parts) <= 1
                and invariant_cols
                and active_set_constant
                and all_valid
                and not unequal_clocks
                and not has_future_peer_state
                and b == 1
                and t == 1
            )
            if can_use_fast_single_part:
                _restore_backbone_mutable_state(bb_state_snap)

                def _prepare_fast_state(st_fast: Mapping[str, Any]) -> Mapping[str, Any]:
                    if len(valid_parts) == 1:
                        p0 = valid_parts[0]
                        d_c0 = max(int(d) for d in cur_dec_ts if d is not None) if cur_dec_ts else 0
                        return self._select_causal_dict_state_for_cutoff(
                            st_fast,
                            rec=incoming_dict_state_rec,
                            part_id=p0,
                            d_cut=d_c0,
                            part_idx=list(range(n)),
                            elig_cols=list(range(n)),
                            n_total=n,
                            dev=typed_batch.features.device,
                        )
                    return {
                        sk: sv for sk, sv in st_fast.items() if sk not in _WRAPPER_STATE_META_KEYS
                    }

                fast_args = tuple(
                    (
                        _prepare_fast_state(a)
                        if (isinstance(eff_backbone_input, Mapping) and isinstance(a, Mapping))
                        else _unwrap_panel_aligned_tree(
                            a, b=b, t=t, n=n, invariant_cols=invariant_cols
                        )
                    )
                    for a in backbone_args
                )
                fast_kw: dict[str, Any] = {}
                for k_fk, v_fk in backbone_kwargs.items():
                    if k_fk == "state" and isinstance(v_fk, Mapping):
                        fast_kw[k_fk] = _prepare_fast_state(v_fk)
                    else:
                        fast_kw[k_fk] = _unwrap_panel_aligned_tree(
                            v_fk, b=b, t=t, n=n, invariant_cols=invariant_cols
                        )
                bb_out = self.backbone(eff_backbone_input, *fast_args, **fast_kw)
                if len(valid_parts) == 1:
                    bb_out = _apply_partition_market_tag(bb_out, valid_parts[0])
                h_base, bb_aux, bb_state = _unpack_backbone_output(bb_out, self.hidden_dim)
                if (
                    cur_entity_keys is not None
                    and cur_dec_ts is not None
                    and _is_known_native_state_dataclass(bb_state)
                ):
                    self._record_mac_state(bb_state, cur_entity_keys, cur_dec_ts)
                if (
                    cur_entity_keys is not None
                    and cur_dec_ts is not None
                    and isinstance(bb_out, Mapping)
                    and isinstance(bb_out.get("state"), Mapping)
                ):
                    self._record_dict_state(
                        bb_out["state"], cur_entity_keys, cur_dec_ts, cur_parts_set
                    )
                return bb_out, h_base, bb_aux, bb_state

            # --- Path 1A: Asset-first segment Tensor (N, S, F) for single-decision backbones ---
            if is_seg_tensor:
                if not isinstance(eff_backbone_input, Tensor):
                    raise TypeError(
                        "Expected eff_backbone_input Tensor, "
                        f"got {type(eff_backbone_input).__name__}"
                    )
                dev = eff_backbone_input.device
                h_base_seg: Tensor | None = None
                part_outputs_seg: dict[tuple[int, int], Any] = {}
                part_cols_seg: list[Tensor] = []
                part_aux_seg: list[tuple[Any, ...]] = []
                part_states_seg: list[Any] = []
                caller_surprise = (
                    backbone_kwargs["surprise"]
                    if (
                        "surprise" in backbone_kwargs
                        and isinstance(backbone_kwargs["surprise"], list)
                    )
                    else None
                )
                part_surprises_seg: list[list[Tensor]] = []
                for p in valid_parts:
                    part_idx = [
                        n_i
                        for n_i in range(n)
                        if bool(vm[0, 0, n_i].item()) and int(fm8_p[0, 0, n_i].item()) == p
                    ]
                    d_cuts = (
                        sorted({int(dec_ts[0, 0, i].item()) for i in part_idx})
                        if unequal_clocks
                        else [max(int(dec_ts[0, 0, i].item()) for i in part_idx)]
                    )
                    for d_cut in d_cuts:
                        if unequal_clocks:
                            q_cols = [i for i in part_idx if int(dec_ts[0, 0, i].item()) == d_cut]
                            elig_cols = [
                                i for i in part_idx if int(pub_ts[0, 0, i].item()) <= d_cut
                            ]
                        else:
                            q_cols = part_idx
                            elig_cols = part_idx
                        if incoming_state_dec_ts is not None:
                            for ei in elig_cols:
                                prev_d_ei = incoming_state_dec_ts[ei]
                                if prev_d_ei is not None and prev_d_ei > d_cut:
                                    raise ValueError(
                                        f"STATE TEMPORAL CAUSALITY VIOLATION: eligible peer "
                                        f"col={ei} carries prior state from decision_ts_ns="
                                        f"{prev_d_ei} > query cutoff d_cut={d_cut}"
                                    )
                        elig_t = torch.tensor(elig_cols, dtype=torch.long, device=dev)
                        q_t = torch.tensor(q_cols, dtype=torch.long, device=dev)
                        q_pos_t = torch.tensor(
                            [elig_cols.index(i) for i in q_cols], dtype=torch.long, device=dev
                        )
                        x_p_seg = eff_backbone_input.index_select(0, elig_t)
                        p_args = tuple(
                            _slice_asset_tree(arg, elig_t, n, strict_kwargs=True)
                            for arg in backbone_args
                        )
                        p_kw = {
                            k: _slice_asset_tree(v, elig_t, n, strict_kwargs=True)
                            for k, v in backbone_kwargs.items()
                            if k != "surprise" or caller_surprise is None
                        }
                        part_surp_local: list[Tensor] = []
                        if caller_surprise is not None:
                            p_kw["surprise"] = part_surp_local
                        _restore_backbone_mutable_state(bb_state_snap)
                        sub_out = self.backbone(x_p_seg, *p_args, **p_kw)
                        h_elig, aux_elig, st_elig = _unpack_backbone_output(
                            sub_out, self.hidden_dim
                        )
                        h_q = h_elig.index_select(0, q_pos_t.to(h_elig.device))
                        if h_base_seg is None:
                            h_base_seg = h_q.new_zeros((n, self.hidden_dim))
                        h_base_seg = h_base_seg.index_put((q_t.to(h_q.device),), h_q)
                        part_outputs_seg[(p, d_cut)] = sub_out
                        part_cols_seg.append(q_t)
                        if aux_elig:
                            part_aux_seg.append(
                                _slice_asset_tree(aux_elig, q_pos_t, len(elig_cols))
                            )
                        if st_elig is not None:
                            part_states_seg.append(
                                _slice_asset_tree(st_elig, q_pos_t, len(elig_cols))
                            )
                        if caller_surprise is not None and part_surp_local:
                            part_surprises_seg.append(
                                [
                                    s_t.index_select(0, q_pos_t.to(s_t.device))
                                    if isinstance(s_t, Tensor)
                                    and s_t.ndim >= 1
                                    and int(s_t.shape[0]) == len(elig_cols)
                                    else s_t
                                    for s_t in part_surp_local
                                ]
                            )
                if h_base_seg is None:
                    raise RuntimeError("Internal invariant violation: h_base_seg is None")
                if (
                    caller_surprise is not None
                    and len(part_surprises_seg) == len(part_cols_seg)
                    and part_surprises_seg
                    and all(len(ps) == len(part_surprises_seg[0]) for ps in part_surprises_seg)
                ):
                    for tok_i in range(len(part_surprises_seg[0])):
                        caller_surprise.append(
                            _reassemble_asset_tree(
                                [ps[tok_i] for ps in part_surprises_seg], part_cols_seg, n
                            )
                        )
                rebuilt_state = (
                    _reassemble_asset_tree(part_states_seg, part_cols_seg, n)
                    if len(part_states_seg) == len(part_cols_seg) and part_states_seg
                    else (part_states_seg or None)
                )
                if (
                    cur_entity_keys is not None
                    and cur_dec_ts is not None
                    and _is_known_native_state_dataclass(rebuilt_state)
                ):
                    self._record_mac_state(rebuilt_state, cur_entity_keys, cur_dec_ts)
                rebuilt_aux: tuple[Any, ...] = (
                    _reassemble_asset_tree(part_aux_seg, part_cols_seg, n)
                    if len(part_aux_seg) == len(part_cols_seg) and part_aux_seg
                    else ()
                )
                merged_seg: dict[str, Any] = {
                    "final_hidden": h_base_seg,
                    "fm8_partition_outputs": part_outputs_seg,
                }
                return merged_seg, h_base_seg, rebuilt_aux, rebuilt_state

            # --- Path 1B: Tensor backbone_input ((N, F), (T, N, F), or (B, T, N, F)) ---
            if isinstance(backbone_input, Tensor) and backbone_input.ndim in (2, 3, 4):
                x_4d, orig_ndim = _lift_tensor_to_4d(backbone_input)
                if x_4d.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"backbone_input spatial shape {tuple(x_4d.shape[:3])} != "
                        f"{typed_batch.shape_btn}"
                    )
                dev = x_4d.device

                # Fast batched path ONLY when b == 1 and t == 1 (single-batch, single-step) and
                # clocks are synchronized! Any b > 1 or t > 1 panel executes strictly per
                # (b_i, t_i, p, d_cut) below so reducing backbones NEVER leak across B or T!
                same_layout_bt = (
                    b == 1
                    and t == 1
                    and invariant_cols
                    and active_set_constant
                    and not unequal_clocks
                    and not has_future_peer_state
                )
                if same_layout_bt:
                    h_base_4d: Tensor | None = None
                    part_outputs: dict[int, Any] = {}
                    part_cols_list: list[Tensor] = []
                    part_aux_list: list[tuple[Any, ...]] = []
                    part_states_list: list[Any] = []
                    for p in valid_parts:
                        cols = [
                            n_i
                            for n_i in range(n)
                            if bool(vm[0, 0, n_i].item()) and int(fm8_p[0, 0, n_i].item()) == p
                        ]
                        col_t = torch.tensor(cols, dtype=torch.long, device=dev)
                        x_p_in = _restore_tensor_rank(x_4d.index_select(2, col_t), orig_ndim)
                        p_args = tuple(
                            _slice_panel_tree(
                                arg, col_t, b=b, t=t, n=n, orig_ndim=orig_ndim, strict_kwargs=True
                            )
                            for arg in backbone_args
                        )
                        p_kw = {
                            k: _slice_panel_tree(
                                v, col_t, b=b, t=t, n=n, orig_ndim=orig_ndim, strict_kwargs=True
                            )
                            for k, v in backbone_kwargs.items()
                        }
                        _restore_backbone_mutable_state(bb_state_snap)
                        sub_out = self.backbone(x_p_in, *p_args, **p_kw)
                        h_p, aux_p, st_p = _unpack_backbone_output(sub_out, self.hidden_dim)
                        h_p_4d, _ = _lift_tensor_to_4d(h_p)
                        if h_base_4d is None:
                            h_base_4d = h_p_4d.new_zeros((b, t, n, self.hidden_dim))
                        idx_exp = col_t.view(1, 1, len(cols), 1).expand(
                            b, t, len(cols), self.hidden_dim
                        )
                        h_base_4d = h_base_4d.scatter(2, idx_exp, h_p_4d)
                        part_outputs[p] = sub_out
                        part_cols_list.append(col_t)
                        if aux_p:
                            part_aux_list.append(aux_p)
                        if st_p is not None:
                            part_states_list.append(st_p)
                    if h_base_4d is None:
                        raise RuntimeError("Internal invariant violation: h_base_4d is None")
                    h_base = _restore_tensor_rank(h_base_4d, orig_ndim)
                    merged_out = _stitch_mapping_outputs(
                        part_outputs,
                        part_cols_list,
                        b=b,
                        t=t,
                        n=n,
                        orig_ndim=orig_ndim,
                        h_base=h_base,
                    )
                    final_aux: tuple[Any, ...] = (
                        _reassemble_asset_tree(part_aux_list, part_cols_list, n)
                        if (
                            orig_ndim == 2
                            and len(part_aux_list) == len(part_cols_list)
                            and part_aux_list
                        )
                        else (tuple(part_aux_list) if part_aux_list else ())
                    )
                    final_state = (
                        _reassemble_asset_tree(part_states_list, part_cols_list, n)
                        if (
                            orig_ndim == 2
                            and len(part_states_list) == len(part_cols_list)
                            and part_states_list
                        )
                        else (part_states_list or None)
                    )
                    if (
                        cur_entity_keys is not None
                        and cur_dec_ts is not None
                        and _is_known_native_state_dataclass(final_state)
                    ):
                        self._record_mac_state(final_state, cur_entity_keys, cur_dec_ts)
                    return merged_out, h_base, final_aux, final_state

                # General strict-causal per-(b_i, t_i, p, d_cut) active-universe prefix path!
                # Guarantees 0.000e+00 leakage from future clocks (pub > d_cut), future-listed
                # assets (never zero-padded into earlier sessions!), cross-market peers, and
                # swapped columns!
                uid_l = uid.detach().cpu().tolist()
                mkt_l = mkt.detach().cpu().tolist()
                inst_l = inst.detach().cpu().tolist()
                ep_l = ep.detach().cpu().tolist()
                vm_l = vm.detach().cpu().tolist()
                fm8_l = fm8_p.detach().cpu().tolist()
                dec_l = dec_ts.detach().cpu().tolist()
                pub_l = pub_ts.detach().cpu().tolist()
                f_dim = int(x_4d.shape[-1])

                h_base_flat: Tensor | None = None
                extra_flat_tensors: dict[str, tuple[Tensor, tuple[int, ...]]] = {}
                extra_incompatible: set[str] = set()
                part_outputs_gen: dict[tuple[int, int, int, int], Any] = {}
                x_flat_all = x_4d.reshape(b * t * n, f_dim)

                for b_i in range(b):
                    # Pre-index valid (key -> (n_i, pub_ts)) per timestep tau for O(1) prefix lookup
                    tau_maps: list[dict[tuple[int, int, int, int], tuple[int, int]]] = []
                    for tau in range(t):
                        m_tau: dict[tuple[int, int, int, int], tuple[int, int]] = {}
                        for n_i in range(n):
                            if not vm_l[b_i][tau][n_i]:
                                continue
                            key = (
                                int(mkt_l[b_i][tau][n_i]),
                                int(inst_l[b_i][tau][n_i]),
                                int(uid_l[b_i][tau][n_i]),
                                int(ep_l[b_i][tau][n_i]),
                            )
                            m_tau[key] = (n_i, int(pub_l[b_i][tau][n_i]))
                        tau_maps.append(m_tau)

                    for t_i in range(t):
                        t_len = t_i + 1
                        for p in valid_parts:
                            active_n = [
                                n_i
                                for n_i in range(n)
                                if vm_l[b_i][t_i][n_i] and int(fm8_l[b_i][t_i][n_i]) == p
                            ]
                            if not active_n:
                                continue
                            d_cuts = sorted({int(dec_l[b_i][t_i][n_i]) for n_i in active_n})
                            for d_cut in d_cuts:
                                q_n = [
                                    n_i for n_i in active_n if int(dec_l[b_i][t_i][n_i]) == d_cut
                                ]
                                elig_pairs: list[tuple[tuple[int, int, int, int], int]] = []
                                for n_i in active_n:
                                    if int(pub_l[b_i][t_i][n_i]) <= d_cut:
                                        k_ent = (
                                            int(mkt_l[b_i][t_i][n_i]),
                                            int(inst_l[b_i][t_i][n_i]),
                                            int(uid_l[b_i][t_i][n_i]),
                                            int(ep_l[b_i][t_i][n_i]),
                                        )
                                        elig_pairs.append((k_ent, n_i))
                                if not elig_pairs:
                                    continue
                                elig_pairs.sort(key=lambda pair: pair[0])
                                elig_keys = [pair[0] for pair in elig_pairs]
                                elig_cols_at_ti = [pair[1] for pair in elig_pairs]
                                k_elig = len(elig_keys)
                                key_to_k = {k: idx for idx, k in enumerate(elig_keys)}

                                # Gather strictly causal prefix 0..t_i over ONLY active elig_keys!
                                prefix_src: list[int] = []
                                prefix_dst: list[int] = []
                                for tau in range(t_len):
                                    m_tau = tau_maps[tau]
                                    for k_idx, k_ent in enumerate(elig_keys):
                                        hit = m_tau.get(k_ent)
                                        if hit is None:
                                            continue
                                        col_tau, pub_tau = hit
                                        if pub_tau <= d_cut:
                                            prefix_src.append((b_i * t + tau) * n + col_tau)
                                            prefix_dst.append(tau * k_elig + k_idx)

                                src_t = torch.tensor(prefix_src, dtype=torch.long, device=dev)
                                dst_t = torch.tensor(prefix_dst, dtype=torch.long, device=dev)
                                elig_col_t = torch.tensor(
                                    elig_cols_at_ti, dtype=torch.long, device=dev
                                )

                                x_pref_flat = x_4d.new_zeros((t_len * k_elig, f_dim)).index_put(
                                    (dst_t,),
                                    x_flat_all.index_select(0, src_t),
                                )
                                x_pref_4d = x_pref_flat.view(1, t_len, k_elig, f_dim)
                                x_pref_in = _restore_tensor_rank(x_pref_4d, orig_ndim)
                                p_args = tuple(
                                    _gather_prefix_tree(
                                        arg,
                                        b=b,
                                        t=t,
                                        n=n,
                                        orig_ndim=orig_ndim,
                                        invariant_cols=invariant_cols,
                                        b_idx=b_i,
                                        t_len=t_len,
                                        elig_col_t=elig_col_t,
                                        src_flat_t=src_t,
                                        dst_flat_t=dst_t,
                                        k_el=k_elig,
                                        strict_kwargs=True,
                                    )
                                    for arg in backbone_args
                                )
                                p_kw = {
                                    k_kw: _gather_prefix_tree(
                                        v_kw,
                                        b=b,
                                        t=t,
                                        n=n,
                                        orig_ndim=orig_ndim,
                                        invariant_cols=invariant_cols,
                                        b_idx=b_i,
                                        t_len=t_len,
                                        elig_col_t=elig_col_t,
                                        src_flat_t=src_t,
                                        dst_flat_t=dst_t,
                                        k_el=k_elig,
                                        strict_kwargs=True,
                                    )
                                    for k_kw, v_kw in backbone_kwargs.items()
                                }
                                _restore_backbone_mutable_state(bb_state_snap)
                                sub_out = self.backbone(x_pref_in, *p_args, **p_kw)
                                h_p, _, _ = _unpack_backbone_output(sub_out, self.hidden_dim)
                                h_p_4d, _ = _lift_tensor_to_4d(h_p)
                                # Read ONLY timestep t_i (final step -1) for query columns q_n!
                                h_last = h_p_4d[0, -1]  # (k_elig, D)
                                q_dst_flat: list[int] = []
                                q_k_indices: list[int] = []
                                for n_i in q_n:
                                    k_q = (
                                        int(mkt_l[b_i][t_i][n_i]),
                                        int(inst_l[b_i][t_i][n_i]),
                                        int(uid_l[b_i][t_i][n_i]),
                                        int(ep_l[b_i][t_i][n_i]),
                                    )
                                    q_k_indices.append(key_to_k[k_q])
                                    q_dst_flat.append((b_i * t + t_i) * n + n_i)
                                q_k_t = torch.tensor(
                                    q_k_indices, dtype=torch.long, device=h_last.device
                                )
                                q_out_flat_t = torch.tensor(
                                    q_dst_flat, dtype=torch.long, device=h_last.device
                                )
                                if h_base_flat is None:
                                    h_base_flat = h_last.new_zeros((b * t * n, self.hidden_dim))
                                h_base_flat = h_base_flat.index_put(
                                    (q_out_flat_t,),
                                    h_last.index_select(0, q_k_t),
                                )
                                if isinstance(sub_out, Mapping):
                                    for k_ex, v_ex in sub_out.items():
                                        if k_ex == "final_hidden" or k_ex in extra_incompatible:
                                            continue
                                        if not isinstance(v_ex, Tensor):
                                            continue
                                        if (
                                            orig_ndim == 4
                                            and v_ex.ndim >= 3
                                            and tuple(v_ex.shape[:3]) == (1, t_len, k_elig)
                                        ):
                                            v_last = v_ex[0, -1]
                                            v_tail = tuple(v_ex.shape[3:])
                                        elif (
                                            orig_ndim == 3
                                            and v_ex.ndim >= 2
                                            and tuple(v_ex.shape[:2]) == (t_len, k_elig)
                                        ):
                                            v_last = v_ex[-1]
                                            v_tail = tuple(v_ex.shape[2:])
                                        elif (
                                            orig_ndim == 2
                                            and v_ex.ndim >= 1
                                            and int(v_ex.shape[0]) == k_elig
                                        ):
                                            v_last = v_ex
                                            v_tail = tuple(v_ex.shape[1:])
                                        else:
                                            extra_incompatible.add(k_ex)
                                            extra_flat_tensors.pop(k_ex, None)
                                            continue
                                        if k_ex not in extra_flat_tensors:
                                            extra_flat_tensors[k_ex] = (
                                                v_last.new_zeros((b * t * n, *v_tail)),
                                                v_tail,
                                            )
                                        buf_ex, tail_ex = extra_flat_tensors[k_ex]
                                        if tail_ex != v_tail:
                                            extra_incompatible.add(k_ex)
                                            extra_flat_tensors.pop(k_ex, None)
                                            continue
                                        extra_flat_tensors[k_ex] = (
                                            buf_ex.index_put(
                                                (q_out_flat_t.to(v_last.device),),
                                                v_last.index_select(0, q_k_t.to(v_last.device)),
                                            ),
                                            tail_ex,
                                        )
                                part_outputs_gen[(b_i, t_i, p, d_cut)] = sub_out

                if h_base_flat is None:
                    raise RuntimeError("Internal invariant violation: h_base_flat is None")
                h_base = _restore_tensor_rank(h_base_flat.view(b, t, n, self.hidden_dim), orig_ndim)
                merged_gen: dict[str, Any] = {
                    "final_hidden": h_base,
                    "fm8_partition_outputs": part_outputs_gen,
                }
                for k_ex, (buf_ex, tail_ex) in extra_flat_tensors.items():
                    if orig_ndim == 4:
                        merged_gen[k_ex] = buf_ex.view(b, t, n, *tail_ex)
                    elif orig_ndim == 3:
                        merged_gen[k_ex] = buf_ex.view(t, n, *tail_ex)
                    else:
                        merged_gen[k_ex] = buf_ex.view(n, *tail_ex)
                return merged_gen, h_base, (), None

            # --- Path 2: Mapping backbone_input (V14 dict batches: single-session (N, ...)) ---
            if isinstance(eff_backbone_input, Mapping) and b == 1 and t == 1:
                dev = typed_batch.features.device
                h_base_2d: Tensor | None = None
                fm8_part_outputs: dict[int, Any] = {}
                fm8_part_cols_dict: dict[int, Tensor] = {}
                fm8_part_cols_list: list[Tensor] = []
                fm8_cutoff_states_all: dict[int, dict[int, dict[str, Any]]] = {}
                fm8_cutoff_elig_meta: list[tuple[int, tuple[tuple[int, tuple[int, ...]], ...]]] = []
                for p in valid_parts:
                    part_idx = [
                        n_i
                        for n_i in range(n)
                        if bool(vm[0, 0, n_i].item()) and int(fm8_p[0, 0, n_i].item()) == p
                    ]
                    n_p = len(part_idx)
                    part_col_t = torch.tensor(part_idx, dtype=torch.long, device=dev)
                    d_cuts = (
                        sorted({int(dec_ts[0, 0, i].item()) for i in part_idx})
                        if unequal_clocks
                        else [max(int(dec_ts[0, 0, i].item()) for i in part_idx)]
                    )
                    cut_outputs_p: dict[int, Any] = {}
                    cut_local_cols_p: list[Tensor] = []
                    cut_states_p: dict[int, dict[str, Any]] = {}
                    cut_elig_p: list[tuple[int, tuple[int, ...]]] = []
                    h_part_2d: Tensor | None = None
                    for c_idx, d_cut in enumerate(d_cuts):
                        if unequal_clocks:
                            q_cols = [i for i in part_idx if int(dec_ts[0, 0, i].item()) == d_cut]
                            elig_cols = [
                                i for i in part_idx if int(pub_ts[0, 0, i].item()) <= d_cut
                            ]
                        else:
                            q_cols = part_idx
                            elig_cols = part_idx
                        # P0-11: Every eligible peer participating in cutoff d_cut MUST have prior
                        # state timestamp <= d_cut (never leak a future peer state into d_cut!).
                        if incoming_state_dec_ts is not None:
                            for ei in elig_cols:
                                prev_d_ei = incoming_state_dec_ts[ei]
                                if prev_d_ei is not None and prev_d_ei > d_cut:
                                    raise ValueError(
                                        f"STATE TEMPORAL CAUSALITY VIOLATION: eligible peer "
                                        f"col={ei} carries prior state from decision_ts_ns="
                                        f"{prev_d_ei} > query cutoff d_cut={d_cut}"
                                    )
                        elig_t = torch.tensor(elig_cols, dtype=torch.long, device=dev)
                        q_t = torch.tensor(q_cols, dtype=torch.long, device=dev)
                        q_local_t = torch.tensor(
                            [part_idx.index(i) for i in q_cols], dtype=torch.long, device=dev
                        )
                        q_pos_t = torch.tensor(
                            [elig_cols.index(i) for i in q_cols], dtype=torch.long, device=dev
                        )
                        sub_dict: dict[str, Any] = {}
                        for k_in, v_in in eff_backbone_input.items():
                            if k_in in _KNOWN_SESSION_LEVEL_MAPPING_KEYS or (
                                k_in == "horizon_mask"
                                and isinstance(v_in, Tensor)
                                and v_in.ndim == 1
                            ):
                                sub_dict[k_in] = v_in
                            else:
                                sub_dict[k_in] = _slice_asset_tree(
                                    v_in,
                                    elig_t,
                                    n,
                                    strict_kwargs=(k_in not in _KNOWN_UNARY_ASSET_MAPPING_KEYS),
                                )
                        p_args = tuple(
                            (
                                self._select_causal_dict_state_for_cutoff(
                                    arg,
                                    rec=incoming_dict_state_rec,
                                    part_id=p,
                                    d_cut=d_cut,
                                    part_idx=part_idx,
                                    elig_cols=elig_cols,
                                    n_total=n,
                                    dev=dev,
                                )
                                if isinstance(arg, Mapping)
                                else _slice_asset_tree(arg, elig_t, n, strict_kwargs=True)
                            )
                            for arg in backbone_args
                        )
                        p_kw: dict[str, Any] = {}
                        for k, v in backbone_kwargs.items():
                            if k == "state" and isinstance(v, Mapping):
                                p_kw[k] = self._select_causal_dict_state_for_cutoff(
                                    v,
                                    rec=incoming_dict_state_rec,
                                    part_id=p,
                                    d_cut=d_cut,
                                    part_idx=part_idx,
                                    elig_cols=elig_cols,
                                    n_total=n,
                                    dev=dev,
                                )
                            else:
                                p_kw[k] = _slice_asset_tree(v, elig_t, n, strict_kwargs=True)
                        _restore_backbone_mutable_state(bb_state_snap)
                        sub_out = self.backbone(sub_dict, *p_args, **p_kw)
                        sub_out = _apply_partition_market_tag(sub_out, p)
                        h_elig, _, _ = _unpack_backbone_output(sub_out, self.hidden_dim)
                        if h_elig.ndim != 2:
                            raise ValueError(
                                "Expected rank-2 (N_p, D) hidden output for single-session dict "
                                f"batch, got {tuple(h_elig.shape)}"
                            )
                        h_q = h_elig.index_select(0, q_pos_t.to(h_elig.device))
                        if h_base_2d is None:
                            h_base_2d = h_q.new_zeros((n, self.hidden_dim))
                        h_base_2d = h_base_2d.index_put((q_t.to(h_q.device),), h_q)
                        if h_part_2d is None:
                            h_part_2d = h_q.new_zeros((n_p, self.hidden_dim))
                        h_part_2d = h_part_2d.index_put((q_local_t.to(h_q.device),), h_q)
                        if isinstance(sub_out, Mapping) and isinstance(
                            sub_out.get("state"), Mapping
                        ):
                            cut_states_p[d_cut] = dict(sub_out["state"])
                        cut_elig_p.append((d_cut, tuple(elig_cols)))
                        if isinstance(sub_out, Mapping) and len(elig_cols) != len(q_cols):
                            cut_out_sliced: dict[str, Any] = {}
                            for k_so, v_so in sub_out.items():
                                if k_so == "state" and isinstance(v_so, Mapping):
                                    cut_out_sliced[k_so] = _slice_state_dict(
                                        v_so, q_pos_t, len(elig_cols)
                                    )
                                else:
                                    cut_out_sliced[k_so] = _slice_asset_tree(
                                        v_so, q_pos_t, len(elig_cols), strict_kwargs=False
                                    )
                            cut_outputs_p[c_idx] = _rebuild_mapping(sub_out, cut_out_sliced)
                        else:
                            cut_outputs_p[c_idx] = sub_out
                        cut_local_cols_p.append(q_local_t)

                    if h_part_2d is None:
                        raise RuntimeError("Internal invariant violation: h_part_2d is None")
                    if len(cut_outputs_p) == 1:
                        part_out_p = cut_outputs_p[0]
                    else:
                        part_out_p = _stitch_mapping_outputs(
                            cut_outputs_p,
                            cut_local_cols_p,
                            b=1,
                            t=1,
                            n=n_p,
                            orig_ndim=2,
                            h_base=h_part_2d,
                            preserve_session_state=True,
                            omit_cross_market_loop_outputs=False,
                        )
                        part_out_p = _apply_partition_market_tag(part_out_p, p)
                        if isinstance(part_out_p.get("state"), dict) and cut_states_p:
                            part_out_p["state"]["fm8_cutoff_states"] = {p: cut_states_p}
                    if cut_states_p:
                        fm8_cutoff_states_all[p] = cut_states_p
                    fm8_cutoff_elig_meta.append((p, tuple(cut_elig_p)))
                    fm8_part_outputs[p] = part_out_p
                    fm8_part_cols_dict[p] = part_col_t
                    fm8_part_cols_list.append(part_col_t)

                if h_base_2d is None:
                    raise RuntimeError("Internal invariant violation: h_base_2d is None")
                multi_market = len(valid_parts) > 1
                merged_map = _stitch_mapping_outputs(
                    fm8_part_outputs,
                    fm8_part_cols_list,
                    b=1,
                    t=1,
                    n=n,
                    orig_ndim=2,
                    h_base=h_base_2d,
                    preserve_session_state=not multi_market,
                    omit_cross_market_loop_outputs=multi_market,
                )
                merged_map["fm8_partition_columns"] = fm8_part_cols_dict
                merged_map["fm8_multi_market"] = multi_market
                if not multi_market and len(valid_parts) == 1:
                    merged_map = _apply_partition_market_tag(merged_map, valid_parts[0])
                if isinstance(merged_map.get("state"), dict) and fm8_cutoff_states_all:
                    merged_map["state"]["fm8_cutoff_states"] = fm8_cutoff_states_all
                if (
                    cur_entity_keys is not None
                    and cur_dec_ts is not None
                    and isinstance(merged_map.get("state"), Mapping)
                ):
                    part_cols_meta = tuple(
                        (p, tuple(fm8_part_cols_dict[p].detach().cpu().tolist()))
                        for p in valid_parts
                    )
                    self._record_dict_state(
                        merged_map["state"],
                        cur_entity_keys,
                        cur_dec_ts,
                        cur_parts_set,
                        partition_columns=part_cols_meta,
                        cutoff_elig_columns=tuple(fm8_cutoff_elig_meta),
                    )
                    # Also record each individual FM-8 partition sub-state under its own entities!
                    cut_elig_lookup = dict(fm8_cutoff_elig_meta)
                    for p in valid_parts:
                        po_p = fm8_part_outputs[p]
                        if isinstance(po_p, Mapping) and isinstance(po_p.get("state"), Mapping):
                            p_cols_i = fm8_part_cols_dict[p].detach().cpu().tolist()
                            p_ek = tuple(cur_entity_keys[i] for i in p_cols_i)
                            p_dt = tuple(cur_dec_ts[i] for i in p_cols_i)
                            local_pos = {g_i: l_i for l_i, g_i in enumerate(p_cols_i)}
                            p_cuts_local = tuple(
                                (
                                    d_c,
                                    tuple(local_pos[g_i] for g_i in elig_c if g_i in local_pos),
                                )
                                for d_c, elig_c in cut_elig_lookup.get(p, ())
                            )
                            self._record_dict_state(
                                po_p["state"],
                                p_ek,
                                p_dt,
                                frozenset({p}),
                                partition_columns=((p, tuple(range(len(p_cols_i)))),),
                                cutoff_elig_columns=((p, p_cuts_local),) if p_cuts_local else (),
                            )
                return merged_map, h_base_2d, (), None

            # --- Path 2B: Multi-batch / Multi-step Mapping backbone_input (B > 1 or T > 1) ---
            if isinstance(eff_backbone_input, Mapping):
                prim_t = (
                    eff_backbone_input["features"]
                    if isinstance(eff_backbone_input.get("features"), Tensor)
                    else eff_backbone_input["prices"]
                )
                if not isinstance(prim_t, Tensor):
                    raise TypeError(f"Expected primary tensor, got {type(prim_t).__name__}")
                _, orig_ndim = _lift_tensor_to_4d(prim_t)
                dev = typed_batch.features.device
                uid_l = uid.detach().cpu().tolist()
                mkt_l = mkt.detach().cpu().tolist()
                inst_l = inst.detach().cpu().tolist()
                ep_l = ep.detach().cpu().tolist()
                vm_l = vm.detach().cpu().tolist()
                fm8_l = fm8_p.detach().cpu().tolist()
                dec_l = dec_ts.detach().cpu().tolist()
                pub_l = pub_ts.detach().cpu().tolist()

                h_base_flat_m: Tensor | None = None
                extra_flat_m: dict[str, tuple[Tensor, tuple[int, ...]]] = {}
                extra_incompat_m: set[str] = set()
                part_outputs_m: dict[tuple[int, int, int, int], Any] = {}

                for b_i in range(b):
                    tau_maps_m: list[dict[tuple[int, int, int, int], tuple[int, int]]] = []
                    for tau in range(t):
                        m_tau_m: dict[tuple[int, int, int, int], tuple[int, int]] = {}
                        for n_i in range(n):
                            if not vm_l[b_i][tau][n_i]:
                                continue
                            key_m = (
                                int(mkt_l[b_i][tau][n_i]),
                                int(inst_l[b_i][tau][n_i]),
                                int(uid_l[b_i][tau][n_i]),
                                int(ep_l[b_i][tau][n_i]),
                            )
                            m_tau_m[key_m] = (n_i, int(pub_l[b_i][tau][n_i]))
                        tau_maps_m.append(m_tau_m)

                    for t_i in range(t):
                        t_len = t_i + 1
                        for p in valid_parts:
                            active_n = [
                                n_i
                                for n_i in range(n)
                                if vm_l[b_i][t_i][n_i] and int(fm8_l[b_i][t_i][n_i]) == p
                            ]
                            if not active_n:
                                continue
                            d_cuts = sorted({int(dec_l[b_i][t_i][n_i]) for n_i in active_n})
                            for d_cut in d_cuts:
                                q_n = [
                                    n_i for n_i in active_n if int(dec_l[b_i][t_i][n_i]) == d_cut
                                ]
                                elig_pairs_m: list[tuple[tuple[int, int, int, int], int]] = []
                                for n_i in active_n:
                                    if int(pub_l[b_i][t_i][n_i]) <= d_cut:
                                        k_ent = (
                                            int(mkt_l[b_i][t_i][n_i]),
                                            int(inst_l[b_i][t_i][n_i]),
                                            int(uid_l[b_i][t_i][n_i]),
                                            int(ep_l[b_i][t_i][n_i]),
                                        )
                                        elig_pairs_m.append((k_ent, n_i))
                                if not elig_pairs_m:
                                    continue
                                elig_pairs_m.sort(key=lambda pair: pair[0])
                                elig_keys_m = [pair[0] for pair in elig_pairs_m]
                                elig_cols_m = [pair[1] for pair in elig_pairs_m]
                                k_elig_m = len(elig_keys_m)
                                key_to_k_m = {k: idx for idx, k in enumerate(elig_keys_m)}

                                prefix_src_m: list[int] = []
                                prefix_dst_m: list[int] = []
                                for tau in range(t_len):
                                    m_tau_m = tau_maps_m[tau]
                                    for k_idx, k_ent in enumerate(elig_keys_m):
                                        hit = m_tau_m.get(k_ent)
                                        if hit is None:
                                            continue
                                        col_tau, pub_tau = hit
                                        if pub_tau <= d_cut:
                                            prefix_src_m.append((b_i * t + tau) * n + col_tau)
                                            prefix_dst_m.append(tau * k_elig_m + k_idx)

                                src_t_m = torch.tensor(prefix_src_m, dtype=torch.long, device=dev)
                                dst_t_m = torch.tensor(prefix_dst_m, dtype=torch.long, device=dev)
                                elig_col_t_m = torch.tensor(
                                    elig_cols_m, dtype=torch.long, device=dev
                                )

                                sub_map_m: dict[str, Any] = {}
                                for k_in, v_in in eff_backbone_input.items():
                                    if k_in in _KNOWN_SESSION_LEVEL_MAPPING_KEYS or (
                                        k_in == "horizon_mask"
                                        and isinstance(v_in, Tensor)
                                        and v_in.ndim == 1
                                    ):
                                        sub_map_m[k_in] = v_in
                                    else:
                                        sub_map_m[k_in] = _gather_prefix_tree(
                                            v_in,
                                            b=b,
                                            t=t,
                                            n=n,
                                            orig_ndim=orig_ndim,
                                            invariant_cols=invariant_cols,
                                            b_idx=b_i,
                                            t_len=t_len,
                                            elig_col_t=elig_col_t_m,
                                            src_flat_t=src_t_m,
                                            dst_flat_t=dst_t_m,
                                            k_el=k_elig_m,
                                            strict_kwargs=(
                                                k_in not in _KNOWN_UNARY_ASSET_MAPPING_KEYS
                                            ),
                                            strict_spatial_axes=True,
                                        )
                                p_args_m = tuple(
                                    _gather_prefix_tree(
                                        arg,
                                        b=b,
                                        t=t,
                                        n=n,
                                        orig_ndim=orig_ndim,
                                        invariant_cols=invariant_cols,
                                        b_idx=b_i,
                                        t_len=t_len,
                                        elig_col_t=elig_col_t_m,
                                        src_flat_t=src_t_m,
                                        dst_flat_t=dst_t_m,
                                        k_el=k_elig_m,
                                        strict_kwargs=True,
                                    )
                                    for arg in backbone_args
                                )
                                p_kw_m = {
                                    k_kw: _gather_prefix_tree(
                                        v_kw,
                                        b=b,
                                        t=t,
                                        n=n,
                                        orig_ndim=orig_ndim,
                                        invariant_cols=invariant_cols,
                                        b_idx=b_i,
                                        t_len=t_len,
                                        elig_col_t=elig_col_t_m,
                                        src_flat_t=src_t_m,
                                        dst_flat_t=dst_t_m,
                                        k_el=k_elig_m,
                                        strict_kwargs=True,
                                    )
                                    for k_kw, v_kw in backbone_kwargs.items()
                                }
                                _restore_backbone_mutable_state(bb_state_snap)
                                sub_out_m = self.backbone(sub_map_m, *p_args_m, **p_kw_m)
                                sub_out_m = _apply_partition_market_tag(sub_out_m, p)
                                h_p_m, _, _ = _unpack_backbone_output(sub_out_m, self.hidden_dim)
                                h_p_4d_m, _ = _lift_tensor_to_4d(h_p_m)
                                h_last_m = h_p_4d_m[0, -1]
                                q_dst_flat_m: list[int] = []
                                q_k_idx_m: list[int] = []
                                for n_i in q_n:
                                    k_q_m = (
                                        int(mkt_l[b_i][t_i][n_i]),
                                        int(inst_l[b_i][t_i][n_i]),
                                        int(uid_l[b_i][t_i][n_i]),
                                        int(ep_l[b_i][t_i][n_i]),
                                    )
                                    q_k_idx_m.append(key_to_k_m[k_q_m])
                                    q_dst_flat_m.append((b_i * t + t_i) * n + n_i)
                                q_k_t_m = torch.tensor(
                                    q_k_idx_m, dtype=torch.long, device=h_last_m.device
                                )
                                q_out_t_m = torch.tensor(
                                    q_dst_flat_m, dtype=torch.long, device=h_last_m.device
                                )
                                if h_base_flat_m is None:
                                    h_base_flat_m = h_last_m.new_zeros((b * t * n, self.hidden_dim))
                                h_base_flat_m = h_base_flat_m.index_put(
                                    (q_out_t_m,),
                                    h_last_m.index_select(0, q_k_t_m),
                                )
                                if isinstance(sub_out_m, Mapping):
                                    for k_ex, v_ex in sub_out_m.items():
                                        if k_ex == "final_hidden" or k_ex in extra_incompat_m:
                                            continue
                                        if not isinstance(v_ex, Tensor):
                                            continue
                                        if (
                                            orig_ndim == 4
                                            and v_ex.ndim >= 3
                                            and tuple(v_ex.shape[:3]) == (1, t_len, k_elig_m)
                                        ):
                                            v_last_m = v_ex[0, -1]
                                            v_tail_m = tuple(v_ex.shape[3:])
                                        elif (
                                            orig_ndim == 3
                                            and v_ex.ndim >= 2
                                            and tuple(v_ex.shape[:2]) == (t_len, k_elig_m)
                                        ):
                                            v_last_m = v_ex[-1]
                                            v_tail_m = tuple(v_ex.shape[2:])
                                        elif (
                                            orig_ndim == 2
                                            and v_ex.ndim >= 1
                                            and int(v_ex.shape[0]) == k_elig_m
                                        ):
                                            v_last_m = v_ex
                                            v_tail_m = tuple(v_ex.shape[1:])
                                        else:
                                            extra_incompat_m.add(k_ex)
                                            extra_flat_m.pop(k_ex, None)
                                            continue
                                        if k_ex not in extra_flat_m:
                                            extra_flat_m[k_ex] = (
                                                v_last_m.new_zeros((b * t * n, *v_tail_m)),
                                                v_tail_m,
                                            )
                                        buf_ex_m, tail_ex_m = extra_flat_m[k_ex]
                                        if tail_ex_m != v_tail_m:
                                            extra_incompat_m.add(k_ex)
                                            extra_flat_m.pop(k_ex, None)
                                            continue
                                        extra_flat_m[k_ex] = (
                                            buf_ex_m.index_put(
                                                (q_out_t_m.to(v_last_m.device),),
                                                v_last_m.index_select(
                                                    0, q_k_t_m.to(v_last_m.device)
                                                ),
                                            ),
                                            tail_ex_m,
                                        )
                                part_outputs_m[(b_i, t_i, p, d_cut)] = sub_out_m

                if h_base_flat_m is None:
                    raise RuntimeError("Internal invariant violation: h_base_flat_m is None")
                h_base_m = _restore_tensor_rank(
                    h_base_flat_m.view(b, t, n, self.hidden_dim), orig_ndim
                )
                merged_map_bt: dict[str, Any] = {
                    "final_hidden": h_base_m,
                    "fm8_partition_outputs": part_outputs_m,
                }
                for k_ex, (buf_ex_m, tail_ex_m) in extra_flat_m.items():
                    if orig_ndim == 4:
                        merged_map_bt[k_ex] = buf_ex_m.view(b, t, n, *tail_ex_m)
                    elif orig_ndim == 3:
                        merged_map_bt[k_ex] = buf_ex_m.view(t, n, *tail_ex_m)
                    else:
                        merged_map_bt[k_ex] = buf_ex_m.view(n, *tail_ex_m)
                return merged_map_bt, h_base_m, (), None

            raise ValueError(
                "FM-8 PRE-BACKBONE ISOLATION ERROR: cannot safely partition multi-market or "
                f"non-invariant backbone_input of type {type(backbone_input).__name__} "
                f"with shape_btn={(b, t, n)}; pass a Tensor, single-session Mapping, or "
                "pre-partitioned single-FM8 batch"
            )
        finally:
            _restore_backbone_mutable_state(bb_state_snap)

    def forward_hidden(
        self,
        hidden: Tensor,
        typed_batch: TypedEraBatch,
        *,
        sector_id: Tensor | None = None,
        liquidity_weight: Tensor | None = None,
        lead_ring: CausalLeadLagRingBuffer | None = None,
        base_session_idx: int = 0,
        force_sparse: bool = False,
        force_dense: bool = False,
        return_trace: bool = False,
    ) -> tuple[Tensor, UnifiedHorizonOutput | None, DualSSATrace | None]:
        """Run additive V15 adapter stack directly on an extracted hidden state ``(B, T, N, D)``.

        When ``self.enabled=False``, returns ``(hidden, None, None)`` with exact ``0.000e+00`` diff.
        When ``self.enabled=True``, re-validates ``typed_batch`` fail-closed before consuming it.
        """
        _assert_no_autocast_active("V15FamilyAdapterWrapper.forward_hidden")
        _assert_float_ieee_tensor(hidden, "hidden")
        if not self.enabled:
            return hidden, None, None

        self.era_adapter.validate_batch(typed_batch)
        h_4d, _ = _lift_tensor_to_4d(hidden)
        if h_4d.shape[:3] != typed_batch.shape_btn:
            raise ValueError(
                f"hidden spatial shape {tuple(h_4d.shape[:3])} != "
                f"typed_batch.shape_btn {typed_batch.shape_btn}"
            )

        h_era = self.era_adapter.modulate_hidden(hidden, typed_batch)
        ssa_res = self.ssa_bridge(
            h_era,
            typed_batch,
            sector_id=sector_id,
            liquidity_weight=liquidity_weight,
            lead_ring=lead_ring,
            base_session_idx=base_session_idx,
            enabled=True,
            force_sparse=force_sparse,
            force_dense=force_dense,
            return_trace=return_trace,
        )
        if return_trace:
            h_ssa, ssa_trace = ssa_res  # type: ignore[misc]
        else:
            h_ssa = ssa_res  # type: ignore[assignment]
            ssa_trace = None

        horizon_out = self.horizon_head(h_ssa)
        return h_ssa, horizon_out, ssa_trace

    def forward(
        self,
        backbone_input: Any,
        *backbone_args: Any,
        features: Tensor | None = None,
        asset_uid: Tensor | None = None,
        market_id: Tensor | None = None,
        instrument_type: Tensor | None = None,
        listing_epoch_id: Tensor | None = None,
        decision_ts_ns: Tensor | None = None,
        label_avail_ts_ns: Tensor | None = None,
        public_avail_ts_ns: Tensor | None = None,
        presence_flags: Tensor | None = None,
        absent_reason: Tensor | None = None,
        typed_batch: TypedEraBatch | None = None,
        sector_id: Tensor | None = None,
        liquidity_weight: Tensor | None = None,
        lead_ring: CausalLeadLagRingBuffer | None = None,
        base_session_idx: int = 0,
        force_sparse: bool = False,
        force_dense: bool = False,
        return_trace: bool = False,
        backbone_kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        """Forward pass preserving bit-exact backbone passthrough when ``enabled=False``.

        When ``enabled=True``, validates typed inputs (including prebuilt ``typed_batch``) via
        ``DatasetEraAdapter``, executes ``self.backbone`` with ``FM-8`` isolation, applies
        Single-Zero ``[ERA_ABSENT]`` + ``DualSSABridge``, and decodes all canonical horizons x
        19 quantiles via ``UnifiedHorizonHead``.
        """
        _assert_no_autocast_active("V15FamilyAdapterWrapper.forward")
        bb_kw = dict(backbone_kwargs) if backbone_kwargs else {}
        if not self.enabled:
            if any(_contains_panel_aligned(a) for a in backbone_args):
                backbone_args = tuple(_unwrap_panel_aligned_passthrough(a) for a in backbone_args)
            if any(_contains_panel_aligned(v) for v in bb_kw.values()):
                bb_kw = {k: _unwrap_panel_aligned_passthrough(v) for k, v in bb_kw.items()}
            return self.backbone(backbone_input, *backbone_args, **bb_kw)

        # Ingest OR re-validate prebuilt typed_batch BEFORE running neural ops (fail-closed!)
        if typed_batch is None:
            feat_in = features
            if feat_in is None:
                if isinstance(backbone_input, Tensor):
                    feat_in = backbone_input
                elif isinstance(backbone_input, Mapping):
                    for key in ("features", "prices"):
                        if isinstance(backbone_input.get(key), Tensor):
                            feat_in = backbone_input[key]
                            break
            is_native_mac = type(self.backbone).__name__ == "TitansMAC"
            if (
                isinstance(feat_in, Tensor)
                and feat_in.ndim == 3
                and _is_single_decision_clock(
                    decision_ts_ns,
                    asset_uid,
                    n_cand=int(feat_in.shape[0]),
                    s_cand=int(feat_in.shape[1]),
                    is_native_mac=is_native_mac,
                    public_avail_ts_ns=public_avail_ts_ns,
                    label_avail_ts_ns=label_avail_ts_ns,
                    market_id=market_id,
                    instrument_type=instrument_type,
                    listing_epoch_id=listing_epoch_id,
                    presence_flags=presence_flags,
                    absent_reason=absent_reason,
                )
                and (int(feat_in.shape[0]) > 1 or int(feat_in.shape[1]) != 1 or is_native_mac)
            ):
                feat_in = feat_in[:, -1, :]
            if feat_in is None:
                raise ValueError(
                    "Unable to locate feature tensor for DatasetEraAdapter.ingest; "
                    "pass features= or typed_batch="
                )
            if (
                asset_uid is None
                or market_id is None
                or instrument_type is None
                or decision_ts_ns is None
            ):
                raise ValueError(
                    "enabled=True requires typed_batch or explicit (asset_uid, market_id, "
                    "instrument_type, decision_ts_ns)"
                )
            typed_batch = self.era_adapter.ingest(
                features=feat_in,
                asset_uid=asset_uid,
                market_id=market_id,
                instrument_type=instrument_type,
                listing_epoch_id=listing_epoch_id,
                decision_ts_ns=decision_ts_ns,
                label_avail_ts_ns=label_avail_ts_ns,
                public_avail_ts_ns=public_avail_ts_ns,
                presence_flags=presence_flags,
                absent_reason=absent_reason,
            )
        else:
            self.era_adapter.validate_batch(typed_batch)

        self._validate_backbone_input_matches_batch(
            backbone_input,
            typed_batch,
            explicit_features=features,
        )

        backbone_out, h_base, bb_aux, bb_state = self._run_backbone_with_fm8_isolation(
            backbone_input,
            backbone_args,
            bb_kw,
            typed_batch,
        )

        h_adapted, horizon_out, ssa_trace = self.forward_hidden(
            h_base,
            typed_batch,
            sector_id=sector_id,
            liquidity_weight=liquidity_weight,
            lead_ring=lead_ring,
            base_session_idx=base_session_idx,
            force_sparse=force_sparse,
            force_dense=force_dense,
            return_trace=return_trace,
        )

        out: dict[str, Any] = (
            dict(backbone_out)
            if isinstance(backbone_out, Mapping)
            else {"backbone_output": backbone_out, "final_hidden": h_base}
        )
        if bb_aux:
            out["backbone_aux"] = bb_aux
        if bb_state is not None:
            out["backbone_state"] = bb_state
        out["v15_base_hidden"] = h_base
        out["v15_hidden"] = h_adapted
        out["v15_residual_delta"] = h_adapted - h_base
        out["v15_horizon"] = horizon_out
        out_batch = (
            dc_replace(typed_batch, original_ndim=int(h_adapted.ndim))
            if h_adapted.ndim in (2, 3, 4) and int(typed_batch.original_ndim) != int(h_adapted.ndim)
            else typed_batch
        )
        out["v15_batch"] = out_batch
        out["v15_metadata"] = self.checkpoint_metadata()
        if return_trace:
            out["v15_ssa_trace"] = ssa_trace
        return out

    @torch.no_grad()
    def verify_off_switch_parity(
        self,
        backbone_input: Any,
        *backbone_args: Any,
        backbone_kwargs: Mapping[str, Any] | None = None,
    ) -> float:
        """Verify ``enabled=False => 0.000e+00`` bit-exact output & RNG parity vs raw backbone."""
        prev_enabled = self.enabled
        _assert_no_autocast_active("V15FamilyAdapterWrapper.forward")
        bb_kw = dict(backbone_kwargs) if backbone_kwargs else {}
        bb_snap = _snapshot_backbone_mutable_state(self.backbone)
        try:
            self.set_enabled(False)
            rng_before = torch.get_rng_state()
            torch.set_rng_state(rng_before.clone())
            out_wrapped = self.forward(backbone_input, *backbone_args, backbone_kwargs=bb_kw)
            rng_after_wrapped = torch.get_rng_state()

            _restore_backbone_mutable_state(bb_snap)
            torch.set_rng_state(rng_before.clone())
            out_direct = self.backbone(backbone_input, *backbone_args, **bb_kw)
            rng_after_direct = torch.get_rng_state()

            if not bool(torch.equal(rng_after_wrapped, rng_after_direct)):
                raise RuntimeError("OFF-SWITCH RNG DRIFT: enabled=False altered torch RNG state")

            h_w = _extract_backbone_hidden(out_wrapped, self.hidden_dim)
            h_d = _extract_backbone_hidden(out_direct, self.hidden_dim)
            return float((h_w - h_d).abs().max().item())
        finally:
            _restore_backbone_mutable_state(bb_snap)
            self.set_enabled(prev_enabled)

    @torch.no_grad()
    def verify_single_zero_init(
        self,
        backbone_input: Any,
        *backbone_args: Any,
        typed_batch: TypedEraBatch,
        backbone_kwargs: Mapping[str, Any] | None = None,
    ) -> float:
        """Verify Single-Zero ``W_out=0`` initial perturbation == ``0.000e+00``."""
        prev_enabled = self.enabled
        try:
            self.set_enabled(True)
            out = self.forward(
                backbone_input,
                *backbone_args,
                typed_batch=typed_batch,
                backbone_kwargs=backbone_kwargs,
            )
            delta: Tensor = out["v15_residual_delta"]
            return float(delta.abs().max().item())
        finally:
            self.set_enabled(prev_enabled)


def create_v15_family_adapter(
    family_id: str,
    dataset_era: DatasetEra | str,
    backbone: nn.Module,
    *,
    data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
    hidden_dim: int | None = None,
    enabled: bool = True,
    **kwargs: Any,
) -> V15FamilyAdapterWrapper:
    """Factory creating a configured ``V15FamilyAdapterWrapper`` for any ``(family, era)`` pair."""
    spec = get_family_spec(family_id)
    era = parse_dataset_era(dataset_era)
    mode = parse_data_mode(data_mode)

    resolved_dim = hidden_dim
    if resolved_dim is None:
        bb_dim = getattr(backbone, "hidden_dim", None)
        resolved_dim = (
            int(bb_dim) if isinstance(bb_dim, int) and bb_dim >= 4 else spec.default_hidden_dim
        )

    cfg = V15AdapterWrapperConfig(
        family_id=spec.family_id,
        dataset_era=era,
        data_mode=mode,
        hidden_dim=int(resolved_dim),
        enabled=bool(enabled),
        **kwargs,
    )
    return V15FamilyAdapterWrapper(backbone=backbone, config=cfg)


def compute_fm8_isolated_f5_composite_loss(
    out: Mapping[str, Any],
    targets: Mapping[str, Tensor],
    *,
    prev_pred: Tensor | None = None,
    exposures: Tensor | None = None,
    horizon_mask: Tensor | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute F5 composite loss strictly per ``FM-8`` partition (ZERO cross-market pooling!).

    Slices ``targets``, ``prev_pred``, ``exposures``, and ``horizon_mask`` cleanly by each
    partition's ``fm8_partition_columns`` and runs ``compute_f5_composite_loss`` independently on
    each partition output (with authoritative per-market ``extreme_noise_market`` -> 5 bps US vs
    15 bps CN!). Sums partition totals with fixed unit weights so US loss & US parameter gradients
    have exact ``0.000e+00`` dependence on CN returns/targets.
    """
    _assert_no_autocast_active("compute_fm8_isolated_f5_composite_loss")

    def _assert_ieee_float_tree(obj: Any, path_str: str, seen: set[int]) -> None:
        if isinstance(obj, Tensor):
            if obj.is_floating_point():
                _assert_float_ieee_tensor(obj, path_str)
            return
        if obj is None or isinstance(
            obj, (bool, int, float, complex, str, bytes, Enum, type, ModuleType, nn.Module)
        ):
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, Mapping):
            for k_m, v_m in obj.items():
                _assert_ieee_float_tree(k_m, f"{path_str}.key({k_m!r})", seen)
                _assert_ieee_float_tree(v_m, f"{path_str}[{k_m!r}]", seen)
        elif isinstance(obj, (tuple, list, set, frozenset, deque)):
            for i_m, v_m in enumerate(obj):
                _assert_ieee_float_tree(v_m, f"{path_str}[{i_m}]", seen)
        elif is_dataclass(obj) and not isinstance(obj, type):
            for f_dc in dataclass_fields(obj):
                _assert_ieee_float_tree(getattr(obj, f_dc.name), f"{path_str}.{f_dc.name}", seen)

    seen_ids: set[int] = set()
    _assert_ieee_float_tree(out, "out", seen_ids)
    _assert_ieee_float_tree(targets, "targets", seen_ids)
    _assert_ieee_float_tree(prev_pred, "prev_pred", seen_ids)
    _assert_ieee_float_tree(exposures, "exposures", seen_ids)
    _assert_ieee_float_tree(horizon_mask, "horizon_mask", seen_ids)
    _assert_ieee_float_tree(kwargs, "kwargs", seen_ids)

    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import compute_f5_composite_loss

    part_outs = out.get("fm8_partition_outputs")
    part_cols = out.get("fm8_partition_columns")
    if not isinstance(part_outs, Mapping) or not isinstance(part_cols, Mapping) or not part_outs:
        if out.get("fm8_multi_market"):
            raise ValueError(
                "FM-8 LOSS ISOLATION VIOLATION: multi-market F5 output lacks "
                "'fm8_partition_outputs' / 'fm8_partition_columns'"
            )
        single_loss = compute_f5_composite_loss(
            dict(out),
            dict(targets),
            prev_pred=prev_pred,
            exposures=exposures,
            horizon_mask=horizon_mask,
            **kwargs,
        )
        return {**single_loss, "per_partition": {0: single_loss}}

    v15_batch = out.get("v15_batch")
    n_total = (
        int(v15_batch.shape_btn[2])
        if isinstance(v15_batch, TypedEraBatch)
        else int(out["final_hidden"].shape[0])
    )
    per_partition: dict[int, dict[str, Tensor]] = {}
    totals: list[Tensor] = []
    multitasks: list[Tensor] = []
    tail_ranks: list[Tensor] = []
    for p in sorted(part_outs.keys()):
        col_t = part_cols[p]
        po_p = _apply_partition_market_tag(part_outs[p], int(p))
        sub_targets = {
            tk: (
                tv.index_select(0, col_t.to(tv.device))
                if isinstance(tv, Tensor) and tv.ndim >= 1 and int(tv.shape[0]) == n_total
                else tv
            )
            for tk, tv in targets.items()
        }
        sub_prev = (
            prev_pred.index_select(0, col_t.to(prev_pred.device))
            if isinstance(prev_pred, Tensor)
            and prev_pred.ndim >= 1
            and int(prev_pred.shape[0]) == n_total
            else prev_pred
        )
        sub_exp = (
            exposures.index_select(0, col_t.to(exposures.device))
            if isinstance(exposures, Tensor)
            and exposures.ndim >= 1
            and int(exposures.shape[0]) == n_total
            else exposures
        )
        sub_hm = (
            horizon_mask.index_select(0, col_t.to(horizon_mask.device))
            if isinstance(horizon_mask, Tensor)
            and horizon_mask.ndim >= 2
            and int(horizon_mask.shape[0]) == n_total
            else horizon_mask
        )
        lp = compute_f5_composite_loss(
            po_p,
            sub_targets,
            prev_pred=sub_prev,
            exposures=sub_exp,
            horizon_mask=sub_hm,
            **kwargs,
        )
        per_partition[int(p)] = lp
        totals.append(lp["total"])
        multitasks.append(lp["multitask"])
        tail_ranks.append(lp["tail_rank"])

    return {
        "total": torch.stack(totals).sum(),
        "multitask": torch.stack(multitasks).sum(),
        "tail_rank": torch.stack(tail_ranks).sum(),
        "per_partition": per_partition,
    }


__all__ = [
    "CANONICAL_FAMILY_IDS",
    "FAMILY_REGISTRY",
    "FamilySpec",
    "PanelAlignedKwarg",
    "STEP_MUTABLE_BUFFER_TOKENS",
    "V15AdapterWrapperConfig",
    "V15FamilyAdapterWrapper",
    "build_reference_backbone",
    "compute_fm8_isolated_f5_composite_loss",
    "create_v15_family_adapter",
    "get_family_spec",
    "list_family_dataset_matrix",
    "resolve_family_id",
]

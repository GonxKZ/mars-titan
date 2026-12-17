"""MAC con salida al cierre del segmento y estado explícito por flujo."""

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .causal_convolution import CausalDepthwiseConvolution
from .config import MACConfig, require_identity
from .differential_attention import DifferentialMap
from .key_competition import competitive_normalize
from .neural_memory import NeuralMemory
from .state import (
    MACState,
    check_differentiable,
    check_finite,
    copy_state,
    require_payload,
)

_RMS_BILINEAR_EPS: float = 1e-12
_RMS_BILINEAR_SEED_XOR: int = 0x517CC1B727220A95


def build_causal_bimac_mask(
    persistent_tokens: int,
    segment_length: int,
    *,
    device: torch.device,
) -> Tensor:
    """Exact Block-Causal Interleaved MAC mask A_BiMAC over packed [P, h, S].

    In PyTorch MultiheadAttention boolean mask semantics, ``True`` blocks attention
    and ``False`` allows attention. Over ``[P (n_p), h (L), S (L)]``:
      - ``P -> P``: causal lower-triangular (``triu(1)`` blocked); ``P -> h, S`` blocked.
      - ``h -> P``: allowed; ``h -> h``: causal (``triu(1)`` blocked); ``h -> S`` blocked.
      - ``S -> P``: allowed; ``S -> h``: strictly causal ``h[0..tau]`` (``triu(1)`` blocked
        so ``S[tau]`` NEVER sees ``h[tau+1..L-1]``!); ``S -> S``: causal (``triu(1)`` blocked).
    """
    n_p = int(persistent_tokens)
    length = int(segment_length)
    total = n_p + 2 * length
    mask = torch.ones((total, total), dtype=torch.bool, device=device)
    if n_p > 0:
        mask[:n_p, :n_p] = torch.ones((n_p, n_p), dtype=torch.bool, device=device).triu(1)
    h_start = n_p
    h_end = n_p + length
    s_start = h_end
    triu_l = torch.ones((length, length), dtype=torch.bool, device=device).triu(1)
    if n_p > 0:
        mask[h_start:h_end, :n_p] = False
        mask[s_start:total, :n_p] = False
    mask[h_start:h_end, h_start:h_end] = triu_l
    mask[s_start:total, h_start:h_end] = triu_l
    mask[s_start:total, s_start:total] = triu_l
    return mask


def _smooth_rms_normalize(x: Tensor, eps: float = _RMS_BILINEAR_EPS) -> Tensor:
    """Overflow-proof C^infty RMS normalization exact across subnormals (1e-25) to 1e30+."""
    scale = x.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
    x_s = x / scale
    inv_rms = torch.rsqrt(x_s.pow(2).mean(dim=-1, keepdim=True) + eps / (scale * scale))
    return x_s * inv_rms


class TitansMAC(nn.Module):
    """Atiende [P, h, S] con máscara Block-Causal A_BiMAC y fusión RMS-bilineal acotada."""

    def __init__(
        self,
        config: MACConfig,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        post_sdpa_gate: str = "off",
        differential_use_group_rmsnorm: bool = False,
        differential_lambda_init: float = 0.0,
        legacy_mac_v1: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(config, MACConfig):
            raise ValueError("Se necesita MACConfig")
        if not isinstance(legacy_mac_v1, bool):
            raise ValueError(
                f"legacy_mac_v1 debe ser bool, recibido {type(legacy_mac_v1).__name__}"
            )
        if post_sdpa_gate not in ("off", "head_scalar", "elementwise"):
            raise ValueError(
                f"post_sdpa_gate inválido {post_sdpa_gate!r}; "
                "válidos: ('off', 'head_scalar', 'elementwise')"
            )
        self.config = config
        self.post_sdpa_gate = str(post_sdpa_gate)
        self.legacy_mac_v1 = bool(legacy_mac_v1)
        self.memory = NeuralMemory(config.memory, dtype=dtype)
        dim = config.memory.dim
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.parameter_seed)
            self.query_projection = nn.Linear(dim, dim, bias=False, dtype=dtype)
            self.attention = nn.MultiheadAttention(
                dim, config.heads, dropout=0.0, bias=False, batch_first=True, dtype=dtype
            )
            self.persistent = nn.Parameter(torch.empty(config.persistent_tokens, dim, dtype=dtype))
            nn.init.normal_(self.persistent, std=dim**-0.5)
            if config.memory.qkv_convolution:
                # Se sortea después de los parámetros anteriores para que estos conserven sus
                # valores con la misma semilla.
                self.query_convolution = CausalDepthwiseConvolution(
                    dim, config.memory.qkv_convolution, dtype=dtype
                )
        # U1 de #786 sortea sus proyecciones con una semilla derivada, fuera del generador global.
        self.differential = (
            DifferentialMap(
                dim,
                config.heads,
                seed=config.parameter_seed,
                dtype=dtype,
                use_group_rmsnorm=bool(differential_use_group_rmsnorm),
                lambda_init=float(differential_lambda_init),
            )
            if config.differential_attention is not None
            else None
        )
        # U-08: opt-in post-SDPA sigmoid Gated Attention (Single-Zero W_theta=0 => 2*sig(0)==1.0)
        if self.post_sdpa_gate == "head_scalar":
            self.sdpa_gate_proj: nn.Linear | None = nn.Linear(
                dim, config.heads, bias=False, dtype=dtype
            )
            nn.init.zeros_(self.sdpa_gate_proj.weight)
        elif self.post_sdpa_gate == "elementwise":
            self.sdpa_gate_proj = nn.Linear(dim, dim, bias=False, dtype=dtype)
            nn.init.zeros_(self.sdpa_gate_proj.weight)
        else:
            self.sdpa_gate_proj = None
        # Causal-BiMAC spectral-bounded sign-preserving RMS-bilinear memory fusion (#1970/#1983).
        # Instantiated with a derived isolated seed only when memory is enabled and legacy OFF.
        # Bottleneck r = min(64, max(4, dim // 4)) stays O(D) memory (~6 MiB at D=8192!).
        if not self.legacy_mac_v1 and config.memory_mode != "disabled":
            fusion_hidden = min(64, max(4, dim // 4))
            fusion_seed = (
                int(config.parameter_seed) ^ _RMS_BILINEAR_SEED_XOR
            ) & 0x7FFF_FFFF_FFFF_FFFF
            with torch.device("cpu"), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(fusion_seed)
                self.rms_bilinear_w1: nn.Linear | None = nn.Linear(
                    2 * dim, fusion_hidden, bias=True, dtype=dtype
                )
                self.rms_bilinear_w2: nn.Linear | None = nn.Linear(
                    fusion_hidden, dim, bias=True, dtype=dtype
                )
                # Bounded spectral gain gamma_eff = 0.5 * tanh(gamma) in (-0.5, +0.5);
                # initialized at atanh(0.5) so gamma_eff == 0.25 (non-zero for gradcheck!).
                self.rms_bilinear_gamma: nn.Parameter | None = nn.Parameter(
                    torch.full((), 0.5493061443340549, dtype=dtype)
                )
        else:
            self.rms_bilinear_w1 = None
            self.rms_bilinear_w2 = None
            self.rms_bilinear_gamma = None
        self.to(device=device)

    def initial_state(
        self,
        batch_size: int,
        *,
        differentiable: bool | None = None,
        v15_coupling=None,
    ) -> MACState:
        if differentiable is None:
            eff_diff = bool(
                v15_coupling is not None
                and bool(getattr(v15_coupling, "enabled", False))
                and torch.is_grad_enabled()
            )
        else:
            check_differentiable(differentiable)
            eff_diff = differentiable
        return MACState(
            self.memory.initial_state(batch_size, differentiable=eff_diff),
            self.config.fingerprint(),
            self.memory.initial_windows(batch_size, 1),
        )

    def _validate_state(self, state: MACState) -> None:
        if not isinstance(state, MACState) or state.config_id != self.config.fingerprint():
            raise ValueError("El estado MAC pertenece a otro contrato de configuración")
        self.memory.validate_state(state.memory)
        self.validate_query_window(state)

    def validate_query_window(self, state: MACState, *, device=None) -> None:
        """La ventana de q no comparte almacenamiento con el estado de la memoria."""
        memory = state.memory
        storage_ids = {
            (value.device, value.untyped_storage().data_ptr())
            for value in (
                *memory.weights,
                *memory.momentum,
                memory.steps,
                *memory.convolution,
                *memory.levels,
                *memory.modulation,
            )
        }
        self.memory.validate_windows(
            state.convolution,
            1,
            state.memory.steps.shape[0],
            device=device,
            storage_ids=storage_ids,
        )

    def forward(
        self,
        segment: Tensor,
        state: MACState,
        *,
        differentiable: bool | None = None,
        gate_shift: dict | None = None,
        surprise: list | None = None,
        v15_coupling=None,
        v15_context=None,
        v15_factor_bridge=None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
        v15_qk_norm: bool | None = None,
    ) -> tuple[Tensor, MACState]:
        """`gate_shift` y `surprise` llegan a la escritura de la memoria, que solo existe online."""
        v15_active = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        v15_qknorm_active = v15_active if v15_qk_norm is None else bool(v15_qk_norm)
        v15_bridge_active = (
            v15_factor_bridge is not None
            and v15_factors is not None
            and bool(getattr(v15_factor_bridge, "enabled", True))
        )
        if differentiable is None:
            state_has_grad = any(w.requires_grad for w in state.memory.weights)
            eff_diff = (
                bool(torch.is_grad_enabled())
                if (state_has_grad or v15_active or v15_bridge_active or v15_qknorm_active)
                else False
            )
        else:
            check_differentiable(differentiable)
            eff_diff = differentiable
        if v15_active or v15_bridge_active or v15_qknorm_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
            )

            assert_v15_strict_fp32_runtime(segment, v15_factors, module=self)
        if (gate_shift is not None or surprise is not None) and self.config.memory_mode != "online":
            raise ValueError("Las puertas moduladas necesitan la memoria online")
        self._validate_state(state)
        self.memory.validate_input(segment, state.memory)
        batch, length, _ = segment.shape
        if length > self.config.max_segment:
            raise ValueError("El segmento supera el presupuesto de tokens de MAC")
        enabled = self.config.memory_mode != "disabled"
        packed_length = 2 * length + self.config.persistent_tokens if enabled else length
        elements = batch * self.config.heads * packed_length**2
        if self.differential is not None:
            # El segundo mapa de U1 solo tiene las filas de las consultas del segmento.
            elements += batch * self.config.heads * length * packed_length
        if elements > self.config.max_attention_elements:
            raise ValueError("La atención supera el presupuesto de elementos")
        windows = state.convolution
        with torch.set_grad_enabled(eff_diff):
            if enabled:
                queries, window = self.memory.project(
                    self.query_projection(segment),
                    getattr(self, "query_convolution", None),
                    windows[0] if windows else None,
                )
                windows = () if window is None else (window,)
                if self.config.memory.key_competition is not None:
                    queries = competitive_normalize(queries, self.config.memory.key_competition)
                elif self.config.memory.normalize_qk:
                    queries = F.normalize(queries, dim=-1, eps=1e-12)
                retrieved = self.memory.read(queries, state.memory)
                prefix = self.persistent.unsqueeze(0).expand(batch, -1, -1)
                packed = torch.cat((prefix, retrieved, segment), dim=1)
            else:
                packed = segment
            check_finite(packed, "La entrada de atención")
            if enabled and not self.legacy_mac_v1:
                mask = build_causal_bimac_mask(
                    self.config.persistent_tokens, length, device=segment.device
                )
            else:
                mask = torch.ones(
                    packed_length, packed_length, dtype=torch.bool, device=segment.device
                ).triu(1)
            if self.config.attention_layout == "sequence_contiguous_v1":
                # MultiheadAttention transpone antes de QKV. Hacer contigua esa vista evita
                # que matmul elija mm o bmm según requires_grad en la proyección sin sesgo.
                packed = packed.transpose(0, 1).contiguous().transpose(0, 1)
            if v15_qknorm_active:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    titans_mac_qknorm_attention,
                )

                attended = titans_mac_qknorm_attention(
                    packed, self.attention, heads=self.config.heads, attn_mask=mask
                )
            else:
                attended, _ = self.attention(
                    packed, packed, packed, attn_mask=mask, need_weights=False
                )
            observed = attended[:, -length:]
            if self.differential is not None:
                # U1 resta el segundo mapa con los valores de la MHA. Con λ nulo resta cero.
                values_weight = self.attention.in_proj_weight[2 * self.config.memory.dim :]
                if v15_qknorm_active:
                    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                        titans_mac_qknorm_differential,
                    )

                    observed = observed - titans_mac_qknorm_differential(
                        packed,
                        self.differential,
                        values_weight,
                        self.attention.out_proj,
                        mask,
                        length,
                    )
                else:
                    observed = observed - self.differential(
                        packed, values_weight, self.attention.out_proj, mask, length
                    )
            if self.sdpa_gate_proj is not None:
                gate_logits = self.sdpa_gate_proj(segment)
                gate_scale = 2.0 * torch.sigmoid(gate_logits)
                if self.post_sdpa_gate == "head_scalar":
                    head_dim = self.config.memory.dim // self.config.heads
                    observed = (
                        observed.view(batch, length, self.config.heads, head_dim)
                        * gate_scale.unsqueeze(-1)
                    ).view(batch, length, self.config.memory.dim)
                else:
                    observed = observed * gate_scale
            check_finite(observed, "La salida de atención")
            if self.config.memory_mode == "online":
                next_memory = self.memory.update(
                    observed,
                    state.memory,
                    differentiable=eff_diff,
                    gate_shift=gate_shift,
                    surprise=surprise,
                    v15_coupling=v15_coupling,
                    v15_context=v15_context,
                )
            else:
                next_memory = copy_state(state.memory, differentiable=eff_diff)
            output = observed[:, -1]
            if enabled:
                mem_read = self.memory.read(output.unsqueeze(1), next_memory).squeeze(1)
                if self.legacy_mac_v1:
                    output = output * mem_read
                else:
                    if (
                        self.rms_bilinear_w1 is None
                        or self.rms_bilinear_w2 is None
                        or self.rms_bilinear_gamma is None
                    ):
                        raise RuntimeError("Fusión RMS-bilineal no inicializada en TitansMAC")
                    o_rms = _smooth_rms_normalize(output)
                    m_rms = _smooth_rms_normalize(mem_read)
                    gate = torch.sigmoid(
                        self.rms_bilinear_w2(
                            F.silu(self.rms_bilinear_w1(torch.cat((o_rms, m_rms), dim=-1)))
                        )
                    )
                    gamma_eff = 0.5 * torch.tanh(self.rms_bilinear_gamma)
                    output = o_rms * (1.0 + gamma_eff * (gate * torch.tanh(m_rms)))
            else:
                output = output.clone()
                # Sin memoria no se calculan consultas y la ventana conserva su valor.
                windows = tuple(window.clone() for window in windows)
            if v15_active:
                output, _ = v15_coupling(output, context=v15_context)
            if v15_bridge_active:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    apply_v15_optional_factor_bridge,
                    extract_v15_fm8_partition_ids,
                )

                output = apply_v15_optional_factor_bridge(
                    output,
                    v15_factor_bridge,
                    v15_factors,
                    factor_mask=v15_factor_mask,
                    fm8_partition_ids=extract_v15_fm8_partition_ids(v15_context),
                )
            if v15_active or v15_bridge_active or v15_qknorm_active:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    attach_v15_strict_fp32_backward_guard,
                )

                output = attach_v15_strict_fp32_backward_guard(output)
            check_finite(output, "La salida de MAC")
        if not eff_diff:
            output = output.detach()
        return output, MACState(next_memory, state.config_id, windows)

    def get_extra_state(self) -> dict:
        return {
            "configuration": self.config.identity(),
            "dtype": str(self.persistent.dtype),
            "legacy_mac_v1": self.legacy_mac_v1,
        }

    def set_extra_state(self, state: object) -> None:
        require_identity(state, self.get_extra_state())

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        require_identity(state_dict.get(prefix + "_extra_state"), self.get_extra_state())
        require_identity(
            state_dict.get(prefix + "memory._extra_state"), self.memory.get_extra_state()
        )
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def export_state(self, state: MACState) -> dict:
        self._validate_state(state)
        payload = {
            "schema_version": 1,
            "configuration": self.config.identity(),
            "memory": self.memory.export_state(state.memory),
        }
        if self.config.memory.window:
            payload["convolution"] = tuple(window.detach().clone() for window in state.convolution)
        return payload

    def payload_fields(self) -> set[str]:
        fields = {"schema_version", "configuration", "memory"}
        return fields | {"convolution"} if self.config.memory.window else fields

    def restore_state(self, payload: object) -> MACState:
        value = require_payload(payload, self.payload_fields())
        require_identity(value["configuration"], self.config.identity())
        state = MACState(
            self.memory.restore_state(value["memory"]),
            self.config.fingerprint(),
            value.get("convolution", ()),
        )
        self.validate_query_window(state)
        return replace(state, convolution=tuple(w.detach().clone() for w in state.convolution))

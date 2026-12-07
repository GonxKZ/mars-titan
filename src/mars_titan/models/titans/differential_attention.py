"""Atención diferencial `differential_attention_v1` sobre la secuencia de MAC, U1 de #786.

El Transformer diferencial (Ye y otros, ICLR 2025, sección 2.1) resta dos mapas softmax para
cancelar el ruido que comparten: (softmax(Q₁K₁ᵀ/√d) − λ softmax(Q₂K₂ᵀ/√d))V. Aquí el primer
mapa es el de la atención multicabeza de MAC, sin cambios, y el segundo usa dos proyecciones
nuevas de consultas y claves con los valores de la propia atención:

    o = MHA(P)_S − W_O [λ_h softmax(Q₂,h K₂,hᵀ/√d_h + máscara) V_h]_h,

con P la secuencia [memoria persistente, lectura de memoria, segmento], S las posiciones del
segmento, V_h los valores de la cabeza h de la MHA y W_O su proyección de salida. λ_h es un
escalar por cabeza que empieza en cero, así que al empezar o coincide con MAC y λ recibe
gradiente desde el primer paso. Q₂ y K₂ se sortean con la cota de xavier del `in_proj` de la
MHA, con una semilla derivada de la de MAC y sin consumir el generador global.

Desviaciones respecto al artículo: λ es un escalar directo y no la reparametrización con
λ_init, no hay normalización por cabeza ni el factor (1 − λ_init), y V tiene la dimensión de
la cabeza y no el doble. Las tres cambiarían la salida al empezar. Solo se calculan las
consultas del segmento, que son las únicas posiciones que MAC usa.
"""

import hashlib
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DIFFERENTIAL_ATTENTION = "differential_attention_v1"


def identity() -> dict:
    return dict(
        name=DIFFERENTIAL_ATTENTION,
        first_map="mac_multihead_attention_unchanged",
        second_map="new_query_and_key_projections_with_the_mha_values",
        weight="lambda_per_head_initialized_at_zero",
        head_normalization="none",
        output="subtracted_through_the_mha_output_projection",
        queries="segment_positions_only",
        initialization="xavier_bound_of_the_in_proj_from_a_derived_seed",
        source="arxiv_2410_05258_section_2_1",
    )


class DifferentialMap(nn.Module):
    """Segundo mapa de atención ponderado por λ_h y proyectado con W_O (`v1` & opt-in `v2` U-13)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        *,
        seed: int,
        dtype: torch.dtype,
        use_group_rmsnorm: bool = False,
        lambda_init: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("heads debe dividir dim")
        if not (0.0 <= float(lambda_init) < 1.0):
            raise ValueError(f"lambda_init must be in [0, 1); got {lambda_init}")
        self.use_group_rmsnorm = bool(use_group_rmsnorm)
        self.lambda_init = float(lambda_init)
        width = dim // heads
        derived = hashlib.sha256(f"{DIFFERENTIAL_ATTENTION}/{seed}".encode()).digest()
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int.from_bytes(derived[:7], "little"))
            # La misma cota que xavier_uniform da al in_proj [3·dim, dim] de la MHA.
            bound = math.sqrt(6 / (4 * dim))
            drawn = torch.empty(2 * dim, dim, dtype=dtype).uniform_(-bound, bound)
        self.query = nn.Parameter(drawn[:dim].clone())
        self.key = nn.Parameter(drawn[dim:].clone())
        self.weight = nn.Parameter(torch.zeros(heads, dtype=dtype))
        if self.use_group_rmsnorm:
            # U-13 / P1-2: Ye et al. (ICLR 2025, arXiv:2410.05258 §2.1) per-head GroupRMSNorm +
            # exponential lambda reparameterization with paired N(0, 0.1) init
            # (`q1 == q2`, `k1 == k2` at birth -> `exp(dot1) - exp(dot2) == 0.0` bit-identically
            # for exact Single-Zero identity when `lambda_init == 0.0`, while breaking the `0 * 0`
            # saddle so `lambda_q1/k1/q2/k2` & `weight` all receive non-zero step-0 gradients!).
            with torch.device("cpu"), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int.from_bytes(derived[7:14], "little"))
                q_init = torch.empty(heads, 4, dtype=dtype).normal_(mean=0.0, std=0.1)
                k_init = torch.empty(heads, 4, dtype=dtype).normal_(mean=0.0, std=0.1)
            self.head_rms_weight: nn.Parameter | None = nn.Parameter(
                torch.ones(heads, width, dtype=dtype)
            )
            self.lambda_q1: nn.Parameter | None = nn.Parameter(q_init.clone())
            self.lambda_k1: nn.Parameter | None = nn.Parameter(k_init.clone())
            self.lambda_q2: nn.Parameter | None = nn.Parameter(q_init.clone())
            self.lambda_k2: nn.Parameter | None = nn.Parameter(k_init.clone())
            self.register_parameter("v2_blend_gate", None)
        else:
            self.register_parameter("head_rms_weight", None)
            self.register_parameter("lambda_q1", None)
            self.register_parameter("lambda_k1", None)
            self.register_parameter("lambda_q2", None)
            self.register_parameter("lambda_k2", None)
            self.register_parameter("v2_blend_gate", None)

    def forward(
        self,
        packed: Tensor,
        values_weight: Tensor,
        output_projection: nn.Module,
        mask: Tensor,
        length: int,
    ) -> Tensor:
        """Devuelve W_O[λ_h A₂,h V_h]_h para las últimas `length` posiciones de `packed`.

        `mask` es la máscara booleana de la MHA, con True en las posiciones que no se atienden.
        `output_projection` es la W_O de la MHA de MAC, que no tiene bias, así que con λ nulo
        el resultado es exactamente cero.
        """
        batch, _, dim = packed.shape
        heads = self.weight.shape[0]
        width = dim // heads

        def split(projected: Tensor) -> Tensor:
            return projected.view(batch, -1, heads, width).transpose(1, 2)

        queries = split(F.linear(packed[:, -length:], self.query))
        keys = split(F.linear(packed, self.key))
        values = split(F.linear(packed, values_weight))
        mixed = F.scaled_dot_product_attention(queries, keys, values, attn_mask=~mask[-length:])
        if (
            self.use_group_rmsnorm
            and self.head_rms_weight is not None
            and self.lambda_q1 is not None
            and self.lambda_k1 is not None
            and self.lambda_q2 is not None
            and self.lambda_k2 is not None
        ):
            dot1 = (self.lambda_q1 * self.lambda_k1).sum(dim=-1).clamp(-4.0, 4.0)
            dot2 = (self.lambda_q2 * self.lambda_k2).sum(dim=-1).clamp(-4.0, 4.0)
            lam_h = torch.exp(dot1) - torch.exp(dot2) + self.lambda_init + self.weight
            rms_inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            normed = mixed * rms_inv * self.head_rms_weight.view(1, heads, 1, width)
            scale_h = (1.0 - self.lambda_init) * lam_h
            mixed = normed * scale_h.view(1, heads, 1, 1)
        else:
            mixed = mixed * self.weight.view(1, heads, 1, 1)
        return output_projection(mixed.transpose(1, 2).reshape(batch, length, dim))

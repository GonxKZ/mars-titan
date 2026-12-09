"""Atención entre los activos de una misma sesión `cross_asset_attention_v1` (C5 de #751).

Tras MAC, cada flujo i tiene la representación e_i de su emisión. C5 la combina con las de
los demás activos del mismo mercado y del mismo instante:

    n_i = LayerNorm(e_i)
    a^h_ij = softmax_{j ∈ G(i)}((W^h_q n_i) · (W^h_k n_j) / √d_h)
    e'_i = e_i + W_o [Σ_{j ∈ G(i)} a^h_ij W^h_v n_j]_h

G(i) son las filas del bloque con el mercado y el instante de i. Todas sus entradas están
disponibles en la emisión, así que la mezcla no lee nada posterior. W_o empieza en cero y el
predictor emite al construirse lo mismo que sin C5. Parte de la agregación entre acciones de
MASTER (Li et al., 2024, https://arxiv.org/abs/2312.15235). MASTER la aplica en cada instante
de su ventana, entre la codificación de cada acción y el resumen temporal. Aquí el estado
temporal de cada flujo es el de MAC y solo existe la representación de la emisión, así que C5
mezcla una vez, en el instante de decisión. Tampoco incorpora la puerta guiada por el estado
del mercado de MASTER.

El control `self_only` tiene los mismos parámetros y la misma inicialización, pero G(i) = {i}.
Cada activo solo se atiende a sí mismo y la mezcla se reduce a W_o W_v n_i. Así separa la
información de los demás activos del efecto de añadir una capa residual.

C5 necesita todas las filas de la sesión en el mismo bloque (`session_level`).
"""

import hashlib
import math
from dataclasses import dataclass

import torch
from torch import nn

from .config import bounded_integer, require_identity
from .state import check_finite

CROSS_ASSET_ATTENTION = "cross_asset_attention_v1"
MODES = ("same_session", "self_only")
HEADS = (1, 2, 4, 8)
TILED_ATTENTION_THRESHOLD = 2048
TILED_ATTENTION_Q_BLOCK = 256
TILED_ATTENTION_K_BLOCK = 512


class _TiledFlashAttentionFn(torch.autograd.Function):
    """Exact O(B_q * B_k) streamed FlashAttention forward + backward (zero O(N^2) peak!)."""

    @staticmethod
    def forward(ctx, query, key, value, q_block, k_block):
        size = query.shape[1]
        width = query.shape[2]
        scale = 1.0 / math.sqrt(width)
        acc_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        out = torch.empty_like(query)
        # 9B-P1-6: Store max logit m & log(denom) SEPARATELY so m + log(N) NEVER absorbs log(N)
        # in FP32 when m ~ 2**28 (prevents 2049x gradient blowup in tiled backward!).
        m_buf = torch.empty((query.shape[0], size, 1), dtype=acc_dtype, device=query.device)
        log_denom = torch.empty((query.shape[0], size, 1), dtype=acc_dtype, device=query.device)

        for q_start in range(0, size, q_block):
            q_end = min(q_start + q_block, size)
            q_i = query[:, q_start:q_end, :].to(acc_dtype)
            m = torch.full(
                (query.shape[0], q_end - q_start, 1),
                -math.inf,
                dtype=acc_dtype,
                device=query.device,
            )
            denom = torch.zeros_like(m)
            acc = torch.zeros(
                (query.shape[0], q_end - q_start, width),
                dtype=acc_dtype,
                device=query.device,
            )
            for k_start in range(0, size, k_block):
                k_end = min(k_start + k_block, size)
                k_j = key[:, k_start:k_end, :].to(acc_dtype)
                v_j = value[:, k_start:k_end, :].to(acc_dtype)
                scores = (q_i @ k_j.transpose(-1, -2)) * scale
                block_max = scores.amax(dim=-1, keepdim=True)
                new_m = torch.maximum(m, block_max)
                alpha = torch.exp(m - new_m)
                probs = torch.exp(scores - new_m)
                # 10B-P1-2: FlashAttention-2 running-normalized update so convex combination NEVER
                # overflows intermediate sum (e.g. 512 * 2**120 = 2**129 > FLT_MAX)!
                new_denom = denom * alpha + probs.sum(dim=-1, keepdim=True)
                scale_old = (denom * alpha) / new_denom
                acc = acc * scale_old + (probs / new_denom) @ v_j
                denom = new_denom
                m = new_m
            out[:, q_start:q_end, :] = acc.to(query.dtype)
            m_buf[:, q_start:q_end, :] = m
            log_denom[:, q_start:q_end, :] = torch.log(denom)

        ctx.save_for_backward(query, key, value, out, m_buf, log_denom)
        ctx.q_block = q_block
        ctx.k_block = k_block
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, out, m_buf, log_denom = ctx.saved_tensors
        q_block = ctx.q_block
        k_block = ctx.k_block
        scale = ctx.scale
        size = query.shape[1]
        acc_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32

        g_out = grad_out.to(acc_dtype)
        d_vec = (g_out * out.to(acc_dtype)).sum(dim=-1, keepdim=True)
        dq = torch.zeros(query.shape, dtype=acc_dtype, device=query.device)
        dk = torch.zeros(key.shape, dtype=acc_dtype, device=key.device)
        dv = torch.zeros(value.shape, dtype=acc_dtype, device=value.device)

        for q_start in range(0, size, q_block):
            q_end = min(q_start + q_block, size)
            q_i = query[:, q_start:q_end, :].to(acc_dtype)
            do_i = g_out[:, q_start:q_end, :]
            m_i = m_buf[:, q_start:q_end, :]
            log_d_i = log_denom[:, q_start:q_end, :]
            d_i = d_vec[:, q_start:q_end, :]
            dq_i = torch.zeros_like(q_i)
            for k_start in range(0, size, k_block):
                k_end = min(k_start + k_block, size)
                k_j = key[:, k_start:k_end, :].to(acc_dtype)
                v_j = value[:, k_start:k_end, :].to(acc_dtype)
                scores = (q_i @ k_j.transpose(-1, -2)) * scale
                probs = torch.exp((scores - m_i) - log_d_i)
                dv[:, k_start:k_end, :] += probs.transpose(-1, -2) @ do_i
                dp = do_i @ v_j.transpose(-1, -2)
                ds = probs * (dp - d_i) * scale
                dq_i += ds @ k_j
                dk[:, k_start:k_end, :] += ds.transpose(-1, -2) @ q_i
            dq[:, q_start:q_end, :] = dq_i

        return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype), None, None


def _tiled_same_session_attention(
    query,
    key,
    value,
    *,
    q_block=TILED_ATTENTION_Q_BLOCK,
    k_block=TILED_ATTENTION_K_BLOCK,
):
    """O(B_q * B_k) FlashAttention avoiding O(N^2) forward & backward OOM."""
    return _TiledFlashAttentionFn.apply(query, key, value, int(q_block), int(k_block))


@dataclass(frozen=True)
class CrossAssetAttentionConfig:
    heads: int = 4
    mode: str = "same_session"

    def __post_init__(self):
        if type(self.heads) is not int or self.heads not in HEADS:
            raise ValueError(f"C5 admite {HEADS} cabezas")
        if type(self.mode) is not str or self.mode not in MODES:
            raise ValueError("El modo de C5 debe ser same_session o self_only")

    def identity(self):
        return dict(
            schema_version=1,
            kind=CROSS_ASSET_ATTENTION,
            heads=self.heads,
            mode=self.mode,
            groups="same_market_and_prediction_instant_in_the_block"
            if self.mode == "same_session"
            else "each_row_with_itself",
            position="after_mac_before_head",
            normalization="layer_norm_before_projections",
            output="residual_with_zero_initialized_projection",
            state="none",
            parameter_updates="none_in_forward",
        )


def parse_cross_asset_attention(raw):
    """Aceptar la configuración, sus valores completos o None."""
    if raw is None:
        return None
    if type(raw) is CrossAssetAttentionConfig:
        raw.__post_init__()
        return raw
    if isinstance(raw, dict) and set(raw) == {"heads", "mode"}:
        return CrossAssetAttentionConfig(**raw)
    raise ValueError("cross_asset_attention debe declarar heads y mode, o ser None")


class CrossAssetAttention(nn.Module):
    """Mezcla residual de las representaciones de los activos de cada sesión."""

    session_level = True

    def __init__(self, hidden_size, config, *, seed, dtype=torch.float32):
        super().__init__()
        bounded_integer(hidden_size, "dimensión de C5", 1, 4096)
        bounded_integer(seed, "semilla de C5", 0, 2**32 - 1)
        if type(config) is not CrossAssetAttentionConfig:
            raise ValueError("C5 necesita CrossAssetAttentionConfig")
        config.__post_init__()
        if hidden_size % config.heads:
            raise ValueError("La dimensión de C5 debe ser múltiplo del número de cabezas")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("C5 necesita precisión FP32 o FP64")
        self.config, self.hidden_size = config, hidden_size
        self.head_dim = hidden_size // config.heads
        # La semilla deriva de la del predictor y del nombre, sin consumir el generador
        # global. La variante y su control empiezan con los mismos pesos.
        derived = hashlib.sha256(f"{CROSS_ASSET_ATTENTION}/{seed}".encode()).digest()
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int.from_bytes(derived[:7], "little"))
            self.norm = nn.LayerNorm(hidden_size, dtype=dtype)
            self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False, dtype=dtype)
            self.out = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        nn.init.zeros_(self.out.weight)

    def get_extra_state(self):
        return dict(configuration=self.config.identity(), hidden_size=self.hidden_size)

    def set_extra_state(self, state):
        require_identity(state, self.get_extra_state())

    def groups(
        self,
        markets,
        prediction_at,
        *,
        instrument_types=None,
        fm8_partition_ids=None,
    ):
        """Filas de cada sesión/partición FM-8 del bloque, en el orden de primera aparición."""
        if fm8_partition_ids is not None:
            fm8_seq = (
                fm8_partition_ids.detach().tolist()
                if isinstance(fm8_partition_ids, torch.Tensor)
                else list(fm8_partition_ids)
            )
            if len(fm8_seq) != len(markets):
                raise ValueError("fm8_partition_ids debe tener la misma longitud que markets")
        else:
            mkt_seq = (
                markets.detach().tolist() if isinstance(markets, torch.Tensor) else list(markets)
            )
            if instrument_types is not None:
                inst_seq = (
                    instrument_types.detach().tolist()
                    if isinstance(instrument_types, torch.Tensor)
                    else list(instrument_types)
                )
                if len(inst_seq) != len(mkt_seq):
                    raise ValueError("instrument_types debe tener la misma longitud que markets")
                fm8_seq = [
                    (int(m) * 16 + int(it))
                    if isinstance(m, int)
                    and not isinstance(m, bool)
                    and isinstance(it, int)
                    and not isinstance(it, bool)
                    else (m, it)
                    for m, it in zip(mkt_seq, inst_seq, strict=True)
                ]
            else:
                fm8_seq = mkt_seq
        ts_seq = (
            prediction_at.detach().tolist()
            if isinstance(prediction_at, torch.Tensor)
            else list(prediction_at)
        )
        sessions: dict[object, list[int]] = {}
        for row, key in enumerate(zip(fm8_seq, ts_seq, strict=True)):
            sessions.setdefault(key, []).append(row)
        return list(sessions.values())

    def _group_indices_device(
        self,
        device: torch.device,
        markets,
        prediction_at,
        *,
        instrument_types=None,
        fm8_partition_ids=None,
    ) -> tuple[torch.Tensor, list[int]] | None:
        """Group integer Tensor metadata strictly on-device via `torch.unique` (F-03)."""
        _int_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64)
        if not isinstance(prediction_at, torch.Tensor) or prediction_at.dtype not in _int_dtypes:
            return None
        if fm8_partition_ids is not None:
            if (
                not isinstance(fm8_partition_ids, torch.Tensor)
                or fm8_partition_ids.dtype not in _int_dtypes
            ):
                return None
            fm8_t = fm8_partition_ids.detach().to(device=device, dtype=torch.int64).reshape(-1)
        elif isinstance(markets, torch.Tensor) and markets.dtype in _int_dtypes:
            mkt_t = markets.detach().to(device=device, dtype=torch.int64).reshape(-1)
            if instrument_types is not None:
                if (
                    not isinstance(instrument_types, torch.Tensor)
                    or instrument_types.dtype not in _int_dtypes
                ):
                    return None
                inst_t = instrument_types.detach().to(device=device, dtype=torch.int64).reshape(-1)
                if inst_t.shape[0] != mkt_t.shape[0]:
                    raise ValueError("instrument_types debe tener la misma longitud que markets")
                fm8_t = mkt_t * 16 + inst_t
            else:
                fm8_t = mkt_t
        else:
            return None
        ts_t = prediction_at.detach().to(device=device, dtype=torch.int64).reshape(-1)
        if fm8_t.shape[0] != ts_t.shape[0]:
            raise ValueError("C5 necesita longitudes iguales de mercado/FM-8 y prediction_at")
        keys = torch.stack([fm8_t, ts_t], dim=-1)
        _, inv, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
        order = torch.argsort(inv, stable=True)
        return order, [int(c) for c in counts.tolist()]

    def forward(
        self,
        encoded,
        markets,
        prediction_at,
        *,
        instrument_types=None,
        fm8_partition_ids=None,
    ):
        reference = self.out.weight
        if (
            not isinstance(encoded, torch.Tensor)
            or encoded.ndim != 2
            or encoded.shape[1] != self.hidden_size
            or len(encoded) == 0
            or encoded.dtype != reference.dtype
            or encoded.device != reference.device
            or len(markets) != len(encoded)
            or len(prediction_at) != len(encoded)
            or (instrument_types is not None and len(instrument_types) != len(encoded))
            or (fm8_partition_ids is not None and len(fm8_partition_ids) != len(encoded))
        ):
            raise ValueError("C5 necesita una representación, un mercado y un instante por fila")
        if torch.is_autocast_enabled(encoded.device.type):
            raise ValueError("C5 exige FP32 o FP64 explícitos, sin autocast")
        rows = len(encoded)
        heads, width = self.config.heads, self.head_dim
        q, k, v = self.qkv(self.norm(encoded)).view(rows, 3, heads, width).permute(1, 2, 0, 3)
        mixed = torch.zeros_like(encoded)
        dev_grouped = self._group_indices_device(
            encoded.device,
            markets,
            prediction_at,
            instrument_types=instrument_types,
            fm8_partition_ids=fm8_partition_ids,
        )
        if dev_grouped is not None:
            all_indices, group_sizes = dev_grouped
        else:
            groups = self.groups(
                markets,
                prediction_at,
                instrument_types=instrument_types,
                fm8_partition_ids=fm8_partition_ids,
            )
            flat_members = [row for members in groups for row in members]
            all_indices = torch.tensor(flat_members, dtype=torch.int64, device=encoded.device)
            group_sizes = [len(members) for members in groups]
        offset = 0
        for size in group_sizes:
            index = all_indices[offset : offset + size]
            offset += size
            query, key, value = (part.index_select(1, index) for part in (q, k, v))
            if size <= TILED_ATTENTION_THRESHOLD:
                # Exact legacy dense path preserved bit-for-bit (0.00e+00 drift) for N <= 2048.
                # Con self_only se calcula la misma matriz y la máscara solo deja la diagonal.
                allowed = (
                    torch.ones(size, size, dtype=torch.bool, device=encoded.device)
                    if self.config.mode == "same_session"
                    else torch.eye(size, dtype=torch.bool, device=encoded.device)
                )
                logits = query @ key.transpose(-1, -2) / math.sqrt(width)
                weights = torch.softmax(logits.masked_fill(~allowed, -math.inf), dim=-1)
                part = (weights @ value).transpose(0, 1).reshape(size, self.hidden_size)
            elif self.config.mode == "self_only":
                # Diagonal softmax weight is identically 1.0 -> zero O(N^2) allocation.
                part = value.transpose(0, 1).reshape(size, self.hidden_size)
            else:
                # Tiled online-softmax path eliminates the 3.28 GiB N=10,370 materialization OOM.
                part = (
                    _tiled_same_session_attention(query, key, value)
                    .transpose(0, 1)
                    .reshape(size, self.hidden_size)
                )
            mixed = mixed.index_copy(0, index, part)
        result = encoded + self.out(mixed)
        check_finite(result, "La representación con atención entre activos")
        return result

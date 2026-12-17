"""Hipergrafo Transversal `O(N*K)`, Memoria `HRR-Hopfield` FFT y Cerebro Holográfico 3 Niveles.

Completa el mapa abierto en `holographic_network.py` (niveles 2 y 3) con cero host-syncs GPU
para máximo rendimiento en NVIDIA RTX PRO 6000 Blackwell (`sm_120`):
  1. `RMTSpilloverHypergraph`: paso de mensajes `O(N*K)` equivariante por permutación combinando
     modos espectrales RMT y ranuras de hiperaristas aprendidas (`out_scale = 0.05`, sin bloqueo
     triple-zero FM-5).
  2. `HRRModernHopfieldMemory`: enlace holográfico rol-relleno FFT exacto, capacidad por omisión
     `max_slots=512`, almacenamiento de `k_proto=4` prototipos comprimidos de sesión/régimen (jamás
     sobrescribe las ranuras alfabéticamente con `k[:64]`) y lectura activa de trazas multiescala
     (5d/21d/63d/252d) fusionada en `retrieve()`.
  3. `HolographicBrain3L`: Nivel 1 (áreas corticales con priors de dominio diversos en
     `membership_logits` + LoRA 3D `single_zero_v1` sin bloqueo FM-5), Nivel 2 (hipergrafo RMT)
     y Nivel 3 (Tálamo FiLM), con aislamiento bit-a-bit `torch.where` frente a `NaN` en ausentes.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _domain_catalog_membership_prior(n_modalities: int, n_cortical_areas: int) -> torch.Tensor:
    """Genera priors de pertenencia anatómicos diversos por dominio (evita simetría 1/A)."""
    logits = torch.zeros(n_modalities, n_cortical_areas, dtype=torch.float32)
    if n_modalities == 5 and n_cortical_areas == 19:
        # Layout canónico Entrega 2 §4.1.3: 3 precios, 2 fund, 12 macro, 1 noticias, 1 gráficos
        ranges = [(0, 3), (3, 5), (5, 17), (17, 18), (18, 19)]
        for m_idx, (lo, hi) in enumerate(ranges):
            logits[m_idx, lo:hi] = 1.5
    else:
        for a_idx in range(n_cortical_areas):
            m_idx = (a_idx * n_modalities) // max(n_cortical_areas, 1)
            m_idx = min(m_idx, n_modalities - 1)
            logits[m_idx, a_idx] = 1.5
    # Ruptura determinista de simetría dentro de cada dominio
    area_ramp = torch.linspace(-0.20, 0.20, steps=n_cortical_areas, dtype=torch.float32)
    mod_ramp = torch.linspace(-0.15, 0.15, steps=n_modalities, dtype=torch.float32)
    logits = logits + area_ramp.unsqueeze(0) + mod_ramp.unsqueeze(1)
    return logits


def _assert_strict_fp32_hrr(*tensors: torch.Tensor | None) -> None:
    """Enforce strict IEEE FP32/FP64 policy (#1934) across hypergraph_hrr entrypoints."""
    for t in tensors:
        if t is None:
            continue
        if t.is_complex() or (
            t.is_floating_point() and t.dtype not in (torch.float32, torch.float64)
        ):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype {t.dtype} "
                "in hypergraph_hrr (only float32/float64 allowed)"
            )


class RMTSpilloverHypergraph(nn.Module):
    """Hipergrafo transversal lineal `O(N*K)` estrictamente equivariante por permutación."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_hyperedges: int = 16,
        rmt_dim: int = 5,
        n_rounds: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_hyperedges = n_hyperedges
        self.rmt_dim = rmt_dim
        self.n_rounds = n_rounds

        self.edge_queries = nn.Parameter(
            torch.randn(n_hyperedges, hidden_dim) / math.sqrt(hidden_dim)
        )
        self.rmt_proj = nn.Linear(rmt_dim, n_hyperedges, bias=False)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.msg_in = nn.Linear(hidden_dim, hidden_dim)
        self.msg_out = nn.Linear(hidden_dim, hidden_dim)
        # P1-2 (single_zero_v1): pequeño valor no nulo para gradientes vivos desde paso 0
        self.out_scale = nn.Parameter(torch.full((), 0.05, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        *,
        rmt_loadings: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Propaga mensajes vértice -> hiperarista -> vértice en `O(N*K*D)` (cero host-syncs)."""
        _assert_strict_fp32_hrr(x, rmt_loadings)
        h = x
        n_assets = int(h.shape[0])
        scale = 1.0 / math.sqrt(self.hidden_dim)
        if fm8_partition_ids is None:
            # Incidencia suave equivariante: logits [N, K]
            logits = (self.node_norm(h) @ self.edge_queries.T) * scale
            if rmt_loadings is not None and rmt_loadings.shape[-1] == self.rmt_dim:
                logits = logits + self.rmt_proj(rmt_loadings.to(device=h.device, dtype=h.dtype))
            inc = torch.softmax(logits, dim=-1)  # [N, K]
            # Normalización por grado de hiperarista (evita dominancia de grupos gigantes)
            edge_deg = inc.sum(dim=0, keepdim=True).clamp_min(1e-6)  # [1, K]
            inc_norm = inc / edge_deg

            out_s = self.out_scale.to(dtype=h.dtype)
            for _ in range(self.n_rounds):
                # Vértice -> Hiperarista: [K, D] = [K, N] @ [N, D]
                v = F.silu(self.msg_in(self.node_norm(h)))
                edge_state = inc_norm.T @ v
                # Hiperarista -> Vértice: [N, K] @ [K, D]
                node_msg = self.msg_out(inc @ edge_state)
                h = h + out_s * node_msg

            ent = -(inc * torch.log(inc.clamp_min(1e-8))).sum(dim=-1).mean()
            return h, dict(incidence_entropy=ent.detach())

        # Pass-5 [P1-4]: Zero-sync 128-bucket FM-8 isolated hypergraph propagation (0 host syncs)
        from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

        _, vp, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, h.device)
        if n_assets == 0:
            z0 = torch.zeros((), device=h.device, dtype=h.dtype)
            return torch.zeros_like(h), dict(incidence_entropy=z0)
        single_p = vp.all() & (p_safe == p_safe[:1]).all()
        vp_col = vp.unsqueeze(-1)
        h = torch.where(vp_col & torch.isfinite(h), h, torch.zeros_like(h))
        logits = (self.node_norm(h) @ self.edge_queries.to(dtype=h.dtype).T) * scale
        if rmt_loadings is not None and rmt_loadings.shape[-1] == self.rmt_dim:
            rmt_t = rmt_loadings.to(device=h.device, dtype=h.dtype)
            rmt_clean = torch.where(
                vp_col & torch.isfinite(rmt_t),
                rmt_t,
                torch.zeros((n_assets, self.rmt_dim), device=h.device, dtype=h.dtype),
            )
            logits = logits + self.rmt_proj(rmt_clean)
        inc_raw = torch.softmax(logits, dim=-1)
        inc = torch.where(vp_col, inc_raw, torch.zeros_like(inc_raw))  # [N, K]
        k_edges = int(inc.shape[1])
        d_hid = int(h.shape[1])
        out_s = self.out_scale.to(dtype=h.dtype)

        # Single-partition clean fast-path with double-where pre-masking BEFORE h_single
        # (bit-exact 0-ULP on single_p==True; kills 0*NaN & cross-part bwd bleed, 0 syncs)
        h_s_in = torch.where(single_p, h, torch.zeros_like(h))
        inc_s_in = torch.where(single_p, inc, torch.zeros_like(inc))
        edge_deg_s = inc_s_in.sum(dim=0, keepdim=True).clamp_min(1e-6)
        inc_norm_s = inc_s_in / edge_deg_s
        h_single = h_s_in
        for _ in range(self.n_rounds):
            v_s = F.silu(self.msg_in(self.node_norm(h_single)))
            edge_state_s = inc_norm_s.T @ v_s
            node_msg_s = self.msg_out(inc_s_in @ edge_state_s)
            h_single = h_single + out_s * node_msg_s
        ent_single = -(inc_s_in * torch.log(inc_s_in.clamp_min(1e-8))).sum(dim=-1).mean()

        deg_b = torch.zeros(
            (_FM8_NUM_BUCKETS, k_edges), device=h.device, dtype=torch.float64
        ).scatter_add(0, p_safe.unsqueeze(-1).expand(n_assets, k_edges), inc.to(torch.float64))
        inc_norm64 = torch.where(
            vp_col,
            inc.to(torch.float64) / deg_b.clamp_min(1e-6)[p_safe],
            torch.zeros((n_assets, k_edges), device=h.device, dtype=torch.float64),
        )

        idx_3d = p_safe.view(n_assets, 1, 1).expand(n_assets, k_edges, d_hid)
        for _ in range(self.n_rounds):
            v_raw = F.silu(self.msg_in(self.node_norm(h)))
            v = torch.where(vp_col, v_raw, torch.zeros_like(v_raw))
            contrib = inc_norm64.unsqueeze(-1) * v.to(torch.float64).unsqueeze(1)
            edge_b = torch.zeros(
                (_FM8_NUM_BUCKETS, k_edges, d_hid), device=h.device, dtype=torch.float64
            ).scatter_add(0, idx_3d, contrib)
            msg_in = torch.einsum("nk,nkd->nd", inc.to(torch.float64), edge_b[p_safe]).to(h.dtype)
            node_msg = self.msg_out(msg_in)
            h = torch.where(vp_col, h + out_s * node_msg, torch.zeros_like(h))

        ent_row = -(inc * torch.log(inc.clamp_min(1e-8))).sum(dim=-1)
        valid_cnt = vp.to(dtype=h.dtype).sum().clamp_min(1.0)
        ent = torch.where(vp, ent_row, torch.zeros_like(ent_row)).sum() / valid_cnt
        h_out = torch.where(single_p, h_single, h)
        ent_out = torch.where(single_p, ent_single, ent)
        return h_out, dict(incidence_entropy=ent_out.detach())


class HRRModernHopfieldMemory(nn.Module):
    """Memoria asociativa holográfica HRR (FFT) + Modern Hopfield + Trazas Multiescala."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        max_slots: int = 512,
        k_proto: int = 4,
        beta: float = 6.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_slots = int(max_slots)
        self.k_proto = max(1, int(k_proto))
        self.beta = float(beta)

        self.register_buffer("slot_keys", torch.zeros(self.max_slots, hidden_dim))
        self.register_buffer("slot_vals", torch.zeros(self.max_slots, hidden_dim))
        self.register_buffer("slot_filled", torch.zeros(self.max_slots, dtype=torch.bool))
        self.register_buffer("write_ptr", torch.zeros((), dtype=torch.long))
        # Trazas superpuestas multiescala (5d, 21d, 63d, 252d)
        self.register_buffer("traces", torch.zeros(4, hidden_dim))
        self.trace_decays = (0.80, 0.95, 0.985, 0.996)

        # Consultas prototipo ortogonales fijas para compresión equivariante de `k_proto` ranuras
        proto_q = torch.randn(max(self.k_proto, 4), hidden_dim)
        proto_q = F.normalize(proto_q, dim=-1, eps=1e-6)
        self.register_buffer("proto_queries", proto_q[: self.k_proto])

        # Mezcla aprendible de las 4 trazas temporales (5d/21d/63d/252d) fusionada en `retrieve()`
        self.trace_weights = nn.Parameter(torch.tensor([0.3, 0.2, 0.1, 0.0], dtype=torch.float32))
        self.trace_proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.normal_(self.trace_proj.weight, std=0.05)
        nn.init.zeros_(self.trace_proj.bias)

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        # Identidad exacta con buffer vacío y lectura activa inmediata tras `store()`
        nn.init.normal_(self.out_proj.weight, std=0.05)
        nn.init.zeros_(self.out_proj.bias)

    class _SO2UnitPairFP64Fn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: object, re: torch.Tensor, im: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            re64 = re.detach().to(dtype=torch.float64)
            im64 = im.detach().to(dtype=torch.float64)
            nonzero = (re64 != 0.0) | (im64 != 0.0)
            re_s = torch.where(nonzero, re64, torch.ones_like(re64))
            im_s = torch.where(nonzero, im64, torch.zeros_like(im64))
            scale = torch.maximum(re_s.abs(), im_s.abs())
            rn = re_s / scale
            im_n = im_s / scale
            rad_n = torch.sqrt(rn * rn + im_n * im_n)
            u_re = torch.where(nonzero, rn / rad_n, torch.ones_like(re64))
            u_im = torch.where(nonzero, im_n / rad_n, torch.zeros_like(im64))
            ctx.re_dtype = re.dtype  # type: ignore[attr-defined]
            ctx.im_dtype = im.dtype  # type: ignore[attr-defined]
            ctx.save_for_backward(u_re, u_im, scale, rad_n, nonzero)  # type: ignore[attr-defined]
            return u_re, u_im

        @staticmethod
        def backward(
            ctx: object, g_re: torch.Tensor, g_im: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            u_re, u_im, scale, rad_n, nonzero = ctx.saved_tensors  # type: ignore[attr-defined]
            gr64 = g_re.to(dtype=torch.float64)
            gi64 = g_im.to(dtype=torch.float64)
            # AUDIT-10: perpendicular tangent projection (I - u u^T = u_perp u_perp^T) avoids
            # radial cancellation (e.g. x=2^-90, y=2^-120) and separate /rad_n /scale avoids clamp.
            tan = u_re * gi64 - u_im * gr64
            dr = torch.where(nonzero, (-u_im * tan / rad_n) / scale, torch.zeros_like(gr64))
            di = torch.where(nonzero, (u_re * tan / rad_n) / scale, torch.zeros_like(gi64))
            tan_max = float(2.0**126)
            if ctx.re_dtype == torch.float32:  # type: ignore[attr-defined]
                dr = dr.clamp(-tan_max, tan_max)
            if ctx.im_dtype == torch.float32:  # type: ignore[attr-defined]
                di = di.clamp(-tan_max, tan_max)
            return (
                dr.to(dtype=ctx.re_dtype),  # type: ignore[attr-defined]
                di.to(dtype=ctx.im_dtype),  # type: ignore[attr-defined]
            )

    @staticmethod
    def _so2_unit_pairs(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Overflow/subnormal-safe real-pair `SO(2)` unit phasors `(re, im)` (zero `complex*`).

        Uses double-``where`` input masking, detached ``L_inf`` pre-scaling, and bounded
        FP32 tangent cotangent clamping (`<= 2^126`, matching `K6`) so gradients stay exact
        and 100% finite down to subnormal `1.4e-45` and at `(0, 0)`.
        """
        if b.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype {b.dtype} "
                "in _so2_unit_pairs (only float32/float64 allowed)"
            )
        d = b.shape[-1]
        n_pairs = d // 2
        b_even = b[..., : 2 * n_pairs]
        re = b_even[..., 0::2]
        im = b_even[..., 1::2]
        u_re, u_im = HRRModernHopfieldMemory._SO2UnitPairFP64Fn.apply(re, im)  # type: ignore[misc]
        return u_re, u_im

    @staticmethod
    def _assert_strict_fp32_or_fp64(x: torch.Tensor, y: torch.Tensor, op_name: str) -> None:
        if x.dtype not in (torch.float32, torch.float64) or y.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype ({x.dtype}, {y.dtype}) "
                f"in {op_name} (only float32/float64 allowed; complex/fp16/bf16/fp8 rejected)"
            )
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise RuntimeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in {op_name}"
            )

    @staticmethod
    def circular_bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Real-pair `SO(2)` unitary FHRR binding in `O(d)` (F-17: zero `complex64`/`rfft`)."""
        HRRModernHopfieldMemory._assert_strict_fp32_or_fp64(a, b, "circular_bind")
        d = a.shape[-1]
        n_pairs = d // 2
        if n_pairs == 0:
            b64 = b.to(device=a.device, dtype=torch.float64)
            s_unit = torch.where(b64 != 0.0, torch.sign(b64), torch.ones_like(b64))
            return (a.to(dtype=torch.float64) * s_unit).to(dtype=a.dtype)
        a64 = a[..., : 2 * n_pairs].to(dtype=torch.float64)
        a_re, a_im = a64[..., 0::2], a64[..., 1::2]
        u_re, u_im = HRRModernHopfieldMemory._so2_unit_pairs(b.to(device=a.device))
        o_re = a_re * u_re - a_im * u_im
        o_im = a_re * u_im + a_im * u_re
        out_even = torch.stack((o_re, o_im), dim=-1).reshape(*a.shape[:-1], 2 * n_pairs)
        if 2 * n_pairs < d:
            b_tail = b[..., 2 * n_pairs :].to(device=a.device, dtype=torch.float64)
            s_tail = torch.where(b_tail != 0.0, torch.sign(b_tail), torch.ones_like(b_tail))
            tail = a[..., 2 * n_pairs :].to(dtype=torch.float64) * s_tail
            out64 = torch.cat((out_even, tail), dim=-1)
        else:
            out64 = out_even
        return out64.to(dtype=a.dtype)

    @staticmethod
    def circular_unbind(bound: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
        """Exact inverse real-pair `SO(2)` unitary FHRR unbinding `bound * conj(role)` (F-17)."""
        HRRModernHopfieldMemory._assert_strict_fp32_or_fp64(bound, role, "circular_unbind")
        d = bound.shape[-1]
        n_pairs = d // 2
        if n_pairs == 0:
            r64 = role.to(device=bound.device, dtype=torch.float64)
            s_unit = torch.where(r64 != 0.0, torch.sign(r64), torch.ones_like(r64))
            return (bound.to(dtype=torch.float64) * s_unit).to(dtype=bound.dtype)
        c64 = bound[..., : 2 * n_pairs].to(dtype=torch.float64)
        c_re, c_im = c64[..., 0::2], c64[..., 1::2]
        u_re, u_im = HRRModernHopfieldMemory._so2_unit_pairs(role.to(device=bound.device))
        o_re = c_re * u_re + c_im * u_im
        o_im = c_im * u_re - c_re * u_im
        out_even = torch.stack((o_re, o_im), dim=-1).reshape(*bound.shape[:-1], 2 * n_pairs)
        if 2 * n_pairs < d:
            r_tail = role[..., 2 * n_pairs :].to(device=bound.device, dtype=torch.float64)
            s_tail = torch.where(r_tail != 0.0, torch.sign(r_tail), torch.ones_like(r_tail))
            out64 = torch.cat(
                (out_even, bound[..., 2 * n_pairs :].to(dtype=torch.float64) * s_tail), dim=-1
            )
        else:
            out64 = out_even
        return out64.to(dtype=bound.dtype)

    @staticmethod
    def _safe_l2_normalize_fp64(t: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Scale-invariant FP64 L2 normalization safe for FP32 `3e38` AND FP64 `1e200+` (#385)."""
        if t.shape[-1] == 0:
            return t.to(dtype=out_dtype)
        t64 = t.to(dtype=torch.float64)
        m = t64.detach().abs().amax(dim=-1, keepdim=True)
        nz = m > 0.0
        m_safe = torch.where(nz, m, torch.ones_like(m))
        t_scaled = torch.where(nz, t64 / m_safe, torch.zeros_like(t64))
        sq_sum = (t_scaled * t_scaled).sum(dim=-1, keepdim=True)
        norm_s = torch.sqrt(torch.where(nz, sq_sum, torch.ones_like(m)))
        eps_scaled = (1e-6 / m_safe.clamp_min(1e-300)).clamp_max(1e300)
        denom = torch.where(nz, torch.maximum(norm_s, eps_scaled), torch.ones_like(m))
        out64 = torch.where(nz, t_scaled / denom, torch.zeros_like(t64))
        return out64.to(dtype=out_dtype)

    def _encode_key(
        self,
        query: torch.Tensor,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for _kname, _kt in (
            ("query", query),
            ("regime_key", regime_key),
            ("sector_key", sector_key),
        ):
            if _kt is not None and (
                _kt.is_complex() or _kt.dtype not in (torch.float32, torch.float64)
            ):
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): HRRModernHopfieldMemory._encode_key "
                    f"rejects forbidden {_kname} dtype {_kt.dtype} (only float32/float64 allowed)"
                )
        # AUDIT-12 + #385: scale-invariant FP64 key/role normalization so extreme magnitudes
        # (FP32 3e38 AND FP64 1e200+) never overflow ||q||_2^2 to +Inf or collapse to zero.
        out_dtype = query.dtype
        k = self._safe_l2_normalize_fp64(query, out_dtype)
        if regime_key is not None:
            rk = self._safe_l2_normalize_fp64(regime_key.to(device=query.device), out_dtype)
            if rk.ndim == 1:
                rk = rk.unsqueeze(0).expand_as(k)
            k = self.circular_bind(k, rk)
        if sector_key is not None:
            sk = self._safe_l2_normalize_fp64(sector_key.to(device=query.device), out_dtype)
            if sk.ndim == 1:
                sk = sk.unsqueeze(0).expand_as(k)
            k = self.circular_bind(k, sk)
        return self._safe_l2_normalize_fp64(k, out_dtype)

    def _compress_session_prototypes(
        self,
        k_det: torch.Tensor,
        v_det: torch.Tensor,
        *,
        return_signal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Comprime N activos en `k_proto` prototipos equivariantes de sesión/régimen (P0-2)."""
        n_assets = k_det.shape[0]
        k_target = min(self.k_proto, self.max_slots)
        if n_assets <= k_target:
            return k_det, v_det

        # 1) Prototipo 0: media global de sesión (ancla de régimen)
        proto_k_list: list[torch.Tensor] = [
            F.normalize(k_det.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
        ]
        proto_v_list: list[torch.Tensor] = [v_det.mean(dim=0, keepdim=True)]

        # 2) Prototipos selectivos M3 (positivos / negativos en retorno/sorpresa madura)
        if return_signal is not None and return_signal.shape[0] == n_assets and k_target >= 3:
            sig = return_signal.detach().to(device=k_det.device, dtype=k_det.dtype).reshape(-1)
            sig_fin = torch.isfinite(sig)
            sig_cnt = sig_fin.to(dtype=k_det.dtype).sum()
            sig_safe = torch.where(sig_fin, sig, torch.zeros_like(sig))
            # Scale-normalize by amax BEFORE summing/squaring so `8 * 2e38` never overflows FP32!
            sig_max = sig_safe.abs().amax()
            sig_scale = torch.where(sig_max > 0.0, sig_max, torch.ones_like(sig_max))
            sig_u = sig_safe / sig_scale
            sig_mean_u = sig_u.sum() / sig_cnt.clamp_min(1.0)
            sig_c_u = torch.where(sig_fin, sig_u - sig_mean_u, torch.zeros_like(sig_u))
            sig_var_u = (sig_c_u * sig_c_u).sum() / (sig_cnt - 1.0).clamp_min(1.0)
            eps_u = ((1e-8 / sig_scale) / sig_scale).clamp_min(1e-30)
            floor_u = (1e-4 / sig_scale).clamp_min(1e-12)
            sig_std_u = torch.sqrt(sig_var_u.clamp_min(0.0) + eps_u).clamp_min(floor_u)
            z_sig = torch.clamp(sig_c_u / sig_std_u, -6.0, 6.0)
            neg_inf_fill = torch.full_like(z_sig, -1e4)
            has_any_sig = sig_fin.any()
            logits_pos = torch.where(
                has_any_sig,
                torch.where(sig_fin, z_sig * 2.0, neg_inf_fill),
                torch.zeros_like(z_sig),
            )
            logits_neg = torch.where(
                has_any_sig,
                torch.where(sig_fin, -z_sig * 2.0, neg_inf_fill),
                torch.zeros_like(z_sig),
            )
            w_pos = torch.softmax(logits_pos, dim=0).unsqueeze(-1)
            w_neg = torch.softmax(logits_neg, dim=0).unsqueeze(-1)
            proto_k_list.append(
                F.normalize((w_pos * k_det).sum(dim=0, keepdim=True), dim=-1, eps=1e-6)
            )
            proto_v_list.append((w_pos * v_det).sum(dim=0, keepdim=True))
            proto_k_list.append(
                F.normalize((w_neg * k_det).sum(dim=0, keepdim=True), dim=-1, eps=1e-6)
            )
            proto_v_list.append((w_neg * v_det).sum(dim=0, keepdim=True))

        # 3) Completar hasta `k_target` mediante clustering suave por atención sobre `proto_queries`
        rem = k_target - len(proto_k_list)
        if rem > 0:
            q_ref = self.proto_queries[:rem].to(device=k_det.device, dtype=k_det.dtype)  # [R, D]
            logits = (q_ref @ k_det.T) * 4.0  # [R, N]
            assign = torch.softmax(logits, dim=-1)  # [R, N]
            k_cl = F.normalize(assign @ k_det, dim=-1, eps=1e-6)
            v_cl = assign @ v_det
            proto_k_list.append(k_cl)
            proto_v_list.append(v_cl)

        k_out = torch.cat(proto_k_list, dim=0)[:k_target]
        v_out = torch.cat(proto_v_list, dim=0)[:k_target]
        return k_out, v_out

    @staticmethod
    def _rms_cap_val(v: torch.Tensor, max_rms: float = 2.0, eps: float = 1e-6) -> torch.Tensor:
        """Zero-sync RMS norm cap: exact identity for RMS <= max_rms, prevents Hopfield blowup."""
        v_clean = torch.where(torch.isfinite(v), v, torch.zeros_like(v))
        calc_dt = torch.float64 if v_clean.dtype == torch.float64 else torch.float32
        v_c = v_clean.to(dtype=calc_dt)
        # Scale-normalize by max abs before squaring so extreme values (>= 1e20) never overflow FP32
        s_max = v_c.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        v_u = v_c / s_max
        eps_u = ((eps / s_max) / s_max).clamp_min(1e-30)
        rms = torch.sqrt(v_u.square().mean(dim=-1, keepdim=True) + eps_u) * s_max
        scale = (float(max_rms) / rms.clamp_min(eps)).clamp_max(1.0).to(dtype=v_clean.dtype)
        return v_clean * scale

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Persist-heal legacy poisoned Hopfield banks on load (zero new state_dict keys!).
        with torch.no_grad():
            self.slot_vals.copy_(self._rms_cap_val(self.slot_vals, max_rms=2.0))
            k_bad = ~torch.isfinite(self.slot_keys).all(dim=-1)
            self.slot_keys.copy_(
                torch.where(k_bad.unsqueeze(-1), torch.zeros_like(self.slot_keys), self.slot_keys)
            )
            self.slot_filled.copy_(self.slot_filled & (~k_bad))
            self.traces.copy_(
                torch.where(torch.isfinite(self.traces), self.traces, torch.zeros_like(self.traces))
            )

    @torch.no_grad()
    def store(
        self,
        query: torch.Tensor,
        value: torch.Tensor,
        *,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
        return_signal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Almacena `k_proto` prototipos comprimidos por sesión en ranuras Hopfield y trazas HRR."""
        _assert_strict_fp32_hrr(query, value, regime_key, sector_key, return_signal)
        q_det_raw = query.detach()
        v_det_raw = value.detach()
        q_ok_row = torch.isfinite(q_det_raw).all(dim=-1)
        v_ok_row = torch.isfinite(v_det_raw).all(dim=-1)
        row_ok = q_ok_row & v_ok_row
        ctx_ok = torch.ones((), device=q_det_raw.device, dtype=torch.bool)
        if regime_key is not None:
            ctx_ok = ctx_ok & torch.isfinite(regime_key.detach()).all()
        if sector_key is not None:
            s_fin = torch.isfinite(sector_key.detach())
            if sector_key.ndim == q_det_raw.ndim and sector_key.shape[0] == q_det_raw.shape[0]:
                row_ok = row_ok & s_fin.all(dim=-1)
            else:
                ctx_ok = ctx_ok & s_fin.all()
        if return_signal is not None:
            ctx_ok = ctx_ok & torch.isfinite(return_signal.detach()).all()
        batch_ok = (row_ok.all() & ctx_ok).to(device=self.slot_keys.device, dtype=torch.bool)

        q_safe = torch.where(row_ok.unsqueeze(-1), q_det_raw, torch.zeros_like(q_det_raw))
        reg_safe = (
            torch.where(
                torch.isfinite(regime_key.detach()),
                regime_key.detach(),
                torch.zeros_like(regime_key.detach()),
            )
            if regime_key is not None
            else None
        )
        sec_safe = (
            torch.where(
                torch.isfinite(sector_key.detach()),
                sector_key.detach(),
                torch.zeros_like(sector_key.detach()),
            )
            if sector_key is not None
            else None
        )
        k_enc = self._encode_key(q_safe, regime_key=reg_safe, sector_key=sec_safe)
        v_det = self._rms_cap_val(
            torch.where(row_ok.unsqueeze(-1), v_det_raw, torch.zeros_like(v_det_raw)).to(
                device=self.slot_vals.device, dtype=self.slot_vals.dtype
            )
        )
        k_det = k_enc.to(device=self.slot_keys.device, dtype=self.slot_keys.dtype)

        k_write, v_write = self._compress_session_prototypes(
            k_det, v_det, return_signal=return_signal
        )
        v_write = self._rms_cap_val(v_write)
        n_in = min(k_write.shape[0], self.max_slots)

        # Escritura 100% atómica por sesión (TODAS las trazas + ranuras + puntero juntos, 0 syncs!):
        # si falla cualquier prototipo/ranura o CUALQUIER traza candidata, NADA se muta.
        proto = k_det.mean(dim=0)
        k_in = k_write[:n_in]
        v_in = v_write[:n_in]
        cand_traces = [
            self.traces[idx] * dec + proto * (1.0 - dec)
            for idx, dec in enumerate(self.trace_decays)
        ]
        all_traces_ok = torch.stack([torch.isfinite(ct).all() for ct in cand_traces]).all()
        all_ok = (
            batch_ok
            & torch.isfinite(proto).all()
            & torch.isfinite(k_in).all()
            & torch.isfinite(v_in).all()
            & all_traces_ok
        )
        for idx, next_tr in enumerate(cand_traces):
            self.traces[idx].copy_(torch.where(all_ok, next_tr, self.traces[idx]))

        offsets = torch.arange(n_in, device=self.slot_keys.device, dtype=torch.long)
        indices = (offsets + self.write_ptr) % self.max_slots
        self.slot_keys[indices] = torch.where(all_ok, k_in, self.slot_keys[indices])
        self.slot_vals[indices] = torch.where(all_ok, v_in, self.slot_vals[indices])
        self.slot_filled[indices] = self.slot_filled[indices] | all_ok
        next_ptr = (self.write_ptr + n_in) % self.max_slots
        self.write_ptr.copy_(torch.where(all_ok, next_ptr, self.write_ptr))
        return self.slot_filled.sum()

    def retrieve(
        self,
        query: torch.Tensor,
        *,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Recuperación Modern Hopfield (Ramsauer) + fusión activa de `self.traces` (cero syncs)."""
        _assert_strict_fp32_hrr(query, regime_key, sector_key)
        n_assets = query.shape[0]
        device, dtype = query.device, query.dtype
        calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32

        k_q = self._encode_key(query, regime_key=regime_key, sector_key=sector_key)
        filled = self.slot_filled.to(device=device)
        keys = self.slot_keys.to(device=device, dtype=calc_dtype)
        vals = self._rms_cap_val(self.slot_vals.to(device=device, dtype=calc_dtype))
        traces_d = self.traces.to(device=device, dtype=dtype)
        # En BPTT multi-sesión `store()` muta buffers entre pasos: clonar snapshot
        if torch.is_grad_enabled():
            filled = filled.clone()
            keys = keys.clone()
            vals = vals.clone()
            traces_d = traces_d.clone()
        filled_f = filled.to(dtype=calc_dtype)
        filled_cnt = filled_f.sum()
        has_slots = filled_cnt > 0.5

        # Similitud coseno en [-1, 1] -> energía Ramsauer shifted >= 0 (enmascarada sin sync!)
        sim = k_q.to(dtype=calc_dtype) @ keys.T  # [N, M]
        scaled = self.beta * sim
        masked_scaled = torch.where(filled.unsqueeze(0), scaled, torch.full_like(scaled, -1e6))
        attn = torch.softmax(masked_scaled, dim=-1) * filled_f.unsqueeze(0)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn = torch.where(has_slots, attn, torch.zeros_like(attn))
        retrieved_raw = (attn @ vals).to(dtype=dtype)

        # Energía de Ramsauer invariante a M y exactamente 0 con banco vacío
        lse = torch.logsumexp(masked_scaled, dim=-1) / self.beta
        ood_raw = torch.relu(1.0 + torch.log(filled_cnt.clamp_min(1.0)) / self.beta - lse)
        ood_energy = torch.where(has_slots, ood_raw, torch.zeros_like(ood_raw)).to(dtype=dtype)

        # Lectura activa de trazas multiescala (5d/21d/63d/252d) fusionada en retrieve() (P0-2)
        has_trace = traces_d.abs().sum() > 1e-12
        w_tr = torch.softmax(self.trace_weights.to(device=device, dtype=dtype), dim=0)
        tr_mix = (w_tr.unsqueeze(-1) * traces_d).sum(dim=0)  # [D]
        tr_exp = tr_mix.unsqueeze(0).expand(n_assets, -1)
        tr_unbound = self.circular_unbind(k_q, F.normalize(tr_exp, dim=-1, eps=1e-6))
        trace_readout_raw = self.trace_proj(tr_exp + 0.5 * tr_unbound)
        trace_readout = torch.where(
            has_trace, trace_readout_raw, torch.zeros_like(trace_readout_raw)
        )

        hop_out = torch.where(
            has_slots, self.out_proj(retrieved_raw), torch.zeros_like(retrieved_raw)
        )
        retrieved = hop_out + trace_readout
        return dict(
            retrieved=retrieved,
            ood_energy=ood_energy,
            attention=attn.to(dtype=dtype),
            trace_readout=trace_readout,
        )


class HolographicBrain3L(nn.Module):
    """Cerebro Holográfico Jerárquico de 3 Niveles (Cortical + Hipergrafo + Tálamo FiLM)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_modalities: int = 5,
        n_cortical_areas: int = 19,
        n_hidden_slots: int = 4,
        n_hyperedges: int = 16,
        regime_dim: int = 12,
        rmt_dim: int = 5,
        lora_rank: int = 4,
        cycles: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_modalities = n_modalities
        self.n_cortical_areas = n_cortical_areas
        self.n_hidden_slots = n_hidden_slots
        self.n_nodes = n_cortical_areas + n_hidden_slots
        self.cycles = cycles

        # Nivel 1: priors de dominio diversos + LoRA 3D `single_zero_v1` (rompe bloqueo FM-5!)
        self.membership_logits = nn.Parameter(
            _domain_catalog_membership_prior(n_modalities, n_cortical_areas)
        )
        self.area_u = nn.Parameter(
            torch.randn(n_cortical_areas, hidden_dim, lora_rank) * (0.05 / math.sqrt(lora_rank))
        )
        self.area_v = nn.Parameter(
            torch.randn(n_cortical_areas, hidden_dim, lora_rank) / math.sqrt(hidden_dim)
        )
        self.area_emb = nn.Parameter(torch.randn(n_cortical_areas, hidden_dim) * 0.02)
        self.slot_keys = nn.Parameter(
            torch.randn(n_hidden_slots, hidden_dim) / math.sqrt(hidden_dim)
        )
        self.slot_emb = nn.Parameter(torch.randn(n_hidden_slots, hidden_dim) * 0.02)
        self.node_norm = nn.LayerNorm(hidden_dim)

        # Puente cortical con SDPA (FlashAttention / cuDNN en Blackwell; MATH en fp32_strict)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.bridge_out = nn.Linear(hidden_dim, hidden_dim)

        # Nivel 2: Hipergrafo transversal entre activos O(N*K)
        self.hypergraph_l2 = RMTSpilloverHypergraph(
            hidden_dim, n_hyperedges=n_hyperedges, rmt_dim=rmt_dim, n_rounds=1
        )
        with torch.no_grad():
            self.hypergraph_l2.out_scale.fill_(0.25)

        # Nivel 3: Tálamo de Régimen Global (FiLM gamma/beta) — init pequeño no nulo (P1-2)
        self.thalamus_film = nn.Sequential(
            nn.Linear(regime_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        nn.init.normal_(self.thalamus_film[-1].weight, std=0.05)
        nn.init.zeros_(self.thalamus_film[-1].bias)

        # Proyección de vuelta con escala pequeña (0.01): casi identidad al nacer y gradiente paso 0
        self.readback = nn.Linear(hidden_dim, hidden_dim)
        nn.init.normal_(self.readback.weight, std=0.01)
        nn.init.zeros_(self.readback.bias)

    def forward(
        self,
        mod_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        regime_vec: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        """Transforma `[N, M, D]` respetando `modality_mask [N, M]` (aislamiento `NaN` seguro)."""
        _assert_strict_fp32_hrr(mod_tokens, modality_mask, regime_vec, rmt_loadings)
        n_assets, n_mod, d_model = mod_tokens.shape
        from .frontier_modules_sota import _resolve_modality_mask_bool_zero_sync

        mask_bool = _resolve_modality_mask_bool_zero_sync(
            modality_mask, device=mod_tokens.device, calc_dt=torch.float32, mode="auto"
        )
        if fm8_partition_ids is not None:
            from .granular_heads import _prepare_fm8_buckets

            _, vp_hb, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, mod_tokens.device)
            mask_bool = mask_bool & vp_hb.unsqueeze(-1)
        zeros_tok = torch.zeros_like(mod_tokens)
        present_tokens = torch.where(mask_bool.unsqueeze(-1), mod_tokens, zeros_tok)

        # --- NIVEL 1: Áreas Corticales (LoRA 3D fusionado) + Ranuras Soft-MoE ---
        p_ab = torch.softmax(self.membership_logits.to(dtype=mod_tokens.dtype), dim=-1)  # [M, A]
        m_a = torch.einsum("ma,nmd->nad", p_ab, present_tokens)
        low_r = torch.einsum("nad,adr->nar", m_a, self.area_v.to(dtype=mod_tokens.dtype))
        lora_delta = torch.einsum("nar,adr->nad", low_r, self.area_u.to(dtype=mod_tokens.dtype))
        h_areas = self.node_norm(
            m_a + lora_delta + self.area_emb.to(dtype=mod_tokens.dtype).unsqueeze(0)
        )

        # Ranuras ocultas Soft-MoE sobre modalidades presentes
        slot_logits = torch.einsum(
            "nmd,sd->nsm",
            self.node_norm(present_tokens),
            self.slot_keys.to(dtype=mod_tokens.dtype),
        ) / math.sqrt(d_model)
        neg_inf = torch.where(
            mask_bool.unsqueeze(1),
            torch.zeros_like(slot_logits),
            torch.full_like(slot_logits, -1e4),
        )
        d_sm = torch.softmax(slot_logits + neg_inf, dim=-1)  # [N, S, M]
        h_slots = self.node_norm(
            torch.einsum("nsm,nmd->nsd", d_sm, present_tokens)
            + self.slot_emb.to(dtype=mod_tokens.dtype).unsqueeze(0)
        )
        c_ms = torch.softmax(slot_logits.transpose(1, 2), dim=-1)  # [N, M, S]

        # --- NIVEL 3: Tálamo de Régimen FiLM modulando el puente ---
        nodes = torch.cat([h_areas, h_slots], dim=1)  # [N, A+S, D]
        init_nodes = nodes
        # AUDIT-09 + #385: compute row-validity mask unconditionally so both FiLM and L2 hypergraph
        # strictly isolate all-absent rows (zeroing rmt_loadings bleed and 0 * NaN VJP).
        row_valid_hb = mask_bool.any(dim=-1, keepdim=True)
        if regime_vec is not None:
            rv = regime_vec.to(device=mod_tokens.device, dtype=mod_tokens.dtype)
            if rv.ndim == 1:
                rv = rv.unsqueeze(0).expand(n_assets, -1)
            rv = torch.where(row_valid_hb, rv, torch.zeros_like(rv))
            film = self.thalamus_film(rv)  # [N, 2D]
            gamma, beta = film.chunk(2, dim=-1)
            gamma = 1.0 + 0.5 * torch.tanh(gamma)
            beta = 0.5 * torch.tanh(beta)
        else:
            gamma = torch.ones(
                (n_assets, d_model), device=mod_tokens.device, dtype=mod_tokens.dtype
            )
            beta = torch.zeros_like(gamma)

        # Puente cortical multi-ciclo con SDPA
        for _ in range(self.cycles):
            q, k, v = self.qkv(self.node_norm(nodes)).chunk(3, dim=-1)
            attn = F.scaled_dot_product_attention(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)
            ).squeeze(1)
            nodes = nodes + 0.25 * (gamma.unsqueeze(1) * self.bridge_out(attn) + beta.unsqueeze(1))

        # --- NIVEL 2: Intercambio transversal entre activos vía Hipergrafo RMT ---
        summary_in = nodes.mean(dim=1)  # [N, D]
        fm8_for_l2: torch.Tensor | None = None
        if fm8_partition_ids is not None:
            fm8_dev = fm8_partition_ids.to(device=mod_tokens.device)
            fm8_for_l2 = torch.where(
                row_valid_hb.squeeze(-1), fm8_dev, torch.full_like(fm8_dev, -1)
            )
        summary_l2, hg_diag = self.hypergraph_l2(
            summary_in, rmt_loadings=rmt_loadings, fm8_partition_ids=fm8_for_l2
        )
        l2_delta = summary_l2 - summary_in

        # Lectura de vuelta hacia modalidades presentes (conservando 0 exacto en ausentes)
        delta_nodes = nodes - init_nodes
        delta_areas = delta_nodes[:, : self.n_cortical_areas, :]
        delta_slots = delta_nodes[:, self.n_cortical_areas :, :]
        delta_mod = (
            torch.einsum("ma,nad->nmd", p_ab, delta_areas)
            + torch.einsum("nms,nsd->nmd", c_ms, delta_slots)
            + l2_delta.unsqueeze(1)
        )
        out_cand = present_tokens + self.readback(delta_mod)
        out_tokens = torch.where(mask_bool.unsqueeze(-1), out_cand, zeros_tok)
        return out_tokens, dict(levels=3, l2_incidence_entropy=hg_diag["incidence_entropy"])

"""MoE Recursivo de Doble Bucle (`MoR-LOOM-Fin`) + Verificador de Energía + `PC-TRM-Eq`.

Diseño 100 % vectorizado y libre de host-syncs GPU (`audit_zero_host_syncs == 0`) para NVIDIA
RTX PRO 6000 Blackwell (`sm_120`):
  1. `HighSNRMoELayer`: Expertos Compartidos + Enrutados en tensores 3D contiguos, combinación
     fusionada vía `fused_soft_moe_combine` (autograd Triton `sm_120`), balanceo Aux-Loss-Free
     congelado estrictamente en `eval()`, control uniforme `1/E` (v04) y placebo determinista de
     contexto barajado entre sesiones (v05, biyectivo incluso con `7 | N`).
  2. `FinancialEnergyVerifier`: 4 invariantes financieros causales con soporte explícito de
     `horizon_mask` (anula `e_horizon` cuando solo hay 1 horizonte activo, P0-4).
  3. `PCTRMRecursiveLoop`: Codificación Predictiva Bidireccional con `layer_precision <= 1.0`,
     contracción de Banach certificada (`Lipschitz < 1` garantizado), routers LOOM `R^(k)` por
     paso (`max_loops=3` por omisión, tope duro `<= 4`) y aceptación monótona sin host-syncs.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .blackwell_kernels import fused_soft_moe_combine
from .counterfactual_sim import (
    CF_TRACE_DIM,
    CTX_LIQ_PCT,
    CTX_VOL_PCT,
    CTX_WASS,
    CounterfactualStressSimulator,
    prepare_cf_factor_cache,
)
from .dl_training_sota import build_norm_layer
from .frontier_modules_sota import DiffInducedFactorCrossAttention

MAX_LOOP_STEPS: int = 4


def _stable_calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Rechaza todo dtype fuera de IEEE FP32/FP64 bajo política #1934 (F-20)."""
    if dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): sub-FP32 dtype {dtype} "
            "forbidden in mor_loom_pc (only float32/float64 allowed)"
        )
    return dtype


def _sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Proyección euclídea exacta sobre el símplex (Martins & Astudillo, ICML 2016)."""
    _stable_calc_dtype(logits.dtype)
    z = logits - logits.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    view_shape = [1] * z.ndim
    view_shape[dim] = -1
    k = k.view(*view_shape)
    cumsum = torch.cumsum(z_sorted, dim=dim)
    support = (1.0 + k * z_sorted) > cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (torch.gather(cumsum, dim, k_z - 1) - 1.0) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


class HighSNRMoELayer(nn.Module):
    """Capa MoE fusionada 3D (`Shared + Routed`) con balanceo DeepSeek-V3 Aux-Loss-Free."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        n_shared_experts: int = 2,
        n_routed_experts: int = 6,
        expert_mult: float = 1.5,
        mode: str = "soft",
        temperature: float = 1.0,
        use_fused_blackwell_kernels: bool = True,
        build_default_router: bool = True,
        use_decoupled_v3_balance: bool = False,
        top_k: int = 2,
        sigmoid_centered_zloss: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.n_shared = n_shared_experts
        self.n_routed = n_routed_experts
        self.d_ff = max(8, int(round(hidden_dim * expert_mult)))
        self.mode = mode
        self.temperature = float(temperature)
        self.use_fused_blackwell_kernels = bool(use_fused_blackwell_kernels)
        self.use_decoupled_v3_balance = bool(use_decoupled_v3_balance)
        self.top_k = max(1, min(int(top_k), max(1, int(n_routed_experts))))
        self.sigmoid_centered_zloss = bool(sigmoid_centered_zloss)
        self.last_router_z_loss: torch.Tensor | None = None

        self.in_norm = nn.LayerNorm(hidden_dim)
        if build_default_router:
            self.ctx_norm: nn.LayerNorm | None = nn.LayerNorm(context_dim)
            self.router: nn.Linear | None = nn.Linear(context_dim, n_routed_experts)
            # Sesgo dinámico Aux-Loss-Free (solo se actualiza en `train()`, congelado en `eval()`)
            self.register_buffer("balance_bias", torch.zeros(n_routed_experts, dtype=torch.float32))
        else:
            self.ctx_norm = None
            self.router = None
            self.register_buffer("balance_bias", None)

        # Tensores 3D contiguos: evalúan TODOS los expertos en 2 einsums (188 SMs + L2 128 MB!)
        s_scale = 1.0 / math.sqrt(hidden_dim)
        f_scale = 1.0 / math.sqrt(self.d_ff)
        self.shared_w1 = nn.Parameter(
            torch.randn(n_shared_experts, hidden_dim, self.d_ff) * s_scale
        )
        self.shared_b1 = nn.Parameter(torch.zeros(n_shared_experts, self.d_ff))
        self.shared_w2 = nn.Parameter(
            torch.randn(n_shared_experts, self.d_ff, hidden_dim) * f_scale
        )
        self.shared_b2 = nn.Parameter(torch.zeros(n_shared_experts, hidden_dim))

        self.routed_w1 = nn.Parameter(
            torch.randn(n_routed_experts, hidden_dim, self.d_ff) * s_scale
        )
        self.routed_b1 = nn.Parameter(torch.zeros(n_routed_experts, self.d_ff))
        self.routed_w2 = nn.Parameter(
            torch.randn(n_routed_experts, self.d_ff, hidden_dim) * f_scale
        )
        self.routed_b2 = nn.Parameter(torch.zeros(n_routed_experts, hidden_dim))

        self.mix_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    @torch.no_grad()
    def update_balance_bias(self, expert_loads: torch.Tensor, *, lr: float = 0.05) -> None:
        """Balanceo DeepSeek-V3 Aux-Loss-Free: estrictamente congelado en `eval()` (P1-3)."""
        if not self.training or self.balance_bias is None:
            return
        target = 1.0 / float(self.n_routed)
        loads = expert_loads.detach().to(device=self.balance_bias.device, dtype=torch.float32)
        diff = target - loads
        step = lr * torch.sign(diff) * torch.clamp(diff.abs() * self.n_routed, 0.2, 2.0)
        self.balance_bias.add_(step)
        self.balance_bias.sub_(self.balance_bias.mean())
        self.balance_bias.clamp_(-4.0, 4.0)

    def _prepare_placebo_context(
        self,
        ctx: torch.Tensor,
        placebo_context: torch.Tensor | None,
    ) -> torch.Tensor:
        """Construye contexto placebo barajado entre sesiones (P1-3; biyectivo para todo N)."""
        n_assets, c_dim = ctx.shape
        if placebo_context is not None:
            p_ctx = placebo_context.to(device=ctx.device, dtype=ctx.dtype)
            if p_ctx.ndim == 1:
                p_ctx = p_ctx.unsqueeze(0).expand(n_assets, -1)
            elif p_ctx.shape[0] != n_assets:
                idx = torch.arange(n_assets, device=ctx.device, dtype=torch.long) % p_ctx.shape[0]
                p_ctx = p_ctx[idx]
            if p_ctx.shape[-1] == c_dim:
                return p_ctx
            if p_ctx.shape[-1] < c_dim:
                # Mantener columnas extra de realimentación barajadas biyectivamente
                extra = ctx[:, p_ctx.shape[-1] :]
                if n_assets > 1:
                    extra = torch.roll(extra.flip(0), shifts=max(1, n_assets // 2), dims=0)
                return torch.cat([p_ctx, extra], dim=-1)
            return p_ctx[:, :c_dim]

        # Respaldo determinista sin contexto de otra sesión: biyección exacta en filas + roll dims
        out = ctx
        if n_assets > 1:
            out = torch.roll(out.flip(0), shifts=max(1, n_assets // 2), dims=0)
        if c_dim > 1:
            # Destruye también columnas constantes de mercado en llamadas aisladas
            out = torch.roll(out, shifts=max(1, c_dim // 2), dims=-1)
        return out

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        *,
        placebo_context: torch.Tensor | None = None,
        router_override: nn.Module | None = None,
        ctx_norm_override: nn.Module | None = None,
        balance_bias_override: torch.Tensor | None = None,
        in_norm_override: nn.Module | None = None,
        mix_gate_override: torch.Tensor | None = None,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        """Ejecuta `Shared + Routed` en paralelo sin bucles sobre expertos ni host-syncs GPU."""
        v15_active = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        if v15_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
            )

            assert_v15_strict_fp32_runtime(x, context, placebo_context, module=self)
        n_assets = x.shape[0]
        eff_in_norm = in_norm_override if in_norm_override is not None else self.in_norm
        h = eff_in_norm(x)

        # 1) Expertos compartidos (siempre activos, anclan física universal del mercado)
        s_hid = F.silu(torch.einsum("nd,edf->nef", h, self.shared_w1) + self.shared_b1.unsqueeze(0))
        s_out = (
            torch.einsum("nef,efd->ned", s_hid, self.shared_w2) + self.shared_b2.unsqueeze(0)
        ).mean(dim=1)

        # 2) Enrutamiento sobre contexto de alto SNR según modo (incluye controles v04 y v05)
        if self.mode == "uniform":
            probs = torch.full(
                (n_assets, self.n_routed),
                1.0 / float(self.n_routed),
                device=x.device,
                dtype=x.dtype,
            )
        else:
            ctx = context.to(device=x.device, dtype=x.dtype)
            if self.mode == "shuffled_context":
                ctx = self._prepare_placebo_context(ctx, placebo_context)
            eff_ctx_norm = ctx_norm_override if ctx_norm_override is not None else self.ctx_norm
            eff_router = router_override if router_override is not None else self.router
            eff_bb = (
                balance_bias_override if balance_bias_override is not None else self.balance_bias
            )
            if eff_ctx_norm is None or eff_router is None:
                raise RuntimeError(
                    "HighSNRMoELayer requires ctx_norm and router (default or override)"
                )
            raw_logits = eff_router(_safe_layernorm_fp64(eff_ctx_norm, ctx)) / self.temperature
            if self.use_decoupled_v3_balance:
                # U-09: DeepSeek-V3 decoupled bias affects ONLY top-k selection; gating uses
                # unbiased sigmoid affinities s_{i,e} + optional centered sigmoid z-loss mean(l^2).
                v15_moe_out = None
                if v15_active and v15_coupling._hook_active(  # type: ignore[union-attr]
                    "apply_moe_regime_coupling",
                    enabled=True,
                    context_enabled=getattr(v15_context, "enabled", None),
                ):
                    v15_moe_out = v15_coupling.apply_moe_regime_coupling(  # type: ignore[union-attr]
                        h,
                        router_logits=raw_logits,
                        macro_state=getattr(v15_context, "macro_state", None),
                        market_ids=getattr(v15_context, "market_ids", None),
                        instrument_types=getattr(v15_context, "instrument_types", None),
                        fm8_partition_id=getattr(v15_context, "fm8_partition_id", None),
                        as_of_ts_ns=getattr(v15_context, "as_of_ts_ns", None),
                        enabled=True,
                    )
                    if v15_moe_out.router_logits is not None:  # type: ignore[attr-defined]
                        raw_logits = v15_moe_out.router_logits  # type: ignore[attr-defined]
                if self.sigmoid_centered_zloss:
                    self.last_router_z_loss = 1e-3 * raw_logits.float().square().mean()
                aff = torch.sigmoid(raw_logits)
                if eff_bb is not None:
                    bb = eff_bb.detach().to(device=aff.device, dtype=aff.dtype).unsqueeze(0)
                    sel_score = aff.detach() + bb
                else:
                    sel_score = aff.detach()
                k_sel = min(self.top_k, self.n_routed)
                _, top_idx = torch.topk(sel_score, k=k_sel, dim=-1)
                mask_k = torch.zeros_like(aff).scatter_(1, top_idx, 1.0)
                masked_aff = aff * mask_k
                probs = masked_aff / masked_aff.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                logits = raw_logits
            else:
                logits = raw_logits
                if eff_bb is not None:
                    bb = eff_bb.to(device=logits.device, dtype=logits.dtype)
                    if torch.is_grad_enabled():
                        bb = bb.clone()
                    logits = logits + bb.unsqueeze(0)
                v15_moe_out: object | None = None
                if v15_active and v15_coupling._hook_active(  # type: ignore[union-attr]
                    "apply_moe_regime_coupling",
                    enabled=True,
                    context_enabled=getattr(v15_context, "enabled", None),
                ):
                    v15_moe_out = v15_coupling.apply_moe_regime_coupling(  # type: ignore[union-attr]
                        h,
                        router_logits=logits,
                        macro_state=getattr(v15_context, "macro_state", None),
                        market_ids=getattr(v15_context, "market_ids", None),
                        instrument_types=getattr(v15_context, "instrument_types", None),
                        fm8_partition_id=getattr(v15_context, "fm8_partition_id", None),
                        as_of_ts_ns=getattr(v15_context, "as_of_ts_ns", None),
                        enabled=True,
                    )
                    if v15_moe_out.router_logits is not None:  # type: ignore[attr-defined]
                        logits = v15_moe_out.router_logits  # type: ignore[attr-defined]
                probs = (
                    _sparsemax(logits, dim=-1)
                    if self.mode == "sparsemax"
                    else torch.softmax(logits, dim=-1)
                )

        # 3) Expertos enrutados en 2 einsums fusionados: [N, E, D]
        r_hid = F.silu(torch.einsum("nd,edf->nef", h, self.routed_w1) + self.routed_b1.unsqueeze(0))
        r_all = torch.einsum("nef,efd->ned", r_hid, self.routed_w2) + self.routed_b2.unsqueeze(0)

        eff_mix_gate = mix_gate_override if mix_gate_override is not None else self.mix_gate
        if self.use_fused_blackwell_kernels:
            out = fused_soft_moe_combine(
                r_all,
                probs,
                s_out,
                eff_mix_gate,
                residual=x,
                apply_sigmoid=True,
                use_triton=True,
            )
        else:
            r_out = torch.einsum("ne,ned->nd", probs, r_all)
            g = torch.sigmoid(eff_mix_gate.to(dtype=x.dtype))
            out = x + g * r_out + (1.0 - g) * s_out

        # Diagnósticos de salud 100% en dispositivo (cero `.item()`; omite O(N*D) corr en train!)
        with torch.no_grad():
            loads = probs.mean(dim=0)
            max_l = loads.max()
            min_l = loads.min().clamp_min(1e-6)
            load_ratio = max_l / min_l
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            if self.training:
                mean_corr = torch.zeros((), device=x.device, dtype=x.dtype)
            else:
                flat_e = r_all.permute(1, 0, 2).reshape(self.n_routed, -1).float()
                flat_e = flat_e - flat_e.mean(dim=1, keepdim=True)
                norms = flat_e.norm(dim=1, keepdim=True).clamp_min(1e-8)
                corr_m = (flat_e / norms) @ (flat_e / norms).T
                if self.n_routed > 1:
                    mean_corr = (
                        (corr_m.sum() - corr_m.diagonal().sum())
                        / float(self.n_routed * (self.n_routed - 1))
                    ).to(dtype=x.dtype)
                else:
                    mean_corr = torch.zeros((), device=x.device, dtype=x.dtype)

        diag: dict[str, object] = dict(
            router_probs=probs,
            router_entropy_per_asset=ent,
            router_entropy=ent.mean(),
            expert_loads=loads,
            load_max_min_ratio=load_ratio,
            expert_mean_corr=mean_corr,
        )
        if self.mode != "uniform" and v15_moe_out is not None:
            diag["v15_moe"] = v15_moe_out
        if (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        ):
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            out = attach_v15_strict_fp32_backward_guard(out)
        return out, diag


class FinancialEnergyVerifier(nn.Module):
    """Verificador de energía estructural financiera `E_fin(y^(k), x_t)` (sin mirar el futuro)."""

    def __init__(
        self,
        horizons: tuple[int, ...] = (1, 2, 5, 10, 21, 63),
        *,
        w_horizon: float = 1.0,
        w_cdf_vol: float = 1.0,
        w_cross_section: float = 0.5,
        w_ood: float = 0.5,
    ) -> None:
        super().__init__()
        self.horizons = horizons
        self.w_horizon = w_horizon
        self.w_cdf_vol = w_cdf_vol
        self.w_cross_section = w_cross_section
        self.w_ood = w_ood
        self.register_buffer(
            "horizon_scales",
            torch.tensor([math.sqrt(float(h)) for h in horizons], dtype=torch.float32),
        )

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        *,
        exposures: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Calcula los 4 términos de energía verificables en `t` respetando `horizon_mask`."""
        ret = pred["pred_return"]  # [N, H]
        alpha = pred["alpha"]  # [N, H]
        q = pred["quantiles"]  # [N, H, Q]
        vol = pred["vol_pred"]  # [N, H]
        n_assets, n_h = ret.shape
        device, dtype = ret.device, ret.dtype

        if horizon_mask is not None:
            h_mask = horizon_mask.to(device=device, dtype=dtype).reshape(-1)[:n_h]
            h_mask = (h_mask > 0.5).to(dtype=dtype)
        else:
            h_mask = torch.ones(n_h, device=device, dtype=dtype)
        h_sum = h_mask.sum().clamp_min(1.0)

        # 1) Coherencia multi-horizonte: anulada en horizontes inactivos (P0-4, buffer en GPU)
        if n_h >= 2:
            scales = self.horizon_scales[:n_h].to(device=device, dtype=dtype)
            norm_ret = ret / scales.unsqueeze(0)
            pair_mask = h_mask[:-1] * h_mask[1:]
            pair_sum = pair_mask.sum()
            has_pairs = (pair_sum > 0.5).to(dtype=dtype)
            diffs_sq = (norm_ret[:, 1:] - norm_ret[:, :-1]) ** 2
            e_hor_asset = (
                (diffs_sq * pair_mask.unsqueeze(0)).sum(dim=-1) / pair_sum.clamp_min(1.0)
            ) * has_pairs
        else:
            e_hor_asset = torch.zeros(n_assets, device=device, dtype=dtype)

        # 2) Consistencia CDF (no-cruce) + coherencia entre anchura intercuantílica y vol rugosa
        cross_h = F.relu(q[..., :-1] - q[..., 1:]).pow(2).mean(dim=-1)  # [N, H]
        cross_viol = (cross_h * h_mask.unsqueeze(0)).sum(dim=-1) / h_sum
        if q.shape[-1] >= 9:
            iqr_sigma = (q[..., 6] - q[..., 2]) / 2.5631  # q90 - q10 ~ 2.563 * sigma
        else:
            iqr_sigma = (q[..., -1] - q[..., 0]) / 2.5631
        vol_match = (((iqr_sigma - vol) ** 2) * h_mask.unsqueeze(0)).sum(dim=-1) / h_sum
        e_cdf_asset = cross_viol + vol_match

        # 3) Conservación transversal: alfa de media cero + ortogonalidad a factores conocidos B_t
        # (F-09: 128-bucket FM-8 FP64 isolation when fm8_partition_ids is supplied, 0 syncs)
        a0 = alpha[:, 0]
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, vp, ps = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            single_p = vp.all() & (ps == ps[:1]).all()
            a0_s = torch.where(vp, a0, torch.zeros_like(a0))
            mean_pen_s = a0_s.mean().pow(2)
            if exposures is not None and exposures.shape[-1] > 0:
                b_s = torch.where(
                    vp.unsqueeze(-1),
                    exposures.to(device=device, dtype=dtype),
                    torch.zeros((n_assets, int(exposures.shape[-1])), device=device, dtype=dtype),
                )
                b_cs = b_s - b_s.mean(dim=0, keepdim=True)
                b_ns = b_cs / torch.sqrt(b_cs.pow(2).mean(dim=0, keepdim=True) + 1e-8)
                proj_s = (b_ns.T @ a0_s) / max(float(n_assets), 1.0)
                fac_pen_s = (proj_s**2).mean()
            else:
                fac_pen_s = torch.zeros((), device=device, dtype=dtype)
            e_cs_single = torch.zeros(n_assets, device=device, dtype=dtype) + (
                mean_pen_s + fac_pen_s
            )
            z64 = torch.zeros((n_assets,), device=device, dtype=torch.float64)
            a64 = torch.where(vp, a0.to(dtype=torch.float64), z64)
            cnt_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            sum_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            cnt_b.scatter_add_(0, ps, vp.to(dtype=torch.float64))
            sum_b.scatter_add_(0, ps, a64)
            mp_b = (sum_b / cnt_b.clamp_min(1.0)).pow(2)
            if exposures is not None and exposures.shape[-1] > 0:
                k_f = int(exposures.shape[-1])
                b64 = torch.where(
                    vp.unsqueeze(-1),
                    exposures.to(device=device, dtype=torch.float64),
                    torch.zeros((n_assets, k_f), device=device, dtype=torch.float64),
                )
                idx_k = ps.unsqueeze(-1).expand(n_assets, k_f)
                bsum = torch.zeros((_FM8_NUM_BUCKETS, k_f), device=device, dtype=torch.float64)
                bsum.scatter_add_(0, idx_k, b64)
                bc = torch.where(
                    vp.unsqueeze(-1),
                    b64 - (bsum / cnt_b.clamp_min(1.0).unsqueeze(-1))[ps],
                    torch.zeros_like(b64),
                )
                bssq = torch.zeros((_FM8_NUM_BUCKETS, k_f), device=device, dtype=torch.float64)
                bssq.scatter_add_(0, idx_k, bc * bc)
                bsd = torch.sqrt(bssq / cnt_b.clamp_min(1.0).unsqueeze(-1) + 1e-8)
                bn = torch.where(vp.unsqueeze(-1), bc / bsd[ps], torch.zeros_like(bc))
                proj_b = torch.zeros((_FM8_NUM_BUCKETS, k_f), device=device, dtype=torch.float64)
                proj_b.scatter_add_(0, idx_k, bn * a64.unsqueeze(-1))
                proj_b = proj_b / cnt_b.clamp_min(1.0).unsqueeze(-1)
                fp_b = proj_b.pow(2).mean(dim=-1)
            else:
                fp_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            e_cs_part = torch.where(vp, (mp_b + fp_b)[ps], z64).to(dtype=dtype)
            e_cs_asset = torch.where(single_p, e_cs_single, e_cs_part)
        else:
            mean_pen = a0.mean().pow(2)
            if exposures is not None and exposures.shape[-1] > 0:
                b = exposures.to(device=device, dtype=dtype)
                b_c = b - b.mean(dim=0, keepdim=True)
                b_n = b_c / torch.sqrt(b_c.pow(2).mean(dim=0, keepdim=True) + 1e-8)
                proj = (b_n.T @ a0) / max(float(n_assets), 1.0)
                fac_pen = (proj**2).mean()
            else:
                fac_pen = torch.zeros((), device=device, dtype=dtype)
            e_cs_asset = torch.zeros(n_assets, device=device, dtype=dtype) + (mean_pen + fac_pen)

        # 4) Anclaje epistémico Hopfield OOD: frena alfas extremos bajo energía OOD alta
        if ood_energy is not None:
            ood = ood_energy.to(device=device, dtype=dtype).clamp_min(0.0)
            e_ood_asset = ood * (a0**2)
        else:
            e_ood_asset = torch.zeros(n_assets, device=device, dtype=dtype)

        if fm8_partition_ids is not None and n_assets > 0:
            z_row = torch.zeros(n_assets, device=device, dtype=dtype)
            e_hor_safe = torch.where(vp & torch.isfinite(e_hor_asset), e_hor_asset, z_row)
            e_cdf_safe = torch.where(vp & torch.isfinite(e_cdf_asset), e_cdf_asset, z_row)
            e_cs_safe = torch.where(vp & torch.isfinite(e_cs_asset), e_cs_asset, z_row)
            e_ood_safe = torch.where(vp & torch.isfinite(e_ood_asset), e_ood_asset, z_row)
            per_asset = (
                self.w_horizon * e_hor_safe
                + self.w_cdf_vol * e_cdf_safe
                + self.w_cross_section * e_cs_safe
                + self.w_ood * e_ood_safe
            )
            vp_denom = vp.to(dtype=dtype).sum().clamp_min(1.0)
            return dict(
                total=per_asset.sum() / vp_denom,
                per_asset=per_asset,
                e_horizon=e_hor_safe.sum() / vp_denom,
                e_cdf_vol=e_cdf_safe.sum() / vp_denom,
                e_cross_section=e_cs_safe.sum() / vp_denom,
                e_ood=e_ood_safe.sum() / vp_denom,
            )

        per_asset = (
            self.w_horizon * e_hor_asset
            + self.w_cdf_vol * e_cdf_asset
            + self.w_cross_section * e_cs_asset
            + self.w_ood * e_ood_asset
        )
        return dict(
            total=per_asset.mean(),
            per_asset=per_asset,
            e_horizon=e_hor_asset.mean(),
            e_cdf_vol=e_cdf_asset.mean(),
            e_cross_section=e_cs_asset.mean(),
            e_ood=e_ood_asset.mean(),
        )


def _safe_layernorm_fp64(ln: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Zero-sync overflow-safe norm wrapper (`|x| <= 1e12` bit-exact; `1e20+` FP64 prescaled)."""
    if x.numel() == 0 or not x.is_floating_point():
        return ln(x)
    s64 = x.detach().to(dtype=torch.float64).abs().amax(dim=-1, keepdim=True)
    big = s64 > 1e12
    # Double-where keeps backward 0 * finite == 0 (never 0 * NaN) on both branches.
    x_std = torch.where(big, torch.zeros_like(x), x)
    out_std = ln(x_std)
    s_safe = torch.where(big, s64, torch.ones_like(s64))
    x64 = torch.where(
        big,
        x.to(dtype=torch.float64) / s_safe,
        torch.zeros_like(x, dtype=torch.float64),
    )
    if isinstance(ln, nn.LayerNorm):
        xc = x64 - x64.mean(dim=-1, keepdim=True)
        y64 = xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
        if ln.weight is not None:
            y64 = y64 * ln.weight.to(device=x.device, dtype=torch.float64)
        if ln.bias is not None:
            y64 = y64 + ln.bias.to(device=x.device, dtype=torch.float64)
    else:
        y64 = x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
        w = getattr(ln, "weight", None)
        if isinstance(w, torch.Tensor):
            y64 = y64 * w.to(device=x.device, dtype=torch.float64)
        b = getattr(ln, "bias", None)
        if isinstance(b, torch.Tensor):
            y64 = y64 + b.to(device=x.device, dtype=torch.float64)
    return torch.where(big, y64.to(dtype=x.dtype), out_std)


def _install_version_cached_spectral_norm(module: nn.Linear) -> nn.Linear:
    """Apply `parametrizations.spectral_norm` skipping redundant `u/v` `addmv_` when unchanged.

    Preserves 100% identical state-dict keys (`parametrizations.weight.original`, `0._u`, `0._v`),
    ALWAYS divides the live `weight` tensor (zero stale-weight risk under `CausalWeightEMA`,
    `FisherWeightedModelSoup`, or `.data.copy_()`), and skips redundant power iterations across
    BPTT chunks / ASAM probes when `(weight._version, _u._version, _v._version)` are unchanged.
    """
    sn_mod = spectral_norm(module)
    plist = getattr(getattr(sn_mod, "parametrizations", None), "weight", None)
    if plist is not None and len(plist) > 0:
        sn_param = plist[0]
        orig_forward = sn_param.forward

        def _cached_sn_forward(
            weight: torch.Tensor,
            _orig=orig_forward,
            _sn=sn_param,
        ) -> torch.Tensor:
            ver_key = (
                int(weight._version),
                int(_sn._u._version),
                int(_sn._v._version),
                int(weight.data_ptr()),
            )
            last_key = getattr(_sn, "_v15_sn_last_key", None)
            if _sn.training and ver_key == last_key:
                # Weight & u/v unchanged since last power-iter (BPTT step 2 / ASAM probe):
                # skip redundant `_power_method` `addmv_` while ALWAYS dividing live `weight`!
                w_mat = _sn._reshape_weight_to_matrix(weight)
                u = _sn._u.to(device=w_mat.device, dtype=w_mat.dtype)
                v = _sn._v.to(device=w_mat.device, dtype=w_mat.dtype)
                sigma = torch.dot(u, torch.mv(w_mat, v))
                return weight / sigma.clamp_min(float(_sn.eps))
            w_out = _orig(weight)
            if _sn.training:
                _sn._v15_sn_last_key = (
                    int(weight._version),
                    int(_sn._u._version),
                    int(_sn._v._version),
                    int(weight.data_ptr()),
                )
            else:
                _sn._v15_sn_last_key = None
            return w_out

        sn_param.forward = _cached_sn_forward
    return sn_mod


class _ContractiveStepBlock(nn.Module):
    """Bloque contractivo de 1 iteración con constante de Lipschitz garantizada `< 1.0`."""

    def __init__(self, hidden_dim: int, lipschitz_bound: float = 0.90) -> None:
        super().__init__()
        self.lipschitz_bound = float(lipschitz_bound)
        self.lin1 = _install_version_cached_spectral_norm(nn.Linear(hidden_dim * 3, hidden_dim))
        self.lin2 = _install_version_cached_spectral_norm(nn.Linear(hidden_dim, hidden_dim))
        self.top_down = _install_version_cached_spectral_norm(nn.Linear(hidden_dim, hidden_dim))
        self.ema_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def max_operator_norm(self, precision_pi: torch.Tensor | None = None) -> torch.Tensor:
        """Cota superior tensorial (cero syncs) de la constante de Lipschitz efectiva (< 1.0)."""
        beta = torch.sigmoid(self.ema_logit.detach()) * 0.5
        pi_max = (
            precision_pi.detach().clamp(min=0.0, max=1.0).max().to(dtype=beta.dtype)
            if precision_pi is not None
            else torch.ones((), device=beta.device, dtype=beta.dtype)
        )
        # ||d(cat/denom)/dz|| <= sqrt(1 + pi_max^2) / sqrt(2 + pi_max^2) < 1
        cat_gain = torch.sqrt((1.0 + pi_max.pow(2)) / (2.0 + pi_max.pow(2)))
        delta_lip = (self.lipschitz_bound**2) * cat_gain
        eff = (1.0 - beta) * self.lipschitz_bound + beta * delta_lip
        return torch.clamp(eff, max=self.lipschitz_bound)

    def forward(
        self,
        x0: torch.Tensor,
        z: torch.Tensor,
        y_emb: torch.Tensor,
        precision_pi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # P1-3: limitar `layer_precision <= 1.0` y escalar `cat` por `sqrt(2 + max(pi)^2)`
        pi_clamped = precision_pi.clamp(min=0.0, max=1.0)
        x_hat = self.top_down(z)
        pc_err = pi_clamped.unsqueeze(0) * (x0 - x_hat)
        cat = torch.cat([x0, z, y_emb + pc_err], dim=-1)
        denom = torch.sqrt(2.0 + pi_clamped.max().pow(2))
        h = torch.tanh((self.lin1(cat) / denom) * self.lipschitz_bound)
        delta = torch.tanh(self.lin2(h)) * self.lipschitz_bound
        beta = 0.5 * torch.sigmoid(self.ema_logit.to(dtype=z.dtype))
        # Contracción estricta de Banach: ||dz_next/dz|| <= (1 - beta)*L + beta*L^2 <= L < 1.0
        z_next = self.lipschitz_bound * (1.0 - beta) * z + beta * delta
        return z_next, pc_err


class PCTRMRecursiveLoop(nn.Module):
    """Doble Bucle `PC-TRM-Eq` + `MoR-LOOM-Fin` con routers por iteración y cero host-syncs."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        max_loops: int = 3,
        use_moe: bool = True,
        n_shared_experts: int = 2,
        n_routed_experts: int = 6,
        moe_mode: str = "soft",
        ffn_mult: float = 2.0,
        lipschitz_bound: float = 0.90,
        early_exit_tol: float = 1e-4,
        use_fused_blackwell_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.max_loops = int(max_loops)
        self.use_moe = use_moe
        self.lipschitz_bound = float(lipschitz_bound)
        self.early_exit_tol = float(early_exit_tol)
        self.use_fused_blackwell_kernels = bool(use_fused_blackwell_kernels)

        # Precisiones causales por dimensión 0 < Pi_l <= 1.0 (acotadas para Banach < 1.0)
        self.register_buffer("layer_precision", torch.ones(hidden_dim, dtype=torch.float32))
        self.y_feedback = nn.Linear(4, hidden_dim)

        # Routers y bloques independientes por iteración k = 0..max_loops-1 (LOOM anti-colapso)
        self.step_blocks = nn.ModuleList()
        self.contractive_steps = nn.ModuleList()
        d_ff_dense = max(8, int(round(hidden_dim * ffn_mult)))
        for _ in range(self.max_loops):
            if use_moe:
                self.step_blocks.append(
                    HighSNRMoELayer(
                        hidden_dim,
                        context_dim + 2,  # contexto alto SNR + [pc_err_norm, energy_k]
                        n_shared_experts=n_shared_experts,
                        n_routed_experts=n_routed_experts,
                        mode=moe_mode,
                        use_fused_blackwell_kernels=self.use_fused_blackwell_kernels,
                    )
                )
            else:
                self.step_blocks.append(
                    nn.Sequential(
                        nn.LayerNorm(hidden_dim),
                        nn.Linear(hidden_dim, d_ff_dense),
                        nn.SiLU(),
                        nn.Linear(d_ff_dense, hidden_dim),
                    )
                )
            self.contractive_steps.append(
                _ContractiveStepBlock(hidden_dim, lipschitz_bound=lipschitz_bound)
            )

    def freeze_shadowed_params(self) -> list[str]:
        """FIX-07: Freeze unreachable feedback/contractive blocks when max_loops <= 1."""
        frozen: list[str] = []
        if self.max_loops <= 1:
            for n, p in self.y_feedback.named_parameters():
                p.requires_grad_(False)
                frozen.append(f"y_feedback.{n}")
            for n, p in self.contractive_steps.named_parameters():
                p.requires_grad_(False)
                frozen.append(f"contractive_steps.{n}")
        return frozen

    def _summarize_pred(self, pred: dict[str, torch.Tensor]) -> torch.Tensor:
        """Resumen compacto 4D de la hipótesis `y^(k)` para el bucle de auto-crítica."""
        r0 = pred["pred_return"][:, 0:1]
        a0 = pred["alpha"][:, 0:1]
        v0 = pred["vol_pred"][:, 0:1]
        tp0 = pred["turning_prob"][:, 0:1]
        return self.y_feedback(torch.cat([r0, a0, v0, tp0], dim=-1))

    def forward(
        self,
        x0: torch.Tensor,
        context: torch.Tensor,
        *,
        head: nn.Module,
        verifier: FinancialEnergyVerifier,
        exposures: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        placebo_context: torch.Tensor | None = None,
        enable_early_exit: bool | None = None,
    ) -> dict[str, object]:
        """Ejecuta `1..max_loops` pasos con Deep Supervision en train y selección monótona GPU."""
        early_exit = (not self.training) if enable_early_exit is None else bool(enable_early_exit)
        device, dtype = x0.device, x0.dtype
        z = x0
        step_outputs: list[dict[str, torch.Tensor]] = []
        energy_traj: list[torch.Tensor] = []
        router_diags: list[dict[str, object]] = []

        best_pred: dict[str, torch.Tensor] | None = None
        best_energy: dict[str, torch.Tensor] | None = None
        best_energy_val = torch.full((), float("inf"), device=device, dtype=dtype)
        best_z = z

        active_flag = torch.ones((), device=device, dtype=torch.bool)
        k_used_t = torch.zeros((), device=device, dtype=dtype)
        accepted_drops = torch.zeros((), device=device, dtype=dtype)
        attempted_refines = torch.zeros((), device=device, dtype=dtype)

        prev_energy_vec = torch.zeros(x0.shape[0], 1, device=device, dtype=dtype)
        prev_pc_norm = torch.zeros(x0.shape[0], 1, device=device, dtype=dtype)
        prev_y0: torch.Tensor | None = None
        prev_e_total: torch.Tensor | None = None

        pi_cur = self.layer_precision.to(device=device, dtype=dtype).clamp(min=0.0, max=1.0)

        for k in range(self.max_loops):
            blk = self.step_blocks[k]
            if self.use_moe:
                ctx_k = torch.cat([context, prev_pc_norm, prev_energy_vec], dim=-1)
                h_k, r_diag = blk(z, ctx_k, placebo_context=placebo_context)
                router_diags.append(r_diag)
            else:
                h_k = z + blk(z)

            pred_k = head(h_k, exposures=exposures)
            en_k = verifier(
                pred_k,
                exposures=exposures,
                ood_energy=ood_energy,
                horizon_mask=horizon_mask,
            )
            e_val = en_k["total"].detach()
            step_outputs.append(pred_k)

            if k == 0 or not early_exit:
                best_pred, best_energy, best_energy_val, best_z = pred_k, en_k, e_val, h_k
                energy_traj.append(e_val)
                k_used_t = k_used_t + 1.0
                if k > 0 and prev_e_total is not None:
                    attempted_refines = attempted_refines + 1.0
                    accepted_drops = accepted_drops + (e_val <= prev_e_total + 1e-6).to(dtype)
            else:
                # Aceptación monótona 100% en dispositivo (cero `.item()`, CUDA-Graph safe!)
                attempted_refines = attempted_refines + active_flag.to(dtype)
                improved = e_val <= best_energy_val + 1e-6
                accept_step = active_flag & improved
                accepted_drops = accepted_drops + accept_step.to(dtype)
                k_used_t = k_used_t + accept_step.to(dtype)

                if not (best_pred is not None and best_energy is not None):
                    raise RuntimeError(
                        "Invariant violation: best_pred is not None and best_energy is not None"
                    )
                best_pred = {
                    key: torch.where(accept_step, pred_k[key], best_pred[key]) for key in pred_k
                }
                best_energy = {
                    key: torch.where(accept_step, en_k[key], best_energy[key]) for key in en_k
                }
                best_z = torch.where(accept_step, h_k, best_z)
                best_energy_val = torch.where(accept_step, e_val, best_energy_val)
                energy_traj.append(best_energy_val)

                if prev_y0 is not None:
                    diff_y = (pred_k["pred_return"].detach() - prev_y0).abs().mean()
                    converged = diff_y < self.early_exit_tol
                else:
                    converged = torch.zeros((), device=device, dtype=torch.bool)
                active_flag = accept_step & (~converged)

            prev_y0 = pred_k["pred_return"].detach()
            prev_e_total = e_val
            prev_energy_vec = en_k["per_asset"].detach().unsqueeze(-1)

            # Refinamiento contractivo de estado dual hacia el siguiente paso (re-inyectando x0)
            if k + 1 < self.max_loops:
                y_emb = self._summarize_pred(pred_k)
                z, pc_err = self.contractive_steps[k](x0, h_k, y_emb, pi_cur)
                prev_pc_norm = pc_err.detach().norm(dim=-1, keepdim=True)

        max_spec = torch.stack([s.max_operator_norm(pi_cur) for s in self.contractive_steps]).max()
        de_neg_rate = torch.where(
            attempted_refines > 0.5,
            accepted_drops / attempted_refines.clamp_min(1.0),
            torch.ones((), device=device, dtype=dtype),
        )
        last_router = router_diags[-1] if router_diags else None
        z0 = torch.zeros((), device=device, dtype=dtype)
        one0 = torch.ones((), device=device, dtype=dtype)
        diagnostics: dict[str, object] = dict(
            k_used=k_used_t,
            energy_trajectory=energy_traj,
            delta_energy_neg_rate=de_neg_rate,
            max_spectral_norm=max_spec,
            router_entropy=last_router["router_entropy"] if last_router else z0,
            load_max_min_ratio=last_router["load_max_min_ratio"] if last_router else one0,
            expert_mean_corr=last_router["expert_mean_corr"] if last_router else z0,
            router_entropy_per_asset=(
                last_router["router_entropy_per_asset"]
                if last_router
                else torch.zeros(x0.shape[0], device=device, dtype=dtype)
            ),
            expert_loads=[d["expert_loads"] for d in router_diags] if router_diags else [],
        )
        return dict(
            final_pred=best_pred,
            final_hidden=best_z,
            step_outputs=step_outputs,
            energy=best_energy,
            diagnostics=diagnostics,
        )


class _RMSNorm(nn.Module):
    """RMSNorm estable en FP32 interno para atención QK y estado latente del bucle."""

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.float32:
            from .blackwell_fp32_kernels_v2 import fused_rmsnorm_fp32

            return fused_rmsnorm_fp32(
                x, self.scale.to(device=x.device, dtype=torch.float32), eps=self.eps
            )
        calc_dtype = _stable_calc_dtype(x.dtype)
        x_c = x.to(dtype=calc_dtype)
        inv_rms = torch.rsqrt(x_c.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_c * inv_rms).to(dtype=x.dtype) * self.scale.to(device=x.device, dtype=x.dtype)


class _SpectralLinear(nn.Module):
    """Capa lineal espectral CUDA-Graph/`torch.compile`-safe (cero mutación en `forward`)."""

    def __init__(self, in_features: int, out_features: int, *, n_power_iters: int = 3) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_power_iters = int(n_power_iters)
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) / math.sqrt(float(in_features))
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))

        u = F.normalize(torch.randn(out_features), dim=0, eps=1e-12)
        v = F.normalize(torch.randn(in_features), dim=0, eps=1e-12)
        with torch.no_grad():
            for _ in range(20):
                v = F.normalize(self.weight.T @ u, dim=0, eps=1e-12)
                u = F.normalize(self.weight @ v, dim=0, eps=1e-12)
        self.register_buffer("u", u)
        self.register_buffer("v", v)

    @torch.no_grad()
    def update_spectral_buffers(self, *, n_iters: int | None = None) -> None:
        """Hook post-step explícito: actualiza `u`/`v` fuera de `forward()`."""
        iters = self.n_power_iters if n_iters is None else max(1, int(n_iters))
        calc_dtype = _stable_calc_dtype(self.weight.dtype)
        u_cur = self.u.to(device=self.weight.device, dtype=calc_dtype)
        v_cur = self.v.to(device=self.weight.device, dtype=calc_dtype)
        w_det = self.weight.detach().to(dtype=calc_dtype)
        for _ in range(iters):
            v_cur = F.normalize(w_det.T @ u_cur, dim=0, eps=1e-12)
            u_cur = F.normalize(w_det @ v_cur, dim=0, eps=1e-12)
        self.u.copy_(u_cur.to(dtype=self.u.dtype))
        self.v.copy_(v_cur.to(dtype=self.v.dtype))

    def normalized_weight(self, *, update_buffers: bool = False) -> torch.Tensor:
        """Devuelve `W / max(sigma_max(W), 1)` sin mutar buffers durante `forward()`."""
        w_dtype = self.weight.dtype
        calc_dtype = _stable_calc_dtype(w_dtype)
        u_cur = self.u.to(device=self.weight.device, dtype=calc_dtype)
        v_cur = self.v.to(device=self.weight.device, dtype=calc_dtype)
        w_det = self.weight.detach().to(dtype=calc_dtype)
        with torch.no_grad():
            for _ in range(self.n_power_iters):
                v_cur = F.normalize(w_det.T @ u_cur, dim=0, eps=1e-12)
                u_cur = F.normalize(w_det @ v_cur, dim=0, eps=1e-12)
            if update_buffers:
                self.u.copy_(u_cur.to(dtype=self.u.dtype))
                self.v.copy_(v_cur.to(dtype=self.v.dtype))
        u_snap = u_cur.detach()
        v_snap = v_cur.detach()
        w_calc = self.weight.to(dtype=calc_dtype)
        sigma = torch.dot(u_snap, w_calc @ v_snap).abs().clamp_min(1.0)
        return (w_calc / sigma).to(dtype=w_dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cached_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = self.normalized_weight(update_buffers=False) if cached_weight is None else cached_weight
        return F.linear(x, w.to(dtype=x.dtype), self.bias.to(dtype=x.dtype))


class _StepLOOMRouter(nn.Module):
    """Enrutador ligero por paso `R^(k)` con sesgo Aux-Loss-Free congelado en `eval()`."""

    def __init__(self, context_dim: int, n_routed_experts: int) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.n_routed = int(n_routed_experts)
        self.ctx_norm = nn.LayerNorm(self.context_dim)
        self.router = nn.Linear(self.context_dim, self.n_routed)
        self.register_buffer("balance_bias", torch.zeros(self.n_routed, dtype=torch.float32))

    @torch.no_grad()
    def update_balance_bias(self, expert_loads: torch.Tensor, *, lr: float = 0.05) -> None:
        """Balanceo DeepSeek-V3 Aux-Loss-Free: estrictamente congelado en `eval()`."""
        if not self.training:
            return
        target = 1.0 / float(self.n_routed)
        loads = expert_loads.detach().to(device=self.balance_bias.device, dtype=torch.float32)
        diff = target - loads
        step = lr * torch.sign(diff) * torch.clamp(diff.abs() * self.n_routed, 0.2, 2.0)
        self.balance_bias.add_(step)
        self.balance_bias.sub_(self.balance_bias.mean())
        self.balance_bias.clamp_(-4.0, 4.0)


def _blend_head_predictions(
    pred_cand: dict[str, torch.Tensor],
    pred_prev: dict[str, torch.Tensor],
    accept_k: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Combina hipótesis `pred_cand` y `pred_prev` por activo `accept_k [N]` (reuso `pred_eff`)."""
    a2 = accept_k.unsqueeze(-1)
    b2 = 1.0 - a2
    a3 = a2.unsqueeze(-1)
    b3 = 1.0 - a3

    out: dict[str, torch.Tensor] = {}
    for key, t_cand in pred_cand.items():
        if key in ("tb_probs", "turning_prob", "vol_pred"):
            continue
        t_prev = pred_prev.get(key)
        if t_prev is None or t_prev.shape != t_cand.shape:
            out[key] = t_cand
        elif t_cand.ndim == 3:
            out[key] = a3 * t_cand + b3 * t_prev
        elif t_cand.ndim == 2:
            out[key] = a2 * t_cand + b2 * t_prev
        else:
            out[key] = accept_k * t_cand + (1.0 - accept_k) * t_prev

    if "tb_logits" in out:
        out["tb_probs"] = torch.softmax(out["tb_logits"], dim=-1)
    elif "tb_probs" in pred_cand and "tb_probs" in pred_prev:
        out["tb_probs"] = a3 * pred_cand["tb_probs"] + b3 * pred_prev["tb_probs"]

    if "turn_logits" in out:
        out["turning_prob"] = torch.sigmoid(out["turn_logits"])
    elif "turning_prob" in pred_cand and "turning_prob" in pred_prev:
        out["turning_prob"] = a2 * pred_cand["turning_prob"] + b2 * pred_prev["turning_prob"]

    if "log_vol" in out:
        out["vol_pred"] = torch.exp(out["log_vol"])
    elif "vol_pred" in pred_cand and "vol_pred" in pred_prev:
        out["vol_pred"] = a2 * pred_cand["vol_pred"] + b2 * pred_prev["vol_pred"]

    return out


def _select_head_predictions(
    pred_cand: dict[str, torch.Tensor],
    pred_prev: dict[str, torch.Tensor],
    accept_bool: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Selección dura por activo (`torch.where`, 0 syncs) garantizando 0% regresiones en `eval`."""
    n_assets = accept_bool.shape[0]
    out: dict[str, torch.Tensor] = {}
    for key, t_cand in pred_cand.items():
        t_prev = pred_prev.get(key)
        if t_prev is None or t_prev.shape != t_cand.shape:
            out[key] = t_cand
        else:
            mask_view = accept_bool.view([n_assets] + [1] * (t_cand.ndim - 1))
            out[key] = torch.where(mask_view, t_cand, t_prev)
    return out


def _mask_pred_dict_fm8(
    pred: dict[str, torch.Tensor],
    valid_p: torch.Tensor,
    n_assets: int,
) -> dict[str, torch.Tensor]:
    """Enmascara a `0.0` exacto todas las filas `~valid_p` (`PAD=-1` / ilegales) (0 syncs)."""
    out: dict[str, torch.Tensor] = {}
    for kp, tp in pred.items():
        if isinstance(tp, torch.Tensor) and tp.ndim >= 1 and int(tp.shape[0]) == n_assets:
            vm = valid_p.view(n_assets, *([1] * (tp.ndim - 1)))
            out[kp] = torch.where(vm, tp, torch.zeros_like(tp))
        else:
            out[kp] = tp
    return out


def _standardize_factor_concat(
    *,
    exposures: torch.Tensor | None,
    rmt_loadings: torch.Tensor | None,
    n_assets: int,
    device: torch.device,
    dtype: torch.dtype,
    fm8_partition_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Estandariza y concatena `[B_n, R_n]` de forma invariante a `F` y sin `NaN`/syncs."""
    cols: list[torch.Tensor] = []
    calc_dtype = _stable_calc_dtype(dtype)
    if fm8_partition_ids is not None:
        from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

        _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
        single_p = (valid_p.all() & (p_safe == p_safe[:1]).all()) if n_assets > 0 else None
        vp2 = valid_p.unsqueeze(-1)
        for raw in (exposures, rmt_loadings):
            if raw is None or raw.ndim != 2 or raw.shape[0] != n_assets or raw.shape[-1] <= 0:
                continue
            k_col = int(raw.shape[-1])
            if n_assets == 0:
                cols.append(torch.zeros((0, k_col), device=device, dtype=dtype))
                continue
            m_s = torch.nan_to_num(
                raw.detach().to(device=device, dtype=calc_dtype), nan=0.0, posinf=0.0, neginf=0.0
            )
            m_s = torch.where(vp2, m_s, torch.zeros_like(m_s))
            mc_s = m_s - m_s.mean(dim=0, keepdim=True)
            std_s = mc_s.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
            col_single = (mc_s / std_s).to(dtype=dtype)
            m64 = torch.nan_to_num(
                raw.detach().to(device=device, dtype=torch.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            z64 = torch.zeros_like(m64)
            m64 = torch.where(vp2, m64, z64)
            idx_k = p_safe.unsqueeze(-1).expand(n_assets, k_col)
            cnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
            cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), vp2.to(dtype=torch.float64))
            denom_b = cnt_b.clamp_min(1.0)
            sum_b = torch.zeros((_FM8_NUM_BUCKETS, k_col), device=device, dtype=torch.float64)
            sum_b.scatter_add_(0, idx_k, m64)
            mean_row = (sum_b / denom_b).index_select(0, p_safe)
            mc64 = torch.where(vp2, m64 - mean_row, z64)
            ssq_b = torch.zeros((_FM8_NUM_BUCKETS, k_col), device=device, dtype=torch.float64)
            ssq_b.scatter_add_(0, idx_k, mc64 * mc64)
            std_row = torch.sqrt(ssq_b / denom_b).clamp_min(1e-4).index_select(0, p_safe)
            col_part = torch.where(
                vp2,
                (mc64 / std_row).to(dtype=dtype),
                torch.zeros((n_assets, k_col), device=device, dtype=dtype),
            )
            cols.append(
                torch.where(single_p, col_single, col_part) if single_p is not None else col_part
            )
        if not cols:
            return None
        return torch.cat(cols, dim=-1)

    for raw in (exposures, rmt_loadings):
        if raw is None or raw.ndim != 2 or raw.shape[0] != n_assets or raw.shape[-1] <= 0:
            continue
        if n_assets == 0:
            cols.append(torch.zeros((0, int(raw.shape[-1])), device=device, dtype=dtype))
            continue
        m = torch.nan_to_num(
            raw.detach().to(device=device, dtype=calc_dtype), nan=0.0, posinf=0.0, neginf=0.0
        )
        m_c = m - m.mean(dim=0, keepdim=True)
        m_std = m_c.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
        cols.append((m_c / m_std).to(dtype=dtype))
    if not cols:
        return None
    return torch.cat(cols, dim=-1)


def _prep_one_cf_mat_fm8(
    mat: torch.Tensor | None,
    *,
    valid_p: torch.Tensor,
    p_safe: torch.Tensor,
    n_rows: int,
    num_buckets: int,
    ridge: float,
    device: torch.device,
    calc_dtype: torch.dtype,
    need_row_norm: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Precalcula `(m_n, inv_gram_b, row_n)` por partición FM-8 en 128 cubetas FP64 (0 syncs)."""
    if (
        mat is None
        or mat.ndim != 2
        or int(mat.shape[0]) != n_rows
        or int(mat.shape[-1]) <= 0
        or n_rows < 2
    ):
        return None, None, None
    k_dim = int(mat.shape[-1])
    vp2 = valid_p.unsqueeze(-1)
    m64 = torch.nan_to_num(
        mat.detach().to(device=device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    z64 = torch.zeros_like(m64)
    m64 = torch.where(vp2, m64, z64)
    cnt_b = torch.zeros((num_buckets, 1), device=device, dtype=torch.float64)
    cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), vp2.to(dtype=torch.float64))
    active_b = cnt_b >= 2.0
    active_row = valid_p & active_b.squeeze(-1).index_select(0, p_safe)
    ar2 = active_row.unsqueeze(-1)
    denom_b = cnt_b.clamp_min(1.0)
    idx_k = p_safe.unsqueeze(-1).expand(n_rows, k_dim)
    sum_b = torch.zeros((num_buckets, k_dim), device=device, dtype=torch.float64)
    sum_b.scatter_add_(0, idx_k, m64)
    mean_row = (sum_b / denom_b).index_select(0, p_safe)
    mc64 = torch.where(ar2, m64 - mean_row, z64)
    ssq_b = torch.zeros((num_buckets, k_dim), device=device, dtype=torch.float64)
    ssq_b.scatter_add_(0, idx_k, mc64 * mc64)
    std_row = torch.sqrt(ssq_b / denom_b).clamp_min(1e-4).index_select(0, p_safe)
    m_n64 = torch.where(ar2, mc64 / std_row, z64)

    gram_flat = torch.zeros((num_buckets, k_dim * k_dim), device=device, dtype=torch.float64)
    outer_m = (m_n64.unsqueeze(-1) * m_n64.unsqueeze(-2)).reshape(n_rows, k_dim * k_dim)
    gram_flat.scatter_add_(0, p_safe.unsqueeze(-1).expand(n_rows, k_dim * k_dim), outer_m)
    eye_k = torch.eye(k_dim, device=device, dtype=torch.float64).unsqueeze(0)
    gram_b = gram_flat.view(num_buckets, k_dim, k_dim) + float(ridge) * eye_k
    inv_gram_b = torch.linalg.solve_ex(
        gram_b,
        eye_k.expand(num_buckets, k_dim, k_dim),
        check_errors=False,
    )[0]
    inv_gram_b = torch.where(
        active_b.unsqueeze(-1) & torch.isfinite(inv_gram_b),
        inv_gram_b,
        torch.zeros_like(inv_gram_b),
    )
    m_n = m_n64.to(dtype=calc_dtype)
    inv_g = inv_gram_b.to(dtype=calc_dtype)
    row_n = (
        torch.where(
            active_row,
            m_n.norm(dim=-1) / math.sqrt(float(max(k_dim, 1))),
            torch.zeros((n_rows,), device=device, dtype=calc_dtype),
        )
        if need_row_norm
        else None
    )
    return m_n, inv_g, row_n


def _prepare_cf_factor_cache_fm8(
    *,
    exposures: torch.Tensor | None = None,
    rmt_loadings: torch.Tensor | None = None,
    fm8_partition_ids: torch.Tensor | None = None,
    n_assets: int | None = None,
    ridge: float = 1e-3,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor | None]:
    """Iza operadores ridge contrafactuales aislados por partición FM-8 (128 cubetas, 0 syncs)."""
    if fm8_partition_ids is None:
        return prepare_cf_factor_cache(
            exposures=exposures,
            rmt_loadings=rmt_loadings,
            ridge=ridge,
            device=device,
            dtype=dtype,
        )
    from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

    ref_t = exposures if exposures is not None else rmt_loadings
    dev = (
        device
        if device is not None
        else (
            ref_t.device
            if ref_t is not None
            else (
                fm8_partition_ids.device
                if isinstance(fm8_partition_ids, torch.Tensor)
                else torch.device("cpu")
            )
        )
    )
    if n_assets is not None:
        n_rows = int(n_assets)
    elif ref_t is not None and ref_t.ndim >= 1:
        n_rows = int(ref_t.shape[0])
    elif isinstance(fm8_partition_ids, torch.Tensor) and fm8_partition_ids.ndim == 1:
        n_rows = int(fm8_partition_ids.shape[0])
    else:
        n_rows = 0

    _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_rows, dev)
    calc_dtype = _stable_calc_dtype(dtype)
    exp_s = (
        torch.where(valid_p.unsqueeze(-1), exposures, torch.zeros_like(exposures))
        if (exposures is not None and exposures.ndim == 2 and int(exposures.shape[0]) == n_rows)
        else exposures
    )
    rmt_s = (
        torch.where(valid_p.unsqueeze(-1), rmt_loadings, torch.zeros_like(rmt_loadings))
        if (
            rmt_loadings is not None
            and rmt_loadings.ndim == 2
            and int(rmt_loadings.shape[0]) == n_rows
        )
        else rmt_loadings
    )
    single_cache = prepare_cf_factor_cache(
        exposures=exp_s,
        rmt_loadings=rmt_s,
        ridge=ridge,
        device=dev,
        dtype=dtype,
    )
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        b_n, b_inv_g, _ = _prep_one_cf_mat_fm8(
            exposures,
            valid_p=valid_p,
            p_safe=p_safe,
            n_rows=n_rows,
            num_buckets=_FM8_NUM_BUCKETS,
            ridge=ridge,
            device=dev,
            calc_dtype=calc_dtype,
            need_row_norm=False,
        )
        r_n, r_inv_g, r_row = _prep_one_cf_mat_fm8(
            rmt_loadings,
            valid_p=valid_p,
            p_safe=p_safe,
            n_rows=n_rows,
            num_buckets=_FM8_NUM_BUCKETS,
            ridge=ridge,
            device=dev,
            calc_dtype=calc_dtype,
            need_row_norm=True,
        )
    return dict(
        cf_b_n=single_cache.get("cf_b_n"),
        cf_b_proj=single_cache.get("cf_b_proj"),
        cf_r_n=single_cache.get("cf_r_n"),
        cf_r_proj=single_cache.get("cf_r_proj"),
        cf_r_row=single_cache.get("cf_r_row"),
        cf_fm8_b_n=b_n,
        cf_fm8_b_inv_gram=b_inv_g,
        cf_fm8_r_n=r_n,
        cf_fm8_r_inv_gram=r_inv_g,
        cf_fm8_r_row=r_row,
    )


def _roll_within_fm8_buckets(
    x: torch.Tensor,
    valid_p: torch.Tensor,
    p_safe: torch.Tensor,
    num_buckets: int,
) -> torch.Tensor:
    """Desplazamiento cíclico `max(1, n_b // 2)` sin puntos fijos por cubeta FM-8 (0 syncs)."""
    n_rows = int(x.shape[0])
    if n_rows < 2:
        return torch.where(
            valid_p.view(n_rows, *([1] * (x.ndim - 1))),
            x,
            torch.zeros_like(x),
        )
    device = x.device
    b_sort = torch.where(valid_p, p_safe, torch.full_like(p_safe, num_buckets))
    row_idx = torch.arange(n_rows, device=device, dtype=torch.long)
    perm = torch.argsort(b_sort * (n_rows + 1) + row_idx)
    b_ord = b_sort.index_select(0, perm)
    v_ord = valid_p.index_select(0, perm)

    cnt_all = torch.zeros((num_buckets + 1,), device=device, dtype=torch.long)
    cnt_all.scatter_add_(0, b_ord, torch.ones_like(b_ord))
    starts = torch.cumsum(cnt_all, dim=0) - cnt_all

    cnt_ord = cnt_all.index_select(0, b_ord).clamp_min(1)
    start_ord = starts.index_select(0, b_ord)
    loc = row_idx - start_ord
    shift_ord = (cnt_ord // 2).clamp_min(1)
    src_ord_pos = start_ord + torch.remainder(loc - shift_ord, cnt_ord)

    x_ord = x.index_select(0, perm)
    x_rolled_ord = x_ord.index_select(0, src_ord_pos)
    use_roll = (v_ord & (cnt_ord >= 2)).view(n_rows, *([1] * (x.ndim - 1)))
    v_view = v_ord.view(n_rows, *([1] * (x.ndim - 1)))
    x_eff_ord = torch.where(
        v_view,
        torch.where(use_roll, x_rolled_ord, x_ord),
        torch.zeros_like(x_ord),
    )
    out = torch.zeros_like(x)
    out.scatter_(0, perm.view(n_rows, *([1] * (x.ndim - 1))).expand_as(x), x_eff_ord)
    return out


def _run_cf_sim_fm8(
    cf_sim: CounterfactualStressSimulator,
    alpha: torch.Tensor,
    vol: torch.Tensor,
    *,
    high_snr_context: torch.Tensor | None = None,
    exposures: torch.Tensor | None = None,
    rmt_loadings: torch.Tensor | None = None,
    w_opt: torch.Tensor | None = None,
    quantiles: torch.Tensor | None = None,
    conflict: torch.Tensor | None = None,
    factor_cache: dict[str, torch.Tensor | None] | None = None,
    placebo_mode: bool | None = None,
    fm8_partition_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Ejecuta `CounterfactualStressSimulator` con aislamiento FM-8 de 128 cubetas (0 syncs)."""
    if fm8_partition_ids is None:
        return cf_sim(
            alpha,
            vol,
            high_snr_context=high_snr_context,
            exposures=exposures,
            rmt_loadings=rmt_loadings,
            w_opt=w_opt,
            quantiles=quantiles,
            conflict=conflict,
            factor_cache=factor_cache,
            placebo_mode=placebo_mode,
        )
    from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

    orig_dtype = alpha.dtype
    device = alpha.device
    calc_dtype = _stable_calc_dtype(orig_dtype)
    use_placebo = cf_sim.placebo_mode if placebo_mode is None else bool(placebo_mode)

    alpha_1d = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
    vol_1d = vol[:, 0] if vol.ndim == 2 else vol.reshape(-1)
    n_assets = int(alpha_1d.shape[0])
    _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)

    if n_assets == 0:
        z1 = torch.zeros((0,), device=device, dtype=orig_dtype)
        return dict(
            e_cf=z1,
            p_flip=z1,
            worst_pnl=z1,
            cf_trace=torch.zeros((0, CF_TRACE_DIM), device=device, dtype=orig_dtype),
            scenario_drawdowns=torch.zeros((0, 5), device=device, dtype=orig_dtype),
            alpha_sys=z1,
            r_sys=z1,
        )

    with torch.amp.autocast(device_type=device.type, enabled=False):
        z_a = torch.zeros((n_assets,), device=device, dtype=calc_dtype)
        alpha_c = torch.where(valid_p, alpha_1d.to(dtype=calc_dtype), z_a)
        alpha_det = alpha_c.detach()
        abs_alpha = alpha_det.abs()
        sgn = torch.sign(alpha_det)

        vol_d = torch.nan_to_num(
            vol_1d.detach().to(device=device, dtype=calc_dtype),
            nan=0.02,
            posinf=1.0,
            neginf=1e-4,
        ).clamp_min(1e-4)

        if high_snr_context is not None:
            ctx_raw = torch.nan_to_num(
                high_snr_context.detach().to(device=device, dtype=calc_dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if ctx_raw.ndim == 1:
                ctx_raw = ctx_raw.unsqueeze(0).expand(n_assets, -1)
            c_dim = int(ctx_raw.shape[-1])
            vol_pct = (
                ctx_raw[:, CTX_VOL_PCT].clamp(0.0, 1.0)
                if c_dim > CTX_VOL_PCT
                else torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
            )
            wass = (
                ctx_raw[:, CTX_WASS]
                if c_dim > CTX_WASS
                else torch.zeros(n_assets, device=device, dtype=calc_dtype)
            )
            liq_pct = (
                ctx_raw[:, CTX_LIQ_PCT].clamp(0.0, 1.0)
                if c_dim > CTX_LIQ_PCT
                else torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
            )
        else:
            vol_pct = torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
            wass = torch.zeros(n_assets, device=device, dtype=calc_dtype)
            liq_pct = torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)

        stress = torch.sigmoid(wass - 1.0)
        mu_0 = alpha_c / (1.0 + 0.5 * vol_pct * (1.0 + stress)) - 0.35 * sgn * vol_d * F.relu(
            vol_pct - 0.5
        )

        ill = (1.0 - liq_pct).clamp(0.0, 1.0)
        if w_opt is not None:
            w_d = torch.nan_to_num(
                w_opt.detach().reshape(n_assets).to(device=device, dtype=calc_dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            w_d = torch.where(valid_p, w_d, z_a)
            pos_util = (w_d.abs() / cf_sim.pos_cap).clamp(0.0, 2.0)
        else:
            pos_util = z_a
        mu_1 = alpha_c - sgn * (0.004 * ill.pow(2) * (1.0 + pos_util))

        cache = factor_cache if factor_cache is not None else {}
        b_n = cache.get("cf_fm8_b_n")
        b_inv_g = cache.get("cf_fm8_b_inv_gram")
        if (b_n is None or b_inv_g is None) and exposures is not None:
            b_n, b_inv_g, _ = _prep_one_cf_mat_fm8(
                exposures,
                valid_p=valid_p,
                p_safe=p_safe,
                n_rows=n_assets,
                num_buckets=_FM8_NUM_BUCKETS,
                ridge=cf_sim.ridge,
                device=device,
                calc_dtype=calc_dtype,
                need_row_norm=False,
            )
        if b_n is not None and b_inv_g is not None and int(b_n.shape[0]) == n_assets:
            b_nc = b_n.detach().to(device=device, dtype=calc_dtype)
            b_igc = b_inv_g.detach().to(device=device, dtype=calc_dtype)
            f_dim = int(b_nc.shape[-1])
            rhs_b = torch.zeros(
                (_FM8_NUM_BUCKETS, f_dim), device=device, dtype=calc_dtype
            ).scatter_add(
                0,
                p_safe.unsqueeze(-1).expand(n_assets, f_dim),
                b_nc * alpha_c.unsqueeze(-1),
            )
            beta_b = torch.bmm(b_igc, rhs_b.unsqueeze(-1)).squeeze(-1)
            alpha_sys = torch.where(
                valid_p,
                (b_nc * beta_b.index_select(0, p_safe)).sum(dim=-1),
                z_a,
            )
        else:
            alpha_sys = z_a
        mu_2 = alpha_c - 1.5 * alpha_sys

        r_n = cache.get("cf_fm8_r_n")
        r_inv_g = cache.get("cf_fm8_r_inv_gram")
        r_row = cache.get("cf_fm8_r_row")
        if (r_n is None or r_inv_g is None) and rmt_loadings is not None:
            r_n, r_inv_g, r_row = _prep_one_cf_mat_fm8(
                rmt_loadings,
                valid_p=valid_p,
                p_safe=p_safe,
                n_rows=n_assets,
                num_buckets=_FM8_NUM_BUCKETS,
                ridge=cf_sim.ridge,
                device=device,
                calc_dtype=calc_dtype,
                need_row_norm=True,
            )
        if r_n is not None and r_inv_g is not None and int(r_n.shape[0]) == n_assets:
            r_nc = r_n.detach().to(device=device, dtype=calc_dtype)
            r_igc = r_inv_g.detach().to(device=device, dtype=calc_dtype)
            k_dim = int(r_nc.shape[-1])
            rhs_r = torch.zeros(
                (_FM8_NUM_BUCKETS, k_dim), device=device, dtype=calc_dtype
            ).scatter_add(
                0,
                p_safe.unsqueeze(-1).expand(n_assets, k_dim),
                r_nc * alpha_c.unsqueeze(-1),
            )
            beta_r = torch.bmm(r_igc, rhs_r.unsqueeze(-1)).squeeze(-1)
            r_sys = torch.where(
                valid_p,
                (r_nc * beta_r.index_select(0, p_safe)).sum(dim=-1),
                z_a,
            )
            if r_row is not None and int(r_row.shape[0]) == n_assets:
                r_rc = r_row.detach().to(device=device, dtype=calc_dtype)
            else:
                r_rc = torch.where(
                    valid_p,
                    r_nc.norm(dim=-1) / math.sqrt(float(max(k_dim, 1))),
                    z_a,
                )
            beta_r_norm_b = (torch.sqrt((beta_r * beta_r).sum(dim=-1) + 1e-12) - 1e-6).clamp_min(
                0.0
            )
            beta_r_norm_row = torch.where(valid_p, beta_r_norm_b.index_select(0, p_safe), z_a)
            mu_3 = alpha_c - r_sys - 0.5 * sgn * r_rc * beta_r_norm_row
        else:
            r_sys = z_a
            mu_3 = alpha_c

        if conflict is not None:
            conf_d = torch.nan_to_num(
                conflict.detach().reshape(n_assets).to(device=device, dtype=calc_dtype),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            conf_d = torch.where(valid_p, conf_d, z_a)
        else:
            conf_d = z_a

        if quantiles is not None and quantiles.shape[-1] >= 3:
            q_2d = quantiles[:, 0, :] if quantiles.ndim == 3 else quantiles
            q_d = torch.nan_to_num(
                q_2d.detach().to(device=device, dtype=calc_dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            n_q = int(q_d.shape[-1])
            idx_lo = 1 if n_q >= 7 else 0
            idx_med = n_q // 2
            idx_hi = n_q - 2 if n_q >= 7 else n_q - 1
            q_lo = q_d[:, idx_lo]
            q_med = q_d[:, idx_med]
            q_hi = q_d[:, idx_hi]
            adv_tail = F.relu(-sgn * ((q_hi - q_med) - (q_med - q_lo)))
        else:
            adv_tail = z_a
        mu_4 = alpha_c - sgn * (0.30 * conf_d * vol_d + 0.25 * adv_tail)

        mu_s = torch.stack([mu_0, mu_1, mu_2, mu_3, mu_4], dim=-1)
        if use_placebo:
            delta_s = mu_s - alpha_c.unsqueeze(-1)
            delta_pl = _roll_within_fm8_buckets(delta_s.detach(), valid_p, p_safe, _FM8_NUM_BUCKETS)
            alpha_sys_eff = _roll_within_fm8_buckets(
                alpha_sys.detach(), valid_p, p_safe, _FM8_NUM_BUCKETS
            )
            r_sys_eff = _roll_within_fm8_buckets(r_sys.detach(), valid_p, p_safe, _FM8_NUM_BUCKETS)
            mu_s = alpha_c.unsqueeze(-1) + delta_pl
        else:
            alpha_sys_eff = alpha_sys
            r_sys_eff = r_sys

        scale_ref = abs_alpha + 0.25 * vol_d + 1e-4
        denom_dd = abs_alpha + vol_d + 1e-4
        signed_pnl = sgn.unsqueeze(-1) * mu_s

        worst_pnl = (
            -(1.0 / cf_sim.softmin_beta)
            * torch.logsumexp(-cf_sim.softmin_beta * signed_pnl / scale_ref.unsqueeze(-1), dim=-1)
            * scale_ref
        )
        active_bet = torch.tanh(abs_alpha / (0.25 * vol_d + 1e-4))
        p_flip = active_bet * torch.sigmoid(-cf_sim.flip_tau * worst_pnl / scale_ref)
        drawdown_frac = F.relu((abs_alpha - worst_pnl) / denom_dd).clamp(0.0, 2.0)
        e_cf = (p_flip + 0.5 * drawdown_frac).clamp(0.0, 3.0)

        scenario_drawdowns = F.relu(
            (abs_alpha.unsqueeze(-1) - signed_pnl) / denom_dd.unsqueeze(-1)
        ).clamp(0.0, 2.0)

        cf_trace = torch.cat(
            [
                torch.tanh(scenario_drawdowns),
                (worst_pnl / scale_ref).clamp(-4.0, 4.0).unsqueeze(-1),
                p_flip.unsqueeze(-1),
                e_cf.unsqueeze(-1),
                (alpha_sys_eff / denom_dd).clamp(-4.0, 4.0).unsqueeze(-1),
                (r_sys_eff / denom_dd).clamp(-4.0, 4.0).unsqueeze(-1),
            ],
            dim=-1,
        )

        vp2 = valid_p.unsqueeze(-1)
        e_cf = torch.where(valid_p, e_cf, z_a)
        p_flip = torch.where(valid_p, p_flip, z_a)
        worst_pnl = torch.where(valid_p, worst_pnl, z_a)
        alpha_sys_eff = torch.where(valid_p, alpha_sys_eff, z_a)
        r_sys_eff = torch.where(valid_p, r_sys_eff, z_a)
        scenario_drawdowns = torch.where(
            vp2, scenario_drawdowns, torch.zeros_like(scenario_drawdowns)
        )
        cf_trace = torch.where(vp2, cf_trace, torch.zeros_like(cf_trace))

        part_out = dict(
            e_cf=e_cf.to(dtype=orig_dtype),
            p_flip=p_flip.to(dtype=orig_dtype),
            worst_pnl=worst_pnl.to(dtype=orig_dtype),
            cf_trace=cf_trace.to(dtype=orig_dtype),
            scenario_drawdowns=scenario_drawdowns.to(dtype=orig_dtype),
            alpha_sys=alpha_sys_eff.to(dtype=orig_dtype),
            r_sys=r_sys_eff.to(dtype=orig_dtype),
        )
        single_p = valid_p.all() & (p_safe == p_safe[:1]).all()
        a_s = torch.where(valid_p, alpha_1d, torch.zeros_like(alpha_1d))
        v_s = torch.where(valid_p, vol_1d, torch.full_like(vol_1d, 0.02))
        ctx_s = (
            torch.where(vp2, high_snr_context, torch.zeros_like(high_snr_context))
            if (
                high_snr_context is not None
                and high_snr_context.ndim == 2
                and int(high_snr_context.shape[0]) == n_assets
            )
            else high_snr_context
        )
        exp_s = (
            torch.where(vp2, exposures, torch.zeros_like(exposures))
            if (
                exposures is not None
                and exposures.ndim == 2
                and int(exposures.shape[0]) == n_assets
            )
            else exposures
        )
        rmt_s = (
            torch.where(vp2, rmt_loadings, torch.zeros_like(rmt_loadings))
            if (
                rmt_loadings is not None
                and rmt_loadings.ndim == 2
                and int(rmt_loadings.shape[0]) == n_assets
            )
            else rmt_loadings
        )
        w_s = (
            torch.where(
                valid_p,
                w_opt.reshape(n_assets),
                torch.zeros((n_assets,), device=device, dtype=w_opt.dtype),
            )
            if w_opt is not None
            else None
        )
        q_s = (
            torch.where(
                valid_p.view(n_assets, *([1] * (quantiles.ndim - 1))),
                quantiles,
                torch.zeros_like(quantiles),
            )
            if (
                quantiles is not None
                and quantiles.ndim >= 2
                and int(quantiles.shape[0]) == n_assets
            )
            else quantiles
        )
        conf_s = (
            torch.where(
                valid_p,
                conflict.reshape(n_assets),
                torch.zeros((n_assets,), device=device, dtype=conflict.dtype),
            )
            if conflict is not None
            else None
        )
        single_out = cf_sim(
            a_s,
            v_s,
            high_snr_context=ctx_s,
            exposures=exp_s,
            rmt_loadings=rmt_s,
            w_opt=w_s,
            quantiles=q_s,
            conflict=conf_s,
            factor_cache=factor_cache,
            placebo_mode=placebo_mode,
        )
        return {k: torch.where(single_p, single_out[k], part_out[k]) for k in part_out}


_SHARED_XATTN_PROJ_NAMES: tuple[str, ...] = (
    "f_k",
    "f_v",
    "q1",
    "k1",
    "v1",
    "qm",
    "km",
    "vm",
    "q2",
    "k2",
    "v2",
    "out_proj",
)


class InducedFactorCrossAttention(nn.Module):
    """Atención transversal `O(N * R)` estrictamente invariante a `F` con QK-RMSNorm y gate 0.05."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_landmarks: int = 16,
        n_heads: int = 4,
        context_dim: int = 0,
        init_gate: float = 0.05,
        use_post_sdpa_gate: str = "off",
        use_loop_value_residual: bool = False,
        use_peri_ln: bool = False,
        _shared_qkv_source: InducedFactorCrossAttention | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim < 4:
            raise ValueError("hidden_dim debe ser >= 4")
        if n_landmarks < 2:
            raise ValueError("n_landmarks debe ser >= 2")
        if n_heads < 1 or hidden_dim % n_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) debe ser divisible por n_heads ({n_heads})"
            )
        if use_post_sdpa_gate not in ("off", "head_scalar", "elementwise"):
            raise ValueError(
                "use_post_sdpa_gate must be 'off', 'head_scalar', or 'elementwise'; "
                f"got {use_post_sdpa_gate!r}"
            )

        self.hidden_dim = int(hidden_dim)
        self.n_landmarks = int(n_landmarks)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.context_dim = int(context_dim)
        self.use_post_sdpa_gate = str(use_post_sdpa_gate)
        self.use_loop_value_residual = bool(use_loop_value_residual)
        self.use_peri_ln = bool(use_peri_ln)

        self.in_norm = _RMSNorm(self.hidden_dim)
        self.landmarks = nn.Parameter(
            torch.randn(self.n_landmarks, self.hidden_dim) / math.sqrt(float(self.hidden_dim))
        )
        self.regime_to_land = (
            nn.Linear(self.context_dim, self.hidden_dim) if self.context_dim > 0 else None
        )

        # Heavy Q/K/V/Out projections: truly SHARED (`data_ptr()` identical, +0 B QKV VRAM!) when
        # `_shared_qkv_source` is supplied by `enable_expert_tied_block_loop()` (ETBLOM-01).
        src = _shared_qkv_source
        # Fase 0 (F-invariante): landmarks aprendidos atienden tokens factoriales `B_n^T @ h / N`
        self.f_k = (
            src.f_k if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.f_v = (
            src.f_v if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.qf_norm = _RMSNorm(self.head_dim)
        self.kf_norm = _RMSNorm(self.head_dim)

        # Fase 1: Asset -> Landmark Gather O(N * R * D)
        self.q1 = (
            src.q1 if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.k1 = (
            src.k1 if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.v1 = (
            src.v1 if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.q1_norm = _RMSNorm(self.head_dim)
        self.k1_norm = _RMSNorm(self.head_dim)

        # Fase 2: Landmark <-> Landmark Reasoning O(R^2 * D)
        self.norm_m = _RMSNorm(self.hidden_dim)
        self.qm = (
            src.qm if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.km = (
            src.km if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.vm = (
            src.vm if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.qm_norm = _RMSNorm(self.head_dim)
        self.km_norm = _RMSNorm(self.head_dim)

        # Fase 3: Landmark -> Asset Broadcast O(N * R * D)
        self.norm_b = _RMSNorm(self.hidden_dim)
        self.q2 = (
            src.q2 if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.k2 = (
            src.k2 if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.v2 = (
            src.v2 if src is not None else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.q2_norm = _RMSNorm(self.head_dim)
        self.k2_norm = _RMSNorm(self.head_dim)
        self.out_proj = (
            src.out_proj
            if src is not None
            else nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )

        # Compuerta `single_zero_v1` (`0.05`): casi identidad al nacer con gradiente paso-0 vivo
        self.out_gate = nn.Parameter(torch.full((), float(init_gate), dtype=torch.float32))
        # U-08: Opt-in post-SDPA Gated Attention (Qiu et al., NeurIPS 2025, arXiv:2505.06708)
        # Single-Zero W_theta = 0 => 1 + (2*sigmoid(0) - 1) == 1.000000 exact identity at init!
        if self.use_post_sdpa_gate == "head_scalar":
            self.post_sdpa_gate_proj: nn.Linear | None = nn.Linear(
                self.hidden_dim, self.n_heads, bias=False
            )
            nn.init.zeros_(self.post_sdpa_gate_proj.weight)
        elif self.use_post_sdpa_gate == "elementwise":
            self.post_sdpa_gate_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            nn.init.zeros_(self.post_sdpa_gate_proj.weight)
        else:
            self.post_sdpa_gate_proj = None
        # U-08: Opt-in ResFormer first-loop value residual (Zhou et al., arXiv:2410.17897)
        if self.use_loop_value_residual:
            self.v_res_logit: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.n_heads, dtype=torch.float32)
            )
        else:
            self.register_parameter("v_res_logit", None)
        # U-11: Opt-in Peri-LN post-sublayer RMSNorm (Kim et al., arXiv:2502.02732)
        self.post_norm: _RMSNorm | None = _RMSNorm(self.hidden_dim) if self.use_peri_ln else None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [L, D] -> [1, H, L, d_h]
        return x.view(1, x.shape[0], self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [1, H, L, d_h] -> [L, D]
        return x.transpose(1, 2).contiguous().view(x.shape[2], self.hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        *,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        factor_mat: torch.Tensor | None = None,
        step_emb: torch.Tensor | None = None,
        regime_vec: torch.Tensor | None = None,
        v0_cache: torch.Tensor | None = None,
        return_v_cache: bool = False,
        compute_entropy: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Ejecuta atención transversal `O(N * R)` invariante a `F` y equivariante en activos."""
        n_assets = h.shape[0]
        device, dtype = h.device, h.dtype
        h_n = self.in_norm(h)

        # Consultas landmark aprendidas moduladas por `(step_emb, regime_vec)`
        q_land = self.landmarks.to(device=device, dtype=dtype)
        if step_emb is not None:
            q_land = q_land + step_emb.to(device=device, dtype=dtype).unsqueeze(0)
        if self.regime_to_land is not None and regime_vec is not None:
            rv = regime_vec.to(device=device, dtype=dtype)
            if rv.ndim == 2:
                if rv.shape[0] > 0:
                    reg = torch.where((rv == rv[0:1]).all(), rv[0], rv.mean(dim=0))
                else:
                    reg = rv.mean(dim=0)
            else:
                reg = rv.reshape(-1)
            q_land = q_land + self.regime_to_land(reg).unsqueeze(0)

        # Fase 0 (F-invariante): tokens factoriales `B_n^T @ h / max(N, 1)` -> `[M, D]`
        f_mat = (
            factor_mat
            if factor_mat is not None
            else _standardize_factor_concat(
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                n_assets=n_assets,
                device=device,
                dtype=dtype,
            )
        )
        if f_mat is not None and f_mat.shape[-1] > 0:
            f_tok = (f_mat.to(device=device, dtype=dtype).T @ h_n) / max(n_assets, 1)  # [M, D]
            qf = self.qf_norm(self._split_heads(q_land))
            kf = self.kf_norm(self._split_heads(self.f_k(f_tok)))
            vf = self._split_heads(self.f_v(f_tok))
            land_seed = q_land + self._merge_heads(F.scaled_dot_product_attention(qf, kf, vf))
        else:
            land_seed = q_land

        # Fase 1: Asset -> Landmark Gather
        q1 = self.q1_norm(self._split_heads(self.q1(land_seed)))
        k1 = self.k1_norm(self._split_heads(self.k1(h_n)))
        v1 = self._split_heads(self.v1(h_n))
        land = land_seed + self._merge_heads(F.scaled_dot_product_attention(q1, k1, v1))

        # Fase 2: Landmark <-> Landmark Reasoning (O(R^2 * D))
        land_m = self.norm_m(land)
        qm = self.qm_norm(self._split_heads(self.qm(land_m)))
        km = self.km_norm(self._split_heads(self.km(land_m)))
        vm = self._split_heads(self.vm(land_m))
        land_tilde = land + self._merge_heads(F.scaled_dot_product_attention(qm, km, vm))

        # Fase 3: Landmark -> Asset Broadcast (O(N * R * D))
        land_b = self.norm_b(land_tilde)
        q2 = self.q2_norm(self._split_heads(self.q2(h_n)))
        k2 = self.k2_norm(self._split_heads(self.k2(land_b)))
        v2_raw = self._split_heads(self.v2(land_b))
        v2 = v2_raw
        if self.use_loop_value_residual and self.v_res_logit is not None and v0_cache is not None:
            lam_v = torch.tanh(self.v_res_logit.to(device=device, dtype=dtype)).view(
                1, self.n_heads, 1, 1
            )
            v2 = (1.0 - lam_v) * v2_raw + lam_v * v0_cache.to(device=device, dtype=dtype)
        sdpa_scale = (8.0 / float(self.head_dim)) if self.head_dim > 64 else None
        bcast_h = F.scaled_dot_product_attention(q2, k2, v2, scale=sdpa_scale)
        if self.post_sdpa_gate_proj is not None:
            g_raw = self.post_sdpa_gate_proj(h_n)
            if self.use_post_sdpa_gate == "head_scalar":
                g_mul = (
                    (2.0 * torch.sigmoid(g_raw)).transpose(0, 1).view(1, self.n_heads, n_assets, 1)
                )
            else:
                g_mul = 2.0 * torch.sigmoid(self._split_heads(g_raw))
            bcast_h = bcast_h * g_mul
        bcast = self._merge_heads(bcast_h)
        delta = self.out_proj(bcast)
        if self.post_norm is not None:
            delta = self.post_norm(delta)

        # Entropía de atención landmark en dispositivo (O(N * R), 0 host-syncs)
        if compute_entropy:
            with torch.no_grad():
                inv_s = (
                    (8.0 / float(self.head_dim))
                    if self.head_dim > 64
                    else (1.0 / math.sqrt(float(self.head_dim)))
                )
                logits_b = torch.matmul(q2.float(), k2.float().transpose(-1, -2)) * inv_s
                p_b = torch.softmax(logits_b, dim=-1)
                ent = -(p_b * torch.log(p_b.clamp_min(1e-8))).sum(dim=-1).mean().to(dtype=dtype)
        else:
            ent = torch.zeros((), device=device, dtype=dtype)

        out = h + self.out_gate.to(device=device, dtype=dtype) * delta
        diag_out: dict[str, torch.Tensor] = dict(landmark_attn_entropy=ent)
        if return_v_cache:
            diag_out["v2_cache"] = v2_raw
        return out, diag_out


class _WeightTiedContractiveIntegrator(nn.Module):
    """Integrador contractivo weight-tied con `_SpectralLinear` puro (0 mutación en `forward`)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        lipschitz_bound: float = 0.90,
        loop_integrator_kind: str = "banach_tanh",
    ) -> None:
        super().__init__()
        if loop_integrator_kind not in ("banach_tanh", "symplectic_peri"):
            raise ValueError(
                "loop_integrator_kind must be 'banach_tanh' or 'symplectic_peri'; "
                f"got {loop_integrator_kind!r}"
            )
        self.hidden_dim = int(hidden_dim)
        self.lipschitz_bound = float(lipschitz_bound)
        self.loop_integrator_kind = str(loop_integrator_kind)
        self.sn_x0 = _SpectralLinear(self.hidden_dim, self.hidden_dim)
        self.sn_h = _SpectralLinear(self.hidden_dim, self.hidden_dim)
        self.sn_fb = _SpectralLinear(self.hidden_dim, self.hidden_dim)
        self.sn_out = _SpectralLinear(self.hidden_dim, self.hidden_dim)
        self.beta_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        if self.loop_integrator_kind == "symplectic_peri":
            self.peri_pre: _RMSNorm | None = _RMSNorm(self.hidden_dim)
            self.peri_post: _RMSNorm | None = _RMSNorm(self.hidden_dim)
            self.symp_out: nn.Linear | None = nn.Linear(
                self.hidden_dim, self.hidden_dim, bias=False
            )
            nn.init.zeros_(self.symp_out.weight)
        else:
            self.peri_pre = None
            self.peri_post = None
            self.symp_out = None

    @torch.no_grad()
    def update_spectral_buffers(self, *, n_iters: int | None = None) -> None:
        """Actualiza buffers espectrales `u`/`v` tras `optimizer.step()`."""
        for layer in (self.sn_x0, self.sn_h, self.sn_fb, self.sn_out):
            layer.update_spectral_buffers(n_iters=n_iters)

    def compute_spectral_weights(self, *, update_buffers: bool = False) -> tuple[torch.Tensor, ...]:
        """Iza los 4 pesos espectralmente normalizados UNA vez por sesión."""
        return (
            self.sn_x0.normalized_weight(update_buffers=update_buffers),
            self.sn_h.normalized_weight(update_buffers=update_buffers),
            self.sn_fb.normalized_weight(update_buffers=update_buffers),
            self.sn_out.normalized_weight(update_buffers=update_buffers),
        )

    def lipschitz_upper_bound(self) -> torch.Tensor:
        """Cota superior certificada `||d z_cand / d z||_2 < lipschitz_bound < 1` (0-D)."""
        beta = 0.15 + 0.45 * torch.sigmoid(self.beta_logit)
        return self.lipschitz_bound * (1.0 - beta * (1.0 - 1.0 / math.sqrt(3.0)))

    def forward(
        self,
        x0: torch.Tensor,
        z: torch.Tensor,
        h_moe: torch.Tensor,
        fb: torch.Tensor,
        *,
        cached_weights: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Paso contractivo de Banach con conservación exacta de escala convexa (`sum = 1.0`)."""
        w_x0, w_h, w_fb, w_out = (
            self.compute_spectral_weights(update_buffers=False)
            if cached_weights is None
            else cached_weights
        )
        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        pre = (
            self.sn_x0(x0, cached_weight=w_x0)
            + self.sn_h(h_moe, cached_weight=w_h)
            + self.sn_fb(fb, cached_weight=w_fb)
        ) * inv_sqrt3
        if (
            self.loop_integrator_kind == "symplectic_peri"
            and self.peri_pre is not None
            and self.peri_post is not None
            and self.symp_out is not None
        ):
            # U-11: Non-saturating Stormer-Verlet Peri-LN symplectic shear with Single-Zero gate
            d_half = self.hidden_dim // 2
            q_s, p_s = z[..., :d_half], z[..., d_half : 2 * d_half]
            drive = self.peri_post(F.silu(self.peri_pre(pre)))
            d_q, d_p = drive[..., :d_half], drive[..., d_half : 2 * d_half]
            p_half = p_s + 0.5 * d_p
            q_next = q_s + d_q
            p_next = p_half + 0.5 * d_p
            z_symp = (
                torch.cat((q_next, p_next, z[..., 2 * d_half :]), dim=-1)
                if 2 * d_half < self.hidden_dim
                else torch.cat((q_next, p_next), dim=-1)
            )
            return z + self.symp_out(z_symp - z)
        delta = torch.tanh(self.sn_out(torch.tanh(pre), cached_weight=w_out)) * self.lipschitz_bound
        beta = (0.15 + 0.45 * torch.sigmoid(self.beta_logit)).to(device=z.device, dtype=z.dtype)
        l_b = self.lipschitz_bound
        return l_b * (1.0 - beta) * z + (1.0 - l_b) * (1.0 - beta) * x0 + beta * delta


class AdaptiveLoopHaltGate(nn.Module):
    """Compuerta humana de parada por activo guiada por `[E_struct, E_cf, E_conflict, E_epist]`."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        step_emb_dim: int = 16,
        gate_dim: int = 24,
        halt_threshold: float = 0.75,
        risk_slope: float = 2.0,
        monotonic_boost: float = 3.0,
    ) -> None:
        super().__init__()
        self.halt_threshold = float(halt_threshold)
        self.risk_slope = float(risk_slope)
        self.monotonic_boost = float(monotonic_boost)

        self.h_norm = _RMSNorm(hidden_dim)
        self.ctx_norm = nn.LayerNorm(context_dim)
        self.h_proj = nn.Linear(hidden_dim, gate_dim)
        self.meta_proj = nn.Linear(context_dim + step_emb_dim + 4, gate_dim)
        self.out_lin = nn.Linear(gate_dim, 1)
        # Inicialización pequeña: el sesgo físico (calma para / estrés re-itera) domina al inicio
        nn.init.normal_(self.out_lin.weight, std=0.02)
        nn.init.zeros_(self.out_lin.bias)

    def forward(
        self,
        z_k: torch.Tensor,
        ctx: torch.Tensor,
        step_emb: torch.Tensor,
        diag_4: torch.Tensor,
        risk_k: torch.Tensor,
        worsened: torch.Tensor,
    ) -> torch.Tensor:
        """Devuelve probabilidad condicional de parada `lambda_k [N]` en `(0, 1)`."""
        n_assets = z_k.shape[0]
        device, dtype = z_k.device, z_k.dtype
        step_exp = step_emb.to(device=device, dtype=dtype).unsqueeze(0).expand(n_assets, -1)
        meta = torch.cat(
            [
                _safe_layernorm_fp64(self.ctx_norm, ctx.to(device=device, dtype=dtype)),
                step_exp,
                diag_4.detach().to(device=device, dtype=dtype),
            ],
            dim=-1,
        )
        feat = F.silu(self.h_proj(_safe_layernorm_fp64(self.h_norm, z_k)) + self.meta_proj(meta))
        mlp_logit = self.out_lin(feat).squeeze(-1)
        risk_det = risk_k.detach().to(device=device, dtype=dtype)
        wors_det = worsened.detach().to(device=device, dtype=dtype).clamp_min(0.0)
        logit = (
            mlp_logit
            - self.risk_slope * (risk_det - self.halt_threshold)
            + self.monotonic_boost * wors_det
        )
        return torch.sigmoid(logit)


class LoopedCrossAssetTransformer(nn.Module):
    """Familia 3 v2: Looped Transformer weight-tied + ciclo Verify-Measure-Counterfactual-Retry."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        max_loops: int = 3,
        use_cross_asset_attn: bool = True,
        use_diff_xasset_attn: bool = False,
        diff_xasset_zero_lambda_control: bool = False,
        n_landmarks: int = 16,
        n_attn_heads: int | None = None,
        use_moe: bool = True,
        n_shared_experts: int = 2,
        n_routed_experts: int = 6,
        expert_mult: float = 1.5,
        moe_mode: str = "soft",
        ffn_mult: float = 2.0,
        lipschitz_bound: float = 0.90,
        use_counterfactual: bool = True,
        placebo_mode: bool = False,
        pos_cap: float = 0.05,
        halt_threshold: float = 0.75,
        monotonic_penalty: float = 5.0,
        use_fused_blackwell_kernels: bool = True,
        norm_kind: str = "layernorm",
        use_post_sdpa_gate: str = "off",
        use_loop_value_residual: bool = False,
        use_peri_ln: bool = False,
        use_decoupled_v3_balance: bool = False,
        loop_integrator_kind: str = "banach_tanh",
        expert_tied_block_loop: bool = False,
        use_f3_stress_abstention: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim < 8 or context_dim < 1:
            raise ValueError("hidden_dim >= 8 y context_dim >= 1 son obligatorios")
        if not (1 <= int(max_loops) <= MAX_LOOP_STEPS):
            raise ValueError(
                f"max_loops ({max_loops}) debe cumplir 1 <= max_loops <= {MAX_LOOP_STEPS}"
            )
        if not (0.1 <= float(lipschitz_bound) < 1.0):
            raise ValueError("lipschitz_bound debe pertenecer a [0.1, 1.0)")

        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.max_loops = int(max_loops)
        self.use_cross_asset_attn = bool(use_cross_asset_attn)
        self.use_diff_xasset_attn = bool(use_diff_xasset_attn)
        self.diff_xasset_zero_lambda_control = bool(diff_xasset_zero_lambda_control)
        self.use_moe = bool(use_moe)
        self.moe_mode = str(moe_mode)
        self.lipschitz_bound = float(lipschitz_bound)
        self.use_counterfactual = bool(use_counterfactual)
        self.placebo_mode = bool(placebo_mode)
        self.halt_threshold = float(halt_threshold)
        self.monotonic_penalty = float(monotonic_penalty)
        self.use_fused_blackwell_kernels = bool(use_fused_blackwell_kernels)
        self.norm_kind = str(norm_kind)
        self.use_post_sdpa_gate = str(use_post_sdpa_gate)
        self.use_loop_value_residual = bool(use_loop_value_residual)
        self.use_peri_ln = bool(use_peri_ln)
        self.use_decoupled_v3_balance = bool(use_decoupled_v3_balance)
        self.loop_integrator_kind = str(loop_integrator_kind)
        self.use_f3_stress_abstention = bool(use_f3_stress_abstention)

        # Compatibilidad de estado con `model.py:step_matured` (`layer_precision <= 1.0`)
        self.register_buffer("layer_precision", torch.ones(self.hidden_dim, dtype=torch.float32))

        # Embeddings de paso ligeros + AdaRMSNorm FiLM (añade ~0% params en K=3 vs K=1)
        self.step_emb_dim = 16
        self.step_embed = nn.Embedding(self.max_loops, self.step_emb_dim)
        self.step_emb_proj = nn.Linear(self.step_emb_dim, self.hidden_dim)
        self.step_film = nn.Linear(self.step_emb_dim, 2 * self.hidden_dim)
        nn.init.zeros_(self.step_film.weight)
        nn.init.zeros_(self.step_film.bias)

        # Inyección de entrada `x_0` (Huginn) + normalización de estado
        self.x0_inj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.inj_gate = nn.Parameter(torch.zeros(self.hidden_dim, dtype=torch.float32))
        self.u_norm: nn.Module = (
            _RMSNorm(self.hidden_dim)
            if self.norm_kind == "layernorm"
            else build_norm_layer(self.norm_kind, self.hidden_dim)  # type: ignore[arg-type]
        )
        # ET-BLoM opt-in: per-pass decoupled norms, cross-asset attention, and MoE gates while
        # sharing ONLY the heavy routed experts in `self.shared_moe` (exact 0-ULP no-op when OFF!)
        self.expert_tied_block_loop = bool(expert_tied_block_loop)
        self.step_u_norms: nn.ModuleList | None = None
        self.step_xasset_attns: nn.ModuleList | None = None
        self.step_moe_in_norms: nn.ModuleList | None = None
        self.step_moe_mix_gates: nn.ParameterList | None = None

        # Proyección de realimentación `[cf_trace (10), err_feedback (8)] -> D`
        fb_in_dim = CF_TRACE_DIM + 8
        fb_mid = max(16, min(64, self.hidden_dim // 2))
        self.feedback_proj = nn.Sequential(
            nn.LayerNorm(fb_in_dim),
            nn.Linear(fb_in_dim, fb_mid),
            nn.SiLU(),
            nn.Linear(fb_mid, self.hidden_dim),
        )
        self.feedback_gate = nn.Parameter(torch.full((), 0.25, dtype=torch.float32))

        # 1 sola atención transversal weight-tied `O(N * R)` invariante a `F` (F3 opt-in DiffAttn!)
        self.cross_asset_attn: InducedFactorCrossAttention | DiffInducedFactorCrossAttention | None
        if self.use_cross_asset_attn:
            if self.use_diff_xasset_attn:
                resolved_heads = (
                    int(n_attn_heads)
                    if n_attn_heads is not None
                    else (4 if self.hidden_dim % 8 == 0 else (2 if self.hidden_dim % 4 == 0 else 1))
                )
                self.cross_asset_attn = DiffInducedFactorCrossAttention(
                    self.hidden_dim,
                    n_landmarks=n_landmarks,
                    n_heads=resolved_heads,
                    context_dim=self.context_dim,
                    init_gate=0.05,
                    zero_lambda_control=self.diff_xasset_zero_lambda_control,
                )
            else:
                resolved_heads = (
                    int(n_attn_heads)
                    if n_attn_heads is not None
                    else (4 if self.hidden_dim % 4 == 0 else (2 if self.hidden_dim % 2 == 0 else 1))
                )
                self.cross_asset_attn = InducedFactorCrossAttention(
                    self.hidden_dim,
                    n_landmarks=n_landmarks,
                    n_heads=resolved_heads,
                    context_dim=self.context_dim,
                    init_gate=0.05,
                    use_post_sdpa_gate=self.use_post_sdpa_gate,
                    use_loop_value_residual=self.use_loop_value_residual,
                    use_peri_ln=self.use_peri_ln,
                )
        else:
            self.cross_asset_attn = None

        # 1 solo banco MoE weight-tied con routers LOOM ligeros por paso `R^(k)`
        route_ctx_dim = self.context_dim + 4
        if self.use_moe:
            self.shared_moe: HighSNRMoELayer | None = HighSNRMoELayer(
                self.hidden_dim,
                route_ctx_dim,
                n_shared_experts=n_shared_experts,
                n_routed_experts=n_routed_experts,
                expert_mult=expert_mult,
                mode=moe_mode,
                use_fused_blackwell_kernels=self.use_fused_blackwell_kernels,
                build_default_router=False,
                use_decoupled_v3_balance=self.use_decoupled_v3_balance,
            )
            self.step_routers = nn.ModuleList(
                [_StepLOOMRouter(route_ctx_dim, n_routed_experts) for _ in range(self.max_loops)]
            )
            self.shared_ffn: nn.Module | None = None
        else:
            d_ff_dense = max(8, int(round(self.hidden_dim * ffn_mult)))
            self.shared_moe = None
            self.step_routers = nn.ModuleList()
            ffn_norm: nn.Module = (
                nn.LayerNorm(self.hidden_dim)
                if self.norm_kind == "layernorm"
                else build_norm_layer(self.norm_kind, self.hidden_dim)  # type: ignore[arg-type]
            )
            self.shared_ffn = nn.Sequential(
                ffn_norm,
                nn.Linear(self.hidden_dim, d_ff_dense),
                nn.SiLU(),
                nn.Linear(d_ff_dense, self.hidden_dim),
            )

        # 1 solo integrador contractivo weight-tied con `_SpectralLinear` puro
        self.contractive_integrator = _WeightTiedContractiveIntegrator(
            self.hidden_dim,
            lipschitz_bound=self.lipschitz_bound,
            loop_integrator_kind=self.loop_integrator_kind,
        )

        # Simulador contrafactual compartido (0 parámetros) + compuerta humana de parada por activo
        self.cf_sim = CounterfactualStressSimulator(pos_cap=pos_cap, placebo_mode=self.placebo_mode)
        # Component 2B: Toggleable 129-param row-wise 2-pass stress abstention head (0-ULP OFF!)
        if self.use_f3_stress_abstention:
            _ab_l1 = nn.Linear(6, 16)
            _ab_l2 = nn.Linear(16, 1)
            nn.init.constant_(_ab_l2.bias, 2.2)
            self.stress_abstain_head: nn.Sequential | None = nn.Sequential(
                _ab_l1, nn.SiLU(), _ab_l2
            )
        else:
            self.stress_abstain_head = None
        self.halt_gate = AdaptiveLoopHaltGate(
            self.hidden_dim,
            self.context_dim,
            step_emb_dim=self.step_emb_dim,
            gate_dim=24,
            halt_threshold=self.halt_threshold,
        )
        self.register_load_state_dict_post_hook(self._retie_etblom_after_load)
        if self.expert_tied_block_loop:
            self.enable_expert_tied_block_loop()

    @staticmethod
    def _clone_norm_lightweight(
        src_norm: nn.Module, *, norm_kind: str, hidden_dim: int, device: torch.device
    ) -> nn.Module:
        """Construct an independent per-pass norm module without `copy.deepcopy`."""
        if isinstance(src_norm, _RMSNorm):
            dst: nn.Module = _RMSNorm(hidden_dim, eps=float(src_norm.eps))
        elif isinstance(src_norm, nn.LayerNorm):
            dst = nn.LayerNorm(
                src_norm.normalized_shape,
                eps=float(src_norm.eps),
                elementwise_affine=bool(src_norm.elementwise_affine),
            )
        else:
            dst = build_norm_layer(norm_kind, hidden_dim)  # type: ignore[arg-type]
        dst = dst.to(device=device)
        with torch.no_grad():
            dst.load_state_dict(
                {k: v.detach().to(device=device) for k, v in src_norm.state_dict().items()},
                strict=True,
            )
        return dst

    @staticmethod
    def _build_shared_qkv_pass_xattn(
        base_attn: InducedFactorCrossAttention | DiffInducedFactorCrossAttention,
        *,
        device: torch.device,
    ) -> InducedFactorCrossAttention | DiffInducedFactorCrossAttention:
        """Build a per-pass cross-asset attention sharing heavy QKV/Out `data_ptr()` (ETBLOM-01).

        Zero `copy.deepcopy`: per-pass lightweight controls (norms, landmarks, gates, diff-lambda
        ops) are freshly allocated and copied from `base_attn`, while all 12 heavy `[D, D]` linear
        projections (`f_k, f_v, q1, k1, v1, qm, km, vm, q2, k2, v2, out_proj`) reference the exact
        same `nn.Linear` submodules owned by `base_attn` (`+0 B` QKV VRAM, deduplicated params,
        summed multi-pass gradients, and `assign=True` load-safe tying!).
        """
        if isinstance(base_attn, InducedFactorCrossAttention):
            pass_attn: InducedFactorCrossAttention | DiffInducedFactorCrossAttention = (
                InducedFactorCrossAttention(
                    base_attn.hidden_dim,
                    n_landmarks=base_attn.n_landmarks,
                    n_heads=base_attn.n_heads,
                    context_dim=base_attn.context_dim,
                    init_gate=0.05,
                    use_post_sdpa_gate=base_attn.use_post_sdpa_gate,
                    use_loop_value_residual=base_attn.use_loop_value_residual,
                    use_peri_ln=base_attn.use_peri_ln,
                    _shared_qkv_source=base_attn,
                ).to(device=device)
            )
            ctrl_submodules = (
                "in_norm",
                "regime_to_land",
                "qf_norm",
                "kf_norm",
                "q1_norm",
                "k1_norm",
                "norm_m",
                "qm_norm",
                "km_norm",
                "norm_b",
                "q2_norm",
                "k2_norm",
                "post_sdpa_gate_proj",
                "post_norm",
            )
        elif isinstance(base_attn, DiffInducedFactorCrossAttention):
            pass_attn = DiffInducedFactorCrossAttention(
                base_attn.hidden_dim,
                n_landmarks=base_attn.n_landmarks,
                n_heads=base_attn.n_heads,
                context_dim=base_attn.context_dim,
                init_gate=0.05,
                lambda_init=base_attn.lambda_init,
                softcap=base_attn.softcap,
                zero_lambda_control=base_attn.zero_lambda_control,
            ).to(device=device)
            ctrl_submodules = (
                "in_norm",
                "regime_to_land",
                "qf_norm",
                "kf_norm",
                "norm_m",
                "norm_b",
                "gather_attn",
                "mix_attn",
                "broadcast_attn",
            )
        else:
            raise TypeError(
                "Unsupported cross_asset_attn type for ET-BLoM QKV sharing: "
                f"{type(base_attn).__name__}"
            )

        # Bind shared `nn.Linear` module instances AFTER `.to(device)` -> identical `data_ptr()`!
        for proj_name in _SHARED_XATTN_PROJ_NAMES:
            setattr(pass_attn, proj_name, getattr(base_attn, proj_name))

        with torch.no_grad():
            pass_attn.landmarks.copy_(base_attn.landmarks.detach().to(device=device))
            pass_attn.out_gate.copy_(base_attn.out_gate.detach().to(device=device))
            if (
                isinstance(pass_attn, InducedFactorCrossAttention)
                and isinstance(base_attn, InducedFactorCrossAttention)
                and pass_attn.v_res_logit is not None
                and base_attn.v_res_logit is not None
            ):
                pass_attn.v_res_logit.copy_(base_attn.v_res_logit.detach().to(device=device))
            for sub_name in ctrl_submodules:
                src_sub = getattr(base_attn, sub_name, None)
                dst_sub = getattr(pass_attn, sub_name, None)
                if isinstance(src_sub, nn.Module) and isinstance(dst_sub, nn.Module):
                    dst_sub.load_state_dict(
                        {k: v.detach().to(device=device) for k, v in src_sub.state_dict().items()},
                        strict=True,
                    )
        return pass_attn

    @staticmethod
    def _retie_etblom_after_load(module: nn.Module, incompatible_keys: object) -> None:
        """Preserve shared QKV and pass-0 tying after `load_state_dict(..., assign=True)`."""
        _ = incompatible_keys
        if not isinstance(module, LoopedCrossAssetTransformer):
            return
        if module.step_u_norms is not None and len(module.step_u_norms) > 0:
            module.step_u_norms[0] = module.u_norm
        if module.cross_asset_attn is not None and module.step_xasset_attns is not None:
            for p_i in range(len(module.step_xasset_attns)):
                if p_i == 0:
                    module.step_xasset_attns[0] = module.cross_asset_attn
                else:
                    pass_attn = module.step_xasset_attns[p_i]
                    for proj_name in _SHARED_XATTN_PROJ_NAMES:
                        if hasattr(module.cross_asset_attn, proj_name):
                            setattr(
                                pass_attn,
                                proj_name,
                                getattr(module.cross_asset_attn, proj_name),
                            )
        if module.use_moe and isinstance(module.shared_moe, HighSNRMoELayer):
            if (
                module.step_moe_in_norms is not None
                and len(module.step_moe_in_norms) > 0
                and hasattr(module.shared_moe, "in_norm")
            ):
                module.step_moe_in_norms[0] = module.shared_moe.in_norm
            if (
                module.step_moe_mix_gates is not None
                and len(module.step_moe_mix_gates) > 0
                and hasattr(module.shared_moe, "mix_gate")
            ):
                module.step_moe_mix_gates[0] = module.shared_moe.mix_gate

    def enable_expert_tied_block_loop(self) -> None:
        """Activate ET-BLoM decoupled norms/controls while truly sharing QKV & MoE experts."""
        dev = self.step_embed.weight.device
        self.expert_tied_block_loop = True
        if self.step_u_norms is None:
            self.step_u_norms = nn.ModuleList(
                [
                    self.u_norm
                    if p_i == 0
                    else self._clone_norm_lightweight(
                        self.u_norm,
                        norm_kind=self.norm_kind,
                        hidden_dim=self.hidden_dim,
                        device=dev,
                    )
                    for p_i in range(self.max_loops)
                ]
            )
        if self.cross_asset_attn is not None and self.step_xasset_attns is None:
            self.step_xasset_attns = nn.ModuleList(
                [
                    self.cross_asset_attn
                    if p_i == 0
                    else self._build_shared_qkv_pass_xattn(self.cross_asset_attn, device=dev)
                    for p_i in range(self.max_loops)
                ]
            )
        if self.use_moe and isinstance(self.shared_moe, HighSNRMoELayer):
            if self.step_moe_in_norms is None and hasattr(self.shared_moe, "in_norm"):
                self.step_moe_in_norms = nn.ModuleList(
                    [
                        self.shared_moe.in_norm
                        if p_i == 0
                        else self._clone_norm_lightweight(
                            self.shared_moe.in_norm,
                            norm_kind=self.norm_kind,
                            hidden_dim=self.hidden_dim,
                            device=dev,
                        )
                        for p_i in range(self.max_loops)
                    ]
                )
            if self.step_moe_mix_gates is None and hasattr(self.shared_moe, "mix_gate"):
                self.step_moe_mix_gates = nn.ParameterList(
                    [
                        self.shared_moe.mix_gate
                        if p_i == 0
                        else nn.Parameter(self.shared_moe.mix_gate.detach().clone().to(device=dev))
                        for p_i in range(self.max_loops)
                    ]
                )

    @property
    def step_blocks(self) -> nn.ModuleList:
        """Alias compatible con `model.py:step_matured` para actualizar sesgos Aux-Loss-Free."""
        return self.step_routers

    @torch.no_grad()
    def update_spectral_buffers(self, *, n_iters: int | None = None) -> None:
        """Hook post-step explícito: actualiza buffers `_SpectralLinear` fuera de `forward()`."""
        self.contractive_integrator.update_spectral_buffers(n_iters=n_iters)

    def register_spectral_post_step_hook(
        self, optimizer: torch.optim.Optimizer
    ) -> torch.utils.hooks.RemovableHandle:
        """Registra un hook post-step en `optimizer` para actualizar `_SpectralLinear`."""

        def _hook(_opt: torch.optim.Optimizer, _args: object, _kwargs: object) -> None:
            self.update_spectral_buffers()

        return optimizer.register_step_post_hook(_hook)

    @torch.no_grad()
    def update_balance_biases(
        self,
        expert_loads_list: list[torch.Tensor],
        *,
        lr: float = 0.05,
    ) -> None:
        """Actualiza sesgos Aux-Loss-Free de cada router `R^(k)` solo en `train()`."""
        if not self.training:
            return
        for router_k, loads_k in zip(self.step_routers, expert_loads_list, strict=False):
            router_k.update_balance_bias(loads_k, lr=lr)

    @staticmethod
    def _measure_step(
        pred: dict[str, torch.Tensor],
        *,
        verifier: FinancialEnergyVerifier,
        cf_sim: CounterfactualStressSimulator,
        use_counterfactual: bool,
        eff_placebo: bool,
        ctx: torch.Tensor,
        exposures: torch.Tensor | None,
        rmt_loadings: torch.Tensor | None,
        ood_cur: torch.Tensor,
        horizon_mask: torch.Tensor | None,
        conflict_cur: torch.Tensor,
        w_opt: torch.Tensor | None,
        cf_cache: dict[str, torch.Tensor | None] | None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Verifica `E_struct`, `E_cf`/`cf_trace`, `E_conflict`, `E_epist` y riesgo compuesto."""
        n_assets = pred["alpha"].shape[0]
        device, dtype = pred["alpha"].device, pred["alpha"].dtype

        valid_p: torch.Tensor | None = None
        if fm8_partition_ids is not None:
            from .granular_heads import _prepare_fm8_buckets

            _, valid_p, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            en_k = verifier(
                pred,
                exposures=exposures,
                ood_energy=ood_cur,
                horizon_mask=horizon_mask,
                fm8_partition_ids=fm8_partition_ids,
            )
        else:
            en_k = verifier(
                pred,
                exposures=exposures,
                ood_energy=ood_cur,
                horizon_mask=horizon_mask,
            )
        e_struct = en_k["per_asset"]

        if use_counterfactual:
            cf_out = _run_cf_sim_fm8(
                cf_sim,
                pred["alpha"][:, 0],
                pred["vol_pred"][:, 0],
                high_snr_context=ctx,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                w_opt=w_opt,
                quantiles=pred.get("quantiles"),
                conflict=conflict_cur,
                factor_cache=cf_cache,
                placebo_mode=eff_placebo,
                fm8_partition_ids=fm8_partition_ids,
            )
            e_cf = cf_out["e_cf"]
            cf_trace = cf_out["cf_trace"]
            p_flip = cf_out["p_flip"]
            scen_dd = cf_out["scenario_drawdowns"]
        else:
            e_cf = torch.zeros(n_assets, device=device, dtype=dtype)
            cf_trace = torch.zeros((n_assets, CF_TRACE_DIM), device=device, dtype=dtype)
            p_flip = torch.zeros(n_assets, device=device, dtype=dtype)
            scen_dd = torch.zeros((n_assets, 5), device=device, dtype=dtype)

        ret0 = pred["pred_return"][:, 0].detach().abs()
        vol0 = pred["vol_pred"][:, 0].detach().clamp_min(1e-4)
        epist0 = pred["epistemic_error"][:, 0].clamp_min(0.0)
        e_epist = torch.log1p(epist0 / (ret0 + 0.25 * vol0 + 1e-4)) + 0.25 * torch.log1p(
            ood_cur.clamp_min(0.0)
        )

        e_struct_log = torch.log1p(e_struct.clamp_min(0.0))
        if valid_p is not None:
            z1 = torch.zeros(n_assets, device=device, dtype=dtype)
            e_epist = torch.where(valid_p, e_epist, z1)
            e_struct_log = torch.where(valid_p, e_struct_log, z1)
            conf_eff = torch.where(valid_p, conflict_cur, z1)
            risk = e_struct_log + e_cf + 0.5 * conf_eff + 0.5 * e_epist
            diag_4 = torch.stack([e_struct_log, e_cf, conf_eff, e_epist], dim=-1)
        else:
            risk = e_struct_log + e_cf + 0.5 * conflict_cur + 0.5 * e_epist
            diag_4 = torch.stack([e_struct_log, e_cf, conflict_cur, e_epist], dim=-1)
        return en_k, e_cf, cf_trace, p_flip, scen_dd, e_epist, risk, diag_4

    @staticmethod
    def _build_err_feedback(
        pred: dict[str, torch.Tensor],
        diag_4: torch.Tensor,
    ) -> torch.Tensor:
        """Resumen compacto 8D `[ret, alpha, vol, turn, log1p(E_struct), E_cf, E_conf, E_epist]`."""
        r0 = pred["pred_return"][:, 0:1]
        a0 = pred["alpha"][:, 0:1]
        v0 = pred["vol_pred"][:, 0:1].detach()
        tp0 = pred["turning_prob"][:, 0:1]
        return torch.cat([r0, a0, v0, tp0, diag_4], dim=-1)

    def forward(
        self,
        x0: torch.Tensor,
        context: torch.Tensor,
        *,
        head: nn.Module,
        verifier: FinancialEnergyVerifier,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        conflict: torch.Tensor | None = None,
        w_opt: torch.Tensor | None = None,
        regime_vec: torch.Tensor | None = None,
        placebo_context: torch.Tensor | None = None,
        placebo_mode: bool | None = None,
        enable_early_exit: bool | None = None,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Ejecuta `1..max_loops` pasos weight-tied con Verify-Measure-CF-Retry y cero syncs."""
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
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
            )

            assert_v15_strict_fp32_runtime(
                x0,
                context,
                exposures,
                rmt_loadings,
                ood_energy,
                conflict,
                w_opt,
                regime_vec,
                placebo_context,
                v15_factors,
                module=self,
            )
        early_exit = (not self.training) if enable_early_exit is None else bool(enable_early_exit)
        eff_placebo = self.placebo_mode if placebo_mode is None else bool(placebo_mode)
        n_assets = x0.shape[0]
        device, dtype = x0.device, x0.dtype

        fm8_native = getattr(v15_context, "fm8_partition_id", None)
        eff_v_nat: torch.Tensor | None = None
        if fm8_native is not None:
            from .granular_heads import _prepare_fm8_buckets

            _, eff_v_nat, _ = _prepare_fm8_buckets(fm8_native, n_assets, device)
            if isinstance(head, nn.Module):
                from .model import _FM8BoundHeadProxy

                if not isinstance(head, _FM8BoundHeadProxy):
                    head = _FM8BoundHeadProxy(head, fm8_native)

        ctx = torch.nan_to_num(
            context.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0
        )
        if fm8_native is not None:
            from .deep_cross_attention_sota import _reduce_regime_vec_1d

            reg_vec = _reduce_regime_vec_1d(
                regime_vec if regime_vec is not None else ctx,
                device=device,
                dtype=dtype,
                fm8_partition_id=fm8_native,
                n_assets=n_assets,
            )
        elif regime_vec is not None:
            _rv = regime_vec.to(device=device, dtype=dtype)
            reg_vec = _rv if _rv.ndim == 2 else _rv.reshape(-1)
        else:
            reg_vec = ctx.mean(dim=0)
        ood_cur = (
            torch.nan_to_num(
                ood_energy.detach().to(device=device, dtype=dtype).reshape(n_assets),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp_min(0.0)
            if ood_energy is not None
            else torch.zeros(n_assets, device=device, dtype=dtype)
        )
        conflict_cur = (
            torch.nan_to_num(
                conflict.detach().to(device=device, dtype=dtype).reshape(n_assets),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            if conflict is not None
            else torch.zeros(n_assets, device=device, dtype=dtype)
        )
        if eff_v_nat is not None:
            ev2_nat = eff_v_nat.unsqueeze(-1)
            x0 = torch.where(ev2_nat, x0, torch.zeros_like(x0))
            ctx = torch.where(ev2_nat, ctx, torch.zeros_like(ctx))
            ood_cur = torch.where(eff_v_nat, ood_cur, torch.zeros_like(ood_cur))
            conflict_cur = torch.where(eff_v_nat, conflict_cur, torch.zeros_like(conflict_cur))

        # Izado UNA vez por sesión: pesos espectrales, matriz factorial `F_mat` y cache CF FP32
        cached_spec_w = self.contractive_integrator.compute_spectral_weights(update_buffers=False)
        hoisted_f_mat = (
            _standardize_factor_concat(
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                n_assets=n_assets,
                device=device,
                dtype=dtype,
                fm8_partition_ids=fm8_native,
            )
            if self.use_cross_asset_attn
            else None
        )
        cf_cache = (
            _prepare_cf_factor_cache_fm8(
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                fm8_partition_ids=fm8_native,
                n_assets=n_assets,
                ridge=self.cf_sim.ridge,
                device=device,
                dtype=dtype,
            )
            if self.use_counterfactual
            else None
        )
        v15_diag: dict[str, object] | None = None
        if v15_active:
            # P1-P2A-8: when in-loop shared_moe executes apply_moe_regime_coupling on each step,
            # skip the redundant pre-loop MoE call and aggregate all per-step `v15_moe` aux losses!
            in_loop_moe = bool(
                self.use_moe
                and self.shared_moe is not None
                and getattr(self.shared_moe, "mode", None) != "uniform"
            )
            x0, v15_diag = v15_coupling(  # type: ignore[operator]
                x0, context=v15_context, skip_moe=in_loop_moe
            )
        if v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                apply_v15_optional_factor_bridge,
                extract_v15_fm8_partition_ids,
            )

            x0 = apply_v15_optional_factor_bridge(
                x0,
                v15_factor_bridge,
                v15_factors,
                factor_mask=v15_factor_mask,
                fm8_partition_ids=extract_v15_fm8_partition_ids(v15_context),
                preserve_phase_norm=False,
                strict_fp32=True,
            )
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            x0 = attach_v15_strict_fp32_backward_guard(x0)
        x0_inj_vec = torch.sigmoid(self.inj_gate.to(device=device, dtype=dtype)) * self.x0_inj(x0)

        z = x0
        h_acc = torch.zeros_like(x0)
        remaining = torch.ones(n_assets, device=device, dtype=dtype)
        expected_steps = torch.zeros(n_assets, device=device, dtype=dtype)
        active_mask = torch.ones(n_assets, device=device, dtype=torch.bool)
        cum_halt = torch.zeros(n_assets, device=device, dtype=dtype)

        prev_diag4 = torch.zeros((n_assets, 4), device=device, dtype=dtype)
        prev_cf_trace = torch.zeros((n_assets, CF_TRACE_DIM), device=device, dtype=dtype)
        prev_err_fb = torch.zeros((n_assets, 8), device=device, dtype=dtype)

        step_outputs: list[dict[str, torch.Tensor]] = []
        energy_traj: list[torch.Tensor] = []
        router_diags: list[dict[str, object]] = []
        router_probs_list: list[torch.Tensor] = []
        landmark_ents: list[torch.Tensor] = []
        diff_lambdas: list[torch.Tensor] = []
        halt_probs_list: list[torch.Tensor] = []
        accept_list: list[torch.Tensor] = []

        pred_k0: dict[str, torch.Tensor] | None = None
        best_risk: torch.Tensor | None = None
        best_pred: dict[str, torch.Tensor] | None = None
        best_energy: dict[str, torch.Tensor] | None = None
        best_z = z
        best_e_cf = torch.zeros(n_assets, device=device, dtype=dtype)
        best_p_flip = torch.zeros(n_assets, device=device, dtype=dtype)
        best_scen_dd = torch.zeros((n_assets, 5), device=device, dtype=dtype)
        e_cf_k0 = torch.zeros(n_assets, device=device, dtype=dtype)
        risk_k0_det = torch.zeros(n_assets, device=device, dtype=dtype)

        v0_attn_cache: torch.Tensor | None = None
        for k in range(self.max_loops):
            step_e_raw = self.step_embed.weight[k].to(device=device, dtype=dtype)
            step_e = self.step_emb_proj(step_e_raw)
            film_g, film_b = self.step_film(step_e_raw).chunk(2, dim=-1)

            if k == 0:
                fb_vec = torch.zeros_like(z)
            else:
                fb_in = torch.cat([prev_cf_trace, prev_err_fb], dim=-1)
                fb_vec = self.feedback_gate.to(device=device, dtype=dtype) * self.feedback_proj(
                    fb_in
                )

            # Inyección Huginn + AdaRMSNorm FiLM por paso (norma separada por paso en ET-BLoM!)
            eff_u_norm = (
                self.step_u_norms[k]
                if (self.step_u_norms is not None and k < len(self.step_u_norms))
                else self.u_norm
            )
            u_k = _safe_layernorm_fp64(eff_u_norm, z + x0_inj_vec + fb_vec)
            u_k = u_k * (1.0 + film_g.unsqueeze(0)) + film_b.unsqueeze(0) + step_e.unsqueeze(0)

            # Atención transversal O(N * R): separada por paso en ET-BLoM, weight-tied en legacy
            eff_xattn = (
                self.step_xasset_attns[k]
                if (self.step_xasset_attns is not None and k < len(self.step_xasset_attns))
                else self.cross_asset_attn
            )
            if eff_xattn is not None:
                if fm8_native is not None:
                    from .deep_cross_attention_sota import _run_xasset_attn_qkv

                    u_attn, attn_diag = _run_xasset_attn_qkv(
                        eff_xattn,
                        u_k,
                        u_k,
                        u_k,
                        factor_mat=hoisted_f_mat,
                        step_emb=step_e,
                        regime_vec=reg_vec,
                        fm8_partition_id=fm8_native,
                    )
                elif self.use_loop_value_residual and isinstance(
                    eff_xattn, InducedFactorCrossAttention
                ):
                    u_attn, attn_diag = eff_xattn(
                        u_k,
                        factor_mat=hoisted_f_mat,
                        step_emb=step_e,
                        regime_vec=reg_vec,
                        v0_cache=v0_attn_cache,
                        return_v_cache=(k == 0),
                    )
                    if k == 0 and "v2_cache" in attn_diag:
                        v0_attn_cache = attn_diag["v2_cache"]
                else:
                    u_attn, attn_diag = eff_xattn(
                        u_k,
                        factor_mat=hoisted_f_mat,
                        step_emb=step_e,
                        regime_vec=reg_vec,
                    )
                landmark_ents.append(attn_diag["landmark_attn_entropy"])
                if "diff_lambda_mean" in attn_diag:
                    diff_lambdas.append(attn_diag["diff_lambda_mean"])
            else:
                u_attn = u_k

            # MoE con expertos compartidos + router/norma/puerta independientes por paso en ET-BLoM
            if self.use_moe and self.shared_moe is not None:
                ctx_route = torch.cat([ctx, prev_diag4.detach()], dim=-1)
                step_r = self.step_routers[k]
                eff_moe_norm = (
                    self.step_moe_in_norms[k]
                    if (
                        isinstance(self.shared_moe, HighSNRMoELayer)
                        and self.step_moe_in_norms is not None
                        and k < len(self.step_moe_in_norms)
                    )
                    else None
                )
                eff_moe_gate = (
                    self.step_moe_mix_gates[k]
                    if (
                        isinstance(self.shared_moe, HighSNRMoELayer)
                        and self.step_moe_mix_gates is not None
                        and k < len(self.step_moe_mix_gates)
                    )
                    else None
                )
                moe_kw: dict[str, object] = dict(
                    placebo_context=placebo_context,
                    router_override=step_r.router,
                    ctx_norm_override=step_r.ctx_norm,
                    balance_bias_override=step_r.balance_bias,
                )
                if eff_moe_norm is not None:
                    moe_kw["in_norm_override"] = eff_moe_norm
                if eff_moe_gate is not None:
                    moe_kw["mix_gate_override"] = eff_moe_gate
                if v15_active:
                    moe_kw["v15_coupling"] = v15_coupling
                    moe_kw["v15_context"] = v15_context
                h_moe, r_diag = self.shared_moe(u_attn, ctx_route, **moe_kw)
                router_diags.append(r_diag)
                router_probs_list.append(r_diag["router_probs"].detach())  # type: ignore[union-attr]
            else:
                if not (self.shared_ffn is not None):
                    raise RuntimeError("Invariant violation: self.shared_ffn is not None")
                h_moe = u_attn + self.shared_ffn(u_attn)

            # Integración contractiva de Banach (cero mutación de buffers en `forward`)
            z_cand = self.contractive_integrator(x0, z, h_moe, fb_vec, cached_weights=cached_spec_w)
            if eff_v_nat is not None:
                z_cand = torch.where(eff_v_nat.unsqueeze(-1), z_cand, torch.zeros_like(z_cand))

            # Ciclo Verify -> Measure -> Counterfactual Stress-Test
            pred_cand = head(z_cand, exposures=exposures)
            if eff_v_nat is not None:
                pred_cand = _mask_pred_dict_fm8(pred_cand, eff_v_nat, n_assets)
            (
                en_cand,
                e_cf_cand,
                cf_trace_cand,
                p_flip_cand,
                scen_dd_cand,
                _,
                risk_cand,
                diag4_cand,
            ) = self._measure_step(
                pred_cand,
                verifier=verifier,
                cf_sim=self.cf_sim,
                use_counterfactual=self.use_counterfactual,
                eff_placebo=eff_placebo,
                ctx=ctx,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                ood_cur=ood_cur,
                horizon_mask=horizon_mask,
                conflict_cur=conflict_cur,
                w_opt=w_opt,
                cf_cache=cf_cache,
                fm8_partition_ids=fm8_native,
            )

            if k == 0:
                pred_k0 = pred_cand
                e_cf_k0 = e_cf_cand
                risk_k0_det = risk_cand.detach()
                best_risk = risk_k0_det
                worsened = torch.zeros_like(risk_cand)
                accept_k = torch.ones(n_assets, device=device, dtype=dtype)
                z_eff = z_cand
                pred_eff = pred_cand
                best_z = z_cand
                best_pred = pred_cand
                best_energy = en_cand
                best_e_cf = e_cf_cand
                best_p_flip = p_flip_cand
                best_scen_dd = scen_dd_cand
                eff_cf_trace = cf_trace_cand
                eff_diag4 = diag4_cand
                energy_traj.append(best_risk.mean())
            elif early_exit:
                if not (
                    best_risk is not None and best_pred is not None and best_energy is not None
                ):
                    raise RuntimeError(
                        "Invariant violation: best_risk is not None and best_pred is not None and "
                        "best_energy is not None"
                    )
                worsened = F.relu(risk_cand - best_risk)
                improved = risk_cand.detach() <= best_risk + 1e-6
                accept_bool = active_mask & improved
                accept_k = accept_bool.to(dtype=dtype)
                accept_list.append(accept_k)

                best_z = torch.where(accept_bool.unsqueeze(-1), z_cand, best_z)
                best_pred = _select_head_predictions(pred_cand, best_pred, accept_bool)
                per_asset_e = torch.where(
                    accept_bool, en_cand["per_asset"], best_energy["per_asset"]
                )
                any_acc = accept_bool.any()
                best_energy = dict(
                    total=per_asset_e.mean(),
                    per_asset=per_asset_e,
                    e_horizon=torch.where(any_acc, en_cand["e_horizon"], best_energy["e_horizon"]),
                    e_cdf_vol=torch.where(any_acc, en_cand["e_cdf_vol"], best_energy["e_cdf_vol"]),
                    e_cross_section=torch.where(
                        any_acc,
                        en_cand["e_cross_section"],
                        best_energy["e_cross_section"],
                    ),
                    e_ood=torch.where(any_acc, en_cand["e_ood"], best_energy["e_ood"]),
                )
                best_e_cf = torch.where(accept_bool, e_cf_cand, best_e_cf)
                best_p_flip = torch.where(accept_bool, p_flip_cand, best_p_flip)
                best_scen_dd = torch.where(accept_bool.unsqueeze(-1), scen_dd_cand, best_scen_dd)
                best_risk = torch.where(accept_bool, risk_cand.detach(), best_risk)

                z_eff = best_z
                pred_eff = best_pred
                eff_cf_trace = torch.where(accept_bool.unsqueeze(-1), cf_trace_cand, prev_cf_trace)
                eff_diag4 = torch.where(accept_bool.unsqueeze(-1), diag4_cand, prev_diag4)
                energy_traj.append(best_risk.mean())
            else:
                if not (best_risk is not None and best_pred is not None):
                    raise RuntimeError(
                        "Invariant violation: best_risk is not None and best_pred is not None"
                    )
                worsened = F.relu(risk_cand - best_risk)
                accept_k = torch.exp(-self.monotonic_penalty * worsened)
                accept_list.append(accept_k)
                a1 = accept_k.unsqueeze(-1)
                z_eff = a1 * z_cand + (1.0 - a1) * z
                pred_eff = _blend_head_predictions(pred_cand, best_pred, accept_k)
                if eff_v_nat is not None:
                    z_eff = torch.where(eff_v_nat.unsqueeze(-1), z_eff, torch.zeros_like(z_eff))
                    pred_eff = _mask_pred_dict_fm8(pred_eff, eff_v_nat, n_assets)
                best_pred = pred_eff
                best_z = z_eff
                best_energy = en_cand
                best_e_cf = accept_k * e_cf_cand + (1.0 - accept_k) * best_e_cf
                best_p_flip = accept_k * p_flip_cand + (1.0 - accept_k) * best_p_flip
                best_scen_dd = a1 * scen_dd_cand + (1.0 - a1) * best_scen_dd
                eff_cf_trace = a1 * cf_trace_cand + (1.0 - a1) * prev_cf_trace
                eff_diag4 = a1 * diag4_cand + (1.0 - a1) * prev_diag4
                best_risk = torch.minimum(best_risk, risk_cand.detach())
                energy_traj.append(risk_cand.detach().mean())

            # Compuerta adaptativa de parada por activo (`AdaptiveLoopHaltGate`)
            if k + 1 < self.max_loops:
                lambda_k = self.halt_gate(z_eff, ctx, step_e_raw, eff_diag4, risk_cand, worsened)
                p_k = remaining * lambda_k
                remaining = remaining * (1.0 - lambda_k)
            else:
                p_k = remaining
            if eff_v_nat is not None:
                p_k = torch.where(eff_v_nat, p_k, torch.zeros_like(p_k))
                remaining = torch.where(eff_v_nat, remaining, torch.zeros_like(remaining))

            h_acc = h_acc + p_k.unsqueeze(-1) * z_eff
            expected_steps = expected_steps + float(k + 1) * p_k
            halt_probs_list.append(p_k)
            if early_exit:
                cum_halt = cum_halt + p_k.detach()
                active_mask = active_mask & (cum_halt < 0.95)

            step_outputs.append(pred_eff)
            prev_diag4 = eff_diag4
            prev_cf_trace = eff_cf_trace
            prev_err_fb = self._build_err_feedback(pred_eff, eff_diag4)
            z = z_eff

        # Estado y predicción final (reutilizando `pred_eff`: `<= K + 1` llamadas totales a `head`)
        if not (best_pred is not None and best_energy is not None):
            raise RuntimeError(
                "Invariant violation: best_pred is not None and best_energy is not None"
            )
        if early_exit or self.max_loops == 1:
            final_hidden = (
                torch.where(eff_v_nat.unsqueeze(-1), best_z, torch.zeros_like(best_z))
                if eff_v_nat is not None
                else best_z
            )
            final_pred = (
                _mask_pred_dict_fm8(best_pred, eff_v_nat, n_assets)
                if eff_v_nat is not None
                else best_pred
            )
            final_energy = best_energy
        else:
            final_hidden = (
                torch.where(eff_v_nat.unsqueeze(-1), h_acc, torch.zeros_like(h_acc))
                if eff_v_nat is not None
                else h_acc
            )
            final_pred = head(final_hidden, exposures=exposures)
            if eff_v_nat is not None:
                final_pred = _mask_pred_dict_fm8(final_pred, eff_v_nat, n_assets)
            step_outputs[-1] = final_pred
            if fm8_native is not None:
                final_energy = verifier(
                    final_pred,
                    exposures=exposures,
                    ood_energy=ood_cur,
                    horizon_mask=horizon_mask,
                    fm8_partition_ids=fm8_native,
                )
            else:
                final_energy = verifier(
                    final_pred,
                    exposures=exposures,
                    ood_energy=ood_cur,
                    horizon_mask=horizon_mask,
                )

        # PonderNet KL con prior geométrico guiado por riesgo (calma -> k=1, estrés -> k=2..3)
        halting_dist = torch.stack(halt_probs_list, dim=-1)  # [N, K]
        calc_dtype = _stable_calc_dtype(dtype)
        hd_c = halting_dist.to(dtype=calc_dtype)
        p_prior = torch.sigmoid(
            -1.5 * (risk_k0_det.to(dtype=calc_dtype) - self.halt_threshold)
        ).clamp(0.15, 0.80)
        prior_cols: list[torch.Tensor] = []
        rem_p = torch.ones(n_assets, device=device, dtype=calc_dtype)
        for k_idx in range(self.max_loops):
            if k_idx + 1 < self.max_loops:
                pk_p = rem_p * p_prior
                rem_p = rem_p * (1.0 - p_prior)
            else:
                pk_p = rem_p
            prior_cols.append(pk_p.clamp_min(1e-6))
        prior_dist = torch.stack(prior_cols, dim=-1)
        prior_dist = prior_dist / prior_dist.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        ponder_kl_loss = (
            (hd_c * (torch.log(hd_c.clamp_min(1e-8)) - torch.log(prior_dist.clamp_min(1e-8))))
            .sum(dim=-1)
            .mean()
            .clamp_min(0.0)
            .to(dtype=dtype)
        )

        # Regularizador acotado anti-empeoramiento CF (jamás premia encoger |alpha| -> 0)
        cf_fragility_loss = F.relu(best_e_cf - e_cf_k0.detach()).mean().to(dtype=dtype)

        # Divergencia Jensen-Shannon entre routers de paso `R^(k)` vs `R^(0)` (0 syncs)
        z0 = torch.zeros((), device=device, dtype=dtype)
        one0 = torch.ones((), device=device, dtype=dtype)
        if len(router_probs_list) >= 2:
            p0_c = router_probs_list[0].to(dtype=calc_dtype)
            js_terms: list[torch.Tensor] = []
            for pk_r in router_probs_list[1:]:
                pk_c = pk_r.to(dtype=calc_dtype)
                m_c = (0.5 * (p0_c + pk_c)).clamp_min(1e-8)
                kl0 = (p0_c * (torch.log(p0_c.clamp_min(1e-8)) - torch.log(m_c))).sum(dim=-1)
                kl1 = (pk_c * (torch.log(pk_c.clamp_min(1e-8)) - torch.log(m_c))).sum(dim=-1)
                js_terms.append((0.5 * (kl0 + kl1)).mean())
            loop_step_router_js_div = torch.stack(js_terms).mean().to(dtype=dtype)
        else:
            loop_step_router_js_div = z0

        loop_k_used_mean = expected_steps.detach().mean().to(dtype=dtype)
        loop_halt_at_k1_pct = halting_dist[:, 0].detach().mean().to(dtype=dtype)
        cf_fragility_k0 = e_cf_k0.detach().mean().to(dtype=dtype)
        cf_fragility_final = best_e_cf.detach().mean().to(dtype=dtype)
        cf_sign_flip_rate_final = best_p_flip.detach().mean().to(dtype=dtype)
        cf_worst_dd_final = best_scen_dd.detach().max(dim=-1).values.mean().to(dtype=dtype)
        loop_monotonic_accept_rate = (
            torch.stack(accept_list, dim=0).detach().mean().to(dtype=dtype) if accept_list else one0
        )
        landmark_attn_entropy = (
            torch.stack(landmark_ents, dim=0).detach().mean().to(dtype=dtype)
            if landmark_ents
            else z0
        )

        last_router = router_diags[-1] if router_diags else None
        max_spec = self.contractive_integrator.lipschitz_upper_bound().to(
            device=device, dtype=dtype
        )

        diagnostics: dict[str, object] = dict(
            # Diagnósticos 0-D v2 sin host-syncs
            loop_k_used_mean=loop_k_used_mean,
            loop_halt_at_k1_pct=loop_halt_at_k1_pct,
            cf_fragility_k0=cf_fragility_k0,
            cf_fragility_final=cf_fragility_final,
            cf_sign_flip_rate_final=cf_sign_flip_rate_final,
            cf_worst_dd_final=cf_worst_dd_final,
            loop_monotonic_accept_rate=loop_monotonic_accept_rate,
            loop_step_router_js_div=loop_step_router_js_div,
            landmark_attn_entropy=landmark_attn_entropy,
            ponder_kl_loss=ponder_kl_loss,
            cf_fragility_loss=cf_fragility_loss,
            halting_distribution=halting_dist,
            expected_steps_per_asset=expected_steps,
            # Claves retrocompatibles con `PCTRMRecursiveLoop` y `model.py`
            k_used=loop_k_used_mean,
            energy_trajectory=energy_traj,
            delta_energy_neg_rate=loop_monotonic_accept_rate,
            max_spectral_norm=max_spec,
            router_entropy=last_router["router_entropy"] if last_router else z0,
            load_max_min_ratio=last_router["load_max_min_ratio"] if last_router else one0,
            expert_mean_corr=last_router["expert_mean_corr"] if last_router else z0,
            router_entropy_per_asset=(
                last_router["router_entropy_per_asset"]
                if last_router
                else torch.zeros(n_assets, device=device, dtype=dtype)
            ),
            expert_loads=[d["expert_loads"] for d in router_diags] if router_diags else [],
        )
        if diff_lambdas:
            diagnostics["diff_lambda_mean"] = (
                torch.stack(diff_lambdas, dim=0).detach().mean().to(dtype=dtype)
            )
        # Component 2B: Row-wise 2-pass stress abstention gate (0-ULP no-op when OFF!)
        abstain_gate: torch.Tensor | None = None
        stress_features: torch.Tensor | None = None
        if self.stress_abstain_head is not None and pred_k0 is not None:
            da_norm = (final_pred["alpha"][:, 0] - pred_k0["alpha"][:, 0]).abs() / (
                pred_k0["vol_pred"][:, 0].clamp_min(1e-4)
            )
            ep_raw = final_pred.get("epistemic_error")
            if isinstance(ep_raw, torch.Tensor) and ep_raw.ndim >= 2:
                e_epist = ep_raw[:, 0]
            elif isinstance(ep_raw, torch.Tensor):
                e_epist = ep_raw.reshape(n_assets)
            else:
                e_epist = torch.zeros(n_assets, device=device, dtype=dtype)
            r_raw = torch.stack(
                [
                    best_e_cf.clamp(0.0, 20.0),
                    best_p_flip.clamp(0.0, 1.0),
                    best_scen_dd.max(dim=-1).values.clamp(0.0, 5.0),
                    e_epist.clamp(0.0, 20.0),
                    da_norm.clamp(0.0, 20.0),
                    eff_diag4[:, 0].clamp(0.0, 20.0),
                ],
                dim=-1,
            ).to(dtype=dtype)
            r_clean = torch.where(torch.isfinite(r_raw), r_raw, torch.zeros_like(r_raw))
            if eff_v_nat is not None:
                r_clean = torch.where(eff_v_nat.unsqueeze(-1), r_clean, torch.zeros_like(r_clean))
            g_raw = torch.sigmoid(self.stress_abstain_head(r_clean).squeeze(-1)).to(dtype=dtype)
            abstain_gate = (
                torch.where(eff_v_nat, g_raw, torch.zeros_like(g_raw))
                if eff_v_nat is not None
                else g_raw
            )
            stress_features = r_clean.detach()
            diagnostics["abstain_gate_mean"] = abstain_gate.detach().mean().to(dtype=dtype)

        res: dict[str, object] = dict(
            final_pred=final_pred,
            final_hidden=final_hidden,
            step_outputs=step_outputs,
            energy=final_energy,
            diagnostics=diagnostics,
            ponder_kl_loss=ponder_kl_loss,
            cf_fragility_loss=cf_fragility_loss,
        )
        if abstain_gate is not None:
            res["abstain_gate"] = abstain_gate
        if stress_features is not None:
            res["stress_features"] = stress_features
        if v15_diag is not None:
            v15_moe_steps = [
                d["v15_moe"] for d in router_diags if isinstance(d, dict) and "v15_moe" in d
            ]
            if v15_moe_steps:
                v15_diag_out = dict(v15_diag)
                v15_diag_out["moe_enabled"] = True
                v15_diag_out["v15_moe_steps"] = v15_moe_steps
                aux_list = [
                    m.total_aux_loss
                    for m in v15_moe_steps
                    if isinstance(getattr(m, "total_aux_loss", None), torch.Tensor)
                ]
                lb_list = [
                    m.load_balance_loss
                    for m in v15_moe_steps
                    if isinstance(getattr(m, "load_balance_loss", None), torch.Tensor)
                ]
                orth_list = [
                    m.orthogonality_loss
                    for m in v15_moe_steps
                    if isinstance(getattr(m, "orthogonality_loss", None), torch.Tensor)
                ]
                sim_list = [
                    m.simbal_router_loss
                    for m in v15_moe_steps
                    if isinstance(getattr(m, "simbal_router_loss", None), torch.Tensor)
                ]
                if aux_list:
                    v15_diag_out["moe_aux_loss"] = torch.stack(aux_list).mean()
                if lb_list:
                    v15_diag_out["moe_load_balance_loss"] = torch.stack(lb_list).mean()
                if orth_list:
                    v15_diag_out["moe_orthogonality_loss"] = torch.stack(orth_list).mean()
                if sim_list:
                    v15_diag_out["moe_simbal_router_loss"] = torch.stack(sim_list).mean()
                last_m = v15_moe_steps[-1]
                if getattr(last_m, "regime_probs", None) is not None:
                    v15_diag_out["moe_regime_probs"] = last_m.regime_probs
                if getattr(last_m, "router_entropy_norm", None) is not None:
                    v15_diag_out["moe_entropy_norm"] = last_m.router_entropy_norm
                res["v15_coupling"] = v15_diag_out
                res["v15_moe_steps"] = v15_moe_steps
                diagnostics["v15_moe_aux_loss"] = v15_diag_out.get("moe_aux_loss", z0)
            else:
                res["v15_coupling"] = v15_diag
        return res


__all__ = [
    "MAX_LOOP_STEPS",
    "AdaptiveLoopHaltGate",
    "FinancialEnergyVerifier",
    "HighSNRMoELayer",
    "InducedFactorCrossAttention",
    "LoopedCrossAssetTransformer",
    "PCTRMRecursiveLoop",
    "_SpectralLinear",
    "_sparsemax",
]

"""Núcleo Cognitivo Compacto (`TitansCognitiveCore`), Ingeniería de Contexto y Caja Cuantitativa.

Aplica como variación financiera nativa en GPU de `MMARRS-TITAN` tres principios complementarios:
  1. **Anthropic Effective Context Engineering (`ContextEngineerGPU`)**: decide qué alimentar y
     qué podar en cada sesión mediante compuertas causales de relación señal/ruido (SNR),
     decaimiento exponencial de frescura (`modality_age`), aislamiento exacto de modalidades
     ausentes (`torch.where`) y notas externas de trabajo comprimidas (`[M_notes, D]`):
     en `v1_6tools` 4 ranuras persistentes; en `v2_10tools` 8 ranuras unificadas (`0..3`
     persistentes entre sesiones `t-1 -> t` + `4..7` bloque de borrador intra-sesión reseteado
     en cada sesión `t` para evitar degradación de contexto).
  2. **Caja de Herramientas Cuantitativas Diferenciables (`DifferentiableQuantToolbox`)**:
     - `v1_6tools` (compatibilidad estricta hacia atrás): 6 herramientas deterministas en GPU
       (`rmt_factor_decompose`, `hrr_episodic_lookup`, `hypergraph_spillover`,
       `structural_verifier`, `portfolio_feasibility`, `epistemic_risk_check`).
     - `v2_10tools` (actualización SOTA `#130` + `#133`): 10 herramientas estrictamente
       ortogonales añadiendo `cross_sectional_rank_calibrator` (T6),
       `cross_modal_conflict_arbiter` (T7), `regime_stress_counterfactual` (T8, delegando en
       `CounterfactualStressSimulator` compartido) y `working_memory_scratchpad_ops` (T9,
       fusionado directamente sobre `cognitive_notes [8, D]`).
     Todas con MLPs cuello de botella de 2 capas en herramientas escalares, `LayerNorm` de RMS
     unitario por herramienta, cero bypass crudo de `h`, ruta rápida Triton FISTA
     (`aux_req_grad=False`) y **cero sincronizaciones CPU↔GPU** (`audit_zero_host_syncs == 0`).
  3. **Andrej Karpathy Compact Weight-Tied Cognitive Core (`TitansCognitiveCore`)**: núcleo
     recurrente compacto con compartición estricta de pesos (`thinking_steps=3` por defecto,
     tope duro `1 <= thinking_steps <= 4`), cuello de botella `core_dim <= hidden_dim`,
     estabilidad contractiva normalizada espectralmente (`Lipschitz < 1`), `ToolRouter v2` de
     lazo cerrado con prior débil de fase `±0.35` (`Gather -> Verify -> Repair`) y annealing
     coseno de temperatura, trío limpio anti-colapso (sesgo DeepSeek-V3 + `tool_balance_loss`
     en media de lote + `tool_decor_loss`), y `AdaptiveHaltGate v2` condicionado a dificultad
     compuesta desacoplada con congelación zero-sync en evaluación (`torch.where`).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.evaluation import metacognitive_agent as _ma
from mars_titan.evaluation.metacognitive_agent import (
    DifferentiablePortfolioLayer,
    project_dollar_neutral_box_torch,
)

from .config import DEFAULT_HORIZONS
from .counterfactual_sim import (
    CF_TRACE_DIM,
    CTX_LIQ_PCT,
    CTX_VOL_PCT,
    CTX_WASS,
    CounterfactualStressSimulator,
    prepare_cf_factor_cache,
)
from .dl_training_sota import build_norm_layer
from .hypergraph_hrr import HRRModernHopfieldMemory, RMTSpilloverHypergraph
from .mor_loom_pc import _sparsemax

DEFAULT_THINKING_STEPS: int = 3
MAX_THINKING_STEPS: int = 4
DEFAULT_PONDER_WEIGHT: float = 0.01

TOOLBOX_VERSIONS: tuple[str, ...] = ("v1_6tools", "v2_10tools")

TOOL_NAMES: tuple[str, ...] = (
    "rmt_factor_decompose",
    "hrr_episodic_lookup",
    "hypergraph_spillover",
    "structural_verifier",
    "portfolio_feasibility",
    "epistemic_risk_check",
)

TOOL_NAMES_V2: tuple[str, ...] = TOOL_NAMES + (
    "cross_sectional_rank_calibrator",
    "cross_modal_conflict_arbiter",
    "regime_stress_counterfactual",
    "working_memory_scratchpad_ops",
)

TOOL_ROUTER_MODES: tuple[str, ...] = ("soft", "sparsemax", "uniform", "no_tools")


def _inv_softplus(value: float) -> float:
    """Inversa numéricamente estable de `softplus` para inicialización positiva exacta."""
    v = max(float(value), 1e-4)
    if v > 20.0:
        return v
    return math.log(math.expm1(v))


def _stable_calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Rechaza todo dtype fuera de IEEE FP32/FP64 bajo política #1934 (F-20)."""
    if dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): sub-FP32 dtype {dtype} "
            "forbidden in cognitive_core (only float32/float64 allowed)"
        )
    return dtype


def _check_optional_fp32(*items: object) -> None:
    """Rechaza cualquier tensor flotante sub-FP32 o complejo en entradas o `state` (#1934)."""
    stack: list[object] = list(items)
    while stack:
        obj = stack.pop()
        if obj is None:
            continue
        if isinstance(obj, torch.Tensor):
            if obj.is_complex() or (
                obj.is_floating_point() and obj.dtype not in (torch.float32, torch.float64)
            ):
                _stable_calc_dtype(obj.dtype)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)


def _make_scalar_tool_mlp(
    in_features: int, hidden_features: int, out_features: int
) -> nn.Sequential:
    """MLP cuello de botella de 2 capas (`feat -> core_dim//2 -> D`) para herramientas escalares."""
    return nn.Sequential(
        nn.Linear(in_features, hidden_features),
        nn.SiLU(),
        nn.Linear(hidden_features, out_features),
    )


def _init_phase_prior(max_steps: int, n_tools: int) -> torch.Tensor:
    """Prior débil aprendible `±0.35` (`Gather -> Verify -> Repair`) para `ToolRouter v2`."""
    prior = torch.zeros(max_steps, n_tools, dtype=torch.float32)
    if n_tools != 10:
        return prior
    gather_idx = (0, 1, 2, 6, 7, 9)
    verify_idx = (3, 4, 5, 7, 8)
    repair_idx = (0, 4, 5, 6, 8, 9)
    for k in range(max_steps):
        prior[k].fill_(-0.35)
        if k == 0:
            active = gather_idx
        elif k == 1:
            active = verify_idx
        else:
            active = repair_idx
        for idx in active:
            prior[k, idx] = 0.35
    return prior


def _spectral_norm_sq_psd(gram: torch.Tensor, *, n_iters: int = 5) -> torch.Tensor:
    """Autovalor dominante de matriz Gram PSD `[K, K]` en tensores puros (cero cuSOLVER/syncs!)."""
    col_l1 = gram.abs().sum(dim=-1)
    gersh_max = col_l1.max().clamp_min(0.0)
    best_col = torch.argmax(col_l1)
    v = F.normalize(gram.index_select(1, best_col.reshape(1)).squeeze(1), dim=0, eps=1e-12)
    for _ in range(max(1, int(n_iters))):
        gv = gram @ v
        v = F.normalize(gv, dim=0, eps=1e-12)
    rayleigh = torch.dot(v, gram @ v).clamp_min(0.0)
    return torch.minimum(gersh_max, rayleigh * 1.02)


def _project_dollar_neutral_box(
    z: torch.Tensor,
    *,
    pos_cap: float,
    gross_limit: float,
) -> torch.Tensor:
    """Proyección euclídea diferenciable exacta (1-CTA Triton + derivada implícita, 0 syncs)."""
    return project_dollar_neutral_box_torch(z, pos_cap=pos_cap, gross_limit=gross_limit)


def _blend_head_predictions(
    pred_cand: dict[str, torch.Tensor],
    pred_prev: dict[str, torch.Tensor],
    accept_k: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Combina hipótesis/predicciones por `accept_k` (exacto cuando `accept_k=1`, ahorra `head`)."""
    a2 = accept_k.unsqueeze(-1)
    b2 = 1.0 - a2
    a3 = a2.unsqueeze(-1)
    b3 = 1.0 - a3

    out: dict[str, torch.Tensor] = dict(
        pred_return=a2 * pred_cand["pred_return"] + b2 * pred_prev["pred_return"],
        alpha=a2 * pred_cand["alpha"] + b2 * pred_prev["alpha"],
        epistemic_error=a2 * pred_cand["epistemic_error"] + b2 * pred_prev["epistemic_error"],
    )
    if "factor_return" in pred_cand and "factor_return" in pred_prev:
        out["factor_return"] = a2 * pred_cand["factor_return"] + b2 * pred_prev["factor_return"]
    if "quantiles" in pred_cand and pred_cand["quantiles"] is not None:
        if "quantiles" in pred_prev and pred_prev["quantiles"] is not None:
            out["quantiles"] = a3 * pred_cand["quantiles"] + b3 * pred_prev["quantiles"]
        else:
            out["quantiles"] = pred_cand["quantiles"]
    if "tb_logits" in pred_cand and "tb_logits" in pred_prev:
        tb_logits = a3 * pred_cand["tb_logits"] + b3 * pred_prev["tb_logits"]
        out["tb_logits"] = tb_logits
        out["tb_probs"] = torch.softmax(tb_logits, dim=-1)
    if "turn_logits" in pred_cand and "turn_logits" in pred_prev:
        turn_logits = a2 * pred_cand["turn_logits"] + b2 * pred_prev["turn_logits"]
        out["turn_logits"] = turn_logits
        out["turning_prob"] = torch.sigmoid(turn_logits)
    if "log_vol" in pred_cand and "log_vol" in pred_prev:
        log_vol = a2 * pred_cand["log_vol"] + b2 * pred_prev["log_vol"]
        out["log_vol"] = log_vol
        out["vol_pred"] = torch.exp(log_vol)
    else:
        out["vol_pred"] = a2 * pred_cand["vol_pred"] + b2 * pred_prev["vol_pred"]
    return out


def _double_where_finite(x: torch.Tensor) -> torch.Tensor:
    """Zero-sync `0*NaN`-safe finite mask (exact `0-ULP` identity on finite inputs, 0 NaN VJP)."""
    fin = torch.isfinite(x)
    z = torch.zeros_like(x)
    return torch.where(fin, torch.where(fin, x, z), z)


def _fm8_partitioned_cross_attn_pool(
    logits_nm: torch.Tensor,
    v_nd: torch.Tensor,
    *,
    p_safe: torch.Tensor,
    vp: torch.Tensor,
    num_buckets: int,
) -> torch.Tensor:
    """Zero-sync 128-bucket per-FM-8-partition softmax cross-attention pool -> `[B, M, D]`."""
    n_assets = int(v_nd.shape[0])
    m_slots = int(logits_nm.shape[1])
    d_dim = int(v_nd.shape[-1])
    device = v_nd.device
    if n_assets == 0:
        return torch.zeros((num_buckets, m_slots, d_dim), device=device, dtype=torch.float64)
    l64 = logits_nm.to(dtype=torch.float64)
    vp_col = vp.unsqueeze(-1)
    neg_inf = torch.full((n_assets, m_slots), -1e30, device=device, dtype=torch.float64)
    l_fin = torch.isfinite(l64)
    l_masked = torch.where(vp_col & l_fin, torch.where(l_fin, l64, neg_inf), neg_inf)
    idx_nm = p_safe.unsqueeze(-1).expand(n_assets, m_slots)
    max_b = torch.full((num_buckets, m_slots), -1e30, device=device, dtype=torch.float64)
    max_b = max_b.scatter_reduce(0, idx_nm, l_masked.detach(), reduce="amax")
    max_safe = torch.where(max_b > -1e29, max_b, torch.zeros_like(max_b))
    shifted = (l_masked - max_safe[p_safe]).clamp(-80.0, 0.0)
    w_exp = torch.where(vp_col, torch.exp(shifted), torch.zeros_like(shifted))
    denom_b = torch.zeros((num_buckets, m_slots), device=device, dtype=torch.float64).scatter_add(
        0, idx_nm, w_exp
    )
    denom_row = denom_b[p_safe]
    has_w = vp_col & (denom_row > 1e-30)
    w_norm = torch.where(
        has_w,
        w_exp / torch.where(has_w, denom_row, torch.ones_like(denom_row)),
        torch.zeros_like(w_exp),
    )
    v_fin = torch.isfinite(v_nd)
    z_v = torch.zeros((n_assets, d_dim), device=device, dtype=torch.float64)
    v64 = torch.where(vp_col & v_fin, torch.where(v_fin, v_nd.to(dtype=torch.float64), z_v), z_v)
    idx_nmd = p_safe.view(n_assets, 1, 1).expand(n_assets, m_slots, d_dim)
    contrib = w_norm.unsqueeze(-1) * v64.unsqueeze(1)  # [N, M, D]
    return torch.zeros(
        (num_buckets, m_slots, d_dim), device=device, dtype=torch.float64
    ).scatter_add(0, idx_nmd, contrib)


def _build_fm8_decomp_cache(
    exposures: torch.Tensor | None,
    rmt_loadings: torch.Tensor | None,
    fm8_partition_ids: torch.Tensor,
    n_assets: int,
    ridge: float,
    device: torch.device,
) -> dict[str, object] | None:
    """Hoist zero-sync FP64 FM-8 bucketed ridge-OLS inverse Gram 1x/session (0-ULP)."""
    from .granular_heads import _FM8_NUM_BUCKETS

    parts: list[torch.Tensor] = []
    if (
        exposures is not None
        and int(exposures.shape[0]) == n_assets
        and int(exposures.shape[-1]) > 0
    ):
        parts.append(exposures.detach().to(device=device, dtype=torch.float64))
    if (
        rmt_loadings is not None
        and int(rmt_loadings.shape[0]) == n_assets
        and int(rmt_loadings.shape[-1]) > 0
    ):
        parts.append(rmt_loadings.detach().to(device=device, dtype=torch.float64))
    if not parts:
        return None
    b_raw = torch.cat(parts, dim=-1)
    b_raw = torch.where(torch.isfinite(b_raw), b_raw, 0.0)
    k_dim = int(b_raw.shape[-1])
    p64 = fm8_partition_ids.to(device=device, dtype=torch.int64).reshape(n_assets)
    perm = torch.argsort(p64, stable=True)
    p_s = p64.index_select(0, perm)
    is_new = torch.zeros_like(p_s, dtype=torch.int64)
    if n_assets > 1:
        is_new[1:] = (p_s[1:] != p_s[:-1]).to(torch.int64)
    s_ids = torch.cumsum(is_new, dim=0)
    inv = torch.empty_like(s_ids)
    inv.scatter_(0, perm, s_ids)

    def _assemble(
        b_idx_in: torch.Tensor, n_b: int, row_mask: torch.Tensor | None
    ) -> dict[str, object]:
        ones_1 = (
            torch.ones((n_assets, 1), device=device, dtype=torch.float64)
            if row_mask is None
            else row_mask.to(dtype=torch.float64).unsqueeze(-1)
        )
        b_in = b_raw if row_mask is None else b_raw * ones_1
        cnt = (
            torch.zeros((n_b, 1), device=device, dtype=torch.float64)
            .index_add(0, b_idx_in, ones_1)
            .clamp_min(1.0)
        )
        b_mean_p = (
            torch.zeros((n_b, k_dim), device=device, dtype=torch.float64).index_add(
                0, b_idx_in, b_in
            )
            / cnt
        )
        b_mean_r = b_mean_p.index_select(0, b_idx_in)
        b_c_r = b_in - b_mean_r if row_mask is None else (b_raw - b_mean_r) * ones_1
        bb_flat = (b_c_r.unsqueeze(-1) * b_c_r.unsqueeze(-2)).reshape(n_assets, k_dim * k_dim)
        gram_p = (
            torch.zeros((n_b, k_dim * k_dim), device=device, dtype=torch.float64)
            .index_add(0, b_idx_in, bb_flat)
            .reshape(n_b, k_dim, k_dim)
        )
        eye_k = torch.eye(k_dim, device=device, dtype=torch.float64).unsqueeze(0)
        inv_gram_p, _ = torch.linalg.solve_ex(
            gram_p + float(ridge) * eye_k, eye_k.expand(n_b, -1, -1), check_errors=False
        )
        return dict(
            b_idx=b_idx_in,
            n_b=n_b,
            row_mask=row_mask,
            ones_1=ones_1,
            cnt=cnt,
            b_c_r=b_c_r,
            inv_gram_p=inv_gram_p,
        )

    if n_assets <= _FM8_NUM_BUCKETS:
        return _assemble(inv, n_assets, None)
    if device.type == "cpu":
        try:
            return _assemble(inv, _FM8_NUM_BUCKETS, None)
        except (IndexError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of bounds" not in str(exc):
                raise
            return _assemble(inv, n_assets, None)
    in_cap = inv < _FM8_NUM_BUCKETS
    return _assemble(inv.clamp(0, _FM8_NUM_BUCKETS - 1), _FM8_NUM_BUCKETS, in_cap)


def _apply_fm8_decomp_cached(
    h: torch.Tensor, dc: dict[str, object]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply hoisted FM-8 ridge-OLS inverse Gram via vectorized `bmm` (0-ULP FP64)."""
    n_assets, d_dim = int(h.shape[0]), int(h.shape[1])
    dev = h.device
    b_idx = dc["b_idx"]
    n_b = int(dc["n_b"])  # type: ignore[arg-type]
    row_mask = dc["row_mask"]
    ones_1 = dc["ones_1"]
    cnt = dc["cnt"]
    b_c_r = dc["b_c_r"]
    inv_gram_p = dc["inv_gram_p"]
    if not (
        isinstance(b_idx, torch.Tensor)
        and isinstance(cnt, torch.Tensor)
        and isinstance(b_c_r, torch.Tensor)
        and isinstance(inv_gram_p, torch.Tensor)
        and isinstance(ones_1, torch.Tensor)
    ):
        raise TypeError("Malformed _fm8_decomp_op cache entry")
    k_dim = int(b_c_r.shape[-1])
    h64 = torch.where(torch.isfinite(h), h.to(dtype=torch.float64), 0.0)
    h_in = h64 if row_mask is None else h64 * ones_1
    h_mean_p = (
        torch.zeros((n_b, d_dim), device=dev, dtype=torch.float64).index_add(0, b_idx, h_in) / cnt
    )
    h_mean_r = h_mean_p.index_select(0, b_idx)
    h_c_r = h_in - h_mean_r if row_mask is None else (h64 - h_mean_r) * ones_1
    bh_flat = (b_c_r.unsqueeze(-1) * h_c_r.unsqueeze(-2)).reshape(n_assets, k_dim * d_dim)
    rhs_p = (
        torch.zeros((n_b, k_dim * d_dim), device=dev, dtype=torch.float64)
        .index_add(0, b_idx, bh_flat)
        .reshape(n_b, k_dim, d_dim)
    )
    coef_p = torch.bmm(inv_gram_p, rhs_p)
    h_proj = torch.bmm(b_c_r.unsqueeze(1), coef_p.index_select(0, b_idx)).squeeze(1)
    h_sys64 = h_mean_r + h_proj
    if isinstance(row_mask, torch.Tensor):
        h_sys64 = torch.where(row_mask.unsqueeze(-1), h_sys64, h64)
    h_sys64 = torch.where(torch.isfinite(h_sys64), h_sys64, h_mean_r)
    h_sys = h_sys64.to(dtype=h.dtype)
    return h_sys, h - h_sys


def _run_cf_sim_fm8_fast(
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
    factor_cache: dict[str, object] | None = None,
    placebo_mode: bool | None = None,
    fm8_partition_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """FM-8 128-bucket counterfactual sim skipping redundant unpartitioned cf_sim when unneeded."""
    need_single_parity = (
        fm8_partition_ids is None
        or factor_cache is None
        or bool(factor_cache.get("_cf_single_part_parity", True))
    )
    if need_single_parity:
        from .mor_loom_pc import _run_cf_sim_fm8

        return _run_cf_sim_fm8(
            cf_sim,
            alpha,
            vol,
            high_snr_context=high_snr_context,
            exposures=exposures,
            rmt_loadings=rmt_loadings,
            w_opt=w_opt,
            quantiles=quantiles,
            conflict=conflict,
            factor_cache=factor_cache,  # type: ignore[arg-type]
            placebo_mode=placebo_mode,
            fm8_partition_ids=fm8_partition_ids,
        )
    from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets
    from .mor_loom_pc import _prep_one_cf_mat_fm8, _roll_within_fm8_buckets

    orig_dtype = alpha.dtype
    device = alpha.device
    calc_dtype = _stable_calc_dtype(orig_dtype)
    use_placebo = cf_sim.placebo_mode if placebo_mode is None else bool(placebo_mode)

    alpha_1d = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
    vol_1d = vol[:, 0] if vol.ndim == 2 else vol.reshape(-1)
    n_assets = int(alpha_1d.shape[0])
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

    cache = factor_cache if factor_cache is not None else {}
    valid_p_c = cache.get("_fm8_vp")
    p_safe_c = cache.get("_fm8_p_safe")
    if (
        isinstance(valid_p_c, torch.Tensor)
        and isinstance(p_safe_c, torch.Tensor)
        and int(valid_p_c.shape[0]) == n_assets
    ):
        valid_p = valid_p_c
        p_safe = p_safe_c
    else:
        _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)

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

        b_n = cache.get("cf_fm8_b_n")
        b_inv_g = cache.get("cf_fm8_b_inv_gram")
        if (
            not isinstance(b_n, torch.Tensor) or not isinstance(b_inv_g, torch.Tensor)
        ) and exposures is not None:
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
        if (
            isinstance(b_n, torch.Tensor)
            and isinstance(b_inv_g, torch.Tensor)
            and int(b_n.shape[0]) == n_assets
        ):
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
        if (
            not isinstance(r_n, torch.Tensor) or not isinstance(r_inv_g, torch.Tensor)
        ) and rmt_loadings is not None:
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
        if (
            isinstance(r_n, torch.Tensor)
            and isinstance(r_inv_g, torch.Tensor)
            and int(r_n.shape[0]) == n_assets
        ):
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
            if isinstance(r_row, torch.Tensor) and int(r_row.shape[0]) == n_assets:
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

        return dict(
            e_cf=e_cf.to(dtype=orig_dtype),
            p_flip=p_flip.to(dtype=orig_dtype),
            worst_pnl=worst_pnl.to(dtype=orig_dtype),
            cf_trace=cf_trace.to(dtype=orig_dtype),
            scenario_drawdowns=scenario_drawdowns.to(dtype=orig_dtype),
            alpha_sys=alpha_sys_eff.to(dtype=orig_dtype),
            r_sys=r_sys_eff.to(dtype=orig_dtype),
        )


class ContextEngineerGPU(nn.Module):
    """Ingeniería de Contexto causal en GPU: compuertas SNR, poda por frescura y notas compactas."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        n_modalities: int = 5,
        n_notes: int = 4,
        n_persistent_notes: int | None = None,
        bottleneck_dim: int | None = None,
        prune_threshold: float = 0.08,
        stale_halflife: float = 5.0,
        notes_ema_decay: float = 0.85,
        use_sparsemax: bool = True,
        temperature: float = 1.0,
        norm_kind: str = "layernorm",
    ) -> None:
        super().__init__()
        if hidden_dim < 8 or context_dim < 1:
            raise ValueError("hidden_dim >= 8 y context_dim >= 1 son obligatorios")
        if n_modalities < 1 or n_notes < 1:
            raise ValueError("n_modalities >= 1 y n_notes >= 1 son obligatorios")
        if stale_halflife <= 0.0 or temperature <= 0.0:
            raise ValueError("stale_halflife y temperature deben ser estrictamente positivos")
        if not (0.0 < notes_ema_decay < 1.0):
            raise ValueError("notes_ema_decay debe pertenecer a (0, 1)")

        resolved_persist = n_notes if n_persistent_notes is None else int(n_persistent_notes)
        if not (1 <= resolved_persist <= n_notes):
            raise ValueError(
                "n_persistent_notes debe satisfacer 1 <= n_persistent_notes <= n_notes"
            )

        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.n_modalities = n_modalities
        self.n_notes = n_notes
        self.n_persistent_notes = resolved_persist
        self.bottleneck_dim = (
            bottleneck_dim if bottleneck_dim is not None else max(8, hidden_dim // 4)
        )
        self.prune_threshold = float(prune_threshold)
        self.use_sparsemax = bool(use_sparsemax)
        self.temperature = float(temperature)
        self.norm_kind = str(norm_kind)

        def _mk_norm(dim: int) -> nn.Module:
            if self.norm_kind == "layernorm":
                return nn.LayerNorm(dim)
            return build_norm_layer(self.norm_kind, dim)  # type: ignore[arg-type]

        # Evaluador causal de relación señal/ruido (SNR) por modalidad en cuello de botella
        self.tok_norm = _mk_norm(hidden_dim)
        self.tok_scorer = nn.Sequential(
            nn.Linear(hidden_dim, self.bottleneck_dim),
            nn.SiLU(),
            nn.Linear(self.bottleneck_dim, 1),
        )
        self.ctx_norm = _mk_norm(context_dim)
        self.phys_norm = _mk_norm(hidden_dim)
        self.ctx_scorer = nn.Sequential(
            nn.Linear(context_dim + hidden_dim, self.bottleneck_dim),
            nn.SiLU(),
            nn.Linear(self.bottleneck_dim, n_modalities),
        )
        self.modality_prior = nn.Parameter(torch.zeros(1, n_modalities, dtype=torch.float32))

        # Tasas aprendibles de decaimiento exponencial por frescura (> 0 vía softplus)
        init_rate = math.log(2.0) / float(stale_halflife)
        self.age_decay_raw = nn.Parameter(
            torch.full((1, n_modalities), _inv_softplus(init_rate), dtype=torch.float32)
        )

        # Fusión compacta de canales seleccionados + física + contexto de alto SNR
        self.ctx_embed = nn.Linear(context_dim, hidden_dim)
        self.fusion_proj = nn.Linear(3 * hidden_dim, hidden_dim)
        self.fusion_norm = _mk_norm(hidden_dim)

        # Notas externas de trabajo comprimidas [M_notes, D] (persistentes + borrador intra-sesión)
        scale = 1.0 / math.sqrt(float(hidden_dim))
        self.note_queries = nn.Parameter(torch.randn(n_notes, hidden_dim) * scale)
        self.init_notes = nn.Parameter(torch.zeros(n_notes, hidden_dim, dtype=torch.float32))
        self.note_q = nn.Linear(hidden_dim, hidden_dim)
        self.note_k = nn.Linear(hidden_dim, hidden_dim)
        self.note_v = nn.Linear(hidden_dim, hidden_dim)
        self.note_norm = _mk_norm(hidden_dim)
        init_decay_logit = math.log(notes_ema_decay / (1.0 - notes_ema_decay))
        self.notes_decay_logit = nn.Parameter(torch.tensor(init_decay_logit, dtype=torch.float32))

        # Lectura de notas hacia cada activo (estrictamente equivariante por permutación)
        self.read_q = nn.Linear(hidden_dim, hidden_dim)
        self.read_k = nn.Linear(hidden_dim, hidden_dim)
        self.read_v = nn.Linear(hidden_dim, hidden_dim)
        self.read_out = nn.Linear(hidden_dim, hidden_dim)
        self.note_read_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(
        self,
        mod_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
        physics_emb: torch.Tensor,
        high_snr_context: torch.Tensor,
        modality_age: torch.Tensor | None = None,
        prev_notes: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Selecciona/poda modalidades causales y actualiza notas externas `[M_notes, D]`."""
        from .frontier_modules_sota import _resolve_modality_mask_bool_zero_sync

        device, dtype = mod_tokens.device, mod_tokens.dtype
        mask_bool = _resolve_modality_mask_bool_zero_sync(
            modality_mask, device=device, calc_dt=torch.float32, mode="auto"
        )
        mask = mask_bool.to(dtype=dtype)
        # Aislar modalidades ausentes con doble-where (0*NaN VJP safe!)
        tok_fin = torch.isfinite(mod_tokens)
        z_tok = torch.zeros_like(mod_tokens)
        present_tokens = torch.where(
            mask_bool.unsqueeze(-1) & tok_fin, torch.where(tok_fin, mod_tokens, z_tok), z_tok
        )

        phys_raw = physics_emb.to(device=device, dtype=dtype)
        ctx_raw = high_snr_context.to(device=device, dtype=dtype)
        phys = _double_where_finite(phys_raw)
        ctx = _double_where_finite(ctx_raw)
        from .mor_loom_pc import _safe_layernorm_fp64

        ctx_n = _safe_layernorm_fp64(self.ctx_norm, ctx)
        phys_n = _safe_layernorm_fp64(self.phys_norm, phys)

        if modality_age is None:
            age = torch.zeros_like(mask)
        else:
            raw_age = modality_age.to(device=device, dtype=dtype)
            safe_age = torch.where(
                mask_bool & torch.isfinite(raw_age), raw_age, torch.zeros_like(mask)
            )
            age = torch.clamp(safe_age, min=0.0)

        # 1) Puntuación SNR causal + decaimiento exponencial de frescura
        decay_rate = F.softplus(self.age_decay_raw.to(device=device, dtype=dtype)) + 1e-3
        freshness = torch.exp(-decay_rate * age)  # (0, 1]
        tok_score = self.tok_scorer(self.tok_norm(present_tokens)).squeeze(-1)  # [N, M]
        ctx_score = self.ctx_scorer(torch.cat([ctx_n, phys_n], dim=-1))  # [N, M]
        snr_logits = (
            tok_score
            + ctx_score
            + self.modality_prior.to(device=device, dtype=dtype)
            - 2.0 * decay_rate * age
        )

        # 2) Compuerta competitiva (sparsemax o softmax) + máscara + frescura (en calc_dtype)
        calc_dtype = _stable_calc_dtype(dtype)
        has_any = (mask.sum(dim=-1, keepdim=True) > 0.5).to(dtype=calc_dtype)
        snr_calc = snr_logits.to(dtype=calc_dtype)
        mask_calc = mask.to(dtype=calc_dtype)
        masked_logits = torch.where(mask_calc > 0.5, snr_calc, torch.full_like(snr_calc, -1e4))
        scaled_logits = masked_logits / self.temperature
        comp_w = (
            _sparsemax(scaled_logits, dim=-1)
            if self.use_sparsemax
            else torch.softmax(scaled_logits, dim=-1)
        )
        salience_weights = (comp_w * mask_calc * freshness.to(dtype=calc_dtype) * has_any).to(
            dtype=dtype
        )
        pruned_ratio = (salience_weights < self.prune_threshold).to(dtype=dtype).mean()

        # 3) Fusión compacta por activo
        mod_pooled = torch.einsum("nm,nmd->nd", salience_weights, present_tokens)
        ctx_emb = self.ctx_embed(ctx_n)
        base_x = self.fusion_norm(self.fusion_proj(torch.cat([mod_pooled, phys, ctx_emb], dim=-1)))

        # 4) Compresión equivariante en notas externas `[M_notes, D]` (o `[128, M_notes, D]` FM-8):
        #    slots 0..n_persistent_notes-1 persisten t-1->t; los restantes se resetean por sesión
        init_n = self.init_notes.to(device=device, dtype=dtype)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.hidden_dim))
        decay = torch.sigmoid(self.notes_decay_logit).to(device=device, dtype=dtype)
        gate = torch.sigmoid(self.note_read_gate).to(device=device, dtype=dtype)

        if fm8_partition_ids is not None:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            n_rows = int(base_x.shape[0])
            _, vp, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_rows, device)
            init_b = init_n.unsqueeze(0).expand(_FM8_NUM_BUCKETS, -1, -1)
            if prev_notes is not None:
                prev_t = prev_notes.to(device=device, dtype=dtype)
                if prev_t.ndim == 3 and int(prev_t.shape[0]) == _FM8_NUM_BUCKETS:
                    n_p = min(self.n_persistent_notes, self.n_notes, int(prev_t.shape[1]))
                    prior_b = (
                        prev_t[:, : self.n_notes, :]
                        if n_p >= self.n_notes
                        else torch.cat([prev_t[:, :n_p, :], init_b[:, n_p:, :]], dim=1)
                    )
                else:
                    n_p = min(self.n_persistent_notes, self.n_notes, int(prev_t.shape[0]))
                    pr_2d = (
                        prev_t[: self.n_notes]
                        if n_p >= self.n_notes
                        else torch.cat([prev_t[:n_p], init_n[n_p:]], dim=0)
                    )
                    prior_b = pr_2d.unsqueeze(0).expand(_FM8_NUM_BUCKETS, -1, -1)
            else:
                prior_b = init_b

            q_notes_b = self.note_q(
                self.note_queries.to(device=device, dtype=dtype).unsqueeze(0) + prior_b
            )  # [128, M, D]
            k_assets = self.note_k(base_x)  # [N, D]
            v_assets = self.note_v(base_x)  # [N, D]
            q_row = q_notes_b[p_safe]  # [N, M, D]
            logits_nm = (q_row * k_assets.unsqueeze(1)).sum(dim=-1) * inv_sqrt_d  # [N, M]
            u_b = _fm8_partitioned_cross_attn_pool(
                logits_nm, v_assets, p_safe=p_safe, vp=vp, num_buckets=_FM8_NUM_BUCKETS
            )
            fresh_b = self.note_norm(u_b.to(dtype=dtype))
            context_notes_b = decay * prior_b + (1.0 - decay) * fresh_b  # [128, M, D]

            cn_row = context_notes_b[p_safe]  # [N, M, D]
            q_read = self.read_q(base_x)  # [N, D]
            k_read = self.read_k(cn_row)  # [N, M, D]
            v_read = self.read_v(cn_row)  # [N, M, D]
            read_attn = torch.softmax(
                (q_read.unsqueeze(1) * k_read).sum(dim=-1) * inv_sqrt_d, dim=-1
            )  # [N, M]
            note_ctx = self.read_out((read_attn.unsqueeze(-1) * v_read).sum(dim=1))
            compact_x = torch.where(
                vp.unsqueeze(-1), base_x + gate * note_ctx, torch.zeros_like(base_x)
            )
            return compact_x, salience_weights, pruned_ratio, context_notes_b

        if prev_notes is not None:
            prev_t = prev_notes.to(device=device, dtype=dtype)
            if prev_t.ndim == 3:
                prev_t = prev_t[0]
            n_p = min(self.n_persistent_notes, self.n_notes, prev_t.shape[0])
            if n_p >= self.n_notes:
                prior_notes = prev_t[: self.n_notes]
            else:
                prior_notes = torch.cat([prev_t[:n_p], init_n[n_p:]], dim=0)
        else:
            prior_notes = init_n

        q_notes = self.note_q(self.note_queries.to(device=device, dtype=dtype) + prior_notes)
        k_assets = self.note_k(base_x)
        v_assets = self.note_v(base_x)
        note_attn = torch.softmax((q_notes @ k_assets.T) * inv_sqrt_d, dim=-1)  # [M_notes, N]
        fresh_notes = self.note_norm(note_attn @ v_assets)
        context_notes = decay * prior_notes + (1.0 - decay) * fresh_notes

        # 5) Lectura residual desde notas hacia cada activo
        q_read = self.read_q(base_x)
        k_read = self.read_k(context_notes)
        v_read = self.read_v(context_notes)
        read_attn = torch.softmax((q_read @ k_read.T) * inv_sqrt_d, dim=-1)  # [N, M_notes]
        note_ctx = self.read_out(read_attn @ v_read)
        compact_x = base_x + gate * note_ctx
        return compact_x, salience_weights, pruned_ratio, context_notes


class DifferentiableQuantToolbox(nn.Module):
    """Caja de herramientas cuantitativas en GPU (`v1_6tools` o `v2_10tools`, 0 syncs)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        core_dim: int | None = None,
        toolbox_version: Literal["v1_6tools", "v2_10tools"] = "v1_6tools",
        rmt_dim: int = 5,
        n_hyperedges: int = 16,
        n_modalities: int = 5,
        n_notes: int = 8,
        n_persistent_notes: int = 4,
        horizons: tuple[int, ...] = DEFAULT_HORIZONS,
        portfolio_steps: int = 6,
        portfolio_risk_aversion: float = 2.0,
        portfolio_factor_penalty: float = 8.0,
        portfolio_l1_cost: float = 0.001,
        portfolio_holding_days: float = 10.0,
        portfolio_gross_limit: float = 1.0,
        portfolio_pos_cap: float = 0.1,
        epistemic_kappa_init: float = 1.0,
        cf_placebo_mode: bool = False,
        cf_softmin_beta: float = 6.0,
        cf_flip_tau: float = 4.0,
    ) -> None:
        super().__init__()
        if hidden_dim < 8:
            raise ValueError("hidden_dim >= 8 es obligatorio")
        if toolbox_version not in TOOLBOX_VERSIONS:
            raise ValueError(
                f"toolbox_version inválido {toolbox_version!r}; válidos: {TOOLBOX_VERSIONS}"
            )
        if portfolio_holding_days <= 0.0:
            raise ValueError("portfolio_holding_days debe ser estrictamente positivo")

        self.hidden_dim = hidden_dim
        self.core_dim = core_dim if core_dim is not None else max(8, hidden_dim // 2)
        self.toolbox_version = toolbox_version
        self.is_v2 = toolbox_version == "v2_10tools"
        self.tool_names = TOOL_NAMES_V2 if self.is_v2 else TOOL_NAMES
        self.n_tools = len(self.tool_names)
        self.rmt_dim = rmt_dim
        self.n_hyperedges = n_hyperedges
        self.n_modalities = int(n_modalities)
        self.n_notes = int(n_notes)
        self.n_persistent_notes = min(int(n_persistent_notes), int(n_notes))
        self.horizons = horizons
        self.n_h = len(horizons)
        self.portfolio_holding_days = float(portfolio_holding_days)
        self.cf_placebo_mode = bool(cf_placebo_mode)

        scalar_mid = max(8, self.core_dim // 2)

        # Escalas sqrt(h) y bases deterministas registradas en dispositivo (cero syncs)
        self.register_buffer(
            "horizon_scales",
            torch.tensor([math.sqrt(float(h)) for h in horizons], dtype=torch.float32),
        )
        dim_grid = torch.arange(hidden_dim, dtype=torch.float32)
        self.register_buffer(
            "sector_basis_freq",
            0.37 + 0.19 * (dim_grid / max(float(hidden_dim), 1.0)) * math.pi,
        )
        self.register_buffer(
            "sector_basis_phase",
            0.5 * dim_grid * (math.pi / max(float(hidden_dim), 1.0)),
        )
        self.register_buffer(
            "liq_tercile_centers",
            torch.tensor([1.0 / 6.0, 0.5, 5.0 / 6.0], dtype=torch.float32),
        )
        self.register_buffer(
            "t7_av_idx",
            torch.tensor(
                [m for m in range(self.n_modalities) if not (self.n_modalities >= 3 and m == 2)],
                dtype=torch.long,
            ),
        )

        # Sonda ligera de hipótesis interna usada cuando el llamador no aporta `pred_k` externo
        self.probe_norm = nn.LayerNorm(hidden_dim)
        self.probe_head = nn.Linear(hidden_dim, self.n_h * 3)
        nn.init.normal_(self.probe_head.weight, std=0.01)
        nn.init.zeros_(self.probe_head.bias)

        # Tool 2: Hipergrafo transversal RMT O(N*K) (reutiliza clase oficial)
        self.hypergraph = RMTSpilloverHypergraph(
            hidden_dim, n_hyperedges=n_hyperedges, rmt_dim=rmt_dim, n_rounds=1
        )
        with torch.no_grad():
            self.hypergraph.out_scale.fill_(0.25)

        # Tool 4: Cartera convexa P+ (ruta rápida Triton FISTA 1.9ms cuando aux_req_grad=False)
        self.portfolio_layer = DifferentiablePortfolioLayer(
            steps=portfolio_steps,
            risk_aversion=portfolio_risk_aversion,
            factor_penalty=portfolio_factor_penalty,
            l1_cost=portfolio_l1_cost,
            gross_limit=portfolio_gross_limit,
            pos_cap=portfolio_pos_cap,
            holding_days=portfolio_holding_days,
        )

        # Tool 5: aversión epistémica positiva kappa > 0 (+ escalas positivas en v2)
        self.epistemic_kappa_raw = nn.Parameter(
            torch.tensor(_inv_softplus(epistemic_kappa_init), dtype=torch.float32)
        )
        if self.is_v2:
            self.epistemic_scale_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(
                    [
                        _inv_softplus(0.25),
                        _inv_softplus(0.002),
                        _inv_softplus(0.002),
                        _inv_softplus(0.01),
                        _inv_softplus(0.01),
                    ],
                    dtype=torch.float32,
                )
            )
        else:
            self.epistemic_scale_raw = None

        # Proyecciones exactas de deltas (cero bypass crudo de h + MLPs 2L en escalares)
        self.tool0_proj = nn.Linear(hidden_dim + (2 if self.is_v2 else 1), hidden_dim)
        self.tool1_proj = nn.Linear(hidden_dim + 1, hidden_dim)
        self.tool2_proj = nn.Linear(hidden_dim + (2 if self.is_v2 else 1), hidden_dim)
        self.tool3_proj = _make_scalar_tool_mlp(7, scalar_mid, hidden_dim)
        self.tool4_proj = _make_scalar_tool_mlp(7, scalar_mid, hidden_dim)
        self.tool5_proj = _make_scalar_tool_mlp(8 if self.is_v2 else 6, scalar_mid, hidden_dim)

        # Herramientas ortogonales v2 (T6, T7, T8, T9)
        if self.is_v2:
            # T6: cross_sectional_rank_calibrator (10 escalares -> 2L MLP -> D)
            self.tool6_proj: nn.Module | None = _make_scalar_tool_mlp(10, scalar_mid, hidden_dim)

            # T7: cross_modal_conflict_arbiter (sin macro en conflicto; release age[:,2]<=1)
            t7_dir_dim = min(32, hidden_dim)
            self.t7_age_rate_raw: nn.Parameter | None = nn.Parameter(
                torch.full((1, self.n_modalities), _inv_softplus(0.15), dtype=torch.float32)
            )
            self.t7_mod_prec: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, self.n_modalities, dtype=torch.float32)
            )
            self.t7_dir_proj: nn.Linear | None = nn.Linear(hidden_dim, t7_dir_dim)
            self.t7_vote_head: nn.Linear | None = nn.Linear(t7_dir_dim, 1)
            self.tool7_proj: nn.Module | None = nn.Linear(hidden_dim + 8, hidden_dim)

            # T8: regime_stress_counterfactual (delega en CounterfactualStressSimulator compartido)
            self.cf_sim: CounterfactualStressSimulator | None = CounterfactualStressSimulator(
                pos_cap=portfolio_pos_cap,
                softmin_beta=cf_softmin_beta,
                flip_tau=cf_flip_tau,
                placebo_mode=cf_placebo_mode,
            )
            self.tool8_proj: nn.Module | None = _make_scalar_tool_mlp(
                CF_TRACE_DIM, scalar_mid, hidden_dim
            )

            # T9: working_memory_scratchpad_ops (sobre cognitive_notes [8, D], sin Gram-Schmidt)
            t9_attn_dim = max(16, self.core_dim // 2)
            self.t9_attn_dim = t9_attn_dim
            self.t9_h_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim)
            self.t9_note_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim)
            self.t9_slot_queries: nn.Parameter | None = nn.Parameter(
                torch.randn(self.n_notes, hidden_dim) / math.sqrt(float(hidden_dim))
            )
            self.t9_write_q: nn.Linear | None = nn.Linear(hidden_dim, t9_attn_dim)
            self.t9_write_k: nn.Linear | None = nn.Linear(hidden_dim, t9_attn_dim)
            self.t9_write_v: nn.Linear | None = nn.Linear(hidden_dim, hidden_dim)
            self.t9_write_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim)
            self.t9_nov_gamma: nn.Parameter | None = nn.Parameter(
                torch.tensor(_inv_softplus(2.0), dtype=torch.float32)
            )
            self.t9_nov_bias: nn.Parameter | None = nn.Parameter(
                torch.tensor(-0.5, dtype=torch.float32)
            )
            self.t9_out_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim)
            self.t9_read_q: nn.Linear | None = nn.Linear(hidden_dim, t9_attn_dim)
            self.t9_read_k: nn.Linear | None = nn.Linear(hidden_dim, t9_attn_dim)
            self.t9_read_v: nn.Linear | None = nn.Linear(hidden_dim, hidden_dim)
            self.tool9_proj: nn.Module | None = nn.Linear(hidden_dim + 2, hidden_dim)
        else:
            self.tool6_proj = None
            self.t7_age_rate_raw = None
            self.t7_mod_prec = None
            self.t7_dir_proj = None
            self.t7_vote_head = None
            self.tool7_proj = None
            self.cf_sim = None
            self.tool8_proj = None
            self.t9_attn_dim = 0
            self.t9_h_norm = None
            self.t9_note_norm = None
            self.t9_slot_queries = None
            self.t9_write_q = None
            self.t9_write_k = None
            self.t9_write_v = None
            self.t9_write_norm = None
            self.t9_nov_gamma = None
            self.t9_nov_bias = None
            self.t9_out_norm = None
            self.t9_read_q = None
            self.t9_read_k = None
            self.t9_read_v = None
            self.tool9_proj = None

        # LayerNorm unit-RMS individual por herramienta (iguala escala entre herramientas)
        self.tool_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.n_tools)])

    def estimate_hypothesis(
        self,
        h: torch.Tensor,
        *,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Construye una hipótesis diferenciable compacta `(ret, alpha, vol, epist)` desde `h`."""
        _stable_calc_dtype(h.dtype)
        n_assets = h.shape[0]
        raw = self.probe_head(self.probe_norm(h)).view(n_assets, self.n_h, 3)
        ret = raw[..., 0]
        if fm8_partition_ids is not None and n_assets > 0:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                fm8_partitioned_weighted_mean,
            )

            ones_w = torch.ones(n_assets, device=h.device, dtype=torch.float64)
            ret_mean = fm8_partitioned_weighted_mean(
                ret, ones_w, fm8_partition_ids=fm8_partition_ids
            )
            alpha = ret - ret_mean
        else:
            alpha = ret - ret.mean(dim=0, keepdim=True)
        log_vol = torch.clamp(raw[..., 1] - 3.9, min=-6.0, max=0.5)
        vol = torch.exp(log_vol)
        epist = F.softplus(raw[..., 2]) * 0.02
        return dict(
            pred_return=ret,
            alpha=alpha,
            vol_pred=vol,
            epistemic_error=epist,
        )

    def compute_probe_aux_loss(
        self,
        hypothesis: dict[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Pérdida auxiliar supervisada para `probe_head` (evita hipótesis sin supervisar)."""
        pred_ret = hypothesis["pred_return"]
        epist = hypothesis["epistemic_error"]
        device, dtype = pred_ret.device, pred_ret.dtype
        calc_dtype = _stable_calc_dtype(dtype)

        y = targets.to(device=device, dtype=calc_dtype)
        if y.ndim == 1:
            y = y.unsqueeze(-1).expand(-1, pred_ret.shape[-1])
        n_h = min(y.shape[-1], pred_ret.shape[-1])
        p_h = pred_ret[:, :n_h].to(dtype=calc_dtype)
        y_h = y[:, :n_h]
        fin = torch.isfinite(y_h)
        fin_f = fin.to(dtype=calc_dtype)
        cnt = fin_f.sum().clamp_min(1.0)
        y_safe = torch.where(fin, y_h, torch.zeros_like(y_h))
        p_safe = torch.where(fin, p_h, torch.zeros_like(p_h))

        huber_el = F.huber_loss(p_safe, y_safe, reduction="none", delta=0.03) * fin_f
        loss_ret = huber_el.sum() / cnt

        # Calibración de incertidumbre epistémica frente al error absoluto real
        e_h = epist[:, :n_h].to(dtype=calc_dtype)
        abs_err = (y_safe - p_safe.detach()).abs()
        loss_epist = (F.huber_loss(e_h, abs_err, reduction="none", delta=0.02) * fin_f).sum() / cnt

        # Término IC transversal en el horizonte principal
        p0 = p_safe[:, 0]
        y0 = y_safe[:, 0]
        f0 = fin[:, 0]
        f0_cnt = f0.to(dtype=calc_dtype).sum().clamp_min(1.0)
        p0_c = torch.where(f0, p0 - p0.sum() / f0_cnt, torch.zeros_like(p0))
        y0_c = torch.where(f0, y0 - y0.sum() / f0_cnt, torch.zeros_like(y0))
        corr = (p0_c * y0_c).sum() / (p0_c.norm().clamp_min(1e-6) * y0_c.norm().clamp_min(1e-6))
        loss_ic = torch.where(f0_cnt > 1.5, 1.0 - corr, torch.zeros_like(corr))
        return (5.0 * loss_ret + 0.5 * loss_ic + 2.0 * loss_epist).to(dtype=dtype)

    def prepare_factor_cache(
        self,
        *,
        n_assets: int,
        device: torch.device,
        dtype: torch.dtype,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        ridge: float = 1e-3,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool = False,
    ) -> dict[str, object]:
        """Precalcula normalizaciones, Gram y operadores ridge 1 sola vez por sesión (hoisted)."""
        calc_dtype = _stable_calc_dtype(dtype)
        cache: dict[str, object] = dict(
            decomp_b_n=None,
            decomp_proj=None,
            exp_z=None,
            port_b_mat=None,
            port_s_max2=None,
            cf_b_n=None,
            cf_b_proj=None,
            cf_r_n=None,
            cf_r_proj=None,
            cf_r_row=None,
        )
        if n_assets <= 1:
            return cache

        has_exp = exposures is not None and exposures.shape[-1] > 0
        has_rmt = rmt_loadings is not None and rmt_loadings.shape[-1] > 0

        # F4-AUD-2: Under FM-8 isolation, NEVER build global unpartitioned cross-market matrices;
        # hoist ONLY FM-8-isolated 128-bucket counterfactual operators (`0` host syncs, `0-ULP`).
        if fm8_partition_ids is not None:
            cache["_cf_single_part_parity"] = bool(single_part_legacy_parity)
            if self.is_v2 and (has_exp or has_rmt):
                from .mor_loom_pc import _prepare_cf_factor_cache_fm8

                cf_cache = _prepare_cf_factor_cache_fm8(
                    exposures=exposures,
                    rmt_loadings=rmt_loadings,
                    fm8_partition_ids=fm8_partition_ids,
                    n_assets=n_assets,
                    ridge=ridge,
                    device=device,
                    dtype=calc_dtype,
                )
                cache.update(cf_cache)
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, vp, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            cnt_b = torch.zeros(_FM8_NUM_BUCKETS, device=device, dtype=torch.float64).scatter_add(
                0, p_safe, vp.to(dtype=torch.float64)
            )
            has_b = vp & (cnt_b[p_safe] >= 2.0)
            cache["_fm8_vp"] = vp
            cache["_fm8_p_safe"] = p_safe
            cache["_fm8_cnt_b"] = cnt_b
            cache["_fm8_has_b"] = has_b
            if has_exp and self.portfolio_layer.factor_penalty > 0.0 and exposures is not None:
                nf_e = int(exposures.shape[-1])
                exp_c = torch.where(
                    has_b.unsqueeze(-1),
                    torch.nan_to_num(
                        exposures.detach().to(device=device, dtype=torch.float64),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ),
                    0.0,
                )
                idx_ef = p_safe.unsqueeze(-1).expand(n_assets, nf_e)
                zeros_ef = torch.zeros((_FM8_NUM_BUCKETS, nf_e), device=device, dtype=torch.float64)
                sum_eb = zeros_ef.scatter_add(0, idx_ef, exp_c)
                mean_er = (sum_eb / cnt_b.clamp_min(1.0).unsqueeze(-1))[p_safe]
                b_cent = torch.where(has_b.unsqueeze(-1), exp_c - mean_er, 0.0)
                sq_eb = zeros_ef.scatter_add(0, idx_ef, b_cent * b_cent)
                col_n = torch.sqrt(sq_eb[p_safe] + 1e-12)
                cache["_fm8_port_b_mat"] = torch.where(
                    col_n > 1e-6, b_cent / col_n, torch.zeros_like(b_cent)
                )
                cache["_fm8_port_idx_ef"] = idx_ef
            if has_exp or has_rmt:
                dc = _build_fm8_decomp_cache(
                    exposures, rmt_loadings, fm8_partition_ids, n_assets, ridge, device
                )
                if dc is not None:
                    cache["_fm8_decomp_op"] = dc
            return cache

        exp_c_s: torch.Tensor | None = None
        exp_z: torch.Tensor | None = None
        if has_exp:
            if not (exposures is not None):
                raise RuntimeError("Invariant violation: exposures is not None")
            exp_s = torch.nan_to_num(
                exposures.detach().to(device=device, dtype=calc_dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            exp_c_s = exp_s - exp_s.mean(dim=0, keepdim=True)
            exp_std = exp_c_s.std(dim=0, unbiased=True, keepdim=True).clamp_min(1e-4)
            exp_z = exp_c_s / exp_std
            cache["exp_z"] = exp_z

            if self.portfolio_layer.factor_penalty > 0.0:
                b_norm = exp_c_s.norm(dim=0, keepdim=True).clamp_min(1e-4)
                b_mat = exp_c_s / b_norm
                gram_p = b_mat.detach().T @ b_mat.detach()
                s_max2 = _spectral_norm_sq_psd(gram_p, n_iters=5).clamp_min(1.0)
                cache["port_b_mat"] = b_mat
                cache["port_s_max2"] = s_max2

        decomp_cols: list[torch.Tensor] = []
        if exp_z is not None:
            decomp_cols.append(exp_z)
        if has_rmt:
            if not (rmt_loadings is not None):
                raise RuntimeError("Invariant violation: rmt_loadings is not None")
            rmt_s = torch.nan_to_num(
                rmt_loadings.detach().to(device=device, dtype=calc_dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            rmt_c = rmt_s - rmt_s.mean(dim=0, keepdim=True)
            rmt_z = rmt_c / rmt_c.std(dim=0, unbiased=True, keepdim=True).clamp_min(1e-4)
            decomp_cols.append(rmt_z)

        if decomp_cols:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                b_n = torch.cat(decomp_cols, dim=-1)
                n_f = b_n.shape[-1]
                gram_d = b_n.T @ b_n + ridge * torch.eye(n_f, device=device, dtype=calc_dtype)
                proj_op, _ = torch.linalg.solve_ex(gram_d, b_n.T, check_errors=False)  # [F, N]
                cache["decomp_b_n"] = b_n
                cache["decomp_proj"] = proj_op

        # En v2 izamos también los operadores del simulador contrafactual (cero solve_ex en bucle K)
        if self.is_v2 and (has_exp or has_rmt):
            cf_cache = prepare_cf_factor_cache(
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                ridge=ridge,
                device=device,
                dtype=calc_dtype,
            )
            cache.update(cf_cache)

        return cache

    def derive_sector_key(
        self,
        *,
        factor_cache: dict[str, torch.Tensor | None] | None = None,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Proyección determinista equivariante de `[exposures, rmt_loadings]` en `R^D` para T1."""
        calc_dtype = _stable_calc_dtype(dtype)
        _check_optional_fp32(exposures, rmt_loadings)
        b_n: torch.Tensor | None = (
            factor_cache.get("decomp_b_n") if factor_cache is not None else None
        )
        if b_n is None:
            cols: list[torch.Tensor] = []
            if exposures is not None and exposures.ndim == 2 and exposures.shape[-1] > 0:
                cols.append(
                    torch.nan_to_num(
                        exposures.detach().to(device=device, dtype=calc_dtype),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                )
            if rmt_loadings is not None and rmt_loadings.ndim == 2 and rmt_loadings.shape[-1] > 0:
                cols.append(
                    torch.nan_to_num(
                        rmt_loadings.detach().to(device=device, dtype=calc_dtype),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                )
            if not cols:
                return None
            b_n = torch.cat(cols, dim=-1)
        else:
            b_n = b_n.detach().to(device=device, dtype=calc_dtype)

        f_tot = b_n.shape[-1]
        col_idx = torch.arange(1, f_tot + 1, device=device, dtype=calc_dtype).unsqueeze(-1)
        freq = self.sector_basis_freq.to(device=device, dtype=calc_dtype).unsqueeze(0)  # [1, D]
        phase = self.sector_basis_phase.to(device=device, dtype=calc_dtype).unsqueeze(0)  # [1, D]
        basis = torch.cos(col_idx * freq + phase) / math.sqrt(float(max(f_tot, 1)))  # [F, D]
        return (b_n @ basis).to(dtype=dtype)

    @staticmethod
    def _clip_mad_residuals(h_c_s: torch.Tensor) -> torch.Tensor:
        """Recorta residuos extremos `h_c` a `±6*MAD` pre-OLS (seguro ante límites CN/halts)."""
        if h_c_s.shape[0] < 4:
            return h_c_s
        from .blackwell_fp32_kernels_v2 import deterministic_median

        h_det = h_c_s.detach()
        med = deterministic_median(h_det, dim=0, keepdim=True)
        mad = deterministic_median((h_det - med).abs(), dim=0, keepdim=True) * 1.4826
        std_fb = h_det.std(dim=0, unbiased=False, keepdim=True)
        scale = torch.where(mad > 1e-5, mad, std_fb).clamp_min(1e-4)
        lim = 6.0 * scale
        return med + torch.clamp(h_c_s - med, min=-lim, max=lim)

    @staticmethod
    def decompose_factors(
        h: torch.Tensor,
        *,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        ridge: float = 1e-3,
        factor_cache: dict[str, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tool 0: proyección ortogonal exacta en GPU con recorte robusto `±6*MAD` pre-OLS."""
        _check_optional_fp32(h, exposures, rmt_loadings)
        n_assets = h.shape[0]
        device, dtype = h.device, h.dtype
        solve_dtype = _stable_calc_dtype(dtype)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_s = h.to(dtype=solve_dtype)
            h_fit = DifferentiableQuantToolbox._clip_mad_residuals(h_s)
            h_center_s = h_fit.mean(dim=0, keepdim=True)
            h_c_fit = h_fit - h_center_s
            h_center = h_center_s.to(dtype=dtype)

            if factor_cache is not None:
                b_n_cached = factor_cache.get("decomp_b_n")
                proj_cached = factor_cache.get("decomp_proj")
                if b_n_cached is None or proj_cached is None or n_assets <= 1:
                    return h_center.expand_as(h), h - h_center
                sys_proj = (b_n_cached @ (proj_cached @ h_c_fit)).to(dtype=dtype)
                h_sys = h_center + sys_proj
                return h_sys, h - h_sys

            factor_cols: list[torch.Tensor] = []
            if exposures is not None and exposures.shape[-1] > 0:
                factor_cols.append(exposures.to(device=device, dtype=solve_dtype))
            if rmt_loadings is not None and rmt_loadings.shape[-1] > 0:
                factor_cols.append(rmt_loadings.to(device=device, dtype=solve_dtype))

            if not factor_cols or n_assets <= 1:
                return h_center.expand_as(h), h - h_center

            b_raw = torch.cat(factor_cols, dim=-1)
            b_s = torch.nan_to_num(b_raw, nan=0.0, posinf=0.0, neginf=0.0)
            b_c = b_s - b_s.mean(dim=0, keepdim=True)
            b_std = b_c.std(dim=0, unbiased=True, keepdim=True).clamp_min(1e-4)
            b_n = b_c / b_std
            n_f = b_n.shape[-1]
            gram = b_n.T @ b_n + ridge * torch.eye(n_f, device=device, dtype=solve_dtype)
            beta, _ = torch.linalg.solve_ex(gram, b_n.T @ h_c_fit, check_errors=False)
            sys_proj = (b_n @ beta).to(dtype=dtype)
        h_sys = h_center + sys_proj
        h_idio = h - h_sys
        return h_sys, h_idio

    @staticmethod
    def lookup_hrr_memory(
        h: torch.Tensor,
        hrr_memory: HRRModernHopfieldMemory | None = None,
        *,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
        fallback_ood: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tool 1: delega en `hrr_memory.retrieve` enlazando `regime_key` y `sector_key`."""
        _stable_calc_dtype(h.dtype)
        if fallback_ood is not None:
            _stable_calc_dtype(fallback_ood.dtype)
        if regime_key is not None:
            _stable_calc_dtype(regime_key.dtype)
        if sector_key is not None:
            _stable_calc_dtype(sector_key.dtype)
        n_assets = h.shape[0]
        device, dtype = h.device, h.dtype
        if hrr_memory is None:
            zero_ood = (
                torch.zeros(n_assets, device=device, dtype=dtype)
                if fallback_ood is None
                else fallback_ood.to(device=device, dtype=dtype)
            )
            return torch.zeros_like(h), zero_ood

        param_dtype = hrr_memory.out_proj.weight.dtype
        h_in = h if h.dtype == param_dtype else h.to(dtype=param_dtype)
        res = hrr_memory.retrieve(h_in, regime_key=regime_key, sector_key=sector_key)
        retrieved = res["retrieved"].to(device=device, dtype=dtype)
        ood_out = res["ood_energy"].to(device=device, dtype=dtype)
        if fallback_ood is not None:
            ood_out = torch.maximum(ood_out, fallback_ood.to(device=device, dtype=dtype))
        return retrieved, ood_out

    def run_hypergraph_spillover(
        self,
        h: torch.Tensor,
        hypergraph: RMTSpilloverHypergraph | None = None,
        *,
        rmt_loadings: torch.Tensor | None = None,
        return_peer_disp: bool = False,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tool 2: propagación transversal `O(N*K)` + radar de dispersión de pares `peer_disp`."""
        _check_optional_fp32(h, rmt_loadings)
        hg = hypergraph if hypergraph is not None else self.hypergraph
        out = h
        n_assets = int(h.shape[0])
        calc_dtype = _stable_calc_dtype(h.dtype)
        scale = 1.0 / math.sqrt(float(hg.hidden_dim))

        if fm8_partition_ids is not None:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, vp, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, h.device)
            vp_col = vp.unsqueeze(-1)
            out = torch.where(vp_col, _double_where_finite(out), torch.zeros_like(out))
            logits = (hg.node_norm(out) @ hg.edge_queries.to(dtype=h.dtype).T) * scale
            if rmt_loadings is not None and rmt_loadings.shape[-1] == hg.rmt_dim:
                rmt_in = _double_where_finite(rmt_loadings.to(device=h.device, dtype=h.dtype))
                rmt_in = torch.where(vp_col, rmt_in, torch.zeros_like(rmt_in))
            else:
                rmt_in = torch.zeros((n_assets, hg.rmt_dim), device=h.device, dtype=h.dtype)
            logits = logits + hg.rmt_proj(rmt_in)
            inc = torch.where(vp_col, torch.softmax(logits, dim=-1), torch.zeros_like(logits))
            k_edges = int(inc.shape[1])
            d_hid = int(out.shape[1])
            deg_b = torch.zeros(
                (_FM8_NUM_BUCKETS, k_edges), device=h.device, dtype=torch.float64
            ).scatter_add(0, p_safe.unsqueeze(-1).expand(n_assets, k_edges), inc.to(torch.float64))
            inc_norm64 = torch.where(
                vp_col,
                inc.to(torch.float64) / deg_b.clamp_min(1e-6)[p_safe],
                torch.zeros((n_assets, k_edges), device=h.device, dtype=torch.float64),
            )
            idx_3d = p_safe.view(n_assets, 1, 1).expand(n_assets, k_edges, d_hid)
            out_s = hg.out_scale.to(dtype=out.dtype)
            for _ in range(hg.n_rounds):
                v_raw = F.silu(hg.msg_in(hg.node_norm(out)))
                v = torch.where(vp_col, v_raw, torch.zeros_like(v_raw))
                contrib = inc_norm64.unsqueeze(-1) * v.to(torch.float64).unsqueeze(1)
                edge_b = torch.zeros(
                    (_FM8_NUM_BUCKETS, k_edges, d_hid), device=h.device, dtype=torch.float64
                ).scatter_add(0, idx_3d, contrib)
                msg_in = torch.einsum("nk,nkd->nd", inc.to(torch.float64), edge_b[p_safe]).to(
                    out.dtype
                )
                out = torch.where(vp_col, out + out_s * hg.msg_out(msg_in), torch.zeros_like(out))
            inc_c = inc.to(dtype=calc_dtype)
            ent_per_asset = torch.where(
                vp,
                -(inc_c * torch.log(inc_c.clamp_min(1e-8))).sum(dim=-1),
                torch.zeros((n_assets,), device=h.device, dtype=calc_dtype),
            ).to(dtype=h.dtype)
            if not return_peer_disp:
                return out, ent_per_asset
            out64 = out.to(dtype=torch.float64)
            em_b = torch.zeros(
                (_FM8_NUM_BUCKETS, k_edges, d_hid), device=h.device, dtype=torch.float64
            ).scatter_add(0, idx_3d, inc_norm64.unsqueeze(-1) * out64.unsqueeze(1))
            em2_b = torch.zeros(
                (_FM8_NUM_BUCKETS, k_edges, d_hid), device=h.device, dtype=torch.float64
            ).scatter_add(0, idx_3d, inc_norm64.unsqueeze(-1) * out64.square().unsqueeze(1))
            evar_b = (em2_b - em_b.square()).clamp_min(0.0).mean(dim=-1)  # [128, K]
            peer_disp = torch.where(
                vp,
                (inc.to(torch.float64) * evar_b[p_safe]).sum(dim=-1).clamp_min(0.0),
                torch.zeros((n_assets,), device=h.device, dtype=torch.float64),
            ).to(dtype=h.dtype)
            return out, ent_per_asset, peer_disp

        logits = (hg.node_norm(out) @ hg.edge_queries.T) * scale
        if rmt_loadings is not None and rmt_loadings.shape[-1] == hg.rmt_dim:
            rmt_in = rmt_loadings.to(device=h.device, dtype=h.dtype)
        else:
            rmt_in = torch.zeros((h.shape[0], hg.rmt_dim), device=h.device, dtype=h.dtype)
        logits = logits + hg.rmt_proj(rmt_in)
        inc = torch.softmax(logits, dim=-1)  # [N, K]
        edge_deg = inc.sum(dim=0, keepdim=True).clamp_min(1e-6)
        inc_norm = inc / edge_deg

        for _ in range(hg.n_rounds):
            v = F.silu(hg.msg_in(hg.node_norm(out)))
            edge_state = inc_norm.T @ v
            node_msg = hg.msg_out(inc @ edge_state)
            out = out + hg.out_scale.to(dtype=out.dtype) * node_msg

        inc_c = inc.to(dtype=calc_dtype)
        ent_per_asset = -(inc_c * torch.log(inc_c.clamp_min(1e-8))).sum(dim=-1).to(dtype=h.dtype)
        if not return_peer_disp:
            return out, ent_per_asset

        inc_norm_c = inc_norm.to(dtype=calc_dtype)
        out_c = out.to(dtype=calc_dtype)
        edge_mean = inc_norm_c.T @ out_c
        edge_m2 = inc_norm_c.T @ out_c.pow(2)
        edge_var = (edge_m2 - edge_mean.pow(2)).clamp_min(0.0).mean(dim=-1)  # [K]
        peer_disp = (inc_c @ edge_var).clamp_min(0.0).to(dtype=h.dtype)  # [N]
        return out, ent_per_asset, peer_disp

    def verify_structure(
        self,
        pred_k: dict[str, torch.Tensor],
        *,
        exposures: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        factor_cache: dict[str, torch.Tensor | None] | None = None,
        horizon_mask: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tool 3: invariantes financieros estructurales respetando `horizon_mask` (P0-4)."""
        ret = pred_k["pred_return"]
        alpha = pred_k["alpha"]
        vol = pred_k["vol_pred"]
        _stable_calc_dtype(ret.dtype)
        _stable_calc_dtype(alpha.dtype)
        _stable_calc_dtype(vol.dtype)
        if isinstance(pred_k.get("quantiles"), torch.Tensor):
            _stable_calc_dtype(pred_k["quantiles"].dtype)
        if exposures is not None:
            _stable_calc_dtype(exposures.dtype)
        if ood_energy is not None:
            _stable_calc_dtype(ood_energy.dtype)
        n_assets, n_h = ret.shape
        device, dtype = ret.device, ret.dtype

        if horizon_mask is not None:
            h_mask = (horizon_mask.to(device=device).reshape(-1)[:n_h] > 0.5).to(dtype=dtype)
        else:
            h_mask = torch.ones(n_h, device=device, dtype=dtype)
        h_sum = h_mask.sum().clamp_min(1.0)

        # 1) Coherencia multi-horizonte en escala sqrt(h) (cero penalización en inactivos!)
        if n_h >= 2:
            scales = self.horizon_scales[:n_h].to(device=device, dtype=dtype)
            norm_ret = ret / scales.unsqueeze(0)
            pair_mask = h_mask[:-1] * h_mask[1:]
            pair_sum = pair_mask.sum()
            has_pairs = (pair_sum > 0.5).to(dtype=dtype)
            diffs_sq = (norm_ret[:, 1:] - norm_ret[:, :-1]) ** 2
            e_hor = (
                (diffs_sq * pair_mask.unsqueeze(0)).sum(dim=-1) / pair_sum.clamp_min(1.0)
            ) * has_pairs
        else:
            e_hor = torch.zeros(n_assets, device=device, dtype=dtype)

        # 2) Consistencia CDF/volatilidad respetando `horizon_mask` + asimetría de colas
        if "quantiles" in pred_k and pred_k["quantiles"] is not None:
            q = pred_k["quantiles"]
            cross_h = F.relu(q[..., :-1] - q[..., 1:]).pow(2).mean(dim=-1)  # [N, H]
            cross_viol = (cross_h * h_mask.unsqueeze(0)).sum(dim=-1) / h_sum
            if q.shape[-1] >= 9:
                iqr_sigma = (q[..., 6] - q[..., 2]) / 2.5631
                q_lo, q_med, q_hi = q[:, 0, 2], q[:, 0, 4], q[:, 0, 6]
            else:
                iqr_sigma = (q[..., -1] - q[..., 0]) / 2.5631
                q_lo, q_med, q_hi = q[:, 0, 0], q[:, 0, q.shape[-1] // 2], q[:, 0, -1]
            vol_match = (((iqr_sigma - vol) ** 2) * h_mask.unsqueeze(0)).sum(dim=-1) / h_sum
            e_cdf_vol = cross_viol + vol_match
            tail_skew = torch.tanh(
                ((q_hi - q_med) - (q_med - q_lo)) / (iqr_sigma[:, 0].abs().clamp_min(1e-4) + 1e-4)
            )
        else:
            ratio_rv = ret.abs() / vol.clamp_min(1e-4)
            e_cdf_vol = (((ratio_rv - 1.0).pow(2)) * h_mask.unsqueeze(0)).sum(dim=-1) / h_sum * 0.01
            tail_skew = torch.tanh((ret[:, 0] - alpha[:, 0]) / vol[:, 0].clamp_min(1e-4))

        # 3) Desviación transversal media-cero + penalización de ortogonalidad factorial
        a0 = alpha[:, 0]
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, valid_p, p_safe_b = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            vp_f = valid_p.to(dtype=torch.float64)
            a0_64 = torch.where(valid_p, a0.to(dtype=torch.float64), torch.zeros_like(vp_f))
            cnt_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            cnt_b.scatter_add_(0, p_safe_b, vp_f)
            asum_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            asum_b.scatter_add_(0, p_safe_b, a0_64)
            amean_b = asum_b / cnt_b.clamp_min(1.0)
            cs_mean_i = amean_b.index_select(0, p_safe_b)
            cs_dev = torch.where(valid_p, a0_64 - cs_mean_i, torch.zeros_like(vp_f)).to(dtype=dtype)
            mean_pen = torch.where(valid_p, cs_mean_i.pow(2), torch.zeros_like(vp_f)).to(
                dtype=dtype
            )
            if exposures is not None and exposures.shape[-1] > 0:
                b64 = exposures.to(device=device, dtype=torch.float64)
                k_f = int(b64.shape[-1])
                b64_v = torch.where(valid_p.unsqueeze(-1), b64, torch.zeros_like(b64))
                idx_bk = p_safe_b.unsqueeze(-1).expand(n_assets, k_f)
                bsum_b = torch.zeros((_FM8_NUM_BUCKETS, k_f), device=device, dtype=torch.float64)
                bsum_b.scatter_add_(0, idx_bk, b64_v)
                bmean_b = bsum_b / cnt_b.unsqueeze(-1).clamp_min(1.0)
                bc = torch.where(
                    valid_p.unsqueeze(-1), b64_v - bmean_b.index_select(0, p_safe_b), 0.0
                )
                bss_b = torch.zeros((_FM8_NUM_BUCKETS, k_f), device=device, dtype=torch.float64)
                bss_b.scatter_add_(0, idx_bk, bc.pow(2))
                bvar_b = bss_b / (cnt_b.unsqueeze(-1) - 1.0).clamp_min(1.0)
                bstd_b = torch.sqrt(bvar_b.clamp_min(1e-8))
                bn = bc / bstd_b.index_select(0, p_safe_b)
                fsum_b = torch.zeros((_FM8_NUM_BUCKETS, k_f), device=device, dtype=torch.float64)
                fsum_b.scatter_add_(0, idx_bk, bn * a0_64.unsqueeze(-1))
                fproj_b = fsum_b / cnt_b.unsqueeze(-1).clamp_min(1.0)
                fpen_b = torch.where(
                    cnt_b > 1.0,
                    fproj_b.pow(2).mean(dim=-1),
                    torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64),
                )
                fac_pen = torch.where(
                    valid_p, fpen_b.index_select(0, p_safe_b), torch.zeros_like(vp_f)
                ).to(dtype=dtype)
            else:
                fac_pen = torch.zeros(n_assets, device=device, dtype=dtype)
        else:
            cs_mean = a0.mean()
            cs_dev = a0 - cs_mean
            mean_pen = cs_mean.pow(2).expand(n_assets)
            exp_z_cached = factor_cache.get("exp_z") if factor_cache is not None else None
            if exp_z_cached is not None and n_assets > 1:
                b_n = exp_z_cached.to(dtype=dtype)
                fac_proj = (b_n.T @ a0) / float(max(n_assets, 1))
                fac_pen = (fac_proj**2).mean().expand(n_assets)
            elif (
                factor_cache is None
                and exposures is not None
                and exposures.shape[-1] > 0
                and n_assets > 1
            ):
                b = exposures.to(device=device, dtype=dtype)
                b_c = b - b.mean(dim=0, keepdim=True)
                b_n = b_c / b_c.std(dim=0, unbiased=True, keepdim=True).clamp_min(1e-4)
                fac_proj = (b_n.T @ a0) / float(max(n_assets, 1))
                fac_pen = (fac_proj**2).mean().expand(n_assets)
            else:
                fac_pen = torch.zeros(n_assets, device=device, dtype=dtype)
        e_cs = mean_pen + fac_pen

        # 4) Anclaje epistémico OOD
        if ood_energy is not None:
            ood = ood_energy.to(device=device, dtype=dtype).clamp_min(0.0)
            e_ood = ood * (a0**2)
        else:
            e_ood = torch.zeros(n_assets, device=device, dtype=dtype)

        e_total = e_hor + e_cdf_vol + e_cs + e_ood
        feats = torch.stack(
            [
                torch.log1p(e_hor.clamp_min(0.0)),
                torch.log1p(e_cdf_vol.clamp_min(0.0)),
                torch.tanh(cs_dev * 20.0),
                torch.log1p(e_cs.clamp_min(0.0)),
                torch.log1p(e_ood.clamp_min(0.0)),
                torch.log1p(e_total.clamp_min(0.0)),
                tail_skew,
            ],
            dim=-1,
        )
        return feats, e_total

    def run_portfolio_feasibility(
        self,
        mu: torch.Tensor,
        *,
        vol: torch.Tensor | None = None,
        exposures: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        holding_days: float | None = None,
        liq_pct: torch.Tensor | None = None,
        factor_cache: dict[str, torch.Tensor | None] | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Tool 4: FISTA `P+` 1.9ms Triton fast path (`aux_req_grad==False` garantizado, P0-5)."""
        _check_optional_fp32(mu, vol, exposures, w_prev, liq_pct)
        layer = self.portfolio_layer
        n_assets = mu.shape[0]
        device, dtype = mu.device, mu.dtype
        if n_assets <= 1:
            return torch.zeros_like(mu)

        calc_dtype = _stable_calc_dtype(dtype)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            # P0-5: desconectar vol, liq_pct, w_prev y exposures -> garantiza ruta Triton FISTA
            vol_base = (
                torch.full((n_assets,), 0.02, device=device, dtype=calc_dtype)
                if vol is None
                else torch.nan_to_num(
                    vol.detach().to(device=device, dtype=calc_dtype),
                    nan=0.02,
                    posinf=1.0,
                    neginf=1e-4,
                ).clamp_min(1e-4)
            )
            if liq_pct is not None:
                liq_d = torch.nan_to_num(
                    liq_pct.detach().to(device=device, dtype=calc_dtype),
                    nan=0.5,
                    posinf=1.0,
                    neginf=0.0,
                ).clamp(0.0, 1.0)
                vol_eff = vol_base * (1.0 + 1.5 * (1.0 - liq_d).pow(2))
            else:
                vol_eff = vol_base

            w_prev_d = (
                None
                if w_prev is None
                else torch.nan_to_num(
                    w_prev.detach().to(device=device, dtype=calc_dtype),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            )
            exp_d = (
                None
                if exposures is None
                else exposures.detach().to(device=device, dtype=calc_dtype)
            )

            eff_holding = (
                float(layer.holding_days) if holding_days is None else max(float(holding_days), 1.0)
            )
            if fm8_partition_ids is not None:
                # F4-AUD-2: Zero-sync 128-bucket per-FM-8-partition FP64 FISTA (`0-ULP` isolated!)
                from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

                _fc = factor_cache if factor_cache is not None else {}
                vp_c = _fc.get("_fm8_vp")
                p_safe_c = _fc.get("_fm8_p_safe")
                cnt_b_c = _fc.get("_fm8_cnt_b")
                has_b_c = _fc.get("_fm8_has_b")
                if (
                    isinstance(vp_c, torch.Tensor)
                    and isinstance(p_safe_c, torch.Tensor)
                    and isinstance(cnt_b_c, torch.Tensor)
                    and isinstance(has_b_c, torch.Tensor)
                    and int(vp_c.shape[0]) == n_assets
                ):
                    vp, p_safe, cnt_b, has_b = vp_c, p_safe_c, cnt_b_c, has_b_c
                else:
                    _, vp, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
                    cnt_b = torch.zeros(
                        _FM8_NUM_BUCKETS, device=device, dtype=torch.float64
                    ).scatter_add(0, p_safe, vp.to(dtype=torch.float64))
                    has_b = vp & (cnt_b[p_safe] >= 2.0)
                zeros_n = torch.zeros(n_assets, device=device, dtype=torch.float64)
                zeros_b = torch.zeros(_FM8_NUM_BUCKETS, device=device, dtype=torch.float64)
                cnt_b_clamped = cnt_b.clamp_min(1.0)
                mu64 = torch.where(has_b, _double_where_finite(mu.to(dtype=torch.float64)), zeros_n)
                var64 = torch.where(
                    has_b, vol_eff.to(dtype=torch.float64).clamp_min(1e-4).pow(2), zeros_n
                )
                w0_64 = (
                    zeros_n
                    if w_prev_d is None
                    else torch.where(has_b, w_prev_d.to(dtype=torch.float64), zeros_n)
                )
                max_var_b = zeros_b.scatter_reduce(0, p_safe, var64.detach(), reduce="amax")
                ra_f = float(layer.risk_aversion)
                fp_f = float(layer.factor_penalty)
                lip_row = ra_f * max_var_b[p_safe].clamp_min(1e-8)

                b_mat_c = _fc.get("_fm8_port_b_mat")
                idx_ef_c = _fc.get("_fm8_port_idx_ef")
                b_mat_fm8: torch.Tensor | None = None
                idx_ef: torch.Tensor | None = None
                zeros_bnf: torch.Tensor | None = None
                if (
                    isinstance(b_mat_c, torch.Tensor)
                    and int(b_mat_c.shape[0]) == n_assets
                    and fp_f > 0.0
                ):
                    b_mat_fm8 = b_mat_c
                    nf_e = int(b_mat_fm8.shape[-1])
                    idx_ef = (
                        idx_ef_c
                        if isinstance(idx_ef_c, torch.Tensor)
                        else p_safe.unsqueeze(-1).expand(n_assets, nf_e)
                    )
                    zeros_bnf = torch.zeros(
                        (_FM8_NUM_BUCKETS, nf_e), device=device, dtype=torch.float64
                    )
                    lip_row = lip_row + fp_f * float(nf_e)
                elif exp_d is not None and fp_f > 0.0 and int(exp_d.shape[-1]) > 0:
                    nf_e = int(exp_d.shape[-1])
                    exp_c = torch.where(
                        has_b.unsqueeze(-1),
                        torch.nan_to_num(
                            exp_d.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
                        ),
                        0.0,
                    )
                    idx_ef = p_safe.unsqueeze(-1).expand(n_assets, nf_e)
                    zeros_bnf = torch.zeros(
                        (_FM8_NUM_BUCKETS, nf_e), device=device, dtype=torch.float64
                    )
                    sum_eb = zeros_bnf.scatter_add(0, idx_ef, exp_c)
                    mean_er = (sum_eb / cnt_b_clamped.unsqueeze(-1))[p_safe]
                    b_cent = torch.where(has_b.unsqueeze(-1), exp_c - mean_er, 0.0)
                    sq_eb = zeros_bnf.scatter_add(0, idx_ef, b_cent * b_cent)
                    col_n = torch.sqrt(sq_eb[p_safe] + 1e-12)
                    b_mat_fm8 = torch.where(col_n > 1e-6, b_cent / col_n, torch.zeros_like(b_cent))
                    # Each partition's B_b has <= F unit-norm columns => spectral norm^2 <= F
                    lip_row = lip_row + fp_f * float(nf_e)

                step_r = 1.0 / lip_row.clamp_min(1e-4)
                ra_var = ra_f * var64
                thresh = step_r * (float(layer.l1_cost) / eff_holding)
                cap = float(layer.pos_cap)
                gross_lim = float(layer.gross_limit)
                w = w0_64.clone()
                y = w.clone()
                t_f = 1.0
                for _ in range(int(layer.steps)):
                    grad = ra_var * y - mu64
                    if b_mat_fm8 is not None and idx_ef is not None and zeros_bnf is not None:
                        bty_b = zeros_bnf.scatter_add(0, idx_ef, b_mat_fm8 * y.unsqueeze(-1))
                        grad = grad + fp_f * (b_mat_fm8 * bty_b[p_safe]).sum(dim=-1)
                    z_step = y - step_r * grad
                    # Elementwise L1 proximal around w0
                    diff_w0 = z_step - w0_64
                    w_next = torch.where(
                        has_b, w0_64 + torch.sign(diff_w0) * F.relu(diff_w0.abs() - thresh), zeros_n
                    )
                    # Per-bucket dollar-neutral + box + gross projection (0 syncs)
                    for _ in range(2):
                        w_sum_b = zeros_b.scatter_add(0, p_safe, w_next)
                        w_next = torch.where(
                            has_b,
                            (w_next - (w_sum_b / cnt_b_clamped)[p_safe]).clamp(-cap, cap),
                            zeros_n,
                        )
                    g_sum_b = zeros_b.scatter_add(0, p_safe, w_next.abs())
                    g_scale = gross_lim / g_sum_b[p_safe].clamp_min(gross_lim)
                    w_next = torch.where(has_b, w_next * g_scale, zeros_n)
                    t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
                    y = w_next + ((t_f - 1.0) / t_next) * (w_next - w)
                    w = w_next
                    t_f = t_next
                return w.to(dtype=dtype)
            if (
                factor_cache is not None
                and factor_cache.get("port_b_mat") is not None
                and factor_cache.get("port_s_max2") is not None
            ) or abs(eff_holding - float(layer.holding_days)) > 1e-9:
                # Reutilizar `port_b_mat`/`port_s_max2` izados o `holding_days` vía custom_op
                mu_c = mu.to(dtype=calc_dtype)
                var_diag = vol_eff.clamp_min(1e-4).pow(2)
                w0 = (
                    torch.zeros(n_assets, device=device, dtype=calc_dtype)
                    if w_prev_d is None
                    else w_prev_d
                )
                lip = layer.risk_aversion * var_diag.max().detach().clamp_min(1e-8)
                b_mat: torch.Tensor | None = None
                if factor_cache is not None:
                    b_c = factor_cache.get("port_b_mat")
                    s_c = factor_cache.get("port_s_max2")
                    if b_c is not None and s_c is not None and layer.factor_penalty > 0.0:
                        b_mat = b_c.detach().to(device=device, dtype=calc_dtype)
                        lip = lip + layer.factor_penalty * s_c.detach().to(
                            device=device, dtype=calc_dtype
                        )
                elif exp_d is not None and layer.factor_penalty > 0.0 and exp_d.shape[-1] > 0:
                    exp_clean = torch.nan_to_num(exp_d, nan=0.0, posinf=0.0, neginf=0.0)
                    b_cent = exp_clean - exp_clean.mean(dim=0, keepdim=True)
                    col_n = torch.sqrt((b_cent * b_cent).sum(dim=0, keepdim=True) + 1e-12)
                    b_mat = torch.where(col_n > 1e-6, b_cent / col_n, torch.zeros_like(b_cent))
                    gram = b_mat.T @ b_mat
                    s_max2 = _spectral_norm_sq_psd(gram, n_iters=5).clamp_min(1.0)
                    lip = lip + layer.factor_penalty * s_max2

                step_t = 1.0 / lip.clamp_min(1e-4)
                eff_l1 = float(layer.l1_cost) / eff_holding
                b_arg = (
                    b_mat
                    if b_mat is not None
                    else torch.empty((n_assets, 0), device=device, dtype=calc_dtype)
                )
                w_out, _, _, _, _ = _ma._diff_portfolio_fista_fwd_op(
                    mu_c,
                    var_diag,
                    w0,
                    b_arg,
                    step_t,
                    int(layer.steps),
                    float(layer.risk_aversion),
                    float(layer.factor_penalty),
                    float(eff_l1),
                    float(layer.pos_cap),
                    float(layer.gross_limit),
                )
                return w_out.to(dtype=dtype)

            # Delegación directa a `DifferentiablePortfolioLayer` (con todas las aux desconectadas)
            return layer(mu, vol=vol_eff, exposures=exp_d, w_prev=w_prev_d).to(dtype=dtype)

    def check_epistemic_risk(
        self,
        pred_k: dict[str, torch.Tensor],
        *,
        ood_energy: torch.Tensor | None = None,
        structural_energy: torch.Tensor | None = None,
        conflict_score: torch.Tensor | None = None,
        cf_energy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tool 5: margen epistémico de Energía Libre `|mu| - kappa * sigma_epist` en GPU."""
        mu = pred_k["pred_return"][:, 0]
        alpha0 = pred_k["alpha"][:, 0]
        vol0 = pred_k["vol_pred"][:, 0]
        epist0 = pred_k["epistemic_error"][:, 0]
        _stable_calc_dtype(mu.dtype)
        _stable_calc_dtype(alpha0.dtype)
        _stable_calc_dtype(vol0.dtype)
        _stable_calc_dtype(epist0.dtype)
        if isinstance(pred_k.get("quantiles"), torch.Tensor):
            _stable_calc_dtype(pred_k["quantiles"].dtype)
        for _aux_t in (ood_energy, structural_energy, conflict_score, cf_energy):
            if _aux_t is not None:
                _stable_calc_dtype(_aux_t.dtype)
        device, dtype = mu.device, mu.dtype

        disagree = (mu - alpha0).abs()
        if "quantiles" in pred_k and pred_k["quantiles"] is not None:
            q = pred_k["quantiles"]
            q_med = q[:, 0, q.shape[-1] // 2]
            disagree = 0.5 * (disagree + (mu - q_med).abs())

        ood = (
            torch.zeros_like(mu)
            if ood_energy is None
            else ood_energy.to(device=device, dtype=dtype).clamp_min(0.0)
        )
        e_struct = (
            torch.zeros_like(mu)
            if structural_energy is None
            else structural_energy.to(device=device, dtype=dtype).clamp_min(0.0)
        )
        kappa = F.softplus(self.epistemic_kappa_raw.to(device=device, dtype=dtype))

        if self.is_v2 and self.epistemic_scale_raw is not None:
            conf = (
                torch.zeros_like(mu)
                if conflict_score is None
                else conflict_score.to(device=device, dtype=dtype).clamp(0.0, 1.0)
            )
            e_cf = (
                torch.zeros_like(mu)
                if cf_energy is None
                else cf_energy.to(device=device, dtype=dtype).clamp_min(0.0)
            )
            scales = F.softplus(self.epistemic_scale_raw.to(device=device, dtype=dtype))
            sigma_epist = (
                epist0
                + scales[0] * disagree
                + scales[1] * ood
                + scales[2] * e_struct
                + scales[3] * conf
                + scales[4] * e_cf
            )
            fe_margin = mu.abs() - kappa * sigma_epist
            confidence = torch.sigmoid(fe_margin / vol0.clamp_min(1e-3))
            gated_mu = confidence * mu
            snr_bounded = 5.0 * torch.tanh((mu / sigma_epist.clamp_min(1e-4)) / 5.0)
            feats = torch.stack(
                [
                    fe_margin,
                    sigma_epist,
                    confidence,
                    gated_mu,
                    snr_bounded,
                    torch.log1p(ood),
                    conf,
                    torch.log1p(e_cf),
                ],
                dim=-1,
            )
            return feats, fe_margin, sigma_epist

        sigma_epist = epist0 + 0.25 * disagree + 0.002 * ood + 0.002 * e_struct
        fe_margin = mu.abs() - kappa * sigma_epist
        confidence = torch.sigmoid(fe_margin / vol0.clamp_min(1e-3))
        gated_mu = confidence * mu
        snr_bounded = 5.0 * torch.tanh((mu / sigma_epist.clamp_min(1e-4)) / 5.0)
        feats = torch.stack(
            [fe_margin, sigma_epist, confidence, gated_mu, snr_bounded, torch.log1p(ood)],
            dim=-1,
        )
        return feats, fe_margin, sigma_epist

    def calibrate_cross_sectional_ranks(
        self,
        alpha0: torch.Tensor,
        vol0: torch.Tensor,
        *,
        liq_pct: torch.Tensor | None = None,
        factor_cache: dict[str, torch.Tensor | None] | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tool 6 (`v2_10tools`): rangos gaussianos promediados + MAD/Huber + terciles liquidez."""
        _check_optional_fp32(alpha0, vol0, liq_pct)
        n_assets = alpha0.shape[0]
        device, dtype = alpha0.device, alpha0.dtype
        if n_assets <= 1:
            return (
                torch.zeros((n_assets, 10), device=device, dtype=dtype),
                torch.zeros(n_assets, device=device, dtype=dtype),
            )

        calc_dtype = _stable_calc_dtype(dtype)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            a_raw = alpha0.to(dtype=calc_dtype)
            a_fin = torch.isfinite(a_raw)
            a = torch.nan_to_num(a_raw, nan=0.0, posinf=0.0, neginf=0.0)
            v = torch.nan_to_num(
                vol0.detach().to(device=device, dtype=calc_dtype),
                nan=0.02,
                posinf=1.0,
                neginf=1e-4,
            ).clamp_min(1e-4)

            # 1) Rango gaussiano exacto con empates promediados (seguro ante límites CN y NaN)
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_gaussian_rank_features,
                )

                g_exact = fm8_partitioned_gaussian_rank_features(
                    a.detach().unsqueeze(-1),
                    fm8_partition_ids=fm8_partition_ids,
                    mask=a_fin.unsqueeze(-1),
                    clip_val=4.0,
                ).squeeze(-1)
            else:
                g_exact = gaussian_rank_features(
                    a.detach().unsqueeze(-1), mask=a_fin.unsqueeze(-1), clip_val=4.0
                ).squeeze(-1)

            # 2) Cuartiles exactos, MAD y CDF suave diferenciable O(N * 16)
            #    (100% particionado por FM-8 cuando `fm8_partition_ids` está activo — 0.0 bleed!)
            from .blackwell_fp32_kernels_v2 import deterministic_median

            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_factor_decompose,
                    fm8_partitioned_median_and_mad,
                    fm8_partitioned_order_stats_1d,
                    fm8_partitioned_weighted_mean,
                )

                q25, q50, q75, mad_raw, landmarks_n, _ = fm8_partitioned_order_stats_1d(
                    a.detach(),
                    fm8_partition_ids=fm8_partition_ids,
                    mask=a_fin,
                    n_landmarks=16,
                )
                iqr_scale = ((q75 - q25) / 1.349).clamp_min(1e-4)
                mad_scale = torch.maximum(mad_raw, iqr_scale * 0.25).clamp_min(1e-4)
                smooth_cdf = torch.sigmoid(
                    (a.unsqueeze(-1) - landmarks_n.detach())
                    / (0.25 * iqr_scale.detach().unsqueeze(-1))
                ).mean(dim=-1)
                g_smooth = math.sqrt(2.0) * torch.erfinv(
                    (2.0 * smooth_cdf - 1.0).clamp(-0.999, 0.999)
                )

                # 3) Z-score MAD robusto y winsorización Huber (delta = 2.5)
                z_mad = ((a - q50.detach()) / mad_scale.detach()).clamp(-12.0, 12.0)
                z_huber = 2.5 * torch.tanh(z_mad / 2.5)
                outlier_mag = F.relu(z_mad.abs() - 2.5)

                # 4) Rango relativo suave por terciles de liquidez (particionado FM-8!)
                if liq_pct is not None:
                    lp = torch.nan_to_num(
                        liq_pct.detach().to(device=device, dtype=calc_dtype),
                        nan=0.5,
                        posinf=1.0,
                        neginf=0.0,
                    ).clamp(0.0, 1.0)
                else:
                    lp = torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
                centers = self.liq_tercile_centers.to(device=device, dtype=calc_dtype)
                tier_dist = (lp.unsqueeze(-1) - centers.unsqueeze(0)) / 0.22
                w_tier = torch.softmax(-tier_dist.pow(2), dim=-1)  # [N, 3]
                a_3 = a.unsqueeze(-1).expand(n_assets, 3)
                tier_mean_n = fm8_partitioned_weighted_mean(
                    a_3, w_tier, fm8_partition_ids=fm8_partition_ids, eps=1e-4
                )
                tier_diff = a_3 - tier_mean_n
                tier_mad_n = (
                    fm8_partitioned_weighted_mean(
                        tier_diff.abs(), w_tier, fm8_partition_ids=fm8_partition_ids, eps=1e-4
                    )
                    * 1.4826
                ).clamp_min(1e-4)
                tier_z = (tier_diff / tier_mad_n).clamp(-10.0, 10.0)
                z_liq_rel = (w_tier * tier_z).sum(dim=-1)

                # 5) Z-score MAD neutralizado por factores (particionado FM-8 sin pooling global!)
                has_raw_fac = (
                    exposures is not None
                    and exposures.ndim == 2
                    and exposures.shape[0] == n_assets
                    and exposures.shape[-1] > 0
                ) or (
                    rmt_loadings is not None
                    and rmt_loadings.ndim == 2
                    and rmt_loadings.shape[0] == n_assets
                    and rmt_loadings.shape[-1] > 0
                )
                b_n_c = factor_cache.get("decomp_b_n") if factor_cache is not None else None
                _dc6 = factor_cache.get("_fm8_decomp_op") if factor_cache is not None else None
                if (
                    has_raw_fac
                    and isinstance(_dc6, dict)
                    and isinstance(_dc6.get("b_idx"), torch.Tensor)
                    and int(_dc6["b_idx"].shape[0]) == n_assets
                ):
                    _, a_neut_2d = _apply_fm8_decomp_cached(a.unsqueeze(-1), _dc6)
                    a_neut = a_neut_2d.squeeze(-1)
                elif has_raw_fac:
                    _, a_neut_2d = fm8_partitioned_factor_decompose(
                        a.unsqueeze(-1),
                        fm8_partition_ids=fm8_partition_ids,
                        exposures=exposures,
                        rmt_loadings=rmt_loadings,
                        ridge=1e-3,
                    )
                    a_neut = a_neut_2d.squeeze(-1)
                elif b_n_c is not None and b_n_c.shape[0] == n_assets:
                    _, a_neut_2d = fm8_partitioned_factor_decompose(
                        a.unsqueeze(-1),
                        fm8_partition_ids=fm8_partition_ids,
                        exposures=b_n_c,
                        ridge=1e-3,
                    )
                    a_neut = a_neut_2d.squeeze(-1)
                else:
                    a_neut = a - q50.detach()
                neut_med, neut_mad_r = fm8_partitioned_median_and_mad(
                    a_neut.detach(), fm8_partition_ids=fm8_partition_ids, mask=a_fin
                )
                z_fac_neut = ((a_neut - neut_med) / neut_mad_r.clamp_min(1e-4)).clamp(-10.0, 10.0)

                # 6) Rango Sharpe ajustado por volatilidad + ratio de dispersión (FM-8 aislado!)
                sharpe_raw = a / v
                sh_med, sh_mad_r = fm8_partitioned_median_and_mad(
                    sharpe_raw.detach(), fm8_partition_ids=fm8_partition_ids, mask=a_fin
                )
                z_vol_adj = ((sharpe_raw - sh_med) / sh_mad_r.clamp_min(1e-4)).clamp(-10.0, 10.0)
                vol_med_p, _ = fm8_partitioned_median_and_mad(
                    v, fm8_partition_ids=fm8_partition_ids, mask=a_fin
                )
                disp_ratio = torch.log1p(iqr_scale.detach() / vol_med_p.clamp_min(1e-4))
                rank_gap = (g_smooth - g_exact).clamp(-4.0, 4.0)
            else:
                a_sorted = torch.sort(a.detach()).values
                n_m1 = n_assets - 1
                q25 = a_sorted[n_m1 // 4]
                q50 = a_sorted[n_m1 // 2]
                q75 = a_sorted[(n_m1 * 3) // 4]
                iqr_scale = ((q75 - q25) / 1.349).clamp_min(1e-4)
                mad_raw = deterministic_median((a.detach() - q50).abs()) * 1.4826
                mad_scale = torch.maximum(mad_raw, iqr_scale * 0.25).clamp_min(1e-4)

                lm_idx = (
                    torch.linspace(0.0, float(n_m1), steps=16, device=device, dtype=calc_dtype)
                    .round()
                    .long()
                    .clamp(0, n_m1)
                )
                landmarks = a_sorted.index_select(0, lm_idx).detach()  # [16]
                smooth_cdf = torch.sigmoid(
                    (a.unsqueeze(-1) - landmarks.unsqueeze(0)) / (0.25 * iqr_scale.detach())
                ).mean(dim=-1)
                g_smooth = math.sqrt(2.0) * torch.erfinv(
                    (2.0 * smooth_cdf - 1.0).clamp(-0.999, 0.999)
                )

                # 3) Z-score MAD robusto y winsorización Huber (delta = 2.5)
                z_mad = ((a - q50.detach()) / mad_scale.detach()).clamp(-12.0, 12.0)
                z_huber = 2.5 * torch.tanh(z_mad / 2.5)
                outlier_mag = F.relu(z_mad.abs() - 2.5)

                # 4) Rango relativo suave por terciles de liquidez (`liq_pct`)
                if liq_pct is not None:
                    lp = torch.nan_to_num(
                        liq_pct.detach().to(device=device, dtype=calc_dtype),
                        nan=0.5,
                        posinf=1.0,
                        neginf=0.0,
                    ).clamp(0.0, 1.0)
                else:
                    lp = torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
                centers = self.liq_tercile_centers.to(device=device, dtype=calc_dtype)
                tier_dist = (lp.unsqueeze(-1) - centers.unsqueeze(0)) / 0.22
                w_tier = torch.softmax(-tier_dist.pow(2), dim=-1)
                tier_mass = w_tier.sum(dim=0).clamp_min(1e-4)  # [3]
                tier_mean = (w_tier.T @ a) / tier_mass  # [3]
                tier_diff = a.unsqueeze(-1) - tier_mean.unsqueeze(0)  # [N, 3]
                tier_mad = (((w_tier * tier_diff.abs()).sum(dim=0) / tier_mass) * 1.4826).clamp_min(
                    1e-4
                )
                tier_z = (tier_diff / tier_mad.unsqueeze(0)).clamp(-10.0, 10.0)
                z_liq_rel = (w_tier * tier_z).sum(dim=-1)

                # 5) Z-score MAD neutralizado por factores (reutiliza factor_cache izado)
                b_n_c = factor_cache.get("decomp_b_n") if factor_cache is not None else None
                proj_c = factor_cache.get("decomp_proj") if factor_cache is not None else None
                if b_n_c is not None and proj_c is not None and b_n_c.shape[0] == n_assets:
                    a_c = a - a.mean()
                    a_neut = a_c - (b_n_c @ (proj_c @ a_c))
                else:
                    a_neut = a - q50.detach()
                neut_med = deterministic_median(a_neut.detach())
                neut_mad = (
                    deterministic_median((a_neut.detach() - neut_med).abs()) * 1.4826
                ).clamp_min(1e-4)
                z_fac_neut = ((a_neut - neut_med) / neut_mad).clamp(-10.0, 10.0)

                # 6) Rango Sharpe ajustado por volatilidad + ratio de dispersión anti-FM-7
                sharpe_raw = a / v
                sh_med = deterministic_median(sharpe_raw.detach())
                sh_mad = (
                    deterministic_median((sharpe_raw.detach() - sh_med).abs()) * 1.4826
                ).clamp_min(1e-4)
                z_vol_adj = ((sharpe_raw - sh_med) / sh_mad).clamp(-10.0, 10.0)

                vol_med = deterministic_median(v).clamp_min(1e-4)
                disp_ratio = torch.log1p(iqr_scale.detach() / vol_med).expand(n_assets)
                rank_gap = (g_smooth - g_exact).clamp(-4.0, 4.0)

            feats = torch.stack(
                [
                    g_exact,
                    g_smooth,
                    z_mad / 4.0,
                    z_huber / 2.5,
                    torch.log1p(outlier_mag),
                    z_liq_rel / 4.0,
                    z_fac_neut / 4.0,
                    z_vol_adj / 4.0,
                    disp_ratio,
                    rank_gap,
                ],
                dim=-1,
            )
            feats = torch.where(a_fin.unsqueeze(-1), feats, torch.zeros_like(feats))
            outlier_clean = torch.where(a_fin, outlier_mag, torch.zeros_like(outlier_mag))
            return feats.to(dtype=dtype), outlier_clean.to(dtype=dtype)

    def prepare_modality_cache(
        self,
        mod_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        modality_age: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tool 7 (`v2_10tools`): conflicto cross-modal izado 1 vez por sesión (0 syncs)."""
        if not (self.t7_age_rate_raw is not None):
            raise RuntimeError("Invariant violation: self.t7_age_rate_raw is not None")
        if not (self.t7_mod_prec is not None):
            raise RuntimeError("Invariant violation: self.t7_mod_prec is not None")
        if not (self.t7_dir_proj is not None):
            raise RuntimeError("Invariant violation: self.t7_dir_proj is not None")
        if not (self.t7_vote_head is not None):
            raise RuntimeError("Invariant violation: self.t7_vote_head is not None")

        n_assets, n_mod, _ = mod_tokens.shape
        device, dtype = mod_tokens.device, mod_tokens.dtype
        calc_dtype = _stable_calc_dtype(dtype)

        # Aislamiento bit-a-bit de modalidades ausentes/NaN/Inf (EraTag tri-estado y binario)
        from .frontier_modules_sota import _resolve_modality_mask_bool_zero_sync

        mask_bool = _resolve_modality_mask_bool_zero_sync(
            modality_mask, device=device, calc_dt=calc_dtype, mode="auto"
        )
        finite_tok = torch.isfinite(mod_tokens).all(dim=-1)
        valid_bool = mask_bool & finite_tok
        valid_f = valid_bool.to(dtype=calc_dtype)
        safe_tok = torch.where(valid_bool.unsqueeze(-1), mod_tokens, torch.zeros_like(mod_tokens))

        if modality_age is None:
            safe_age = torch.zeros((n_assets, n_mod), device=device, dtype=calc_dtype)
        else:
            raw_age = modality_age.to(device=device, dtype=calc_dtype)
            safe_age = torch.where(
                valid_bool & torch.isfinite(raw_age),
                raw_age.clamp_min(0.0),
                torch.zeros_like(raw_age),
            )

        age_raw = self.t7_age_rate_raw[:, :n_mod].to(device=device, dtype=calc_dtype)
        rates = F.softplus(age_raw) + 1e-3
        fresh = torch.exp(-rates * safe_age) * valid_f  # [N, M]

        # Proyección direccional compacta y votos en [-1, 1]
        dir_raw = self.t7_dir_proj(safe_tok)  # [N, M, d_dir]
        dir_n = F.normalize(dir_raw.to(dtype=calc_dtype), dim=-1, eps=1e-6)
        dir_unit = dir_n * valid_f.unsqueeze(-1)
        votes_raw = torch.tanh(self.t7_vote_head(dir_unit.to(dtype=dtype)).squeeze(-1)).to(
            dtype=calc_dtype
        )
        votes = torch.where(valid_bool, votes_raw, torch.zeros_like(votes_raw))

        # Excluir `macro` (índice 2, constante por sesión) del desacuerdo transversal (0 HtoD!)
        if n_mod == self.n_modalities:
            av_idx_t = self.t7_av_idx.to(device=device)
        else:
            all_m = torch.arange(n_mod, device=device, dtype=torch.long)
            av_idx_t = torch.cat([all_m[:2], all_m[3:]], dim=0) if n_mod >= 3 else all_m
        av_valid = valid_bool.index_select(1, av_idx_t)  # [N, M_av]
        av_dir = dir_unit.index_select(1, av_idx_t)  # [N, M_av, d_dir]
        av_votes = votes.index_select(1, av_idx_t)  # [N, M_av]
        av_fresh = fresh.index_select(1, av_idx_t)  # [N, M_av]
        av_age = safe_age.index_select(1, av_idx_t)  # [N, M_av]
        n_av = av_idx_t.shape[0]

        # Contradicción por pares en modalidades variables (0 si idénticas, 1 si opuestas)
        cos_ij = torch.einsum("nid,njd->nij", av_dir, av_dir).clamp(-1.0, 1.0)
        vote_diff_ij = 0.25 * (av_votes.unsqueeze(-1) - av_votes.unsqueeze(-2)).pow(2)
        c_ij = (0.75 * 0.5 * (1.0 - cos_ij) + 0.25 * vote_diff_ij).clamp(0.0, 1.0)

        triu_mask = torch.triu(
            torch.ones((n_av, n_av), device=device, dtype=torch.bool), diagonal=1
        )
        pair_valid = av_valid.unsqueeze(-1) & av_valid.unsqueeze(-2) & triu_mask.unsqueeze(0)
        pair_w = (av_fresh.unsqueeze(-1) * av_fresh.unsqueeze(-2)) * pair_valid.to(dtype=calc_dtype)
        has_pairs = (pair_valid.sum(dim=(-1, -2)) > 0).to(dtype=calc_dtype)
        overall_conflict = (
            (c_ij * pair_w).sum(dim=(-1, -2)) / pair_w.sum(dim=(-1, -2)).clamp_min(1e-6)
        ) * has_pairs

        # Conflicto mercado ({prices=0, charts=4}) vs información ({fundamentals=1, news=3})
        if n_mod >= 5:
            has_mkt = valid_bool[:, 0] | valid_bool[:, 4]
            has_info = valid_bool[:, 1] | valid_bool[:, 3]
            w_mkt = (fresh[:, 0] + fresh[:, 4]).clamp_min(1e-6)
            w_info = (fresh[:, 1] + fresh[:, 3]).clamp_min(1e-6)
            v_mkt = (fresh[:, 0] * votes[:, 0] + fresh[:, 4] * votes[:, 4]) / w_mkt
            v_info = (fresh[:, 1] * votes[:, 1] + fresh[:, 3] * votes[:, 3]) / w_info
            d_mkt = F.normalize(
                fresh[:, 0:1] * dir_unit[:, 0, :] + fresh[:, 4:5] * dir_unit[:, 4, :],
                dim=-1,
                eps=1e-6,
            )
            d_info = F.normalize(
                fresh[:, 1:2] * dir_unit[:, 1, :] + fresh[:, 3:4] * dir_unit[:, 3, :],
                dim=-1,
                eps=1e-6,
            )
            cos_mi = (d_mkt * d_info).sum(dim=-1).clamp(-1.0, 1.0)
            mi_raw = 0.75 * 0.5 * (1.0 - cos_mi) + 0.25 * 0.25 * (v_mkt - v_info).pow(2)
            mkt_vs_info = torch.where(
                has_mkt & has_info,
                mi_raw.clamp(0.0, 1.0),
                torch.zeros(n_assets, device=device, dtype=calc_dtype),
            )
        else:
            mkt_vs_info = overall_conflict

        # Conflicto fresco (age <= 2) vs obsoleto (age > 2)
        is_fresh = av_valid & (av_age <= 2.0)
        is_stale = av_valid & (av_age > 2.0)
        f_w = av_fresh * is_fresh.to(dtype=calc_dtype)
        s_w = av_fresh * is_stale.to(dtype=calc_dtype)
        v_fresh = (f_w * av_votes).sum(dim=-1) / f_w.sum(dim=-1).clamp_min(1e-6)
        v_stale = (s_w * av_votes).sum(dim=-1) / s_w.sum(dim=-1).clamp_min(1e-6)
        d_fresh = F.normalize((f_w.unsqueeze(-1) * av_dir).sum(dim=1), dim=-1, eps=1e-6)
        d_stale = F.normalize((s_w.unsqueeze(-1) * av_dir).sum(dim=1), dim=-1, eps=1e-6)
        cos_fs = (d_fresh * d_stale).sum(dim=-1).clamp(-1.0, 1.0)
        fs_raw = 0.75 * 0.5 * (1.0 - cos_fs) + 0.25 * 0.25 * (v_fresh - v_stale).pow(2)
        fresh_vs_stale = torch.where(
            is_fresh.any(dim=-1) & is_stale.any(dim=-1),
            fs_raw.clamp(0.0, 1.0),
            torch.zeros(n_assets, device=device, dtype=calc_dtype),
        )

        # Cobertura y bandera de publicación macro (SOLO días de publicación age[:, 2] <= 1.0!)
        coverage_ratio = valid_f.mean(dim=-1)
        if n_mod > 2:
            macro_event_flag = (valid_bool[:, 2] & (safe_age[:, 2] <= 1.0)).to(dtype=calc_dtype)
        else:
            macro_event_flag = torch.zeros(n_assets, device=device, dtype=calc_dtype)

        # Delta de arbitraje ponderado por precisión (frescura + acuerdo + precisión aprendible)
        # Cero bypass crudo de h: consenso ponderado menos media uniforme de modalidades presentes
        eye_av = torch.eye(n_av, device=device, dtype=torch.bool).unsqueeze(0)
        other_valid = av_valid.unsqueeze(-2) & (~eye_av)  # [N, M_av, M_av]
        other_w = av_fresh.unsqueeze(-2) * other_valid.to(dtype=calc_dtype)
        mean_c_av = ((c_ij * other_w).sum(dim=-1) / other_w.sum(dim=-1).clamp_min(1e-6)) * (
            other_valid.any(dim=-1).to(dtype=calc_dtype)
        )
        agree_full = torch.ones((n_assets, n_mod), device=device, dtype=calc_dtype)
        agree_full.scatter_(1, av_idx_t.unsqueeze(0).expand(n_assets, -1), 1.0 - mean_c_av)

        mod_prec = torch.sigmoid(self.t7_mod_prec[:, :n_mod].to(device=device, dtype=calc_dtype))
        prec_score = valid_f * fresh * mod_prec * (0.5 + 0.5 * agree_full)
        prec_w = prec_score / prec_score.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        unif_w = valid_f / valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mod_consensus = torch.einsum("nm,nmd->nd", prec_w.to(dtype=dtype), safe_tok)
        mod_unif = torch.einsum("nm,nmd->nd", unif_w.to(dtype=dtype), safe_tok)
        arb_delta_base = mod_consensus - mod_unif

        return dict(
            av_votes=av_votes,
            av_fresh=av_fresh,
            overall_conflict=overall_conflict,
            mkt_vs_info=mkt_vs_info,
            fresh_vs_stale=fresh_vs_stale,
            coverage_ratio=coverage_ratio,
            macro_event_flag=macro_event_flag,
            mean_fresh=fresh.mean(dim=-1),
            arb_delta_base=arb_delta_base,
        )

    def arbitrate_modal_conflict(
        self,
        alpha0: torch.Tensor,
        vol0: torch.Tensor,
        *,
        mod_cache: dict[str, torch.Tensor] | None = None,
        mod_tokens: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
        modality_age: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tool 7 (`v2_10tools`): auditoría dinámica de conflicto por paso `k` + delta arbitrado."""
        n_assets = alpha0.shape[0]
        device, dtype = alpha0.device, alpha0.dtype
        if mod_cache is None and mod_tokens is not None and modality_mask is not None:
            mod_cache = self.prepare_modality_cache(
                mod_tokens, modality_mask, modality_age=modality_age
            )
        if mod_cache is None:
            return (
                torch.zeros((n_assets, self.hidden_dim), device=device, dtype=dtype),
                torch.zeros((n_assets, 8), device=device, dtype=dtype),
                torch.zeros(n_assets, device=device, dtype=dtype),
                torch.zeros(n_assets, device=device, dtype=dtype),
            )

        calc_dtype = _stable_calc_dtype(dtype)
        a_c = torch.nan_to_num(alpha0.to(dtype=calc_dtype), nan=0.0, posinf=0.0, neginf=0.0)
        v_c = torch.nan_to_num(
            vol0.detach().to(device=device, dtype=calc_dtype), nan=0.02, posinf=1.0, neginf=1e-4
        ).clamp_min(1e-4)
        alpha_dir = torch.tanh(a_c / v_c)  # [N] in [-1, 1]

        av_fresh = mod_cache["av_fresh"]
        av_votes = mod_cache["av_votes"]
        av_w = av_fresh / av_fresh.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        hyp_contradiction = (
            (av_w * F.relu(-alpha_dir.unsqueeze(-1) * av_votes)).sum(dim=-1).clamp(0.0, 1.0)
        )

        overall_c = mod_cache["overall_conflict"]
        mkt_info_c = mod_cache["mkt_vs_info"]
        conflict_score = (0.5 * overall_c + 0.3 * mkt_info_c + 0.2 * hyp_contradiction).clamp(
            0.0, 1.0
        )
        arb_delta = (0.25 + 0.75 * conflict_score.unsqueeze(-1)).to(dtype=dtype) * mod_cache[
            "arb_delta_base"
        ]
        scalars = torch.stack(
            [
                conflict_score,
                overall_c,
                mkt_info_c,
                mod_cache["fresh_vs_stale"],
                hyp_contradiction,
                mod_cache["coverage_ratio"],
                mod_cache["macro_event_flag"],
                mod_cache["mean_fresh"],
            ],
            dim=-1,
        ).to(dtype=dtype)
        return (
            arb_delta,
            scalars,
            conflict_score.to(dtype=dtype),
            hyp_contradiction.to(dtype=dtype),
        )

    def run_scratchpad_ops(
        self,
        h: torch.Tensor,
        notes: torch.Tensor,
        *,
        urgency: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tool 9 (`v2_10tools`): READ por atención cruzada + WRITE/COMPACT con novedad.

        Opera directamente sobre `cognitive_notes [8, D]` (slots `0..3` persistentes entre sesiones
        con tasa conservadora; slots `4..7` borrador intra-sesión; sin banco duplicado).
        """
        _check_optional_fp32(h, notes, urgency)
        if not (self.t9_h_norm is not None):
            raise RuntimeError("Invariant violation: self.t9_h_norm is not None")
        if not (self.t9_note_norm is not None):
            raise RuntimeError("Invariant violation: self.t9_note_norm is not None")
        if not (self.t9_slot_queries is not None):
            raise RuntimeError("Invariant violation: self.t9_slot_queries is not None")
        if not (self.t9_write_q is not None):
            raise RuntimeError("Invariant violation: self.t9_write_q is not None")
        if not (self.t9_write_k is not None):
            raise RuntimeError("Invariant violation: self.t9_write_k is not None")
        if not (self.t9_write_v is not None):
            raise RuntimeError("Invariant violation: self.t9_write_v is not None")
        if not (self.t9_write_norm is not None):
            raise RuntimeError("Invariant violation: self.t9_write_norm is not None")
        if not (self.t9_nov_gamma is not None):
            raise RuntimeError("Invariant violation: self.t9_nov_gamma is not None")
        if not (self.t9_nov_bias is not None):
            raise RuntimeError("Invariant violation: self.t9_nov_bias is not None")
        if not (self.t9_out_norm is not None):
            raise RuntimeError("Invariant violation: self.t9_out_norm is not None")
        if not (self.t9_read_q is not None):
            raise RuntimeError("Invariant violation: self.t9_read_q is not None")
        if not (self.t9_read_k is not None):
            raise RuntimeError("Invariant violation: self.t9_read_k is not None")
        if not (self.t9_read_v is not None):
            raise RuntimeError("Invariant violation: self.t9_read_v is not None")
        if not (self.tool9_proj is not None):
            raise RuntimeError("Invariant violation: self.tool9_proj is not None")

        device, dtype = h.device, h.dtype
        calc_dtype = _stable_calc_dtype(dtype)
        inv_sqrt_a = 1.0 / math.sqrt(float(max(self.t9_attn_dim, 1)))

        if fm8_partition_ids is not None:
            # F4-AUD-2: Zero-sync 128-bucket per-FM-8-partition scratchpad (`0-ULP` isolated!)
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            n_assets = int(h.shape[0])
            _, vp, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            vp_col = vp.unsqueeze(-1)
            h_clean = torch.where(vp_col, _double_where_finite(h), torch.zeros_like(h))
            h_n = self.t9_h_norm(h_clean)  # [N, D]
            notes_raw = notes.to(device=device, dtype=dtype)
            if notes_raw.ndim == 3 and int(notes_raw.shape[0]) == _FM8_NUM_BUCKETS:
                notes_b = notes_raw
            else:
                n2d = notes_raw[0] if notes_raw.ndim == 3 else notes_raw
                notes_b = n2d.unsqueeze(0).expand(_FM8_NUM_BUCKETS, -1, -1)
            n_slots = int(notes_b.shape[1])
            notes_n_b = self.t9_note_norm(notes_b)  # [128, M, D]
            slot_q = self.t9_slot_queries[:n_slots].to(device=device, dtype=dtype)
            q_w_b = self.t9_write_q(notes_n_b + slot_q.unsqueeze(0))  # [128, M, d_a]
            k_w = self.t9_write_k(h_n)  # [N, d_a]
            v_w = self.t9_write_v(h_n)  # [N, D]
            logits_nm = (q_w_b[p_safe] * k_w.unsqueeze(1)).sum(dim=-1).to(
                dtype=calc_dtype
            ) * inv_sqrt_a
            if urgency is not None:
                urg_c = torch.where(
                    vp,
                    torch.log1p(
                        torch.nan_to_num(
                            urgency.detach().to(device=device, dtype=calc_dtype),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        ).clamp_min(0.0)
                    ),
                    torch.zeros((n_assets,), device=device, dtype=calc_dtype),
                )
                logits_nm = logits_nm + urg_c.unsqueeze(-1)
            u_b = _fm8_partitioned_cross_attn_pool(
                logits_nm, v_w, p_safe=p_safe, vp=vp, num_buckets=_FM8_NUM_BUCKETS
            )
            u_write_b = self.t9_write_norm(u_b.to(dtype=dtype))  # [128, M, D]
            cos_sim_b = F.cosine_similarity(
                u_write_b.to(dtype=calc_dtype), notes_b.to(dtype=calc_dtype), dim=-1, eps=1e-6
            )  # [128, M]
            nov_raw_b = (1.0 - cos_sim_b).clamp(0.0, 2.0)
            gamma = F.softplus(self.t9_nov_gamma.to(device=device, dtype=calc_dtype))
            g_nov_b = torch.sigmoid(
                gamma * nov_raw_b + self.t9_nov_bias.to(device=device, dtype=calc_dtype)
            )  # [128, M]
            n_p = min(self.n_persistent_notes, n_slots)
            if n_p < n_slots:
                slot_rate_b = torch.cat([0.25 * g_nov_b[:, :n_p], g_nov_b[:, n_p:]], dim=1)
            else:
                slot_rate_b = 0.25 * g_nov_b
            rate_b = slot_rate_b.unsqueeze(-1).to(dtype=dtype)
            next_notes_b = self.t9_out_norm((1.0 - rate_b) * notes_b + rate_b * u_write_b)

            nn_row = next_notes_b[p_safe]  # [N, M, D]
            q_r = self.t9_read_q(h_n)  # [N, d_a]
            k_r_prev = self.t9_read_k(notes_n_b[p_safe])  # [N, M, d_a]
            k_r = self.t9_read_k(self.t9_note_norm(nn_row))  # [N, M, d_a]
            v_r = self.t9_read_v(nn_row)  # [N, M, D]
            attn_r = torch.softmax(
                (q_r.unsqueeze(1) * k_r).sum(dim=-1).to(dtype=calc_dtype) * inv_sqrt_a, dim=-1
            )  # [N, M]
            scratch_read = (attn_r.to(dtype=dtype).unsqueeze(-1) * v_r).sum(dim=1)  # [N, D]
            hit_score = (
                (
                    F.normalize(q_r.to(dtype=calc_dtype), dim=-1, eps=1e-6).unsqueeze(1)
                    * F.normalize(k_r_prev.to(dtype=calc_dtype), dim=-1, eps=1e-6)
                )
                .sum(dim=-1)
                .max(dim=-1)
                .values
            )
            nov_asset = (attn_r * g_nov_b[p_safe]).sum(dim=-1).to(dtype=dtype)
            t9_raw = self.tool9_proj(
                torch.cat(
                    [
                        scratch_read,
                        hit_score.to(dtype=dtype).unsqueeze(-1),
                        nov_asset.unsqueeze(-1),
                    ],
                    dim=-1,
                )
            )
            t9_raw = torch.where(vp_col, t9_raw, torch.zeros_like(t9_raw))
            hit_out = torch.where(vp, hit_score.to(dtype=dtype), torch.zeros_like(nov_asset))
            nov_mean = torch.where(vp, nov_asset, torch.zeros_like(nov_asset)).sum() / vp.to(
                dtype=dtype
            ).sum().clamp_min(1.0)
            return t9_raw, next_notes_b, hit_out, nov_mean

        n_slots = notes.shape[0]
        h_n = self.t9_h_norm(h)  # [N, D]
        notes_in = notes.to(device=device, dtype=dtype)
        if notes_in.ndim == 3:
            notes_in = notes_in[0]
            n_slots = notes_in.shape[0]
        notes_n = self.t9_note_norm(notes_in)  # [M, D]

        # 1) WRITE/COMPACT equivariante ponderado por urgencia + compuerta de novedad
        slot_q = self.t9_slot_queries[:n_slots].to(device=device, dtype=dtype)
        q_w = self.t9_write_q(notes_n + slot_q)  # [M, d_a]
        k_w = self.t9_write_k(h_n)  # [N, d_a]
        v_w = self.t9_write_v(h_n)  # [N, D]
        w_logits = (q_w @ k_w.T).to(dtype=calc_dtype) * inv_sqrt_a  # [M, N]
        if urgency is not None:
            urg_b = torch.log1p(
                urgency.detach().to(device=device, dtype=calc_dtype).clamp_min(0.0)
            ).unsqueeze(0)
            w_logits = w_logits + urg_b
        attn_w = torch.softmax(w_logits, dim=-1).to(dtype=dtype)  # [M, N]
        u_write = self.t9_write_norm(attn_w @ v_w)  # [M, D]

        cos_sim = F.cosine_similarity(
            u_write.to(dtype=calc_dtype), notes_in.to(dtype=calc_dtype), dim=-1, eps=1e-6
        )  # [M]
        nov_raw = (1.0 - cos_sim).clamp(0.0, 2.0)
        gamma = F.softplus(self.t9_nov_gamma.to(device=device, dtype=calc_dtype))
        g_nov = torch.sigmoid(
            gamma * nov_raw + self.t9_nov_bias.to(device=device, dtype=calc_dtype)
        )  # [M] in (0, 1)

        n_p = min(self.n_persistent_notes, n_slots)
        if n_p < n_slots:
            slot_rate = torch.cat([0.25 * g_nov[:n_p], g_nov[n_p:]], dim=0)
        else:
            slot_rate = 0.25 * g_nov
        rate_col = slot_rate.unsqueeze(-1).to(dtype=dtype)
        next_notes = self.t9_out_norm((1.0 - rate_col) * notes_in + rate_col * u_write)  # [M, D]

        # 2) READ por atención cruzada direccionada por contenido sobre el borrador actualizado
        q_r = self.t9_read_q(h_n)  # [N, d_a]
        k_r_prev = self.t9_read_k(notes_n)  # [M, d_a]
        k_r = self.t9_read_k(self.t9_note_norm(next_notes))  # [M, d_a]
        v_r = self.t9_read_v(next_notes)  # [M, D]
        attn_r = torch.softmax((q_r @ k_r.T).to(dtype=calc_dtype) * inv_sqrt_a, dim=-1)  # [N, M]
        scratch_read = attn_r.to(dtype=dtype) @ v_r  # [N, D]

        hit_score = (
            (
                F.normalize(q_r.to(dtype=calc_dtype), dim=-1, eps=1e-6)
                @ F.normalize(k_r_prev.to(dtype=calc_dtype), dim=-1, eps=1e-6).T
            )
            .max(dim=-1)
            .values
        )
        nov_asset = (attn_r @ g_nov).to(dtype=dtype)
        t9_raw = self.tool9_proj(
            torch.cat(
                [scratch_read, hit_score.to(dtype=dtype).unsqueeze(-1), nov_asset.unsqueeze(-1)],
                dim=-1,
            )
        )
        return t9_raw, next_notes, hit_score.to(dtype=dtype), g_nov.mean().to(dtype=dtype)

    def forward(
        self,
        h: torch.Tensor,
        *,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        hrr_memory: HRRModernHopfieldMemory | None = None,
        hypergraph: RMTSpilloverHypergraph | None = None,
        pred_k: dict[str, torch.Tensor] | None = None,
        w_prev: torch.Tensor | None = None,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        factor_cache: dict[str, torch.Tensor | None] | None = None,
        horizon_mask: torch.Tensor | None = None,
        high_snr_context: torch.Tensor | None = None,
        mod_tokens: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
        modality_age: torch.Tensor | None = None,
        mod_cache: dict[str, torch.Tensor] | None = None,
        cognitive_notes: torch.Tensor | None = None,
        cf_placebo_mode: bool | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Ejecuta las herramientas en dispositivo y proyecta salidas a `[N, T, D]`."""
        n_assets = h.shape[0]
        device, dtype = h.device, h.dtype
        hyp = (
            self.estimate_hypothesis(h, fm8_partition_ids=fm8_partition_ids)
            if pred_k is None
            else pred_k
        )
        f_cache = (
            self.prepare_factor_cache(
                n_assets=n_assets,
                device=device,
                dtype=dtype,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                fm8_partition_ids=fm8_partition_ids,
            )
            if factor_cache is None
            else factor_cache
        )

        # Extraer liquidez causal `liq_pct` de `high_snr_context[:, CTX_LIQ_PCT]` si está disponible
        if high_snr_context is not None and high_snr_context.shape[-1] > CTX_LIQ_PCT:
            liq_pct: torch.Tensor | None = high_snr_context[:, CTX_LIQ_PCT].to(
                device=device, dtype=dtype
            )
        else:
            liq_pct = None

        # Tool 0: delta puro de remoción factorial (-h_sys, ±6*MAD pre-OLS, cero bypass crudo de h)
        if fm8_partition_ids is not None and n_assets > 0:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                fm8_partitioned_factor_decompose,
                fm8_partitioned_weighted_mean,
            )

            _dc0 = f_cache.get("_fm8_decomp_op") if f_cache is not None else None
            if (
                isinstance(_dc0, dict)
                and isinstance(_dc0.get("b_idx"), torch.Tensor)
                and int(_dc0["b_idx"].shape[0]) == n_assets
            ):
                h_sys, h_idio = _apply_fm8_decomp_cached(h, _dc0)
            else:
                h_sys, h_idio = fm8_partitioned_factor_decompose(
                    h,
                    fm8_partition_ids=fm8_partition_ids,
                    exposures=exposures,
                    rmt_loadings=rmt_loadings,
                    ridge=1e-3,
                )
            ones_w0 = torch.ones(n_assets, device=device, dtype=torch.float64)
            h_mean_p = fm8_partitioned_weighted_mean(
                h, ones_w0, fm8_partition_ids=fm8_partition_ids
            )
            h_c_energy = (h - h_mean_p).pow(2).sum(dim=-1, keepdim=True)
        else:
            h_sys, h_idio = self.decompose_factors(
                h, exposures=exposures, rmt_loadings=rmt_loadings, factor_cache=f_cache
            )
            h_c_energy = (h - h.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1, keepdim=True)
        idio_ratio = h_idio.pow(2).sum(dim=-1, keepdim=True) / h_c_energy.clamp_min(1e-6)
        if self.is_v2:
            sys_energy = h_sys.pow(2).sum(dim=-1, keepdim=True)
            fac_crowd_norm = torch.log1p(sys_energy / h_c_energy.clamp_min(1e-6))
            t0 = self.tool0_proj(torch.cat([-h_sys, idio_ratio, fac_crowd_norm], dim=-1))
        else:
            t0 = self.tool0_proj(torch.cat([-h_sys, idio_ratio], dim=-1))

        # Tool 1: precedente episódico puro + OOD enlazando `regime_key` y `sector_key`
        eff_sector_key = (
            sector_key
            if sector_key is not None
            else self.derive_sector_key(
                factor_cache=f_cache,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                device=device,
                dtype=dtype,
            )
        )
        retrieved, ood_eff = self.lookup_hrr_memory(
            h,
            hrr_memory,
            regime_key=regime_key,
            sector_key=eff_sector_key,
            fallback_ood=ood_energy,
        )
        t1 = self.tool1_proj(
            torch.cat([retrieved, torch.log1p(ood_eff.clamp_min(0.0)).unsqueeze(-1)], dim=-1)
        )

        # Tool 2: delta puro de propagación hipergráfica + dispersión de pares `peer_disp`
        h_spill, inc_ent, peer_disp = self.run_hypergraph_spillover(
            h,
            hypergraph=hypergraph,
            rmt_loadings=rmt_loadings,
            return_peer_disp=True,
            fm8_partition_ids=fm8_partition_ids,
        )
        if self.is_v2:
            t2 = self.tool2_proj(
                torch.cat(
                    [
                        h_spill - h,
                        inc_ent.unsqueeze(-1),
                        torch.log1p(peer_disp.clamp_min(0.0)).unsqueeze(-1),
                    ],
                    dim=-1,
                )
            )
        else:
            t2 = self.tool2_proj(torch.cat([h_spill - h, inc_ent.unsqueeze(-1)], dim=-1))

        # Tool 3: verificador de consistencia estructural financiera (P0-4 `horizon_mask`, FM-8!)
        struct_feats, e_struct = self.verify_structure(
            hyp,
            exposures=exposures,
            ood_energy=ood_eff,
            factor_cache=f_cache,
            horizon_mask=horizon_mask,
            fm8_partition_ids=fm8_partition_ids,
        )
        t3 = self.tool3_proj(struct_feats)

        # Tool 4: factibilidad de cartera P+ (P0-5 Triton FISTA fast path + impacto liquidez)
        alpha0 = hyp["alpha"][:, 0]
        vol0 = hyp["vol_pred"][:, 0]
        w_opt = self.run_portfolio_feasibility(
            alpha0,
            vol=vol0,
            exposures=exposures,
            w_prev=w_prev,
            liq_pct=liq_pct,
            factor_cache=f_cache,
            fm8_partition_ids=fm8_partition_ids,
        )
        w0 = (
            torch.zeros(n_assets, device=device, dtype=dtype)
            if w_prev is None
            else w_prev.detach().to(device=device, dtype=dtype)
        )
        delta_w = w_opt - w0
        turnover_asset = delta_w.abs()
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, vp_p, p_safe_p = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            vp_pf = vp_p.to(dtype=torch.float64)
            cnt_pb = torch.zeros(_FM8_NUM_BUCKETS, device=device, dtype=torch.float64).scatter_add(
                0, p_safe_p, vp_pf
            )
            to64 = torch.where(vp_p, turnover_asset.to(dtype=torch.float64), 0.0)
            to_sum_b = torch.zeros(
                _FM8_NUM_BUCKETS, device=device, dtype=torch.float64
            ).scatter_add(0, p_safe_p, to64)
            session_turnover = torch.where(vp_p, to_sum_b[p_safe_p], 0.0).to(dtype=dtype)
            a64 = torch.where(vp_p, _double_where_finite(alpha0.to(dtype=torch.float64)), 0.0)
            a_sum_b = torch.zeros(_FM8_NUM_BUCKETS, device=device, dtype=torch.float64).scatter_add(
                0, p_safe_p, a64
            )
            a_centered = torch.where(vp_p, a64 - (a_sum_b / cnt_pb.clamp_min(1.0))[p_safe_p], 0.0)
            abs_sum_b = torch.zeros(
                _FM8_NUM_BUCKETS, device=device, dtype=torch.float64
            ).scatter_add(0, p_safe_p, a_centered.abs())
            mu_norm = torch.where(vp_p, a_centered / abs_sum_b[p_safe_p].clamp_min(1e-6), 0.0).to(
                dtype=dtype
            )
        else:
            session_turnover = turnover_asset.sum().expand(n_assets)
            a_centered = alpha0 - alpha0.mean()
            mu_norm = a_centered / a_centered.abs().sum().clamp_min(1e-6)
        feas_gap = w_opt - mu_norm
        cap_util = w_opt.abs() / max(float(self.portfolio_layer.pos_cap), 1e-6)
        if liq_pct is not None:
            ill_d = (1.0 - liq_pct.detach().clamp(0.0, 1.0)).pow(2)
            liq_impact_proxy = turnover_asset * (1.0 + 1.5 * ill_d)
        else:
            liq_impact_proxy = turnover_asset
        port_feats = torch.stack(
            [
                w_opt,
                delta_w,
                turnover_asset,
                session_turnover,
                feas_gap,
                cap_util,
                liq_impact_proxy,
            ],
            dim=-1,
        )
        t4 = self.tool4_proj(port_feats)

        if not self.is_v2:
            # Tool 5 (v1): chequeo epistémico y margen de Energía Libre
            risk_feats, fe_margin, sigma_epist = self.check_epistemic_risk(
                hyp, ood_energy=ood_eff, structural_energy=e_struct
            )
            t5 = self.tool5_proj(risk_feats)
            from .mor_loom_pc import _safe_layernorm_fp64

            raw_tools = (t0, t1, t2, t3, t4, t5)
            normed = [
                _safe_layernorm_fp64(self.tool_norms[i], ti) for i, ti in enumerate(raw_tools)
            ]
            stacked = torch.stack(normed, dim=1)  # [N, 6, D]
            aux: dict[str, torch.Tensor] = dict(
                ood_energy=ood_eff,
                structural_energy=e_struct,
                portfolio_weights=w_opt,
                turnover_pressure=turnover_asset,
                liq_impact_proxy=liq_impact_proxy,
                free_energy_margin=fe_margin,
                epistemic_uncertainty=sigma_epist,
                hypergraph_entropy=inc_ent,
                hypergraph_peer_dispersion=peer_disp,
                hypothesis=hyp,
            )
            return stacked, aux

        # --- Herramientas ortogonales v2 (T6, T7, T8, T9) ---
        if not (self.tool6_proj is not None):
            raise RuntimeError("Invariant violation: self.tool6_proj is not None")
        if not (self.tool7_proj is not None):
            raise RuntimeError("Invariant violation: self.tool7_proj is not None")
        if not (self.cf_sim is not None):
            raise RuntimeError("Invariant violation: self.cf_sim is not None")
        if not (self.tool8_proj is not None):
            raise RuntimeError("Invariant violation: self.tool8_proj is not None")

        # Tool 6: calibrador de rangos transversales (gaussian_rank_features + MAD/Huber/liquidez)
        rank_feats, outlier_mag = self.calibrate_cross_sectional_ranks(
            alpha0,
            vol0,
            liq_pct=liq_pct,
            factor_cache=f_cache,
            fm8_partition_ids=fm8_partition_ids,
            exposures=exposures,
            rmt_loadings=rmt_loadings,
        )
        t6 = self.tool6_proj(rank_feats)

        # Tool 7: árbitro de conflicto cross-modal (excluye macro; bandera día de publicación)
        arb_delta, conflict_scalars, conflict_score, hyp_contradiction = (
            self.arbitrate_modal_conflict(
                alpha0,
                vol0,
                mod_cache=mod_cache,
                mod_tokens=mod_tokens,
                modality_mask=modality_mask,
                modality_age=modality_age,
            )
        )
        t7 = self.tool7_proj(torch.cat([arb_delta, conflict_scalars], dim=-1))

        # Tool 8: simulador contrafactual de estrés compartido (+ soporte FM-8 & placebo_mode)
        if fm8_partition_ids is not None:
            cf_out = _run_cf_sim_fm8_fast(
                self.cf_sim,
                alpha0,
                vol0,
                high_snr_context=high_snr_context,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                w_opt=w_opt,
                quantiles=hyp.get("quantiles"),
                conflict=conflict_score,
                factor_cache=f_cache,
                placebo_mode=cf_placebo_mode,
                fm8_partition_ids=fm8_partition_ids,
            )
        else:
            cf_out = self.cf_sim(
                alpha0,
                vol0,
                high_snr_context=high_snr_context,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                w_opt=w_opt,
                quantiles=hyp.get("quantiles"),
                conflict=conflict_score,
                factor_cache=f_cache,
                placebo_mode=cf_placebo_mode,
            )
        e_cf = cf_out["e_cf"]
        p_flip = cf_out["p_flip"]
        worst_pnl = cf_out["worst_pnl"]
        t8 = self.tool8_proj(cf_out["cf_trace"])

        # Tool 5 (v2): chequeo epistémico unificado integrando `conflict_score` y `e_cf`
        risk_feats, fe_margin, sigma_epist = self.check_epistemic_risk(
            hyp,
            ood_energy=ood_eff,
            structural_energy=e_struct,
            conflict_score=conflict_score,
            cf_energy=e_cf,
        )
        t5 = self.tool5_proj(risk_feats)

        # Tool 9: operaciones sobre el borrador unificado `cognitive_notes [8, D]`
        notes_in = (
            cognitive_notes
            if cognitive_notes is not None
            else torch.zeros((self.n_notes, self.hidden_dim), device=device, dtype=dtype)
        )
        urgency = e_struct.detach() + e_cf.detach() + conflict_score.detach()
        t9, next_notes, scratch_hit, scratch_novelty = self.run_scratchpad_ops(
            h, notes_in, urgency=urgency, fm8_partition_ids=fm8_partition_ids
        )

        from .mor_loom_pc import _safe_layernorm_fp64

        raw_tools_v2 = (t0, t1, t2, t3, t4, t5, t6, t7, t8, t9)
        normed_v2 = [
            _safe_layernorm_fp64(self.tool_norms[i], ti) for i, ti in enumerate(raw_tools_v2)
        ]
        stacked_v2 = torch.stack(normed_v2, dim=1)  # [N, 10, D]
        aux_v2: dict[str, torch.Tensor] = dict(
            ood_energy=ood_eff,
            structural_energy=e_struct,
            portfolio_weights=w_opt,
            turnover_pressure=turnover_asset,
            liq_impact_proxy=liq_impact_proxy,
            free_energy_margin=fe_margin,
            epistemic_uncertainty=sigma_epist,
            hypergraph_entropy=inc_ent,
            hypergraph_peer_dispersion=peer_disp,
            outlier_mag=outlier_mag,
            conflict_score=conflict_score,
            hyp_contradiction=hyp_contradiction,
            e_cf=e_cf,
            p_flip=p_flip,
            worst_pnl=worst_pnl,
            cf_trace=cf_out["cf_trace"],
            scratchpad_hit_score=scratch_hit,
            scratchpad_novelty_mean=scratch_novelty,
            next_cognitive_notes=next_notes,
            hypothesis=hyp,
        )
        return stacked_v2, aux_v2


class ToolRouter(nn.Module):
    """Enrutador de herramientas (`v1` estático o `v2` lazo cerrado con fase y annealing)."""

    def __init__(
        self,
        context_dim: int,
        *,
        max_steps: int = DEFAULT_THINKING_STEPS,
        n_tools: int = 6,
        step_emb_dim: int = 8,
        router_dim: int = 32,
        mode: str = "soft",
        temperature: float = 1.0,
        closed_loop: bool = False,
        hidden_dim: int | None = None,
        diag_dim: int = 8,
        use_phase_prior: bool = False,
        anneal_temperature: bool = False,
        anneal_total_steps: int = 2000,
        use_per_asset_rms_query: bool = False,
    ) -> None:
        super().__init__()
        if mode not in TOOL_ROUTER_MODES:
            raise ValueError(f"mode inválido {mode!r}; válidos: {TOOL_ROUTER_MODES}")
        if not (1 <= max_steps <= MAX_THINKING_STEPS):
            raise ValueError(f"max_steps debe satisfacer 1 <= max_steps <= {MAX_THINKING_STEPS}")
        if n_tools < 1 or temperature <= 0.0:
            raise ValueError("n_tools >= 1 y temperature > 0 son obligatorios")
        if closed_loop and (hidden_dim is None or hidden_dim < 8):
            raise ValueError("hidden_dim >= 8 es obligatorio cuando closed_loop=True")

        self.context_dim = context_dim
        self.max_steps = int(max_steps)
        self.n_tools = n_tools
        self.step_emb_dim = int(step_emb_dim)
        self.mode = mode
        self.temperature = float(temperature)
        self.closed_loop = bool(closed_loop)
        self.hidden_dim = hidden_dim
        self.diag_dim = int(diag_dim)
        self.use_phase_prior = bool(use_phase_prior)
        self.anneal_temperature = bool(anneal_temperature)
        self.anneal_total_steps = max(1, int(anneal_total_steps))
        self.use_per_asset_rms_query = bool(use_per_asset_rms_query)

        if self.anneal_temperature:
            if self.mode == "sparsemax":
                self.temp_start = 2.0 * self.temperature
                self.temp_end = 1.0 * self.temperature
            else:
                self.temp_start = 1.5 * self.temperature
                self.temp_end = 0.7 * self.temperature
        else:
            self.temp_start = self.temperature
            self.temp_end = self.temperature

        self.ctx_norm = nn.LayerNorm(context_dim)
        self.ctx_proj = nn.Linear(context_dim, router_dim)
        self.step_embedding = nn.Embedding(self.max_steps, self.step_emb_dim)
        self.step_proj = nn.Linear(self.step_emb_dim, router_dim)

        if self.closed_loop:
            if hidden_dim is None:
                raise ValueError("hidden_dim must be provided when closed_loop=True")
            self.h_summary_proj: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 16),
                nn.LayerNorm(16),
                nn.Linear(16, router_dim),
            )
            self.diag_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.diag_dim, router_dim),
                nn.SiLU(),
                nn.Linear(router_dim, router_dim),
            )
        else:
            self.h_summary_proj = None
            self.diag_proj = None

        if self.use_phase_prior:
            self.phase_prior: nn.Parameter | None = nn.Parameter(
                _init_phase_prior(self.max_steps, n_tools)
            )
        else:
            self.phase_prior = None

        self.router_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(router_dim, n_tools),
        )
        self.register_buffer("step_ids", torch.arange(self.max_steps, dtype=torch.long))
        self.register_buffer("balance_bias", torch.zeros(n_tools, dtype=torch.float32))
        self.register_buffer(
            "_balance_bias_fm8",
            torch.zeros((128, n_tools), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("anneal_step", torch.zeros((), dtype=torch.float32))

    def get_step_embedding(self, step_idx: int, *, dtype: torch.dtype) -> torch.Tensor:
        """Devuelve el embedding de paso `[step_emb_dim]` en dispositivo sin copias CPU."""
        clamped_idx = min(max(int(step_idx), 0), self.max_steps - 1)
        return self.step_embedding(self.step_ids[clamped_idx]).to(dtype=dtype)

    def current_temperature(self) -> torch.Tensor:
        """Temperatura efectiva del router (annealing coseno en GPU, 0 syncs, BPTT-safe)."""
        if not self.anneal_temperature:
            return torch.full(
                (), self.temperature, device=self.anneal_step.device, dtype=torch.float32
            )
        horizon = max(0.4 * float(self.anneal_total_steps), 1.0)
        frac = (self.anneal_step.detach().clone() / horizon).clamp(0.0, 1.0)
        cos_w = 0.5 * (1.0 + torch.cos(math.pi * frac))
        return self.temp_end + (self.temp_start - self.temp_end) * cos_w

    @torch.no_grad()
    def advance_temperature_schedule(self, steps: int = 1) -> None:
        """Avanza el calendario coseno de temperatura estrictamente en `train()` (0 syncs)."""
        if not self.training:
            return
        self.anneal_step.add_(float(max(int(steps), 0)))
        self.anneal_step.clamp_(0.0, float(self.anneal_total_steps))

    @torch.no_grad()
    def update_balance_bias(self, tool_loads: torch.Tensor, *, lr: float = 0.05) -> None:
        """Balanceo DeepSeek-V3 Aux-Loss-Free estrictamente en `train()` (clamped `[-3, 3]`)."""
        if not self.training:
            return
        target = 1.0 / float(self.n_tools)
        loads = tool_loads.detach().to(device=self.balance_bias.device, dtype=torch.float32)
        diff = target - loads
        step = lr * torch.sign(diff) * torch.clamp(diff.abs() * self.n_tools, 0.2, 2.0)
        self.balance_bias.add_(step)
        self.balance_bias.sub_(self.balance_bias.mean())
        self.balance_bias.clamp_(-3.0, 3.0)

    def forward(
        self,
        high_snr_context: torch.Tensor,
        step_idx: int,
        *,
        h_state: torch.Tensor | None = None,
        prev_diagnostics: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Devuelve pesos de herramientas `[N, n_tools]` y entropía por activo `[N]`."""
        n_assets = high_snr_context.shape[0]
        device, dtype = high_snr_context.device, high_snr_context.dtype
        calc_dtype = _stable_calc_dtype(dtype)
        if h_state is not None:
            _stable_calc_dtype(h_state.dtype)
        if prev_diagnostics is not None:
            _stable_calc_dtype(prev_diagnostics.dtype)

        if self.mode == "no_tools":
            weights = torch.zeros((n_assets, self.n_tools), device=device, dtype=dtype)
            ent = torch.zeros(n_assets, device=device, dtype=dtype)
            return weights, ent

        if self.mode == "uniform":
            weights_c = torch.full(
                (n_assets, self.n_tools),
                1.0 / float(self.n_tools),
                device=device,
                dtype=calc_dtype,
            )
            ent = -(weights_c * torch.log(weights_c.clamp_min(1e-8))).sum(dim=-1)
            return weights_c.to(dtype=dtype), ent.to(dtype=dtype)

        clamped_idx = min(max(int(step_idx), 0), self.max_steps - 1)
        step_e = self.get_step_embedding(clamped_idx, dtype=dtype)
        from .mor_loom_pc import _safe_layernorm_fp64

        h_ctx_in = high_snr_context
        if self.use_per_asset_rms_query:
            _ctx_c = high_snr_context.to(dtype=torch.float64)
            _ctx_sc = _ctx_c.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            _ctx_s = _ctx_c / _ctx_sc
            _ctx_rms = torch.sqrt(_ctx_s.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
            h_ctx_in = (_ctx_s / _ctx_rms).to(dtype=dtype)
        h_ctx = self.ctx_proj(_safe_layernorm_fp64(self.ctx_norm, h_ctx_in))
        h_feat = h_ctx + self.step_proj(step_e).unsqueeze(0)

        if self.closed_loop and self.h_summary_proj is not None and self.diag_proj is not None:
            if h_state is not None:
                _hs_in = h_state.to(device=device, dtype=dtype)
                if self.use_per_asset_rms_query:
                    _hs_c = _hs_in.to(dtype=torch.float64)
                    _hs_sc = _hs_c.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
                    _hs_s = _hs_c / _hs_sc
                    _hs_rms = torch.sqrt(_hs_s.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
                    _hs_in = (_hs_s / _hs_rms).to(dtype=dtype)
                h_feat = h_feat + self.h_summary_proj(_hs_in)
            else:
                if self.hidden_dim is None:
                    raise RuntimeError("ToolRouter.hidden_dim is None while closed_loop=True")
                h_feat = h_feat + self.h_summary_proj(
                    torch.zeros((n_assets, self.hidden_dim), device=device, dtype=dtype)
                )
            if prev_diagnostics is not None:
                d_in = prev_diagnostics.to(device=device, dtype=dtype)
            else:
                d_in = torch.zeros((n_assets, self.diag_dim), device=device, dtype=dtype)
            h_feat = h_feat + self.diag_proj(d_in)

        raw_logits = self.router_head(h_feat).to(dtype=calc_dtype)
        if self.phase_prior is not None:
            raw_logits = raw_logits + self.phase_prior.index_select(
                0, self.step_ids[clamped_idx].reshape(1)
            ).to(device=device, dtype=calc_dtype)

        eff_temp = self.current_temperature().to(device=device, dtype=calc_dtype).clamp_min(1e-4)
        # `.clone()` obligatorio antes de sumar bias para impedir error de versión BPTT in-place!
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, vp_tr, ps_tr = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            bias_b = self._balance_bias_fm8.detach().clone().to(device=device, dtype=calc_dtype)
            bias_c = torch.where(
                vp_tr.unsqueeze(-1),
                bias_b.index_select(0, ps_tr),
                torch.zeros((n_assets, self.n_tools), device=device, dtype=calc_dtype),
            )
        else:
            bias_c = (
                self.balance_bias.detach().clone().to(device=device, dtype=calc_dtype).unsqueeze(0)
            )
        logits = raw_logits / eff_temp + bias_c

        weights_c = (
            _sparsemax(logits, dim=-1)
            if self.mode == "sparsemax"
            else torch.softmax(logits, dim=-1)
        )
        ent = -(weights_c * torch.log(weights_c.clamp_min(1e-8))).sum(dim=-1)
        return weights_c.to(dtype=dtype), ent.to(dtype=dtype)


class AdaptiveHaltGate(nn.Module):
    """Compuerta aprendida de parada adaptativa (ACT/PonderNet) acoplada a consistencia monótona.

    Weight-tied entre todos los pasos de pensamiento `1..K` (`K <= 4`), 100 % diferenciable
    en pre-entrenamiento end-to-end y sin sincronizaciones CPU↔GPU ni ramas Python sobre datos.
    """

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        step_emb_dim: int = 8,
        gate_dim: int = 16,
        monotonic_halt_boost: float = 2.0,
        use_difficulty: bool = False,
    ) -> None:
        super().__init__()
        self.monotonic_halt_boost = float(monotonic_halt_boost)
        self.use_difficulty = bool(use_difficulty)
        self.h_norm = nn.LayerNorm(hidden_dim)
        self.ctx_norm = nn.LayerNorm(context_dim)
        self.h_proj = nn.Linear(hidden_dim, gate_dim)
        self.meta_proj = nn.Linear(context_dim + step_emb_dim + 3, gate_dim)
        self.out_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(gate_dim, 1),
        )
        if self.use_difficulty:
            self.difficulty_defer_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(_inv_softplus(2.0), dtype=torch.float32)
            )
        else:
            self.difficulty_defer_raw = None

    def forward(
        self,
        h: torch.Tensor,
        delta_norm: torch.Tensor,
        consistency_energy: torch.Tensor,
        worsened_energy: torch.Tensor,
        high_snr_context: torch.Tensor,
        step_embedding: torch.Tensor,
        *,
        difficulty: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Devuelve la probabilidad condicional de parada `lambda_k in (0, 1)` de forma `[N]`."""
        for _ht in (
            h,
            delta_norm,
            consistency_energy,
            worsened_energy,
            high_snr_context,
            step_embedding,
            difficulty,
        ):
            if _ht is not None:
                _stable_calc_dtype(_ht.dtype)
        n_assets = h.shape[0]
        device, dtype = h.device, h.dtype
        from .mor_loom_pc import _safe_layernorm_fp64

        ctx_n = _safe_layernorm_fp64(self.ctx_norm, high_snr_context.to(device=device, dtype=dtype))
        step_exp = step_embedding.to(device=device, dtype=dtype).unsqueeze(0).expand(n_assets, -1)
        scalars = torch.stack(
            [
                torch.log1p(delta_norm.clamp_min(0.0)),
                torch.log1p(consistency_energy.clamp_min(0.0)),
                torch.log1p(worsened_energy.clamp_min(0.0)),
            ],
            dim=-1,
        )
        meta = torch.cat([ctx_n, step_exp, scalars], dim=-1)
        feat = self.h_proj(self.h_norm(h)) + self.meta_proj(meta)
        logit = self.out_head(feat).squeeze(-1)
        # Empuje monótono: si la consistencia empeora, aumenta de inmediato la probabilidad de parar
        logit = logit + self.monotonic_halt_boost * torch.log1p(worsened_energy.clamp_min(0.0))
        # Modulación por dificultad en v2: activos fáciles paran en k=1, difíciles iteran k=2..3
        if self.use_difficulty and self.difficulty_defer_raw is not None and difficulty is not None:
            defer = F.softplus(self.difficulty_defer_raw.to(device=device, dtype=dtype))
            rho_c = difficulty.to(device=device, dtype=dtype).clamp(0.0, 1.0)
            logit = logit - defer * (2.0 * rho_c - 1.0)
        return torch.sigmoid(logit)


class _SpectralLinear(nn.Module):
    """Capa lineal con normalización espectral CUDA-Graph/`compile`-safe (cero mutación fwd)."""

    def __init__(self, in_features: int, out_features: int, *, n_power_iters: int = 3) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) / math.sqrt(float(in_features))
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        self.n_power_iters = int(n_power_iters)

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
        """Hook post-step seguro: actualiza `u`/`v` fuera de `forward` (compatible CUDA Graphs)."""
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
        """Devuelve `W / max(sigma_max(W), 1)` sin mutar buffers durante `forward`."""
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


class _WeightTiedContractiveCore(nn.Module):
    """Celda recurrente compacta (cuello `core_dim <= hidden_dim`) estrictamente contractiva."""

    def __init__(
        self,
        hidden_dim: int,
        core_dim: int,
        *,
        lipschitz_bound: float = 0.90,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.core_dim = core_dim
        self.lipschitz_bound = float(lipschitz_bound)

        self.sn_in_h = _SpectralLinear(hidden_dim, core_dim)
        self.sn_in_x0 = _SpectralLinear(hidden_dim, core_dim)
        self.sn_in_tool = _SpectralLinear(hidden_dim, core_dim)
        self.sn_core = _SpectralLinear(core_dim, core_dim)
        self.sn_out = _SpectralLinear(core_dim, hidden_dim)

        # Compuerta de herramienta dependiente solo de (x0, tool_msg) -> no altera J_h
        self.tool_gate_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.update_beta_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def update_spectral_buffers(self) -> None:
        """Actualiza buffers espectrales `u`/`v` de las 5 proyecciones tras `optimizer.step()`."""
        for layer in (self.sn_in_h, self.sn_in_x0, self.sn_in_tool, self.sn_core, self.sn_out):
            layer.update_spectral_buffers()

    def compute_spectral_weights(self, *, update_buffers: bool = False) -> tuple[torch.Tensor, ...]:
        """Calcula los 5 pesos normalizados espectralmente una vez por sesión (ahorro en GPU)."""
        return (
            self.sn_in_h.normalized_weight(update_buffers=update_buffers),
            self.sn_in_x0.normalized_weight(update_buffers=update_buffers),
            self.sn_in_tool.normalized_weight(update_buffers=update_buffers),
            self.sn_core.normalized_weight(update_buffers=update_buffers),
            self.sn_out.normalized_weight(update_buffers=update_buffers),
        )

    def lipschitz_upper_bound(self) -> torch.Tensor:
        """Cota superior certificada `||d h_next / d h||_2 < lipschitz_bound < 1` (tensor 0-D)."""
        beta = 0.15 + 0.45 * torch.sigmoid(self.update_beta_logit)
        return self.lipschitz_bound * (1.0 - beta * (1.0 - 1.0 / math.sqrt(3.0)))

    def forward(
        self,
        x0: torch.Tensor,
        h: torch.Tensor,
        tool_msg: torch.Tensor,
        *,
        cached_weights: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Aplica un paso contractivo weight-tied integrando `(x0, h, tool_msg)`."""
        w_h, w_x0, w_tool, w_core, w_out = (
            self.compute_spectral_weights(update_buffers=False)
            if cached_weights is None
            else cached_weights
        )
        tool_gate = torch.sigmoid(self.tool_gate_proj(torch.cat([x0, tool_msg], dim=-1)))
        gated_tool = tool_gate * tool_msg

        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        u = torch.tanh(
            (
                self.sn_in_h(h, cached_weight=w_h)
                + self.sn_in_x0(x0, cached_weight=w_x0)
                + self.sn_in_tool(gated_tool, cached_weight=w_tool)
            )
            * inv_sqrt3
        )
        u_mid = torch.tanh(self.sn_core(u, cached_weight=w_core))
        proposal = torch.tanh(self.sn_out(u_mid, cached_weight=w_out)) * self.lipschitz_bound

        beta = (0.15 + 0.45 * torch.sigmoid(self.update_beta_logit)).to(
            device=h.device, dtype=h.dtype
        )
        l_b = self.lipschitz_bound
        # Pesos suman 1.0 -> conserva escala de activaciones y garantiza contracción ||J_h|| < L < 1
        return l_b * (1.0 - beta) * h + (1.0 - l_b) * (1.0 - beta) * x0 + beta * proposal


_ETDRK4_PHI1_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** m) / float((m + 1) * math.factorial(m)) for m in range(11, -1, -1)
)
_ETDRK4_PHI2_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** m) / float((m + 2) * math.factorial(m)) for m in range(11, -1, -1)
)
_ETDRK4_PHI3_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** m) / float((m + 3) * math.factorial(m)) for m in range(11, -1, -1)
)


def _horner_eval(z: torch.Tensor, coeffs: tuple[float, ...]) -> torch.Tensor:
    """Evaluate polynomial via Horner's rule (`0` host syncs, `0` `torch.tensor()` allocs)."""
    acc = torch.full_like(z, coeffs[0])
    for c in coeffs[1:]:
        acc = acc * z + c
    return acc


def _etdrk4_phi_weights(
    z: torch.Tensor,
    dt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cox-Matthews ETD4RK exponential weights for `dh/dt = -c*h + N(h)` (`z = c*dt >= 0`).

    Uses a 12-term Horner Taylor series for `z < 0.35` (`< 5e-16` truncation in FP64, zero FP32
    catastrophic cancellation) and double-`where` safe closed form for `z >= 0.35` (`0*NaN` bwd).
    """
    small = z < 0.35
    z_safe = torch.where(small, torch.ones_like(z), z)
    zh = 0.5 * z
    zh_safe = torch.where(small, torch.ones_like(zh), zh)

    e_full = torch.exp(-z)
    e_half = torch.exp(-zh)
    e_safe = torch.exp(-z_safe)

    phi1_h_ex = -torch.expm1(-zh_safe) / zh_safe
    phi1_ex = -torch.expm1(-z_safe) / z_safe
    phi2_ex = (phi1_ex - e_safe) / z_safe
    phi3_ex = (2.0 * phi2_ex - e_safe) / z_safe

    phi1_h = torch.where(small, _horner_eval(zh, _ETDRK4_PHI1_COEFFS), phi1_h_ex)
    phi1 = torch.where(small, _horner_eval(z, _ETDRK4_PHI1_COEFFS), phi1_ex)
    phi2 = torch.where(small, _horner_eval(z, _ETDRK4_PHI2_COEFFS), phi2_ex)
    phi3 = torch.where(small, _horner_eval(z, _ETDRK4_PHI3_COEFFS), phi3_ex)

    half_q = 0.5 * dt * phi1_h
    w1 = 2.0 * phi3 - phi2
    w2 = 2.0 * phi2 - 2.0 * phi3
    w3 = phi1 - 3.0 * phi2 + 2.0 * phi3
    return e_full, e_half, half_q, w1, w2, w3


class LiquidNeuralODECore(nn.Module):
    """Continuous-time contractive Liquid Neural ODE cell for irregular causal step gaps `dt`.

    Dynamics:
        dh/dt = -(1 / tau_theta(h, x)) * (h - phi_theta(h, x))
    with strictly bounded liquid time constants `tau_theta(h, x) >= tau_min > 0` and
    spectral-normalized `tanh`-bounded equilibrium target `|phi_theta(h, x)| <= L < 1`.

    Global Euclidean logarithmic norm guarantee (`mu_2(J_f(h)) <= -gamma_min < 0` for all `h`):
      - `||d phi / d h||_2 <= lipschitz_bound / sqrt(3)` via spectral normalization,
      - channel spread `rho(x) in [1.0, 1.20]` so `-1/(1+0.20) + L/sqrt(3) < -0.255`,
      - normalized state feedback `h_hat = h / sqrt(||h||_2^2 + D)` gives a dimension-free
        `<= sqrt(2)` bound on `(h - phi) * d(log tau)/dh`, calibrated so `gamma_min > 0` globally.
    Integrated via A-stable 4-stage Cox-Matthews ETD4RK (`"etdrk4"`, default), exact
    Exponential-Euler (`"exp_euler"`), or classical 4-stage RK4 (`"rk4"`) with `0` host syncs.
    """

    def __init__(
        self,
        hidden_dim: int,
        core_dim: int,
        *,
        lipschitz_bound: float = 0.90,
        tau_min: float = 1.0,
        tau_max: float = 5.0,
        n_substeps: int = 8,
        solver: Literal["etdrk4", "exp_euler", "rk4"] = "etdrk4",
        max_dt: float = 30.0,
    ) -> None:
        super().__init__()
        if not (0.1 <= lipschitz_bound < 1.0):
            raise ValueError("lipschitz_bound must satisfy 0.1 <= lipschitz_bound < 1.0")
        if tau_min <= 0.0 or tau_max <= tau_min:
            raise ValueError(
                f"LiquidNeuralODECore requires 0 < tau_min < tau_max; got ({tau_min}, {tau_max})"
            )
        if not (1 <= int(n_substeps) <= 64):
            raise ValueError(f"n_substeps must be in [1, 64]; got {n_substeps}")
        if solver not in ("etdrk4", "exp_euler", "rk4"):
            raise ValueError(f"Invalid liquid ODE solver {solver!r}")
        if max_dt <= 0.0:
            raise ValueError(f"max_dt must be > 0; got {max_dt}")

        self.hidden_dim = int(hidden_dim)
        self.core_dim = int(core_dim)
        self.lipschitz_bound = float(lipschitz_bound)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.n_substeps = int(n_substeps)
        self.solver: Literal["etdrk4", "exp_euler", "rk4"] = solver
        self.max_dt = float(max_dt)
        self.tau_channel_spread = 0.20

        self._log_tau_ratio = math.log(self.tau_max / self.tau_min)
        base_margin = (1.0 / (1.0 + self.tau_channel_spread)) - (
            self.lipschitz_bound / math.sqrt(3.0)
        )
        max_safe_gain = (0.45 * base_margin) / (
            0.25 * math.sqrt(2.0) * max(self._log_tau_ratio, 1e-6)
        )
        self.tau_h_gain = float(min(0.15, max_safe_gain))
        self._contraction_c0 = float(
            base_margin - 0.25 * math.sqrt(2.0) * self._log_tau_ratio * self.tau_h_gain
        )
        self._gamma_min = float(self._contraction_c0 / self.tau_max)

        self.sn_in_h = _SpectralLinear(self.hidden_dim, self.core_dim)
        self.sn_in_x0 = _SpectralLinear(self.hidden_dim, self.core_dim)
        self.sn_in_tool = _SpectralLinear(self.hidden_dim, self.core_dim)
        self.sn_core = _SpectralLinear(self.core_dim, self.core_dim)
        self.sn_out = _SpectralLinear(self.core_dim, self.hidden_dim)

        self.tool_gate_proj = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.tau_u_proj = nn.Linear(2 * self.hidden_dim, 1)
        self.tau_chan_proj = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.tau_h_vec = nn.Parameter(
            torch.randn(self.hidden_dim, dtype=torch.float32) / math.sqrt(float(self.hidden_dim))
        )

    @torch.no_grad()
    def update_spectral_buffers(self) -> None:
        """Actualiza buffers espectrales `u`/`v` de las 5 proyecciones tras `optimizer.step()`."""
        for layer in (self.sn_in_h, self.sn_in_x0, self.sn_in_tool, self.sn_core, self.sn_out):
            layer.update_spectral_buffers()

    def compute_spectral_weights(self, *, update_buffers: bool = False) -> tuple[torch.Tensor, ...]:
        """Calcula los 5 pesos normalizados espectralmente una vez por sesión."""
        return (
            self.sn_in_h.normalized_weight(update_buffers=update_buffers),
            self.sn_in_x0.normalized_weight(update_buffers=update_buffers),
            self.sn_in_tool.normalized_weight(update_buffers=update_buffers),
            self.sn_core.normalized_weight(update_buffers=update_buffers),
            self.sn_out.normalized_weight(update_buffers=update_buffers),
        )

    def lipschitz_upper_bound(self, dt: float = 1.0) -> torch.Tensor:
        """Certified continuous-time contraction bound `exp(-gamma_min * dt) < 1` (0-D tensor)."""
        ub_val = math.exp(-self._gamma_min * max(float(dt), 0.0))
        return torch.full(
            (),
            ub_val,
            device=self.tau_h_vec.device,
            dtype=self.tau_h_vec.dtype,
        )

    def _prepare_exogenous(
        self,
        x0: torch.Tensor,
        tool_msg: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, w_x0, w_tool, _, _ = weights
        tool_gate = torch.sigmoid(self.tool_gate_proj(torch.cat([x0, tool_msg], dim=-1)))
        gated_tool = tool_gate * tool_msg
        u_drive = self.sn_in_x0(x0, cached_weight=w_x0) + self.sn_in_tool(
            gated_tool, cached_weight=w_tool
        )
        x_cat = torch.cat([x0, gated_tool], dim=-1)
        tau_u_base = self.tau_u_proj(x_cat)
        rho = 1.0 + self.tau_channel_spread * torch.sigmoid(self.tau_chan_proj(x_cat))
        w_tau = self.tau_h_vec.to(device=x0.device, dtype=x0.dtype)
        w_tau_unit = w_tau / torch.sqrt((w_tau * w_tau).sum() + 1e-12).clamp_min(1.0)
        return u_drive, tau_u_base, rho, w_tau_unit

    def _tau_and_phi_prepared(
        self,
        h: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        exog: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_h, _, _, w_core, w_out = weights
        u_drive, tau_u_base, rho, w_tau_unit = exog
        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        u = torch.tanh((self.sn_in_h(h, cached_weight=w_h) + u_drive) * inv_sqrt3)
        u_mid = torch.tanh(self.sn_core(u, cached_weight=w_core))
        phi = torch.tanh(self.sn_out(u_mid, cached_weight=w_out)) * self.lipschitz_bound

        # F4-AUD-4: Scale-invariant FP64 norm prevents h*h -> +Inf FP32 VJP overflow at h=1e20!
        h64 = h.to(dtype=torch.float64)
        s_h = h64.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        h_sc = h64 / s_h
        r_sc = torch.sqrt(
            (h_sc * h_sc).sum(dim=-1, keepdim=True) + float(self.hidden_dim) / (s_h * s_h)
        )
        h_hat = (h_sc / r_sc).to(dtype=h.dtype)
        g_base = self.tau_h_gain * (h_hat @ w_tau_unit).unsqueeze(-1) + tau_u_base
        tau_base = self.tau_min * torch.exp(self._log_tau_ratio * torch.sigmoid(g_base))
        tau = tau_base * rho
        return tau, phi

    def tau_and_phi(
        self,
        x0: torch.Tensor,
        h: torch.Tensor,
        tool_msg: torch.Tensor,
        *,
        cached_weights: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate bounded `(tau_theta(h, x), phi_theta(h, x))` for inspection or oracle tests."""
        weights = (
            self.compute_spectral_weights(update_buffers=False)
            if cached_weights is None
            else cached_weights
        )
        exog = self._prepare_exogenous(x0, tool_msg, weights)
        return self._tau_and_phi_prepared(h, weights, exog)

    def ode_rhs(
        self,
        x0: torch.Tensor,
        h: torch.Tensor,
        tool_msg: torch.Tensor,
        *,
        cached_weights: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Exact continuous-time ODE vector field `dh/dt = -(1 / tau) * (h - phi)`."""
        tau, phi = self.tau_and_phi(x0, h, tool_msg, cached_weights=cached_weights)
        return -(h - phi) / tau

    def _resolve_dt(
        self,
        dt: torch.Tensor | float | int | None,
        *,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if dt is None:
            return torch.ones((n, 1), device=device, dtype=dtype)
        if isinstance(dt, int | float):
            v = dt + 0.0
            if not math.isfinite(v) or v < 0.0:
                v = 0.0
            elif v > self.max_dt:
                v = self.max_dt
            return torch.full((n, 1), v, device=device, dtype=dtype)
        _check_optional_fp32(dt)
        dt_t = dt.to(device=device, dtype=dtype)
        if dt_t.ndim == 0:
            dt_col = dt_t.reshape(1, 1).expand(n, 1)
        elif dt_t.ndim == 1 and int(dt_t.shape[0]) == 1:
            dt_col = dt_t.reshape(1, 1).expand(n, 1)
        elif dt_t.ndim == 1 and int(dt_t.shape[0]) == n:
            dt_col = dt_t.unsqueeze(-1)
        elif dt_t.ndim == 2 and int(dt_t.shape[0]) in (1, n) and int(dt_t.shape[1]) == 1:
            dt_col = dt_t.expand(n, 1)
        else:
            raise ValueError(
                f"LiquidNeuralODECore `dt` must be scalar, [N], or [N, 1] (N={n}); "
                f"got shape {tuple(dt_t.shape)}"
            )
        return _double_where_finite(dt_col).clamp(0.0, self.max_dt)

    def forward(
        self,
        x0: torch.Tensor,
        h: torch.Tensor,
        tool_msg: torch.Tensor,
        *,
        dt: torch.Tensor | float | int | None = 1.0,
        cached_weights: tuple[torch.Tensor, ...] | None = None,
        solver: Literal["etdrk4", "exp_euler", "rk4"] | None = None,
        n_substeps: int | None = None,
    ) -> torch.Tensor:
        """Integrate the contractive Liquid Neural ODE across causal interval `dt` (`0` syncs)."""
        _stable_calc_dtype(h.dtype)
        # F4-AUD-3: Explicit autocast disable enforces strict IEEE-754 FP32/FP64 under BF16 ctx!
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            n = int(h.shape[0])
            x0_fin = torch.isfinite(x0)
            h_fin = torch.isfinite(h)
            tm_fin = torch.isfinite(tool_msg)
            fin = (
                x0_fin.all(dim=-1, keepdim=True)
                & h_fin.all(dim=-1, keepdim=True)
                & tm_fin.all(dim=-1, keepdim=True)
            )
            z_x0, z_h, z_tm = torch.zeros_like(x0), torch.zeros_like(h), torch.zeros_like(tool_msg)
            x0_c = torch.where(fin, torch.where(x0_fin, x0, z_x0), z_x0)
            h_cur = torch.where(fin, torch.where(h_fin, h, z_h), z_h)
            tm_c = torch.where(fin, torch.where(tm_fin, tool_msg, z_tm), z_tm)

            weights = (
                self.compute_spectral_weights(update_buffers=False)
                if cached_weights is None
                else cached_weights
            )
            exog = self._prepare_exogenous(x0_c, tm_c, weights)
            dt_t = self._resolve_dt(dt, n=n, device=h.device, dtype=h.dtype)
            eff_solver = self.solver if solver is None else solver
            eff_substeps = self.n_substeps if n_substeps is None else max(1, int(n_substeps))
            dt_sub = dt_t / float(eff_substeps)

            if eff_solver == "exp_euler":
                for _ in range(eff_substeps):
                    tau_k, phi_k = self._tau_and_phi_prepared(h_cur, weights, exog)
                    decay = -torch.expm1(-(dt_sub / tau_k))
                    h_cur = h_cur - decay * (h_cur - phi_k)
            elif eff_solver == "rk4":
                for _ in range(eff_substeps):
                    tau1, phi1 = self._tau_and_phi_prepared(h_cur, weights, exog)
                    k1 = -(h_cur - phi1) / tau1
                    h2 = h_cur + 0.5 * dt_sub * k1
                    tau2, phi2 = self._tau_and_phi_prepared(h2, weights, exog)
                    k2 = -(h2 - phi2) / tau2
                    h3 = h_cur + 0.5 * dt_sub * k2
                    tau3, phi3 = self._tau_and_phi_prepared(h3, weights, exog)
                    k3 = -(h3 - phi3) / tau3
                    h4 = h_cur + dt_sub * k3
                    tau4, phi4 = self._tau_and_phi_prepared(h4, weights, exog)
                    k4 = -(h4 - phi4) / tau4
                    h_cur = h_cur + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            elif eff_solver == "etdrk4":
                for _ in range(eff_substeps):
                    tau0, phi0 = self._tau_and_phi_prepared(h_cur, weights, exog)
                    c = 1.0 / tau0
                    z = c * dt_sub
                    e_full, e_half, half_q, w1, w2, w3 = _etdrk4_phi_weights(z, dt_sub)
                    na = phi0 * c
                    a = e_half * h_cur + half_q * na
                    tau_a, phi_a = self._tau_and_phi_prepared(a, weights, exog)
                    inv_tau_a = 1.0 / tau_a
                    nb = (c - inv_tau_a) * a + phi_a * inv_tau_a
                    b = e_half * h_cur + half_q * nb
                    tau_b, phi_b = self._tau_and_phi_prepared(b, weights, exog)
                    inv_tau_b = 1.0 / tau_b
                    nc = (c - inv_tau_b) * b + phi_b * inv_tau_b
                    c_st = e_half * a + half_q * (2.0 * nc - na)
                    tau_c, phi_c = self._tau_and_phi_prepared(c_st, weights, exog)
                    inv_tau_c = 1.0 / tau_c
                    nd = (c - inv_tau_c) * c_st + phi_c * inv_tau_c
                    h_cur = e_full * h_cur + dt_sub * (w1 * na + w2 * (nb + nc) + w3 * nd)
            else:
                raise ValueError(f"Invalid liquid ODE solver {eff_solver!r}")

            return torch.where(fin, h_cur, torch.zeros_like(h_cur))


class TitansCognitiveCore(nn.Module):
    """Núcleo Cognitivo Compacto weight-tied con parada adaptativa y bucle de herramientas."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        core_dim: int | None = None,
        thinking_steps: int = DEFAULT_THINKING_STEPS,
        tool_mode: str = "soft",
        toolbox_version: Literal["v1_6tools", "v2_10tools"] = "v1_6tools",
        n_modalities: int = 5,
        n_notes: int | None = None,
        n_persistent_notes: int | None = None,
        n_hyperedges: int = 16,
        rmt_dim: int = 5,
        horizons: tuple[int, ...] = DEFAULT_HORIZONS,
        lipschitz_bound: float = 0.90,
        router_temperature: float = 1.0,
        halt_prior_p: float = 0.45,
        ponder_weight: float = DEFAULT_PONDER_WEIGHT,
        monotonic_penalty: float = 5.0,
        use_context_engineer: bool = False,
        cf_placebo_mode: bool = False,
        tool_balance_weight: float = 0.005,
        tool_decor_weight: float = 0.01,
        tool_decor_margin: float = 0.85,
        router_anneal_total_steps: int = 2000,
        norm_kind: str = "layernorm",
        use_f4_continuous_liquid_ode: bool = False,
        liquid_ode_tau_min: float = 1.0,
        liquid_ode_tau_max: float = 5.0,
        liquid_ode_substeps: int = 8,
        liquid_ode_solver: Literal["etdrk4", "exp_euler", "rk4"] = "etdrk4",
    ) -> None:
        super().__init__()
        if hidden_dim < 8 or context_dim < 1:
            raise ValueError("hidden_dim >= 8 y context_dim >= 1 son obligatorios")
        if toolbox_version not in TOOLBOX_VERSIONS:
            raise ValueError(
                f"toolbox_version inválido {toolbox_version!r}; válidos: {TOOLBOX_VERSIONS}"
            )
        resolved_core_dim = core_dim if core_dim is not None else max(8, hidden_dim // 2)
        if not (8 <= resolved_core_dim <= hidden_dim):
            raise ValueError(
                f"core_dim ({resolved_core_dim}) debe satisfacer 8 <= core_dim <= hidden_dim "
                f"({hidden_dim})"
            )
        if not (1 <= thinking_steps <= MAX_THINKING_STEPS):
            raise ValueError(
                f"thinking_steps ({thinking_steps}) debe cumplir el tope duro "
                f"1 <= thinking_steps <= {MAX_THINKING_STEPS}"
            )
        if not (0.1 <= lipschitz_bound < 1.0):
            raise ValueError("lipschitz_bound debe satisfacer 0.1 <= lipschitz_bound < 1.0")
        if tool_mode not in TOOL_ROUTER_MODES:
            raise ValueError(f"tool_mode inválido {tool_mode!r}; válidos: {TOOL_ROUTER_MODES}")
        if not (0.05 <= halt_prior_p <= 0.95):
            raise ValueError("halt_prior_p debe pertenecer a [0.05, 0.95]")
        if ponder_weight < 0.0:
            raise ValueError("ponder_weight debe ser >= 0.0")

        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.core_dim = resolved_core_dim
        self.thinking_steps = int(thinking_steps)
        self.tool_mode = tool_mode
        self.toolbox_version = toolbox_version
        self.is_v2 = toolbox_version == "v2_10tools"
        self.tool_names = TOOL_NAMES_V2 if self.is_v2 else TOOL_NAMES
        self.n_tools = len(self.tool_names)
        self.lipschitz_bound = float(lipschitz_bound)
        self.ponder_weight = float(ponder_weight)
        self.monotonic_penalty = float(monotonic_penalty)
        self.use_context_engineer = bool(use_context_engineer)
        self.cf_placebo_mode = bool(cf_placebo_mode)
        self.tool_balance_weight = float(tool_balance_weight)
        self.tool_decor_weight = float(tool_decor_weight)
        self.tool_decor_margin = float(tool_decor_margin)
        self.norm_kind = str(norm_kind)
        self.use_f4_continuous_liquid_ode = bool(use_f4_continuous_liquid_ode)

        resolved_n_notes = (8 if self.is_v2 else 4) if n_notes is None else int(n_notes)
        resolved_n_persist = (
            (min(4, resolved_n_notes) if self.is_v2 else resolved_n_notes)
            if n_persistent_notes is None
            else min(int(n_persistent_notes), resolved_n_notes)
        )
        self.n_notes = resolved_n_notes
        self.n_persistent_notes = resolved_n_persist

        self.context_engineer = (
            ContextEngineerGPU(
                hidden_dim=hidden_dim,
                context_dim=context_dim,
                n_modalities=n_modalities,
                n_notes=resolved_n_notes,
                n_persistent_notes=resolved_n_persist,
                norm_kind=self.norm_kind,
            )
            if self.use_context_engineer
            else None
        )
        # Si use_context_engineer=True, T9 reutiliza `context_engineer.init_notes` (sin duplicar)
        if self.is_v2 and not self.use_context_engineer:
            self.scratchpad_init_notes: nn.Parameter | None = nn.Parameter(
                torch.zeros(resolved_n_notes, hidden_dim, dtype=torch.float32)
            )
        else:
            self.scratchpad_init_notes = None

        self.tool_router = ToolRouter(
            context_dim=context_dim,
            max_steps=self.thinking_steps,
            n_tools=self.n_tools,
            step_emb_dim=8,
            router_dim=max(16, min(32, resolved_core_dim)),
            mode=tool_mode,
            temperature=router_temperature,
            closed_loop=self.is_v2,
            hidden_dim=hidden_dim if self.is_v2 else None,
            diag_dim=8,
            use_phase_prior=self.is_v2,
            anneal_temperature=self.is_v2,
            anneal_total_steps=router_anneal_total_steps,
        )
        self.toolbox = DifferentiableQuantToolbox(
            hidden_dim=hidden_dim,
            core_dim=resolved_core_dim,
            toolbox_version=toolbox_version,
            rmt_dim=rmt_dim,
            n_hyperedges=n_hyperedges,
            n_modalities=n_modalities,
            n_notes=resolved_n_notes,
            n_persistent_notes=resolved_n_persist,
            horizons=horizons,
            cf_placebo_mode=cf_placebo_mode,
        )
        self.core_cell: _WeightTiedContractiveCore | LiquidNeuralODECore
        if self.use_f4_continuous_liquid_ode:
            self.core_cell = LiquidNeuralODECore(
                hidden_dim=hidden_dim,
                core_dim=resolved_core_dim,
                lipschitz_bound=lipschitz_bound,
                tau_min=liquid_ode_tau_min,
                tau_max=liquid_ode_tau_max,
                n_substeps=liquid_ode_substeps,
                solver=liquid_ode_solver,
            )
        else:
            self.core_cell = _WeightTiedContractiveCore(
                hidden_dim=hidden_dim,
                core_dim=resolved_core_dim,
                lipschitz_bound=lipschitz_bound,
            )
        self.halt_gate = AdaptiveHaltGate(
            hidden_dim=hidden_dim,
            context_dim=context_dim,
            step_emb_dim=self.tool_router.step_emb_dim,
            gate_dim=16,
            use_difficulty=self.is_v2,
        )

        # Prior geométrico truncado en [1..thinking_steps] para regularización PonderNet KL (v1)
        prior_vals = []
        rem_p = 1.0
        for step_k in range(self.thinking_steps):
            if step_k + 1 < self.thinking_steps:
                pk = rem_p * float(halt_prior_p)
                rem_p *= 1.0 - float(halt_prior_p)
            else:
                pk = rem_p
            prior_vals.append(max(pk, 1e-6))
        prior_t = torch.tensor(prior_vals, dtype=torch.float32)
        self.register_buffer("halt_prior", prior_t / prior_t.sum())

    def agc_excluded_param_ids(self) -> frozenset[int]:
        """Return exact `id(param)` set for F4 cognitive router/gate AGC exclusion."""
        excluded: set[int] = {id(p) for p in self.tool_router.parameters()}
        halt_g = getattr(self, "halt_gate", None)
        if isinstance(halt_g, nn.Module):
            excluded.update(id(p) for p in halt_g.parameters())
        tg_proj = getattr(self.core_cell, "tool_gate_proj", None)
        if isinstance(tg_proj, nn.Module):
            excluded.update(id(p) for p in tg_proj.parameters())
        return frozenset(excluded)

    def update_spectral_buffers(self) -> None:
        """Actualiza buffers espectrales `u`/`v` fuera de `forward` (compatible CUDA Graphs)."""
        self.core_cell.update_spectral_buffers()

    def update_router_balance_bias(self, tool_loads: torch.Tensor, *, lr: float = 0.05) -> None:
        """Actualiza el sesgo DeepSeek-V3 del `ToolRouter` estrictamente en `train()`."""
        self.tool_router.update_balance_bias(tool_loads, lr=lr)

    def step_router_schedule(self, steps: int = 1) -> None:
        """Avanza el calendario coseno de temperatura del `ToolRouter` en `train()`."""
        self.tool_router.advance_temperature_schedule(steps=steps)

    def register_spectral_post_step_hook(
        self, optimizer: torch.optim.Optimizer
    ) -> torch.utils.hooks.RemovableHandle:
        """Registra un hook post-step en `optimizer` para actualizar `_SpectralLinear`."""

        def _hook(_opt: torch.optim.Optimizer, _args: object, _kwargs: object) -> None:
            self.update_spectral_buffers()

        return optimizer.register_step_post_hook(_hook)

    def parameter_summary(self) -> dict[str, int]:
        """Resume la huella compacta de parámetros separando núcleo weight-tied, router y caja."""
        core_p = sum(p.numel() for p in self.core_cell.parameters())
        router_p = sum(p.numel() for p in self.tool_router.parameters())
        halt_p = sum(p.numel() for p in self.halt_gate.parameters())
        toolbox_p = sum(p.numel() for p in self.toolbox.parameters())
        ce_p = (
            sum(p.numel() for p in self.context_engineer.parameters())
            if self.context_engineer is not None
            else 0
        )
        sp_p = self.scratchpad_init_notes.numel() if self.scratchpad_init_notes is not None else 0
        return dict(
            total_params=core_p + router_p + halt_p + toolbox_p + ce_p + sp_p,
            core_params=core_p,
            router_params=router_p,
            halt_gate_params=halt_p,
            toolbox_params=toolbox_p,
            context_engineer_params=ce_p,
            thinking_steps=self.thinking_steps,
            core_dim=self.core_dim,
            hidden_dim=self.hidden_dim,
            n_tools=self.n_tools,
        )

    def compute_probe_aux_loss(
        self,
        step_predictions: list[dict[str, torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Supervisión profunda auxiliar sobre `probe_head` cuando `head` externo es `None`."""
        if not step_predictions:
            return torch.zeros((), device=targets.device, dtype=targets.dtype)
        weights = [float(k + 1) for k in range(len(step_predictions))]
        w_sum = sum(weights)
        ref = step_predictions[0]["pred_return"]
        total = torch.zeros((), device=ref.device, dtype=ref.dtype)
        for wk, hyp_k in zip(weights, step_predictions, strict=True):
            total = total + (wk / w_sum) * self.toolbox.compute_probe_aux_loss(hyp_k, targets)
        return total

    @staticmethod
    def _compute_difficulty_index(
        *,
        e_struct: torch.Tensor,
        e_cf: torch.Tensor,
        conflict: torch.Tensor,
        sigma_epist: torch.Tensor,
        vol0: torch.Tensor,
        calc_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Índice de dificultad compuesta desacoplado `rho in (0, 1)` para `AdaptiveHaltGate v2`."""
        e_s = torch.log1p(e_struct.detach().to(dtype=calc_dtype).clamp_min(0.0))
        e_c = torch.log1p(e_cf.detach().to(dtype=calc_dtype).clamp_min(0.0))
        conf = conflict.detach().to(dtype=calc_dtype).clamp(0.0, 1.0)
        ep_r = torch.log1p(
            (
                sigma_epist.detach().to(dtype=calc_dtype)
                / vol0.detach().to(dtype=calc_dtype).clamp_min(1e-4)
            ).clamp_min(0.0)
        )
        score = 0.65 * e_s + 1.0 * e_c + 1.5 * conf + 0.55 * ep_r
        return torch.sigmoid(2.0 * (score - 1.0))

    def _init_standalone_scratchpad(
        self,
        prev_notes: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Inicializa `cognitive_notes [8, D]` cuando `use_context_engineer=False` en v2."""
        if self.scratchpad_init_notes is not None:
            init_n = self.scratchpad_init_notes.to(device=device, dtype=dtype)
        elif self.context_engineer is not None:
            init_n = self.context_engineer.init_notes.to(device=device, dtype=dtype)
        else:
            init_n = torch.zeros((self.n_notes, self.hidden_dim), device=device, dtype=dtype)
        if prev_notes is None:
            return init_n
        prev_t = prev_notes.to(device=device, dtype=dtype)
        if prev_t.ndim == 3:
            n_p = min(self.n_persistent_notes, self.n_notes, int(prev_t.shape[1]))
            if n_p >= self.n_notes:
                return prev_t[:, : self.n_notes, :]
            init_b = init_n[n_p:].unsqueeze(0).expand(int(prev_t.shape[0]), -1, -1)
            return torch.cat([prev_t[:, :n_p, :], init_b], dim=1)
        n_p = min(self.n_persistent_notes, self.n_notes, prev_t.shape[0])
        if n_p >= self.n_notes:
            return prev_t[: self.n_notes]
        return torch.cat([prev_t[:n_p], init_n[n_p:]], dim=0)

    def forward(
        self,
        x0: torch.Tensor | None,
        high_snr_context: torch.Tensor,
        *,
        mod_tokens: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
        physics_emb: torch.Tensor | None = None,
        modality_age: torch.Tensor | None = None,
        prev_notes: torch.Tensor | None = None,
        state: dict[str, object] | None = None,
        pruned_context_ratio: torch.Tensor | None = None,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        hrr_memory: HRRModernHopfieldMemory | None = None,
        hypergraph: RMTSpilloverHypergraph | None = None,
        head: nn.Module | None = None,
        probe_targets: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        cf_placebo_mode: bool | None = None,
        enable_early_exit: bool = True,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
        dt: torch.Tensor | float | int | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, object]]:
        """Ejecuta `1..thinking_steps` iteraciones con parada adaptativa y consistencia monótona."""
        # #1934: Reject active BF16/FP16 autocast BEFORE F4-AUD-3 disables autocast locally
        v15_active_pre = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        v15_bridge_active_pre = (
            v15_factor_bridge is not None
            and v15_factors is not None
            and bool(getattr(v15_factor_bridge, "enabled", True))
        )
        if v15_active_pre or v15_bridge_active_pre:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
            )

            ref_t_pre = mod_tokens if mod_tokens is not None else x0
            assert_v15_strict_fp32_runtime(
                ref_t_pre,
                high_snr_context,
                physics_emb,
                exposures,
                rmt_loadings,
                ood_energy,
                v15_factors,
                module=self,
            )

        # F4-AUD-3: Explicit autocast disable enforces strict IEEE-754 FP32/FP64 under BF16 ctx!
        ref_dev = (
            x0.device
            if isinstance(x0, torch.Tensor)
            else (
                mod_tokens.device
                if isinstance(mod_tokens, torch.Tensor)
                else high_snr_context.device
            )
        )
        with torch.amp.autocast(device_type=ref_dev.type, enabled=False):
            return self._forward_impl(
                x0,
                high_snr_context,
                mod_tokens=mod_tokens,
                modality_mask=modality_mask,
                physics_emb=physics_emb,
                modality_age=modality_age,
                prev_notes=prev_notes,
                state=state,
                pruned_context_ratio=pruned_context_ratio,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                hrr_memory=hrr_memory,
                hypergraph=hypergraph,
                head=head,
                probe_targets=probe_targets,
                w_prev=w_prev,
                regime_key=regime_key,
                sector_key=sector_key,
                ood_energy=ood_energy,
                horizon_mask=horizon_mask,
                cf_placebo_mode=cf_placebo_mode,
                enable_early_exit=enable_early_exit,
                v15_coupling=v15_coupling,
                v15_context=v15_context,
                v15_factor_bridge=v15_factor_bridge,
                v15_factors=v15_factors,
                v15_factor_mask=v15_factor_mask,
                dt=dt,
                fm8_partition_ids=fm8_partition_ids,
            )

    def _forward_impl(
        self,
        x0: torch.Tensor | None,
        high_snr_context: torch.Tensor,
        *,
        mod_tokens: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
        physics_emb: torch.Tensor | None = None,
        modality_age: torch.Tensor | None = None,
        prev_notes: torch.Tensor | None = None,
        state: dict[str, object] | None = None,
        pruned_context_ratio: torch.Tensor | None = None,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        hrr_memory: HRRModernHopfieldMemory | None = None,
        hypergraph: RMTSpilloverHypergraph | None = None,
        head: nn.Module | None = None,
        probe_targets: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        cf_placebo_mode: bool | None = None,
        enable_early_exit: bool = True,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
        dt: torch.Tensor | float | int | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, object]]:
        _check_optional_fp32(
            x0,
            high_snr_context,
            mod_tokens,
            modality_mask,
            physics_emb,
            modality_age,
            prev_notes,
            state,
            pruned_context_ratio,
            exposures,
            rmt_loadings,
            probe_targets,
            w_prev,
            regime_key,
            sector_key,
            ood_energy,
            horizon_mask,
            v15_factors,
            dt if isinstance(dt, torch.Tensor) else None,
        )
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

            ref_t = mod_tokens if mod_tokens is not None else x0
            assert_v15_strict_fp32_runtime(
                ref_t,
                high_snr_context,
                physics_emb,
                exposures,
                rmt_loadings,
                ood_energy,
                v15_factors,
                module=self,
            )
        salience_weights: torch.Tensor | None = None
        state_notes = (
            state.get("cognitive_notes")
            if (state is not None and isinstance(state.get("cognitive_notes"), torch.Tensor))
            else None
        )
        eff_prev_notes = prev_notes if prev_notes is not None else state_notes
        context_notes: torch.Tensor | None = eff_prev_notes

        # Resolve native FM-8 partition IDs strictly from explicit arg or FM8-bound head proxy
        # so disabled coupling and Step-0 W_out=0 keep exact 0-ULP identity vs uncoupled baseline;
        # v15_coupling and v15_factor_bridge still receive v15_context.fm8_partition_id directly.
        v15_fm8_ids: torch.Tensor | None = fm8_partition_ids
        if v15_fm8_ids is None and head is not None:
            head_fm8 = getattr(head, "_fm8_ids", None)
            if isinstance(head_fm8, torch.Tensor):
                v15_fm8_ids = head_fm8

        if mod_tokens is not None:
            if self.context_engineer is None:
                raise ValueError(
                    "use_context_engineer=True es obligatorio al pasar `mod_tokens` directamente"
                )
            if modality_mask is None or physics_emb is None:
                raise ValueError(
                    "`modality_mask` y `physics_emb` son obligatorios junto con `mod_tokens`"
                )
            anchor_x, salience_weights, pruned_ratio, context_notes = self.context_engineer(
                mod_tokens,
                modality_mask,
                physics_emb,
                high_snr_context,
                modality_age=modality_age,
                prev_notes=eff_prev_notes,
                fm8_partition_ids=v15_fm8_ids,
            )
        else:
            if x0 is None:
                raise ValueError("Debe suministrarse `x0` o `mod_tokens`")
            anchor_x = x0
            pruned_ratio = (
                pruned_context_ratio.to(device=anchor_x.device, dtype=anchor_x.dtype)
                if pruned_context_ratio is not None
                else torch.zeros((), device=anchor_x.device, dtype=anchor_x.dtype)
            )
            if self.is_v2:
                context_notes = self._init_standalone_scratchpad(
                    eff_prev_notes, device=anchor_x.device, dtype=anchor_x.dtype
                )

        n_assets = anchor_x.shape[0]
        device, dtype = anchor_x.device, anchor_x.dtype
        # Zero-sync 0*NaN-safe double-where row sanitization: bit-exact 0-ULP no-op on finite
        # inputs, stops a single halted/missing NaN row from poisoning params or cross-market rows!
        anchor_fin = torch.isfinite(anchor_x)
        anchor_fin_row = anchor_fin.all(dim=-1, keepdim=True)
        z_ax = torch.zeros_like(anchor_x)
        anchor_x = torch.where(anchor_fin_row, torch.where(anchor_fin, anchor_x, z_ax), z_ax)
        v15_diag: dict[str, object] | None = None
        if v15_active:
            anchor_x, v15_diag = v15_coupling(anchor_x, context=v15_context)  # type: ignore[operator]
        if v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                apply_v15_optional_factor_bridge,
                extract_v15_fm8_partition_ids,
            )

            anchor_x = apply_v15_optional_factor_bridge(
                anchor_x,
                v15_factor_bridge,
                v15_factors,
                factor_mask=v15_factor_mask,
                fm8_partition_ids=(
                    v15_fm8_ids
                    if v15_fm8_ids is not None
                    else extract_v15_fm8_partition_ids(v15_context)
                ),
                preserve_phase_norm=False,
                strict_fp32=True,
            )
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            anchor_x = attach_v15_strict_fp32_backward_guard(anchor_x)
        calc_dtype = _stable_calc_dtype(dtype)
        ctx_raw = high_snr_context.to(device=device, dtype=dtype)
        ctx = _double_where_finite(ctx_raw)
        if exposures is not None:
            exposures = _double_where_finite(exposures)
        if rmt_loadings is not None:
            rmt_loadings = _double_where_finite(rmt_loadings)
        cached_weights = self.core_cell.compute_spectral_weights(update_buffers=False)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.hidden_dim))

        # Hoist normalizaciones, Gram B^T B, operadores ridge y caché cross-modal 1 vez por sesión
        factor_cache = (
            self.toolbox.prepare_factor_cache(
                n_assets=n_assets,
                device=device,
                dtype=dtype,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                fm8_partition_ids=v15_fm8_ids,
                single_part_legacy_parity=bool(getattr(head, "_single_part_legacy_parity", False)),
            )
            if self.tool_mode != "no_tools"
            else None
        )
        mod_cache = (
            self.toolbox.prepare_modality_cache(
                mod_tokens, modality_mask, modality_age=modality_age
            )
            if (
                self.is_v2
                and self.tool_mode != "no_tools"
                and mod_tokens is not None
                and modality_mask is not None
            )
            else None
        )

        h = anchor_x
        h_acc = torch.zeros_like(anchor_x)
        remaining = torch.ones(n_assets, device=device, dtype=dtype)
        cum_halt = torch.zeros(n_assets, device=device, dtype=dtype)
        expected_steps = torch.zeros(n_assets, device=device, dtype=dtype)
        best_energy: torch.Tensor | None = None

        pred_cur: dict[str, torch.Tensor] | None = None
        if self.tool_mode != "no_tools":
            pred_cur = (
                head(h, exposures=exposures)
                if head is not None
                else self.toolbox.estimate_hypothesis(h, fm8_partition_ids=v15_fm8_ids)
            )

        notes_cur: torch.Tensor | None = context_notes
        prev_diag = torch.zeros((n_assets, 8), device=device, dtype=dtype)
        rho_0: torch.Tensor | None = None
        cf_sign_flip_k0 = torch.zeros((), device=device, dtype=dtype)
        p_flip_acc = torch.zeros(n_assets, device=device, dtype=dtype)
        p_flip_cur = torch.zeros(n_assets, device=device, dtype=dtype)

        step_hiddens: list[torch.Tensor] = []
        step_predictions: list[dict[str, torch.Tensor]] = []
        step_tool_weights: list[torch.Tensor] = []
        step_entropies: list[torch.Tensor] = []
        halt_probs_per_step: list[torch.Tensor] = []
        monotonic_accepts: list[torch.Tensor] = []
        decor_steps: list[torch.Tensor] = []
        corr_max_steps: list[torch.Tensor] = []
        corr_mean_steps: list[torch.Tensor] = []
        conflict_steps: list[torch.Tensor] = []
        novelty_steps: list[torch.Tensor] = []
        last_tool_aux: dict[str, torch.Tensor] = {}

        off_eye_t = 1.0 - torch.eye(self.n_tools, device=device, dtype=calc_dtype)
        n_off_t = float(max(self.n_tools * (self.n_tools - 1), 1))

        for step_idx in range(self.thinking_steps):
            tool_weights, router_ent = self.tool_router(
                ctx,
                step_idx,
                h_state=h if self.is_v2 else None,
                prev_diagnostics=prev_diag if self.is_v2 else None,
                fm8_partition_ids=v15_fm8_ids,
            )
            step_tool_weights.append(tool_weights)
            step_entropies.append(router_ent)

            if self.tool_mode == "no_tools":
                tool_msg = torch.zeros_like(h)
                if rho_0 is None:
                    # Proxy causal de dificultad desde contexto + OOD en modo no_tools
                    vol_p = (
                        ctx[:, CTX_VOL_PCT].to(dtype=calc_dtype).clamp(0.0, 1.0)
                        if ctx.shape[-1] > CTX_VOL_PCT
                        else torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
                    )
                    ill_p = (
                        1.0 - ctx[:, CTX_LIQ_PCT].to(dtype=calc_dtype).clamp(0.0, 1.0)
                        if ctx.shape[-1] > CTX_LIQ_PCT
                        else torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
                    )
                    wass_p = (
                        torch.sigmoid(ctx[:, CTX_WASS].to(dtype=calc_dtype) - 1.0)
                        if ctx.shape[-1] > CTX_WASS
                        else torch.zeros(n_assets, device=device, dtype=calc_dtype)
                    )
                    ood_p = (
                        torch.log1p(
                            ood_energy.detach().to(device=device, dtype=calc_dtype).clamp_min(0.0)
                        )
                        if ood_energy is not None
                        else torch.zeros(n_assets, device=device, dtype=calc_dtype)
                    )
                    rho_0 = torch.sigmoid(2.0 * (vol_p + ill_p + wass_p + 0.5 * ood_p - 1.5))
                rho_k = rho_0
            else:
                tb_kw = {"fm8_partition_ids": v15_fm8_ids} if v15_fm8_ids is not None else {}
                tool_outputs, last_tool_aux = self.toolbox(
                    h,
                    exposures=exposures,
                    rmt_loadings=rmt_loadings,
                    hrr_memory=hrr_memory,
                    hypergraph=hypergraph,
                    pred_k=pred_cur,
                    w_prev=w_prev,
                    regime_key=regime_key,
                    sector_key=sector_key,
                    ood_energy=ood_energy,
                    factor_cache=factor_cache,
                    horizon_mask=horizon_mask,
                    high_snr_context=ctx,
                    mod_cache=mod_cache,
                    cognitive_notes=notes_cur,
                    cf_placebo_mode=cf_placebo_mode,
                    **tb_kw,
                )
                tool_msg = torch.einsum("nt,ntd->nd", tool_weights, tool_outputs)
                if self.is_v2 and "next_cognitive_notes" in last_tool_aux:
                    notes_cur = last_tool_aux["next_cognitive_notes"]

                # Decorrelación de salidas entre herramientas (penaliza |cos| > tool_decor_margin)
                u_flat = tool_outputs.to(dtype=calc_dtype).transpose(0, 1).reshape(self.n_tools, -1)
                u_norm = F.normalize(u_flat, dim=-1, eps=1e-6)
                gram_u = (u_norm @ u_norm.T).abs()
                gram_off = gram_u * off_eye_t
                corr_max_steps.append(gram_off.max())
                corr_mean_steps.append(gram_off.sum() / n_off_t)
                decor_steps.append(
                    (F.relu(gram_off - self.tool_decor_margin).pow(2) * off_eye_t).sum() / n_off_t
                )

                if self.is_v2:
                    e_cf_k = last_tool_aux["e_cf"]
                    conf_k = last_tool_aux["conflict_score"]
                    p_flip_cur = last_tool_aux["p_flip"]
                    if step_idx == 0:
                        cf_sign_flip_k0 = p_flip_cur.mean()
                    conflict_steps.append(conf_k.mean())
                    novelty_steps.append(last_tool_aux["scratchpad_novelty_mean"])
                    rho_k = self._compute_difficulty_index(
                        e_struct=last_tool_aux["structural_energy"],
                        e_cf=e_cf_k,
                        conflict=conf_k,
                        sigma_epist=last_tool_aux["epistemic_uncertainty"],
                        vol0=last_tool_aux["hypothesis"]["vol_pred"][:, 0],
                        calc_dtype=calc_dtype,
                    )
                    if rho_0 is None:
                        rho_0 = rho_k
                else:
                    rho_k = self._compute_difficulty_index(
                        e_struct=last_tool_aux["structural_energy"],
                        e_cf=torch.zeros(n_assets, device=device, dtype=dtype),
                        conflict=torch.zeros(n_assets, device=device, dtype=dtype),
                        sigma_epist=last_tool_aux["epistemic_uncertainty"],
                        vol0=last_tool_aux["hypothesis"]["vol_pred"][:, 0],
                        calc_dtype=calc_dtype,
                    )
                    if rho_0 is None:
                        rho_0 = rho_k

            if self.use_f4_continuous_liquid_ode:
                # F4-AUD-6(b): Clamp TOTAL `dt` to `[0, max_dt]` BEFORE dividing by `thinking_steps`
                # so total integrated horizon never stretches to `thinking_steps * max_dt`!
                max_dt_f = float(getattr(self.core_cell, "max_dt", 30.0))
                step_dt: torch.Tensor | float
                if dt is None:
                    step_dt = 1.0 / float(self.thinking_steps)
                elif isinstance(dt, torch.Tensor):
                    dt_f = dt if dt.is_floating_point() else dt.to(dtype=dtype)
                    dt_clamped = _double_where_finite(dt_f).clamp(0.0, max_dt_f)
                    step_dt = dt_clamped / float(self.thinking_steps)
                else:
                    v_dt = dt + 0.0
                    v_dt = 0.0 if (not math.isfinite(v_dt) or v_dt < 0.0) else min(v_dt, max_dt_f)
                    step_dt = v_dt / float(self.thinking_steps)
                h_cand = self.core_cell(
                    anchor_x,
                    h,
                    tool_msg,
                    dt=step_dt,
                    cached_weights=cached_weights,
                )
            else:
                h_cand = self.core_cell(anchor_x, h, tool_msg, cached_weights=cached_weights)
            delta_norm = (h_cand - h).norm(dim=-1) * inv_sqrt_d

            # Consistencia monótona sin desfase: evalúa E_struct (v1) o E_struct + 0.5*E_cf (v2)
            if self.tool_mode == "no_tools":
                e_cand = delta_norm
                if best_energy is None:
                    best_energy = e_cand.detach()
                    worsened = torch.zeros_like(e_cand)
                    accept_k = torch.ones_like(e_cand)
                else:
                    worsened = F.relu(e_cand - best_energy)
                    accept_k = torch.exp(-self.monotonic_penalty * worsened)
                    best_energy = torch.minimum(best_energy, e_cand.detach())
                if (not self.training) and enable_early_exit and step_idx > 0:
                    frozen = cum_halt > 0.95
                    accept_k = torch.where(frozen, torch.zeros_like(accept_k), accept_k)
                if head is not None:
                    step_predictions.append(head(h_cand, exposures=exposures))
            else:
                if best_energy is None:
                    e_init = last_tool_aux["structural_energy"]
                    if self.is_v2:
                        e_init = e_init + 0.5 * last_tool_aux["e_cf"]
                    best_energy = e_init.detach()
                pred_cand = (
                    head(h_cand, exposures=exposures)
                    if head is not None
                    else self.toolbox.estimate_hypothesis(h_cand, fm8_partition_ids=v15_fm8_ids)
                )
                _, e_struct_cand = self.toolbox.verify_structure(
                    pred_cand,
                    exposures=exposures,
                    ood_energy=last_tool_aux.get("ood_energy"),
                    factor_cache=factor_cache,
                    horizon_mask=horizon_mask,
                    fm8_partition_ids=v15_fm8_ids,
                )
                if self.is_v2 and self.toolbox.cf_sim is not None:
                    if v15_fm8_ids is not None:
                        cf_cand = _run_cf_sim_fm8_fast(
                            self.toolbox.cf_sim,
                            pred_cand["alpha"][:, 0],
                            pred_cand["vol_pred"][:, 0],
                            high_snr_context=ctx,
                            exposures=exposures,
                            rmt_loadings=rmt_loadings,
                            w_opt=last_tool_aux.get("portfolio_weights"),
                            quantiles=pred_cand.get("quantiles"),
                            conflict=last_tool_aux.get("conflict_score"),
                            factor_cache=factor_cache,
                            placebo_mode=cf_placebo_mode,
                            fm8_partition_ids=v15_fm8_ids,
                        )
                    else:
                        cf_cand = self.toolbox.cf_sim(
                            pred_cand["alpha"][:, 0],
                            pred_cand["vol_pred"][:, 0],
                            high_snr_context=ctx,
                            exposures=exposures,
                            rmt_loadings=rmt_loadings,
                            w_opt=last_tool_aux.get("portfolio_weights"),
                            quantiles=pred_cand.get("quantiles"),
                            conflict=last_tool_aux.get("conflict_score"),
                            factor_cache=factor_cache,
                            placebo_mode=cf_placebo_mode,
                        )
                    e_cand = e_struct_cand + 0.5 * cf_cand["e_cf"]
                    p_flip_cand = cf_cand["p_flip"]
                else:
                    e_cand = e_struct_cand
                    p_flip_cand = p_flip_cur

                worsened = F.relu(e_cand - best_energy)
                accept_k = torch.exp(-self.monotonic_penalty * worsened)
                best_energy = torch.minimum(best_energy, e_cand.detach())
                # Congelación zero-sync en evaluación cuando masa acumulada de parada > 0.95
                if (not self.training) and enable_early_exit and step_idx > 0:
                    frozen = cum_halt > 0.95
                    accept_k = torch.where(frozen, torch.zeros_like(accept_k), accept_k)

                # Reutilizar `pred_cand` (combinado por `accept_k`) -> reduce `head()` a K+1!
                if not (pred_cur is not None):
                    raise RuntimeError("Invariant violation: pred_cur is not None")
                pred_eff = _blend_head_predictions(pred_cand, pred_cur, accept_k)
                step_predictions.append(pred_eff)
                pred_cur = pred_eff
                p_flip_eff = accept_k * p_flip_cand + (1.0 - accept_k) * p_flip_cur

                # Actualizar estado diagnóstico de lazo cerrado para el paso k+1
                if self.is_v2:
                    vol_ref = pred_eff["vol_pred"][:, 0].detach().clamp_min(1e-4)
                    ep_ratio = (last_tool_aux["epistemic_uncertainty"] / vol_ref).clamp_min(0.0)
                    prev_diag = torch.stack(
                        [
                            torch.log1p(e_struct_cand.clamp_min(0.0)),
                            torch.log1p((e_cand - e_struct_cand).clamp_min(0.0) * 2.0),
                            p_flip_eff.clamp(0.0, 1.0),
                            last_tool_aux["conflict_score"].clamp(0.0, 1.0),
                            last_tool_aux["hyp_contradiction"].clamp(0.0, 1.0),
                            torch.log1p(ep_ratio),
                            torch.log1p(last_tool_aux["outlier_mag"].clamp_min(0.0)),
                            torch.log1p(delta_norm.clamp_min(0.0)),
                        ],
                        dim=-1,
                    )

            h_eff = accept_k.unsqueeze(-1) * h_cand + (1.0 - accept_k.unsqueeze(-1)) * h
            monotonic_accepts.append(accept_k)

            # Parada adaptativa aprendida (`halt_gate`) con tope duro en `step_idx == K - 1`
            step_e = self.tool_router.get_step_embedding(step_idx, dtype=dtype)
            lambda_k = self.halt_gate(
                h_eff,
                delta_norm,
                e_cand,
                worsened,
                ctx,
                step_e,
                difficulty=rho_k if self.is_v2 else None,
            )
            if step_idx + 1 < self.thinking_steps:
                p_k = remaining * lambda_k
                remaining = remaining * (1.0 - lambda_k)
            else:
                p_k = remaining
            cum_halt = cum_halt + p_k

            h_acc = h_acc + p_k.unsqueeze(-1) * h_eff
            expected_steps = expected_steps + float(step_idx + 1) * p_k
            if self.is_v2 and self.tool_mode != "no_tools":
                p_flip_acc = p_flip_acc + p_k * p_flip_eff
            halt_probs_per_step.append(p_k)
            step_hiddens.append(h_eff)
            h = h_eff

        halting_dist = torch.stack(halt_probs_per_step, dim=-1)  # [N, K]
        hd_c = halting_dist.to(dtype=calc_dtype)
        if not (rho_0 is not None):
            raise RuntimeError("Invariant violation: rho_0 is not None")

        if self.is_v2:
            # Prior geométrico adaptado por activo según dificultad desacoplada rho_{i,0}
            lam_prior = (0.80 - 0.65 * rho_0.detach()).clamp(0.15, 0.80)
            prior_cols: list[torch.Tensor] = []
            rem_pr = torch.ones(n_assets, device=device, dtype=calc_dtype)
            for sk in range(self.thinking_steps):
                if sk + 1 < self.thinking_steps:
                    pk_pr = rem_pr * lam_prior
                    rem_pr = rem_pr * (1.0 - lam_prior)
                else:
                    pk_pr = rem_pr
                prior_cols.append(pk_pr.clamp_min(1e-6))
            prior_c = torch.stack(prior_cols, dim=-1)
            prior_c = prior_c / prior_c.sum(dim=-1, keepdim=True)
        else:
            prior_c = self.halt_prior.to(device=device, dtype=calc_dtype).unsqueeze(0)

        ponder_kl = (
            (hd_c * (torch.log(hd_c.clamp_min(1e-8)) - torch.log(prior_c.clamp_min(1e-8))))
            .sum(dim=-1)
            .mean()
            .clamp_min(0.0)
            .to(dtype=dtype)
        )
        weighted_ponder_loss = ponder_kl * self.ponder_weight

        if probe_targets is not None and head is None and step_predictions:
            probe_aux_loss = self.compute_probe_aux_loss(step_predictions, probe_targets)
        else:
            probe_aux_loss = torch.zeros((), device=device, dtype=dtype)

        next_state: dict[str, object] = {} if state is None else dict(state)
        if notes_cur is not None:
            next_state["cognitive_notes"] = notes_cur.detach()

        stacked_weights = torch.stack(step_tool_weights, dim=0)  # [K, N, T]
        tool_weights_by_step = stacked_weights.mean(dim=1)  # [K, T]
        tool_usage_distribution = stacked_weights.mean(dim=(0, 1))  # [T]
        tool_entropy_per_asset = torch.stack(step_entropies, dim=0).mean(dim=0)  # [N]
        tool_entropy = tool_entropy_per_asset.mean()
        monotonic_accept_rate = torch.stack(monotonic_accepts, dim=0).mean()

        # Trío limpio anti-colapso (DeepSeek bias + batch-mean balance + decorrelación > 0.85)
        if self.tool_mode in ("soft", "sparsemax"):
            p_bar = tool_usage_distribution.to(dtype=calc_dtype)
            h_bar = -(p_bar * torch.log(p_bar.clamp_min(1e-8))).sum()
            ent_floor = F.relu(0.55 * math.log(float(self.n_tools)) - h_bar)
            cv_sq = (p_bar - (1.0 / float(self.n_tools))).pow(2).mean() * float(
                self.n_tools * self.n_tools
            )
            tool_balance_loss = (ent_floor + 0.5 * cv_sq).to(dtype=dtype)
        else:
            tool_balance_loss = torch.zeros((), device=device, dtype=dtype)

        if decor_steps:
            tool_decor_loss = torch.stack(decor_steps).mean().to(dtype=dtype)
            tool_corr_max = torch.stack(corr_max_steps).max().to(dtype=dtype)
            tool_corr_mean = torch.stack(corr_mean_steps).mean().to(dtype=dtype)
        else:
            tool_decor_loss = torch.zeros((), device=device, dtype=dtype)
            tool_corr_max = torch.zeros((), device=device, dtype=dtype)
            tool_corr_mean = torch.zeros((), device=device, dtype=dtype)

        tool_aux_loss = (
            self.tool_balance_weight * tool_balance_loss + self.tool_decor_weight * tool_decor_loss
            if self.tool_mode != "no_tools"
            else torch.zeros((), device=device, dtype=dtype)
        )

        # Métricas GPU 0D/1D para `telemetry.py` (cero host-syncs)
        if self.tool_mode == "no_tools":
            tool_load_max_min_ratio = torch.ones((), device=device, dtype=dtype)
            tool_active_count = torch.zeros((), device=device, dtype=dtype)
        else:
            p_bar_det = tool_usage_distribution.detach().to(dtype=calc_dtype)
            tool_load_max_min_ratio = (p_bar_det.max() / p_bar_det.min().clamp_min(1e-6)).to(
                dtype=dtype
            )
            tool_active_count = (
                (stacked_weights > 0.05).to(dtype=calc_dtype).sum(dim=-1).mean().to(dtype=dtype)
            )

        # Cuartiles fácil (q25) vs difícil (q75) de pasos esperados (FP32 sort, 0 syncs, BF16-safe)
        rho_sorted = torch.sort(rho_0.detach()).values
        q25_thr = rho_sorted[(n_assets - 1) // 4]
        q75_thr = rho_sorted[((n_assets - 1) * 3) // 4]
        easy_m = (rho_0.detach() <= q25_thr).to(dtype=calc_dtype)
        hard_m = (rho_0.detach() >= q75_thr).to(dtype=calc_dtype)
        es_c = expected_steps.to(dtype=calc_dtype)
        expected_steps_easy_q25 = ((es_c * easy_m).sum() / easy_m.sum().clamp_min(1.0)).to(
            dtype=dtype
        )
        expected_steps_hard_q75 = ((es_c * hard_m).sum() / hard_m.sum().clamp_min(1.0)).to(
            dtype=dtype
        )
        expected_steps_mean = expected_steps.mean()

        cf_sign_flip_final = (
            p_flip_acc.mean()
            if (self.is_v2 and self.tool_mode != "no_tools")
            else torch.zeros((), device=device, dtype=dtype)
        )
        conflict_mean = (
            torch.stack(conflict_steps).mean().to(dtype=dtype)
            if conflict_steps
            else torch.zeros((), device=device, dtype=dtype)
        )
        scratchpad_novelty_mean = (
            torch.stack(novelty_steps).mean().to(dtype=dtype)
            if novelty_steps
            else torch.zeros((), device=device, dtype=dtype)
        )

        diagnostics: dict[str, object] = dict(
            toolbox_version=self.toolbox_version,
            tool_names=self.tool_names,
            tool_mode=self.tool_mode,
            thinking_steps=self.thinking_steps,
            tool_usage_distribution=tool_usage_distribution,
            tool_weights_mean=tool_usage_distribution,
            tool_weights_by_step=tool_weights_by_step,
            tool_weights_per_step=step_tool_weights,
            tool_load_max_min_ratio=tool_load_max_min_ratio,
            tool_active_count=tool_active_count,
            tool_corr_max=tool_corr_max,
            tool_corr_mean=tool_corr_mean,
            tool_entropy=tool_entropy,
            tool_entropy_per_asset=tool_entropy_per_asset,
            tool_balance_loss=tool_balance_loss,
            tool_decor_loss=tool_decor_loss,
            tool_aux_loss=tool_aux_loss,
            router_temperature=self.tool_router.current_temperature().to(dtype=dtype),
            pruned_context_ratio=pruned_ratio,
            lipschitz_upper_bound=self.core_cell.lipschitz_upper_bound(),
            halting_distribution=halting_dist,
            expected_thinking_steps=expected_steps_mean,
            expected_steps_mean=expected_steps_mean,
            expected_steps_easy_q25=expected_steps_easy_q25,
            expected_steps_hard_q75=expected_steps_hard_q75,
            expected_steps_per_asset=expected_steps,
            difficulty_index=rho_0.to(dtype=dtype),
            cf_sign_flip_k0=cf_sign_flip_k0,
            cf_sign_flip_final=cf_sign_flip_final,
            conflict_mean=conflict_mean,
            scratchpad_novelty_mean=scratchpad_novelty_mean,
            ponder_kl_loss=ponder_kl,
            weighted_ponder_loss=weighted_ponder_loss,
            ponder_weight=self.ponder_weight,
            probe_aux_loss=probe_aux_loss,
            step_predictions=step_predictions,
            monotonic_accept_rate=monotonic_accept_rate,
            monotonic_accepts_per_step=monotonic_accepts,
            salience_weights=salience_weights,
            context_notes=notes_cur,
            state=next_state,
            last_tool_aux=last_tool_aux,
        )
        h_acc = torch.where(anchor_fin_row, h_acc, torch.zeros_like(h_acc))
        if v15_diag is not None:
            diagnostics["v15_coupling"] = v15_diag
        return h_acc, step_hiddens, diagnostics


__all__ = [
    "DEFAULT_PONDER_WEIGHT",
    "DEFAULT_THINKING_STEPS",
    "MAX_THINKING_STEPS",
    "TOOLBOX_VERSIONS",
    "TOOL_NAMES",
    "TOOL_NAMES_V2",
    "TOOL_ROUTER_MODES",
    "AdaptiveHaltGate",
    "ContextEngineerGPU",
    "DifferentiableQuantToolbox",
    "LiquidNeuralODECore",
    "TitansCognitiveCore",
    "ToolRouter",
]

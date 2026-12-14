"""Massive 32-Tool Vectorized Market-Casuistry Arsenal (`strict FP32`, `O(N)`, `0`-Sync).

Explicit controlled model variation for tool-using families (`F4_arsenal32` and
`F5_apex_arsenal32`) while preserving base `F4_super_champ` and `F5_apex_agentic` 100% untouched.

Architecture — 8 Domains × 4 Tools = 32 Distinct Non-Redundant Financial & Physics Tools:
  1. Trend / Momentum (`T01–T04`):
     micro-momentum drift, trend efficiency ratio, vol-adjusted momentum slope,
     cross-sectional momentum acceleration.
  2. Reversion / Traps (`T05–T08`):
     short-term liquidity reversal, false-breakout/bull-trap detector,
     extreme z-score/skew dislocation, volatility-squeeze breakout readiness.
  3. Microstructure / Costs (`T09–T12`):
     Amihud/Kyle price-impact estimator, volume-surprise spike,
     turnover-adjusted `SR2x` net-edge filter (FM-8 US 5bps vs CN 15bps stamp tax),
     Corwin-Schultz effective spread proxy.
  4. Factor / Graph Structure (`T13–T16`):
     dynamic market-beta residualizer, `O(N*M)` emergent cluster leader,
     cross-sectional dispersion/correlation-breakdown, large-to-small lead-lag spillover.
  5. Volatility / Tail Risk (`T17–T20`):
     asymmetric downside semivariance/CVaR shield, vol-of-vol regime transition,
     jump vs continuous diffusion proxy, drawdown-velocity pressure.
  6. Fundamentals PIT (`T21–T24`):
     value/earnings-yield surprise (PIT `+1d`), quality/distress shield,
     fundamental-price divergence, filing-staleness decay (`0`-NaN safe).
  7. News / Charts / Multimodal (`T25–T28`):
     news sentiment velocity, price-vs-news confirmation/contradiction,
     candle-geometry wick/body rejection, cross-modal consensus fallback.
  8. Macro / Meta / Anti-Hallucination (`T29–T32`):
     macro risk-on/risk-off conditioner, global stress contagion shield,
     temporal rank-inertia churn damper, epistemic/negative-trap veto meta-tool.

Performance & Hard Invariants:
  - ZERO Python loops over tools (`einsum` batched rank-`r` multi-tool bank, `< 1 ms` at `N=6,000`).
  - 2-Stage Sparse Hierarchical Router (`8` domains -> `32` tools, `top_k=6..8`) combining
    DeepSeek-V3 aux-loss-free `router_balance_bias` + `router_z_loss` + online matured `GRPO-LOTO`
    prior + `PrecisionWeightedToolConsensus` inverse-variance fusion.
  - `audit_zero_host_syncs == 0`, ZERO runtime `torch.tensor(...)`, ZERO `cuSOLVER` syncs,
    strict IEEE `FP32` master precision (`FP64`-gradcheck safe), `N=0` autograd-connected
    `.backward()` safe, `N=1`, odd `D`, `100%` NaN/missingness -> `0` NaNs, `0.00e+00` causality.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .wave6_frontier_innovations_sota import PrecisionWeightedToolConsensus

__all__ = [
    "CANONICAL_FM8_PART_IDS_9",
    "MASSIVE_TOOL_CATALOG_32",
    "NUM_ARSENAL_DOMAINS",
    "NUM_ARSENAL_TOOLS",
    "TOOL_DOMAINS_8",
    "TOOL_NAMES_32",
    "VERIFIED_6_TOOL_CODES",
    "VERIFIED_6_TOOL_INDICES",
    "Arsenal32AttachmentHandle",
    "MassiveArsenal32Config",
    "MassiveQuantToolArsenal32",
    "NamedMarketFeatureBundle",
    "ToolSpec32",
    "VectorizedMarketSignalBank32",
    "attach_massive_tool_arsenal_32_to_f4",
]

VALID_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
_US_COST_2X: float = 10.0e-4  # 2 * 5 bps
_CN_COST_2X: float = 20.0e-4  # 2 * (5 bps comm + 5 bps post-2023-08-28 CN stamp duty)
_CRYPTO_COST_2X: float = 12.0e-4  # 2 * 6 bps spot/perp taker + funding baseline
CANONICAL_FM8_PART_IDS_9: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_CANONICAL_FM8_COST_2X_9: tuple[float, ...] = (
    _US_COST_2X,
    _US_COST_2X,
    _US_COST_2X,
    _US_COST_2X,
    _CN_COST_2X,
    _CN_COST_2X,
    _CN_COST_2X,
    _CRYPTO_COST_2X,
    _CRYPTO_COST_2X,
)
_NUM_FM8_BUCKETS: int = len(CANONICAL_FM8_PART_IDS_9)
# Minimal semantically verified 6-tool subset for Experiment B (Astra #45 §3/§5)
VERIFIED_6_TOOL_CODES: tuple[str, ...] = ("T01", "T03", "T09", "T11", "T13", "T17")
VERIFIED_6_TOOL_INDICES: tuple[int, ...] = (0, 2, 8, 10, 12, 16)

TOOL_DOMAINS_8: tuple[str, ...] = (
    "trend_momentum",
    "reversion_traps",
    "microstructure_costs",
    "factor_graph_structure",
    "volatility_tail_risk",
    "fundamentals_pit",
    "news_charts_multimodal",
    "macro_meta_antihallucination",
)
NUM_ARSENAL_DOMAINS: int = len(TOOL_DOMAINS_8)


@dataclass(frozen=True)
class ToolSpec32:
    """Canonical specification for each tool in the 32-tool market-casuistry arsenal."""

    index: int
    code: str
    domain: str
    name: str
    description: str

    @property
    def canonical_id(self) -> str:
        """Namespaced ID (`ARSENAL32_T01..ARSENAL32_T32`), avoiding `T11..T14` collisions."""
        return f"ARSENAL32_{self.code}"


MASSIVE_TOOL_CATALOG_32: tuple[ToolSpec32, ...] = (
    # Domain 0: Trend / Momentum (T01-T04)
    ToolSpec32(0, "T01", "trend_momentum", "micro_momentum_drift", "Short-horizon drift signal."),
    ToolSpec32(1, "T02", "trend_momentum", "trend_efficiency_ratio", "Net path efficiency ratio."),
    ToolSpec32(2, "T03", "trend_momentum", "vol_adjusted_momentum_slope", "Vol-scaled slope."),
    ToolSpec32(3, "T04", "trend_momentum", "xsec_momentum_acceleration", "X-sec mom acceleration."),
    # Domain 1: Reversion / Traps (T05-T08)
    ToolSpec32(4, "T05", "reversion_traps", "short_term_liquidity_reversal", "Liquidity reversal."),
    ToolSpec32(5, "T06", "reversion_traps", "false_breakout_bull_trap", "False breakout detector."),
    ToolSpec32(6, "T07", "reversion_traps", "extreme_zscore_skew_dislocation", "Tail dislocation."),
    ToolSpec32(7, "T08", "reversion_traps", "vol_squeeze_breakout_readiness", "Squeeze readiness."),
    # Domain 2: Microstructure / Costs (T09-T12)
    ToolSpec32(8, "T09", "microstructure_costs", "amihud_kyle_impact", "Amihud/Kyle impact."),
    ToolSpec32(9, "T10", "microstructure_costs", "volume_surprise_spike", "Volume surprise spike."),
    ToolSpec32(
        10, "T11", "microstructure_costs", "turnover_sr2x_net_edge", "SR2x net edge filter."
    ),
    ToolSpec32(11, "T12", "microstructure_costs", "corwin_schultz_spread", "Effective spread."),
    # Domain 3: Factor / Graph Structure (T13-T16)
    ToolSpec32(12, "T13", "factor_graph_structure", "dynamic_market_beta_resid", "Beta residual."),
    ToolSpec32(13, "T14", "factor_graph_structure", "emergent_cluster_leader", "O(N*M) leader."),
    ToolSpec32(14, "T15", "factor_graph_structure", "xsec_dispersion_breakdown", "Dispersion."),
    ToolSpec32(15, "T16", "factor_graph_structure", "large_to_small_spillover", "Lead-lag flow."),
    # Domain 4: Volatility / Tail Risk (T17-T20)
    ToolSpec32(16, "T17", "volatility_tail_risk", "downside_semivar_cvar_shield", "CVaR shield."),
    ToolSpec32(
        17, "T18", "volatility_tail_risk", "vol_of_vol_regime_transition", "VoV transition."
    ),
    ToolSpec32(18, "T19", "volatility_tail_risk", "jump_vs_continuous_diffusion", "Jump excess."),
    ToolSpec32(19, "T20", "volatility_tail_risk", "drawdown_velocity_pressure", "DD velocity."),
    # Domain 5: Fundamentals PIT (T21-T24)
    ToolSpec32(20, "T21", "fundamentals_pit", "value_earnings_yield_pit", "PIT value surprise."),
    ToolSpec32(21, "T22", "fundamentals_pit", "quality_distress_shield", "Quality distress."),
    ToolSpec32(22, "T23", "fundamentals_pit", "fundamental_price_divergence", "Fund-price gap."),
    ToolSpec32(23, "T24", "fundamentals_pit", "filing_staleness_decay", "PIT staleness decay."),
    # Domain 6: News / Charts / Multimodal (T25-T28)
    ToolSpec32(24, "T25", "news_charts_multimodal", "news_sentiment_velocity", "News velocity."),
    ToolSpec32(25, "T26", "news_charts_multimodal", "price_vs_news_confirmation", "Price vs news."),
    ToolSpec32(
        26, "T27", "news_charts_multimodal", "candle_wick_body_rejection", "Wick rejection."
    ),
    ToolSpec32(
        27, "T28", "news_charts_multimodal", "cross_modal_consensus_fallback", "MM fallback."
    ),
    # Domain 7: Macro / Meta / Anti-Hallucination (T29-T32)
    ToolSpec32(28, "T29", "macro_meta_antihallucination", "macro_risk_on_off_cond", "Macro cond."),
    ToolSpec32(29, "T30", "macro_meta_antihallucination", "global_stress_contagion", "RMT shield."),
    ToolSpec32(
        30, "T31", "macro_meta_antihallucination", "rank_inertia_churn_damper", "Churn damper."
    ),
    ToolSpec32(31, "T32", "macro_meta_antihallucination", "epistemic_trap_veto_meta", "Trap veto."),
)
NUM_ARSENAL_TOOLS: int = len(MASSIVE_TOOL_CATALOG_32)
TOOL_NAMES_32: tuple[str, ...] = tuple(t.name for t in MASSIVE_TOOL_CATALOG_32)


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _no_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _as_dev_dtype(x: Tensor, dev: torch.device, cd: torch.dtype) -> Tensor:
    """Zero-op fast path when tensor already lives on `(dev, cd)` (`0` Dynamo breaks)."""
    if x.device == dev and x.dtype == cd:
        return x
    return x.to(device=dev, dtype=cd)


def _sanitize(x: Tensor, fill: float = 0.0, clip: float | None = None) -> Tensor:
    y = torch.where(torch.isfinite(x), x, float(fill))
    if clip is not None:
        y = y.clamp(-float(clip), float(clip))
    return y


def _safe_col(x: Tensor | None, idx: int, n: int, dev: torch.device, cd: torch.dtype) -> Tensor:
    """Extract 1D column `idx` from `[N, C]` tensor (zeros if out-of-range; NO modulo wrap)."""
    if x is None or x.ndim < 2 or int(x.shape[0]) != n or idx < 0 or idx >= int(x.shape[-1]):
        return torch.zeros(n, device=dev, dtype=cd)
    return _sanitize(_as_dev_dtype(x[:, idx], dev, cd), 0.0, clip=50.0)


def _safe_slice_mean(
    x: Tensor | None,
    start: int,
    end: int,
    n: int,
    dev: torch.device,
    cd: torch.dtype,
    *,
    strict_range: bool = False,
) -> Tensor:
    if x is None or x.ndim < 2 or int(x.shape[0]) != n or int(x.shape[-1]) == 0:
        return torch.zeros(n, device=dev, dtype=cd)
    c = int(x.shape[-1])
    if strict_range and start >= c:
        return torch.zeros(n, device=dev, dtype=cd)
    lo = min(start, c - 1)
    hi = max(lo + 1, min(end, c))
    return _sanitize(_as_dev_dtype(x[:, lo:hi], dev, cd), 0.0, clip=50.0).mean(dim=-1)


def _build_fm8_part_weights(
    fm8_part_id: Tensor | None,
    w_row: Tensor,
    canon_ids: Tensor,
    *,
    pm_raw: Tensor | None = None,
) -> Tensor | None:
    """Build `[N, 9]` masked FM-8 partition indicator matrix (`0` host syncs, `0` loops)."""
    if pm_raw is not None:
        return pm_raw.to(dtype=w_row.dtype) * w_row
    if fm8_part_id is None:
        return None
    pid = fm8_part_id.reshape(-1, 1)
    if pid.device != w_row.device or pid.dtype != torch.int64:
        pid = pid.to(device=w_row.device, dtype=torch.int64)
    c9 = canon_ids if canon_ids.device == w_row.device else canon_ids.to(device=w_row.device)
    return (pid == c9.reshape(1, -1)).to(dtype=w_row.dtype) * w_row


def _chunk_slice_mean(x: Tensor, idx: int, n_chunks: int = 8) -> Tensor:
    """Bit-identical slice mean matching `tensor_split(x, n_chunks, dim=-1)[idx].mean(-1)`."""
    d = int(x.shape[-1])
    q, rem = divmod(d, n_chunks)
    lo = idx * (q + 1) if idx < rem else rem * (q + 1) + (idx - rem) * q
    hi = lo + (q + 1 if idx < rem else q)
    return x[:, lo:hi].mean(dim=-1)


def _seg_mean_1d(
    x: Tensor,
    w_row_1d: Tensor,
    w_sum: Tensor,
    pm: Tensor | None,
    *,
    w_bool: Tensor | None = None,
    pm_bool: Tensor | None = None,
    pm_cnt_clamped: Tensor | None = None,
    z0: Tensor | None = None,
) -> Tensor:
    """Broadcast per-FM-8-partition masked mean `[N]` (`0-ULP` cross-market isolation)."""
    zero_v: Tensor | float = 0.0 if z0 is None else z0
    if pm is None:
        wb = (w_row_1d > 0.5) if w_bool is None else w_bool
        x_s = torch.where(wb, x, zero_v)
        return (x_s.sum() / w_sum).expand_as(x)
    pb = (pm > 0.5) if pm_bool is None else pm_bool
    denom = pm.sum(dim=0).clamp_min(1.0) if pm_cnt_clamped is None else pm_cnt_clamped
    x_k = torch.where(pb, x.unsqueeze(-1), zero_v)
    mu_k = x_k.sum(dim=0) / denom
    return torch.where(pb, mu_k.unsqueeze(0), zero_v).sum(dim=-1)


def _seg_std_1d(
    x: Tensor,
    mu: Tensor,
    w_row_1d: Tensor,
    w_sum: Tensor,
    pm: Tensor | None,
    eps2: float = 1e-4,
    *,
    w_bool: Tensor | None = None,
    pm_bool: Tensor | None = None,
    pm_cnt_clamped: Tensor | None = None,
    z0: Tensor | None = None,
) -> Tensor:
    """Broadcast per-FM-8-partition masked std `[N]` (`0-ULP` cross-market isolation)."""
    zero_v: Tensor | float = 0.0 if z0 is None else z0
    sq = (x - mu).square()
    if pm is None:
        wb = (w_row_1d > 0.5) if w_bool is None else w_bool
        sq_s = torch.where(wb, sq, zero_v)
        return torch.sqrt(sq_s.sum() / w_sum + eps2).expand_as(x)
    pb = (pm > 0.5) if pm_bool is None else pm_bool
    denom = pm.sum(dim=0).clamp_min(1.0) if pm_cnt_clamped is None else pm_cnt_clamped
    sq_k = torch.where(pb, sq.unsqueeze(-1), zero_v)
    var_k = sq_k.sum(dim=0) / denom
    sd_k = torch.sqrt(var_k + eps2)
    return torch.where(pb, sd_k.unsqueeze(0), zero_v).sum(dim=-1).clamp_min(math.sqrt(eps2))


def _safe_xsec_zscore_2d(
    x: Tensor,
    w_row: Tensor,
    eps: float = 1e-4,
    *,
    w_bool_2d: Tensor | None = None,
    z0: Tensor | None = None,
) -> Tensor:
    """Vectorized zero-sync cross-sectional z-score across `[N, C]` masked by `w_row [N, 1]`."""
    zero_v: Tensor | float = 0.0 if z0 is None else z0
    w_bool = (w_row > 0.5) if w_bool_2d is None else w_bool_2d
    x_s = torch.where(w_bool, x, zero_v)
    w_sum = w_row.sum(dim=0, keepdim=True)  # [1, 1]
    has_xsec = w_sum > 1.0
    inv_w = 1.0 / w_sum.clamp_min(1.0)
    mu = x_s.sum(dim=0, keepdim=True) * inv_w
    xc = torch.where(w_bool, x_s - mu, zero_v)
    var = (xc * xc).sum(dim=0, keepdim=True) * inv_w
    sd = torch.sqrt(var + eps * eps)
    z = torch.where(has_xsec, xc / sd, zero_v)
    return 2.5 * torch.tanh(z / 2.5) * w_row


def _safe_xsec_zscore_2d_fm8(
    x: Tensor,
    w_row: Tensor,
    pm: Tensor | None,
    eps: float = 1e-4,
    *,
    pm_b3: Tensor | None = None,
    p_cnt: Tensor | None = None,
    w_bool_2d: Tensor | None = None,
    z0: Tensor | None = None,
) -> Tensor:
    """Per-FM-8-partition masked z-score `[N, C]` (`0` syncs, literal `0-ULP` cross-market)."""
    if pm is None:
        return _safe_xsec_zscore_2d(x, w_row, eps=eps, w_bool_2d=w_bool_2d, z0=z0)
    zero_v: Tensor | float = 0.0 if z0 is None else z0
    pm_bool = (pm > 0.5).unsqueeze(-1) if pm_b3 is None else pm_b3  # [N, 9, 1]
    x_k = torch.where(pm_bool, x.unsqueeze(1), zero_v)  # [N, 9, C]
    cnt = pm.sum(dim=0) if p_cnt is None else p_cnt  # [9]
    has_xsec_k = cnt > 1.0  # [9]
    inv_cnt = 1.0 / cnt.clamp_min(1.0)  # [9]
    mu_kc = x_k.sum(dim=0) * inv_cnt.unsqueeze(-1)  # [9, C]
    xc_k = torch.where(pm_bool, x_k - mu_kc.unsqueeze(0), zero_v)  # [N, 9, C]
    var_kc = (xc_k * xc_k).sum(dim=0) * inv_cnt.unsqueeze(-1)  # [9, C]
    sd_kc = torch.sqrt(var_kc + eps * eps)  # [9, C]
    inv_sd_kc = torch.where(has_xsec_k.unsqueeze(-1), 1.0 / sd_kc, zero_v)
    z = (xc_k * inv_sd_kc.unsqueeze(0)).sum(dim=1)  # [N, C]
    return 2.5 * torch.tanh(z / 2.5) * w_row


_MAD_TO_SIGMA: float = 1.4826022185056018
_IQR_TO_SIGMA: float = 1.3489795003921634


def _safe_xsec_mad_norm_2d(
    x: Tensor,
    w_row: Tensor,
    eps: float = 1e-4,
    *,
    w_bool_2d: Tensor | None = None,
    z0: Tensor | None = None,
) -> Tensor:
    """Robust causal cross-sectional MAD norm `[N, C]` (`0` syncs, `0*NaN` backward-safe).

    Order statistics run strictly inside `torch.no_grad()` (Envelope-Theorem detached location
    and scale -> smooth finite gradients, zero `torch.sort` in autograd). Uses a 3-tier
    breakdown-safe scale hierarchy: `1.4826*MAD` -> `IQR/1.349` -> median-centered `RMS`.
    """
    n, _c = int(x.shape[0]), int(x.shape[1])
    dev, cd = x.device, x.dtype
    zero_v: Tensor | float = 0.0 if z0 is None else z0
    w_bool = (w_row > 0.5) if w_bool_2d is None else w_bool_2d  # [N, 1]
    valid_2d = w_bool & torch.isfinite(x)  # [N, C]
    x_s = torch.where(valid_2d, x, zero_v)
    if n <= 1:
        return x_s * 0.0
    with torch.no_grad():
        cnt = valid_2d.to(dtype=torch.int64).sum(dim=0, keepdim=True)  # [1, C]
        has_xsec = (cnt > 1) & valid_2d  # [N, C]
        cnt_c = cnt.clamp_min(1)
        lo = ((cnt_c - 1) >> 1).clamp(0, n - 1)
        hi = (cnt_c >> 1).clamp(0, n - 1)
        q25_i = ((cnt_c - 1) >> 2).clamp(0, n - 1)
        q75_i = (((cnt_c - 1) * 3) >> 2).clamp(0, n - 1)
        inf_s = torch.full((), float("inf"), device=dev, dtype=cd)
        x_det = x_s.detach()

        x_sorted = torch.sort(torch.where(valid_2d, x_det, inf_s), dim=0).values
        med = 0.5 * (x_sorted.gather(0, lo) + x_sorted.gather(0, hi))
        med = torch.where(cnt > 0, med, zero_v)
        iqr_scale = (x_sorted.gather(0, q75_i) - x_sorted.gather(0, q25_i)) / _IQR_TO_SIGMA
        iqr_scale = torch.where(cnt > 1, iqr_scale.clamp_min(0.0), zero_v)

        dev_abs = torch.where(valid_2d, (x_det - med).abs(), inf_s)
        dev_sorted = torch.sort(dev_abs, dim=0).values
        mad_raw = 0.5 * (dev_sorted.gather(0, lo) + dev_sorted.gather(0, hi))
        mad_scale = torch.where(cnt > 1, mad_raw.clamp_min(0.0) * _MAD_TO_SIGMA, zero_v)

        xc_det = torch.where(valid_2d, x_det - med, zero_v)
        rms_fb = torch.sqrt(
            (xc_det * xc_det).sum(dim=0, keepdim=True) / cnt_c.to(dtype=cd) + eps * eps
        )
        scale_raw = torch.where(
            mad_scale > eps,
            mad_scale,
            torch.where(iqr_scale > eps, iqr_scale, rms_fb),
        )
        scale_safe = torch.sqrt(scale_raw * scale_raw + eps * eps)

    xc = torch.where(valid_2d, x_s - med, zero_v)
    z = torch.where(has_xsec, xc / scale_safe, zero_v)
    return 2.5 * torch.tanh(z / 2.5) * w_row


def _safe_xsec_mad_norm_2d_fm8(
    x: Tensor,
    w_row: Tensor,
    pm: Tensor | None,
    eps: float = 1e-4,
    *,
    pm_b3: Tensor | None = None,
    p_cnt: Tensor | None = None,
    w_bool_2d: Tensor | None = None,
    z0: Tensor | None = None,
) -> Tensor:
    """Per-FM-8-partition robust causal MAD norm `[N, C]` (`0` syncs, literal `0-ULP` FM-8)."""
    if pm is None:
        return _safe_xsec_mad_norm_2d(x, w_row, eps=eps, w_bool_2d=w_bool_2d, z0=z0)
    del p_cnt
    n, c = int(x.shape[0]), int(x.shape[1])
    dev, cd = x.device, x.dtype
    zero_v: Tensor | float = 0.0 if z0 is None else z0
    pm_bool_3 = (pm > 0.5).unsqueeze(-1) if pm_b3 is None else pm_b3  # [N, 9, 1]
    pm_bool_2 = pm_bool_3.squeeze(-1)  # [N, 9]
    has_p = pm_bool_2.any(dim=-1)  # [N]
    valid_2d = has_p.unsqueeze(-1) & torch.isfinite(x)  # [N, C]
    x_s = torch.where(valid_2d, x, zero_v)
    if n <= 1:
        return x_s * 0.0
    with torch.no_grad():
        n_buckets_ext = _NUM_FM8_BUCKETS + 1
        b_arg = pm_bool_2.to(dtype=torch.int64).argmax(dim=-1)  # [N] in 0..8
        part_id = torch.where(has_p, b_arg, torch.full_like(b_arg, _NUM_FM8_BUCKETS))
        ones_i64 = torch.ones_like(part_id)
        tot_b = torch.zeros((n_buckets_ext,), device=dev, dtype=torch.int64).scatter_add(
            0, part_id, ones_i64
        )
        starts_b = torch.cumsum(tot_b, dim=0) - tot_b
        start_n = starts_b.index_select(0, part_id).unsqueeze(-1)  # [N, 1]

        part_nc = part_id.unsqueeze(-1).expand(n, c)
        cnt_v_bc = torch.zeros((n_buckets_ext, c), device=dev, dtype=torch.int64).scatter_add(
            0, part_nc, valid_2d.to(dtype=torch.int64)
        )
        n_v = cnt_v_bc.index_select(0, part_id)  # [N, C]
        n_v_c = n_v.clamp_min(1)
        has_xsec = (n_v > 1) & valid_2d  # [N, C]

        lo = (start_n + ((n_v_c - 1) >> 1)).clamp(0, n - 1)
        hi = (start_n + (n_v_c >> 1)).clamp(0, n - 1)
        q25_i = (start_n + ((n_v_c - 1) >> 2)).clamp(0, n - 1)
        q75_i = (start_n + (((n_v_c - 1) * 3) >> 2)).clamp(0, n - 1)

        key = (part_nc << 1) + (~valid_2d).to(dtype=torch.int64)
        inf_s = torch.full((), float("inf"), device=dev, dtype=cd)
        x_det = x_s.detach()

        # Pass 1: exact per-partition sorted values -> median & IQR (`0-ULP` FM-8 isolated)
        x_masked = torch.where(valid_2d, x_det, inf_s)
        val_ord = torch.argsort(x_masked, dim=0, stable=True)
        key_ord = torch.argsort(key.gather(0, val_ord), dim=0, stable=True)
        order = val_ord.gather(0, key_ord)
        x_sorted = x_det.gather(0, order)
        med = 0.5 * (x_sorted.gather(0, lo) + x_sorted.gather(0, hi))
        med = torch.where(valid_2d, med, zero_v)
        iqr_scale = (x_sorted.gather(0, q75_i) - x_sorted.gather(0, q25_i)) / _IQR_TO_SIGMA
        iqr_scale = torch.where(has_xsec, iqr_scale.clamp_min(0.0), zero_v)

        # Pass 2: exact per-partition sorted |x - med| -> MAD (`0-ULP` FM-8 isolated)
        dev_abs = torch.where(valid_2d, (x_det - med).abs(), zero_v)
        dev_masked = torch.where(valid_2d, dev_abs, inf_s)
        d_val_ord = torch.argsort(dev_masked, dim=0, stable=True)
        d_key_ord = torch.argsort(key.gather(0, d_val_ord), dim=0, stable=True)
        d_order = d_val_ord.gather(0, d_key_ord)
        d_sorted = dev_abs.gather(0, d_order)
        mad_raw = 0.5 * (d_sorted.gather(0, lo) + d_sorted.gather(0, hi))
        mad_scale = torch.where(has_xsec, mad_raw.clamp_min(0.0) * _MAD_TO_SIGMA, zero_v)

        # Tier-3 fallback: deterministic per-FM-8 RMS around median (ultra-sparse event tools)
        sq_det = torch.where(valid_2d, (x_det - med).square(), zero_v)
        sq_k = torch.where(pm_bool_3, sq_det.unsqueeze(1), zero_v).sum(dim=0)  # [9, C]
        cnt_kc = cnt_v_bc[:_NUM_FM8_BUCKETS].to(dtype=cd).clamp_min(1.0)  # [9, C]
        rms_kc = torch.sqrt(sq_k / cnt_kc + eps * eps)
        rms_fb = torch.where(pm_bool_3, rms_kc.unsqueeze(0), zero_v).sum(dim=1)  # [N, C]

        scale_raw = torch.where(
            mad_scale > eps,
            mad_scale,
            torch.where(iqr_scale > eps, iqr_scale, rms_fb),
        )
        scale_safe = torch.sqrt(scale_raw * scale_raw + eps * eps)

    xc = torch.where(valid_2d, x_s - med, zero_v)
    z = torch.where(has_xsec, xc / scale_safe, zero_v)
    return 2.5 * torch.tanh(z / 2.5) * w_row


_ARSENAL32_CACHE_BATCH_KEYS: tuple[str, ...] = (
    "fm8_partition_ids",
    "fm8_partition_id",
    "prices",
    "fundamentals",
    "macro",
    "news",
    "charts",
    "physics",
    "physics_v4",
    "context",
    "high_snr_context",
    "exposures",
    "rmt_loadings",
    "modality_era_tags",
    "modality_mask",
    "modality_present",
    "modality_age",
    "corwin_schultz_hl2",
    "realized_vol",
    "adv_usd",
    "named_features",
)

_NAMED_FEATURE_FIELDS: tuple[str, ...] = (
    "liquidity",
    "high_low_range",
    "dollar_volume",
    "hist_high",
    "hist_low",
    "modality_age",
    "macro_regime_series",
    "asset_uid",
    "asof_valid_mask",
)


@dataclass(frozen=True)
class NamedMarketFeatureBundle:
    """Explicit named feature contract replacing fragile positional `prices[:, idx]` reads.

    100% optional: when omitted (`None`) and absent from `batch["named_features"]`,
    `VectorizedMarketSignalBank32` and `MassiveQuantToolArsenal32` run the exact legacy path
    with literal `0.000e+00 / 0-ULP` parity.

    Fields (`N` = active assets in session `t`):
      - `liquidity`: `[N]` or `[N, 1]` explicit liquidity score -> `T05`.
      - `high_low_range`: `[N]` or `[N, 1]` explicit realized intraday high-low range -> `T08`.
      - `dollar_volume`: `[N]` or `[N, 1]` explicit dollar volume (`>= 0`) -> `T10` (`log1p` xsec
        surprise) & `adv` fallback when `adv_usd` is omitted (`T09`, `T11`, `T16`).
      - `hist_high`, `hist_low`: `[N, T>=2]` chronological causal high/low bars (`[:, -1]` = bar
        `t`, `[:, -2]` = bar `t-1`) -> `T12` Corwin-Schultz 2-bar effective spread.
      - `modality_age`: `[N, M]` or `[N]` (1D = fundamentals filing age in days) -> `T24` / `T25`.
      - `macro_regime_series`: causal time-series ending at session `t` (`[T]`, `[1, T]`, `[N, T]`,
        `[1, T, C]`, or `[N, T, C]`; or 2D `[T, C]` ONLY when `macro_regime_layout="tc"`!) -> `T29`
        normalized along time (NOT cross-section!) so broadcast session macro survives instead of
        collapsing to `std == 0.0` with zero `[N, T]` vs `[T, C]` transposition collision at `T==N`.
      - `macro_regime_layout`: explicit 2D disambiguator (`"nt"` default = `[1 or N, T]`,
        `"tc"` = broadcast `[T, C]`).
      - `asset_uid`: `[N]` permanent integer asset ID -> `T31` `prev_alpha` rollover alignment.
      - `asof_valid_mask`: `[N]` or `[N, 1]` strictly as-of causal validity mask intersected into
        `w_row` before any cross-sectional reduction (`0*NaN` & `0-ULP` bleed immunity).
    """

    liquidity: Tensor | None = None
    high_low_range: Tensor | None = None
    dollar_volume: Tensor | None = None
    hist_high: Tensor | None = None
    hist_low: Tensor | None = None
    modality_age: Tensor | None = None
    macro_regime_series: Tensor | None = None
    macro_regime_layout: Literal["nt", "tc"] = "nt"
    asset_uid: Tensor | None = None
    asof_valid_mask: Tensor | None = None


def _extract_fm8_partition_ids(
    batch: Mapping[str, Any] | None,
    *,
    expected_n: int | None = None,
) -> Tensor | None:
    """Read canonical `fm8_partition_ids` or legacy `fm8_partition_id` (`F4-AUD-1`)."""
    if not isinstance(batch, Mapping):
        return None
    for key in ("fm8_partition_ids", "fm8_partition_id"):
        cand = batch.get(key)
        if isinstance(cand, Tensor) and (expected_n is None or int(cand.numel()) == expected_n):
            return cand
    return None


def _resolve_named_features(
    batch: Mapping[str, Any] | None,
    named_features: NamedMarketFeatureBundle | None,
) -> NamedMarketFeatureBundle | None:
    if named_features is not None:
        return named_features
    if isinstance(batch, Mapping):
        cand = batch.get("named_features")
        if isinstance(cand, NamedMarketFeatureBundle):
            return cand
    return None


def _nf_1d(
    t: Tensor | None,
    n: int,
    dev: torch.device,
    cd: torch.dtype,
    *,
    fill: float = 0.0,
    clip: float | None = 50.0,
) -> Tensor | None:
    """Validate and extract a 1D `[N]` or `[N, 1]` named tensor (`0` syncs)."""
    if not isinstance(t, Tensor):
        return None
    if not (
        (t.ndim == 1 and int(t.shape[0]) == n)
        or (t.ndim == 2 and int(t.shape[0]) == n and int(t.shape[1]) == 1)
    ):
        return None
    return _sanitize(_as_dev_dtype(t.reshape(n), dev, cd), fill, clip=clip)


def _nf_asof_bool(
    nf: NamedMarketFeatureBundle | None,
    n: int,
    dev: torch.device,
    cd: torch.dtype,
) -> Tensor | None:
    """Extract 1D bool `[N]` as-of validity mask from `NamedMarketFeatureBundle` (`0` syncs)."""
    if nf is None or not isinstance(nf.asof_valid_mask, Tensor):
        return None
    m = nf.asof_valid_mask
    if not (
        (m.ndim == 1 and int(m.shape[0]) == n)
        or (m.ndim == 2 and int(m.shape[0]) == n and int(m.shape[1]) == 1)
    ):
        return None
    m1 = m.reshape(n)
    if m1.dtype == torch.bool:
        return m1 if m1.device == dev else m1.to(device=dev)
    mc = _as_dev_dtype(m1, dev, cd)
    return torch.isfinite(mc) & (mc > 0.5)


def _extract_modality_age(
    raw_age: Any,
    n: int,
    dev: torch.device,
    cd: torch.dtype,
) -> Tensor:
    """Extract sanitized `[N, 5]` modality staleness ages (supports `[N, M]` and 1D `[N]`)."""
    if isinstance(raw_age, Tensor) and int(raw_age.shape[0]) == n:
        if raw_age.ndim >= 2 and int(raw_age.shape[1]) > 0:
            ma_c = _sanitize(_as_dev_dtype(raw_age[:, :5], dev, cd), 0.0).clamp(0.0, 600.0)
            if int(ma_c.shape[1]) < 5:
                pad_a = torch.zeros((n, 5 - int(ma_c.shape[1])), device=dev, dtype=cd)
                ma_c = torch.cat((ma_c, pad_a), dim=-1)
            return ma_c
        if raw_age.ndim == 1:
            age_f = _sanitize(_as_dev_dtype(raw_age, dev, cd), 0.0).clamp(0.0, 600.0)
            z_col = torch.zeros_like(age_f)
            return torch.stack((z_col, age_f, z_col, z_col, z_col), dim=-1)
    return torch.zeros((n, 5), device=dev, dtype=cd)


def _compute_corwin_schultz_spread(
    hl4_raw: Tensor | None,
    n: int,
    dev: torch.device,
    cd: torch.dtype,
) -> Tensor:
    """Exact causal Corwin-Schultz (2012) 2-bar high-low spread from `[N, 4]=(H_t,L_t,H_p,L_p)`."""
    if (
        not isinstance(hl4_raw, Tensor)
        or hl4_raw.ndim < 2
        or int(hl4_raw.shape[0]) != n
        or int(hl4_raw.shape[-1]) < 4
    ):
        return torch.zeros(n, device=dev, dtype=cd)
    hl4 = _as_dev_dtype(hl4_raw[:, :4], dev, cd)
    hl_ok = (
        torch.isfinite(hl4).all(dim=-1)
        & (hl4 > 0.0).all(dim=-1)
        & (hl4[:, 0] >= hl4[:, 1])
        & (hl4[:, 2] >= hl4[:, 3])
    )
    h_t = torch.where(hl_ok, hl4[:, 0], 1.0)
    l_t = torch.where(hl_ok, hl4[:, 1], 1.0)
    h_p = torch.where(hl_ok, hl4[:, 2], 1.0)
    l_p = torch.where(hl_ok, hl4[:, 3], 1.0)
    beta_cs = torch.log(h_p / l_p).square() + torch.log(h_t / l_t).square()
    gamma_cs = torch.log(torch.maximum(h_t, h_p) / torch.minimum(l_t, l_p)).square()
    cs_denom = 3.0 - 2.0 * math.sqrt(2.0)
    alpha_cs = (
        (math.sqrt(2.0) - 1.0) * torch.sqrt(beta_cs.clamp_min(0.0)) / cs_denom
        - torch.sqrt((gamma_cs / cs_denom).clamp_min(0.0))
    ).clamp(-10.0, 10.0)
    ea_cs = torch.exp(alpha_cs)
    s_cs = (2.0 * (ea_cs - 1.0) / (1.0 + ea_cs)).clamp_min(0.0)
    return torch.where(hl_ok, s_cs, 0.0)


def _resolve_corwin_schultz_hl4(
    nf: NamedMarketFeatureBundle | None,
    b: Mapping[str, Any],
    n: int,
) -> Tensor | None:
    """Resolve `[N, 4] = (H_t, L_t, H_{t-1}, L_{t-1})` from named H/L bars or legacy batch."""
    if (
        nf is not None
        and isinstance(nf.hist_high, Tensor)
        and isinstance(nf.hist_low, Tensor)
        and nf.hist_high.ndim >= 2
        and nf.hist_low.ndim >= 2
        and int(nf.hist_high.shape[0]) == n
        and int(nf.hist_low.shape[0]) == n
        and int(nf.hist_high.shape[-1]) >= 2
        and int(nf.hist_low.shape[-1]) >= 2
    ):
        hh = nf.hist_high
        hl = nf.hist_low
        return torch.stack((hh[:, -1], hl[:, -1], hh[:, -2], hl[:, -2]), dim=-1)
    cs_hl2 = b.get("corwin_schultz_hl2")
    return cs_hl2 if isinstance(cs_hl2, Tensor) else None


def _causal_rolling_macro_t29(
    series: Tensor,
    n: int,
    dev: torch.device,
    cd: torch.dtype,
    *,
    use_mad: bool = False,
    eps: float = 1e-4,
    max_window: int = 63,
    layout: Literal["nt", "tc"] = "nt",
) -> Tensor:
    """Causal rolling time-series normalization for `T29` (`0` syncs, `0*NaN`, `0-ULP` FM-8).

    Normalizes current session `t` (`[:, -1]`) strictly against its own trailing causal history
    `[:, -W:]` along the time axis (NEVER across assets!), preserving broadcast session macro
    signals instead of annihilating them to `std == 0.0` via cross-sectional centering.
    """
    if not isinstance(series, Tensor) or series.numel() == 0:
        return torch.zeros(n, device=dev, dtype=cd)
    s_raw = _as_dev_dtype(series, dev, cd)

    def _masked_chan_mean(x_c: Tensor) -> Tensor:
        ok_c = torch.isfinite(x_c)
        cnt_c = ok_c.to(dtype=cd).sum(dim=-1)
        x_clean = torch.where(ok_c, x_c, 0.0)
        mean_c = x_clean.sum(dim=-1) / cnt_c.clamp_min(1.0)
        nan_s = torch.full((), float("nan"), device=dev, dtype=cd)
        return torch.where(cnt_c > 0.5, mean_c, nan_s)

    if s_raw.ndim == 1:
        s2 = s_raw.unsqueeze(0)  # [1, T]
    elif s_raw.ndim == 2:
        if layout == "tc":
            s2 = _masked_chan_mean(s_raw).unsqueeze(0)  # explicit [T, C] -> [1, T]
        elif layout == "nt":
            if int(s_raw.shape[0]) not in (1, n):
                raise ValueError(
                    f"Ambiguous 2D macro_regime_series shape {tuple(s_raw.shape)} for N={n} "
                    "under layout='nt' (expected [1, T] or [N, T]; pass 3D [1, T, C]/[N, T, C] "
                    "or set macro_regime_layout='tc' for broadcast [T, C])"
                )
            s2 = s_raw  # unambiguous [1 or N, T]
        else:
            raise ValueError(f"Unknown macro_regime_layout {layout!r}; expected 'nt' or 'tc'")
    elif s_raw.ndim == 3 and int(s_raw.shape[0]) in (1, n):
        s2 = _masked_chan_mean(s_raw)  # [1 or N, T, C] -> [1 or N, T]
    else:
        return torch.zeros(n, device=dev, dtype=cd)

    t_len = int(s2.shape[-1])
    if t_len == 0:
        return torch.zeros(n, device=dev, dtype=cd)
    w_len = min(t_len, max(1, int(max_window)))
    win = s2[:, -w_len:]  # [M, W], strictly <= t
    win_ok = torch.isfinite(win)
    cur_ok = win_ok[:, -1]
    win_s = torch.where(win_ok, win, 0.0)
    cur_v = win_s[:, -1]
    cnt = win_ok.to(dtype=torch.int64).sum(dim=-1)  # [M]

    if use_mad:
        with torch.no_grad():
            cnt_c = cnt.clamp_min(1)
            lo = ((cnt_c - 1) >> 1).clamp(0, w_len - 1).unsqueeze(-1)
            hi = (cnt_c >> 1).clamp(0, w_len - 1).unsqueeze(-1)
            q25_i = ((cnt_c - 1) >> 2).clamp(0, w_len - 1).unsqueeze(-1)
            q75_i = (((cnt_c - 1) * 3) >> 2).clamp(0, w_len - 1).unsqueeze(-1)
            inf_s = torch.full((), float("inf"), device=dev, dtype=cd)
            win_det = win_s.detach()
            w_sorted = torch.sort(torch.where(win_ok, win_det, inf_s), dim=-1).values
            med = 0.5 * (w_sorted.gather(-1, lo) + w_sorted.gather(-1, hi)).squeeze(-1)
            med = torch.where(cnt > 0, med, 0.0)
            iqr_s = (w_sorted.gather(-1, q75_i) - w_sorted.gather(-1, q25_i)).squeeze(
                -1
            ) / _IQR_TO_SIGMA
            iqr_s = torch.where(cnt > 1, iqr_s.clamp_min(0.0), 0.0)
            dev_abs = torch.where(win_ok, (win_det - med.unsqueeze(-1)).abs(), inf_s)
            d_sorted = torch.sort(dev_abs, dim=-1).values
            mad_raw = 0.5 * (d_sorted.gather(-1, lo) + d_sorted.gather(-1, hi)).squeeze(-1)
            mad_s = torch.where(cnt > 1, mad_raw.clamp_min(0.0) * _MAD_TO_SIGMA, 0.0)
            xc_det = torch.where(win_ok, win_det - med.unsqueeze(-1), 0.0)
            rms_fb = torch.sqrt((xc_det * xc_det).sum(dim=-1) / cnt_c.to(dtype=cd) + eps * eps)
            scale_raw = torch.where(mad_s > eps, mad_s, torch.where(iqr_s > eps, iqr_s, rms_fb))
            scale_safe = torch.sqrt(scale_raw * scale_raw + eps * eps)
        z_multi = (cur_v - med) / scale_safe
    else:
        cnt_f = cnt.to(dtype=cd).clamp_min(1.0)
        mu = win_s.sum(dim=-1) / cnt_f
        xc = torch.where(win_ok, win_s - mu.unsqueeze(-1), 0.0)
        var = (xc * xc).sum(dim=-1) / cnt_f
        sd = torch.sqrt(var + eps * eps)
        z_multi = (cur_v - mu) / sd

    z_raw = torch.where(cnt > 1, z_multi, cur_v)
    out = torch.where(cur_ok, 2.5 * torch.tanh(z_raw / 2.5), 0.0)
    if int(out.shape[0]) == 1:
        return out.expand(n)
    return out


def _snapshot_cache_refs(
    batch: Mapping[str, Any] | None,
    prev_alpha: Tensor | None,
    context: Tensor | None,
    fm8_partition_id: Tensor | None,
    named_features: NamedMarketFeatureBundle | None = None,
) -> tuple[tuple[Any, int | None], ...]:
    """Snapshot strong object refs + tensor `._version` (0 ops, 0 syncs; defeats id() reuse)."""
    b = batch if isinstance(batch, Mapping) else None
    nf = _resolve_named_features(b, named_features)
    vals: list[Any] = [prev_alpha, context, fm8_partition_id]
    if b is not None:
        for k in _ARSENAL32_CACHE_BATCH_KEYS:
            vals.append(b.get(k))
    else:
        vals.extend([None] * len(_ARSENAL32_CACHE_BATCH_KEYS))
    if nf is not None:
        for fk in _NAMED_FEATURE_FIELDS:
            vals.append(getattr(nf, fk))
    else:
        vals.extend([None] * len(_NAMED_FEATURE_FIELDS))
    return tuple((v, int(v._version)) if isinstance(v, Tensor) else (v, None) for v in vals)


def _cache_refs_match(
    saved: Any,
    batch: Mapping[str, Any] | None,
    prev_alpha: Tensor | None,
    context: Tensor | None,
    fm8_partition_id: Tensor | None,
    named_features: NamedMarketFeatureBundle | None = None,
) -> bool:
    """True iff every cached input has identical object identity AND tensor `._version`."""
    expected_len = 3 + len(_ARSENAL32_CACHE_BATCH_KEYS) + len(_NAMED_FEATURE_FIELDS)
    if not isinstance(saved, tuple) or len(saved) != expected_len:
        return False
    for i, cur in enumerate((prev_alpha, context, fm8_partition_id)):
        ref_obj, ref_ver = saved[i]
        if isinstance(cur, Tensor):
            if cur is not ref_obj or int(cur._version) != ref_ver:
                return False
        elif cur is not ref_obj:
            return False
    b = batch if isinstance(batch, Mapping) else None
    base_b = 3
    for idx, k in enumerate(_ARSENAL32_CACHE_BATCH_KEYS, start=base_b):
        cur = b.get(k) if b is not None else None
        ref_obj, ref_ver = saved[idx]
        if isinstance(cur, Tensor):
            if cur is not ref_obj or int(cur._version) != ref_ver:
                return False
        elif cur is not ref_obj:
            return False
    nf = _resolve_named_features(b, named_features)
    base_nf = base_b + len(_ARSENAL32_CACHE_BATCH_KEYS)
    for idx, fk in enumerate(_NAMED_FEATURE_FIELDS, start=base_nf):
        cur = getattr(nf, fk) if nf is not None else None
        ref_obj, ref_ver = saved[idx]
        if isinstance(cur, Tensor):
            if cur is not ref_obj or int(cur._version) != ref_ver:
                return False
        elif cur is not ref_obj:
            return False
    return True


def _batch_is_cacheable(
    batch: Mapping[str, Any] | None,
    prev_alpha: Tensor | None,
    context: Tensor | None = None,
    named_features: NamedMarketFeatureBundle | None = None,
) -> bool:
    """True iff none of the session batch inputs carry autograd requirements (0 ops, 0 syncs)."""
    if prev_alpha is not None and prev_alpha.requires_grad:
        return False
    if context is not None and context.requires_grad:
        return False
    nf = _resolve_named_features(batch, named_features)
    if nf is not None:
        for fk in _NAMED_FEATURE_FIELDS:
            fv = getattr(nf, fk)
            if isinstance(fv, Tensor) and fv.requires_grad:
                return False
    if isinstance(batch, Mapping):
        for v in batch.values():
            if isinstance(v, Tensor) and v.requires_grad:
                return False
    return True


@dataclass(frozen=True)
class MassiveArsenal32Config:
    """Configuration for the 32-tool vectorized market-casuistry arsenal."""

    hidden_dim: int = 128
    context_dim: int = 12
    n_horizons: int = 6
    market: Literal["US", "CN", "CRYPTO"] = "US"
    top_k: int = 8
    tool_rank: int = 16
    n_clusters: int = 16
    gamma_init: float = 0.15
    balance_step: float = 0.02
    z_loss_weight: float = 1e-3
    eps: float = 1e-6
    # Wave-7G: Causal Macro-Domain Router Temporal Inertia + Mild Consistency Regularizer
    use_domain_inertia: bool = True
    domain_inertia_decay: float = 0.85
    domain_inertia_gate_init: float = 0.30
    domain_churn_weight: float = 0.02
    # Phase 1 (F4-04 / Exp B): explicit STALE_PIT policy & optional verified tool subset selector
    allow_stale_pit: bool = False
    active_tool_indices: tuple[int, ...] | None = None
    # EXP-NEXT-4 (Persistent Astra #280): opt-in FM-8-isolated robust causal MAD tool norm
    # (False by default -> literal 0.000e+00 / 0-ULP parity with existing z-score normalization!)
    use_causal_mad_tool_norm: bool = False

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(f"FM-8 invalid market {self.market!r}; valid: {VALID_MARKETS}")
        if self.hidden_dim < 8:
            raise ValueError(f"hidden_dim must be >= 8; got {self.hidden_dim}")
        if self.top_k < 1 or self.top_k > NUM_ARSENAL_TOOLS:
            raise ValueError(f"top_k must be in [1, {NUM_ARSENAL_TOOLS}]; got {self.top_k}")
        if self.active_tool_indices is None and self.top_k < 2:
            raise ValueError(f"top_k must be in [2, {NUM_ARSENAL_TOOLS}]; got {self.top_k}")
        if self.active_tool_indices is not None:
            for ti in self.active_tool_indices:
                if (
                    not isinstance(ti, int)
                    or isinstance(ti, bool)
                    or not (0 <= ti < NUM_ARSENAL_TOOLS)
                ):
                    raise ValueError(f"Invalid active_tool_indices element: {ti!r}")
            if len(self.active_tool_indices) > 0 and self.top_k > len(self.active_tool_indices):
                raise ValueError(
                    f"top_k={self.top_k} exceeds "
                    f"len(active_tool_indices)={len(self.active_tool_indices)}"
                )
        if self.tool_rank < 4:
            raise ValueError(f"tool_rank must be >= 4; got {self.tool_rank}")
        if self.n_clusters < 2:
            raise ValueError(f"n_clusters must be >= 2; got {self.n_clusters}")
        if not (0.0 <= self.domain_inertia_decay < 1.0):
            raise ValueError(
                f"domain_inertia_decay must be in [0, 1); got {self.domain_inertia_decay}"
            )
        if not (0.0 < self.domain_inertia_gate_init < 0.85):
            raise ValueError(
                "domain_inertia_gate_init must be in (0, 0.85); "
                f"got {self.domain_inertia_gate_init}"
            )
        if self.domain_churn_weight < 0.0:
            raise ValueError(f"domain_churn_weight must be >= 0; got {self.domain_churn_weight}")


class VectorizedMarketSignalBank32(nn.Module):
    """Fused zero-loop `O(N)` extractor producing all 32 canonical market-casuistry signals."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        market: Literal["US", "CN", "CRYPTO"] = "US",
        n_clusters: int = 16,
        eps: float = 1e-6,
        allow_stale_pit: bool = False,
        use_causal_mad_tool_norm: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.market = market
        self.n_clusters = int(n_clusters)
        self.eps = float(eps)
        self.allow_stale_pit = bool(allow_stale_pit)
        self.use_causal_mad_tool_norm = bool(use_causal_mad_tool_norm)
        if market == "CN":
            self.cost_2x_base = _CN_COST_2X
        elif market == "CRYPTO":
            self.cost_2x_base = _CRYPTO_COST_2X
        else:
            self.cost_2x_base = _US_COST_2X

        # Fixed canonical 9-partition FM-8 buffers (zero runtime torch.tensor calls, 0 syncs)
        fm8_ids = torch.empty(_NUM_FM8_BUCKETS, dtype=torch.int64)
        fm8_costs = torch.empty(_NUM_FM8_BUCKETS, dtype=torch.float32)
        for idx_p, (pid_v, cost_v) in enumerate(
            zip(CANONICAL_FM8_PART_IDS_9, _CANONICAL_FM8_COST_2X_9, strict=True)
        ):
            fm8_ids[idx_p] = pid_v
            fm8_costs[idx_p] = cost_v
        self.register_buffer("fm8_part_ids_buf", fm8_ids)
        self.register_buffer("fm8_cost_2x_buf", fm8_costs)

        # O(N * M) emergent cluster anchors for T14 (strictly zero N x N matrices!)
        k = torch.arange(self.n_clusters, dtype=torch.float32).unsqueeze(1)
        d_idx = torch.arange(self.hidden_dim, dtype=torch.float32).unsqueeze(0)
        denom = float(max(self.hidden_dim, self.n_clusters, 2))
        anc = torch.cos((2.0 * math.pi / denom) * (k + 0.5) * (d_idx + 1.0))
        anc = anc / math.sqrt(float(max(self.hidden_dim, 1)))
        self.cluster_anchors = nn.Parameter(anc)  # [M, D]
        self.signal_scale = nn.Parameter(torch.ones(NUM_ARSENAL_TOOLS, dtype=torch.float32))

    @torch.no_grad()
    def prepare_batch_cache(
        self,
        batch: Mapping[str, Any] | None,
        *,
        n: int,
        dev: torch.device,
        cd: torch.dtype,
        prev_alpha: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
        v15_coupling_enabled: bool = False,
        allow_stale_pit: bool | None = None,
        named_features: NamedMarketFeatureBundle | None = None,
    ) -> dict[str, Any]:
        """Precompute all `h`- and `w_row`-independent session batch signals once (`1x/sess`)."""
        b = batch if isinstance(batch, Mapping) else {}
        nf = _resolve_named_features(b, named_features)
        eff_allow_stale = self.allow_stale_pit if allow_stale_pit is None else bool(allow_stale_pit)
        fm8_pid = fm8_partition_id
        if fm8_pid is None:
            fm8_pid = _extract_fm8_partition_ids(b, expected_n=n)
        pm_raw: Tensor | None = None
        if fm8_pid is not None:
            pid = fm8_pid.reshape(-1, 1)
            if pid.device != dev or pid.dtype != torch.int64:
                pid = pid.to(device=dev, dtype=torch.int64)
            c9 = (
                self.fm8_part_ids_buf
                if self.fm8_part_ids_buf.device == dev
                else self.fm8_part_ids_buf.to(device=dev)
            )
            pm_raw = pid == c9.reshape(1, -1)  # bool [N, 9]

        prices = b.get("prices") if isinstance(b.get("prices"), Tensor) else None
        funds = b.get("fundamentals") if isinstance(b.get("fundamentals"), Tensor) else None
        macro = b.get("macro") if isinstance(b.get("macro"), Tensor) else None
        news = b.get("news") if isinstance(b.get("news"), Tensor) else None
        charts = b.get("charts") if isinstance(b.get("charts"), Tensor) else None
        phys_raw = b.get("physics", b.get("physics_v4"))
        physics = phys_raw if isinstance(phys_raw, Tensor) else None
        ctx = b.get("context", b.get("high_snr_context"))
        ctx_t = ctx if isinstance(ctx, Tensor) else None
        exp_t = b.get("exposures") if isinstance(b.get("exposures"), Tensor) else None
        rmt_t = b.get("rmt_loadings") if isinstance(b.get("rmt_loadings"), Tensor) else None

        # Modality presence mask [N, 5] & staleness age [N, 5]
        raw_era = b.get("modality_era_tags")
        if isinstance(raw_era, Tensor) and int(raw_era.shape[0]) == n and raw_era.ndim >= 2:
            et_c = _as_dev_dtype(raw_era[:, :5], dev, cd)
            if int(et_c.shape[1]) < 5:
                pad_e = torch.ones((n, 5 - int(et_c.shape[1])), device=dev, dtype=cd)
                et_c = torch.cat((et_c, pad_e), dim=-1)
            et_thresh = -0.5 if eff_allow_stale else 0.5
            mm = (torch.isfinite(et_c) & (et_c > et_thresh)).to(dtype=cd)
        else:
            raw_mm = b.get("modality_mask")
            if not isinstance(raw_mm, Tensor):
                raw_mm = b.get("modality_present")
            if isinstance(raw_mm, Tensor) and int(raw_mm.shape[0]) == n and raw_mm.ndim >= 2:
                mm_c = _as_dev_dtype(raw_mm[:, :5], dev, cd)
                if int(mm_c.shape[1]) < 5:
                    pad_m = torch.ones((n, 5 - int(mm_c.shape[1])), device=dev, dtype=cd)
                    mm_c = torch.cat((mm_c, pad_m), dim=-1)
                is_int_era = raw_mm.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
                thresh = -0.5 if (is_int_era and eff_allow_stale) else 0.5
                mm = (torch.isfinite(mm_c) & (mm_c > thresh)).to(dtype=cd)
            else:
                mm = torch.ones((n, 5), device=dev, dtype=cd)

        raw_age = (
            nf.modality_age
            if (nf is not None and nf.modality_age is not None)
            else b.get("modality_age")
        )
        m_age = _extract_modality_age(raw_age, n, dev, cd)

        m_fund = mm[:, 1]
        m_news = mm[:, 3]
        m_chrt = mm[:, 4]
        mm_sum = mm.sum(dim=-1)
        m_cnt = mm_sum.clamp_min(1.0)
        has_any_mod = (mm_sum > 0.5).to(dtype=cd)
        miss_frac = 1.0 - mm.mean(dim=-1)

        # Corwin-Schultz 2-bar H/L spread (named hist_high/hist_low or legacy corwin_schultz_hl2)
        hl4_src = _resolve_corwin_schultz_hl4(nf, b, n)
        t12_base = _compute_corwin_schultz_spread(hl4_src, n, dev, cd)

        z0 = torch.zeros((), device=dev, dtype=cd)
        o1 = torch.ones((), device=dev, dtype=cd)
        cache: dict[str, Any] = {
            "_key": (
                n,
                dev,
                cd,
                bool(v15_coupling_enabled),
                eff_allow_stale,
                self.use_causal_mad_tool_norm,
            ),
            "z0": z0,
            "o1": o1,
            "fm8_pid": fm8_pid,
            "pm_raw": pm_raw,
            "mm": mm,
            "m_age": m_age,
            "m_fund": m_fund,
            "m_news": m_news,
            "m_chrt": m_chrt,
            "m_cnt": m_cnt,
            "has_any_mod": has_any_mod,
            "miss_frac": miss_frac,
            "t12_base": t12_base,
            "t24": m_fund * torch.exp(-m_age[:, 1] / 90.0),
        }

        if pm_raw is not None:
            cost_base_raw = torch.where(
                pm_raw,
                _as_dev_dtype(self.fm8_cost_2x_buf, dev, cd).unsqueeze(0),
                0.0,
            ).sum(dim=-1)
        else:
            cost_base_raw = self.cost_2x_base
        cache["cost_base_raw"] = cost_base_raw

        vol_raw = b.get("realized_vol")
        vol_batch = (
            _sanitize(_as_dev_dtype(vol_raw.reshape(n), dev, cd), 0.02).clamp(1e-4, 0.5)
            if isinstance(vol_raw, Tensor) and int(vol_raw.shape[0]) == n
            else None
        )
        adv_raw = b.get("adv_usd")
        adv_batch = (
            _sanitize(_as_dev_dtype(adv_raw.reshape(n), dev, cd), 1e7).clamp(1e4, 1e12)
            if isinstance(adv_raw, Tensor) and int(adv_raw.shape[0]) == n
            else None
        )
        nf_liq = _nf_1d(nf.liquidity, n, dev, cd) if nf is not None else None
        nf_rng = _nf_1d(nf.high_low_range, n, dev, cd) if nf is not None else None
        nf_dv = (
            _nf_1d(nf.dollar_volume, n, dev, cd, fill=0.0, clip=None) if nf is not None else None
        )
        if nf is not None and isinstance(nf.macro_regime_series, Tensor):
            cache["t29_time_norm"] = _causal_rolling_macro_t29(
                nf.macro_regime_series,
                n,
                dev,
                cd,
                use_mad=self.use_causal_mad_tool_norm,
                layout=nf.macro_regime_layout,
            )

        has_prices = prices is not None and int(prices.shape[0]) == n
        cache["has_prices"] = has_prices
        if has_prices:
            p0 = _safe_col(prices, 0, n, dev, cd)
            p1 = _safe_col(prices, 1, n, dev, cd)
            p2 = _safe_col(prices, 2, n, dev, cd)
            p3 = _safe_col(prices, 3, n, dev, cd)
            vol = (
                vol_batch
                if vol_batch is not None
                else (_safe_col(prices, 4, n, dev, cd).abs() * 0.05 + 0.015).clamp(1e-4, 0.5)
            )
            t01 = p0 + 0.5 * p1
            path_tv = p0.abs() + (p1 - p0).abs() + (p2 - p1).abs() + 1e-4
            t02 = (p0 + p1 + p2) / path_tv
            t03 = (0.6 * p1 + 0.4 * p2) / (vol * 20.0 + 0.1)
            liq_col = nf_liq if nf_liq is not None else _safe_col(prices, 5, n, dev, cd)
            t05 = -p0 * torch.sigmoid(liq_col)
            t06 = F.relu(p0) * F.relu(-p3) - F.relu(-p0) * F.relu(p3)
            rng_col = (
                (nf_rng.abs() + 0.1)
                if nf_rng is not None
                else (_safe_col(prices, 6, n, dev, cd).abs() + 0.1)
            )
            t08 = (p1 - p2) / (rng_col + vol * 10.0)
            adv = (
                adv_batch
                if adv_batch is not None
                else (
                    nf_dv.clamp(1e4, 1e12)
                    if nf_dv is not None
                    else torch.exp(16.0 + liq_col.clamp(-4.0, 4.0))
                )
            )
            log1p_adv = torch.log1p(adv)
            vol_chg = (
                torch.log1p(nf_dv.clamp(0.0, 1e15))
                if nf_dv is not None
                else _safe_col(prices, 7, n, dev, cd)
            )
            part = (1e6 / adv).clamp(1e-6, 0.25)
            cost_2x = cost_base_raw + 0.20 * vol * torch.sqrt(part)
            t11 = (t01.abs() * 0.02 - cost_2x) / vol.clamp_min(1e-4)
            t17 = -F.relu(-p0) * (1.0 + vol * 10.0)
            t19 = (p0.square() - (p1.abs() * p2.abs())) / (vol * vol * 100.0 + 0.1)
            dd_vel = F.relu(-p0) + 0.5 * F.relu(-p1)
            t20 = -dd_vel / (vol * 10.0 + 0.05)
            t32 = -(miss_frac + F.relu(-t11) * 0.25 + vol * 5.0)
            cache.update(
                p0=p0,
                p1=p1,
                p2=p2,
                p3=p3,
                vol=vol,
                t01=t01,
                t02=t02,
                t03=t03,
                t04_raw=p0 - p2,
                t05=t05,
                t06=t06,
                t08=t08,
                log1p_adv=log1p_adv,
                t09=p0.abs() / log1p_adv.clamp_min(1.0),
                vol_chg=vol_chg,
                t11=t11,
                t17=t17,
                t19=t19,
                t20=t20,
                t32=t32,
            )
            if prev_alpha is not None and int(prev_alpha.numel()) == n:
                pa = _sanitize(_as_dev_dtype(prev_alpha.reshape(n), dev, cd), 0.0)
                cache["t31_pa"] = -(t01 - pa).abs()
        else:
            cache["vol_batch"] = vol_batch
            cache["adv_batch"] = adv_batch
            cache["nf_liq"] = nf_liq
            cache["nf_rng"] = nf_rng
            cache["nf_dv"] = nf_dv
            cache["pa_batch"] = (
                _sanitize(_as_dev_dtype(prev_alpha.reshape(n), dev, cd), 0.0)
                if prev_alpha is not None and int(prev_alpha.numel()) == n
                else None
            )

        cache["exp0"] = _safe_col(exp_t, 0, n, dev, cd) if exp_t is not None else None
        cache["vov"] = (
            _safe_col(physics, 0, n, dev, cd).abs()
            if (physics is not None and int(physics.shape[0]) == n)
            else None
        )
        if funds is not None:
            f_val = _safe_slice_mean(funds, 0, 8, n, dev, cd) * m_fund
            cache["f_val"] = f_val
            if has_prices:
                cache["t23"] = (f_val - 0.5 * cache["t01"]) * m_fund
            if funds.ndim >= 2 and int(funds.shape[-1]) > 8:
                cache["f_qual"] = (
                    _safe_slice_mean(funds, 8, 16, n, dev, cd, strict_range=True) * m_fund
                )
        if news is not None:
            n_sent = _safe_slice_mean(news, 0, 12, n, dev, cd) * m_news
            cache["n_sent"] = n_sent
            cache["t25"] = n_sent * torch.exp(-m_age[:, 3] / 10.0)
            if has_prices:
                cache["t26"] = torch.tanh(cache["t01"]) * torch.tanh(n_sent) * m_news
        if charts is not None:
            ch_c = int(charts.shape[-1]) if charts.ndim >= 2 else 0
            if v15_coupling_enabled and ch_c > 16:
                c_body = _safe_slice_mean(charts, max(0, ch_c - 8), ch_c, n, dev, cd) * m_chrt
                c_wick = _safe_slice_mean(charts, max(0, ch_c - 16), ch_c - 8, n, dev, cd) * m_chrt
            else:
                c_body = _safe_slice_mean(charts, 0, 8, n, dev, cd) * m_chrt
                c_wick = (
                    _safe_slice_mean(charts, 8, 16, n, dev, cd, strict_range=True) * m_chrt
                    if ch_c > 8
                    else torch.zeros(n, device=dev, dtype=cd)
                )
            cache["c_body"] = c_body
            cache["t27"] = (c_body - c_wick) * m_chrt
        if macro is not None:
            cache["mac_v"] = _safe_slice_mean(macro, 0, 8, n, dev, cd)
        if ctx_t is not None:
            cache["ctx_v"] = _safe_slice_mean(ctx_t, 0, 6, n, dev, cd)
        if "mac_v" in cache and "ctx_v" in cache:
            cache["t29"] = torch.tanh(cache["mac_v"]) * (0.5 + 0.5 * torch.tanh(cache["ctx_v"]))
        if rmt_t is not None:
            rmt_abs = _safe_slice_mean(rmt_t, 0, 5, n, dev, cd)
            cache["rmt_abs"] = rmt_abs
            if has_prices:
                cache["t30"] = -torch.sigmoid(rmt_abs) * (cache["vol"] * 10.0)
        return cache

    def forward(
        self,
        h: Tensor,
        *,
        batch: Mapping[str, Any] | None = None,
        prev_alpha: Tensor | None = None,
        valid_row_w: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
        v15_coupling_enabled: bool = False,
        allow_stale_pit: bool | None = None,
        batch_cache: Mapping[str, Any] | None = None,
        pm_precomputed: Tensor | None = None,
        pm_b2_precomputed: Tensor | None = None,
        pm_cnt_precomputed: Tensor | None = None,
        named_features: NamedMarketFeatureBundle | None = None,
    ) -> Tensor:
        """Compute all 32 normalized causal market-casuistry signals `[N, 32]` (`0` loops)."""
        dev = h.device
        cd = _calc_dtype(h.dtype)
        n = int(h.shape[0])
        if n == 0:
            z_anchor = h.sum() * 0.0 + _as_dev_dtype(self.cluster_anchors, dev, cd).sum() * 0.0
            z_anchor = z_anchor + _as_dev_dtype(self.signal_scale, dev, cd).sum() * 0.0
            return torch.zeros((0, NUM_ARSENAL_TOOLS), device=dev, dtype=cd) + z_anchor

        nf = _resolve_named_features(batch, named_features)
        hc = _sanitize(_as_dev_dtype(h, dev, cd), 0.0, clip=50.0)
        if valid_row_w is None:
            w_row = torch.isfinite(h).all(dim=-1).to(dtype=cd).unsqueeze(-1)
        else:
            w_row = _as_dev_dtype(valid_row_w, dev, cd).reshape(n, 1)
        asof_b = _nf_asof_bool(nf, n, dev, cd)
        if asof_b is not None:
            w_row = w_row * asof_b.to(dtype=cd).unsqueeze(-1)
        w1 = w_row.squeeze(-1)
        w_bool = w1 > 0.5
        w_bool_2d = w_bool.unsqueeze(-1)
        w_sum = w_row.sum().clamp_min(1.0)
        eff_allow_stale = self.allow_stale_pit if allow_stale_pit is None else bool(allow_stale_pit)

        # Fast-path cached session batch signals (`1x/session` batch prep, literal `0-ULP` parity!)
        if batch_cache is not None and batch_cache.get("_key") == (
            n,
            dev,
            cd,
            bool(v15_coupling_enabled),
            eff_allow_stale,
            self.use_causal_mad_tool_norm,
        ):
            z0 = batch_cache["z0"]
            o1 = batch_cache["o1"]
            pm = (
                pm_precomputed
                if pm_precomputed is not None
                else _build_fm8_part_weights(
                    batch_cache["fm8_pid"],
                    w_row,
                    self.fm8_part_ids_buf,
                    pm_raw=batch_cache["pm_raw"],
                )
            )
            pm_b2 = (
                pm_b2_precomputed
                if pm_b2_precomputed is not None
                else (pm > 0.5 if pm is not None else None)
            )
            p_cnt = (
                pm_cnt_precomputed
                if pm_cnt_precomputed is not None
                else (pm.sum(dim=0) if pm is not None else None)
            )
            pm_cnt_clamped = p_cnt.clamp_min(1.0) if p_cnt is not None else None
            pm_b3 = pm_b2.unsqueeze(-1) if pm_b2 is not None else None

            mm = batch_cache["mm"]
            m_age = batch_cache["m_age"]
            m_fund = batch_cache["m_fund"]
            m_news = batch_cache["m_news"]
            m_chrt = batch_cache["m_chrt"]
            m_cnt = batch_cache["m_cnt"]
            has_any_mod = batch_cache["has_any_mod"]
            miss_frac = batch_cache["miss_frac"]

            h_s_cache: dict[int, Tensor] = {}

            def _hs(idx: int) -> Tensor:
                v = h_s_cache.get(idx)
                if v is None:
                    v = _chunk_slice_mean(hc, idx, 8)
                    h_s_cache[idx] = v
                return v

            if batch_cache["has_prices"]:
                with torch.no_grad():
                    p0 = batch_cache["p0"]
                    vol = batch_cache["vol"]
                    t01 = batch_cache["t01"]
                    t02 = batch_cache["t02"]
                    t03 = batch_cache["t03"]
                    t04 = batch_cache["t04_raw"] - _seg_mean_1d(
                        batch_cache["t04_raw"],
                        w1,
                        w_sum,
                        pm,
                        w_bool=w_bool,
                        pm_bool=pm_b2,
                        pm_cnt_clamped=pm_cnt_clamped,
                        z0=z0,
                    )
                    t05 = batch_cache["t05"]
                    t06 = batch_cache["t06"]
                    p0_mu = _seg_mean_1d(
                        p0,
                        w1,
                        w_sum,
                        pm,
                        w_bool=w_bool,
                        pm_bool=pm_b2,
                        pm_cnt_clamped=pm_cnt_clamped,
                        z0=z0,
                    )
                    p0_sd = _seg_std_1d(
                        p0,
                        p0_mu,
                        w1,
                        w_sum,
                        pm,
                        1e-4,
                        w_bool=w_bool,
                        pm_bool=pm_b2,
                        pm_cnt_clamped=pm_cnt_clamped,
                        z0=z0,
                    )
                    p0_z = ((p0 - p0_mu) / p0_sd).clamp(-4.0, 4.0)
                    t07 = -(p0_z * p0_z * p0_z) / 8.0
                    t08 = batch_cache["t08"]
                    log_adv = torch.where(w_bool, batch_cache["log1p_adv"], z0)
                    t09 = batch_cache["t09"]
                    vol_chg = batch_cache["vol_chg"]
                    t10 = vol_chg - _seg_mean_1d(
                        vol_chg,
                        w1,
                        w_sum,
                        pm,
                        w_bool=w_bool,
                        pm_bool=pm_b2,
                        pm_cnt_clamped=pm_cnt_clamped,
                        z0=z0,
                    )
                    t11 = batch_cache["t11"]
                    t12 = torch.where(w_bool, batch_cache["t12_base"], z0)
                    mkt_mean = _seg_mean_1d(
                        t01,
                        w1,
                        w_sum,
                        pm,
                        w_bool=w_bool,
                        pm_bool=pm_b2,
                        pm_cnt_clamped=pm_cnt_clamped,
                        z0=z0,
                    )
                    log_adv_mu = _seg_mean_1d(
                        log_adv,
                        w1,
                        w_sum,
                        pm,
                        w_bool=w_bool,
                        pm_bool=pm_b2,
                        pm_cnt_clamped=pm_cnt_clamped,
                        z0=z0,
                    )
                    adv_rel = torch.where(w_bool, (log_adv - log_adv_mu).clamp(-6.0, 6.0), z0)
                    if pm is None:
                        adv_exp = torch.where(w_bool, torch.exp(adv_rel), z0)
                        large_sig = (adv_exp * t01).sum() / adv_exp.sum().clamp_min(1e-6)
                    else:
                        exp_k = torch.where(pm_b2, torch.exp(adv_rel).unsqueeze(-1), z0)  # type: ignore[arg-type]
                        t01_k = torch.where(pm_b2, t01.unsqueeze(-1), z0)  # type: ignore[arg-type]
                        sig_k = (exp_k * t01_k).sum(dim=0) / exp_k.sum(dim=0).clamp_min(1e-6)
                        large_sig = torch.where(pm_b2, sig_k.unsqueeze(0), z0).sum(dim=-1)  # type: ignore[arg-type]
                    small_gate = torch.where(w_bool, torch.sigmoid(-adv_rel), z0)
                    t16 = small_gate * (large_sig - t01)
                    t17 = batch_cache["t17"]
                    t19 = batch_cache["t19"]
                    t20 = batch_cache["t20"]
                    t31 = batch_cache["t31_pa"] if "t31_pa" in batch_cache else -t04.abs()
                    t32 = batch_cache["t32"]
                exp0 = batch_cache["exp0"] if batch_cache["exp0"] is not None else _hs(3)
                t13 = t01 - (0.5 + 0.5 * torch.tanh(exp0)) * mkt_mean
            else:
                p0 = _safe_col(hc, 0, n, dev, cd)
                p1 = _safe_col(hc, 1, n, dev, cd)
                p2 = _safe_col(hc, 2, n, dev, cd)
                p3 = _safe_col(hc, 3, n, dev, cd)
                vol = (
                    batch_cache["vol_batch"]
                    if batch_cache["vol_batch"] is not None
                    else (_safe_col(hc, 4, n, dev, cd).abs() * 0.05 + 0.015).clamp(1e-4, 0.5)
                )
                t01 = p0 + 0.5 * p1
                path_tv = p0.abs() + (p1 - p0).abs() + (p2 - p1).abs() + 1e-4
                t02 = (p0 + p1 + p2) / path_tv
                t03 = (0.6 * p1 + 0.4 * p2) / (vol * 20.0 + 0.1)
                t04 = (p0 - p2) - _seg_mean_1d(
                    p0 - p2,
                    w1,
                    w_sum,
                    pm,
                    w_bool=w_bool,
                    pm_bool=pm_b2,
                    pm_cnt_clamped=pm_cnt_clamped,
                    z0=z0,
                )
                nf_liq_c = batch_cache.get("nf_liq")
                nf_rng_c = batch_cache.get("nf_rng")
                nf_dv_c = batch_cache.get("nf_dv")
                liq_col = nf_liq_c if nf_liq_c is not None else _safe_col(hc, 5, n, dev, cd)
                t05 = -p0 * torch.sigmoid(liq_col)
                t06 = F.relu(p0) * F.relu(-p3) - F.relu(-p0) * F.relu(p3)
                p0_mu = _seg_mean_1d(
                    p0,
                    w1,
                    w_sum,
                    pm,
                    w_bool=w_bool,
                    pm_bool=pm_b2,
                    pm_cnt_clamped=pm_cnt_clamped,
                    z0=z0,
                )
                p0_sd = _seg_std_1d(
                    p0,
                    p0_mu,
                    w1,
                    w_sum,
                    pm,
                    1e-4,
                    w_bool=w_bool,
                    pm_bool=pm_b2,
                    pm_cnt_clamped=pm_cnt_clamped,
                    z0=z0,
                )
                p0_z = ((p0 - p0_mu) / p0_sd).clamp(-4.0, 4.0)
                t07 = -(p0_z * p0_z * p0_z) / 8.0
                rng_col = (
                    (nf_rng_c.abs() + 0.1)
                    if nf_rng_c is not None
                    else (_safe_col(hc, 6, n, dev, cd).abs() + 0.1)
                )
                t08 = (p1 - p2) / (rng_col + vol * 10.0)
                adv = (
                    batch_cache["adv_batch"]
                    if batch_cache["adv_batch"] is not None
                    else (
                        nf_dv_c.clamp(1e4, 1e12)
                        if nf_dv_c is not None
                        else torch.exp(16.0 + liq_col.clamp(-4.0, 4.0))
                    )
                )
                log_adv = torch.where(w_bool, torch.log1p(adv), z0)
                t09 = p0.abs() / log_adv.clamp_min(1.0)
                vol_chg = (
                    torch.log1p(nf_dv_c.clamp(0.0, 1e15))
                    if nf_dv_c is not None
                    else _safe_col(hc, 7, n, dev, cd)
                )
                t10 = vol_chg - _seg_mean_1d(
                    vol_chg,
                    w1,
                    w_sum,
                    pm,
                    w_bool=w_bool,
                    pm_bool=pm_b2,
                    pm_cnt_clamped=pm_cnt_clamped,
                    z0=z0,
                )
                part = (1e6 / adv).clamp(1e-6, 0.25)
                cost_2x = batch_cache["cost_base_raw"] + 0.20 * vol * torch.sqrt(part)
                t11 = (t01.abs() * 0.02 - cost_2x) / vol.clamp_min(1e-4)
                t12 = torch.where(w_bool, batch_cache["t12_base"], z0)
                mkt_mean = _seg_mean_1d(
                    t01,
                    w1,
                    w_sum,
                    pm,
                    w_bool=w_bool,
                    pm_bool=pm_b2,
                    pm_cnt_clamped=pm_cnt_clamped,
                    z0=z0,
                )
                exp0 = batch_cache["exp0"] if batch_cache["exp0"] is not None else _hs(3)
                t13 = t01 - (0.5 + 0.5 * torch.tanh(exp0)) * mkt_mean
                log_adv_mu = _seg_mean_1d(
                    log_adv,
                    w1,
                    w_sum,
                    pm,
                    w_bool=w_bool,
                    pm_bool=pm_b2,
                    pm_cnt_clamped=pm_cnt_clamped,
                    z0=z0,
                )
                adv_rel = torch.where(w_bool, (log_adv - log_adv_mu).clamp(-6.0, 6.0), z0)
                if pm is None:
                    adv_exp = torch.where(w_bool, torch.exp(adv_rel), z0)
                    large_sig = (adv_exp * t01).sum() / adv_exp.sum().clamp_min(1e-6)
                else:
                    exp_k = torch.where(pm_b2, torch.exp(adv_rel).unsqueeze(-1), z0)  # type: ignore[arg-type]
                    t01_k = torch.where(pm_b2, t01.unsqueeze(-1), z0)  # type: ignore[arg-type]
                    sig_k = (exp_k * t01_k).sum(dim=0) / exp_k.sum(dim=0).clamp_min(1e-6)
                    large_sig = torch.where(pm_b2, sig_k.unsqueeze(0), z0).sum(dim=-1)  # type: ignore[arg-type]
                small_gate = torch.where(w_bool, torch.sigmoid(-adv_rel), z0)
                t16 = small_gate * (large_sig - t01)
                t17 = -F.relu(-p0) * (1.0 + vol * 10.0)
                t19 = (p0.square() - (p1.abs() * p2.abs())) / (vol * vol * 100.0 + 0.1)
                dd_vel = F.relu(-p0) + 0.5 * F.relu(-p1)
                t20 = -dd_vel / (vol * 10.0 + 0.05)
                pa_b = batch_cache["pa_batch"]
                t31 = -(t01 - pa_b).abs() if pa_b is not None else -t04.abs()
                t32 = -(miss_frac + F.relu(-t11) * 0.25 + vol * 5.0)

            anc = _as_dev_dtype(self.cluster_anchors, dev, cd)
            s_hc = hc.detach().abs().amax(dim=-1, keepdim=True)
            s_hc_safe = torch.where(s_hc > 1.0, s_hc, o1)
            hc_sc = hc / s_hc_safe
            eps_hc = ((self.eps / s_hc_safe) / s_hc_safe).clamp_min(1e-30)
            hc_u = hc_sc * torch.rsqrt((hc_sc * hc_sc).sum(dim=-1, keepdim=True) + eps_hc)
            s_anc = anc.detach().abs().amax(dim=-1, keepdim=True)
            s_anc_safe = torch.where(s_anc > 1.0, s_anc, o1)
            anc_sc = anc / s_anc_safe
            eps_anc = ((self.eps / s_anc_safe) / s_anc_safe).clamp_min(1e-30)
            anc_u = anc_sc * torch.rsqrt((anc_sc * anc_sc).sum(dim=-1, keepdim=True) + eps_anc)
            c_aff = F.softmax((hc_u @ anc_u.transpose(0, 1) * 2.5).clamp(-10.0, 10.0), dim=-1)
            if pm is None:
                c_w = torch.where(w_bool_2d, c_aff, z0)
                c_mass = c_w.sum(dim=0, keepdim=True).clamp_min(1e-4)
                c_mom = (c_w.transpose(0, 1) @ t01.unsqueeze(-1)).squeeze(-1) / c_mass.squeeze(0)
                t14 = t01 - (c_aff @ c_mom)
                hc_m = torch.where(w_bool_2d, hc, z0)
                h_cent = hc_m.sum(dim=0, keepdim=True) / w_sum
            else:
                cw_k = torch.where(pm_b3, c_aff.unsqueeze(1), z0)  # type: ignore[arg-type]
                cmass_km = cw_k.sum(dim=0).clamp_min(1e-4)
                t01_3 = torch.where(pm_b3, t01.unsqueeze(1).unsqueeze(-1), z0)  # type: ignore[arg-type]
                cmom_km = (cw_k * t01_3).sum(dim=0) / cmass_km
                c_leader = (cw_k * cmom_km.unsqueeze(0)).sum(dim=-1).sum(dim=-1)
                t14 = t01 - c_leader
                hc_k = torch.where(pm_b3, hc.unsqueeze(1), z0)  # type: ignore[arg-type]
                hcent_kd = hc_k.sum(dim=0) / pm_cnt_clamped.unsqueeze(-1)  # type: ignore[union-attr]
                h_cent = torch.where(pm_b3, hcent_kd.unsqueeze(0), z0).sum(dim=1)  # type: ignore[arg-type]
            t15 = torch.sqrt((hc - h_cent).square().mean(dim=-1) + self.eps)

            if batch_cache["vov"] is not None:
                with torch.no_grad():
                    vov = batch_cache["vov"]
                    t18 = vov - _seg_mean_1d(
                        vov,
                        w1,
                        w_sum,
                        pm,
                        w_bool=w_bool,
                        pm_bool=pm_b2,
                        pm_cnt_clamped=pm_cnt_clamped,
                        z0=z0,
                    )
            else:
                vov = _safe_col(hc, 0, n, dev, cd).abs()
                t18 = vov - _seg_mean_1d(
                    vov,
                    w1,
                    w_sum,
                    pm,
                    w_bool=w_bool,
                    pm_bool=pm_b2,
                    pm_cnt_clamped=pm_cnt_clamped,
                    z0=z0,
                )

            f_val = batch_cache["f_val"] if "f_val" in batch_cache else (_hs(4) * m_fund)
            t21 = f_val
            t22 = batch_cache["f_qual"] if "f_qual" in batch_cache else (_hs(5) * m_fund)
            t23 = batch_cache["t23"] if "t23" in batch_cache else ((f_val - 0.5 * t01) * m_fund)
            t24 = batch_cache["t24"]

            if "n_sent" in batch_cache:
                n_sent = batch_cache["n_sent"]
                t25 = batch_cache["t25"]
                t26 = (
                    batch_cache["t26"]
                    if "t26" in batch_cache
                    else (torch.tanh(t01) * torch.tanh(n_sent) * m_news)
                )
            else:
                n_sent = _hs(6) * m_news
                t25 = n_sent * torch.exp(-m_age[:, 3] / 10.0)
                t26 = torch.tanh(t01) * torch.tanh(n_sent) * m_news

            if "c_body" in batch_cache:
                c_body = batch_cache["c_body"]
                t27 = batch_cache["t27"]
            else:
                c_body = _hs(7) * m_chrt
                t27 = (c_body - (-_hs(7) * m_chrt)) * m_chrt

            mod_stack = torch.stack((t01, f_val, _hs(2) * mm[:, 2], n_sent, c_body), dim=-1)
            t28 = has_any_mod * ((mod_stack * mm).sum(dim=-1) / m_cnt) + (1.0 - has_any_mod) * _hs(
                0
            )

            if "t29" in batch_cache:
                t29 = batch_cache["t29"]
            else:
                mac_v = batch_cache["mac_v"] if "mac_v" in batch_cache else _hs(1)
                ctx_v = batch_cache["ctx_v"] if "ctx_v" in batch_cache else _hs(2)
                t29 = torch.tanh(mac_v) * (0.5 + 0.5 * torch.tanh(ctx_v))

            if "t30" in batch_cache:
                t30 = batch_cache["t30"]
            else:
                rmt_abs = batch_cache["rmt_abs"] if "rmt_abs" in batch_cache else t15
                t30 = -torch.sigmoid(rmt_abs) * (vol * 10.0)

            if (
                not t01.requires_grad
                and not t13.requires_grad
                and not t18.requires_grad
                and not t21.requires_grad
                and not t22.requires_grad
                and not t25.requires_grad
                and not t27.requires_grad
                and not t29.requires_grad
                and not t30.requires_grad
            ):
                with torch.no_grad():
                    b_0_12 = torch.stack(
                        (t01, t02, t03, t04, t05, t06, t07, t08, t09, t10, t11, t12, t13), dim=-1
                    )
                    b_15_26 = torch.stack(
                        (t16, t17, t18, t19, t20, t21, t22, t23, t24, t25, t26, t27), dim=-1
                    )
                    b_28_31 = torch.stack((t29, t30, t31, t32), dim=-1)
                raw_32 = torch.cat(
                    (
                        b_0_12,
                        t14.unsqueeze(-1),
                        t15.unsqueeze(-1),
                        b_15_26,
                        t28.unsqueeze(-1),
                        b_28_31,
                    ),
                    dim=-1,
                )
            else:
                raw_32 = torch.stack(
                    (
                        t01,
                        t02,
                        t03,
                        t04,
                        t05,
                        t06,
                        t07,
                        t08,
                        t09,
                        t10,
                        t11,
                        t12,
                        t13,
                        t14,
                        t15,
                        t16,
                        t17,
                        t18,
                        t19,
                        t20,
                        t21,
                        t22,
                        t23,
                        t24,
                        t25,
                        t26,
                        t27,
                        t28,
                        t29,
                        t30,
                        t31,
                        t32,
                    ),
                    dim=-1,
                )
            if self.use_causal_mad_tool_norm:
                z_32 = _safe_xsec_mad_norm_2d_fm8(
                    raw_32, w_row, pm, pm_b3=pm_b3, p_cnt=p_cnt, w_bool_2d=w_bool_2d, z0=z0
                )
            else:
                z_32 = _safe_xsec_zscore_2d_fm8(
                    raw_32, w_row, pm, pm_b3=pm_b3, p_cnt=p_cnt, w_bool_2d=w_bool_2d, z0=z0
                )
            t29_time = batch_cache.get("t29_time_norm")
            if isinstance(t29_time, Tensor):
                t29_m = (pm_b2.any(dim=-1) & w_bool) if pm_b2 is not None else w_bool
                t29_col = torch.where(t29_m, t29_time, z0)
                z_32 = torch.cat((z_32[:, :28], t29_col.unsqueeze(-1), z_32[:, 29:]), dim=-1)
            scale = F.softplus(_as_dev_dtype(self.signal_scale, dev, cd)).unsqueeze(0)
            return z_32 * scale

        b = batch if isinstance(batch, Mapping) else {}

        fm8_pid = fm8_partition_id
        if fm8_pid is None:
            fm8_pid = _extract_fm8_partition_ids(b, expected_n=n)
        pm = (
            pm_precomputed
            if pm_precomputed is not None
            else _build_fm8_part_weights(fm8_pid, w_row, self.fm8_part_ids_buf)
        )
        pm_b2 = (
            pm_b2_precomputed
            if pm_b2_precomputed is not None
            else (pm > 0.5 if pm is not None else None)
        )
        p_cnt = (
            pm_cnt_precomputed
            if pm_cnt_precomputed is not None
            else (pm.sum(dim=0) if pm is not None else None)
        )
        pm_cnt_clamped = p_cnt.clamp_min(1.0) if p_cnt is not None else None
        pm_b3 = pm_b2.unsqueeze(-1) if pm_b2 is not None else None

        prices = b.get("prices") if isinstance(b.get("prices"), Tensor) else None
        funds = b.get("fundamentals") if isinstance(b.get("fundamentals"), Tensor) else None
        macro = b.get("macro") if isinstance(b.get("macro"), Tensor) else None
        news = b.get("news") if isinstance(b.get("news"), Tensor) else None
        charts = b.get("charts") if isinstance(b.get("charts"), Tensor) else None
        phys_raw = b.get("physics", b.get("physics_v4"))
        physics = phys_raw if isinstance(phys_raw, Tensor) else None
        ctx = b.get("context", b.get("high_snr_context"))
        ctx_t = ctx if isinstance(ctx, Tensor) else None
        exp_t = b.get("exposures") if isinstance(b.get("exposures"), Tensor) else None
        rmt_t = b.get("rmt_loadings") if isinstance(b.get("rmt_loadings"), Tensor) else None

        # Modality presence [N, 5] & staleness age [N, 5] (blackout-safe, explicit EraTag policy)
        raw_era = b.get("modality_era_tags")
        if isinstance(raw_era, Tensor) and int(raw_era.shape[0]) == n and raw_era.ndim >= 2:
            et_c = _as_dev_dtype(raw_era[:, :5], dev, cd)
            if int(et_c.shape[1]) < 5:
                pad_e = torch.ones((n, 5 - int(et_c.shape[1])), device=dev, dtype=cd)
                et_c = torch.cat((et_c, pad_e), dim=-1)
            # EraTag: -1=ABSENT->0.0; 0=STALE_PIT->1.0 iff allow_stale_pit=True; 1=FRESH->1.0
            et_thresh = -0.5 if eff_allow_stale else 0.5
            mm = (torch.isfinite(et_c) & (et_c > et_thresh)).to(dtype=cd)
        else:
            raw_mm = b.get("modality_mask")
            if not isinstance(raw_mm, Tensor):
                raw_mm = b.get("modality_present")
            if isinstance(raw_mm, Tensor) and int(raw_mm.shape[0]) == n and raw_mm.ndim >= 2:
                mm_c = _as_dev_dtype(raw_mm[:, :5], dev, cd)
                if int(mm_c.shape[1]) < 5:
                    pad_m = torch.ones((n, 5 - int(mm_c.shape[1])), device=dev, dtype=cd)
                    mm_c = torch.cat((mm_c, pad_m), dim=-1)
                is_int_era = raw_mm.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
                thresh = -0.5 if (is_int_era and eff_allow_stale) else 0.5
                mm = (torch.isfinite(mm_c) & (mm_c > thresh)).to(dtype=cd)
            else:
                mm = torch.ones((n, 5), device=dev, dtype=cd)

        raw_age = (
            nf.modality_age
            if (nf is not None and nf.modality_age is not None)
            else b.get("modality_age")
        )
        m_age = _extract_modality_age(raw_age, n, dev, cd)

        # Fallback latent slices when explicit raw modalities are omitted
        h_chunks = torch.tensor_split(hc, 8, dim=-1)
        h_s = [ch.mean(dim=-1) for ch in h_chunks]

        p_src = prices if (prices is not None and int(prices.shape[0]) == n) else hc
        nf_liq = _nf_1d(nf.liquidity, n, dev, cd) if nf is not None else None
        nf_rng = _nf_1d(nf.high_low_range, n, dev, cd) if nf is not None else None
        nf_dv = (
            _nf_1d(nf.dollar_volume, n, dev, cd, fill=0.0, clip=None) if nf is not None else None
        )
        # Domain 0: Trend / Momentum (T01-T04)
        p0 = _safe_col(p_src, 0, n, dev, cd)
        p1 = _safe_col(p_src, 1, n, dev, cd)
        p2 = _safe_col(p_src, 2, n, dev, cd)
        p3 = _safe_col(p_src, 3, n, dev, cd)
        vol_raw = b.get("realized_vol")
        if isinstance(vol_raw, Tensor) and int(vol_raw.shape[0]) == n:
            vol = _sanitize(_as_dev_dtype(vol_raw.reshape(n), dev, cd), 0.02).clamp(1e-4, 0.5)
        else:
            vol = (_safe_col(p_src, 4, n, dev, cd).abs() * 0.05 + 0.015).clamp(1e-4, 0.5)

        t01 = p0 + 0.5 * p1  # micro_momentum_drift
        path_tv = p0.abs() + (p1 - p0).abs() + (p2 - p1).abs() + 1e-4
        t02 = (p0 + p1 + p2) / path_tv  # trend_efficiency_ratio
        t03 = (0.6 * p1 + 0.4 * p2) / (vol * 20.0 + 0.1)  # vol_adjusted_momentum_slope
        t04 = (p0 - p2) - _seg_mean_1d(
            p0 - p2, w1, w_sum, pm, w_bool=w_bool, pm_bool=pm_b2, pm_cnt_clamped=pm_cnt_clamped
        )  # xsec_mom_accel

        # Domain 1: Reversion / Traps (T05-T08)
        liq_col = nf_liq if nf_liq is not None else _safe_col(p_src, 5, n, dev, cd)
        t05 = -p0 * torch.sigmoid(liq_col)  # short_term_liquidity_reversal
        t06 = F.relu(p0) * F.relu(-p3) - F.relu(-p0) * F.relu(p3)  # false_breakout_bull_trap
        p0_mu = _seg_mean_1d(
            p0, w1, w_sum, pm, w_bool=w_bool, pm_bool=pm_b2, pm_cnt_clamped=pm_cnt_clamped
        )
        p0_sd = _seg_std_1d(
            p0,
            p0_mu,
            w1,
            w_sum,
            pm,
            1e-4,
            w_bool=w_bool,
            pm_bool=pm_b2,
            pm_cnt_clamped=pm_cnt_clamped,
        )
        p0_z = ((p0 - p0_mu) / p0_sd).clamp(-4.0, 4.0)
        t07 = -(p0_z * p0_z * p0_z) / 8.0  # extreme_zscore_skew_dislocation
        rng_col = (
            (nf_rng.abs() + 0.1)
            if nf_rng is not None
            else (_safe_col(p_src, 6, n, dev, cd).abs() + 0.1)
        )
        t08 = (p1 - p2) / (rng_col + vol * 10.0)  # vol_squeeze_breakout_readiness

        # Domain 2: Microstructure / Costs (T09-T12)
        adv_raw = b.get("adv_usd")
        if isinstance(adv_raw, Tensor) and int(adv_raw.shape[0]) == n:
            adv = _sanitize(_as_dev_dtype(adv_raw.reshape(n), dev, cd), 1e7).clamp(1e4, 1e12)
        elif nf_dv is not None:
            adv = nf_dv.clamp(1e4, 1e12)
        else:
            adv = torch.exp(16.0 + liq_col.clamp(-4.0, 4.0))
        log_adv = torch.where(w_bool, torch.log1p(adv), 0.0)
        t09 = p0.abs() / log_adv.clamp_min(1.0)  # amihud_kyle_impact
        vol_chg = (
            torch.log1p(nf_dv.clamp(0.0, 1e15))
            if nf_dv is not None
            else _safe_col(p_src, 7, n, dev, cd)
        )
        t10 = vol_chg - _seg_mean_1d(
            vol_chg, w1, w_sum, pm, w_bool=w_bool, pm_bool=pm_b2, pm_cnt_clamped=pm_cnt_clamped
        )  # volume_surprise_spike
        part = (1e6 / adv).clamp(1e-6, 0.25)
        if pm is not None:
            cost_base = torch.where(
                pm_b2,  # type: ignore[arg-type]
                _as_dev_dtype(self.fm8_cost_2x_buf, dev, cd).unsqueeze(0),
                0.0,
            ).sum(dim=-1)
        else:
            cost_base = self.cost_2x_base
        cost_2x = cost_base + 0.20 * vol * torch.sqrt(part)
        t11 = (t01.abs() * 0.02 - cost_2x) / vol.clamp_min(1e-4)  # turnover_sr2x_net_edge
        # T12: true causal Corwin-Schultz (2012) 2-bar high-low spread from named
        # `hist_high`/`hist_low` or legacy `corwin_schultz_hl2`; explicitly 0.0 otherwise.
        hl4_src = _resolve_corwin_schultz_hl4(nf, b, n)
        t12 = torch.where(w_bool, _compute_corwin_schultz_spread(hl4_src, n, dev, cd), 0.0)

        # Domain 3: Factor / Graph Structure (T13-T16, strictly O(N * M), 0 N x N, 0-ULP FM-8!)
        mkt_mean = _seg_mean_1d(
            t01, w1, w_sum, pm, w_bool=w_bool, pm_bool=pm_b2, pm_cnt_clamped=pm_cnt_clamped
        )
        exp0 = _safe_col(exp_t, 0, n, dev, cd) if exp_t is not None else h_s[3]
        t13 = t01 - (0.5 + 0.5 * torch.tanh(exp0)) * mkt_mean  # dynamic_market_beta_resid
        anc = _as_dev_dtype(self.cluster_anchors, dev, cd)  # [M, D]
        s_hc = hc.detach().abs().amax(dim=-1, keepdim=True)
        s_hc_safe = torch.where(s_hc > 1.0, s_hc, 1.0)
        hc_sc = hc / s_hc_safe
        eps_hc = ((self.eps / s_hc_safe) / s_hc_safe).clamp_min(1e-30)
        hc_u = hc_sc * torch.rsqrt((hc_sc * hc_sc).sum(dim=-1, keepdim=True) + eps_hc)
        s_anc = anc.detach().abs().amax(dim=-1, keepdim=True)
        s_anc_safe = torch.where(s_anc > 1.0, s_anc, 1.0)
        anc_sc = anc / s_anc_safe
        eps_anc = ((self.eps / s_anc_safe) / s_anc_safe).clamp_min(1e-30)
        anc_u = anc_sc * torch.rsqrt((anc_sc * anc_sc).sum(dim=-1, keepdim=True) + eps_anc)
        c_aff = F.softmax((hc_u @ anc_u.transpose(0, 1) * 2.5).clamp(-10.0, 10.0), dim=-1)  # [N, M]
        if pm is None:
            c_w = torch.where(w_bool_2d, c_aff, 0.0)
            c_mass = c_w.sum(dim=0, keepdim=True).clamp_min(1e-4)
            c_mom = (c_w.transpose(0, 1) @ t01.unsqueeze(-1)).squeeze(-1) / c_mass.squeeze(0)  # [M]
            t14 = t01 - (c_aff @ c_mom)  # emergent_cluster_leader
            hc_m = torch.where(w_bool_2d, hc, 0.0)
            h_cent = hc_m.sum(dim=0, keepdim=True) / w_sum
        else:
            cw_k = torch.where(pm_b3, c_aff.unsqueeze(1), 0.0)  # type: ignore[arg-type]
            cmass_km = cw_k.sum(dim=0).clamp_min(1e-4)  # [9, M]
            t01_3 = torch.where(pm_b3, t01.unsqueeze(1).unsqueeze(-1), 0.0)  # type: ignore[arg-type]
            cmom_km = (cw_k * t01_3).sum(dim=0) / cmass_km  # [9, M]
            c_leader = (cw_k * cmom_km.unsqueeze(0)).sum(dim=-1).sum(dim=-1)  # [N]
            t14 = t01 - c_leader
            hc_k = torch.where(pm_b3, hc.unsqueeze(1), 0.0)  # type: ignore[arg-type]
            hcent_kd = hc_k.sum(dim=0) / pm_cnt_clamped.unsqueeze(-1)  # type: ignore[union-attr]
            h_cent = torch.where(pm_b3, hcent_kd.unsqueeze(0), 0.0).sum(dim=1)  # type: ignore[arg-type]
        t15 = torch.sqrt((hc - h_cent).square().mean(dim=-1) + self.eps)  # xsec_dispersion
        # T16 (F4-02 fix): pre-arithmetic NaN/invalid masking + FM-8 segmented softmax
        log_adv_mu = _seg_mean_1d(
            log_adv, w1, w_sum, pm, w_bool=w_bool, pm_bool=pm_b2, pm_cnt_clamped=pm_cnt_clamped
        )
        adv_rel = torch.where(w_bool, (log_adv - log_adv_mu).clamp(-6.0, 6.0), 0.0)
        if pm is None:
            adv_exp = torch.where(w_bool, torch.exp(adv_rel), 0.0)
            large_sig = (adv_exp * t01).sum() / adv_exp.sum().clamp_min(1e-6)
        else:
            exp_k = torch.where(pm_b2, torch.exp(adv_rel).unsqueeze(-1), 0.0)  # type: ignore[arg-type]
            t01_k = torch.where(pm_b2, t01.unsqueeze(-1), 0.0)  # type: ignore[arg-type]
            sig_k = (exp_k * t01_k).sum(dim=0) / exp_k.sum(dim=0).clamp_min(1e-6)  # [9]
            large_sig = torch.where(pm_b2, sig_k.unsqueeze(0), 0.0).sum(dim=-1)  # type: ignore[arg-type]
        small_gate = torch.where(w_bool, torch.sigmoid(-adv_rel), 0.0)
        t16 = small_gate * (large_sig - t01)  # large_to_small_spillover

        # Domain 4: Volatility / Tail Risk (T17-T20)
        phys_s = physics if (physics is not None and int(physics.shape[0]) == n) else hc
        t17 = -F.relu(-p0) * (1.0 + vol * 10.0)  # downside_semivar_cvar_shield
        vov = _safe_col(phys_s, 0, n, dev, cd).abs()
        t18 = vov - _seg_mean_1d(
            vov, w1, w_sum, pm, w_bool=w_bool, pm_bool=pm_b2, pm_cnt_clamped=pm_cnt_clamped
        )  # vol_of_vol_regime_transition
        t19 = (p0.square() - (p1.abs() * p2.abs())) / (vol * vol * 100.0 + 0.1)  # jump_vs_cont
        dd_vel = F.relu(-p0) + 0.5 * F.relu(-p1)
        t20 = -dd_vel / (vol * 10.0 + 0.05)  # drawdown_velocity_pressure

        # Domain 5: Fundamentals PIT (T21-T24, strictly masked by modality_mask[:, 1], 0-NaN safe)
        m_fund = mm[:, 1]
        f_val = (
            _safe_slice_mean(funds, 0, 8, n, dev, cd) if funds is not None else h_s[4]
        ) * m_fund
        has_qual_slice = funds is not None and funds.ndim >= 2 and int(funds.shape[-1]) > 8
        f_qual = (
            _safe_slice_mean(funds, 8, 16, n, dev, cd, strict_range=True)
            if has_qual_slice
            else h_s[5]
        ) * m_fund
        t21 = f_val  # value_earnings_yield_pit
        t22 = f_qual  # quality_distress_shield
        t23 = (f_val - 0.5 * t01) * m_fund  # fundamental_price_divergence
        t24 = m_fund * torch.exp(-m_age[:, 1] / 90.0)  # filing_staleness_decay

        # Domain 6: News / Charts / Multimodal (T25-T28, 100% missingness safe!)
        m_news = mm[:, 3]
        m_chrt = mm[:, 4]
        n_sent = (
            _safe_slice_mean(news, 0, 12, n, dev, cd) if news is not None else h_s[6]
        ) * m_news
        if charts is not None:
            ch_c = int(charts.shape[-1]) if charts.ndim >= 2 else 0
            if v15_coupling_enabled and ch_c > 16:
                # CE-DENOISE-4 (#2245): 512-d V15 candle seq -> today [-8:] vs t-1 [-16:-8].
                c_body = _safe_slice_mean(charts, max(0, ch_c - 8), ch_c, n, dev, cd) * m_chrt
                c_wick = _safe_slice_mean(charts, max(0, ch_c - 16), ch_c - 8, n, dev, cd) * m_chrt
            else:
                # V14 16-col charts.npy ([0:8]=body, [8:16]=wick): zero sign flip on V15 coupling.
                c_body = _safe_slice_mean(charts, 0, 8, n, dev, cd) * m_chrt
                c_wick = (
                    _safe_slice_mean(charts, 8, 16, n, dev, cd, strict_range=True) * m_chrt
                    if ch_c > 8
                    else torch.zeros(n, device=dev, dtype=cd)
                )
        else:
            c_body = h_s[7] * m_chrt
            c_wick = (-h_s[7]) * m_chrt
        t25 = n_sent * torch.exp(-m_age[:, 3] / 10.0)  # news_sentiment_velocity
        t26 = torch.tanh(t01) * torch.tanh(n_sent) * m_news  # price_vs_news_confirmation
        t27 = (c_body - c_wick) * m_chrt  # candle_geometry_wick_body_rejection
        mod_stack = torch.stack((t01, f_val, h_s[2] * mm[:, 2], n_sent, c_body), dim=-1)  # [N, 5]
        m_cnt = mm.sum(dim=-1).clamp_min(1.0)
        has_any_mod = (mm.sum(dim=-1) > 0.5).to(dtype=cd)
        t28 = has_any_mod * ((mod_stack * mm).sum(dim=-1) / m_cnt) + (1.0 - has_any_mod) * h_s[0]

        # Domain 7: Macro / Meta / Anti-Hallucination (T29-T32)
        mac_v = _safe_slice_mean(macro, 0, 8, n, dev, cd) if macro is not None else h_s[1]
        ctx_v = _safe_slice_mean(ctx_t, 0, 6, n, dev, cd) if ctx_t is not None else h_s[2]
        t29 = torch.tanh(mac_v) * (0.5 + 0.5 * torch.tanh(ctx_v))  # macro_risk_on_off_cond
        rmt_abs = _safe_slice_mean(rmt_t, 0, 5, n, dev, cd) if rmt_t is not None else t15
        t30 = -torch.sigmoid(rmt_abs) * (vol * 10.0)  # global_stress_contagion_shield
        if prev_alpha is not None and int(prev_alpha.numel()) == n:
            pa = _sanitize(_as_dev_dtype(prev_alpha.reshape(n), dev, cd), 0.0)
            t31 = -(t01 - pa).abs()  # temporal_rank_inertia_churn_damper
        else:
            t31 = -t04.abs()
        miss_frac = 1.0 - mm.mean(dim=-1)
        t32 = -(miss_frac + F.relu(-t11) * 0.25 + vol * 5.0)  # epistemic_negative_trap_veto_meta

        raw_32 = torch.stack(
            (
                t01,
                t02,
                t03,
                t04,
                t05,
                t06,
                t07,
                t08,
                t09,
                t10,
                t11,
                t12,
                t13,
                t14,
                t15,
                t16,
                t17,
                t18,
                t19,
                t20,
                t21,
                t22,
                t23,
                t24,
                t25,
                t26,
                t27,
                t28,
                t29,
                t30,
                t31,
                t32,
            ),
            dim=-1,
        )  # [N, 32]
        if self.use_causal_mad_tool_norm:
            z_32 = _safe_xsec_mad_norm_2d_fm8(
                raw_32, w_row, pm, pm_b3=pm_b3, p_cnt=p_cnt, w_bool_2d=w_bool_2d
            )
        else:
            z_32 = _safe_xsec_zscore_2d_fm8(
                raw_32, w_row, pm, pm_b3=pm_b3, p_cnt=p_cnt, w_bool_2d=w_bool_2d
            )
        if nf is not None and isinstance(nf.macro_regime_series, Tensor):
            t29_time = _causal_rolling_macro_t29(
                nf.macro_regime_series,
                n,
                dev,
                cd,
                use_mad=self.use_causal_mad_tool_norm,
                layout=nf.macro_regime_layout,
            )
            t29_m = (pm_b2.any(dim=-1) & w_bool) if pm_b2 is not None else w_bool
            t29_col = torch.where(t29_m, t29_time, 0.0)
            z_32 = torch.cat((z_32[:, :28], t29_col.unsqueeze(-1), z_32[:, 29:]), dim=-1)
        scale = F.softplus(_as_dev_dtype(self.signal_scale, dev, cd)).unsqueeze(0)
        return z_32 * scale


class MassiveQuantToolArsenal32(nn.Module):
    """32-Tool 2-Stage Sparse Hierarchical Router + Precision-Weighted Consensus (`O(N)`, `0`-Sync).

    Zero Python loops over tools (`einsum` batched multi-tool projection, `< 1 ms` at `N=6,000`):
      - Stage 1: Routes across `8` financial/physics domains (`[N, 8]`).
      - Stage 2: Routes hierarchically across `32` tools with DeepSeek-V3 aux-loss-free
        `router_balance_bias` + `router_z_loss` + online matured `GRPO-LOTO` prior (`top_k=6..8`).
      - Fusion: `PrecisionWeightedToolConsensus` inverse-variance fusion + epistemic disagreement.
    """

    def __init__(self, config: MassiveArsenal32Config | None = None, **kwargs: Any) -> None:
        super().__init__()
        self.config = config if config is not None else MassiveArsenal32Config(**kwargs)
        self.hidden_dim = int(self.config.hidden_dim)
        self.context_dim = int(self.config.context_dim)
        self.n_horizons = int(self.config.n_horizons)
        self.top_k = int(self.config.top_k)
        self.tool_rank = int(self.config.tool_rank)
        self.eps = float(self.config.eps)
        self.use_domain_inertia = bool(self.config.use_domain_inertia)
        self.domain_inertia_decay = float(self.config.domain_inertia_decay)
        self.domain_churn_weight = float(self.config.domain_churn_weight)

        d = self.hidden_dim
        r = self.tool_rank
        t_cnt = NUM_ARSENAL_TOOLS
        dom_cnt = NUM_ARSENAL_DOMAINS

        self.signal_bank = VectorizedMarketSignalBank32(
            hidden_dim=d,
            market=self.config.market,
            n_clusters=self.config.n_clusters,
            eps=self.eps,
            allow_stale_pit=self.config.allow_stale_pit,
            use_causal_mad_tool_norm=self.config.use_causal_mad_tool_norm,
        )
        # Optional verified tool subset mask (`active_tool_indices=None` => all 32 active)
        self.has_tool_subset = self.config.active_tool_indices is not None
        act_mask = torch.ones(t_cnt, dtype=torch.float32)
        if self.config.active_tool_indices is not None:
            act_mask.zero_()
            for ti in self.config.active_tool_indices:
                act_mask[int(ti)] = 1.0
        self.register_buffer("active_tool_mask", act_mask)
        self.h_norm = nn.LayerNorm(d)
        self.h_down = nn.Linear(d, r)
        nn.init.normal_(self.h_down.weight, std=0.5 / math.sqrt(float(d)))
        nn.init.zeros_(self.h_down.bias)

        # Batched 32-tool low-rank projection bank (ZERO Python loops via einsum!)
        self.tool_basis_in = nn.Parameter(
            torch.randn(t_cnt, r, r, dtype=torch.float32) * (0.5 / math.sqrt(float(r)))
        )
        self.tool_sig_emb = nn.Parameter(
            torch.randn(t_cnt, r, dtype=torch.float32) * (0.25 / math.sqrt(float(r)))
        )
        self.tool_bias_in = nn.Parameter(torch.zeros(t_cnt, r, dtype=torch.float32))
        self.tool_up = nn.Linear(r, d)
        nn.init.normal_(self.tool_up.weight, std=0.5 / math.sqrt(float(r)))
        nn.init.zeros_(self.tool_up.bias)
        self.tool_out_gain = nn.Parameter(torch.ones(t_cnt, d, dtype=torch.float32))

        # Per-tool scalar probe for O(N * 32) online GRPO-LOTO credit assignment
        self.tool_probe_w = nn.Parameter(
            torch.randn(t_cnt, r, dtype=torch.float32) * (0.05 / math.sqrt(float(r)))
        )
        self.tool_probe_b = nn.Parameter(torch.zeros(t_cnt, dtype=torch.float32))

        # 2-Stage Sparse Hierarchical Router: Stage 1 (8 domains) -> Stage 2 (32 tools)
        self.domain_router = nn.Linear(d + self.context_dim + dom_cnt, dom_cnt)
        self.tool_router = nn.Linear(d + self.context_dim + t_cnt, t_cnt)
        nn.init.normal_(self.domain_router.weight, std=0.05 / math.sqrt(float(d + dom_cnt)))
        nn.init.zeros_(self.domain_router.bias)
        nn.init.normal_(self.tool_router.weight, std=0.05 / math.sqrt(float(d + t_cnt)))
        nn.init.zeros_(self.tool_router.bias)

        # Wave-7G: Strictly causal `< t` 8-domain macro routing inertia buffers (`_traces` suffix!)
        self.register_buffer(
            "domain_logit_ema_traces",
            torch.zeros((1, dom_cnt), dtype=torch.float32),
        )
        self.register_buffer(
            "domain_logit_init_traces",
            torch.zeros((1, 1), dtype=torch.float32),
        )
        # Per-FM-8-partition causal inertia buffers (0-ULP cross-market isolation)
        self.register_buffer(
            "domain_logit_ema_traces_fm8",
            torch.zeros((_NUM_FM8_BUCKETS, dom_cnt), dtype=torch.float32),
        )
        self.register_buffer(
            "domain_logit_init_traces_fm8",
            torch.zeros((_NUM_FM8_BUCKETS, 1), dtype=torch.float32),
        )
        if self.use_domain_inertia:
            g_frac = max(0.02, min(0.98, float(self.config.domain_inertia_gate_init) / 0.85))
            g_logit0 = math.log(g_frac / (1.0 - g_frac))
            self.domain_inertia_gate_logit = nn.Parameter(
                torch.full((dom_cnt,), g_logit0, dtype=torch.float32)
            )
        else:
            self.register_parameter("domain_inertia_gate_logit", None)

        # DeepSeek-V3 aux-loss-free balance bias + online GRPO-LOTO prior buffers (0 syncs!)
        self.register_buffer("router_balance_bias", torch.zeros(t_cnt, dtype=torch.float32))
        self.register_buffer("grpo_loto_prior_bias", torch.zeros(t_cnt, dtype=torch.float32))
        self.register_buffer("grpo_loto_updates", torch.zeros(1, dtype=torch.float32))
        self.register_buffer(
            "tool_usage_ema", torch.full((t_cnt,), 1.0 / float(t_cnt), dtype=torch.float32)
        )
        # Per-FM-8-partition balance & GRPO-LOTO buffers (0-ULP cross-market training isolation)
        self.register_buffer(
            "router_balance_bias_fm8", torch.zeros((_NUM_FM8_BUCKETS, t_cnt), dtype=torch.float32)
        )
        self.register_buffer(
            "grpo_loto_prior_bias_fm8", torch.zeros((_NUM_FM8_BUCKETS, t_cnt), dtype=torch.float32)
        )
        self.register_buffer(
            "tool_usage_ema_fm8",
            torch.full((_NUM_FM8_BUCKETS, t_cnt), 1.0 / float(t_cnt), dtype=torch.float32),
        )

        # Inverse-variance precision-weighted consensus across the K active routed tools
        self.precision_consensus = PrecisionWeightedToolConsensus(
            hidden_dim=d,
            context_dim=self.context_dim,
        )
        self.alpha_head = nn.Linear(d, self.n_horizons)
        nn.init.normal_(self.alpha_head.weight, std=0.02 / math.sqrt(float(d)))
        nn.init.zeros_(self.alpha_head.bias)
        self.blend_gamma = nn.Parameter(
            torch.full((d,), float(self.config.gamma_init), dtype=torch.float32)
        )
        self.alpha_scale = nn.Parameter(torch.full((1,), 0.15, dtype=torch.float32))

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset causal `< t` macro-domain inertia buffers cleanly between splits/epochs (0 syncs).

        Preserves learned `grpo_loto_prior_bias` (call `reset_grpo_loto_prior()` for fresh runs).
        """
        self.domain_logit_ema_traces.zero_()
        self.domain_logit_init_traces.zero_()
        self.domain_logit_ema_traces_fm8.zero_()
        self.domain_logit_init_traces_fm8.zero_()

    @torch.no_grad()
    def commit_domain_inertia(self, state: Mapping[str, Tensor]) -> None:
        """Commit detached macro-domain inertia traces once per session (0 syncs)."""
        ema_t = state.get("_inertia_ema")
        init_t = state.get("_inertia_init")
        if isinstance(ema_t, Tensor):
            self.domain_logit_ema_traces.copy_(
                ema_t.detach().to(
                    device=self.domain_logit_ema_traces.device,
                    dtype=self.domain_logit_ema_traces.dtype,
                )
            )
        if isinstance(init_t, Tensor):
            self.domain_logit_init_traces.copy_(
                init_t.detach().to(
                    device=self.domain_logit_init_traces.device,
                    dtype=self.domain_logit_init_traces.dtype,
                )
            )
        ema_fm8 = state.get("_inertia_ema_fm8")
        init_fm8 = state.get("_inertia_init_fm8")
        if isinstance(ema_fm8, Tensor):
            self.domain_logit_ema_traces_fm8.copy_(
                ema_fm8.detach().to(
                    device=self.domain_logit_ema_traces_fm8.device,
                    dtype=self.domain_logit_ema_traces_fm8.dtype,
                )
            )
        if isinstance(init_fm8, Tensor):
            self.domain_logit_init_traces_fm8.copy_(
                init_fm8.detach().to(
                    device=self.domain_logit_init_traces_fm8.device,
                    dtype=self.domain_logit_init_traces_fm8.dtype,
                )
            )

    @torch.no_grad()
    def reset_grpo_loto_prior(self) -> None:
        self.grpo_loto_prior_bias.zero_()
        self.grpo_loto_updates.zero_()
        self.router_balance_bias.zero_()
        self.tool_usage_ema.fill_(1.0 / float(NUM_ARSENAL_TOOLS))
        self.grpo_loto_prior_bias_fm8.zero_()
        self.router_balance_bias_fm8.zero_()
        self.tool_usage_ema_fm8.fill_(1.0 / float(NUM_ARSENAL_TOOLS))

    def agc_excluded_param_ids(self) -> frozenset[int]:
        """Return exact `id(param)` set for `[ROI #4]` `exclude_f4` AGC router protection."""
        return frozenset(id(p) for p in self.parameters())

    @torch.no_grad()
    def update_grpo_loto_prior(
        self,
        last_spec_alphas: Tensor,
        matured_targets_1d: Tensor,
        *,
        fm8_partition_id: Tensor | None = None,
        ema_decay: float = 0.85,
        step_size: float = 0.15,
        adv_std_floor: float = 0.005,
        matured_at_ts_ns: int | None = None,
        decision_ts_ns: int | None = None,
        is_oof: bool | None = None,
        require_matured: bool = False,
    ) -> Tensor:
        """Online train-only `O(N * 32)` Dr. GRPO Leave-One-Tool-Out credit assignment (`0` syncs).

        Enforces `[ROI #2]` variance floor `adv_std.clamp_min(adv_std_floor)` (default `0.005`),
        strict atomic matured `< t` OOF causality validation, and `0-ULP` FM-8 per-partition
        isolation in `grpo_loto_prior_bias_fm8` whenever `fm8_partition_id` is supplied.
        """
        from mars_titan.v15.tier_b.intra_family_deep_coupling import (
            validate_v15_dr_grpo_oof_and_maturity,
        )

        validate_v15_dr_grpo_oof_and_maturity(
            is_oof=True if is_oof is None else is_oof,  # type: ignore[arg-type]
            matured_at_ts_ns=matured_at_ts_ns,
            decision_ts_ns=decision_ts_ns,
            require_matured=bool(require_matured),
            adv_std_floor=adv_std_floor,
            ema_decay=ema_decay,
            step_size=step_size,
        )
        ret_buf = (
            self.grpo_loto_prior_bias_fm8
            if fm8_partition_id is not None
            else self.grpo_loto_prior_bias
        )
        if not self.training:
            return ret_buf
        n = int(last_spec_alphas.shape[0])
        if n < 2 or int(matured_targets_1d.shape[0]) != n:
            return ret_buf

        dev = self.grpo_loto_prior_bias.device
        sa = _sanitize(last_spec_alphas.detach().to(device=dev, dtype=torch.float32))  # [N, 32]
        y = _sanitize(matured_targets_1d.detach().to(device=dev, dtype=torch.float32))  # [N]

        if fm8_partition_id is not None:
            w_ones = torch.ones((n, 1), device=dev, dtype=torch.float32)
            pm = _build_fm8_part_weights(
                fm8_partition_id, w_ones, self.signal_bank.fm8_part_ids_buf
            )
            if pm is None:
                return self.grpo_loto_prior_bias_fm8
            pm_b2 = pm > 0.5  # [N, 9]
            pm_b3 = pm_b2.unsqueeze(-1)  # [N, 9, 1]
            cnt_k = pm.sum(dim=0, keepdim=True)  # [1, 9]
            has_k = (cnt_k.squeeze(0) >= 2.0).unsqueeze(-1)  # [9, 1]
            z0_2 = torch.zeros_like(pm)
            z0_3 = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)

            def _safe_masked_unit(t: Tensor, mask_b: Tensor, cnt: Tensor) -> Tensor:
                t_m = torch.where(mask_b, t, torch.zeros_like(t))
                mu = t_m.sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)
                tc = torch.where(mask_b, t - mu, torch.zeros_like(t))
                s = tc.abs().amax(dim=0, keepdim=True)
                s_safe = torch.where(s > 0.0, s, torch.ones_like(s))
                u = tc / s_safe
                u_norm = torch.sqrt((u * u).sum(dim=0, keepdim=True))
                valid = torch.isfinite(u_norm) & torch.where(
                    s_safe > 1.0,
                    u_norm > (1e-6 / s_safe),
                    (u_norm * s_safe) > 1e-6,
                )
                return torch.where(valid, u / u_norm.clamp_min(1e-12), torch.zeros_like(u))

            y_k = torch.where(pm_b2, y.unsqueeze(-1), z0_2)  # [N, 9]
            y_unit_k = _safe_masked_unit(y_k, pm_b2, cnt_k)  # [N, 9]

            act_m = self.active_tool_mask.to(device=dev, dtype=torch.float32)  # [32]
            sa_k = torch.where(pm_b3, sa.unsqueeze(1), z0_3)  # [N, 9, 32]
            if self.has_tool_subset:
                sa_k = sa_k * act_m.reshape(1, 1, NUM_ARSENAL_TOOLS)
            sa_scale_k = sa_k.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1.0)  # [1, 9, 1]
            sa_sc_k = sa_k / sa_scale_k
            m_eff = (
                float(max(len(self.config.active_tool_indices), 1))
                if self.config.active_tool_indices is not None
                else float(NUM_ARSENAL_TOOLS)
            )
            sum_all_k = sa_sc_k.sum(dim=-1, keepdim=True)  # [N, 9, 1]
            full_a_k = sum_all_k.squeeze(-1) / m_eff  # [N, 9]
            fa_unit_k = _safe_masked_unit(full_a_k, pm_b2, cnt_k)  # [N, 9]
            ic_full_k = (
                (fa_unit_k * y_unit_k).sum(dim=0, keepdim=True).transpose(0, 1).clamp(-1.0, 1.0)
            )  # [9, 1]

            loto_a_k = (sum_all_k - sa_sc_k) / max(m_eff - 1.0, 1.0)  # [N, 9, 32]
            loto_unit_k = _safe_masked_unit(loto_a_k, pm_b3, cnt_k.unsqueeze(-1))  # [N, 9, 32]
            ic_loto_k = (
                (loto_unit_k * y_unit_k.unsqueeze(-1)).sum(dim=0).clamp(-1.0, 1.0)
            )  # [9, 32]

            raw_adv_k = (ic_full_k - ic_loto_k) * act_m.unsqueeze(0)
            n_act_f = act_m.sum().clamp_min(1.0)
            adv_mean_k = raw_adv_k.sum(dim=-1, keepdim=True) / n_act_f
            adv_floor = max(float(adv_std_floor), 1e-6)
            adv_var_k = ((raw_adv_k - adv_mean_k) * act_m.unsqueeze(0)).square().sum(
                dim=-1, keepdim=True
            ) / n_act_f
            adv_std_k = (adv_var_k + adv_floor * adv_floor).sqrt()
            grpo_adv_k = (
                ((raw_adv_k - adv_mean_k) / adv_std_k).clamp(-3.0, 3.0)
            ) * act_m.unsqueeze(0)

            prev_k = torch.where(
                torch.isfinite(self.grpo_loto_prior_bias_fm8),
                self.grpo_loto_prior_bias_fm8,
                torch.zeros_like(self.grpo_loto_prior_bias_fm8),
            )
            new_k = (float(ema_decay) * prev_k + float(step_size) * grpo_adv_k).clamp(-2.0, 2.0)
            upd_k = has_k & torch.isfinite(new_k).all(dim=-1, keepdim=True)
            self.grpo_loto_prior_bias_fm8.copy_(torch.where(upd_k, new_k, prev_k))
            any_upd = upd_k.any()
            self.grpo_loto_updates.copy_(
                torch.where(any_upd, self.grpo_loto_updates + 1.0, self.grpo_loto_updates)
            )
            return self.grpo_loto_prior_bias_fm8

        def _safe_centered_unit(t: Tensor, dim: int = 0) -> Tensor:
            t_min = t.amin(dim=dim, keepdim=True)
            t_max = t.amax(dim=dim, keepdim=True)
            t_mid = 0.5 * t_min + 0.5 * t_max
            t_sh = t - t_mid
            s = t_sh.abs().amax(dim=dim, keepdim=True)
            s_safe = torch.where(s > 0.0, s, torch.ones_like(s))
            u = t_sh / s_safe
            u_c = u - u.mean(dim=dim, keepdim=True)
            u_norm = torch.sqrt((u_c * u_c).sum(dim=dim, keepdim=True))
            # Avoid `u_norm * s_safe` overflowing FP32 on alternating ±2e38 labels (`4e38 -> inf`):
            valid = torch.isfinite(u_norm) & torch.where(
                s_safe > 1.0,
                u_norm > (1e-6 / s_safe),
                (u_norm * s_safe) > 1e-6,
            )
            return torch.where(valid, u_c / u_norm.clamp_min(1e-12), torch.zeros_like(u_c))

        y_unit = _safe_centered_unit(y, dim=0)
        sa_scale = sa.abs().amax().clamp_min(1.0)
        sa_sc = sa / sa_scale
        full_a = sa_sc.mean(dim=-1)
        fa_unit = _safe_centered_unit(full_a, dim=0)
        ic_full = (fa_unit * y_unit).sum().clamp(-1.0, 1.0)

        m = float(NUM_ARSENAL_TOOLS)
        sum_all = sa_sc.sum(dim=-1, keepdim=True)
        loto_a = (sum_all - sa_sc) / max(m - 1.0, 1.0)
        loto_unit = _safe_centered_unit(loto_a, dim=0)
        ic_loto = (loto_unit * y_unit.unsqueeze(-1)).sum(dim=0).clamp(-1.0, 1.0)

        raw_adv = ic_full - ic_loto
        adv_mean = raw_adv.mean()
        adv_floor = max(float(adv_std_floor), 1e-6)
        adv_std = ((raw_adv - adv_mean).square().mean() + adv_floor * adv_floor).sqrt()
        grpo_adv = ((raw_adv - adv_mean) / adv_std).clamp(-3.0, 3.0)

        prev_bias = torch.where(
            torch.isfinite(self.grpo_loto_prior_bias),
            self.grpo_loto_prior_bias,
            torch.zeros_like(self.grpo_loto_prior_bias),
        )
        new_bias = (float(ema_decay) * prev_bias + float(step_size) * grpo_adv).clamp(-2.0, 2.0)
        upd_ok = torch.isfinite(new_bias).all()
        self.grpo_loto_prior_bias.copy_(torch.where(upd_ok, new_bias, prev_bias))
        self.grpo_loto_updates.copy_(
            torch.where(upd_ok, self.grpo_loto_updates + 1.0, self.grpo_loto_updates)
        )
        return self.grpo_loto_prior_bias

    @torch.no_grad()
    def _update_balance_bias(
        self, top_idx: Tensor, w_row: Tensor, pm: Tensor | None = None
    ) -> None:
        """DeepSeek-V3 aux-loss-free balance bias update (`0` syncs; FM-8 isolated if `pm` set)."""
        n = int(top_idx.shape[0])
        if not self.training or n == 0:
            return
        dev = self.router_balance_bias.device
        one_hot = torch.zeros((n, NUM_ARSENAL_TOOLS), device=dev, dtype=torch.float32)
        one_hot.scatter_(1, top_idx if top_idx.device == dev else top_idx.to(device=dev), 1.0)
        act_m = _as_dev_dtype(self.active_tool_mask, dev, torch.float32)
        n_act = act_m.sum().clamp_min(1.0)
        target = act_m / n_act
        w_f = _as_dev_dtype(w_row, dev, torch.float32)
        if pm is None:
            load_raw = (one_hot * w_f).sum(dim=0)
            load_sum = load_raw.sum()
            has_v = (load_sum > 0.5).to(dtype=torch.float32)
            load_p = load_raw / load_sum.clamp_min(1.0)
            step = float(self.config.balance_step) * has_v
            # F-11: Zero-center router_balance_bias before clamping to eliminate +2.0 ceiling drift.
            self.router_balance_bias.add_(step * torch.sign(target - load_p) * act_m)
            mean_act = (self.router_balance_bias * act_m).sum() / n_act
            self.router_balance_bias.copy_(
                ((self.router_balance_bias - mean_act) * act_m).clamp(-2.0, 2.0)
            )
            ema_new = 0.95 * self.tool_usage_ema + 0.05 * load_p
            self.tool_usage_ema.copy_(has_v * ema_new + (1.0 - has_v) * self.tool_usage_ema)
        else:
            pm_f = _as_dev_dtype(pm, dev, torch.float32) * w_f
            pm_b = (pm_f > 0.5).unsqueeze(-1)  # [N, 9, 1]
            load_kt = torch.where(pm_b, one_hot.unsqueeze(1), 0.0).sum(dim=0)  # [9, 32]
            load_sum_k = load_kt.sum(dim=-1, keepdim=True)  # [9, 1]
            has_k = (load_sum_k > 0.5).to(dtype=torch.float32)  # [9, 1]
            load_pk = load_kt / load_sum_k.clamp_min(1.0)
            step_k = float(self.config.balance_step) * has_k
            delta_k = step_k * torch.sign(target.unsqueeze(0) - load_pk) * act_m.unsqueeze(0)
            cand_k = self.router_balance_bias_fm8 + delta_k
            mean_k = (cand_k * act_m.unsqueeze(0)).sum(dim=-1, keepdim=True) / n_act
            upd_k = ((cand_k - mean_k) * act_m.unsqueeze(0)).clamp(-2.0, 2.0)
            self.router_balance_bias_fm8.copy_(
                has_k * upd_k + (1.0 - has_k) * self.router_balance_bias_fm8
            )
            ema_k = 0.95 * self.tool_usage_ema_fm8 + 0.05 * load_pk
            self.tool_usage_ema_fm8.copy_(has_k * ema_k + (1.0 - has_k) * self.tool_usage_ema_fm8)

    def forward(
        self,
        h: Tensor,
        *,
        batch: Mapping[str, Any] | None = None,
        context: Tensor | None = None,
        prev_alpha: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
        update_balance_bias: bool = True,
        update_domain_inertia: bool = True,
        return_inertia_state: bool = False,
        v15_coupling_enabled: bool = False,
        session_cache: dict[str, Any] | None = None,
        compute_readout_heads: bool = True,
        named_features: NamedMarketFeatureBundle | None = None,
    ) -> dict[str, Tensor]:
        """Run 32-tool signal extraction -> 2-stage sparse routing -> precision consensus."""
        orig_dt = h.dtype
        dev = h.device
        cd = _calc_dtype(orig_dt)
        n = int(h.shape[0])

        if n == 0:
            # Autograd-connected zero anchor guarantees N=0 .backward() NEVER crashes!
            z0 = (
                h.sum() * 0.0
                + _as_dev_dtype(self.blend_gamma, dev, orig_dt).sum() * 0.0
                + _as_dev_dtype(self.alpha_scale, dev, orig_dt).sum() * 0.0
            ).to(dtype=orig_dt)
            if self.use_domain_inertia and self.domain_inertia_gate_logit is not None:
                z0 = z0 + _as_dev_dtype(self.domain_inertia_gate_logit, dev, orig_dt).sum() * 0.0
            return dict(
                h_arsenal=h * 0.0,
                delta_alpha=torch.zeros((0, self.n_horizons), device=dev, dtype=orig_dt) + z0,
                spec_alphas=torch.zeros((0, NUM_ARSENAL_TOOLS), device=dev, dtype=orig_dt) + z0,
                tool_signals_32=torch.zeros((0, NUM_ARSENAL_TOOLS), device=dev, dtype=orig_dt) + z0,
                domain_weights=torch.zeros((0, NUM_ARSENAL_DOMAINS), device=dev, dtype=orig_dt),
                tool_weights=torch.zeros((0, NUM_ARSENAL_TOOLS), device=dev, dtype=orig_dt),
                topk_indices=torch.zeros((0, self.top_k), device=dev, dtype=torch.long),
                epistemic_logvar_delta=torch.zeros(0, device=dev, dtype=orig_dt) + z0,
                tool_epistemic_var=torch.zeros(0, device=dev, dtype=orig_dt) + z0,
                router_z_loss=z0,
                domain_churn_reg=z0,
                domain_inertia_gate_mean=z0,
                active_tools_eff=z0,
                all_tools_abstained=torch.zeros(0, device=dev, dtype=torch.bool),
            )

        with _no_autocast(dev):
            nf = _resolve_named_features(batch, named_features)
            hc_raw = _as_dev_dtype(h, dev, cd)
            fin_row = torch.isfinite(hc_raw).all(dim=-1)
            asof_b = _nf_asof_bool(nf, n, dev, cd)
            if asof_b is not None:
                fin_row = fin_row & asof_b
            w_row = fin_row.to(dtype=cd).unsqueeze(-1)  # [N, 1]
            hc = torch.where(torch.isfinite(hc_raw), hc_raw, 0.0)
            if asof_b is not None:
                hc = torch.where(asof_b.unsqueeze(-1), hc, 0.0)

            sig_cache: dict[str, Any] | None = None
            ctx_r: Tensor | None = None
            if session_cache is not None and _batch_is_cacheable(batch, prev_alpha, context, nf):
                cache_key = (
                    n,
                    dev,
                    cd,
                    bool(v15_coupling_enabled),
                    self.signal_bank.allow_stale_pit,
                    self.signal_bank.market,
                    self.context_dim,
                    self.signal_bank.use_causal_mad_tool_norm,
                )
                cached_sc = session_cache.get("sig_cache")
                is_dynamo = torch.compiler.is_compiling()
                cache_hit = (
                    isinstance(cached_sc, dict)
                    and session_cache.get("sig_meta") == cache_key
                    and (
                        is_dynamo
                        or _cache_refs_match(
                            session_cache.get("sig_refs"),
                            batch,
                            prev_alpha,
                            context,
                            fm8_partition_id,
                            nf,
                        )
                    )
                )
                if cache_hit:
                    sig_cache = cached_sc
                    ctx_r = session_cache.get("ctx_r")
                else:
                    sig_cache = self.signal_bank.prepare_batch_cache(
                        batch,
                        n=n,
                        dev=dev,
                        cd=cd,
                        prev_alpha=prev_alpha,
                        fm8_partition_id=fm8_partition_id,
                        v15_coupling_enabled=v15_coupling_enabled,
                        named_features=nf,
                    )
                    session_cache["sig_cache"] = sig_cache
                    session_cache["sig_meta"] = cache_key
                    if not is_dynamo:
                        session_cache["sig_refs"] = _snapshot_cache_refs(
                            batch, prev_alpha, context, fm8_partition_id, nf
                        )
                    else:
                        session_cache["sig_refs"] = None
                    ctx_src_c = context
                    if ctx_src_c is None and isinstance(batch, Mapping):
                        c_cand = batch.get("high_snr_context", batch.get("context"))
                        if isinstance(c_cand, Tensor):
                            ctx_src_c = c_cand
                    with torch.no_grad():
                        if (
                            ctx_src_c is not None
                            and int(ctx_src_c.shape[0]) == n
                            and ctx_src_c.ndim >= 2
                        ):
                            ctx_f = _sanitize(_as_dev_dtype(ctx_src_c, dev, cd), 0.0, clip=8.0)
                            c_in = int(ctx_f.shape[-1])
                            if c_in >= self.context_dim:
                                ctx_r = ctx_f[:, : self.context_dim]
                            else:
                                pad_c = torch.zeros(
                                    (n, self.context_dim - c_in), device=dev, dtype=cd
                                )
                                ctx_r = torch.cat((ctx_f, pad_c), dim=-1)
                        else:
                            ctx_r = torch.zeros((n, self.context_dim), device=dev, dtype=cd)
                    session_cache["ctx_r"] = ctx_r

            if sig_cache is not None:
                z0 = sig_cache["z0"]
                o1 = sig_cache["o1"]
                fm8_pid = sig_cache["fm8_pid"]
                pm = _build_fm8_part_weights(
                    fm8_pid, w_row, self.signal_bank.fm8_part_ids_buf, pm_raw=sig_cache["pm_raw"]
                )
            else:
                z0 = torch.zeros((), device=dev, dtype=cd)
                o1 = torch.ones((), device=dev, dtype=cd)
                fm8_pid = fm8_partition_id
                if fm8_pid is None:
                    fm8_pid = _extract_fm8_partition_ids(batch, expected_n=n)
                pm = _build_fm8_part_weights(fm8_pid, w_row, self.signal_bank.fm8_part_ids_buf)

            pm_b2 = (pm > 0.5) if pm is not None else None
            pm_cnt = pm.sum(dim=0) if pm is not None else None

            if ctx_r is None:
                # Prepare context [N, context_dim]
                ctx_src = context
                if ctx_src is None and isinstance(batch, Mapping):
                    c_cand = batch.get("high_snr_context", batch.get("context"))
                    if isinstance(c_cand, Tensor):
                        ctx_src = c_cand
                if ctx_src is not None and int(ctx_src.shape[0]) == n and ctx_src.ndim >= 2:
                    ctx_f = _sanitize(_as_dev_dtype(ctx_src, dev, cd), 0.0, clip=8.0)
                    c_in = int(ctx_f.shape[-1])
                    if c_in >= self.context_dim:
                        ctx_r = ctx_f[:, : self.context_dim]
                    else:
                        pad_c = torch.zeros((n, self.context_dim - c_in), device=dev, dtype=cd)
                        ctx_r = torch.cat((ctx_f, pad_c), dim=-1)
                else:
                    ctx_r = torch.zeros((n, self.context_dim), device=dev, dtype=cd)

            # 1. Extract all 32 vectorized causal market-casuistry signals [N, 32] (FM-8 isolated!)
            sig_32 = self.signal_bank(
                hc,
                batch=batch,
                prev_alpha=prev_alpha,
                valid_row_w=w_row,
                fm8_partition_id=fm8_pid,
                v15_coupling_enabled=v15_coupling_enabled,
                batch_cache=sig_cache,
                pm_precomputed=pm,
                pm_b2_precomputed=pm_b2,
                pm_cnt_precomputed=pm_cnt,
                named_features=nf,
            )
            act_m = _as_dev_dtype(self.active_tool_mask, dev, cd)
            if self.has_tool_subset:
                sig_32 = sig_32 * act_m.unsqueeze(0)
            has_any_active_tool = act_m.sum() > 0.5
            if pm is not None:
                valid_fm8_row = pm.sum(dim=-1) > 0.5
                abstain_row = (~fin_row) | (~has_any_active_tool) | (~valid_fm8_row)
                row_keep = w_row * valid_fm8_row.to(dtype=cd).unsqueeze(-1)
            else:
                abstain_row = (~fin_row) | (~has_any_active_tool)
                row_keep = w_row
            w_eff_row = torch.where(abstain_row.unsqueeze(-1), z0, w_row)
            pm_eff = pm * w_eff_row if pm is not None else None

            # Overflow-safe midpoint-shifted LayerNorm carrying `eps` in original units:
            # preserves exact amplitude ~1.0 on high-offset low-spread rows (`[10001, 10003]`)
            # AND prevents `(1e20)^2` overflow!
            hc_min = hc.detach().amin(dim=-1, keepdim=True)
            hc_max = hc.detach().amax(dim=-1, keepdim=True)
            hc_mid = 0.5 * hc_min + 0.5 * hc_max
            hc_sh = hc - hc_mid
            s_hc_row = hc_sh.detach().abs().amax(dim=-1, keepdim=True)
            s_hc_norm = torch.where(s_hc_row > 1e4, s_hc_row, o1)
            hc_u = hc_sh / s_hc_norm
            hc_u_c = hc_u - hc_u.mean(dim=-1, keepdim=True)
            hc_u_var = (hc_u_c * hc_u_c).mean(dim=-1, keepdim=True)
            eps_hc_u = ((float(self.h_norm.eps) / s_hc_norm) / s_hc_norm).clamp_min(1e-30)
            h_n = hc_u_c * torch.rsqrt(hc_u_var + eps_hc_u)
            if self.h_norm.weight is not None:
                h_n = h_n * _as_dev_dtype(self.h_norm.weight, dev, cd)
            if self.h_norm.bias is not None:
                h_n = h_n + _as_dev_dtype(self.h_norm.bias, dev, cd)
            dom_sig = sig_32.reshape(n, NUM_ARSENAL_DOMAINS, 4).mean(dim=-1)  # [N, 8]

            w_denom = w_row.sum().clamp_min(1.0)
            has_v = (w_row.sum() > 0.5).to(dtype=cd)

            # 2. Stage-1 Domain Router (8 domains) + Causal Inertia (FM-8 isolated when `pm` set)
            w_dom = _as_dev_dtype(self.domain_router.weight, dev, cd)
            b_dom = _as_dev_dtype(self.domain_router.bias, dev, cd)
            dom_logits_raw = F.linear(torch.cat((h_n, ctx_r, dom_sig), dim=-1), w_dom, b_dom)
            dom_logits_raw = dom_logits_raw.clamp(-10.0, 10.0)

            inertia_state_out: dict[str, Tensor] | None = None
            pm_b3_t = pm_b2.unsqueeze(-1) if pm_b2 is not None else None
            if self.use_domain_inertia:
                if not (self.domain_inertia_gate_logit is not None):
                    raise RuntimeError(
                        "Invariant violation: self.domain_inertia_gate_logit is not None"
                    )
                g_dom = (
                    0.85 * torch.sigmoid(_as_dev_dtype(self.domain_inertia_gate_logit, dev, cd))
                ).unsqueeze(0)  # [1, 8]
                dom_gate_mean = g_dom.mean()
                _in_ckpt_recompute = (not torch.compiler.is_compiling()) and bool(
                    getattr(torch.utils.checkpoint, "_is_recomputing", False)
                )
                need_next_inertia = bool(
                    (update_domain_inertia and not _in_ckpt_recompute) or return_inertia_state
                )
                if pm is None:
                    prev_dom_ema_raw = _as_dev_dtype(
                        self.domain_logit_ema_traces.detach().clone(), dev, cd
                    )
                    prev_dom_ema = torch.where(
                        torch.isfinite(prev_dom_ema_raw),
                        prev_dom_ema_raw.clamp(-10.0, 10.0),
                        z0,
                    )
                    dom_inited_raw = _as_dev_dtype(
                        self.domain_logit_init_traces.detach().clone(), dev, cd
                    )
                    dom_inited = torch.where(
                        torch.isfinite(dom_inited_raw) & torch.isfinite(prev_dom_ema_raw).all(),
                        dom_inited_raw.clamp(0.0, 1.0),
                        z0,
                    )
                    dom_logits = ((1.0 - g_dom) * dom_logits_raw + g_dom * prev_dom_ema).clamp(
                        -10.0, 10.0
                    )
                    dom_macro_eff = (dom_logits * w_row).sum(dim=0, keepdim=True) / w_denom
                    p_macro_cur = F.softmax(dom_macro_eff, dim=-1)
                    p_macro_prev = F.softmax(prev_dom_ema, dim=-1)
                    churn_sq = (p_macro_cur - p_macro_prev).square().sum(dim=-1).squeeze()
                    domain_churn_reg = has_v * dom_inited.squeeze() * churn_sq

                    if need_next_inertia:
                        dom_macro_raw = (dom_logits_raw.detach() * w_row.detach()).sum(
                            dim=0, keepdim=True
                        ) / w_denom.detach()
                        ema_cand = torch.where(
                            dom_inited > 0.5,
                            self.domain_inertia_decay * prev_dom_ema
                            + (1.0 - self.domain_inertia_decay) * dom_macro_raw,
                            dom_macro_raw,
                        ).clamp(-10.0, 10.0)
                        upd_dom = (
                            (has_v.detach() > 0.5)
                            & torch.isfinite(dom_macro_raw).all()
                            & torch.isfinite(ema_cand).all()
                        )
                        next_dom_ema = torch.where(upd_dom, ema_cand, prev_dom_ema)
                        next_dom_init = torch.where(upd_dom, o1, dom_inited)
                        if update_domain_inertia and not _in_ckpt_recompute:
                            with torch.no_grad():
                                self.domain_logit_ema_traces.copy_(
                                    _as_dev_dtype(
                                        next_dom_ema,
                                        self.domain_logit_ema_traces.device,
                                        self.domain_logit_ema_traces.dtype,
                                    )
                                )
                                self.domain_logit_init_traces.copy_(
                                    _as_dev_dtype(
                                        next_dom_init,
                                        self.domain_logit_init_traces.device,
                                        self.domain_logit_init_traces.dtype,
                                    )
                                )
                        if return_inertia_state:
                            inertia_state_out = dict(
                                _inertia_ema=next_dom_ema.detach(),
                                _inertia_init=next_dom_init.detach(),
                            )
                else:
                    # FM-8 isolated per-partition causal inertia `[9, 8]` (0-ULP cross-market!)
                    prev_ema_k_raw = _as_dev_dtype(
                        self.domain_logit_ema_traces_fm8.detach().clone(), dev, cd
                    )
                    prev_ema_k = torch.where(
                        torch.isfinite(prev_ema_k_raw),
                        prev_ema_k_raw.clamp(-10.0, 10.0),
                        z0,
                    )
                    init_k_raw = _as_dev_dtype(
                        self.domain_logit_init_traces_fm8.detach().clone(), dev, cd
                    )
                    init_k = torch.where(
                        torch.isfinite(init_k_raw)
                        & torch.isfinite(prev_ema_k_raw).all(dim=-1, keepdim=True),
                        init_k_raw.clamp(0.0, 1.0),
                        z0,
                    )  # [9, 1]
                    pm_use = pm_eff if pm_eff is not None else pm
                    pm_b3 = (pm_use > 0.5).unsqueeze(-1)  # [N, 9, 1]
                    prev_ema_n = torch.where(pm_b3, prev_ema_k.unsqueeze(0), z0).sum(dim=1)
                    dom_logits = ((1.0 - g_dom) * dom_logits_raw + g_dom * prev_ema_n).clamp(
                        -10.0, 10.0
                    )
                    p_cnt_k = pm_use.sum(dim=0, keepdim=True).transpose(0, 1)  # [9, 1]
                    has_k = (p_cnt_k > 0.5).to(dtype=cd)  # [9, 1]
                    dom_eff_k = torch.where(pm_b3, dom_logits.unsqueeze(1), z0).sum(
                        dim=0
                    ) / p_cnt_k.clamp_min(1.0)  # [9, 8]
                    p_cur_k = F.softmax(dom_eff_k, dim=-1)
                    p_prv_k = F.softmax(prev_ema_k, dim=-1)
                    churn_k = (p_cur_k - p_prv_k).square().sum(dim=-1, keepdim=True)  # [9, 1]
                    domain_churn_reg = (has_k * init_k * churn_k).sum() / has_k.sum().clamp_min(1.0)

                    if need_next_inertia:
                        dom_raw_k = torch.where(
                            pm_b3, dom_logits_raw.detach().unsqueeze(1), z0
                        ).sum(dim=0) / p_cnt_k.detach().clamp_min(1.0)  # [9, 8]
                        ema_cand_k = torch.where(
                            init_k > 0.5,
                            self.domain_inertia_decay * prev_ema_k
                            + (1.0 - self.domain_inertia_decay) * dom_raw_k,
                            dom_raw_k,
                        ).clamp(-10.0, 10.0)
                        upd_k = (
                            (has_k.detach() > 0.5)
                            & torch.isfinite(dom_raw_k).all(dim=-1, keepdim=True)
                            & torch.isfinite(ema_cand_k).all(dim=-1, keepdim=True)
                        )
                        next_ema_k = torch.where(upd_k, ema_cand_k, prev_ema_k)
                        next_init_k = torch.where(upd_k, o1, init_k)
                        if update_domain_inertia and not _in_ckpt_recompute:
                            with torch.no_grad():
                                self.domain_logit_ema_traces_fm8.copy_(
                                    _as_dev_dtype(
                                        next_ema_k,
                                        self.domain_logit_ema_traces_fm8.device,
                                        self.domain_logit_ema_traces_fm8.dtype,
                                    )
                                )
                                self.domain_logit_init_traces_fm8.copy_(
                                    _as_dev_dtype(
                                        next_init_k,
                                        self.domain_logit_init_traces_fm8.device,
                                        self.domain_logit_init_traces_fm8.dtype,
                                    )
                                )
                        if return_inertia_state:
                            inertia_state_out = dict(
                                _inertia_ema_fm8=next_ema_k.detach(),
                                _inertia_init_fm8=next_init_k.detach(),
                            )
            else:
                dom_logits = dom_logits_raw
                domain_churn_reg = z0
                dom_gate_mean = z0

            dom_probs = F.softmax(dom_logits, dim=-1)  # [N, 8]
            dom_log_prior = torch.log(dom_probs.clamp_min(1e-6)).repeat_interleave(4, dim=-1)

            w_tr = _as_dev_dtype(self.tool_router.weight, dev, cd)
            b_tr = _as_dev_dtype(self.tool_router.bias, dev, cd)
            if pm is None:
                loto_p = _as_dev_dtype(self.grpo_loto_prior_bias, dev, cd).unsqueeze(0)
                bal_b = _as_dev_dtype(self.router_balance_bias, dev, cd).unsqueeze(0)
            else:
                loto_p = torch.where(
                    pm_b3_t,  # type: ignore[arg-type]
                    _as_dev_dtype(self.grpo_loto_prior_bias_fm8, dev, cd).unsqueeze(0),
                    z0,
                ).sum(dim=1)
                bal_b = torch.where(
                    pm_b3_t,  # type: ignore[arg-type]
                    _as_dev_dtype(self.router_balance_bias_fm8, dev, cd).unsqueeze(0),
                    z0,
                ).sum(dim=1)
            tool_logits = (
                F.linear(torch.cat((h_n, ctx_r, sig_32), dim=-1), w_tr, b_tr)
                + 0.5 * dom_log_prior
                + loto_p
            ).clamp(-10.0, 10.0)
            if self.has_tool_subset:
                tool_logits_eff = torch.where(act_m.unsqueeze(0) > 0.5, tool_logits, -1.0e4)
            else:
                tool_logits_eff = tool_logits

            # Router Z-loss + mild macro-domain temporal consistency regularizer
            # Compute over `tool_logits_eff` weighted by `w_eff_row` so inactive tools &
            # abstained/PAD rows receive literal 0.0 gradient!
            lse = torch.logsumexp(tool_logits_eff, dim=-1)
            w_eff_sum = w_eff_row.sum()
            has_eff = (w_eff_sum > 0.5).to(dtype=cd)
            router_z_loss = (
                has_eff
                * float(self.config.z_loss_weight)
                * ((lse * lse * w_eff_row.squeeze(-1)).sum() / w_eff_sum.clamp_min(1.0))
            )
            if self.use_domain_inertia and self.domain_churn_weight > 0.0:
                router_z_loss = (
                    router_z_loss + has_eff * self.domain_churn_weight * domain_churn_reg
                )

            # DeepSeek-V3 aux-loss-free selection bias -> sparse top_k=6..8 active tools
            sel_scores = tool_logits_eff + bal_b
            _, top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)  # [N, K]
            top_logits = torch.gather(tool_logits_eff, 1, top_idx)  # [N, K]
            w_top = F.softmax(top_logits, dim=-1) * w_eff_row  # [N, K]

            _in_ckpt_recompute_b = (not torch.compiler.is_compiling()) and bool(
                getattr(torch.utils.checkpoint, "_is_recomputing", False)
            )
            if update_balance_bias and self.training and not _in_ckpt_recompute_b:
                self._update_balance_bias(top_idx.detach(), w_eff_row.detach(), pm=pm_eff)

            # Dense soft weights [N, 32] (for sparse scatter telemetry & tiny step-0 grad bridge)
            p_dense = F.softmax(tool_logits_eff, dim=-1) * (
                act_m.unsqueeze(0) if self.has_tool_subset else 1.0
            )

            # 3. Zero-loop batched multi-tool projection (`einsum`, O(N * 32 * r + N * K * D))
            h_low = F.silu(
                F.linear(
                    h_n,
                    _as_dev_dtype(self.h_down.weight, dev, cd),
                    _as_dev_dtype(self.h_down.bias, dev, cd),
                )
            )  # [N, R]
            t_in = _as_dev_dtype(self.tool_basis_in, dev, cd)  # [32, R, R]
            t_se = _as_dev_dtype(self.tool_sig_emb, dev, cd)  # [32, R]
            t_bi = _as_dev_dtype(self.tool_bias_in, dev, cd)  # [32, R]
            u_all = F.silu(
                torch.einsum("nr,trm->ntm", h_low, t_in)
                + sig_32.unsqueeze(-1) * t_se.unsqueeze(0)
                + t_bi.unsqueeze(0)
            )  # [N, 32, R]

            # Gather ONLY top_k=8 active tools -> project to D -> PrecisionWeightedToolConsensus!
            idx_r = top_idx.unsqueeze(-1).expand(n, self.top_k, self.tool_rank)
            u_top = torch.gather(u_all, 1, idx_r)  # [N, K, R]
            h_top_raw = F.linear(
                u_top,
                _as_dev_dtype(self.tool_up.weight, dev, cd),
                _as_dev_dtype(self.tool_up.bias, dev, cd),
            )  # [N, K, D]
            g_bank = _as_dev_dtype(self.tool_out_gain, dev, cd)  # [32, D]
            g_top = g_bank[top_idx]  # [N, K, D]
            h_top = h_top_raw * g_top  # [N, K, D]

            # PrecisionWeightedToolConsensus inverse-variance fusion across the K routed tools
            pc_dt = self.precision_consensus.var_h_proj.weight.dtype
            h_cons, cons_diag = self.precision_consensus(
                h_top if h_top.dtype == pc_dt else h_top.to(dtype=pc_dt),
                router_weights=w_top if w_top.dtype == pc_dt else w_top.to(dtype=pc_dt),
                context=ctx_r if ctx_r.dtype == pc_dt else ctx_r.to(dtype=pc_dt),
            )
            h_cons_c = h_cons if h_cons.dtype == cd else h_cons.to(dtype=cd)
            ep_delta = (
                cons_diag["epistemic_logvar_delta"]
                if cons_diag["epistemic_logvar_delta"].dtype == cd
                else cons_diag["epistemic_logvar_delta"].to(dtype=cd)
            )
            ep_var = (
                cons_diag["tool_epistemic_var"]
                if cons_diag["tool_epistemic_var"].dtype == cd
                else cons_diag["tool_epistemic_var"].to(dtype=cd)
            )

            # F-11: Modulate dense bridge through mean(u_all) so unselected (32 - top_k) tools
            # also receive live input-projection gradients (tool_basis_in/sig_emb/bias_in).
            u_gate = 1.0 + 0.25 * torch.tanh(u_all.mean(dim=-1))  # [N, 32]
            dense_gain_bridge = 0.02 * ((p_dense * u_gate) @ g_bank) * h_n
            # Epistemic confidence modulation cleanly couples epistemic calibration to h_arsenal
            ep_damp = 0.5 + 0.5 * torch.sigmoid(-0.25 * ep_delta.unsqueeze(-1))
            h_delta = (h_cons_c + dense_gain_bridge) * ep_damp

            g_blend = torch.tanh(_as_dev_dtype(self.blend_gamma, dev, cd)).unsqueeze(0)
            h_arsenal = (hc + g_blend * h_delta * w_eff_row) * row_keep

            if not compute_readout_heads:
                # Intermediate thinking-step probe: skip discarded delta_alpha / spec_alphas /
                # sparse scatter / entropy telemetry (100% 0-ULP identical to full computation!)
                res_slim: dict[str, Tensor] = dict(
                    h_arsenal=h_arsenal
                    if h_arsenal.dtype == orig_dt
                    else h_arsenal.to(dtype=orig_dt),
                    router_z_loss=(
                        router_z_loss
                        if router_z_loss.dtype == orig_dt
                        else router_z_loss.to(dtype=orig_dt)
                    ),
                )
                if inertia_state_out is not None:
                    res_slim.update(inertia_state_out)
                return res_slim

            # Per-tool scalar probes [N, 32] for online GRPO-LOTO credit assignment
            pw = _as_dev_dtype(self.tool_probe_w, dev, cd)
            pb = _as_dev_dtype(self.tool_probe_b, dev, cd)
            spec_alphas = torch.einsum("ntm,tm->nt", u_all, pw) + pb.unsqueeze(0)  # [N, 32]

            a_scale = torch.tanh(_as_dev_dtype(self.alpha_scale, dev, cd))
            probe_blend = (spec_alphas * p_dense).sum(dim=-1, keepdim=True)
            a_w = _as_dev_dtype(self.alpha_head.weight, dev, cd)
            a_b = _as_dev_dtype(self.alpha_head.bias, dev, cd)
            delta_alpha = a_scale * (F.linear(h_delta, a_w, a_b) + 0.05 * probe_blend) * w_eff_row

            tool_weights_sparse = torch.zeros((n, NUM_ARSENAL_TOOLS), device=dev, dtype=cd)
            tool_weights_sparse.scatter_(1, top_idx, w_top)

            # Effective active tool count telemetry (exp(entropy of marginal tool usage))
            p_marg = (tool_weights_sparse * w_eff_row).sum(dim=0) / w_denom
            p_marg = p_marg / p_marg.sum().clamp_min(self.eps)
            h_ent = -(p_marg.clamp_min(self.eps) * torch.log(p_marg.clamp_min(self.eps))).sum()
            active_eff = torch.exp(h_ent) * has_v

        res: dict[str, Tensor] = dict(
            h_arsenal=h_arsenal if h_arsenal.dtype == orig_dt else h_arsenal.to(dtype=orig_dt),
            delta_alpha=(
                delta_alpha if delta_alpha.dtype == orig_dt else delta_alpha.to(dtype=orig_dt)
            ),
            spec_alphas=(
                spec_alphas if spec_alphas.dtype == orig_dt else spec_alphas.to(dtype=orig_dt)
            ),
            tool_signals_32=sig_32 if sig_32.dtype == orig_dt else sig_32.to(dtype=orig_dt),
            domain_weights=dom_probs if dom_probs.dtype == orig_dt else dom_probs.to(dtype=orig_dt),
            tool_weights=(
                tool_weights_sparse
                if tool_weights_sparse.dtype == orig_dt
                else tool_weights_sparse.to(dtype=orig_dt)
            ),
            topk_indices=top_idx,
            epistemic_logvar_delta=(
                ep_delta if ep_delta.dtype == orig_dt else ep_delta.to(dtype=orig_dt)
            ),
            tool_epistemic_var=ep_var if ep_var.dtype == orig_dt else ep_var.to(dtype=orig_dt),
            router_z_loss=(
                router_z_loss if router_z_loss.dtype == orig_dt else router_z_loss.to(dtype=orig_dt)
            ),
            domain_churn_reg=(
                domain_churn_reg
                if domain_churn_reg.dtype == orig_dt
                else domain_churn_reg.to(dtype=orig_dt)
            ),
            domain_inertia_gate_mean=(
                dom_gate_mean if dom_gate_mean.dtype == orig_dt else dom_gate_mean.to(dtype=orig_dt)
            ),
            active_tools_eff=(
                active_eff if active_eff.dtype == orig_dt else active_eff.to(dtype=orig_dt)
            ),
            all_tools_abstained=abstain_row,
        )
        if inertia_state_out is not None:
            res.update(inertia_state_out)
        return res


@dataclass
class Arsenal32AttachmentHandle:
    """Reversible handle returned by `attach_massive_tool_arsenal_32_to_f4`."""

    family: str
    component: str
    base_params: int
    extra_params: int
    overhead_pct: float
    _detach_fn: Callable[[], None]
    _detached: bool = False

    def detach(self) -> None:
        if not self._detached:
            self._detach_fn()
            self._detached = True


def _unbind_arsenal32_method(owner: nn.Module, bound_or_fn: Any) -> tuple[Any, bool]:
    if getattr(bound_or_fn, "__self__", None) is owner:
        return bound_or_fn.__func__, True
    return bound_or_fn, False


def _extract_asset_uids(batch: Mapping[str, Any] | None) -> Tensor | None:
    """Extract 1D permanent asset UID tensor (`named_features.asset_uid` / `asset_ids`)."""
    if not isinstance(batch, Mapping):
        return None
    nf = batch.get("named_features")
    if isinstance(nf, NamedMarketFeatureBundle) and isinstance(nf.asset_uid, Tensor):
        if nf.asset_uid.ndim >= 1:
            return nf.asset_uid.reshape(-1)
    for key in ("asset_uid", "asset_ids"):
        cand = batch.get(key)
        if isinstance(cand, Tensor) and cand.ndim >= 1:
            return cand.reshape(-1)
    return None


def _align_prev_alpha_by_uid(
    prev_alpha: Tensor | None,
    prev_uids: Tensor | None,
    curr_uids: Tensor | None,
) -> Tensor | None:
    """Zero-sync `O(N log N)` permanent `asset_uid` alignment for T31 `prev_alpha` (`P0-3`/`§10`).

    Preserves literal `0-ULP` parity when UIDs are absent or identically ordered, aligns surviving
    assets across row permutations & monthly PIT Top-K rollovers (even when `N_curr != N_prev`),
    and zeros newly entering or padded (`uid < 0`) slots.
    """
    if prev_alpha is None or prev_uids is None or curr_uids is None:
        return prev_alpha
    pa_1d = prev_alpha.reshape(-1)
    p_uid = prev_uids.reshape(-1)
    c_uid = curr_uids.reshape(-1)
    n_p = int(pa_1d.numel())
    n_c = int(c_uid.numel())
    if n_p == 0 or int(p_uid.numel()) != n_p or n_c == 0:
        return None
    p_id = p_uid.to(device=pa_1d.device, dtype=torch.int64)
    c_id = c_uid.to(device=pa_1d.device, dtype=torch.int64)
    p_ord = torch.argsort(p_id, stable=True)
    p_sorted = p_id.index_select(0, p_ord)
    pa_sorted = pa_1d.index_select(0, p_ord)
    pos = torch.searchsorted(p_sorted, c_id).clamp(0, n_p - 1)
    # Reject negative & canonical sentinel `1 << 62` (`granular_heads.py`) + non-finite values!
    _asset_uid_sentinel = 1 << 62
    valid_uid = (c_id >= 0) & (c_id < _asset_uid_sentinel)
    matched = valid_uid & (p_sorted.index_select(0, pos) == c_id)
    gathered = pa_sorted.index_select(0, pos)
    fin_g = torch.isfinite(gathered)
    return torch.where(
        matched & fin_g,
        torch.where(fin_g, gathered, torch.zeros_like(gathered)),
        torch.zeros_like(gathered),
    )


def _arsenal32_cog_pre_hook(mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
    st_l = getattr(mod, "_arsenal32_cog_ctx", None)
    if isinstance(st_l, dict):
        st_l["in_cog_core"] = int(st_l["in_cog_core"]) + 1


def _arsenal32_cog_post_hook(mod: nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
    st_l = getattr(mod, "_arsenal32_cog_ctx", None)
    if isinstance(st_l, dict):
        st_l["in_cog_core"] = max(0, int(st_l["in_cog_core"]) - 1)


def _arsenal32_head_pre_hook(mod: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    if not inputs or not isinstance(inputs[0], Tensor):
        return inputs
    refs = getattr(mod, "_arsenal32_hook_refs", None)
    if not isinstance(refs, list) or len(refs) < 2:
        return inputs
    arsenal_m, st_l = refs[0], refs[1]
    in_session = int(st_l["depth"]) > 0
    in_cog = in_session and int(st_l["in_cog_core"]) > 0
    if in_cog and bool(st_l["final_only"]):
        return inputs
    h_in = inputs[0]
    b_cur = st_l["batch"]
    pa_cur = st_l["prev"]
    v15_on = bool(st_l["v15"])
    sess_cache = st_l["cache"] if (in_session and bool(st_l["cache_signals"])) else None
    is_intermediate = in_cog and bool(st_l["cache_signals"])
    a_res = arsenal_m(
        h_in,
        batch=b_cur,
        prev_alpha=pa_cur,
        update_balance_bias=True,
        update_domain_inertia=(not in_session),
        return_inertia_state=(in_session and not is_intermediate),
        v15_coupling_enabled=v15_on,
        session_cache=sess_cache,
        compute_readout_heads=(not is_intermediate),
    )
    st_l["outs"].append(a_res)
    return (a_res["h_arsenal"], *inputs[1:])


def attach_massive_tool_arsenal_32_to_f4(
    model: nn.Module,
    *,
    market: Literal["US", "CN", "CRYPTO"] = "US",
    top_k: int = 8,
    tool_rank: int = 16,
    gamma_init: float = 0.15,
    use_domain_inertia: bool = True,
    domain_inertia_decay: float = 0.85,
    domain_inertia_gate_init: float = 0.30,
    domain_churn_weight: float = 0.02,
    cache_session_signals: bool = True,
    apply_to_final_head_only: bool = False,
    use_causal_mad_tool_norm: bool = False,
) -> Arsenal32AttachmentHandle:
    """Reversibly attach `MassiveQuantToolArsenal32` onto F4 (`F4_arsenal32`).

    Leaves base `F4_super_champ` 100% untouched unless explicitly attached. Hooks pre-readout on
    `model.head`, propagates `batch` + `prev_alpha` cleanly, caches `h`-independent `signal_bank`
    extractions once per session (`cache_session_signals=True`, exact `0-ULP` forward/backward
    parity with uncached `5x` execution), skips discarded intermediate readout heads during
    `TitansCognitiveCore` probes, optionally runs strictly once on final readout
    (`apply_to_final_head_only=True`), exposes/delegates `reset_memory()`, commits macro-domain
    inertia strictly once per session, surfaces `arsenal32_router_z_loss` & epistemic disagreement
    telemetry in `out`, and updates online train-only `GRPO-LOTO` prior in `step_matured`.
    """
    head = getattr(model, "head", None)
    if head is None or not isinstance(head, nn.Module):
        raise ValueError(f"{type(model).__name__} has no `head` module for Arsenal32 attachment")

    reg: dict[str, bool] = getattr(model, "_arsenal32_attached_registry", None)  # type: ignore[assignment]
    if reg is None:
        reg = {}
        model._arsenal32_attached_registry = reg  # type: ignore[attr-defined]
    if reg.get("f4_arsenal32", False):
        raise RuntimeError("`f4_arsenal32` is already attached to this model")
    reg["f4_arsenal32"] = True

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(head.parameters())
    cfg_m = getattr(model, "config", None)
    hidden_dim = int(getattr(cfg_m, "hidden_dim", getattr(head, "hidden_dim", 128)))
    context_dim = int(getattr(cfg_m, "context_dim", 12))
    horizons = getattr(cfg_m, "horizons", (1, 2, 5, 10, 21, 63))
    n_horizons = len(horizons) if isinstance(horizons, list | tuple) else 6

    ars_cfg = MassiveArsenal32Config(
        hidden_dim=hidden_dim,
        context_dim=context_dim,
        n_horizons=n_horizons,
        market=market,
        top_k=int(top_k),
        tool_rank=int(tool_rank),
        gamma_init=float(gamma_init),
        use_domain_inertia=bool(use_domain_inertia),
        domain_inertia_decay=float(domain_inertia_decay),
        domain_inertia_gate_init=float(domain_inertia_gate_init),
        domain_churn_weight=float(domain_churn_weight),
        use_causal_mad_tool_norm=bool(use_causal_mad_tool_norm),
    )
    arsenal = MassiveQuantToolArsenal32(ars_cfg).to(
        device=ref_p.device, dtype=_calc_dtype(ref_p.dtype)
    )
    model.massive_tool_arsenal_32 = arsenal  # type: ignore[attr-defined]
    ars_ctx: dict[str, Any] = {
        "batch": None,
        "prev": None,
        "v15": False,
        "outs": [],
        "depth": 0,
        "in_cog_core": 0,
        "cache": None,
        "cache_signals": bool(cache_session_signals),
        "final_only": bool(apply_to_final_head_only),
    }
    model._arsenal32_ctx = ars_ctx  # type: ignore[attr-defined]
    head._arsenal32_hook_refs = [arsenal, ars_ctx]  # type: ignore[attr-defined]

    cog_core = getattr(model, "cognitive_core", None)
    cog_pre_handle: Any = None
    cog_post_handle: Any = None
    if isinstance(cog_core, nn.Module):
        cog_core._arsenal32_cog_ctx = ars_ctx  # type: ignore[attr-defined]
        cog_pre_handle = cog_core.register_forward_pre_hook(_arsenal32_cog_pre_hook)
        cog_post_handle = cog_core.register_forward_hook(_arsenal32_cog_post_hook)

    def _resolve_v15_on(kw: Mapping[str, Any]) -> bool:
        _vc = kw.get("v15_coupling")
        if _vc is None:
            return False
        from mars_titan.v15.tier_b.intra_family_deep_coupling import is_v15_coupling_active

        return is_v15_coupling_active(_vc, kw.get("v15_context"))

    hook_handle = head.register_forward_pre_hook(_arsenal32_head_pre_hook)
    orig_forward = model.forward
    orig_forward_session = getattr(model, "forward_session", None)
    orig_step_matured = getattr(model, "step_matured", None)
    had_reset_memory = hasattr(model, "reset_memory")
    orig_reset_memory = getattr(model, "reset_memory", None)
    orig_fwd_fn, orig_fwd_bound = _unbind_arsenal32_method(model, orig_forward)
    orig_fs_fn, orig_fs_bound = _unbind_arsenal32_method(model, orig_forward_session)
    orig_sm_fn, orig_sm_bound = _unbind_arsenal32_method(model, orig_step_matured)
    orig_rm_fn, orig_rm_bound = _unbind_arsenal32_method(model, orig_reset_memory)

    def _wrapped_reset_memory(self_m: nn.Module) -> None:
        if callable(orig_rm_fn):
            if orig_rm_bound:
                orig_rm_fn(self_m)
            else:
                orig_rm_fn()
        self_m.massive_tool_arsenal_32.reset_memory()  # type: ignore[union-attr]

    model.reset_memory = types.MethodType(_wrapped_reset_memory, model)  # type: ignore[method-assign]

    def _extract_batch_state(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Mapping[str, Any] | None, dict[str, Any] | None]:
        b_obj = kwargs.get("batch")
        if b_obj is None and args and isinstance(args[0], Mapping):
            b_obj = args[0]
        s_obj = kwargs.get("state")
        if s_obj is None and len(args) >= 2 and isinstance(args[1], dict):
            s_obj = args[1]
        return (b_obj if isinstance(b_obj, Mapping) else None), (
            s_obj if isinstance(s_obj, dict) else None
        )

    def _finalize_out(self_m: nn.Module, out: Any, outs: list[dict[str, Tensor]]) -> Any:
        arsenal_m = self_m.massive_tool_arsenal_32
        if outs:
            last = outs[-1]
            if arsenal_m.use_domain_inertia:  # type: ignore[union-attr]
                arsenal_m.commit_domain_inertia(last)  # type: ignore[union-attr]
        if isinstance(out, dict) and outs:
            last = outs[-1]
            out["arsenal32_router_z_loss"] = torch.stack([o["router_z_loss"] for o in outs]).mean()
            if "domain_churn_reg" in last:
                out["arsenal32_domain_churn_reg"] = last["domain_churn_reg"]
            if "domain_inertia_gate_mean" in last:
                out["arsenal32_domain_inertia_gate"] = last["domain_inertia_gate_mean"]
            if "active_tools_eff" in last:
                out["arsenal32_active_tools_eff"] = last["active_tools_eff"]
            if "domain_weights" in last:
                out["arsenal32_domain_weights"] = last["domain_weights"]
            if "tool_weights" in last:
                out["arsenal32_tool_weights"] = last["tool_weights"]
            if "epistemic_logvar_delta" in last:
                out["arsenal32_epistemic_logvar_delta"] = last["epistemic_logvar_delta"]
            da_applied: Tensor | None = None
            if (
                "delta_alpha" in last
                and isinstance(out.get("alpha"), Tensor)
                and int(out["alpha"].shape[0]) == int(last["delta_alpha"].shape[0])
            ):
                da = _as_dev_dtype(last["delta_alpha"], out["alpha"].device, out["alpha"].dtype)
                if out["alpha"].ndim == 2 and da.shape == out["alpha"].shape:
                    out["alpha"] = out["alpha"] + da
                    da_applied = da
                    if isinstance(out.get("factor_return"), Tensor):
                        out["pred_return"] = out["factor_return"] + out["alpha"]
            d_ep_applied: Tensor | None = None
            if "epistemic_logvar_delta" in last and isinstance(out.get("epistemic_logvar"), Tensor):
                el = out["epistemic_logvar"]
                d_ep = _as_dev_dtype(last["epistemic_logvar_delta"], el.device, el.dtype)
                if el.ndim == 2 and int(el.shape[0]) == int(d_ep.shape[0]):
                    out["epistemic_logvar"] = (el + d_ep.unsqueeze(-1)).clamp(-8.0, 4.0)
                    d_ep_applied = d_ep
            # Propagate delta_alpha & epistemic_logvar_delta into final loop/cycle step so
            # MMARRSMultiTaskLoss trains 100% of arsenal32 alpha/probe heads (train==eval parity!)
            for seq_key in ("loop_outputs", "cycle_outputs"):
                seq = out.get(seq_key)
                if isinstance(seq, list | tuple) and len(seq) > 0 and isinstance(seq[-1], dict):
                    last_step = dict(seq[-1])
                    if (
                        da_applied is not None
                        and isinstance(last_step.get("alpha"), Tensor)
                        and last_step["alpha"].shape == da_applied.shape
                    ):
                        last_step["alpha"] = last_step["alpha"] + da_applied
                        if isinstance(last_step.get("factor_return"), Tensor):
                            last_step["pred_return"] = (
                                last_step["factor_return"] + last_step["alpha"]
                            )
                    if (
                        d_ep_applied is not None
                        and isinstance(last_step.get("epistemic_logvar"), Tensor)
                        and last_step["epistemic_logvar"].ndim == 2
                        and int(last_step["epistemic_logvar"].shape[0])
                        == int(d_ep_applied.shape[0])
                    ):
                        last_step["epistemic_logvar"] = (
                            last_step["epistemic_logvar"] + d_ep_applied.unsqueeze(-1)
                        ).clamp(-8.0, 4.0)
                    out[seq_key] = [*seq[:-1], last_step]
            st = out.get("state")
            if isinstance(st, dict):
                if "spec_alphas" in last:
                    st["last_arsenal32_spec_alphas"] = last["spec_alphas"].detach()
                    st_l_cur = self_m._arsenal32_ctx  # type: ignore[attr-defined]
                    b_cur_fin = st_l_cur.get("batch")
                    fm8_fin = _extract_fm8_partition_ids(
                        b_cur_fin, expected_n=int(last["spec_alphas"].shape[0])
                    )
                    if fm8_fin is not None:
                        st["last_arsenal32_fm8_partition_id"] = fm8_fin.detach()
                    else:
                        st["last_arsenal32_fm8_partition_id"] = None
                if isinstance(out.get("alpha"), Tensor) and int(out["alpha"].shape[0]) > 0:
                    a0 = out["alpha"][:, 0] if out["alpha"].ndim == 2 else out["alpha"]
                    st["last_arsenal32_prev_alpha"] = a0.detach()
                    st_l_uid = self_m._arsenal32_ctx  # type: ignore[attr-defined]
                    uid_fin = _extract_asset_uids(st_l_uid.get("batch"))
                    if uid_fin is not None and int(uid_fin.numel()) == int(a0.numel()):
                        st["last_arsenal32_prev_asset_ids"] = uid_fin.detach()
                    else:
                        st["last_arsenal32_prev_asset_ids"] = None
        return out

    def _wrapped_forward(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
        st_l = self_m._arsenal32_ctx  # type: ignore[attr-defined]
        is_outer = int(st_l["depth"]) == 0
        st_l["depth"] = int(st_l["depth"]) + 1
        if is_outer:
            b_cur, s_cur = _extract_batch_state(args, kwargs)
            pa_raw = (
                s_cur.get("last_arsenal32_prev_alpha")
                if (
                    isinstance(s_cur, dict)
                    and isinstance(s_cur.get("last_arsenal32_prev_alpha"), Tensor)
                )
                else None
            )
            prev_uids = (
                s_cur.get("last_arsenal32_prev_asset_ids")
                if (
                    isinstance(s_cur, dict)
                    and isinstance(s_cur.get("last_arsenal32_prev_asset_ids"), Tensor)
                )
                else None
            )
            pa_cur = _align_prev_alpha_by_uid(pa_raw, prev_uids, _extract_asset_uids(b_cur))
            st_l["batch"] = b_cur
            st_l["prev"] = pa_cur
            st_l["v15"] = _resolve_v15_on(kwargs)
            st_l["outs"] = []
            st_l["in_cog_core"] = 0
            st_l["cache"] = {} if bool(st_l["cache_signals"]) else None
        try:
            out = (
                orig_fwd_fn(self_m, *args, **kwargs)
                if orig_fwd_bound
                else orig_fwd_fn(*args, **kwargs)
            )
            return _finalize_out(self_m, out, st_l["outs"]) if is_outer else out
        finally:
            st_l["depth"] = int(st_l["depth"]) - 1
            if is_outer:
                st_l["batch"] = None
                st_l["prev"] = None
                st_l["v15"] = False
                st_l["outs"] = []
                st_l["in_cog_core"] = 0
                st_l["cache"] = None

    model.forward = types.MethodType(_wrapped_forward, model)  # type: ignore[method-assign]

    if callable(orig_forward_session):

        def _wrapped_forward_session(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
            st_l = self_m._arsenal32_ctx  # type: ignore[attr-defined]
            is_outer = int(st_l["depth"]) == 0
            st_l["depth"] = int(st_l["depth"]) + 1
            if is_outer:
                b_cur, s_cur = _extract_batch_state(args, kwargs)
                pa_raw = (
                    s_cur.get("last_arsenal32_prev_alpha")
                    if (
                        isinstance(s_cur, dict)
                        and isinstance(s_cur.get("last_arsenal32_prev_alpha"), Tensor)
                    )
                    else None
                )
                prev_uids = (
                    s_cur.get("last_arsenal32_prev_asset_ids")
                    if (
                        isinstance(s_cur, dict)
                        and isinstance(s_cur.get("last_arsenal32_prev_asset_ids"), Tensor)
                    )
                    else None
                )
                pa_cur = _align_prev_alpha_by_uid(pa_raw, prev_uids, _extract_asset_uids(b_cur))
                st_l["batch"] = b_cur
                st_l["prev"] = pa_cur
                st_l["v15"] = _resolve_v15_on(kwargs)
                st_l["outs"] = []
                st_l["in_cog_core"] = 0
                st_l["cache"] = {} if bool(st_l["cache_signals"]) else None
            try:
                out = (
                    orig_fs_fn(self_m, *args, **kwargs)
                    if orig_fs_bound
                    else orig_fs_fn(*args, **kwargs)
                )
                return _finalize_out(self_m, out, st_l["outs"]) if is_outer else out
            finally:
                st_l["depth"] = int(st_l["depth"]) - 1
                if is_outer:
                    st_l["batch"] = None
                    st_l["prev"] = None
                    st_l["v15"] = False
                    st_l["outs"] = []
                    st_l["in_cog_core"] = 0
                    st_l["cache"] = None

        model.forward_session = types.MethodType(_wrapped_forward_session, model)  # type: ignore[method-assign]

    if callable(orig_step_matured):
        _orig_sm_sig = inspect.signature(orig_step_matured)
        _orig_sm_has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in _orig_sm_sig.parameters.values()
        )
        _orig_sm_params = frozenset(_orig_sm_sig.parameters.keys())
        _grpo_keys = (
            "adv_std_floor",
            "matured_at_ts_ns",
            "decision_ts_ns",
            "is_oof",
            "require_matured",
        )

        def _wrapped_step_matured(self_m: nn.Module, state: Any, *args: Any, **kwargs: Any) -> Any:
            grpo_kw: dict[str, Any] = {}
            call_kw = dict(kwargs)
            explicit_fm8_pid = _extract_fm8_partition_ids(call_kw)
            for _fk in ("fm8_partition_ids", "fm8_partition_id"):
                if _fk in call_kw and not _orig_sm_has_varkw and _fk not in _orig_sm_params:
                    call_kw.pop(_fk)
            for _k in _grpo_keys:
                if _k in call_kw:
                    grpo_kw[_k] = call_kw[_k]
                    if not _orig_sm_has_varkw and _k not in _orig_sm_params:
                        call_kw.pop(_k)
            v15_on_sm = _resolve_v15_on(kwargs)
            _raw_req = grpo_kw.get("require_matured")
            eff_req = bool(v15_on_sm) if _raw_req is None else bool(_raw_req)
            if v15_on_sm or eff_req or grpo_kw:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    validate_v15_dr_grpo_oof_and_maturity,
                )

                _raw_oof = grpo_kw.get("is_oof")
                validate_v15_dr_grpo_oof_and_maturity(
                    is_oof=True if _raw_oof is None else _raw_oof,
                    matured_at_ts_ns=grpo_kw.get("matured_at_ts_ns"),
                    decision_ts_ns=grpo_kw.get("decision_ts_ns"),
                    require_matured=eff_req,
                    adv_std_floor=grpo_kw.get("adv_std_floor", 0.005),
                )
            st_next = (
                orig_sm_fn(self_m, state, *args, **call_kw)
                if orig_sm_bound
                else orig_sm_fn(state, *args, **call_kw)
            )
            m_tgt = call_kw.get("matured_targets")
            if (
                self_m.training
                and isinstance(state, dict)
                and isinstance(state.get("last_arsenal32_spec_alphas"), Tensor)
                and isinstance(m_tgt, Tensor)
            ):
                y_1d = m_tgt[:, 0] if m_tgt.ndim >= 2 else m_tgt.reshape(-1)
                ars_call_kw = dict(grpo_kw)
                ars_call_kw["require_matured"] = eff_req
                m_batch_sm = call_kw.get("matured_batch")
                batch_fm8_sm = _extract_fm8_partition_ids(m_batch_sm)
                fm8_sm = (
                    explicit_fm8_pid
                    if isinstance(explicit_fm8_pid, Tensor)
                    else (
                        batch_fm8_sm
                        if isinstance(batch_fm8_sm, Tensor)
                        else state.get("last_arsenal32_fm8_partition_id")
                    )
                )
                if isinstance(fm8_sm, Tensor) and int(fm8_sm.numel()) == int(y_1d.shape[0]):
                    ars_call_kw["fm8_partition_id"] = fm8_sm
                self_m.massive_tool_arsenal_32.update_grpo_loto_prior(  # type: ignore[union-attr]
                    state["last_arsenal32_spec_alphas"], y_1d, **ars_call_kw
                )
            return st_next

        model.step_matured = types.MethodType(_wrapped_step_matured, model)  # type: ignore[method-assign]

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        hook_handle.remove()
        if cog_pre_handle is not None:
            cog_pre_handle.remove()
        if cog_post_handle is not None:
            cog_post_handle.remove()
        if isinstance(cog_core, nn.Module) and hasattr(cog_core, "_arsenal32_cog_ctx"):
            delattr(cog_core, "_arsenal32_cog_ctx")
        if hasattr(head, "_arsenal32_hook_refs"):
            delattr(head, "_arsenal32_hook_refs")
        model.forward = orig_forward  # type: ignore[method-assign]
        if callable(orig_forward_session):
            model.forward_session = orig_forward_session  # type: ignore[method-assign]
        if callable(orig_step_matured):
            model.step_matured = orig_step_matured  # type: ignore[method-assign]
        if had_reset_memory and callable(orig_reset_memory):
            model.reset_memory = orig_reset_memory  # type: ignore[method-assign]
        elif hasattr(model, "reset_memory"):
            delattr(model, "reset_memory")
        if hasattr(model, "massive_tool_arsenal_32"):
            delattr(model, "massive_tool_arsenal_32")
        if hasattr(model, "_arsenal32_ctx"):
            delattr(model, "_arsenal32_ctx")
        reg["f4_arsenal32"] = False

    return Arsenal32AttachmentHandle(
        family="titans_cognitive_core",
        component="f4_arsenal32",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )

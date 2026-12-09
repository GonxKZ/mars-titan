"""Reproducible External SOTA & Entregable-2 Competitive Baselines (Wave 11, Strict IEEE FP32).

Provides strong, cleanly regularized, strictly causal baselines implementing BOTH the direct
cross-sectional ``(N, F)`` / sequence ``(T, N, F)`` tensor interface AND the canonical
``MMARRSTitan`` session-dict streaming interface (``forward_session`` / ``reset_state``):

1. ``MasterCrossStockSOTA`` (Li et al., AAAI 2024 — *MASTER: Market-Guided Stock Transformer*):
   - Market-status feature gating over regime context (``softmax(W_g m_t / beta) * F``),
   - Strictly causal intra-stock temporal multi-head self-attention (``t' <= t``),
   - Inter-stock cross-asset attention with BOTH exact ``O(N^2 D)`` mode and scalable
     ``O(N M D)`` market-conditioned landmark cross-stock attention so ``N = 4,213+`` fits
     effortlessly in strict IEEE ``FP32`` without OOM,
   - Calibrated alpha + monotonic 9-quantile readout.
2. ``CompactTransformerBaseline`` (Entregable 2 reference):
   - Pre-LayerNorm causal Transformer encoder (aligned with ``transformer.CompactPriceTransformer``
     principles) + cosine LR + Huber/Rank loss.
3. ``RecurrentSeqBaseline`` (``rnn``, ``lstm``, ``gru`` — Entregable 2 references):
   - Pre-normalized recurrent sequence models with residual skip + causal streaming state aligned
     by ``asset_ids``.
4. ``DLinearCrossSectionBaseline`` (Zeng et al., AAAI 2023 — Entregable 2 reference):
   - Strictly causal left-padded trailing trend/seasonal decomposition (zero centered-window
     future leakage on ``(T, N, F)``!) plus optional fixed-window ``DLinear`` composition.
5. Tabular & null rivals reusing existing repo conventions (``ZeroBaseline``,
   ``RidgeCrossSectionBaseline`` mirroring ``session_ridge.py``, and
   ``BoostingCrossSectionBaseline`` reusing ``lightgbm`` / ``xgboost`` with ``HistGradientBoosting``
   fallback when optional C++ packages are absent).

Hard Invariants:
  - Strict IEEE ``FP32`` (rejects autocast, outputs ``torch.float32``).
  - ``0`` host syncs inside ``forward`` (no ``.item()``, ``.cpu()``, ``.tolist()``, ``.nonzero()``).
  - ``0.00e+00`` future-mutation causality across time ``T``.
  - Edge-case safe for ``N = 0``, ``N = 1``, and ``NaN`` / ``±Inf`` inputs.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

QUANTILE_LEVELS_9: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
_QUANTILE_Z_9: tuple[float, ...] = (
    -2.3263479,
    -1.6448536,
    -1.2815516,
    -0.6744898,
    0.0,
    0.6744898,
    1.2815516,
    1.6448536,
    2.3263479,
)


def _assert_strict_fp32_no_autocast(x: torch.Tensor) -> None:
    if torch.is_autocast_enabled(x.device.type):
        raise RuntimeError("External SOTA baselines enforce strict IEEE FP32 (autocast forbidden)")


def _sanitize_fp32(x: torch.Tensor, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Branchless, zero-sync NaN/Inf sanitization preserving strict FP32/FP64 dtype."""
    out = x if x.dtype == dtype else x.to(dtype=dtype)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def _cross_sectional_summary(x: torch.Tensor) -> torch.Tensor:
    """Strictly causal within-session market-status summary from ``[T, N, F]`` -> ``[T, 2*F]``."""
    # Safe for N=0 and N=1 without host syncs
    n_assets = x.shape[1]
    if n_assets == 0:
        return x.new_zeros((x.shape[0], x.shape[2] * 2))
    mu = x.mean(dim=1)
    if n_assets == 1:
        sd = torch.zeros_like(mu)
    else:
        var = ((x - mu.unsqueeze(1)) ** 2).mean(dim=1)
        sd = torch.sqrt(var + 1e-6)
    return torch.cat([mu, sd], dim=-1)


def _sinusoidal_positions(
    seq_len: int, d_model: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
    half = max(1, d_model // 2)
    freq = torch.exp(
        torch.arange(0, half, device=device, dtype=dtype) * (-math.log(10000.0) / max(d_model, 2))
    )
    angles = pos * freq.unsqueeze(0)
    enc = torch.zeros((seq_len, d_model), device=device, dtype=dtype)
    enc[:, 0 : 2 * half : 2] = torch.sin(angles)
    enc[:, 1 : 2 * half : 2] = torch.cos(angles)
    return enc


def _causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Strict IEEE FP32 scaled dot-product attention with explicit causal mask (0 syncs)."""
    scale = 1.0 / math.sqrt(max(1, q.shape[-1]))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        t_q = q.shape[-2]
        t_k = k.shape[-2]
        mask = torch.ones((t_q, t_k), device=q.device, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(mask, -1e9)
    attn = F.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        attn = F.dropout(attn, p=dropout_p, training=True)
    return torch.matmul(attn, v)


class _CalibratedAlphaReadout(nn.Module):
    """Shared strict-FP32 alpha + monotonic 9-quantile readout head."""

    def __init__(self, d_model: int, n_horizons: int = 1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_horizons = max(1, int(n_horizons))
        self.norm = nn.LayerNorm(self.d_model)
        self.alpha_head = nn.Linear(self.d_model, self.n_horizons)
        self.log_scale_head = nn.Linear(self.d_model, 1)
        nn.init.normal_(self.alpha_head.weight, std=1.0 / math.sqrt(max(self.d_model, 1)))
        nn.init.zeros_(self.alpha_head.bias)
        nn.init.zeros_(self.log_scale_head.weight)
        nn.init.constant_(self.log_scale_head.bias, math.log(0.02))
        self.register_buffer(
            "z_quantiles",
            torch.tensor(_QUANTILE_Z_9, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hn = self.norm(h)
        alpha = self.alpha_head(hn)
        sigma = F.softplus(self.log_scale_head(hn)).clamp(min=1e-4, max=0.5)
        alpha_1d = alpha[..., 0:1]
        z_q = self.z_quantiles.to(device=h.device, dtype=h.dtype)
        quantiles = alpha_1d + sigma * z_q
        conf = torch.sigmoid(-torch.log(sigma + 1e-6) - 2.0).squeeze(-1)
        return alpha, quantiles, conf


class _CausalAssetHistoryMixin:
    """Causal per-asset rolling feature buffer aligned by ``asset_ids`` for ``(N, F)`` streaming."""

    def init_stream_state(self) -> dict[str, Any]:
        return {
            "history_x": None,
            "history_ctx": None,
            "asset_ids": None,
        }

    def _step_streaming_buffer(
        self,
        x_curr: torch.Tensor,
        ctx_curr: torch.Tensor | None,
        *,
        asset_ids: torch.Tensor | None,
        state: dict[str, Any] | None,
        max_window: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        """Align previous rolling window to current ``asset_ids`` strictly causally (0 syncs)."""
        n_curr, f_dim = x_curr.shape
        device = x_curr.device
        dtype = x_curr.dtype
        win = max(1, int(max_window))

        if state is None or state.get("history_x") is None or win == 1:
            seq_x = x_curr.unsqueeze(0)  # [1, N, F]
            seq_ctx = None if ctx_curr is None else ctx_curr.unsqueeze(0)
            new_state = {
                "history_x": seq_x.detach(),
                "history_ctx": None if seq_ctx is None else seq_ctx.detach(),
                "asset_ids": None if asset_ids is None else asset_ids.detach(),
            }
            return seq_x, seq_ctx, new_state

        prev_x: torch.Tensor = state["history_x"].to(device=device, dtype=dtype)  # [T, N, F]
        prev_ctx: torch.Tensor | None = state.get("history_ctx")
        prev_ids: torch.Tensor | None = state.get("asset_ids")
        t_prev = prev_x.shape[0]
        keep_prev = min(t_prev, win - 1)
        prev_x = prev_x[-keep_prev:]

        if n_curr == 0:
            aligned_prev = x_curr.new_zeros((keep_prev, 0, f_dim))
        elif asset_ids is not None and prev_ids is not None and prev_x.shape[1] > 0:
            # Vectorized O(N_curr * log N_prev) exact ID alignment with zero host syncs
            p_ids = prev_ids.to(device=device, dtype=torch.int64)
            c_ids = asset_ids.to(device=device, dtype=torch.int64)
            sort_idx = torch.argsort(p_ids)
            p_sorted = p_ids[sort_idx]
            pos = torch.searchsorted(p_sorted, c_ids)
            pos_clamped = pos.clamp(max=p_sorted.shape[0] - 1)
            matched = p_sorted[pos_clamped] == c_ids
            gather_idx = sort_idx[pos_clamped]
            gathered = prev_x[:, gather_idx, :]  # [keep_prev, N_curr, F]
            aligned_prev = torch.where(
                matched.view(1, n_curr, 1), gathered, torch.zeros_like(gathered)
            )
        elif prev_x.shape[1] == n_curr:
            aligned_prev = prev_x
        else:
            aligned_prev = x_curr.new_zeros((keep_prev, n_curr, f_dim))

        seq_x = torch.cat([aligned_prev, x_curr.unsqueeze(0)], dim=0)  # [T_seq, N_curr, F]

        seq_ctx: torch.Tensor | None = None
        if ctx_curr is not None:
            if prev_ctx is not None:
                pc = prev_ctx.to(device=device, dtype=dtype)[-keep_prev:]
                if pc.shape[-1] == ctx_curr.shape[-1]:
                    seq_ctx = torch.cat([pc, ctx_curr.unsqueeze(0)], dim=0)
                else:
                    seq_ctx = ctx_curr.unsqueeze(0).expand(seq_x.shape[0], -1)
            else:
                seq_ctx = ctx_curr.unsqueeze(0).expand(seq_x.shape[0], -1)

        new_state = {
            "history_x": seq_x.detach(),
            "history_ctx": None if seq_ctx is None else seq_ctx.detach(),
            "asset_ids": None if asset_ids is None else asset_ids.detach(),
        }
        return seq_x, seq_ctx, new_state


# ---------------------------------------------------------------------------
# 1. MASTER: Market-Guided Stock Transformer (Li et al., AAAI 2024)
# ---------------------------------------------------------------------------


class MarketStatusGate(nn.Module):
    """Market-guided feature gating from Li et al. (AAAI 2024, Eq. 1).

    Computes ``F * softmax(W_g m_t / beta)`` to dynamically emphasize stock features most
    informative under the prevailing market regime ``m_t``.
    """

    def __init__(self, feature_dim: int, market_dim: int, *, beta: float = 1.0) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.market_dim = int(market_dim)
        self.beta = max(float(beta), 1e-3)
        self.norm_m = nn.LayerNorm(self.market_dim)
        self.proj = nn.Linear(self.market_dim, self.feature_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, market_ctx: torch.Tensor) -> torch.Tensor:
        # x: [T, N, F], market_ctx: [T, M]
        logits = self.proj(self.norm_m(market_ctx)) / self.beta  # [T, F]
        weights = float(self.feature_dim) * F.softmax(logits, dim=-1)  # mean weight = 1.0
        return x * weights.unsqueeze(1)


class InterStockCrossAttention(nn.Module):
    """Inter-stock cross-asset attention supporting exact ``O(N^2 D)`` & landmark ``O(N M D)``.

    In ``landmark`` mode (default for large panels like US ``N = 4,213``), ``M`` learned
    market-conditioned factor landmarks aggregate cross-sectional information via two linear-in-N
    cross-attentions (Set Transformer / Induced MASTER attention), preserving permutation
    equivariance across stocks while bounding memory strictly to ``O(N * M * D)`` in IEEE FP32.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        *,
        mode: Literal["landmark", "exact"] = "landmark",
        n_landmarks: int = 32,
        market_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if mode not in ("landmark", "exact"):
            raise ValueError(f"mode must be 'landmark' or 'exact', got {mode!r}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.mode = mode
        self.n_landmarks = max(4, int(n_landmarks))
        self.dropout = float(dropout)

        self.norm = nn.LayerNorm(self.d_model)
        if self.mode == "exact":
            self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
            self.out_proj = nn.Linear(self.d_model, self.d_model)
        else:
            self.landmarks = nn.Parameter(
                torch.randn(1, self.n_landmarks, self.d_model) / math.sqrt(self.d_model)
            )
            self.market_to_landmark = (
                nn.Linear(int(market_dim), self.d_model)
                if market_dim is not None and int(market_dim) > 0
                else None
            )
            self.q_in = nn.Linear(self.d_model, self.d_model, bias=False)
            self.kv_in = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
            self.q_out = nn.Linear(self.d_model, self.d_model, bias=False)
            self.kv_out = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
            self.norm_land = nn.LayerNorm(self.d_model)
            self.out_proj = nn.Linear(self.d_model, self.d_model)

        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Dropout(self.dropout),
        )

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        # [T, L, D] -> [T, H, L, head_dim]
        t_len, seq_l, _ = t.shape
        return t.view(t_len, seq_l, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, t: torch.Tensor) -> torch.Tensor:
        # [T, H, L, head_dim] -> [T, L, D]
        t_len, _, seq_l, _ = t.shape
        return t.transpose(1, 2).contiguous().view(t_len, seq_l, self.d_model)

    def forward(self, h: torch.Tensor, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        # h: [T, N, D]
        t_len, n_assets, _ = h.shape
        if n_assets == 0:
            return h
        drop_p = self.dropout if self.training else 0.0
        hn = self.norm(h)
        if self.mode == "exact":
            q, k, v = self.qkv(hn).chunk(3, dim=-1)
            att = _causal_sdpa(
                self._split_heads(q),
                self._split_heads(k),
                self._split_heads(v),
                is_causal=False,
                dropout_p=drop_p,
            )
            delta = self.out_proj(self._merge_heads(att))
        else:
            land = self.landmarks.to(device=h.device, dtype=h.dtype).expand(t_len, -1, -1)
            if self.market_to_landmark is not None and market_ctx is not None:
                land = land + self.market_to_landmark(market_ctx).unsqueeze(1)
            # Step 1: Landmarks attend to all N stocks -> [T, M, D] (O(N * M * D))
            q1 = self._split_heads(self.q_in(land))
            k1, v1 = self.kv_in(hn).chunk(2, dim=-1)
            land_ctx = self._merge_heads(
                _causal_sdpa(
                    q1,
                    self._split_heads(k1),
                    self._split_heads(v1),
                    is_causal=False,
                    dropout_p=drop_p,
                )
            )
            land_ctx = self.norm_land(land + land_ctx)
            # Step 2: All N stocks attend back to M landmarks -> [T, N, D] (O(N * M * D))
            q2 = self._split_heads(self.q_out(hn))
            k2, v2 = self.kv_out(land_ctx).chunk(2, dim=-1)
            stock_ctx = self._merge_heads(
                _causal_sdpa(
                    q2,
                    self._split_heads(k2),
                    self._split_heads(v2),
                    is_causal=False,
                    dropout_p=drop_p,
                )
            )
            delta = self.out_proj(stock_ctx)

        out = h + delta
        out = out + self.ffn(self.ffn_norm(out))
        return out


class _CausalTemporalBlock(nn.Module):
    """Strictly causal Pre-LayerNorm temporal Transformer block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        *,
        ff_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model * ff_mult, self.d_model),
            nn.Dropout(self.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        bsz, t_len, _ = x.shape
        if bsz == 0 or t_len == 0:
            return x
        drop_p = self.dropout if self.training else 0.0
        xn = self.norm1(x)
        q, k, v = self.qkv(xn).chunk(3, dim=-1)
        q = q.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        att = _causal_sdpa(q, k, v, is_causal=True, dropout_p=drop_p)
        att = att.transpose(1, 2).contiguous().view(bsz, t_len, self.d_model)
        h = x + self.out_proj(att)
        return h + self.ffn(self.norm2(h))


class MasterCrossStockSOTA(_CausalAssetHistoryMixin, nn.Module):
    """MASTER: Market-Guided Stock Transformer (Li et al., AAAI 2024) in strict IEEE FP32.

    Architecture:
      1. Market-status gating over stock features using explicit ``market_ctx`` (or causal
         within-session cross-sectional market summary ``[mean(x_t), std(x_t)]`` when omitted).
      2. Linear input projection + sinusoidal temporal positional encoding.
      3. Intra-stock strictly causal temporal attention (``t' <= t``).
      4. Inter-stock cross-asset attention (``landmark`` ``O(N*M*D)`` default for ``N=4,213+`` or
         ``exact`` ``O(N^2*D)``).
      5. Market-status residual modulation + calibrated alpha & 9-quantile head.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        market_dim: int | None = None,
        d_model: int = 128,
        n_heads: int = 4,
        n_temporal_layers: int = 2,
        n_cross_layers: int = 1,
        cross_attn_mode: Literal["landmark", "exact"] = "landmark",
        n_landmarks: int = 32,
        gate_beta: float = 1.0,
        dropout: float = 0.1,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.explicit_market_dim = None if market_dim is None else int(market_dim)
        eff_mkt_dim = (
            int(market_dim)
            if (market_dim is not None and int(market_dim) > 0)
            else 2 * self.input_dim
        )
        self.market_dim = eff_mkt_dim
        self.d_model = int(d_model)
        self.max_seq_len = max(1, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))
        self.cross_attn_mode = cross_attn_mode

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.market_gate = MarketStatusGate(self.input_dim, self.market_dim, beta=gate_beta)
        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.temporal_blocks = nn.ModuleList(
            [
                _CausalTemporalBlock(self.d_model, n_heads=n_heads, ff_mult=2, dropout=dropout)
                for _ in range(max(1, int(n_temporal_layers)))
            ]
        )
        self.cross_blocks = nn.ModuleList(
            [
                InterStockCrossAttention(
                    self.d_model,
                    n_heads=n_heads,
                    mode=cross_attn_mode,
                    n_landmarks=n_landmarks,
                    market_dim=self.market_dim,
                    dropout=dropout,
                )
                for _ in range(max(1, int(n_cross_layers)))
            ]
        )
        self.market_out_gate = nn.Sequential(
            nn.LayerNorm(self.market_dim),
            nn.Linear(self.market_dim, self.d_model),
            nn.Sigmoid(),
        )
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def _prepare_market_ctx(
        self, x_seq: torch.Tensor, market_ctx: torch.Tensor | None
    ) -> torch.Tensor:
        t_len = x_seq.shape[0]
        if market_ctx is None:
            raw = _cross_sectional_summary(x_seq)  # [T, 2*F]
        else:
            m = _sanitize_fp32(market_ctx, dtype=x_seq.dtype)
            if m.ndim == 1:
                raw = m.unsqueeze(0).expand(t_len, -1)
            elif m.ndim == 2:
                raw = m
            elif m.ndim == 3:
                raw = m.mean(dim=1)
            else:
                raise ValueError(f"Unsupported market_ctx shape {tuple(m.shape)}")
        if raw.shape[-1] == self.market_dim:
            return raw
        if raw.shape[-1] > self.market_dim:
            return raw[..., : self.market_dim]
        pad = raw.new_zeros((raw.shape[0], self.market_dim - raw.shape[-1]))
        return torch.cat([raw, pad], dim=-1)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.input_proj.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)  # [1, N, F]
        elif x_clean.ndim == 3:
            x_seq = x_clean  # [T, N, F]
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        m_ctx = self._prepare_market_ctx(x_seq, market_ctx)  # [T, M]
        x_norm = self.in_norm(x_seq)
        x_gated = self.market_gate(x_norm, m_ctx)
        h = self.input_proj(x_gated)  # [T, N, D]

        # Intra-stock strictly causal temporal attention: transpose to [N, T, D]
        pos = _sinusoidal_positions(t_len, self.d_model, device=h.device, dtype=h.dtype)
        h_ntd = h.transpose(0, 1) + pos.unsqueeze(0)
        for t_blk in self.temporal_blocks:
            h_ntd = t_blk(h_ntd)
        h = h_ntd.transpose(0, 1)  # [T, N, D]

        # Inter-stock cross-asset attention at each session t independently (0 temporal leak!)
        for c_blk in self.cross_blocks:
            h = c_blk(h, market_ctx=m_ctx)

        # Market-guided output modulation
        m_mod = 0.5 + self.market_out_gate(m_ctx).unsqueeze(1)
        h = h * m_mod

        alpha, quantiles, conf = self.readout(h)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Canonical session-dict interface with causal ``asset_ids`` rolling history."""
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.input_proj.weight.device
        )
        seq_x, seq_ctx, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x, market_ctx=seq_ctx)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


# ---------------------------------------------------------------------------
# 2. CompactTransformerBaseline (Entregable 2 Reference)
# ---------------------------------------------------------------------------


class CompactTransformerBaseline(_CausalAssetHistoryMixin, nn.Module):
    """Regularized Pre-LayerNorm causal Compact Transformer baseline (Entregable 2 reference).

    Matches ``CompactPriceTransformer`` design philosophy (Pre-LN, GELU, sinusoidal positions,
    strict causal SDPA, strict FP32) while natively supporting both ``(N, F)`` and ``(T, N, F)``
    cross-sectional / sequence inputs without host syncs.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_mult: int = 2,
        dropout: float = 0.1,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.max_seq_len = max(1, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.blocks = nn.ModuleList(
            [
                _CausalTemporalBlock(
                    self.d_model, n_heads=n_heads, ff_mult=ff_mult, dropout=dropout
                )
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del market_ctx
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.input_proj.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)
        elif x_clean.ndim == 3:
            x_seq = x_clean
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        h = self.input_proj(self.in_norm(x_seq))  # [T, N, D]
        pos = _sinusoidal_positions(t_len, self.d_model, device=h.device, dtype=h.dtype)
        h_ntd = h.transpose(0, 1) + pos.unsqueeze(0)
        for blk in self.blocks:
            h_ntd = blk(h_ntd)
        h_out = h_ntd.transpose(0, 1)  # [T, N, D]

        alpha, quantiles, conf = self.readout(h_out)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(self, x: torch.Tensor, *, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.input_proj.weight.device
        )
        seq_x, _, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


# ---------------------------------------------------------------------------
# 3. RecurrentSeqBaseline (`RNN`, `LSTM`, `GRU` — Entregable 2 References)
# ---------------------------------------------------------------------------


class RecurrentSeqBaseline(_CausalAssetHistoryMixin, nn.Module):
    """Strictly causal RNN / LSTM / GRU sequence baseline (Entregable 2 references)."""

    def __init__(
        self,
        input_dim: int,
        *,
        cell_type: Literal["rnn", "lstm", "gru"] = "gru",
        d_model: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        ct = cell_type.strip().lower()
        if ct not in ("rnn", "lstm", "gru"):
            raise ValueError(f"cell_type must be 'rnn', 'lstm', or 'gru', got {cell_type!r}")
        self.input_dim = int(input_dim)
        self.cell_type = ct
        self.d_model = int(d_model)
        self.n_layers = max(1, int(n_layers))
        self.max_seq_len = max(1, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        rnn_drop = float(dropout) if self.n_layers > 1 else 0.0
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[ct]
        self.rnn = rnn_cls(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=self.n_layers,
            batch_first=True,
            dropout=rnn_drop,
            bidirectional=False,
        )
        self.post_drop = nn.Dropout(float(dropout))
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del market_ctx
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.input_proj.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)
        elif x_clean.ndim == 3:
            x_seq = x_clean
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        h_in = F.gelu(self.input_proj(self.in_norm(x_seq)))  # [T, N, D]
        # Unidirectional RNN over [N, T, D] -> step t depends strictly on <= t!
        rnn_out, _ = self.rnn(h_in.transpose(0, 1))
        h_out = h_in + self.post_drop(rnn_out.transpose(0, 1))
        alpha, quantiles, conf = self.readout(h_out)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(self, x: torch.Tensor, *, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.input_proj.weight.device
        )
        seq_x, _, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


# ---------------------------------------------------------------------------
# 4. DLinearCrossSectionBaseline (Strictly Causal Trend/Seasonal Decomposition)
# ---------------------------------------------------------------------------


class DLinearCrossSectionBaseline(_CausalAssetHistoryMixin, nn.Module):
    """Strictly causal DLinear trend/seasonal decomposition baseline for ``(N, F)`` & ``(T, N, F)``.

    Unlike centered moving-average DLinear (which is only valid on pre-sliced past windows), this
    baseline performs **strictly causal left-padded trailing decomposition** along ``T`` so
    ``trend[t]`` and ``seasonal[t]`` depend EXCLUSIVELY on ``x[:t + 1]`` (``0.00e+00`` future leak),
    followed by learned causal temporal FIR filters (``Conv1d`` left-padded) and cross-feature
    trend/seasonal projection heads. Every registered parameter participates live in ``forward``.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        kernel_size: int = 5,
        d_model: int = 64,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.kernel_size = max(1, int(kernel_size))
        self.d_model = int(d_model)
        self.max_seq_len = max(2, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))

        self.in_norm = nn.LayerNorm(self.input_dim)
        # Depthwise strictly causal temporal filters (left-padded by kernel_size - 1)
        self.trend_temporal = nn.Conv1d(
            self.input_dim,
            self.input_dim,
            kernel_size=self.kernel_size,
            groups=self.input_dim,
            bias=True,
        )
        self.seasonal_temporal = nn.Conv1d(
            self.input_dim,
            self.input_dim,
            kernel_size=self.kernel_size,
            groups=self.input_dim,
            bias=True,
        )
        self.trend_proj = nn.Linear(self.input_dim, self.d_model)
        self.seasonal_proj = nn.Linear(self.input_dim, self.d_model)
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def causal_decompose(self, x_ntf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal trailing moving average over ``[N, T, F]`` -> ``(seasonal, trend)``."""
        x_nft = x_ntf.transpose(1, 2)  # [N, F, T]
        pad_left = self.kernel_size - 1
        if pad_left > 0:
            left_edge = x_nft[:, :, :1].expand(-1, -1, pad_left)
            padded = torch.cat([left_edge, x_nft], dim=-1)
        else:
            padded = x_nft
        trend_nft = F.avg_pool1d(padded, kernel_size=self.kernel_size, stride=1)
        trend = trend_nft.transpose(1, 2)
        seasonal = x_ntf - trend
        return seasonal, trend

    def _causal_depthwise_conv(self, conv: nn.Conv1d, x_ntf: torch.Tensor) -> torch.Tensor:
        x_nft = x_ntf.transpose(1, 2)
        pad_left = self.kernel_size - 1
        if pad_left > 0:
            left_edge = x_nft[:, :, :1].expand(-1, -1, pad_left)
            x_nft = torch.cat([left_edge, x_nft], dim=-1)
        return conv(x_nft).transpose(1, 2)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del market_ctx
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.trend_proj.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)
        elif x_clean.ndim == 3:
            x_seq = x_clean
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        x_ntf = self.in_norm(x_seq).transpose(0, 1)  # [N, T, F]
        seasonal, trend = self.causal_decompose(x_ntf)
        trend_f = self._causal_depthwise_conv(self.trend_temporal, trend)
        seas_f = self._causal_depthwise_conv(self.seasonal_temporal, seasonal)
        h_ntd = self.trend_proj(trend_f) + self.seasonal_proj(seas_f)
        h_out = h_ntd.transpose(0, 1)  # [T, N, D]

        alpha, quantiles, conf = self.readout(h_out)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(self, x: torch.Tensor, *, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.trend_proj.weight.device
        )
        seq_x, _, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


# ---------------------------------------------------------------------------
# 4b. 2024-2026 External SOTA Rivals Beyond Entregable 2
#     (iTransformer, PatchTST, TimeMixer, MambaStock)
# ---------------------------------------------------------------------------


class _VariateAttnBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + FFN across variate tokens (Liu et al., ICLR 2024)."""

    def __init__(
        self, d_model: int, n_heads: int = 4, *, ff_mult: int = 2, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model * ff_mult, self.d_model),
            nn.Dropout(self.dropout),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, V, D]
        bsz, n_var, _ = h.shape
        if bsz == 0 or n_var == 0:
            return h
        drop_p = self.dropout if self.training else 0.0
        hn = self.norm1(h)
        q, k, v = self.qkv(hn).chunk(3, dim=-1)
        q = q.view(bsz, n_var, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, n_var, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, n_var, self.n_heads, self.head_dim).transpose(1, 2)
        att = _causal_sdpa(q, k, v, is_causal=False, dropout_p=drop_p)
        att = att.transpose(1, 2).contiguous().view(bsz, n_var, self.d_model)
        x = h + self.out_proj(att)
        return x + self.ffn(self.norm2(x))


class iTransformerSOTA(_CausalAssetHistoryMixin, nn.Module):
    """iTransformer (Liu et al., ICLR 2024, arXiv:2310.06625) in strict IEEE FP32.

    Inverts standard Transformer tokenization so each variate/feature group is embedded from its
    strictly causal trailing temporal window ``[t - L + 1 .. t]``, then runs multi-head
    self-attention + FFN strictly across variate tokens ``V`` (zero temporal leakage across ``T``,
    ``O(T * N * V^2 * D)`` bounded via ``max_variate_tokens`` so ``N=4,213+`` fits without OOM).
    """

    def __init__(
        self,
        input_dim: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        lookback_taps: int = 4,
        max_variate_tokens: int = 16,
        dropout: float = 0.1,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.lookback_taps = max(1, int(lookback_taps))
        self.n_variates = min(self.input_dim, max(4, int(max_variate_tokens)))
        self.max_seq_len = max(1, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.variate_group = (
            nn.Linear(self.input_dim, self.n_variates, bias=False)
            if self.input_dim != self.n_variates
            else None
        )
        # Inverted embedding: maps each variate's causal L-step temporal trajectory -> d_model
        self.inverted_embed = nn.Linear(self.lookback_taps, self.d_model)
        self.variate_pos = nn.Parameter(
            torch.randn(1, self.n_variates, self.d_model) / math.sqrt(self.d_model)
        )
        eff_heads = n_heads if (self.d_model % n_heads == 0) else 2
        self.blocks = nn.ModuleList(
            [
                _VariateAttnBlock(self.d_model, n_heads=eff_heads, ff_mult=2, dropout=dropout)
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.pool_scores = nn.Linear(self.d_model, 1)
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del market_ctx
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.inverted_embed.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)
        elif x_clean.ndim == 3:
            x_seq = x_clean
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        xn = self.in_norm(x_seq)  # [T, N, F]
        xv = self.variate_group(xn) if self.variate_group is not None else xn  # [T, N, V]
        # Build strictly causal trailing window [t - L + 1 .. t] per step t (replicate left edge)
        pad_l = self.lookback_taps - 1
        if pad_l > 0:
            xv_pad = torch.cat([xv[:1].expand(pad_l, -1, -1), xv], dim=0)
        else:
            xv_pad = xv
        # unfold dim=0 -> [T, N, V, L]
        win = xv_pad.unfold(dimension=0, size=self.lookback_taps, step=1)
        tokens = self.inverted_embed(win).reshape(t_len * n_assets, self.n_variates, self.d_model)
        tokens = tokens + self.variate_pos.to(device=tokens.device, dtype=tokens.dtype)
        for blk in self.blocks:
            tokens = blk(tokens)
        w_pool = F.softmax(self.pool_scores(tokens), dim=1)  # [T*N, V, 1]
        h_out = (tokens * w_pool).sum(dim=1).view(t_len, n_assets, self.d_model)

        alpha, quantiles, conf = self.readout(h_out)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(self, x: torch.Tensor, *, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.inverted_embed.weight.device
        )
        seq_x, _, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


class PatchTSTSOTA(_CausalAssetHistoryMixin, nn.Module):
    """Causal PatchTST (Nie et al., ICLR 2023, arXiv:2211.14730) in strict IEEE FP32.

    Tokenizes each asset's history via strictly causal left-padded multi-scale temporal patches
    (local patch length ``P`` + dilated subseries patch), then runs a causal Pre-LN Transformer
    encoder over patch tokens with zero future-bar leakage.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        patch_len: int = 4,
        dropout: float = 0.1,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.patch_len = max(2, int(patch_len))
        self.max_seq_len = max(1, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))

        self.in_norm = nn.LayerNorm(self.input_dim)
        d_mid = max(16, self.d_model // 2)
        self.pre_proj = nn.Linear(self.input_dim, d_mid)
        # Strictly causal subseries patch tokenizers (left-padded by P-1 and 2*(P-1))
        self.patch_local = nn.Conv1d(d_mid, self.d_model, kernel_size=self.patch_len, stride=1)
        self.patch_dilated = nn.Conv1d(
            d_mid, self.d_model, kernel_size=self.patch_len, stride=1, dilation=2
        )
        self.patch_gate = nn.Linear(self.d_model * 2, self.d_model)
        eff_heads = n_heads if (self.d_model % n_heads == 0) else 2
        self.blocks = nn.ModuleList(
            [
                _CausalTemporalBlock(self.d_model, n_heads=eff_heads, ff_mult=2, dropout=dropout)
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def _causal_conv1d(self, conv: nn.Conv1d, x_ndt: torch.Tensor, pad_left: int) -> torch.Tensor:
        if pad_left > 0:
            x_pad = torch.cat([x_ndt[:, :, :1].expand(-1, -1, pad_left), x_ndt], dim=-1)
        else:
            x_pad = x_ndt
        return conv(x_pad)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del market_ctx
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.pre_proj.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)
        elif x_clean.ndim == 3:
            x_seq = x_clean
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        h_mid = F.gelu(self.pre_proj(self.in_norm(x_seq)))  # [T, N, d_mid]
        h_ndt = h_mid.permute(1, 2, 0)  # [N, d_mid, T]
        p_loc = self._causal_conv1d(self.patch_local, h_ndt, self.patch_len - 1).transpose(1, 2)
        p_dil = self._causal_conv1d(self.patch_dilated, h_ndt, 2 * (self.patch_len - 1)).transpose(
            1, 2
        )
        gate = torch.sigmoid(self.patch_gate(torch.cat([p_loc, p_dil], dim=-1)))
        h_ntd = gate * p_loc + (1.0 - gate) * p_dil
        pos = _sinusoidal_positions(t_len, self.d_model, device=h_ntd.device, dtype=h_ntd.dtype)
        h_ntd = h_ntd + pos.unsqueeze(0)
        for blk in self.blocks:
            h_ntd = blk(h_ntd)
        h_out = h_ntd.transpose(0, 1)  # [T, N, D]

        alpha, quantiles, conf = self.readout(h_out)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(self, x: torch.Tensor, *, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.pre_proj.weight.device
        )
        seq_x, _, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


def _causal_avg_pool_ntd(x_ntd: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Strictly causal left-padded trailing moving average over ``[N, T, D]``."""
    k = max(1, int(kernel_size))
    if k == 1:
        return x_ntd
    x_ndt = x_ntd.transpose(1, 2)
    pad_l = k - 1
    x_pad = torch.cat([x_ndt[:, :, :1].expand(-1, -1, pad_l), x_ndt], dim=-1)
    return F.avg_pool1d(x_pad, kernel_size=k, stride=1).transpose(1, 2)


class _PastDecomposableMixingBlock(nn.Module):
    """TimeMixer PDM block: bottom-up fine->coarse seasonal + top-down coarse->fine trend."""

    def __init__(self, d_model: int, scales: tuple[int, ...], *, dropout: float = 0.0) -> None:
        super().__init__()
        self.scales = scales
        n_s = len(scales)
        self.seas_bu = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(n_s - 1)
            ]
        )
        self.trend_td = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(n_s - 1)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_s)])

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        n_s = len(xs)
        trends = [_causal_avg_pool_ntd(xs[m], max(2, self.scales[m])) for m in range(n_s)]
        seasons = [xs[m] - trends[m] for m in range(n_s)]

        # Fine-to-coarse bottom-up seasonal mixing
        for m in range(1, n_s):
            seasons[m] = seasons[m] + self.seas_bu[m - 1](seasons[m - 1])
        # Coarse-to-fine top-down trend mixing
        for m in range(n_s - 2, -1, -1):
            trends[m] = trends[m] + self.trend_td[m](trends[m + 1])

        return [self.norms[m](xs[m] + seasons[m] + trends[m]) for m in range(n_s)]


class TimeMixerSOTA(_CausalAssetHistoryMixin, nn.Module):
    """TimeMixer (Wang et al., ICLR 2024, arXiv:2405.14616) in strict IEEE FP32.

    Generates multi-scale strictly causal moving-average series (``scales=(1, 3, 5)``), mixes
    microscopic seasonal patterns bottom-up and macroscopic trends top-down in stacked PDM blocks,
    and ensembles multi-scale predictors via Future-Multipredictor-Mixing (FMM).
    """

    def __init__(
        self,
        input_dim: int,
        *,
        d_model: int = 128,
        n_layers: int = 2,
        scales: tuple[int, ...] = (1, 3, 5),
        dropout: float = 0.1,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        if len(scales) < 2:
            raise ValueError("TimeMixerSOTA requires at least 2 scales")
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.scales = tuple(int(s) for s in scales)
        self.max_seq_len = max(1, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.pdm_blocks = nn.ModuleList(
            [
                _PastDecomposableMixingBlock(self.d_model, self.scales, dropout=dropout)
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.fmm_projs = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in self.scales])
        self.fmm_logits = nn.Parameter(torch.zeros(len(self.scales), dtype=torch.float32))
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del market_ctx
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.input_proj.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)
        elif x_clean.ndim == 3:
            x_seq = x_clean
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        h0 = F.gelu(self.input_proj(self.in_norm(x_seq))).transpose(0, 1)  # [N, T, D]
        xs = [_causal_avg_pool_ntd(h0, sc) for sc in self.scales]
        for blk in self.pdm_blocks:
            xs = blk(xs)

        w_scale = F.softmax(self.fmm_logits.to(device=h0.device, dtype=h0.dtype), dim=0)
        h_mix = sum(w_scale[m] * self.fmm_projs[m](xs[m]) for m in range(len(self.scales)))
        assert isinstance(h_mix, torch.Tensor)
        h_out = h_mix.transpose(0, 1)  # [T, N, D]

        alpha, quantiles, conf = self.readout(h_out)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(self, x: torch.Tensor, *, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.input_proj.weight.device
        )
        seq_x, _, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


class _SelectiveSSMBlock(nn.Module):
    """Pure FP32 Selective State Space (S6 / Mamba) block with HiPPO diagonal decay & SiLU gate."""

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_inner = self.d_model * max(1, int(expand))
        self.d_state = max(4, int(d_state))
        self.d_conv = max(2, int(d_conv))

        self.norm = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=self.d_conv, groups=self.d_inner, bias=True
        )
        # Input-dependent selective projections: (delta_raw, B, C)
        self.x_proj = nn.Linear(self.d_inner, self.d_inner + 2 * self.d_state, bias=True)
        # HiPPO-inspired diagonal log-decay A = -exp(A_log)
        a_init = (
            torch.arange(1, self.d_state + 1, dtype=torch.float32)
            .unsqueeze(0)
            .expand(self.d_inner, -1)
        )
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D_skip = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_drop = nn.Dropout(float(dropout))
        self.out_proj = nn.Linear(self.d_inner, self.d_model)

    def forward(self, x_ntd: torch.Tensor) -> torch.Tensor:
        # x_ntd: [N, T, D]
        n_assets, t_len, _ = x_ntd.shape
        if n_assets == 0 or t_len == 0:
            return x_ntd
        xz = self.in_proj(self.norm(x_ntd))
        u_raw, z_gate = xz.chunk(2, dim=-1)  # [N, T, d_inner]

        # Strictly causal local depthwise conv (left-padded by d_conv - 1)
        u_ndt = u_raw.transpose(1, 2)
        pad_l = self.d_conv - 1
        u_pad = torch.cat([u_ndt[:, :, :1].expand(-1, -1, pad_l), u_ndt], dim=-1)
        u = F.silu(self.conv1d(u_pad).transpose(1, 2))  # [N, T, d_inner]

        # Selective input-dependent parameters (Delta_t, B_t, C_t)
        proj = self.x_proj(u)
        dt_raw, b_sel, c_sel = torch.split(proj, [self.d_inner, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(dt_raw).clamp(min=1e-4, max=2.0)  # [N, T, d_inner]
        a_neg = -torch.exp(self.A_log.to(device=u.device, dtype=u.dtype).clamp(min=-4.0, max=4.0))

        # Strictly causal ZOH selective recurrence across t = 0 .. T - 1
        h = u.new_zeros((n_assets, self.d_inner, self.d_state))
        ys: list[torch.Tensor] = []
        d_skip = self.D_skip.to(device=u.device, dtype=u.dtype)
        for t in range(t_len):
            dt_t = delta[:, t, :].unsqueeze(-1)  # [N, d_inner, 1]
            a_bar = torch.exp((dt_t * a_neg.unsqueeze(0)).clamp(min=-20.0, max=0.0))
            b_bar_u = (dt_t * u[:, t, :].unsqueeze(-1)) * b_sel[:, t, :].unsqueeze(1)
            h = a_bar * h + b_bar_u
            y_t = (h * c_sel[:, t, :].unsqueeze(1)).sum(dim=-1) + d_skip * u[:, t, :]
            ys.append(y_t)
        y_seq = torch.stack(ys, dim=1) * F.silu(z_gate)
        return x_ntd + self.out_proj(self.out_drop(y_seq))


class MambaStockSOTA(_CausalAssetHistoryMixin, nn.Module):
    """MambaStock / S-Mamba Selective SSM (Shi 2024, arXiv:2402.18959) in pure IEEE FP32.

    Stacks pure-PyTorch selective state-space (S6) blocks with HiPPO-inspired diagonal decay,
    causal local Conv1d, input-dependent ``(Delta_t, B_t, C_t)`` ZOH recurrence, and SiLU gating.
    Linear ``O(T * N * D * d_state)`` complexity handles ``N = 4,213+`` cleanly without OOM.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        d_model: int = 128,
        n_layers: int = 2,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        dropout: float = 0.1,
        max_seq_len: int = 16,
        n_horizons: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.max_seq_len = max(1, int(max_seq_len))
        self.n_horizons = max(1, int(n_horizons))

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.blocks = nn.ModuleList(
            [
                _SelectiveSSMBlock(
                    self.d_model,
                    d_state=d_state,
                    expand=expand,
                    d_conv=d_conv,
                    dropout=dropout,
                )
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.readout = _CalibratedAlphaReadout(self.d_model, n_horizons=self.n_horizons)

    def forward_full(
        self,
        x: torch.Tensor,
        *,
        market_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del market_ctx
        _assert_strict_fp32_no_autocast(x)
        x_clean = _sanitize_fp32(x, dtype=self.input_proj.weight.dtype)
        squeeze_t = x_clean.ndim == 2
        if squeeze_t:
            x_seq = x_clean.unsqueeze(0)
        elif x_clean.ndim == 3:
            x_seq = x_clean
        else:
            raise ValueError(f"Expected (N, F) or (T, N, F) tensor, got shape {tuple(x.shape)}")

        t_len, n_assets, _ = x_seq.shape
        if n_assets == 0:
            empty_shape = (0, self.n_horizons) if squeeze_t else (t_len, 0, self.n_horizons)
            empty_a = x_seq.new_zeros(empty_shape)
            empty_q = x_seq.new_zeros((0, 9) if squeeze_t else (t_len, 0, 9))
            empty_c = x_seq.new_zeros((0,) if squeeze_t else (t_len, 0))
            pred = empty_a.squeeze(-1) if self.n_horizons == 1 else empty_a
            return {"pred": pred, "quantiles": empty_q, "confidence": empty_c}

        h_ntd = F.silu(self.input_proj(self.in_norm(x_seq))).transpose(0, 1)  # [N, T, D]
        for blk in self.blocks:
            h_ntd = blk(h_ntd)
        h_out = h_ntd.transpose(0, 1)  # [T, N, D]

        alpha, quantiles, conf = self.readout(h_out)
        if squeeze_t:
            alpha = alpha[0]
            quantiles = quantiles[0]
            conf = conf[0]
        pred = alpha.squeeze(-1) if self.n_horizons == 1 else alpha
        return {"pred": pred, "quantiles": quantiles, "confidence": conf}

    def forward(self, x: torch.Tensor, *, market_ctx: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_full(x, market_ctx=market_ctx)["pred"]

    def forward_session(
        self,
        batch: Mapping[str, torch.Tensor],
        state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        x_curr, ctx_curr = extract_session_feature_tensors(
            batch, device=self.input_proj.weight.device
        )
        seq_x, _, new_state = self._step_streaming_buffer(
            x_curr,
            ctx_curr,
            asset_ids=batch.get("asset_ids"),
            state=state,
            max_window=self.max_seq_len,
        )
        out_seq = self.forward_full(seq_x)
        return (
            {
                "pred": out_seq["pred"][-1],
                "quantiles": out_seq["quantiles"][-1],
                "confidence": out_seq["confidence"][-1],
            },
            new_state,
        )


# ---------------------------------------------------------------------------
# 5. Tabular & Null Rivals (Zero, Ridge, LightGBM / XGBoost / HistGBR)
# ---------------------------------------------------------------------------


def _average_ranks_np(v: np.ndarray) -> np.ndarray:
    """Exact mid-rank (average rank) handling ties so Spearman Rank IC is row-order invariant."""
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    chg = np.empty(n + 1, dtype=bool)
    chg[0] = True
    chg[-1] = True
    if n > 1:
        chg[1:-1] = sv[1:] != sv[:-1]
    idx = np.nonzero(chg)[0]
    counts = np.diff(idx)
    avg_vals = 0.5 * (idx[:-1] + idx[1:] - 1).astype(np.float64)
    ranks_sorted = np.repeat(avg_vals, counts)
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks_sorted
    return out


def _rank_ic_np(pred: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(t)
    if int(ok.sum()) < 3:
        return 0.0
    p_ok, t_ok = p[ok], t[ok]
    if float(np.std(p_ok)) <= 1e-12 or float(np.std(t_ok)) <= 1e-12:
        return 0.0
    rp = _average_ranks_np(p_ok)
    rt = _average_ranks_np(t_ok)
    rp -= rp.mean()
    rt -= rt.mean()
    den = float(np.sqrt(np.sum(rp * rp) * np.sum(rt * rt)))
    return float(np.sum(rp * rt) / den) if den > 1e-12 else 0.0


def _session_mean_rank_ic(
    pred: np.ndarray, y: np.ndarray, bounds: Sequence[tuple[int, int]]
) -> float:
    ics = [_rank_ic_np(pred[lo:hi], y[lo:hi]) for lo, hi in bounds if (hi - lo) >= 5]
    return float(np.mean(ics)) if ics else 0.0


def _session_zscore_labels(y: np.ndarray, bounds: Sequence[tuple[int, int]]) -> np.ndarray:
    """Per-session z-scored labels matching ``qlib_lightgbm.session_labels`` / ``session_ridge``."""
    out = np.zeros_like(y, dtype=np.float64)
    for lo, hi in bounds:
        seg = np.asarray(y[lo:hi], dtype=np.float64)
        sd = float(np.std(seg))
        if sd > 1e-8:
            out[lo:hi] = np.clip((seg - float(np.mean(seg))) / sd, -5.0, 5.0)
    return out


class ZeroBaseline:
    """Exact null zero benchmark (Entregable 2 reference)."""

    name: str = "Zero"

    def fit(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"selected_hp": {}, "val_rank_ic": 0.0, "backend": "exact_zero"}

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.zeros((len(x),), dtype=np.float32)


class RidgeCrossSectionBaseline:
    """Cholesky Ridge baseline mirroring ``session_ridge.py``, tuned strictly on ``val`` RankIC."""

    name: str = "Ridge"

    def __init__(
        self,
        alphas: Sequence[float] = (1.0, 10.0, 100.0, 1000.0, 10000.0),
    ) -> None:
        self.alphas = tuple(float(a) for a in sorted(alphas))
        self.model: Any = None
        self.best_alpha: float | None = None
        self._col_mean: np.ndarray | None = None
        self._col_std: np.ndarray | None = None

    def _transform_train(self, x: np.ndarray) -> np.ndarray:
        xf = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self._col_mean = xf.mean(axis=0, keepdims=True)
        sd = xf.std(axis=0, keepdims=True)
        self._col_std = np.where(sd > 1e-6, sd, 1.0)
        return np.clip((xf - self._col_mean) / self._col_std, -8.0, 8.0)

    def _transform_eval(self, x: np.ndarray) -> np.ndarray:
        assert self._col_mean is not None and self._col_std is not None
        xf = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip((xf - self._col_mean) / self._col_std, -8.0, 8.0)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        train_bounds: Sequence[tuple[int, int]],
        x_val: np.ndarray,
        y_val: np.ndarray,
        val_bounds: Sequence[tuple[int, int]],
    ) -> dict[str, Any]:
        from sklearn.linear_model import Ridge

        x_tr = self._transform_train(x_train)
        y_tr = _session_zscore_labels(y_train, train_bounds)
        x_va = self._transform_eval(x_val)

        # Preserve raw target scale via train std so predictions sit in natural return units
        y_scale = max(float(np.std(y_train)), 1e-4)
        best_score = -1e9
        best_alpha = self.alphas[-1]
        best_model: Any = None
        grid_scores: list[dict[str, float]] = []

        for alpha in self.alphas:
            mdl = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
            mdl.fit(x_tr, y_tr)
            val_pred = mdl.predict(x_va) * y_scale
            val_ic = _session_mean_rank_ic(val_pred, y_val, val_bounds)
            grid_scores.append({"alpha": alpha, "val_rank_ic": val_ic})
            # Tie-break toward larger regularization alpha (matching session_ridge.py)
            if (val_ic > best_score + 1e-12) or (
                abs(val_ic - best_score) <= 1e-12 and alpha > best_alpha
            ):
                best_score = val_ic
                best_alpha = alpha
                best_model = mdl

        self.model = best_model
        self.best_alpha = best_alpha
        self._y_scale = y_scale
        return {
            "selected_hp": {"alpha": best_alpha},
            "val_rank_ic": best_score,
            "grid_scores": grid_scores,
            "backend": "sklearn_ridge_cholesky",
        }

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("RidgeCrossSectionBaseline must be fit before predict()")
        if len(x) == 0:
            return np.zeros((0,), dtype=np.float32)
        pred = self.model.predict(self._transform_eval(x)) * self._y_scale
        return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class BoostingCrossSectionBaseline:
    """Gradient-boosted trees rival (LightGBM -> XGBoost -> sklearn HistGBR), val-tuned."""

    def __init__(
        self,
        *,
        preferred_backend: Literal["auto", "lightgbm", "xgboost", "sklearn_hgb"] = "auto",
        seed: int = 42,
        max_rows_subsample: int = 250_000,
    ) -> None:
        self.preferred_backend = preferred_backend
        self.seed = int(seed)
        self.max_rows_subsample = int(max_rows_subsample)
        self.backend_used: str = ""
        self.model: Any = None
        self._y_scale: float = 1.0

    def _resolve_backend(self) -> str:
        order = (
            ("lightgbm", "xgboost", "sklearn_hgb")
            if self.preferred_backend == "auto"
            else (self.preferred_backend,)
        )
        for cand in order:
            if cand == "lightgbm":
                try:
                    import lightgbm  # noqa: F401

                    return "lightgbm"
                except ImportError:
                    continue
            if cand == "xgboost":
                try:
                    import xgboost  # noqa: F401

                    return "xgboost"
                except ImportError:
                    continue
            if cand == "sklearn_hgb":
                return "sklearn_hgb"
        raise RuntimeError(f"Requested boosting backend {self.preferred_backend!r} unavailable")

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        train_bounds: Sequence[tuple[int, int]],
        x_val: np.ndarray,
        y_val: np.ndarray,
        val_bounds: Sequence[tuple[int, int]],
        *,
        hp_grid: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        backend = self._resolve_backend()
        self.backend_used = backend

        x_tr = np.nan_to_num(np.asarray(x_train, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y_tr = _session_zscore_labels(y_train, train_bounds).astype(np.float32)
        x_va = np.nan_to_num(np.asarray(x_val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        # Deterministic chronological tail cap only if panel exceeds max_rows_subsample
        if len(x_tr) > self.max_rows_subsample:
            x_tr = x_tr[-self.max_rows_subsample :]
            y_tr = y_tr[-self.max_rows_subsample :]

        self._y_scale = max(float(np.std(y_train)), 1e-4)
        grid = (
            list(hp_grid)
            if hp_grid is not None
            else [
                {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 80, "l2_reg": 5.0},
                {"max_depth": 6, "learning_rate": 0.03, "n_estimators": 120, "l2_reg": 10.0},
            ]
        )

        best_score = -1e9
        best_hp: dict[str, Any] = dict(grid[0])
        best_model: Any = None
        grid_scores: list[dict[str, Any]] = []

        for hp in grid:
            md = int(hp.get("max_depth", 4))
            lr = float(hp.get("learning_rate", 0.05))
            n_est = int(hp.get("n_estimators", 80))
            l2 = float(hp.get("l2_reg", 5.0))
            if backend == "lightgbm":
                import lightgbm as lgb

                mdl = lgb.LGBMRegressor(
                    max_depth=md,
                    num_leaves=min(63, 2**md - 1),
                    learning_rate=lr,
                    n_estimators=n_est,
                    reg_lambda=l2,
                    random_state=self.seed,
                    n_jobs=2,
                    verbosity=-1,
                )
                mdl.fit(x_tr, y_tr)
            elif backend == "xgboost":
                import xgboost as xgb

                mdl = xgb.XGBRegressor(
                    max_depth=md,
                    learning_rate=lr,
                    n_estimators=n_est,
                    reg_lambda=l2,
                    tree_method="hist",
                    random_state=self.seed,
                    n_jobs=2,
                )
                mdl.fit(x_tr, y_tr)
            else:
                from sklearn.ensemble import HistGradientBoostingRegressor

                mdl = HistGradientBoostingRegressor(
                    max_depth=md,
                    learning_rate=lr,
                    max_iter=n_est,
                    l2_regularization=l2,
                    random_state=self.seed,
                    early_stopping=False,
                )
                mdl.fit(x_tr, y_tr)

            val_pred = np.asarray(mdl.predict(x_va), dtype=np.float64) * self._y_scale
            val_ic = _session_mean_rank_ic(val_pred, y_val, val_bounds)
            grid_scores.append({"hp": dict(hp), "val_rank_ic": val_ic})
            if val_ic > best_score:
                best_score = val_ic
                best_hp = dict(hp)
                best_model = mdl

        self.model = best_model
        return {
            "selected_hp": best_hp,
            "val_rank_ic": best_score,
            "grid_scores": grid_scores,
            "backend": backend,
        }

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("BoostingCrossSectionBaseline must be fit before predict()")
        if len(x) == 0:
            return np.zeros((0,), dtype=np.float32)
        xf = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        pred = np.asarray(self.model.predict(xf), dtype=np.float64) * self._y_scale
        return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Unified Feature Extraction, Huber+Rank Loss & Val-Tuned PyTorch Trainer
# ---------------------------------------------------------------------------


def extract_session_feature_tensors(
    session: Mapping[str, torch.Tensor],
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build strict-FP32 ``(X_asset [N, F], market_ctx [M])`` from a canonical session dict."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    mm_raw = session.get("modality_mask")
    mm_t = (
        mm_raw.to(device=dev, dtype=torch.float32)
        if isinstance(mm_raw, torch.Tensor) and mm_raw.ndim == 2
        else None
    )
    mod_idx_map = {"prices": 0, "fundamentals": 1, "news": 3, "charts": 4}
    parts: list[torch.Tensor] = []
    for key in ("prices", "fundamentals", "news", "charts", "physics_v4"):
        val = session.get(key)
        if isinstance(val, torch.Tensor) and val.ndim == 2:
            t_clean = _sanitize_fp32(val.to(device=dev, dtype=torch.float32))
            m_col = mod_idx_map.get(key)
            if mm_t is not None and m_col is not None and int(mm_t.shape[1]) > m_col:
                t_clean = torch.where(
                    mm_t[:, m_col : m_col + 1] > 0.5,
                    t_clean,
                    torch.zeros_like(t_clean),
                )
            parts.append(t_clean)
    if mm_t is not None:
        parts.append(mm_t)
    if not parts:
        raise ValueError("Session dictionary contains no valid 2D feature tensors")
    x_asset = torch.cat(parts, dim=-1)

    ctx_parts: list[torch.Tensor] = []
    for key in ("macro", "high_snr_context"):
        val = session.get(key)
        if isinstance(val, torch.Tensor):
            t_val = _sanitize_fp32(val.to(device=dev, dtype=torch.float32))
            pooled = (
                t_val.mean(dim=0) if t_val.ndim == 2 and t_val.shape[0] > 0 else t_val.reshape(-1)
            )
            ctx_parts.append(pooled)
    if ctx_parts:
        m_ctx = torch.cat(ctx_parts, dim=-1)
    else:
        m_ctx = (
            x_asset.mean(dim=0) if x_asset.shape[0] > 0 else x_asset.new_zeros((x_asset.shape[-1],))
        )
    return x_asset, m_ctx


def huber_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    huber_delta: float = 0.02,
    rank_weight: float = 0.35,
) -> torch.Tensor:
    """Strict-FP32 zero-sync composite Huber + cross-sectional correlation loss."""
    p = _sanitize_fp32(pred)
    y = _sanitize_fp32(target, dtype=p.dtype)
    if p.numel() == 0:
        return p.sum()
    huber = F.huber_loss(p, y, delta=float(huber_delta))
    if p.numel() < 3 or float(rank_weight) <= 0.0:
        return huber
    pc = p - p.mean()
    yc = y - y.mean()
    corr = (pc * yc).sum() / (
        torch.sqrt((pc * pc).sum() + 1e-10) * torch.sqrt((yc * yc).sum() + 1e-10)
    )
    return huber + float(rank_weight) * (1.0 - corr)


@dataclass(frozen=True)
class BaselineTrainConfig:
    """Fair, val-only hyperparameter & optimization config for PyTorch external baselines."""

    epochs: int = 6
    lr: float = 1e-3
    weight_decay: float = 1e-3
    grad_clip_norm: float = 1.0
    huber_delta: float = 0.02
    rank_weight: float = 0.35
    seed: int = 42


def build_external_baseline(
    model_name: str,
    *,
    input_dim: int,
    market_dim: int | None = None,
    d_model: int = 128,
    max_seq_len: int = 16,
    dropout: float = 0.1,
    cross_attn_mode: Literal["landmark", "exact"] = "landmark",
    n_landmarks: int = 32,
) -> nn.Module:
    """Factory for all Wave-11 PyTorch external SOTA & Entregable-2 competitive baselines."""
    key = model_name.strip().lower()
    if key in ("master", "master_crossstock", "master_cross_stock"):
        return MasterCrossStockSOTA(
            input_dim=input_dim,
            market_dim=market_dim,
            d_model=d_model,
            n_heads=4 if d_model % 4 == 0 else 2,
            n_temporal_layers=2,
            n_cross_layers=1,
            cross_attn_mode=cross_attn_mode,
            n_landmarks=n_landmarks,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    if key in ("compacttransformer", "compact_transformer", "transformer"):
        return CompactTransformerBaseline(
            input_dim=input_dim,
            d_model=d_model,
            n_heads=4 if d_model % 4 == 0 else 2,
            n_layers=2,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    if key in ("rnn", "lstm", "gru"):
        return RecurrentSeqBaseline(
            input_dim=input_dim,
            cell_type=key,  # type: ignore[arg-type]
            d_model=d_model,
            n_layers=2,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    if key in ("dlinear", "dlinear_cs"):
        return DLinearCrossSectionBaseline(
            input_dim=input_dim,
            kernel_size=min(5, max(2, max_seq_len)),
            d_model=min(d_model, 64),
            max_seq_len=max_seq_len,
        )
    if key in ("itransformer", "itransformer_sota"):
        return iTransformerSOTA(
            input_dim=input_dim,
            d_model=min(d_model, 64),
            n_heads=4 if min(d_model, 64) % 4 == 0 else 2,
            n_layers=2,
            lookback_taps=min(4, max(1, max_seq_len)),
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    if key in ("patchtst", "patchtst_sota"):
        return PatchTSTSOTA(
            input_dim=input_dim,
            d_model=d_model,
            n_heads=4 if d_model % 4 == 0 else 2,
            n_layers=2,
            patch_len=min(4, max(2, max_seq_len)),
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    if key in ("timemixer", "timemixer_sota"):
        return TimeMixerSOTA(
            input_dim=input_dim,
            d_model=d_model,
            n_layers=2,
            scales=(1, 3, 5),
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    if key in ("mambastock", "mamba_stock", "s_mamba", "smamba"):
        return MambaStockSOTA(
            input_dim=input_dim,
            d_model=d_model,
            n_layers=2,
            d_state=16,
            expand=2,
            d_conv=4,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    raise ValueError(f"Unknown PyTorch baseline model_name={model_name!r}")


def _collect_split_emissions(
    model: nn.Module,
    sessions: Sequence[Mapping[str, torch.Tensor]],
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run strictly causal streaming inference over a split and return canonical arrays."""
    model.eval()
    state = model.init_stream_state() if hasattr(model, "init_stream_state") else None
    preds, ys, qs, vols, advs, exps, aids, days, confs = [], [], [], [], [], [], [], [], []
    bounds: list[tuple[int, int]] = []
    cursor = 0
    with torch.no_grad():
        for sess in sessions:
            out, state = model.forward_session(sess, state=state)
            p_np = out["pred"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            q_np = out["quantiles"].detach().cpu().numpy().astype(np.float32)
            c_np = out["confidence"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            n = len(p_np)
            y_t = sess["target_returns"]
            y_np = (y_t[:, 0] if y_t.ndim == 2 else y_t).detach().cpu().numpy().astype(np.float32)
            vol_np = sess["realized_vol"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            adv_np = sess["adv_usd"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            exp_np = sess["exposures"].detach().cpu().numpy().astype(np.float32)
            aid_np = sess["asset_ids"].detach().cpu().numpy().astype(np.int64).reshape(-1)
            day_i = int(sess["day_int"].item())
            day_np = np.full((n,), day_i, dtype=np.int64)

            preds.append(np.nan_to_num(p_np, nan=0.0, posinf=0.0, neginf=0.0))
            ys.append(np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0))
            qs.append(np.nan_to_num(q_np, nan=0.0, posinf=0.0, neginf=0.0))
            vols.append(vol_np)
            advs.append(adv_np)
            exps.append(exp_np)
            aids.append(aid_np)
            days.append(day_np)
            confs.append(np.nan_to_num(c_np, nan=0.5, posinf=0.5, neginf=0.5))
            bounds.append((cursor, cursor + n))
            cursor += n

    return {
        "pred": np.concatenate(preds, axis=0),
        "y": np.concatenate(ys, axis=0),
        "q": np.concatenate(qs, axis=0),
        "vol": np.concatenate(vols, axis=0),
        "adv": np.concatenate(advs, axis=0),
        "exp": np.concatenate(exps, axis=0),
        "aid": np.concatenate(aids, axis=0),
        "day": np.concatenate(days, axis=0),
        "bounds": np.asarray(bounds, dtype=np.int64),
        "conf": np.concatenate(confs, axis=0),
    }


def train_pytorch_baseline_on_splits(
    model_name: str,
    splits: Mapping[str, Any],
    *,
    device: torch.device | str = "cpu",
    d_model: int = 128,
    max_seq_len: int = 8,
    train_cfg: BaselineTrainConfig | None = None,
    lr_grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Train a PyTorch external baseline strictly in IEEE FP32 with val-only HP selection."""
    cfg = BaselineTrainConfig() if train_cfg is None else train_cfg
    dev = torch.device(device)
    train_s = splits["train"]
    val_s = splits["val"]
    cal_s = splits["cal"]
    eval_s = splits["eval"]

    x0, m0 = extract_session_feature_tensors(train_s[0], device=dev)
    in_dim = int(x0.shape[-1])
    mkt_dim = int(m0.shape[-1])

    candidates_lr = tuple(lr_grid) if lr_grid is not None else (cfg.lr,)
    best_val_ic = -1e9
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_meta: dict[str, Any] = {}
    best_model: nn.Module | None = None

    for cand_idx, lr_val in enumerate(candidates_lr):
        torch.manual_seed(cfg.seed + cand_idx)
        model = build_external_baseline(
            model_name,
            input_dim=in_dim,
            market_dim=mkt_dim,
            d_model=d_model,
            max_seq_len=max_seq_len,
        ).to(device=dev, dtype=torch.float32)

        opt = torch.optim.AdamW(
            model.parameters(), lr=float(lr_val), weight_decay=float(cfg.weight_decay)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(cfg.epochs)), eta_min=float(lr_val) * 0.1
        )
        cand_best_ic = -1e9
        cand_best_ep = 1
        cand_best_sd = copy.deepcopy(model.state_dict())

        for ep in range(1, max(1, int(cfg.epochs)) + 1):
            model.train()
            state = model.init_stream_state() if hasattr(model, "init_stream_state") else None
            for sess in train_s:
                opt.zero_grad(set_to_none=True)
                out, state = model.forward_session(sess, state=state)
                y_t = sess["target_returns"].to(device=dev, dtype=torch.float32)
                y1 = y_t[:, 0] if y_t.ndim == 2 else y_t
                loss = huber_rank_loss(
                    out["pred"],
                    y1,
                    huber_delta=cfg.huber_delta,
                    rank_weight=cfg.rank_weight,
                )
                q_pred = out.get("quantiles")
                if (
                    isinstance(q_pred, torch.Tensor)
                    and q_pred.ndim == 2
                    and int(q_pred.shape[1]) == len(QUANTILE_LEVELS_9)
                ):
                    ok_q = torch.isfinite(y1) & torch.isfinite(q_pred).all(dim=-1)
                    if bool(ok_q.any()):
                        taus = torch.tensor(
                            QUANTILE_LEVELS_9, device=dev, dtype=torch.float32
                        ).unsqueeze(0)
                        diff_q = y1[ok_q].unsqueeze(-1) - q_pred[ok_q]
                        pinball = torch.maximum(taus * diff_q, (taus - 1.0) * diff_q).mean()
                        loss = loss + 0.25 * pinball
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(cfg.grad_clip_norm)
                )
                opt.step()
            sched.step()

            val_arr = _collect_split_emissions(model, val_s, device=dev)
            val_bounds = [(int(r[0]), int(r[1])) for r in val_arr["bounds"]]
            val_ic = _session_mean_rank_ic(val_arr["pred"], val_arr["y"], val_bounds)
            if val_ic > cand_best_ic:
                cand_best_ic = val_ic
                cand_best_ep = ep
                cand_best_sd = copy.deepcopy(model.state_dict())

        if cand_best_ic > best_val_ic or best_state_dict is None:
            best_val_ic = cand_best_ic
            best_state_dict = cand_best_sd
            best_model = model
            best_meta = {
                "selected_lr": float(lr_val),
                "best_val_epoch": int(cand_best_ep),
                "val_rank_ic": float(cand_best_ic),
                "param_count": int(sum(p.numel() for p in model.parameters())),
            }

    assert best_model is not None and best_state_dict is not None
    best_model.load_state_dict(best_state_dict)
    cal_arr = _collect_split_emissions(best_model, cal_s, device=dev)
    ev_arr = _collect_split_emissions(best_model, eval_s, device=dev)
    return {
        "model": best_model,
        "cal_arr": cal_arr,
        "ev_arr": ev_arr,
        **best_meta,
    }


__all__ = [
    "BaselineTrainConfig",
    "BoostingCrossSectionBaseline",
    "CompactTransformerBaseline",
    "DLinearCrossSectionBaseline",
    "InterStockCrossAttention",
    "MambaStockSOTA",
    "MarketStatusGate",
    "MasterCrossStockSOTA",
    "PatchTSTSOTA",
    "QUANTILE_LEVELS_9",
    "RecurrentSeqBaseline",
    "RidgeCrossSectionBaseline",
    "TimeMixerSOTA",
    "ZeroBaseline",
    "build_external_baseline",
    "extract_session_feature_tensors",
    "huber_rank_loss",
    "iTransformerSOTA",
    "train_pytorch_baseline_on_splits",
]

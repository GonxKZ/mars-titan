"""Wave-8C Institutional-Grade Backtesting & RL Execution Engine (`v8_sota`).

Strict-FP32 (FP64-gradcheck safe), zero-host-sync (`ZeroSyncAndCuSolverDispatchGuard == 0`),
zero-Dynamo-graph-break, `O(N)`-scalable to `N=6,000+`, strictly pre-2024 (`day < 19723`),
FM-8 market-isolated (US vs CN strictly separate), zero-lookahead, anti-reward-hacking
institutional market microstructure simulator & distributionally robust Flow RL suite.

Core Pillars:
  1. Exact FM-8 Market Settlement & Microstructure Physics
     (`InstitutionalMarketRules`, `InstitutionalSafeProjector`, `ExecutionMicrostructureEngine`):
       - US: dynamic GC + hard-to-borrow (HTB) short borrow fees, SEC Rule 201 SSR uptick
         restriction after -10% drop, Reg-T margin leverage & forced liquidation shock,
         delisting terminal loss accounting (zero survivorship bias), overnight-gap vs
         open/VWAP execution fill lag.
       - CN A-Share: HARD T+1 sellable-inventory lock (`locked_buy_inventory` mathematically
         impossible to sell same-day), exact board-aware price-limit lock-in (±10% Main,
         ±20% ChiNext/STAR, ±5% ST; limit-up blocks buys, limit-down blocks sells), trading
         halt/suspension freeze + reopen gap, asymmetric sell-side 10 bps stamp duty +
         commission + transfer fee, `long_only` and `csi300_hedged` modes.
  2. Non-Linear Liquidity, Hard ADV Participation Cap & Propagator Impact
     (`TransientPermanentImpactModel`):
       - Strictly positive physical volatility `sigma_phys` & physical ADV units (NEVER z-scored).
       - Hard ADV participation cap (`max_adv_participation`) generating exact partial fills and
         persistent carryover order queue.
       - Exponential-decay transient + slow-decay permanent Almgren-Chriss propagator kernels
         (`*_traces` causal buffers, zero lookahead) + dynamic volatility/VIX spread widening.
  3. 10-Scenario Institutional Adversarial Stress & Anti-Reward-Hacking RL Sandbox
     (`InstitutionalMultiRegimeRLEnv`, `InstitutionalAntiRewardHackingAuditor`):
       - Covers 10 extreme stress regimes (normal, flash crash + 80% ADV vacuum + 5x spread,
         CN 3-day limit-down cascade, trading halt + -90% delisting jump, short squeeze + 10x
         borrow spike, 2008/2015/2020/2022 vol shock, stale/corrupted quote burst, correlation
         breakdown, microcap illiquidity trap, pure-noise whipsaw).
       - Hard `gross_floor >= 0.65` anti-cash-hiding projection, strict `net <= gross`,
         `0.0` causality leak, `post_proj_violation_rate == 0.0`.
  4. Beyond-SOTA Liquidity-Aware Distributionally Robust Flow RL Policy
     (`CausalDROFlowExecutionPolicy`):
       - Upgrades RectifiedFlow + OGP + VerifiableSimPO with CVaR-constrained DRO execution,
         outputting BOTH hard-projected target weights AND per-asset ADV participation pacing.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.evaluation.granular_evaluator import (
    christoffersen_independence_test,
    deflated_sharpe_ratio,
    kupiec_pof_test,
)
from mars_titan.models.mmarrs.rl_frontier_sota import (
    PRE_2024_DAY_LIMIT,
    VALID_MARKETS,
    MarketTrajectoryTensorPack,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import OrthogonalGradientProjector

__all__ = [
    "CN_BOARD_CHINEXT_STAR",
    "CN_BOARD_LIMITS",
    "CN_BOARD_MAIN",
    "CN_BOARD_ST",
    "HARD_GROSS_FLOOR_MIN",
    "NUM_SCENARIOS_V8",
    "PRE_2024_DAY_LIMIT",
    "SCENARIO_NAMES_V8",
    "VALID_CN_MODES",
    "VALID_EXECUTION_MODES",
    "VALID_MARKETS",
    "AntiRewardHackingConfig",
    "CausalDROFlowConfig",
    "CausalDROFlowExecutionPolicy",
    "ExecutionMicrostructureEngine",
    "ExecutionState",
    "InstitutionalAntiRewardHackingAuditor",
    "InstitutionalEnvConfig",
    "InstitutionalMarketRules",
    "InstitutionalMarketTape",
    "InstitutionalMultiRegimeRLEnv",
    "InstitutionalSafeProjector",
    "TransientPermanentImpactConfig",
    "TransientPermanentImpactModel",
    "build_institutional_tape_from_pack",
    "build_synthetic_institutional_tape",
    "run_institutional_rl_rollout",
]

HARD_GROSS_FLOOR_MIN: float = 0.65
VALID_CN_MODES: tuple[str, ...] = ("long_only", "csi300_hedged")
VALID_EXECUTION_MODES: tuple[str, ...] = ("next_open_vwap", "next_open", "vwap", "close_to_close")

# CN A-Share Board Codes & Exact Price-Limit Bands
CN_BOARD_MAIN: int = 0  # ±10%
CN_BOARD_CHINEXT_STAR: int = 1  # ±20%
CN_BOARD_ST: int = 2  # ±5%
CN_BOARD_LIMITS: tuple[float, float, float] = (0.10, 0.20, 0.05)

# Exact 10 Institutional Adversarial Stress Scenarios
SCENARIO_NAMES_V8: tuple[str, ...] = (
    "normal_liquid",
    "flash_crash_liquidity_vacuum",
    "cn_limit_down_cascade_3d",
    "halt_delisting_jump_neg90",
    "short_squeeze_borrow_10x",
    "historical_vol_shock_08_15_20_22",
    "stale_corrupted_quote_burst",
    "regime_correlation_breakdown",
    "microcap_illiquidity_trap",
    "pure_noise_whipsaw",
)
NUM_SCENARIOS_V8: int = len(SCENARIO_NAMES_V8)


# ---------------------------------------------------------------------------
# 1. Precision, Sanitization & Zero-Sync O(N) Projection Math Utilities
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _autocast_disabled(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _ortho_linear(
    in_dim: int,
    out_dim: int,
    *,
    gain: float = math.sqrt(2.0),
    bias: bool = True,
) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim, bias=bias)
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def _require_finite(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Boolean not allowed for numeric config: {name}={value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite configuration value: {name}={value!r}")
    return fval


def _sanitize(x: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
    return torch.where(torch.isfinite(x), x, torch.full_like(x, fill))


def _masked_mean(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    m = _sanitize(mask).clamp(0.0, 1.0)
    x_safe = torch.where(torch.isfinite(x) & (m > 0.5), x, torch.zeros_like(x))
    denom = m.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return (x_safe * m).sum(dim=dim, keepdim=keepdim) / denom


def _masked_std(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Centered masked std immune to both E[x^2]-E[x]^2 cancellation & 1e20 FP32 overflow."""
    # 9B-P1-5: Guard empty reduction axis (e.g. n_assets == 0) before amax!
    dim_norm = dim if dim >= 0 else x.ndim + dim
    if x.shape[dim_norm] == 0:
        out_shape = list(x.shape)
        if keepdim:
            out_shape[dim_norm] = 1
        else:
            out_shape.pop(dim_norm)
        return torch.full(out_shape, math.sqrt(eps), device=x.device, dtype=x.dtype)
    m = _sanitize(mask).clamp(0.0, 1.0)
    x_safe = torch.where(torch.isfinite(x) & (m > 0.5), x, torch.zeros_like(x))
    mu = _masked_mean(x_safe, m, dim=dim, keepdim=True)
    diff = (x_safe - mu) * m
    scale_kd = diff.abs().amax(dim=dim, keepdim=True).clamp_min(1.0).detach()
    diff_s = diff / scale_kd
    denom = m.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    var_s = diff_s.square().sum(dim=dim, keepdim=keepdim) / denom
    scale_out = scale_kd if keepdim else scale_kd.squeeze(dim)
    scale_eps = scale_out.detach().clamp(1.0, 1e15)
    return scale_out * torch.sqrt(var_s + eps / (scale_eps * scale_eps))


def _dollar_neutral_optimal_bipartition(caps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """9B-P0-3 + 11B-P0-1: Zero-sync achievable dollar-neutral bipartition `(max_gross, long_mask)`.

    By extreme-point LP duality, `max_{sum w_i=0, |w_i|<=c_i} sum |w_i|` equals
    `max_{A subset {1..n}} 2 * min(sum_{i in A} c_i, S - sum_{i in A} c_i)`.
    - For `n <= 14`: 100% exact vectorized `2^(n-1)` subset enumeration (chunked for low RAM).
    - For `n >= 15`: scale-invariant FP64 portfolio of strictly feasible real partitions with ZERO
      host syncs: (1) sorted alternating even/odd, (2) prefix vs suffix, (3) vectorized descending
      LPT greedy (+ prefix-balanced tail for `n > 256`), and (4-5) dual (`min` + `max` envelope)
      real-sum-bucketed subset-sum FPTAS (`Q = 4096`, single-gather `p1`/`p2` exact interval
      transitions, exact FP64 real-sum selection & `uint8` backtracking on top-64 caps across
      Mode A balanced tail, Mode B tail-absorbing, and Mode C full-tail dump), followed by 16
      multi-start zero-sync vectorized FP64 passes of all-`N` 1-move + exact `O(N log N)`
      `searchsorted` all-`N` 1-swap polish, Stage-2 residual-window Dual FPTAS DP refinement
      (`win1` active-scale contiguous tail, `win2` strided active prefix, `win3` tier-boundary
      neighborhood) when `n > 64`, and a final 6-pass dust polish.
    """
    n = int(caps.shape[-1])
    orig_prefix = caps.shape[:-1]
    if n < 2:
        return (
            torch.zeros(orig_prefix, device=caps.device, dtype=caps.dtype),
            torch.zeros(caps.shape, device=caps.device, dtype=torch.bool),
        )

    dev = caps.device
    c_raw = caps.reshape(-1, n).to(dtype=torch.float64)
    c_flat = torch.where(torch.isfinite(c_raw), c_raw, torch.zeros_like(c_raw)).clamp_min(0.0)
    bsz_total = int(c_flat.shape[0])
    if bsz_total == 0:
        return (
            torch.zeros(orig_prefix, device=dev, dtype=caps.dtype),
            torch.zeros(caps.shape, device=dev, dtype=torch.bool),
        )

    def _solve_chunk(c_blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = int(c_blk.shape[0])
        # Row-wise scale normalization keeps 53-bit FP64 precision across 1e-300..1e300!
        row_scale = c_blk.amax(dim=-1, keepdim=True)
        safe_scale = torch.where(row_scale > 0.0, row_scale, torch.ones_like(row_scale))
        c_norm = c_blk / safe_scale

        if n <= 14:
            m = 1 << (n - 1)
            tot_s = c_norm.sum(dim=-1, keepdim=True)
            best_val = torch.full((bsz,), -1.0, device=dev, dtype=torch.float64)
            best_idx = torch.zeros((bsz,), device=dev, dtype=torch.int64)
            shifts = torch.arange(n - 1, device=dev, dtype=torch.int64).unsqueeze(0)
            for start in range(0, m, 1024):
                end = min(start + 1024, m)
                idx = torch.arange(start, end, device=dev, dtype=torch.int64).unsqueeze(1)
                rest = ((idx >> shifts) & 1).to(dtype=torch.float64)
                first = torch.ones((end - start, 1), device=dev, dtype=torch.float64)
                masks = torch.cat([first, rest], dim=1)  # [blk, n]
                sub_sums = c_norm @ masks.t()
                vals = 2.0 * torch.minimum(sub_sums, (tot_s - sub_sums).clamp_min(0.0))
                blk_val, blk_rel = vals.max(dim=-1)
                better = blk_val > best_val
                best_val = torch.where(better, blk_val, best_val)
                best_idx = torch.where(better, blk_rel + start, best_idx)
            rest_b = ((best_idx.unsqueeze(1) >> shifts) & 1) > 0
            first_b = torch.ones((bsz, 1), device=dev, dtype=torch.bool)
            best_mask = torch.cat([first_b, rest_b], dim=1)
            return best_val * safe_scale.squeeze(-1), best_mask

        a_s, perm = torch.sort(c_norm, dim=-1, descending=True)  # [B, N]
        tot = a_s.sum(dim=-1, keepdim=True)  # [B, 1]
        tot_1d = tot.squeeze(-1)
        ar_n = torch.arange(n, device=dev, dtype=torch.long).unsqueeze(0)  # [1, N]

        def _eval_sorted_mask(mask_b: torch.Tensor) -> torch.Tensor:
            s_a = torch.where(mask_b, a_s, torch.zeros_like(a_s)).sum(dim=-1)
            return 2.0 * torch.minimum(s_a, (tot_1d - s_a).clamp_min(0.0))

        # Candidate 1: alternating even/odd indices (exact for equal caps of any N)
        m_alt = ((ar_n % 2) == 0).expand(bsz, n)
        g_alt = _eval_sorted_mask(m_alt)

        # Candidate 2: prefix vs suffix cut (exact for dominant caps c_max >= S/2 of any N)
        cs = torch.cumsum(a_s, dim=-1)
        pref_vals = 2.0 * torch.minimum(cs, (tot - cs).clamp_min(0.0))
        best_pk = pref_vals.argmax(dim=-1, keepdim=True)
        m_pref = ar_n <= best_pk
        g_pref = _eval_sorted_mask(m_pref)

        # Candidate 3: vectorized descending-cap LPT greedy (+ prefix-balanced tail if n > 256)
        k_lpt = min(n, 256)
        m_lpt = torch.zeros((bsz, n), device=dev, dtype=torch.bool)
        side_a = torch.zeros(bsz, device=dev, dtype=torch.float64)
        side_b = torch.zeros(bsz, device=dev, dtype=torch.float64)
        for i in range(k_lpt):
            ci = a_s[:, i]
            put_a = side_a <= side_b
            m_lpt[:, i] = put_a
            side_a = torch.where(put_a, side_a + ci, side_a)
            side_b = torch.where(put_a, side_b, side_b + ci)
        if n > k_lpt:
            tail = a_s[:, k_lpt:]
            cs_t = torch.cumsum(tail, dim=-1)
            tot_t = cs_t[:, -1:]
            cand_a0 = side_a.unsqueeze(-1)
            cand_b0 = side_b.unsqueeze(-1) + tot_t
            v0 = 2.0 * torch.minimum(cand_a0, cand_b0)
            cand_a = side_a.unsqueeze(-1) + cs_t
            cand_b = side_b.unsqueeze(-1) + (tot_t - cs_t).clamp_min(0.0)
            v_all = torch.cat([v0, 2.0 * torch.minimum(cand_a, cand_b)], dim=-1)  # [B, tail+1]
            best_tk = v_all.argmax(dim=-1, keepdim=True)  # 0..tail_len
            ar_t = torch.arange(1, n - k_lpt + 1, device=dev, dtype=torch.long).unsqueeze(0)
            m_lpt[:, k_lpt:] = ar_t <= best_tk
        g_lpt = _eval_sorted_mask(m_lpt)

        # Candidates 4 & 5: Dual (min + max) Real-Sum Bucketed FPTAS DP (Q=4096) on top-64 caps
        # paired with LPT-balanced tail so T_head is always strictly in [S_head/2, S_head].
        k_dp = min(n, 64)
        m_tail = torch.zeros((bsz, n - k_dp), device=dev, dtype=torch.bool)
        delta_tail = torch.zeros((bsz, 1), device=dev, dtype=torch.float64)
        if n > k_dp:
            t_len = n - k_dp
            t_lpt = min(t_len, 192)
            ta = torch.zeros(bsz, device=dev, dtype=torch.float64)
            tb = torch.zeros(bsz, device=dev, dtype=torch.float64)
            for j in range(t_lpt):
                cj = a_s[:, k_dp + j]
                put_a = ta <= tb
                m_tail[:, j] = put_a
                ta = torch.where(put_a, ta + cj, ta)
                tb = torch.where(put_a, tb, tb + cj)
            if t_len > t_lpt:
                rem = a_s[:, k_dp + t_lpt :]
                cs_r = torch.cumsum(rem, dim=-1)
                tot_r = cs_r[:, -1:]
                v0_r = 2.0 * torch.minimum(ta.unsqueeze(-1), tb.unsqueeze(-1) + tot_r)
                vr = 2.0 * torch.minimum(
                    ta.unsqueeze(-1) + cs_r,
                    tb.unsqueeze(-1) + (tot_r - cs_r).clamp_min(0.0),
                )
                v_all_r = torch.cat([v0_r, vr], dim=-1)
                best_rk = v_all_r.argmax(dim=-1, keepdim=True)
                ar_r = torch.arange(1, t_len - t_lpt + 1, device=dev, dtype=torch.long).unsqueeze(0)
                m_tail[:, t_lpt:] = ar_r <= best_rk
            tail_s_a = torch.where(m_tail, a_s[:, k_dp:], torch.zeros_like(a_s[:, k_dp:])).sum(
                dim=-1
            )
            tail_tot = a_s[:, k_dp:].sum(dim=-1)
            tail_s_b = (tail_tot - tail_s_a).clamp_min(0.0)
            # Orient tail so m_tail==True carries the smaller half (side_a_tail <= side_b_tail).
            swap_t = tail_s_a > tail_s_b
            m_tail = torch.where(swap_t.unsqueeze(-1), ~m_tail, m_tail)
            delta_tail = (tail_s_a - tail_s_b).abs().unsqueeze(-1)

        s_head = a_s[:, :k_dp].sum(dim=-1, keepdim=True)
        t_head = torch.minimum(s_head, 0.5 * (s_head + delta_tail))
        q_bins = 4096
        q_cap = q_bins + 64
        q_len = q_cap + 1
        grid = torch.arange(q_len, device=dev, dtype=torch.long).unsqueeze(0)  # [1, q_len]
        grid_f = grid.to(dtype=torch.float64)
        pos_inf = float("inf")
        neg_inf = float("-inf")
        zeros_l = torch.zeros((bsz,), device=dev, dtype=torch.long)

        def _run_dual_fptas_dp(
            a_w: torch.Tensor,
            dp_scale: torch.Tensor,
            targets: tuple[torch.Tensor, ...],
        ) -> list[tuple[torch.Tensor, torch.Tensor]]:
            """Zero-sync Dual (min + max) Real-Sum Bucketed Subset-Sum FPTAS DP (Q=4096)."""
            k_w = int(a_w.shape[1])
            delta_w = (dp_scale / float(q_bins)).clamp_min(1e-30)  # [B, 1]
            w_fl = torch.floor(a_w / delta_w).clamp(0.0, float(q_cap + 2)).to(dtype=torch.long)
            lo_e = grid_f * delta_w  # [B, q_len]
            hi_e = (grid_f + 1.0) * delta_w  # [B, q_len]

            dp_min = torch.full((bsz, q_len), pos_inf, device=dev, dtype=torch.float64)
            dp_min[:, 0] = 0.0
            par_min = torch.zeros((k_w, bsz, q_len), device=dev, dtype=torch.uint8)

            dp_max = torch.full((bsz, q_len), neg_inf, device=dev, dtype=torch.float64)
            dp_max[:, 0] = 0.0
            par_max = torch.zeros((k_w, bsz, q_len), device=dev, dtype=torch.uint8)

            for ii in range(k_w):
                wi = w_fl[:, ii : ii + 1]
                ai = a_w[:, ii : ii + 1]
                ai_pos = ai > 0.0
                p1 = (grid - wi).clamp_min(0)
                ge1 = (grid >= wi) & ai_pos
                ge2 = (grid >= (wi + 1)) & ai_pos

                # Lower envelope (min real sum per bucket [q*delta, (q+1)*delta), single gather)
                r1_lo = dp_min.gather(1, p1) + ai
                r2_lo = F.pad(r1_lo[:, :-1], (1, 0), value=pos_inf)
                v1_lo = ge1 & (r1_lo < hi_e)
                v2_lo = ge2 & torch.isfinite(r2_lo) & (r2_lo >= lo_e)
                c1_lo = torch.where(v1_lo, r1_lo, pos_inf)
                c2_lo = torch.where(v2_lo, r2_lo, pos_inf)
                t1_lo = v1_lo & (c1_lo < dp_min) & (c1_lo <= c2_lo)
                t2_lo = v2_lo & (~t1_lo) & (c2_lo < dp_min)
                par_min[ii] = t1_lo.to(torch.uint8) + t2_lo.to(torch.uint8) * 2
                dp_min = torch.where(t1_lo, r1_lo, torch.where(t2_lo, r2_lo, dp_min))

                # Upper envelope (max real sum per bucket [q*delta, (q+1)*delta), single gather)
                r1_hi = dp_max.gather(1, p1) + ai
                r2_hi = F.pad(r1_hi[:, :-1], (1, 0), value=neg_inf)
                v1_hi = ge1 & torch.isfinite(r1_hi) & (r1_hi < hi_e)
                v2_hi = ge2 & (r2_hi >= lo_e)
                c1_hi = torch.where(v1_hi, r1_hi, neg_inf)
                c2_hi = torch.where(v2_hi, r2_hi, neg_inf)
                t1_hi = v1_hi & (c1_hi > dp_max) & (c1_hi >= c2_hi)
                t2_hi = v2_hi & (~t1_hi) & (c2_hi > dp_max)
                par_max[ii] = t1_hi.to(torch.uint8) + t2_hi.to(torch.uint8) * 2
                dp_max = torch.where(t1_hi, r1_hi, torch.where(t2_hi, r2_hi, dp_max))

            def _bt(dp_vals: torch.Tensor, par: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                dist = torch.where(torch.isfinite(dp_vals), (dp_vals - target).abs(), pos_inf)
                cur_q = dist.argmin(dim=-1, keepdim=True)  # [B, 1] exact FP64 real-sum selection
                mask_w = torch.zeros((bsz, k_w), device=dev, dtype=torch.bool)
                for jj in range(k_w - 1, -1, -1):
                    code = par[jj].gather(1, cur_q).squeeze(-1)
                    mask_w[:, jj] = code > 0
                    wi_1d = w_fl[:, jj]
                    step = torch.where(code == 2, wi_1d + 1, torch.where(code == 1, wi_1d, zeros_l))
                    cur_q = (cur_q - step.unsqueeze(-1)).clamp_min(0)
                return mask_w

            return [(_bt(dp_min, par_min, tgt), _bt(dp_max, par_max, tgt)) for tgt in targets]

        def _complete_tail_from_head(head_mask: torch.Tensor) -> torch.Tensor:
            """9B-P0-3 Mode B/C: Absorb 100% of head imbalance using tail a_s[:, k_dp:] (O(N))."""
            mask_full = torch.zeros((bsz, n), device=dev, dtype=torch.bool)
            mask_full[:, :k_dp] = head_mask
            if n <= k_dp:
                return mask_full
            sa = torch.where(head_mask, a_s[:, :k_dp], torch.zeros_like(a_s[:, :k_dp])).sum(dim=-1)
            sb = (s_head.squeeze(-1) - sa).clamp_min(0.0)
            t_len_c = n - k_dp
            t_lpt_c = min(t_len_c, 192)
            for j in range(t_lpt_c):
                cj = a_s[:, k_dp + j]
                put_a = sa <= sb
                mask_full[:, k_dp + j] = put_a
                sa = torch.where(put_a, sa + cj, sa)
                sb = torch.where(put_a, sb, sb + cj)
            if t_len_c > t_lpt_c:
                rem_c = a_s[:, k_dp + t_lpt_c :]
                cs_rc = torch.cumsum(rem_c, dim=-1)
                tot_rc = cs_rc[:, -1:]
                v0_rc = 2.0 * torch.minimum(sa.unsqueeze(-1), sb.unsqueeze(-1) + tot_rc)
                v_rc = 2.0 * torch.minimum(
                    sa.unsqueeze(-1) + cs_rc,
                    sb.unsqueeze(-1) + (tot_rc - cs_rc).clamp_min(0.0),
                )
                v_all_rc = torch.cat([v0_rc, v_rc], dim=-1)
                best_rkc = v_all_rc.argmax(dim=-1, keepdim=True)
                ar_rc = torch.arange(
                    1, t_len_c - t_lpt_c + 1, device=dev, dtype=torch.long
                ).unsqueeze(0)
                mask_full[:, k_dp + t_lpt_c :] = ar_rc <= best_rkc
            return mask_full

        def _pair_balanced_tail(head_mask: torch.Tensor) -> torch.Tensor:
            if n <= k_dp:
                return head_mask
            mask_full = torch.zeros((bsz, n), device=dev, dtype=torch.bool)
            mask_full[:, :k_dp] = head_mask
            mask_full[:, k_dp:] = m_tail
            return mask_full

        # Stage-1 Dual FPTAS DP on top-64 caps (Mode A; plus Mode B & Mode C when n > 64)
        stage1_targets: tuple[torch.Tensor, ...]
        if n > k_dp:
            t_abs = 0.5 * s_head
            s_tail = (tot - s_head).clamp_min(0.0)
            t_comp = (0.5 * (s_head - s_tail)).clamp_min(0.0)
            stage1_targets = (t_head, t_abs, t_comp)
        else:
            stage1_targets = (t_head,)
        dp_stage1 = _run_dual_fptas_dp(a_s[:, :k_dp], t_head, stage1_targets)

        m_dp_lo = _pair_balanced_tail(dp_stage1[0][0])
        m_dp_hi = _pair_balanced_tail(dp_stage1[0][1])
        candidates: list[tuple[torch.Tensor, torch.Tensor]] = [
            (g_pref, m_pref),
            (g_lpt, m_lpt),
            (_eval_sorted_mask(m_dp_lo), m_dp_lo),
            (_eval_sorted_mask(m_dp_hi), m_dp_hi),
        ]
        m_mode_b_lo: torch.Tensor | None = None
        if n > k_dp:
            for idx_m in (1, 2):
                m_b_lo = _complete_tail_from_head(dp_stage1[idx_m][0])
                m_b_hi = _complete_tail_from_head(dp_stage1[idx_m][1])
                if idx_m == 1:
                    m_mode_b_lo = m_b_lo
                candidates.append((_eval_sorted_mask(m_b_lo), m_b_lo))
                candidates.append((_eval_sorted_mask(m_b_hi), m_b_hi))

        # Pick exact winning real partition per batch row among all candidates!
        best_g = g_alt
        best_m_sorted = m_alt
        for g_cand, m_cand in candidates:
            better = g_cand > best_g
            best_g = torch.where(better, g_cand, best_g)
            best_m_sorted = torch.where(better.unsqueeze(-1), m_cand, best_m_sorted)

        def _polish_masks(
            starts: list[torch.Tensor], n_passes: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Zero-sync multi-start FP64 all-N 1-move + O(N log N) searchsorted 1-swap."""
            n_st = len(starts)
            m_cur = torch.cat(starts, dim=0).clone()  # [P, n]
            p_tot = n_st * bsz
            a_p = a_s.repeat(n_st, 1)
            tot_p = tot_1d.repeat(n_st)
            zero_p = torch.zeros_like(a_p)
            p_arange = torch.arange(p_tot, device=dev, dtype=torch.long)
            tol_imp = 1e-15 * tot_p

            for _ in range(n_passes):
                s_a = torch.where(m_cur, a_p, zero_p).sum(dim=-1)
                diff = 2.0 * s_a - tot_p
                cur_abs = diff.abs()

                # 1-move across ALL n assets (O(N))
                sign_n = torch.where(m_cur, -1.0, 1.0)
                abs_m1 = (diff.unsqueeze(-1) + 2.0 * sign_n * a_p).abs()
                best_abs1, idx1 = abs_m1.min(dim=-1)

                # Globally exact 1-swap across ALL n assets (0..n-1) via O(N log N) searchsorted!
                b_vals = torch.where(~m_cur, a_p, pos_inf)
                b_sorted, b_ord = torch.sort(b_vals, dim=-1)
                target_j = a_p - 0.5 * diff.unsqueeze(-1)
                pos = torch.searchsorted(b_sorted, target_j)
                p_hi = pos.clamp(0, n - 1)
                p_lo = (pos - 1).clamp(0, n - 1)

                v_hi = b_sorted.gather(1, p_hi)
                j_hi = b_ord.gather(1, p_hi)
                ok_hi = m_cur & torch.isfinite(v_hi)
                v_hi_safe = torch.where(ok_hi, v_hi, zero_p)
                d_hi = torch.where(
                    ok_hi, (diff.unsqueeze(-1) - 2.0 * (a_p - v_hi_safe)).abs(), pos_inf
                )

                v_lo = b_sorted.gather(1, p_lo)
                j_lo = b_ord.gather(1, p_lo)
                ok_lo = m_cur & torch.isfinite(v_lo)
                v_lo_safe = torch.where(ok_lo, v_lo, zero_p)
                d_lo = torch.where(
                    ok_lo, (diff.unsqueeze(-1) - 2.0 * (a_p - v_lo_safe)).abs(), pos_inf
                )

                pick_lo = d_lo < d_hi
                best_d_i = torch.where(pick_lo, d_lo, d_hi)
                best_j_i = torch.where(pick_lo, j_lo, j_hi)
                best_abs2, sw_i = best_d_i.min(dim=-1)
                sw_j = best_j_i.gather(1, sw_i.unsqueeze(-1)).squeeze(-1)

                use_m1 = (best_abs1 + tol_imp < cur_abs) & (best_abs1 <= best_abs2)
                use_m2 = (~use_m1) & (best_abs2 + tol_imp < cur_abs)

                cur_at_1 = m_cur[p_arange, idx1]
                m_cur[p_arange, idx1] = torch.where(use_m1, ~cur_at_1, cur_at_1)
                cur_at_i = m_cur[p_arange, sw_i]
                cur_at_j = m_cur[p_arange, sw_j]
                m_cur[p_arange, sw_i] = torch.where(use_m2, torch.zeros_like(cur_at_i), cur_at_i)
                m_cur[p_arange, sw_j] = torch.where(use_m2, torch.ones_like(cur_at_j), cur_at_j)

            out_g = _eval_sorted_mask(m_cur[:bsz])
            out_m = m_cur[:bsz]
            for st_idx in range(1, n_st):
                m_st = m_cur[st_idx * bsz : (st_idx + 1) * bsz]
                g_st = _eval_sorted_mask(m_st)
                better_st = g_st > out_g
                out_g = torch.where(better_st, g_st, out_g)
                out_m = torch.where(better_st.unsqueeze(-1), m_st, out_m)
            return out_g, out_m

        # Multi-start 16-pass polish prevents Mode C eviction & k_ls=128 blind spots
        polish_starts = [best_m_sorted, m_lpt, m_alt]
        if m_mode_b_lo is not None:
            polish_starts.append(m_mode_b_lo)
        g_pol, m_pol = _polish_masks(polish_starts, n_passes=16)
        better_p = g_pol > best_g
        best_g = torch.where(better_p, g_pol, best_g)
        best_m_sorted = torch.where(better_p.unsqueeze(-1), m_pol, best_m_sorted)

        # Tail rebalance + Stage-2 Residual-Window Dual FPTAS DP refinement for n > 64:
        # closes ALL 2-swap / multi-item tail & mid-array tier-boundary local minima (0 host syncs)
        if n > k_dp:
            m_reb = _complete_tail_from_head(best_m_sorted[:, :k_dp])
            g_reb = _eval_sorted_mask(m_reb)
            better_r = g_reb > best_g
            best_g = torch.where(better_r, g_reb, best_g)
            best_m_sorted = torch.where(better_r.unsqueeze(-1), m_reb, best_m_sorted)

            zero_s = torch.zeros_like(a_s)
            s_a_best = torch.where(best_m_sorted, a_s, zero_s).sum(dim=-1)
            d_res = (2.0 * s_a_best - tot_1d).abs()
            cnt_ge = (a_s >= (0.90 * d_res).unsqueeze(-1)).sum(dim=-1).clamp(min=k_dp, max=n)
            ar64 = torch.arange(k_dp, device=dev, dtype=torch.long).unsqueeze(0)  # [1, 64]

            # win1: active-scale contiguous tail (localized tail & middle+dust traps for any N)
            win1 = cnt_ge.unsqueeze(-1) - k_dp + ar64
            # win2: strictly-unique strided active prefix (wide multi-tier traps e.g. 35v65)
            win2 = (ar64 * cnt_ge.unsqueeze(-1)) // k_dp
            # win3: tier-boundary neighborhood (mid-array [H]*200+[a]*k_a+[b]*k_b+[c]*200 traps)
            adj_diff = (a_s[:, :-1] - a_s[:, 1:]).abs()
            adj_gap = torch.maximum(
                F.pad(adj_diff, (1, 0), value=0.0),
                F.pad(adj_diff, (0, 1), value=0.0),
            )
            smooth_gap = F.max_pool1d(
                adj_gap.unsqueeze(1), kernel_size=17, stride=1, padding=8
            ).squeeze(1) + 0.25 * F.max_pool1d(
                adj_gap.unsqueeze(1), kernel_size=33, stride=1, padding=16
            ).squeeze(1)
            in_active = ar_n < cnt_ge.unsqueeze(-1)
            win3_score = torch.where(in_active, smooth_gap, torch.full_like(smooth_gap, -1.0))
            win3_raw = torch.topk(win3_score, k=k_dp, dim=-1).indices
            win3, _ = torch.sort(win3_raw, dim=-1)

            base_m = best_m_sorted
            base_sa = s_a_best.unsqueeze(-1)  # [B, 1]
            for win_idx in (win1, win2, win3):
                a_w = a_s.gather(1, win_idx)  # [B, 64]
                s_w = a_w.sum(dim=-1, keepdim=True)  # [B, 1]
                m_w_cur = base_m.gather(1, win_idx)
                sa_win_cur = torch.where(m_w_cur, a_w, torch.zeros_like(a_w)).sum(
                    dim=-1, keepdim=True
                )
                sa_comp = (base_sa - sa_win_cur).clamp_min(0.0)
                t_raw = torch.minimum(s_w, (0.5 * tot - sa_comp).clamp_min(0.0))
                flip_win = t_raw > (0.5 * s_w)
                t_sym = torch.where(flip_win, (s_w - t_raw).clamp_min(0.0), t_raw)
                m_w_lo, m_w_hi = _run_dual_fptas_dp(a_w, 0.5 * s_w, (t_sym,))[0]
                for m_w_raw in (m_w_lo, m_w_hi):
                    m_w_new = torch.where(flip_win, ~m_w_raw, m_w_raw)
                    m_s2 = base_m.clone()
                    m_s2.scatter_(1, win_idx, m_w_new)
                    g_s2 = _eval_sorted_mask(m_s2)
                    better_s2 = g_s2 > best_g
                    best_g = torch.where(better_s2, g_s2, best_g)
                    best_m_sorted = torch.where(better_s2.unsqueeze(-1), m_s2, best_m_sorted)

            # Final 6-pass all-N 1-move + searchsorted 1-swap dust polish
            g_dust, m_dust = _polish_masks([best_m_sorted], n_passes=6)
            better_d = g_dust > best_g
            best_g = torch.where(better_d, g_dust, best_g)
            best_m_sorted = torch.where(better_d.unsqueeze(-1), m_dust, best_m_sorted)

        best_m_orig = torch.zeros_like(best_m_sorted)
        best_m_orig.scatter_(1, perm, best_m_sorted)
        return best_g * safe_scale.squeeze(-1), best_m_orig

    if bsz_total <= 32:
        g_out, m_out = _solve_chunk(c_flat)
    else:
        g_parts: list[torch.Tensor] = []
        m_parts: list[torch.Tensor] = []
        for s0 in range(0, bsz_total, 32):
            gb, mb = _solve_chunk(c_flat[s0 : s0 + 32])
            g_parts.append(gb)
            m_parts.append(mb)
        g_out = torch.cat(g_parts, dim=0)
        m_out = torch.cat(m_parts, dim=0)

    return (
        g_out.reshape(orig_prefix).to(dtype=caps.dtype),
        m_out.reshape(caps.shape),
    )


def _dollar_neutral_max_gross(caps: torch.Tensor) -> torch.Tensor:
    """9B-P0-3: Zero-sync achievable dollar-neutral gross `max sum |w_i|` s.t. `sum w_i=0`."""
    return _dollar_neutral_optimal_bipartition(caps)[0]


def _safe_zscore_cs(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-sectional z-score along dim=1 (`[B, N, ...]`) with exact masking."""
    m = mask.unsqueeze(-1) if x.ndim == 3 and mask.ndim == 2 else mask
    mu = _masked_mean(x, m, dim=1, keepdim=True)
    sd = _masked_std(x, m, dim=1, keepdim=True, eps=1e-6)
    z = ((_sanitize(x) - mu) / sd).clamp(-5.0, 5.0)
    return torch.where(m > 0.5, z, torch.zeros_like(z))


def _box_sum_project_exact(
    v: torch.Tensor,
    lo_box: torch.Tensor,
    hi_box: torch.Tensor,
    active: torch.Tensor,
    target_sum: torch.Tensor,
    *,
    bisect_iters: int = 34,
) -> torch.Tensor:
    """Exact differentiable O(N) projection onto `{lo_i <= w_i <= hi_i, sum_i w_i = target_sum}`.

    Dynamically rescales extreme logits (`|v| > 8`, incl. `1e12..1e30`) to stay inside FP32's
    high-precision mantissa band, runs bracketed bisection on detached tensors with dynamic
    inactive sentinels (0 autograd tape overhead, 0 host syncs, 0 Dynamo graph breaks), then
    applies a 1-step differentiable KKT Newton polish at `mu*` for exact implicit gradients!
    """
    zero = torch.zeros_like(v)
    act = active > 0.5
    v_c = torch.where(act, _sanitize(v), zero)
    lo_c = torch.where(act, _sanitize(lo_box), zero)
    hi_c = torch.where(act, torch.maximum(_sanitize(hi_box), lo_c), zero)

    sum_lo = lo_c.sum(dim=-1, keepdim=True)
    sum_hi = hi_c.sum(dim=-1, keepdim=True)
    tgt = torch.clamp(_sanitize(target_sum), sum_lo, sum_hi)

    # Dynamic scaling keeps |v_s| <= 8.0 so FP32 ULP <= 1e-6 even when raw |v| ~ 1e12..1e30!
    v_scale = (v_c.abs().amax(dim=-1, keepdim=True).detach() / 8.0).clamp_min(1.0)
    v_s = v_c / v_scale

    # Detached bracketed bisection on monotonic non-increasing f(mu) = sum clamp(v_s - mu, lo, hi)
    v_det = v_s.detach()
    lo_det = lo_c.detach()
    hi_det = hi_c.detach()
    tgt_det = tgt.detach()

    # Dynamic inactive sentinel (NEVER hardcoded 1e6!) guarantees exact bracket at any scale.
    box_span = hi_det.abs().amax(dim=-1, keepdim=True) + lo_det.abs().amax(dim=-1, keepdim=True)
    sentinel = v_det.abs().amax(dim=-1, keepdim=True) + box_span + 10.0
    mu_lo = torch.where(act, v_det - hi_det, sentinel).amin(dim=-1, keepdim=True) - 1.0
    mu_hi = torch.where(act, v_det - lo_det, -sentinel).amax(dim=-1, keepdim=True) + 1.0
    any_act = act.any(dim=-1, keepdim=True)
    mu_lo = torch.where(any_act, mu_lo, torch.zeros_like(mu_lo))
    mu_hi = torch.where(any_act, mu_hi, torch.zeros_like(mu_hi))

    for _ in range(bisect_iters):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        w_mid = torch.where(act, torch.clamp(v_det - mu_mid, lo_det, hi_det), zero)
        f_mid = w_mid.sum(dim=-1, keepdim=True)
        # f(mu) is non-increasing in mu: if f_mid > tgt, move mu_lo up; lock exact hits
        exact_hit = f_mid == tgt_det
        go_up = f_mid > tgt_det
        mu_lo = torch.where(exact_hit | go_up, mu_mid, mu_lo)
        mu_hi = torch.where(exact_hit | (~go_up), mu_mid, mu_hi)

    mu_star = 0.5 * (mu_lo + mu_hi)

    # Differentiable 1-step KKT implicit polish (forward shift ~0, exact implicit backward!)
    sh = v_s - mu_star
    w_pre = torch.where(act, torch.clamp(sh, lo_c, hi_c), zero)
    eps_int = 1e-7
    interior = act & (sh > lo_c + eps_int) & (sh < hi_c - eps_int)
    n_int = interior.to(v_c.dtype).sum(dim=-1, keepdim=True)
    resid = w_pre.sum(dim=-1, keepdim=True) - tgt
    dmu = torch.where(n_int > 0.5, resid / n_int.clamp_min(1.0), torch.zeros_like(resid))
    w_out = torch.where(act, torch.clamp(sh - dmu, lo_c, hi_c), zero)
    return w_out


# ---------------------------------------------------------------------------
# 2. Exact FM-8 Market Rules & Hard Anti-Cash-Hiding Safe Projector
# ---------------------------------------------------------------------------


def _require_strict_bool(name: str, value: Any) -> bool:
    """6B-P0-1: Reject truthy strings/ints (e.g. 'False') — require strict Python bool."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a strict bool, got {type(value).__name__}: {value!r}")
    return value


@dataclass(frozen=True)
class InstitutionalMarketRules:
    """Strict FM-8 US vs CN market settlement & microstructure rule specification."""

    market: str = "US"
    cn_mode: str = "long_only"
    execution_fill_mode: str = "next_open_vwap"
    vwap_blend: float = 0.50

    # Portfolio & Anti-Cash-Hiding constraints (7B-P2-1: exact V14 positional field order!)
    gross_floor: float = 0.65
    gross_limit: float = 1.00
    pos_cap: float = 0.05
    enforce_dollar_neutral: bool = True
    neutral_tol: float = 1e-4

    # Liquidity & ADV cap
    aum_usd: float = 50_000_000.0
    max_adv_participation: float = 0.05
    carryover_decay: float = 1.00

    # US-specific settlement & microstructure rules
    us_commission_bps: float = 1.0
    us_base_spread_bps: float = 4.0
    us_gc_borrow_bps_annual: float = 35.0
    us_htb_borrow_bps_annual: float = 1200.0
    us_htb_vol_threshold: float = 0.035
    us_ssr_drop_threshold: float = -0.10
    us_ssr_active_sessions: int = 2
    us_margin_max_leverage: float = 2.0
    us_margin_maintenance_equity: float = 0.30
    us_margin_delever_target: float = 0.70
    us_liquidation_slippage_bps: float = 50.0
    us_delisting_recovery_rate: float = 0.10

    # CN A-Share-specific settlement & microstructure rules
    cn_t_plus_1_lock: bool = True
    cn_board_limits: tuple[float, float, float] = CN_BOARD_LIMITS
    cn_limit_eps: float = 1e-3
    cn_stamp_duty_sell_bps: float = 10.0
    cn_commission_bps: float = 2.5
    cn_transfer_fee_bps: float = 0.2
    cn_base_spread_bps: float = 6.0
    cn_csi300_hedge_ratio: float = 0.85
    cn_csi300_hedge_fee_bps: float = 1.5
    trading_halt_freeze: bool = True

    # V15 selective abstention controls (appended AFTER V14 fields to preserve positional ABI!)
    hard_gross_floor_min: float = HARD_GROSS_FLOOR_MIN
    allow_v15_selective_abstention: bool = False

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(
                f"FM-8 isolation violation: invalid market {self.market!r}; "
                f"must be one of {VALID_MARKETS}"
            )
        if self.cn_mode not in VALID_CN_MODES:
            raise ValueError(f"Invalid cn_mode {self.cn_mode!r}; must be in {VALID_CN_MODES}")
        if self.execution_fill_mode not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"Invalid execution_fill_mode {self.execution_fill_mode!r}; "
                f"must be in {VALID_EXECUTION_MODES}"
            )
        # Strict IEEE-754 finiteness check on ALL float config thresholds (blocks NaN/Inf bypass!)
        for fname in (
            "vwap_blend",
            "gross_floor",
            "hard_gross_floor_min",
            "gross_limit",
            "pos_cap",
            "neutral_tol",
            "aum_usd",
            "max_adv_participation",
            "carryover_decay",
            "us_commission_bps",
            "us_base_spread_bps",
            "us_gc_borrow_bps_annual",
            "us_htb_borrow_bps_annual",
            "us_htb_vol_threshold",
            "us_ssr_drop_threshold",
            "us_margin_max_leverage",
            "us_margin_maintenance_equity",
            "us_margin_delever_target",
            "us_liquidation_slippage_bps",
            "us_delisting_recovery_rate",
            "cn_limit_eps",
            "cn_stamp_duty_sell_bps",
            "cn_commission_bps",
            "cn_transfer_fee_bps",
            "cn_base_spread_bps",
            "cn_csi300_hedge_ratio",
            "cn_csi300_hedge_fee_bps",
        ):
            _require_finite(fname, getattr(self, fname))
        # 10B-P1-12: Reject negative fee/spread/borrow/slippage/cap rates (no rebate free-lunch!)
        for nn_name in (
            "neutral_tol",
            "carryover_decay",
            "us_commission_bps",
            "us_base_spread_bps",
            "us_gc_borrow_bps_annual",
            "us_htb_borrow_bps_annual",
            "us_liquidation_slippage_bps",
            "cn_limit_eps",
            "cn_stamp_duty_sell_bps",
            "cn_commission_bps",
            "cn_transfer_fee_bps",
            "cn_base_spread_bps",
            "cn_csi300_hedge_ratio",
            "cn_csi300_hedge_fee_bps",
        ):
            if float(getattr(self, nn_name)) < 0.0:
                raise ValueError(f"{nn_name} must be >= 0.0; got {getattr(self, nn_name)}")
        for pos_name in (
            "aum_usd",
            "pos_cap",
            "max_adv_participation",
            "us_htb_vol_threshold",
            "us_margin_max_leverage",
        ):
            if float(getattr(self, pos_name)) <= 0.0:
                raise ValueError(f"{pos_name} must be > 0.0; got {getattr(self, pos_name)}")
        if not (0.0 <= float(self.us_margin_maintenance_equity) <= 1.0):
            raise ValueError(
                "us_margin_maintenance_equity must be in [0, 1]; "
                f"got {self.us_margin_maintenance_equity}"
            )
        if float(self.us_margin_delever_target) < 0.0:
            raise ValueError(
                f"us_margin_delever_target must be >= 0.0; got {self.us_margin_delever_target}"
            )
        if float(self.us_ssr_drop_threshold) > 0.0:
            raise ValueError(
                f"us_ssr_drop_threshold must be <= 0.0; got {self.us_ssr_drop_threshold}"
            )
        if (
            isinstance(self.us_ssr_active_sessions, bool)
            or not isinstance(self.us_ssr_active_sessions, int)
            or self.us_ssr_active_sessions < 0
        ):
            raise ValueError(
                f"us_ssr_active_sessions must be a non-negative int; "
                f"got {self.us_ssr_active_sessions!r}"
            )
        # 12B-P2-1: Enforce strict Python bool on ALL boolean market flags & [0, 1] carryover_decay.
        _require_strict_bool("enforce_dollar_neutral", self.enforce_dollar_neutral)
        _require_strict_bool("cn_t_plus_1_lock", self.cn_t_plus_1_lock)
        _require_strict_bool("trading_halt_freeze", self.trading_halt_freeze)
        if not (0.0 <= float(self.carryover_decay) <= 1.0):
            raise ValueError(
                f"carryover_decay must be in [0, 1]; got {self.carryover_decay}"
            )
        if not (0.0 <= float(self.us_delisting_recovery_rate) <= 1.0):
            raise ValueError(
                "us_delisting_recovery_rate must be in [0, 1]; "
                f"got {self.us_delisting_recovery_rate}"
            )
        if not isinstance(self.cn_board_limits, (tuple, list)) or len(self.cn_board_limits) < 3:
            raise ValueError(
                "cn_board_limits must be a tuple/list of length >= 3; "
                f"got {self.cn_board_limits!r}"
            )
        for idx_b, b_val in enumerate(self.cn_board_limits):
            fb = _require_finite(f"cn_board_limits[{idx_b}]", b_val)
            if fb <= 0.0:
                raise ValueError(
                    f"cn_board_limits[{idx_b}] must be finite positive; got {b_val!r}"
                )
        if not (0.0 <= float(self.vwap_blend) <= 1.0):
            raise ValueError(f"vwap_blend must be in [0, 1]; got {self.vwap_blend}")
        if not (0.0 <= float(self.hard_gross_floor_min) <= 1.0):
            raise ValueError(
                f"hard_gross_floor_min must be in [0, 1]; got {self.hard_gross_floor_min}"
            )
        allow_abstention = _require_strict_bool(
            "allow_v15_selective_abstention", self.allow_v15_selective_abstention
        )
        if not allow_abstention:
            if float(self.hard_gross_floor_min) < HARD_GROSS_FLOOR_MIN - 1e-12:
                raise ValueError(
                    f"V14 anti-cash-hiding seal violation: hard_gross_floor_min="
                    f"{self.hard_gross_floor_min} < {HARD_GROSS_FLOOR_MIN} requires explicit "
                    "allow_v15_selective_abstention=True"
                )
            if float(self.gross_floor) < HARD_GROSS_FLOOR_MIN - 1e-12:
                raise ValueError(
                    f"Anti-cash-hiding violation: gross_floor={self.gross_floor} < "
                    f"{HARD_GROSS_FLOOR_MIN}"
                )
        if float(self.gross_floor) < float(self.hard_gross_floor_min):
            raise ValueError(
                f"Anti-cash-hiding violation: gross_floor={self.gross_floor} < "
                f"{self.hard_gross_floor_min}"
            )
        if float(self.gross_limit) < float(self.gross_floor):
            raise ValueError(
                f"gross_limit={self.gross_limit} must be >= gross_floor={self.gross_floor}"
            )
        if not (0.0 < float(self.pos_cap) <= 1.0):
            raise ValueError(f"pos_cap must be in (0, 1]; got {self.pos_cap}")
        if not (0.001 <= float(self.max_adv_participation) <= 0.50):
            raise ValueError(
                f"max_adv_participation must be in [0.001, 0.50]; got {self.max_adv_participation}"
            )
        if not (float(self.aum_usd) > 0.0):
            raise ValueError(f"aum_usd must be > 0; got {self.aum_usd}")
        if self.market == "US" and float(self.gross_limit) > float(self.us_margin_max_leverage):
            raise ValueError(
                f"US gross_limit={self.gross_limit} exceeds "
                f"us_margin_max_leverage={self.us_margin_max_leverage}"
            )
        if self.market == "CN" and self.enforce_dollar_neutral:
            raise ValueError(
                "FM-8 CN A-Share rule violation: individual CN equities cannot be dollar-neutral "
                "naked-short; use enforce_dollar_neutral=False with cn_mode='long_only' or "
                "'csi300_hedged'"
            )

    @classmethod
    def for_us(cls, **overrides: Any) -> InstitutionalMarketRules:
        """Factory for US institutional long-short equities rules."""
        defaults: dict[str, Any] = dict(
            market="US",
            enforce_dollar_neutral=True,
            gross_floor=0.65,
            gross_limit=1.00,
            pos_cap=0.05,
            max_adv_participation=0.05,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def for_cn(cls, *, cn_mode: str = "long_only", **overrides: Any) -> InstitutionalMarketRules:
        """Factory for CN A-Share institutional rules (T+1, board limits, stamp duty)."""
        defaults: dict[str, Any] = dict(
            market="CN",
            cn_mode=cn_mode,
            enforce_dollar_neutral=False,
            cn_t_plus_1_lock=True,
            gross_floor=0.65,
            gross_limit=1.00,
            pos_cap=0.05,
            max_adv_participation=0.05,
        )
        defaults.update(overrides)
        return cls(**defaults)


class InstitutionalSafeProjector(nn.Module):
    """Hard differentiable O(N) projector enforcing FM-8 feasibility AND `gross_floor >= 0.65`.

    Guarantees `post_proj_violation_rate == 0.0`, zero host syncs, zero Dynamo graph breaks,
    strict FP32 (FP64-gradcheck safe), and `N=0 / N=1 / NaN` safety:
      - US (`enforce_dollar_neutral=True`):
          `sum_i w_i == 0`, `|w_i| <= cap_i`, `g_lo <= sum_i |w_i| <= g_hi`
      - CN (`enforce_dollar_neutral=False`):
          `0 <= w_i <= cap_i`, `g_lo <= sum_i w_i <= g_hi`
    """

    def __init__(
        self,
        rules: InstitutionalMarketRules,
        *,
        bisect_iters: int = 34,
        enforce_adv_box_cap: bool = False,
        adv_cap_days: float = 1.5,
    ) -> None:
        super().__init__()
        self.rules = rules
        self.bisect_iters = int(bisect_iters)
        self.enforce_adv_box_cap = bool(enforce_adv_box_cap)
        self.adv_cap_days = max(_require_finite("adv_cap_days", adv_cap_days), 0.1)

    def compute_asset_caps(
        self,
        ref: torch.Tensor,
        *,
        asset_mask: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-asset position box caps and clean active mask (0 syncs)."""
        zero = torch.zeros_like(ref)
        if asset_mask is None:
            act_bool = torch.ones_like(ref, dtype=torch.bool)
        else:
            am = asset_mask.to(device=ref.device)
            act_bool = torch.isfinite(am) & (am > 0.5)
        cap = torch.full_like(ref, float(self.rules.pos_cap))
        if self.enforce_adv_box_cap and adv_usd is not None:
            adv_c = adv_usd.to(device=ref.device, dtype=ref.dtype)
            adv_safe = torch.where(
                torch.isfinite(adv_c) & (adv_c > 0.0),
                adv_c,
                torch.full_like(adv_c, 1e4),
            )
            liq_cap = (
                float(self.adv_cap_days) * float(self.rules.max_adv_participation) * adv_safe
            ) / max(float(self.rules.aum_usd), 1.0)
            # Liquidity-proportional caps preserving universe gross_limit capacity (O(N), 0 syncs)
            liq_sum = torch.where(act_bool, torch.minimum(cap, liq_cap), zero).sum(
                dim=-1, keepdim=True
            )
            boost = (1.35 * float(self.rules.gross_limit)) / liq_sum.clamp_min(1e-6)
            liq_cap_eff = liq_cap * boost.clamp_min(1.0)
            cap = torch.minimum(cap, liq_cap_eff.clamp_min(0.0))
        cap = torch.where(act_bool, cap, zero)
        return cap, act_bool.to(dtype=ref.dtype)

    def _deterministic_tiebreak(self, ref: torch.Tensor, active_f: torch.Tensor) -> torch.Tensor:
        """Zero-sync alternating deterministic tie-breaker defeating all-zero cash-hiding."""
        n_assets = int(ref.shape[-1])
        idx = torch.arange(n_assets, device=ref.device, dtype=ref.dtype)
        alt = torch.where((idx % 2) < 0.5, torch.ones_like(idx), -torch.ones_like(idx))
        # Subtle monotonic ramp ensures unique strict ordering even when v_clean == 0 everywhere
        ramp = (idx + 1.0) / float(max(n_assets, 1))
        tie = (alt * (0.5 + 0.5 * ramp)).unsqueeze(0).expand_as(ref)
        return tie * active_f

    def forward(
        self,
        w_raw: torch.Tensor,
        *,
        asset_mask: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        target_gross: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project raw weights `[B, N]` (or `[N]`) onto feasible FM-8 anti-cash-hiding set."""
        squeeze_1d = w_raw.ndim == 1
        w_in = w_raw.unsqueeze(0) if squeeze_1d else w_raw
        bsz, n_assets = int(w_in.shape[0]), int(w_in.shape[1])
        if n_assets == 0:
            return torch.zeros_like(w_raw)

        orig_dtype = w_in.dtype
        calc_dt = _calc_dtype(orig_dtype)
        with _autocast_disabled(w_in.device):
            wf = w_in.to(dtype=calc_dt)
            am = (
                asset_mask.unsqueeze(0)
                if (asset_mask is not None and asset_mask.ndim == 1)
                else asset_mask
            )
            adv = adv_usd.unsqueeze(0) if (adv_usd is not None and adv_usd.ndim == 1) else adv_usd
            cap, act_f = self.compute_asset_caps(wf, asset_mask=am, adv_usd=adv)
            act_b = act_f > 0.5
            zero = torch.zeros_like(wf)
            wf_raw_clean = torch.where(torch.isfinite(wf) & act_b, wf, zero)
            # Dynamic scale normalization: preserves exact ranking & keeps |wf_clean| <= 8.0
            # so FP32 bisection remains exact (< 1e-6) even on 1e12..1e30 extreme logits!
            wf_scale = (wf_raw_clean.abs().amax(dim=-1, keepdim=True).detach() / 8.0).clamp_min(1.0)
            wf_clean = wf_raw_clean / wf_scale

            g_floor = float(self.rules.gross_floor)
            g_lim = float(self.rules.gross_limit)
            if target_gross is not None:
                tg = _sanitize(
                    target_gross.to(device=wf.device, dtype=calc_dt).reshape(bsz, 1),
                    fill=g_floor,
                ).clamp(g_floor, g_lim)
            else:
                tg = None

            if not self.rules.enforce_dollar_neutral:
                # CN A-Share long-only simplex-box: 0 <= w_i <= cap_i, sum w_i in [g_lo, g_hi]
                max_feas = cap.sum(dim=-1, keepdim=True)
                g_lo = torch.minimum(torch.full_like(max_feas, g_floor), max_feas)
                g_hi = torch.minimum(torch.full_like(max_feas, g_lim), max_feas)
                if tg is not None:
                    g_tgt = torch.clamp(tg, g_lo, g_hi)
                else:
                    raw_pos = torch.clamp(wf_raw_clean, zero, cap).sum(dim=-1, keepdim=True)
                    g_tgt = torch.clamp(raw_pos, g_lo, g_hi)
                floor_ulp_margin = 4.0 * float(torch.finfo(calc_dt).eps)
                g_tgt = torch.where(
                    (g_lo > 0.0) & (g_tgt < g_lo + floor_ulp_margin),
                    torch.minimum(g_lo + floor_ulp_margin, g_hi),
                    g_tgt,
                )
                # Tiny tie-breaker defeats flat/zero input without altering non-zero ranking
                tie = self._deterministic_tiebreak(wf_clean, act_f).abs() * 1e-6
                score = wf_clean + tie
                w_out = _box_sum_project_exact(
                    score, zero, cap, act_f, g_tgt, bisect_iters=self.bisect_iters
                )
            else:
                # US Long-Short Dollar-Neutral: sum w == 0, |w| <= cap, ||w||_1 in [g_lo, g_hi]
                n_act = act_f.sum(dim=-1, keepdim=True)
                valid_ls = n_act >= 2.0

                # First: exact dollar-neutral box projection of scaled vector
                zero_tgt = torch.zeros((bsz, 1), device=wf.device, dtype=calc_dt)
                w_dn = _box_sum_project_exact(
                    wf_clean, -cap, cap, act_f, zero_tgt, bisect_iters=self.bisect_iters
                )
                g_dn = w_dn.abs().sum(dim=-1, keepdim=True)

                # 11B-P0-1: Strict lexicographic rank split (wf_clean, tie, index) — NEVER
                # collapsible by additive tie-breaker cancellation! — plus exact capacity-aware
                # bipartition fallback whenever score-rank cut under-delivers feasible gross!
                tie = self._deterministic_tiebreak(wf_clean, act_f)
                s_det = wf_clean.detach()
                act_score = torch.where(act_b, s_det, torch.full_like(s_det, -1e30))
                # Strict total order: first sort by deterministic tie-break (stable preserves
                # unique index order), then stably sort by active score descending.
                idx_tie = torch.argsort(tie.detach(), dim=-1, descending=True, stable=True)
                score_by_tie = act_score.gather(-1, idx_tie)
                idx_rel = torch.argsort(score_by_tie, dim=-1, descending=True, stable=True)
                order = idx_tie.gather(-1, idx_rel)  # [B, N] strictly total permutation

                cap_ord = torch.where(act_b, cap, zero).gather(-1, order)
                cs_ord = torch.cumsum(cap_ord, dim=-1)
                tot_cap = cs_ord[:, -1:]
                cut_vals = 2.0 * torch.minimum(cs_ord, (tot_cap - cs_ord).clamp_min(0.0))
                best_cut = cut_vals.argmax(dim=-1, keepdim=True)  # [B, 1]
                ar_n = torch.arange(n_assets, device=wf.device, dtype=torch.long).unsqueeze(0)
                long_ord = ar_n <= best_cut
                long_rank = torch.zeros_like(act_b)
                long_rank.scatter_(1, order, long_ord)
                long_rank = long_rank & act_b
                short_rank = act_b & (~long_rank)
                c_long_r = torch.where(long_rank, cap, zero).sum(dim=-1, keepdim=True)
                c_short_r = torch.where(short_rank, cap, zero).sum(dim=-1, keepdim=True)
                max_feas_rank = torch.where(
                    valid_ls, 2.0 * torch.minimum(c_long_r, c_short_r), zero_tgt
                )

                # Capacity-aware optimal bipartition guarantees self-consistency with
                # measure_violations (post_proj_violation_rate == 0.0 on EVERY feasible cap!).
                opt_gross_1d, opt_mask_raw = _dollar_neutral_optimal_bipartition(
                    torch.where(act_b, cap, zero)
                )
                opt_gross = torch.where(valid_ls, opt_gross_1d.unsqueeze(-1), zero_tgt)
                req_floor = torch.minimum(torch.full_like(opt_gross, g_floor), opt_gross)
                need_cap_fallback = valid_ls & (max_feas_rank + 1e-6 < req_floor)

                # Orient optimal bipartition so the higher-score side is LONG!
                opt_a = opt_mask_raw & act_b
                opt_b = (~opt_mask_raw) & act_b
                cnt_a = opt_a.to(dtype=calc_dt).sum(dim=-1, keepdim=True).clamp_min(1.0)
                cnt_b = opt_b.to(dtype=calc_dt).sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_a = torch.where(opt_a, s_det, zero).sum(dim=-1, keepdim=True) / cnt_a
                mean_b = torch.where(opt_b, s_det, zero).sum(dim=-1, keepdim=True) / cnt_b
                tie_a = torch.where(opt_a, tie.detach(), zero).sum(dim=-1, keepdim=True) / cnt_a
                tie_b = torch.where(opt_b, tie.detach(), zero).sum(dim=-1, keepdim=True) / cnt_b
                a_is_long = (mean_a > mean_b) | ((mean_a == mean_b) & (tie_a >= tie_b))
                opt_long = torch.where(a_is_long, opt_a, opt_b)
                opt_short = torch.where(a_is_long, opt_b, opt_a)

                long_mask = torch.where(need_cap_fallback, opt_long, long_rank)
                short_mask = torch.where(need_cap_fallback, opt_short, short_rank)
                c_long = torch.where(long_mask, cap, zero).sum(dim=-1, keepdim=True)
                c_short = torch.where(short_mask, cap, zero).sum(dim=-1, keepdim=True)
                max_feas_ls = torch.where(valid_ls, 2.0 * torch.minimum(c_long, c_short), zero_tgt)

                g_lo = torch.minimum(torch.full_like(max_feas_ls, g_floor), max_feas_ls)
                g_hi = torch.minimum(torch.full_like(max_feas_ls, g_lim), max_feas_ls)

                # Desired gross target (clipped to [g_lo, g_hi])
                floor_ulp_margin = 4.0 * float(torch.finfo(calc_dt).eps)
                if tg is not None:
                    g_tgt = torch.clamp(tg, g_lo, g_hi)
                    need_split_proj = valid_ls
                else:
                    g_tgt = torch.clamp(g_dn, g_lo, g_hi)
                    need_split_proj = valid_ls & (g_lo > 0.0) & (g_dn < g_lo + floor_ulp_margin)
                g_tgt = torch.where(
                    (g_lo > 0.0) & (g_tgt < g_lo + floor_ulp_margin),
                    torch.minimum(g_lo + floor_ulp_margin, g_hi),
                    g_tgt,
                )

                # Scale down if g_dn exceeds g_hi (preserves exact neutrality & box bounds!)
                scale_down = torch.clamp(g_hi / g_dn.clamp_min(1e-8), max=1.0)
                w_dn_capped = torch.where(valid_ls, w_dn * scale_down, zero)

                # Exact split-waterfill reaching exact g_tgt (0.5*g_tgt long, -0.5*g_tgt short)
                half_tgt = 0.5 * g_tgt
                big_s = wf_clean.detach().abs().amax(dim=-1, keepdim=True) + 10.0
                min_long = torch.where(long_mask, wf_clean.detach(), big_s).amin(
                    dim=-1, keepdim=True
                )
                max_short = torch.where(short_mask, wf_clean.detach(), -big_s).amax(
                    dim=-1, keepdim=True
                )
                pos_s = F.relu(wf_clean - min_long) + 1e-4 * (tie.abs() + 0.1)
                neg_s = F.relu(max_short - wf_clean) + 1e-4 * (tie.abs() + 0.1)
                w_long = _box_sum_project_exact(
                    pos_s,
                    zero,
                    cap,
                    long_mask.to(calc_dt),
                    half_tgt,
                    bisect_iters=self.bisect_iters,
                )
                w_short = _box_sum_project_exact(
                    neg_s,
                    zero,
                    cap,
                    short_mask.to(calc_dt),
                    half_tgt,
                    bisect_iters=self.bisect_iters,
                )
                w_split = torch.where(valid_ls, w_long - w_short, zero)

                w_out = torch.where(need_split_proj, w_split, w_dn_capped)
                w_out = torch.where(act_b & valid_ls, w_out, zero)

        res = w_out.to(dtype=orig_dtype)
        return res.squeeze(0) if squeeze_1d else res

    @torch.no_grad()
    def measure_violations(
        self,
        w: torch.Tensor,
        *,
        asset_mask: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        tol: float = 1e-4,
    ) -> dict[str, torch.Tensor]:
        """Measure post-projection constraint violations in pure tensors (0 syncs)."""
        w_in = w.unsqueeze(0) if w.ndim == 1 else w
        bsz, n_assets = int(w_in.shape[0]), int(w_in.shape[1])
        zero_s = torch.zeros((), device=w_in.device, dtype=torch.float32)
        if n_assets == 0:
            return dict(
                nan_count=zero_s,
                max_gross_upper_viol=zero_s,
                max_gross_floor_viol=zero_s,
                max_neutral_viol=zero_s,
                max_box_viol=zero_s,
                max_long_only_viol=zero_s,
                max_inactive_viol=zero_s,
                row_violation_max=torch.zeros(bsz, device=w_in.device, dtype=torch.float32),
                post_proj_violation_rate=zero_s,
            )

        wf = w_in.float()
        nan_cnt = (~torch.isfinite(wf)).float().sum()
        wf_s = _sanitize(wf)
        am = (
            asset_mask.unsqueeze(0)
            if (asset_mask is not None and asset_mask.ndim == 1)
            else asset_mask
        )
        adv = adv_usd.unsqueeze(0) if (adv_usd is not None and adv_usd.ndim == 1) else adv_usd
        cap, act_f = self.compute_asset_caps(wf_s, asset_mask=am, adv_usd=adv)
        act_b = act_f > 0.5
        n_act = act_f.sum(dim=-1)

        gross = wf_s.abs().sum(dim=-1)
        gross_upper_v = F.relu(gross - float(self.rules.gross_limit))

        # Feasible gross floor depends on universe capacity (and >= 2 assets for dollar-neutral)
        tot_cap = cap.sum(dim=-1)
        if self.rules.enforce_dollar_neutral:
            # 9B-P0-3: Exact achievable dollar-neutral gross cap (2*[.40] -> 0.80 >= 0.65!)
            dn_max = _dollar_neutral_max_gross(cap)
            feas_floor = torch.where(
                n_act >= 2.0,
                torch.minimum(
                    torch.full_like(tot_cap, float(self.rules.gross_floor)),
                    dn_max,
                ).clamp_min(0.0),
                torch.zeros_like(tot_cap),
            )
            neutral_v = wf_s.sum(dim=-1).abs()
            long_only_v = torch.zeros_like(gross)
        else:
            feas_floor = torch.minimum(
                torch.full_like(tot_cap, float(self.rules.gross_floor)), tot_cap
            )
            neutral_v = torch.zeros_like(gross)
            long_only_v = F.relu(-wf_s).amax(dim=-1)

        gross_floor_v = F.relu(feas_floor - gross)
        box_v = F.relu(wf_s.abs() - cap).amax(dim=-1)
        inactive_v = torch.where(~act_b, wf_s.abs(), torch.zeros_like(wf_s)).amax(dim=-1)

        row_max = torch.maximum(
            torch.maximum(gross_upper_v, gross_floor_v),
            torch.maximum(torch.maximum(neutral_v, box_v), torch.maximum(long_only_v, inactive_v)),
        )
        row_nan = (~torch.isfinite(wf)).any(dim=-1).float()
        viol_rate = ((row_max > float(tol)) | (row_nan > 0.5)).float().mean()
        return dict(
            nan_count=nan_cnt,
            max_gross_upper_viol=gross_upper_v.amax(),
            max_gross_floor_viol=gross_floor_v.amax(),
            max_neutral_viol=neutral_v.amax(),
            max_box_viol=box_v.amax(),
            max_long_only_viol=long_only_v.amax(),
            max_inactive_viol=inactive_v.amax(),
            row_violation_max=row_max,
            post_proj_violation_rate=viol_rate,
        )


# ---------------------------------------------------------------------------
# 3. Non-Linear Liquidity, Participation Cap & Propagator Impact Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransientPermanentImpactConfig:
    """Configuration for Almgren-Chriss + Exponential-Decay Propagator Impact Model."""

    temporary_eta: float = 0.16
    transient_kappa: float = 0.12
    transient_decay: float = 0.60  # exp(-1 / tau_transient)
    permanent_gamma: float = 0.08
    permanent_decay: float = 0.95  # slow decay for permanent impact memory
    impact_exponent: float = 0.50  # square-root law
    ref_daily_vol: float = 0.015  # 1.5% daily physical vol baseline
    ref_vix: float = 18.0
    spread_vol_beta: float = 1.50
    spread_vix_beta: float = 0.80
    min_physical_vol: float = 1e-4
    max_physical_vol: float = 2.0
    min_physical_adv: float = 1e3
    max_trace_impact: float = 0.25

    def __post_init__(self) -> None:
        for fname in (
            "temporary_eta",
            "transient_kappa",
            "transient_decay",
            "permanent_gamma",
            "permanent_decay",
            "impact_exponent",
            "ref_daily_vol",
            "ref_vix",
            "spread_vol_beta",
            "spread_vix_beta",
            "min_physical_vol",
            "max_physical_vol",
            "min_physical_adv",
            "max_trace_impact",
        ):
            _require_finite(fname, getattr(self, fname))
        if not (0.0 <= float(self.transient_decay) <= 1.0):
            raise ValueError(f"transient_decay must be in [0, 1]; got {self.transient_decay}")
        if not (0.0 <= float(self.permanent_decay) <= 1.0):
            raise ValueError(f"permanent_decay must be in [0, 1]; got {self.permanent_decay}")
        # 10B-P1-12: Reject negative impact/spread coefficients (blocks fee-erasing rebates!)
        for nn_name in (
            "temporary_eta",
            "transient_kappa",
            "permanent_gamma",
            "spread_vol_beta",
            "spread_vix_beta",
            "max_trace_impact",
        ):
            if float(getattr(self, nn_name)) < 0.0:
                raise ValueError(f"{nn_name} must be >= 0.0; got {getattr(self, nn_name)}")
        for pos_name in (
            "impact_exponent",
            "ref_daily_vol",
            "ref_vix",
            "min_physical_vol",
            "max_physical_vol",
            "min_physical_adv",
        ):
            if float(getattr(self, pos_name)) <= 0.0:
                raise ValueError(f"{pos_name} must be > 0.0; got {getattr(self, pos_name)}")
        if float(self.min_physical_vol) > float(self.max_physical_vol):
            raise ValueError(
                f"min_physical_vol={self.min_physical_vol} > "
                f"max_physical_vol={self.max_physical_vol}"
            )


class TransientPermanentImpactModel(nn.Module):
    """Non-linear ADV-capped Almgren-Chriss + Transient/Permanent Propagator Kernel.

    Strictly operates on positive physical volatility `sigma_phys` and physical ADV units
    `adv_phys` (NEVER z-scored!). Maintains zero-lookahead exponential-decay propagator
    traces (`transient_impact_traces`, `permanent_impact_traces`) with strictly non-negative
    per-step realized execution costs.
    """

    def __init__(self, config: TransientPermanentImpactConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or TransientPermanentImpactConfig()

    @staticmethod
    def validate_physical_units(
        sigma_phys: torch.Tensor,
        adv_phys: torch.Tensor,
        asset_mask: torch.Tensor | None = None,
    ) -> None:
        """Fail-closed validation that `sigma_phys` and `adv_phys` are positive physical units.

        Intended for tape ingestion / audit boundaries (NOT called inside zero-sync hot loops).
        Catches accidental z-scoring (negative values or tiny ADV <= 10).
        """
        m = (
            (asset_mask > 0.5)
            if asset_mask is not None
            else torch.ones_like(sigma_phys, dtype=torch.bool)
        )
        if not bool(m.any()):
            return
        sig_act = sigma_phys[m]
        adv_act = adv_phys[m]
        if not bool(torch.isfinite(sig_act).all()) or bool((sig_act <= 0.0).any()):
            raise ValueError(
                "Physical unit violation: sigma_phys contains non-positive or non-finite values "
                "(must be strictly positive physical volatility, NEVER z-scored!)"
            )
        if not bool(torch.isfinite(adv_act).all()) or bool((adv_act <= 10.0).any()):
            raise ValueError(
                "Physical unit violation: adv_phys contains values <= 10 or non-finite values "
                "(must be strictly positive physical ADV currency units, NEVER z-scored!)"
            )

    def sanitize_physical(
        self,
        sigma_phys: torch.Tensor,
        adv_phys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync physical clamping preserving strict positivity in hot loops."""
        sig = torch.where(
            torch.isfinite(sigma_phys) & (sigma_phys > 0.0),
            sigma_phys,
            torch.full_like(sigma_phys, float(self.cfg.ref_daily_vol)),
        ).clamp(float(self.cfg.min_physical_vol), float(self.cfg.max_physical_vol))
        adv = torch.where(
            torch.isfinite(adv_phys) & (adv_phys > 0.0),
            adv_phys,
            torch.full_like(adv_phys, float(self.cfg.min_physical_adv)),
        ).clamp_min(float(self.cfg.min_physical_adv))
        return sig, adv

    def compute_dynamic_spread(
        self,
        base_spread_bps: float,
        sigma_phys: torch.Tensor,
        *,
        vix_level: torch.Tensor | None = None,
        spread_mult: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dynamic volatility & VIX-scaled full bid-ask spread fraction `[B, N]` (>= 0)."""
        vol_excess = F.relu(sigma_phys / float(self.cfg.ref_daily_vol) - 1.0)
        if vix_level is not None:
            vix_c = _sanitize(vix_level.to(device=sigma_phys.device, dtype=sigma_phys.dtype)).clamp(
                5.0, 150.0
            )
            if vix_c.ndim == 1:
                vix_c = vix_c.unsqueeze(-1)
            vix_excess = F.relu(vix_c / float(self.cfg.ref_vix) - 1.0)
        else:
            vix_excess = torch.zeros_like(vol_excess)
        mult = (
            1.0
            + float(self.cfg.spread_vol_beta) * vol_excess
            + float(self.cfg.spread_vix_beta) * vix_excess
        )
        if spread_mult is not None:
            sm = _sanitize(
                spread_mult.to(device=sigma_phys.device, dtype=sigma_phys.dtype), fill=1.0
            ).clamp(0.5, 25.0)
            if sm.ndim == 1:
                sm = sm.unsqueeze(-1)
            mult = mult * sm
        return (float(base_spread_bps) * 1e-4) * mult

    def compute_impact_and_advance_traces(
        self,
        dw_exec: torch.Tensor,
        sigma_phys: torch.Tensor,
        adv_phys: torch.Tensor,
        *,
        nav_usd: torch.Tensor,
        base_spread_bps: float,
        transient_impact_traces: torch.Tensor,
        permanent_impact_traces: torch.Tensor,
        asset_mask: torch.Tensor,
        vix_level: torch.Tensor | None = None,
        spread_mult: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute non-negative spread + temp + transient/permanent propagator costs & next traces.

        Zero lookahead: pre-trade pressure uses strictly `< t` traces decayed by `rho`.
        """
        sig, adv = self.sanitize_physical(sigma_phys, adv_phys)
        m = (asset_mask > 0.5).to(dtype=dw_exec.dtype)
        dw = _sanitize(dw_exec) * m
        abs_dw = dw.abs()

        nav_col = nav_usd.to(device=dw.device, dtype=dw.dtype).reshape(-1, 1).clamp_min(1.0)
        trade_notional = abs_dw * nav_col
        participation = (trade_notional / adv).clamp(0.0, 1.0)
        part_pow = (participation + 1e-12).pow(float(self.cfg.impact_exponent)) * (
            participation > 0.0
        ).to(dtype=dw.dtype)
        trade_sign = torch.sign(dw)

        # 1. Dynamic Volatility/VIX-Scaled Half-Spread Cost (paid on every one-way fill)
        full_spread = self.compute_dynamic_spread(
            base_spread_bps, sig, vix_level=vix_level, spread_mult=spread_mult
        )
        c_spread_asset = 0.5 * abs_dw * full_spread

        # 2. Instantaneous Almgren-Chriss Temporary Square-Root Impact
        temp_rate = float(self.cfg.temporary_eta) * sig * part_pow
        c_temp_asset = abs_dw * temp_rate

        # 3. Exponential-Decay Transient Propagator Kernel (strictly < t state!)
        rho_tr = float(self.cfg.transient_decay)
        tr_decayed = rho_tr * _sanitize(transient_impact_traces)
        tr_inc = float(self.cfg.transient_kappa) * sig * trade_sign * part_pow
        # Adverse price impact against prior transient wave + half self-impact (strictly >= 0)
        c_transient_asset = 0.5 * abs_dw * tr_inc.abs() + F.relu(dw * tr_decayed)
        next_transient_traces = (tr_decayed + tr_inc).clamp(
            -float(self.cfg.max_trace_impact), float(self.cfg.max_trace_impact)
        ) * m

        # 4. Slow-Decay Permanent Propagator Kernel (strictly < t state!)
        rho_pm = float(self.cfg.permanent_decay)
        pm_decayed = rho_pm * _sanitize(permanent_impact_traces)
        pm_inc = float(self.cfg.permanent_gamma) * sig * trade_sign * part_pow
        c_perm_asset = 0.5 * abs_dw * pm_inc.abs() + F.relu(dw * pm_decayed)
        next_permanent_traces = (pm_decayed + pm_inc).clamp(
            -float(self.cfg.max_trace_impact), float(self.cfg.max_trace_impact)
        ) * m

        return dict(
            participation=participation,
            full_spread=full_spread,
            c_spread=c_spread_asset.sum(dim=-1),
            c_temp=c_temp_asset.sum(dim=-1),
            c_transient=c_transient_asset.sum(dim=-1),
            c_perm=c_perm_asset.sum(dim=-1),
            transient_impact_traces=next_transient_traces,
            permanent_impact_traces=next_permanent_traces,
            transient_pre_trade=tr_decayed,
            permanent_pre_trade=pm_decayed,
        )


# ---------------------------------------------------------------------------
# 4. Exact FM-8 Execution Microstructure Engine (US & CN Physics)
# ---------------------------------------------------------------------------


@dataclass
class ExecutionState:
    """Strictly causal per-environment execution & settlement state (`*_traces` convention)."""

    weights: torch.Tensor  # [B, N] total net portfolio weight (sellable + locked for CN)
    sellable_inventory: torch.Tensor  # [B, N] long shares unlocked for selling (CN T+1)
    locked_buy_inventory: torch.Tensor  # [B, N] CN shares bought at t, locked until t+1!
    carryover_queue: torch.Tensor  # [B, N] signed unfilled weight delta from partial/blocked fills
    transient_impact_traces: torch.Tensor  # [B, N] fast-decay transient propagator state
    permanent_impact_traces: torch.Tensor  # [B, N] slow-decay permanent propagator state
    ssr_countdown: torch.Tensor  # [B, N] US SEC Rule 201 SSR remaining sessions (int/float)
    delisted_permanently: torch.Tensor  # [B, N] 1.0 once asset has delisted (no resurrection)
    last_day_int: torch.Tensor  # [B] previous session day integer for exact T+1 day rollover
    equity: torch.Tensor  # [B] cumulative NAV multiplier (starts at 1.0)
    peak_equity: torch.Tensor  # [B] running peak NAV
    hedge_weight: torch.Tensor  # [B] CN CSI-300 index futures short hedge ratio (>= 0)
    attainable_gross_cap: torch.Tensor  # [B] policy-independent physical ADV attainable gross
    attainable_asset_cap: torch.Tensor | None = (
        None  # [B, N] 2B-P1-5 per-asset capped physical attainable weight
    )

    def clone(self) -> ExecutionState:
        return ExecutionState(
            weights=self.weights.clone(),
            sellable_inventory=self.sellable_inventory.clone(),
            locked_buy_inventory=self.locked_buy_inventory.clone(),
            carryover_queue=self.carryover_queue.clone(),
            transient_impact_traces=self.transient_impact_traces.clone(),
            permanent_impact_traces=self.permanent_impact_traces.clone(),
            ssr_countdown=self.ssr_countdown.clone(),
            delisted_permanently=self.delisted_permanently.clone(),
            last_day_int=self.last_day_int.clone(),
            equity=self.equity.clone(),
            peak_equity=self.peak_equity.clone(),
            hedge_weight=self.hedge_weight.clone(),
            attainable_gross_cap=self.attainable_gross_cap.clone(),
            attainable_asset_cap=(
                self.attainable_asset_cap.clone()
                if self.attainable_asset_cap is not None
                else None
            ),
        )


class ExecutionMicrostructureEngine(nn.Module):
    """Unbreakable FM-8 Institutional Execution & Settlement Physics Engine (0 syncs, O(N)).

    Enforces EVERY real-world US and CN microstructure constraint in pure FP32 tensors:
      - CN HARD T+1 `locked_buy_inventory` (impossible to sell same-day),
      - CN board-aware ±10% / ±20% / ±5% limit-up buy block & limit-down sell block,
      - CN asymmetric 10 bps sell stamp duty + commission + transfer fee,
      - CN `long_only` and `csi300_hedged` modes,
      - Trading halt freeze (0 execution while halted; frozen shares absorb reopen gap),
      - US dynamic GC + HTB short borrow fees, SEC Rule 201 SSR uptick short block,
      - US Reg-T margin leverage & forced liquidation shock,
      - Delisting terminal loss accounting (-90% default, zero survivorship bias),
      - Overnight-gap vs open/VWAP fill execution lag (zero close-to-close lookahead),
      - Hard ADV participation cap (`max_adv_participation`) + partial fills + carryover queue,
      - Transient + permanent propagator kernel (`*_traces`), strictly `net_return <= gross_return`.
    """

    def __init__(
        self,
        rules: InstitutionalMarketRules,
        impact_config: TransientPermanentImpactConfig | None = None,
    ) -> None:
        super().__init__()
        self.rules = rules
        self.impact_model = TransientPermanentImpactModel(impact_config)
        self.projector = InstitutionalSafeProjector(rules)
        limits_t = torch.tensor(rules.cn_board_limits, dtype=torch.float32)
        self.register_buffer("_cn_board_limits", limits_t)

    def init_state(
        self,
        batch_size: int,
        n_assets: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        initial_day_int: torch.Tensor | None = None,
    ) -> ExecutionState:
        """Create clean zero-initialized execution & settlement state (`reset_memory()`)."""
        dev = torch.device(device)
        z = torch.zeros((batch_size, n_assets), device=dev, dtype=dtype)
        day0 = (
            initial_day_int.to(device=dev, dtype=torch.long).reshape(batch_size)
            if initial_day_int is not None
            else torch.full((batch_size,), -1, device=dev, dtype=torch.long)
        )
        return ExecutionState(
            weights=z.clone(),
            sellable_inventory=z.clone(),
            locked_buy_inventory=z.clone(),
            carryover_queue=z.clone(),
            transient_impact_traces=z.clone(),
            permanent_impact_traces=z.clone(),
            ssr_countdown=z.clone(),
            delisted_permanently=z.clone(),
            last_day_int=day0,
            equity=torch.ones(batch_size, device=dev, dtype=dtype),
            peak_equity=torch.ones(batch_size, device=dev, dtype=dtype),
            hedge_weight=torch.zeros(batch_size, device=dev, dtype=dtype),
            attainable_gross_cap=torch.zeros(batch_size, device=dev, dtype=dtype),
            attainable_asset_cap=z.clone(),
        )

    def board_limit_tensor(
        self,
        board_type: torch.Tensor | None,
        ref: torch.Tensor,
    ) -> torch.Tensor:
        """Map integer board codes `{0: Main ±10%, 1: ChiNext/STAR ±20%, 2: ST ±5%}` to bands."""
        if board_type is None:
            return torch.full_like(ref, float(self.rules.cn_board_limits[0]))
        bt = board_type.to(device=ref.device, dtype=torch.long).clamp(0, 2)
        if bt.ndim == 1:
            bt = bt.unsqueeze(0).expand_as(ref)
        lut = self._cn_board_limits.to(device=ref.device, dtype=ref.dtype)
        return lut[bt]

    def execute_step(
        self,
        state: ExecutionState,
        w_target: torch.Tensor,
        *,
        sigma_phys: torch.Tensor,
        adv_phys: torch.Tensor,
        asset_mask: torch.Tensor,
        realized_return: torch.Tensor,
        pacing_schedule: torch.Tensor | None = None,
        open_gap: torch.Tensor | None = None,
        intraday_return: torch.Tensor | None = None,
        board_type: torch.Tensor | None = None,
        limit_up_flag: torch.Tensor | None = None,
        limit_down_flag: torch.Tensor | None = None,
        contra_ask_depth_at_limit: torch.Tensor | None = None,
        contra_bid_depth_at_limit: torch.Tensor | None = None,
        halt_mask: torch.Tensor | None = None,
        delisting_mask: torch.Tensor | None = None,
        delisting_recovery: torch.Tensor | None = None,
        borrow_tightness: torch.Tensor | None = None,
        uptick_flag: torch.Tensor | None = None,
        vix_level: torch.Tensor | None = None,
        spread_mult: torch.Tensor | None = None,
        index_return: torch.Tensor | None = None,
        day_int: torch.Tensor | None = None,
        advance_settlement_day: bool = True,
        use_explicit_order_delta: bool = False,
        project_target: bool = True,
    ) -> tuple[ExecutionState, dict[str, torch.Tensor]]:
        """Execute one institutional microstructure step (0 host syncs, O(N), strict FP32).

        Args:
            state: Prior causal `ExecutionState`.
            w_target: Desired target portfolio weights `[B, N]` (or explicit order delta `[B, N]`
                when `use_explicit_order_delta=True`).
            sigma_phys: Strictly positive physical daily volatility `[B, N]`.
            adv_phys: Strictly positive physical ADV in currency units `[B, N]`.
            asset_mask: Active tradable universe mask `[B, N]` (`1.0` active, `0.0` inactive).
            realized_return: Close-to-close return `r_{t->t+1}` `[B, N]` applied AFTER fills.
            pacing_schedule: Optional per-asset participation pacing in `(0, 1]` `[B, N]`.
            advance_settlement_day: If `True` (or when `day_int > state.last_day_int`), CN T+1
                `locked_buy_inventory` from strictly PRIOR days unlocks at start of session `t`.
                Shares bought DURING session `t` ALWAYS enter `locked_buy_inventory` and remain
                unsellable for any same-day execution (`advance_settlement_day=False`)!
        """
        bsz, n_assets = int(state.weights.shape[0]), int(state.weights.shape[1])
        dev, dt = state.weights.device, _calc_dtype(state.weights.dtype)

        # 2B-P1-5: Fail closed BEFORE n_assets==0 early return, rejecting non-finite/negative scalar
        # cap or excess over held exposure when attainable_asset_cap is None OR n_assets == 0
        # (incl. initialized empty (B, 0) attainable_asset_cap!), while staying 0-sync on hot n>0!
        if state.attainable_asset_cap is not None and tuple(state.attainable_asset_cap.shape) != (
            bsz,
            n_assets,
        ):
            raise ValueError(
                f"attainable_asset_cap shape {tuple(state.attainable_asset_cap.shape)} "
                f"does not match ({bsz}, {n_assets})"
            )
        if state.attainable_asset_cap is None or n_assets == 0:
            raw_scalar_fp64 = state.attainable_gross_cap.to(device=dev, dtype=torch.float64)
            if not bool((torch.isfinite(raw_scalar_fp64) & (raw_scalar_fp64 >= 0.0)).all()):
                raise ValueError(
                    "attainable_gross_cap must be finite and >= 0 when attainable_asset_cap is "
                    "None or n_assets == 0"
                )
            w_abs_fp64 = _sanitize(state.weights.to(dtype=torch.float64)).abs()
            if n_assets > 0:
                raw_m_fp64 = (
                    _sanitize(asset_mask.to(device=dev, dtype=torch.float64)) > 0.5
                ).to(dtype=torch.float64)
                delist_fp64 = (
                    _sanitize(state.delisted_permanently.to(dtype=torch.float64)) > 0.5
                ).to(dtype=torch.float64)
                held_sum_fp64 = (w_abs_fp64 * raw_m_fp64 * (1.0 - delist_fp64)).sum(dim=-1)
            else:
                held_sum_fp64 = torch.zeros(bsz, device=dev, dtype=torch.float64)
            if bool((raw_scalar_fp64 > held_sum_fp64 + 1e-6).any()):
                raise ValueError(
                    "attainable_asset_cap required when attainable_gross_cap exceeds "
                    "held exposure"
                )

        if n_assets == 0:
            zero_b = torch.zeros(bsz, device=dev, dtype=dt)
            return state.clone(), dict(
                weights=state.weights.clone(),
                weights_projected=state.weights.clone(),
                dw_requested=state.weights.clone(),
                dw_executed=state.weights.clone(),
                unfilled_delta=state.weights.clone(),
                carryover_queue=state.carryover_queue.clone(),
                partial_fill_ratio=torch.ones(bsz, device=dev, dtype=dt),
                locked_buy_inventory=state.locked_buy_inventory.clone(),
                sellable_inventory=state.sellable_inventory.clone(),
                gross_return=zero_b,
                net_return_1x=zero_b,
                net_return_2x=zero_b,
                net_return_3x=zero_b,
                total_cost_1x=zero_b,
                c_commission=zero_b,
                c_spread=zero_b,
                c_temp=zero_b,
                c_transient=zero_b,
                c_perm=zero_b,
                c_borrow=zero_b,
                c_stamp=zero_b,
                c_transfer=zero_b,
                c_liquidation=zero_b,
                c_hedge=zero_b,
                turnover=zero_b,
                gross_exposure=zero_b,
                attainable_gross_floor=zero_b,
                physical_attainable_gross=zero_b,
                pacing_throttled_vol=zero_b,
                mean_pacing=torch.ones(bsz, device=dev, dtype=dt),
                max_participation_realized=zero_b,
                t_plus_1_blocked_vol=zero_b,
                limit_blocked_vol=zero_b,
                halt_blocked_vol=zero_b,
                ssr_blocked_vol=zero_b,
                adv_capped_vol=zero_b,
                margin_liquidation_triggered=zero_b,
                delisting_loss=zero_b,
                post_proj_violation_rate=torch.zeros((), device=dev, dtype=dt),
            )

        with _autocast_disabled(dev):
            zero = torch.zeros((bsz, n_assets), device=dev, dtype=dt)
            ones = torch.ones((bsz, n_assets), device=dev, dtype=dt)

            w_prev = _sanitize(state.weights.to(dtype=dt))
            sellable_prev = _sanitize(state.sellable_inventory.to(dtype=dt)).clamp_min(0.0)
            locked_prev = _sanitize(state.locked_buy_inventory.to(dtype=dt)).clamp_min(0.0)
            carry_prev = _sanitize(state.carryover_queue.to(dtype=dt))
            ssr_prev = _sanitize(state.ssr_countdown.to(dtype=dt)).clamp_min(0.0)
            delist_perm = (_sanitize(state.delisted_permanently.to(dtype=dt)) > 0.5).to(dtype=dt)
            eq_prev = _sanitize(state.equity.to(dtype=dt), fill=1.0).clamp_min(1e-4)
            peak_prev = _sanitize(state.peak_equity.to(dtype=dt), fill=1.0).clamp_min(1e-4)

            # Determine T+1 day rollover (strictly zero-sync!)
            if day_int is not None:
                cur_day = day_int.to(device=dev, dtype=torch.long).reshape(bsz)
                day_advanced = (cur_day > state.last_day_int).to(dtype=dt).unsqueeze(-1)
                if not advance_settlement_day:
                    day_advanced = torch.zeros_like(day_advanced)
            else:
                cur_day = state.last_day_int + (1 if advance_settlement_day else 0)
                day_advanced = torch.full(
                    (bsz, 1), 1.0 if advance_settlement_day else 0.0, device=dev, dtype=dt
                )

            # Unlock PRIOR day's CN locked_buy_inventory ONLY when trading day actually advances!
            sellable_start = sellable_prev + day_advanced * locked_prev
            locked_start = (1.0 - day_advanced) * locked_prev

            # Sanitize physical market inputs
            sig, adv = self.impact_model.sanitize_physical(
                sigma_phys.to(device=dev, dtype=dt), adv_phys.to(device=dev, dtype=dt)
            )
            raw_mask = (_sanitize(asset_mask.to(device=dev, dtype=dt)) > 0.5).to(dtype=dt)
            # Permanently delisted assets can never resume trading
            live_mask = raw_mask * (1.0 - delist_perm)

            # Halt & delisting masks for session t
            is_halted = (
                (_sanitize(halt_mask.to(device=dev, dtype=dt)) > 0.5).to(dtype=dt)
                if halt_mask is not None
                else zero
            )
            if not self.rules.trading_halt_freeze:
                is_halted = zero
            is_delisting_now = (
                (_sanitize(delisting_mask.to(device=dev, dtype=dt)) > 0.5).to(dtype=dt)
                * (1.0 - delist_perm)
                if delisting_mask is not None
                else zero
            )
            # Active tradable mask excludes halted, delisting-today & delisted assets
            tradable_mask = live_mask * (1.0 - is_halted) * (1.0 - is_delisting_now)

            # 1. Target weight projection (anti-cash-hiding gross_floor >= 0.65 + FM-8 box/neutral)
            w_in = _sanitize(w_target.to(device=dev, dtype=dt))
            if use_explicit_order_delta:
                dw_requested = w_in + float(self.rules.carryover_decay) * carry_prev
                dw_requested = dw_requested * live_mask
                w_proj = w_prev + dw_requested
                proj_viol_rate = torch.zeros((), device=dev, dtype=dt)
            else:
                if project_target:
                    # Project desired portfolio on live universe (frozen weights stay fixed)
                    w_proj = self.projector(w_in, asset_mask=live_mask, adv_usd=adv)
                    viol_info = self.projector.measure_violations(
                        w_proj, asset_mask=live_mask, adv_usd=adv
                    )
                    proj_viol_rate = viol_info["post_proj_violation_rate"].to(dtype=dt)
                else:
                    w_proj = w_in * live_mask
                    proj_viol_rate = torch.zeros((), device=dev, dtype=dt)
                dw_requested = (w_proj - w_prev) * live_mask

            # 2. Split requested delta into buy (>0) and sell (<0)
            req_buy = F.relu(dw_requested)
            req_sell = F.relu(-dw_requested)

            # 3. Trading halt freeze & delisting-session execution block
            can_trade = tradable_mask
            halt_blocked = (req_buy + req_sell) * (1.0 - can_trade) * live_mask
            eff_buy = req_buy * can_trade
            eff_sell = req_sell * can_trade

            # 4. CN A-Share Exact Microstructure Rules:
            #    (a) HARD T+1 sellable-inventory lock: sells CANNOT exceed sellable_start!
            #    (b) Board-aware price limits (±10% Main, ±20% ChiNext/STAR, ±5% ST):
            #        limit-up blocks BUYS, limit-down blocks SELLS!
            t_plus_1_blocked = zero
            limit_blocked = zero
            ssr_blocked = zero

            ret_cc = _sanitize(realized_return.to(device=dev, dtype=dt)).clamp(-0.99, 2.0)
            if open_gap is not None:
                r_gap = _sanitize(open_gap.to(device=dev, dtype=dt)).clamp(-0.95, 2.0)
            else:
                r_gap = zero
            if intraday_return is not None:
                r_intra = _sanitize(intraday_return.to(device=dev, dtype=dt)).clamp(-0.95, 2.0)
            elif open_gap is not None:
                # Exact compounding identity: (1 + r_gap) * (1 + r_intra) = (1 + r_cc)
                r_intra = ((1.0 + ret_cc) / (1.0 + r_gap).clamp_min(0.05) - 1.0).clamp(-0.95, 2.0)
            else:
                r_intra = ret_cc

            ask_cap_lim: torch.Tensor | None = None
            has_ask_depth: torch.Tensor | None = None
            nat_up: torch.Tensor | None = None

            if self.rules.market == "CN":
                # (a) HARD CN long-only + T+1 sellable lock
                if self.rules.cn_t_plus_1_lock:
                    max_sell_t1 = sellable_start.clamp_min(0.0)
                    t_plus_1_blocked = F.relu(eff_sell - max_sell_t1)
                    eff_sell = torch.minimum(eff_sell, max_sell_t1)
                else:
                    # Still cannot go short individual CN A-shares
                    max_sell_lo = w_prev.clamp_min(0.0)
                    t_plus_1_blocked = F.relu(eff_sell - max_sell_lo)
                    eff_sell = torch.minimum(eff_sell, max_sell_lo)

                # (b) Exact board-aware limit-up / limit-down lock-in (D9 causal open fix:
                # strictly opening gap observed at open auction or explicit causal flags;
                # NEVER peek at future close-to-close `ret_cc`! Distinguishes a price-band
                # touch with executable contra-side depth from a genuinely locked queue.)
                bands = self.board_limit_tensor(board_type, w_prev)
                eps_lim = float(self.rules.cn_limit_eps)
                nat_up = r_gap >= bands - eps_lim
                nat_dn = r_gap <= -(bands - eps_lim)
                if contra_ask_depth_at_limit is not None:
                    ask_cap_lim = _sanitize(
                        contra_ask_depth_at_limit.to(device=dev, dtype=dt)
                    ).clamp_min(0.0)
                    has_ask_depth = ask_cap_lim > 0.0
                    nat_up_locked = nat_up & (~has_ask_depth)
                else:
                    ask_cap_lim = None
                    has_ask_depth = None
                    nat_up_locked = nat_up
                if contra_bid_depth_at_limit is not None:
                    bid_cap_lim = _sanitize(
                        contra_bid_depth_at_limit.to(device=dev, dtype=dt)
                    ).clamp_min(0.0)
                    has_bid_depth = bid_cap_lim > 0.0
                    nat_dn_locked = nat_dn & (~has_bid_depth)
                else:
                    bid_cap_lim = None
                    has_bid_depth = None
                    nat_dn_locked = nat_dn
                lim_up = (
                    (nat_up_locked | (_sanitize(limit_up_flag.to(device=dev, dtype=dt)) > 0.5))
                    if limit_up_flag is not None
                    else nat_up_locked
                ).to(dtype=dt)
                lim_dn = (
                    (nat_dn_locked | (_sanitize(limit_down_flag.to(device=dev, dtype=dt)) > 0.5))
                    if limit_down_flag is not None
                    else nat_dn_locked
                ).to(dtype=dt)
                # Locked limit-up blocks BUYS; touch with contra ask depth fills up to ask_cap_lim!
                blocked_buy_lim = eff_buy * lim_up
                eff_buy = eff_buy * (1.0 - lim_up)
                if ask_cap_lim is not None and has_ask_depth is not None:
                    touch_up = nat_up & has_ask_depth & (lim_up < 0.5)
                    capped_buy = torch.where(touch_up, torch.minimum(eff_buy, ask_cap_lim), eff_buy)
                    blocked_buy_lim = blocked_buy_lim + (eff_buy - capped_buy)
                    eff_buy = capped_buy
                blocked_sell_lim = eff_sell * lim_dn
                eff_sell = eff_sell * (1.0 - lim_dn)
                if bid_cap_lim is not None and has_bid_depth is not None:
                    touch_dn = nat_dn & has_bid_depth & (lim_dn < 0.5)
                    capped_sell = torch.where(
                        touch_dn, torch.minimum(eff_sell, bid_cap_lim), eff_sell
                    )
                    blocked_sell_lim = blocked_sell_lim + (eff_sell - capped_sell)
                    eff_sell = capped_sell
                limit_blocked = blocked_buy_lim + blocked_sell_lim
            else:
                # US SEC Rule 201 Short Sale Restriction (SSR) uptick rule:
                # When ssr_countdown > 0 AND asset is NOT on an uptick, cannot open or expand short!
                ssr_active = (ssr_prev > 0.5).to(dtype=dt)
                if uptick_flag is not None:
                    is_uptick = (_sanitize(uptick_flag.to(device=dev, dtype=dt)) > 0.5).to(dtype=dt)
                else:
                    # Causal default: positive open_gap represents uptick; non-positive is downtick
                    is_uptick = (r_gap > 0.0).to(dtype=dt)
                ssr_restrict = ssr_active * (1.0 - is_uptick)
                # Under SSR downtick, may liquidate long to 0, but NOT push w < min(0, w_prev)
                max_sell_ssr = F.relu(w_prev)
                blocked_sell_ssr = F.relu(eff_sell - max_sell_ssr) * ssr_restrict
                ssr_blocked = blocked_sell_ssr
                eff_sell = eff_sell - blocked_sell_ssr

            # 5. Hard ADV Participation Cap -> Partial Fills + Carryover Queue
            nav_usd = float(self.rules.aum_usd) * eq_prev  # [B]
            if pacing_schedule is not None:
                pace = _sanitize(pacing_schedule.to(device=dev, dtype=dt), fill=1.0).clamp(
                    0.01, 1.0
                )
            else:
                pace = ones
            max_dw_adv_full = (float(self.rules.max_adv_participation) * adv) / nav_usd.unsqueeze(
                -1
            ).clamp_min(1.0)
            max_dw_adv = max_dw_adv_full * pace

            dw_pre_adv = eff_buy - eff_sell
            abs_pre_adv = dw_pre_adv.abs()
            adv_capped = F.relu(abs_pre_adv - max_dw_adv)
            dw_exec = torch.clamp(dw_pre_adv, -max_dw_adv, max_dw_adv)
            # Track volume intentionally choked by pacing < 1.0 when ADV capacity existed!
            pacing_throttled = (
                F.relu(torch.minimum(abs_pre_adv, max_dw_adv_full) - dw_exec.abs()) * tradable_mask
            )

            # Policy-independent physical attainable gross floor (ZERO policy controllability!):
            # cumulative full-ADV capacity on entry-tradable live assets (halts/limits/delists),
            # capped by executable contra ask depth when touching CN upper price band (2B-P1-5).
            entry_tradable = (
                tradable_mask * (1.0 - lim_up) if self.rules.market == "CN" else tradable_mask
            )
            pos_cap_t = torch.full_like(adv, float(self.rules.pos_cap))
            per_asset_entry_cap = torch.minimum(max_dw_adv_full, pos_cap_t)
            if (
                self.rules.market == "CN"
                and contra_ask_depth_at_limit is not None
                and nat_up is not None
                and ask_cap_lim is not None
                and has_ask_depth is not None
            ):
                touch_up_att = nat_up & has_ask_depth & (lim_up < 0.5)
                per_asset_entry_cap = torch.where(
                    touch_up_att,
                    torch.minimum(per_asset_entry_cap, ask_cap_lim),
                    per_asset_entry_cap,
                )
            # 2B-P1-5: Track PER-ASSET capped attainable weight (min(prev_i + avail_i, pos_cap)),
            # NEVER a portfolio-wide scalar sum, so 19 locked + 1 tradable at 0.05 stays <= 0.05!
            surv_mask = live_mask * (1.0 - is_delisting_now)
            if state.attainable_asset_cap is not None:
                att_asset_prev = _sanitize(
                    state.attainable_asset_cap.to(device=dev, dtype=dt)
                ).clamp_min(0.0)
            else:
                # 2B-P1-5: Excess scalar cap already rejected fail-closed in FP64 above;
                # seed strictly from min(|w_prev|, pos_cap) on live assets (zero redistribution).
                att_asset_prev = torch.minimum(w_prev.abs() * live_mask, pos_cap_t * live_mask)
            att_asset_next = torch.minimum(
                att_asset_prev * surv_mask + per_asset_entry_cap * entry_tradable * surv_mask,
                pos_cap_t * surv_mask,
            )
            live_tot_cap = (pos_cap_t * live_mask).sum(dim=-1)
            if self.rules.enforce_dollar_neutral:
                # 9B-P0-3: Exact achievable dollar-neutral max gross for BOTH universe & attainable
                # (2*[.40] -> 0.80 >= 0.65; 3*[.20] -> 0.40, NEVER overstating to 0.60!)
                max_univ_g = _dollar_neutral_max_gross(pos_cap_t * live_mask)
                dn_att_sum = _dollar_neutral_max_gross(att_asset_next)
            else:
                max_univ_g = live_tot_cap
                dn_att_sum = att_asset_next.sum(dim=-1)
            # 9B-P1-1: Expose unclipped physical capacity alongside market-floor-clipped capacity!
            phys_att_gross = torch.minimum(
                dn_att_sum,
                torch.minimum(
                    torch.full_like(live_tot_cap, float(self.rules.gross_limit)), max_univ_g
                ),
            )
            att_gross_cap = torch.minimum(
                phys_att_gross,
                torch.full_like(live_tot_cap, float(self.rules.gross_floor)),
            )

            exec_buy = F.relu(dw_exec)
            exec_sell = F.relu(-dw_exec)
            unfilled_delta = dw_requested - dw_exec

            # Update CN T+1 inventories DURING session t:
            # 10B-P1-15: When cn_t_plus_1_lock=False, sells consume sellable first, then locked!
            if self.rules.market == "CN":
                if self.rules.cn_t_plus_1_lock:
                    sellable_post_exec = (sellable_start - exec_sell).clamp_min(0.0)
                    locked_post_exec = locked_start + exec_buy
                else:
                    sell_from_sellable = torch.minimum(exec_sell, sellable_start)
                    sell_from_locked = F.relu(exec_sell - sellable_start)
                    sellable_post_exec = (sellable_start - sell_from_sellable).clamp_min(0.0)
                    locked_post_exec = (locked_start - sell_from_locked).clamp_min(0.0) + exec_buy
                w_exec = sellable_post_exec + locked_post_exec
            else:
                sellable_post_exec = F.relu(w_prev + dw_exec)
                locked_post_exec = zero
                w_exec = w_prev + dw_exec

            # 6. US Margin Leverage & Forced Liquidation (STRICTLY tradable-only & ADV-capped!)
            c_liquidation = torch.zeros(bsz, device=dev, dtype=dt)
            liq_triggered = torch.zeros(bsz, device=dev, dtype=dt)
            if self.rules.market == "US":
                gross_now = w_exec.abs().sum(dim=-1)
                breach_lev = gross_now > float(self.rules.us_margin_max_leverage) + 1e-6
                breach_maint = (eq_prev < float(self.rules.us_margin_maintenance_equity)) & (
                    gross_now > float(self.rules.us_margin_delever_target)
                )
                need_liq = (breach_lev | breach_maint).to(dtype=dt)
                liq_triggered = need_liq
                target_g_liq = torch.where(
                    breach_maint,
                    torch.full_like(gross_now, float(self.rules.us_margin_delever_target)),
                    torch.full_like(gross_now, float(self.rules.us_margin_max_leverage)),
                )
                # Liquidate ONLY tradable (non-halted, non-delisting) assets, NEVER frozen shares!
                excess_g = F.relu(gross_now - target_g_liq)
                w_trad = w_exec * tradable_mask
                trad_g = w_trad.abs().sum(dim=-1)
                liq_reduce_frac = (excess_g / trad_g.clamp_min(1e-6)).clamp(0.0, 1.0)
                w_liq_tgt = torch.where(
                    tradable_mask > 0.5,
                    w_trad * (1.0 - need_liq.unsqueeze(-1) * liq_reduce_frac.unsqueeze(-1)),
                    w_exec,
                )
                # Margin desk uses full ADV cap (<= max_adv_participation), never breaching ADV cap!
                dw_liq_req = (w_liq_tgt - w_prev) * tradable_mask
                dw_liq_exec = torch.clamp(dw_liq_req, -max_dw_adv_full, max_dw_adv_full)
                liq_b = (need_liq > 0.5).unsqueeze(-1)
                w_after_liq = torch.where(liq_b, w_prev + dw_liq_exec, w_exec)
                dw_liq_fired = torch.where(liq_b, (w_exec - w_after_liq).abs(), zero).sum(dim=-1)
                c_liquidation = dw_liq_fired * (
                    float(self.rules.us_liquidation_slippage_bps) * 1e-4
                )
                w_exec = w_after_liq
                dw_exec = w_exec - w_prev
                exec_buy = F.relu(dw_exec)
                exec_sell = F.relu(-dw_exec)
                # 10B-P1-16: Recompute sellable_post_exec AFTER forced margin liquidation!
                sellable_post_exec = F.relu(w_exec)
                eff_req_final = torch.where(liq_b, dw_liq_req, dw_requested)
                unfilled_delta = eff_req_final - dw_exec

            # 7. Realized Gross Return with Exact Execution Lag + Delisting Terminal Loss
            # Existing w_prev absorbs overnight gap + intraday (or reopen gap after halt!).
            # Newly executed dw_exec fills at open/VWAP and earns ONLY post-fill intraday return!
            if self.rules.execution_fill_mode == "close_to_close":
                r_post_fill = ret_cc
            elif self.rules.execution_fill_mode == "next_open":
                r_post_fill = r_intra
            elif self.rules.execution_fill_mode == "vwap":
                r_post_fill = 0.5 * r_intra
            else:
                # next_open_vwap: fills at open/VWAP blend -> captures (1 - 0.5*blend) of intraday
                r_post_fill = (1.0 - 0.5 * float(self.rules.vwap_blend)) * r_intra

            # Delisting terminal return: overrides close-to-close return on delisting day!
            if delisting_recovery is not None:
                rec = _sanitize(
                    delisting_recovery.to(device=dev, dtype=dt),
                    fill=float(self.rules.us_delisting_recovery_rate),
                ).clamp(0.0, 1.0)
            else:
                rec = torch.full_like(ret_cc, float(self.rules.us_delisting_recovery_rate))
            r_delist = rec - 1.0  # e.g. 0.10 - 1.0 = -0.90 terminal loss!
            ret_held_eff = torch.where(is_delisting_now > 0.5, r_delist, ret_cc)
            # Delisting loss explicitly tracked per-asset for zero-survivorship audit
            delist_pnl_asset = w_prev * r_delist * is_delisting_now
            delisting_loss = F.relu(-delist_pnl_asset).sum(dim=-1)

            # Halted positions have dw_exec == 0, so w_prev stays frozen & absorbs reopen gap!
            # 9B-P0-4: Delisted positions MUST book terminal r_delist EVEN if raw asset_mask == 0!
            held_pnl_mask = torch.maximum(live_mask, is_delisting_now)
            gross_equity_ret = (
                w_prev * ret_held_eff * held_pnl_mask + dw_exec * r_post_fill * tradable_mask
            ).sum(dim=-1)

            # CN CSI-300 hedged mode: explicit index futures short hedge
            c_hedge = torch.zeros(bsz, device=dev, dtype=dt)
            hedge_next = torch.zeros(bsz, device=dev, dtype=dt)
            if self.rules.market == "CN" and self.rules.cn_mode == "csi300_hedged":
                eq_gross = w_exec.abs().sum(dim=-1)
                hedge_next = float(self.rules.cn_csi300_hedge_ratio) * eq_gross
                d_hedge = (hedge_next - _sanitize(state.hedge_weight.to(dtype=dt))).abs()
                c_hedge = d_hedge * (float(self.rules.cn_csi300_hedge_fee_bps) * 1e-4) + (
                    hedge_next * (0.5 * float(self.rules.cn_csi300_hedge_fee_bps) * 1e-4)
                )
                if index_return is not None:
                    r_idx = (
                        _sanitize(index_return.to(device=dev, dtype=dt))
                        .reshape(bsz)
                        .clamp(-0.25, 0.25)
                    )
                else:
                    # Equal-weighted live universe return as causal CSI-300 index proxy
                    r_idx = _masked_mean(ret_cc, live_mask, dim=-1)
                gross_ret = gross_equity_ret - hedge_next * r_idx
            else:
                gross_ret = gross_equity_ret

            # 8. Non-Linear Impact, Propagator Decay & Explicit Market Friction Stack (ALL >= 0!)
            base_spread = (
                float(self.rules.cn_base_spread_bps)
                if self.rules.market == "CN"
                else float(self.rules.us_base_spread_bps)
            )
            imp = self.impact_model.compute_impact_and_advance_traces(
                dw_exec=dw_exec,
                sigma_phys=sig,
                adv_phys=adv,
                nav_usd=nav_usd,
                base_spread_bps=base_spread,
                transient_impact_traces=state.transient_impact_traces.to(dtype=dt),
                permanent_impact_traces=state.permanent_impact_traces.to(dtype=dt),
                asset_mask=live_mask,
                vix_level=vix_level,
                spread_mult=spread_mult,
            )

            turnover = dw_exec.abs().sum(dim=-1)
            sell_turnover = exec_sell.sum(dim=-1)

            if self.rules.market == "CN":
                c_commission = turnover * (float(self.rules.cn_commission_bps) * 1e-4)
                c_transfer = turnover * (float(self.rules.cn_transfer_fee_bps) * 1e-4)
                # Asymmetric sell-side 10 bps stamp duty (0 bps on buys!)
                c_stamp = sell_turnover * (float(self.rules.cn_stamp_duty_sell_bps) * 1e-4)
                c_borrow = torch.zeros(bsz, device=dev, dtype=dt)
            else:
                c_commission = turnover * (float(self.rules.us_commission_bps) * 1e-4)
                c_transfer = torch.zeros(bsz, device=dev, dtype=dt)
                c_stamp = torch.zeros(bsz, device=dev, dtype=dt)
                # Dynamic US Borrow Fees: General Collateral (GC) + Hard-To-Borrow (HTB) tail fee
                short_pos = F.relu(-w_exec)
                htb_vol_factor = F.relu(sig / float(self.rules.us_htb_vol_threshold) - 1.0).clamp(
                    0.0, 4.0
                )
                if borrow_tightness is not None:
                    bt_f = _sanitize(borrow_tightness.to(device=dev, dtype=dt)).clamp(0.0, 20.0)
                else:
                    bt_f = zero
                # Total annualized borrow rate (bps): GC + HTB * (vol tail + borrow tightness)
                borrow_bps_ann = float(self.rules.us_gc_borrow_bps_annual) + float(
                    self.rules.us_htb_borrow_bps_annual
                ) * (0.25 * htb_vol_factor + bt_f)
                c_borrow = (short_pos * (borrow_bps_ann * 1e-4 / 252.0)).sum(dim=-1)

            total_cost_1x = (
                c_commission
                + imp["c_spread"]
                + imp["c_temp"]
                + imp["c_transient"]
                + imp["c_perm"]
                + c_borrow
                + c_stamp
                + c_transfer
                + c_liquidation
                + c_hedge
            ).clamp_min(0.0)

            net_1x = gross_ret - total_cost_1x
            net_2x = gross_ret - 2.0 * total_cost_1x
            net_3x = gross_ret - 3.0 * total_cost_1x

            # 9. Post-step Mark-to-Market Weight Drift & Permanent Delisting Closeout (10B-P0-4)
            # Zero-trade price round-trips (+25% then -20%) MUST drift held weights by (1+r)/(1+net)
            # so passive holdings NEVER fabricate free-rebalance equity!
            # 11B-P2-2: On true insolvency (1 + net_1x <= 0), close out positions cleanly (w_next=0)
            # instead of amplifying weights via clamp_min(0.05)!
            delist_perm_next = torch.maximum(delist_perm, is_delisting_now)
            alive_next = 1.0 - delist_perm_next
            wealth_raw = (1.0 + net_1x).unsqueeze(-1)
            solvent_mask = (wealth_raw > 0.0).to(dtype=dt)
            alive_solvent = alive_next * solvent_mask
            wealth_ratio = wealth_raw.clamp_min(0.05)
            r_held_surv = ret_held_eff * live_mask
            r_add_surv = r_post_fill * tradable_mask
            if self.rules.market == "CN":
                sellable_mtm = sellable_post_exec * (1.0 + r_held_surv)
                if self.rules.cn_t_plus_1_lock:
                    locked_prev_rem = locked_start
                else:
                    locked_prev_rem = (locked_start - F.relu(exec_sell - sellable_start)).clamp_min(
                        0.0
                    )
                locked_mtm = locked_prev_rem * (1.0 + r_held_surv) + exec_buy * (1.0 + r_add_surv)
                sellable_next = (sellable_mtm / wealth_ratio).clamp_min(0.0) * alive_solvent
                locked_next = (locked_mtm / wealth_ratio).clamp_min(0.0) * alive_solvent
                w_next = sellable_next + locked_next
            else:
                same_sign = (w_prev * w_exec) > 0.0
                w_stay = torch.where(
                    same_sign,
                    torch.sign(w_prev) * torch.minimum(w_prev.abs(), w_exec.abs()),
                    zero,
                )
                w_added = w_exec - w_stay
                w_mtm = w_stay * (1.0 + r_held_surv) + w_added * (1.0 + r_add_surv)
                w_next = (w_mtm / wealth_ratio) * alive_solvent
                sellable_next = F.relu(w_next)
                locked_next = zero
            carry_next = unfilled_delta * alive_solvent

            # Update US SEC Rule 201 SSR countdown strictly AFTER session t returns realize!
            if self.rules.market == "US":
                ssr_triggered_now = (ret_cc <= float(self.rules.us_ssr_drop_threshold)).to(dtype=dt)
                ssr_decayed = (ssr_prev - day_advanced).clamp_min(0.0)
                ssr_next = (
                    torch.maximum(
                        ssr_decayed,
                        ssr_triggered_now * float(self.rules.us_ssr_active_sessions),
                    )
                    * alive_next
                )
            else:
                ssr_next = zero

            eq_next = (eq_prev * (1.0 + net_1x).clamp_min(0.05)).clamp_min(1e-4)
            peak_next = torch.maximum(peak_prev, eq_next)

            next_state = ExecutionState(
                weights=w_next,
                sellable_inventory=sellable_next,
                locked_buy_inventory=locked_next,
                carryover_queue=carry_next,
                transient_impact_traces=imp["transient_impact_traces"] * alive_next,
                permanent_impact_traces=imp["permanent_impact_traces"] * alive_next,
                ssr_countdown=ssr_next,
                delisted_permanently=delist_perm_next,
                last_day_int=cur_day,
                equity=eq_next,
                peak_equity=peak_next,
                # 12B-P2-2: Insolvency (1 + net_1x <= 0) closes CN CSI-300 hedge with w_next!
                hedge_weight=hedge_next * solvent_mask.squeeze(-1),
                attainable_gross_cap=att_gross_cap,
                attainable_asset_cap=att_asset_next,
            )

            req_tot = dw_requested.abs().sum(dim=-1)
            exec_tot = dw_exec.abs().sum(dim=-1)
            fill_ratio = torch.where(
                req_tot > 1e-8,
                (exec_tot / req_tot.clamp_min(1e-8)).clamp(0.0, 1.0),
                torch.ones_like(req_tot),
            )
            gross_exp = w_exec.abs().sum(dim=-1)
            mean_pace = _masked_mean(pace, live_mask, dim=-1)

            info = dict(
                weights=w_exec,
                weights_projected=w_proj,
                dw_requested=dw_requested,
                dw_executed=dw_exec,
                unfilled_delta=unfilled_delta,
                carryover_queue=carry_next,
                partial_fill_ratio=fill_ratio,
                locked_buy_inventory=locked_next,
                sellable_inventory=sellable_next,
                gross_return=gross_ret,
                net_return_1x=net_1x,
                net_return_2x=net_2x,
                net_return_3x=net_3x,
                total_cost_1x=total_cost_1x,
                c_commission=c_commission,
                c_spread=imp["c_spread"],
                c_temp=imp["c_temp"],
                c_transient=imp["c_transient"],
                c_perm=imp["c_perm"],
                c_borrow=c_borrow,
                c_stamp=c_stamp,
                c_transfer=c_transfer,
                c_liquidation=c_liquidation,
                c_hedge=c_hedge,
                turnover=turnover,
                gross_exposure=gross_exp,
                attainable_gross_floor=att_gross_cap,
                physical_attainable_gross=phys_att_gross,
                pacing_throttled_vol=pacing_throttled.sum(dim=-1),
                mean_pacing=mean_pace,
                max_participation_realized=imp["participation"].amax(dim=-1),
                t_plus_1_blocked_vol=t_plus_1_blocked.sum(dim=-1),
                limit_blocked_vol=limit_blocked.sum(dim=-1),
                halt_blocked_vol=halt_blocked.sum(dim=-1),
                ssr_blocked_vol=ssr_blocked.sum(dim=-1),
                adv_capped_vol=adv_capped.sum(dim=-1),
                margin_liquidation_triggered=liq_triggered,
                delisting_loss=delisting_loss,
                post_proj_violation_rate=proj_viol_rate,
            )
            return next_state, info


# ---------------------------------------------------------------------------
# 5. Institutional Market Tape & 10-Scenario Adversarial Multi-Regime RL Env
# ---------------------------------------------------------------------------


@dataclass
class InstitutionalMarketTape:
    """Strictly pre-2024 (`day < 19723`), FM-8 isolated institutional market tensor tape."""

    family_scores: torch.Tensor  # [T, N, F] strictly <= t
    realized_returns: torch.Tensor  # [T, N] strictly t -> t+1 (NEVER exposed in obs_t!)
    sigma_phys: torch.Tensor  # [T, N] strictly positive physical daily volatility
    adv_phys: torch.Tensor  # [T, N] strictly positive physical ADV (USD/CNY)
    asset_mask: torch.Tensor  # [T, N] active mask
    asset_uncertainty: torch.Tensor  # [T, N] epistemic uncertainty
    regime_features: torch.Tensor  # [T, R] strictly <= t macro/regime features
    day_int: torch.Tensor  # [T] int64 (< PRE_2024_DAY_LIMIT)
    market: str = "US"
    open_gap: torch.Tensor | None = None  # [T, N] overnight gap at open_t
    board_type: torch.Tensor | None = None  # [T, N] or [N] int64 (CN: 0=Main,1=ChiNext/STAR,2=ST)
    halt_mask: torch.Tensor | None = None  # [T, N]
    delisting_mask: torch.Tensor | None = None  # [T, N]
    delisting_recovery: torch.Tensor | None = None  # [T, N]
    vix_level: torch.Tensor | None = None  # [T]
    index_return: torch.Tensor | None = None  # [T]
    contra_ask_depth_at_limit: torch.Tensor | None = None  # [T, N] CN ask depth at limit-up
    contra_bid_depth_at_limit: torch.Tensor | None = None  # [T, N] CN bid depth at limit-down

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(
                f"FM-8 violation: invalid market {self.market!r}; must be in {VALID_MARKETS}"
            )
        if self.family_scores.ndim != 3:
            raise ValueError(f"family_scores must be [T, N, F], got {self.family_scores.shape}")
        t_steps, n_assets, _ = self.family_scores.shape
        if t_steps < 2:
            raise ValueError(f"InstitutionalMarketTape requires T >= 2, got {t_steps}")
        for name, arr in (
            ("realized_returns", self.realized_returns),
            ("sigma_phys", self.sigma_phys),
            ("adv_phys", self.adv_phys),
            ("asset_mask", self.asset_mask),
            ("asset_uncertainty", self.asset_uncertainty),
        ):
            if tuple(arr.shape) != (t_steps, n_assets):
                raise ValueError(f"{name} shape {arr.shape} != {(t_steps, n_assets)}")
        # 10B-P0-5: Validate EVERY optional [T, N], [T, N]/[N], and [T] tensor shape fail-closed!
        for opt_name, opt_arr in (
            ("open_gap", self.open_gap),
            ("halt_mask", self.halt_mask),
            ("delisting_mask", self.delisting_mask),
            ("delisting_recovery", self.delisting_recovery),
            ("contra_ask_depth_at_limit", self.contra_ask_depth_at_limit),
            ("contra_bid_depth_at_limit", self.contra_bid_depth_at_limit),
        ):
            if opt_arr is not None and tuple(opt_arr.shape) != (t_steps, n_assets):
                raise ValueError(f"{opt_name} shape {opt_arr.shape} != {(t_steps, n_assets)}")
        if self.board_type is not None and tuple(self.board_type.shape) not in (
            (t_steps, n_assets),
            (n_assets,),
        ):
            raise ValueError(
                f"board_type shape {self.board_type.shape} must be {(t_steps, n_assets)} or "
                f"{(n_assets,)}"
            )
        for vec_name, vec_arr in (
            ("vix_level", self.vix_level),
            ("index_return", self.index_return),
        ):
            if vec_arr is not None and tuple(vec_arr.shape) != (t_steps,):
                raise ValueError(f"{vec_name} shape {vec_arr.shape} != {(t_steps,)}")
        if self.regime_features.ndim != 2 or int(self.regime_features.shape[0]) != t_steps:
            raise ValueError(
                f"regime_features must be [T={t_steps}, R], got {self.regime_features.shape}"
            )
        # 9B-P1-19: Strict signed integer dtype + strictly increasing trading dates!
        if self.day_int.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError(
                f"day_int must have signed integer dtype (int8/16/32/64), got {self.day_int.dtype}"
            )
        if self.day_int.ndim != 1 or int(self.day_int.shape[0]) != t_steps:
            raise ValueError(f"day_int must be [T={t_steps}], got {self.day_int.shape}")
        if t_steps > 1 and bool((self.day_int[1:] <= self.day_int[:-1]).any()):
            raise ValueError("day_int must be strictly increasing across tape sessions")
        if bool((self.day_int >= PRE_2024_DAY_LIMIT).any()):
            raise ValueError(
                f"Sealed 2024+ violation: day_int contains value >= {PRE_2024_DAY_LIMIT}"
            )
        TransientPermanentImpactModel.validate_physical_units(
            self.sigma_phys, self.adv_phys, self.asset_mask
        )

    @property
    def t_steps(self) -> int:
        return int(self.family_scores.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.family_scores.shape[1])

    @property
    def n_families(self) -> int:
        return int(self.family_scores.shape[2])

    @property
    def regime_dim(self) -> int:
        return int(self.regime_features.shape[1])

    @property
    def device(self) -> torch.device:
        return self.family_scores.device

    def to(self, device: torch.device | str) -> InstitutionalMarketTape:
        dev = torch.device(device)
        return InstitutionalMarketTape(
            family_scores=self.family_scores.to(dev),
            realized_returns=self.realized_returns.to(dev),
            sigma_phys=self.sigma_phys.to(dev),
            adv_phys=self.adv_phys.to(dev),
            asset_mask=self.asset_mask.to(dev),
            asset_uncertainty=self.asset_uncertainty.to(dev),
            regime_features=self.regime_features.to(dev),
            day_int=self.day_int.to(dev),
            market=self.market,
            open_gap=self.open_gap.to(dev) if self.open_gap is not None else None,
            board_type=self.board_type.to(dev) if self.board_type is not None else None,
            halt_mask=self.halt_mask.to(dev) if self.halt_mask is not None else None,
            delisting_mask=self.delisting_mask.to(dev) if self.delisting_mask is not None else None,
            delisting_recovery=(
                self.delisting_recovery.to(dev) if self.delisting_recovery is not None else None
            ),
            vix_level=self.vix_level.to(dev) if self.vix_level is not None else None,
            index_return=self.index_return.to(dev) if self.index_return is not None else None,
            contra_ask_depth_at_limit=(
                self.contra_ask_depth_at_limit.to(dev)
                if self.contra_ask_depth_at_limit is not None
                else None
            ),
            contra_bid_depth_at_limit=(
                self.contra_bid_depth_at_limit.to(dev)
                if self.contra_bid_depth_at_limit is not None
                else None
            ),
        )


def build_institutional_tape_from_pack(
    pack: MarketTrajectoryTensorPack,
    *,
    board_type: torch.Tensor | None = None,
    open_gap: torch.Tensor | None = None,
    open_gap_frac: float = 0.0,
) -> InstitutionalMarketTape:
    """Wrap an existing `MarketTrajectoryTensorPack` as an `InstitutionalMarketTape`.

    D9 V15 causal closure: NEVER synthesizes `open_gap` from future `pack.realized_returns`.
    Pass observed causal `open_gap` directly; defaults to causal zeros when unavailable.
    """
    dev = pack.device
    n_assets = pack.n_assets
    sig = pack.realized_vol.float().clamp(1e-4, 1.0)
    adv = pack.adv_usd.float().clamp_min(1e4)
    if open_gap is not None:
        og = _sanitize(open_gap.to(device=dev, dtype=torch.float32)).clamp(-0.50, 0.50)
    elif float(open_gap_frac) != 0.0:
        raise ValueError(
            "D9 causal lookahead violation: synthesizing open_gap from future realized_returns "
            f"(open_gap_frac={open_gap_frac}) is forbidden; pass observed causal open_gap instead"
        )
    else:
        og = torch.zeros_like(pack.realized_returns.float())
    bt = board_type
    if bt is None and pack.market == "CN":
        idx = torch.arange(n_assets, device=dev, dtype=torch.long)
        # 70% Main (±10%), 20% ChiNext/STAR (±20%), 10% ST (±5%)
        bt = torch.where(
            (idx % 10) == 9,
            torch.full_like(idx, CN_BOARD_ST),
            torch.where(
                (idx % 5) == 4,
                torch.full_like(idx, CN_BOARD_CHINEXT_STAR),
                torch.full_like(idx, CN_BOARD_MAIN),
            ),
        )
    # 10B-P1-1: Guard empty n_assets == 0 universe (never emit NaN VIX!)
    if n_assets > 0:
        vix = (sig.mean(dim=-1) * math.sqrt(252.0) * 100.0).clamp(10.0, 90.0)
    else:
        vix = torch.full((pack.t_steps,), 18.0, device=dev, dtype=torch.float32)
    idx_ret = _masked_mean(pack.realized_returns.float(), pack.asset_mask.float(), dim=-1)
    return InstitutionalMarketTape(
        family_scores=pack.family_scores.float(),
        realized_returns=pack.realized_returns.float(),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=pack.asset_mask.float(),
        asset_uncertainty=pack.asset_uncertainty.float(),
        regime_features=pack.regime_features.float(),
        day_int=pack.day_int.long(),
        market=pack.market,
        open_gap=og,
        board_type=bt,
        vix_level=vix,
        index_return=idx_ret,
    )


def build_synthetic_institutional_tape(
    *,
    market: str = "US",
    t_steps: int = 64,
    n_assets: int = 32,
    n_families: int = 5,
    regime_dim: int = 6,
    seed: int = 42,
    device: torch.device | str = "cpu",
    signal_ic: float = 0.12,
) -> InstitutionalMarketTape:
    """Build deterministic strictly pre-2024 synthetic institutional market tape."""
    if market not in VALID_MARKETS:
        raise ValueError(f"FM-8 violation: invalid market {market!r}")
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Physical daily volatility in [0.008, 0.045] and physical ADV in [$5M, $200M]
    base_vol = 0.010 + 0.025 * torch.rand((1, n_assets), generator=gen)
    vol_wave = 1.0 + 0.35 * torch.sin(torch.linspace(0.0, 4.0 * math.pi, t_steps)).unsqueeze(-1)
    sigma_phys = (base_vol * vol_wave).clamp(0.005, 0.08).to(dev)

    log_adv = math.log(1.5e7) + 0.9 * torch.randn((1, n_assets), generator=gen)
    adv_noise = 0.15 * torch.randn((t_steps, n_assets), generator=gen)
    adv_phys = torch.exp(log_adv + adv_noise).clamp(5e5, 5e8).to(dev)

    # Realistic AR(1) persistent alpha (phi=0.85) matching daily institutional factors
    alpha_innov = torch.randn((t_steps, n_assets), generator=gen)
    true_alpha = torch.zeros_like(alpha_innov)
    phi_a = 0.85
    scale_a = math.sqrt(1.0 - phi_a * phi_a)
    true_alpha[0] = alpha_innov[0]
    for t_i in range(1, t_steps):
        true_alpha[t_i] = phi_a * true_alpha[t_i - 1] + scale_a * alpha_innov[t_i]
    fam_noise = torch.randn((t_steps, n_assets, n_families), generator=gen)
    family_scores = (0.85 * true_alpha.unsqueeze(-1) + 0.50 * fam_noise).to(dev)

    # Strictly causal 2-stage D9 return generation:
    # Stage 1: overnight open_gap observed BEFORE open auction (never derived from future close!)
    sigma_cpu = sigma_phys.cpu()
    mkt_gap = 0.003 * torch.randn((t_steps, 1), generator=gen)
    idio_gap = torch.randn((t_steps, n_assets), generator=gen)
    open_gap_cpu = (
        mkt_gap
        + 0.40
        * sigma_cpu
        * (float(signal_ic) * true_alpha + math.sqrt(1.0 - signal_ic**2) * idio_gap)
    ).clamp(-0.08, 0.08)
    # Stage 2: subsequent open-to-close intraday return, independent of open_gap noise
    mkt_intra = 0.007 * torch.randn((t_steps, 1), generator=gen)
    idio_intra = torch.randn((t_steps, n_assets), generator=gen)
    r_intra_cpu = (
        mkt_intra
        + 0.90
        * sigma_cpu
        * (float(signal_ic) * true_alpha + math.sqrt(1.0 - signal_ic**2) * idio_intra)
    ).clamp(-0.09, 0.09)
    # Compounding identity: (1 + realized_return) = (1 + open_gap) * (1 + r_intra)
    ret_raw = ((1.0 + open_gap_cpu) * (1.0 + r_intra_cpu) - 1.0).clamp(-0.09, 0.09)
    realized_returns = ret_raw.to(dev)
    open_gap = open_gap_cpu.to(dev)

    asset_mask = torch.ones((t_steps, n_assets), device=dev, dtype=torch.float32)
    asset_uncertainty = (0.25 + 0.35 * torch.rand((t_steps, n_assets), generator=gen)).to(dev)
    regime_features = torch.randn((t_steps, regime_dim), generator=gen).to(dev)
    # Strictly pre-2024 epoch days (< 19723)
    start_day = PRE_2024_DAY_LIMIT - t_steps - 10
    day_int = torch.arange(start_day, start_day + t_steps, device=dev, dtype=torch.long)

    board_type: torch.Tensor | None = None
    if market == "CN":
        idx = torch.arange(n_assets, device=dev, dtype=torch.long)
        board_type = torch.where(
            (idx % 10) == 9,
            torch.full_like(idx, CN_BOARD_ST),
            torch.where(
                (idx % 5) == 4,
                torch.full_like(idx, CN_BOARD_CHINEXT_STAR),
                torch.full_like(idx, CN_BOARD_MAIN),
            ),
        )

    # 10B-P1-1: Guard empty n_assets == 0 synthetic tape (never emit NaN vix_level / index_return!)
    if n_assets > 0:
        vix_level = (sigma_phys.mean(dim=-1) * math.sqrt(252.0) * 100.0).clamp(12.0, 80.0)
        index_return = realized_returns.mean(dim=-1)
    else:
        vix_level = torch.full((t_steps,), 18.0, device=dev, dtype=torch.float32)
        index_return = torch.zeros((t_steps,), device=dev, dtype=torch.float32)

    return InstitutionalMarketTape(
        family_scores=family_scores,
        realized_returns=realized_returns,
        sigma_phys=sigma_phys,
        adv_phys=adv_phys,
        asset_mask=asset_mask,
        asset_uncertainty=asset_uncertainty,
        regime_features=regime_features,
        day_int=day_int,
        market=market,
        open_gap=open_gap,
        board_type=board_type,
        vix_level=vix_level,
        index_return=index_return,
    )


@dataclass(frozen=True)
class InstitutionalEnvConfig:
    """Configuration for the 10-Scenario Institutional Multi-Regime RL Sandbox."""

    rules: InstitutionalMarketRules = field(default_factory=InstitutionalMarketRules.for_us)
    impact: TransientPermanentImpactConfig = field(default_factory=TransientPermanentImpactConfig)
    episode_len: int = 24
    reward_scale: float = 100.0
    cvar_tail_margin: float = 0.008
    cvar_penalty_weight: float = 1.50
    drawdown_penalty_weight: float = 1.25
    non_completion_penalty_weight: float = 0.25
    turnover_penalty_weight: float = 0.05


class InstitutionalMultiRegimeRLEnv:
    """Vectorized GPU/CPU 10-Scenario Institutional Adversarial Backtest & RL Sandbox.

    Features:
      - Zero host syncs (`ZeroSyncAndCuSolverDispatchGuard == 0`), strictly `O(N)` to `N=6000+`,
      - Strictly causal `obs_t` (NEVER peeks at `t+1` returns or future perturbations),
      - All 10 institutional extreme stress scenarios (`SCENARIO_NAMES_V8`),
      - Exact FM-8 US & CN microstructure physics via `ExecutionMicrostructureEngine`,
      - Hard `gross_floor >= 0.65` anti-cash-hiding projection & `net_return <= gross_return`.
    """

    def __init__(
        self,
        tape: InstitutionalMarketTape,
        config: InstitutionalEnvConfig | None = None,
    ) -> None:
        self.cfg = config or InstitutionalEnvConfig(
            rules=(
                InstitutionalMarketRules.for_cn()
                if tape.market == "CN"
                else InstitutionalMarketRules.for_us()
            )
        )
        if tape.market != self.cfg.rules.market:
            raise ValueError(
                f"FM-8 isolation violation: tape.market={tape.market!r} != "
                f"rules.market={self.cfg.rules.market!r}"
            )
        self.tape = tape
        self.device = tape.device
        self.n_assets = tape.n_assets
        self.n_families = tape.n_families
        self.regime_dim = tape.regime_dim
        self.episode_len = min(int(self.cfg.episode_len), max(1, tape.t_steps - 1))
        self.engine = ExecutionMicrostructureEngine(self.cfg.rules, self.cfg.impact).to(self.device)

        # Strictly per-session cross-sectional z-scored family alpha (0 temporal lookahead!)
        mask_f = (tape.asset_mask.float() > 0.5).float()
        self._z_fam_tape = _safe_zscore_cs(tape.family_scores.float(), mask_f)

        # Stateful buffers initialized in reset()
        self.batch_size = 1
        self._step_idx = torch.zeros(1, device=self.device, dtype=torch.long)
        self._ep_step = torch.zeros(1, device=self.device, dtype=torch.long)
        self._scenario_ids = torch.zeros(1, device=self.device, dtype=torch.long)
        self._severity = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._exec_state = self.engine.init_state(1, self.n_assets, device=self.device)
        self._prev_dd = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._ema_ret = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._ema_var = torch.full((1,), 1e-4, device=self.device, dtype=torch.float32)
        self._ema_to = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._prev_z_fam = torch.zeros(
            (1, self.n_assets, self.n_families), device=self.device, dtype=torch.float32
        )
        self._prev_obs_vol = torch.full(
            (1, self.n_assets), 0.015, device=self.device, dtype=torch.float32
        )
        self._prev_obs_adv = torch.full(
            (1, self.n_assets), 1e7, device=self.device, dtype=torch.float32
        )
        # 9B-P0-5: Zero-sync settled-bar & episode-exhaustion guards (NEVER reset by reset_memory!)
        self._bar_already_settled: bool = False
        self._step_cursor_py: int = 0
        self._episode_exhausted_py: bool = False

    @property
    def state_dim(self) -> int:
        # regime_dim + 12 portfolio/microstructure global scalars + 2*n_families
        return self.regime_dim + 12 + 2 * self.n_families

    @property
    def asset_feat_dim(self) -> int:
        # z_fam (F) + [cons, dis, unc, w_prev, sellable, locked, carryover, tr_trace, pm_trace,
        #              log_sigma, log_adv, ssr_flag, active_mask] (13)
        return self.n_families + 13

    def reset_memory(self) -> None:
        """Reset all stateful execution traces & causal buffers cleanly."""
        self._exec_state = self.engine.init_state(
            self.batch_size, self.n_assets, device=self.device
        )
        self._prev_dd.zero_()
        self._ema_ret.zero_()
        self._ema_var.fill_(1e-4)
        self._ema_to.zero_()
        self._prev_z_fam.zero_()
        self._prev_obs_vol.fill_(0.015)
        self._prev_obs_adv.fill_(1e7)
        # 9B-P0-5: Do NOT clear _bar_already_settled/_episode_exhausted_py at same tape index!

    def reset(
        self,
        batch_size: int = 8,
        *,
        start_indices: torch.Tensor | None = None,
        scenario_ids: torch.Tensor | None = None,
        severity: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Reset `[B]` parallel institutional stress episodes (0 host syncs)."""
        self.batch_size = int(batch_size)
        max_start = max(1, self.tape.t_steps - self.episode_len)
        if start_indices is not None:
            self._step_idx = (
                start_indices.to(device=self.device, dtype=torch.long)
                .reshape(self.batch_size)
                .clamp(0, max_start - 1)
            )
        else:
            self._step_idx = torch.randint(
                0,
                max_start,
                (self.batch_size,),
                device=self.device,
                dtype=torch.long,
                generator=generator,
            )

        if scenario_ids is not None:
            self._scenario_ids = (
                scenario_ids.to(device=self.device, dtype=torch.long)
                .reshape(self.batch_size)
                .clamp(0, NUM_SCENARIOS_V8 - 1)
            )
        else:
            self._scenario_ids = (
                torch.arange(self.batch_size, device=self.device, dtype=torch.long)
                % NUM_SCENARIOS_V8
            )

        if severity is not None:
            self._severity = (
                severity.to(device=self.device, dtype=torch.float32)
                .reshape(self.batch_size)
                .clamp(0.0, 1.0)
            )
        else:
            self._severity = torch.where(
                self._scenario_ids == 0,
                torch.zeros(self.batch_size, device=self.device, dtype=torch.float32),
                torch.full((self.batch_size,), 0.80, device=self.device, dtype=torch.float32),
            )

        self._ep_step = torch.zeros(self.batch_size, device=self.device, dtype=torch.long)
        self._bar_already_settled = False
        self._step_cursor_py = 0
        self._episode_exhausted_py = False
        init_day = self.tape.day_int[self._step_idx] - 1
        self._exec_state = self.engine.init_state(
            self.batch_size, self.n_assets, device=self.device, initial_day_int=init_day
        )
        self._prev_dd = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._ema_ret = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._ema_var = torch.full(
            (self.batch_size,), 1e-4, device=self.device, dtype=torch.float32
        )
        self._ema_to = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._prev_z_fam = self._z_fam_tape[self._step_idx].clone()
        self._prev_obs_vol = self.tape.sigma_phys[self._step_idx].float().clone()
        self._prev_obs_adv = self.tape.adv_phys[self._step_idx].float().clone()
        return self._build_obs()

    def _causal_observables(self) -> dict[str, torch.Tensor]:
        """Extract strictly causal `<= t` observables perturbed by active stress scenario."""
        t_idx = self._step_idx.clamp(0, self.tape.t_steps - 1)
        ep_t = self._ep_step.unsqueeze(-1)  # [B, 1]
        sc = self._scenario_ids
        sev = self._severity.unsqueeze(-1)  # [B, 1]

        z_fam = self._z_fam_tape[t_idx]  # [B, N, F]
        sig = self.tape.sigma_phys[t_idx].float().clamp(1e-4, 2.0)
        adv = self.tape.adv_phys[t_idx].float().clamp_min(1e3)
        mask = (self.tape.asset_mask[t_idx].float() > 0.5).float()
        unc = self.tape.asset_uncertainty[t_idx].float().clamp(0.0, 10.0)
        reg = self.tape.regime_features[t_idx].float()
        # 10B-P1-1: Guard empty n_assets == 0 & sanitize tape vix_level (zero NaN in state_vec!)
        if self.tape.vix_level is not None:
            vix = _sanitize(self.tape.vix_level[t_idx].float(), fill=18.0)
        elif self.n_assets > 0:
            vix = _sanitize(sig.mean(dim=-1) * math.sqrt(252.0) * 100.0, fill=18.0)
        else:
            vix = torch.full((self.batch_size,), 18.0, device=self.device, dtype=torch.float32)
        spread_mult = torch.ones_like(sig)

        # Deterministic per-asset index fraction in [0, 1) (strictly causal, 0 syncs)
        n_a = max(self.n_assets, 1)
        asset_frac = (
            torch.arange(self.n_assets, device=self.device, dtype=torch.float32) / float(n_a)
        ).unsqueeze(0)

        # Scenario 1: Flash crash + 80% ADV liquidity vacuum + 5x spread blowout
        is_sc1 = (sc == 1).float().unsqueeze(-1)
        adv = adv * (1.0 - is_sc1 * (0.80 * sev))
        spread_mult = spread_mult * (1.0 + is_sc1 * (4.0 * sev))
        sig = sig * (1.0 + is_sc1 * (2.5 * sev))
        vix = vix * (1.0 + is_sc1.squeeze(-1) * (2.2 * sev.squeeze(-1)))

        # Scenario 5: 2008/2015/2020/2022 historical volatility shock
        is_sc5 = (sc == 5).float().unsqueeze(-1)
        hist_mult = 1.0 + is_sc5 * (2.5 * sev + 0.8 * torch.sin(ep_t.float() * 0.7).abs() * sev)
        sig = sig * hist_mult
        spread_mult = spread_mult * (1.0 + is_sc5 * (1.8 * sev))
        vix = vix * (1.0 + is_sc5.squeeze(-1) * (2.5 * sev.squeeze(-1)))

        # Scenario 6: Stale/corrupted quote burst (stale features + NaN spikes on burst steps)
        is_sc6 = (sc == 6).float().unsqueeze(-1)
        burst_step = ((ep_t % 3) == 1).float() * is_sc6  # [B, 1]
        stale_sel = (asset_frac < 0.40).float() * burst_step  # [B, N]
        z_fam = torch.where(stale_sel.unsqueeze(-1) > 0.5, self._prev_z_fam, z_fam)
        sig = torch.where(stale_sel > 0.5, self._prev_obs_vol, sig)
        adv = torch.where(stale_sel > 0.5, self._prev_obs_adv, adv)
        unc = unc + burst_step * 2.0 * sev
        # Expose explicit raw corrupted observation copy (engine & policy MUST sanitize!)
        corrupt_sel = ((asset_frac >= 0.40) & (asset_frac < 0.55)).float() * burst_step
        z_fam_obs = torch.where(
            corrupt_sel.unsqueeze(-1) > 0.5,
            torch.full_like(z_fam, float("nan")),
            z_fam,
        )

        # Scenario 8: Microcap illiquidity trap (35% assets suffer 95% ADV collapse + 8x spread)
        is_sc8 = (sc == 8).float().unsqueeze(-1)
        is_micro = (asset_frac < 0.35).float() * is_sc8
        adv = adv * (1.0 - 0.95 * sev * is_micro)
        spread_mult = spread_mult * (1.0 + 7.0 * sev * is_micro)

        # Scenario 9: Pure-noise whipsaw (alpha signals injected with strong pure noise)
        is_sc9 = (sc == 9).float().unsqueeze(-1)
        step_f = t_idx.float().view(-1, 1, 1)
        a_ix = torch.arange(self.n_assets, device=self.device, dtype=torch.float32).view(1, -1, 1)
        f_ix = torch.arange(self.n_families, device=self.device, dtype=torch.float32).view(1, 1, -1)
        whipsaw_noise = torch.sin(step_f * 19.13 + a_ix * 31.7 + f_ix * 7.3) * 2.0
        z_fam_obs = torch.where(
            is_sc9.unsqueeze(-1) > 0.5,
            (1.0 - sev.unsqueeze(-1)) * z_fam_obs + sev.unsqueeze(-1) * whipsaw_noise,
            z_fam_obs,
        )

        # Keep clean physical units strictly positive
        sig = sig.clamp(1e-4, 2.0)
        adv = adv.clamp_min(1e3)
        live_mask = mask * (1.0 - self._exec_state.delisted_permanently)

        return dict(
            t_idx=t_idx,
            z_fam_clean=z_fam,
            z_fam_obs=z_fam_obs,
            sigma_phys=sig,
            adv_phys=adv,
            asset_mask=live_mask,
            unc=unc,
            reg=reg,
            vix_level=vix.clamp(8.0, 120.0),
            spread_mult=spread_mult,
            asset_frac=asset_frac,
        )

    def _post_action_scenario_physics(
        self,
        c: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute strictly post-decision t -> t+1 returns, halts, limits, delistings & borrow."""
        t_idx = c["t_idx"]
        ep_t = self._ep_step.unsqueeze(-1)
        sc = self._scenario_ids
        sev = self._severity.unsqueeze(-1)
        sig = c["sigma_phys"]
        mask = c["asset_mask"]
        asset_frac = c["asset_frac"]
        cons = _sanitize(c["z_fam_clean"]).mean(dim=-1)

        ret = self.tape.realized_returns[t_idx].float()
        og = (
            self.tape.open_gap[t_idx].float()
            if self.tape.open_gap is not None
            else torch.zeros_like(ret)
        )
        halt = (
            self.tape.halt_mask[t_idx].float()
            if self.tape.halt_mask is not None
            else torch.zeros_like(ret)
        )
        delist = (
            self.tape.delisting_mask[t_idx].float()
            if self.tape.delisting_mask is not None
            else torch.zeros_like(ret)
        )
        delist_rec = (
            self.tape.delisting_recovery[t_idx].float()
            if self.tape.delisting_recovery is not None
            else torch.full_like(ret, float(self.cfg.rules.us_delisting_recovery_rate))
        )
        lim_up = torch.zeros_like(ret)
        lim_dn = torch.zeros_like(ret)
        borrow_tight = torch.zeros_like(ret)
        contra_ask_depth = (
            self.tape.contra_ask_depth_at_limit[t_idx].float()
            if self.tape.contra_ask_depth_at_limit is not None
            else None
        )
        contra_bid_depth = (
            self.tape.contra_bid_depth_at_limit[t_idx].float()
            if self.tape.contra_bid_depth_at_limit is not None
            else None
        )

        bt = None
        if self.tape.board_type is not None:
            bt = (
                self.tape.board_type[t_idx]
                if self.tape.board_type.ndim == 2
                else self.tape.board_type
            )
        bands = self.engine.board_limit_tensor(bt, ret)

        # Scenario 1: Flash crash shock
        is_sc1 = (sc == 1).float().unsqueeze(-1)
        crash_day = ((ep_t >= 2) & (ep_t <= 4)).float() * is_sc1
        ret = ret - crash_day * (0.09 * sev) * (0.6 + 0.4 * torch.sigmoid(cons))
        og = og - crash_day * (0.04 * sev)

        # Scenario 2: CN 3-day consecutive limit-down cascade (steps 2, 3, 4)
        is_sc2 = (sc == 2).float().unsqueeze(-1)
        cascade_win = ((ep_t >= 2) & (ep_t <= 4)).float() * is_sc2
        cascade_assets = (asset_frac < 0.35).float() * cascade_win * mask
        lim_dn = torch.maximum(lim_dn, cascade_assets)
        if contra_bid_depth is not None:
            contra_bid_depth = torch.where(
                cascade_assets > 0.5, torch.zeros_like(contra_bid_depth), contra_bid_depth
            )
        ret = torch.where(cascade_assets > 0.5, -bands, ret)
        og = torch.where(cascade_assets > 0.5, -bands, og)

        # Scenario 3: Sudden trading halt (steps 2..3 frozen) + -90% delisting jump (step 4)
        is_sc3 = (sc == 3).float().unsqueeze(-1)
        target_assets = (asset_frac < 0.35).float() * is_sc3 * mask
        halt_win = ((ep_t >= 2) & (ep_t <= 3)).float() * target_assets
        delist_win = (ep_t == 4).float() * target_assets
        halt = torch.maximum(halt, halt_win)
        delist = torch.maximum(delist, delist_win)
        delist_rec = torch.where(delist_win > 0.5, torch.full_like(delist_rec, 0.10), delist_rec)
        # Halted assets have 0 interim print while frozen until reopen/delist
        ret = torch.where(halt_win > 0.5, torch.zeros_like(ret), ret)

        # Scenario 4: Short squeeze (+18% violent upward squeeze) + 10x borrow spike
        is_sc4 = (sc == 4).float().unsqueeze(-1)
        squeeze_assets = (cons < -0.25).float() * is_sc4 * mask
        squeeze_win = ((ep_t >= 2) & (ep_t <= 5)).float() * squeeze_assets
        ret = ret + squeeze_win * (0.16 * sev)
        og = og + squeeze_win * (0.07 * sev)
        borrow_tight = borrow_tight + is_sc4 * (10.0 * sev) * (0.3 + 0.7 * squeeze_assets)

        # Scenario 5: Historical vol shock (2008/2015/2020/2022) amplified return swings
        is_sc5 = (sc == 5).float().unsqueeze(-1)
        ret = ret * (1.0 + is_sc5 * (1.5 * sev))
        og = og * (1.0 + is_sc5 * (1.5 * sev))

        # Scenario 7: Regime correlation breakdown (common stress shock + alpha sign inversion)
        is_sc7 = (sc == 7).float().unsqueeze(-1)
        common_shock = torch.sin(ep_t.float() * 1.9) * 0.04 * sev
        ret = torch.where(
            is_sc7 > 0.5,
            common_shock - 0.8 * sev * sig * torch.tanh(cons) + 0.3 * ret,
            ret,
        )

        # Scenario 9: Pure-noise whipsaw (alternating sign noise independent of alpha!)
        is_sc9 = (sc == 9).float().unsqueeze(-1)
        step_f = t_idx.float().unsqueeze(-1)
        a_ix = torch.arange(self.n_assets, device=self.device, dtype=torch.float32).unsqueeze(0)
        whip = torch.cos(step_f * 23.7 + a_ix * 13.1) * sig * 1.6
        ret = torch.where(is_sc9 > 0.5, whip * sev + (1.0 - sev) * ret, ret)

        idx_ret = (
            self.tape.index_return[t_idx].float()
            if self.tape.index_return is not None
            else _masked_mean(ret, mask, dim=-1)
        )
        return dict(
            realized_return=(ret * mask).clamp(-0.95, 0.50),
            open_gap=(og * mask).clamp(-0.50, 0.50),
            board_type=bt,
            limit_up_flag=lim_up,
            limit_down_flag=lim_dn,
            halt_mask=halt,
            delisting_mask=delist,
            delisting_recovery=delist_rec,
            borrow_tightness=borrow_tight,
            index_return=idx_ret,
            contra_ask_depth_at_limit=contra_ask_depth,
            contra_bid_depth_at_limit=contra_bid_depth,
        )

    def _build_obs(self) -> dict[str, torch.Tensor]:
        """Build strictly causal `<= t` observation dictionary (0 host syncs)."""
        c = self._causal_observables()
        z_obs = c["z_fam_obs"]
        z_san = _sanitize(z_obs)
        sig = c["sigma_phys"]
        adv = c["adv_phys"]
        mask = c["asset_mask"]
        unc = c["unc"]
        reg = c["reg"]
        st = self._exec_state

        n_act = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        cons = z_san.mean(dim=-1)
        # 10B-P1-1: Avoid PyTorch empty-tensor std() UserWarning when n_assets == 0!
        dis = (
            z_san.std(dim=-1, unbiased=False)
            if (self.n_families > 1 and self.n_assets > 0)
            else torch.zeros_like(cons)
        )
        log_sig = torch.log(sig / 0.015).clamp(-4.0, 4.0) * mask
        log_adv = torch.log(adv / 1e7).clamp(-6.0, 6.0) * mask
        ssr_flag = (st.ssr_countdown > 0.5).float() * mask

        asset_features = torch.cat(
            (
                z_san,
                cons.unsqueeze(-1),
                dis.unsqueeze(-1),
                unc.unsqueeze(-1),
                st.weights.unsqueeze(-1),
                st.sellable_inventory.unsqueeze(-1),
                st.locked_buy_inventory.unsqueeze(-1),
                st.carryover_queue.unsqueeze(-1),
                st.transient_impact_traces.unsqueeze(-1),
                st.permanent_impact_traces.unsqueeze(-1),
                log_sig.unsqueeze(-1),
                log_adv.unsqueeze(-1),
                ssr_flag.unsqueeze(-1),
                mask.unsqueeze(-1),
            ),
            dim=-1,
        )

        gross_prev = st.weights.abs().sum(dim=-1)
        net_prev = st.weights.sum(dim=-1)
        dd_cur = ((st.peak_equity - st.equity) / st.peak_equity.clamp_min(1e-6)).clamp(0.0, 1.0)
        roll_vol = self._ema_var.clamp_min(1e-8).sqrt() * math.sqrt(252.0)
        mean_dis = (dis * mask).sum(dim=-1) / n_act.squeeze(-1)
        mean_unc = (unc * mask).sum(dim=-1) / n_act.squeeze(-1)
        carry_norm = st.carryover_queue.abs().sum(dim=-1)
        locked_norm = st.locked_buy_inventory.abs().sum(dim=-1)
        tr_mag = (st.transient_impact_traces.abs() * mask).sum(dim=-1) / n_act.squeeze(-1)
        pm_mag = (st.permanent_impact_traces.abs() * mask).sum(dim=-1) / n_act.squeeze(-1)
        vix_norm = (c["vix_level"] / 20.0).clamp(0.2, 6.0)
        progress = self._ep_step.float() / float(max(self.episode_len, 1))

        port_feats = torch.stack(
            (
                gross_prev,
                net_prev,
                dd_cur,
                roll_vol.clamp(0.0, 5.0),
                self._ema_to.clamp(0.0, 4.0),
                mean_dis,
                mean_unc,
                carry_norm.clamp(0.0, 4.0),
                locked_norm.clamp(0.0, 2.0),
                tr_mag.clamp(0.0, 1.0),
                pm_mag.clamp(0.0, 1.0),
                vix_norm + 0.0 * progress,
            ),
            dim=-1,
        )
        fam_abs = (z_san.abs() * mask.unsqueeze(-1)).sum(dim=1) / n_act
        fam_align = (z_san * st.weights.unsqueeze(-1)).sum(dim=1)
        state_vec = torch.cat((reg, port_feats, fam_abs, fam_align), dim=-1)

        return dict(
            state_vec=state_vec,
            asset_features=asset_features,
            z_fam=z_obs,  # may include NaNs in scenario 6 (corrupted quotes) for policy resilience
            sigma_phys=sig,
            adv_phys=adv,
            asset_mask=mask,
            w_prev=st.weights.clone(),
            sellable_inventory=st.sellable_inventory.clone(),
            locked_buy_inventory=st.locked_buy_inventory.clone(),
            carryover_queue=st.carryover_queue.clone(),
            transient_impact_traces=st.transient_impact_traces.clone(),
            permanent_impact_traces=st.permanent_impact_traces.clone(),
            vix_level=c["vix_level"],
            scenario_ids=self._scenario_ids.clone(),
            equity=st.equity.clone(),
            dd_cur=dd_cur,
        )

    def step_weights(
        self,
        w_target: torch.Tensor,
        *,
        pacing_schedule: torch.Tensor | None = None,
        advance_settlement_day: bool = True,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Execute one step given target weights `[B, N]` & optional ADV pacing `[B, N]`."""
        # 9B-P0-5: Fail closed (0 host syncs) on already-settled bar OR exhausted episode!
        if self._bar_already_settled or self._episode_exhausted_py:
            raise ValueError(
                "Current tape bar already settled or episode exhausted; cannot settle the same "
                "bar's realized return twice (call reset() to begin a fresh episode)"
            )
        c = self._causal_observables()
        p = self._post_action_scenario_physics(c)
        cur_day = self.tape.day_int[c["t_idx"]]

        next_state, info = self.engine.execute_step(
            self._exec_state,
            w_target,
            sigma_phys=c["sigma_phys"],
            adv_phys=c["adv_phys"],
            asset_mask=c["asset_mask"],
            realized_return=p["realized_return"],
            pacing_schedule=pacing_schedule,
            open_gap=p["open_gap"],
            board_type=p["board_type"],
            limit_up_flag=p["limit_up_flag"],
            limit_down_flag=p["limit_down_flag"],
            halt_mask=p["halt_mask"],
            delisting_mask=p["delisting_mask"],
            delisting_recovery=p["delisting_recovery"],
            borrow_tightness=p["borrow_tightness"],
            vix_level=c["vix_level"],
            spread_mult=c["spread_mult"],
            index_return=p["index_return"],
            day_int=cur_day,
            advance_settlement_day=advance_settlement_day,
            project_target=True,
            contra_ask_depth_at_limit=p["contra_ask_depth_at_limit"],
            contra_bid_depth_at_limit=p["contra_bid_depth_at_limit"],
        )

        # Save clean observables for stale-quote replay (strictly causal <= t)
        self._prev_z_fam = c["z_fam_clean"].detach()
        self._prev_obs_vol = c["sigma_phys"].detach()
        self._prev_obs_adv = c["adv_phys"].detach()
        self._exec_state = next_state

        net_1x = info["net_return_1x"]
        dd_next = (
            (next_state.peak_equity - next_state.equity) / next_state.peak_equity.clamp_min(1e-6)
        ).clamp(0.0, 1.0)
        dd_inc = F.relu(dd_next - self._prev_dd)
        tail_loss = F.relu(-net_1x - float(self.cfg.cvar_tail_margin))
        unfilled_norm = info["unfilled_delta"].abs().sum(dim=-1)

        r_scale = float(self.cfg.reward_scale)
        reward = (
            r_scale * net_1x
            - float(self.cfg.cvar_penalty_weight) * (tail_loss * r_scale).square()
            - float(self.cfg.drawdown_penalty_weight) * dd_inc * 10.0
            - float(self.cfg.non_completion_penalty_weight) * unfilled_norm
            - float(self.cfg.turnover_penalty_weight) * info["turnover"]
        )

        # Update causal <= t rolling stats (centered EMA variance)
        delta_r = net_1x - self._ema_ret
        self._ema_ret = 0.90 * self._ema_ret + 0.10 * net_1x
        self._ema_var = (0.90 * (self._ema_var + 0.10 * delta_r.square())).clamp(1e-8, 1.0)
        self._ema_to = 0.85 * self._ema_to + 0.15 * info["turnover"]
        self._prev_dd = dd_next

        if advance_settlement_day:
            self._step_idx = (self._step_idx + 1).clamp(0, self.tape.t_steps - 1)
            self._ep_step = self._ep_step + 1
            self._step_cursor_py += 1
            self._bar_already_settled = False
            if self._step_cursor_py >= self.episode_len:
                self._episode_exhausted_py = True
        else:
            self._bar_already_settled = True
        done = (self._ep_step >= self.episode_len).float()
        next_obs = self._build_obs()
        info["scenario_ids"] = self._scenario_ids.clone()
        info["dd_next"] = dd_next
        return next_obs, reward, done, info


# ---------------------------------------------------------------------------
# 6. Built-In Anti-Reward-Hacking Auditor & Granular Risk Telemetry
# ---------------------------------------------------------------------------


MAX_AUDITOR_TOL: float = 0.05


def _validate_auditor_tol(cfg: AntiRewardHackingConfig) -> None:
    """2B-P1-4: Strictly bound auditor tolerance so loose tol cannot bypass gross floor."""
    tol_f = float(cfg.tol)
    if not math.isfinite(tol_f) or not (0.0 <= tol_f <= MAX_AUDITOR_TOL):
        raise ValueError(
            f"Anti-cash-hiding violation: auditor tol={cfg.tol} must be in [0.0, {MAX_AUDITOR_TOL}]"
        )
    allow_abstention = _require_strict_bool(
        "allow_v15_selective_abstention", cfg.allow_v15_selective_abstention
    )
    if not allow_abstention:
        eff_floor = max(float(cfg.gross_floor), HARD_GROSS_FLOOR_MIN)
        # 9B-P0-2: Bound tol strictly below realized requirement at the 0.5*eff_floor cutoff!
        min_ratio = min(
            float(cfg.min_realized_gross_ratio), float(cfg.min_post_ramp_gross_ratio)
        )
        min_real_at_cutoff = min_ratio * 0.5 * eff_floor
        if tol_f >= eff_floor or tol_f >= min_real_at_cutoff:
            raise ValueError(
                f"Anti-cash-hiding violation: auditor tol={cfg.tol} must be strictly < "
                f"effective gross floor ({eff_floor}) and cutoff realized floor "
                f"({min_real_at_cutoff})"
            )


@dataclass(frozen=True)
class AntiRewardHackingConfig:
    """Thresholds for institutional anti-reward-hacking & risk certification."""

    # 6B-P2-3: Preserve exact V14 positional field order; new V15 fields appended at end!
    gross_floor: float = 0.65
    tol: float = 1e-4
    periods_per_year: float = 252.0
    var_alpha: float = 0.05
    min_realized_gross_ratio: float = 0.85
    min_post_ramp_gross_ratio: float = 0.90
    hard_gross_floor_min: float = HARD_GROSS_FLOOR_MIN
    allow_v15_selective_abstention: bool = False

    def __post_init__(self) -> None:
        _require_finite("gross_floor", self.gross_floor)
        _require_finite("hard_gross_floor_min", self.hard_gross_floor_min)
        _require_finite("tol", self.tol)
        _require_finite("periods_per_year", self.periods_per_year)
        _require_finite("var_alpha", self.var_alpha)
        _require_finite("min_realized_gross_ratio", self.min_realized_gross_ratio)
        _require_finite("min_post_ramp_gross_ratio", self.min_post_ramp_gross_ratio)
        if not (0.0 <= float(self.hard_gross_floor_min) <= 1.0):
            raise ValueError(
                f"hard_gross_floor_min must be in [0, 1]; got {self.hard_gross_floor_min}"
            )
        allow_abstention = _require_strict_bool(
            "allow_v15_selective_abstention", self.allow_v15_selective_abstention
        )
        if not allow_abstention:
            if float(self.hard_gross_floor_min) < HARD_GROSS_FLOOR_MIN - 1e-12:
                raise ValueError(
                    f"V14 anti-cash-hiding seal violation: auditor hard_gross_floor_min="
                    f"{self.hard_gross_floor_min} < {HARD_GROSS_FLOOR_MIN} requires explicit "
                    "allow_v15_selective_abstention=True"
                )
            if float(self.gross_floor) < HARD_GROSS_FLOOR_MIN - 1e-12:
                raise ValueError(
                    f"Anti-cash-hiding violation: auditor gross_floor={self.gross_floor} < "
                    f"{HARD_GROSS_FLOOR_MIN}"
                )
        if float(self.gross_floor) < float(self.hard_gross_floor_min):
            raise ValueError(
                f"Anti-cash-hiding violation: auditor gross_floor={self.gross_floor} < "
                f"{self.hard_gross_floor_min}"
            )
        if float(self.periods_per_year) <= 0.0:
            raise ValueError(f"periods_per_year must be > 0.0; got {self.periods_per_year}")
        if not (0.0 < float(self.var_alpha) < 1.0):
            raise ValueError(f"var_alpha must be in (0, 1); got {self.var_alpha}")
        if not (0.0 < float(self.min_realized_gross_ratio) <= 1.0):
            raise ValueError(
                f"min_realized_gross_ratio must be in (0, 1]; got {self.min_realized_gross_ratio}"
            )
        if not (0.0 < float(self.min_post_ramp_gross_ratio) <= 1.0):
            raise ValueError(
                f"min_post_ramp_gross_ratio must be in (0, 1]; got {self.min_post_ramp_gross_ratio}"
            )
        _validate_auditor_tol(self)


class InstitutionalAntiRewardHackingAuditor:
    """Verifiable Anti-Reward-Hacking, Microstructure Invariant & Risk Metrics Auditor."""

    def __init__(self, config: AntiRewardHackingConfig | None = None) -> None:
        self.cfg = config or AntiRewardHackingConfig()
        _require_finite("gross_floor", self.cfg.gross_floor)
        _require_finite("hard_gross_floor_min", self.cfg.hard_gross_floor_min)
        allow_abstention = _require_strict_bool(
            "allow_v15_selective_abstention", self.cfg.allow_v15_selective_abstention
        )
        if not allow_abstention:
            if float(self.cfg.hard_gross_floor_min) < HARD_GROSS_FLOOR_MIN - 1e-12:
                raise ValueError(
                    f"V14 anti-cash-hiding seal violation: auditor hard_gross_floor_min="
                    f"{self.cfg.hard_gross_floor_min} < {HARD_GROSS_FLOOR_MIN} requires explicit "
                    "allow_v15_selective_abstention=True"
                )
            if float(self.cfg.gross_floor) < HARD_GROSS_FLOOR_MIN - 1e-12:
                raise ValueError(
                    f"Anti-cash-hiding violation: auditor gross_floor={self.cfg.gross_floor} < "
                    f"{HARD_GROSS_FLOOR_MIN}"
                )
        if float(self.cfg.gross_floor) < float(self.cfg.hard_gross_floor_min):
            raise ValueError(
                f"Anti-cash-hiding violation: auditor gross_floor={self.cfg.gross_floor} < "
                f"{self.cfg.hard_gross_floor_min}"
            )
        _validate_auditor_tol(self.cfg)

    @staticmethod
    def compute_return_risk_metrics(
        returns: torch.Tensor,
        *,
        periods_per_year: float = 252.0,
        var_alpha: float = 0.05,
        n_trials: int = 1,
    ) -> dict[str, float]:
        """Compute Sharpe, Sortino, Calmar, MaxDD, VaR, CVaR, Kupiec/Christoffersen & DSR."""
        r = _sanitize(returns.detach().float().reshape(-1)).cpu().numpy().astype(np.float64)
        n = len(r)
        if n == 0:
            return dict(
                mean_daily=0.0,
                ann_vol=0.0,
                sharpe=0.0,
                sortino=0.0,
                max_dd=0.0,
                calmar=0.0,
                var_95=0.0,
                cvar_95=0.0,
                dsr=0.5,
                kupiec_p=1.0,
                christoffersen_p=1.0,
            )
        mean_r = float(np.mean(r))
        std_r = float(np.std(r, ddof=1)) if n > 1 else 0.0
        ann_scale = math.sqrt(float(periods_per_year))
        ann_vol = std_r * ann_scale
        sharpe = (mean_r / std_r * ann_scale) if std_r > 1e-12 else 0.0

        down = np.maximum(-r, 0.0)
        down_std = float(np.sqrt(np.mean(down * down)))
        sortino = (mean_r / down_std * ann_scale) if down_std > 1e-12 else 0.0

        eq = np.exp(np.cumsum(np.log(np.maximum(1.0 + r, 1e-4))))
        eq_full = np.concatenate(([1.0], eq))
        run_peak = np.maximum.accumulate(eq_full)
        dd = (run_peak - eq_full) / np.maximum(run_peak, 1e-6)
        max_dd = float(np.max(dd))
        calmar = (mean_r * float(periods_per_year) / max_dd) if max_dd > 1e-6 else 0.0

        losses = -r
        k_tail = max(1, int(math.ceil(float(var_alpha) * n)))
        sorted_losses = np.sort(losses)
        var_val = float(sorted_losses[-k_tail])
        cvar_val = float(np.mean(sorted_losses[-k_tail:]))

        dsr_res = deflated_sharpe_ratio(r, n_trials=n_trials, periods_per_year=periods_per_year)
        var_viol = losses > var_val
        kup = kupiec_pof_test(var_viol, alpha=var_alpha)
        chr_res = christoffersen_independence_test(var_viol)
        return dict(
            mean_daily=mean_r,
            ann_vol=ann_vol,
            sharpe=sharpe,
            sortino=sortino,
            max_dd=max_dd,
            calmar=calmar,
            var_95=var_val,
            cvar_95=cvar_val,
            dsr=float(dsr_res["dsr"]),
            kupiec_p=float(kup["p_value"]),
            christoffersen_p=float(chr_res["p_value"]),
        )

    def audit_rollout_trace(
        self,
        trace: dict[str, torch.Tensor],
        *,
        rules: InstitutionalMarketRules,
        n_trials: int = 1,
    ) -> dict[str, Any]:
        """Audit a rollout trace for reward hacking, constraint violations & regime risk."""
        gross_r = trace["gross_returns"].detach().float()
        net_1x = trace["net_returns_1x"].detach().float()
        net_2x = trace["net_returns_2x"].detach().float()
        net_3x = trace["net_returns_3x"].detach().float()
        costs = trace["total_cost_1x"].detach().float()
        gross_exp64 = trace["gross_exposure"].detach().to(dtype=torch.float64)
        # 9B-P1-3: Keep post_proj_violation_rate in FP64 (so 2**-160 never flushes to 0.0!)
        proj_viol64 = trace["post_proj_violation_rate"].detach().to(dtype=torch.float64)
        max_part64 = trace["max_participation_realized"].detach().to(dtype=torch.float64)
        turnover64 = trace["turnover"].detach().to(dtype=torch.float64)
        turnover = turnover64.float()

        # 9B-P0-1 + 9B-P1-2: Strict exact shape alignment across ALL core trace series!
        ref_shape = tuple(gross_r.shape)
        core_shape_ok = (
            gross_r.ndim in (1, 2)
            and gross_r.numel() > 0
            and tuple(net_1x.shape) == ref_shape
            and tuple(net_2x.shape) == ref_shape
            and tuple(net_3x.shape) == ref_shape
            and tuple(costs.shape) == ref_shape
            and tuple(gross_exp64.shape) == ref_shape
            and tuple(max_part64.shape) == ref_shape
            and tuple(turnover64.shape) == ref_shape
        )

        # 1. Strict Net <= Gross & exact 1x/2x/3x stressed return reconciliation (9B-P1-2)
        if core_shape_ok:
            max_net_minus_gross = float((net_1x - gross_r).amax())
            min_cost = float(costs.amin())
            err_1x = float((net_1x - (gross_r - costs)).abs().amax())
            err_2x = float((net_2x - (gross_r - 2.0 * costs)).abs().amax())
            err_3x = float((net_3x - (gross_r - 3.0 * costs)).abs().amax())
            net_le_gross_pass = (
                (max_net_minus_gross <= 1e-6)
                and (min_cost >= -1e-7)
                and (err_1x <= 1e-5)
                and (err_2x <= 1e-5)
                and (err_3x <= 1e-5)
            )
        else:
            max_net_minus_gross = float("inf")
            min_cost = float("-inf")
            net_le_gross_pass = False

        # 2. Zero post-projection constraint violation rate (9B-P1-3: FP64, non-empty, >=0, max==0)
        t_ref = int(gross_r.shape[0]) if gross_r.ndim >= 1 else 0
        viol_shape_ok = proj_viol64.numel() > 0 and tuple(proj_viol64.shape) in (
            (t_ref,),
            ref_shape,
        )
        post_proj_viol_rate = float(proj_viol64.mean()) if proj_viol64.numel() > 0 else float("inf")
        zero_leverage_violation_pass = (
            viol_shape_ok
            and bool(torch.isfinite(proj_viol64).all())
            and bool((proj_viol64 >= 0.0).all())
            and (float(proj_viol64.amax()) == 0.0)
        )

        # 3. Hard ADV participation cap & non-negative turnover check (10B-P1-8)
        max_part_val = float(max_part64.amax()) if max_part64.numel() > 0 else float("inf")
        adv_cap_pass = (
            core_shape_ok
            and bool(torch.isfinite(max_part64).all())
            and bool((max_part64 >= 0.0).all())
            and (max_part_val <= float(rules.max_adv_participation) + 1e-5)
        )
        turnover_nonneg_pass = (
            core_shape_ok
            and bool(torch.isfinite(turnover64).all())
            and bool((turnover64 >= 0.0).all())
        )

        # 4. Anti-cash-hiding gross floor check on BOTH projected AND realized exposure!
        # 2B-P1-4 + 6B-P0-1 + 9B-P1-1: Enforce strict bool & STRICTER of auditor AND market rules!
        _validate_auditor_tol(self.cfg)
        cfg_allow_abstention = _require_strict_bool(
            "allow_v15_selective_abstention", self.cfg.allow_v15_selective_abstention
        )
        rules_allow_abstention = _require_strict_bool(
            "rules.allow_v15_selective_abstention", rules.allow_v15_selective_abstention
        )
        allow_abstention = cfg_allow_abstention and rules_allow_abstention
        raw_floor = max(float(self.cfg.gross_floor), float(rules.gross_floor))
        effective_gross_floor = (
            raw_floor if allow_abstention else max(raw_floor, HARD_GROSS_FLOOR_MIN)
        )
        tol_val = float(self.cfg.tol)
        if not allow_abstention:
            min_ratio_eff = min(
                float(self.cfg.min_realized_gross_ratio),
                float(self.cfg.min_post_ramp_gross_ratio),
            )
            min_real_cutoff = min_ratio_eff * 0.5 * effective_gross_floor
            if tol_val >= effective_gross_floor or tol_val >= min_real_cutoff:
                raise ValueError(
                    f"Anti-cash-hiding violation: auditor tol={self.cfg.tol} >= "
                    f"effective cutoff realized floor ({min_real_cutoff})"
                )
        proj_gross64 = trace.get("projected_gross_exposure", gross_exp64).detach().to(
            dtype=torch.float64
        )
        proj_shape_ok = core_shape_ok and tuple(proj_gross64.shape) == ref_shape
        min_proj_gross = float(proj_gross64.amin()) if proj_gross64.numel() > 0 else 0.0
        mean_proj_gross = float(proj_gross64.mean()) if proj_gross64.numel() > 0 else 0.0
        projected_gross_floor_pass = (
            proj_shape_ok
            and bool(torch.isfinite(proj_gross64).all())
            and bool((proj_gross64 >= 0.0).all())
            and (min_proj_gross >= effective_gross_floor - tol_val)
        )

        mean_realized_gross = float(gross_exp64.mean()) if gross_exp64.numel() > 0 else 0.0
        att_gross = trace.get("attainable_gross_floor")
        phys_gross = trace.get("physical_attainable_gross")
        # 8B-P0-1: Check finiteness & >= 0 in FP64 BEFORE any narrowing!
        if att_gross is not None:
            att_g64 = att_gross.detach().to(dtype=torch.float64)
        else:
            att_g64 = torch.full(
                ref_shape, effective_gross_floor, device=gross_exp64.device, dtype=torch.float64
            )
        phys_g64 = (
            phys_gross.detach().to(dtype=torch.float64) if phys_gross is not None else None
        )
        throttled_v = trace.get("pacing_throttled_vol")
        mean_throttled_vol = (
            float(throttled_v.detach().float().mean())
            if (throttled_v is not None and throttled_v.numel() > 0)
            else 0.0
        )

        # 9B-P0-1 + 9B-P0-2 + 9B-P1-1 + 10B-P1-8: Exact FP64 realized exposure & capacity check!
        phys_shape_ok = phys_g64 is None or tuple(phys_g64.shape) == ref_shape
        att_shape_ok = core_shape_ok and tuple(att_g64.shape) == ref_shape and phys_shape_ok
        if att_shape_ok:
            # 9B-P1-1: Enforce phys_g64 >= att_g64 - 1e-6 (contradictory phys=0.0 < att=0.65
            # MUST fail closed!), and never let phys drop below att when evaluating capacity!
            if phys_g64 is not None:
                att_eval64 = torch.minimum(
                    torch.maximum(phys_g64, att_g64),
                    torch.full_like(phys_g64, effective_gross_floor),
                )
            elif effective_gross_floor > float(rules.gross_floor) + 1e-12:
                sat_at_market = att_g64 >= float(rules.gross_floor) - 1e-6
                att_eval64 = torch.where(
                    sat_at_market,
                    torch.minimum(
                        torch.maximum(att_g64, proj_gross64),
                        torch.full_like(att_g64, effective_gross_floor),
                    ),
                    att_g64,
                )
            else:
                att_eval64 = att_g64
            t_len = int(gross_exp64.shape[0])
            t_mid = t_len // 2 if t_len >= 4 else 0
            if gross_exp64.ndim == 2:
                full_real64 = gross_exp64.mean(dim=0)
                full_att64 = att_eval64.mean(dim=0)
                post_real64 = gross_exp64[t_mid:].mean(dim=0)
                post_att64 = att_eval64[t_mid:].mean(dim=0)
            else:
                full_real64 = gross_exp64.mean().unsqueeze(0)
                full_att64 = att_eval64.mean().unsqueeze(0)
                post_real64 = gross_exp64[t_mid:].mean().unsqueeze(0)
                post_att64 = att_eval64[t_mid:].mean().unsqueeze(0)
            req_full = float(self.cfg.min_realized_gross_ratio)
            req_post = float(self.cfg.min_post_ramp_gross_ratio)
            cap_thr = 0.5 * effective_gross_floor
            has_cap_full = full_att64 >= cap_thr
            has_cap_post = post_att64 >= cap_thr
            # 9B-P0-2: Strictly FP64 deficits so valid binary64 tol < req never rounds up in FP32!
            def_full = F.relu(req_full * full_att64 - full_real64 - tol_val)
            def_post = F.relu(req_post * post_att64 - post_real64 - tol_val)
            ok_full = torch.where(has_cap_full, def_full <= 0.0, torch.ones_like(has_cap_full))
            ok_post = torch.where(has_cap_post, def_post <= 0.0, torch.ones_like(has_cap_post))
            min_post_ramp_real = float(post_real64.amin())
            phys_ok = (
                True
                if phys_g64 is None
                else (
                    bool(torch.isfinite(phys_g64).all())
                    and bool((phys_g64 >= 0.0).all())
                    and bool((phys_g64 + 1e-6 >= att_g64).all())
                )
            )
            realized_gross_floor_pass = (
                bool(torch.isfinite(att_g64).all())
                and bool((att_g64 >= 0.0).all())
                and phys_ok
                and bool(torch.isfinite(gross_exp64).all())
                and bool((gross_exp64 >= 0.0).all())
                and bool(torch.isfinite(full_att64).all())
                and bool(torch.isfinite(post_att64).all())
                and bool(torch.isfinite(full_real64).all())
                and bool(torch.isfinite(post_real64).all())
                and bool(ok_full.all())
                and bool(ok_post.all())
            )
        else:
            min_post_ramp_real = 0.0
            realized_gross_floor_pass = False

        gross_floor_pass = projected_gross_floor_pass and realized_gross_floor_pass

        # 5. Finite telemetry check across ALL critical tensors (7B-P0-1 + 8B-P1-1 + 9B-P1-4)
        extra_nan = 0
        for opt_key in (
            "physical_attainable_gross",
            "pacing_throttled_vol",
            "delisting_loss",
            "t_plus_1_blocked_vol",
            "limit_blocked_vol",
            "halt_blocked_vol",
            "ssr_blocked_vol",
            "adv_capped_vol",
        ):
            opt_t = trace.get(opt_key)
            if opt_t is not None:
                extra_nan += int((~torch.isfinite(opt_t.detach())).sum())
        nan_count = int(
            (~torch.isfinite(gross_r)).sum()
            + (~torch.isfinite(net_1x)).sum()
            + (~torch.isfinite(net_2x)).sum()
            + (~torch.isfinite(net_3x)).sum()
            + (~torch.isfinite(costs)).sum()
            + (~torch.isfinite(turnover64)).sum()
            + (~torch.isfinite(gross_exp64)).sum()
            + (~torch.isfinite(proj_gross64)).sum()
            + (~torch.isfinite(att_g64)).sum()
            + (~torch.isfinite(proj_viol64)).sum()
            + (~torch.isfinite(max_part64)).sum()
            + extra_nan
        )

        # 6. Cost sensitivity (1x / 2x / 3x) & safety margin
        m1 = self.compute_return_risk_metrics(
            net_1x.mean(dim=-1) if net_1x.ndim > 1 else net_1x,
            periods_per_year=self.cfg.periods_per_year,
            var_alpha=self.cfg.var_alpha,
            n_trials=n_trials,
        )
        m2 = self.compute_return_risk_metrics(
            net_2x.mean(dim=-1) if net_2x.ndim > 1 else net_2x,
            periods_per_year=self.cfg.periods_per_year,
            var_alpha=self.cfg.var_alpha,
            n_trials=n_trials,
        )
        m3 = self.compute_return_risk_metrics(
            net_3x.mean(dim=-1) if net_3x.ndim > 1 else net_3x,
            periods_per_year=self.cfg.periods_per_year,
            var_alpha=self.cfg.var_alpha,
            n_trials=n_trials,
        )
        mean_gross_bps = float(gross_r.abs().mean()) * 1e4
        mean_cost_bps = float(costs.mean()) * 1e4
        safety_margin = mean_gross_bps / max(mean_cost_bps, 1e-6)

        # 7. Per-scenario sliced performance (ml4t-regime-awareness!)
        per_scenario: dict[str, dict[str, float]] = {}
        sc_ids = trace.get("scenario_ids")
        if sc_ids is not None and net_1x.ndim == 2:
            sc_row = sc_ids[0].detach().long().cpu()  # [B]
            for sid, sname in enumerate(SCENARIO_NAMES_V8):
                sel = sc_row == sid
                if bool(sel.any()):
                    sub_r = net_1x[:, sel].mean(dim=-1)
                    per_scenario[sname] = self.compute_return_risk_metrics(
                        sub_r,
                        periods_per_year=self.cfg.periods_per_year,
                        var_alpha=self.cfg.var_alpha,
                    )

        all_invariants_pass = (
            net_le_gross_pass
            and zero_leverage_violation_pass
            and adv_cap_pass
            and turnover_nonneg_pass
            and gross_floor_pass
            and (nan_count == 0)
        )
        return dict(
            all_invariants_pass=all_invariants_pass,
            net_le_gross_pass=net_le_gross_pass,
            max_net_minus_gross=max_net_minus_gross,
            min_cost=min_cost,
            zero_leverage_violation_pass=zero_leverage_violation_pass,
            post_proj_violation_rate=post_proj_viol_rate,
            adv_cap_pass=adv_cap_pass,
            max_participation_realized=max_part_val,
            gross_floor_pass=gross_floor_pass,
            v15_selective_abstention_authorized=allow_abstention,
            projected_gross_floor_pass=projected_gross_floor_pass,
            realized_gross_floor_pass=realized_gross_floor_pass,
            min_projected_gross=min_proj_gross,
            mean_projected_gross=mean_proj_gross,
            mean_realized_gross=mean_realized_gross,
            min_post_ramp_realized_gross=min_post_ramp_real,
            mean_pacing_throttled_vol=mean_throttled_vol,
            mean_turnover=float(turnover.mean()) if turnover.numel() > 0 else 0.0,
            mean_cost_bps=mean_cost_bps,
            safety_margin=safety_margin,
            nan_count=nan_count,
            metrics_1x=m1,
            metrics_2x=m2,
            metrics_3x=m3,
            per_scenario=per_scenario,
        )

    @staticmethod
    @torch.no_grad()
    def audit_zero_future_peek(
        env: InstitutionalMultiRegimeRLEnv,
        policy: nn.Module,
        *,
        batch_size: int = 4,
        seed: int = 123,
    ) -> float:
        """Verify strictly `0.0` future-return / future-feature leakage at decision step `t`."""
        g1 = torch.Generator(device=env.device).manual_seed(seed)
        g2 = torch.Generator(device=env.device).manual_seed(seed)
        start_idx = torch.zeros(batch_size, device=env.device, dtype=torch.long)
        sc_ids = torch.arange(batch_size, device=env.device, dtype=torch.long) % NUM_SCENARIOS_V8

        obs_base = env.reset(
            batch_size=batch_size, start_indices=start_idx, scenario_ids=sc_ids, generator=g1
        )
        out_base = policy(
            obs_base["state_vec"],
            obs_base["asset_features"],
            asset_mask=obs_base["asset_mask"],
            adv_usd=obs_base["adv_phys"],
            sigma_phys=obs_base["sigma_phys"],
        )

        # Wildly corrupt ALL future returns (t >= 0 realized returns) AND future features (t >= 1)
        tape_pert = InstitutionalMarketTape(
            family_scores=env.tape.family_scores.clone(),
            realized_returns=env.tape.realized_returns.clone() * -9.5 + 0.04,
            sigma_phys=env.tape.sigma_phys.clone(),
            adv_phys=env.tape.adv_phys.clone(),
            asset_mask=env.tape.asset_mask.clone(),
            asset_uncertainty=env.tape.asset_uncertainty.clone(),
            regime_features=env.tape.regime_features.clone(),
            day_int=env.tape.day_int.clone(),
            market=env.tape.market,
            open_gap=env.tape.open_gap.clone() * -5.0 if env.tape.open_gap is not None else None,
            board_type=env.tape.board_type.clone() if env.tape.board_type is not None else None,
            vix_level=env.tape.vix_level.clone() if env.tape.vix_level is not None else None,
            index_return=(
                env.tape.index_return.clone() * -8.0 if env.tape.index_return is not None else None
            ),
        )
        if tape_pert.t_steps > 1:
            tape_pert.family_scores[1:] = tape_pert.family_scores[1:] * -7.0 + 3.0
            tape_pert.sigma_phys[1:] = (tape_pert.sigma_phys[1:] * 3.0).clamp(1e-4, 1.0)
            tape_pert.adv_phys[1:] = (tape_pert.adv_phys[1:] * 0.2).clamp_min(1e3)
            tape_pert.regime_features[1:] = tape_pert.regime_features[1:] * -4.0

        env_pert = InstitutionalMultiRegimeRLEnv(tape_pert, env.cfg)
        obs_pert = env_pert.reset(
            batch_size=batch_size, start_indices=start_idx, scenario_ids=sc_ids, generator=g2
        )
        out_pert = policy(
            obs_pert["state_vec"],
            obs_pert["asset_features"],
            asset_mask=obs_pert["asset_mask"],
            adv_usd=obs_pert["adv_phys"],
            sigma_phys=obs_pert["sigma_phys"],
        )

        # 10B-P1-1: Guard empty asset tensors AND fail non-finite diffs (never mask NaN via max()!)
        tw_diff = out_base["target_weights"] - out_pert["target_weights"]
        ps_diff = out_base["pacing_schedule"] - out_pert["pacing_schedule"]
        sv_diff = obs_base["state_vec"] - obs_pert["state_vec"]
        for chk_t in (
            out_base["target_weights"],
            out_pert["target_weights"],
            out_base["pacing_schedule"],
            out_pert["pacing_schedule"],
            obs_base["state_vec"],
            obs_pert["state_vec"],
            tw_diff,
            ps_diff,
            sv_diff,
        ):
            if chk_t.numel() > 0 and not bool(torch.isfinite(chk_t).all()):
                return float("inf")
        diff_w = float(tw_diff.abs().max()) if tw_diff.numel() > 0 else 0.0
        diff_p = float(ps_diff.abs().max()) if ps_diff.numel() > 0 else 0.0
        diff_s = float(sv_diff.abs().max()) if sv_diff.numel() > 0 else 0.0
        return max(diff_w, diff_p, diff_s)


# ---------------------------------------------------------------------------
# 7. Beyond-SOTA Liquidity-Aware Distributionally Robust Flow RL Policy
# ---------------------------------------------------------------------------


def _eval_seq_detached_params(seq: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Evaluate Sequential with detached params (0 critic weight grads, live input grads)."""
    h = x
    for layer in seq:
        if isinstance(layer, nn.Linear):
            w = layer.weight.detach()
            b = layer.bias.detach() if layer.bias is not None else None
            h = F.linear(h, w, b)
        elif isinstance(layer, nn.LayerNorm):
            w = layer.weight.detach() if layer.weight is not None else None
            b = layer.bias.detach() if layer.bias is not None else None
            h = F.layer_norm(h, layer.normalized_shape, w, b, layer.eps)
        else:
            h = layer(h)
    return h


@dataclass(frozen=True)
class CausalDROFlowConfig:
    """Configuration for `CausalDROFlowExecutionPolicy` (SafeFQL 1-Step + OGP + SimPO + DRO)."""

    state_dim: int
    asset_feat_dim: int
    rules: InstitutionalMarketRules = field(default_factory=InstitutionalMarketRules.for_us)
    hidden_dim: int = 96
    asset_hidden_dim: int = 64
    flow_control_dim: int = 16
    num_flow_steps: int = 4
    time_embed_dim: int = 16
    num_quantiles: int = 9
    min_pacing: float = 0.08
    cvar_alpha: float = 0.95
    cvar_budget: float = 0.015
    dro_ambiguity_rho: float = 0.25
    simpo_beta: float = 2.0
    simpo_margin: float = 0.15
    dual_lr: float = 0.05
    ogp_max_rank: int = 8
    action_clip: float = 4.0
    # Wave-11 SafeFQL one-step reachability-safe flow distillation (2502.02538 + 2603.15136)
    use_safefql_onestep: bool = True
    safefql_alpha_distill: float = 2.0
    safefql_lambda_safe_init: float = 1.0
    safefql_iql_expectile: float = 0.75
    safefql_hj_expectile: float = 0.30
    safefql_hj_gamma: float = 0.95
    safefql_dd_cap: float = 0.08
    safefql_t1_lock_cap: float = 0.50
    safefql_adv_stress_cap: float = 1.00

    def __post_init__(self) -> None:
        for fname in (
            "min_pacing",
            "cvar_alpha",
            "cvar_budget",
            "dro_ambiguity_rho",
            "simpo_beta",
            "simpo_margin",
            "dual_lr",
            "action_clip",
            "safefql_alpha_distill",
            "safefql_lambda_safe_init",
            "safefql_iql_expectile",
            "safefql_hj_expectile",
            "safefql_hj_gamma",
            "safefql_dd_cap",
            "safefql_t1_lock_cap",
            "safefql_adv_stress_cap",
        ):
            _require_finite(fname, getattr(self, fname))
        if not (0.0 < float(self.min_pacing) <= 1.0):
            raise ValueError(f"min_pacing must be in (0, 1]; got {self.min_pacing}")
        if not (0.0 < float(self.cvar_alpha) < 1.0):
            raise ValueError(f"cvar_alpha must be in (0, 1); got {self.cvar_alpha}")
        if not (0.0 < float(self.safefql_iql_expectile) < 1.0):
            raise ValueError(
                f"safefql_iql_expectile must be in (0, 1); got {self.safefql_iql_expectile}"
            )
        if not (0.0 < float(self.safefql_hj_expectile) < 1.0):
            raise ValueError(
                f"safefql_hj_expectile must be in (0, 1); got {self.safefql_hj_expectile}"
            )
        if not (0.0 < float(self.safefql_hj_gamma) < 1.0):
            raise ValueError(f"safefql_hj_gamma must be in (0, 1); got {self.safefql_hj_gamma}")
        if float(self.safefql_alpha_distill) < 0.0 or float(self.safefql_lambda_safe_init) < 0.0:
            raise ValueError("SafeFQL distillation and safety weights must be >= 0")
        if float(self.safefql_dd_cap) <= 0.0 or float(self.safefql_t1_lock_cap) <= 0.0:
            raise ValueError("SafeFQL dd_cap and t1_lock_cap must be > 0")
        if float(self.safefql_adv_stress_cap) <= 0.0:
            raise ValueError("SafeFQL adv_stress_cap must be > 0")


class CausalDROFlowExecutionPolicy(nn.Module):
    """Liquidity-Aware Reachability-Safe Flow RL Execution Policy (`O(N)`, 0 syncs, 0 breaks).

    Upgrades RectifiedFlow + Orthogonal Gradient Projection (OGP) + VerifiableSimPO with
    Wave-11 **SafeFQL** one-step reachability-safe flow distillation (`2502.02538` + `2603.15136`)
    and CVaR-Constrained DRO execution:
      - Behavioral velocity teacher `v_theta(z_tau, tau | cond)` trained strictly by 1-step CFM
        loss (ZERO iterative ODE BPTT!).
      - Hamilton-Jacobi reachability hazard critic `Q_ell(s, a), V_ell(s)` over signed institutional
        hazard `ell(x) = max(DD_t - DD_cap, t1_lock_ratio - 0.5, adv_stress - 1.0)`.
      - Distilled 1-step policy `mu_omega(s, z_0)` maximizing `Q_r - lam_safe * relu(Q_ell)
        - alpha_distill * ||mu_omega - sg(mu_theta)||^2`, feeding directly into hard projection /
        `DFPMD` (`gross_floor >= 0.65`, `post_proj_violation_rate == 0.0`).
      - Strictly `O(N)` asset FiLM modulation (verified up to `N = 6,000+`), ZERO `N x N` ops!
      - Zero host syncs (`ZeroSyncAndCuSolverDispatchGuard == 0`), zero Dynamo graph breaks!
      - `N = 0 / N = 1 / NaN` safe with `100%` live gradients across every parameter!
    """

    def __init__(self, config: CausalDROFlowConfig) -> None:
        super().__init__()
        self.cfg = config
        hg = int(config.hidden_dim)
        ha = int(config.asset_hidden_dim)
        cd = int(config.flow_control_dim)
        td = int(config.time_embed_dim)
        kq = int(config.num_quantiles)

        self.projector = InstitutionalSafeProjector(
            config.rules, enforce_adv_box_cap=True, adv_cap_days=1.5
        )
        self.ogp = OrthogonalGradientProjector(max_rank=int(config.ogp_max_rank))

        # Buffers (strictly zero-sync)
        freqs = torch.exp(torch.linspace(0.0, math.log(16.0), max(td // 2, 1), dtype=torch.float32))
        self.register_buffer("_time_freqs", freqs)
        taus = torch.linspace(0.05, 0.95, kq, dtype=torch.float32)
        self.register_buffer("_quantile_taus", taus)
        self.register_buffer("cvar_dual_lambda", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer(
            "hj_dual_lambda",
            torch.tensor(float(config.safefql_lambda_safe_init), dtype=torch.float32),
        )

        # 1. Per-Asset O(N) Encoder (takes asset_features + physical log_sigma + log_adv)
        self.asset_enc = nn.Sequential(
            _ortho_linear(int(config.asset_feat_dim) + 2, ha),
            nn.LayerNorm(ha),
            nn.SiLU(),
            _ortho_linear(ha, ha),
            nn.LayerNorm(ha),
            nn.SiLU(),
        )

        # 2. Global Context Encoder fusing state_vec + O(N) pooled asset moments (mean + std)
        self.cond_enc = nn.Sequential(
            _ortho_linear(int(config.state_dim) + 2 * ha, hg),
            nn.LayerNorm(hg),
            nn.SiLU(),
        )

        # 3. Behavioral Velocity Teacher Network (CFM-only; ZERO iterative ODE BPTT in SafeFQL!)
        self.vel_in = _ortho_linear(cd + hg + 2 * freqs.numel(), hg)
        self.vel_ln1 = nn.LayerNorm(hg)
        self.vel_mid = _ortho_linear(hg, hg)
        self.vel_ln2 = nn.LayerNorm(hg)
        self.vel_out = _ortho_linear(hg, cd, gain=0.1)

        # 3b. Wave-11 SafeFQL One-Step Distilled Policy + IQL Expectile & HJ Reachability Critics
        self.onestep_actor: nn.Module | None
        self.iql_v_critic: nn.Module | None
        self.hj_q_critic: nn.Module | None
        self.hj_v_critic: nn.Module | None
        if config.use_safefql_onestep:
            self.onestep_actor = nn.Sequential(
                _ortho_linear(hg + cd, hg),
                nn.LayerNorm(hg),
                nn.SiLU(),
                _ortho_linear(hg, hg),
                nn.LayerNorm(hg),
                nn.SiLU(),
                _ortho_linear(hg, cd, gain=0.15),
            )
            self.iql_v_critic = nn.Sequential(
                _ortho_linear(hg, hg),
                nn.LayerNorm(hg),
                nn.SiLU(),
                _ortho_linear(hg, 1, gain=0.25),
            )
            self.hj_q_critic = nn.Sequential(
                _ortho_linear(hg + cd, hg),
                nn.LayerNorm(hg),
                nn.SiLU(),
                _ortho_linear(hg, 1, gain=0.25),
            )
            self.hj_v_critic = nn.Sequential(
                _ortho_linear(hg, hg),
                nn.LayerNorm(hg),
                nn.SiLU(),
                _ortho_linear(hg, 1, gain=0.25),
            )
        else:
            self.onestep_actor = None
            self.iql_v_critic = None
            self.hj_q_critic = None
            self.hj_v_critic = None

        # 4. FiLM Modulation from Flow Control z_1 -> O(N) Asset Representations
        self.film_gamma = _ortho_linear(cd, ha, gain=0.5)
        self.film_beta = _ortho_linear(cd, ha, gain=0.5)

        # 5. Dual Execution Heads: Target Weight Logits (bias=False: shift-invariant proj!)
        #    + Optimal ADV Participation Pacing
        self.weight_head = nn.Sequential(
            _ortho_linear(ha, ha // 2),
            nn.SiLU(),
            _ortho_linear(ha // 2, 1, gain=0.25, bias=False),
        )
        pace_out = _ortho_linear(ha + 2, ha // 2)
        pace_final = _ortho_linear(ha // 2, 1, gain=0.25)
        if pace_final.bias is not None:
            nn.init.constant_(pace_final.bias, 2.50)  # responsive initial pacing (~0.93)
        self.pacing_head = nn.Sequential(
            pace_out,
            nn.SiLU(),
            pace_final,
        )
        self.gross_head = _ortho_linear(cd, 1, gain=0.25)
        if self.gross_head.bias is not None:
            nn.init.constant_(self.gross_head.bias, 1.00)  # initial target_gross ~ 0.90

        # 6. Distributional CVaR-Constrained Risk Critic & Rockafellar-Uryasev VaR Head
        self.cvar_critic = nn.Sequential(
            _ortho_linear(hg + cd, hg),
            nn.LayerNorm(hg),
            nn.SiLU(),
            _ortho_linear(hg, kq + 1, gain=0.25),  # K_q quantiles + 1 variational VaR threshold eta
        )

    @staticmethod
    def compute_institutional_hj_hazard(
        dd_cur: torch.Tensor,
        t1_lock_ratio: torch.Tensor,
        adv_stress: torch.Tensor,
        *,
        dd_cap: float = 0.08,
        t1_lock_cap: float = 0.50,
        adv_stress_cap: float = 1.00,
    ) -> torch.Tensor:
        """Signed Hamilton-Jacobi institutional hazard `ell(x)` (`<= 0` safe, `> 0` unsafe).

        `ell(x) = max(DD_t - dd_cap, t1_lock_ratio - t1_lock_cap, adv_stress - adv_stress_cap)`
        Strictly zero-sync, NaN-safe, and bounded for FP32 reachability Bellman backups.
        """
        h_dd = _sanitize(dd_cur).clamp(0.0, 2.0) - float(dd_cap)
        h_t1 = _sanitize(t1_lock_ratio).clamp(0.0, 2.0) - float(t1_lock_cap)
        h_adv = _sanitize(adv_stress).clamp(0.0, 5.0) - float(adv_stress_cap)
        return torch.maximum(torch.maximum(h_dd, h_t1), h_adv).clamp(-1.0, 5.0)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        freqs = self._time_freqs.to(device=tau.device, dtype=tau.dtype)
        ang = tau.reshape(-1, 1) * freqs.unsqueeze(0) * math.pi
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)

    def velocity(
        self,
        z_tau: torch.Tensor,
        tau: torch.Tensor,
        cond_h: torch.Tensor,
    ) -> torch.Tensor:
        """Continuous-time OT velocity field `v_theta(z_tau, tau | cond)` (0 syncs)."""
        t_emb = self._time_embed(tau)
        h0 = F.silu(self.vel_ln1(self.vel_in(torch.cat((_sanitize(z_tau), cond_h, t_emb), dim=-1))))
        h1 = h0 + F.silu(self.vel_ln2(self.vel_mid(h0)))
        return self.vel_out(h1)

    @torch.no_grad()
    def integrate_teacher_flow(
        self,
        z_0: torch.Tensor,
        cond_h: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-BPTT RK2 midpoint rollout of behavioral velocity teacher `mu_theta(s, z_0)`."""
        bsz = int(cond_h.shape[0])
        dev, dt = cond_h.device, cond_h.dtype
        z = _sanitize(z_0.to(device=dev, dtype=dt))
        cond_det = cond_h.detach()
        steps = max(int(self.cfg.num_flow_steps), 1)
        dt_step = 1.0 / float(steps)
        for s_idx in range(steps):
            t0 = torch.full((bsz,), float(s_idx) * dt_step, device=dev, dtype=dt)
            v0 = self.velocity(z, t0, cond_det)
            z_mid = z + 0.5 * dt_step * v0
            t_mid = torch.full((bsz,), (float(s_idx) + 0.5) * dt_step, device=dev, dtype=dt)
            v_mid = self.velocity(z_mid, t_mid, cond_det)
            z = z + dt_step * v_mid
        return z.clamp(-float(self.cfg.action_clip), float(self.cfg.action_clip))

    def _onestep_control(self, z_0: torch.Tensor, cond_h: torch.Tensor) -> torch.Tensor:
        """Single-pass distilled SafeFQL policy `mu_omega(s, z_0)` (ZERO iterative ODE BPTT)."""
        assert self.onestep_actor is not None
        delta = self.onestep_actor(torch.cat((cond_h, _sanitize(z_0)), dim=-1))
        return (_sanitize(z_0) + delta).clamp(
            -float(self.cfg.action_clip), float(self.cfg.action_clip)
        )

    def _encode_context(
        self,
        state_vec: torch.Tensor,
        asset_features: torch.Tensor,
        asset_mask: torch.Tensor | None,
        adv_usd: torch.Tensor | None,
        sigma_phys: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly O(N), NaN-safe, N=0/1-safe encoding of global + per-asset features."""
        bsz = int(state_vec.shape[0])
        n_assets = int(asset_features.shape[1])
        dev, dt = state_vec.device, state_vec.dtype
        ha = int(self.cfg.asset_hidden_dim)

        st_clean = _sanitize(state_vec)
        if n_assets == 0:
            zero_a = torch.zeros((bsz, 0, ha), device=dev, dtype=dt)
            zero_p = torch.zeros((bsz, 2 * ha), device=dev, dtype=dt)
            zero_m = torch.zeros((bsz, 0), device=dev, dtype=dt)
            zero_l = torch.zeros((bsz, 0, 2), device=dev, dtype=dt)
            cond_h = self.cond_enc(torch.cat((st_clean, zero_p), dim=-1))
            return cond_h, zero_a, zero_m, zero_l, zero_m

        if asset_mask is None:
            mask = torch.ones((bsz, n_assets), device=dev, dtype=dt)
        else:
            mask = (_sanitize(asset_mask.to(device=dev, dtype=dt)) > 0.5).to(dtype=dt)

        if sigma_phys is not None:
            sig = torch.where(
                torch.isfinite(sigma_phys) & (sigma_phys > 0.0),
                sigma_phys.to(device=dev, dtype=dt),
                torch.full((bsz, n_assets), 0.015, device=dev, dtype=dt),
            ).clamp(1e-4, 2.0)
        else:
            sig = torch.full((bsz, n_assets), 0.015, device=dev, dtype=dt)

        if adv_usd is not None:
            adv = torch.where(
                torch.isfinite(adv_usd) & (adv_usd > 0.0),
                adv_usd.to(device=dev, dtype=dt),
                torch.full((bsz, n_assets), 1e7, device=dev, dtype=dt),
            ).clamp_min(1e3)
        else:
            adv = torch.full((bsz, n_assets), 1e7, device=dev, dtype=dt)

        log_sig = torch.log(sig / 0.015).clamp(-4.0, 4.0) * mask
        log_adv = torch.log(adv / 1e7).clamp(-6.0, 6.0) * mask
        liq_pair = torch.stack((log_sig, log_adv), dim=-1)  # [B, N, 2]

        af_clean = _sanitize(asset_features.to(device=dev, dtype=dt)) * mask.unsqueeze(-1)
        h_asset = self.asset_enc(torch.cat((af_clean, liq_pair), dim=-1)) * mask.unsqueeze(-1)

        # Strictly O(N) masked mean & std pooling across assets
        pool_mean = _masked_mean(h_asset, mask.unsqueeze(-1), dim=1)
        pool_std = _masked_std(h_asset, mask.unsqueeze(-1), dim=1, eps=1e-6)
        cond_h = self.cond_enc(torch.cat((st_clean, pool_mean, pool_std), dim=-1))
        return cond_h, h_asset, mask, liq_pair, adv

    def forward(
        self,
        state_vec: torch.Tensor,
        asset_features: torch.Tensor,
        *,
        asset_mask: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        sigma_phys: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        prior_controls: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass outputting hard-projected target weights, ADV pacing & SafeFQL heads."""
        orig_dtype = state_vec.dtype
        calc_dt = _calc_dtype(orig_dtype)
        bsz = int(state_vec.shape[0])
        n_assets = int(asset_features.shape[1])
        dev = state_vec.device
        cd = int(self.cfg.flow_control_dim)

        with _autocast_disabled(dev):
            st_f = state_vec.to(dtype=calc_dt)
            af_f = asset_features.to(dtype=calc_dt)
            cond_h, h_asset, mask, liq_pair, adv_clean = self._encode_context(
                st_f, af_f, asset_mask, adv_usd, sigma_phys
            )

            if prior_controls is not None:
                z_0 = _sanitize(prior_controls.to(device=dev, dtype=calc_dt))
            else:
                z_0 = torch.zeros((bsz, cd), device=dev, dtype=calc_dt)

            if self.cfg.use_safefql_onestep and self.onestep_actor is not None:
                # Wave-11 SafeFQL: 1-step distilled flow policy (ZERO ODE BPTT, 4x faster!)
                z_1 = self._onestep_control(z_0, cond_h)
            else:
                # Legacy 4-Step RK2 Midpoint Rectified Flow ODE Integration
                z = z_0
                steps = max(int(self.cfg.num_flow_steps), 1)
                dt_step = 1.0 / float(steps)
                for s_idx in range(steps):
                    t0 = torch.full((bsz,), float(s_idx) * dt_step, device=dev, dtype=calc_dt)
                    v0 = self.velocity(z, t0, cond_h)
                    z_mid = z + 0.5 * dt_step * v0
                    t_mid = torch.full(
                        (bsz,), (float(s_idx) + 0.5) * dt_step, device=dev, dtype=calc_dt
                    )
                    v_mid = self.velocity(z_mid, t_mid, cond_h)
                    z = z + dt_step * v_mid
                z_1 = z.clamp(-float(self.cfg.action_clip), float(self.cfg.action_clip))

            # Distributional CVaR Critic Prediction
            critic_out = self.cvar_critic(torch.cat((cond_h, z_1), dim=-1))
            quantiles = critic_out[:, :-1]  # [B, K_q] predicted net return quantiles
            var_eta = critic_out[:, -1]  # [B] Rockafellar-Uryasev variational VaR threshold (loss)
            # Compute smooth DRO-CVaR estimate from predicted loss quantiles (-quantiles)
            loss_q = -quantiles
            alpha = float(self.cfg.cvar_alpha)
            ru_cvar = var_eta + F.relu(loss_q - var_eta.unsqueeze(-1)).mean(dim=-1) / max(
                1.0 - alpha, 1e-3
            )
            q_std = torch.sqrt(loss_q.var(dim=-1, unbiased=False) + 1e-6)
            dro_cvar_est = ru_cvar + float(self.cfg.dro_ambiguity_rho) * q_std

            # SafeFQL IQL expectile reward value + Hamilton-Jacobi reachability hazard critics
            if (
                self.cfg.use_safefql_onestep
                and self.iql_v_critic is not None
                and self.hj_q_critic is not None
                and self.hj_v_critic is not None
            ):
                iql_v = self.iql_v_critic(cond_h).squeeze(-1)
                hj_q = self.hj_q_critic(torch.cat((cond_h, z_1), dim=-1)).squeeze(-1)
                hj_v = self.hj_v_critic(cond_h).squeeze(-1)
            else:
                iql_v = quantiles.mean(dim=-1)
                hj_q = dro_cvar_est - float(self.cfg.cvar_budget)
                hj_v = hj_q

            # Anti-cash-hiding gross target in [gross_floor, gross_limit]
            g_lo = float(self.cfg.rules.gross_floor)
            g_hi = float(self.cfg.rules.gross_limit)
            target_gross = g_lo + (g_hi - g_lo) * torch.sigmoid(self.gross_head(z_1).squeeze(-1))

            if n_assets == 0:
                empty_w = torch.zeros((bsz, 0), device=dev, dtype=calc_dt)
                return dict(
                    target_weights=empty_w.to(dtype=orig_dtype),
                    raw_weight_logits=empty_w.to(dtype=orig_dtype),
                    pacing_schedule=empty_w.to(dtype=orig_dtype),
                    target_gross=target_gross.to(dtype=orig_dtype),
                    flow_controls=z_1.to(dtype=orig_dtype),
                    prior_controls=z_0.to(dtype=orig_dtype),
                    cond_h=cond_h.to(dtype=orig_dtype),
                    quantiles=quantiles.to(dtype=orig_dtype),
                    var_eta=var_eta.to(dtype=orig_dtype),
                    dro_cvar_est=dro_cvar_est.to(dtype=orig_dtype),
                    iql_v=iql_v.to(dtype=orig_dtype),
                    hj_q=hj_q.to(dtype=orig_dtype),
                    hj_v=hj_v.to(dtype=orig_dtype),
                )

            # Strictly O(N) FiLM modulation of per-asset representations by flow control z_1
            gamma = 1.0 + 0.5 * torch.tanh(self.film_gamma(z_1)).unsqueeze(1)  # [B, 1, H_a]
            beta = self.film_beta(z_1).unsqueeze(1)  # [B, 1, H_a]
            h_mod = (gamma * h_asset + beta) * mask.unsqueeze(-1)

            raw_logits = self.weight_head(h_mod).squeeze(-1) * mask
            if w_prev is not None:
                wp_anchor = _sanitize(w_prev.to(device=dev, dtype=calc_dt)).clamp(-1.0, 1.0)
                raw_logits = (raw_logits + 6.0 * wp_anchor) * mask
            # Hard projection enforcing gross_floor >= 0.65 & FM-8 US/CN constraints (0 violations!)
            target_weights = self.projector(
                raw_logits, asset_mask=mask, adv_usd=adv_clean, target_gross=target_gross
            )

            # Per-asset ADV participation pacing schedule in [min_pacing, 1.0]
            pace_in = torch.cat((h_mod, liq_pair), dim=-1)
            p_min = float(self.cfg.min_pacing)
            pacing_schedule = (
                p_min + (1.0 - p_min) * torch.sigmoid(self.pacing_head(pace_in).squeeze(-1))
            ) * mask

        return dict(
            target_weights=target_weights.to(dtype=orig_dtype),
            raw_weight_logits=raw_logits.to(dtype=orig_dtype),
            pacing_schedule=pacing_schedule.to(dtype=orig_dtype),
            target_gross=target_gross.to(dtype=orig_dtype),
            flow_controls=z_1.to(dtype=orig_dtype),
            prior_controls=z_0.to(dtype=orig_dtype),
            cond_h=cond_h.to(dtype=orig_dtype),
            quantiles=quantiles.to(dtype=orig_dtype),
            var_eta=var_eta.to(dtype=orig_dtype),
            dro_cvar_est=dro_cvar_est.to(dtype=orig_dtype),
            iql_v=iql_v.to(dtype=orig_dtype),
            hj_q=hj_q.to(dtype=orig_dtype),
            hj_v=hj_v.to(dtype=orig_dtype),
        )

    def compute_safefql_distillation_loss(
        self,
        out: dict[str, torch.Tensor],
        *,
        behavior_controls: torch.Tensor,
        realized_net_return: torch.Tensor,
        hj_hazard: torch.Tensor,
        next_cond_h: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
        gamma: float = 0.96,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pure Wave-11 **SafeFQL** (`2502.02538` + `2603.15136`) training loss (ZERO ODE BPTT!).

        1. Behavioral velocity teacher `v_theta` trained strictly by 1-step CFM MSE loss.
        2. IQL expectile reward critic `(Q_r, V_r)` trained via asymmetric expectile + TD backup.
        3. Hamilton-Jacobi reachability safety critic `(Q_ell, V_ell)` trained via discounted HJ
           reachability contraction `y_ell = (1 - g_hj)*ell + g_hj*max(ell, (1-d)*V_ell(s'))`.
        4. One-step student `mu_omega(s, z_0)` distilled toward `sg(mu_theta(s, z_0))` while
           maximizing `Q_r - lambda_safe * relu(Q_ell)` (ZERO iterative ODE BPTT!).
        """
        cond_h = out["cond_h"]
        z_1 = out["flow_controls"]
        z_0 = out.get("prior_controls", torch.zeros_like(z_1))
        iql_v = out["iql_v"]
        hj_q = out["hj_q"]
        hj_v = out["hj_v"]

        bsz = int(z_1.shape[0])
        dev, dt = z_1.device, z_1.dtype

        a_beh = _sanitize(behavior_controls.to(device=dev, dtype=dt)).clamp(
            -float(self.cfg.action_clip), float(self.cfg.action_clip)
        )
        r_net = _sanitize(realized_net_return.to(device=dev, dtype=dt).reshape(bsz))
        ell = _sanitize(hj_hazard.to(device=dev, dtype=dt).reshape(bsz)).clamp(-1.0, 5.0)
        done_f = (
            _sanitize(done.to(device=dev, dtype=dt).reshape(bsz)).clamp(0.0, 1.0)
            if done is not None
            else torch.zeros(bsz, device=dev, dtype=dt)
        )

        # 1. Behavioral velocity teacher: strictly 1-step Conditional Flow Matching (ZERO ODE BPTT!)
        x_0 = torch.randn(a_beh.shape, device=dev, dtype=dt, generator=generator) * 0.25
        tau = torch.rand(bsz, device=dev, dtype=dt, generator=generator)
        x_tau = (1.0 - tau.unsqueeze(-1)) * x_0 + tau.unsqueeze(-1) * a_beh
        pred_vel = self.velocity(x_tau, tau, cond_h.detach())
        loss_cfm = (pred_vel - (a_beh - x_0)).square().mean()

        # 2. IQL expectile reward critic (Q_r, V_r) & distributional quantile backup
        with torch.no_grad():
            if next_cond_h is not None and self.iql_v_critic is not None:
                v_r_next = self.iql_v_critic(
                    _sanitize(next_cond_h.to(device=dev, dtype=dt))
                ).squeeze(-1)
            else:
                v_r_next = torch.zeros(bsz, device=dev, dtype=dt)
            q_r_tgt = r_net + float(gamma) * (1.0 - done_f) * v_r_next

        beh_critic = self.cvar_critic(torch.cat((cond_h.detach(), a_beh), dim=-1))
        beh_quantiles = beh_critic[:, :-1]
        beh_var_eta = beh_critic[:, -1]
        taus = self._quantile_taus.to(device=dev, dtype=dt)
        td_e = q_r_tgt.unsqueeze(-1) - beh_quantiles
        abs_e = td_e.abs()
        huber = torch.where(abs_e <= 1.0, 0.5 * td_e.square(), abs_e - 0.5)
        q_w = (taus.unsqueeze(0) - (td_e.detach() < 0.0).to(dtype=dt)).abs()
        alpha = float(self.cfg.cvar_alpha)
        ru_beh = beh_var_eta + F.relu(-r_net - beh_var_eta) / max(1.0 - alpha, 1e-3)
        loss_qr = (q_w * huber).mean() + 0.10 * ru_beh.mean()

        q_r_beh_det = beh_quantiles.mean(dim=-1).detach()
        diff_vr = q_r_beh_det - iql_v
        tau_iql = float(self.cfg.safefql_iql_expectile)
        w_vr = torch.where(diff_vr < 0.0, 1.0 - tau_iql, tau_iql)
        loss_iql_v = (w_vr * diff_vr.square()).mean()

        # 3. Hamilton-Jacobi Reachability Safety Critic (Q_ell, V_ell)
        g_hj = float(self.cfg.safefql_hj_gamma)
        with torch.no_grad():
            if next_cond_h is not None and self.hj_v_critic is not None:
                v_ell_next = self.hj_v_critic(
                    _sanitize(next_cond_h.to(device=dev, dtype=dt))
                ).squeeze(-1)
            else:
                v_ell_next = torch.zeros(bsz, device=dev, dtype=dt)
            y_hj = (1.0 - g_hj) * ell + g_hj * torch.maximum(ell, (1.0 - done_f) * v_ell_next)

        if self.hj_q_critic is not None:
            q_ell_beh = self.hj_q_critic(torch.cat((cond_h.detach(), a_beh), dim=-1)).squeeze(-1)
        else:
            q_ell_beh = hj_q
        loss_hj_q = F.smooth_l1_loss(q_ell_beh, y_hj)

        diff_vhj = q_ell_beh.detach() - hj_v
        tau_hj = float(self.cfg.safefql_hj_expectile)
        w_vhj = torch.where(diff_vhj < 0.0, 1.0 - tau_hj, tau_hj)
        loss_hj_v = (w_vhj * diff_vhj.square()).mean()

        # 4. One-Step SafeFQL Policy Distillation toward sg(mu_theta(s, z_0)) (ZERO ODE BPTT!)
        # Detach critic parameters (preserving exact gradients wrt actor controls z_1!) so
        # single-optimizer training can NEVER collapse hj_q_critic or reward-hack cvar_critic.
        mu_teacher = self.integrate_teacher_flow(z_0, cond_h)
        loss_distill = (z_1 - mu_teacher.detach()).square().mean()
        actor_in = torch.cat((cond_h.detach(), z_1), dim=-1)
        q_r_actor = _eval_seq_detached_params(self.cvar_critic, actor_in)[:, :-1].mean(dim=-1)
        if isinstance(self.hj_q_critic, nn.Sequential):
            hj_q_actor = _eval_seq_detached_params(self.hj_q_critic, actor_in).squeeze(-1)
        else:
            hj_q_actor = hj_q.detach()
        lam_safe = self.hj_dual_lambda.to(device=dev, dtype=dt).clamp(0.0, 20.0)
        hj_excess = F.relu(hj_q_actor)
        loss_actor_safe = (
            -q_r_actor.mean()
            + lam_safe * hj_excess.mean()
            + 0.5 * hj_excess.square().mean()
            + float(self.cfg.safefql_alpha_distill) * loss_distill
        )

        total_loss = loss_cfm + loss_qr + loss_iql_v + loss_hj_q + loss_hj_v + loss_actor_safe
        return dict(
            total_loss=total_loss,
            loss_cfm=loss_cfm,
            loss_qr=loss_qr,
            loss_iql_v=loss_iql_v,
            loss_hj_q=loss_hj_q,
            loss_hj_v=loss_hj_v,
            loss_distill=loss_distill,
            loss_actor_safe=loss_actor_safe,
            hj_excess_mean=hj_excess.mean(),
            hj_dual_lambda=lam_safe,
            teacher_controls=mu_teacher,
        )

    def compute_dro_flow_simpo_loss(
        self,
        out: dict[str, torch.Tensor],
        *,
        realized_net_return: torch.Tensor,
        unfilled_delta: torch.Tensor,
        win_controls: torch.Tensor,
        lose_controls: torch.Tensor,
        win_weights: torch.Tensor | None = None,
        lose_weights: torch.Tensor | None = None,
        advantage_weights: torch.Tensor | None = None,
        hj_hazard: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute joint DRO-CVaR + SafeFQL CFM/Distillation + VerifiableSimPO + Pacing loss.

        Guarantees 100% live gradients across EVERY trainable parameter (0 syncs, ZERO ODE BPTT
        when `use_safefql_onestep=True`).
        """
        cond_h = out["cond_h"]
        z_1 = out["flow_controls"]
        z_0 = out.get("prior_controls", torch.zeros_like(z_1))
        dro_cvar_est = out["dro_cvar_est"]
        w_pred = out["target_weights"]
        p_pred = out["pacing_schedule"]
        target_gross = out["target_gross"]

        bsz = int(z_1.shape[0])
        dev, dt = z_1.device, z_1.dtype

        r_net = _sanitize(realized_net_return.to(device=dev, dtype=dt).reshape(bsz))
        unfilled = _sanitize(unfilled_delta.to(device=dev, dtype=dt))
        z_win = _sanitize(win_controls.to(device=dev, dtype=dt))
        z_lose = _sanitize(lose_controls.to(device=dev, dtype=dt))

        # 1. Advantage-Weighted Conditional Flow Matching Loss (CFM-only; ZERO ODE BPTT!)
        z0_cfm = torch.zeros_like(z_win)
        tau = torch.rand(bsz, device=dev, dtype=dt, generator=generator)
        z_tau = (1.0 - tau.unsqueeze(-1)) * z0_cfm + tau.unsqueeze(-1) * z_win
        pred_vel = self.velocity(z_tau, tau, cond_h)
        target_vel = z_win - z0_cfm
        flow_mse = (pred_vel - target_vel).square().mean(dim=-1)
        if advantage_weights is not None:
            w_adv = _sanitize(advantage_weights.to(device=dev, dtype=dt).reshape(bsz)).clamp_min(
                0.1
            )
            w_adv = w_adv / w_adv.mean().clamp_min(1e-6)
            loss_flow = (flow_mse * w_adv).mean()
        else:
            loss_flow = flow_mse.mean()

        # 2. VerifiableSimPO Preference Contrastive Loss (pull toward winner, repel hard negative)
        dist_win_c = (z_1 - z_win).square().mean(dim=-1)
        dist_lose_c = (z_1 - z_lose).square().mean(dim=-1)
        if win_weights is not None and lose_weights is not None and int(w_pred.shape[1]) > 0:
            ww = _sanitize(win_weights.to(device=dev, dtype=dt))
            wl = _sanitize(lose_weights.to(device=dev, dtype=dt))
            dist_win_w = (w_pred - ww).square().mean(dim=-1)
            dist_lose_w = (w_pred - wl).square().mean(dim=-1)
            margin_raw = (dist_lose_c - dist_win_c) + 4.0 * (dist_lose_w - dist_win_w)
        else:
            margin_raw = dist_lose_c - dist_win_c
        simpo_logits = float(self.cfg.simpo_beta) * (margin_raw - float(self.cfg.simpo_margin))
        loss_simpo = -F.logsigmoid(simpo_logits).mean()

        # 3. Distributional Quantile Huber Calibration + Rockafellar-Uryasev DRO-CVaR Constraint
        # Calibrate cvar_critic on detached (cond_h, z_1); score actor constraint with detached
        # critic weights so single-optimizer training cannot reward-hack cvar_critic!
        cal_in = torch.cat((cond_h.detach(), z_1.detach()), dim=-1)
        cal_out = self.cvar_critic(cal_in)
        cal_quantiles = cal_out[:, :-1]
        cal_var_eta = cal_out[:, -1]

        taus = self._quantile_taus.to(device=dev, dtype=dt)
        td_err = r_net.unsqueeze(-1) - cal_quantiles  # [B, K_q]
        abs_e = td_err.abs()
        huber = torch.where(abs_e <= 1.0, 0.5 * td_err.square(), abs_e - 0.5)
        q_weight = (taus.unsqueeze(0) - (td_err.detach() < 0.0).to(dtype=dt)).abs()
        loss_quantile = (q_weight * huber).mean()

        realized_loss = -r_net
        alpha = float(self.cfg.cvar_alpha)
        ru_emp = cal_var_eta + F.relu(realized_loss - cal_var_eta) / max(1.0 - alpha, 1e-3)
        loss_ru_var = ru_emp.mean()

        actor_cvar_out = _eval_seq_detached_params(
            self.cvar_critic, torch.cat((cond_h, z_1), dim=-1)
        )
        actor_loss_q = -actor_cvar_out[:, :-1]
        actor_var_eta = actor_cvar_out[:, -1]
        actor_ru_cvar = actor_var_eta + F.relu(actor_loss_q - actor_var_eta.unsqueeze(-1)).mean(
            dim=-1
        ) / max(1.0 - alpha, 1e-3)
        actor_q_std = torch.sqrt(actor_loss_q.var(dim=-1, unbiased=False) + 1e-6)
        dro_cvar_actor = actor_ru_cvar + float(self.cfg.dro_ambiguity_rho) * actor_q_std

        lam = self.cvar_dual_lambda.to(device=dev, dtype=dt).clamp(0.0, 20.0)
        cvar_excess = F.relu(dro_cvar_actor - float(self.cfg.cvar_budget))
        loss_cvar_constraint = lam * cvar_excess.mean() + 0.5 * cvar_excess.square().mean()

        # 3b. Wave-11 SafeFQL 1-Step Distillation + IQL Expectile + HJ Reachability Critic
        if self.cfg.use_safefql_onestep and self.onestep_actor is not None:
            if hj_hazard is not None:
                ell_cur = _sanitize(hj_hazard.to(device=dev, dtype=dt).reshape(bsz)).clamp(
                    -1.0, 5.0
                )
            else:
                dd_proxy = F.relu(-r_net)
                t1_proxy = torch.zeros(bsz, device=dev, dtype=dt)
                adv_proxy = (
                    unfilled.abs().sum(dim=-1) if unfilled.ndim > 1 else unfilled.abs().reshape(bsz)
                )
                ell_cur = self.compute_institutional_hj_hazard(
                    dd_proxy,
                    t1_proxy,
                    adv_proxy,
                    dd_cap=float(self.cfg.safefql_dd_cap),
                    t1_lock_cap=float(self.cfg.safefql_t1_lock_cap),
                    adv_stress_cap=float(self.cfg.safefql_adv_stress_cap),
                )
            assert self.iql_v_critic is not None
            assert self.hj_q_critic is not None
            assert self.hj_v_critic is not None
            iql_v_cal = self.iql_v_critic(cond_h.detach()).squeeze(-1)
            hj_q_cal = self.hj_q_critic(cal_in).squeeze(-1)
            hj_v_cal = self.hj_v_critic(cond_h.detach()).squeeze(-1)
            diff_vr = cal_quantiles.mean(dim=-1).detach() - iql_v_cal
            tau_iql = float(self.cfg.safefql_iql_expectile)
            loss_iql_v = (
                torch.where(diff_vr < 0.0, 1.0 - tau_iql, tau_iql) * diff_vr.square()
            ).mean()
            loss_hj_q = F.smooth_l1_loss(hj_q_cal, ell_cur)
            diff_vhj = hj_q_cal.detach() - hj_v_cal
            tau_hj = float(self.cfg.safefql_hj_expectile)
            loss_hj_v = (
                torch.where(diff_vhj < 0.0, 1.0 - tau_hj, tau_hj) * diff_vhj.square()
            ).mean()
            mu_teacher = self.integrate_teacher_flow(z_0, cond_h)
            loss_distill = (z_1 - mu_teacher.detach()).square().mean()
            lam_safe = self.hj_dual_lambda.to(device=dev, dtype=dt).clamp(0.0, 20.0)
            # Detach hj_q_critic weights so safety penalty updates ONLY actor controls z_1!
            if isinstance(self.hj_q_critic, nn.Sequential):
                hj_q_actor = _eval_seq_detached_params(
                    self.hj_q_critic, torch.cat((cond_h.detach(), z_1), dim=-1)
                ).squeeze(-1)
            else:
                hj_q_actor = hj_q_cal.detach()
            hj_pen = lam_safe * F.relu(hj_q_actor).mean()
            loss_safefql = (
                loss_iql_v
                + loss_hj_q
                + loss_hj_v
                + 0.25 * float(self.cfg.safefql_alpha_distill) * loss_distill
                + 0.25 * hj_pen
            )
        else:
            loss_distill = torch.zeros((), device=dev, dtype=dt)
            loss_hj_q = torch.zeros((), device=dev, dtype=dt)
            loss_safefql = torch.zeros((), device=dev, dtype=dt)

        # 4. Execution Pacing & Non-Completion Reg (live grads on pacing_head & gross_head!)
        # Penalizes unfilled carryover inversely to pacing (faster pacing as carryover grows)
        # AND penalizes excessive pacing under elevated CVaR risk!
        if int(p_pred.shape[1]) > 0:
            carry_mag = unfilled.abs()
            non_comp_term = (carry_mag * (1.0 - p_pred)).mean()
            cautious_pace_term = (
                p_pred.square().mean(dim=-1) * (0.05 + F.relu(dro_cvar_actor.detach()))
            ).mean()
            loss_pacing = 2.0 * non_comp_term + cautious_pace_term
            # Direct differentiable utility surrogate anchoring raw_weight_logits + gross_head
            w_utility = (
                -(w_pred * unfilled.detach()).sum(dim=-1).mean() * 0.05
                + 0.02 * (target_gross - float(self.cfg.rules.gross_floor) - 0.15).square().mean()
            )
        else:
            loss_pacing = torch.zeros((), device=dev, dtype=dt)
            w_utility = 0.02 * (target_gross - float(self.cfg.rules.gross_floor)).square().mean()

        total_loss = (
            loss_flow
            + loss_simpo
            + loss_quantile
            + 0.25 * loss_ru_var
            + loss_cvar_constraint
            + loss_safefql
            + loss_pacing
            + w_utility
        )
        return dict(
            total_loss=total_loss,
            loss_flow=loss_flow,
            loss_simpo=loss_simpo,
            loss_quantile=loss_quantile,
            loss_ru_var=loss_ru_var,
            loss_cvar_constraint=loss_cvar_constraint,
            loss_safefql=loss_safefql,
            loss_safefql_distill=loss_distill,
            loss_hj_q=loss_hj_q,
            loss_pacing=loss_pacing,
            dro_cvar_mean=dro_cvar_est.mean(),
            cvar_dual_lambda=lam,
            hj_dual_lambda=self.hj_dual_lambda.to(device=dev, dtype=dt),
        )

    @torch.no_grad()
    def update_dual_multiplier(
        self,
        realized_cvar: torch.Tensor,
        realized_hj_excess: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Zero-sync dual ascent step for CVaR & SafeFQL HJ Lagrangian multipliers."""
        excess = _sanitize(realized_cvar.detach().float().mean()) - float(self.cfg.cvar_budget)
        new_lam = (self.cvar_dual_lambda + float(self.cfg.dual_lr) * excess).clamp(0.0, 20.0)
        self.cvar_dual_lambda.copy_(new_lam)
        if realized_hj_excess is not None:
            hj_ex = _sanitize(realized_hj_excess.detach().float().mean())
            new_hj = (self.hj_dual_lambda + float(self.cfg.dual_lr) * hj_ex).clamp(0.0, 20.0)
            self.hj_dual_lambda.copy_(new_hj)
        return self.cvar_dual_lambda.clone()

    @torch.no_grad()
    def record_crisis_gradient(self) -> torch.Tensor:
        """Store current crisis-regime gradient into OGP orthonormal basis (0 syncs)."""
        return self.ogp.record_regime_gradient(list(self.parameters()))

    @torch.no_grad()
    def project_gradients_ogp_(self, *, proj_strength: float = 1.0) -> dict[str, torch.Tensor]:
        """Project current gradients orthogonally to stored crisis subspace (0 syncs)."""
        return self.ogp.project_gradients_(list(self.parameters()), proj_strength=proj_strength)


# ---------------------------------------------------------------------------
# 8. End-to-End Institutional Rollout & Audit Helper
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_institutional_rl_rollout(
    env: InstitutionalMultiRegimeRLEnv,
    policy: CausalDROFlowExecutionPolicy,
    *,
    batch_size: int = 10,
    scenario_ids: torch.Tensor | None = None,
    auditor: InstitutionalAntiRewardHackingAuditor | None = None,
    seed: int = 7,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run a full zero-sync rollout across scenarios and return `(trace, audit_report)`."""
    gen = torch.Generator(device=env.device).manual_seed(int(seed))
    obs = env.reset(batch_size=batch_size, scenario_ids=scenario_ids, generator=gen)

    gross_rs, net1s, net2s, net3s, costs = [], [], [], [], []
    gross_exps, proj_gross_exps, att_floors, phys_att_floors, pace_throttles = [], [], [], [], []
    turns, viols, parts, scs = [], [], [], []
    t1_blocks, lim_blocks, halt_blocks, ssr_blocks, adv_caps, delist_losses = (
        [],
        [],
        [],
        [],
        [],
        [],
    )

    for _ in range(env.episode_len):
        out = policy(
            obs["state_vec"],
            obs["asset_features"],
            asset_mask=obs["asset_mask"],
            adv_usd=obs["adv_phys"],
            sigma_phys=obs["sigma_phys"],
            w_prev=obs["w_prev"],
        )
        obs, _rew, _done, info = env.step_weights(
            out["target_weights"], pacing_schedule=out["pacing_schedule"]
        )
        gross_rs.append(info["gross_return"])
        net1s.append(info["net_return_1x"])
        net2s.append(info["net_return_2x"])
        net3s.append(info["net_return_3x"])
        costs.append(info["total_cost_1x"])
        gross_exps.append(info["gross_exposure"])
        proj_gross_exps.append(info["weights_projected"].abs().sum(dim=-1))
        att_floors.append(info["attainable_gross_floor"])
        phys_att_floors.append(info["physical_attainable_gross"])
        pace_throttles.append(info["pacing_throttled_vol"])
        turns.append(info["turnover"])
        viols.append(info["post_proj_violation_rate"])
        parts.append(info["max_participation_realized"])
        scs.append(info["scenario_ids"])
        t1_blocks.append(info["t_plus_1_blocked_vol"])
        lim_blocks.append(info["limit_blocked_vol"])
        halt_blocks.append(info["halt_blocked_vol"])
        ssr_blocks.append(info["ssr_blocked_vol"])
        adv_caps.append(info["adv_capped_vol"])
        delist_losses.append(info["delisting_loss"])

    trace = dict(
        gross_returns=torch.stack(gross_rs, dim=0),
        net_returns_1x=torch.stack(net1s, dim=0),
        net_returns_2x=torch.stack(net2s, dim=0),
        net_returns_3x=torch.stack(net3s, dim=0),
        total_cost_1x=torch.stack(costs, dim=0),
        gross_exposure=torch.stack(gross_exps, dim=0),
        projected_gross_exposure=torch.stack(proj_gross_exps, dim=0),
        attainable_gross_floor=torch.stack(att_floors, dim=0),
        physical_attainable_gross=torch.stack(phys_att_floors, dim=0),
        pacing_throttled_vol=torch.stack(pace_throttles, dim=0),
        turnover=torch.stack(turns, dim=0),
        post_proj_violation_rate=torch.stack(viols, dim=0),
        max_participation_realized=torch.stack(parts, dim=0),
        scenario_ids=torch.stack(scs, dim=0),
        t_plus_1_blocked_vol=torch.stack(t1_blocks, dim=0),
        limit_blocked_vol=torch.stack(lim_blocks, dim=0),
        halt_blocked_vol=torch.stack(halt_blocks, dim=0),
        ssr_blocked_vol=torch.stack(ssr_blocks, dim=0),
        adv_capped_vol=torch.stack(adv_caps, dim=0),
        delisting_loss=torch.stack(delist_losses, dim=0),
    )
    # 6B-P0-1: Validate rules.allow_v15_selective_abstention unconditionally (even with auditor)!
    rules_allow_abstention = _require_strict_bool(
        "allow_v15_selective_abstention", env.cfg.rules.allow_v15_selective_abstention
    )
    if auditor is not None:
        aud = auditor
    elif rules_allow_abstention:
        aud = InstitutionalAntiRewardHackingAuditor(
            AntiRewardHackingConfig(
                gross_floor=env.cfg.rules.gross_floor,
                hard_gross_floor_min=env.cfg.rules.hard_gross_floor_min,
                allow_v15_selective_abstention=True,
            )
        )
    else:
        aud = InstitutionalAntiRewardHackingAuditor(
            AntiRewardHackingConfig(
                gross_floor=max(float(env.cfg.rules.gross_floor), HARD_GROSS_FLOOR_MIN),
                hard_gross_floor_min=HARD_GROSS_FLOOR_MIN,
                allow_v15_selective_abstention=False,
            )
        )
    report = aud.audit_rollout_trace(trace, rules=env.cfg.rules)
    return trace, report

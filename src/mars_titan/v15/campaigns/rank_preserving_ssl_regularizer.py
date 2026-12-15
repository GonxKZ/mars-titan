"""Mathematically feasible, rank-bounded Gram-matrix / variance-covariance SSL regularizer.

Root Cause Addressed (§08 Representation-Rank Collapse Forensic Audit):
  On a centered cross-sectional batch `Z_c in R^{N x D}` (e.g. `N = 64` US assets, `D = 128`
  hidden channels), the empirical covariance matrix `C = (1 / (N - 1)) Z_c^T Z_c in R^{D x D}`
  has strictly bounded rank `rank(C) <= r_max = min(N - 1, D) = 63 < 128`.
  Legacy VICReg (`v15_frontier_integration.py:749-756`) simultaneously demands:
      std_j(Z_c) >= 1.0  (all j = 1..D)   AND   off_diag(C) -> 0  (C -> I_D),
  which is algebraically impossible whenever `N - 1 < D`! By Cauchy-Schwarz on the column-unit
  correlation matrix `R` (`rank(R) <= r_max`, `tr(R) = D`), ANY centered `Z_c` with diagonal
  variances `C_jj >= c_0 > 0` suffers a strictly positive irreducible off-diagonal energy floor:
      ||C_off||_F^2 >= c_0^2 * D * (D / r_max - 1) > 0.
  At `N = 64, D = 128` (`r_max = 63`, `c_0 = 64/63`), `||C_off||_F^2 >= 136.288`
  (`loss_cov >= 0.008318` irreducible!).

Exact Feasible Primal-Dual Gram Formulation (Zero SVD/Eig/cuSOLVER, Zero Host Syncs):
  For centered `Z_c` with valid count `N_v >= 2`, `r_max = min(N_v - 1, D)`:
    - Unpartitioned `N <= D`: Dual sample Gram `A_G = Z_c Z_c^T [N, N]`
    - Unpartitioned `N > D` AND FM-8 partitioned (any `N`, linear `O(N*D^2)` up to `N = 15,000+`):
      Exact per-partition primal feature scatter `A_C(p) = Z_{c,p}^T Z_{c,p} [D, D]`.
  Both share identical non-zero eigenvalues `lambda_1, ..., lambda_r`, trace
  `tr(A) = ||Z_c||_F^2`, and squared Frobenius norm `tr(A^2) = ||A||_F^2`, giving the exact
  participation ratio (Renyi-2 effective rank):
      r_eff(Z_c) = (tr(A))^2 / tr(A^2) in [1, r_max].
  Crucially, computing `A_C(p) = Z_{c,p}^T Z_{c,p}` per FM-8 partition completely eliminates the
  quadratic `[N, N]` allocation (`1.8 GiB` at `N = 15,000` -> `~36 MiB` peak!) while staying
  100% deterministic (pure GEMM, zero `atomicAdd`), zero host syncs, zero Dynamo breaks, and
  exact `0-ULP` FM-8 isolated!
  Moreover, for `N_v - 1 <= D`, the normalized dual-Gram distance to the exact feasible
  rank-`(N_v - 1)` centering projector `P_S = I_S - (1 / N_v) m m^T` satisfies the exact identity:
      (1 / (N_v - 1)) * || ((N_v - 1) / tr(A_G)) * A_G - P_S ||_F^2 == (N_v - 1) / r_eff - 1,
  and for `D < N_v - 1` the primal identity is `(1 / D) * || (D / tr(A_C)) * A_C - I_D ||_F^2
  == D / r_eff - 1`. Thus `L_gram = r_max / r_eff - 1 >= 0` achieves exact `0.0` at every
  Parseval tight frame `Z_c = sqrt(D / r_max) * gamma * U Q^T` (`r_eff = r_max` AND
  `std_j = gamma` for all `j = 1..D` simultaneously!).

Engineering Guarantees:
  - OFF by default (`enabled=False` -> literal 0-ULP no-op parity, zero RNG/graph mutation).
  - Strict IEEE-754 FP32 I/O + internal FP64 math under `torch.amp.autocast(..., enabled=False)`.
  - Zero host syncs (no `.item()`, `.tolist()`, `torch.unique`, or Python data-dependent branches),
    zero `cuSOLVER` (`svd`/`eig`), zero `torch._dynamo` graph breaks, `CUDAGraph`-capture safe.
  - `0 * NaN`-safe double-`torch.where` masking in forward and backward.
  - Exact `0-ULP` FM-8 cross-market partition isolation (`fm8_partition_id`).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "RankPreservingSSLConfig",
    "RankPreservingSSLOutput",
    "RankPreservingGramCovRegularizer",
    "compute_rank_preserving_ssl_loss",
    "add_rank_preserving_ssl_loss",
]

LossMode = Literal["gram_isotropy", "rank_floor"]
PartitionReduction = Literal["mean", "sum"]


@contextlib.contextmanager
def _disable_autocast(device: torch.device):
    """Disable PyTorch AMP autocast on CPU or CUDA so internal Gram math stays strict FP64."""
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        yield


@dataclass(frozen=True)
class RankPreservingSSLConfig:
    """Configuration for the mathematically feasible rank-preserving SSL regularizer.

    Default is `enabled=False` to guarantee literal `0-ULP` parity when unconfigured.
    """

    enabled: bool = False
    loss_mode: LossMode = "rank_floor"
    w_gram_rank: float = 0.10
    w_var_floor: float = 0.10
    std_floor: float = 0.50
    target_rank_fraction: float = 0.50
    target_rank_cap: float | None = None
    partition_reduction: PartitionReduction = "mean"
    max_fm8_partitions: int = 16
    eps: float = 1e-12
    var_eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.loss_mode not in ("gram_isotropy", "rank_floor"):
            raise ValueError(
                f"loss_mode must be 'gram_isotropy' or 'rank_floor'; got {self.loss_mode!r}"
            )
        if self.partition_reduction not in ("mean", "sum"):
            raise ValueError(
                f"partition_reduction must be 'mean' or 'sum'; got {self.partition_reduction!r}"
            )
        if not isinstance(self.max_fm8_partitions, int) or self.max_fm8_partitions < 1:
            raise ValueError(
                f"max_fm8_partitions must be int >= 1; got {self.max_fm8_partitions!r}"
            )
        if not (math.isfinite(self.w_gram_rank) and self.w_gram_rank >= 0.0):
            raise ValueError(f"w_gram_rank must be finite >= 0; got {self.w_gram_rank}")
        if not (math.isfinite(self.w_var_floor) and self.w_var_floor >= 0.0):
            raise ValueError(f"w_var_floor must be finite >= 0; got {self.w_var_floor}")
        if not (math.isfinite(self.std_floor) and self.std_floor >= 0.0):
            raise ValueError(f"std_floor must be finite >= 0; got {self.std_floor}")
        if not (
            math.isfinite(self.target_rank_fraction) and 0.0 < self.target_rank_fraction <= 1.0
        ):
            raise ValueError(
                f"target_rank_fraction must be in (0, 1]; got {self.target_rank_fraction}"
            )
        if self.target_rank_cap is not None and not (
            math.isfinite(self.target_rank_cap) and self.target_rank_cap >= 1.0
        ):
            raise ValueError(
                f"target_rank_cap must be None or finite >= 1.0; got {self.target_rank_cap}"
            )
        if not (math.isfinite(self.eps) and self.eps > 0.0):
            raise ValueError(f"eps must be finite > 0; got {self.eps}")
        if not (math.isfinite(self.var_eps) and self.var_eps > 0.0):
            raise ValueError(f"var_eps must be finite > 0; got {self.var_eps}")


@dataclass(frozen=True)
class RankPreservingSSLOutput:
    """Outputs and zero-sync scalar tensor diagnostics of the rank-preserving regularizer."""

    loss: Tensor
    gram_rank_loss: Tensor
    var_floor_loss: Tensor
    effective_rank: Tensor
    feasible_max_rank: Tensor
    target_rank: Tensor
    active_partitions: Tensor
    enabled: bool


def _coerce_valid_mask(
    valid_mask: Tensor | None,
    n_rows: int,
    device: torch.device,
) -> Tensor:
    """Convert optional 1D/2D validity mask to a `[N]` bool tensor with zero host syncs."""
    if valid_mask is None:
        return torch.ones((n_rows,), device=device, dtype=torch.bool)
    vm = valid_mask.to(device=device)
    if vm.ndim == 2:
        vm = (
            vm.all(dim=-1)
            if vm.dtype == torch.bool
            else (torch.isfinite(vm) & (vm > 0.5)).all(dim=-1)
        )
    elif vm.ndim != 1:
        raise ValueError(
            f"valid_mask must be 1D or 2D with leading dim {n_rows}; got {tuple(vm.shape)}"
        )
    if vm.shape[0] != n_rows:
        raise ValueError(f"valid_mask length {vm.shape[0]} != N ({n_rows})")
    if vm.dtype == torch.bool:
        return vm
    return torch.isfinite(vm) & (vm > 0.5)


def _compute_feasible_target(
    r_max: Tensor,
    cfg: RankPreservingSSLConfig,
) -> Tensor:
    """Return feasible target rank `r_target <= r_max = min(N_v - 1, D)` in FP64."""
    if cfg.loss_mode == "gram_isotropy":
        return r_max
    r_frac = (r_max * cfg.target_rank_fraction).clamp_min(1.0)
    if cfg.target_rank_cap is not None:
        r_cap = torch.full_like(r_max, cfg.target_rank_cap)
        r_frac = torch.minimum(r_frac, r_cap)
    return torch.minimum(r_max, r_frac).clamp_min(1.0)


def _compute_gram_rank_term(
    inv_r_eff: Tensor,
    r_target: Tensor,
    cfg: RankPreservingSSLConfig,
) -> Tensor:
    """Compute exact feasible Gram isotropy or C^1 squared-hinge rank-floor penalty."""
    excess = r_target * inv_r_eff - 1.0
    if cfg.loss_mode == "gram_isotropy":
        return F.relu(excess)
    return F.relu(excess).square()


def compute_rank_preserving_ssl_loss(
    h: Tensor,
    config: RankPreservingSSLConfig | None = None,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
) -> RankPreservingSSLOutput:
    """Compute mathematically feasible rank-preserving Gram + variance-floor SSL regularization.

    Applied directly to backbone representations `h [N, D]` (NOT bypassed through a nonlinear
    predictor!). Strictly FP64 internal math under `autocast(enabled=False)`, zero host syncs,
    zero `cuSOLVER`, `0 * NaN`-safe double-`where` backward, and `0-ULP` FM-8 isolated.
    """
    cfg = config if config is not None else RankPreservingSSLConfig()
    if h.ndim != 2:
        raise ValueError(f"h must be 2D [N, D]; got shape {tuple(h.shape)}")

    device = h.device
    out_dtype = h.dtype if h.is_floating_point() else torch.float32
    if not cfg.enabled:
        z0 = torch.zeros((), device=device, dtype=out_dtype)
        return RankPreservingSSLOutput(
            loss=z0,
            gram_rank_loss=z0,
            var_floor_loss=z0,
            effective_rank=z0,
            feasible_max_rank=z0,
            target_rank=z0,
            active_partitions=z0,
            enabled=False,
        )

    n_rows = h.shape[0]
    d_feat = h.shape[1]

    with _disable_autocast(device):
        z64 = torch.zeros((), device=device, dtype=torch.float64)
        if n_rows < 2 or d_feat < 1:
            h64_deg = h.to(dtype=torch.float64)
            z_deg = (
                torch.where(torch.isfinite(h64_deg), h64_deg, torch.zeros_like(h64_deg)).sum() * 0.0
            ).to(dtype=out_dtype)
            z_out = z64.to(dtype=out_dtype)
            return RankPreservingSSLOutput(
                loss=z_deg,
                gram_rank_loss=z_deg,
                var_floor_loss=z_deg,
                effective_rank=z_out,
                feasible_max_rank=z_out,
                target_rank=z_out,
                active_partitions=z_out,
                enabled=True,
            )

        h64 = h.to(dtype=torch.float64)
        h_fin = torch.isfinite(h64)
        fin_row = h_fin.all(dim=-1)
        vm_struct = _coerce_valid_mask(valid_mask, n_rows, device)
        m_eff = vm_struct & fin_row

        # Double-where input sanitization guarantees zero `0 * NaN` gradient leakage in backward.
        zero_h = torch.zeros_like(h64)
        h_finite_clean = torch.where(h_fin, h64, zero_h)
        h_clean = torch.where(m_eff.unsqueeze(-1), h_finite_clean, zero_h)

        d_f64 = torch.full((), float(d_feat), device=device, dtype=torch.float64)
        eps_root4 = math.pow(cfg.eps, 0.25)
        var_eps_sqrt = math.sqrt(cfg.var_eps)

        if fm8_partition_id is None:
            m_f64 = m_eff.to(dtype=torch.float64)
            n_valid = m_f64.sum()
            active = n_valid >= 2.0
            n_denom = n_valid.clamp_min(1.0)

            # Scale-first overflow guard: keeps mean, Gram, and variance finite up to ~1e300
            scale = h_clean.abs().amax().detach().clamp_min(1.0)
            h_s = h_clean / scale
            mu_s = h_s.sum(dim=0, keepdim=True) / n_denom
            zc_s = torch.where(m_eff.unsqueeze(-1), h_s - mu_s, zero_h)
            eps_s = (eps_root4 / scale).square().square().clamp_min(1e-300)

            tr_a = (zc_s * zc_s).sum()
            if n_rows <= d_feat:
                # Dual N x N Gram (exact & faster when N <= D, e.g. N=64, D=128)
                gram = zc_s @ zc_s.T
                tr_a2 = (gram * gram).sum()
            else:
                # Primal D x D scatter (exact & faster when N > D)
                cov_un = zc_s.T @ zc_s
                tr_a2 = (cov_un * cov_un).sum()

            # Cheat-proof inverse participation ratio: -> 1.0 on total collapse (tr_a -> 0)
            inv_r_eff = (tr_a2 + eps_s) / (tr_a * tr_a + eps_s)
            r_eff_raw = 1.0 / inv_r_eff
            r_max = torch.minimum((n_valid - 1.0).clamp_min(1.0), d_f64)
            r_target = _compute_feasible_target(r_max, cfg)

            gram_loss_raw = _compute_gram_rank_term(inv_r_eff, r_target, cfg)

            # Consistent unbiased (N_v - 1) per-dimension variance floor (dead-col & 1e300 safe)
            denom_var = (n_valid - 1.0).clamp_min(1.0)
            var_d_s_probe = (zc_s.detach() * zc_s.detach()).sum(dim=0) / denom_var
            col_scale = (scale * torch.sqrt(var_d_s_probe.clamp_min(0.0))).clamp_min(1.0)
            zc_col = zc_s * (scale / col_scale).unsqueeze(0)
            var_d_col = (zc_col * zc_col).sum(dim=0) / denom_var
            var_eps_col = (var_eps_sqrt / col_scale).square().clamp_min(1e-300)
            std_d = col_scale * torch.sqrt(var_d_col + var_eps_col)
            var_loss_raw = F.relu(cfg.std_floor - std_d).square().mean()

            gram_loss = torch.where(active, gram_loss_raw, z64)
            var_loss = torch.where(active, var_loss_raw, z64)
            r_eff_out = torch.where(active, r_eff_raw, z64)
            r_max_out = torch.where(active, r_max, z64)
            r_tgt_out = torch.where(active, r_target, z64)
            n_act_out = active.to(dtype=torch.float64)
        else:
            pid = fm8_partition_id.to(device=device)
            if pid.ndim != 1 or pid.shape[0] != n_rows:
                raise ValueError(
                    f"fm8_partition_id must be 1D of length {n_rows}; got {tuple(pid.shape)}"
                )
            # Canonical FM-8 sentinel contract: pid < 0 rows are strictly inactive (never pooled).
            # Linear O(N*D^2) per-FM8 covariance formulation: ZERO [N, N] allocation (scales cleanly
            # to N = 15,000+ full-universe batches!), pure deterministic GEMM (no atomicAdd),
            # zero host syncs, zero Dynamo graph breaks, and exact 0-ULP FM-8 isolation!
            pid_i64 = pid.to(dtype=torch.int64)
            pid_valid = pid_i64 >= 0
            vm_struct_fm8 = vm_struct & pid_valid
            m_eff_fm8 = m_eff & pid_valid
            h_clean_fm8 = torch.where(m_eff_fm8.unsqueeze(-1), h_finite_clean, zero_h)

            # Group identical non-negative partition IDs into compact segment indices [0, P-1]
            # strictly from `pid` (never from `h`), preserving exact 0-ULP isolation across markets.
            p_cap = min(n_rows, int(cfg.max_fm8_partitions))
            pid_key = torch.where(pid_valid, pid_i64, torch.full_like(pid_i64, -1))
            pid_sorted, order = torch.sort(pid_key, stable=True)
            is_new = torch.cat(
                [
                    torch.ones((1,), device=device, dtype=torch.bool),
                    pid_sorted[1:] != pid_sorted[:-1],
                ],
                dim=0,
            )
            seg_sorted = torch.cumsum(is_new.to(dtype=torch.int64), dim=0) - 1  # [N]
            in_cap = seg_sorted < p_cap
            seg_idx = seg_sorted.clamp(0, p_cap - 1)  # [N]

            m_s = m_eff_fm8.index_select(0, order) & in_cap  # [N]
            vm_s = vm_struct_fm8.index_select(0, order) & in_cap  # [N]
            h_s_raw = torch.where(
                m_s.unsqueeze(-1), h_clean_fm8.index_select(0, order), zero_h
            )  # [N, D]

            m_s_f = m_s.to(dtype=torch.float64)
            # Zero-sync one-hot matrix [N, P] via broadcast equality (avoids F.one_hot's internal
            # `_local_scalar_dense` bounds check host sync!)
            p_arange = torch.arange(p_cap, device=device, dtype=torch.int64).unsqueeze(0)
            one_hot_base = (seg_idx.unsqueeze(1) == p_arange).to(dtype=torch.float64)  # [N, P]
            one_hot_m = one_hot_base * m_s_f.unsqueeze(-1)  # [N, P]

            # Per-partition valid counts (depends strictly on rows in same partition)
            n_p = one_hot_m.sum(dim=0)  # [P]
            part_active = n_p >= 2.0  # [P]
            n_p_safe = n_p.clamp_min(1.0)  # [P]

            # Per-partition scale-first guard: prevents 0 * +inf leaks even if Partition B is 1e300
            h_row_amax = h_s_raw.detach().abs().amax(dim=-1)  # [N], exact 0.0 on invalid rows
            part_scale_p = (
                (one_hot_m * h_row_amax.unsqueeze(-1)).amax(dim=0).detach().clamp_min(1.0)
            )  # [P]
            part_scale_row = part_scale_p.index_select(0, seg_idx)  # [N]
            h_s = h_s_raw / part_scale_row.unsqueeze(-1)  # [N, D], strictly in [-1, 1]

            # Per-partition mean & centered residuals (exact 0-ULP FM-8 isolation)
            mu_p = (one_hot_m.T @ h_s) / n_p_safe.unsqueeze(-1)  # [P, D]
            zc_s = torch.where(
                m_s.unsqueeze(-1), h_s - mu_p.index_select(0, seg_idx), zero_h
            )  # [N, D], strictly in [-2, 2]
            eps_s_p = (eps_root4 / part_scale_p).square().square().clamp_min(1e-300)  # [P]

            # Exact per-partition primal scatter C_p = Z_p^T Z_p [P, D, D] via chunked deterministic
            # GEMM: tr(C_p) == tr(G_p) and tr(C_p^2) == tr(G_p^2) algebraically for ALL (N_p, D),
            # with O(N * D + P * D^2) memory (ZERO [N, N] and ZERO [N, D, D] tensors!).
            d_row = (zc_s * zc_s).sum(dim=-1)  # [N]
            tr_a_p = one_hot_m.T @ d_row  # [P]

            chunk_rows = 256 if d_feat <= 128 else 64
            d2 = d_feat * d_feat
            cov_flat = torch.zeros((p_cap, d2), device=device, dtype=torch.float64)
            for start in range(0, n_rows, chunk_rows):
                end = min(start + chunk_rows, n_rows)
                zc_blk = zc_s[start:end]  # [C, D]
                oh_blk = one_hot_m[start:end]  # [C, P]
                outer_flat = (zc_blk.unsqueeze(2) * zc_blk.unsqueeze(1)).reshape(end - start, d2)
                cov_flat = cov_flat + (oh_blk.T @ outer_flat)
            tr_a2_p = (cov_flat * cov_flat).sum(dim=-1)  # [P]

            inv_r_eff_p = (tr_a2_p + eps_s_p) / (tr_a_p * tr_a_p + eps_s_p)
            r_eff_p = 1.0 / inv_r_eff_p
            r_max_p = torch.minimum((n_p - 1.0).clamp_min(1.0), d_f64)
            r_tgt_p = _compute_feasible_target(r_max_p, cfg)

            gram_loss_p_raw = _compute_gram_rank_term(inv_r_eff_p, r_tgt_p, cfg)

            # Per-partition unbiased per-dimension variance floor (dead-col & 1e300 safe)
            denom_var_p = (n_p - 1.0).clamp_min(1.0).unsqueeze(-1)  # [P, 1]
            zc_s_det = zc_s.detach()
            part_ss_probe = one_hot_m.T @ (zc_s_det * zc_s_det)  # [P, D]
            col_scale_pd = (
                part_scale_p.unsqueeze(-1)
                * torch.sqrt((part_ss_probe / denom_var_p).clamp_min(0.0))
            ).clamp_min(1.0)  # [P, D]
            col_scale_row = col_scale_pd.index_select(0, seg_idx)  # [N, D]
            zc_col = zc_s * (part_scale_row.unsqueeze(-1) / col_scale_row)  # [N, D]
            part_ss_col = one_hot_m.T @ (zc_col * zc_col)  # [P, D]
            var_pd_col = part_ss_col / denom_var_p  # [P, D]
            var_eps_col = (var_eps_sqrt / col_scale_pd).square().clamp_min(1e-300)  # [P, D]
            std_pd = col_scale_pd * torch.sqrt(var_pd_col + var_eps_col)  # [P, D]
            var_loss_p_raw = F.relu(cfg.std_floor - std_pd).square().mean(dim=-1)  # [P]

            zero_p = torch.zeros_like(n_p)
            gram_loss_p = torch.where(part_active, gram_loss_p_raw, zero_p)
            var_loss_p = torch.where(part_active, var_loss_p_raw, zero_p)
            r_eff_p_safe = torch.where(part_active, r_eff_p, zero_p)
            r_max_p_safe = torch.where(part_active, r_max_p, zero_p)
            r_tgt_p_safe = torch.where(part_active, r_tgt_p, zero_p)

            n_act_out = part_active.to(dtype=torch.float64).sum()

            if cfg.partition_reduction == "sum":
                denom_parts = torch.ones((), device=device, dtype=torch.float64)
            else:
                # Structural partition count (based on valid_mask & pid >= 0, NOT H finiteness!)
                # so poisoning partition B with NaN cannot rescale partition A's gradient!
                one_hot_struct = one_hot_base * vm_s.to(dtype=torch.float64).unsqueeze(-1)
                n_struct_p = one_hot_struct.sum(dim=0)
                denom_parts = (n_struct_p >= 2.0).to(dtype=torch.float64).sum().clamp_min(1.0)

            gram_loss = gram_loss_p.sum() / denom_parts
            var_loss = var_loss_p.sum() / denom_parts
            diag_denom = n_act_out.clamp_min(1.0)
            r_eff_out = r_eff_p_safe.sum() / diag_denom
            r_max_out = r_max_p_safe.sum() / diag_denom
            r_tgt_out = r_tgt_p_safe.sum() / diag_denom

        total_loss = cfg.w_gram_rank * gram_loss + cfg.w_var_floor * var_loss
        return RankPreservingSSLOutput(
            loss=total_loss.to(dtype=out_dtype),
            gram_rank_loss=gram_loss.to(dtype=out_dtype),
            var_floor_loss=var_loss.to(dtype=out_dtype),
            effective_rank=r_eff_out.to(dtype=out_dtype),
            feasible_max_rank=r_max_out.to(dtype=out_dtype),
            target_rank=r_tgt_out.to(dtype=out_dtype),
            active_partitions=n_act_out.to(dtype=out_dtype),
            enabled=True,
        )


def add_rank_preserving_ssl_loss(
    base_loss: Tensor,
    h: Tensor,
    config: RankPreservingSSLConfig | None = None,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
) -> tuple[Tensor, RankPreservingSSLOutput]:
    """Attach rank-preserving SSL loss to `base_loss` with literal `0-ULP` OFF pass-through."""
    cfg = config if config is not None else RankPreservingSSLConfig()
    out = compute_rank_preserving_ssl_loss(
        h, cfg, valid_mask=valid_mask, fm8_partition_id=fm8_partition_id
    )
    if not cfg.enabled:
        return base_loss, out
    return base_loss + out.loss.to(dtype=base_loss.dtype), out


class RankPreservingGramCovRegularizer(nn.Module):
    """Stateful `nn.Module` wrapper for the feasible rank-preserving SSL regularizer."""

    def __init__(self, config: RankPreservingSSLConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else RankPreservingSSLConfig()

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
    ) -> RankPreservingSSLOutput:
        return compute_rank_preserving_ssl_loss(
            h,
            self.config,
            valid_mask=valid_mask,
            fm8_partition_id=fm8_partition_id,
        )

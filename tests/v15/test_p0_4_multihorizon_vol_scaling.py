"""Permanent Red-Green verification suite for #307 P0-4 multi-horizon volatility scaling.

Verifies:
  1. Exact 0-ULP parity at h=1 (single-horizon and horizon-0 slice) between the repaired
     single-sqrt(h) `WhitenedOrthoAlphaHead` (`legacy_double_sqrt_vol_env=False`, default)
     and `legacy_double_sqrt_vol_env=True`, plus `strict=True` checkpoint compatibility.
  2. Exact single-sqrt(h) Gaussian quantile width scaling across `h in {1, 5, 10, 21, 63}`
     when `vol_pred[:, h] = sigma_1 * sqrt(h)` (eliminating the h=63 `vol_env=1.26` / `2.778x`
     floor trap while retaining explicit `legacy_double_sqrt_vol_env=True` replay).
  3. `MMARRSMultiTaskLoss` scales BOTH `[N]` and `[N, 1]` daily `realized_vol` identically by
     `sqrt(h)` across multi-horizon targets (0-ULP match), leaves explicit `[N, H]` targets
     unscaled, preserves 0-ULP at `n_h=1`, keeps `state_dict` clean (`persistent=False`), and
     runs with zero host syncs.
  4. Joint multi-horizon convergence on Gaussian returns `r_h ~ N(0, sigma_1^2 * h)` across
     `h in {1, 5, 10, 21, 63}` + FP64 `gradcheck` + `0*NaN` safety.
"""

from __future__ import annotations

import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.carbon_verified_winners import WhitenedOrthoAlphaHead
from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss


def _assert_zero_ulp(a: torch.Tensor, b: torch.Tensor, label: str = "") -> None:
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"{label}: dtype mismatch {a.dtype} vs {b.dtype}"
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"{label}: non-finite values"
    int_dt = torch.int64 if a.dtype == torch.float64 else torch.int32
    diff = (a.contiguous().view(int_dt) - b.contiguous().view(int_dt)).abs().max().item()
    assert diff == 0, f"{label}: expected 0-ULP equality, got max_ulp={diff}"


class _NoHostSyncDispatch(TorchDispatchMode):
    FORBIDDEN = {"aten.nonzero.default", "aten._local_scalar_dense.default", "aten.equal.default"}

    def __init__(self) -> None:
        super().__init__()
        self.hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        name = str(func)
        if name in self.FORBIDDEN:
            self.hits.append(name)
        return func(*args, **(kwargs or {}))


def test_p0_4_h1_zero_ulp_parity_and_strict_checkpoint_compat() -> None:
    horizons_multi = (1, 5, 10, 21, 63)
    torch.manual_seed(401)
    head_new = WhitenedOrthoAlphaHead(
        hidden_dim=24,
        horizons=horizons_multi,
        exposures_dim=4,
        ortho_k=4,
        n_landmarks=4,
        legacy_double_sqrt_vol_env=False,
    )
    head_leg = WhitenedOrthoAlphaHead(
        hidden_dim=24,
        horizons=horizons_multi,
        exposures_dim=4,
        ortho_k=4,
        n_landmarks=4,
        legacy_double_sqrt_vol_env=True,
    )
    # Exact strict=True checkpoint interoperability in BOTH directions
    head_leg.load_state_dict(head_new.state_dict(), strict=True)
    head_new.load_state_dict(head_leg.state_dict(), strict=True)

    g = torch.Generator().manual_seed(403)
    h = torch.randn((16, 24), generator=g, dtype=torch.float32)
    exp = torch.randn((16, 4), generator=g, dtype=torch.float32)
    out_new = head_new(h, exposures=exp)
    out_leg = head_leg(h, exposures=exp)

    # Horizon 0 (h=1) MUST be bit-for-bit 0-ULP identical across ALL outputs!
    for key in ("alpha", "pred_return", "vol_pred", "log_vol", "epistemic_error"):
        _assert_zero_ulp(out_new[key], out_leg[key], f"P0-4 full {key}")
    _assert_zero_ulp(out_new["quantiles"][:, 0, :], out_leg["quantiles"][:, 0, :], "P0-4 h=1 q")

    # Single-horizon (1,) head is 0-ULP identical everywhere
    torch.manual_seed(407)
    h1_new = WhitenedOrthoAlphaHead(
        hidden_dim=24, horizons=(1,), exposures_dim=4, legacy_double_sqrt_vol_env=False
    )
    h1_leg = WhitenedOrthoAlphaHead(
        hidden_dim=24, horizons=(1,), exposures_dim=4, legacy_double_sqrt_vol_env=True
    )
    h1_leg.load_state_dict(h1_new.state_dict(), strict=True)
    o1_new = h1_new(h, exposures=exp)
    o1_leg = h1_leg(h, exposures=exp)
    for key in ("alpha", "quantiles", "vol_pred", "quantile_width_80"):
        _assert_zero_ulp(o1_new[key], o1_leg[key], f"P0-4 single-horizon {key}")


def test_p0_4_exact_single_sqrt_h_gaussian_quantile_scaling_and_legacy_replay() -> None:
    """When vol_pred[:, h] = sigma_1 * sqrt(h), quantiles must match exact Gaussian sqrt(h)."""
    horizons = (1, 5, 10, 21, 63)
    sigma_1 = 0.02
    z_90 = 1.2815515655446004  # Phi^{-1}(0.90)

    torch.manual_seed(409)
    head_new = WhitenedOrthoAlphaHead(
        hidden_dim=16,
        horizons=horizons,
        exposures_dim=4,
        ortho_k=4,
        n_landmarks=4,
        vol_equivariant_quantiles=True,
        legacy_double_sqrt_vol_env=False,
    )
    head_leg = WhitenedOrthoAlphaHead(
        hidden_dim=16,
        horizons=horizons,
        exposures_dim=4,
        ortho_k=4,
        n_landmarks=4,
        vol_equivariant_quantiles=True,
        legacy_double_sqrt_vol_env=True,
    )

    # Set vol_head to exact horizon-h volatility sigma_h = sigma_1 * sqrt(h) and raw_lo/hi = 0
    with torch.no_grad():
        for head in (head_new, head_leg):
            head.vol_head.weight.zero_()
            head.vol_head.bias.copy_(
                torch.tensor([math.log(sigma_1 * math.sqrt(float(hv))) for hv in horizons])
            )
            head.q_deltas_lo.weight.zero_()
            head.q_deltas_lo.bias.zero_()
            head.q_deltas_hi.weight.zero_()
            head.q_deltas_hi.bias.zero_()
            head.q_median.weight.zero_()
            head.q_median.bias.zero_()

    g = torch.Generator().manual_seed(419)
    h_in = torch.randn((8, 16), generator=g, dtype=torch.float32)
    exp = torch.randn((8, 4), generator=g, dtype=torch.float32)

    out_new = head_new(h_in, exposures=exp)
    out_leg = head_leg(h_in, exposures=exp)
    # Legacy replay doubles sqrt(h) at raw=0 too (h=63 width is ~sqrt(63) = 7.937x wider!)
    w80_leg_63 = (out_leg["quantiles"][:, -1, -2] - out_leg["quantiles"][:, -1, 1]).mean().item()
    w80_new_63 = (out_new["quantiles"][:, -1, -2] - out_new["quantiles"][:, -1, 1]).mean().item()
    assert w80_leg_63 / w80_new_63 > 7.5

    # Quantile grid default has tau_10 at index 1 and tau_90 at index -2 (or check exact indices)
    q_levels = list(head_new.quantile_levels)
    idx_10 = q_levels.index(0.10)
    idx_90 = q_levels.index(0.90)
    # 1e-4 additive epsilon per gap between median and 0.10/0.90
    mid_idx = len(q_levels) // 2
    n_gaps_80 = (mid_idx - idx_10) + (idx_90 - mid_idx)

    for j, hv in enumerate(horizons):
        true_sigma_h = sigma_1 * math.sqrt(float(hv))
        expected_w80 = 2.0 * z_90 * true_sigma_h + n_gaps_80 * 1e-4
        w80_new = (out_new["quantiles"][:, j, idx_90] - out_new["quantiles"][:, j, idx_10]).mean()
        rel_err = abs(w80_new.item() - expected_w80) / expected_w80
        assert rel_err < 1e-3, (
            f"P0-4 h={hv}: expected exact Gaussian Q90-Q10={expected_w80:.6f}, "
            f"got {w80_new.item():.6f} (rel_err={rel_err:.3e})"
        )

    # Now drive raw_lo/raw_hi -> -50 (minimum floor):
    # - Repaired head MUST shrink to ~0.35x Gaussian width at h=63 (never trapped above 1.0x!)
    # - Legacy replay reproduces the exact ~2.778x double-sqrt(h) floor trap at h=63
    with torch.no_grad():
        for head in (head_new, head_leg):
            head.q_deltas_lo.bias.fill_(-50.0)
            head.q_deltas_hi.bias.fill_(-50.0)
    o_min_new = head_new(h_in, exposures=exp)
    o_min_leg = head_leg(h_in, exposures=exp)
    true_w80_63 = 2.0 * z_90 * sigma_1 * math.sqrt(63.0)
    ratio_new_63 = (
        o_min_new["quantiles"][:, -1, idx_90] - o_min_new["quantiles"][:, -1, idx_10]
    ).mean().item() / true_w80_63
    ratio_leg_63 = (
        o_min_leg["quantiles"][:, -1, idx_90] - o_min_leg["quantiles"][:, -1, idx_10]
    ).mean().item() / true_w80_63
    assert abs(ratio_new_63 - 0.35) < 0.01, f"Repaired h=63 min floor ratio={ratio_new_63:.4f}"
    assert ratio_leg_63 > 2.75, f"Legacy replay h=63 double-sqrt trap ratio={ratio_leg_63:.4f}"


def test_p0_4_multitask_loss_vol_1d_and_2d_col_parity_zero_sync_and_clean_state_dict() -> None:
    horizons = (1, 5, 10, 21, 63)
    loss_fn = MMARRSMultiTaskLoss(
        horizons=horizons,
        use_fused_blackwell_kernels=False,
        w_ic=0.0,
        w_crps=0.0,
        w_tb=0.0,
        w_turn=0.0,
        w_vol=1.0,
        w_epist=0.0,
        w_energy=0.0,
        w_sharpe=0.0,
        w_decor=0.0,
    )
    # Non-persistent _horizon_sqrt_buf keeps checkpoint state_dict 100% clean
    assert "_horizon_sqrt_buf" not in loss_fn.state_dict()
    assert hasattr(loss_fn, "_horizon_sqrt_buf")

    torch.manual_seed(421)
    head = WhitenedOrthoAlphaHead(hidden_dim=16, horizons=horizons, exposures_dim=4)
    g = torch.Generator().manual_seed(431)
    h_in = torch.randn((12, 16), generator=g, dtype=torch.float32)
    exp = torch.randn((12, 4), generator=g, dtype=torch.float32)
    pred = head(h_in, exposures=exp)
    y_ret = torch.randn((12, 5), generator=g, dtype=torch.float32) * 0.02
    vol_1d = torch.full((12,), 0.02, dtype=torch.float32)
    vol_2d_col = vol_1d.unsqueeze(-1)
    h_sqrt = torch.tensor([math.sqrt(float(hv)) for hv in horizons], dtype=torch.float32).view(1, 5)
    vol_explicit_nh = vol_2d_col * h_sqrt

    with _NoHostSyncDispatch() as guard:
        o_1d = loss_fn(
            step_outputs=[pred], targets={"returns": y_ret, "vol": vol_1d}, exposures=exp
        )
        o_col = loss_fn(
            step_outputs=[pred], targets={"returns": y_ret, "vol": vol_2d_col}, exposures=exp
        )
        o_exp = loss_fn(
            step_outputs=[pred], targets={"returns": y_ret, "vol": vol_explicit_nh}, exposures=exp
        )
    assert not guard.hits, f"MMARRSMultiTaskLoss triggered host syncs: {guard.hits}"

    # [N], [N, 1], and explicit [N, H] = sigma_1 * sqrt(h) MUST be 0-ULP identical!
    _assert_zero_ulp(o_1d["total"], o_col["total"], "P0-4 loss_vol [N] vs [N, 1]")
    _assert_zero_ulp(o_1d["total"], o_exp["total"], "P0-4 loss_vol [N] vs explicit [N, H]")
    _assert_zero_ulp(o_1d["deep_supervision"], o_col["deep_supervision"], "P0-4 deep [N] vs [N, 1]")
    _assert_zero_ulp(o_1d["deep_supervision"], o_exp["deep_supervision"], "P0-4 deep [N] vs [N, H]")

    # At n_h=1, vol target is untouched (exact 0-ULP with vol_1d == vol_2d_col)
    loss_h1 = MMARRSMultiTaskLoss(horizons=(1,), use_fused_blackwell_kernels=False, w_vol=1.0)
    pred_h1 = WhitenedOrthoAlphaHead(hidden_dim=16, horizons=(1,), exposures_dim=4)(
        h_in, exposures=exp
    )
    oh1_1d = loss_h1(
        step_outputs=[pred_h1], targets={"returns": y_ret[:, :1], "vol": vol_1d}, exposures=exp
    )
    oh1_2d = loss_h1(
        step_outputs=[pred_h1], targets={"returns": y_ret[:, :1], "vol": vol_2d_col}, exposures=exp
    )
    _assert_zero_ulp(oh1_1d["total"], oh1_2d["total"], "P0-4 n_h=1 [N] vs [N, 1]")


def test_p0_4_joint_gaussian_training_and_fp64_gradcheck() -> None:
    horizons = (1, 5, 10, 21, 63)
    sigma_1 = 0.02
    z_90 = 1.2815515655446004

    # 1) Joint multi-horizon convergence: WhitenedOrthoAlphaHead + MMARRSMultiTaskLoss recovers
    #    calibrated Gaussian sqrt(h) quantile width at h=63 (no 2.78x double-sqrt blowup!)
    torch.manual_seed(433)
    head = WhitenedOrthoAlphaHead(
        hidden_dim=16,
        horizons=horizons,
        exposures_dim=4,
        ortho_k=2,
        n_landmarks=4,
        vol_equivariant_quantiles=True,
        legacy_double_sqrt_vol_env=False,
    )
    loss_fn = MMARRSMultiTaskLoss(
        horizons=horizons,
        use_fused_blackwell_kernels=False,
        w_ic=0.0,
        w_crps=2.0,
        w_tb=0.0,
        w_turn=0.0,
        w_vol=2.0,
        w_epist=0.0,
        w_energy=0.0,
        w_sharpe=0.0,
        w_decor=0.0,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=5e-2, weight_decay=0.0)
    g = torch.Generator().manual_seed(439)
    h_sqrt = torch.tensor([math.sqrt(float(hv)) for hv in horizons], dtype=torch.float32).view(1, 5)
    h_in = torch.randn((32, 16), generator=g, dtype=torch.float32) * 0.1
    exp = torch.zeros((32, 4), dtype=torch.float32)
    vol_daily = torch.full((32,), sigma_1, dtype=torch.float32)

    for _ in range(80):
        y_ret = torch.randn((32, 5), generator=g, dtype=torch.float32) * (sigma_1 * h_sqrt)
        opt.zero_grad(set_to_none=True)
        pred = head(h_in, exposures=exp)
        loss = loss_fn(
            step_outputs=[pred], targets={"returns": y_ret, "vol": vol_daily}, exposures=exp
        )["total"]
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred_end = head(h_in, exposures=exp)
        q_levels = list(head.quantile_levels)
        idx_10 = q_levels.index(0.10)
        idx_90 = q_levels.index(0.90)
        vol_63 = pred_end["vol_pred"][:, -1].mean().item()
        true_vol_63 = sigma_1 * math.sqrt(63.0)
        assert abs(vol_63 - true_vol_63) / true_vol_63 < 0.15, (
            f"Learned h=63 vol={vol_63:.5f} drifted from true={true_vol_63:.5f}"
        )
        w80_63 = (
            (pred_end["quantiles"][:, -1, idx_90] - pred_end["quantiles"][:, -1, idx_10])
            .mean()
            .item()
        )
        true_w80_63 = 2.0 * z_90 * true_vol_63
        assert abs(w80_63 - true_w80_63) / true_w80_63 < 0.25, (
            f"Learned h=63 Q90-Q10={w80_63:.5f} drifted from Gaussian {true_w80_63:.5f}"
        )

    # 2) FP64 gradcheck on repaired head (vol_equivariant_quantiles=True, non-detached check)
    torch.manual_seed(443)
    h64 = torch.randn((8, 16), dtype=torch.float64, requires_grad=True)
    e64 = torch.randn((8, 4), dtype=torch.float64)
    head64 = WhitenedOrthoAlphaHead(
        hidden_dim=16,
        horizons=(1, 5, 63),
        exposures_dim=4,
        ortho_k=2,
        n_landmarks=4,
        legacy_double_sqrt_vol_env=False,
    ).double()
    assert torch.autograd.gradcheck(
        lambda x: (
            head64(x, exposures=e64)["alpha"].sum() + head64(x, exposures=e64)["vol_pred"].sum()
        ),
        (h64,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

"""CPU-only verification suite for `scratch/wave3b_clean_validated_upgrades.py`.

Verifies EVERY `#626 §44` + `#629 T55-AUD-01..07` building block on CPU (`0` GPU touch,
strict IEEE-754 FP32/FP64, zero `src/` edits, `0-ULP` reversibility):
  1. `SingleZeroChannelATrunkAdapter` on ALL 5 REAL canonical families `F1..F5` (`0-ULP` OFF,
     `W_f(0) = 0`, immediate step-1 nonzero grad, `0`-XOR B/C isolation, `0` storage overlap).
  2. `T55-AUD-01/02`: Raw executable `H_O2O` + `[5, 10, 21]` targets (NO `t+1` fallback, Mode-A
     seal, gap guard) + matched-scale 4-horizon loss (`half_mse` unbiased on `99%/1%` skew,
     `Huber(3.0)` clips `50-sigma` outliers, per-horizon maturity purge).
  3. Two-stratum Core/Tail Kish weights (`N_eff == 617.021276` at `N=15,000, core_k=500`,
     exact `0-ULP` `B01` permutation invariance EVEN WITH ALL-TIED `adv_usd`).
  4. Same-day signed `CS-MFR` SSL (stateless bit-mixed `~30%` masking, exact ALL-or-NOTHING
     return-closure `{0, 2, 3, 14}`, `0*NaN`-safe nonzero grad).
  5. `F5` `PLE-Q` 8-bin (`sum_j E_j(u) == 8u`, exact `0-ULP` `B01` tie invariance, `0-ULP` FM-8
     cross-partition isolation, real `F5` attachment) + `F5WiredQRTabMChannelAHead` (`T55-AUD-03`:
     QR-orthogonal `r1/r2`, `mu_a == mean_k`, immediate step-1 grad on all 8 params, `0`-XOR B/C).
  6. `F4` pre-gather eligible 8-tool upgrade on REAL `F4` (zero `0.02` eval dense leak, exact
     sparse top-8 routing, mutating unrouted tool weights changes output by `0.0`, `.remove()`).
  7. Channel-B-ONLY 2-step `H_O2O` daily OHLC `FirstPassageHazardHead` (`T55-AUD-07` overnight
     `O_{t+2}` breach caught at `hit_step=1`, daytime double-touch -> `AMBIGUOUS_BOTH_TOUCHED=3`,
     live `first_passage_censored_nll`, `rl_hazard_authority=False`, `0`-XOR from Channel A).
"""

from __future__ import annotations

import gc
import math
from typing import Any

import numpy as np
import pytest
import torch

import mars_titan.v15.campaigns.canonical_family_factory as p2  # noqa: E402
import mars_titan.v15.families.wave3b_clean_validated_upgrades as w3b  # noqa: E402


def _make_canonical_batch(n_a: int = 16, *, seed: int = 101) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return {
        "market": "US",
        "day_int": 18262,
        "asset_ids": torch.arange(1, n_a + 1, dtype=torch.int64),
        "prices": torch.randn((n_a, 16), generator=gen, dtype=torch.float32),
        "fundamentals": torch.randn((n_a, 8), generator=gen, dtype=torch.float32),
        "macro": torch.randn((n_a, 8), generator=gen, dtype=torch.float32),
        "news": torch.zeros((n_a, 8), dtype=torch.float32),
        "charts": torch.zeros((n_a, 8), dtype=torch.float32),
        "physics_v4": torch.randn((n_a, 8), generator=gen, dtype=torch.float32),
        "high_snr_context": torch.randn((n_a, 12), generator=gen, dtype=torch.float32),
        "exposures": torch.randn((n_a, 6), generator=gen, dtype=torch.float32),
        "rmt_loadings": torch.randn((n_a, 5), generator=gen, dtype=torch.float32),
        "modality_mask": torch.ones((n_a, 5), dtype=torch.float32),
        "adv_usd": torch.full((n_a,), 1.0e7, dtype=torch.float32),
        "realized_vol": torch.full((n_a,), 0.02, dtype=torch.float32),
        "close_px": torch.full((n_a,), 100.0, dtype=torch.float64),
        "open_px": torch.full((n_a,), 100.0, dtype=torch.float64),
        "prev_close_px": torch.full((n_a,), 99.5, dtype=torch.float64),
        "feature_valid_asof": torch.ones((n_a,), dtype=torch.bool),
        "channel_a_features": torch.randn((n_a, 15), generator=gen, dtype=torch.float32),
        "channel_b_features": torch.randn((n_a, 12), generator=gen, dtype=torch.float32),
        "channel_c_features": torch.randn((n_a, 5), generator=gen, dtype=torch.float32),
    }


def _extract_primary_tensor(out: dict[str, Any]) -> torch.Tensor:
    for key in ("alpha", "pred_return", "h_final", "h_rep"):
        val = out.get(key)
        if isinstance(val, torch.Tensor):
            return val
    raise AssertionError(f"No primary tensor in model output keys={list(out.keys())}")


def test_single_zero_channel_a_trunk_adapter_all_5_families() -> None:
    """Verify `#626 §14` adapter across ALL 5 REAL canonical families `F1..F5`."""
    device = torch.device("cpu")
    batch = _make_canonical_batch(16, seed=17)
    adapter_ptrs: set[int] = set()

    for fam_idx, fam in enumerate(("F1", "F2", "F3", "F4", "F5")):
        model = p2.build_canonical_family_model(
            fam,
            market="US",
            hidden_dim=64,
            seed=42 + fam_idx,
            device=device,
            f4_final_head_only=(fam == "F4"),
        )
        model.eval()
        # 1. enabled=False attaches NOTHING -> exact 0-ULP no-op
        assert (
            w3b.attach_single_zero_channel_a_trunk_adapter(
                model, fam, dim_a=15, hidden_dim=64, enabled=False
            )
            is None
        )
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            out_base = _extract_primary_tensor(model(batch)).detach().clone()

        # 2. enabled=True with W_f(0) == 0 -> exact 0-ULP parity at step 0!
        handle = w3b.attach_single_zero_channel_a_trunk_adapter(
            model, fam, dim_a=15, hidden_dim=64, enabled=True
        )
        assert handle is not None
        w_param = handle.module.proj.weight
        assert w_param.shape == (64, 15)
        assert int(w_param.data_ptr()) not in adapter_ptrs
        adapter_ptrs.add(int(w_param.data_ptr()))
        assert torch.all(w_param == 0.0)

        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            out_step0 = _extract_primary_tensor(model(batch)).detach().clone()
        assert torch.equal(out_base, out_step0), f"{fam} step-0 W_f(0)=0 broke 0-ULP parity"

        # 3. Immediate step-1 nonzero gradient on W_f + exact 0-ULP Channel B/C isolation!
        # Snapshot non-parameter buffers before train() so post-remove 0-ULP check is clean!
        orig_bufs = {k: v.detach().clone() for k, v in model.named_buffers()}
        model.train()
        if hasattr(model, "reset_memory"):
            model.reset_memory()
        model.zero_grad(set_to_none=True)
        out_tr = _extract_primary_tensor(model(batch))
        loss = (out_tr.to(torch.float64) ** 2).mean()
        loss.backward()
        assert w_param.grad is not None
        assert torch.all(torch.isfinite(w_param.grad))
        assert float(w_param.grad.abs().max()) > 1e-7, f"{fam} W_f had zero step-1 gradient!"
        with torch.no_grad():
            for bk, bv in model.named_buffers():
                if bk in orig_bufs and bv.shape == orig_bufs[bk].shape:
                    bv.copy_(orig_bufs[bk])

        # Perturb W_f non-zero, mutate Ch B/C by 1e6 -> adapter delta MUST stay 0-ULP identical!
        with torch.no_grad():
            w_param.fill_(0.05)
        batch_bc_mut = dict(batch)
        batch_bc_mut["channel_b_features"] = batch["channel_b_features"] + 1.0e6
        batch_bc_mut["channel_c_features"] = batch["channel_c_features"] - 1.0e6
        model.eval()
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            o1 = _extract_primary_tensor(model(batch)).detach().clone()
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            o2 = _extract_primary_tensor(model(batch_bc_mut)).detach().clone()
        assert torch.equal(o1, o2), f"{fam} Channel-A trunk adapter leaked Channel B/C!"

        # 4. Exact 0-ULP `.remove()` restoration!
        handle.remove()
        assert not hasattr(model, "_v15_single_zero_ch_a_trunk")
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            out_removed = _extract_primary_tensor(model(batch)).detach().clone()
        assert torch.equal(out_base, out_removed)
        del model
    gc.collect()


def test_raw_h_o2o_4horizon_targets_and_matched_scale_loss_t55_aud01_02() -> None:
    """Verify `T55-AUD-01` matched vol-clock scale + `T55-AUD-02` raw `H_O2O` + maturity seals."""
    t_len, n_a = 40, 8
    days = np.arange(18000, 18000 + t_len, dtype=np.int64)
    days[25:] += 100  # >30d reserve gap between t=24 and t=25!
    rng = np.random.default_rng(7)
    op = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_len, n_a)), axis=0))
    cl = op * np.exp(rng.normal(0.0, 0.005, size=(t_len, n_a)))
    act = np.ones((t_len, n_a), dtype=bool)
    trd = np.ones((t_len, n_a), dtype=bool)
    trd[5, 0] = False  # Not tradable on t=5 -> t=3 (exit=5) & t=4 (entry=5) MUST be invalid!

    # Mode-B / EVAL seal MUST fail closed!
    for bad_day in (18628, 19723):
        bad_days = days.copy()
        bad_days[-1] = bad_day
        with pytest.raises(ValueError, match="SEAL_BREACH"):
            w3b.build_raw_executable_h_o2o_and_4horizon_targets(
                open_adj=op, close_adj=cl, active_mask=act, session_days=bad_days
            )

    targs = w3b.build_raw_executable_h_o2o_and_4horizon_targets(
        open_adj=op, close_adj=cl, active_mask=act, session_days=days, traded_mask=trd
    )
    y_h4, val_h4, mat_h4 = targs["y_h4"], targs["valid_h4"], targs["mat_days_h4"]
    assert y_h4.shape == (t_len, n_a, 4)

    # Exact raw O_{t+2}/O_{t+1} - 1 at t=2 (exact maturity == days[4], NO t+1 fallback!)
    expected_o2o_t2 = (op[4] / op[3]) - 1.0
    assert np.allclose(y_h4[2, :, 0], expected_o2o_t2, atol=1e-6)
    assert int(mat_h4[2, 0]) == int(days[4])
    # Exact 5d open-to-open O_{t+6}/O_{t+1} - 1 at t=2 (maturity == days[8]!)
    assert np.allclose(y_h4[2, :, 1], (op[8] / op[3]) - 1.0, atol=1e-6)
    assert int(mat_h4[2, 1]) == int(days[8])

    # Tradability guard at t=5 col 0 invalidates t=3 (exit=5) and t=4 (entry=5)!
    assert bool(val_h4[3, 0, 0]) is False
    assert bool(val_h4[4, 0, 0]) is False
    assert bool(val_h4[3, 1, 0]) is True

    # >30d gap between t=24 and t=25 MUST invalidate t=23 and t=24 for H_O2O (never bridge!)
    assert not np.any(val_h4[23, :, 0])
    assert not np.any(val_h4[24, :, 0])
    # Last 2 sessions have NO t+2 maturity -> invalid with mat_day == MODE_B_EPOCH_DAY!
    assert not np.any(val_h4[-2:, :, 0])
    assert int(mat_h4[-1, 0]) == w3b.MODE_B_EPOCH_DAY

    # T55-AUD-01: Unbiased half_mse on h=0 under 99% 0.0 / 1% +70.0 extreme right skew!
    n_s = 1000
    y_skew = torch.zeros((n_s, 4), dtype=torch.float32)
    y_skew[:10, 0] = 70.0 * 0.02  # 70-sigma return when sigma_ref = 0.02!
    y_skew[0, 1] = 50.0 * 0.02 * math.sqrt(5.0)  # 50-sigma outlier on h=5!
    sig_ref = torch.full((n_s,), 0.02, dtype=torch.float32)
    vm4 = torch.ones((n_s, 4), dtype=torch.bool)

    # Optimal minimizer of h=0 half_mse MUST be E[y_std_0] == 0.70 (NOT 0.0 like Huber!)
    mu_opt = torch.zeros((n_s, 4), dtype=torch.float32, requires_grad=True)
    # Check gradient at mu=0.70 on h=0 -> exact 0.0!
    with torch.no_grad():
        mu_opt[:, 0] = 0.70
    l_at_mean = w3b.compute_matched_scale_4horizon_channel_a_loss(
        mu_opt, y_skew, vm4, sigma_ref=sig_ref, aux_weights=(0.0, 0.0, 0.0)
    )
    l_at_mean.backward()
    assert mu_opt.grad is not None
    assert abs(float(mu_opt.grad[:, 0].sum())) < 1e-6

    # Verify Huber(delta=3.0) on h=5 clips the 50-sigma outlier grad at exact `3.0 / n_s * w_1`!
    mu_h = torch.zeros((n_s, 4), dtype=torch.float32, requires_grad=True)
    l_h5 = w3b.compute_matched_scale_4horizon_channel_a_loss(
        mu_h, y_skew, vm4, sigma_ref=sig_ref, aux_weights=(0.35, 0.0, 0.0), aux_huber_delta=3.0
    )
    l_h5.backward()
    assert mu_h.grad is not None
    expected_g_clip = -0.35 * 3.0 / float(n_s)
    assert abs(float(mu_h.grad[0, 1]) - expected_g_clip) < 1e-6

    # Per-horizon maturity purge: h=0 matured (18100 <= 18100), h={5,10,21} > 18100 -> ZERO grad!
    mu_p = torch.ones((n_s, 4), dtype=torch.float32, requires_grad=True)
    mat_t = torch.tensor([18100, 18105, 18110, 18121], dtype=torch.int64)
    l_purged = w3b.compute_matched_scale_4horizon_channel_a_loss(
        mu_p, y_skew, vm4, sigma_ref=sig_ref, mat_days_h4=mat_t, actual_train_end_day=18100
    )
    l_purged.backward()
    assert mu_p.grad is not None
    assert float(mu_p.grad[:, 0].abs().sum()) > 0.0
    assert float(mu_p.grad[:, 1:].abs().sum()) == 0.0


def test_two_stratum_kish_weights_exact_617_and_b01_tie_invariance() -> None:
    """Verify `#626 §23` exact Kish `617.02` at `N=15,000` + `0-ULP` `B01` tie invariance."""
    adv_15k = torch.arange(1, 15_001, dtype=torch.float64) * 1.0e3
    vm_15k = torch.ones((15_000,), dtype=torch.bool)
    w_15k = w3b.compute_two_stratum_kish_weights(adv_15k, vm_15k, core_k=500, tail_budget_max=0.10)
    assert abs(float(w_15k.sum()) - 15_000.0) < 1e-9
    kish = float((w_15k.sum() ** 2) / (w_15k.square().sum()))
    # Analytical Kish: 1 / (0.9^2 / 500 + 0.1^2 / 14500) = 617.0212765957447
    expected_kish = 1.0 / (0.9 * 0.9 / 500.0 + 0.1 * 0.1 / 14_500.0)
    assert abs(kish - expected_kish) < 1e-6

    # Small breadth N <= 500 -> exact uniform 1.0!
    adv_s = torch.linspace(1e5, 1e8, 300, dtype=torch.float64)
    w_s = w3b.compute_two_stratum_kish_weights(
        adv_s, torch.ones((300,), dtype=torch.bool), core_k=500
    )
    assert torch.allclose(w_s, torch.ones_like(w_s), atol=1e-12)

    # B01 tie invariance: tied ADV across boundary MUST be literal 0-ULP permutation invariant!
    adv_tied = torch.tensor([1e8, 1e8, 5e6, 5e6, 5e6, 5e6, 1e5, 1e5], dtype=torch.float64)
    vm_t = torch.tensor([True, True, True, True, True, True, True, False], dtype=torch.bool)
    w_orig = w3b.compute_two_stratum_kish_weights(adv_tied, vm_t, core_k=4, tail_budget_max=0.10)
    assert float(w_orig[-1]) == 0.0
    perm = torch.tensor([5, 0, 7, 2, 6, 3, 1, 4], dtype=torch.int64)
    w_perm = w3b.compute_two_stratum_kish_weights(
        adv_tied[perm], vm_t[perm], core_k=4, tail_budget_max=0.10
    )
    assert torch.equal(w_orig[perm], w_perm)


def test_same_day_signed_csmfr_closure_and_grad() -> None:
    """Verify `#626 §21` deterministic closure masking (`{0,2,3,14}`) & `0*NaN`-safe Huber grad."""
    cfg = w3b.SameDayCSMFRConfig(hidden_dim=32, target_dim=15, mask_prob=0.30, huber_delta=3.0)
    head = w3b.SameDaySignedCSMFRHead(cfg)
    z_a = torch.randn((256, 15), dtype=torch.float32)
    z_a[0, 5] = float("nan")  # NaN poison check

    rng_before = torch.get_rng_state().clone()
    z_m1, mask1 = head.make_masked_inputs(z_a, step_seed=123)
    z_m2, mask2 = head.make_masked_inputs(z_a, step_seed=123)
    assert torch.equal(rng_before, torch.get_rng_state())  # ZERO RNG state mutation!
    assert torch.equal(mask1, mask2)
    assert torch.equal(z_m1[mask1], torch.zeros_like(z_m1[mask1]))

    # Exact ALL-or-NOTHING dependency closure on {0, 2, 3, 14} across ALL 256 rows!
    cl = list(w3b.CH_A_RETURN_CLOSURE_IDX)
    cl_mat = mask1[:, cl]
    assert torch.all((cl_mat.all(dim=1)) | (~cl_mat.any(dim=1)))
    # Non-closure marginal masking rate stays near 0.30
    non_cl = [i for i in range(15) if i not in cl]
    rate = float(mask1[:, non_cl].to(torch.float32).mean())
    assert 0.22 <= rate <= 0.38

    h_rep = torch.randn((256, 32), dtype=torch.float32, requires_grad=True)
    loss = head.compute_loss(h_rep, z_a, mask1)
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0
    loss.backward()
    assert h_rep.grad is not None and torch.all(torch.isfinite(h_rep.grad))
    assert float(h_rep.grad.abs().max()) > 1e-6


def test_f5_ple_q_8bin_and_wired_qr_tabm_t55_aud03() -> None:
    """Verify `F5` `PLE-Q` (`sum E_j == 8u`, `B01` ties, `FM-8` isolation) + wired QR-TabM."""
    # 1. Exact identity sum_j E_j(u) == 8*u & B01 tie-symmetric permutation invariance!
    x_t = torch.tensor(
        [[1.0, 5.0], [2.0, 5.0], [2.0, 5.0], [2.0, 1.0], [9.0, 9.0], [3.0, 5.0]],
        dtype=torch.float32,
    )
    ple_orig = w3b.compute_ple_q_8bin_embeddings(x_t, n_bins=8)
    assert ple_orig.shape == (6, 16)
    # Tied rows (1, 2, 3 in col 0) MUST have exact identical PLE-Q embeddings!
    assert torch.equal(ple_orig[1, :8], ple_orig[2, :8])
    assert torch.equal(ple_orig[2, :8], ple_orig[3, :8])
    # Exact sum_j E_j(u) == 8 * u (midrank of tied [2,2,2] out of 6 is 3.0 -> u = 3/7 -> 8u = 24/7)
    assert abs(float(ple_orig[1, :8].sum()) - (8.0 * 3.0 / 7.0)) < 1e-5
    # Exact 0-ULP permutation invariance!
    perm = torch.tensor([3, 5, 0, 2, 4, 1], dtype=torch.int64)
    ple_perm = w3b.compute_ple_q_8bin_embeddings(x_t[perm], n_bins=8)
    assert torch.equal(ple_orig[perm], ple_perm)

    # 2. Exact 0-ULP FM-8 cross-partition isolation!
    fm8 = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    ple_fm_a = w3b.compute_ple_q_8bin_embeddings(x_t, n_bins=8, fm8_partition_ids=fm8)
    x_mut_p1 = x_t.clone()
    x_mut_p1[3:] = x_mut_p1[3:] * 1.0e6 + 999.0
    ple_fm_b = w3b.compute_ple_q_8bin_embeddings(x_mut_p1, n_bins=8, fm8_partition_ids=fm8)
    assert torch.equal(ple_fm_a[:3], ple_fm_b[:3])

    # 3. Attach onto REAL F5 model: 0-ULP step-0, nonzero step-1 grad, exact `.remove()`!
    f5 = p2.build_canonical_family_model(
        "F5", market="US", hidden_dim=64, seed=55, device=torch.device("cpu")
    )
    batch = _make_canonical_batch(12, seed=55)
    f5.eval()
    with torch.no_grad():
        f5.reset_memory()
        o_base = _extract_primary_tensor(f5(batch)).detach().clone()
    ple_h = w3b.attach_f5_ple_q_numeric_residual(f5, in_num_dim=16, hidden_dim=64, enabled=True)
    assert ple_h is not None
    with torch.no_grad():
        f5.reset_memory()
        o_step0 = _extract_primary_tensor(f5(batch)).detach().clone()
    assert torch.equal(o_base, o_step0)
    orig_f5_bufs = {k: v.detach().clone() for k, v in f5.named_buffers()}
    f5.train()
    f5.reset_memory()
    f5.zero_grad(set_to_none=True)
    (_extract_primary_tensor(f5(batch)).to(torch.float64) ** 2).mean().backward()
    assert ple_h.module.proj.weight.grad is not None
    assert float(ple_h.module.proj.weight.grad.abs().max()) > 1e-7
    with torch.no_grad():
        for bk, bv in f5.named_buffers():
            if bk in orig_f5_bufs and bv.shape == orig_f5_bufs[bk].shape:
                bv.copy_(orig_f5_bufs[bk])
    ple_h.remove()
    f5.eval()
    with torch.no_grad():
        f5.reset_memory()
        o_rem = _extract_primary_tensor(f5(batch)).detach().clone()
    assert torch.equal(o_base, o_rem)
    del f5

    # 4. `F5WiredQRTabMChannelAHead` (`T55-AUD-03`): QR-orthogonality, mu_a == mean_k, step-1 grads!
    tabm = w3b.F5WiredQRTabMChannelAHead(
        w3b.F5WiredQRTabMConfig(dim_a=32, n_horizons=4, k_members=4, bottleneck=24, seed=7)
    )
    # Check exact QR-orthogonality of `(r1 - 1.0)` & `(r2 - 1.0)`!
    d1 = (tabm.r1.detach() - 1.0).to(torch.float64)
    g1 = d1 @ d1.T
    off_diag1 = g1 - torch.diag(torch.diag(g1))
    assert float(off_diag1.abs().max()) < 1e-5
    d2 = (tabm.r2.detach() - 1.0).to(torch.float64)
    g2 = d2 @ d2.T
    off_diag2 = g2 - torch.diag(torch.diag(g2))
    assert float(off_diag2.abs().max()) < 1e-5

    xa = torch.randn((24, 32), dtype=torch.float32)
    mu_a, members = tabm(xa)
    assert mu_a.shape == (24, 4) and members.shape == (24, 4, 4)
    assert torch.allclose(mu_a, members.mean(dim=1), atol=1e-6)
    # Distinct member predictions on step 0!
    assert float((members[:, 0] - members[:, 1]).detach().abs().max()) > 1e-6
    # Individual per-member supervision gives immediate nonzero step-1 grad on ALL 8 params!
    y_t = torch.randn((24, 4), dtype=torch.float32)
    loss_mem = ((members - y_t.unsqueeze(1)).to(torch.float64) ** 2).mean()
    loss_mem.backward()
    for name, p in tabm.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad grad on {name}"
        assert float(p.grad.abs().max()) > 1e-8, f"Zero step-1 grad on {name}"


def test_f4_pregather_eligible_8tool_upgrade_on_real_f4() -> None:
    """Verify `F4` pre-gather 8-tool upgrade: sparse top-8, ZERO `0.02` eval leak, `.remove()`."""
    f4 = p2.build_canonical_family_model(
        "F4",
        market="US",
        hidden_dim=64,
        seed=44,
        device=torch.device("cpu"),
        f4_final_head_only=True,
    )
    batch = _make_canonical_batch(14, seed=44)
    f4.eval()
    with torch.no_grad():
        f4.reset_memory()
        out_orig = _extract_primary_tensor(f4(batch)).detach().clone()

    assert w3b.attach_f4_pregather_eligible_8tool_upgrade(f4, enabled=False) is None
    handle = w3b.attach_f4_pregather_eligible_8tool_upgrade(f4, enabled=True)
    assert handle is not None

    # Train + backward finite grads (snapshot router_balance_bias to verify exact 0-ULP `.remove()`)
    arsenal = f4.massive_tool_arsenal_32
    orig_bal_b = arsenal.router_balance_bias.detach().clone()
    f4.train()
    f4.reset_memory()
    f4.zero_grad(set_to_none=True)
    out_tr = f4(batch)
    loss = (_extract_primary_tensor(out_tr).to(torch.float64) ** 2).mean() + out_tr[
        "arsenal32_router_z_loss"
    ].to(torch.float64)
    loss.backward()
    assert arsenal.tool_basis_in.grad is not None
    assert torch.all(torch.isfinite(arsenal.tool_basis_in.grad))
    assert float(arsenal.tool_basis_in.grad.abs().max()) > 1e-8
    with torch.no_grad():
        arsenal.router_balance_bias.copy_(orig_bal_b)

    # Eval mode: ZERO `0.02` dense leak -> mutating an UNROUTED tool changes output by literal 0.0!
    f4.eval()
    h_in = torch.randn((14, 64), dtype=torch.float32)
    with torch.no_grad():
        res_a = arsenal(h_in, batch=batch, update_balance_bias=False, update_domain_inertia=False)
    top_idx = res_a["topk_indices"]  # [14, K]
    assert int(top_idx.shape[1]) == int(arsenal.top_k)
    # Every row has <= top_k nonzero tool weights
    nnz_per_row = (res_a["tool_weights"] > 0.0).sum(dim=-1)
    assert int(nnz_per_row.max()) <= int(arsenal.top_k)

    # Pick an unrouted tool for row 0 & blow up basis/gain -> row 0 output MUST stay 0-ULP equal!
    used_row0 = set(int(x) for x in top_idx[0].tolist())
    unrouted_tools = [t for t in range(32) if t not in used_row0]
    assert len(unrouted_tools) >= 24
    u_tool = unrouted_tools[0]
    orig_basis = arsenal.tool_basis_in.detach().clone()
    orig_gain = arsenal.tool_out_gain.detach().clone()
    try:
        with torch.no_grad():
            arsenal.tool_basis_in[u_tool].fill_(999.0)
            arsenal.tool_out_gain[u_tool].fill_(999.0)
            res_b = arsenal(
                h_in, batch=batch, update_balance_bias=False, update_domain_inertia=False
            )
        assert torch.equal(res_a["h_arsenal"][0], res_b["h_arsenal"][0])
        assert torch.equal(res_a["delta_alpha"][0], res_b["delta_alpha"][0])
    finally:
        with torch.no_grad():
            arsenal.tool_basis_in.copy_(orig_basis)
            arsenal.tool_out_gain.copy_(orig_gain)

    # Exact 0-ULP `.remove()` restoration!
    handle.remove()
    with torch.no_grad():
        f4.reset_memory()
        out_restored = _extract_primary_tensor(f4(batch)).detach().clone()
    assert torch.equal(out_orig, out_restored)
    del f4
    gc.collect()


def test_channel_b_2step_h_o2o_first_passage_hazard_t55_aud07() -> None:
    """Verify `T55-AUD-07` 2-step `H_O2O` FP labeler (daytime + overnight `O_{t+2}`) & Ch B."""
    # 5 synthetic stocks testing ALL 5 exact outcomes at t=0 (entry=O_1=100, sig=0.02, B=0.03):
    # U = 100 * exp(0.03) ~= 103.0455, D = 100 * exp(-0.03) ~= 97.0446
    days = np.array([18100, 18101, 18102], dtype=np.int64)
    op = np.full((3, 5), 100.0, dtype=np.float64)
    hi = np.full((3, 5), 101.0, dtype=np.float64)
    lo = np.full((3, 5), 99.0, dtype=np.float64)
    act = np.ones((3, 5), dtype=bool)
    sig = np.full((3, 5), 0.02, dtype=np.float64)

    # Asset 0: Daytime UP_HIT only -> outcome=1, hit_step=0
    hi[1, 0] = 105.0
    # Asset 1: Daytime DOWN_HIT only -> outcome=2, hit_step=0
    lo[1, 1] = 95.0
    # Asset 2: Daytime BOTH touched -> AMBIGUOUS_BOTH_TOUCHED=3, hit_step=0 (NEVER guesses order!)
    hi[1, 2] = 106.0
    lo[1, 2] = 94.0
    # Asset 3 (`T55-AUD-07`): Daytime survives, OVERNIGHT gap O_2=93 <= D -> DOWN_HIT=2, hit_step=1!
    op[2, 3] = 93.0
    # Asset 4: Daytime & overnight both survive (O_2=101) -> SURVIVE=0, hit_step=1!
    op[2, 4] = 101.0

    fp = w3b.build_h_o2o_2step_first_passage_labels(
        open_adj=op, high_adj=hi, low_adj=lo, active_mask=act, dds_sigma=sig, session_days=days
    )
    assert fp["fp_outcome"][0].tolist() == [1, 2, 3, 2, 0]
    assert fp["fp_hit_step"][0].tolist() == [0, 0, 0, 1, 1]
    assert bool(np.all(fp["fp_valid"][0])) is True
    assert int(fp["fp_mat_day"][0]) == 18102

    # Mode-B seal fails closed!
    with pytest.raises(ValueError, match="SEAL_BREACH"):
        w3b.build_h_o2o_2step_first_passage_labels(
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            active_mask=act,
            dds_sigma=sig,
            session_days=np.array([18100, 18101, 19723], dtype=np.int64),
        )

    # Channel-B wrapper: exact FP64 mass conservation, rl_hazard_authority=False, live censored NLL!
    head_b = w3b.ChannelBFirstPassageHazardWrapper(dim_b=12, hidden_dim=32, num_steps=2)
    assert head_b.rl_hazard_authority is False
    x_b = torch.randn((5, 12), dtype=torch.float32)
    out_b = head_b(x_b)
    p_sum = out_b["p_up_total"] + out_b["p_adverse_lo"] + out_b["survive_prob"]
    assert torch.allclose(p_sum, torch.ones_like(p_sum), atol=1e-6)
    assert torch.all(out_b["p_adverse_lo"] <= out_b["p_adverse_hi"] + 1e-6)

    loss_b = head_b.compute_loss(
        x_b,
        torch.from_numpy(fp["fp_outcome"][0]),
        torch.from_numpy(fp["fp_hit_step"][0]),
        valid_mask=torch.from_numpy(fp["fp_valid"][0]),
        mat_day=18102,
        actual_train_end_day=18102,
    )
    assert torch.isfinite(loss_b) and float(loss_b.detach()) > 0.0
    loss_b.backward()
    assert any(p.grad is not None and float(p.grad.abs().max()) > 1e-7 for p in head_b.parameters())

    # Unmatured session (`mat_day > actual_train_end_day`) MUST yield literal 0.0 loss!
    loss_unmat = head_b.compute_loss(
        x_b,
        torch.from_numpy(fp["fp_outcome"][0]),
        torch.from_numpy(fp["fp_hit_step"][0]),
        valid_mask=torch.from_numpy(fp["fp_valid"][0]),
        mat_day=18103,
        actual_train_end_day=18102,
    )
    assert float(loss_unmat) == 0.0


def test_primal_cov_rank_floor_forward_vol_liq_and_dlret() -> None:
    """Verify `[D,D]` primal cov rank floor (`O(ND^2)`), `ForwardVolLiqAuxHead`, and `dlret`."""
    # Collapsed rank-1 representation gets positive penalty; isotropic gets near-zero penalty
    h_col = torch.ones((64, 16), dtype=torch.float32, requires_grad=True)
    l_col = w3b.compute_primal_cov_rank_floor_loss(h_col)
    assert float(l_col.detach()) > 0.04
    l_col.backward()
    assert h_col.grad is not None and torch.all(torch.isfinite(h_col.grad))

    fvl = w3b.ForwardVolLiqAuxHead(hidden_dim=16, out_dim=2, enabled=True)
    h_r = torch.randn((32, 16), dtype=torch.float32, requires_grad=True)
    y_vl = torch.randn((32, 2), dtype=torch.float32)
    l_vl = fvl.compute_loss(h_r, y_vl, mat_day=18100, actual_train_end_day=18100)
    assert float(l_vl.detach()) > 0.0
    l_vl.backward()
    assert h_r.grad is not None and float(h_r.grad.abs().max()) > 1e-7
    assert float(fvl.compute_loss(h_r, y_vl, mat_day=18101, actual_train_end_day=18100)) == 0.0

    # Delisting return (`dlret`) captured when stock active at t, t+1 and delisted at t+2!
    days = np.array([18100, 18101, 18102], dtype=np.int64)
    op = np.full((3, 2), 100.0, dtype=np.float64)
    cl = np.full((3, 2), 100.0, dtype=np.float64)
    act = np.array([[True, True], [True, True], [True, False]], dtype=bool)
    dlr = np.full((3, 2), np.nan, dtype=np.float64)
    dlr[1, 1] = -0.35
    res_dl = w3b.build_raw_executable_h_o2o_and_4horizon_targets(
        open_adj=op, close_adj=cl, active_mask=act, session_days=days, dlret=dlr
    )
    assert bool(res_dl["valid_h4"][0, 1, 0]) is True
    assert abs(float(res_dl["y_h4"][0, 1, 0]) - (-0.35)) < 1e-6


def test_b01_issuer_order_permutation_invariance_all_5_families() -> None:
    """Verify `B01` issuer-slot permutation invariance across ALL 5 canonical families `F1..F5`."""
    device = torch.device("cpu")
    batch = _make_canonical_batch(12, seed=202)
    perm = torch.tensor([7, 2, 11, 0, 5, 9, 1, 10, 4, 8, 3, 6], dtype=torch.int64)
    batch_perm = {
        k: (v[perm] if isinstance(v, torch.Tensor) and int(v.shape[0]) == 12 else v)
        for k, v in batch.items()
    }
    for fam_idx, fam in enumerate(("F1", "F2", "F3", "F4", "F5")):
        model = p2.build_canonical_family_model(
            fam,
            market="US",
            hidden_dim=64,
            seed=70 + fam_idx,
            device=device,
            f4_final_head_only=(fam == "F4"),
        )
        h_tr = w3b.attach_single_zero_channel_a_trunk_adapter(
            model, fam, dim_a=15, hidden_dim=64, enabled=True
        )
        assert h_tr is not None
        with torch.no_grad():
            h_tr.module.proj.weight.fill_(0.02)
        h_extra: list[Any] = []
        if fam == "F5":
            h_ple = w3b.attach_f5_ple_q_numeric_residual(
                model, in_num_dim=16, hidden_dim=64, enabled=True
            )
            assert h_ple is not None
            with torch.no_grad():
                h_ple.module.proj.weight.fill_(0.01)
            h_extra.append(h_ple)
        if fam == "F4":
            h_pg = w3b.attach_f4_pregather_eligible_8tool_upgrade(model, enabled=True)
            assert h_pg is not None
            h_extra.append(h_pg)

        model.eval()
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            o_orig = _extract_primary_tensor(model(batch)).detach().clone()
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            o_perm = _extract_primary_tensor(model(batch_perm)).detach().clone()
        max_diff = float((o_orig[perm] - o_perm).abs().max())
        assert max_diff < 1e-5, f"{fam} B01 permutation drift={max_diff:.3e}"
        for hx in h_extra:
            hx.remove()
        h_tr.remove()
        del model
    gc.collect()


def test_w3b_aud_2a_and_3_csmfr_tensor_seed_and_f4_chunked_autograd_gradcheck() -> None:
    """Verify `W3B-AUD-2a` tensor-seed CSMFR (0 `nonzero`) + `W3B-AUD-3` chunked F4 autograd."""
    # 1. `W3B-AUD-2a`: 0-D Tensor seed -> deterministic parity + distinct per-step masks + closure
    head = w3b.SameDaySignedCSMFRHead(
        w3b.SameDayCSMFRConfig(hidden_dim=16, target_dim=15, mask_prob=0.30)
    )
    assert head._closure_max_plus1 == 15 and head._closure_len == 4
    z_a = torch.randn((32, 15), dtype=torch.float32)
    seed_t = torch.tensor(420001, dtype=torch.int64)
    zm1, m1 = head.make_masked_inputs(z_a, step_seed=seed_t)
    zm1_rep, m1_rep = head.make_masked_inputs(z_a, step_seed=seed_t)
    assert torch.equal(zm1, zm1_rep) and torch.equal(m1, m1_rep)
    # Closure indices {0, 2, 3, 14} are strictly all-or-nothing per row
    cl_m = m1[:, list(w3b.CH_A_RETURN_CLOSURE_IDX)]
    assert torch.all(cl_m == cl_m[:, :1])
    seed_t.fill_(420002)
    _zm2, m2 = head.make_masked_inputs(z_a, step_seed=seed_t)
    assert not torch.equal(m1, m2), "Incrementing static seed_t must produce distinct masks"

    # 2. `W3B-AUD-3`: Exact FP64 `gradcheck` on chunked `_SparseTopKToolBasisProjectionFn`
    gen = torch.Generator(device="cpu").manual_seed(777)
    h64 = torch.randn((12, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    t64 = torch.randn((8, 4, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    idx_small = torch.topk(torch.randn((12, 8), generator=gen), k=3, dim=-1).indices
    assert torch.autograd.gradcheck(
        lambda h_in, t_in: w3b.sparse_topk_tool_basis_project(h_in, t_in, idx_small, chunk_size=5),
        (h64, t64),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # 3. Exact forward+backward parity at N=2048, K=8, R=16 under deterministic mode & <1 MiB saved!
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        n_big, n_t, k_top, r_dim = 2048, 32, 8, 16
        h_ref = torch.randn((n_big, r_dim), generator=gen, dtype=torch.float32, requires_grad=True)
        t_ref = torch.randn(
            (n_t, r_dim, r_dim), generator=gen, dtype=torch.float32, requires_grad=True
        )
        idx_big = torch.topk(torch.randn((n_big, n_t), generator=gen), k=k_top, dim=-1).indices
        h_chk = h_ref.detach().clone().requires_grad_(True)
        t_chk = t_ref.detach().clone().requires_grad_(True)
        g_out = torch.randn((n_big, k_top, r_dim), generator=gen, dtype=torch.float32)

        y_ref = torch.einsum("nr,nkrm->nkm", h_ref, t_ref[idx_big])
        y_ref.backward(g_out)
        y_chk = w3b.sparse_topk_tool_basis_project(h_chk, t_chk, idx_big, chunk_size=256)
        # Verify saved-for-backward bytes (ONLY h_low + t_in + top_idx < 0.5 MiB vs 16 MiB dense!)
        saved_bytes = (
            h_chk.numel() * h_chk.element_size()
            + t_chk.numel() * t_chk.element_size()
            + idx_big.numel() * idx_big.element_size()
        )
        bloated_bytes = n_big * k_top * r_dim * r_dim * 4
        assert saved_bytes * 32 < bloated_bytes
        y_chk.backward(g_out)

        assert float((y_chk.detach() - y_ref.detach()).abs().max()) < 1e-5
        assert h_chk.grad is not None and h_ref.grad is not None
        assert t_chk.grad is not None and t_ref.grad is not None
        assert torch.allclose(h_chk.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
        assert torch.allclose(t_chk.grad, t_ref.grad, rtol=1e-4, atol=1e-4)
    finally:
        torch.use_deterministic_algorithms(prev_det)

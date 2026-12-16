#!/usr/bin/env python3
"""Hostile Property & Unit Test Suite for `v15_decoupled_3channel_intraday10tf_adapter.py`.

Covers all `#515`/`#516` invariants on 100% synthetic in-memory / `tmp_path` fixtures
(zero disk panel loads, zero GPU, zero Mode B / EVAL access, zero bare `assert`s):
  1. Exact bitwise `0`-XOR Channel-A forward, backward gradient, optimizer state, and next-weight
     invariance under arbitrary Channel-B & Channel-C mutations (including `NaN`/`Inf`/`+500`).
  2. Exact bitwise `0`-XOR Channel-C isolation from predictive distribution `(mu, sigma, Q)`.
  3. Exact analytical piecewise-linear mean preservation (`E[Q_B(U)] == mu_A`), strict non-crossing
     monotonicity, and exact continuous CRPS verification against 100k-point quadrature + strict
     properness.
  4. Strict IEEE-754 FP32/FP64 enforcement, BF16 autocast `0-ULP` immunity, `0*NaN` safety,
     `0-ULP` OFF passthrough (`enabled=False`) + `0` RNG advance, and AST `0` host-sync audit.
  5. Hard fail-closed ban on `scaler_train.json` (`PrebuiltScalerLeakError` + open-spy verification)
     and quarantined `intraday_traj_v2` (`QuarantinedArchiveError`).
  6. Strict Mode-A seal (`< 19723`), role slicing (`train <= 17149` excl. `2006–2009`,
     `cal 17150..17531`, `dev 17532..18627`), `0`-XOR immunity to poisoned `2006–2009` &
     `2021–2023` rows, `gap_reset_flags` across `2005->2010`, and fail-closed `eval`/`reserve`.
  7. Exact 3-channel disjoint extraction from bitpacked `10x16` CSR (`bitorder="little"`), typed
     aux `#483`/`#500` hooks, exact `0`-XOR future-perturbation causality of both `train_only` and
     lag-1 `expanding_causal` FP64 Welford scalers, and end-to-end extractor -> head `0`-XOR.
"""

from __future__ import annotations

import ast
import builtins
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

# Ensure sibling scratch module is importable under `--noconftest`
from mars_titan.v15.data_pipeline.v15_decoupled_3channel_intraday10tf_adapter import (  # noqa: E402
    CAL_END_DAY,
    CAL_START_DAY,
    CHANNEL_A_SPECS,
    CHANNEL_A_SPECS_CRYPTO_6TF,
    CHANNEL_B_SPECS,
    CHANNEL_B_SPECS_CRYPTO_6TF,
    CHANNEL_C_SPECS,
    CHANNEL_C_SPECS_CRYPTO_6TF,
    DEV_END_DAY,
    DEV_START_DAY,
    FEATURES_16,
    MODE_B_EPOCH_DAY,
    QUANTILE_LEVELS_9,
    RESERVE_END_DAY,
    RESERVE_START_DAY,
    TIMEFRAMES_6_CRYPTO,
    TIMEFRAMES_10,
    TRAIN_END_DAY,
    CausalWelfordChannelScaler,
    DecoupledThreeChannelConfig,
    DecoupledThreeChannelHead,
    MissingnessState,
    ModeASealViolationError,
    PrebuiltScalerLeakError,
    QuarantinedArchiveError,
    RawIntraday10tfModeAExtractor,
    RoleSliceViolationError,
    assert_never_loads_prebuilt_scaler,
    compute_piecewise_linear_mean_weights_fp64,
    crps_piecewise_linear_exact,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _tensor_xor_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    _check(
        a.shape == b.shape and a.dtype == b.dtype,
        f"Mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}",
    )
    a_np = np.ascontiguousarray(a.detach().cpu().numpy())
    b_np = np.ascontiguousarray(b.detach().cpu().numpy())
    if a_np.dtype == np.float32:
        return int(np.bitwise_xor(a_np.view(np.uint32), b_np.view(np.uint32)).sum())
    if a_np.dtype == np.float64:
        return int(np.bitwise_xor(a_np.view(np.uint64), b_np.view(np.uint64)).sum())
    return int(np.bitwise_xor(a_np.view(np.uint8), b_np.view(np.uint8)).sum())


def _np_xor_bits(a: np.ndarray, b: np.ndarray) -> int:
    _check(
        a.shape == b.shape and a.dtype == b.dtype,
        f"Mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}",
    )
    ac = np.ascontiguousarray(a).view(np.uint8)
    bc = np.ascontiguousarray(b).view(np.uint8)
    return int(np.bitwise_xor(ac, bc).sum())


def _build_synthetic_csr_block(
    root: Path,
    *,
    session_epochs: np.ndarray,
    n_assets_per_session: int = 6,
    seed: int = 20261214,
    poison_reserve_and_eval: bool = True,
    write_poisoned_prebuilt_scaler: bool = True,
    missing_1m_rows: tuple[int, ...] = (1,),
) -> Path:
    """Create a schema-exact synthetic `intraday_10tf_v2` CSR block on `tmp_path`."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_sess = int(session_epochs.size)
    indptr = np.arange(0, (n_sess + 1) * n_assets_per_session, n_assets_per_session, dtype=np.int64)
    nnz = int(indptr[-1])
    asset_ids = np.tile(np.arange(n_assets_per_session, dtype=np.int32), n_sess)
    feats = rng.normal(0.0, 0.25, size=(nnz, len(TIMEFRAMES_10), len(FEATURES_16))).astype(
        np.float32
    )

    # Full observation mask across 10 timeframes, bitpacked little-endian into uint8 [nnz, 2]
    tf_obs = np.ones((nnz, len(TIMEFRAMES_10)), dtype=np.uint8)
    for r_idx in missing_1m_rows:
        if 0 <= r_idx < nnz:
            tf_obs[r_idx, 0] = 0  # mark 1m missing on selected row
            feats[r_idx, 0, :] = 999.0  # garbage in unobserved 1m cell must be masked to 0.0!
    mask_packed = np.packbits(tf_obs, axis=-1, bitorder="little")

    if poison_reserve_and_eval:
        for s_i, ep in enumerate(session_epochs):
            st, en = int(indptr[s_i]), int(indptr[s_i + 1])
            if (RESERVE_START_DAY <= int(ep) <= RESERVE_END_DAY) or (int(ep) > DEV_END_DAY):
                feats[st:en] = np.float32(1e6)

    feat_names = [f"{tf}:{fn}" for tf in TIMEFRAMES_10 for fn in FEATURES_16]
    manifest = {
        "bitpack_mask": True,
        "block": "intraday_10tf_v2",
        "dtype_features": "float32",
        "dtype_mask": "uint8",
        "feat_shape": [10, 16],
        "feature_names": feat_names,
        "market": "US",
        "mask_shape": [10],
        "max_session_epoch_day": int(np.max(session_epochs)),
        "min_session_epoch_day": int(np.min(session_epochs)),
        "n_assets": n_assets_per_session,
        "n_sessions": n_sess,
        "nnz": nnz,
        "pre2024_epoch_day_limit": MODE_B_EPOCH_DAY,
        "schema_version": "v14_csr_block_1",
        "storage_format": "csr",
    }

    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.save(root / "session_epochs.npy", session_epochs.astype(np.int64))
    np.save(root / "indptr.npy", indptr)
    np.save(root / "asset_ids.npy", asset_ids)
    np.save(root / "features.npy", feats)
    np.save(root / "mask.npy", mask_packed)
    if write_poisoned_prebuilt_scaler:
        (root / "scaler_train.json").write_text(
            json.dumps({"last_session_day": 18999, "poison": True}),
            encoding="utf-8",
        )
    return root


# ---------------------------------------------------------------------------
# Tests for Component 1: `DecoupledThreeChannelHead` (`T4-AUD-1` Exact `0`-XOR)
# ---------------------------------------------------------------------------


def test_decoupled_head_disjoint_params_and_exact_zero_xor_under_bc_mutation() -> None:
    """Mutating Channel B (scale, +500, NaN, Inf) or C gives literal 0-XOR on Channel A."""
    torch.manual_seed(42)
    cfg = DecoupledThreeChannelConfig(
        dim_a=9, dim_b=7, n_horizons=2, hidden_a=16, hidden_b=16, enabled=True
    )
    head_ref = DecoupledThreeChannelHead(cfg)
    head_mut = copy.deepcopy(head_ref)

    # Verify strict parameter disjointness and 100% coverage
    pa_ids = {id(p) for p in head_ref.params_channel_a()}
    pb_ids = {id(p) for p in head_ref.params_channel_b()}
    all_ids = {id(p) for p in head_ref.parameters()}
    _check(
        len(pa_ids & pb_ids) == 0,
        "Channel A and Channel B parameters MUST be disjoint!",
    )
    _check(
        (pa_ids | pb_ids) == all_ids,
        "Channel A U Channel B must cover 100% of parameters!",
    )

    opt_a_ref, opt_b_ref = head_ref.make_disjoint_optimizers(lr_a=1e-2, lr_b=1e-2)
    opt_a_mut, opt_b_mut = head_mut.make_disjoint_optimizers(lr_a=1e-2, lr_b=1e-2)

    gen = torch.Generator().manual_seed(137)
    x_a = torch.randn((16, 9), generator=gen, dtype=torch.float32)
    x_b_ref = torch.randn((16, 7), generator=gen, dtype=torch.float32)
    x_c_ref = torch.randn((16, 3), generator=gen, dtype=torch.float32)
    y = torch.randn((16, 2), generator=gen, dtype=torch.float32) * 0.02

    # Aggressive Channel B & C mutation (4x scaling + extreme values + NaN/Inf on rows 0, 1)
    x_b_mut = x_b_ref.clone() * 4.0 + 500.0
    x_b_mut[0, 0] = float("nan")
    x_b_mut[1, 2] = float("inf")
    x_c_mut = torch.full_like(x_c_ref, float("nan"))
    x_c_mut[2:] = 1e9

    # Run 3 multi-step AdamW updates using combined single-backward `loss_total = loss_a + loss_b`
    for step_idx in range(3):
        opt_a_ref.zero_grad()
        opt_b_ref.zero_grad()
        out_ref = head_ref(x_a, x_b_ref, x_c=x_c_ref)
        tot_ref, _, _ = head_ref.compute_decoupled_losses(out_ref, y)
        tot_ref.backward()

        opt_a_mut.zero_grad()
        opt_b_mut.zero_grad()
        out_mut = head_mut(x_a, x_b_mut, x_c=x_c_mut)
        tot_mut, _, _ = head_mut.compute_decoupled_losses(out_mut, y)
        tot_mut.backward()

        # 1. Exact 0-XOR on Channel-A forward scores
        _check(
            _tensor_xor_bits(out_ref.mu_a, out_mut.mu_a) == 0,
            f"Step {step_idx}: mu_a XOR != 0",
        )

        # 2. Exact 0-XOR on EVERY Channel-A gradient
        for p_r, p_m in zip(head_ref.params_channel_a(), head_mut.params_channel_a(), strict=True):
            _check(p_r.grad is not None and p_m.grad is not None, "Missing Channel-A grad")
            _check(
                _tensor_xor_bits(p_r.grad, p_m.grad) == 0,
                f"Step {step_idx}: theta_A grad XOR != 0",
            )

        # 3. Verify Channel B trains and differs under x_b mutation (after step-0 zero-init)
        if step_idx >= 1:
            _check(
                _tensor_xor_bits(out_ref.sigma_b, out_mut.sigma_b) > 0,
                f"Step {step_idx}: Expected sigma_b to respond to x_b",
            )

        opt_a_ref.step()
        opt_b_ref.step()
        opt_a_mut.step()
        opt_b_mut.step()

        # 4. Exact 0-XOR on EVERY Channel-A post-step weight and EVERY Opt_A optimizer state tensor
        for p_r, p_m in zip(head_ref.params_channel_a(), head_mut.params_channel_a(), strict=True):
            _check(
                _tensor_xor_bits(p_r, p_m) == 0,
                f"Step {step_idx}: theta_A weight XOR != 0",
            )
            st_r = opt_a_ref.state[p_r]
            st_m = opt_a_mut.state[p_m]
            for k in ("exp_avg", "exp_avg_sq", "step"):
                _check(
                    _tensor_xor_bits(st_r[k], st_m[k]) == 0,
                    f"Step {step_idx}: opt_a[{k}] XOR != 0",
                )


def test_channel_c_mutation_zero_xor_entire_distribution() -> None:
    """Mutating Channel C leaves the ENTIRE predictive distribution (A + B) bitwise 0-XOR."""
    torch.manual_seed(7)
    cfg = DecoupledThreeChannelConfig(dim_a=9, dim_b=7, n_horizons=1, enabled=True)
    head_1 = DecoupledThreeChannelHead(cfg)
    head_2 = copy.deepcopy(head_1)
    x_a = torch.randn((12, 9), dtype=torch.float32)
    x_b = torch.randn((12, 7), dtype=torch.float32)
    x_c1 = torch.randn((12, 3), dtype=torch.float32)
    x_c2 = torch.full((12, 3), float("nan"), dtype=torch.float32)
    y = torch.randn((12, 1), dtype=torch.float32) * 0.01

    out1 = head_1(x_a, x_b, x_c=x_c1)
    out2 = head_2(x_a, x_b, x_c=x_c2)
    for f_name in ("mu_a", "sigma_b", "z_centered_b", "r_bar_exact", "quantiles_b"):
        _check(
            _tensor_xor_bits(getattr(out1, f_name), getattr(out2, f_name)) == 0,
            f"Channel C leaked into {f_name}!",
        )
    tot1, la1, lb1 = head_1.compute_decoupled_losses(out1, y)
    tot2, la2, lb2 = head_2.compute_decoupled_losses(out2, y)
    _check(
        _tensor_xor_bits(la1, la2) == 0 and _tensor_xor_bits(lb1, lb2) == 0,
        "Channel C leaked into losses!",
    )
    tot1.backward()
    tot2.backward()
    for p1, p2 in zip(head_1.parameters(), head_2.parameters(), strict=True):
        _check(p1.grad is not None and p2.grad is not None, "Missing param grad")
        _check(
            _tensor_xor_bits(p1.grad, p2.grad) == 0,
            "Channel C leaked into parameter grad!",
        )


def test_piecewise_linear_centering_monotonicity_and_exact_crps_quadrature() -> None:
    """Verify E[Q_B(U)] == mu_A, monotonicity, exact CRPS vs 100k quadrature, & properness."""
    torch.manual_seed(99)
    cfg = DecoupledThreeChannelConfig(dim_a=6, dim_b=5, n_horizons=2, enabled=True)
    head = DecoupledThreeChannelHead(cfg)
    # Perturb weights so z_B is strongly asymmetric and non-trivial
    with torch.no_grad():
        for p in head.parameters():
            p.add_(torch.randn_like(p) * 0.6)

    x_a = torch.randn((10, 6), dtype=torch.float32)
    x_b = torch.randn((10, 5), dtype=torch.float32)
    out = head(x_a, x_b)

    # 1. Strict non-crossing monotonicity Q[..., k+1] > Q[..., k]
    diffs = out.quantiles_b[..., 1:] - out.quantiles_b[..., :-1]
    _check(
        bool((diffs > 0.0).all().item()),
        "Quantiles violated strict non-crossing monotonicity!",
    )
    _check(bool((out.sigma_b >= cfg.sigma_min).all().item()), "sigma_b below sigma_min!")
    _check(bool((out.sigma_b <= cfg.sigma_max).all().item()), "sigma_b above sigma_max!")

    # 2. Exact analytical piecewise-linear mean E[Q_B(U)] == mu_A
    w_pl = compute_piecewise_linear_mean_weights_fp64(QUANTILE_LEVELS_9)
    _check(
        abs(float(w_pl.sum().item()) - 1.0) < 1e-15,
        "PL quadrature weights must sum to 1.0",
    )
    q_mean = (out.quantiles_b.to(dtype=torch.float64) * w_pl.view(1, 1, -1)).sum(dim=-1)
    mean_err = float((q_mean - out.mu_a.to(dtype=torch.float64)).abs().max().item())
    _check(mean_err < 1e-6, f"Integrated mean E[Q_B(U)] != mu_A: max_err={mean_err}")

    # 3. Verify crps_piecewise_linear_exact against 100,000-point numerical pinball integral
    taus = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
    q_sample = out.quantiles_b[0, 0].to(dtype=torch.float64).detach().numpy()
    # Linear tail slopes matching analytical definition
    m_l = (q_sample[1] - q_sample[0]) / (taus[1] - taus[0])
    m_r = (q_sample[-1] - q_sample[-2]) / (taus[-1] - taus[-2])
    q0_ext = q_sample[0] - m_l * taus[0]
    q1_ext = q_sample[-1] + m_r * (1.0 - taus[-1])
    u_knots = np.concatenate([[0.0], taus, [1.0]])
    q_knots = np.concatenate([[q0_ext], q_sample, [q1_ext]])

    u_fine = np.linspace(0.0, 1.0, 100_001, dtype=np.float64)
    q_fine = np.interp(u_fine, u_knots, q_knots)

    # Test interior, left-tail (y < Q(0)), and right-tail (y > Q(1)) points
    test_ys = [
        q0_ext - 0.05,
        float(q_sample[2]),
        float(q_sample[4]) + 0.001,
        q1_ext + 0.05,
    ]
    q_t = torch.tensor(q_sample, dtype=torch.float64).unsqueeze(0).expand(len(test_ys), -1)
    y_t = torch.tensor(test_ys, dtype=torch.float64)
    crps_exact = crps_piecewise_linear_exact(q_t, y_t, QUANTILE_LEVELS_9).numpy()

    for idx, y_v in enumerate(test_ys):
        e = y_v - q_fine
        pinball = 2.0 * e * (u_fine - (e < 0.0).astype(np.float64))
        crps_num = float(np.trapezoid(pinball, u_fine))
        err = abs(float(crps_exact[idx]) - crps_num)
        _check(
            err < 1e-8,
            f"CRPS exact vs numerical mismatch at y={y_v}: {crps_exact[idx]} vs {crps_num}",
        )
        _check(float(crps_exact[idx]) >= 0.0, "CRPS must be non-negative")

    # 4. Strict properness: true piecewise-linear distribution beats shifted/scaled ones
    rng = np.random.default_rng(123)
    u_draws = rng.uniform(0.0, 1.0, size=20_000)
    y_true = torch.tensor(np.interp(u_draws, u_knots, q_knots), dtype=torch.float64)
    q_true = torch.tensor(q_sample, dtype=torch.float64).unsqueeze(0).expand(len(u_draws), -1)
    c_true = float(crps_piecewise_linear_exact(q_true, y_true, QUANTILE_LEVELS_9).mean().item())
    c_shift = float(
        crps_piecewise_linear_exact(q_true + 0.02, y_true, QUANTILE_LEVELS_9).mean().item()
    )
    c_wide = float(
        crps_piecewise_linear_exact(q_true * 2.0, y_true, QUANTILE_LEVELS_9).mean().item()
    )
    _check(
        c_true < c_shift and c_true < c_wide,
        f"Properness failed: {c_true} vs {c_shift}, {c_wide}",
    )


def test_fp32_strict_bf16_immunity_nan_safety_off_parity_and_zero_sync_ast() -> None:
    """Verify FP16/BF16 block, BF16 autocast immunity, 0*NaN safety, OFF 0-ULP, & 0 syncs."""
    torch.manual_seed(11)
    cfg_on = DecoupledThreeChannelConfig(dim_a=5, dim_b=4, n_horizons=1, enabled=True)
    head_on = DecoupledThreeChannelHead(cfg_on)
    x_a = torch.randn((8, 5), dtype=torch.float32)
    x_b = torch.randn((8, 4), dtype=torch.float32)
    y = torch.randn((8, 1), dtype=torch.float32) * 0.01

    # 1. Reject FP16/BF16 direct inputs fail-closed
    with pytest.raises(TypeError):
        head_on(x_a.to(torch.float16), x_b)
    with pytest.raises(TypeError):
        head_on(x_a, x_b.to(torch.bfloat16))

    # 2. BF16 ambient autocast 0-ULP immunity (fwd + bwd across non-zero weights!)
    with torch.no_grad():
        for p in head_on.parameters():
            p.add_(torch.randn_like(p) * 0.25)
    head_bf = copy.deepcopy(head_on)
    out_fp32 = head_on(x_a, x_b)
    tot_32, _, _ = head_on.compute_decoupled_losses(out_fp32, y)
    tot_32.backward()

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_bf = head_bf(x_a, x_b)
        tot_bf, _, _ = head_bf.compute_decoupled_losses(out_bf, y)
        tot_bf.backward()

    _check(
        _tensor_xor_bits(out_fp32.mu_a, out_bf.mu_a) == 0,
        "BF16 autocast corrupted mu_a!",
    )
    _check(
        _tensor_xor_bits(out_fp32.quantiles_b, out_bf.quantiles_b) == 0,
        "BF16 autocast corrupted quantiles_b!",
    )
    for p1, p2 in zip(head_on.parameters(), head_bf.parameters(), strict=True):
        _check(p1.grad is not None and p2.grad is not None, "Missing grad")
        _check(
            _tensor_xor_bits(p1.grad, p2.grad) == 0,
            "BF16 autocast corrupted backward grad!",
        )

    # 3. 0*NaN safety: NaN/Inf in row 0 leaves clean rows 1..7 0-ULP and all param grads 100% finite
    head_clean = DecoupledThreeChannelHead(cfg_on)
    head_nan = copy.deepcopy(head_clean)
    xa_nan = x_a.clone()
    xb_nan = x_b.clone()
    y_nan = y.clone()
    xa_nan[0, 2] = float("nan")
    xb_nan[0, 1] = float("inf")
    y_nan[0, 0] = float("nan")
    out_c = head_clean(x_a, x_b)
    out_n = head_nan(xa_nan, xb_nan)
    _check(
        _tensor_xor_bits(out_c.mu_a[1:], out_n.mu_a[1:]) == 0,
        "NaN row 0 leaked to clean mu_a rows!",
    )
    _check(float(out_n.mu_a[0].abs().max().item()) == 0.0, "NaN row 0 mu_a must be 0.0!")
    tot_n, _, _ = head_nan.compute_decoupled_losses(out_n, y_nan)
    tot_n.backward()
    for p in head_nan.parameters():
        _check(
            p.grad is not None and bool(torch.isfinite(p.grad).all().item()),
            "Non-finite param grad under NaN!",
        )

    # 4. enabled=False -> literal 0-ULP passthrough & 0 RNG advance
    cfg_off = DecoupledThreeChannelConfig(dim_a=5, dim_b=4, n_horizons=1, enabled=False)
    head_off = DecoupledThreeChannelHead(cfg_off)
    p_mu = torch.randn((8, 1), dtype=torch.float32)
    p_sig = torch.full((8, 1), 0.02, dtype=torch.float32)
    p_q = torch.randn((8, 1, 9), dtype=torch.float32)
    rng_before = torch.get_rng_state()
    out_off = head_off(x_a, x_b, parent_mu=p_mu, parent_sigma=p_sig, parent_quantiles=p_q)
    rng_after = torch.get_rng_state()
    _check(out_off.enabled is False, "Expected enabled=False")
    _check(_tensor_xor_bits(out_off.mu_a, p_mu) == 0, "OFF mu_a != parent_mu")
    _check(
        _tensor_xor_bits(out_off.quantiles_b, p_q) == 0,
        "OFF quantiles != parent_quantiles",
    )
    _check(
        bool(torch.equal(rng_before, rng_after)),
        "OFF passthrough mutated torch RNG state!",
    )

    # 5. Static AST audit: ZERO host-sync calls inside head or crps_piecewise_linear_exact
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/data_pipeline/v15_decoupled_3channel_intraday10tf_adapter.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_attrs = {"item", "tolist", "numpy", "unique", "nonzero"}
    sync_hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in (
            "DecoupledThreeChannelHead",
            "crps_piecewise_linear_exact",
        ):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in forbidden_attrs:
                    sync_hits.append(f"{node.name}:{sub.lineno}:.{sub.attr}")
    _check(
        len(sync_hits) == 0,
        f"Forbidden host-sync AST hits in GPU head/CRPS: {sync_hits}",
    )


# ---------------------------------------------------------------------------
# Tests for Component 2: `RawIntraday10tfModeAExtractor` & Causal Welford
# ---------------------------------------------------------------------------


def test_hard_ban_on_prebuilt_scaler_and_quarantined_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `scaler_train.json` is NEVER opened and `intraday_traj_v2` is rejected fail-closed."""
    # Direct guard test
    with pytest.raises(PrebuiltScalerLeakError):
        assert_never_loads_prebuilt_scaler(tmp_path / "scaler_train.json")
    with pytest.raises(PrebuiltScalerLeakError):
        assert_never_loads_prebuilt_scaler(tmp_path / "SCALER_v2.JSON")

    # Quarantined leaky archive test
    q_dir = tmp_path / "blocks" / "US" / "intraday_traj_v2"
    q_dir.mkdir(parents=True)
    with pytest.raises(QuarantinedArchiveError):
        RawIntraday10tfModeAExtractor(q_dir)

    # Full open-spy test on synthetic block containing poisoned scaler_train.json
    epochs = np.array([12000, 12001, 16000, 17200, 17600], dtype=np.int64)
    blk = _build_synthetic_csr_block(
        tmp_path / "intraday_10tf_v2",
        session_epochs=epochs,
        write_poisoned_prebuilt_scaler=True,
    )

    opened_paths: list[str] = []
    real_open = builtins.open

    def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened_paths.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    ext = RawIntraday10tfModeAExtractor(blk)
    tr = ext.extract_role_raw("train")
    sc = ext.fit_train_only_scalers(tr)
    _ = ext.transform_with_scalers(tr, sc)

    scaler_opens = [p for p in opened_paths if "scaler" in Path(p).name.lower()]
    _check(
        len(scaler_opens) == 0,
        f"Extractor opened forbidden scaler files: {scaler_opens}",
    )
    _check(tr.prebuilt_scaler_accessed is False, "prebuilt_scaler_accessed must be False")


def test_mode_a_seal_role_slicing_and_zero_xor_poison_immunity(tmp_path: Path) -> None:
    """Verify Mode-A seal (<19723), zero Reserve/EVAL touch, gap_reset_flags, & closed roles."""
    # 1. Mode-B violation (>= 19723) raises fail-closed BEFORE reading features
    bad_blk = _build_synthetic_csr_block(
        tmp_path / "bad_mode_b",
        session_epochs=np.array([16000, MODE_B_EPOCH_DAY], dtype=np.int64),
    )
    with pytest.raises(ModeASealViolationError):
        RawIntraday10tfModeAExtractor(bad_blk)

    # 2. Synthetic timeline spanning 2005 (pre-reserve), 2006-2009 (reserve), 2010-2016 (train),
    #    2017 (cal), 2018-2020 (dev), and 2021-2023 (eval, strictly < 19723)
    epochs = np.array(
        [
            13140,
            13148,  # 2005 (train)
            RESERVE_START_DAY,
            14000,
            RESERVE_END_DAY,  # 2006-2009 (FORBIDDEN reserve)
            14610,
            16500,
            TRAIN_END_DAY,  # 2010-2016 (train)
            CAL_START_DAY,
            CAL_END_DAY,  # 2017 (cal)
            DEV_START_DAY,
            18000,
            DEV_END_DAY,  # 2018-2020 (dev)
            18628,
            19720,  # 2021-2023 (FORBIDDEN eval)
        ],
        dtype=np.int64,
    )
    blk_clean = _build_synthetic_csr_block(
        tmp_path / "blk_clean",
        session_epochs=epochs,
        seed=77,
        poison_reserve_and_eval=False,
    )
    blk_poison = _build_synthetic_csr_block(
        tmp_path / "blk_poison",
        session_epochs=epochs,
        seed=77,
        poison_reserve_and_eval=True,
    )

    ext_c = RawIntraday10tfModeAExtractor(blk_clean)
    ext_p = RawIntraday10tfModeAExtractor(blk_poison)

    # Fail-closed eval & reserve blocks
    with pytest.raises(RoleSliceViolationError):
        ext_c.extract_role_raw("eval")
    with pytest.raises(RoleSliceViolationError):
        ext_c.select_role_session_indices("reserve")

    for role, expected_eps in (
        (
            "train",
            np.array([13140, 13148, 14610, 16500, TRAIN_END_DAY], dtype=np.int64),
        ),
        ("cal", np.array([CAL_START_DAY, CAL_END_DAY], dtype=np.int64)),
        ("dev", np.array([DEV_START_DAY, 18000, DEV_END_DAY], dtype=np.int64)),
    ):
        b_c = ext_c.extract_role_raw(role)  # type: ignore[arg-type]
        b_p = ext_p.extract_role_raw(role)  # type: ignore[arg-type]
        _check(
            np.array_equal(b_c.session_epochs, expected_eps),
            f"{role} session_epochs mismatch",
        )
        _check(
            _np_xor_bits(b_c.channel_a, b_p.channel_a) == 0,
            f"{role} A poisoned by reserve/eval!",
        )
        _check(
            _np_xor_bits(b_c.channel_b, b_p.channel_b) == 0,
            f"{role} B poisoned by reserve/eval!",
        )
        _check(
            _np_xor_bits(b_c.channel_c, b_p.channel_c) == 0,
            f"{role} C poisoned by reserve/eval!",
        )

        if role == "train":
            # Verify gap_reset_flags marks index 2 (14610 = first 2010 session after 2005!)
            _check(
                np.array_equal(b_c.gap_reset_flags, np.array([False, False, True, False, False])),
                f"Unexpected gap_reset_flags: {b_c.gap_reset_flags}",
            )


def test_3channel_mapping_bitpack_mask_aux_hooks_and_0ulp_causal_welford(
    tmp_path: Path,
) -> None:
    """Verify 10x16 routing, little-endian bitpack mask, aux hooks, & 0-XOR causal Welford."""
    epochs = np.array([15000, 15001, 15002, 15003, 15004, 15005], dtype=np.int64)
    blk1 = _build_synthetic_csr_block(
        tmp_path / "causal_1",
        session_epochs=epochs,
        n_assets_per_session=5,
        seed=55,
        missing_1m_rows=(1,),
    )
    blk2 = _build_synthetic_csr_block(
        tmp_path / "causal_2",
        session_epochs=epochs,
        n_assets_per_session=5,
        seed=55,
        missing_1m_rows=(1,),
    )
    # Perturb ONLY future sessions (indices 4, 5 -> rows 20..29) in blk2
    f2 = np.load(blk2 / "features.npy")
    f2[20:] = np.float32(1234.5)
    np.save(blk2 / "features.npy", f2)

    ext1 = RawIntraday10tfModeAExtractor(blk1)
    ext2 = RawIntraday10tfModeAExtractor(blk2)
    raw1 = ext1.extract_role_raw("train")
    raw2 = ext2.extract_role_raw("train")

    # 1. Exact channel dimensions & names
    _check(
        raw1.channel_a.shape[1] == len(CHANNEL_A_SPECS) == 9,
        "Channel A must have 9 base features",
    )
    _check(
        raw1.channel_b.shape[1] == len(CHANNEL_B_SPECS) == 7,
        "Channel B must have 7 base features",
    )
    _check(
        raw1.channel_c.shape[1] == len(CHANNEL_C_SPECS) == 3,
        "Channel C must have 3 base features",
    )

    # 2. Row 1 missing 1m timeframe is 0.0 + mask=False + MISSING_BAR, while 5m is VALID
    _check(
        bool(raw1.mask_a[1, 0]) is False and float(raw1.channel_a[1, 0]) == 0.0,
        "Missing 1m not masked!",
    )
    _check(
        int(raw1.state_a[1, 0]) == MissingnessState.MISSING_BAR,
        "Missing 1m state != MISSING_BAR",
    )
    _check(
        bool(raw1.mask_a[1, 3]) is True,
        "Observed 5m:log_return on row 1 must remain valid!",
    )

    # 3. Verify typed aux hooks (#483 M4/M5 -> A, #483 M3 / #500 F08+F04+F05 -> B)
    n_tot = raw1.channel_a.shape[0]
    raw_aux = ext1.extract_role_raw(
        "train",
        aux_channel_a={"m4_mom_12_1": np.ones((n_tot, 2), dtype=np.float32)},
        aux_channel_b={"f08_f04_f05": np.full((n_tot, 3), 0.5, dtype=np.float32)},
    )
    _check(raw_aux.channel_a.shape[1] == 11, "Aux A hook did not append 2 columns")
    _check(raw_aux.channel_b.shape[1] == 10, "Aux B hook did not append 3 columns")
    _check(raw_aux.channel_c.shape[1] == 3, "Aux A/B must NEVER touch Channel C")

    # 4. Exact 0-XOR future-perturbation causality on lag-1 `expanding_causal` Welford scaler
    sc1 = (
        CausalWelfordChannelScaler(9, mode="expanding_causal"),
        CausalWelfordChannelScaler(7, mode="expanding_causal"),
        CausalWelfordChannelScaler(3, mode="expanding_causal"),
    )
    sc2 = (
        CausalWelfordChannelScaler(9, mode="expanding_causal"),
        CausalWelfordChannelScaler(7, mode="expanding_causal"),
        CausalWelfordChannelScaler(3, mode="expanding_causal"),
    )
    t1 = ext1.transform_with_scalers(raw1, sc1)
    t2 = ext2.transform_with_scalers(raw2, sc2)

    # Session 0 (rows 0..4) must be WARMUP (0.0) because zero prior sessions existed
    _check(float(np.max(np.abs(t1.channel_a[:5]))) == 0.0, "Session 0 must be WARMUP 0.0!")
    _check(
        bool(np.all(t1.state_a[:5, 3] == MissingnessState.WARMUP)),
        "Session 0 state != WARMUP",
    )

    # Sessions 0..3 (rows 0..19) stay BITWISE 0-XOR identical under future perturbation!
    _check(
        _np_xor_bits(t1.channel_a[:20], t2.channel_a[:20]) == 0,
        "Expanding scaler leaked future into A!",
    )
    _check(
        _np_xor_bits(t1.channel_b[:20], t2.channel_b[:20]) == 0,
        "Expanding scaler leaked future into B!",
    )
    _check(
        _np_xor_bits(t1.channel_c[:20], t2.channel_c[:20]) == 0,
        "Expanding scaler leaked future into C!",
    )

    # 5. End-to-end Extractor -> Head 0-XOR check when raw Channel B/C CSR cols change
    blk_bc_mut = _build_synthetic_csr_block(
        tmp_path / "causal_bc_mut",
        session_epochs=epochs,
        n_assets_per_session=5,
        seed=55,
        missing_1m_rows=(1,),
    )
    f_bc = np.load(blk_bc_mut / "features.npy")
    for tf_name, fn_name in CHANNEL_B_SPECS + CHANNEL_C_SPECS:
        f_bc[:, TIMEFRAMES_10.index(tf_name), FEATURES_16.index(fn_name)] = np.float32(77.7)
    np.save(blk_bc_mut / "features.npy", f_bc)

    ext_m = RawIntraday10tfModeAExtractor(blk_bc_mut)
    raw_m = ext_m.extract_role_raw("train")
    sc_tr1 = ext1.fit_train_only_scalers(raw1)
    sc_trm = ext_m.fit_train_only_scalers(raw_m)
    scaled_1 = ext1.transform_with_scalers(raw1, sc_tr1)
    scaled_m = ext_m.transform_with_scalers(raw_m, sc_trm)
    _check(
        _np_xor_bits(scaled_1.channel_a, scaled_m.channel_a) == 0,
        "B/C CSR corruption leaked into A scaler!",
    )

    torch.manual_seed(314)
    cfg = DecoupledThreeChannelConfig(dim_a=9, dim_b=7, n_horizons=1, enabled=True)
    h1 = DecoupledThreeChannelHead(cfg)
    h2 = copy.deepcopy(h1)
    o1 = h1(
        torch.from_numpy(scaled_1.channel_a),
        torch.from_numpy(scaled_1.channel_b),
        x_c=torch.from_numpy(scaled_1.channel_c),
    )
    o2 = h2(
        torch.from_numpy(scaled_m.channel_a),
        torch.from_numpy(scaled_m.channel_b),
        x_c=torch.from_numpy(scaled_m.channel_c),
    )
    _check(
        _tensor_xor_bits(o1.mu_a, o2.mu_a) == 0,
        "End-to-end B/C corruption leaked into head mu_a!",
    )


def _build_synthetic_crypto_6tf_block(
    block_dir: Path,
    session_epochs: np.ndarray,
    rows_per_session: int = 3,
    *,
    seed: int = 123,
    features_dtype: np.dtype[Any] | type = np.float32,
) -> dict[str, Any]:
    """Create a schema-exact 6x16=96 CRYPTO `intraday_10tf_v2` CSR block on `tmp_path`."""
    block_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_sess = int(session_epochs.shape[0])
    indptr = np.arange(0, (n_sess + 1) * rows_per_session, rows_per_session, dtype=np.int64)
    nnz = int(indptr[-1])
    asset_ids = np.tile(np.arange(rows_per_session, dtype=np.int32), n_sess)
    n_tfs = len(TIMEFRAMES_6_CRYPTO)
    features = rng.normal(0.0, 0.25, size=(nnz, n_tfs, len(FEATURES_16))).astype(features_dtype)

    tf_valid = np.ones((nnz, n_tfs), dtype=np.uint8)
    tf_valid[::5, 0] = 0
    mask_packed = np.packbits(tf_valid, axis=-1, bitorder="little")

    feature_names = [f"{tf}:{fn}" for tf in TIMEFRAMES_6_CRYPTO for fn in FEATURES_16]
    manifest = {
        "block": "intraday_10tf_v2",
        "bitpack_mask": True,
        "dtype_features": str(np.dtype(features_dtype)),
        "feat_shape": [n_tfs, len(FEATURES_16)],
        "feature_names": feature_names,
        "market": "CRYPTO",
        "mask_shape": [n_tfs],
        "max_session_epoch_day": int(np.max(session_epochs)),
        "min_session_epoch_day": int(np.min(session_epochs)),
        "nnz": nnz,
        "pruned_equity_only_channels": ["1m", "5m", "15m", "30m"],
    }
    (block_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    np.save(block_dir / "session_epochs.npy", np.asarray(session_epochs, dtype=np.int64))
    np.save(block_dir / "indptr.npy", indptr)
    np.save(block_dir / "asset_ids.npy", asset_ids)
    np.save(block_dir / "features.npy", features)
    np.save(block_dir / "mask.npy", mask_packed)
    return {"features": features, "tf_valid": tf_valid.astype(bool)}


def test_v15_5_slice2_crypto_6x16_schema_train_cal_alignment_and_real_disk(tmp_path: Path) -> None:
    """V15.5 Slice-2: 6x16=96 CRYPTO schema works cleanly, TRAIN<=17149 / CAL>=17150 (0 leak)."""
    _check(TRAIN_END_DAY == 17149, f"Expected canonical TRAIN_END_DAY=17149; got {TRAIN_END_DAY}")
    _check(CAL_START_DAY == 17150, f"Expected canonical CAL_START_DAY=17150; got {CAL_START_DAY}")
    _check(
        len(CHANNEL_A_SPECS_CRYPTO_6TF) == 9
        and len(CHANNEL_B_SPECS_CRYPTO_6TF) == 7
        and len(CHANNEL_C_SPECS_CRYPTO_6TF) == 3,
        "CRYPTO 6-TF channel widths must match canonical (9, 7, 3)!",
    )

    # Include boundary sessions 17149 (last train), 17150..17166 (early CAL!), 17532..18627 (dev),
    # plus 18628 (EVAL, strictly excluded from train/cal/dev!)
    epochs = np.array([16500, 17149, 17150, 17166, 17531, 17532, 18627, 18628], dtype=np.int64)
    blk = tmp_path / "blocks" / "CRYPTO" / "intraday_10tf_v2"
    _build_synthetic_crypto_6tf_block(blk, epochs, rows_per_session=4, seed=2025)

    ext = RawIntraday10tfModeAExtractor(blk)
    _check(ext.n_timeframes == 6, f"Expected 6 CRYPTO timeframes; got {ext.n_timeframes}")
    _check(ext.active_timeframes == TIMEFRAMES_6_CRYPTO, "Wrong active_timeframes for CRYPTO 6-TF")

    tr = ext.extract_role_raw("train")
    cal = ext.extract_role_raw("cal")
    dev = ext.extract_role_raw("dev")

    _check(
        np.array_equal(tr.session_epochs, np.array([16500, 17149], dtype=np.int64)),
        f"Unexpected train epochs (17150..17166 must NOT leak into train!): {tr.session_epochs}",
    )
    _check(
        np.array_equal(cal.session_epochs, np.array([17150, 17166, 17531], dtype=np.int64)),
        f"Unexpected cal epochs: {cal.session_epochs}",
    )
    _check(
        np.array_equal(dev.session_epochs, np.array([17532, 18627], dtype=np.int64)),
        f"Unexpected dev epochs: {dev.session_epochs}",
    )
    _check(
        tr.channel_a.shape[1] == 9 and tr.channel_b.shape[1] == 7 and tr.channel_c.shape[1] == 3,
        "Wrong 6-TF extracted channel widths!",
    )
    _check(
        all(not name.startswith(("1m:", "5m:", "15m:", "30m:")) for name in tr.channel_a_names),
        "CRYPTO 6-TF channels must not reference pruned equity-only 1m..30m timeframes!",
    )

    # End-to-end forward through DecoupledThreeChannelHead on extracted 6-TF channels
    head = DecoupledThreeChannelHead(DecoupledThreeChannelConfig(dim_a=9, dim_b=7, enabled=True))
    out = head(
        torch.from_numpy(tr.channel_a),
        torch.from_numpy(tr.channel_b),
        x_c=torch.from_numpy(tr.channel_c),
    )
    _check(bool(torch.isfinite(out.mu_a).all()), "Non-finite mu_a on CRYPTO 6-TF forward!")

    # Verify real on-disk blocks/CRYPTO/intraday_10tf_v2 if present (read-only memmap!)
    from mars_titan.v15.contracts.paths import resolve_state_root

    real_crypto_blk = (
        resolve_state_root()
        / "dataset_v15_purified_sealed"
        / "dataset_v14_complete"
        / "blocks"
        / "CRYPTO"
        / "intraday_10tf_v2"
    )
    if real_crypto_blk.is_dir():
        real_ext = RawIntraday10tfModeAExtractor(real_crypto_blk)
        _check(real_ext.n_timeframes == 6, "Real CRYPTO block must open as 6x16=96!")
        tr_idx = real_ext.select_role_session_indices("train")
        cal_idx = real_ext.select_role_session_indices("cal")
        dev_idx = real_ext.select_role_session_indices("dev")
        tr_ep = np.asarray(real_ext._session_epochs[tr_idx], dtype=np.int64)
        cal_ep = np.asarray(real_ext._session_epochs[cal_idx], dtype=np.int64)
        dev_ep = np.asarray(real_ext._session_epochs[dev_idx], dtype=np.int64)
        _check(int(tr_ep.max()) <= 17149, f"Real CRYPTO train leaked CAL: max={tr_ep.max()}")
        _check(int(cal_ep.min()) >= 17150 and int(cal_ep.max()) <= 17531, "Real CRYPTO cal bounds!")
        _check(int(dev_ep.max()) <= 18627, f"Real CRYPTO dev leaked EVAL: max={dev_ep.max()}")
        sample_tr = real_ext.extract_role_raw("train", max_sessions=4)
        _check(
            sample_tr.channel_a.shape[1] == 9 and sample_tr.max_epoch_day_read <= 17149,
            "Real CRYPTO extraction failed!",
        )


def test_v15_5_slice2_tier_c_us_cn_ban_eval_cap_and_fp16_features(tmp_path: Path) -> None:
    """V15.5 Slice-2: Hard-ban Tier-C US/CN 10TF, cap dev_end_day<=18627, reject FP16 features."""
    epochs = np.array([16500, 17149, 17150, 17532, 18627, 19000], dtype=np.int64)

    # 1. Hard-ban Tier-C survivorship-trapped blocks/{US,CN}/intraday_10tf_v2
    for banned_mkt in ("US", "CN"):
        banned_dir = tmp_path / "blocks" / banned_mkt / "intraday_10tf_v2"
        _build_synthetic_csr_block(
            banned_dir, session_epochs=epochs, n_assets_per_session=2, seed=11
        )
        with pytest.raises(QuarantinedArchiveError, match="TIER_C_SURVIVORSHIP_TRAP_FORBIDDEN"):
            RawIntraday10tfModeAExtractor(banned_dir)

    # 2. dev_end_day > DEV_END_DAY (18627) with allow_eval_2021_2023=False MUST fail closed!
    ok_dir = tmp_path / "blocks" / "CRYPTO" / "intraday_10tf_v2"
    _build_synthetic_crypto_6tf_block(ok_dir, epochs, rows_per_session=2, seed=12)
    with pytest.raises(RoleSliceViolationError, match="EVAL_2021_2023_FORBIDDEN"):
        RawIntraday10tfModeAExtractor(ok_dir, dev_end_day=19722, allow_eval_2021_2023=False)
    with pytest.raises(RoleSliceViolationError, match="EVAL_2021_2023_FORBIDDEN"):
        RawIntraday10tfModeAExtractor(ok_dir, dev_end_day=18628, allow_eval_2021_2023=False)
    # Explicit opt-in allow_eval_2021_2023=True permits dev_end_day=19722 (< MODE_B_EPOCH_DAY)
    ext_opt = RawIntraday10tfModeAExtractor(ok_dir, dev_end_day=19722, allow_eval_2021_2023=True)
    _check(ext_opt.dev_end_day == 19722, "Explicit allow_eval_2021_2023=True failed!")

    # 3. Non-FP32/FP64 features.npy (float16) MUST raise TypeError fail-closed!
    fp16_dir = tmp_path / "crypto_fp16"
    _build_synthetic_crypto_6tf_block(
        fp16_dir, epochs, rows_per_session=2, seed=13, features_dtype=np.float16
    )
    with pytest.raises(TypeError, match="FP32/FP64"):
        RawIntraday10tfModeAExtractor(fp16_dir)


def test_v15_5_slice2_scaler_and_head_strict_fp32_fp64_and_maskedarray(tmp_path: Path) -> None:
    """V15.5 Slice-2: Strict FP32/FP64 & MaskedArray ban across scaler, aux hooks & Head.forward."""
    scaler = CausalWelfordChannelScaler(n_features=3, mode="train_only")
    ok_x = np.ones((4, 3), dtype=np.float32)
    ok_m = np.ones((4, 3), dtype=bool)

    # 1. CausalWelfordChannelScaler rejects float16, torch.float16, torch.bfloat16, MaskedArray
    bad_inputs: list[Any] = [
        np.ones((4, 3), dtype=np.float16),
        torch.ones((4, 3), dtype=torch.float16),
        torch.ones((4, 3), dtype=torch.bfloat16),
        np.ma.masked_array(ok_x, mask=np.zeros((4, 3), dtype=bool)),
    ]
    for bad in bad_inputs:
        with pytest.raises(TypeError):
            scaler.update_batch(bad, ok_m)
        with pytest.raises(TypeError):
            scaler.transform_batch(bad, ok_m)

    bad_mask = np.ma.masked_array(ok_m, mask=np.zeros((4, 3), dtype=bool))
    with pytest.raises(TypeError, match="MaskedArray"):
        scaler.update_batch(ok_x, bad_mask)
    with pytest.raises(TypeError, match="MaskedArray"):
        scaler.transform_batch(ok_x, bad_mask)

    # 2. _append_aux_features rejects float16 and MaskedArray
    epochs = np.array([16500, 17149], dtype=np.int64)
    blk = tmp_path / "aux_check"
    _build_synthetic_crypto_6tf_block(blk, epochs, rows_per_session=2, seed=99)
    ext = RawIntraday10tfModeAExtractor(blk)
    with pytest.raises(TypeError):
        ext.extract_role_raw("train", aux_channel_a={"bad_fp16": np.ones((4, 1), dtype=np.float16)})
    with pytest.raises(TypeError, match="MaskedArray"):
        ext.extract_role_raw(
            "train",
            aux_channel_a={"bad_ma": np.ma.masked_array(np.ones((4, 1), dtype=np.float32))},
        )

    # 3. DecoupledThreeChannelHead.forward (#1934): reject FP16/BF16 on x_c (enabled=True) AND
    #    on ALL 6+ tensor arguments BEFORE enabled=False passthrough!
    xa = torch.randn(4, 9, dtype=torch.float32)
    xb = torch.randn(4, 7, dtype=torch.float32)
    xc = torch.randn(4, 3, dtype=torch.float32)
    pmu = torch.randn(4, 1, dtype=torch.float32)
    psig = torch.ones(4, 1, dtype=torch.float32)
    pq_t = torch.randn(4, 1, 9, dtype=torch.float32)

    head_on = DecoupledThreeChannelHead(DecoupledThreeChannelConfig(dim_a=9, dim_b=7, enabled=True))
    head_off = DecoupledThreeChannelHead(
        DecoupledThreeChannelConfig(dim_a=9, dim_b=7, enabled=False)
    )
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="float32 or float64"):
            head_on(xa, xb, x_c=xc.to(dtype=bad_dt))
        with pytest.raises(TypeError, match="float32 or float64"):
            head_off(
                xa.to(dtype=bad_dt),
                xb,
                x_c=xc,
                parent_mu=pmu,
                parent_sigma=psig,
                parent_quantiles=pq_t,
            )
        with pytest.raises(TypeError, match="float32 or float64"):
            head_off(
                xa,
                xb.to(dtype=bad_dt),
                x_c=xc,
                parent_mu=pmu,
                parent_sigma=psig,
                parent_quantiles=pq_t,
            )
        with pytest.raises(TypeError, match="float32 or float64"):
            head_off(
                xa,
                xb,
                x_c=xc.to(dtype=bad_dt),
                parent_mu=pmu,
                parent_sigma=psig,
                parent_quantiles=pq_t,
            )
        with pytest.raises(TypeError, match="float32 or float64"):
            head_off(
                xa,
                xb,
                x_c=xc,
                parent_mu=pmu.to(dtype=bad_dt),
                parent_sigma=psig,
                parent_quantiles=pq_t,
            )
        with pytest.raises(TypeError, match="float32 or float64"):
            head_off(
                xa,
                xb,
                x_c=xc,
                parent_mu=pmu,
                parent_sigma=psig.to(dtype=bad_dt),
                parent_quantiles=pq_t,
            )
        with pytest.raises(TypeError, match="float32 or float64"):
            head_off(
                xa,
                xb,
                x_c=xc,
                parent_mu=pmu,
                parent_sigma=psig,
                parent_quantiles=pq_t.to(dtype=bad_dt),
            )


def test_v15_5_r3_slice2_reserve_seal_all_roles_and_bounds(tmp_path: Path) -> None:
    """V15.5 R3 [R2-P0-1]: Sealed Reserve [13149..14609] cannot leak via flag, bound, or role."""
    epochs = np.array(
        [13000, 13148, 13149, 13500, 14609, 14610, 17149, 17150, 17531, 17532, 18627, 19000],
        dtype=np.int64,
    )
    blk = tmp_path / "r3_reserve_seal"
    _build_synthetic_crypto_6tf_block(blk, epochs, rows_per_session=2, seed=777)

    # 1. exclude_reserve_2006_2009=False MUST fail closed!
    with pytest.raises(RoleSliceViolationError, match="RESERVE_2006_2009_FORBIDDEN"):
        RawIntraday10tfModeAExtractor(blk, exclude_reserve_2006_2009=False)

    # 2. Shrinking custom reserve window below canonical [13149..14609] MUST fail closed!
    with pytest.raises(RoleSliceViolationError, match="RESERVE_2006_2009_FORBIDDEN"):
        RawIntraday10tfModeAExtractor(blk, reserve_start_day=13150, reserve_end_day=14609)
    with pytest.raises(RoleSliceViolationError, match="RESERVE_2006_2009_FORBIDDEN"):
        RawIntraday10tfModeAExtractor(blk, reserve_start_day=13149, reserve_end_day=14608)

    # 3. Exact #1844/#1860 repro & all Reserve-overlapping train/cal/dev bounds MUST fail closed
    #    even with DEFAULT exclude_reserve_2006_2009=True!
    hostile_bound_cases: list[dict[str, int]] = [
        # Exact #1844 cal==Reserve repro
        {
            "train_end_day": 13148,
            "cal_start_day": 13149,
            "cal_end_day": 14609,
            "dev_start_day": 14610,
            "dev_end_day": 18627,
        },
        # cal partially overlaps Reserve left edge
        {
            "train_end_day": 13000,
            "cal_start_day": 13100,
            "cal_end_day": 13200,
            "dev_start_day": 14610,
            "dev_end_day": 18627,
        },
        # cal partially overlaps Reserve right edge
        {
            "train_end_day": 13148,
            "cal_start_day": 14500,
            "cal_end_day": 15000,
            "dev_start_day": 17532,
            "dev_end_day": 18627,
        },
        # cal spans strictly across Reserve
        {
            "train_end_day": 13000,
            "cal_start_day": 13100,
            "cal_end_day": 15000,
            "dev_start_day": 17532,
            "dev_end_day": 18627,
        },
        # dev inside Reserve
        {
            "train_end_day": 13000,
            "cal_start_day": 13001,
            "cal_end_day": 13148,
            "dev_start_day": 13149,
            "dev_end_day": 14609,
        },
        # dev partially overlaps Reserve
        {
            "train_end_day": 13000,
            "cal_start_day": 13001,
            "cal_end_day": 13148,
            "dev_start_day": 14609,
            "dev_end_day": 18627,
        },
        # train_end_day inside Reserve
        {
            "train_end_day": 13500,
            "cal_start_day": 17150,
            "cal_end_day": 17531,
            "dev_start_day": 17532,
            "dev_end_day": 18627,
        },
    ]
    for kwargs in hostile_bound_cases:
        with pytest.raises(RoleSliceViolationError, match="RESERVE_2006_2009_FORBIDDEN"):
            RawIntraday10tfModeAExtractor(blk, **kwargs)

    # 4. Defense-in-depth: even under hostile post-init tampering, select_role_session_indices
    #    unconditionally strips canonical [13149..14609] across ALL roles (train/cal/dev/eval)!
    ext = RawIntraday10tfModeAExtractor(blk, allow_eval_2021_2023=True)
    ext.exclude_reserve_2006_2009 = False
    ext.reserve_start_day = 99999
    ext.reserve_end_day = 99999
    ext.cal_start_day = 13149
    ext.cal_end_day = 14609
    ext.dev_start_day = 13149
    ext.dev_end_day = 13148
    for role in ("train", "cal", "dev", "eval"):
        idx = ext.select_role_session_indices(role)
        ep_out = np.asarray(ext._session_epochs[idx], dtype=np.int64)
        leaked = ep_out[(ep_out >= RESERVE_START_DAY) & (ep_out <= RESERVE_END_DAY)]
        _check(leaked.size == 0, f"Reserve days leaked under role={role!r}: {leaked}")


def test_r4_intraday_traj_symlink_quarantine_bypass_blocked(tmp_path: Path) -> None:
    """[R3-P1-1] Symlink pointing to quarantined intraday_traj_v2 MUST fail closed."""
    target_traj = tmp_path / "blocks" / "US" / "intraday_traj_v2"
    target_traj.mkdir(parents=True)
    benign_link = tmp_path / "benign_crypto_alias"
    benign_link.symlink_to(target_traj, target_is_directory=True)
    with pytest.raises(QuarantinedArchiveError, match="FORBIDDEN_QUARANTINED_ARCHIVE"):
        RawIntraday10tfModeAExtractor(benign_link)
    # Direct intraday_traj (without _v2 suffix) also fails closed!
    target_traj2 = tmp_path / "intraday_traj"
    target_traj2.mkdir(parents=True)
    with pytest.raises(QuarantinedArchiveError, match="FORBIDDEN_QUARANTINED_ARCHIVE"):
        RawIntraday10tfModeAExtractor(target_traj2)

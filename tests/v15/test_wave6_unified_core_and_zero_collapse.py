"""Comprehensive cold-CPU test suite for Wave 6 `W2` (`[C1]` + `[C2]` + `[C3]`).

Covers:
- Static AST hygiene gate (`0` bare `assert`, `0` FP16/BF16, `0` `scatter_add_`/`index_add_`,
  `0` `cuSOLVER`, `0` `scipy`, `0` hot-path host syncs).
- Multi-scale `D in {256, 1024, 5128, 8192, 10240}` & `N in {64..15300}` verification.
- Exact `Student-t` mixture CRPS match vs `scipy.stats.t` direct integration (`< 1e-12`)
  and Monte Carlo (`< 1e-4`), mandatory `h_in.detach()` (`0.0` trunk variance hijack),
  and `[0.167, 6.0]` volatility multiplier cap.
- `OutlierProofRankICLoss6` `50 sigma` outlier bulk-gradient preservation vs raw Pearson
  collapse, `0` inner sort, `0-ULP` FM-8 isolation, and `N=15,300` speed.
- `ZeroCollapseFortressMonitor6` (`S1..S10`) & `CALPAVDtACIComposer6` (`mode_a_reserve_sealed`
  + `continuous_expanding`).
- `[C3]` `NullSubtractedReadoutFishr6` (zero calm-era `R^2` blowup, `< 16 KiB` Fishr VRAM),
  `Stage15PolarRDVolRnC6` (`|z| < 0.35` exact `0.0` grad veto), and `SoftRMTRIEProjector6`
  (pure Jacobi `0` `cuSOLVER`, fail-closed `psi_bulk < 0.25`, `N_p < 32` exact `0-ULP` bypass).
- `RuntimeZeroHostSyncAuditor3K`, `0-ULP` `-0.0` OFF parity, and ambient `autocast(bfloat16)`
  immunity across ALL classes.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import integrate, stats

import mars_titan.v15.families.wave6_unified_core_and_zero_collapse as w6
from mars_titan.v15.data_pipeline.wave3h_stock_r2_signal_and_heads import (
    Wave3HSealError as Wave3HDataSealError,
)
from mars_titan.v15.families.wave3h_specialization_and_posttrain_5families import (
    Wave3HSealError,
)
from mars_titan.v15.families.wave6_unified_core_and_zero_collapse import (
    CAL_END_EPOCH_DAY,
    DEV_END_EPOCH_DAY,
    FM8_LEGAL_CODES,
    MODE_B_MIN_EPOCH_DAY,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    PROTOCOL_MODE_RESERVE_SEALED,
    STUDENT_T_NUS,
    CALPAVDtACIComposer6,
    CALPAVDtACIConfig6,
    DifferentiableFactorDualHead6,
    DifferentiableFactorDualHeadConfig6,
    NullSubtractedReadoutFishr6,
    NullSubtractedReadoutFishrConfig6,
    OutlierProofRankICConfig6,
    OutlierProofRankICLoss6,
    PartitionedMHCBlockAttnRes6,
    PartitionedMHCBlockAttnResConfig6,
    SharedGeneratorSGJEPA6,
    SharedGeneratorSGJEPAConfig6,
    SoftRMTRIEConfig6,
    SoftRMTRIEProjector6,
    Stage15PolarRDVolRnC6,
    Stage15PolarRDVolRnCConfig6,
    StudentTMixtureCRPSConfig6,
    StudentTMixtureCRPSLoss6,
    Wave6ContractError,
    Wave6PrecisionError,
    Wave6SealError,
    Wave6UnifiedCoreBundle,
    Wave6UnifiedCoreBundleConfig,
    ZeroCollapseFortressConfig6,
    ZeroCollapseFortressMonitor6,
    exact_student_t_crps_elementary_fp64,
    exact_student_t_mixture_crps_fp64,
    parallel_jacobi_eigh_fp64,
)
from mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels import (
    RuntimeZeroHostSyncAuditor3K,
)


def _assert_bit_identical(a: torch.Tensor, b: torch.Tensor) -> None:
    """Assert exact 0-ULP bit-for-bit equality (preserving `-0.0` IEEE-754 sign bit)."""
    assert a.dtype == b.dtype and a.shape == b.shape and a.device == b.device
    int_dt = torch.int32 if a.dtype == torch.float32 else torch.int64
    assert torch.equal(a.contiguous().view(int_dt), b.contiguous().view(int_dt))


# ---------------------------------------------------------------------------
# 1. Static AST Hygiene Gate on Production Module
# ---------------------------------------------------------------------------


def test_ast_hygiene_zero_assert_cusolver_sync_fp16_scatter_scipy() -> None:
    src_path = Path(inspect.getfile(w6))
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    bare_asserts: list[int] = []
    forbidden_attrs: list[tuple[int, str]] = []
    forbidden_imports: list[tuple[int, str]] = []

    banned_attr_names = {
        "float16",
        "bfloat16",
        "half",
        "float8_e4m3fn",
        "float8_e5m2",
        "scatter_add_",
        "index_add_",
        "scatter_add",
        "index_add",
        "eigh",
        "svd",
        "svdvals",
        "solve",
        "qr",
        "cholesky",
        "eig",
        "pinv",
        "inv",
        "item",
        "tolist",
        "numpy",
        "cpu",
        "synchronize",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            bare_asserts.append(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("scipy"):
                    forbidden_imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith("scipy"):
                forbidden_imports.append((node.lineno, node.module))
        elif isinstance(node, ast.Attribute):
            if node.attr in banned_attr_names:
                forbidden_attrs.append((node.lineno, node.attr))

    assert bare_asserts == [], f"Bare asserts found in prod: {bare_asserts}"
    assert forbidden_imports == [], f"Forbidden scipy imports in prod: {forbidden_imports}"
    assert forbidden_attrs == [], f"Forbidden attrs in prod: {forbidden_attrs}"


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Parallel Round-Robin Cyclic Jacobi Eigensolver (0 cuSOLVER)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [4, 15, 32, 64, 128])
def test_parallel_jacobi_eigh_parity_and_zero_sync(d: int) -> None:
    gen = torch.Generator().manual_seed(1000 + d)
    m = torch.randn((d, d), generator=gen, dtype=torch.float64)
    a = (m @ m.T) / float(d) + 0.05 * torch.eye(d, dtype=torch.float64)

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        evals, evecs = parallel_jacobi_eigh_fp64(a, sweeps=10, sort_eigenvalues=True)
    assert aud.total_syncs == 0

    ev_ref, _ = torch.linalg.eigh(a)
    recon = evecs @ torch.diag(evals) @ evecs.T
    orth = evecs.T @ evecs - torch.eye(d, dtype=torch.float64)
    assert float((evals - ev_ref).abs().max().item()) < 1e-9
    assert float((recon - a).abs().max().item()) < 1e-8
    assert float(orth.abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# 3. [C1] PartitionedMHCBlockAttnRes6 (1.0x RAM up to D=10,240+, Interior Birkhoff)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_model", [256, 1024, 5128, 8192, 10240])
def test_partitioned_mhc_block_attn_res_scales_1x_activation_to_10240(d_model: int) -> None:
    cfg = PartitionedMHCBlockAttnResConfig6(d_model=d_model, n_lanes=4, enabled=True)
    mod = PartitionedMHCBlockAttnRes6(cfg)
    assert mod.d_lane == d_model // 4
    # Parameter count stays O(D * r_depth), strictly < 2.5M even at D=10,240 (NO D^2 = 105M!)
    total_params = sum(p.numel() for p in mod.parameters())
    assert total_params < 2_500_000, f"Unexpected param bloat at D={d_model}: {total_params}"

    gen = torch.Generator().manual_seed(42 + d_model)
    n = 16 if d_model >= 5128 else 32
    h = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)
    delta_h = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)
    h_prev0 = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)
    h_prev1 = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)
    v_zero = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        out, aux = mod(
            h,
            delta_h=delta_h,
            block_history=[h_prev0, h_prev1],
            v_zero=v_zero,
            return_aux=True,
        )
    assert aud.total_syncs == 0
    assert out.dtype == torch.float32
    assert out.shape == h.shape
    assert aux["activation_expansion_ratio"] == 1.0
    assert torch.isfinite(out).all()

    # Interior Birkhoff doubly-stochastic & sigma_2 >= 0.65 lock!
    p_mat = aux["birkhoff_matrix"]
    assert p_mat is not None
    assert float((p_mat.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float((p_mat.sum(dim=-2) - 1.0).abs().max().item()) < 1e-5
    assert float(p_mat.min().item()) >= -1e-6
    p_defl = p_mat.to(torch.float64) - 0.25
    svals = torch.linalg.svdvals(p_defl)
    assert float(svals[..., 0].min().item()) >= 0.6499

    # Live backward through mHC, Block-AttnRes depth history, and ResFormer V^(0)!
    loss = out.pow(2).mean()
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert h_prev0.grad is not None and float(h_prev0.grad.abs().max().item()) > 0.0
    assert v_zero.grad is not None and float(v_zero.grad.abs().max().item()) > 0.0
    assert mod.mhc_logits.grad is not None and torch.isfinite(mod.mhc_logits.grad).all()


def test_partitioned_mhc_off_0ulp_negative_zero_autocast_and_fm8_isolation() -> None:
    cfg_off = PartitionedMHCBlockAttnResConfig6(d_model=64, n_lanes=4, enabled=False)
    mod_off = PartitionedMHCBlockAttnRes6(cfg_off)
    h = torch.tensor(
        [[[-0.0] * 64, [1.25] * 64, [-2.5] * 64, [0.0] * 64]],
        dtype=torch.float32,
    )
    out_off = mod_off(h)
    _assert_bit_identical(out_off, h)

    # Strict BF16/FP16 rejection
    with pytest.raises(Wave6PrecisionError):
        mod_off(h.to(torch.bfloat16))
    with pytest.raises(Wave6PrecisionError):
        mod_off(h.to(torch.float16))

    # Ambient autocast(bfloat16) immunity & value residual mix_value_residual
    mod_on = PartitionedMHCBlockAttnRes6(
        PartitionedMHCBlockAttnResConfig6(d_model=64, enabled=True)
    )
    v_cur = torch.randn((1, 4, 8, 16), dtype=torch.float32)
    v_zero = torch.randn((1, 4, 8, 16), dtype=torch.float32)
    out_ref = mod_on(h)
    v_ref = mod_on.mix_value_residual(v_cur, v_zero)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac = mod_on(h)
        v_ac = mod_on.mix_value_residual(v_cur, v_zero)
    assert out_ac.dtype == torch.float32
    assert v_ac.dtype == torch.float32
    _assert_bit_identical(out_ac, out_ref)
    _assert_bit_identical(v_ac, v_ref)

    # Invalid / illegal FM-8 rows preserve exact -0.0 bit pattern!
    fm8 = torch.tensor([[17, 999, 22, 17]], dtype=torch.int64)
    vm = torch.tensor([[True, True, False, True]], dtype=torch.bool)
    out_m = mod_on(h, valid_mask=vm, fm8_partition_ids=fm8)
    _assert_bit_identical(out_m[0, 1], h[0, 1])  # illegal FM-8 code 999 untouched
    _assert_bit_identical(out_m[0, 2], h[0, 2])  # valid_mask=False untouched


# ---------------------------------------------------------------------------
# 4. [C1] SharedGeneratorSGJEPA6 (Shared Weights, 1/sqrt(dtau_h), Low-Rank Zero-Init)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_model", [32, 256, 1024, 5128, 10240])
def test_shared_generator_sg_jepa_velocity_scaling_and_zero_init_gate(d_model: int) -> None:
    cfg = SharedGeneratorSGJEPAConfig6(d_model=d_model, enabled=True)
    mod = SharedGeneratorSGJEPA6(cfg)
    assert mod.readout_rank == min(64, d_model)
    assert float(mod.readout_gamma.abs().max().item()) == 0.0

    gen = torch.Generator().manual_seed(77 + d_model)
    n = 12
    h_enc = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)
    z_tgt = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)

    # Exact 1/sqrt(dtau_h) velocity scaling identity: v_rate = v_unit / sqrt(dtau)
    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        z_next_1, v_rate_1, v_unit_1 = mod.predict_transition(h_enc, 1.0)
        z_next_21, v_rate_21, v_unit_21 = mod.predict_transition(h_enc, 21.0)
        pre = mod.forward_pretrain(h_enc, z_tgt, 5.0)
        roll = mod.rollout_horizons(h_enc, (1.0, 5.0, 21.0))
        readout = mod.forward_readout(h_enc, z_field=roll["field"])
    assert aud.total_syncs == 0

    assert float((v_rate_21 * math.sqrt(21.0) - v_unit_21).abs().max().item()) < 1e-5
    assert float(((z_next_21 - h_enc) - v_rate_21 * 21.0).abs().max().item()) < 1e-4
    assert float(((z_next_1 - h_enc) - v_unit_1).abs().max().item()) < 1e-5

    # Step-0 zero-init encoder-field readout gate: exact 0.0 delta at birth, live step-0 grad!
    assert float((readout - h_enc).abs().max().item()) == 0.0
    total_loss = pre["loss"] + readout.pow(2).mean()
    total_loss.backward()
    # EMA target strictly detached!
    assert z_tgt.grad is None
    # Shared generator params receive live gradient from BOTH pretrain & rollout!
    assert (
        mod.gen_in.weight.grad is not None
        and float(mod.gen_in.weight.grad.abs().max().item()) > 0.0
    )
    assert (
        mod.readout_gamma.grad is not None
        and float(mod.readout_gamma.grad.abs().max().item()) > 0.0
    )

    # Exact 0-ULP -0.0 OFF parity + ambient autocast(bfloat16) immunity
    h_neg0 = torch.full((1, 4, d_model), -0.0, dtype=torch.float32)
    out_off = mod.forward_readout(h_neg0, enabled=False)
    _assert_bit_identical(out_off, h_neg0)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac = mod.forward_readout(h_enc.detach(), z_field=roll["field"].detach())
    assert out_ac.dtype == torch.float32


# ---------------------------------------------------------------------------
# 5. [C2] DifferentiableFactorDualHead6 (Equation, FM-8 Isolation, N=15,300, Wave 3H HAR)
# ---------------------------------------------------------------------------


def test_differentiable_factor_dual_head_decomposition_fm8_and_scale() -> None:
    cfg = DifferentiableFactorDualHeadConfig6(d_model=256, n_horizons=1, enabled=True)
    head = DifferentiableFactorDualHead6(cfg)

    gen = torch.Generator().manual_seed(11)
    b, n = 1, 15_300
    h = torch.randn((b, n, 256), generator=gen, dtype=torch.float32, requires_grad=True)
    beta = torch.randn((b, n), generator=gen, dtype=torch.float32).clamp(-2.0, 2.0)
    mu_har = torch.randn((b, n), generator=gen, dtype=torch.float32) * 0.01
    codes = torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64)
    fm8 = codes[torch.randint(0, len(FM8_LEGAL_CODES), (b, n), generator=gen)]

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        comp = head(
            h,
            beta_causal=beta,
            mu_har=mu_har,
            fm8_partition_ids=fm8,
            return_components=True,
        )
    assert aud.total_syncs == 0
    assert isinstance(comp, dict)
    reconstructed = comp["beta_eff"] * comp["r_mkt"] + comp["r_idio"] + comp["mu_har_term"]
    assert float((comp["mu"] - reconstructed).abs().max().item()) < 1e-5
    comp["mu"].pow(2).mean().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # Exact 0-ULP FM-8 isolation: mutating partition 22 leaves partition 17 bit-identical!
    h_small = torch.randn((1, 64, 256), generator=gen, dtype=torch.float32)
    fm8_small = torch.tensor([[17] * 32 + [22] * 32], dtype=torch.int64)
    mu_a = head(h_small, fm8_partition_ids=fm8_small)
    h_mut = h_small.clone()
    h_mut[:, 32:, :] += 50.0
    mu_b = head(h_mut, fm8_partition_ids=fm8_small)
    _assert_bit_identical(mu_a[:, :32], mu_b[:, :32])

    # D = 10,240 high-width check
    head_big = DifferentiableFactorDualHead6(DifferentiableFactorDualHeadConfig6(d_model=10240))
    h_big = torch.randn((1, 32, 10240), generator=gen, dtype=torch.float32)
    mu_big = head_big(h_big)
    assert mu_big.shape == (1, 32) and torch.isfinite(mu_big).all()

    # 0-ULP -0.0 OFF parity
    fb = torch.full((1, 64), -0.0, dtype=torch.float32)
    _assert_bit_identical(head(h_small, fallback_mu=fb, enabled=False), fb)


def test_differentiable_factor_dual_head_wave3h_har_both_protocol_modes() -> None:
    rng = np.random.default_rng(123)
    n_tr = 120
    x_har = rng.normal(size=(n_tr, 3))
    x_ext = rng.normal(size=(n_tr, 4))
    y = (
        0.25 * x_har[:, 0]
        - 0.10 * x_har[:, 1]
        + 0.05 * np.tanh(x_ext[:, 0])
        + rng.normal(scale=0.05, size=n_tr)
    )

    # 1) mode_a_reserve_sealed: accepts <= TRAIN_END (excl. 2006-2009 GFC), rejects GFC & EVAL!
    head_a = DifferentiableFactorDualHead6(
        DifferentiableFactorDualHeadConfig6(d_model=32, protocol_mode=PROTOCOL_MODE_RESERVE_SEALED)
    )
    orig_a = np.linspace(15000, 17000, n_tr, dtype=np.int64)
    mat_a = orig_a + 5
    res_a = head_a.fit_causal_har_offset(
        x_har, x_ext, y, origin_days=orig_a, mat_days=mat_a, cur_day=17149
    )
    assert res_a.n_train == n_tr
    mu_tot, _, _ = head_a.predict_causal_har_offset(x_har[:8], x_ext[:8])
    assert mu_tot.shape == (8,) and np.all(np.isfinite(mu_tot))

    # GFC Reserve [13149..14609] strictly sealed in mode_a_reserve_sealed!
    orig_gfc = np.linspace(13200, 14500, n_tr, dtype=np.int64)
    mat_gfc = orig_gfc + 5
    with pytest.raises(Wave3HDataSealError):
        head_a.fit_causal_har_offset(
            x_har, x_ext, y, origin_days=orig_gfc, mat_days=mat_gfc, cur_day=17149
        )

    with pytest.raises(Wave3HDataSealError):
        head_a.fit_causal_har_offset(
            x_har,
            x_ext,
            y,
            origin_days=np.full(n_tr, DEV_END_EPOCH_DAY + 100, dtype=np.int64),
            mat_days=np.full(n_tr, DEV_END_EPOCH_DAY + 105, dtype=np.int64),
            cur_day=DEV_END_EPOCH_DAY + 110,
        )

    # 2) continuous_expanding: unseals 2006-2009 GFC, still seals EVAL > 18627 & Mode-B >= 19723!
    head_c = DifferentiableFactorDualHead6(
        DifferentiableFactorDualHeadConfig6(
            d_model=32, protocol_mode=PROTOCOL_MODE_CONTINUOUS_EXPANDING
        )
    )
    res_c = head_c.fit_causal_har_offset(
        x_har, x_ext, y, origin_days=orig_gfc, mat_days=mat_gfc, cur_day=17149
    )
    assert res_c.n_train == n_tr
    with pytest.raises(Wave3HDataSealError):
        head_c.fit_causal_har_offset(
            x_har,
            x_ext,
            y,
            origin_days=np.full(n_tr, MODE_B_MIN_EPOCH_DAY, dtype=np.int64),
            mat_days=np.full(n_tr, MODE_B_MIN_EPOCH_DAY + 5, dtype=np.int64),
            cur_day=MODE_B_MIN_EPOCH_DAY + 10,
        )


# ---------------------------------------------------------------------------
# 6. [C2] StudentTMixtureCRPSLoss6 (Exact CRPS, h_in.detach(), [0.167, 6.0] Cap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nu", STUDENT_T_NUS)
def test_student_t_crps_exact_match_vs_scipy_quadrature(nu: float) -> None:
    ys = torch.tensor([-3.7, -0.5, 0.2, 1.9, 6.4], dtype=torch.float64)
    mus = torch.tensor([0.1, -0.2, 0.2, 0.5, -0.3], dtype=torch.float64)
    scales = torch.tensor([0.7, 1.3, 0.4, 2.2, 1.5], dtype=torch.float64)

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        crps_elem = exact_student_t_crps_elementary_fp64(ys, mus, scales, nu)
    assert aud.total_syncs == 0

    for i in range(ys.numel()):
        yi = float(ys[i].item())
        mui = float(mus[i].item())
        si = float(scales[i].item())

        def _cdf(x: float, _mu: float = mui, _s: float = si) -> float:
            z = (x - _mu) / _s
            return float(stats.norm.cdf(z) if math.isinf(nu) else stats.t.cdf(z, df=nu))

        left, _ = integrate.quad(lambda x: _cdf(x) ** 2, -np.inf, yi, epsabs=1e-11, epsrel=1e-11)
        right, _ = integrate.quad(
            lambda x: (_cdf(x) - 1.0) ** 2, yi, np.inf, epsabs=1e-11, epsrel=1e-11
        )
        ref = left + right
        assert abs(float(crps_elem[i].item()) - ref) < 1e-10


@pytest.mark.parametrize("param_mode", ["unit_variance", "raw_scale"])
def test_student_t_mixture_crps_exact_match_quadrature_and_gradcheck(param_mode: str) -> None:
    w = torch.tensor([0.21, 0.34, 0.26, 0.19], dtype=torch.float64)
    mu = torch.tensor(0.17, dtype=torch.float64, requires_grad=True)
    sigma = torch.tensor(1.35, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(-1.12, dtype=torch.float64)

    val = exact_student_t_mixture_crps_fp64(y, mu, sigma, w, parameterization=param_mode)

    def _f_mix(x: float) -> float:
        tot = 0.0
        for wk, nk in zip(w.tolist(), STUDENT_T_NUS, strict=True):
            alpha = (
                1.0 if (param_mode == "raw_scale" or math.isinf(nk)) else math.sqrt((nk - 2.0) / nk)
            )
            zx = (x - float(mu.item())) / (float(sigma.item()) * alpha)
            tot += wk * (
                float(stats.norm.cdf(zx)) if math.isinf(nk) else float(stats.t.cdf(zx, df=nk))
            )
        return tot

    left, _ = integrate.quad(
        lambda x: _f_mix(x) ** 2, -np.inf, float(y.item()), epsabs=1e-11, epsrel=1e-11
    )
    right, _ = integrate.quad(
        lambda x: (_f_mix(x) - 1.0) ** 2, float(y.item()), np.inf, epsabs=1e-11, epsrel=1e-11
    )
    assert abs(float(val.item()) - (left + right)) < 1e-10

    # Full FP64 gradcheck through (mu, sigma, weights)
    w_leaf = torch.tensor([0.2, 0.3, 0.25, 0.25], dtype=torch.float64, requires_grad=True)

    def _fn(m_t: torch.Tensor, s_t: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
        return exact_student_t_mixture_crps_fp64(y, m_t, s_t, w_t, parameterization=param_mode)

    assert torch.autograd.gradcheck(_fn, (mu, sigma, w_leaf), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_student_t_crps_mandatory_trunk_detach_and_vol_mult_cap() -> None:
    cfg = StudentTMixtureCRPSConfig6(d_model=128, n_horizons=1, enabled=True)
    loss_fn = StudentTMixtureCRPSLoss6(cfg)

    gen = torch.Generator().manual_seed(99)
    h_in = torch.randn((2, 32, 128), generator=gen, dtype=torch.float32, requires_grad=True)
    mu_indep = torch.randn((2, 32), generator=gen, dtype=torch.float32, requires_grad=True)
    y = torch.randn((2, 32), generator=gen, dtype=torch.float32)
    base_sig = torch.full((2, 32), 0.02, dtype=torch.float32)

    # 1) Step-0 mult == 1.0 exact centering
    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        aux = loss_fn(h_in, mu_indep, y, baseline_sigma=base_sig, return_aux=True)
    assert aud.total_syncs == 0
    assert isinstance(aux, dict)
    assert float((aux["vol_mult"] - 1.0).abs().max().item()) < 1e-6

    # 2) MANDATORY h_in.detach() (#1976 [T5-03a]): ZERO trunk variance hijack!
    aux["loss"].backward()
    assert h_in.grad is None, f"Trunk variance hijack detected! h_in.grad={h_in.grad}"
    assert mu_indep.grad is not None and float(mu_indep.grad.abs().max().item()) > 0.0
    assert loss_fn.log_mult_head.weight.grad is not None
    assert float(loss_fn.log_mult_head.weight.grad.abs().max().item()) > 0.0
    assert loss_fn.tail_logits_head.weight.grad is not None
    assert float(loss_fn.tail_logits_head.weight.grad.abs().max().item()) > 0.0

    # 3) [0.167, 6.0] Volatility Multiplier Cap (#1984): extreme +/-500 logits stay bounded
    with torch.no_grad():
        loss_fn.log_mult_head.bias.fill_(500.0)
    _, mult_hi, _ = loss_fn.predict_scale_and_weights(h_in, baseline_sigma=base_sig)
    assert 5.9 <= float(mult_hi.min().item()) <= 6.000001
    assert float(mult_hi.max().item()) <= 6.000001

    with torch.no_grad():
        loss_fn.log_mult_head.bias.fill_(-500.0)
    _, mult_lo, _ = loss_fn.predict_scale_and_weights(h_in, baseline_sigma=base_sig)
    assert 0.166999 <= float(mult_lo.min().item()) <= 0.175

    # 4) 0-ULP OFF & ambient autocast(bfloat16) immunity
    assert float(loss_fn(h_in, mu_indep, y, enabled=False).item()) == 0.0
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_ac = loss_fn(h_in.detach(), mu_indep.detach(), y, baseline_sigma=base_sig)
    assert l_ac.dtype == torch.float32


# ---------------------------------------------------------------------------
# 7. [C2] OutlierProofRankICLoss6 (50-sigma Immunity, FM-8 Isolation, N=15,300)
# ---------------------------------------------------------------------------


def test_outlier_proof_rank_ic_50sigma_gradient_immunity_and_scale() -> None:
    loss_fn = OutlierProofRankICLoss6(OutlierProofRankICConfig6(enabled=True))
    gen = torch.Generator().manual_seed(314)
    n = 128
    y_rank = torch.linspace(-1.0, 1.0, n, dtype=torch.float64).unsqueeze(0)
    # Realistic signal predictor (IC ~ 0.85) so outlier corruption hits both norm AND direction
    mu_clean = (y_rank + 0.40 * torch.randn((1, n), generator=gen, dtype=torch.float64)).detach()
    mu_clean.requires_grad_(True)

    # Clean bulk gradient
    loss_clean = loss_fn(mu_clean, y_rank)
    g_clean = torch.autograd.grad(loss_clean, mu_clean)[0][0, 1:]

    # Inject catastrophic +50 sigma outlier at index 0 (opposite sign to y_rank[0] = -1.0)!
    mu_out = mu_clean.detach().clone()
    mu_out[0, 0] = 50.0
    mu_out.requires_grad_(True)
    loss_out = loss_fn(mu_out, y_rank)
    g_out_full = torch.autograd.grad(loss_out, mu_out)[0][0]
    g_out_bulk = g_out_full[1:]

    # OutlierProofRankIC preserves bulk gradient direction & norm while suppressing outlier grad!
    cos_ours = float(
        torch.nn.functional.cosine_similarity(g_clean.unsqueeze(0), g_out_bulk.unsqueeze(0)).item()
    )
    norm_ratio_ours = float((g_out_bulk.norm() / g_clean.norm()).item())
    assert cos_ours > 0.90, f"Bulk gradient corrupted under 50-sigma outlier: cos={cos_ours}"
    assert 0.75 <= norm_ratio_ours <= 1.25, f"Bulk norm ratio shifted: {norm_ratio_ours}"
    assert float(g_out_full[0].abs().item()) < 1e-8

    # Contrast against raw Pearson collapse under the EXACT same 50-sigma outlier!
    def _raw_pearson_loss(m: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        mx = m - m.mean(dim=-1, keepdim=True)
        ry = r - r.mean(dim=-1, keepdim=True)
        return 1.0 - (mx * ry).sum() / torch.sqrt(
            (mx.pow(2).sum() + 1e-12) * (ry.pow(2).sum() + 1e-12)
        )

    mu_raw_c = mu_clean.detach().clone().requires_grad_(True)
    g_raw_c = torch.autograd.grad(_raw_pearson_loss(mu_raw_c, y_rank), mu_raw_c)[0][0, 1:]
    mu_raw_o = mu_clean.detach().clone()
    mu_raw_o[0, 0] = 50.0
    mu_raw_o.requires_grad_(True)
    g_raw_o = torch.autograd.grad(_raw_pearson_loss(mu_raw_o, y_rank), mu_raw_o)[0][0, 1:]
    cos_raw = float(
        torch.nn.functional.cosine_similarity(g_raw_c.unsqueeze(0), g_raw_o.unsqueeze(0)).item()
    )
    norm_ratio_raw = float((g_raw_o.norm() / g_raw_c.norm()).item())
    # Raw Pearson collapses severely in direction AND/OR norm (> 4x vanishing!)
    assert cos_raw < 0.65 or norm_ratio_raw < 0.35, (
        f"Expected raw Pearson collapse, got cos_raw={cos_raw}, norm_ratio_raw={norm_ratio_raw}"
    )
    assert cos_ours > cos_raw + 0.25

    # Constant mu produces finite 0.0 gradient (ZERO NaN!)
    mu_const = torch.full((1, 32), 0.123, dtype=torch.float32, requires_grad=True)
    ry_32 = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32).unsqueeze(0)
    loss_const = loss_fn(mu_const, ry_32)
    g_const = torch.autograd.grad(loss_const, mu_const)[0]
    assert torch.isfinite(loss_const).all() and torch.isfinite(g_const).all()

    # Full-universe N=15,300 with 9 FM-8 partitions & ZERO host syncs!
    n_big = 15_300
    mu_big = torch.randn((1, n_big), generator=gen, dtype=torch.float32, requires_grad=True)
    ry_big = torch.randn((1, n_big), generator=gen, dtype=torch.float32)
    codes = torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64)
    fm8_big = codes[torch.randint(0, len(FM8_LEGAL_CODES), (1, n_big), generator=gen)]
    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        res_big = loss_fn(mu_big, ry_big, fm8_partition_ids=fm8_big, return_aux=True)
    assert aud.total_syncs == 0
    assert isinstance(res_big, dict) and torch.isfinite(res_big["loss"]).all()

    # Exact 0-ULP FM-8 isolation + 0-ULP OFF + ambient autocast(bfloat16) immunity
    fm8_iso = torch.tensor([[17] * 16 + [22] * 16], dtype=torch.int64)
    vm_iso = torch.tensor([[True] * 16 + [False] * 16], dtype=torch.bool)
    mu_iso = torch.randn((1, 32), generator=gen, dtype=torch.float32)
    l_a = loss_fn(mu_iso, ry_32, valid_mask=vm_iso, fm8_partition_ids=fm8_iso)
    mu_iso2 = mu_iso.clone()
    mu_iso2[:, 16:] = 1e5
    l_b = loss_fn(mu_iso2, ry_32, valid_mask=vm_iso, fm8_partition_ids=fm8_iso)
    _assert_bit_identical(l_a, l_b)
    assert float(loss_fn(mu_iso, ry_32, enabled=False).item()) == 0.0
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_ac = loss_fn(mu_iso, ry_32)
    assert l_ac.dtype == torch.float32


# ---------------------------------------------------------------------------
# 8. [C2] ZeroCollapseFortressMonitor6 (S1..S10, 0 Syncs) & CALPAVDtACIComposer6
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_model", [256, 10240])
def test_zero_collapse_fortress_monitor_all_10_surfaces_zero_sync(d_model: int) -> None:
    mon = ZeroCollapseFortressMonitor6(ZeroCollapseFortressConfig6(d_model=d_model))
    gen = torch.Generator().manual_seed(55 + d_model)
    n = 48
    h_repr = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32)
    h_mid = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32)
    h_out = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32)
    # Healthy Interior Birkhoff matrix (0.65 * I + 0.35 * (1/4)) -> sigma_2 = 0.65
    mhc_mat = 0.70 * torch.eye(4, dtype=torch.float32) + 0.30 * 0.25
    moe_probs = torch.softmax(
        torch.randn((1, n, 8), generator=gen, dtype=torch.float32) * 0.2, dim=-1
    )
    tabm_preds = torch.randn((1, n, 7), generator=gen, dtype=torch.float32) * 0.05
    mem_state = torch.randn((1, 16, 64), generator=gen, dtype=torch.float32)
    sigma_pred = torch.full((1, n), 0.02, dtype=torch.float32)
    swiglu_acts = torch.randn((1, n, 64), generator=gen, dtype=torch.float32)
    rl_w = torch.randn((1, n), generator=gen, dtype=torch.float32) * (1.0 / n)
    rl_p = torch.softmax(torch.randn((1, n, 5), generator=gen, dtype=torch.float32) * 0.2, dim=-1)

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        tel = mon(
            h_repr=h_repr,
            mhc_matrix=mhc_mat,
            h_mid=h_mid,
            h_out=h_out,
            moe_probs=moe_probs,
            tabm_preds=tabm_preds,
            memory_state=mem_state,
            sigma_pred=sigma_pred,
            swiglu_acts=swiglu_acts,
            rl_weights=rl_w,
            rl_action_probs=rl_p,
        )
    assert aud.total_syncs == 0
    expected_keys = {
        "s1_erank",
        "s1_erank_ratio",
        "s1_srank",
        "s2_mhc_sigma2_min",
        "s3_depth_banach_ratio",
        "s4_moe_load_entropy_ratio",
        "s5_tabm_spread",
        "s6_memory_rms",
        "s7_var_floor_hit_rate",
        "s8_swiglu_dormant_ratio",
        "s9_all_finite",
        "s10_rl_gross_exposure",
        "s10_rl_policy_entropy_ratio",
        "fortress_alert_count",
        "fortress_healthy",
    }
    assert expected_keys.issubset(tel.keys())
    assert all(isinstance(v, torch.Tensor) and v.ndim == 0 for v in tel.values())
    assert float(tel["fortress_alert_count"].item()) == 0.0
    assert float(tel["fortress_healthy"].item()) == 1.0
    assert float(tel["s2_mhc_sigma2_min"].item()) >= 0.699
    assert float(tel["s9_all_finite"].item()) == 1.0

    # Collapse injection: rank-1 h_repr + collapsed Birkhoff (all 0.25 -> sigma_2 = 0) + NaN
    h_col = h_repr[:, :1, :].expand_as(h_repr).clone()
    h_col[0, 0, 0] = float("nan")
    mhc_col = torch.full((4, 4), 0.25, dtype=torch.float32)
    tel_bad = mon(h_repr=h_col, mhc_matrix=mhc_col)
    assert float(tel_bad["s2_mhc_sigma2_min"].item()) < 1e-5
    assert float(tel_bad["s9_all_finite"].item()) == 0.0
    assert float(tel_bad["fortress_alert_count"].item()) >= 2.0
    assert float(tel_bad["fortress_healthy"].item()) == 0.0


@pytest.mark.parametrize(
    "protocol_mode,cal_start,cal_cutoff,eval_day",
    [
        (PROTOCOL_MODE_RESERVE_SEALED, 17200, CAL_END_EPOCH_DAY, CAL_END_EPOCH_DAY + 20),
        # continuous_expanding unseals 2006-2009 GFC [13149..14609] while sealing EVAL/Mode-B
        (PROTOCOL_MODE_CONTINUOUS_EXPANDING, 13300, 14500, 14520),
    ],
)
def test_cal_pav_dtaci_composer_both_protocol_modes_and_seals(
    protocol_mode: str, cal_start: int, cal_cutoff: int, eval_day: int
) -> None:
    rng = np.random.default_rng(42)
    n_cal = 240
    raw_scores = rng.normal(size=n_cal)
    true_p = 1.0 / (1.0 + np.exp(-1.8 * raw_scores))
    y_cal = np.where(rng.uniform(size=n_cal) < true_p, 0.02, -0.02) + rng.normal(
        scale=0.005, size=n_cal
    )
    mu_cal = 0.015 * np.tanh(raw_scores)
    sig_cal = np.full(n_cal, 0.02, dtype=np.float64)
    orig_cal = np.linspace(cal_start, cal_cutoff - 10, n_cal, dtype=np.int64)
    mat_cal = orig_cal + 5
    fm8_cal = np.where(np.arange(n_cal) % 2 == 0, 17, 22).astype(np.int64)

    cfg = CALPAVDtACIConfig6(
        enabled=True,
        protocol_mode=protocol_mode,
        cal_cutoff_day=cal_cutoff,
        eval_min_day=eval_day,
    )
    comp = CALPAVDtACIComposer6(cfg)
    fit_info = comp.fit_calibration(
        raw_scores, y_cal, mu_cal, sig_cal, orig_cal, mat_cal, fm8_partition_ids=fm8_cal
    )
    assert fit_info["enabled"] is True
    assert fit_info["partitions_fitted"] == 2
    assert 0.0 < fit_info["global_tau_star"] < 1.0

    # Strict PAV monotonicity on sorted scores within each FM-8 partition!
    grid = np.linspace(-3.0, 3.0, 40, dtype=np.float64)
    mu_day = 0.01 * grid
    sig_day = np.full(40, 0.02, dtype=np.float64)
    fm8_day = np.full(40, 17, dtype=np.int64)
    y_future = np.where(grid > 0.0, 0.015, -0.015)

    out1 = comp.predict_and_update(
        eval_day,
        grid,
        mu_day,
        sig_day,
        y_day_for_future_maturation=y_future,
        mat_day=eval_day + 5,
        fm8_partition_ids=fm8_day,
    )
    probs = out1["prob_cal"]
    assert np.all(np.diff(probs) >= -1e-12), "PAV isotonic calibration violated monotonicity!"
    assert "lower_dtaci" in out1 and "upper_dtaci" in out1 and "lower_crc" in out1
    assert np.all(out1["lower_dtaci"] <= out1["upper_dtaci"])

    # Trigger delayed maturation on eval_day + 10
    out2 = comp.predict_and_update(
        eval_day + 10,
        grid,
        mu_day,
        sig_day,
        fm8_partition_ids=fm8_day,
    )
    assert np.all(np.isfinite(out2["lower_dtaci"])) and np.all(np.isfinite(out2["upper_dtaci"]))

    # Honest F1 scorecard via live Wave 3H certifier
    sc = comp.evaluate_honest_scorecard(y_future, mu_day, probs, sig_day)
    assert "f1" in sc and np.isfinite(sc["f1"])

    # Mode-B & EVAL seals strictly enforced in BOTH protocol modes!
    with pytest.raises(Wave3HSealError):
        comp.fit_calibration(
            raw_scores,
            y_cal,
            mu_cal,
            sig_cal,
            np.full(n_cal, MODE_B_MIN_EPOCH_DAY, dtype=np.int64),
            np.full(n_cal, MODE_B_MIN_EPOCH_DAY + 5, dtype=np.int64),
        )
    with pytest.raises(Wave3HSealError):
        comp.fit_calibration(
            raw_scores,
            y_cal,
            mu_cal,
            sig_cal,
            np.full(n_cal, DEV_END_EPOCH_DAY + 10, dtype=np.int64),
            np.full(n_cal, DEV_END_EPOCH_DAY + 15, dtype=np.int64),
        )
    if protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
        with pytest.raises(Wave3HSealError):
            comp.fit_calibration(
                raw_scores,
                y_cal,
                mu_cal,
                sig_cal,
                np.full(n_cal, 13500, dtype=np.int64),
                np.full(n_cal, 13505, dtype=np.int64),
            )

    # 0-ULP -0.0 OFF passthrough
    comp_off = CALPAVDtACIComposer6(CALPAVDtACIConfig6(enabled=False))
    raw_neg0 = np.array([-0.0, 0.25, 0.75], dtype=np.float64)
    out_off = comp_off.predict_and_update(eval_day, raw_neg0, np.zeros(3), np.ones(3))
    assert np.array_equal(out_off["prob_cal"].view(np.int64), raw_neg0.view(np.int64))


# ---------------------------------------------------------------------------
# 9. [C3] Optional CAL-Gated Toggles (ALL Default OFF -> 0-ULP!)
# ---------------------------------------------------------------------------


def test_c3_null_subtracted_readout_fishr_zero_calm_blowup_and_vram_budget() -> None:
    # Default enabled=False -> exact 0-ULP zero
    mod_default = NullSubtractedReadoutFishr6(NullSubtractedReadoutFishrConfig6(d_readout=10240))
    assert mod_default.config.enabled is False
    assert mod_default.fishr_state_bytes <= 16_384  # Strictly < 16 KiB even at D=10,240!

    gen = torch.Generator().manual_seed(2026)
    n_env = 64
    # Env 0 = Calm (sigma = 0.005), Env 1 = GFC (sigma = 0.05 -> 100x variance ratio!)
    # Construct identical true R^2 = 0.04 in BOTH environments!
    z0 = torch.randn(n_env, generator=gen, dtype=torch.float64)
    z0 = (z0 - z0.mean()) / z0.std(unbiased=False)
    e0 = torch.randn(n_env, generator=gen, dtype=torch.float64)
    e0 = e0 - (e0 @ z0) / (z0 @ z0) * z0
    e0 = (e0 - e0.mean()) / e0.std(unbiased=False)

    z1 = torch.randn(n_env, generator=gen, dtype=torch.float64)
    z1 = (z1 - z1.mean()) / z1.std(unbiased=False)
    e1 = torch.randn(n_env, generator=gen, dtype=torch.float64)
    e1 = e1 - (e1 @ z1) / (z1 @ z1) * z1
    e1 = (e1 - e1.mean()) / e1.std(unbiased=False)

    r2_target = 0.04
    s_sig = math.sqrt(r2_target)
    s_noi = math.sqrt(1.0 - r2_target)
    sig_calm, sig_gfc = 0.005, 0.05
    y_calm = sig_calm * (s_sig * z0 + s_noi * e0)
    y_gfc = sig_gfc * (s_sig * z1 + s_noi * e1)
    # Optimal oracle predictions achieving exact R^2 = 0.04 in both calm and GFC!
    yhat_calm = sig_calm * s_sig * z0
    yhat_gfc = sig_gfc * s_sig * z1

    y_all = torch.cat([y_calm, y_gfc], dim=0)
    yhat_all = torch.cat([yhat_calm, yhat_gfc], dim=0).clone().requires_grad_(True)
    env_ids = torch.cat(
        [torch.zeros(n_env, dtype=torch.int64), torch.ones(n_env, dtype=torch.int64)]
    )
    h_read = torch.randn((2 * n_env, 10240), generator=gen, dtype=torch.float64, requires_grad=True)

    # Default OFF returns exact 0.0
    assert float(mod_default(yhat_all, y_all, env_ids, h_readout=h_read).item()) == 0.0

    # Enabled: null-subtracted excess-risk variance across calm vs GFC is EXACT ~0.0!
    mod_on = NullSubtractedReadoutFishr6(
        NullSubtractedReadoutFishrConfig6(
            d_readout=10240,
            enabled=True,
            lambda_excess_var=1.0,
            lambda_fishr=0.1,
            normalize_by_null_risk=True,
        )
    )
    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        aux = mod_on(yhat_all, y_all, env_ids, h_readout=h_read, return_aux=True)
    assert aud.total_syncs == 0
    assert isinstance(aux, dict)
    assert float(aux["excess_var_penalty"].item()) < 1e-10

    # Compare against raw V-REx (which blows up due to 100x calm-vs-GFC variance mismatch!)
    r_calm = (yhat_calm - y_calm).pow(2).mean()
    r_gfc = (yhat_gfc - y_gfc).pow(2).mean()
    raw_vrex = 0.25 * (r_gfc - r_calm).pow(2)
    assert float(raw_vrex.item()) > 1e-6  # Massive heteroscedastic bias in raw V-REx!

    # Live gradients through Fishr term into both y_pred and h_readout!
    aux["loss"].backward()
    assert yhat_all.grad is not None and torch.isfinite(yhat_all.grad).all()
    assert h_read.grad is not None and torch.isfinite(h_read.grad).all()


def test_c3_polar_rd_vol_rnc_noise_band_veto_fm8_and_scale() -> None:
    mod_def = Stage15PolarRDVolRnC6()
    assert mod_def.config.enabled is False

    gen = torch.Generator().manual_seed(515)
    emb = torch.randn((1, 40, 64), generator=gen, dtype=torch.float32, requires_grad=True)
    # First 16 rows strictly inside noise band |z| < 0.35; last 24 rows strong signal |z| >= 0.8
    z_ret = torch.cat(
        [
            torch.linspace(-0.34, 0.34, 16, dtype=torch.float32),
            torch.linspace(-2.5, -0.8, 12, dtype=torch.float32),
            torch.linspace(0.8, 2.5, 12, dtype=torch.float32),
        ]
    ).unsqueeze(0)
    rv = torch.randn((1, 40), generator=gen, dtype=torch.float32)
    fm8 = torch.tensor([[17] * 40], dtype=torch.int64)

    # Default OFF -> exact 0.0
    assert float(mod_def(emb, z_ret, regime_vol_z=rv, fm8_partition_ids=fm8).item()) == 0.0

    # Enabled: |z| < 0.35 rows get EXACT 0.0 gradient!
    mod_on = Stage15PolarRDVolRnC6(Stage15PolarRDVolRnCConfig6(enabled=True, noise_band_z=0.35))
    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        aux = mod_on(emb, z_ret, regime_vol_z=rv, fm8_partition_ids=fm8, return_aux=True)
    assert aud.total_syncs == 0
    assert isinstance(aux, dict)
    assert abs(float(aux["signal_fraction"].item()) - 24.0 / 40.0) < 1e-6
    aux["loss"].backward()
    assert emb.grad is not None
    assert float(emb.grad[0, :16].abs().max().item()) == 0.0, "Noise-band veto leaked gradient!"
    assert float(emb.grad[0, 16:].abs().max().item()) > 0.0

    # Full-universe N=15,300 strided OOM-safe execution with ZERO host syncs!
    emb_big = torch.randn((1, 15_300, 32), generator=gen, dtype=torch.float32)
    z_big = torch.randn((1, 15_300), generator=gen, dtype=torch.float32)
    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud_big:
        l_big = mod_on(emb_big, z_big)
    assert aud_big.total_syncs == 0
    assert torch.isfinite(l_big).all()


def test_c3_soft_rmt_rie_projector_bulk_floor_bypass_no_grad_and_d10240() -> None:
    # 1) Fail-closed rejection of MP-Bulk Zero-Barrier (psi_bulk < 0.25 FORBIDDEN per #1982!)
    with pytest.raises(Wave6ContractError):
        SoftRMTRIEConfig6(d_model=64, enabled=True, psi_bulk=0.0)
    with pytest.raises(Wave6ContractError):
        SoftRMTRIEConfig6(d_model=64, enabled=True, psi_bulk=0.24)
    with pytest.raises(Wave6ContractError):
        SoftRMTRIEConfig6(d_model=64, enabled=True, psi_bulk=0.55)

    # 2) Default enabled=False -> exact 0-ULP -0.0 bit-identical passthrough
    mod_def = SoftRMTRIEProjector6(SoftRMTRIEConfig6(d_model=64))
    assert mod_def.config.enabled is False
    x_neg0 = torch.full((1, 48, 64), -0.0, dtype=torch.float32)
    _assert_bit_identical(mod_def(x_neg0), x_neg0)

    # 3) Mixed batch: FM-8 17 has N=48 (>= 32, filtered) & 22 has N=20 (< 32, 0-ULP bypass!)
    mod_on = SoftRMTRIEProjector6(
        SoftRMTRIEConfig6(d_model=64, enabled=True, psi_bulk=0.35, min_samples_bypass=32)
    )
    gen = torch.Generator().manual_seed(808)
    x_mix = torch.randn((1, 68, 64), generator=gen, dtype=torch.float32)
    x_mix[0, 48:, :] = -0.0  # put exact -0.0 in N_p=20 (< 32) partition!
    x_mix.requires_grad_(True)
    fm8_mix = torch.tensor([[17] * 48 + [22] * 20], dtype=torch.int64)

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        out_mix, aux = mod_on(x_mix, fm8_partition_ids=fm8_mix, update_ema=True, return_aux=True)
    assert aud.total_syncs == 0
    # Code 22 (N=20 < 32): exact 0-ULP -0.0 bit-identical bypass!
    _assert_bit_identical(out_mix[0, 48:].detach(), x_mix[0, 48:].detach())
    # Code 17 (N=48 >= 32): actively filtered with positive bulk floor >= 0.35!
    assert float((out_mix[0, :48] - x_mix[0, :48]).abs().max().item()) > 1e-4
    assert float(aux["projector_min_diag"].item()) >= 0.349
    # Verify cached projector for code 17 (slot 0) is strictly PSD with min_eval >= psi_bulk = 0.35!
    p17 = mod_on.cached_projectors[0]
    ev17, _ = parallel_jacobi_eigh_fp64(p17, sweeps=10)
    assert float(ev17.min().item()) >= 0.3499
    assert float(ev17.max().item()) <= 1.0001
    # Clean linear backward (projector built strictly under torch.no_grad())!
    out_mix.pow(2).mean().backward()
    assert x_mix.grad is not None and torch.isfinite(x_mix.grad).all()

    # 4) High-D scaling: D = 10,240 -> subspace d_rmt = 128, orthogonal complement preserved!
    mod_10k = SoftRMTRIEProjector6(
        SoftRMTRIEConfig6(d_model=10240, enabled=True, d_rmt_max=128, psi_bulk=0.35)
    )
    assert mod_10k.d_rmt == 128
    x_10k = torch.randn((1, 48, 10240), generator=gen, dtype=torch.float32)
    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud_10k:
        out_10k = mod_10k(x_10k, update_ema=True)
    assert aud_10k.total_syncs == 0
    assert out_10k.shape == x_10k.shape and torch.isfinite(out_10k).all()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_10k_ac = mod_10k(x_10k, update_ema=False)
    assert out_10k_ac.dtype == torch.float32


# ---------------------------------------------------------------------------
# 10. Unified Wave6UnifiedCoreBundle End-to-End Integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_model", [256, 1024, 5128])
def test_wave6_unified_core_bundle_end_to_end_zero_sync(d_model: int) -> None:
    cfg = Wave6UnifiedCoreBundleConfig(d_model=d_model)
    bundle = Wave6UnifiedCoreBundle(cfg)
    # All [C3] optional modules default strictly OFF!
    assert bundle.null_readout_fishr.config.enabled is False
    assert bundle.polar_rd_vol_rnc.config.enabled is False
    assert bundle.soft_rmt_rie.config.enabled is False

    gen = torch.Generator().manual_seed(909 + d_model)
    n = 32
    h = torch.randn((1, n, d_model), generator=gen, dtype=torch.float32, requires_grad=True)
    y = torch.randn((1, n), generator=gen, dtype=torch.float32) * 0.02
    cs_rank_y = torch.linspace(-1.0, 1.0, n, dtype=torch.float32).unsqueeze(0)
    env_ids = torch.zeros((1, n), dtype=torch.int64)
    fm8 = torch.tensor([[17] * 16 + [22] * 16], dtype=torch.int64)

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        h_core, core_aux = bundle.mhc_attn_res(h, fm8_partition_ids=fm8, return_aux=True)
        h_jepa = bundle.sg_jepa.forward_readout(h_core, fm8_partition_ids=fm8)
        h_filt = bundle.soft_rmt_rie(h_jepa, fm8_partition_ids=fm8)
        mu = bundle.factor_dual_head(h_filt, fm8_partition_ids=fm8)
        crps_aux = bundle.student_t_crps(h_filt, mu, y, fm8_partition_ids=fm8, return_aux=True)
        ric = bundle.outlier_rank_ic(mu, cs_rank_y, fm8_partition_ids=fm8)
        fishr = bundle.null_readout_fishr(mu, y, env_ids, h_readout=h_filt)
        rnc = bundle.polar_rd_vol_rnc(h_filt, y / 0.02, fm8_partition_ids=fm8)
        tel = bundle.fortress_monitor(
            h_repr=h_filt,
            mhc_matrix=core_aux["birkhoff_matrix"],
            h_mid=h,
            h_out=h_filt,
            sigma_pred=crps_aux["sigma"],
            fm8_partition_ids=fm8,
        )
    assert aud.total_syncs == 0
    _assert_bit_identical(h_filt.detach(), h_jepa.detach())  # soft_rmt_rie OFF = 0-ULP!
    assert float(fishr.item()) == 0.0 and float(rnc.item()) == 0.0
    assert float(tel["s9_all_finite"].item()) == 1.0
    (crps_aux["loss"] + ric).backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


def test_hostile_masked_nan_extreme_z_adversarial_birkhoff_and_trunk_grad_identity() -> None:
    """Hostile stress test: masked-NaN zero-bleed, |z|=1e30 CRPS, +-100 mHC logits, trunk detach."""
    gen = torch.Generator().manual_seed(202612)
    d = 64
    n = 40
    vm = torch.tensor([[True] * 36 + [False] * 4], dtype=torch.bool)
    fm8 = torch.tensor([[17] * 36 + [999] * 4], dtype=torch.int64)

    # 1) Masked NaN & 1e30 zero-bleed in forward + backward across ALL neural/loss/projector modules
    h_clean = torch.randn((1, n, d), generator=gen, dtype=torch.float32)
    h_poison = h_clean.clone()
    h_poison[0, 36:38, :] = float("nan")
    h_poison[0, 38:40, :] = 1e30
    y_clean = torch.randn((1, n), generator=gen, dtype=torch.float32) * 0.02
    y_poison = y_clean.clone()
    y_poison[0, 36:38] = float("nan")
    y_poison[0, 38:40] = 1e30
    ry_clean = torch.linspace(-1.0, 1.0, n, dtype=torch.float32).unsqueeze(0)
    ry_poison = ry_clean.clone()
    ry_poison[0, 36:38] = float("nan")
    env_ids = torch.tensor([[0] * 18 + [1] * 18 + [0] * 4], dtype=torch.int64)

    mhc = PartitionedMHCBlockAttnRes6(PartitionedMHCBlockAttnResConfig6(d_model=d, enabled=True))
    jepa = SharedGeneratorSGJEPA6(SharedGeneratorSGJEPAConfig6(d_model=d, enabled=True))
    dual = DifferentiableFactorDualHead6(
        DifferentiableFactorDualHeadConfig6(d_model=d, enabled=True)
    )
    crps = StudentTMixtureCRPSLoss6(StudentTMixtureCRPSConfig6(d_model=d, enabled=True))
    ric = OutlierProofRankICLoss6(OutlierProofRankICConfig6(enabled=True))
    fishr = NullSubtractedReadoutFishr6(
        NullSubtractedReadoutFishrConfig6(d_readout=d, enabled=True)
    )
    rnc = Stage15PolarRDVolRnC6(Stage15PolarRDVolRnCConfig6(enabled=True))
    rmt = SoftRMTRIEProjector6(SoftRMTRIEConfig6(d_model=d, enabled=True, psi_bulk=0.35))

    # Compare active rows clean vs poisoned (exact 0-ULP forward invariance + finite backward!)
    h_c = h_clean.clone().requires_grad_(True)
    h_p = h_poison.clone().requires_grad_(True)

    o_mhc_c = mhc(h_c, valid_mask=vm, fm8_partition_ids=fm8)
    o_mhc_p = mhc(h_p, valid_mask=vm, fm8_partition_ids=fm8)
    _assert_bit_identical(o_mhc_c[0, :36].detach(), o_mhc_p[0, :36].detach())

    o_jepa_c = jepa.forward_readout(o_mhc_c, valid_mask=vm, fm8_partition_ids=fm8)
    o_jepa_p = jepa.forward_readout(o_mhc_p, valid_mask=vm, fm8_partition_ids=fm8)
    _assert_bit_identical(o_jepa_c[0, :36].detach(), o_jepa_p[0, :36].detach())

    o_rmt_c = rmt(o_jepa_c, valid_mask=vm, fm8_partition_ids=fm8, update_ema=False)
    o_rmt_p = rmt(o_jepa_p, valid_mask=vm, fm8_partition_ids=fm8, update_ema=False)
    _assert_bit_identical(o_rmt_c[0, :36].detach(), o_rmt_p[0, :36].detach())

    mu_c = dual(o_rmt_c, valid_mask=vm, fm8_partition_ids=fm8)
    mu_p = dual(o_rmt_p, valid_mask=vm, fm8_partition_ids=fm8)
    _assert_bit_identical(mu_c[0, :36].detach(), mu_p[0, :36].detach())

    l_c = (
        crps(o_rmt_c, mu_c, y_clean, valid_mask=vm, fm8_partition_ids=fm8)
        + ric(mu_c, ry_clean, valid_mask=vm, fm8_partition_ids=fm8)
        + fishr(mu_c, y_clean, env_ids, h_readout=o_rmt_c, valid_mask=vm, fm8_partition_ids=fm8)
        + rnc(o_rmt_c, y_clean / 0.02, valid_mask=vm, fm8_partition_ids=fm8)
    )
    l_p = (
        crps(o_rmt_p, mu_p, y_poison, valid_mask=vm, fm8_partition_ids=fm8)
        + ric(mu_p, ry_poison, valid_mask=vm, fm8_partition_ids=fm8)
        + fishr(mu_p, y_poison, env_ids, h_readout=o_rmt_p, valid_mask=vm, fm8_partition_ids=fm8)
        + rnc(o_rmt_p, y_poison / 0.02, valid_mask=vm, fm8_partition_ids=fm8)
    )
    _assert_bit_identical(l_c.detach(), l_p.detach())
    l_p.backward()
    assert h_p.grad is not None and torch.isfinite(h_p.grad).all()
    assert float(h_p.grad[0, 36:].abs().max().item()) == 0.0

    # 2) Extreme |z| = 1e20..1e30 Student-t CRPS finiteness in BOTH forward & backward!
    y_ext = torch.tensor([-1e30, -1e20, 0.0, 1e20, 1e30], dtype=torch.float64)
    mu_ext = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    sig_ext = torch.ones(5, dtype=torch.float64, requires_grad=True)
    w_ext = torch.full((5, 4), 0.25, dtype=torch.float64, requires_grad=True)
    c_ext = exact_student_t_mixture_crps_fp64(y_ext, mu_ext, sig_ext, w_ext)
    assert torch.isfinite(c_ext).all()
    c_ext.sum().backward()
    assert mu_ext.grad is not None and torch.isfinite(mu_ext.grad).all()
    assert sig_ext.grad is not None and torch.isfinite(sig_ext.grad).all()
    assert w_ext.grad is not None and torch.isfinite(w_ext.grad).all()

    # 3) Adversarial +-100 mHC logits STILL enforce Interior Birkhoff sigma_2 >= 0.65!
    with torch.no_grad():
        mhc.mhc_logits.copy_(
            torch.tensor(
                [
                    [100.0, -100.0, 100.0, -100.0],
                    [-100.0, 100.0, -100.0, 100.0],
                    [100.0, 100.0, -100.0, -100.0],
                    [-100.0, -100.0, 100.0, 100.0],
                ],
                dtype=torch.float32,
            )
        )
    _, aux_adv = mhc(h_clean, return_aux=True)
    p_adv = aux_adv["birkhoff_matrix"].to(torch.float64)
    svals_adv = torch.linalg.svdvals(p_adv - 0.25)
    assert float(svals_adv[..., 0].min().item()) >= 0.6499

    # 4) Coupled trunk->mu zero-hijack: grad(CRPS(h, lin(h))) == grad(CRPS(h.detach(), lin(h)))!
    lin = torch.nn.Linear(d, 1, dtype=torch.float32)
    h_coupled1 = h_clean.clone().requires_grad_(True)
    l1 = crps(h_coupled1, lin(h_coupled1).squeeze(-1), y_clean)
    g1 = torch.autograd.grad(l1, h_coupled1)[0]

    h_coupled2 = h_clean.clone().requires_grad_(True)
    l2 = crps(h_coupled2.detach(), lin(h_coupled2).squeeze(-1), y_clean)
    g2 = torch.autograd.grad(l2, h_coupled2)[0]
    _assert_bit_identical(g1, g2)


# ===========================================================================
# R2 PERMANENT REGRESSIONS (#2077 Carbon High + #2082 Neon XHigh, 15/15 defects)
# ===========================================================================


def _reference_round_robin_pairs(d_even: int) -> tuple[list[list[int]], list[list[int]]]:
    ring = list(range(d_even))
    ps_all: list[list[int]] = []
    qs_all: list[list[int]] = []
    for _ in range(d_even - 1):
        ps_r, qs_r = [], []
        for k in range(d_even // 2):
            a, b = ring[k], ring[d_even - 1 - k]
            ps_r.append(min(a, b))
            qs_r.append(max(a, b))
        ps_all.append(ps_r)
        qs_all.append(qs_r)
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return ps_all, qs_all


@pytest.mark.parametrize("d_even", [2, 4, 6, 10, 34, 128])
def test_r2_device_native_round_robin_tables_exact_and_cover_all_pairs(d_even: int) -> None:
    ps, qs = w6._build_round_robin_pairs(d_even, device=torch.device("cpu"))
    ref_ps, ref_qs = _reference_round_robin_pairs(d_even)
    assert ps.tolist() == ref_ps and qs.tolist() == ref_qs
    pairs = {(int(p), int(q)) for p, q in zip(ps.reshape(-1), qs.reshape(-1), strict=True)}
    assert len(pairs) == d_even * (d_even - 1) // 2
    # Production source never materializes pair tables via host-side torch.tensor(list)
    src = inspect.getsource(w6._build_round_robin_pairs)
    assert "torch.tensor(" not in src


@pytest.mark.parametrize("scale", [1e-20, 1e-16, 1e-10, 1e-4, 1.0, 1e10, 1e20])
def test_r2_jacobi_exact_scale_invariance(scale: float) -> None:
    gen = torch.Generator().manual_seed(77)
    m = torch.randn((24, 24), generator=gen, dtype=torch.float64)
    a = (m @ m.T / 24.0 + 0.1 * torch.eye(24, dtype=torch.float64)) * scale
    ev, vec = parallel_jacobi_eigh_fp64(a, sweeps=10)
    recon = vec @ torch.diag(ev) @ vec.T
    rel = float(((recon - a).abs().max() / a.abs().max()).item())
    assert rel < 1e-12, f"scale={scale}: rel_recon={rel}"


def test_r2_rank_ic_constant_mu_zero_grad_and_sparse_deadzone_active_grads() -> None:
    loss_fn = OutlierProofRankICLoss6(OutlierProofRankICConfig6(enabled=True))
    ry = torch.linspace(-1.0, 1.0, 32, dtype=torch.float64).unsqueeze(0).expand(2, 32)

    # (a) Constant / zero-init mu: exact 0.0 gradient (was 6.945e+11!)
    for const in (0.0, 1.5, -3e-4):
        mu_c = torch.full((2, 32), const, dtype=torch.float64, requires_grad=True)
        out = loss_fn(mu_c, ry, return_aux=True)
        assert isinstance(out, dict)
        (g,) = torch.autograd.grad(out["loss"], mu_c)
        assert torch.isfinite(g).all() and float(g.abs().max().item()) == 0.0
        assert float(out["mean_rank_ic"].item()) == 0.0

    # (b) Zero-centered deadzone predictions: 56% exact zeros + 44% active signal
    n = 100
    y_rank = torch.linspace(-1.0, 1.0, n, dtype=torch.float64).unsqueeze(0)
    active = torch.zeros(1, n, dtype=torch.bool)
    active[0, ::9] = True
    active[0, 1::9] = True
    active[0, 2::9] = True
    active[0, 3::9] = True
    mu_s = torch.where(active, 0.03 * y_rank, torch.zeros_like(y_rank)).requires_grad_(True)
    out_s = loss_fn(mu_s, y_rank, return_aux=True)
    assert isinstance(out_s, dict)
    (g_s,) = torch.autograd.grad(out_s["loss"], mu_s)
    sq = out_s["squashed_mu"][active]
    assert float(sq.abs().min().item()) < 2.9, "active signals slammed flat to +-c"
    g_act = float(g_s[active].abs().max().item())
    g_tied = float(g_s[~active].abs().max().item())
    assert g_act > 0.0, "100% active-signal gradient death"
    assert g_tied < 50.0 * g_act, f"tied-row spike {g_tied} vs active {g_act}"
    assert float(out_s["mean_rank_ic"].item()) > 0.5

    # (c) Dense continuous inputs remain 50-sigma outlier-proof (bulk grad preserved)
    gen = torch.Generator().manual_seed(9)
    mu_d = (y_rank + 0.4 * torch.randn(1, n, generator=gen, dtype=torch.float64)).detach()
    mu_c1 = mu_d.clone().requires_grad_(True)
    (g_c1,) = torch.autograd.grad(loss_fn(mu_c1, y_rank), mu_c1)
    mu_o = mu_d.clone()
    mu_o[0, 0] = 50.0
    mu_o.requires_grad_(True)
    (g_o,) = torch.autograd.grad(loss_fn(mu_o, y_rank), mu_o)
    cos = torch.nn.functional.cosine_similarity(g_c1[:, 1:], g_o[:, 1:]).item()
    assert cos > 0.90, f"bulk gradient corrupted by 50-sigma outlier: cos={cos}"


def test_r2_masked_nan_dtau_hmkt_ret_rv_zero_gradient_poisoning() -> None:
    gen = torch.Generator().manual_seed(31)
    vm = torch.tensor([[True] * 12 + [False] * 4])

    # (a) SharedGeneratorSGJEPA6: masked NaN dtau tensor -> finite loss & generator grads
    jepa = SharedGeneratorSGJEPA6(SharedGeneratorSGJEPAConfig6(d_model=32, enabled=True))
    z = torch.randn(1, 16, 32, generator=gen, dtype=torch.float32)
    zt = torch.randn(1, 16, 32, generator=gen, dtype=torch.float32)
    dt = torch.full((1, 16), 5.0, dtype=torch.float32)
    dt[0, 12:] = float("nan")
    out = jepa.forward_pretrain(z, zt, dt, valid_mask=vm)
    assert torch.isfinite(out["loss"]).all()
    out["loss"].backward()
    for name, p in jepa.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    with pytest.raises(Wave6ContractError):
        jepa.forward_pretrain(z, zt, torch.ones(1, 7), valid_mask=vm)

    # (b) DifferentiableFactorDualHead6: masked NaN per-asset h_mkt -> finite head grads
    head = DifferentiableFactorDualHead6(
        DifferentiableFactorDualHeadConfig6(d_model=32, use_learned_beta_residual=True)
    )
    h = torch.randn(1, 16, 32, generator=gen, dtype=torch.float32)
    h_mkt = torch.randn(1, 16, 32, generator=gen, dtype=torch.float32)
    h_mkt[0, 12:] = float("nan")
    head(h, h_mkt=h_mkt, valid_mask=vm).pow(2).sum().backward()
    for name, p in head.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name

    # (c) Stage15PolarRDVolRnC6: masked NaN z_ret & regime_vol_z -> finite input grads
    rnc = Stage15PolarRDVolRnC6(Stage15PolarRDVolRnCConfig6(enabled=True))
    emb = torch.randn(1, 16, 8, generator=gen, dtype=torch.float32, requires_grad=True)
    zr = torch.linspace(-2.0, 2.0, 16, dtype=torch.float32).unsqueeze(0)
    zr[0, 12:] = float("nan")
    zr.requires_grad_(True)
    rv = torch.randn(1, 16, generator=gen, dtype=torch.float32)
    rv[0, 12:] = float("nan")
    rv.requires_grad_(True)
    rnc(emb, zr, regime_vol_z=rv, valid_mask=vm).backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    assert zr.grad is None or torch.isfinite(zr.grad).all()
    assert rv.grad is None or torch.isfinite(rv.grad).all()


def test_r2_cal_pav_masked_nan_active_fail_closed_and_disabled_seals() -> None:
    rng = np.random.default_rng(5)
    n = 200
    scores = rng.normal(size=n)
    y = np.where(rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-2.0 * scores)), 0.01, -0.01)
    mu = 0.01 * np.tanh(scores)
    sig = np.full(n, 0.02)
    orig = np.linspace(17200, 17500, n).astype(np.int64)
    mat = orig + 5
    vm = np.ones(n, dtype=bool)
    vm[-20:] = False
    for arr in (scores, y, mu, sig):
        arr[-20:] = np.nan
    comp = CALPAVDtACIComposer6(CALPAVDtACIConfig6(enabled=True, eval_min_day=17551))
    info = comp.fit_calibration(scores, y, mu, sig, orig, mat, valid_mask=vm)
    assert info["enabled"] is True and info["n_cal_active"] == n - 20
    out = comp.predict_and_update(
        17551, np.nan_to_num(scores), np.nan_to_num(mu), np.full(n, 0.02), valid_mask=vm
    )
    assert np.all(np.isfinite(out["prob_cal"]))

    bad_scores = scores.copy()
    bad_scores[0] = np.nan  # ACTIVE row corrupted -> fail closed
    with pytest.raises(Wave6ContractError):
        comp.fit_calibration(bad_scores, y, mu, sig, orig, mat, valid_mask=vm)

    comp_off = CALPAVDtACIComposer6(CALPAVDtACIConfig6(enabled=False))
    z3 = np.zeros(3)
    with pytest.raises(Wave6SealError):
        comp_off.predict_and_update(MODE_B_MIN_EPOCH_DAY, z3, z3, np.ones(3))
    with pytest.raises(Wave6SealError):
        comp_off.predict_and_update(DEV_END_EPOCH_DAY + 1, z3, z3, np.ones(3))


def test_r2_crps_multi_horizon_broadcast_baseline_sigma() -> None:
    gen = torch.Generator().manual_seed(12)
    crps = StudentTMixtureCRPSLoss6(StudentTMixtureCRPSConfig6(d_model=16, n_horizons=4))
    h = torch.randn(2, 48, 16, generator=gen, dtype=torch.float32)
    mu = torch.randn(2, 48, 4, generator=gen, dtype=torch.float32) * 0.01
    y = torch.randn(2, 48, 4, generator=gen, dtype=torch.float32) * 0.02
    vm = torch.ones(2, 48, dtype=torch.bool)
    vm[:, 40:] = False
    bs1 = torch.full((2, 48, 1), 0.02, dtype=torch.float32)
    bs1[:, 40:] = float("nan")
    l_b1 = crps(h, mu, y, baseline_sigma=bs1, valid_mask=vm)
    l_b4 = crps(h, mu, y, baseline_sigma=bs1.expand(2, 48, 4).contiguous(), valid_mask=vm)
    l_b0 = crps(h, mu, y, baseline_sigma=bs1.squeeze(-1), valid_mask=vm)
    assert torch.isfinite(l_b1).all()
    _assert_bit_identical(l_b1, l_b4)
    _assert_bit_identical(l_b1, l_b0)


def test_r2_fortress_s1_jl_nullspace_collapse_dead_and_orthogonal_v0() -> None:
    d = 1024
    mon = ZeroCollapseFortressMonitor6(ZeroCollapseFortressConfig6(d_model=d))
    gen = torch.Generator().manual_seed(4)
    q = mon._jl_probe
    raw = torch.randn(d, generator=gen, dtype=torch.float64)
    u = raw - q @ (q.T @ raw)
    u = u / u.norm()  # direction inside ker(Q_JL^T)
    coeff = torch.randn(64, 1, generator=gen, dtype=torch.float64)
    noise = 1e-3 * torch.randn(64, d, generator=gen, dtype=torch.float64)
    h_col = (coeff * u.unsqueeze(0) + noise).to(torch.float32).unsqueeze(0)
    tel = mon(h_repr=h_col)
    assert float(tel["s1_erank_ratio"].item()) < 0.20
    assert float(tel["s1_srank"].item()) < 2.0
    assert float(tel["fortress_healthy"].item()) == 0.0

    # Collapse exactly orthogonal to the fixed power-iteration seed v0
    v0 = mon._srank_v0
    w = torch.zeros(d, dtype=torch.float64)
    w[0], w[1] = v0[1], -v0[0]
    w = w / w.norm()
    h_orth = (coeff * w.unsqueeze(0)).to(torch.float32).unsqueeze(0)
    tel_o = mon(h_repr=h_orth)
    assert 1.0 <= float(tel_o["s1_srank"].item()) < 1.01

    # All-zero dead representation -> erank 0.0 and srank 0.0 (never 1.0)
    tel_z = mon(h_repr=torch.zeros(1, 32, d))
    assert float(tel_z["s1_erank"].item()) == 0.0
    assert float(tel_z["s1_srank"].item()) == 0.0
    assert float(tel_z["fortress_healthy"].item()) == 0.0


def test_r2_fortress_masked_surfaces_s2_s7_s8_s9_s10() -> None:
    d = 64
    mon = ZeroCollapseFortressMonitor6(ZeroCollapseFortressConfig6(d_model=d))
    gen = torch.Generator().manual_seed(8)
    vm = torch.ones(2, 24, dtype=torch.bool)
    vm[:, 20:] = False

    # S2: padded rows of a strongly healthy mHC never trip the barycenter / FP32 boundary
    mhc = PartitionedMHCBlockAttnRes6(PartitionedMHCBlockAttnResConfig6(d_model=d))
    h = torch.randn(2, 24, d, generator=gen, dtype=torch.float32)
    _, aux = mhc(h, valid_mask=vm, return_aux=True)
    tel2 = mon(mhc_matrix=aux["birkhoff_matrix"], valid_mask=vm)
    assert float(tel2["s2_mhc_sigma2_min"].item()) > 0.70
    assert float(tel2["fortress_healthy"].item()) == 1.0

    # S8: 100% dead SwiGLU on active rows + masked NaN -> dormant 1.0 & alert
    acts = torch.zeros(2, 24, 32, dtype=torch.float32)
    acts[:, 20:] = float("nan")
    tel8 = mon(swiglu_acts=acts, valid_mask=vm)
    assert float(tel8["s8_swiglu_dormant_ratio"].item()) == 1.0
    assert float(tel8["s9_all_finite"].item()) == 1.0
    assert float(tel8["fortress_healthy"].item()) == 0.0

    # S7: [B, N, H] sigma with [B, N] mask: masked zeros never leak into min / hit rate
    sig = torch.full((2, 24, 4), 0.02, dtype=torch.float32)
    sig[:, 20:] = 0.0
    tel7 = mon(sigma_pred=sig, valid_mask=vm)
    assert float(tel7["s7_var_floor_hit_rate"].item()) == 0.0
    assert abs(float(tel7["s7_sigma_min"].item()) - 0.02) < 1e-7
    assert float(tel7["fortress_healthy"].item()) == 1.0

    # S9: legal masked-NaN padding never fires; active NaN always fires
    hp = torch.randn(2, 24, d, generator=gen, dtype=torch.float32)
    hp[:, 20:] = float("nan")
    tel9 = mon(h_mid=hp, h_out=hp, valid_mask=vm)
    assert float(tel9["s9_all_finite"].item()) == 1.0
    hp_bad = hp.clone()
    hp_bad[0, 0, 0] = float("nan")
    tel9b = mon(h_mid=hp_bad, h_out=hp_bad, valid_mask=vm)
    assert float(tel9b["s9_all_finite"].item()) == 0.0
    assert float(tel9b["fortress_healthy"].item()) == 0.0

    # S10: masked NaN cannot hide an active gross-exposure breach
    rw = torch.full((2, 24), 6.0 / 20.0, dtype=torch.float32)
    rw[:, 20:] = float("nan")
    tel10 = mon(rl_weights=rw, valid_mask=vm)
    assert abs(float(tel10["s10_rl_gross_exposure"].item()) - 6.0) < 1e-5
    assert float(tel10["fortress_healthy"].item()) == 0.0


def test_r2_rnc_exact_fm8_gradient_isolation_and_regime_vol_shapes() -> None:
    rnc = Stage15PolarRDVolRnC6(Stage15PolarRDVolRnCConfig6(enabled=True))
    gen = torch.Generator().manual_seed(19)
    emb0 = torch.randn(1, 32, 8, generator=gen, dtype=torch.float64)
    zr = torch.cat([torch.linspace(-2.0, 2.0, 16, dtype=torch.float64)] * 2).unsqueeze(0)
    fm8 = torch.tensor([[17] * 16 + [22] * 16])

    def _grad17(z_ret: torch.Tensor) -> torch.Tensor:
        e = emb0.clone().requires_grad_(True)
        rnc(e, z_ret, fm8_partition_ids=fm8).backward()
        assert e.grad is not None
        return e.grad[0, :16].clone()

    g_a = _grad17(zr)
    zr_b = zr.clone()
    zr_b[0, 16:28] = 0.1  # push most of partition 22 into the |z| < 0.35 noise band
    g_b = _grad17(zr_b)
    _assert_bit_identical(g_a, g_b)

    emb_big = torch.randn(600, 8, generator=gen, dtype=torch.float32)
    z_big = torch.randn(600, generator=gen, dtype=torch.float32)
    for rv in (torch.tensor(1.5), torch.full((600,), 0.3), torch.full((1, 1), -0.2)):
        assert torch.isfinite(rnc(emb_big, z_big, regime_vol_z=rv)).all()
    with pytest.raises(Wave6ContractError):
        rnc(emb_big, z_big, regime_vol_z=torch.ones(7))


@pytest.mark.parametrize("logit_kind", ["hollow_neg100", "zero"])
def test_r2_birkhoff_universal_sigma2_floor(logit_kind: str) -> None:
    mhc = PartitionedMHCBlockAttnRes6(PartitionedMHCBlockAttnResConfig6(d_model=32))
    assert mhc.config.eps_birkhoff == 0.25
    with torch.no_grad():
        mhc.mhc_logits.copy_(
            -100.0 * torch.eye(4) if logit_kind == "hollow_neg100" else torch.zeros(4, 4)
        )
    h = torch.randn(1, 8, 32, dtype=torch.float32)
    _, aux = mhc(h, return_aux=True)
    p_mat = aux["birkhoff_matrix"].to(torch.float64)
    s2 = float(torch.linalg.svdvals(p_mat - 0.25)[..., 0].min().item())
    assert s2 >= 2.0 / 3.0 - 1e-6
    mon = ZeroCollapseFortressMonitor6(ZeroCollapseFortressConfig6(d_model=32))
    assert float(mon(mhc_matrix=aux["birkhoff_matrix"])["fortress_healthy"].item()) == 1.0


def test_r2_soft_rmt_multi_session_causality_bypass_and_eval_parity() -> None:
    cfg = SoftRMTRIEConfig6(d_model=32, enabled=True, psi_bulk=0.35, min_samples_bypass=32)
    gen = torch.Generator().manual_seed(23)
    x = torch.randn(4, 40, 32, generator=gen, dtype=torch.float64)

    # (1) Future session b=3 never leaks backward into past session b=0
    out_a = SoftRMTRIEProjector6(cfg)(x)
    x_mut = x.clone()
    x_mut[3] = 50.0 * torch.randn(40, 32, generator=gen, dtype=torch.float64)
    out_b = SoftRMTRIEProjector6(cfg)(x_mut)
    _assert_bit_identical(out_a[:3], out_b[:3])

    # (2) Per-session N_p = 10 < 32 (B = 4 -> pooled 40) keeps exact identity bypass
    x10 = torch.randn(4, 10, 32, generator=gen, dtype=torch.float64)
    _assert_bit_identical(SoftRMTRIEProjector6(cfg)(x10), x10)

    # (3) update_ema=False eval: batching never changes a bypassed session's output
    proj = SoftRMTRIEProjector6(cfg)
    proj(torch.randn(1, 64, 32, generator=gen, dtype=torch.float64))  # warm EMA
    s0 = torch.randn(1, 36, 32, generator=gen, dtype=torch.float64)
    s1 = torch.randn(1, 36, 32, generator=gen, dtype=torch.float64)
    vm = torch.ones(2, 36, dtype=torch.bool)
    vm[0, 10:] = False  # session 0 has N_p = 10 < 32
    both = proj(torch.cat([s0, s1]), valid_mask=vm, update_ema=False)
    single = proj(s0, valid_mask=vm[:1], update_ema=False)
    _assert_bit_identical(both[0], single[0])
    _assert_bit_identical(both[0], s0[0])


@pytest.mark.parametrize("vol_pair", [(0.005, 0.05), (0.001, 0.1), (0.01, 1.0)])
def test_r2_fishr_exact_null_normalization_across_100x_regimes(
    vol_pair: tuple[float, float],
) -> None:
    gen = torch.Generator().manual_seed(2)
    mod = NullSubtractedReadoutFishr6(NullSubtractedReadoutFishrConfig6(d_readout=8, enabled=True))
    base = torch.randn(64, generator=gen, dtype=torch.float64)
    y_true = torch.cat([vol_pair[0] * base, vol_pair[1] * base])
    y_pred = 0.2 * y_true
    env = torch.cat([torch.zeros(64, dtype=torch.int64), torch.ones(64, dtype=torch.int64)])
    aux = mod(y_pred, y_true, env, return_aux=True)
    assert isinstance(aux, dict)
    assert float(aux["excess_var_penalty"].item()) < 1e-15


def test_r2_fp64_buffer_lock_under_float_and_double() -> None:
    bundle = Wave6UnifiedCoreBundle(
        Wave6UnifiedCoreBundleConfig(d_model=256, enable_c3_fishr=True, enable_c3_soft_rmt=True)
    )
    names = {
        "sg_jepa": ("_time_freqs",),
        "student_t_crps": ("_c_cross_fp64",),
        "fortress_monitor": ("_jl_probe", "_srank_v0"),
        "null_readout_fishr": ("_fishr_probe",),
        "soft_rmt_rie": ("_q_basis", "ema_cov", "ema_n_eff", "cached_projectors"),
    }
    before = {(m, b): getattr(getattr(bundle, m), b).clone() for m, bs in names.items() for b in bs}
    bundle.float()
    bundle.double()
    bundle.float()
    for (m, b), ref in before.items():
        cur = getattr(getattr(bundle, m), b)
        assert cur.dtype == torch.float64, f"{m}.{b} downcast to {cur.dtype}"
        _assert_bit_identical(cur, ref)
    q = bundle.soft_rmt_rie._q_basis
    assert float((q.T @ q - torch.eye(q.shape[1], dtype=torch.float64)).abs().max()) < 1e-14


def test_r2_disabled_modules_preserve_global_rng_state() -> None:
    torch.manual_seed(1234)
    state0 = torch.random.get_rng_state()
    Wave6UnifiedCoreBundle(
        Wave6UnifiedCoreBundleConfig(d_model=64, enable_c1_core=False, enable_c2_losses=False)
    )
    _assert_bit_identical(torch.random.get_rng_state(), state0)
    for mod_ctor in (
        lambda: PartitionedMHCBlockAttnRes6(
            PartitionedMHCBlockAttnResConfig6(d_model=64, enabled=False)
        ),
        lambda: SharedGeneratorSGJEPA6(SharedGeneratorSGJEPAConfig6(d_model=64, enabled=False)),
        lambda: DifferentiableFactorDualHead6(
            DifferentiableFactorDualHeadConfig6(d_model=64, enabled=False)
        ),
        lambda: StudentTMixtureCRPSLoss6(StudentTMixtureCRPSConfig6(d_model=64, enabled=False)),
    ):
        mod_ctor()
        _assert_bit_identical(torch.random.get_rng_state(), state0)

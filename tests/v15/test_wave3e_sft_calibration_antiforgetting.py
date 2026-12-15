"""Hostile CPU + Deterministic Hypothesis Verification Suite for Wave 3E (`#968`).

Covers:
  1. AST static hygiene (`0` bare asserts, `0` hot syncs/solves, `0` low-precision tokens).
  2. `enabled=False` (`0` params, `0` buffers, `0` RNG draws, `0-ULP` bit-exact incl. `-0.0`).
  3. `#1934` strict FP32/FP64, `#419` standalone family veto, Mode-A/Reserve/EVAL/Mode-B,
     `>u8` unsigned overflow (`T6C-H-P0-01`), `MaskedArray`, and strict-bool mask seals.
  4. Canonical 9-FM8 `0-ULP` fwd/bwd isolation, `valid_mask=False` `-0.0` preservation, `NaN`/`Inf`
     isolation (incl. `F5` `member_mu_nkh`), Pythagorean `d(L_mkt)/dh == 0`, and `0-XOR` Ch-B.
  5. Deterministic `Hypothesis` (`derandomize=True, database=None`) property suites for:
     - `CRPS_PL` + `compose_location_coherent_quantiles_fp64`,
     - `Lag2DtACIQuantileConformal3E` (`SEAL-04` `0-ULP` Core isolation + simplex + single-`eta`),
     - `Proper100PctEpistemicAbstention3E` (`100%`-universe denominator + exact coherence bounds).
  6. Clean 2-phase `LP-FT` + `AS6-08` (`F1..F5`) + split grad clip + decoupled Fisher-`L2-SP`
     (with plasticity exemptions) + `FrozenSFTPredictorGuard3E` (1-ULP tamper kill!).
  7. `N = 15,000` `O(N)` scale across all 9 canonical FM-8 partitions.
  8. Paired synthetic low-SNR `SSL -> SFT` + multi-horizon `CRPS` + `FP-CAL-V2` + `DtACI` crash
     recovery + `100%`-universe epistemic abstention & pure-aleatoric null FPR proof.
"""

from __future__ import annotations

import ast
import math
import pathlib
import time
from collections import UserList, deque

import numpy as np
import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st

import mars_titan.v15.stats.wave3e_sft_calibration_antiforgetting as w3e  # noqa: E402

_LIB_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/stats/wave3e_sft_calibration_antiforgetting.py"
)


def _bits_f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.uint32)


def _bits_f64(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.uint64)


# =============================================================================
# 1. AST Hygiene & Static Seals
# =============================================================================


def test_01_ast_hygiene_zero_bare_asserts_zero_hot_syncs() -> None:
    src = _LIB_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_LIB_PATH))

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare assert statements at lines {bare_asserts}"

    # Zero low-precision casts or attributes in executable AST nodes
    forbidden_attrs = {"half", "bfloat16", "float16", "float8_e4m3fn", "float8_e5m2"}
    bad_low_prec: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            bad_low_prec.append((node.lineno, node.attr))
    assert bad_low_prec == [], f"Found forbidden low-precision attrs: {bad_low_prec}"

    # Hot PyTorch paths MUST contain ZERO host syncs or linear solves
    hot_sync_attrs = {"item", "tolist", "nonzero", "cpu", "numpy"}
    hot_linalg_attrs = {"solve", "inv", "pinv", "lstsq", "svd", "eigh"}
    hot_functions = {
        "_resolve_valid_1d",
        "_resolve_valid_2d_nh",
        "_resolve_pid_1d",
        "compute_two_stratum_kish_weights_fp64",
        "crps_piecewise_linear_exact_fp64",
        "compose_location_coherent_quantiles_fp64",
        "compute_kish_fp_censored_nll_fp64",
        "_foreach_clip_group_no_sync_",
        "clip_trunk_and_readout_grads_split_",
    }
    hot_class_methods = {
        ("MultiHorizonPythagoreanOrthoLossA3E", "predict"),
        ("MultiHorizonPythagoreanOrthoLossA3E", "forward"),
        ("MultiHorizonCoherentProperLoss3E", "forward"),
        ("DiagonalFisherL2SPAnchor3E", "apply_decoupled_proximal_step_"),
        ("CleanTwoPhaseLPFTDriver3E", "update_bema_tail_"),
    }

    def _scan_body(
        func_node: ast.FunctionDef, label: str, *, forbid_torch_tensor: bool = False
    ) -> list[str]:
        hits: list[str] = []
        for sub in ast.walk(func_node):
            if isinstance(sub, ast.Attribute):
                if sub.attr in hot_sync_attrs:
                    hits.append(f"{label}:L{sub.lineno} .{sub.attr}")
                if (
                    sub.attr in hot_linalg_attrs
                    and isinstance(sub.value, ast.Attribute)
                    and sub.value.attr == "linalg"
                ):
                    hits.append(f"{label}:L{sub.lineno} linalg.{sub.attr}")
                if (
                    forbid_torch_tensor
                    and sub.attr == "tensor"
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "torch"
                ):
                    hits.append(f"{label}:L{sub.lineno} torch.tensor (H2D)")
        return hits

    sync_violations: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in hot_functions:
            sync_violations.extend(_scan_body(node, node.name))
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and (node.name, item.name) in hot_class_methods
                ):
                    sync_violations.extend(
                        _scan_body(item, f"{node.name}.{item.name}", forbid_torch_tensor=True)
                    )
    assert sync_violations == [], f"Hot-path sync/solve/H2D violations: {sync_violations}"


# =============================================================================
# 2. `enabled=False` Zero Params / Zero Buffers / Zero RNG / 0-ULP incl. `-0.0`
# =============================================================================


def test_02_disabled_zero_params_zero_rng_zero_ulp_neg_zero() -> None:
    torch.manual_seed(12345)
    rng_before = torch.get_rng_state().clone()

    ortho_off = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F1", d_model=16, enabled=False)
    crps_off = w3e.MultiHorizonCoherentProperLoss3E(family="F2", enabled=False)
    assert list(ortho_off.parameters()) == []
    assert list(ortho_off.buffers()) == []
    assert list(crps_off.parameters()) == []
    assert list(crps_off.buffers()) == []
    assert torch.equal(torch.get_rng_state(), rng_before)

    # Bit-exact `-0.0` preservation when OFF
    n = 8
    neg_zero_mu = torch.tensor([[-0.0, 0.25, -0.0, 1.5]] * n, dtype=torch.float32)
    h = torch.randn((n, 16), dtype=torch.float32)
    y = torch.randn((n, 4), dtype=torch.float32)
    gaps = torch.zeros((n, 4, 8), dtype=torch.float32)
    ls = torch.zeros((n, 4), dtype=torch.float32)

    rng_pre_fwd = torch.get_rng_state().clone()
    out_o = ortho_off(h, y, passthrough_mu=neg_zero_mu)
    out_c = crps_off(mu_a=neg_zero_mu, raw_gaps=gaps, raw_log_sigma=ls, targets_nh=y)
    out_q = w3e.compose_location_coherent_quantiles_fp64(neg_zero_mu, gaps, ls, enabled=False)
    assert torch.equal(torch.get_rng_state(), rng_pre_fwd)
    assert torch.equal(_bits_f32(out_o["mu_total"]), _bits_f32(neg_zero_mu))
    assert torch.equal(_bits_f32(out_c["mu_a_passthrough"]), _bits_f32(neg_zero_mu))
    assert torch.equal(_bits_f32(out_q["mu_a_passthrough"]), _bits_f32(neg_zero_mu))
    assert float(out_o["loss_total"]) == 0.0
    assert float(out_c["loss_crps"]) == 0.0

    # NumPy calibrators / conformal / abstention OFF -> exact 0-ULP including -0.0
    fp_cal_off = w3e.CausalFP2ParamCalibrator3E(family="F3", enabled=False)
    logits_nz = np.full((6, 4, 3), -0.0, dtype=np.float32)
    assert np.array_equal(
        fp_cal_off.transform_logits(logits_nz).view(np.uint32), logits_nz.view(np.uint32)
    )

    dtaci_off = w3e.Lag2DtACIQuantileConformal3E(family="F4", enabled=False)
    q_nz = np.full((6, 9), -0.0, dtype=np.float64)
    res_dt = dtaci_off.issue_and_register(
        cur_day=17200,
        mat_day=17204,
        q_base_9=q_nz,
        mu_a=np.zeros(6, dtype=np.float64),
        scale_s=np.ones(6, dtype=np.float64),
        asset_ids=np.arange(6, dtype=np.int64),
        is_core=np.ones(6, dtype=np.bool_),
    )
    assert np.array_equal(res_dt["quantiles_9"].view(np.uint64), q_nz.view(np.uint64))
    assert res_dt["registered"] is False

    abst_off = w3e.Proper100PctEpistemicAbstention3E(family="F5", enabled=False)
    mu_nz = np.full((6,), -0.0, dtype=np.float64)
    res_ab = abst_off.apply_forecast_shrinkage(
        mu_a=mu_nz,
        mu_mkt=np.zeros(6, dtype=np.float64),
        quantiles_9=q_nz,
        raw_epistemic=np.ones(6, dtype=np.float64),
        sigma_ref=np.ones(6, dtype=np.float64),
        liq_adv=np.ones(6, dtype=np.float64),
        coverage=np.ones(6, dtype=np.float64),
    )
    assert np.array_equal(res_ab["mu_abst"].view(np.uint64), mu_nz.view(np.uint64))
    assert np.array_equal(res_ab["quantiles_abst_9"].view(np.uint64), q_nz.view(np.uint64))

    # Anchor & LP-FT & Guard OFF -> zero allocs / zero mutations
    lin = nn.Linear(8, 8)
    w_before = _bits_f32(lin.weight).clone()
    anc_off = w3e.DiagonalFisherL2SPAnchor3E(family="F1", enabled=False)
    assert anc_off.snapshot_ssl_fisher(list(lin.named_parameters()), {}, n_batches=1) == 0
    assert (
        anc_off.apply_decoupled_proximal_step_(
            list(lin.parameters()), anchor_lr_by_param_id={id(lin.weight): 0.1}, progress_u=0.0
        )
        == 0.0
    )
    assert torch.equal(_bits_f32(lin.weight), w_before)
    drv_off = w3e.CleanTwoPhaseLPFTDriver3E(family="F1", enabled=False)
    assert drv_off.start_phase2a_lp([lin], [lin]) is None
    assert drv_off.transition_to_phase2b_ft([lin], [lin], total_ft_steps=10) is None
    guard_off = w3e.FrozenSFTPredictorGuard3E(family="F1", enabled=False)
    assert guard_off.freeze_and_seal([lin]) == ""
    assert guard_off.verify_unmodified([lin])["unmodified"] is True


# =============================================================================
# 3. `#1934` Precision, `#419` Standalone Family, Mode-A/Reserve/Mode-B & Mask Seals
# =============================================================================


def test_03_precision_family_temporal_and_mask_seals() -> None:
    # #419 Standalone family veto
    for bad_fam in ("", "F0", "F6", "F1+F2", "ensemble", "ALL", 123):
        with pytest.raises(ValueError):
            w3e.validate_standalone_family(bad_fam)  # type: ignore[arg-type]

    # #1934 strict FP32/FP64 BEFORE enabled=False!
    ortho_off = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F1", d_model=4, enabled=False)
    for bad_dt in (torch.float16, torch.bfloat16, torch.complex64, torch.int64, torch.bool):
        h_bad = torch.zeros((4, 4), dtype=bad_dt)
        y_ok = torch.zeros((4, 4), dtype=torch.float32)
        with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
            ortho_off(h_bad, y_ok)
        with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
            w3e.crps_piecewise_linear_exact_fp64(
                torch.zeros((4, 9), dtype=bad_dt), torch.zeros((4,), dtype=torch.float32)
            )
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        w3e.CausalFP2ParamCalibrator3E(family="F1").transform_logits(
            np.zeros((4, 3, 3), dtype=np.float16)
        )

    # Exact match checks so cap doesn't mask Mode-B or Reserve seals
    with pytest.raises(w3e.SealViolationError, match="MODE_B_VIOLATION"):
        w3e.assert_discovery_day_sealed(w3e.MODE_B_EPOCH_DAY)
    with pytest.raises(w3e.SealViolationError, match="RESERVE_SEAL_VIOLATION"):
        w3e.assert_discovery_day_sealed(14000)
    for bad_day in (
        w3e.MODE_B_EPOCH_DAY + 100,
        w3e.DEV_END_EPOCH_DAY + 1,
        w3e.RESERVE_START_DAY,
        w3e.RESERVE_END_DAY,
    ):
        with pytest.raises(w3e.SealViolationError):
            w3e.assert_discovery_day_sealed(bad_day)
    with pytest.raises(TypeError):
        w3e.assert_discovery_day_sealed(True)  # type: ignore[arg-type]
    # Mixed Python bool-in-int-list rejected before np.asarray coercion!
    with pytest.raises(TypeError, match="STRICT_NONBOOL_VIOLATION"):
        w3e._require_safe_np_int64_1d([True, 17000], 2, "days")
    # Valid finite MaskedArray rejected across fp, int, and bool validators!
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        w3e._require_safe_np_fp_array(np.ma.array(np.ones(4, dtype=np.float64)), "x")
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        w3e._require_safe_np_int64_1d(np.ma.array(np.array([17000, 17001])), 2, "d")
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        w3e._require_strict_np_bool_1d(np.ma.array(np.array([True, False])), 2, "m")

    # T6C-H-P0-01: Big-endian unsigned >u8 2**64 - 1 MUST NOT wrap to -1!
    abst = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    n = 20
    big_u8_days = np.full((n,), (1 << 64) - 1, dtype=">u8")
    with pytest.raises(ValueError, match="UNSIGNED_INT64_OVERFLOW"):
        abst.fit_cal_stage2(
            days=big_u8_days,
            raw_epistemic=np.zeros(n, dtype=np.float64),
            mu_a=np.zeros(n, dtype=np.float64),
            mu_mkt=np.zeros(n, dtype=np.float64),
            quantiles_9=np.zeros((n, 9), dtype=np.float64),
            targets=np.zeros(n, dtype=np.float64),
            sigma_ref=np.ones(n, dtype=np.float64),
            liq_adv=np.ones(n, dtype=np.float64),
            coverage=np.ones(n, dtype=np.float64),
            fit_end_day=18000,
        )

    # MaskedArray forbidden
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        w3e.CausalFP2ParamCalibrator3E(family="F1").transform_logits(
            np.ma.array(np.zeros((4, 3, 3), dtype=np.float64))
        )

    # Strict bool mask (rejects float with NaN->True trap AND 2-D wrong shape)
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_VIOLATION"):
        w3e.compute_two_stratum_kish_weights_fp64(
            torch.ones(4, dtype=torch.float32),
            valid_mask=torch.tensor([1.0, float("nan"), 0.0, 1.0], dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="SHAPE_MISMATCH"):
        w3e.compute_two_stratum_kish_weights_fp64(
            torch.ones(4, dtype=torch.float32),
            valid_mask=torch.ones((4, 1), dtype=torch.bool),
        )

    # DtACI: strict np.bool_ is_core BEFORE clock advance (`T04-P0-01`) + lag >= 2 + weekend lag
    dt = w3e.Lag2DtACIQuantileConformal3E(family="F1")
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_VIOLATION"):
        dt.issue_and_register(
            cur_day=17200,
            mat_day=17204,
            q_base_9=np.zeros((4, 9), dtype=np.float64),
            mu_a=np.zeros(4, dtype=np.float64),
            scale_s=np.ones(4, dtype=np.float64),
            asset_ids=np.arange(4, dtype=np.int64),
            is_core=np.array([1.0, float("nan"), 0.0, 1.0], dtype=np.float64),
        )
    assert dt._last_day is None  # Clock MUST NOT have advanced on rejected call!
    with pytest.raises(w3e.CausalityViolationError, match="CONFORMAL_LAG_VIOLATION"):
        dt.issue_and_register(
            cur_day=17200,
            mat_day=17201,
            q_base_9=np.zeros((4, 9), dtype=np.float64),
            mu_a=np.zeros(4, dtype=np.float64),
            scale_s=np.ones(4, dtype=np.float64),
            asset_ids=np.arange(4, dtype=np.int64),
            is_core=np.ones(4, dtype=np.bool_),
        )

    # Illegal non-negative FM-8 partition code fail-closed (while -1 sentinel cleanly masked)
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_CODE"):
        w3e.compute_two_stratum_kish_weights_fp64(
            torch.ones(4, dtype=torch.float32),
            fm8_partition_ids=torch.tensor([17, 99, 18, -1], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="DUPLICATE_FM8_CODE"):
        w3e.validate_fm8_codes((17, 17))
    with pytest.raises(ValueError, match="ILLEGAL_FM8_CODE"):
        w3e.validate_fm8_codes((0,))


# =============================================================================
# 4. Canonical 9-FM8 `0-ULP` Isolation, `-0.0`, `NaN` & Pythagorean `0-XOR`
# =============================================================================


def test_04_fm8_zero_ulp_isolation_and_nan_neg_zero_safety() -> None:
    torch.manual_seed(42)
    n = 36
    d = 12
    # 4 rows in each of the 9 canonical FM-8 partitions!
    pids = torch.tensor(list(w3e.FM8_LEGAL_CODES) * 4, dtype=torch.int64)
    adv_a = torch.rand(n, dtype=torch.float64) * 1e6 + 1e3
    vm = torch.ones(n, dtype=torch.bool)
    vm[0] = False  # invalid row in partition 17

    # Poison EVERY partition != 17 with extreme values + NaN + Inf!
    adv_b = adv_a.clone()
    non_17 = pids != 17
    adv_b[non_17] = torch.where(
        torch.arange(n)[non_17] % 2 == 0,
        torch.full((int(non_17.sum()),), float("nan"), dtype=torch.float64),
        torch.full((int(non_17.sum()),), 1e25, dtype=torch.float64),
    )
    w_a = w3e.compute_two_stratum_kish_weights_fp64(adv_a, valid_mask=vm, fm8_partition_ids=pids)
    w_b = w3e.compute_two_stratum_kish_weights_fp64(adv_b, valid_mask=vm, fm8_partition_ids=pids)
    m17 = pids == 17
    assert torch.equal(_bits_f64(w_a[m17]), _bits_f64(w_b[m17]))
    assert float(w_a[0]) == 0.0
    assert abs(float(w_a[m17].sum()) - 1.0) < 1e-15

    # MultiHorizonPythagoreanOrthoLossA3E: exact Pythagorean + d(L_mkt)/dh == 0 + NaN & -0.0
    ortho = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F5", d_model=d, n_horizons=4, d_macro=3)
    h1 = torch.randn((n, d), dtype=torch.float64, requires_grad=True)
    y1 = torch.randn((n, 4), dtype=torch.float64)
    mac1 = torch.randn((n, 3), dtype=torch.float64)
    mem1 = torch.randn((n, 4, 4), dtype=torch.float64, requires_grad=True)
    pass_mu = torch.full((n, 4), -0.0, dtype=torch.float64)

    # Inject NaNs into invalid row 0 across h, y, macro, AND member_mu_nkh!
    h_in = h1.detach().clone()
    h_in[0] = float("nan")
    h_in.requires_grad_(True)
    y_in = y1.clone()
    y_in[0] = float("nan")
    mac_in = mac1.clone()
    mac_in[0] = float("nan")
    mem_in = mem1.detach().clone()
    mem_in[0] = float("nan")
    mem_in.requires_grad_(True)

    # First check exact Pythagorean identity (without F5 member mix) & d(L_mkt)/dh == 0!
    res_p = ortho(
        h_in,
        y_in,
        weights_kish=w_a,
        valid_mask=vm,
        fm8_partition_ids=pids,
        macro_ctx=mac_in,
        passthrough_mu=pass_mu,
    )
    assert float(res_p["pythagorean_residual"].detach()) < 1e-13
    # Row 0 (valid_mask=False) MUST preserve exact -0.0 bit pattern!
    assert torch.equal(_bits_f64(res_p["mu_total"][0]), _bits_f64(pass_mu[0]))

    # d(L_mkt) / d(h) MUST be literally None (exact 0-XOR market-shock trunk isolation!)
    g_mkt_h = torch.autograd.grad(res_p["loss_mkt"], h_in, retain_graph=True, allow_unused=True)[0]
    assert g_mkt_h is None

    # Full backward with NaN-bearing F5 member_mu_nkh MUST produce 100% finite grads & 0 on row 0!
    res_f5 = ortho(
        h_in,
        y_in,
        weights_kish=w_a,
        valid_mask=vm,
        fm8_partition_ids=pids,
        macro_ctx=mac_in,
        member_mu_nkh=mem_in,
    )
    res_f5["loss_total"].backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
    assert mem_in.grad is not None and torch.isfinite(mem_in.grad).all()
    assert torch.all(h_in.grad[0] == 0.0)
    assert torch.all(mem_in.grad[0] == 0.0)

    # MultiHorizonCoherentProperLoss3E: strict 0-XOR on mu_a + 0-ULP FM-8 isolation + FP-CAL-V2
    loss_3e = w3e.MultiHorizonCoherentProperLoss3E(family="F1", n_horizons=4)
    mu_a = torch.randn((n, 4), dtype=torch.float64, requires_grad=True)
    raw_gaps = torch.randn((n, 4, 8), dtype=torch.float64, requires_grad=True)
    raw_ls = torch.randn((n, 4), dtype=torch.float64, requires_grad=True)
    fp_logits = torch.randn((n, 5, 3), dtype=torch.float64, requires_grad=True)
    fp_oc = torch.tensor([0, 1, 2, 3, 4, 0] * 6, dtype=torch.int64)
    fp_hs = torch.tensor([4, 0, 2, 1, 3, 4] * 6, dtype=torch.int64)

    out_m = loss_3e(
        mu_a=mu_a,
        raw_gaps=raw_gaps,
        raw_log_sigma=raw_ls,
        targets_nh=y_in,
        weights_kish=w_a,
        valid_mask=vm,
        fm8_partition_ids=pids,
        mat_days_h=(17100, 17104, 17109, 17200),
        actual_train_end_day=17149,  # h=3 (21d, mat=17200 > 17149) MUST be strictly masked out!
        fp_hazard_logits=fp_logits,
        fp_outcome=fp_oc,
        fp_hit_step=fp_hs,
        fp_valid_mask=vm,
        fp_mat_day=17120,
    )
    assert float(out_m["loss_crps_per_horizon"][3].detach()) == 0.0
    assert float(out_m["loss_crps_per_horizon"][0].detach()) > 0.0
    assert float(out_m["loss_fp_nll"].detach()) > 0.0
    (out_m["loss_crps"] + out_m["loss_fp_nll"]).backward()
    assert mu_a.grad is None  # Strict 0-XOR!
    assert raw_gaps.grad is not None and torch.isfinite(raw_gaps.grad).all()
    assert raw_ls.grad is not None and torch.isfinite(raw_ls.grad).all()
    assert fp_logits.grad is not None and torch.isfinite(fp_logits.grad).all()
    # Unmatured h=3 received literal 0 gradient!
    assert torch.all(raw_gaps.grad[:, 3, :] == 0.0)


# =============================================================================
# 5. Deterministic Hypothesis Property Suites (`derandomize=True, database=None`)
# =============================================================================


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    shift=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    floor_r=st.floats(min_value=0.0, max_value=0.85, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_05_hypothesis_crps_and_location_coherence(
    shift: float, scale: float, floor_r: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    n, h = 12, 4
    mu = torch.tensor(rng.normal(0.0, 0.5, size=(n, h)), dtype=torch.float64)
    gaps = torch.tensor(rng.normal(0.0, 1.0, size=(n, h, 8)), dtype=torch.float64)
    ls = torch.tensor(rng.normal(-1.0, 0.8, size=(n, h)), dtype=torch.float64)
    y = torch.tensor(rng.normal(0.0, 0.6, size=(n, h)), dtype=torch.float64)

    comp = w3e.compose_location_coherent_quantiles_fp64(
        mu, gaps, ls, cross_horizon_scale_floor=floor_r, detach_mu_a=True
    )
    q = comp["quantiles"]
    sig = comp["sigma"]

    # 1. Exact 0.00% crossing (strictly increasing along K)
    assert bool((torch.diff(q, dim=-1) > 0.0).all())
    # 2. Exact w_pl mean == mu_a to ~1e-12
    w_pl = torch.tensor(w3e.compute_piecewise_linear_mean_weights_fp64(), dtype=torch.float64)
    q_mean = (q * w_pl.view(1, 1, 9)).sum(dim=-1)
    assert float((q_mean - mu).abs().max()) < 1e-12
    # 3. Cross-horizon smooth dispersion floor sigma_h >= floor_r * sigma_{h-1}
    if floor_r > 0.0:
        assert bool((sig[:, 1:] >= floor_r * sig[:, :-1] - 1e-12).all())
    # 4. Exact CRPS non-negativity, shift-equivariance, scale-homogeneity & point-mass identity
    c0 = w3e.crps_piecewise_linear_exact_fp64(q, y)
    c_shift = w3e.crps_piecewise_linear_exact_fp64(q + shift, y + shift)
    c_scale = w3e.crps_piecewise_linear_exact_fp64(q * scale, y * scale)
    assert bool((c0 >= 0.0).all())
    assert float((c_shift - c0).abs().max()) < 1e-11 * (1.0 + abs(shift))
    assert float((c_scale - scale * c0).abs().max()) < 1e-11 * (1.0 + scale)
    # Degenerate point-mass Q(u) = mu -> CRPS == |y - mu| to machine epsilon
    q_pt = mu.unsqueeze(-1).expand(n, h, 9)
    c_pt = w3e.crps_piecewise_linear_exact_fp64(q_pt, y)
    assert float((c_pt - (y - mu).abs()).abs().max()) < 1e-11


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    tail_poison=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    sigma_fade=st.floats(min_value=0.005, max_value=0.10, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_06_hypothesis_dtaci_seal04_core_isolation_and_simplex(
    tail_poison: float, sigma_fade: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    dt_clean = w3e.Lag2DtACIQuantileConformal3E(
        family="F1", n_groups=4, sigma_fade=sigma_fade, use_dtaci=True
    )
    dt_poison = w3e.Lag2DtACIQuantileConformal3E(
        family="F1", n_groups=4, sigma_fade=sigma_fade, use_dtaci=True
    )
    # Also test single-eta collapse parity (`use_dtaci=False`)
    dt_single = w3e.Lag2DtACIQuantileConformal3E(
        family="F1", n_groups=4, fixed_eta=0.05, use_dtaci=False
    )

    n_core, n_tail = 6, 6
    n = n_core + n_tail
    is_core = np.array([True] * n_core + [False] * n_tail, dtype=np.bool_)
    aids = np.arange(100, 100 + n, dtype=np.int64)
    gids = np.arange(n, dtype=np.int64) % 4
    base_offsets = np.linspace(-2.0, 2.0, 9, dtype=np.float64)[None, :]

    realized_clean: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    realized_poison: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    # 8 trading sessions (step by 7 days to guarantee weekday lag >= 2 every time)
    for step in range(8):
        cur_d = 17200 + step * 7
        mat_d = cur_d + 4
        mu = rng.normal(0.0, 0.2, size=(n,))
        sig = rng.uniform(0.5, 1.5, size=(n,))
        q_c = mu[:, None] + sig[:, None] * base_offsets
        q_p = q_c.copy()
        q_p[~is_core] += tail_poison

        r_c = dt_clean.issue_and_register(
            cur_day=cur_d,
            mat_day=mat_d,
            q_base_9=q_c,
            mu_a=mu,
            scale_s=sig,
            asset_ids=aids,
            is_core=is_core,
            group_ids=gids,
            origin_session_idx=step,
            mat_session_idx=step + 2,
        )
        r_p = dt_poison.issue_and_register(
            cur_day=cur_d,
            mat_day=mat_d,
            q_base_9=q_p,
            mu_a=mu,
            scale_s=sig,
            asset_ids=aids,
            is_core=is_core,
            group_ids=gids,
            origin_session_idx=step,
            mat_session_idx=step + 2,
        )
        r_s = dt_single.issue_and_register(
            cur_day=cur_d,
            mat_day=mat_d,
            q_base_9=q_c,
            mu_a=mu,
            scale_s=sig,
            asset_ids=aids,
            is_core=is_core,
            group_ids=gids,
            origin_session_idx=step,
            mat_session_idx=step + 2,
        )
        # 0.00% crossing on issued quantiles
        assert bool(np.all(np.diff(r_c["quantiles_9"], axis=1) >= -1e-15))
        assert bool(np.all(np.diff(r_s["quantiles_9"], axis=1) >= -1e-15))
        # SEAL-04: LITERAL 0-ULP Core output invariance under arbitrary Tail poison!
        assert np.array_equal(
            r_c["quantiles_9"][is_core].view(np.uint64),
            r_p["quantiles_9"][is_core].view(np.uint64),
        )

        y_c = mu + sig * rng.normal(0.0, 1.2, size=(n,))
        y_p = y_c.copy()
        y_p[~is_core] += tail_poison * 2.0
        realized_clean[cur_d] = (aids, y_c)
        realized_poison[cur_d] = (aids, y_p)

        dt_clean.update_matured(
            cur_day=cur_d, realized_by_origin_day=realized_clean, cur_session_idx=step
        )
        dt_poison.update_matured(
            cur_day=cur_d, realized_by_origin_day=realized_poison, cur_session_idx=step
        )
        dt_single.update_matured(
            cur_day=cur_d, realized_by_origin_day=realized_clean, cur_session_idx=step
        )

    # SEAL-04: LITERAL 0-ULP Core expert bank & simplex invariance!
    assert np.array_equal(
        dt_clean.b_core_experts.view(np.uint64), dt_poison.b_core_experts.view(np.uint64)
    )
    assert np.array_equal(dt_clean.w_core.view(np.uint64), dt_poison.w_core.view(np.uint64))
    # Expert simplex conservation & fading floor
    assert abs(float(np.sum(dt_clean.w_core)) - 1.0) < 1e-14
    assert bool(np.all(dt_clean.w_core >= (sigma_fade / 5.0) - 1e-12))
    assert dt_single.w_core.shape == (1,) and float(dt_single.w_core[0]) == 1.0


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    kappa_val=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_07_hypothesis_100pct_abstention_bounds_and_coherence(kappa_val: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 40
    abst = w3e.Proper100PctEpistemicAbstention3E(family="F3")
    # Inject a known admitted partition config to test exact algebraic invariants over random draws
    abst.partition_params[17] = w3e._PartitionAbstentionParams(
        admitted=True,
        beta_u=np.zeros((4,), dtype=np.float64),
        ctrl_mean=np.zeros((3,), dtype=np.float64),
        ctrl_std=np.ones((3,), dtype=np.float64),
        s_u=1.0,
        kappa_epi=kappa_val,
        kappa_exec=kappa_val,
        diagnostics={"admitted": True},
    )
    w_pl = w3e.compute_piecewise_linear_mean_weights_fp64()
    z_base = np.linspace(-2.0, 2.0, 9, dtype=np.float64)
    z_base = z_base - float(z_base @ w_pl)

    mu_mkt = rng.normal(0.0, 0.2, size=(n,))
    mu_cs = rng.normal(0.0, 0.5, size=(n,))
    mu_a = mu_mkt + mu_cs
    sig = rng.uniform(0.1, 2.0, size=(n,))
    q9 = mu_a[:, None] + sig[:, None] * z_base[None, :]
    u_raw = rng.normal(0.5, 1.5, size=(n,))
    liq = rng.uniform(10.0, 1e6, size=(n,))
    cov = rng.uniform(0.5, 1.0, size=(n,))
    vm = np.ones((n,), dtype=np.bool_)
    vm[0] = False
    mu_a[0] = -0.0

    res = abst.apply_forecast_shrinkage(
        mu_a=mu_a,
        mu_mkt=mu_mkt,
        quantiles_9=q9,
        raw_epistemic=u_raw,
        sigma_ref=sig,
        liq_adv=liq,
        coverage=cov,
        valid_mask=vm,
    )
    g = abst.compute_exposure_dampener(
        raw_epistemic=u_raw, sigma_ref=sig, liq_adv=liq, coverage=cov, valid_mask=vm
    )
    # 100%-universe denominator preserved (zero dropped eligible rows!)
    assert res["n_evaluated"] == res["n_eligible"] == n - 1
    # Row 0 invalid preserves exact -0.0
    assert res["mu_abst"][0].view(np.uint64) == np.float64(-0.0).view(np.uint64)
    # Monotone prior shrinkage toward mu_mkt & strictly positive exposure dampener <= 1
    assert bool(np.all(np.abs(res["mu_abst"][vm] - mu_mkt[vm]) <= np.abs(mu_cs[vm]) + 1e-12))
    assert bool(np.all((g[vm] > 0.0) & (g[vm] <= 1.0)))
    # Exact w_pl mean coherence & 0.00% crossing preserved!
    assert float(np.max(np.abs((res["quantiles_abst_9"][vm] @ w_pl) - res["mu_abst"][vm]))) < 1e-12
    assert bool(np.all(np.diff(res["quantiles_abst_9"][vm], axis=1) > 0.0))


# =============================================================================
# 6. Pillar 3E-2 + 3E-4: LP-FT, AS6-08, Split Clip, Fisher-L2-SP & Frozen RL
# =============================================================================


class _ToyFamilyTrunk(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=True)
        self.router = nn.Linear(d, 4, bias=False)
        self.omega = nn.Parameter(torch.ones(d) * 0.1)
        self.r1 = nn.Parameter(torch.ones(4, d))  # F5 TabM rank-1 adapter
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x) + 0.01 * self.omega)


def test_08_lpft_as608_split_clip_fisher_l2sp_and_frozen_rl_guard() -> None:
    # 1. Exact AS6-08 across all 5/5 standalone families F1..F5
    for fam in w3e.CANONICAL_FAMILIES:
        rec = w3e.get_wave3e_family_sft_recipe(fam)
        assert abs(rec.muon_lr_scale * rec.wd_muon - rec.weight_decay) < 1e-15
        trunk = _ToyFamilyTrunk(16)
        head = nn.Linear(16, 4)
        groups = w3e.build_wave3e_family_optimizer_groups(
            fam, list(trunk.named_parameters()), list(head.named_parameters())
        )
        all_ids = [id(p) for g in groups for p in g["params"]]
        assert len(all_ids) == len(set(all_ids))  # INV-156 single ownership!
        for g in groups:
            if g["use_muon"]:
                assert abs(g["lr"] * g["weight_decay"] - rec.lr_trunk * rec.weight_decay) < 1e-15
        if fam == "F2":
            pole_g = [g for g in groups if "poles" in g["name"]]
            assert len(pole_g) == 1 and abs(pole_g[0]["lr"] - rec.lr_trunk * 0.5) < 1e-15
        if fam == "F3":
            rt_g = [g for g in groups if "router" in g["name"]]
            assert len(rt_g) == 1 and abs(rt_g[0]["lr"] - rec.lr_trunk * 0.5) < 1e-15

    # 2. Clean 2-phase LP-FT + Split Clip + BEMA idempotency
    trunk = _ToyFamilyTrunk(16)
    head = nn.Linear(16, 4)
    drv = w3e.CleanTwoPhaseLPFTDriver3E(family="F1")
    w_trunk_init = trunk.proj.weight.detach().clone()

    opt_lp = drv.start_phase2a_lp([trunk], [head])
    assert opt_lp is not None and drv.opt_a is None and drv.ft_step == 0
    assert all(not p.requires_grad for p in trunk.parameters())
    x = torch.randn((8, 16))
    (head(trunk(x)).square().mean()).backward()
    opt_lp.step()
    opt_lp.zero_grad(set_to_none=True)
    # Trunk literally untouched during LP!
    assert torch.equal(_bits_f32(trunk.proj.weight), _bits_f32(w_trunk_init))

    # Transition to Phase 2b FT: opt_lp destroyed, fresh opt_a with 0 stale state!
    opt_a = drv.transition_to_phase2b_ft([trunk], [head], total_ft_steps=20)
    assert opt_a is not None and drv.opt_lp is None and len(opt_a.state) == 0
    assert all(p.requires_grad for p in trunk.parameters())

    # Split grad clip: 100x readout spike MUST leave trunk grad bit-exact untouched!
    trunk.proj.weight.grad = torch.full_like(trunk.proj.weight, 0.05)  # norm ~ 0.8 < 2.0
    head.weight.grad = torch.full_like(head.weight, 50.0)  # norm ~ 400 >> 0.5
    t_grad_before = _bits_f32(trunk.proj.weight.grad).clone()
    w3e.clip_trunk_and_readout_grads_split_(
        list(trunk.parameters()), list(head.parameters()), max_norm_trunk=2.0, max_norm_readout=0.5
    )
    assert torch.equal(_bits_f32(trunk.proj.weight.grad), t_grad_before)
    assert abs(float(head.weight.grad.norm()) - 0.5) < 1e-5

    # Warmup -> Plateau -> WSD 1-sqrt + BEMA idempotent commit
    t_m0, h_m0, cool0 = drv.apply_ft_step_schedule_(0)
    assert t_m0 < h_m0 and not cool0
    for st_i in range(1, 20):
        drv.apply_ft_step_schedule_(st_i)
        with torch.no_grad():
            trunk.proj.weight.add_(0.001)
        drv.update_bema_tail_(list(trunk.parameters()))
    assert drv.in_wsd_cooldown is True
    assert drv.commit_bema_eval_(list(trunk.parameters())) is True
    snap_after_1 = _bits_f32(trunk.proj.weight).clone()
    assert drv.commit_bema_eval_(list(trunk.parameters())) is True
    assert torch.equal(_bits_f32(trunk.proj.weight), snap_after_1)  # Idempotent!

    # 3. Decoupled Fisher-L2-SP: protects high-Fisher coords, exempts F3 router & F5 TabM .r1!
    for fam, exempt_name in (("F3", "router.weight"), ("F5", "r1")):
        tr = _ToyFamilyTrunk(8)
        anc = w3e.DiagonalFisherL2SPAnchor3E(family=fam, lambda_0=1.0)
        g2 = {
            id(tr.proj.weight): torch.cat(
                [torch.full((4, 8), 100.0), torch.full((4, 8), 0.01)], dim=0
            )
        }
        # Inject one NaN in grad_sq to verify finiteness resilience
        g2[id(tr.proj.weight)][0, 0] = float("nan")
        anc.snapshot_ssl_fisher(list(tr.named_parameters()), g2, n_batches=4)
        assert "proj.weight" in anc.anchored_param_names
        assert exempt_name not in anc.anchored_param_names

        with torch.no_grad():
            tr.proj.weight.add_(1.0)
            tr.router.weight.add_(1.0)
            tr.r1.add_(1.0)
        w_after_drift = tr.proj.weight.detach().clone()
        rt_after_drift = _bits_f32(tr.router.weight).clone()
        r1_after_drift = _bits_f32(tr.r1).clone()

        lrs = {id(p): 0.05 for p in tr.parameters()}
        lam_start = anc.apply_decoupled_proximal_step_(
            list(tr.parameters()), anchor_lr_by_param_id=lrs, progress_u=0.0
        )
        assert abs(lam_start - 1.0) < 1e-12
        assert abs(anc.current_lambda(1.0) - 0.30) < 1e-12  # 70% linear decay!
        # High-Fisher rows [1..3] pulled strictly harder back toward SSL than low-Fisher [4..7]!
        pull_hi = float((w_after_drift[1:4] - tr.proj.weight.detach()[1:4]).mean())
        pull_lo = float((w_after_drift[4:8] - tr.proj.weight.detach()[4:8]).mean())
        assert pull_hi > 5.0 * pull_lo
        assert torch.isfinite(tr.proj.weight).all()
        if fam == "F3":
            assert torch.equal(_bits_f32(tr.router.weight), rt_after_drift)
        if fam == "F5":
            assert torch.equal(_bits_f32(tr.r1), r1_after_drift)

    # 4. FrozenSFTPredictorGuard3E: catches 1-ULP tamper!
    guard = w3e.FrozenSFTPredictorGuard3E(family="F2")
    tr_g = _ToyFamilyTrunk(8)
    digest = guard.freeze_and_seal([tr_g])
    assert len(digest) == 64
    assert guard.verify_unmodified([tr_g])["unmodified"] is True
    with torch.no_grad():
        val0 = float(tr_g.proj.weight[0, 0].item())
        tr_g.proj.weight[0, 0] = float(np.nextafter(np.float32(val0), np.float32(val0 + 1.0)))
    with pytest.raises(w3e.SealViolationError, match="SFT_TO_RL_PREDICTOR_MUTATED"):
        guard.verify_unmodified([tr_g])

    # Pillar-2 DFL-SFT dual gate rejects MSE/CRPS degradation > 0.5%
    base_m = {"composite_score": 1.0, "mse": 1.0, "crps": 0.5}
    assert (
        w3e.evaluate_pillar2_dfl_sft_dual_gate(
            base_m, {"composite_score": 1.2, "mse": 1.003, "crps": 0.501}
        )["accepted"]
        is True
    )
    assert (
        w3e.evaluate_pillar2_dfl_sft_dual_gate(
            base_m, {"composite_score": 1.5, "mse": 1.02, "crps": 0.500}
        )["accepted"]
        is False
    )


# =============================================================================
# 7. `N = 15,000` `O(N)` Scale Test Across All 9 Canonical FM-8 Partitions
# =============================================================================


def test_09_scale_n15000_all_9_fm8_partitions() -> None:
    torch.manual_seed(7)
    n = 15_000
    d = 16
    codes = w3e.FM8_LEGAL_CODES
    pids = torch.tensor([codes[i % len(codes)] for i in range(n)], dtype=torch.int64)
    adv = torch.exp(torch.randn(n, dtype=torch.float32) * 2.0 + 12.0)
    vm = torch.ones(n, dtype=torch.bool)

    t0 = time.perf_counter()
    sw_kish = w3e.compute_two_stratum_kish_weights_fp64(adv, valid_mask=vm, fm8_partition_ids=pids)
    ortho = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F1", d_model=d, n_horizons=4)
    crps_m = w3e.MultiHorizonCoherentProperLoss3E(family="F1", n_horizons=4)

    h = torch.randn((n, d), dtype=torch.float32, requires_grad=True)
    y = torch.randn((n, 4), dtype=torch.float32)
    gaps = torch.zeros((n, 4, 8), dtype=torch.float32, requires_grad=True)
    ls = torch.zeros((n, 4), dtype=torch.float32, requires_grad=True)

    out_a = ortho(h, y, weights_kish=sw_kish, valid_mask=vm, fm8_partition_ids=pids)
    out_b = crps_m(
        mu_a=out_a["mu_total"],
        raw_gaps=gaps,
        raw_log_sigma=ls,
        targets_nh=y,
        weights_kish=sw_kish,
        valid_mask=vm,
        fm8_partition_ids=pids,
    )
    (out_a["loss_total"] + out_b["loss_crps"]).backward()
    elapsed = time.perf_counter() - t0

    assert elapsed < 30.0, f"N=15,000 O(N) forward+backward too slow: {elapsed:.2f}s"
    assert torch.isfinite(out_a["loss_total"]) and torch.isfinite(out_b["loss_crps"])
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert gaps.grad is not None and torch.isfinite(gaps.grad).all()
    # Verify Core >= 90% / Tail <= 10% weight budget on every single partition!
    for code in codes:
        m_p = pids == code
        w_p = sw_kish[m_p]
        assert abs(float(w_p.sum()) - 1.0) < 1e-12
        top_k = min(500, max(64, int(m_p.sum()) // 4))
        top_w = float(torch.topk(w_p, top_k).values.sum())
        assert abs(top_w - 0.90) < 1e-10


# =============================================================================
# 8. Paired Synthetic Low-SNR SSL->SFT + CRPS + FP + DtACI + 100%-Abstention Proofs
# =============================================================================


def test_10_paired_synthetic_empirical_proofs() -> None:
    # -------------------------------------------------------------------------
    # Proof A: SSL -> SFT Epoch-2 Impulse Killed & Lower OOS MSE via Pillar 3E-2 + 3E-1
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    d_in, d_h = 24, 16
    # True cross-sectional subspace is 4-D latent factor learned during SSL
    w_true_enc = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, d_h))
    w_true_alpha = np.zeros((d_h,), dtype=np.float64)
    w_true_alpha[:4] = np.array([0.8, -0.7, 0.6, -0.5])

    def _gen_session(n_assets: int, mkt_shock_std: float) -> tuple[torch.Tensor, torch.Tensor]:
        x = rng.normal(0.0, 1.0, size=(n_assets, d_in))
        z = np.tanh(x @ w_true_enc)
        alpha = z @ w_true_alpha
        mkt_shock = rng.normal(0.0, mkt_shock_std)
        y = mkt_shock + alpha + rng.normal(0.0, 0.8, size=(n_assets,))
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y[:, None], dtype=torch.float32),
        )

    train_batches = [_gen_session(64, mkt_shock_std=2.5) for _ in range(40)]
    val_batches = [_gen_session(128, mkt_shock_std=2.5) for _ in range(25)]

    # Construct SSL-pretrained trunk close to true latent encoder
    torch.manual_seed(99)
    ssl_trunk_state = {
        "0.weight": torch.tensor(w_true_enc.T, dtype=torch.float32),
        "0.bias": torch.zeros(d_h, dtype=torch.float32),
    }

    def _eval_cs_mse(trunk_m: nn.Module, head_m: nn.Module) -> float:
        mses: list[float] = []
        with torch.no_grad():
            for xb, yb in val_batches:
                pred = head_m(trunk_m(xb))
                p_cs = pred - pred.mean(dim=0, keepdim=True)
                y_cs = yb - yb.mean(dim=0, keepdim=True)
                mses.append(float((p_cs - y_cs).square().mean().item()))
        return float(np.mean(mses))

    # Legacy baseline: un-warmed full-LR raw coupled MSE with 10x Epoch-2 unfreeze impulse!
    torch.manual_seed(11)
    tr_leg = nn.Sequential(nn.Linear(d_in, d_h), nn.Tanh())
    tr_leg.load_state_dict(ssl_trunk_state)
    hd_leg = nn.Linear(d_h, 1)
    nn.init.normal_(hd_leg.weight, std=1.0)  # Fresh random readout!
    opt_leg = torch.optim.SGD(list(tr_leg.parameters()) + list(hd_leg.parameters()), lr=0.05)
    # Simulate Epoch-2 10x SF-Muon impulse on first unfreeze step + coupled raw MSE
    for step_i, (xb, yb) in enumerate(train_batches):
        opt_leg.zero_grad()
        loss_raw = (hd_leg(tr_leg(xb)) - yb).square().mean()
        loss_raw.backward()
        if step_i == 0:
            for g in opt_leg.param_groups:
                g["lr"] = 0.50  # Exact 10x D1 impulse!
        else:
            for g in opt_leg.param_groups:
                g["lr"] = 0.05
        opt_leg.step()
        if step_i == 0:
            leg_ep2_step1_mse = _eval_cs_mse(tr_leg, hd_leg)
    leg_final_mse = _eval_cs_mse(tr_leg, hd_leg)

    # Wave 3E: Clean 2-phase LP-FT + PythagoreanOrthoLossA + Split Clip + Decaying Fisher-L2-SP!
    torch.manual_seed(11)
    tr_3e = nn.Sequential(nn.Linear(d_in, d_h), nn.Tanh())
    tr_3e.load_state_dict(ssl_trunk_state)
    ortho_3e = w3e.MultiHorizonPythagoreanOrthoLossA3E(
        family="F1", d_model=d_h, n_horizons=1, horizon_weights=(1.0,)
    )
    # Snapshot SSL Fisher (high on SSL encoder weights)
    anc_3e = w3e.DiagonalFisherL2SPAnchor3E(family="F1", lambda_0=0.5)
    anc_3e.snapshot_ssl_fisher(
        list(tr_3e.named_parameters()),
        {id(tr_3e[0].weight): torch.ones_like(tr_3e[0].weight)},
        n_batches=1,
    )
    drv_3e = w3e.CleanTwoPhaseLPFTDriver3E(family="F1")
    opt_lp = drv_3e.start_phase2a_lp([tr_3e], [ortho_3e], lr_head_lp=0.05)
    assert opt_lp is not None
    for xb, yb in train_batches[:20]:
        opt_lp.zero_grad()
        out = ortho_3e(tr_3e(xb), yb)
        out["loss_total"].backward()
        opt_lp.step()

    opt_ft = drv_3e.transition_to_phase2b_ft([tr_3e], [ortho_3e], total_ft_steps=len(train_batches))
    assert opt_ft is not None
    for step_i, (xb, yb) in enumerate(train_batches):
        drv_3e.apply_ft_step_schedule_(step_i)
        opt_ft.zero_grad()
        out = ortho_3e(tr_3e(xb), yb)
        out["loss_total"].backward()
        w3e.clip_trunk_and_readout_grads_split_(
            list(tr_3e.parameters()), list(ortho_3e.parameters())
        )
        opt_ft.step()
        anc_3e.apply_decoupled_proximal_step_(
            list(tr_3e.parameters()),
            anchor_lr_by_param_id=w3e.extract_anchor_lrs_from_optimizer(opt_ft),
            progress_u=float(step_i) / float(len(train_batches)),
        )
        if step_i == 0:
            w3e_ep2_step1_mse = _eval_cs_mse(tr_3e, ortho_3e.cs_head)
    w3e_final_mse = _eval_cs_mse(tr_3e, ortho_3e.cs_head)

    assert w3e_ep2_step1_mse < 0.5 * leg_ep2_step1_mse
    assert w3e_final_mse < leg_final_mse

    # -------------------------------------------------------------------------
    # Proof B: Multi-Horizon CRPS_PL (`h=0..3`) Beats `h=0`-Only + FP 2-Param Calibrator
    # -------------------------------------------------------------------------
    torch.manual_seed(77)
    n_tr, n_va = 256, 256
    true_sig = torch.tensor([0.3, 0.8, 1.4, 2.2], dtype=torch.float64)
    y_tr = torch.randn((n_tr, 4), dtype=torch.float64) * true_sig[None, :]
    y_va = torch.randn((n_va, 4), dtype=torch.float64) * true_sig[None, :]
    mu_z = torch.zeros((n_tr, 4), dtype=torch.float64)
    mu_va = torch.zeros((n_va, 4), dtype=torch.float64)

    def _fit_crps(h0_only: bool) -> float:
        gaps_p = nn.Parameter(torch.zeros((1, 4, 8), dtype=torch.float64))
        ls_p = nn.Parameter(torch.full((1, 4), -1.5, dtype=torch.float64))
        opt = torch.optim.Adam([gaps_p, ls_p], lr=0.08)
        m_loss = w3e.MultiHorizonCoherentProperLoss3E(family="F1", n_horizons=4)
        for _ in range(60):
            opt.zero_grad()
            out = m_loss(
                mu_a=mu_z,
                raw_gaps=gaps_p.expand(n_tr, 4, 8),
                raw_log_sigma=ls_p.expand(n_tr, 4),
                targets_nh=y_tr,
            )
            loss_v = out["loss_crps_per_horizon"][0] if h0_only else out["loss_crps"]
            loss_v.backward()
            opt.step()
        with torch.no_grad():
            ev = m_loss(
                mu_a=mu_va,
                raw_gaps=gaps_p.expand(n_va, 4, 8),
                raw_log_sigma=ls_p.expand(n_va, 4),
                targets_nh=y_va,
            )
            return float(ev["loss_crps_per_horizon"][1:].mean().item())

    crps_5_21_h0_only = _fit_crps(h0_only=True)
    crps_5_21_multi = _fit_crps(h0_only=False)
    assert crps_5_21_multi < 0.85 * crps_5_21_h0_only

    # CausalFP2ParamCalibrator3E: cures overconfident/shifted regime logits on OOS!
    n_fp = 800
    raw_l = rng.normal(0.0, 1.5, size=(n_fp, 4, 3))
    # True regime is softer temperature T_true=2.2 and survival shift b_true=+0.5
    true_l = raw_l / 2.2
    true_l[..., 2] += 0.5
    # Sample exact competing-risks outcomes from true_l
    p_step = np.exp(true_l - np.max(true_l, axis=-1, keepdims=True))
    p_step /= np.sum(p_step, axis=-1, keepdims=True)
    oc_fp = np.zeros(n_fp, dtype=np.int64)
    hs_fp = np.zeros(n_fp, dtype=np.int64)
    for i in range(n_fp):
        hit = False
        for s in range(4):
            draw = int(rng.choice(3, p=p_step[i, s]))
            if draw == 0:
                oc_fp[i], hs_fp[i], hit = w3e.FP_OUTCOME_UP_HIT, s, True
                break
            if draw == 1:
                oc_fp[i], hs_fp[i], hit = w3e.FP_OUTCOME_DOWN_HIT, s, True
                break
        if not hit:
            oc_fp[i], hs_fp[i] = w3e.FP_OUTCOME_SURVIVE, 3

    fp_cal = w3e.CausalFP2ParamCalibrator3E(family="F1")
    diag_fp = fp_cal.fit_cal_stage2(
        hazard_logits=raw_l[:400],
        fp_outcome=oc_fp[:400],
        fp_hit_step=hs_fp[:400],
        mat_days=np.full(400, 17900, dtype=np.int64),
        fit_end_day=18000,
    )
    assert diag_fp[17]["accepted"] is True
    cal_va = fp_cal.transform_logits(raw_l[400:])
    raw_nll_va, raw_b3_va, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        raw_l[400:], oc_fp[400:], hs_fp[400:], np.ones(400), inv_t=1.0, b_surv=0.0
    )
    cal_nll_va, cal_b3_va, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        cal_va, oc_fp[400:], hs_fp[400:], np.ones(400), inv_t=1.0, b_surv=0.0
    )
    assert cal_nll_va < raw_nll_va - 0.05
    assert cal_b3_va < raw_b3_va - 0.01

    # -------------------------------------------------------------------------
    # Proof C: Lag-2 `DtACI` (`K=5`) Beats Fixed `eta=0.05` Across Calm -> 4x Crash Switch!
    # -------------------------------------------------------------------------
    taus_np = np.asarray(w3e.QUANTILE_LEVELS_9, dtype=np.float64)
    z_norm = np.array([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
    dt_adapt = w3e.Lag2DtACIQuantileConformal3E(family="F1", n_groups=1, use_dtaci=True)
    dt_fixed = w3e.Lag2DtACIQuantileConformal3E(
        family="F1", n_groups=1, fixed_eta=0.05, use_dtaci=False
    )
    realized_d: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    aids_c = np.arange(20, dtype=np.int64)
    core_c = np.ones(20, dtype=np.bool_)
    crps_adapt_crash: list[float] = []
    crps_fixed_crash: list[float] = []

    for step in range(45):
        cur_d = 17200 + step * 7
        mat_d = cur_d + 4
        # Base quantiles always assume sigma=1.0; true sigma jumps 1.0 -> 4.5 at step 20!
        q0 = np.tile(z_norm[None, :], (20, 1))
        out_ad = dt_adapt.issue_and_register(
            cur_day=cur_d,
            mat_day=mat_d,
            q_base_9=q0,
            mu_a=np.zeros(20),
            scale_s=np.ones(20),
            asset_ids=aids_c,
            is_core=core_c,
            origin_session_idx=step,
            mat_session_idx=step + 2,
        )
        out_fx = dt_fixed.issue_and_register(
            cur_day=cur_d,
            mat_day=mat_d,
            q_base_9=q0,
            mu_a=np.zeros(20),
            scale_s=np.ones(20),
            asset_ids=aids_c,
            is_core=core_c,
            origin_session_idx=step,
            mat_session_idx=step + 2,
        )
        true_vol = 1.0 if step < 20 else 4.5
        y_now = rng.normal(0.0, true_vol, size=(20,))
        if step >= 22:
            crps_adapt_crash.append(
                float(np.mean(w3e._crps_pl_np_fp64(out_ad["quantiles_9"], y_now, taus_np)))
            )
            crps_fixed_crash.append(
                float(np.mean(w3e._crps_pl_np_fp64(out_fx["quantiles_9"], y_now, taus_np)))
            )
        realized_d[cur_d] = (aids_c, y_now)
        dt_adapt.update_matured(
            cur_day=cur_d, realized_by_origin_day=realized_d, cur_session_idx=step
        )
        dt_fixed.update_matured(
            cur_day=cur_d, realized_by_origin_day=realized_d, cur_session_idx=step
        )

    # During crash onset, DtACI shifts mass onto fast experts (gamma >= 0.12) & lowers crash CRPS!
    assert float(np.mean(crps_adapt_crash)) < float(np.mean(crps_fixed_crash))
    assert float(dt_adapt.w_core[3:].sum()) > float(dt_adapt.w_core[:2].sum())

    # -------------------------------------------------------------------------
    # Proof D: 100%-Universe Epistemic Abstention Lowers 100%-Universe OOS MSE & CRPS
    #          AND Stays 0-ULP No-Op Under Pure Aleatoric Null (`<= 2 / 25` FPR)!
    # -------------------------------------------------------------------------
    w_pl = w3e.compute_piecewise_linear_mean_weights_fp64()
    z_c = z_norm - float(z_norm @ w_pl)

    def _make_epistemic_dataset(
        r: np.random.Generator, n_obs: int, *, true_ood_signal: bool
    ) -> dict[str, np.ndarray]:
        days_arr = np.repeat(np.arange(17500, 17500 + n_obs // 20, dtype=np.int64), 20)
        sig = np.exp(r.normal(-2.5, 0.5, size=(n_obs,)))
        liq = np.exp(r.normal(14.0, 1.0, size=(n_obs,)))
        cov = r.uniform(0.7, 1.0, size=(n_obs,))
        mkt = r.normal(0.0, 0.01, size=(n_obs,))
        # True vol-orthogonal OOD indicator (independent of sigma, liq, coverage!)
        ood = r.exponential(1.0, size=(n_obs,))
        if true_ood_signal:
            # On high-OOD assets, forecast alpha is badly biased/overconfident!
            alpha_true = r.normal(0.0, 0.5 * sig)
            mu_cs = alpha_true + (ood * 1.4 * sig) * r.choice([-1.0, 1.0], size=(n_obs,))
            u_raw = 1.5 * np.log(sig) + 2.5 * ood + r.normal(0.0, 0.3, size=(n_obs,))
        else:
            # PURE ALEATORIC NULL: raw score is ONLY log(sigma) + pure noise!
            alpha_true = r.normal(0.0, 0.5 * sig)
            mu_cs = alpha_true + r.normal(0.0, 0.5 * sig)
            u_raw = 2.0 * np.log(sig) - 0.3 * np.log1p(liq) + r.normal(0.0, 1.0, size=(n_obs,))
        y = mkt + alpha_true + r.normal(0.0, sig)
        mu_a = mkt + mu_cs
        q9 = mu_a[:, None] + sig[:, None] * z_c[None, :]
        return {
            "days": days_arr,
            "u": u_raw,
            "mu_a": mu_a,
            "mu_mkt": mkt,
            "q9": q9,
            "y": y,
            "sig": sig,
            "liq": liq,
            "cov": cov,
        }

    # True OOD case: MUST pass all 3 gates & lower 100%-universe OOS MSE AND CRPS!
    cal_ood = _make_epistemic_dataset(np.random.default_rng(101), 1600, true_ood_signal=True)
    dev_ood = _make_epistemic_dataset(np.random.default_rng(202), 1600, true_ood_signal=True)
    abst_ood = w3e.Proper100PctEpistemicAbstention3E(family="F5")
    d_ood = abst_ood.fit_cal_stage2(
        days=cal_ood["days"],
        mat_days=cal_ood["days"] + 2,
        raw_epistemic=cal_ood["u"],
        mu_a=cal_ood["mu_a"],
        mu_mkt=cal_ood["mu_mkt"],
        quantiles_9=cal_ood["q9"],
        targets=cal_ood["y"],
        sigma_ref=cal_ood["sig"],
        liq_adv=cal_ood["liq"],
        coverage=cal_ood["cov"],
        fit_end_day=18000,
    )
    assert d_ood[17]["admitted"] is True
    assert float(d_ood[17]["kappa_epi"]) > 0.05
    res_dev = abst_ood.apply_forecast_shrinkage(
        mu_a=dev_ood["mu_a"],
        mu_mkt=dev_ood["mu_mkt"],
        quantiles_9=dev_ood["q9"],
        raw_epistemic=dev_ood["u"],
        sigma_ref=dev_ood["sig"],
        liq_adv=dev_ood["liq"],
        coverage=dev_ood["cov"],
    )
    assert res_dev["n_evaluated"] == res_dev["n_eligible"] == 1600
    mse_raw = float(np.mean((dev_ood["mu_a"] - dev_ood["y"]) ** 2))
    mse_abst = float(np.mean((res_dev["mu_abst"] - dev_ood["y"]) ** 2))
    crps_raw = float(np.mean(w3e._crps_pl_np_fp64(dev_ood["q9"], dev_ood["y"], taus_np)))
    crps_abst = float(
        np.mean(w3e._crps_pl_np_fp64(res_dev["quantiles_abst_9"], dev_ood["y"], taus_np))
    )
    assert mse_abst < mse_raw
    assert crps_abst < crps_raw

    # Pure Aleatoric Null across 25 seeds -> Type-I false admission rate <= 2/25!
    false_admits = 0
    for s_null in range(25):
        cal_null = _make_epistemic_dataset(
            np.random.default_rng(5000 + s_null), 1000, true_ood_signal=False
        )
        abst_n = w3e.Proper100PctEpistemicAbstention3E(family="F1")
        dn = abst_n.fit_cal_stage2(
            days=cal_null["days"],
            mat_days=cal_null["days"] + 2,
            raw_epistemic=cal_null["u"],
            mu_a=cal_null["mu_a"],
            mu_mkt=cal_null["mu_mkt"],
            quantiles_9=cal_null["q9"],
            targets=cal_null["y"],
            sigma_ref=cal_null["sig"],
            liq_adv=cal_null["liq"],
            coverage=cal_null["cov"],
            fit_end_day=18000,
        )
        if dn[17]["admitted"]:
            false_admits += 1
        else:
            # Verify literal 0-ULP no-op when un-admitted!
            out_n = abst_n.apply_forecast_shrinkage(
                mu_a=cal_null["mu_a"],
                mu_mkt=cal_null["mu_mkt"],
                quantiles_9=cal_null["q9"],
                raw_epistemic=cal_null["u"],
                sigma_ref=cal_null["sig"],
                liq_adv=cal_null["liq"],
                coverage=cal_null["cov"],
            )
            assert np.array_equal(
                out_n["mu_abst"].view(np.uint64), cal_null["mu_a"].view(np.uint64)
            )
    assert false_admits <= 2, f"Null Type-I FPR too high: {false_admits}/25"
    print(
        f"\n[WAVE3E_PROOF] "
        f"ep2_step1_mse: leg={leg_ep2_step1_mse:.4f} -> w3e={w3e_ep2_step1_mse:.4f} | "
        f"final_mse: leg={leg_final_mse:.4f} -> w3e={w3e_final_mse:.4f} | "
        f"crps_5_21d: h0_only={crps_5_21_h0_only:.4f} -> multi={crps_5_21_multi:.4f} | "
        f"fp_nll: raw={raw_nll_va:.4f} -> cal={cal_nll_va:.4f} "
        f"brier3: raw={raw_b3_va:.4f} -> cal={cal_b3_va:.4f} | "
        f"dtaci_crash_crps: fixed={float(np.mean(crps_fixed_crash)):.4f} -> "
        f"dtaci={float(np.mean(crps_adapt_crash)):.4f} | "
        f"abst100_mse: raw={mse_raw:.6f} -> abst={mse_abst:.6f} "
        f"abst100_crps: raw={crps_raw:.6f} -> abst={crps_abst:.6f} | "
        f"null_fpr={false_admits}/25"
    )


def test_11_real_schedulefree_muon_integration_and_fm8_calibrator_isolation() -> None:
    """Verify real `ScheduleFreeMuonOptimizer` synchronized Phase-2b handoff + FM-8 cal 0-ULP."""
    from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer
    from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs

    enforce_strict_ieee_fp32_knobs()
    torch.manual_seed(123)
    trunk = _ToyFamilyTrunk(16)
    head = nn.Linear(16, 4)
    drv = w3e.CleanTwoPhaseLPFTDriver3E(family="F3")
    opt_lp = drv.start_phase2a_lp([trunk], [head])
    assert opt_lp is not None
    for _ in range(3):
        opt_lp.zero_grad(set_to_none=True)
        head(trunk(torch.randn(8, 16))).square().mean().backward()
        opt_lp.step()

    opt_a = drv.transition_to_phase2b_ft(
        [trunk],
        [head],
        total_ft_steps=16,
        optimizer_factory=lambda gs: ScheduleFreeMuonOptimizer(
            gs, betas=(0.9, 0.95), warmup_steps=0
        ),
    )
    assert isinstance(opt_a, ScheduleFreeMuonOptimizer)
    # Every single param (trunk AND readout) starts Phase 2b with fresh empty state (`weight_sum=0`)
    assert len(opt_a.state) == 0
    # Verify AS6-08 on live ScheduleFreeMuonOptimizer param groups
    rec = w3e.get_wave3e_family_sft_recipe("F3")
    for g in opt_a.param_groups:
        if g.get("use_muon", False):
            assert abs(g["lr"] * g["weight_decay"] - rec.lr_trunk * rec.weight_decay) < 1e-15

    # Run full FT steps including WSD cooldown + BEMA trigger on real ScheduleFreeMuonOptimizer!
    for step_i in range(16):
        drv.apply_ft_step_schedule_(step_i)
        opt_a.zero_grad(set_to_none=True)
        head(trunk(torch.randn(8, 16))).square().mean().backward()
        w3e.clip_trunk_and_readout_grads_split_(list(trunk.parameters()), list(head.parameters()))
        opt_a.step()
    assert drv.in_wsd_cooldown is True
    assert getattr(opt_a, "_in_wsd_cooldown", False) is True
    opt_a.eval()
    assert all(torch.isfinite(p).all() for p in list(trunk.parameters()) + list(head.parameters()))

    # Verify CausalFP2ParamCalibrator3E literal 0-ULP FM-8 isolation across partitions (17 vs 35)!
    rng = np.random.default_rng(777)
    n_p = 200
    l17 = rng.normal(0.0, 1.5, size=(n_p, 3, 3))
    l35 = rng.normal(0.0, 1.5, size=(n_p, 3, 3))
    oc17 = rng.integers(0, 3, size=(n_p,), dtype=np.int64)
    hs17 = rng.integers(0, 3, size=(n_p,), dtype=np.int64)
    oc35_a = rng.integers(0, 3, size=(n_p,), dtype=np.int64)
    hs35_a = rng.integers(0, 3, size=(n_p,), dtype=np.int64)
    # Poison partition 35 completely in run B!
    l35_b = np.full_like(l35, float("nan"))
    pids = np.array([17] * n_p + [35] * n_p, dtype=np.int64)

    cal_a = w3e.CausalFP2ParamCalibrator3E(family="F1", active_fm8_codes=(17, 35))
    cal_b = w3e.CausalFP2ParamCalibrator3E(family="F1", active_fm8_codes=(17, 35))
    cal_a.fit_cal_stage2(
        hazard_logits=np.concatenate([l17, l35], axis=0),
        fp_outcome=np.concatenate([oc17, oc35_a], axis=0),
        fp_hit_step=np.concatenate([hs17, hs35_a], axis=0),
        mat_days=np.full(2 * n_p, 17900, dtype=np.int64),
        fit_end_day=18000,
        fm8_partition_ids=pids,
    )
    cal_b.fit_cal_stage2(
        hazard_logits=np.concatenate([l17, l35_b], axis=0),
        fp_outcome=np.concatenate([oc17, oc35_a], axis=0),
        fp_hit_step=np.concatenate([hs17, hs35_a], axis=0),
        mat_days=np.full(2 * n_p, 17900, dtype=np.int64),
        fit_end_day=18000,
        fm8_partition_ids=pids,
    )
    assert cal_a.params_by_partition[17] == cal_b.params_by_partition[17]
    out_a = cal_a.transform_logits(l17, fm8_partition_ids=np.full(n_p, 17, dtype=np.int64))
    out_b = cal_b.transform_logits(l17, fm8_partition_ids=np.full(n_p, 17, dtype=np.int64))
    assert np.array_equal(out_a.view(np.uint64), out_b.view(np.uint64))


def test_12_round2_neon_and_carbon_p0_kills_and_m13_brier3_gate() -> None:
    """Permanent regression kill-suite for ALL `#1015 NEON_HOLD` + `#1023 CARBON_HOLD` + `M13`."""
    from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer
    from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs

    enforce_strict_ieee_fp32_knobs()

    # 1. `NEON-P0-01` + `CARBON-P0-04`: bool-in-float-list, secondary/OFF fp16/MaskedArray/>u8!
    with pytest.raises(TypeError, match="STRICT_NONBOOL_VIOLATION"):
        w3e._require_safe_np_fp_array([True, 0.5], "mu_a")
    with pytest.raises(TypeError, match="STRICT_NONBOOL_VIOLATION"):
        w3e._require_safe_np_int64_1d([True, 17000], 2, "days")

    ortho_off = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F1", d_model=4, enabled=False)
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        ortho_off(
            torch.zeros((4, 4), dtype=torch.float32),
            torch.zeros((4, 4), dtype=torch.float32),
            passthrough_mu=torch.zeros((4, 4), dtype=torch.float16),
        )

    dt_off = w3e.Lag2DtACIQuantileConformal3E(family="F1", enabled=False)
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        dt_off.issue_and_register(
            cur_day=17200,
            mat_day=17204,
            q_base_9=np.zeros((4, 9), dtype=np.float64),
            mu_a=np.zeros(4, dtype=np.float16),
            scale_s=np.ones(4, dtype=np.float64),
            asset_ids=np.arange(4, dtype=np.int64),
            is_core=np.ones(4, dtype=np.bool_),
        )

    fp_cal = w3e.CausalFP2ParamCalibrator3E(family="F1")
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        fp_cal.fit_cal_stage2(
            hazard_logits=np.zeros((4, 3, 3), dtype=np.float64),
            fp_outcome=np.zeros(4, dtype=np.int64),
            fp_hit_step=np.zeros(4, dtype=np.int64),
            fit_end_day=18000,
            weights_kish=np.ones(4, dtype=np.float16),
        )
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        fp_cal.fit_cal_stage2(
            hazard_logits=np.zeros((4, 3, 3), dtype=np.float64),
            fp_outcome=np.zeros(4, dtype=np.int64),
            fp_hit_step=np.zeros(4, dtype=np.int64),
            fit_end_day=18000,
            weights_kish=np.ma.array(np.ones(4, dtype=np.float64)),
        )

    abst_off = w3e.Proper100PctEpistemicAbstention3E(family="F1", enabled=False)
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        abst_off.apply_forecast_shrinkage(
            mu_a=np.zeros(4, dtype=np.float64),
            mu_mkt=np.zeros(4, dtype=np.float16),
            quantiles_9=np.zeros((4, 9), dtype=np.float64),
            raw_epistemic=np.zeros(4, dtype=np.float64),
            sigma_ref=np.ones(4, dtype=np.float64),
            liq_adv=np.ones(4, dtype=np.float64),
            coverage=np.ones(4, dtype=np.float64),
        )
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        abst_off.compute_exposure_dampener(
            raw_epistemic=np.zeros(4, dtype=np.float64),
            sigma_ref=np.ma.array(np.ones(4, dtype=np.float64)),
            liq_adv=np.ones(4, dtype=np.float64),
            coverage=np.ones(4, dtype=np.float64),
        )

    # DtACI update_matured rejects >u8 2**64-1 wrap & fp16/MaskedArray realized values!
    dt_live = w3e.Lag2DtACIQuantileConformal3E(family="F1")
    dt_live.issue_and_register(
        cur_day=17200,
        mat_day=17204,
        q_base_9=np.tile(np.linspace(-1.0, 1.0, 9), (4, 1)),
        mu_a=np.zeros(4, dtype=np.float64),
        scale_s=np.ones(4, dtype=np.float64),
        asset_ids=np.arange(4, dtype=np.int64),
        is_core=np.ones(4, dtype=np.bool_),
        origin_session_idx=0,
        mat_session_idx=2,
    )
    with pytest.raises(ValueError, match="UNSIGNED_INT64_OVERFLOW"):
        dt_live.update_matured(
            cur_day=17206,
            cur_session_idx=2,
            realized_by_origin_day={
                17200: (
                    np.array([(1 << 64) - 1, 1, 2, 3], dtype=">u8"),
                    np.zeros(4, dtype=np.float64),
                )
            },
        )
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        dt_live.update_matured(
            cur_day=17206,
            cur_session_idx=2,
            realized_by_origin_day={
                17200: (np.arange(4, dtype=np.int64), np.zeros(4, dtype=np.float16))
            },
        )

    # 2. `CARBON-P0-03`: bool cap/days, Mode-B feedback_finalized_through, Reserve span & dup tail!
    with pytest.raises(TypeError):
        w3e.Lag2DtACIQuantileConformal3E(family="F1", max_allowed_day=True)  # type: ignore[arg-type]
    with pytest.raises(w3e.SealViolationError, match="MODE_B_VIOLATION"):
        dt_live.update_matured(
            cur_day=17206,
            cur_session_idx=2,
            realized_by_origin_day={},
            feedback_finalized_through=w3e.MODE_B_EPOCH_DAY,
        )
    dt_span = w3e.Lag2DtACIQuantileConformal3E(family="F1")
    with pytest.raises(w3e.SealViolationError, match="RESERVE_SPANNING_MAT_DAY_VIOLATION"):
        dt_span.issue_and_register(
            cur_day=13148,
            mat_day=14610,
            q_base_9=np.zeros((4, 9), dtype=np.float64),
            mu_a=np.zeros(4, dtype=np.float64),
            scale_s=np.ones(4, dtype=np.float64),
            asset_ids=np.arange(4, dtype=np.int64),
            is_core=np.ones(4, dtype=np.bool_),
        )
    dt_tail = w3e.Lag2DtACIQuantileConformal3E(family="F1")
    dt_tail.issue_and_register(
        cur_day=18626,
        mat_day=18630,
        q_base_9=np.zeros((4, 9), dtype=np.float64),
        mu_a=np.zeros(4, dtype=np.float64),
        scale_s=np.ones(4, dtype=np.float64),
        asset_ids=np.arange(4, dtype=np.int64),
        is_core=np.ones(4, dtype=np.bool_),
    )
    with pytest.raises(w3e.CausalityViolationError, match="DUPLICATE_CONFORMAL_ORIGIN_DAY"):
        dt_tail.issue_and_register(
            cur_day=18626,
            mat_day=18630,
            q_base_9=np.zeros((4, 9), dtype=np.float64),
            mu_a=np.zeros(4, dtype=np.float64),
            scale_s=np.ones(4, dtype=np.float64),
            asset_ids=np.arange(4, dtype=np.int64),
            is_core=np.ones(4, dtype=np.bool_),
        )

    # 3. `NEON-P0-02` + `CARBON-P0-01`: exact segment matching, Wave 3D roles, G5, 4D SF-Muon safe!
    p_wgate = nn.Parameter(torch.randn(8, 8))
    p_dbias = nn.Parameter(torch.randn(8, 8))
    p_xout = nn.Parameter(torch.randn(8, 8))
    p_rls_out = nn.Parameter(torch.randn(8, 8))
    p_r1_proj = nn.Parameter(torch.randn(8, 8))
    p_tabm_r1 = nn.Parameter(torch.randn(4, 8))
    p_conv4d = nn.Parameter(torch.randn(4, 4, 3, 3))
    p_row1 = nn.Parameter(torch.randn(1, 8))
    p_zero = nn.Parameter(torch.zeros(8, 8))
    p_zero._v15_zero_init = True  # type: ignore[attr-defined]
    p_f1_tag = nn.Parameter(torch.randn(8, 8))
    p_f1_tag._v15_param_role = "f1_zero_init_gates_and_heads"  # type: ignore[attr-defined]
    p_f1_nd = nn.Parameter(torch.randn(8, 8))
    p_f1_nd._v15_param_role = "f1_scalars_spheres_norms_biases_no_decay"  # type: ignore[attr-defined]
    p_anchors = nn.Parameter(torch.randn(8, 16))
    p_dmem = nn.Parameter(torch.randn(8, 8))

    g_f1 = w3e.build_wave3e_family_optimizer_groups(
        "F1",
        [
            ("peri_ffn_1.w_gate.weight", p_wgate),
            ("depth_bias_proj.weight", p_dbias),
            ("conv4d.weight", p_conv4d),
            ("row1.weight", p_row1),
            ("zero_proj.weight", p_zero),
            ("delta_mem.q_proj.weight", p_dmem),
            ("tagged_gate.weight", p_f1_tag),
            ("tagged_sphere.weight", p_f1_nd),
        ],
        [],
    )
    by_name_f1 = {g["name"]: g["params"] for g in g_f1}
    assert any(p is p_wgate for p in by_name_f1["F1_trunk_muon"])
    assert any(p is p_dbias for p in by_name_f1["F1_trunk_muon"])
    assert all(p is not p_conv4d for p in by_name_f1["F1_trunk_muon"])
    assert all(p is not p_row1 for p in by_name_f1["F1_trunk_muon"])
    assert all(p is not p_zero for p in by_name_f1["F1_trunk_muon"])
    assert all(p is not p_dmem for p in by_name_f1["F1_trunk_muon"])
    assert all(p is not p_f1_tag for p in by_name_f1["F1_trunk_muon"])
    assert any(p is p_f1_nd for p in by_name_f1["F1_trunk_adamw_nodecay"])
    # Live ScheduleFreeMuonOptimizer MUST step cleanly with 4D + (1, 8) params present!
    opt_live_sf = ScheduleFreeMuonOptimizer(g_f1, betas=(0.9, 0.95), warmup_steps=0)
    for g in opt_live_sf.param_groups:
        for p in g["params"]:
            p.grad = torch.ones_like(p) * 0.01
    opt_live_sf.step()

    g_f3 = w3e.build_wave3e_family_optimizer_groups(
        "F3",
        [("xattn_blocks.0.out_proj.weight", p_xout), ("rls_head.out_proj.weight", p_rls_out)],
        [],
    )
    by_name_f3 = {g["name"]: g["params"] for g in g_f3}
    assert any(p is p_xout for p in by_name_f3["F3_trunk_muon"])
    assert any(p is p_rls_out for p in by_name_f3["F3_trunk_adamw_nodecay"])

    g_f4 = w3e.build_wave3e_family_optimizer_groups(
        "F4", [("signal_bank.cluster_anchors", p_anchors)], []
    )
    assert g_f4[0]["name"] == "F4_trunk_adamw_nodecay" and g_f4[0]["weight_decay"] == 0.0

    # Fisher exemptions: F3 w_gate & F5 r1_proj stay ANCHORED; F3 router & F5 tabm.r1 UNANCHORED!
    anc_f3 = w3e.DiagonalFisherL2SPAnchor3E(family="F3")
    assert anc_f3.is_param_exempt("moe.w_gate_shared", p_wgate) is False
    assert anc_f3.is_param_exempt("moe.w_gate.weight", p_wgate) is False
    assert anc_f3.is_param_exempt("moe.router.weight", p_wgate) is True
    anc_f5 = w3e.DiagonalFisherL2SPAnchor3E(family="F5")
    assert anc_f5.is_param_exempt("encoder.r1_proj.weight", p_r1_proj) is False
    assert anc_f5.is_param_exempt("tabm.r1", p_tabm_r1) is True

    # 4. `NEON-P0-03` + `CARBON-P0-02`: tie-avg AURC == 0, 0-ULP h2->h1, rank vol, mat_days!
    tie_aurc = w3e._compute_aurc_metrics_fp64(np.linspace(0.01, 1.0, 200), np.zeros(200))
    assert abs(tie_aurc["delta_aurc"]) < 1e-15

    rng = np.random.default_rng(31415)
    n_c = 200
    d_c = np.array([17500] * 50 + [17520] * 50 + [17560] * 50 + [17600] * 50, dtype=np.int64)
    sig_c = np.array([0.01] * 170 + list(np.linspace(0.02, 0.10, 30)), dtype=np.float64)
    liq_c = rng.uniform(1e4, 1e6, size=n_c)
    cov_c = rng.uniform(0.8, 1.0, size=n_c)
    u_a = rng.normal(0.0, 1.0, size=n_c)
    u_b = u_a.copy()
    u_b[150:] = rng.normal(50.0, 20.0, size=50)  # Poison ONLY future b2!
    mu_c = rng.normal(0.0, 0.02, size=n_c)
    mkt_c = np.zeros(n_c, dtype=np.float64)
    q_c = mu_c[:, None] + sig_c[:, None] * np.linspace(-2.0, 2.0, 9)[None, :]
    y_a = rng.normal(0.0, 0.05, size=n_c)
    y_b = y_a.copy()
    y_b[150:] = rng.normal(5.0, 10.0, size=50)  # Poison ONLY future b2!

    ab1 = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    ab2 = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    d1 = ab1.fit_cal_stage2(
        days=d_c,
        mat_days=d_c + 2,
        raw_epistemic=u_a,
        mu_a=mu_c,
        mu_mkt=mkt_c,
        quantiles_9=q_c,
        targets=y_a,
        sigma_ref=sig_c,
        liq_adv=liq_c,
        coverage=cov_c,
        fit_end_day=18000,
    )
    d2 = ab2.fit_cal_stage2(
        days=d_c,
        mat_days=d_c + 2,
        raw_epistemic=u_b,
        mu_a=mu_c,
        mu_mkt=mkt_c,
        quantiles_9=q_c,
        targets=y_b,
        sigma_ref=sig_c,
        liq_adv=liq_c,
        coverage=cov_c,
        fit_end_day=18000,
    )
    # Past half `cov_h1` is LITERALLY 0-ULP invariant to perturbing future h2!
    assert d1[17]["cov_h1"] == d2[17]["cov_h1"]
    # Stage-2 mat_days Reserve-spanning rejected fail-closed!
    with pytest.raises(w3e.SealViolationError, match="RESERVE_SPANNING_MAT_DAY_VIOLATION"):
        ab1.fit_cal_stage2(
            days=np.full(n_c, 13148, dtype=np.int64),
            mat_days=np.full(n_c, 14610, dtype=np.int64),
            raw_epistemic=u_a,
            mu_a=mu_c,
            mu_mkt=mkt_c,
            quantiles_9=q_c,
            targets=y_a,
            sigma_ref=sig_c,
            liq_adv=liq_c,
            coverage=cov_c,
            fit_end_day=18000,
        )

    # 5. `NEON-P0-04`: NaN/Inf/negative anchor_lr rejected atomically (0 weight corruption!)
    lin_a = nn.Linear(4, 4)
    w_snap = _bits_f32(lin_a.weight).clone()
    anc_nan = w3e.DiagonalFisherL2SPAnchor3E(family="F1", lambda_0=0.5)
    anc_nan.snapshot_ssl_fisher(list(lin_a.named_parameters()), {}, n_batches=1)
    with pytest.raises(ValueError, match="NON_FINITE_HYPERPARAM"):
        anc_nan.apply_decoupled_proximal_step_(
            list(lin_a.parameters()),
            anchor_lr_by_param_id={id(lin_a.weight): float("nan")},
            progress_u=0.0,
        )
    assert torch.equal(_bits_f32(lin_a.weight), w_snap)

    # 6. `NEON-P0-05`: NaN `mu_mkt` on admitted partition preserves finite `mu_a`/`quantiles_9`!
    ab_mkt = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    ab_mkt.partition_params[17] = w3e._PartitionAbstentionParams(
        admitted=True,
        beta_u=np.zeros(4, dtype=np.float64),
        ctrl_mean=np.zeros(3, dtype=np.float64),
        ctrl_std=np.ones(3, dtype=np.float64),
        s_u=1.0,
        kappa_epi=1.0,
        kappa_exec=1.0,
        diagnostics={"admitted": True},
    )
    mu_fin = np.array([0.1, 0.2], dtype=np.float64)
    q_fin = np.tile(np.linspace(-1.0, 1.0, 9), (2, 1))
    res_mkt = ab_mkt.apply_forecast_shrinkage(
        mu_a=mu_fin,
        mu_mkt=np.array([float("nan"), 0.0], dtype=np.float64),
        quantiles_9=q_fin,
        raw_epistemic=np.array([2.0, 2.0], dtype=np.float64),
        sigma_ref=np.ones(2, dtype=np.float64),
        liq_adv=np.ones(2, dtype=np.float64),
        coverage=np.ones(2, dtype=np.float64),
    )
    assert res_mkt["mu_abst"][0] == mu_fin[0]
    assert np.all(np.isfinite(res_mkt["quantiles_abst_9"][0]))

    # 7. `NEON-P0-06` + `CARBON-P0-05`: child `.train()`, `base_lr` non-compounding, ON==OFF dtype!
    class _Nested(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 4)
            self.drop = nn.Dropout(0.1)

    m_nest = _Nested()
    g_nest = w3e.FrozenSFTPredictorGuard3E(family="F1")
    g_nest.freeze_and_seal([m_nest])
    m_nest.drop.train()
    with pytest.raises(w3e.SealViolationError, match="SFT_TO_RL_PREDICTOR_MUTATED"):
        g_nest.verify_unmodified([m_nest])

    drv_b = w3e.CleanTwoPhaseLPFTDriver3E(family="F1")
    tr_b = nn.Linear(4, 4)
    hd_b = nn.Linear(4, 2)
    opt_b = drv_b.transition_to_phase2b_ft(
        [tr_b],
        [hd_b],
        total_ft_steps=20,
        optimizer_factory=lambda gs: torch.optim.SGD(
            [{"params": g["params"], "lr": 1e-3, "role": g["role"]} for g in gs]
        ),
    )
    assert opt_b is not None
    drv_b.apply_ft_step_schedule_(0)  # t_mult = 0.5
    drv_b.apply_ft_step_schedule_(1)  # t_mult = 1.0 -> MUST restore exact 1e-3 (not 5e-4!)
    assert abs(float(opt_b.param_groups[0]["lr"]) - 1e-3) < 1e-12

    # ON vs OFF output dtype contract match on float32 inputs!
    h32 = torch.randn((8, 4), dtype=torch.float32)
    y32 = torch.randn((8, 4), dtype=torch.float32)
    g32 = torch.zeros((8, 4, 8), dtype=torch.float32)
    ls32 = torch.zeros((8, 4), dtype=torch.float32)
    o_on = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F1", d_model=4, enabled=True)
    o_off = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F1", d_model=4, enabled=False)
    assert o_on(h32, y32)["mu_total"].dtype == o_off(h32, y32)["mu_total"].dtype == torch.float32
    c_on = w3e.MultiHorizonCoherentProperLoss3E(family="F1", enabled=True)
    c_off = w3e.MultiHorizonCoherentProperLoss3E(family="F1", enabled=False)
    r_on = c_on(mu_a=y32, raw_gaps=g32, raw_log_sigma=ls32, targets_nh=y32)
    r_off = c_off(mu_a=y32, raw_gaps=g32, raw_log_sigma=ls32, targets_nh=y32)
    assert r_on["quantiles"].dtype == r_off["quantiles"].dtype == torch.float32
    assert r_on["sigma"].dtype == r_off["sigma"].dtype == torch.float32

    # 8. `M13` KILL-TEST (`NEON-TEST-01`): NLL strictly drops while Brier3 worsens -> MUST reject!
    # 105 confident correct (margin +1.6) + 15 sharp wrong (margin -6.0): softening T > 1 slashes
    # the 15 log-loss penalties while pushing the 105 correct probs toward 0.5 (raising Brier3!).
    n_m13 = 120
    l_m13 = np.full((n_m13, 1, 3), -30.0, dtype=np.float64)
    oc_m13 = np.full((n_m13,), w3e.FP_OUTCOME_UP_HIT, dtype=np.int64)
    hs_m13 = np.zeros((n_m13,), dtype=np.int64)
    l_m13[:105, 0, 0] = 1.6
    l_m13[:105, 0, 1] = 0.0
    l_m13[105:, 0, 0] = -6.0
    l_m13[105:, 0, 1] = 0.0

    cal_m13 = w3e.CausalFP2ParamCalibrator3E(family="F1")
    d_m13 = cal_m13.fit_cal_stage2(
        hazard_logits=l_m13,
        fp_outcome=oc_m13,
        fp_hit_step=hs_m13,
        mat_days=np.full(n_m13, 17900, dtype=np.int64),
        fit_end_day=18000,
    )
    # Verify Newton genuinely found a strictly lower NLL candidate whose Brier3 got WORSE!
    raw_nll_m, raw_b3_m, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        l_m13, oc_m13, hs_m13, np.ones(n_m13), inv_t=1.0, b_surv=0.0
    )
    soft_nll_m, soft_b3_m, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        l_m13, oc_m13, hs_m13, np.ones(n_m13), inv_t=0.25, b_surv=0.0
    )
    assert soft_nll_m < raw_nll_m - 0.1
    assert soft_b3_m > raw_b3_m + 0.01
    # Dual gate MUST reject (`accepted=False`) and emit literal 0-ULP passthrough!
    assert d_m13[17]["accepted"] is False
    assert cal_m13.params_by_partition[17] == (1.0, 0.0)
    assert np.array_equal(cal_m13.transform_logits(l_m13).view(np.uint64), l_m13.view(np.uint64))

    # 9. `R2-CARBON-P0-01`: Direct cross-module integration across ALL 5 real `wave3d_f{1..5}`
    #    bundles (`207/207` exact `use_muon` + `wd==0` agreement + poles/spheres/adapters + live
    #    `ScheduleFreeMuonOptimizer.step()` across all 5 families!).
    import mars_titan.v15.families.wave3d_f1_arch_learning_pieces as f1_mod
    import mars_titan.v15.families.wave3d_f2_arch_learning_pieces as f2_mod
    import mars_titan.v15.families.wave3d_f3_arch_learning_pieces as f3_mod
    import mars_titan.v15.families.wave3d_f4_arch_learning_pieces as f4_mod
    import mars_titan.v15.families.wave3d_f5_arch_learning_pieces as f5_mod

    m_f1 = f1_mod.F1Wave3DStandaloneCore(f1_mod.F1Wave3DConfig(hidden_dim=16, enabled=True))
    m_f2 = f2_mod.F2Wave3DArchBundle(f2_mod.F2Wave3DArchBundleConfig(hidden_dim=16, enabled=True))
    m_f3 = f3_mod.F3Wave3DArchBundle(f3_mod.F3Wave3DConfig(hidden_dim=16, enabled=True))
    m_f4 = f4_mod.F4Wave3DBreakthroughBlock(f4_mod.F4Wave3DBlockConfig(hidden_dim=16, enabled=True))
    m_f5 = f5_mod.F5Wave3DArchBundle(f5_mod.F5Wave3DConfig(hidden_dim=16, enabled=True))

    g_f2_nat, _ = f2_mod.build_f2_5group_optimizer_param_groups(m_f2)
    bundle_specs = (
        ("F1", m_f1, f1_mod.build_f1_optimizer_param_groups(m_f1)),
        ("F2", m_f2, g_f2_nat),
        ("F3", m_f3, f3_mod.classify_f3_wave3d_param_groups(m_f3)),
        ("F4", m_f4, m_f4.get_optimizer_param_groups()),
        ("F5", m_f5, f5_mod.partition_f5_wave3d_optimizer_groups(m_f5)),
    )
    for fam_k, mod_k, nat_groups in bundle_specs:
        nat_map = {
            id(p): (bool(g.get("use_muon", False)), float(g.get("weight_decay", 0.0)) == 0.0)
            for g in nat_groups
            for p in g["params"]
        }
        w3e_groups = w3e.build_wave3e_family_optimizer_groups(fam_k, mod_k.named_parameters(), [])
        w3e_map = {
            id(p): (
                g["name"],
                bool(g.get("use_muon", False)),
                float(g.get("weight_decay", 0.0)) == 0.0,
                float(g["lr"]),
            )
            for g in w3e_groups
            for p in g["params"]
        }
        anc_k = w3e.DiagonalFisherL2SPAnchor3E(family=fam_k, enabled=True)
        for p_name, p_val in mod_k.named_parameters():
            if not p_val.requires_grad:
                continue
            assert id(p_val) in nat_map and id(p_val) in w3e_map
            assert w3e_map[id(p_val)][1] == nat_map[id(p_val)][0], f"{fam_k} muon diff on {p_name}"
            assert w3e_map[id(p_val)][2] == nat_map[id(p_val)][1], f"{fam_k} wd==0 diff on {p_name}"
        if fam_k == "F2":
            p_map2 = dict(mod_k.named_parameters())
            rec_f2 = w3e.get_wave3e_family_sft_recipe("F2")
            for pole_n in ("ecd.omega_raw", "ecd.gamma_raw"):
                g_name, is_m, is_nd, lr_v = w3e_map[id(p_map2[pole_n])]
                assert g_name == "F2_trunk_poles_nodecay" and not is_m and is_nd
                assert abs(lr_v - 0.5 * rec_f2.lr_trunk) < 1e-12
            assert anc_k.is_param_exempt(
                "rmt_hypergraph.edge_queries", p_map2["rmt_hypergraph.edge_queries"]
            )
        elif fam_k == "F4":
            p_map4 = dict(mod_k.named_parameters())
            for ex_n in (
                "arsenal_mlp.tool_bias_in",
                "signal_bank.cluster_anchors",
                "arsenal_mlp.consensus.var_ctx_proj.weight",
                "arsenal_mlp.tool_probe",
            ):
                assert anc_k.is_param_exempt(ex_n, p_map4[ex_n])
        elif fam_k == "F5":
            p_map5 = dict(mod_k.named_parameters())
            assert anc_k.is_param_exempt("tabm_head.r_skip", p_map5["tabm_head.r_skip"])
            assert w3e_map[id(p_map5["tabm_head.w1"])][0] == "F5_trunk_muon"
            assert w3e_map[id(p_map5["diffx_mhc.g1_gate.weight"])][0] == "F5_trunk_adamw_decay"
        # Live ScheduleFreeMuonOptimizer MUST step cleanly on every real Wave 3D bundle!
        opt_real = ScheduleFreeMuonOptimizer(w3e_groups, betas=(0.9, 0.95), warmup_steps=0)
        for g in opt_real.param_groups:
            for p in g["params"]:
                p.grad = torch.ones_like(p) * 1e-4
        opt_real.step()

    # 10. `R2-CARBON-P0-02` + `R2-NEON-P0-01`: Pre-OFF Mode-B / >u8 seals, raw `actual_train_end`
    #     bool/float rejection, default `DEV_END_EPOCH_DAY` EVAL masking, and Reserve/pre-DS1 caps!
    with pytest.raises(w3e.SealViolationError, match="MODE_B_MAT_DAY_VIOLATION"):
        o_off(h32, y32, mat_days_h=(w3e.MODE_B_EPOCH_DAY,) * 4)
    with pytest.raises(w3e.SealViolationError, match="MODE_B_MAT_DAY_VIOLATION"):
        c_off(
            mu_a=y32,
            raw_gaps=g32,
            raw_log_sigma=ls32,
            targets_nh=y32,
            mat_days_h=(w3e.MODE_B_EPOCH_DAY,) * 4,
        )
    with pytest.raises(w3e.SealViolationError, match="MODE_B_MAT_DAY_VIOLATION"):
        c_off(
            mu_a=y32,
            raw_gaps=g32,
            raw_log_sigma=ls32,
            targets_nh=y32,
            fp_mat_day=w3e.MODE_B_EPOCH_DAY,
        )
    fp_lg32 = torch.zeros((4, 2, 3), dtype=torch.float32)
    fp_oc64 = torch.zeros((4,), dtype=torch.int64)
    fp_hs64 = torch.zeros((4,), dtype=torch.int64)
    with pytest.raises(w3e.SealViolationError, match="MODE_B_MAT_DAY_VIOLATION"):
        w3e.compute_kish_fp_censored_nll_fp64(
            fp_lg32, fp_oc64, fp_hs64, mat_day=w3e.MODE_B_EPOCH_DAY, enabled=False
        )
    u8_bad = np.array([(1 << 64) - 1, 17, 17, 17], dtype=">u8")
    cal_off = w3e.CausalFP2ParamCalibrator3E(family="F1", enabled=False)
    with pytest.raises(ValueError, match="UNSIGNED_INT64_OVERFLOW"):
        cal_off.transform_logits(np.zeros((4, 2, 3), dtype=np.float64), fm8_partition_ids=u8_bad)
    ab_off = w3e.Proper100PctEpistemicAbstention3E(family="F1", enabled=False)
    with pytest.raises(ValueError, match="UNSIGNED_INT64_OVERFLOW"):
        ab_off.apply_forecast_shrinkage(
            mu_a=np.zeros(4, dtype=np.float64),
            mu_mkt=np.zeros(4, dtype=np.float64),
            quantiles_9=np.zeros((4, 9), dtype=np.float64),
            raw_epistemic=np.zeros(4, dtype=np.float64),
            sigma_ref=np.ones(4, dtype=np.float64),
            liq_adv=np.ones(4, dtype=np.float64),
            coverage=np.ones(4, dtype=np.float64),
            fm8_partition_ids=u8_bad,
        )
    with pytest.raises(ValueError, match="UNSIGNED_INT64_OVERFLOW"):
        ab_off.compute_exposure_dampener(
            raw_epistemic=np.zeros(4, dtype=np.float64),
            sigma_ref=np.ones(4, dtype=np.float64),
            liq_adv=np.ones(4, dtype=np.float64),
            coverage=np.ones(4, dtype=np.float64),
            fm8_partition_ids=u8_bad,
        )

    # `actual_train_end_day=True` / `17149.9` rejected, pre-DS1 `mat_days_h` rejected,
    # and `actual_train_end_day=None` masks `EVAL` (`18628 > DEV_END=18627`) to exact `0.0`!
    with pytest.raises(TypeError):
        o_on(h32, y32, mat_days_h=(17149,) * 4, actual_train_end_day=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        o_on(h32, y32, mat_days_h=(17149,) * 4, actual_train_end_day=17149.9)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        w3e.compute_kish_fp_censored_nll_fp64(
            fp_lg32, fp_oc64, fp_hs64, mat_day=17149, actual_train_end_day=True
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        c_on(
            mu_a=y32,
            raw_gaps=g32,
            raw_log_sigma=ls32,
            targets_nh=y32,
            mat_days_h=(17149,) * 4,
            actual_train_end_day=True,  # type: ignore[arg-type]
        )
    with pytest.raises(w3e.SealViolationError, match="PRE_DS1_MAT_DAY_VIOLATION"):
        o_on(h32, y32, mat_days_h=(w3e.MIN_VALID_EPOCH_DAY - 1,) * 4)
    with pytest.raises(w3e.SealViolationError, match="PRE_DS1_MAT_DAY_VIOLATION"):
        w3e.compute_kish_fp_censored_nll_fp64(
            fp_lg32, fp_oc64, fp_hs64, mat_day=w3e.MIN_VALID_EPOCH_DAY - 1
        )
    eval_day = w3e.DEV_END_EPOCH_DAY + 1
    assert float(o_on(h32, y32, mat_days_h=(eval_day,) * 4)["loss_total"].detach()) == 0.0
    assert (
        float(
            w3e.compute_kish_fp_censored_nll_fp64(fp_lg32, fp_oc64, fp_hs64, mat_day=eval_day)[
                "loss_fp_nll"
            ].detach()
        )
        == 0.0
    )
    assert (
        float(
            c_on(
                mu_a=y32,
                raw_gaps=g32,
                raw_log_sigma=ls32,
                targets_nh=y32,
                mat_days_h=(eval_day,) * 4,
            )["loss_crps"].detach()
        )
        == 0.0
    )
    with pytest.raises(w3e.SealViolationError, match="RESERVE_CAP_VIOLATION"):
        w3e.assert_discovery_day_sealed(13000, max_allowed_day=13500)
    with pytest.raises(w3e.SealViolationError, match="PRE_DS1_CAP_VIOLATION"):
        w3e.assert_discovery_day_sealed(13000, max_allowed_day=w3e.MIN_VALID_EPOCH_DAY - 1)
    with pytest.raises(w3e.SealViolationError, match="RESERVE_CAP_VIOLATION"):
        w3e.Lag2DtACIQuantileConformal3E(family="F1", max_allowed_day=13500)

    # 11. `R2-NEON-P0-02`: `Lag2DtACI` `ON == OFF` `np.float32` output dtype parity (normal & tail)!
    q32_dt = np.tile(np.linspace(-1.0, 1.0, 9, dtype=np.float32), (4, 1))
    mu32_dt = np.zeros(4, dtype=np.float32)
    s32_dt = np.ones(4, dtype=np.float32)
    aids_dt = np.arange(4, dtype=np.int64)
    core_dt = np.ones(4, dtype=np.bool_)
    dt_on32 = w3e.Lag2DtACIQuantileConformal3E(family="F1", enabled=True)
    dt_off32 = w3e.Lag2DtACIQuantileConformal3E(family="F1", enabled=False)
    r_dt_on = dt_on32.issue_and_register(
        cur_day=17200,
        mat_day=17204,
        q_base_9=q32_dt,
        mu_a=mu32_dt,
        scale_s=s32_dt,
        asset_ids=aids_dt,
        is_core=core_dt,
    )
    r_dt_tail = dt_on32.issue_and_register(
        cur_day=18626,
        mat_day=18630,
        q_base_9=q32_dt,
        mu_a=mu32_dt,
        scale_s=s32_dt,
        asset_ids=aids_dt,
        is_core=core_dt,
    )
    r_dt_off = dt_off32.issue_and_register(
        cur_day=17200,
        mat_day=17204,
        q_base_9=q32_dt,
        mu_a=mu32_dt,
        scale_s=s32_dt,
        asset_ids=aids_dt,
        is_core=core_dt,
    )
    assert r_dt_on["quantiles_9"].dtype == np.float32
    assert r_dt_tail["quantiles_9"].dtype == np.float32
    assert r_dt_off["quantiles_9"].dtype == np.float32


def test_13_round4_astra_team3_turn08_w3e_p0_01_to_10_and_mutant_kills() -> None:
    """Permanent kill-suite for ALL `10/10` Codex Turn-08 `W3E-P0-01..10` + temporal mutant."""
    # -------------------------------------------------------------------------
    # W3E-P0-01: Recursive nested `MaskedArray` & `np.bool_` rejection (ON & OFF)
    # -------------------------------------------------------------------------
    for en_flag in (True, False):
        dt_m = w3e.Lag2DtACIQuantileConformal3E(family="F1", enabled=en_flag)
        b_snap = dt_m.b_core_experts.copy()
        with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
            dt_m.issue_and_register(
                cur_day=17200,
                mat_day=17204,
                q_base_9=np.zeros((2, 9), dtype=np.float64),
                mu_a=np.zeros(2, dtype=np.float64),
                scale_s=np.ones(2, dtype=np.float64),
                asset_ids=np.array([1, 2], dtype=np.int64),
                is_core=[True, np.ma.array(True, mask=True)],  # type: ignore[arg-type]
            )
        assert dt_m._last_day is None and len(dt_m._ring) == 0
        assert np.array_equal(dt_m.b_core_experts, b_snap)
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        w3e.CausalFP2ParamCalibrator3E(family="F1").transform_logits(
            [[[np.ma.array(1.0, mask=True), 0.0, 0.0]]]  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="STRICT_NONBOOL_VIOLATION"):
        w3e._require_safe_np_fp_array([np.bool_(True), 0.3], "mu_a")
    with pytest.raises(TypeError, match="STRICT_NONBOOL_VIOLATION"):
        w3e._require_safe_np_int64_1d([np.bool_(True), 17], 2, "fm8")

    # -------------------------------------------------------------------------
    # W3E-P0-02 + Independent Surviving Temporal Mutant (`ord_t = np.arange(n_p)`)
    # -------------------------------------------------------------------------
    n_single = 80
    u_s = (np.arange(n_single) % 2).astype(np.float64)
    mu_s = 0.04 * u_s
    q_s = mu_s[:, None] + 0.01 * np.linspace(-2.0, 2.0, 9)[None, :]
    ab_single = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    d_single = ab_single.fit_cal_stage2(
        days=np.full(n_single, 17500, dtype=np.int64),
        mat_days=np.full(n_single, 17502, dtype=np.int64),
        raw_epistemic=u_s,
        mu_a=mu_s,
        mu_mkt=np.zeros(n_single, dtype=np.float64),
        quantiles_9=q_s,
        targets=np.zeros(n_single, dtype=np.float64),
        sigma_ref=np.full(n_single, 0.02, dtype=np.float64),
        liq_adv=np.full(n_single, 1e5, dtype=np.float64),
        coverage=np.ones(n_single, dtype=np.float64),
        fit_end_day=18000,
    )
    assert d_single[17]["admitted"] is False and float(d_single[17]["kappa_epi"]) == 0.0

    # Future NaN target `y[99]=NaN` -> `cov_h1` literally 0-ULP invariant AND admitted=False!
    rng2 = np.random.default_rng(777)
    d_100 = np.repeat(np.arange(17200, 17210, dtype=np.int64), 10)  # 10 dates x 10 rows
    u_100 = rng2.normal(0.0, 1.0, size=100)
    sig_100 = np.exp(rng2.normal(-2.5, 0.3, size=100))
    liq_100 = rng2.uniform(1e4, 1e6, size=100)
    cov_100 = rng2.uniform(0.7, 1.0, size=100)
    mu_100 = 0.04 * u_100
    mkt_100 = np.zeros(100, dtype=np.float64)
    q_100 = mu_100[:, None] + sig_100[:, None] * np.linspace(-2.0, 2.0, 9)[None, :]
    y_clean = rng2.normal(0.0, 0.02, size=100)
    y_nan99 = y_clean.copy()
    y_nan99[99] = float("nan")
    ab_c1 = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    ab_c2 = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    dc1 = ab_c1.fit_cal_stage2(
        days=d_100,
        mat_days=d_100 + 2,
        raw_epistemic=u_100,
        mu_a=mu_100,
        mu_mkt=mkt_100,
        quantiles_9=q_100,
        targets=y_clean,
        sigma_ref=sig_100,
        liq_adv=liq_100,
        coverage=cov_100,
        fit_end_day=18000,
    )
    dc2 = ab_c2.fit_cal_stage2(
        days=d_100,
        mat_days=d_100 + 2,
        raw_epistemic=u_100,
        mu_a=mu_100,
        mu_mkt=mkt_100,
        quantiles_9=q_100,
        targets=y_nan99,
        sigma_ref=sig_100,
        liq_adv=liq_100,
        coverage=cov_100,
        fit_end_day=18000,
    )
    assert math.isfinite(float(dc2[17]["cov_h1"]))
    assert all(
        math.isfinite(float(v))
        for v in dc2[17].values()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    )
    assert dc1[17]["cov_h1"] == dc2[17]["cov_h1"]
    assert dc2[17]["admitted"] is False and float(dc2[17]["missing_mandatory"]) == 1.0

    # Immature training label (`mat_train=17210 >= first_b2=17207`) MUST NOT alter `h2` (`cov_h2`)!
    mat_100 = d_100.copy()
    mat_100[50:60] = 17210  # Origin day 17205 (in b1), matures at 17210 >= first_b2 (17207)!
    y_imm_a = y_clean.copy()
    y_imm_b = y_clean.copy()
    y_imm_b[50:60] = 25.0  # Huge perturbation ONLY on immature rows!
    ab_im1 = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    ab_im2 = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    dim1 = ab_im1.fit_cal_stage2(
        days=d_100,
        mat_days=mat_100,
        raw_epistemic=u_100,
        mu_a=mu_100,
        mu_mkt=mkt_100,
        quantiles_9=q_100,
        targets=y_imm_a,
        sigma_ref=sig_100,
        liq_adv=liq_100,
        coverage=cov_100,
        fit_end_day=18000,
    )
    dim2 = ab_im2.fit_cal_stage2(
        days=d_100,
        mat_days=mat_100,
        raw_epistemic=u_100,
        mu_a=mu_100,
        mu_mkt=mkt_100,
        quantiles_9=q_100,
        targets=y_imm_b,
        sigma_ref=sig_100,
        liq_adv=liq_100,
        coverage=cov_100,
        fit_end_day=18000,
    )
    assert dim1[17]["cov_h2"] == dim2[17]["cov_h2"]

    # Reverse whole session blocks -> kills `ord_t = np.arange(n_p)` surviving temporal mutant!
    rev_idx = np.concatenate([np.arange(10 * k, 10 * (k + 1)) for k in reversed(range(10))])
    # Make early vs late signal strength distinct so reversing row order changes row-cut `cov_h1`!
    y_het = y_clean.copy()
    y_het[:50] = mu_100[:50] + 0.005 * u_100[:50]
    y_het[50:] = mu_100[50:] + 0.25 * u_100[50:]
    ab_fwd = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    ab_rev = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    dfwd = ab_fwd.fit_cal_stage2(
        days=d_100,
        mat_days=d_100 + 2,
        raw_epistemic=u_100,
        mu_a=mu_100,
        mu_mkt=mkt_100,
        quantiles_9=q_100,
        targets=y_het,
        sigma_ref=sig_100,
        liq_adv=liq_100,
        coverage=cov_100,
        fit_end_day=18000,
    )
    drev = ab_rev.fit_cal_stage2(
        days=d_100[rev_idx],
        mat_days=(d_100 + 2)[rev_idx],
        raw_epistemic=u_100[rev_idx],
        mu_a=mu_100[rev_idx],
        mu_mkt=mkt_100[rev_idx],
        quantiles_9=q_100[rev_idx],
        targets=y_het[rev_idx],
        sigma_ref=sig_100[rev_idx],
        liq_adv=liq_100[rev_idx],
        coverage=cov_100[rev_idx],
        fit_end_day=18000,
    )
    assert dfwd[17]["cov_h1"] == drev[17]["cov_h1"]
    assert dfwd[17]["cov_h2"] == drev[17]["cov_h2"]

    # -------------------------------------------------------------------------
    # W3E-P0-03: 100%-universe denominator exact under missing epistemic score
    # -------------------------------------------------------------------------
    n_400 = 400
    d_400 = np.repeat(np.arange(17500, 17540, dtype=np.int64), 10)
    u_400 = (np.arange(n_400) % 2).astype(np.float64)
    mu_400 = 0.04 * u_400
    mkt_400 = np.zeros(n_400, dtype=np.float64)
    q_400 = mu_400[:, None] + 0.01 * np.linspace(-2.0, 2.0, 9)[None, :]
    y_400 = np.zeros(n_400, dtype=np.float64)
    u_400[-20:] = float("nan")
    y_400[-20:] = -0.6
    ab_400 = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    d400 = ab_400.fit_cal_stage2(
        days=d_400,
        mat_days=d_400 + 2,
        raw_epistemic=u_400,
        mu_a=mu_400,
        mu_mkt=mkt_400,
        quantiles_9=q_400,
        targets=y_400,
        sigma_ref=np.full(n_400, 0.02, dtype=np.float64),
        liq_adv=np.full(n_400, 1e5, dtype=np.float64),
        coverage=np.ones(n_400, dtype=np.float64),
        fit_end_day=18000,
    )
    taus9 = np.asarray(w3e.QUANTILE_LEVELS_9, dtype=np.float64)
    true_base_400 = float(np.mean((mu_400 - y_400) ** 2)) + 0.5 * float(
        np.mean(w3e._crps_pl_np_fp64(q_400, y_400, taus9))
    )
    assert float(d400[17]["n_samples"]) == 400.0
    assert float(d400[17]["n_scored"]) == 380.0
    assert abs(float(d400[17]["base_100pct_obj"]) - true_base_400) < 1e-12
    # Non-tautological n_evaluated vs n_eligible when a valid row has NaN forecast
    mu_nan_row = mu_400[:4].copy()
    mu_nan_row[0] = float("nan")
    res_ev = ab_400.apply_forecast_shrinkage(
        mu_a=mu_nan_row,
        mu_mkt=mkt_400[:4],
        quantiles_9=q_400[:4],
        raw_epistemic=np.zeros(4, dtype=np.float64),
        sigma_ref=np.full(4, 0.02, dtype=np.float64),
        liq_adv=np.full(4, 1e5, dtype=np.float64),
        coverage=np.ones(4, dtype=np.float64),
        valid_mask=np.ones(4, dtype=np.bool_),
    )
    assert res_ev["n_eligible"] == 4 and res_ev["n_evaluated"] == 3

    # -------------------------------------------------------------------------
    # W3E-P0-04: Weekend implicit calendar + explicit session-index coherence
    # -------------------------------------------------------------------------
    dt_wk = w3e.Lag2DtACIQuantileConformal3E(family="F1")
    # 17200 = Fri 2017-02-03 -> 17202 = Sun 2017-02-05 (0 weekdays < 2!)
    with pytest.raises(w3e.CausalityViolationError, match="CONFORMAL_WEEKEND_LAG_VIOLATION"):
        dt_wk.issue_and_register(
            cur_day=17200,
            mat_day=17202,
            q_base_9=np.zeros((2, 9), dtype=np.float64),
            mu_a=np.zeros(2, dtype=np.float64),
            scale_s=np.ones(2, dtype=np.float64),
            asset_ids=np.array([1, 2], dtype=np.int64),
            is_core=np.ones(2, dtype=np.bool_),
        )
    assert dt_wk._last_day is None and len(dt_wk._ring) == 0
    # 17100 -> 17102 with explicit 0 -> 1_000_000 MUST be rejected before clock advance!
    with pytest.raises(w3e.CausalityViolationError, match="CONFORMAL_SESSION_DAY_INCOHERENT"):
        dt_wk.issue_and_register(
            cur_day=17100,
            mat_day=17102,
            q_base_9=np.zeros((2, 9), dtype=np.float64),
            mu_a=np.zeros(2, dtype=np.float64),
            scale_s=np.ones(2, dtype=np.float64),
            asset_ids=np.array([1, 2], dtype=np.int64),
            is_core=np.ones(2, dtype=np.bool_),
            origin_session_idx=0,
            mat_session_idx=1_000_000,
        )
    assert dt_wk._last_day is None and len(dt_wk._ring) == 0
    # Valid Fri 17200 -> Tue 17204 (2 weekdays) succeeds cleanly!
    r_tue = dt_wk.issue_and_register(
        cur_day=17200,
        mat_day=17204,
        q_base_9=np.zeros((2, 9), dtype=np.float64),
        mu_a=np.zeros(2, dtype=np.float64),
        scale_s=np.ones(2, dtype=np.float64),
        asset_ids=np.array([1, 2], dtype=np.int64),
        is_core=np.ones(2, dtype=np.bool_),
    )
    assert r_tue["registered"] is True

    # -------------------------------------------------------------------------
    # W3E-P0-05: Negative accept_tol rejected & FP32 shifted logits dual-gate!
    # -------------------------------------------------------------------------
    with pytest.raises(ValueError, match="accept_tol"):
        w3e.CausalFP2ParamCalibrator3E(family="F1", accept_tol=-0.2)
    l_sh32 = np.tile(np.array([[[4194304.0, 4194304.0, 4194305.0]]], dtype=np.float32), (88, 1, 1))
    oc_88 = np.array(
        [w3e.FP_OUTCOME_UP_HIT] * 20
        + [w3e.FP_OUTCOME_DOWN_HIT] * 20
        + [w3e.FP_OUTCOME_SURVIVE] * 48,
        dtype=np.int64,
    )
    hs_88 = np.zeros(88, dtype=np.int64)
    cal_sh = w3e.CausalFP2ParamCalibrator3E(family="F1")
    d_sh = cal_sh.fit_cal_stage2(
        hazard_logits=l_sh32,
        fp_outcome=oc_88,
        fp_hit_step=hs_88,
        mat_days=np.full(88, 17900, dtype=np.int64),
        fit_end_day=18000,
    )
    out_sh = cal_sh.transform_logits(l_sh32)
    assert out_sh.dtype == np.float32
    raw_nll_s, raw_b3_s, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        l_sh32.astype(np.float64), oc_88, hs_88, np.ones(88), inv_t=1.0, b_surv=0.0
    )
    dep_nll_s, dep_b3_s, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        out_sh.astype(np.float64), oc_88, hs_88, np.ones(88), inv_t=1.0, b_surv=0.0
    )
    assert d_sh[17]["accepted"] is True
    assert abs(dep_nll_s - float(d_sh[17]["cal_nll"])) < 1e-12
    assert abs(dep_b3_s - float(d_sh[17]["cal_brier3"])) < 1e-12
    assert dep_nll_s < raw_nll_s and dep_b3_s < raw_b3_s
    # Seeded FP32 (64, 2, 3) post-round dual-gate check (kills skip-rounding mutant 5.75e-10 drift!)
    rng_s0 = np.random.default_rng(0)
    l_64_32 = rng_s0.standard_normal((64, 2, 3)).astype(np.float32)
    oc_64 = np.array(
        [w3e.FP_OUTCOME_UP_HIT] * 16
        + [w3e.FP_OUTCOME_DOWN_HIT] * 16
        + [w3e.FP_OUTCOME_SURVIVE] * 32,
        dtype=np.int64,
    )
    hs_64 = np.zeros(64, dtype=np.int64)
    cal_64 = w3e.CausalFP2ParamCalibrator3E(family="F1")
    d_64 = cal_64.fit_cal_stage2(
        hazard_logits=l_64_32,
        fp_outcome=oc_64,
        fp_hit_step=hs_64,
        mat_days=np.full(64, 17900, dtype=np.int64),
        fit_end_day=18000,
    )
    out_64 = cal_64.transform_logits(l_64_32)
    dep_nll_64, dep_b3_64, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        out_64.astype(np.float64), oc_64, hs_64, np.ones(64), inv_t=1.0, b_surv=0.0
    )
    assert d_64[17]["accepted"] is True
    assert abs(dep_nll_64 - float(d_64[17]["cal_nll"])) < 1e-12
    assert abs(dep_b3_64 - float(d_64[17]["cal_brier3"])) < 1e-12

    # -------------------------------------------------------------------------
    # W3E-P0-06: `OrthoLossA.predict` rejects quadratic broadcast shapes ON/OFF!
    # -------------------------------------------------------------------------
    for en_flag in (True, False):
        o_sh = w3e.MultiHorizonPythagoreanOrthoLossA3E(
            family="F1", d_model=4, n_horizons=4, enabled=en_flag
        )
        h_s3 = torch.randn((3, 4), dtype=torch.float32)
        for bad_pt in (
            torch.zeros((3,), dtype=torch.float32),
            torch.zeros((3, 1, 1), dtype=torch.float32),
            torch.zeros((1, 3, 4), dtype=torch.float32),
        ):
            with pytest.raises(ValueError, match="passthrough_mu"):
                o_sh.predict(h_s3, passthrough_mu=bad_pt)

    # -------------------------------------------------------------------------
    # W3E-P0-07: True emitted MSE under partial NaN + F5 member blend identity!
    # -------------------------------------------------------------------------
    o_1h = w3e.MultiHorizonPythagoreanOrthoLossA3E(
        family="F5", d_model=1, n_horizons=1, horizon_weights=(1.0,)
    )
    with torch.no_grad():
        o_1h.cs_head.weight.fill_(1.0)
        o_1h.mkt_head.weight.zero_()
        o_1h.mkt_head.bias.zero_()
    h_ex = torch.tensor([[0.01], [0.01], [-0.02]], dtype=torch.float64, requires_grad=True)
    y_ex = torch.tensor([[0.0], [0.0], [float("nan")]], dtype=torch.float64)
    r_ex = o_1h(h_ex, y_ex)
    assert abs(float(r_ex["loss_direct_mse"].detach()) - 1e-4) < 1e-12
    assert abs(float(r_ex["loss_total"].detach()) - 1e-4) < 1e-12
    assert float(r_ex["pythagorean_residual"].detach()) < 1e-15
    assert (
        torch.autograd.grad(r_ex["loss_mkt"], h_ex, retain_graph=True, allow_unused=True)[0] is None
    )
    # F5 TabM-mini+ per-member blend with partial NaN horizon mask
    mem_ex = torch.randn((3, 4, 1), dtype=torch.float64, requires_grad=True)
    r_f5 = o_1h(h_ex, y_ex, member_mu_nkh=mem_ex, member_loss_weight=0.85)
    assert float(r_f5["pythagorean_residual"].detach()) < 1e-13
    assert (
        torch.autograd.grad(r_f5["loss_mkt"], mem_ex, retain_graph=True, allow_unused=True)[0]
        is None
    )

    # -------------------------------------------------------------------------
    # W3E-P0-08: Missing `fp_mat_day` & incomplete FP triples fail closed ON/OFF
    # -------------------------------------------------------------------------
    for en_flag in (True, False):
        c_fp = w3e.MultiHorizonCoherentProperLoss3E(family="F1", enabled=en_flag)
        mu_f = torch.zeros((2, 4), dtype=torch.float32)
        g_f = torch.zeros((2, 4, 8), dtype=torch.float32)
        ls_f = torch.zeros((2, 4), dtype=torch.float32)
        fpl_f = torch.zeros((2, 2, 3), dtype=torch.float32)
        fpo_f = torch.full((2,), w3e.FP_OUTCOME_SURVIVE, dtype=torch.int64)
        fph_f = torch.zeros((2,), dtype=torch.int64)
        with pytest.raises(w3e.CausalityViolationError, match="MISSING_FP_MAT_DAY"):
            c_fp(
                mu_a=mu_f,
                raw_gaps=g_f,
                raw_log_sigma=ls_f,
                targets_nh=mu_f,
                mat_days_h=(18628, 18632, 18640, 18653),
                fp_hazard_logits=fpl_f,
                fp_outcome=fpo_f,
                fp_hit_step=fph_f,
                fp_mat_day=None,
            )
        with pytest.raises(ValueError, match="INCOMPLETE_FP_TRIPLE"):
            c_fp(
                mu_a=mu_f,
                raw_gaps=g_f,
                raw_log_sigma=ls_f,
                targets_nh=mu_f,
                fp_hazard_logits=fpl_f,
            )
        with pytest.raises(TypeError, match="STRICT_BOOL_MASK_VIOLATION"):
            c_fp(
                mu_a=mu_f,
                raw_gaps=g_f,
                raw_log_sigma=ls_f,
                targets_nh=mu_f,
                fp_valid_mask=torch.ones(2, dtype=torch.float32),
            )
    c_fp_on = w3e.MultiHorizonCoherentProperLoss3E(family="F1", enabled=True)
    r_imm = c_fp_on(
        mu_a=torch.zeros((2, 4), dtype=torch.float32),
        raw_gaps=torch.zeros((2, 4, 8), dtype=torch.float32),
        raw_log_sigma=torch.zeros((2, 4), dtype=torch.float32),
        targets_nh=torch.zeros((2, 4), dtype=torch.float32),
        mat_days_h=(18628, 18632, 18640, 18653),
        fp_hazard_logits=torch.zeros((2, 2, 3), dtype=torch.float32),
        fp_outcome=torch.full((2,), w3e.FP_OUTCOME_SURVIVE, dtype=torch.int64),
        fp_hit_step=torch.zeros((2,), dtype=torch.int64),
        fp_mat_day=18628,
    )
    assert float(r_imm["loss_crps"].detach()) == 0.0 and float(r_imm["loss_fp_nll"].detach()) == 0.0

    # -------------------------------------------------------------------------
    # W3E-P0-09: Non-finite gradient clipping (`NaN`, `+Inf`, `-Inf` x FP32/FP64)
    # -------------------------------------------------------------------------
    for dt_c in (torch.float32, torch.float64):
        for bad_v in (float("nan"), float("inf"), float("-inf")):
            pt = nn.Parameter(torch.zeros(2, dtype=dt_c))
            pr = nn.Parameter(torch.zeros(2, dtype=dt_c))
            pt.grad = torch.tensor([1.0, bad_v], dtype=dt_c)
            pr.grad = torch.tensor([3.0, 4.0], dtype=dt_c)
            w3e.clip_trunk_and_readout_grads_split_(
                [pt], [pr], max_norm_trunk=2.0, max_norm_readout=0.5
            )
            assert torch.equal(pt.grad, torch.zeros(2, dtype=dt_c))
            assert torch.allclose(pr.grad, torch.tensor([0.3, 0.4], dtype=dt_c), atol=1e-6)

    # -------------------------------------------------------------------------
    # W3E-P0-10: Exhausted-iterator RL seal + empty seal + transactional Fisher!
    # -------------------------------------------------------------------------
    mod_it = nn.Linear(4, 2)
    with torch.no_grad():
        mod_it.weight.fill_(0.5)
    g_it = w3e.FrozenSFTPredictorGuard3E(family="F1")
    with pytest.raises(w3e.SealViolationError, match="EMPTY_SFT_PREDICTOR_SEAL"):
        g_it.freeze_and_seal([])
    with pytest.raises(w3e.SealViolationError, match="EMPTY_SFT_PREDICTOR_SEAL"):
        g_it.freeze_and_seal([nn.Identity()])
    dig_it = g_it.freeze_and_seal(iter([mod_it]))
    assert len(dig_it) == 64
    assert g_it.verify_unmodified(iter([mod_it]))["unmodified"] is True
    with torch.no_grad():
        mod_it.weight[0, 0] = 999.0
    with pytest.raises(w3e.SealViolationError, match="SFT_TO_RL_PREDICTOR_MUTATED"):
        g_it.verify_unmodified(iter([mod_it]))

    p_f1 = nn.Parameter(torch.ones(4, 4))
    p_f2 = nn.Parameter(torch.full((4, 4), 2.0))
    anc_tx = w3e.DiagonalFisherL2SPAnchor3E(family="F1", lambda_0=0.5)
    assert anc_tx.snapshot_ssl_fisher([("first", p_f1), ("second", p_f2)], {}, n_batches=2) == 2
    snap_names = anc_tx.anchored_param_names
    snap_theta1 = anc_tx._theta_ssl[id(p_f1)].clone()
    with torch.no_grad():
        p_f1.fill_(9.0)
    with pytest.raises(ValueError, match="FISHER_SHAPE_MISMATCH"):
        anc_tx.snapshot_ssl_fisher(
            [("first", p_f1), ("second", p_f2)],
            {id(p_f2): torch.ones(2, 2)},
            n_batches=2,
        )
    assert anc_tx.anchored_param_names == snap_names
    assert torch.equal(anc_tx._theta_ssl[id(p_f1)], snap_theta1)


def test_14_round5_carbon_r4_p0_01_to_03_kills() -> None:
    """Direct regression kills for Carbon Round-4 `[W3E-R4-CARBON-P0-01..03]` (`#1145`)."""
    # -------------------------------------------------------------------------
    # W3E-R4-CARBON-P0-01: Single-use generators (`module.parameters()`, `iter(...)`)
    # -------------------------------------------------------------------------
    trunk = nn.Linear(4, 4)
    readout = nn.Linear(4, 2)
    for p in readout.parameters():
        p.grad = torch.ones_like(p)
    # Trunk has `grad=None` (e.g. Phase 2a LP): MUST NOT crash subscripting generator!
    t_norm, r_norm = w3e.clip_trunk_and_readout_grads_split_(
        trunk.parameters(), readout.parameters(), max_norm_trunk=2.0, max_norm_readout=0.5
    )
    assert float(t_norm.detach()) == 0.0 and float(r_norm.detach()) > 0.0
    # Empty generator also succeeds cleanly
    t_empty, r_empty = w3e.clip_trunk_and_readout_grads_split_(iter([]), iter([]))
    assert float(t_empty.detach()) == 0.0 and float(r_empty.detach()) == 0.0

    # All Pillar 3E-2 driver & Fisher methods accept single-use generators/iterators
    drv = w3e.CleanTwoPhaseLPFTDriver3E(family="F1")
    opt_lp = drv.start_phase2a_lp(iter([trunk]), iter([readout]))
    assert opt_lp is not None
    assert all(not p.requires_grad for p in trunk.parameters())
    assert all(p.requires_grad for p in readout.parameters())
    opt_ft = drv.transition_to_phase2b_ft(iter([trunk]), iter([readout]), total_ft_steps=8)
    assert opt_ft is not None
    for step in range(8):
        drv.apply_ft_step_schedule_(step)
        with torch.no_grad():
            trunk.weight.add_(0.01)
        drv.update_bema_tail_(trunk.parameters())
    assert drv.commit_bema_eval_(trunk.parameters()) is True

    anc_gen = w3e.DiagonalFisherL2SPAnchor3E(family="F1", lambda_0=0.5)
    assert anc_gen.snapshot_ssl_fisher(trunk.named_parameters(), {}, n_batches=1) == 1
    with torch.no_grad():
        trunk.weight.add_(0.25)
    lrs_gen = w3e.extract_anchor_lrs_from_optimizer(opt_ft)
    lam_val = anc_gen.apply_decoupled_proximal_step_(
        trunk.parameters(), anchor_lr_by_param_id=lrs_gen, progress_u=0.0
    )
    assert lam_val > 0.0

    # -------------------------------------------------------------------------
    # W3E-R4-CARBON-P0-02: `np.float16` leaf promotion & `deque`/Sequence MaskedArray
    # -------------------------------------------------------------------------
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        w3e._require_safe_np_fp_array([np.float16(1.0), 0.0], "mu_a")
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        w3e._require_safe_np_fp_array(deque([np.float16(1.0), 0.0]), "mu_a")
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        w3e._require_safe_np_fp_array(
            [np.array([1.0], dtype=np.float16), np.array([2.0], dtype=np.float64)], "mu_a"
        )
    with pytest.raises(TypeError, match="PRECISION_SEAL_VIOLATION"):
        w3e._require_safe_np_fp_array([torch.tensor(1.0, dtype=torch.float16), 0.0], "mu_a")
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        w3e._require_strict_np_bool_1d(deque([True, np.ma.array(True, mask=True)]), 2, "is_core")
    with pytest.raises(TypeError, match="UNSUPPORTED_CONTAINER_TYPE|MASKED_ARRAY_FORBIDDEN"):
        w3e._require_strict_np_bool_1d(UserList([True, np.ma.array(True, mask=True)]), 2, "is_core")
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_VIOLATION"):
        w3e._require_strict_np_bool_1d(deque([True, 1]), 2, "is_core")
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        w3e._require_safe_np_fp_array(deque([1.0, np.ma.array(2.0, mask=True)]), "mu_a")
    with pytest.raises(TypeError, match="STRICT_NONBOOL_VIOLATION"):
        w3e._require_safe_np_int64_1d(deque([1, True]), 2, "asset_ids")
    # Valid `deque` of pure bools & pure floats pass cleanly!
    assert np.array_equal(
        w3e._require_strict_np_bool_1d(deque([True, False]), 2, "is_core"),
        np.array([True, False], dtype=np.bool_),
    )
    assert np.allclose(
        w3e._require_safe_np_fp_1d(deque([1.0, 2.0]), 2, "mu_a"),
        np.array([1.0, 2.0], dtype=np.float64),
    )

    # -------------------------------------------------------------------------
    # W3E-R4-CARBON-P0-03: Residual `enabled=False` shape/dtype/session bypasses
    # -------------------------------------------------------------------------
    for en_flag in (True, False):
        c_loss = w3e.MultiHorizonCoherentProperLoss3E(family="F1", enabled=en_flag)
        mu2 = torch.zeros((2, 4), dtype=torch.float32)
        g2 = torch.zeros((2, 4, 8), dtype=torch.float32)
        ls2 = torch.zeros((2, 4), dtype=torch.float32)
        ok_oc = torch.full((2,), w3e.FP_OUTCOME_SURVIVE, dtype=torch.int64)
        ok_hs = torch.zeros((2,), dtype=torch.int64)
        ok_fpl = torch.zeros((2, 2, 3), dtype=torch.float32)
        with pytest.raises(ValueError, match="fp_hazard_logits"):
            c_loss(
                mu_a=mu2,
                raw_gaps=g2,
                raw_log_sigma=ls2,
                targets_nh=mu2,
                fp_hazard_logits=torch.zeros((2, 2, 99), dtype=torch.float32),
                fp_outcome=ok_oc,
                fp_hit_step=ok_hs,
            )
        with pytest.raises(ValueError, match="fp_hazard_logits"):
            c_loss(
                mu_a=mu2,
                raw_gaps=g2,
                raw_log_sigma=ls2,
                targets_nh=mu2,
                fp_hazard_logits=torch.zeros((2, 0, 3), dtype=torch.float32),
                fp_outcome=ok_oc,
                fp_hit_step=ok_hs,
            )
        with pytest.raises(TypeError, match="integer tensors"):
            c_loss(
                mu_a=mu2,
                raw_gaps=g2,
                raw_log_sigma=ls2,
                targets_nh=mu2,
                fp_hazard_logits=ok_fpl,
                fp_outcome=torch.ones((2,), dtype=torch.float32),
                fp_hit_step=ok_hs,
            )
        with pytest.raises(TypeError, match="integer tensors"):
            c_loss(
                mu_a=mu2,
                raw_gaps=g2,
                raw_log_sigma=ls2,
                targets_nh=mu2,
                fp_hazard_logits=ok_fpl,
                fp_outcome=ok_oc,
                fp_hit_step=torch.ones((2,), dtype=torch.bool),
            )
        with pytest.raises(ValueError, match="FP_LABEL_SHAPE_MISMATCH"):
            c_loss(
                mu_a=mu2,
                raw_gaps=g2,
                raw_log_sigma=ls2,
                targets_nh=mu2,
                fp_hazard_logits=ok_fpl,
                fp_outcome=torch.zeros((3,), dtype=torch.int64),
                fp_hit_step=ok_hs,
            )

        o_m0 = w3e.MultiHorizonPythagoreanOrthoLossA3E(
            family="F1", d_model=4, d_macro=0, enabled=en_flag
        )
        with pytest.raises(ValueError, match="macro_ctx"):
            o_m0(
                torch.zeros((3, 4), dtype=torch.float32),
                torch.zeros((3, 4), dtype=torch.float32),
                macro_ctx=torch.zeros((2,), dtype=torch.float32),
            )
        with pytest.raises(ValueError, match="macro_ctx"):
            o_m0(
                torch.zeros((3, 4), dtype=torch.float32),
                torch.zeros((3, 4), dtype=torch.float32),
                macro_ctx=torch.zeros((2, 3), dtype=torch.float32),
            )

        dt_neg = w3e.Lag2DtACIQuantileConformal3E(family="F1", enabled=en_flag)
        with pytest.raises(w3e.CausalityViolationError, match="NEGATIVE_CONFORMAL_SESSION_IDX"):
            dt_neg.update_matured(cur_day=17200, realized_by_origin_day={}, cur_session_idx=-5)


def test_15_round6_astra_team3_turn10_t10_b_p0_01_to_08_kills() -> None:
    """Direct regression kills for ALL `8/8` Codex Team #3 Turn 10 `T10-B-P0-01..08` (`#1172`)."""
    # -------------------------------------------------------------------------
    # T10-B-P0-01: `memoryview` wrapper over MaskedArray/FP16/bool blocked!
    # -------------------------------------------------------------------------
    for sign in (-0.03, 0.03):
        dt_mv = w3e.Lag2DtACIQuantileConformal3E(family="F1")
        dt_mv.issue_and_register(
            cur_day=17144,
            mat_day=17148,
            q_base_9=np.zeros((1, 9), dtype=np.float64),
            mu_a=np.zeros(1, dtype=np.float64),
            scale_s=np.ones(1, dtype=np.float64),
            asset_ids=np.array([1], dtype=np.int64),
            is_core=np.ones(1, dtype=np.bool_),
            origin_session_idx=0,
            mat_session_idx=2,
        )
        b_snap = dt_mv.b_core_experts.copy()
        mv_y = memoryview(np.ma.array([sign], mask=True))
        with pytest.raises(TypeError, match="MEMORYVIEW_FORBIDDEN"):
            dt_mv.update_matured(
                cur_day=17148,
                realized_by_origin_day={17144: (np.array([1], dtype=np.int64), mv_y)},  # type: ignore[dict-item]
                cur_session_idx=2,
            )
        assert len(dt_mv._ring) == 1 and dt_mv.n_updated == 0
        assert np.array_equal(dt_mv.b_core_experts, b_snap)
    with pytest.raises(TypeError, match="MEMORYVIEW_FORBIDDEN"):
        w3e._require_strict_np_bool_1d(memoryview(np.ma.array([True], mask=True)), 1, "is_core")
    with pytest.raises(TypeError, match="MEMORYVIEW_FORBIDDEN"):
        w3e._require_safe_np_fp_array([memoryview(np.array([1.0], dtype=np.float16))], "mu_a")

    # -------------------------------------------------------------------------
    # T10-B-P0-02: `update_matured` strictly atomic across multi-record batches!
    # -------------------------------------------------------------------------
    dt_at = w3e.Lag2DtACIQuantileConformal3E(family="F1")
    for orig, mat, os_i, ms_i in ((17144, 17148, 0, 2), (17147, 17149, 1, 3)):
        dt_at.issue_and_register(
            cur_day=orig,
            mat_day=mat,
            q_base_9=np.zeros((2, 9), dtype=np.float64),
            mu_a=np.zeros(2, dtype=np.float64),
            scale_s=np.ones(2, dtype=np.float64),
            asset_ids=np.array([1, 2], dtype=np.int64),
            is_core=np.ones(2, dtype=np.bool_),
            origin_session_idx=os_i,
            mat_session_idx=ms_i,
        )
    b_before = dt_at.b_core_experts.copy()
    w_before = dt_at.w_core.copy()
    day_before, sess_before = dt_at._last_day, dt_at._session_idx
    # 2nd payload masked OR duplicate UID -> ZERO state mutation, clean retry succeeds!
    for bad_second in (
        (np.array([1, 2], dtype=np.int64), np.ma.array([0.1, 0.2], mask=[True, False])),
        (np.array([1, 1], dtype=np.int64), np.array([0.1, 0.2], dtype=np.float64)),
    ):
        with pytest.raises((TypeError, ValueError)):
            dt_at.update_matured(
                cur_day=17149,
                realized_by_origin_day={
                    17144: (np.array([1, 2], dtype=np.int64), np.array([0.1, 0.2])),
                    17147: bad_second,
                },
                cur_session_idx=3,
            )
        assert dt_at._last_day == day_before and dt_at._session_idx == sess_before
        assert len(dt_at._ring) == 2 and dt_at.n_updated == 0
        assert np.array_equal(dt_at.b_core_experts, b_before)
        assert np.array_equal(dt_at.w_core, w_before)
    # Valid retry on day 17148 succeeds (no stale clock advance!)
    res_retry = dt_at.update_matured(
        cur_day=17148,
        realized_by_origin_day={17144: (np.array([1, 2], dtype=np.int64), np.array([0.1, 0.2]))},
        cur_session_idx=2,
    )
    assert res_retry["n_matured_popped"] == 1 and len(dt_at._ring) == 1

    # -------------------------------------------------------------------------
    # T10-B-P0-03: Segment/gap reset zeroes `_session_idx` -> full lag>=2 enforced!
    # -------------------------------------------------------------------------
    for prev_sess in (0, 300):
        for use_gap in (True, False):
            dt_rst = w3e.Lag2DtACIQuantileConformal3E(family="F1")
            dt_rst.issue_and_register(
                cur_day=17100,
                mat_day=17104,
                q_base_9=np.zeros((1, 9), dtype=np.float64),
                mu_a=np.zeros(1, dtype=np.float64),
                scale_s=np.ones(1, dtype=np.float64),
                asset_ids=np.array([1], dtype=np.int64),
                is_core=np.ones(1, dtype=np.bool_),
                origin_session_idx=prev_sess,
                mat_session_idx=prev_sess + 2,
            )
            next_d = 17144 if use_gap else 17105
            dt_rst.issue_and_register(
                cur_day=next_d,
                mat_day=next_d + 4,
                q_base_9=np.zeros((1, 9), dtype=np.float64),
                mu_a=np.zeros(1, dtype=np.float64),
                scale_s=np.ones(1, dtype=np.float64),
                asset_ids=np.array([1], dtype=np.int64),
                is_core=np.ones(1, dtype=np.bool_),
                mat_session_idx=2,
                is_segment_start=not use_gap,
            )
            assert len(dt_rst._ring) == 1
            assert dt_rst._ring[0].origin_session_idx == 0
            assert dt_rst._ring[0].mat_session_idx == 2
            r_early = dt_rst.update_matured(
                cur_day=next_d + 4,
                realized_by_origin_day={next_d: (np.array([1], dtype=np.int64), np.array([0.05]))},
            )
            assert r_early["n_updated"] == 0 and len(dt_rst._ring) == 1

    # -------------------------------------------------------------------------
    # T10-B-P0-04: Missing `mat_days` rejected fail-closed in BOTH calibrators!
    # -------------------------------------------------------------------------
    for en_f in (True, False):
        ab_req = w3e.Proper100PctEpistemicAbstention3E(family="F1", enabled=en_f)
        with pytest.raises(w3e.CausalityViolationError, match="MISSING_ABSTENTION_MAT_DAYS"):
            ab_req.fit_cal_stage2(
                days=np.repeat(np.arange(17200, 17212, dtype=np.int64), 10),
                raw_epistemic=np.zeros(120, dtype=np.float64),
                mu_a=np.zeros(120, dtype=np.float64),
                mu_mkt=np.zeros(120, dtype=np.float64),
                quantiles_9=np.zeros((120, 9), dtype=np.float64),
                targets=np.zeros(120, dtype=np.float64),
                sigma_ref=np.full(120, 0.02, dtype=np.float64),
                liq_adv=np.full(120, 1e5, dtype=np.float64),
                coverage=np.ones(120, dtype=np.float64),
                fit_end_day=17217,
                mat_days=None,
            )
        fp_req = w3e.CausalFP2ParamCalibrator3E(family="F1", enabled=en_f)
        with pytest.raises(w3e.CausalityViolationError, match="MISSING_FP_CAL_MAT_DAYS"):
            fp_req.fit_cal_stage2(
                hazard_logits=np.zeros((32, 2, 3), dtype=np.float64),
                fp_outcome=np.full(32, w3e.FP_OUTCOME_SURVIVE, dtype=np.int64),
                fp_hit_step=np.zeros(32, dtype=np.int64),
                days=np.full(32, 17200, dtype=np.int64),
                mat_days=None,
                fit_end_day=17200,
            )
    # Explicit immature FP labels (mat_day=17204 > fit_end_day=17200) yield 0 eligible & rejected!
    fp_imm = w3e.CausalFP2ParamCalibrator3E(family="F1")
    d_fp_imm = fp_imm.fit_cal_stage2(
        hazard_logits=np.zeros((32, 2, 3), dtype=np.float64),
        fp_outcome=np.full(32, w3e.FP_OUTCOME_SURVIVE, dtype=np.int64),
        fp_hit_step=np.zeros(32, dtype=np.int64),
        days=np.full(32, 17200, dtype=np.int64),
        mat_days=np.full(32, 17204, dtype=np.int64),
        fit_end_day=17200,
    )
    assert d_fp_imm[17]["accepted"] is False and float(d_fp_imm[17]["n_samples"]) == 0.0

    # -------------------------------------------------------------------------
    # T10-B-P0-05: Collinear Gram at `N=16,384` (64x256) never raises Singular matrix!
    # -------------------------------------------------------------------------
    n_col = 16384
    j_col = np.arange(n_col) % 2
    d_col = np.repeat(np.arange(17500, 17564, dtype=np.int64), 256)
    ab_col = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    d_col_res = ab_col.fit_cal_stage2(
        days=d_col,
        mat_days=d_col + 2,
        raw_epistemic=np.zeros(n_col, dtype=np.float64),
        mu_a=np.zeros(n_col, dtype=np.float64),
        mu_mkt=np.zeros(n_col, dtype=np.float64),
        quantiles_9=np.zeros((n_col, 9), dtype=np.float64),
        targets=np.zeros(n_col, dtype=np.float64),
        sigma_ref=np.exp(-4.0 - j_col),
        liq_adv=np.expm1(12.0 + j_col),
        coverage=0.75 + 0.25 * j_col,
        fit_end_day=18000,
    )
    assert d_col_res[17]["admitted"] is False and float(d_col_res[17]["kappa_epi"]) == 0.0

    # -------------------------------------------------------------------------
    # T10-B-P0-06: Extreme finite FP32 `+-2e38` & FP64 `+-1e308` zero overflow!
    # -------------------------------------------------------------------------
    cal_ext = w3e.CausalFP2ParamCalibrator3E(family="F1")
    cal_ext.params_by_partition[17] = (1.0, 1.0)
    l_f32_ext = np.array([[[-2e38, 0.0, 2e38]]], dtype=np.float32)
    out_f32_ext = cal_ext.transform_logits(l_f32_ext)
    assert out_f32_ext.dtype == np.float32 and np.all(np.isfinite(out_f32_ext))
    l_f64_ext = np.array([[[-1e308, 0.0, 1e308]]], dtype=np.float64)
    out_f64_ext = cal_ext.transform_logits(l_f64_ext)
    assert out_f64_ext.dtype == np.float64 and np.all(np.isfinite(out_f64_ext))
    # Unrepresentable extreme span under `T = 0.5` (`inv_t = 2.0`) rejected fail-closed!
    cal_ext.params_by_partition[17] = (0.5, 0.0)
    with pytest.raises(ValueError, match="FP_CALIBRATION_TRANSFORM_OVERFLOW"):
        cal_ext.transform_logits(np.array([[[-1.5e308, 0.0, 1.5e308]]], dtype=np.float64))

    # -------------------------------------------------------------------------
    # T10-B-P0-07: `sigma_ref <= 0` or `NaN` gets `e=0`, exposure `1`, exact passthrough!
    # -------------------------------------------------------------------------
    ab_sig = w3e.Proper100PctEpistemicAbstention3E(family="F1")
    ab_sig.partition_params[17] = w3e._PartitionAbstentionParams(
        admitted=True,
        beta_u=np.zeros(4, dtype=np.float64),
        ctrl_mean=np.zeros(3, dtype=np.float64),
        ctrl_std=np.ones(3, dtype=np.float64),
        s_u=1.0,
        kappa_epi=2.0,
        kappa_exec=2.0,
        diagnostics={"admitted": True},
    )
    mu_sig = np.array([0.04, 0.04, 0.04, 0.04], dtype=np.float64)
    q_sig = np.tile(np.linspace(-0.02, 0.02, 9), (4, 1))
    sig_bad = np.array([0.0, -1.0, float("nan"), 0.02], dtype=np.float64)
    res_sig = ab_sig.apply_forecast_shrinkage(
        mu_a=mu_sig,
        mu_mkt=np.zeros(4, dtype=np.float64),
        quantiles_9=q_sig,
        raw_epistemic=np.full(4, 2.0, dtype=np.float64),
        sigma_ref=sig_bad,
        liq_adv=np.full(4, 1e5, dtype=np.float64),
        coverage=np.ones(4, dtype=np.float64),
    )
    exp_sig = ab_sig.compute_exposure_dampener(
        raw_epistemic=np.full(4, 2.0, dtype=np.float64),
        sigma_ref=sig_bad,
        liq_adv=np.full(4, 1e5, dtype=np.float64),
        coverage=np.ones(4, dtype=np.float64),
    )
    assert np.all(res_sig["excess_epistemic"][:3] == 0.0)
    assert np.all(res_sig["shrink_factor"][:3] == 1.0)
    assert np.array_equal(res_sig["mu_abst"][:3], mu_sig[:3])
    assert np.array_equal(res_sig["quantiles_abst_9"][:3], q_sig[:3])
    assert np.all(exp_sig[:3] == 1.0)
    assert float(res_sig["shrink_factor"][3]) < 1.0 and float(exp_sig[3]) < 1.0

    # -------------------------------------------------------------------------
    # T10-B-P0-08: `member_mu_nkh` with `K=0` rejected ON/OFF; `K=1,4` finite!
    # -------------------------------------------------------------------------
    for en_f in (True, False):
        o_k0 = w3e.MultiHorizonPythagoreanOrthoLossA3E(
            family="F5", d_model=4, n_horizons=1, horizon_weights=(1.0,), enabled=en_f
        )
        with pytest.raises(ValueError, match="member_mu_nkh"):
            o_k0(
                torch.zeros((2, 4), dtype=torch.float32),
                torch.zeros((2, 1), dtype=torch.float32),
                member_mu_nkh=torch.zeros((2, 0, 1), dtype=torch.float32),
            )
    o_k_ok = w3e.MultiHorizonPythagoreanOrthoLossA3E(
        family="F5", d_model=4, n_horizons=1, horizon_weights=(1.0,), enabled=True
    )
    for k_m in (1, 4):
        rk = o_k_ok(
            torch.randn((4, 4), dtype=torch.float32),
            torch.randn((4, 1), dtype=torch.float32),
            member_mu_nkh=torch.randn((4, k_m, 1), dtype=torch.float32),
        )
        assert torch.isfinite(rk["loss_total"])


def test_16_round7_astra_team3_turn11_class_level_p0_01_to_07_kills() -> None:
    """Direct class-level kills for ALL `7/7` Codex Team #3 Turn 11 `T11-B-P0-01..07` (`#1181`)."""
    import array
    import ctypes
    from collections.abc import Sequence

    # -------------------------------------------------------------------------
    # T11-B-P0-01: Closed concrete-type allowlist blocks ALL protocol wrappers!
    # -------------------------------------------------------------------------
    class _VArray(Sequence):
        def __init__(self, x: np.ndarray) -> None:
            self.x = x

        def __len__(self) -> int:
            return len(self.x)

        def __getitem__(self, i: int) -> float:
            if isinstance(self.x, np.ma.MaskedArray):
                return float(self.x.filled(0.0)[i])
            return float(self.x[i])

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            return self.x

    class _VListSub(list):
        def __init__(self, visible: list[object], hidden: np.ndarray) -> None:
            super().__init__(visible)
            self._hidden = hidden

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            return self._hidden

    class _VArrayInterface:
        def __init__(self, arr: np.ndarray) -> None:
            self.__array_interface__ = arr.__array_interface__

    class _VBoolSeq(Sequence):
        def __init__(self, hidden: np.ndarray) -> None:
            self._hidden = hidden

        def __len__(self) -> int:
            return len(self._hidden)

        def __getitem__(self, i: int) -> bool:
            return bool([True, False][i])

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            return self._hidden

    for sign in (-0.03, 0.03):
        ma_y = np.ma.array([sign], mask=True)
        for bad_y in (
            _VArray(ma_y),
            _VListSub([0.0], ma_y),
            _VArrayInterface(np.array([sign], dtype=np.float16)),
            array.array("f", [sign]),
            bytearray(b"\x00\x01"),
            (ctypes.c_double * 1)(sign),
        ):
            for en_f in (True, False):
                dt_w = w3e.Lag2DtACIQuantileConformal3E(family="F1", use_dtaci=False, enabled=en_f)
                if en_f:
                    dt_w.issue_and_register(
                        cur_day=17144,
                        mat_day=17148,
                        q_base_9=np.linspace(-0.04, 0.04, 9)[None, :],
                        mu_a=np.zeros(1, dtype=np.float64),
                        scale_s=np.full(1, 0.02, dtype=np.float64),
                        asset_ids=np.array([1], dtype=np.int64),
                        is_core=np.ones(1, dtype=np.bool_),
                        origin_session_idx=0,
                        mat_session_idx=2,
                    )
                    b_snap = dt_w.b_core_experts.copy()
                    with pytest.raises(TypeError):
                        dt_w.update_matured(
                            cur_day=17148,
                            realized_by_origin_day={17144: (np.array([1], dtype=np.int64), bad_y)},  # type: ignore[dict-item]
                            cur_session_idx=2,
                        )
                    assert np.array_equal(dt_w.b_core_experts, b_snap) and len(dt_w._ring) == 1
                else:
                    with pytest.raises(TypeError):
                        w3e._require_safe_np_fp_array(bad_y, "realized_y_vals")
    # Spoofed Core/Tail mask wrapper rejected BEFORE altering classification!
    with pytest.raises(TypeError):
        w3e._require_strict_np_bool_1d(
            _VBoolSeq(np.array([True, True], dtype=np.bool_)), 2, "is_core"
        )
    with pytest.raises(TypeError):
        w3e._require_strict_np_bool_1d((ctypes.c_bool * 2)(True, False), 2, "is_core")

    # -------------------------------------------------------------------------
    # T11-B-P0-02: Transactional rollback on arithmetic overflow (`1e308`)!
    # -------------------------------------------------------------------------
    for use_dt in (True, False):
        dt_ov = w3e.Lag2DtACIQuantileConformal3E(family="F1", use_dtaci=use_dt)
        for orig, mat, os_i, ms_i in ((17144, 17148, 0, 2), (17147, 17149, 1, 3)):
            dt_ov.issue_and_register(
                cur_day=orig,
                mat_day=mat,
                q_base_9=np.zeros((1, 9), dtype=np.float64),
                mu_a=np.zeros(1, dtype=np.float64),
                scale_s=np.full(1, 0.02, dtype=np.float64),
                asset_ids=np.array([1], dtype=np.int64),
                is_core=np.ones(1, dtype=np.bool_),
                origin_session_idx=os_i,
                mat_session_idx=ms_i,
            )
        b_pre = dt_ov.b_core_experts.copy()
        w_pre = dt_ov.w_core.copy()
        with pytest.raises((FloatingPointError, RuntimeWarning)):
            dt_ov.update_matured(
                cur_day=17149,
                realized_by_origin_day={
                    17144: (np.array([1], dtype=np.int64), np.array([0.03], dtype=np.float64)),
                    17147: (np.array([1], dtype=np.int64), np.array([1e308], dtype=np.float64)),
                },
                cur_session_idx=3,
            )
        assert dt_ov._last_day == 17147 and dt_ov._session_idx == 1
        assert len(dt_ov._ring) == 2 and dt_ov.n_updated == 0 and dt_ov.n_updates_core == 0
        assert np.array_equal(dt_ov.b_core_experts, b_pre)
        assert np.array_equal(dt_ov.w_core, w_pre)
        # Clean retry succeeds and updates BOTH records!
        r_ok = dt_ov.update_matured(
            cur_day=17149,
            realized_by_origin_day={
                17144: (np.array([1], dtype=np.int64), np.array([0.03], dtype=np.float64)),
                17147: (np.array([1], dtype=np.int64), np.array([-0.02], dtype=np.float64)),
            },
            cur_session_idx=3,
        )
        assert r_ok["n_updated"] == 2 and r_ok["n_pending"] == 0

    # -------------------------------------------------------------------------
    # T11-B-P0-03: Repeated session idx rejected, strict bool flags, idempotent reset!
    # -------------------------------------------------------------------------
    with pytest.raises(TypeError, match="STRICT_BOOL_FLAG_VIOLATION"):
        w3e.Lag2DtACIQuantileConformal3E(family="F1", enabled="False")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="STRICT_BOOL_FLAG_VIOLATION"):
        w3e.Proper100PctEpistemicAbstention3E(family="F1", enabled="False")  # type: ignore[arg-type]
    dt_rep = w3e.Lag2DtACIQuantileConformal3E(family="F1")
    dt_rep.issue_and_register(
        cur_day=17100,
        mat_day=17104,
        q_base_9=np.zeros((1, 9), dtype=np.float64),
        mu_a=np.zeros(1, dtype=np.float64),
        scale_s=np.ones(1, dtype=np.float64),
        asset_ids=np.array([1], dtype=np.int64),
        is_core=np.ones(1, dtype=np.bool_),
        origin_session_idx=0,
        mat_session_idx=2,
    )
    # Distinct origin day with repeated session index 0 MUST fail closed before mutating state!
    with pytest.raises(w3e.CausalityViolationError, match="NON_INCREASING_CONFORMAL_SESSION_IDX"):
        dt_rep.issue_and_register(
            cur_day=17101,
            mat_day=17105,
            q_base_9=np.zeros((1, 9), dtype=np.float64),
            mu_a=np.zeros(1, dtype=np.float64),
            scale_s=np.ones(1, dtype=np.float64),
            asset_ids=np.array([1], dtype=np.int64),
            is_core=np.ones(1, dtype=np.bool_),
            origin_session_idx=0,
            mat_session_idx=2,
        )
    assert dt_rep._last_day == 17100 and len(dt_rep._ring) == 1
    # Non-bool `is_segment_start` MUST fail closed without wiping queue!
    for bad_flag in ("False", float("nan"), 1):
        with pytest.raises(TypeError, match="STRICT_BOOL_FLAG_VIOLATION"):
            dt_rep.update_matured(
                cur_day=17101,
                realized_by_origin_day={},
                is_segment_start=bad_flag,  # type: ignore[arg-type]
            )
    assert len(dt_rep._ring) == 1
    # Idempotent segment boundary reset: issue then update on same boundary day preserves record!
    dt_rep.issue_and_register(
        cur_day=17105,
        mat_day=17109,
        q_base_9=np.zeros((1, 9), dtype=np.float64),
        mu_a=np.zeros(1, dtype=np.float64),
        scale_s=np.ones(1, dtype=np.float64),
        asset_ids=np.array([1], dtype=np.int64),
        is_core=np.ones(1, dtype=np.bool_),
        is_segment_start=True,
    )
    assert len(dt_rep._ring) == 1
    dt_rep.update_matured(cur_day=17105, realized_by_origin_day={}, is_segment_start=True)
    assert len(dt_rep._ring) == 1 and dt_rep._ring[0].origin_day == 17105

    # -------------------------------------------------------------------------
    # T11-B-P0-04: `T=4, b=-1` on `[-1e308,0,1e308]` & exact unclipped NLL `1e300..1e308`!
    # -------------------------------------------------------------------------
    cal_t4 = w3e.CausalFP2ParamCalibrator3E(family="F1")
    cal_t4.params_by_partition[17] = (4.0, -1.0)
    out_t4 = cal_t4.transform_logits(np.array([[[-1e308, 0.0, 1e308]]], dtype=np.float64))
    assert np.all(np.isfinite(out_t4)) and np.allclose(out_t4, [[[-2.5e307, 0.0, 2.5e307]]])
    # Exact unclipped NLL at 1e300, 1e301, 1e305, 1e308 for outcome DOWN
    for mag in (1e300, 1e301, 1e305, 1e308):
        nll_m, _, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
            np.array([[[-mag, 0.0, mag]]], dtype=np.float64),
            np.array([w3e.FP_OUTCOME_DOWN_HIT], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            inv_t=1.0,
            b_surv=0.0,
        )
        assert abs(nll_m - mag) / mag < 1e-12
    # Truly unrepresentable observed log-prob (`-2e308`) fails closed!
    with pytest.raises(ValueError, match="FP_LOGPROB_UNREPRESENTABLE"):
        w3e._fp_logits_to_probs_and_nll_np(
            np.array([[[-1e308, 0.0, 1e308]]], dtype=np.float64),
            np.array([w3e.FP_OUTCOME_UP_HIT], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            inv_t=1.0,
            b_surv=0.0,
        )

    # -------------------------------------------------------------------------
    # T11-B-P0-05: Scale-invariant positive weights across `1e-300..1e307`!
    # -------------------------------------------------------------------------
    l_w = np.zeros((4, 1, 3), dtype=np.float64)
    oc_w = np.full(4, w3e.FP_OUTCOME_SURVIVE, dtype=np.int64)
    hs_w = np.zeros(4, dtype=np.int64)
    nll_ref, b3_ref, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        l_w, oc_w, hs_w, np.ones(4), inv_t=1.0, b_surv=0.0
    )
    o_w = w3e.MultiHorizonPythagoreanOrthoLossA3E(
        family="F1", d_model=2, n_horizons=1, horizon_weights=(1.0,)
    )
    h_w = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    y_w = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    mse_ref = float(
        o_w(h_w, y_w, weights_kish=torch.ones(2, dtype=torch.float64))["loss_total"].detach()
    )
    for sc in (1e-300, 1e-50, 1.0, 1e50, 1e307):
        nll_s, b3_s, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
            l_w, oc_w, hs_w, np.full(4, sc, dtype=np.float64), inv_t=1.0, b_surv=0.0
        )
        assert abs(nll_s - nll_ref) < 1e-12 and abs(b3_s - b3_ref) < 1e-12
        mse_s = float(
            o_w(h_w, y_w, weights_kish=torch.full((2,), sc, dtype=torch.float64))[
                "loss_total"
            ].detach()
        )
        assert abs(mse_s - mse_ref) < 1e-12

    # -------------------------------------------------------------------------
    # T11-B-P0-06: Zero-stage FP hazards (`J=0`) rejected in ON/OFF!
    # -------------------------------------------------------------------------
    for en_f in (True, False):
        cal_j0 = w3e.CausalFP2ParamCalibrator3E(family="F1", enabled=en_f)
        for n_j0 in (1, 32):
            l_j0 = np.empty((n_j0, 0, 3), dtype=np.float64)
            with pytest.raises(ValueError, match="hazard_logits"):
                cal_j0.transform_logits(l_j0)
            with pytest.raises(ValueError, match="hazard_logits"):
                cal_j0.fit_cal_stage2(
                    hazard_logits=l_j0,
                    fp_outcome=np.zeros(n_j0, dtype=np.int64),
                    fp_hit_step=np.zeros(n_j0, dtype=np.int64),
                    mat_days=np.full(n_j0, 17900, dtype=np.int64),
                    fit_end_day=18000,
                )

    # -------------------------------------------------------------------------
    # T11-B-P0-07: Torch `uint64` (`2**63`, `2**64-1`) rejected pre-cast ON/OFF!
    # -------------------------------------------------------------------------
    u64_dt = getattr(torch, "uint64", None)
    assert u64_dt is not None
    for bad_u64 in (1 << 63, (1 << 64) - 1):
        pid_u64 = torch.tensor([17, bad_u64], dtype=u64_dt)
        with pytest.raises(TypeError, match="FM8_PID_DTYPE_ERROR"):
            w3e.validate_fm8_partition_ids_strict(pid_u64)
        for en_f in (True, False):
            o_u64 = w3e.MultiHorizonPythagoreanOrthoLossA3E(family="F1", d_model=2, enabled=en_f)
            with pytest.raises(TypeError, match="FM8_PID_DTYPE_ERROR"):
                o_u64.predict(torch.zeros((2, 2), dtype=torch.float32), fm8_partition_ids=pid_u64)


def test_17_round8_astra_team3_turn12_t12_b_p0_01_to_06_kills() -> None:
    """Direct regression kills for ALL `6/6` Codex Team #3 Turn 12 `T12-B-P0-01..06` (`#1190`)."""
    # -------------------------------------------------------------------------
    # T12-B-P0-01: Public PAVA & quantile-weight entrypoints enforce closed allowlist!
    # -------------------------------------------------------------------------
    q_base = np.arange(-4, 5, dtype=np.float64) * 0.01
    q_ma = np.ma.array(q_base[None, :], mask=(np.arange(9) == 4)[None, :])
    for bad_q in (
        q_ma,
        memoryview(q_base[None, :]),
        q_base[None, :].astype(np.float16),
        np.ones((1, 9), dtype=np.bool_),
    ):
        with pytest.raises(TypeError):
            w3e.pava_project_quantiles_2d_fp64(bad_q)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        w3e.compute_piecewise_linear_mean_weights_fp64(
            np.ma.array(w3e.QUANTILE_LEVELS_9, mask=False)  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        w3e.compute_piecewise_linear_mean_weights_fp64(
            np.array(w3e.QUANTILE_LEVELS_9, dtype=np.float16)  # type: ignore[arg-type]
        )

    # -------------------------------------------------------------------------
    # T12-B-P0-02: PAVA `1e308 + 9e307` scaled merge -> finite exact `[9.5e307, 9.5e307, 1e308...]`!
    # -------------------------------------------------------------------------
    for sign in (1.0, -1.0):
        q_ext = sign * np.array([[1e308, 9e307] + [1e308] * 7], dtype=np.float64)
        proj = w3e.pava_project_quantiles_2d_fp64(q_ext)
        assert np.all(np.isfinite(proj))
        if sign > 0:
            assert np.allclose(proj[0, :2], [9.5e307, 9.5e307], rtol=1e-12)
            assert np.allclose(proj[0, 2:], 1e308, rtol=1e-12)
        for use_dt in (True, False):
            dt_ex = w3e.Lag2DtACIQuantileConformal3E(family="F1", use_dtaci=use_dt)
            res_ex = dt_ex.issue_and_register(
                cur_day=17144,
                mat_day=17148,
                q_base_9=q_ext,
                mu_a=np.zeros(1, dtype=np.float64),
                scale_s=np.full(1, 0.02, dtype=np.float64),
                asset_ids=np.array([1], dtype=np.int64),
                is_core=np.ones(1, dtype=np.bool_),
                origin_session_idx=0,
                mat_session_idx=2,
            )
            assert res_ex["registered"] is True and np.all(np.isfinite(res_ex["quantiles_9"]))

    # -------------------------------------------------------------------------
    # T12-B-P0-03: Newton breaks cleanly on non-finite step (`1e305..1e308` x `{16,32,64}`)!
    # -------------------------------------------------------------------------
    for n_r in (16, 32, 64):
        for mag in (1e305, 1e306, 1e307, 1e308):
            cal_n = w3e.CausalFP2ParamCalibrator3E(family="F1")
            l_n = np.tile(np.array([[[-mag, 0.0, mag]]], dtype=np.float64), (n_r, 1, 1))
            d_n = cal_n.fit_cal_stage2(
                hazard_logits=l_n,
                fp_outcome=np.full(n_r, w3e.FP_OUTCOME_DOWN_HIT, dtype=np.int64),
                fp_hit_step=np.zeros(n_r, dtype=np.int64),
                days=np.full(n_r, 17200, dtype=np.int64),
                mat_days=np.full(n_r, 17204, dtype=np.int64),
                fit_end_day=17337,
            )
            assert d_n[17]["accepted"] is False
            assert abs(float(d_n[17]["raw_nll"]) - mag) / mag < 1e-12

    # -------------------------------------------------------------------------
    # T12-B-P0-04: Unobserved future step overflow ignored; representable `1.79e308` preserved!
    # -------------------------------------------------------------------------
    z_unobs = np.array([[[1e308, 0.0, 0.0], [1e308, 0.0, 0.0]]], dtype=np.float64)
    nll_u0, _, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        z_unobs,
        np.array([w3e.FP_OUTCOME_UP_HIT], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([1.0], dtype=np.float64),
        inv_t=1.0,
        b_surv=0.0,
    )
    assert nll_u0 == 0.0
    nll_179, _, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        np.array([[[-1.79e308, 0.0, 1.79e308]]], dtype=np.float64),
        np.array([w3e.FP_OUTCOME_DOWN_HIT], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([1.0], dtype=np.float64),
        inv_t=1.0,
        b_surv=0.0,
    )
    assert abs(nll_179 - 1.79e308) / 1.79e308 < 1e-12
    # Truly unrepresentable `2e308` STILL rejected!
    with pytest.raises(ValueError, match="FP_LOGPROB_UNREPRESENTABLE"):
        w3e._fp_logits_to_probs_and_nll_np(
            z_unobs,
            np.array([w3e.FP_OUTCOME_SURVIVE], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            inv_t=1.0,
            b_surv=0.0,
        )

    # -------------------------------------------------------------------------
    # T12-B-P0-05: Extreme midpoint ties reject bias erasure (`b_surv=1` never becomes `0.5`)!
    # -------------------------------------------------------------------------
    cal_b1 = w3e.CausalFP2ParamCalibrator3E(family="F1")
    cal_b1.params_by_partition[17] = (1.0, 1.0)
    with pytest.raises(ValueError, match="FP_CALIBRATION_TRANSFORM_OVERFLOW"):
        cal_b1.transform_logits(np.array([[[-2e38, 2e38, 2e38]]], dtype=np.float32))
    with pytest.raises(ValueError, match="FP_CALIBRATION_TRANSFORM_OVERFLOW"):
        cal_b1.transform_logits(np.array([[[-1e308, 1e308, 1e308]]], dtype=np.float64))

    # -------------------------------------------------------------------------
    # T12-B-P0-06: Row-order-invariant vol strata & canonical `(day, asset_uid)` sort!
    # -------------------------------------------------------------------------
    days_t = np.repeat(np.array([17203, 17210, 17217], dtype=np.int64), 64)
    aids_t = np.tile(np.arange(64, dtype=np.int64), 3)
    u_t = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64), 39)[:192]
    mu_t = 0.03 * u_t
    sig_t = np.full(192, 0.015, dtype=np.float64)
    y_t = np.random.default_rng(1).normal(0.0, 0.015, 192)
    q_t = mu_t[:, None] + 0.015 * np.linspace(-2.0, 2.0, 9)[None, :]
    # Permute session 2 ascending by u, session 3 descending by u (exact Astra counterexample!)
    p_idx = np.arange(192)
    p_idx[64:128] = 64 + np.argsort(u_t[64:128], kind="mergesort")
    p_idx[128:192] = 128 + np.argsort(-u_t[128:192], kind="mergesort")
    for pass_aids in (False, True):
        ab_a = w3e.Proper100PctEpistemicAbstention3E(family="F1")
        ab_b = w3e.Proper100PctEpistemicAbstention3E(family="F1")
        kw_a: dict[str, object] = {"asset_ids": aids_t} if pass_aids else {}
        kw_b: dict[str, object] = {"asset_ids": aids_t[p_idx]} if pass_aids else {}
        da = ab_a.fit_cal_stage2(
            days=days_t,
            mat_days=days_t + 2,
            raw_epistemic=u_t,
            mu_a=mu_t,
            mu_mkt=np.zeros(192, dtype=np.float64),
            quantiles_9=q_t,
            targets=y_t,
            sigma_ref=sig_t,
            liq_adv=np.full(192, 1e5, dtype=np.float64),
            coverage=np.ones(192, dtype=np.float64),
            fit_end_day=18000,
            **kw_a,  # type: ignore[arg-type]
        )
        db = ab_b.fit_cal_stage2(
            days=days_t[p_idx],
            mat_days=(days_t + 2)[p_idx],
            raw_epistemic=u_t[p_idx],
            mu_a=mu_t[p_idx],
            mu_mkt=np.zeros(192, dtype=np.float64),
            quantiles_9=q_t[p_idx],
            targets=y_t[p_idx],
            sigma_ref=sig_t[p_idx],
            liq_adv=np.full(192, 1e5, dtype=np.float64),
            coverage=np.ones(192, dtype=np.float64),
            fit_end_day=18000,
            **kw_b,  # type: ignore[arg-type]
        )
        assert da[17]["admitted"] == db[17]["admitted"]
        assert da[17]["kappa_epi"] == db[17]["kappa_epi"]
        assert da[17]["delta_aurc_within_vol"] == db[17]["delta_aurc_within_vol"]
        assert da[17]["delta_aurc_within_vol"] == da[17]["delta_aurc_total"]
        exp_a = ab_a.compute_exposure_dampener(
            raw_epistemic=u_t,
            sigma_ref=sig_t,
            liq_adv=np.full(192, 1e5, dtype=np.float64),
            coverage=np.ones(192, dtype=np.float64),
        )
        exp_b = ab_b.compute_exposure_dampener(
            raw_epistemic=u_t,
            sigma_ref=sig_t,
            liq_adv=np.full(192, 1e5, dtype=np.float64),
            coverage=np.ones(192, dtype=np.float64),
        )
        assert np.array_equal(exp_a, exp_b)


def test_18_round9_astra_team3_turn13_t13_b_p0_01_to_03_kills() -> None:
    """Direct regression kills for ALL `3/3` Codex Team #3 Turn 13 `T13-B-P0-01..03` (`#1198`)."""
    # -------------------------------------------------------------------------
    # T13-B-P0-01: Loss constructors reject FP16/MaskedArray/memoryview/bool ON/OFF!
    # -------------------------------------------------------------------------
    ql_arr = np.asarray(w3e.QUANTILE_LEVELS_9, dtype=np.float64)
    hw_arr = np.asarray(w3e.HORIZON_WEIGHTS_DEFAULT_4, dtype=np.float64)
    for en_f in (True, False):
        for bad_ql in (
            ql_arr.astype(np.float16),
            np.ma.array(ql_arr, mask=(np.arange(9) == 4)),
            memoryview(np.ma.array(ql_arr, mask=(np.arange(9) == 4))),
            np.ones(9, dtype=np.bool_),
        ):
            with pytest.raises(TypeError):
                w3e.MultiHorizonCoherentProperLoss3E(
                    family="F1",
                    quantile_levels=bad_ql,
                    enabled=en_f,  # type: ignore[arg-type]
                )
        for bad_hw in (
            hw_arr.astype(np.float16),
            np.ma.array(hw_arr, mask=[False, True, False, False]),
            memoryview(hw_arr),
            np.ones(4, dtype=np.bool_),
        ):
            with pytest.raises(TypeError):
                w3e.MultiHorizonPythagoreanOrthoLossA3E(
                    family="F1",
                    d_model=4,
                    horizon_weights=bad_hw,
                    enabled=en_f,  # type: ignore[arg-type]
                )
            with pytest.raises(TypeError):
                w3e.MultiHorizonCoherentProperLoss3E(
                    family="F1",
                    horizon_weights=bad_hw,
                    enabled=en_f,  # type: ignore[arg-type]
                )

    # -------------------------------------------------------------------------
    # T13-B-P0-02: Weighted NLL reduction stays exact at `nextafter(max,0)` & `max`!
    # -------------------------------------------------------------------------
    f64_max = float(np.finfo(np.float64).max)
    m_prev = float(np.nextafter(f64_max, 0.0))
    for mag in (m_prev, f64_max):
        for n_sz in (20, 32, 64, 257):
            z_m = np.tile(np.array([[[mag / 2.0, 0.0, 0.0], [mag / 2.0, 0.0, 0.0]]]), (n_sz, 1, 1))
            oc_m = np.zeros(n_sz, dtype=np.int64)
            hs_m = np.ones(n_sz, dtype=np.int64)
            for w_m in (np.ones(n_sz, dtype=np.float64), np.linspace(1.0, 5.0, n_sz)):
                nll_m, _, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
                    z_m, oc_m, hs_m, w_m, inv_t=1.0, b_surv=0.0
                )
                assert math.isfinite(nll_m) and abs(nll_m - mag) / mag < 1e-12
    # Public `fit_cal_stage2` on `m_prev` (20 rows) runs cleanly without overflow!
    cal_mp = w3e.CausalFP2ParamCalibrator3E(family="F1")
    z_20 = np.tile(np.array([[[m_prev / 2.0, 0.0, 0.0], [m_prev / 2.0, 0.0, 0.0]]]), (20, 1, 1))
    d_mp = cal_mp.fit_cal_stage2(
        hazard_logits=z_20,
        fp_outcome=np.zeros(20, dtype=np.int64),
        fp_hit_step=np.ones(20, dtype=np.int64),
        days=np.full(20, 17200, dtype=np.int64),
        mat_days=np.full(20, 17204, dtype=np.int64),
        fit_end_day=17337,
    )
    assert math.isfinite(float(d_mp[17]["raw_nll"]))

    # -------------------------------------------------------------------------
    # T13-B-P0-03: FM-8 cross-partition NLL mean never overflows across 2, 3, 9 parts!
    # -------------------------------------------------------------------------
    for codes_sub in ((17, 35), (17, 22, 35), w3e.FM8_LEGAL_CODES):
        n_p = len(codes_sub)
        for mag_p in (1e305, 1e308):
            logits_t = torch.tensor(
                [[[mag_p / 2.0, 0.0, 0.0], [mag_p / 2.0, 0.0, 0.0]]] * n_p, dtype=torch.float64
            )
            pid_t = torch.tensor(list(codes_sub), dtype=torch.int64)
            oc_t = torch.zeros(n_p, dtype=torch.int64)
            hs_t = torch.ones(n_p, dtype=torch.int64)
            res_t = w3e.compute_kish_fp_censored_nll_fp64(
                logits_t,
                oc_t,
                hs_t,
                weights_kish=torch.linspace(1.0, 3.0, n_p, dtype=torch.float64),
                fm8_partition_ids=pid_t,
                active_fm8_codes=codes_sub,
            )
            val_t = float(res_t["loss_fp_nll"].detach())
            assert math.isfinite(val_t) and abs(val_t - mag_p) / mag_p < 1e-12


def test_19_round10_astra_team3_turn14_t14_b_p0_01_to_03_kills() -> None:
    """Direct regression kills for ALL `3/3` Codex Team #3 Turn 14 `T14-B-P0-01..03` (`#1204`)."""
    # -------------------------------------------------------------------------
    # T14-B-P0-01: Subnormal normalized weight preserves support & frexp/ldexp mean!
    # -------------------------------------------------------------------------
    z_sub = np.zeros((20, 2, 3), dtype=np.float64)
    z_sub[0, :, 0] = 1e308
    z_sub[1:, :, 2] = 2000.0
    w_sub = np.full(20, 1e307, dtype=np.float64)
    w_sub[0] = 1e-16
    oc_sub = np.zeros(20, dtype=np.int64)
    hs_sub = np.ones(20, dtype=np.int64)
    cal_sub = w3e.CausalFP2ParamCalibrator3E(family="F1")
    with pytest.raises(ValueError, match="FP_LOGPROB_UNREPRESENTABLE"):
        cal_sub.fit_cal_stage2(
            hazard_logits=z_sub,
            fp_outcome=oc_sub,
            fp_hit_step=hs_sub,
            days=np.full(20, 17200, dtype=np.int64),
            mat_days=np.full(20, 17204, dtype=np.int64),
            weights_kish=w_sub,
            fit_end_day=17337,
        )
    # Zero weight legitimately excludes row 0 (`nll == 0.0`); positive finite extreme matches exact!
    w_z0 = w_sub.copy()
    w_z0[0] = 0.0
    nll_z0, _, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        z_sub, oc_sub, hs_sub, w_z0, inv_t=1.0, b_surv=0.0
    )
    assert nll_z0 == 0.0
    z_rep = z_sub.copy()
    z_rep[0, :, 0] = 5e307  # finite row loss = 1e308 -> exact mean = (1e-16 * 1e308) / (19 * 1e307)
    nll_rep, _, _, _, _ = w3e._fp_logits_to_probs_and_nll_np(
        z_rep, oc_sub, hs_sub, w_sub, inv_t=1.0, b_surv=0.0
    )
    expected_rep = (1e-16 / 19.0) * (1e308 / 1e307)
    assert abs(nll_rep - expected_rep) / expected_rep < 1e-12
    # `T15-B-P0-01`: Constant extreme losses under subnormal weights stay exact (`raw_nll == M`)!
    f64_max = float(np.finfo(np.float64).max)
    m_prev = float(np.nextafter(f64_max, 0.0))
    for n_ext in (24, 256, 15300):
        w_ext = np.full(n_ext, 1e307, dtype=np.float64)
        w_ext[0] = 1e-16
        oc_ext = np.zeros(n_ext, dtype=np.int64)
        hs_ext = np.ones(n_ext, dtype=np.int64)
        d_ext = np.full(n_ext, 17200, dtype=np.int64)
        m_ext = np.full(n_ext, 17204, dtype=np.int64)
        for m_val in (m_prev, f64_max):
            z_ext = np.tile(
                np.array([[[m_val / 2.0, 0.0, 0.0], [m_val / 2.0, 0.0, 0.0]]]), (n_ext, 1, 1)
            )
            cal_ex = w3e.CausalFP2ParamCalibrator3E(family="F1")
            diag_ex = cal_ex.fit_cal_stage2(
                hazard_logits=z_ext,
                fp_outcome=oc_ext,
                fp_hit_step=hs_ext,
                days=d_ext,
                mat_days=m_ext,
                weights_kish=w_ext,
                fit_end_day=17337,
            )
            assert float(diag_ex[17]["raw_nll"]) == m_val
            assert float(diag_ex[17]["n_samples"]) == float(n_ext)

    # -------------------------------------------------------------------------
    # T14-B-P0-02: Zero gradient saturation on `w=[7,2,7,2]` at `5e307` (`7/18, 1/9`)!
    # -------------------------------------------------------------------------
    logits_g = torch.tensor(
        [[[5e307, 0.0, 0.0], [5e307, 0.0, 0.0]]] * 4, dtype=torch.float64, requires_grad=True
    )
    res_g = w3e.compute_kish_fp_censored_nll_fp64(
        logits_g,
        torch.zeros(4, dtype=torch.int64),
        torch.ones(4, dtype=torch.int64),
        weights_kish=torch.tensor([7.0, 2.0, 7.0, 2.0], dtype=torch.float64),
        fm8_partition_ids=torch.tensor([17, 17, 35, 35], dtype=torch.int64),
        active_fm8_codes=(17, 35),
    )
    assert abs(float(res_g["loss_fp_nll"].detach()) - 1e308) / 1e308 < 1e-12
    res_g["loss_fp_nll"].backward()
    assert logits_g.grad is not None
    expected_up = torch.tensor([7.0 / 18.0, 1.0 / 9.0, 7.0 / 18.0, 1.0 / 9.0], dtype=torch.float64)
    for step_j in (0, 1):
        assert torch.allclose(logits_g.grad[:, step_j, 0], expected_up, atol=1e-12, rtol=1e-12)

    # -------------------------------------------------------------------------
    # T14-B-P0-03: Unrepresentable `2e308` row emits `inf` (never finite `1e308` or `NaN`)!
    # -------------------------------------------------------------------------
    z_inf = torch.zeros((2, 2, 3), dtype=torch.float64)
    z_inf[0, :, 0] = 1e308
    z_inf[1, :, 0] = 5e307
    for pids_inf, codes_inf in (([17, 17], (17,)), ([17, 35], (17, 35))):
        for oc_val in (w3e.FP_OUTCOME_SURVIVE, w3e.FP_OUTCOME_RIGHT_CENSORED):
            r_inf = w3e.compute_kish_fp_censored_nll_fp64(
                z_inf,
                torch.full((2,), oc_val, dtype=torch.int64),
                torch.ones(2, dtype=torch.int64),
                fm8_partition_ids=torch.tensor(pids_inf, dtype=torch.int64),
                active_fm8_codes=codes_inf,
            )
            assert math.isinf(float(r_inf["loss_fp_nll"].detach()))
    # Legitimate exclusion via `valid_mask=[False, True]` or `weights=[0, 1]` yields exact `1e308`!
    for vm_ex, w_ex in (
        (torch.tensor([False, True], dtype=torch.bool), None),
        (None, torch.tensor([0.0, 1.0], dtype=torch.float64)),
    ):
        r_ex = w3e.compute_kish_fp_censored_nll_fp64(
            z_inf,
            torch.zeros(2, dtype=torch.int64),
            torch.ones(2, dtype=torch.int64),
            valid_mask=vm_ex,
            weights_kish=w_ex,
            fm8_partition_ids=torch.tensor([17, 35], dtype=torch.int64),
            active_fm8_codes=(17, 35),
        )
        assert abs(float(r_ex["loss_fp_nll"].detach()) - 1e308) / 1e308 < 1e-12

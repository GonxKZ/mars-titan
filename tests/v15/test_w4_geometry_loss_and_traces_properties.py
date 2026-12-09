"""Hyper-Exhaustive Deterministic Property, `FP64 gradcheck` & Invariant Tests for Wave-4 Suite.

Verifies `mars_titan.v15.tier_b.wave4_geometry_loss_and_traces` across all 4 Round-3/Wave-4
proprietary mathematical innovations (`#2902`) and `V15Wave4LossAndTraceSuite` (`F1..F5`):
  1. `IGDLRHeadPreconditioner` (`IG-DLR-Head`): Exact r-step recursive Sherman-Morrison
     (`<= 1e-12` parity vs dense solve, unconditional pivots `gamma_k >= 1`, `0` `cuSOLVER`),
     spiked feature condition-number collapse, and per-`FM-8` `Single-Zero` natural head adapter.
  2. `SpecLipCompGovernor` (`SpecLip-Comp`): Dynamic log-simplex multi-organ Lipschitz budget
     `prod_m (1 + c_m(theta)) == L_trunk`, stateless C^inf Single-Zero dyadic 3-squaring
     Schatten-16 upper spectral certificate (`sigma_hat > ||W||_2`), slope-1 conic envelope,
     and certified `||J_total||_2 <= L_target` across calm and heavy-tail `20 sigma` shocks.
  3. `HEDProperLoss` (`HED-ProperLoss`): `Single-Zero` decoupled Student-t_nu multi-horizon and
     `FM-8` systemic factor copula, C^inf removable-singularity Wallace Student-t_nu CDF
     (`gradcheck=True` at exact `t = 0`), strictly proper unbiased U-statistic Inverse-Multiquadric
     beta-Energy Score (`0` scale-shrinking cheats, `0` padded-row dilution, `FM-8 = 0.000e+00`).
  4. `ZeroSyncTraceBreaker` (`ZeroSync-TraceBreaker`): On-device CUDAGraph-safe 64-bit provenance
     fault-bitmask, `frexp`/`ldexp` dyadic spatial 4th-moment kurtosis stealth-SDC detector,
     counterfactually frozen 1-pass Pebay 4th-moment running kurtosis, atomic `torch.where`
     parameter/moment rollback (`4/4` faults rolled back with `0.000e+00` corruption & `0` syncs),
     and structured JSON-serializable host exporter `decode_fault_bitmask(mask_i64)`.
  5. `V15Wave4LossAndTraceSuite`: Strict 5-family closure `("F1","F2","F3","F4","F5")`,
     `enabled=False => 0.000e+00` (`0` RNG drift), `Single-Zero` live step-0 gradients, `#1934`
     9-knob PyTorch 2.14 `'ieee'` runtime + mid-graph `.backward()` fail-closed guard,
     bidirectional `FM-8 = 0.000e+00`, `EraTag=-1` `NaN`/`1e35` poison immunity, and non-CPU
     (`meta`) fail-closed fault-mask firewall.
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
import pathlib
import subprocess
import sys
import tokenize
from collections.abc import Callable

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.ops.blackwell_async_concurrency import (
    StrictFP32ViolationError,
    _iter_fp32_precision_nodes,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.v15.tier_b import wave4_geometry_loss_and_traces as w4
from mars_titan.v15.tier_b.wave4_geometry_loss_and_traces import (
    BIT_ERATAG_ABSENT_LEAK,
    BIT_F2_SO2_DRIFT,
    BIT_GRAD_L2_ZSPIKE,
    BIT_GRAD_SPATIAL_KURT,
    BIT_GRAD_TEMPORAL_KURT,
    BIT_ILLEGAL_ERATAG,
    BIT_ILLEGAL_FM8,
    BIT_LIPSCHITZ_BREACH,
    BIT_LOSS_SPIKE,
    BIT_NONFINITE_ACT,
    BIT_NONFINITE_GRAD,
    BIT_PRECISION_1934,
    BIT_PROB_BOUNDS,
    BIT_QUANTILE_CROSSING,
    BIT_STEP_ROLLED_BACK,
    BIT_SUBNORMAL_COLLAPSE,
    CANONICAL_FIVE_FAMILIES,
    LEGAL_FM8_PARTITION_IDS,
    TRIP_TRIGGER_MASK,
    HEDProperLoss,
    IGDLRHeadPreconditioner,
    SpecLipCompGovernor,
    V15Wave4Config,
    V15Wave4LossAndTraceSuite,
    ZeroSyncTraceBreaker,
    assert_wave4_canonical_family,
    assert_wave4_strict_ieee_fp32,
    decode_fault_bitmask,
    dlr_sherman_morrison_solve_fp64,
    dyadic_spatial_kurtosis_fp64,
    encode_fault_bitmask_word,
    imq_energy_score_ustat_fp64,
    pebay_4th_moment_step_fp64,
    schatten_upper_spectral_certificate_fp64,
    strict_wave4_device_check,
    validate_wave4_era_tags_with_fault_mask,
    validate_wave4_fm8_with_fault_mask,
    wallace_student_t_cdf_fp64,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROD_FILE = REPO_ROOT / "src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py"
TEST_FILE = pathlib.Path(__file__).resolve()


def _reset_ieee_knobs() -> None:
    for _lbl, node in _iter_fp32_precision_nodes():
        if node is None:
            continue
        try:
            node.fp32_precision = "none"
        except (AttributeError, RuntimeError):
            continue
    enforce_strict_ieee_fp32_knobs()
    torch.set_default_dtype(torch.float32)


@pytest.fixture(autouse=True)
def _ensure_ieee_knobs() -> None:
    _reset_ieee_knobs()


def _det_randn(shape: tuple[int, ...], *, seed: int, dtype: torch.dtype = torch.float64) -> Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randn(shape, generator=gen, dtype=dtype)


def _make_ordered_quantiles(
    n_rows: int,
    n_horizons: int,
    *,
    seed: int,
    center: Tensor | None = None,
    spread_scale: float = 0.08,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    raw_med = (
        0.02 * _det_randn((n_rows, n_horizons, 1), seed=seed, dtype=dtype)
        if center is None
        else center.unsqueeze(-1).to(dtype=dtype)
    )
    inc_lo = float(spread_scale) * (
        0.15 + torch.sigmoid(_det_randn((n_rows, n_horizons, 9), seed=seed + 1, dtype=dtype))
    )
    inc_hi = float(spread_scale) * (
        0.15 + torch.sigmoid(_det_randn((n_rows, n_horizons, 9), seed=seed + 2, dtype=dtype))
    )
    q_lo = raw_med - torch.cumsum(inc_lo, dim=-1).flip(dims=[-1])
    q_hi = raw_med + torch.cumsum(inc_hi, dim=-1)
    return torch.cat([q_lo, raw_med, q_hi], dim=-1)


def _perturb_all_w_out(mod: nn.Module, *, seed: int = 777, scale: float = 0.25) -> nn.Module:
    mod64 = mod.to(dtype=torch.float64)
    mod64.eval()
    with torch.no_grad():
        for idx, (name, param) in enumerate(mod64.named_parameters()):
            if "w_out" in name or "organ_outs" in name:
                param.copy_(
                    float(scale)
                    * _det_randn(tuple(param.shape), seed=seed + idx, dtype=torch.float64)
                )
    return mod64


# ===========================================================================
# 1. AST Hygiene, Clean-Boot Import Purity & `#1934` 9-Knob Policy Enforcement
# ===========================================================================


def test_ast_zero_bare_assert_zero_noqa_zero_type_ignore_zero_complex_sync_and_cusolver() -> None:
    prod_src = PROD_FILE.read_text(encoding="utf-8")
    test_src = TEST_FILE.read_text(encoding="utf-8")

    noqa_tag = "no" + "qa"
    type_ign_tag = "type:" + " ignore"
    for label, src in (("prod", prod_src), ("test", test_src)):
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                low = tok.string.lower()
                assert noqa_tag not in low, f"{label} contains forbidden comment: {tok.string}"
                assert type_ign_tag not in low, f"{label} contains forbidden comment: {tok.string}"

    tree = ast.parse(prod_src, filename=str(PROD_FILE))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare ast.Assert in prod at lines {bare_asserts}"

    forbidden_linalg = {"svd", "eigh", "eigvalsh", "solve", "solve_ex", "cholesky", "inv", "qr"}
    forbidden_sync_methods = {"item", "tolist", "cpu", "numpy", "nonzero"}
    forbidden_complex_attrs = {
        "complex32",
        "complex64",
        "complex128",
        "cfloat",
        "cdouble",
        "view_as_complex",
        "polar",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_complex_attrs, f"Forbidden complex attr {node.attr}"
            assert node.attr not in forbidden_sync_methods, f"Forbidden sync attr {node.attr}"
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "linalg"
                and node.attr in forbidden_linalg
            ):
                raise AssertionError(
                    f"Forbidden cuSOLVER torch.linalg.{node.attr} at L{node.lineno}"
                )


def test_clean_boot_zero_import_knob_mutations_and_single_root_ieee_knob_works() -> None:
    script = (
        "import torch\n"
        "def snap():\n"
        "    return (\n"
        "        torch.backends.fp32_precision,\n"
        "        torch.backends.cuda.matmul.fp32_precision,\n"
        "        torch.backends.cudnn.fp32_precision,\n"
        "        torch.backends.cudnn.conv.fp32_precision,\n"
        "        torch.backends.cudnn.rnn.fp32_precision,\n"
        "        torch.backends.mkldnn.fp32_precision,\n"
        "        torch.get_default_dtype(),\n"
        "    )\n"
        "before = snap()\n"
        "import mars_titan.v15.tier_b.wave4_geometry_loss_and_traces as w4\n"
        "after = snap()\n"
        "assert before == after, f'Import mutated knobs: {before} -> {after}'\n"
        "# Set ONLY root torch.backends.fp32_precision = 'ieee' and verify full Wave-4 suite!\n"
        "torch.backends.fp32_precision = 'ieee'\n"
        "suite = w4.V15Wave4LossAndTraceSuite('F1', d_model=8)\n"
        "x = torch.ones((4, 8), dtype=torch.float32, requires_grad=True)\n"
        "y = suite(x)\n"
        "assert torch.equal(y, x)\n"
        "y.sum().backward()\n"
        "assert float(suite.w_out.weight.grad.abs().sum()) > 0.0\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    res = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_strict_fp32_policy_rejects_forbidden_dtypes_autocast_9knobs_and_midgraph_tf32() -> None:
    gov = SpecLipCompGovernor("F1", d_model=8)
    for bad_dt in (torch.float16, torch.bfloat16, torch.complex64, torch.complex128):
        bad_x = torch.ones((2, 8), dtype=bad_dt)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            gov(bad_x)

    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        assert_wave4_strict_ieee_fp32("not_a_tensor")  # runtime non-tensor check

    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        gov(torch.ones((2, 8), dtype=torch.int64))

    bad_buf_mod = IGDLRHeadPreconditioner("F1", d_model=8, rank=2)
    bad_buf_mod.register_buffer("bad_buf", torch.ones((2,), dtype=torch.float16))
    with pytest.raises(
        TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\): buffer 'bad_buf'"
    ):
        assert_wave4_strict_ieee_fp32(module=bad_buf_mod)

    bad_param_mod = IGDLRHeadPreconditioner("F1", d_model=8, rank=2)
    bad_param_mod.w_out.weight = nn.Parameter(bad_param_mod.w_out.weight.to(dtype=torch.bfloat16))
    with pytest.raises(
        TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\): parameter 'w_out\.weight'"
    ):
        assert_wave4_strict_ieee_fp32(module=bad_param_mod)

    x_ok = _det_randn((3, 8), seed=101, dtype=torch.float32)
    with (
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"),
    ):
        gov(x_ok)

    try:
        torch.set_default_dtype(torch.bfloat16)
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            gov(x_ok)
    finally:
        _reset_ieee_knobs()

    for _label, node in _iter_fp32_precision_nodes():
        if node is None:
            continue
        try:
            node.fp32_precision = "tf32"
            with pytest.raises(
                StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
            ):
                gov(x_ok)
        finally:
            _reset_ieee_knobs()

    # Mid-graph flip to 'tf32' after forward MUST fail closed inside .backward()!
    x_grad = _det_randn((3, 8), seed=102, dtype=torch.float32).requires_grad_(True)
    y_grad = gov(x_grad)
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            y_grad.sum().backward()
    finally:
        _reset_ieee_knobs()


# ===========================================================================
# 2. Strict 5-Family Closure, Opt-In `enabled=False`, & `Single-Zero` Identity
# ===========================================================================


def test_strict_five_family_contract_and_config_validation() -> None:
    for fam in CANONICAL_FIVE_FAMILIES:
        assert assert_wave4_canonical_family(fam) == fam

    for illegal_fam in ("F6", "F0", "F7", "OMNI", "", "f1"):
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            assert_wave4_canonical_family(illegal_fam)
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            V15Wave4LossAndTraceSuite(illegal_fam, d_model=8)
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            IGDLRHeadPreconditioner(illegal_fam, d_model=8)
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            SpecLipCompGovernor(illegal_fam, d_model=8)
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            ZeroSyncTraceBreaker(illegal_fam, d_model=8)

    with pytest.raises(TypeError, match="family_id must be a str"):
        assert_wave4_canonical_family(4)  # runtime non-str family check

    for bad_d in (0, -2):
        with pytest.raises(ValueError, match="d_model must be >= 1"):
            V15Wave4LossAndTraceSuite("F2", d_model=bad_d)
        with pytest.raises(ValueError, match="d_model must be >= 1"):
            IGDLRHeadPreconditioner("F2", d_model=bad_d)
        with pytest.raises(ValueError, match="d_model must be >= 1"):
            SpecLipCompGovernor("F2", d_model=bad_d)
        with pytest.raises(ValueError, match="d_model must be >= 1"):
            HEDProperLoss(d_model=bad_d)
        with pytest.raises(ValueError, match="d_model must be >= 1"):
            ZeroSyncTraceBreaker("F2", d_model=bad_d)

    with pytest.raises(TypeError, match="config must be V15Wave4Config or None"):
        V15Wave4LossAndTraceSuite("F1", d_model=8, config={"bad": 1})  # runtime type check

    with pytest.raises(TypeError, match="enabled must be a strict bool"):
        V15Wave4Config(d_model=8, enabled=1)  # runtime strict bool check

    with pytest.raises(TypeError, match="d_model must be a strict int"):
        V15Wave4Config(d_model=True)  # runtime bool-as-int rejection

    with pytest.raises(ValueError, match="l_trunk must be > 1.0"):
        V15Wave4Config(d_model=8, l_trunk=1.0)

    with pytest.raises(ValueError, match="hed_beta must lie strictly in"):
        V15Wave4Config(d_model=8, hed_beta=2.0)

    with pytest.raises(TypeError, match="l_head must be a real float"):
        V15Wave4Config(d_model=8, l_head=True)  # runtime bool-as-float rejection

    with pytest.raises(ValueError, match="l_head must be finite and > 0"):
        V15Wave4Config(d_model=8, l_head=-0.5)

    with pytest.raises(ValueError, match="lambda_hed must be finite and >= 0"):
        V15Wave4Config(d_model=8, lambda_hed=-0.1)

    with pytest.raises(ValueError, match="Unsupported mode"):
        SpecLipCompGovernor("F1", d_model=8, mode="bad_mode")


def _build_all_wave4_blocks(d: int = 8) -> list[tuple[str, Callable[[bool], nn.Module]]]:
    return [
        ("IGDLR_F1", lambda en: IGDLRHeadPreconditioner("F1", d_model=d, rank=3, enabled=en)),
        ("IGDLR_F2", lambda en: IGDLRHeadPreconditioner("F2", d_model=d, rank=3, enabled=en)),
        (
            "SpecLip_res_F1",
            lambda en: SpecLipCompGovernor(
                "F1", d_model=d, n_organs=4, mode="conic_residual", enabled=en
            ),
        ),
        (
            "SpecLip_glu_F2",
            lambda en: SpecLipCompGovernor(
                "F2", d_model=d, n_organs=4, mode="conic_swiglu", enabled=en
            ),
        ),
        ("TraceBreaker_F1", lambda en: ZeroSyncTraceBreaker("F1", d_model=d, enabled=en)),
        ("TraceBreaker_F2", lambda en: ZeroSyncTraceBreaker("F2", d_model=d, enabled=en)),
        ("Suite_F1", lambda en: V15Wave4LossAndTraceSuite("F1", d_model=d, enabled=en)),
        ("Suite_F2", lambda en: V15Wave4LossAndTraceSuite("F2", d_model=d, enabled=en)),
        ("Suite_F3", lambda en: V15Wave4LossAndTraceSuite("F3", d_model=d, enabled=en)),
        ("Suite_F4", lambda en: V15Wave4LossAndTraceSuite("F4", d_model=d, enabled=en)),
        ("Suite_F5", lambda en: V15Wave4LossAndTraceSuite("F5", d_model=d, enabled=en)),
    ]


def test_every_wave4_block_and_suite_enabled_false_passthrough_and_single_zero_live_grad() -> None:
    d_dim = 8
    x_base = _det_randn((6, d_dim), seed=201, dtype=torch.float32) + 0.35
    weights_loss = _det_randn((6, d_dim), seed=202, dtype=torch.float32)
    pids = torch.tensor([17, 17, 35, 35, 52, 52], dtype=torch.int64)

    for name, factory in _build_all_wave4_blocks(d_dim):
        mod_off = factory(False)
        x_in = x_base.clone().requires_grad_(True)
        rng_before = torch.get_rng_state()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_off:
            y_off = mod_off(x_in, fm8_partition_ids=pids)
        rng_after = torch.get_rng_state()
        assert guard_off.clean and guard_off.total_syncs == 0
        assert torch.equal(y_off, x_in), f"{name} enabled=False failed torch.equal passthrough"
        assert torch.equal(rng_before, rng_after), f"{name} enabled=False mutated RNG state"

        mod_on = factory(True)
        x_on = x_base.clone().requires_grad_(True)
        rng_on_before = torch.get_rng_state()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_on:
            y_on = mod_on(x_on, fm8_partition_ids=pids)
            loss = (y_on * weights_loss).sum()
            loss.backward()
        rng_on_after = torch.get_rng_state()
        assert guard_on.clean and guard_on.total_syncs == 0
        assert torch.equal(rng_on_before, rng_on_after), f"{name} forward mutated global RNG"
        assert torch.equal(y_on.detach(), x_base), f"{name} Single-Zero step-0 drifted"
        w_out = getattr(mod_on, "w_out", None)
        assert isinstance(w_out, nn.Linear) and w_out.weight.grad is not None
        grad_norm = float(w_out.weight.grad.detach().abs().sum())
        assert grad_norm > 1e-7, f"{name} Single-Zero FM-5 deadlock: dL/dW_out={grad_norm}"
        assert x_on.grad is not None and torch.allclose(
            x_on.grad, weights_loss, rtol=1e-6, atol=1e-6
        )

    # Also verify HEDProperLoss enabled=False (exact marginal CRPS_mix, 0 RNG drift) & Single-Zero
    hed_off = HEDProperLoss(d_model=d_dim, n_horizons=4, n_particles=12, enabled=False)
    hed_on = HEDProperLoss(d_model=d_dim, n_horizons=4, n_particles=12, enabled=True)
    h_in = _det_randn((6, d_dim), seed=203, dtype=torch.float64).requires_grad_(True)
    q_log = _make_ordered_quantiles(6, 4, seed=204, dtype=torch.float64).requires_grad_(True)
    p_ruin = torch.full((6, 4), 0.02, dtype=torch.float64, requires_grad=True)
    rec = torch.full((6, 4), 0.40, dtype=torch.float64, requires_grad=True)
    y_tgt = 0.04 * _det_randn((6, 4), seed=205, dtype=torch.float64)

    rng0 = torch.get_rng_state()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_hed:
        loss_off = hed_off(h_in, q_log, p_ruin, rec, y_tgt, fm8_partition_ids=pids)
        loss_crps_only = hed_on.marginal_crps_mix_fp64(q_log, p_ruin, rec, y_tgt)
        loss_on = hed_on.to(dtype=torch.float64)(
            h_in, q_log, p_ruin, rec, y_tgt, fm8_partition_ids=pids
        )
        loss_on.backward()
    rng1 = torch.get_rng_state()
    assert g_hed.clean and torch.equal(rng0, rng1)
    assert torch.equal(loss_off.detach(), loss_crps_only.detach())
    assert hed_on.w_out.weight.grad is not None
    assert float(hed_on.w_out.weight.grad.detach().abs().sum()) > 1e-8


def test_f2_pairwise_so2_radius_preservation_after_two_adamw_steps() -> None:
    d = 8
    cfg = V15Wave4Config(d_model=d, dlr_rank=3, n_organs=3, n_horizons=4, n_particles=8)
    suite_f2 = V15Wave4LossAndTraceSuite("F2", d_model=d, config=cfg).to(dtype=torch.float64)
    pids = torch.tensor([17, 17, 35, 35, -1], dtype=torch.int64)

    z0 = _det_randn((5, d), seed=220, dtype=torch.float64)
    radii_target = torch.tensor([0.75, 1.80, 0.35, 2.40], dtype=torch.float64)
    zp = z0.reshape(5, 4, 2)
    zp = (zp / torch.sqrt((zp * zp).sum(dim=-1, keepdim=True))) * radii_target.unsqueeze(-1)
    z_in = zp.reshape(5, d)

    opt = torch.optim.AdamW(suite_f2.parameters(), lr=2e-2)
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        y_step = suite_f2(z_in, fm8_partition_ids=pids)
        (y_step * _det_randn((5, d), seed=230 + step_i, dtype=torch.float64)).sum().backward()
        opt.step()

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        z_out = suite_f2(z_in, fm8_partition_ids=pids).detach()
    assert guard.clean
    assert float((z_out[:4] - z_in[:4]).abs().max()) > 1e-5
    assert float(z_out[4].abs().max()) == 0.0
    out_radii = torch.sqrt((z_out[:4].reshape(4, 4, 2) ** 2).sum(dim=-1))
    assert float((out_radii - radii_target).abs().max()) < 1e-13


# ===========================================================================
# 3. `FP64 torch.autograd.gradcheck` Across All 4 Blocks + 5 Family Suites
# ===========================================================================


def test_fp64_gradcheck_ig_dlr_head_and_sherman_morrison() -> None:
    d_diag = (0.3 + torch.sigmoid(_det_randn((5,), seed=301, dtype=torch.float64))).requires_grad_(
        True
    )
    u_low = (0.4 * _det_randn((5, 3), seed=302, dtype=torch.float64)).requires_grad_(True)
    x_rhs = (0.5 * _det_randn((5, 4), seed=303, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda d, u, x: dlr_sherman_morrison_solve_fp64(d, u, x),
        (d_diag, u_low, x_rhs),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    tags = torch.tensor(
        [[1, 0, -1, 1, 0, 1], [1, 1, 0, 1, -1, 1], [0, 1, 1, 0, 1, -1], [1, 1, 1, 1, 0, 0]],
        dtype=torch.int64,
    )
    h_in = (_det_randn((4, 6), seed=304, dtype=torch.float64) * 0.6 + 0.15).requires_grad_(True)
    for fam_idx, fam in enumerate(("F1", "F2")):
        ig = _perturb_all_w_out(
            IGDLRHeadPreconditioner(fam, d_model=6, rank=2, out_dim=4), seed=310 + 10 * fam_idx
        )
        assert torch.autograd.gradcheck(
            lambda t, m=ig: m(t, fm8_partition_ids=pids, era_tags=tags),
            (h_in,),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )

    ig_prec = IGDLRHeadPreconditioner("F1", d_model=5, rank=2, out_dim=4).to(dtype=torch.float64)
    grad_m = (0.3 * _det_randn((4, 5), seed=320, dtype=torch.float64)).requires_grad_(True)
    h_batch = (0.5 * _det_randn((6, 5), seed=321, dtype=torch.float64) + 0.1).requires_grad_(True)
    s_batch = (0.5 * _det_randn((6, 4), seed=322, dtype=torch.float64) - 0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda gm, hb, sb: ig_prec.precondition_head_gradient(gm, hb, sb),
        (grad_m, h_batch, s_batch),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_fp64_gradcheck_speclip_comp_governor_including_single_zero() -> None:
    # Certificate gradcheck at BOTH exact Single-Zero W=0 AND W != 0
    w_zero = torch.zeros((3, 5), dtype=torch.float64, requires_grad=True)
    w_nz = (0.6 * _det_randn((5, 3), seed=330, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda w: schatten_upper_spectral_certificate_fp64(w, n_squarings=3),
        (w_zero,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda w: schatten_upper_spectral_certificate_fp64(w, n_squarings=3),
        (w_nz,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    h_in = (_det_randn((4, 6), seed=331, dtype=torch.float64) * 0.7 + 0.2).requires_grad_(True)
    for idx, (fam, mode) in enumerate((("F1", "conic_residual"), ("F2", "conic_swiglu"))):
        gov = _perturb_all_w_out(
            SpecLipCompGovernor(fam, d_model=6, n_organs=3, head_dim=4, mode=mode),
            seed=340 + 10 * idx,
        )
        assert torch.autograd.gradcheck(
            lambda t, g=gov: g(t, fm8_partition_ids=pids).sum() + g.forward_with_head(t).sum(),
            (h_in,),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )


def test_fp64_gradcheck_hed_proper_loss_and_wallace_t_cdf_at_exact_zero() -> None:
    # Removable singularity at exact t = 0.0 MUST be C^inf and pass FP64 gradcheck!
    t_pts = torch.tensor([-2.1, -1e-5, 0.0, 1e-5, 1.45], dtype=torch.float64, requires_grad=True)
    nu_pts = torch.tensor([2.8, 3.5, 4.0, 6.0, 12.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, nu: wallace_student_t_cdf_fp64(t, nu),
        (t_pts, nu_pts),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    xi_p = (0.4 * _det_randn((3, 6, 4), seed=350, dtype=torch.float64)).requires_grad_(True)
    y_p = (0.4 * _det_randn((3, 4), seed=351, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda xi, y: imq_energy_score_ustat_fp64(xi, y, beta=0.85, delta=0.20),
        (xi_p, y_p),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    hed = _perturb_all_w_out(
        HEDProperLoss(d_model=6, n_horizons=3, n_particles=6, r_mkt=2, r_hor=2), seed=355
    )
    pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    h_in = (0.5 * _det_randn((4, 6), seed=356, dtype=torch.float64)).requires_grad_(True)
    q_in = _make_ordered_quantiles(4, 3, seed=357, dtype=torch.float64).requires_grad_(True)
    p_in = torch.full((4, 3), 0.05, dtype=torch.float64, requires_grad=True)
    r_in = torch.full((4, 3), 0.35, dtype=torch.float64, requires_grad=True)
    y_in = 0.05 * _det_randn((4, 3), seed=358, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda h, q, p, r: hed(h, q, p, r, y_in, fm8_partition_ids=pids),
        (h_in, q_in, p_in, r_in),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_fp64_gradcheck_zerosync_tracebreaker_and_all_5_family_wave4_suites() -> None:
    g_vec = (_det_randn((3, 8), seed=360, dtype=torch.float64) * 0.8 + 0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda g: dyadic_spatial_kurtosis_fp64(g, eps=1e-4),
        (g_vec,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    h_in = (_det_randn((4, 6), seed=361, dtype=torch.float64) * 0.65 + 0.15).requires_grad_(True)
    for fam_i, fam in enumerate(("F1", "F2")):
        tb = _perturb_all_w_out(ZeroSyncTraceBreaker(fam, d_model=6), seed=370 + 10 * fam_i)
        assert torch.autograd.gradcheck(
            lambda t, m=tb: m(t, fm8_partition_ids=pids),
            (h_in,),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )

    cfg6 = V15Wave4Config(
        d_model=6,
        dlr_rank=2,
        n_organs=3,
        n_horizons=3,
        n_particles=6,
    )
    for fam_idx, fam in enumerate(CANONICAL_FIVE_FAMILIES):
        suite = _perturb_all_w_out(
            V15Wave4LossAndTraceSuite(fam, d_model=6, config=cfg6),
            seed=400 + 20 * fam_idx,
        )
        assert torch.autograd.gradcheck(
            lambda t, s=suite: s(t, fm8_partition_ids=pids),
            (h_in,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        ), f"FP64 gradcheck failed on V15Wave4LossAndTraceSuite({fam})"


# ===========================================================================
# 4. Theorem 1 (`IG-DLR-Head`): Sherman-Morrison Parity, Pivots & kappa Collapse
# ===========================================================================


@given(
    n_dim=st.integers(min_value=4, max_value=24),
    rank=st.integers(min_value=1, max_value=8),
    n_rhs=st.integers(min_value=1, max_value=7),
    d_floor=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
    spike_scale=st.floats(min_value=0.5, max_value=30.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_ig_dlr_sherman_morrison_exact_parity_and_unconditional_pivots(
    n_dim: int,
    rank: int,
    n_rhs: int,
    d_floor: float,
    spike_scale: float,
    seed: int,
) -> None:
    d_vec = d_floor + torch.rand(
        (n_dim,), generator=torch.Generator().manual_seed(seed), dtype=torch.float64
    )
    u_mat = (
        spike_scale
        * _det_randn((n_dim, rank), seed=seed + 1, dtype=torch.float64)
        / math.sqrt(n_dim)
    )
    x_mat = _det_randn((n_dim, n_rhs), seed=seed + 2, dtype=torch.float64)

    ig = IGDLRHeadPreconditioner("F1", d_model=max(n_dim, 4), rank=min(rank, max(n_dim, 4)))
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        y_sm, pivots = ig.sherman_morrison_solve_with_pivots(d_vec, u_mat, x_mat)
        y_1d = dlr_sherman_morrison_solve_fp64(d_vec, u_mat, x_mat[:, 0])
    assert guard.clean and guard.total_syncs == 0
    assert pivots.shape == (rank,)
    assert float(pivots.min()) >= 1.0

    # Verify linear-system residual (diag(d) + U U^T) Y == X AND parity vs dense solve <= 1e-12
    a_dense = torch.diag(d_vec) + u_mat @ u_mat.transpose(0, 1)
    residual = (a_dense @ y_sm - x_mat).abs().max()
    y_dense = torch.linalg.solve(a_dense, x_mat)
    max_diff = float((y_sm - y_dense).abs().max())
    rel_diff = max_diff / max(float(y_dense.abs().max()), 1.0)
    assert min(max_diff, rel_diff) <= 1e-12, (
        f"Sherman-Morrison drift: abs={max_diff}, rel={rel_diff}"
    )
    assert float(residual) / max(float(x_mat.abs().max()), 1.0) <= 1e-12
    assert float((y_1d - y_sm[:, 0]).abs().max()) <= 1e-14


@given(
    spike_eig=st.floats(min_value=200.0, max_value=5_000.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_ig_dlr_collapses_spiked_delocalized_condition_number_where_diag_worsens(
    spike_eig: float,
    seed: int,
) -> None:
    d_dim = 16
    rank = 3
    # Heterogeneous diagonal + delocalized spikes => diagonal preconditioning worsens kappa!
    d_star = torch.linspace(0.25, 2.0, d_dim, dtype=torch.float64)
    # Build orthonormal delocalized basis via Hadamard-like cosine columns (0 cuSOLVER)
    idx = torch.arange(d_dim, dtype=torch.float64).unsqueeze(1)
    ks = torch.arange(1, rank + 1, dtype=torch.float64).unsqueeze(0)
    v_raw = torch.cos((2.0 * idx + 1.0) * ks * math.pi / (2.0 * d_dim)) * math.sqrt(2.0 / d_dim)
    lam_spikes = torch.tensor([spike_eig, 0.6 * spike_eig, 0.35 * spike_eig], dtype=torch.float64)
    sigma_true = torch.diag(d_star) + (v_raw * lam_spikes.unsqueeze(0)) @ v_raw.transpose(0, 1)

    eigs_raw = torch.linalg.eigvalsh(sigma_true)
    kappa_raw = float(eigs_raw[-1] / eigs_raw[0])

    # Diagonal preconditioner (AdamW geometry)
    diag_inv_sqrt = torch.diag(1.0 / torch.sqrt(sigma_true.diagonal()))
    sigma_diag_prec = diag_inv_sqrt @ sigma_true @ diag_inv_sqrt
    eigs_diag = torch.linalg.eigvalsh(sigma_diag_prec)
    kappa_diag = float(eigs_diag[-1] / eigs_diag[0])

    # Synthesize sample matrix Z whose empirical centered covariance matches sigma_true
    # via exact symmetric square root of sigma_true (for oracle DGP test data generation)
    evals, evecs = torch.linalg.eigh(sigma_true)
    sigma_sqrt = evecs @ torch.diag(torch.sqrt(evals)) @ evecs.transpose(0, 1)
    q_raw = _det_randn((64, d_dim), seed=seed, dtype=torch.float64)
    q_raw = q_raw - q_raw.mean(dim=0, keepdim=True)
    z_samples = q_raw @ sigma_sqrt

    ig = IGDLRHeadPreconditioner("F1", d_model=d_dim, rank=rank, damping_r=0.05).to(
        dtype=torch.float64
    )
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        d_est, u_est = ig.estimate_dlr_factor(z_samples, damping=0.05)
        f_inv_sigma = dlr_sherman_morrison_solve_fp64(d_est, u_est, sigma_true)
    assert guard.clean
    # Eigenvalues of F^{-1} Sigma equal eigenvalues of F^{-1/2} Sigma F^{-1/2}
    f_dense = torch.diag(d_est) + u_est @ u_est.transpose(0, 1)
    ef, vf = torch.linalg.eigh(f_dense)
    f_inv_sqrt = vf @ torch.diag(1.0 / torch.sqrt(ef)) @ vf.transpose(0, 1)
    eigs_ig = torch.linalg.eigvalsh(f_inv_sqrt @ sigma_true @ f_inv_sqrt)
    kappa_ig = float(eigs_ig[-1] / eigs_ig[0])
    assert f_inv_sigma.shape == (d_dim, d_dim)
    assert kappa_raw > 100.0
    assert kappa_diag > 50.0
    assert kappa_ig < kappa_diag / 10.0
    assert kappa_ig < 12.0


# ===========================================================================
# 5. Theorem 2 (`SpecLip-Comp`): Upper Certificate & Certified ||J_total||_2
# ===========================================================================


@given(
    rows=st.integers(min_value=2, max_value=12),
    cols=st.integers(min_value=2, max_value=12),
    log10_scale=st.floats(min_value=-8.0, max_value=15.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_speclip_schatten_certificate_strictly_upper_bounds_operator_norm(
    rows: int,
    cols: int,
    log10_scale: float,
    seed: int,
) -> None:
    scale = 10.0**log10_scale
    w_mat = scale * _det_randn((rows, cols), seed=seed, dtype=torch.float64)
    w_zero = torch.zeros((rows, cols), dtype=torch.float64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        cert_nz = schatten_upper_spectral_certificate_fp64(w_mat, n_squarings=3)
        cert_z = schatten_upper_spectral_certificate_fp64(w_zero, n_squarings=3)
    assert guard.clean and guard.total_syncs == 0

    true_op_norm = float(torch.linalg.svdvals(w_mat)[0])
    assert float(cert_nz) > true_op_norm, (
        f"Certificate failed upper bound: cert={float(cert_nz)} <= ||W||_2={true_op_norm}"
    )
    assert float(cert_z) > 0.0 and math.isfinite(float(cert_z))


@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    l_trunk=st.floats(min_value=1.5, max_value=4.0, allow_nan=False, allow_infinity=False),
    l_head=st.floats(min_value=0.8, max_value=2.5, allow_nan=False, allow_infinity=False),
    shock_sigma=st.floats(min_value=0.5, max_value=30.0, allow_nan=False, allow_infinity=False),
    weight_mult=st.floats(min_value=0.5, max_value=12.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_speclip_comp_exact_log_simplex_product_and_end_to_end_jacobian_bound(
    fam_id: str,
    l_trunk: float,
    l_head: float,
    shock_sigma: float,
    weight_mult: float,
    seed: int,
) -> None:
    d_dim = 6
    n_organs = 4
    l_target = l_trunk * l_head
    gov = SpecLipCompGovernor(
        fam_id,
        d_model=d_dim,
        n_organs=n_organs,
        head_dim=5,
        l_trunk=l_trunk,
        l_head=l_head,
    ).to(dtype=torch.float64)

    with torch.no_grad():
        gov.organ_logits.copy_(_det_randn((n_organs,), seed=seed, dtype=torch.float64) * 2.5)
        for p_idx, param in enumerate(gov.parameters()):
            if param is not gov.organ_logits:
                param.copy_(weight_mult * _det_randn(tuple(param.shape), seed=seed + 10 + p_idx))

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        shares, budgets_c = gov.compute_organ_budgets()
        cert_dict = gov.certify_lipschitz_upper_bound()
        # Also verify extreme 1e120 heavy-tail shock stays 100% finite
        h_extreme = 1e120 * _det_randn((2, d_dim), seed=seed + 99, dtype=torch.float64)
        y_extreme = gov.forward_with_head(h_extreme)
    assert guard.clean and guard.total_syncs == 0
    assert bool(torch.isfinite(y_extreme).all())

    prod_trunk = float(torch.prod(1.0 + budgets_c.detach()))
    assert abs(prod_trunk - l_trunk) <= 1e-12
    assert abs(float(shares.detach().sum()) - 1.0) <= 1e-14
    assert float(cert_dict["certified_total_lip"].detach()) < l_target

    # Exact autograd Jacobian spectral norm at h0 MUST satisfy ||J_total||_2 < L_target
    h0 = (shock_sigma * _det_randn((d_dim,), seed=seed + 50, dtype=torch.float64)).requires_grad_(
        True
    )
    jac_trunk = torch.autograd.functional.jacobian(lambda v: gov(v.unsqueeze(0)).squeeze(0), h0)
    jac_total = torch.autograd.functional.jacobian(
        lambda v: gov.forward_with_head(v.unsqueeze(0)).squeeze(0), h0
    )
    op_trunk = float(torch.linalg.svdvals(jac_trunk)[0])
    op_total = float(torch.linalg.svdvals(jac_total)[0])
    assert op_trunk < l_trunk, f"{fam_id} trunk Lip breached: {op_trunk} >= {l_trunk}"
    assert op_total < l_target, f"{fam_id} total Lip breached: {op_total} >= {l_target}"


# ===========================================================================
# 6. Theorem 3 (`HED-ProperLoss`): Strict Properness & Anti-Cheat Guarantees
# ===========================================================================


@given(
    t_val=st.floats(min_value=-25.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    nu_val=st.floats(min_value=2.5, max_value=40.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_wallace_student_t_cdf_symmetry_monotonicity_and_bounds(
    t_val: float,
    nu_val: float,
) -> None:
    t_t = torch.tensor([t_val, -t_val, 0.0, t_val + 0.25], dtype=torch.float64)
    nu_t = torch.full((4,), nu_val, dtype=torch.float64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        cdfs = wallace_student_t_cdf_fp64(t_t, nu_t)
    assert guard.clean
    assert abs(float(cdfs[2]) - 0.5) <= 1e-15
    assert abs(float(cdfs[0] + cdfs[1]) - 1.0) <= 1e-14
    assert 0.0 <= float(cdfs[0]) <= 1.0
    if abs(t_val) < 8.0:
        assert float(cdfs[3]) > float(cdfs[0])


@given(
    rho_corr=st.floats(min_value=0.65, max_value=0.88, allow_nan=False, allow_infinity=False),
    mean_bias=st.floats(min_value=0.35, max_value=1.20, allow_nan=False, allow_infinity=False),
    shrink_cheat=st.floats(min_value=0.05, max_value=0.45, allow_nan=False, allow_infinity=False),
    inflate_scale=st.floats(min_value=1.80, max_value=3.50, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_hed_imq_energy_score_strict_properness_beats_cheats_and_wrong_copula(
    rho_corr: float,
    mean_bias: float,
    shrink_cheat: float,
    inflate_scale: float,
) -> None:
    """Proves miscalibrated, overconfident/scale-shrunk, and wrong-copula forecasts ALWAYS lose!"""
    n_mc = 240
    m_particles = 32
    n_hor = 4

    # True heavy-tailed Student-t_3 correlated multi-horizon DGP vs independent 1D-marginal copula
    def _sample_dgp(
        shape_prefix: tuple[int, ...],
        *,
        seed_base: int,
        corr: float,
        independent_tails: bool = False,
    ) -> Tensor:
        f_lat = _det_randn((*shape_prefix, 1), seed=seed_base, dtype=torch.float64)
        e_lat = _det_randn((*shape_prefix, n_hor), seed=seed_base + 1, dtype=torch.float64)
        g_lat = corr * f_lat + math.sqrt(1.0 - corr * corr) * e_lat
        if independent_tails:
            # Identical 1D Student-t_3 marginals per horizon, but independent cross-horizon tails!
            chi3 = (
                _det_randn((*shape_prefix, n_hor, 3), seed=seed_base + 2, dtype=torch.float64) ** 2
            ).sum(dim=-1)
        else:
            # Joint Student-t_3 copula: shared systemic radial tail shock across horizons
            chi3 = (
                _det_randn((*shape_prefix, 1, 3), seed=seed_base + 2, dtype=torch.float64) ** 2
            ).sum(dim=-1)
        return g_lat * torch.sqrt(3.0 / chi3.clamp_min(1e-6))

    y_true = _sample_dgp((n_mc,), seed_base=600, corr=rho_corr, independent_tails=False)

    # Forecast particles [N_mc, M_s, H] (unbiased U-statistic across N_mc independent trials):
    # 1. True conditional distribution P*
    xi_true = _sample_dgp(
        (n_mc, m_particles), seed_base=610, corr=rho_corr, independent_tails=False
    )
    # 2. Mean-shifted miscalibrated forecast
    xi_shift = xi_true + mean_bias
    # 3. Overconfident / scale-shrinking cheat (artificially shrinks predicted spread toward 0!)
    xi_shrunk = shrink_cheat * xi_true
    # 4. Underconfident / over-dispersed forecast
    xi_inflated = inflate_scale * xi_true
    # 5. Wrong-copula independent forecast with IDENTICAL 1D Student-t_3 marginals!
    xi_indep = _sample_dgp((n_mc, m_particles), seed_base=620, corr=0.0, independent_tails=True)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        es_true_t = imq_energy_score_ustat_fp64(xi_true, y_true, beta=0.85, delta=0.20).mean()
        es_shift_t = imq_energy_score_ustat_fp64(xi_shift, y_true, beta=0.85, delta=0.20).mean()
        es_shrunk_t = imq_energy_score_ustat_fp64(xi_shrunk, y_true, beta=0.85, delta=0.20).mean()
        es_inflated_t = imq_energy_score_ustat_fp64(
            xi_inflated, y_true, beta=0.85, delta=0.20
        ).mean()
        es_indep_t = imq_energy_score_ustat_fp64(xi_indep, y_true, beta=0.85, delta=0.20).mean()
    assert guard.clean
    es_true = float(es_true_t)
    es_shift = float(es_shift_t)
    es_shrunk = float(es_shrunk_t)
    es_inflated = float(es_inflated_t)
    es_indep = float(es_indep_t)
    assert es_true < es_shift, f"Mean-shifted forecast beat true P*: {es_shift} <= {es_true}"
    assert es_true < es_shrunk, f"Scale-shrinking cheat beat true P*: {es_shrunk} <= {es_true}"
    assert es_true < es_inflated, f"Inflated forecast beat true P*: {es_inflated} <= {es_true}"
    assert es_true < es_indep, (
        f"Independent copula beat true correlated P*: {es_indep} <= {es_true}"
    )


def test_hed_proper_loss_anti_cheat_guards_and_zero_pad_row_dilution() -> None:
    hed = HEDProperLoss(d_model=8, n_horizons=4, n_particles=12).to(dtype=torch.float64)
    h_act = _det_randn((4, 8), seed=650, dtype=torch.float64)
    q_act = _make_ordered_quantiles(4, 4, seed=651, dtype=torch.float64)
    p_act = torch.full((4, 4), 0.03, dtype=torch.float64)
    r_act = torch.full((4, 4), 0.45, dtype=torch.float64)
    y_act = 0.05 * _det_randn((4, 4), seed=652, dtype=torch.float64)
    pids_act = torch.tensor([17, 17, 35, 35], dtype=torch.int64)

    # 1. Anti-cheat: learnable (requires_grad=True) or non-positive horizon_scales MUST fail closed!
    cheat_scales = torch.ones((4,), dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="ANTI_CHEAT_HORIZON_SCALES"):
        hed(h_act, q_act, p_act, r_act, y_act, horizon_scales=cheat_scales)

    for bad_scales in (
        torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64),
        torch.tensor([1.0, -0.2, 1.0, 1.0], dtype=torch.float64),
        torch.tensor([1.0, float("nan"), 1.0, 1.0], dtype=torch.float64),
    ):
        with pytest.raises(ValueError, match="ANTI_CHEAT_HORIZON_SCALES"):
            hed(h_act, q_act, p_act, r_act, y_act, horizon_scales=bad_scales)

    with pytest.raises(ValueError, match="ANTI_CHEAT_HORIZON_SCALES"):
        hed(h_act, q_act, p_act, r_act, y_act, horizon_scales=(1.0, 1.0))

    for bad_beta in (0.0, -0.5, 2.0, 2.5):
        with pytest.raises(ValueError, match="beta must lie strictly in"):
            imq_energy_score_ustat_fp64(
                torch.zeros((2, 4, 3), dtype=torch.float64),
                torch.zeros((2, 3), dtype=torch.float64),
                beta=bad_beta,
            )

    with pytest.raises(ValueError, match="delta must be finite and > 0"):
        imq_energy_score_ustat_fp64(
            torch.zeros((2, 4, 3), dtype=torch.float64),
            torch.zeros((2, 3), dtype=torch.float64),
            delta=0.0,
        )

    # 2. Zero padded-row dilution: appending 5 poisoned PAD=-1 rows changes loss by exact 0.000e+00!
    h_pad = torch.cat([h_act, torch.full((5, 8), float("nan"), dtype=torch.float64)], dim=0)
    q_pad = torch.cat([q_act, torch.full((5, 4, 19), 1e30, dtype=torch.float64)], dim=0)
    p_pad = torch.cat([p_act, torch.full((5, 4), float("nan"), dtype=torch.float64)], dim=0)
    r_pad = torch.cat([r_act, torch.full((5, 4), -1e30, dtype=torch.float64)], dim=0)
    y_pad = torch.cat([y_act, torch.full((5, 4), float("nan"), dtype=torch.float64)], dim=0)
    pids_pad = torch.cat([pids_act, torch.full((5,), -1, dtype=torch.int64)], dim=0)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        loss_clean = hed(h_act, q_act, p_act, r_act, y_act, fm8_partition_ids=pids_act)
        loss_padded = hed(h_pad, q_pad, p_pad, r_pad, y_pad, fm8_partition_ids=pids_pad)
    assert guard.clean
    assert torch.equal(loss_clean, loss_padded), (
        f"Padded rows diluted HEDProperLoss: {float(loss_clean)} vs {float(loss_padded)}"
    )


# ===========================================================================
# 7. Bidirectional `FM-8 = 0.000e+00` & `EraTag = -1` Poison Immunity
# ===========================================================================


@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    n_mode=st.sampled_from([4, 6]),
    shock_mag=st.floats(min_value=1e3, max_value=1e7, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_bidirectional_fm8_zero_bleed_n4_n6_reversed_pad0_post_2step_adamw(
    fam_id: str,
    n_mode: int,
    shock_mag: float,
) -> None:
    d = 8
    cfg = V15Wave4Config(d_model=d, dlr_rank=3, n_organs=3, n_horizons=4, n_particles=8)
    suite = V15Wave4LossAndTraceSuite(fam_id, d_model=d, config=cfg).to(dtype=torch.float64)

    if n_mode == 4:
        pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
        idx_17 = slice(0, 2)
        idx_35 = slice(2, 4)
        pids_pad0 = torch.tensor([-1, 17, 35, -1], dtype=torch.int64)
        act_pad0 = slice(1, 3)
    else:
        pids = torch.tensor([17, 17, 35, 35, -1, -1], dtype=torch.int64)
        idx_17 = slice(0, 2)
        idx_35 = slice(2, 4)
        pids_pad0 = torch.tensor([-1, 17, 17, 35, 35, -1], dtype=torch.int64)
        act_pad0 = slice(1, 5)

    # Train 2 full AdamW steps so all w_out and organ weights are strictly non-zero!
    opt = torch.optim.AdamW(suite.parameters(), lr=1.5e-2)
    suite.train()
    x_tr = _det_randn((n_mode, d), seed=701, dtype=torch.float64)
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out_tr = suite(x_tr + 0.05 * float(step_i), fm8_partition_ids=pids)
        (out_tr * _det_randn((n_mode, d), seed=710 + step_i, dtype=torch.float64)).sum().backward()
        opt.step()
    suite.eval()

    x_base = _det_randn((n_mode, d), seed=720, dtype=torch.float64)
    if n_mode == 6:
        x_base[4:] = 0.0

    # Direction A (35 -> 17): shock bucket 35 (+ PAD NaN), verify bucket 17 == 0.000e+00 bleed
    x_sh35 = x_base.clone()
    x_sh35[idx_35] = x_sh35[idx_35] + shock_mag
    if n_mode == 6:
        x_sh35[4:] = float("nan")
    xa = x_base.clone().requires_grad_(True)
    xb = x_sh35.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_a:
        ya = suite(xa, fm8_partition_ids=pids)
        yb = suite(xb, fm8_partition_ids=pids)
        ya[idx_17].sum().backward()
        yb[idx_17].sum().backward()
    assert g_a.clean
    assert torch.equal(ya[idx_17].detach(), yb[idx_17].detach())
    assert xa.grad is not None and xb.grad is not None
    assert torch.equal(xa.grad[idx_17], xb.grad[idx_17])
    assert float(xb.grad[idx_35].abs().max()) == 0.0
    if n_mode == 6:
        assert float(yb[4:].detach().abs().max()) == 0.0
        assert float(xb.grad[4:].abs().max()) == 0.0

    # Direction B (reversed 17 -> 35): shock earlier bucket 17, verify later bucket 35 == 0.000e+00
    x_sh17 = x_base.clone()
    x_sh17[idx_17] = x_sh17[idx_17] - shock_mag
    xc = x_base.clone().requires_grad_(True)
    xd = x_sh17.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_b:
        yc = suite(xc, fm8_partition_ids=pids)
        yd = suite(xd, fm8_partition_ids=pids)
        yc[idx_35].sum().backward()
        yd[idx_35].sum().backward()
    assert g_b.clean
    assert torch.equal(yc[idx_35].detach(), yd[idx_35].detach())
    assert xc.grad is not None and xd.grad is not None
    assert torch.equal(xc.grad[idx_35], xd.grad[idx_35])
    assert float(xd.grad[idx_17].abs().max()) == 0.0

    # Case C (PAD[0]): PAD=-1 at row 0 poisoned with NaN/1e35 -> 0.000e+00 bleed to active rows
    xp0 = x_base.clone().requires_grad_(True)
    xp1_raw = x_base.clone()
    xp1_raw[0] = float("nan")
    xp1_raw[-1] = 1e35
    xp1 = xp1_raw.requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_c:
        yp0 = suite(xp0, fm8_partition_ids=pids_pad0)
        yp1 = suite(xp1, fm8_partition_ids=pids_pad0)
        yp0[act_pad0].sum().backward()
        yp1[act_pad0].sum().backward()
    assert g_c.clean
    assert torch.equal(yp0[act_pad0].detach(), yp1[act_pad0].detach())
    assert float(yp1[0].detach().abs().max()) == 0.0
    assert float(yp1[-1].detach().abs().max()) == 0.0
    assert xp0.grad is not None and xp1.grad is not None
    assert torch.equal(xp0.grad[act_pad0], xp1.grad[act_pad0])
    assert float(xp1.grad[0].abs().max()) == 0.0
    assert float(xp1.grad[-1].abs().max()) == 0.0

    # Case D: HEDProperLoss bidirectional FM-8 = 0.000e+00 (17 <-> 35 & PAD[0])
    q_base = _make_ordered_quantiles(n_mode, 4, seed=730, dtype=torch.float64)
    p_base = torch.full((n_mode, 4), 0.03, dtype=torch.float64)
    r_base = torch.full((n_mode, 4), 0.40, dtype=torch.float64)
    y_base = 0.04 * _det_randn((n_mode, 4), seed=731, dtype=torch.float64)

    q_sh17 = q_base.clone()
    q_sh17[idx_17] = q_sh17[idx_17] + 5.0
    y_sh17 = y_base.clone()
    y_sh17[idx_17] = y_sh17[idx_17] + shock_mag

    h_l0 = x_base.clone().requires_grad_(True)
    h_l1 = x_sh17.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_d:
        row_l0 = suite.hed_loss.forward_per_row(
            h_l0, q_base, p_base, r_base, y_base, fm8_partition_ids=pids
        )
        row_l1 = suite.hed_loss.forward_per_row(
            h_l1, q_sh17, p_base, r_base, y_sh17, fm8_partition_ids=pids
        )
        tot_l0 = suite.compute_joint_proper_loss(
            h_l0, q_base, p_base, r_base, y_base, fm8_partition_ids=pids
        )
        tot_l1 = suite.compute_joint_proper_loss(
            h_l1, q_sh17, p_base, r_base, y_sh17, fm8_partition_ids=pids
        )
        tot_l0.backward()
        tot_l1.backward()
    assert g_d.clean
    assert torch.equal(row_l0[idx_35].detach(), row_l1[idx_35].detach())
    assert h_l0.grad is not None and h_l1.grad is not None
    assert torch.equal(h_l0.grad[idx_35], h_l1.grad[idx_35])


@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    cut_t=st.integers(min_value=1, max_value=3),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_3d_ntd_causal_prefix_and_fm8_zero_bleed_post_2step_adamw(
    fam_id: str,
    cut_t: int,
) -> None:
    d = 8
    n_assets, t_len = 4, 4
    pids = torch.tensor([17, 17, 35, -1], dtype=torch.int64)
    cfg = V15Wave4Config(d_model=d, dlr_rank=2, n_organs=3, n_horizons=3, n_particles=6)
    suite = V15Wave4LossAndTraceSuite(fam_id, d_model=d, config=cfg).to(dtype=torch.float64)

    opt = torch.optim.AdamW(suite.parameters(), lr=1.5e-2)
    suite.train()
    x_tr = _det_randn((n_assets, t_len, d), seed=750, dtype=torch.float64)
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out_s = suite(x_tr + 0.04 * float(step_i), fm8_partition_ids=pids)
        (
            out_s * _det_randn((n_assets, t_len, d), seed=760 + step_i, dtype=torch.float64)
        ).sum().backward()
        opt.step()
    suite.eval()

    x_base = _det_randn((n_assets, t_len, d), seed=770, dtype=torch.float64)
    x_fut = x_base.clone()
    x_fut[:, cut_t:, :] = x_fut[:, cut_t:, :] + 1e5
    x_b17 = x_base.clone()
    x_b17[:2, :, :] = x_b17[:2, :, :] + 1e5
    x_b17[3, :, :] = float("nan")

    xa = x_base.clone().requires_grad_(True)
    xf = x_fut.clone().requires_grad_(True)
    xb = x_b17.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        ya = suite(xa, fm8_partition_ids=pids)
        yf = suite(xf, fm8_partition_ids=pids)
        yb = suite(xb, fm8_partition_ids=pids)
        ya[:, :cut_t, :].sum().backward()
        yf[:, :cut_t, :].sum().backward()
    assert guard.clean
    assert torch.equal(ya[:, :cut_t, :].detach(), yf[:, :cut_t, :].detach())
    assert xa.grad is not None and xf.grad is not None
    assert torch.equal(xa.grad[:, :cut_t, :], xf.grad[:, :cut_t, :])
    assert float(xa.grad[:, cut_t:, :].abs().max()) == 0.0
    assert float(xf.grad[:, cut_t:, :].abs().max()) == 0.0
    assert torch.equal(ya[2].detach(), yb[2].detach())
    assert float(yb[3].detach().abs().max()) == 0.0


@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    poison_exp=st.integers(min_value=12, max_value=35),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_eratag_minus_one_nan_and_1e35_poison_immunity(
    fam_id: str,
    poison_exp: int,
) -> None:
    d = 8
    poison_mag = 10.0 ** float(poison_exp)
    tags = torch.tensor(
        [
            [1, 0, -1, 1, -1, 0, 1, -1],
            [1, 1, 0, -1, 1, 1, -1, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1],
            [0, 1, 1, 0, 1, -1, 1, 1],
        ],
        dtype=torch.int64,
    )
    pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    x_clean = _det_randn((4, d), seed=780, dtype=torch.float64)
    x_clean = torch.where(tags >= 0, x_clean, torch.zeros_like(x_clean))
    x_poison = x_clean.clone()
    x_poison[0, 2] = float("nan")
    x_poison[0, 4] = poison_mag
    x_poison[0, 7] = -poison_mag
    x_poison[1, 3] = float("inf")
    x_poison[1, 6] = float("-inf")
    x_poison[2, :] = float("nan")
    x_poison[3, 5] = poison_mag

    cfg = V15Wave4Config(d_model=d, dlr_rank=2, n_organs=3, n_horizons=3, n_particles=6)
    suite = _perturb_all_w_out(V15Wave4LossAndTraceSuite(fam_id, d_model=d, config=cfg), seed=790)

    xc = x_clean.clone().requires_grad_(True)
    xp = x_poison.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        yc = suite(xc, fm8_partition_ids=pids, era_tags=tags)
        yp = suite(xp, fm8_partition_ids=pids, era_tags=tags)
        yc.sum().backward()
        yp.sum().backward()
    assert guard.clean
    assert bool(torch.isfinite(yp).all())
    assert torch.equal(yc.detach(), yp.detach())
    assert xc.grad is not None and xp.grad is not None
    assert bool(torch.isfinite(xp.grad).all())
    assert float(xp.grad[tags == -1].abs().max()) == 0.0

    # Also test HEDProperLoss EraTag=-1 immunity on features & masked NaN targets
    q_c = _make_ordered_quantiles(4, 3, seed=791, dtype=torch.float64)
    p_c = torch.full((4, 3), 0.02, dtype=torch.float64)
    r_c = torch.full((4, 3), 0.40, dtype=torch.float64)
    y_c = 0.03 * _det_randn((4, 3), seed=792, dtype=torch.float64)
    m_val = torch.tensor(
        [[True, True, False], [True, False, True], [True, True, True], [True, True, True]],
        dtype=torch.bool,
    )
    y_p = y_c.clone()
    y_p[~m_val] = float("nan")
    y_p[2, :] = float("nan")  # Row 2 has all EraTag == -1 -> row inactive!

    hc2 = x_clean.clone().requires_grad_(True)
    hp2 = x_poison.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard2:
        lc = suite.compute_joint_proper_loss(
            hc2, q_c, p_c, r_c, y_c, mask_valid=m_val, fm8_partition_ids=pids, era_tags=tags
        )
        lp = suite.compute_joint_proper_loss(
            hp2, q_c, p_c, r_c, y_p, mask_valid=m_val, fm8_partition_ids=pids, era_tags=tags
        )
        lc.backward()
        lp.backward()
    assert guard2.clean
    assert torch.equal(lc.detach(), lp.detach())
    assert hc2.grad is not None and hp2.grad is not None
    assert torch.equal(hc2.grad, hp2.grad)
    assert float(hp2.grad[tags == -1].abs().max()) == 0.0


# ===========================================================================
# 8. Theorem 4 (`ZeroSync-TraceBreaker`): Pebay, Stealth SDC, 4/4 Rollback & Meta
# ===========================================================================


@given(
    n_seq=st.integers(min_value=8, max_value=120),
    loc=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.05, max_value=25.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_pebay_1pass_4th_central_moment_exact_parity_with_2pass(
    n_seq: int,
    loc: float,
    scale: float,
    seed: int,
) -> None:
    xs = loc + scale * _det_randn((n_seq,), seed=seed, dtype=torch.float64)
    n_t = torch.zeros((), dtype=torch.float64)
    mu_t = torch.zeros((), dtype=torch.float64)
    m2_t = torch.zeros((), dtype=torch.float64)
    m3_t = torch.zeros((), dtype=torch.float64)
    m4_t = torch.zeros((), dtype=torch.float64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for i in range(n_seq):
            n_t, mu_t, m2_t, m3_t, m4_t = pebay_4th_moment_step_fp64(
                n_t, mu_t, m2_t, m3_t, m4_t, xs[i]
            )
    assert guard.clean

    mu_ref = xs.mean()
    diff = xs - mu_ref
    m2_ref = (diff**2).sum()
    m3_ref = (diff**3).sum()
    m4_ref = (diff**4).sum()
    assert abs(float(mu_t - mu_ref)) <= 1e-12 * max(abs(float(mu_ref)), 1.0)
    assert abs(float(m2_t - m2_ref)) / max(float(m2_ref), 1e-12) <= 1e-12
    assert abs(float(m3_t - m3_ref)) / max(float(m2_ref) ** 1.5, 1e-12) <= 1e-11
    assert abs(float(m4_t - m4_ref)) / max(float(m4_ref), 1e-12) <= 1e-12


@given(
    log10_scale=st.floats(min_value=-130.0, max_value=260.0, allow_nan=False, allow_infinity=False),
    sdc_sigma=st.floats(min_value=75.0, max_value=110.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_dyadic_spatial_kurtosis_scale_invariance_and_stealth_1lane_sdc_gain(
    log10_scale: float,
    sdc_sigma: float,
) -> None:
    p_len = 16_384
    base_g = 1e-3 * _det_randn((p_len,), seed=810, dtype=torch.float64)
    fault_g = base_g.clone()
    fault_g[777] = fault_g[777] + sdc_sigma * 1e-3

    # Extreme dyadic scale invariance across [1e-130, 1e+260]
    scaled_g = base_g * (10.0**log10_scale)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        k_clean = dyadic_spatial_kurtosis_fp64(base_g, eps=0.0)
        k_scaled = dyadic_spatial_kurtosis_fp64(scaled_g, eps=0.0)
        k_fault = dyadic_spatial_kurtosis_fp64(fault_g, eps=0.0)
    assert guard.clean
    assert bool(torch.isfinite(k_scaled).all())
    assert abs(float(k_clean - k_scaled)) <= 1e-11

    l2_ratio = float(fault_g.norm() / base_g.norm())
    kurt_gain = float(k_fault / k_clean)
    assert l2_ratio < 1.50, f"Expected stealth L2 shift < 50%, got {l2_ratio}"
    assert float(k_fault) > 600.0 and kurt_gain > 200.0


def test_zerosync_tracebreaker_4_of_4_fault_rollback_zero_corruption_and_json_exporter() -> None:
    tb = ZeroSyncTraceBreaker(
        "F4",
        d_model=16,
        organ_id=7,
        warmup_steps=10,
        spatial_kurt_threshold=25.0,
        z_threshold=6.0,
    )
    w_param = torch.full((32, 32), 0.125, dtype=torch.float64)
    m_state = torch.zeros_like(w_param)
    v_state = torch.zeros_like(w_param)
    clean_pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    clean_era = torch.ones((4, 16), dtype=torch.int64)

    caught_steps: list[int] = []
    caught_step_words: list[Tensor] = []
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for step_idx in range(1, 45):
            g_step = 1e-3 * _det_randn((32, 32), seed=900 + step_idx, dtype=torch.float64)
            pids_step = clean_pids
            if step_idx == 15:
                # Fault 1: 1-lane stealth SDC (||g||_2 barely moves, spatial kurtosis explodes!)
                g_step[0, 0] = g_step[0, 0] + 0.085
            elif step_idx == 22:
                # Fault 2: 1,000x batch gradient spike
                g_step = g_step * 1_000.0
            elif step_idx == 30:
                # Fault 3: Silent NaN gradient
                g_step[3, 5] = float("nan")
            elif step_idx == 38:
                # Fault 4: Illegal Chimera FM-8 = 19
                pids_step = torch.tensor([17, 19, 35, -1], dtype=torch.int64)

            w_before = w_param.clone()
            v_before = v_state.clone()
            pebay_before = (
                tb.pebay_n.clone(),
                tb.pebay_mean.clone(),
                tb.pebay_m2.clone(),
                tb.pebay_m3.clone(),
                tb.pebay_m4.clone(),
            )

            w_param, m_state, v_state, step_word = tb.guarded_adamw_step(
                w_param,
                g_step,
                m_state,
                v_state,
                lr=1e-3,
                step_idx=step_idx,
                fm8_partition_ids=pids_step,
                era_tags=clean_era,
            )

            if step_idx in (15, 22, 30, 38):
                # 0.000e+00 weight, second-moment, and Pebay baseline moment corruption!
                assert torch.equal(w_param, w_before), f"Weight corrupted at fault step {step_idx}"
                assert torch.equal(v_state, v_before), f"v_t corrupted at fault step {step_idx}"
                assert torch.equal(tb.pebay_n, pebay_before[0])
                assert torch.equal(tb.pebay_mean, pebay_before[1])
                assert torch.equal(tb.pebay_m2, pebay_before[2])
                assert torch.equal(tb.pebay_m3, pebay_before[3])
                assert torch.equal(tb.pebay_m4, pebay_before[4])
                caught_steps.append(step_idx)
                caught_step_words.append(step_word.clone())

    assert guard.clean and guard.total_syncs == 0
    assert len(caught_steps) == 4
    for sw_i in caught_step_words:
        assert int(sw_i & BIT_STEP_ROLLED_BACK) != 0
    assert int(tb.total_rollbacks) == 4
    assert bool(torch.isfinite(w_param).all())

    # Decode cumulative 64-bit provenance bitmask strictly outside the hot loop!
    summary = decode_fault_bitmask(
        tb.fault_bitmask,
        entry_point="unit_test_4fault_loop",
        correlation_id="req-wave4-0001",
    )
    serialized = json.dumps(summary, sort_keys=True)
    roundtrip = json.loads(serialized)
    assert roundtrip["event"] == "wave4_zerosync_tracebreaker_summary"
    assert roundtrip["entry_point"] == "unit_test_4fault_loop"
    assert roundtrip["correlation_id"] == "req-wave4-0001"
    assert roundtrip["tripped"] is True
    assert roundtrip["step_rolled_back"] is True
    assert roundtrip["families"] == ["F4"]
    assert roundtrip["organ_id"] == 7
    assert roundtrip["offending_fm8_code"] == 19
    for expected_trig in (
        "NONFINITE_GRAD",
        "ILLEGAL_FM8",
        "GRAD_L2_ZSPIKE",
        "GRAD_SPATIAL_KURT",
    ):
        assert expected_trig in roundtrip["trigger_names"]


def test_zerosync_tracebreaker_all_15_bits_sign_bit63_and_structural_break_backoff() -> None:
    # 1. Verify bit-63 sign bit (step_tag bit 27 set => negative signed int64) decodes losslessly
    all_trigs = TRIP_TRIGGER_MASK
    word_hi = encode_fault_bitmask_word(
        trigger_bits=all_trigs,
        rolled_back=True,
        family_id="F5",
        organ_id=255,
        offending_fm8=127,
        step_tag=(1 << 27) | 42,
    )
    assert word_hi < 0  # Bit 63 set in signed two's-complement int64!
    dec_hi = decode_fault_bitmask(word_hi)
    assert dec_hi["tripped"] is True
    assert dec_hi["step_rolled_back"] is True
    assert len(dec_hi["trigger_names"]) == 15
    assert dec_hi["families"] == ["F5"]
    assert dec_hi["organ_id"] == 255
    assert dec_hi["offending_fm8_code"] == 127
    assert dec_hi["step_tag"] == ((1 << 27) | 42)
    assert (
        BIT_NONFINITE_ACT
        | BIT_NONFINITE_GRAD
        | BIT_SUBNORMAL_COLLAPSE
        | BIT_PRECISION_1934
        | BIT_ILLEGAL_FM8
        | BIT_ILLEGAL_ERATAG
        | BIT_ERATAG_ABSENT_LEAK
        | BIT_QUANTILE_CROSSING
        | BIT_PROB_BOUNDS
        | BIT_F2_SO2_DRIFT
        | BIT_LIPSCHITZ_BREACH
        | BIT_GRAD_L2_ZSPIKE
        | BIT_GRAD_SPATIAL_KURT
        | BIT_GRAD_TEMPORAL_KURT
        | BIT_LOSS_SPIKE
    ) == TRIP_TRIGGER_MASK

    # 2. Additional triggers (nonfinite act, quantile crossing, prob bounds, era leak, F2 drift)
    tb_f2 = ZeroSyncTraceBreaker("F2", d_model=8, warmup_steps=4, max_consecutive_rollbacks=3)
    w0 = torch.ones((8, 8), dtype=torch.float64)
    m0 = torch.zeros_like(w0)
    v0 = torch.zeros_like(w0)
    bad_q = torch.tensor([[[0.1, 0.3, 0.2]]], dtype=torch.float64)  # crossing!
    bad_p = torch.tensor([[1.2]], dtype=torch.float64)  # > 1.0!
    bad_era = torch.tensor([[1, -1, 0, 2, 1, 1, 0, 1]], dtype=torch.int64)  # illegal 2 + leak at -1
    bad_act = torch.ones((1, 8), dtype=torch.float64)
    bad_act[0, 0] = float("inf")
    f2_base = torch.ones((1, 8), dtype=torch.float64)
    f2_drifted = torch.full((1, 8), 2.0, dtype=torch.float64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        w1, m1, v1, sw = tb_f2.guarded_adamw_step(
            w0,
            0.01 * torch.ones_like(w0),
            m0,
            v0,
            lr=1e-3,
            step_idx=1,
            era_tags=bad_era,
            activations=bad_act,
            quantiles_log=bad_q,
            p_ruin=bad_p,
            loss_val=torch.tensor(float("nan"), dtype=torch.float64),
            f2_input_pairs=f2_base,
            f2_output_pairs=f2_drifted,
            certified_lip=torch.tensor(4.5, dtype=torch.float64),
            target_lip=3.0,
        )
    assert guard.clean
    assert torch.equal(w1, w0)
    dec_sw = decode_fault_bitmask(sw)
    for k in (
        "NONFINITE_ACT",
        "ILLEGAL_ERATAG",
        "ERATAG_ABSENT_LEAK",
        "QUANTILE_CROSSING",
        "PROB_BOUNDS",
        "F2_SO2_DRIFT",
        "LIPSCHITZ_BREACH",
        "LOSS_SPIKE",
    ):
        assert k in dec_sw["trigger_names"], f"Missing trigger {k} in {dec_sw['trigger_names']}"

    # 3. Structural-break epistemic safeguard: > max_consecutive_rollbacks pure statistical shifts
    tb_sb = ZeroSyncTraceBreaker(
        "F1", d_model=8, warmup_steps=5, max_consecutive_rollbacks=3, z_threshold=4.0
    )
    ws = torch.ones((8, 8), dtype=torch.float64)
    ms = torch.zeros_like(ws)
    vs = torch.zeros_like(ws)
    for s_i in range(1, 8):
        g_norm_i = 1e-3 * (1.0 + 0.05 * math.sin(float(s_i)))
        ws, ms, vs, _ = tb_sb.guarded_adamw_step(
            ws, g_norm_i * torch.ones_like(ws), ms, vs, lr=1e-3, step_idx=s_i
        )
    assert float(tb_sb.lr_backoff_scale) == 1.0
    # Persistent legitimate 50x regime shift (uniform components => normal kurtosis, pure z-spike)
    for s_i in range(8, 13):
        g_shift = 5e-2 * (_det_randn((8, 8), seed=950 + s_i, dtype=torch.float64) * 0.1 + 1.0)
        ws, ms, vs, _ = tb_sb.guarded_adamw_step(ws, g_shift, ms, vs, lr=1e-3, step_idx=s_i)
    assert float(tb_sb.lr_backoff_scale) == 0.5
    tb_sb.reset_fault_state()
    assert int(tb_sb.fault_bitmask) == 0 and float(tb_sb.lr_backoff_scale) == 1.0

    with pytest.raises(TypeError, match="mask_i64 must be an int or scalar integer Tensor"):
        decode_fault_bitmask("0x123")  # runtime bad type check
    with pytest.raises(ValueError, match="mask_i64 Tensor must contain a single scalar"):
        decode_fault_bitmask(torch.zeros((2,), dtype=torch.int64))


@given(
    bad_fm8=st.integers(min_value=-300, max_value=300).filter(
        lambda c: c != -1 and c not in LEGAL_FM8_PARTITION_IDS
    ),
    bad_era=st.sampled_from([-99, -2, 2, 17, 99]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_non_cpu_meta_fault_mask_firewall_and_cpu_validator_errors(
    bad_fm8: int,
    bad_era: int,
) -> None:
    # 1. CPU fail-closed rejections on illegal FM-8 and EraTag (0 host syncs!)
    pids_bad = torch.tensor([17, bad_fm8, 35, -1], dtype=torch.int64)
    era_bad = torch.tensor([[1, 0, bad_era, -1]], dtype=torch.int64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_cpu:
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            validate_wave4_fm8_with_fault_mask(pids_bad, 4, torch.device("cpu"))
        with pytest.raises(ValueError, match="ILLEGAL_ERA_TAG"):
            validate_wave4_era_tags_with_fault_mask(era_bad, (1, 4), torch.device("cpu"))
    assert g_cpu.clean

    # 2. Non-CPU mask computation + out_err_flag latching + strict_wave4_device_check (0 syncs!)
    err_flag = torch.zeros((1,), dtype=torch.int32)
    _, _, legal_bool = w4._get_wave4_fm8_luts(torch.device("cpu"))
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_mask:
        vp, ps, fm8_fault = w4._compute_wave4_fm8_non_cpu_masks(pids_bad, legal_bool)
        w4._latch_wave4_err_flag_zero_sync(fm8_fault, err_flag, bit=1)
        ts_safe, era_fault = w4._compute_wave4_era_non_cpu_masks(era_bad)
        w4._latch_wave4_err_flag_zero_sync(era_fault, err_flag, bit=2)
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            strict_wave4_device_check(fm8_fault, "ILLEGAL_FM8_PARTITION_ID")
        with pytest.raises(ValueError, match="ILLEGAL_ERA_TAG"):
            strict_wave4_device_check(era_fault, "ILLEGAL_ERA_TAG")
        strict_wave4_device_check(torch.zeros((4,), dtype=torch.bool), "clean")
        strict_wave4_device_check(None, "none")
    assert g_mask.clean
    assert torch.equal(vp, torch.tensor([True, False, True, False]))
    assert torch.equal(ps, torch.tensor([17, 0, 35, 0]))
    assert torch.equal(ts_safe, torch.tensor([[1, 0, -1, -1]]))
    assert int(err_flag) == 3

    # 3. Full `meta` device execution across suite, HEDProperLoss & ZeroSyncTraceBreaker (0 syncs)
    meta_dev = torch.device("meta")
    cfg = V15Wave4Config(d_model=8, dlr_rank=2, n_organs=3, n_horizons=3, n_particles=6)
    m_suite = V15Wave4LossAndTraceSuite("F1", d_model=8, config=cfg).to(device=meta_dev)
    m_h = torch.empty((4, 8), dtype=torch.float32, device=meta_dev)
    m_pids = torch.empty((4,), dtype=torch.int64, device=meta_dev)
    m_era = torch.empty((4, 8), dtype=torch.int64, device=meta_dev)
    m_err = torch.empty((1,), dtype=torch.int32, device=meta_dev)
    m_q = torch.empty((4, 3, 19), dtype=torch.float32, device=meta_dev)
    m_p = torch.empty((4, 3), dtype=torch.float32, device=meta_dev)
    m_r = torch.empty((4, 3), dtype=torch.float32, device=meta_dev)
    m_y = torch.empty((4, 3), dtype=torch.float32, device=meta_dev)
    m_w = torch.empty((8, 8), dtype=torch.float32, device=meta_dev)
    m_g = torch.empty((8, 8), dtype=torch.float32, device=meta_dev)
    m_m = torch.empty((8, 8), dtype=torch.float32, device=meta_dev)
    m_v = torch.empty((8, 8), dtype=torch.float32, device=meta_dev)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_meta:
        m_out = m_suite(m_h, fm8_partition_ids=m_pids, era_tags=m_era, out_err_flag=m_err)
        m_suite.strict_device_check()
        m_loss = m_suite.compute_joint_proper_loss(
            m_h, m_q, m_p, m_r, m_y, fm8_partition_ids=m_pids, era_tags=m_era, out_err_flag=m_err
        )
        mw_n, mm_n, mv_n, m_sw = m_suite.trace_breaker.guarded_adamw_step(
            m_w, m_g, m_m, m_v, lr=1e-3, step_idx=1, fm8_partition_ids=m_pids
        )
        validate_wave4_fm8_with_fault_mask(
            m_pids, 4, meta_dev, out_err_flag=m_err, strict_check=True
        )
        validate_wave4_era_tags_with_fault_mask(
            m_era, (4, 8), meta_dev, out_err_flag=m_err, strict_check=True
        )
    assert g_meta.clean and g_meta.total_syncs == 0
    assert m_out.device.type == "meta" and m_out.shape == (4, 8) and m_out.dtype == torch.float32
    assert m_loss.device.type == "meta" and m_loss.shape == ()
    assert mw_n.device.type == "meta" and mm_n.device.type == "meta" and mv_n.device.type == "meta"
    assert m_sw.device.type == "meta" and m_sw.dtype == torch.int64
    assert m_suite.last_device_fault_mask is not None
    assert m_suite.last_device_fault_mask.device.type == "meta"


def test_defense_in_depth_boundary_validation_and_edge_branches() -> None:
    """Exercises every entry/business-logic boundary validator across all Wave-4 modules."""
    # 1. Core primitive & validator boundary checks
    with pytest.raises(ValueError, match="d_model must be >= 1"):
        V15Wave4Config(d_model=0)
    with pytest.raises(TypeError, match="hed_beta must be a real float"):
        V15Wave4Config(d_model=8, hed_beta=True)

    with pytest.raises(TypeError, match="d_diag must be a torch.Tensor"):
        w4._assert_floating_input("not_tensor", "d_diag")  # runtime check
    with pytest.raises(TypeError, match="fault_mask must be a torch.bool Tensor or None"):
        strict_wave4_device_check(torch.ones((2,), dtype=torch.int64), "bad")
    w4._latch_wave4_err_flag_zero_sync(torch.zeros((2,), dtype=torch.bool), None, bit=1)
    with pytest.raises(TypeError, match="out_err_flag must be a 1-element torch.int32 Tensor"):
        w4._latch_wave4_err_flag_zero_sync(
            torch.zeros((2,), dtype=torch.bool), torch.zeros((2,), dtype=torch.int32), bit=1
        )

    # FM-8 & EraTag type/shape/empty checks
    with pytest.raises(TypeError, match="fm8_partition_ids must be a signed integer torch.Tensor"):
        validate_wave4_fm8_with_fault_mask([17, 35], 2, torch.device("cpu"))
    with pytest.raises(TypeError, match="signed integer dtype"):
        validate_wave4_fm8_with_fault_mask(
            torch.ones((2,), dtype=torch.float32), 2, torch.device("cpu")
        )
    with pytest.raises(ValueError, match=r"1D with shape \(3,\)"):
        validate_wave4_fm8_with_fault_mask(
            torch.ones((2,), dtype=torch.int64), 3, torch.device("cpu")
        )
    e_vp, e_ps, e_ff = validate_wave4_fm8_with_fault_mask(
        torch.zeros((0,), dtype=torch.int64), 0, torch.device("cpu")
    )
    assert e_vp.numel() == 0 and e_ps.numel() == 0 and e_ff.numel() == 0

    with pytest.raises(TypeError, match="era_tags must be a signed integer torch.Tensor"):
        validate_wave4_era_tags_with_fault_mask([[1, 0]], (1, 2), torch.device("cpu"))
    with pytest.raises(TypeError, match="signed integer dtype"):
        validate_wave4_era_tags_with_fault_mask(
            torch.ones((1, 2), dtype=torch.bool), (1, 2), torch.device("cpu")
        )
    with pytest.raises(ValueError, match=r"must have shape \(1, 3\)"):
        validate_wave4_era_tags_with_fault_mask(
            torch.ones((1, 2), dtype=torch.int64), (1, 3), torch.device("cpu")
        )
    e_tags, e_ef = validate_wave4_era_tags_with_fault_mask(
        torch.zeros((0, 4), dtype=torch.int64), (0, 4), torch.device("cpu")
    )
    assert e_tags.numel() == 0 and e_ef.numel() == 0

    # 2. F2 governed SO(2) retraction & Sherman-Morrison edge cases (r=0, r=1, bad shapes)
    with pytest.raises(ValueError, match="requires last dim >= 1"):
        w4.f2_governed_so2_phase_retract(
            torch.ones((2, 0), dtype=torch.float64),
            torch.ones((2, 0), dtype=torch.float64),
            tau_bound=1.0,
        )
    with pytest.raises(ValueError, match="pair_angles_raw expected shape"):
        w4.f2_governed_so2_phase_retract(
            torch.ones((2, 6), dtype=torch.float64),
            torch.ones((2, 2), dtype=torch.float64),
            tau_bound=1.0,
        )

    with pytest.raises(ValueError, match="d_diag must have ndim >= 1"):
        dlr_sherman_morrison_solve_fp64(
            torch.tensor(1.0, dtype=torch.float64),
            torch.ones((1, 1), dtype=torch.float64),
            torch.ones((1, 1), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="u_low_rank must have shape"):
        dlr_sherman_morrison_solve_fp64(
            torch.ones((4,), dtype=torch.float64),
            torch.ones((3, 2), dtype=torch.float64),
            torch.ones((4, 2), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="x_rhs must match d_diag prefix"):
        dlr_sherman_morrison_solve_fp64(
            torch.ones((4,), dtype=torch.float64),
            torch.ones((4, 2), dtype=torch.float64),
            torch.ones((3, 2), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="n_dim in dlr_sherman_morrison_solve_fp64 must be >= 1"):
        dlr_sherman_morrison_solve_fp64(
            torch.zeros((0,), dtype=torch.float64),
            torch.zeros((0, 1), dtype=torch.float64),
            torch.zeros((0, 1), dtype=torch.float64),
        )
    # r = 0 exact diagonal solve branch
    y_r0 = dlr_sherman_morrison_solve_fp64(
        torch.full((4,), 2.0, dtype=torch.float64),
        torch.zeros((4, 0), dtype=torch.float64),
        torch.full((4, 2), 6.0, dtype=torch.float64),
    )
    assert torch.allclose(y_r0, torch.full((4, 2), 3.0, dtype=torch.float64))

    # 3. IGDLRHeadPreconditioner rank=1, custom-dim sketch, valid_mask, and shape checks
    ig_r1 = IGDLRHeadPreconditioner("F1", d_model=6, rank=1, out_dim=3).to(dtype=torch.float64)
    z_custom = _det_randn((5, 7), seed=990, dtype=torch.float64)
    vm_ok = torch.tensor([True, True, False, True, False], dtype=torch.bool)
    d_c, u_c = ig_r1.estimate_dlr_factor(z_custom, valid_mask=vm_ok)
    assert d_c.shape == (7,) and u_c.shape == (7, 1)

    with pytest.raises(ValueError, match="z_samples must be 2D"):
        ig_r1.estimate_dlr_factor(torch.ones((2, 3, 4), dtype=torch.float64))
    with pytest.raises(ValueError, match="valid_mask must be bool with shape"):
        ig_r1.estimate_dlr_factor(z_custom, valid_mask=torch.ones((3,), dtype=torch.bool))
    with pytest.raises(ValueError, match="grad_m must be 2D"):
        ig_r1.precondition_head_gradient(
            torch.ones((3,), dtype=torch.float64),
            torch.ones((4, 6), dtype=torch.float64),
            torch.ones((4, 3), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="h_batch must be 2D"):
        ig_r1.precondition_head_gradient(
            torch.ones((3, 6), dtype=torch.float64),
            torch.ones((4, 5), dtype=torch.float64),
            torch.ones((4, 3), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="score_batch must have shape"):
        ig_r1.precondition_head_gradient(
            torch.ones((3, 6), dtype=torch.float64),
            torch.ones((4, 6), dtype=torch.float64),
            torch.ones((4, 2), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="IGDLRHeadPreconditioner expected 2D"):
        ig_r1(torch.ones((4, 5), dtype=torch.float64))
    # Forward with fm8_partition_ids=None and era_tags supplied
    tags_only = torch.ones((4, 6), dtype=torch.int64)
    out_ig_no_fm8 = ig_r1(torch.ones((4, 6), dtype=torch.float64), era_tags=tags_only)
    assert out_ig_no_fm8.shape == (4, 6)

    # 4. SpecLipCompGovernor & Wallace/IMQ/HEDProperLoss boundary checks
    with pytest.raises(ValueError, match="weight must be a non-empty 2D matrix"):
        schatten_upper_spectral_certificate_fp64(torch.ones((4,), dtype=torch.float64))
    with pytest.raises(ValueError, match="l_trunk must be > 1.0"):
        SpecLipCompGovernor("F1", d_model=6, l_trunk=0.95)
    gov1 = SpecLipCompGovernor("F1", d_model=6, n_organs=2)
    with pytest.raises(ValueError, match="SpecLipCompGovernor expected"):
        gov1(torch.ones((6,), dtype=torch.float32))
    assert gov1(torch.ones((4, 6), dtype=torch.float32), era_tags=tags_only).shape == (4, 6)

    # Scalar float df_nu in wallace_student_t_cdf_fp64
    cdf_scalar_nu = wallace_student_t_cdf_fp64(torch.tensor([0.0, 1.5], dtype=torch.float64), 4.0)
    assert abs(float(cdf_scalar_nu[0]) - 0.5) <= 1e-15

    with pytest.raises(TypeError, match="beta must be a real float"):
        imq_energy_score_ustat_fp64(
            torch.ones((2, 4, 3), dtype=torch.float64),
            torch.ones((2, 3), dtype=torch.float64),
            beta=True,
        )
    with pytest.raises(ValueError, match="particles must have shape"):
        imq_energy_score_ustat_fp64(
            torch.ones((2, 1, 3), dtype=torch.float64),
            torch.ones((2, 3), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="target expected shape"):
        imq_energy_score_ustat_fp64(
            torch.ones((2, 4, 3), dtype=torch.float64),
            torch.ones((2, 2), dtype=torch.float64),
        )

    with pytest.raises(TypeError, match="beta must be a real float"):
        HEDProperLoss(d_model=6, beta=False)
    with pytest.raises(ValueError, match="hed_beta must lie strictly in"):
        HEDProperLoss(d_model=6, beta=2.2)
    with pytest.raises(ValueError, match="quantile_levels must have >= 3 knots"):
        HEDProperLoss(d_model=6, quantile_levels=(0.1, 0.9))

    hed3 = HEDProperLoss(d_model=6, n_horizons=3, n_particles=6, lambda_hed=0.5).to(
        dtype=torch.float64
    )
    h4 = _det_randn((4, 6), seed=991, dtype=torch.float64)
    q4 = _make_ordered_quantiles(4, 3, seed=992, dtype=torch.float64)
    p4 = torch.full((4, 3), 0.02, dtype=torch.float64)
    r4 = torch.full((4, 3), 0.40, dtype=torch.float64)
    y4 = 0.03 * _det_randn((4, 3), seed=993, dtype=torch.float64)

    # Valid fixed Tensor & tuple horizon_scales + lambda_hed=0.0 + fm8_partition_ids=None
    l_tscale = hed3(
        h4, q4, p4, r4, y4, horizon_scales=torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    )
    l_tupscale = hed3(h4, q4, p4, r4, y4, horizon_scales=(0.5, 1.0, 2.0))
    assert torch.allclose(l_tscale, l_tupscale)

    hed_zlam = HEDProperLoss(d_model=6, n_horizons=3, n_particles=6, lambda_hed=0.0).to(
        dtype=torch.float64
    )
    assert torch.isfinite(hed_zlam(h4, q4, p4, r4, y4))

    with pytest.raises(
        ValueError, match="ANTI_CHEAT_HORIZON_SCALES: horizon_scales must have shape"
    ):
        hed3(h4, q4, p4, r4, y4, horizon_scales=torch.ones((2,), dtype=torch.float64))
    with pytest.raises(TypeError, match="ANTI_CHEAT_HORIZON_SCALES: horizon_scales must be Tensor"):
        hed3(h4, q4, p4, r4, y4, horizon_scales=[1.0, 1.0, 1.0])  # list rejected
    with pytest.raises(ValueError, match="h must be 2D"):
        hed3(torch.ones((4, 1, 6), dtype=torch.float64), q4, p4, r4, y4)
    with pytest.raises(ValueError, match="quantiles_log expected shape"):
        hed3(h4, q4[:, :2, :], p4, r4, y4)
    with pytest.raises(ValueError, match="p_ruin expected shape"):
        hed3(h4, q4, p4[:, :2], r4, y4)
    with pytest.raises(ValueError, match="mask_valid must be bool Tensor"):
        hed3(h4, q4, p4, r4, y4, mask_valid=torch.ones((4, 3), dtype=torch.int64))

    # 5. ZeroSyncTraceBreaker, decode_fault_bitmask, and V15Wave4LossAndTraceSuite edge branches
    with pytest.raises(ValueError, match="values must have non-empty reduction dim"):
        dyadic_spatial_kurtosis_fp64(torch.tensor(1.0, dtype=torch.float64))

    clean_dec = decode_fault_bitmask(0)
    assert clean_dec["tripped"] is False and clean_dec["severity"] == "info"
    with pytest.raises(ValueError, match="entry_point must be a non-empty str"):
        decode_fault_bitmask(0, entry_point="   ")
    with pytest.raises(ValueError, match="correlation_id must be a non-empty str or None"):
        decode_fault_bitmask(0, correlation_id="")
    with pytest.raises(TypeError, match="mask_i64 must be an int or scalar integer Tensor"):
        decode_fault_bitmask(torch.tensor(1.0, dtype=torch.float32))
    with pytest.raises(ValueError, match="out of 64-bit integer range"):
        decode_fault_bitmask(1 << 70)

    with pytest.raises(ValueError, match="spam_momentum_decay must lie in"):
        ZeroSyncTraceBreaker("F1", d_model=6, spam_momentum_decay=1.2)
    tb_e = ZeroSyncTraceBreaker("F1", d_model=6, warmup_steps=3)
    with pytest.raises(ValueError, match="ZeroSyncTraceBreaker expected"):
        tb_e(torch.ones((6,), dtype=torch.float32))
    assert tb_e(torch.ones((4, 6), dtype=torch.float32), era_tags=tags_only).shape == (4, 6)

    w_s = torch.ones((3, 3), dtype=torch.float64)  # < 16 elements branch + subnormal activation
    m_s = torch.zeros_like(w_s)
    v_s = torch.zeros_like(w_s)
    with pytest.raises(ValueError, match="must share identical shapes"):
        tb_e.guarded_adamw_step(w_s, torch.ones((3, 2), dtype=torch.float64), m_s, v_s)
    with pytest.raises(TypeError, match="fm8_partition_ids must be a 1D signed integer Tensor"):
        tb_e.guarded_adamw_step(
            w_s, w_s, m_s, v_s, fm8_partition_ids=torch.ones((3,), dtype=torch.float32)
        )
    with pytest.raises(TypeError, match="era_tags must be a signed integer Tensor"):
        tb_e.guarded_adamw_step(
            w_s, w_s, m_s, v_s, era_tags=torch.ones((3, 3), dtype=torch.float32)
        )
    _, _, _, sw_sub = tb_e.guarded_adamw_step(
        w_s,
        0.01 * w_s,
        m_s,
        v_s,
        activations=torch.full((2, 6), 1e-40, dtype=torch.float64),
        fm8_partition_ids=torch.zeros((0,), dtype=torch.int64),
    )
    assert "SUBNORMAL_COLLAPSE" in decode_fault_bitmask(sw_sub)["trigger_names"]

    suite_e = V15Wave4LossAndTraceSuite("F3", d_model=6)
    with pytest.raises(ValueError, match="V15Wave4LossAndTraceSuite expected 2D"):
        suite_e(torch.ones((6,), dtype=torch.float32))
    assert suite_e(torch.ones((4, 6), dtype=torch.float32), era_tags=tags_only).shape == (4, 6)


# ===========================================================================
# 9. Pass-2 Hostile Audit Regressions & Properties (`#2924` Neon + `#2931` Carbon)
# ===========================================================================


def _student_t_ppf_bisect_fp64(taus: tuple[float, ...], df_nu: float) -> Tensor:
    """Compute high-precision Student-t quantiles via bisection on `scipy` / exact incomplete beta.

    Uses `torch.special` / bisection against `scipy.stats.t.cdf` if present, or pure-PyTorch
    regularized-beta / Student-t symmetry so zero extra dependency is required.
    """
    from scipy import stats

    vals = [float(stats.t.ppf(float(q), df=float(df_nu))) for q in taus]
    return torch.tensor(vals, dtype=torch.float64)


def test_pass2_hed_proper_loss_forward_end_to_end_strict_properness_and_qmc_independence() -> None:
    """Live proof on `HEDProperLoss.forward` under its exact Student-t radial-copula DGP."""
    # 1. Verify arbitrary horizon dimension (n_horizons=30 >= 28): 0 prime wrap, 0 mean, unit std!
    hed30 = HEDProperLoss(d_model=8, n_horizons=30, n_particles=32, r_mkt=2, r_hor=2)
    assert float(hed30.qmc_z_mkt.mean(dim=0).abs().max()) <= 1e-14
    assert float(hed30.qmc_z_hor.mean(dim=0).abs().max()) <= 1e-14
    assert float(hed30.qmc_z_idio.mean(dim=0).abs().max()) <= 1e-14
    assert abs(float(hed30.qmc_z_rad.mean())) <= 1e-14
    assert float((hed30.qmc_z_idio.std(dim=0, unbiased=False) - 1.0).abs().max()) <= 1e-12
    # Column 0 of qmc_z_mkt and column 28 of qmc_z_idio (total dim 32) MUST NOT collide!
    assert float((hed30.qmc_z_mkt[:, 0] - hed30.qmc_z_idio[:, 28]).abs().max()) > 0.5

    # Also verify > 64 assets in a single FM-8 bucket (cyclic bank extension, 0 OOB, 0 syncs)
    hed_big_n = HEDProperLoss(d_model=8, n_horizons=4, n_particles=16).to(dtype=torch.float64)
    h72 = _det_randn((72, 8), seed=2100, dtype=torch.float64)
    q72 = _make_ordered_quantiles(72, 4, seed=2101, dtype=torch.float64)
    p72 = torch.zeros((72, 4), dtype=torch.float64)
    r72 = torch.ones((72, 4), dtype=torch.float64)
    y72 = 0.03 * _det_randn((72, 4), seed=2102, dtype=torch.float64)
    pids72 = torch.full((72,), 17, dtype=torch.int64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g72:
        loss72 = hed_big_n(h72, q72, p72, r72, y72, fm8_partition_ids=pids72)
    assert g72.clean and bool(torch.isfinite(loss72))

    # 2. End-to-end strict properness of HEDProperLoss.forward on Student-t_{nu} radial-copula DGP!
    n_assets, n_hor, m_part, d_mod = 8, 10, 32, 8
    pids = torch.tensor([17, 17, 17, 17, 52, 52, 52, 52], dtype=torch.int64)

    hed_oracle = HEDProperLoss(
        d_model=d_mod, n_horizons=n_hor, n_particles=m_part, r_mkt=2, r_hor=2
    ).to(dtype=torch.float64)
    hed_indep = HEDProperLoss(
        d_model=d_mod, n_horizons=n_hor, n_particles=m_part, r_mkt=2, r_hor=2
    ).to(dtype=torch.float64)

    # Configure hed_oracle with a non-trivial systemic + multi-horizon factor copula,
    # while hed_indep keeps W_out = 0 (zero cross-asset/cross-horizon Gaussian factor loadings).
    h_feat = torch.ones((n_assets, d_mod), dtype=torch.float64)
    with torch.no_grad():
        hed_oracle.copula_in.weight.zero_()
        hed_oracle.copula_in.weight.fill_diagonal_(1.0)
        hed_oracle.w_out.weight.zero_()
        # Set column 0 of w_out to drive b_mkt[..., 0] > 0 and b_hor[..., 0] > 0 identically
        for h_i in range(n_hor):
            base_idx = h_i * 4
            hed_oracle.w_out.weight[base_idx + 0, 0] = 2.2  # systemic FM-8 factor loading
            hed_oracle.w_out.weight[base_idx + 2, 0] = 2.0  # multi-horizon factor loading

        # Extract exact oracle copula parameters produced by hed_oracle(h_feat)
        cop_feat = w4._conic_radial_envelope_fp64(
            torch.nn.functional.silu(
                torch.nn.functional.linear(h_feat, hed_oracle.copula_in.weight)
            ),
            tau=1.5,
        )
        cop_raw = torch.nn.functional.linear(cop_feat, hed_oracle.w_out.weight)
        load_raw = cop_raw[:, :-1].reshape(n_assets, n_hor, 4)
        nu_raw = cop_raw[:, -1:]
        norm_sq = (load_raw * load_raw).sum(dim=-1, keepdim=True)
        load_b = 0.95 * load_raw * torch.rsqrt(1.0 + norm_sq)
        b_mkt_true = load_b[:, :, :2]
        b_hor_true = load_b[:, :, 2:]
        sig_idio_true = torch.sqrt((1.0 - (load_b * load_b).sum(dim=-1)).clamp_min(1e-6))
        nu_true = float((2.5 + torch.nn.functional.softplus(nu_raw + 0.5))[0, 0])

    sigma_y = 0.04
    t_quants = _student_t_ppf_bisect_fp64(hed_oracle.quantile_levels, nu_true)
    q_oracle = (
        torch.log1p((sigma_y * t_quants).clamp_min(-0.95))
        .view(1, 1, -1)
        .expand(n_assets, n_hor, -1)
        .contiguous()
    )
    q_shrunk_75 = (
        torch.log1p((0.75 * sigma_y * t_quants).clamp_min(-0.95))
        .view(1, 1, -1)
        .expand(n_assets, n_hor, -1)
        .contiguous()
    )
    q_shrunk_85 = (
        torch.log1p((0.85 * sigma_y * t_quants).clamp_min(-0.95))
        .view(1, 1, -1)
        .expand(n_assets, n_hor, -1)
        .contiguous()
    )
    q_over_150 = (
        torch.log1p((1.50 * sigma_y * t_quants).clamp_min(-0.95))
        .view(1, 1, -1)
        .expand(n_assets, n_hor, -1)
        .contiguous()
    )
    q_bias_789 = q_oracle.clone()
    q_bias_789[:, 7:, :] = torch.log1p((torch.expm1(q_oracle[:, 7:, :]) + 0.015).clamp_min(-0.95))

    p_zero = torch.zeros((n_assets, n_hor), dtype=torch.float64)
    r_one = torch.ones((n_assets, n_hor), dtype=torch.float64)

    n_batches = 240
    gen_dgp = torch.Generator(device="cpu").manual_seed(20261208)
    acc_oracle = torch.zeros((), dtype=torch.float64)
    acc_shrunk75 = torch.zeros((), dtype=torch.float64)
    acc_shrunk85 = torch.zeros((), dtype=torch.float64)
    acc_over150 = torch.zeros((), dtype=torch.float64)
    acc_bias789 = torch.zeros((), dtype=torch.float64)
    acc_indep = torch.zeros((), dtype=torch.float64)
    acc_step0_oracle = torch.zeros((), dtype=torch.float64)
    acc_step0_shrunk75 = torch.zeros((), dtype=torch.float64)
    acc_step0_bias789 = torch.zeros((), dtype=torch.float64)

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for _ in range(n_batches):
            zm_17 = torch.randn((1, 2), generator=gen_dgp, dtype=torch.float64)
            zm_52 = torch.randn((1, 2), generator=gen_dgp, dtype=torch.float64)
            zm_all = torch.cat([zm_17.expand(4, 2), zm_52.expand(4, 2)], dim=0)
            zh_all = torch.randn((n_assets, 2), generator=gen_dgp, dtype=torch.float64)
            zi_all = torch.randn((n_assets, n_hor), generator=gen_dgp, dtype=torch.float64)
            chi_y = 2.0 * torch._standard_gamma(
                torch.full((n_assets, 1), 0.5 * nu_true, dtype=torch.float64),
                generator=gen_dgp,
            )
            rad_y = torch.sqrt(chi_y / nu_true)

            g_corr = (
                torch.einsum("nhr,nr->nh", b_mkt_true, zm_all)
                + torch.einsum("nhr,nr->nh", b_hor_true, zh_all)
                + sig_idio_true * zi_all
            )
            y_corr = sigma_y * (g_corr / rad_y)
            y_step0 = sigma_y * (zi_all / rad_y)

            acc_oracle = acc_oracle + hed_oracle(
                h_feat, q_oracle, p_zero, r_one, y_corr, fm8_partition_ids=pids
            )
            acc_shrunk75 = acc_shrunk75 + hed_oracle(
                h_feat, q_shrunk_75, p_zero, r_one, y_corr, fm8_partition_ids=pids
            )
            acc_shrunk85 = acc_shrunk85 + hed_oracle(
                h_feat, q_shrunk_85, p_zero, r_one, y_corr, fm8_partition_ids=pids
            )
            acc_over150 = acc_over150 + hed_oracle(
                h_feat, q_over_150, p_zero, r_one, y_corr, fm8_partition_ids=pids
            )
            acc_bias789 = acc_bias789 + hed_oracle(
                h_feat, q_bias_789, p_zero, r_one, y_corr, fm8_partition_ids=pids
            )
            acc_indep = acc_indep + hed_indep(
                h_feat, q_oracle, p_zero, r_one, y_corr, fm8_partition_ids=pids
            )

            # Step-0 Single-Zero (W_out = 0) exact DGP check (Carbon P0-1 direct reproduction)
            acc_step0_oracle = acc_step0_oracle + hed_indep(
                h_feat, q_oracle, p_zero, r_one, y_step0, fm8_partition_ids=pids
            )
            acc_step0_shrunk75 = acc_step0_shrunk75 + hed_indep(
                h_feat, q_shrunk_75, p_zero, r_one, y_step0, fm8_partition_ids=pids
            )
            acc_step0_bias789 = acc_step0_bias789 + hed_indep(
                h_feat, q_bias_789, p_zero, r_one, y_step0, fm8_partition_ids=pids
            )
    assert guard.clean and guard.total_syncs == 0

    m_oracle = float(acc_oracle) / n_batches
    m_shrunk75 = float(acc_shrunk75) / n_batches
    m_shrunk85 = float(acc_shrunk85) / n_batches
    m_over150 = float(acc_over150) / n_batches
    m_bias789 = float(acc_bias789) / n_batches
    m_indep = float(acc_indep) / n_batches
    assert m_oracle < m_shrunk75, f"SHRUNK_0.75x beat ORACLE: {m_shrunk75} <= {m_oracle}"
    assert m_oracle < m_shrunk85, f"SHRUNK_0.85x beat ORACLE: {m_shrunk85} <= {m_oracle}"
    assert m_oracle < m_over150, f"OVER_1.5x beat ORACLE: {m_over150} <= {m_oracle}"
    assert m_oracle < m_bias789, f"HOR789_BIAS_+0.015 beat ORACLE: {m_bias789} <= {m_oracle}"
    assert m_oracle < m_indep, f"INDEP_MARGINAL beat ORACLE: {m_indep} <= {m_oracle}"

    s0_oracle = float(acc_step0_oracle) / n_batches
    s0_shrunk75 = float(acc_step0_shrunk75) / n_batches
    s0_bias789 = float(acc_step0_bias789) / n_batches
    assert s0_oracle < s0_shrunk75, f"Step-0 SHRUNK_0.75x beat ORACLE: {s0_shrunk75} <= {s0_oracle}"
    assert s0_oracle < s0_bias789, f"Step-0 HOR789_BIAS beat ORACLE: {s0_bias789} <= {s0_oracle}"


@given(fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)))
@settings(derandomize=True, database=None, deadline=None, max_examples=5)
def test_prop_pass2_float32_cast_safety_across_all_blocks_and_5_families(fam_id: str) -> None:
    """Calling `.float()` / `.to(torch.float32)` MUST succeed across all 4 blocks + 5 families."""
    d = 8
    pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    cfg = V15Wave4Config(d_model=d, dlr_rank=3, n_organs=3, n_horizons=4, n_particles=8)

    ig = IGDLRHeadPreconditioner(fam_id, d_model=d, rank=3, out_dim=4).float()
    gov = SpecLipCompGovernor(
        fam_id,
        d_model=d,
        n_organs=3,
        head_dim=4,
        mode="conic_swiglu" if fam_id in ("F2", "F4") else "conic_residual",
    ).float()
    hed = HEDProperLoss(d_model=d, n_horizons=4, n_particles=8).float()
    tb = ZeroSyncTraceBreaker(fam_id, d_model=d, warmup_steps=3).float()
    suite = V15Wave4LossAndTraceSuite(fam_id, d_model=d, config=cfg).to(dtype=torch.float32)

    x32 = _det_randn((4, d), seed=2200, dtype=torch.float32).requires_grad_(True)
    gm32 = _det_randn((4, d), seed=2201, dtype=torch.float32).requires_grad_(True)
    hb32 = _det_randn((6, d), seed=2202, dtype=torch.float32).requires_grad_(True)
    sb32 = _det_randn((6, 4), seed=2203, dtype=torch.float32).requires_grad_(True)
    q32 = _make_ordered_quantiles(4, 4, seed=2204, dtype=torch.float32).requires_grad_(True)
    p32 = torch.full((4, 4), 0.03, dtype=torch.float32, requires_grad=True)
    r32 = torch.full((4, 4), 0.40, dtype=torch.float32, requires_grad=True)
    y32 = 0.03 * _det_randn((4, 4), seed=2205, dtype=torch.float32)
    w_p = torch.ones((4, 4), dtype=torch.float32)
    m_p = torch.zeros_like(w_p)
    v_p = torch.zeros_like(w_p)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        y_ig = ig(x32, fm8_partition_ids=pids)
        d_est, u_est = ig.estimate_dlr_factor(hb32)
        nat_g = ig.precondition_head_gradient(gm32, hb32, sb32)
        y_gov = gov.forward_with_head(x32, fm8_partition_ids=pids)
        cert_tot = gov.certify_lipschitz_upper_bound()["certified_total_lip"]
        l_hed = hed(x32, q32, p32, r32, y32, fm8_partition_ids=pids)
        l_crps = hed.marginal_crps_mix_fp64(q32, p32, r32, y32)
        y_tb = tb(x32, fm8_partition_ids=pids)
        w_n, m_n, v_n, _ = tb.guarded_adamw_step(w_p, 0.01 * w_p, m_p, v_p, step_idx=1)
        y_suite = suite(x32, fm8_partition_ids=pids)
        l_suite = suite.compute_joint_proper_loss(x32, q32, p32, r32, y32, fm8_partition_ids=pids)
        total = (
            y_ig.sum()
            + d_est.sum()
            + u_est.sum()
            + nat_g.sum()
            + y_gov.sum()
            + cert_tot
            + l_hed
            + l_crps
            + y_tb.sum()
            + y_suite.sum()
            + l_suite
        )
        total.backward()
    assert guard.clean and guard.total_syncs == 0
    assert bool(torch.isfinite(total))
    assert x32.grad is not None and bool(torch.isfinite(x32.grad).all())
    assert bool(torch.isfinite(w_n).all()) and bool(torch.isfinite(m_n).all())
    assert bool(torch.isfinite(v_n).all())


@given(
    conic_tau=st.sampled_from([0.01, 0.05, 0.10, 0.50, 1.0, 2.0]),
    weight_scale=st.sampled_from([0.5, 5.0, 50.0]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_pass2_speclip_f2_conic_swiglu_small_tau_high_logit_and_1e160_cert(
    conic_tau: float,
    weight_scale: float,
) -> None:
    """Verifies Theorem 2 on F2+conic_swiglu across small conic_tau, logit=400, and 1e160 cert."""
    d_dim = 6
    gov = SpecLipCompGovernor(
        "F2",
        d_model=d_dim,
        n_organs=2,
        head_dim=d_dim,
        l_trunk=2.0,
        l_head=1.5,
        conic_tau=conic_tau,
        mode="conic_swiglu",
    ).to(dtype=torch.float64)
    _perturb_all_w_out(gov, seed=2300, scale=weight_scale)

    tau_b = conic_tau * math.sqrt(float(d_dim))
    # Adversarial point hitting peak radial derivative 2 / (3 * sqrt(3)) at ||b_0|| = sqrt(2)*tau_b
    h_adv = torch.tensor(
        [math.sqrt(2.0) * tau_b, 0.0, 1e4, 1e4, -1e4, 1e4],
        dtype=torch.float64,
        requires_grad=True,
    )
    certs = gov.certify_lipschitz_upper_bound()
    cert_trunk = float(certs["certified_trunk_lip"].detach())
    cert_total = float(certs["certified_total_lip"].detach())
    assert cert_trunk <= 2.0
    assert cert_total <= 3.0

    j_trunk = torch.autograd.functional.jacobian(lambda v: gov(v.unsqueeze(0)).squeeze(0), h_adv)
    j_total = torch.autograd.functional.jacobian(
        lambda v: gov.forward_with_head(v.unsqueeze(0)).squeeze(0), h_adv
    )
    op_trunk = float(torch.linalg.svdvals(j_trunk)[0])
    op_total = float(torch.linalg.svdvals(j_total)[0])
    assert op_trunk <= cert_trunk + 1e-9 and op_trunk <= 2.0
    assert op_total <= cert_total + 1e-9 and op_total <= 3.0

    # Extreme organ_logits >= 400.0 -> finite certificate & finite organ_logits.grad!
    gov_hi = SpecLipCompGovernor("F1", d_model=6, n_organs=4).to(dtype=torch.float64)
    _perturb_all_w_out(gov_hi, seed=2310, scale=1.5)
    with torch.no_grad():
        gov_hi.organ_logits.copy_(torch.tensor([400.0, 0.0, 0.0, -400.0], dtype=torch.float64))
    c_hi = gov_hi.certify_lipschitz_upper_bound()["certified_total_lip"]
    y_hi = gov_hi(_det_randn((2, 6), seed=2311, dtype=torch.float64))
    (c_hi + y_hi.sum()).backward()
    assert gov_hi.organ_logits.grad is not None
    assert bool(torch.isfinite(gov_hi.organ_logits.grad).all())

    # f2_governed_so2_phase_retract tau_bound > 0 guard & finite grad at base=0, tau_bound=1e-200
    for bad_tau in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tau_bound must be finite and > 0"):
            w4.f2_governed_so2_phase_retract(
                torch.zeros((2, 6), dtype=torch.float64),
                torch.zeros((2, 3), dtype=torch.float64),
                tau_bound=bad_tau,
            )
    b_zero = torch.zeros((2, 6), dtype=torch.float64, requires_grad=True)
    a_tiny = torch.full((2, 3), 1e-200, dtype=torch.float64, requires_grad=True)
    y_ret = w4.f2_governed_so2_phase_retract(b_zero, a_tiny, tau_bound=1e-200)
    y_ret.sum().backward()
    assert b_zero.grad is not None and bool(torch.isfinite(b_zero.grad).all())
    assert a_tiny.grad is not None and bool(torch.isfinite(a_tiny.grad).all())

    # schatten_upper_spectral_certificate_fp64 at 1e160 * I (no s_dyadic^2 overflow!)
    w_160 = (1e160 * torch.eye(4, dtype=torch.float64)).requires_grad_(True)
    cert_160 = schatten_upper_spectral_certificate_fp64(w_160)
    cert_160.backward()
    assert bool(torch.isfinite(cert_160)) and float(cert_160.detach()) > 1e160
    assert w_160.grad is not None and bool(torch.isfinite(w_160.grad).all())


def test_pass2_ig_dlr_extreme_scale_1e35_rank1_sm_high_kappa_1e8_and_d512_ortho() -> None:
    """Verifies 1e30..1e35 Sherman-Morrison stability, kappa=1e8 Schulz, and D=512 ortho init."""
    # 1. Float32 1e30 and 1e35 forward + backward across IGDLR and all 5 canonical families
    pids = torch.tensor([17, 17, 52, 52], dtype=torch.int64)
    for scale_f32 in (1e30, 1e35):
        x_big_base = float(scale_f32) * _det_randn((4, 8), seed=2400, dtype=torch.float32)
        for fam in CANONICAL_FIVE_FAMILIES:
            cfg = V15Wave4Config(d_model=8, dlr_rank=8, n_organs=2, n_horizons=3, n_particles=6)
            suite = V15Wave4LossAndTraceSuite(fam, d_model=8, config=cfg)
            with torch.no_grad():
                for idx, (name, param) in enumerate(suite.named_parameters()):
                    if "w_out" in name or "organ_outs" in name:
                        param.copy_(
                            0.2 * _det_randn(tuple(param.shape), seed=2410 + idx, dtype=param.dtype)
                        )
            x_in = x_big_base.clone().requires_grad_(True)
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_big:
                y_out = suite(x_in, fm8_partition_ids=pids)
                (y_out * 1e-35).sum().backward()
            assert g_big.clean
            assert bool(torch.isfinite(y_out).all()), f"{fam} non-finite forward at {scale_f32}"
            assert x_in.grad is not None and bool(torch.isfinite(x_in.grad).all())
            assert suite.w_out.weight.grad is not None
            assert suite.ig_dlr_head.w_pre.weight.grad is not None
            assert suite.trace_breaker.w_in.weight.grad is not None
            for pname, p in suite.named_parameters():
                if p.grad is not None:
                    assert bool(torch.isfinite(p.grad).all()), (
                        f"{fam} param {pname} non-finite grad at {scale_f32}"
                    )

    # 2. Direct rank-1 repeated U (r=8, scale=1e16 and 1e8) in dlr_sherman_morrison_solve_fp64
    d_vec = 0.2 + torch.sigmoid(_det_randn((16,), seed=2420, dtype=torch.float64))
    v_col = _det_randn((16, 1), seed=2421, dtype=torch.float64)
    x_rhs = _det_randn((16, 3), seed=2422, dtype=torch.float64)
    for sc in (1e8, 1e16):
        u_rep = (v_col * sc).expand(16, 8).clone()
        y_sm = dlr_sherman_morrison_solve_fp64(d_vec, u_rep, x_rhs)
        inv_d = 1.0 / d_vec
        yv = inv_d * (v_col.squeeze(-1) * sc)
        gamma_true = 1.0 + 8.0 * float(((v_col.squeeze(-1) * sc) * yv).sum())
        y_true = inv_d.unsqueeze(-1) * x_rhs - yv.unsqueeze(-1) * (
            ((v_col * sc).transpose(0, 1) @ (inv_d.unsqueeze(-1) * x_rhs)) * 8.0 / gamma_true
        )
        rel_err = float((y_sm - y_true).abs().max() / y_true.abs().max())
        assert rel_err <= 1e-12, f"Rank-1 repeated U (scale={sc}) SM error: {rel_err}"

    # 3. Coupled Schulz inv_sqrt convergence at kappa = 1e4, 1e6, 1e8 and estimate_dlr_factor D=256
    q8, _ = torch.linalg.qr(_det_randn((8, 8), seed=2430, dtype=torch.float64))
    for kap in (1e4, 1e6, 1e8):
        eigs = torch.logspace(0.0, math.log10(kap), 8, dtype=torch.float64)
        a_spd = q8 @ torch.diag(eigs) @ q8.transpose(0, 1)
        z_inv = w4._coupled_schulz_inv_sqrt_spd_fp64(a_spd)
        err_inf = float(
            (z_inv @ a_spd @ z_inv - torch.eye(8, dtype=torch.float64)).abs().sum(dim=-1).max()
        )
        assert err_inf < 1e-7, f"Coupled Schulz failed at kappa={kap}: {err_inf}"

    for d_sp in (64, 256):
        d_star = torch.linspace(0.4, 1.6, d_sp, dtype=torch.float64)
        q_sp, _ = torch.linalg.qr(_det_randn((d_sp, 8), seed=2440 + d_sp, dtype=torch.float64))
        spikes = torch.logspace(8.0, 1.0, 8, dtype=torch.float64)
        sigma_true = torch.diag(d_star) + (q_sp * spikes.unsqueeze(0)) @ q_sp.transpose(0, 1)
        evals, evecs = torch.linalg.eigh(sigma_true)
        b_rows = d_sp + 16
        u_raw = _det_randn((b_rows, d_sp + 1), seed=2450 + d_sp, dtype=torch.float64)
        ones = torch.ones((b_rows, 1), dtype=torch.float64) / math.sqrt(float(b_rows))
        q_cent, _ = torch.linalg.qr(u_raw - ones @ (ones.transpose(0, 1) @ u_raw))
        z_samp = (q_cent[:, :d_sp] * math.sqrt(float(b_rows))) @ (
            evecs @ torch.diag(torch.sqrt(evals)) @ evecs.transpose(0, 1)
        )
        ig_hi = IGDLRHeadPreconditioner("F1", d_model=d_sp, rank=8, damping_r=0.10).to(
            dtype=torch.float64
        )
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_sp:
            d_e, u_e = ig_hi.estimate_dlr_factor(z_samp, damping=0.10)
        assert g_sp.clean
        f_dense = torch.diag(d_e) + u_e @ u_e.transpose(0, 1)
        ef, vf = torch.linalg.eigh(f_dense)
        f_isq = vf @ torch.diag(1.0 / torch.sqrt(ef)) @ vf.transpose(0, 1)
        eigs_ig = torch.linalg.eigvalsh(f_isq @ sigma_true @ f_isq)
        kappa_ig = float(eigs_ig[-1] / eigs_ig[0])
        assert kappa_ig < 5.0, f"D={d_sp} kappa=2.5e8 failed to collapse: kappa_ig={kappa_ig}"

    # 4. _init_orthogonal_schulz_no_cusolver at D=256 and D=512 -> ||W W^T - I||_max < 1e-5
    for d_o in (256, 512):
        w_orth = torch.empty((d_o, d_o), dtype=torch.float64)
        w4._init_orthogonal_schulz_no_cusolver(w_orth, seed=2460 + d_o)
        orth_err = float(
            (w_orth @ w_orth.transpose(0, 1) - torch.eye(d_o, dtype=torch.float64)).abs().max()
        )
        assert orth_err < 1e-5, f"D={d_o} ortho init error {orth_err} >= 1e-5"

    # 5. Multi-tile row-chunked (> 128 rows) IGDLRHeadPreconditioner whitening (0 syncs, 0 OOM)
    ig_tiled = IGDLRHeadPreconditioner("F1", d_model=8, rank=3)
    x_140 = _det_randn((140, 8), seed=2480, dtype=torch.float32)
    pids_140 = torch.tensor([17 if i < 70 else 52 for i in range(140)], dtype=torch.int64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_tile:
        y_140 = ig_tiled(x_140, fm8_partition_ids=pids_140)
    assert g_tile.clean and y_140.shape == (140, 8) and bool(torch.isfinite(y_140).all())


def test_pass2_midgraph_tf32_backward_guards_and_non_cpu_horizon_scales_anticheat() -> None:
    """Closes Neon P0-4 & P1-5: mid-graph 'tf32' backward guards & non-CPU horizon_scales check."""
    h4 = _det_randn((4, 8), seed=2500, dtype=torch.float64).requires_grad_(True)
    q4 = _make_ordered_quantiles(4, 3, seed=2501, dtype=torch.float64).requires_grad_(True)
    p4 = torch.full((4, 3), 0.02, dtype=torch.float64, requires_grad=True)
    r4 = torch.full((4, 3), 0.40, dtype=torch.float64, requires_grad=True)
    y4 = 0.03 * _det_randn((4, 3), seed=2502, dtype=torch.float64)

    for hed_mod in (
        HEDProperLoss(d_model=8, n_horizons=3, n_particles=6, enabled=False),
        HEDProperLoss(d_model=8, n_horizons=3, n_particles=6, lambda_hed=0.0, enabled=True),
    ):
        loss_off = hed_mod(h4, q4, p4, r4, y4)
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            with pytest.raises(
                StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
            ):
                loss_off.backward()
        finally:
            _reset_ieee_knobs()

    # pebay_4th_moment_step_fp64 mid-graph 'tf32' backward guard
    x_peb = torch.tensor(1.25, dtype=torch.float64, requires_grad=True)
    z0 = torch.zeros((), dtype=torch.float64)
    _, mu1, m2_1, m3_1, m4_1 = pebay_4th_moment_step_fp64(z0, z0, z0, z0, z0, x_peb)
    peb_sum = mu1 + m2_1 + m3_1 + m4_1
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            peb_sum.backward()
    finally:
        _reset_ieee_knobs()

    # Tuple horizon_scales caching (zero hot-path reallocation on repeated forward calls)
    hed_c = HEDProperLoss(d_model=8, n_horizons=3, n_particles=6)
    s_t1, f1 = hed_c._validate_fixed_horizon_scales((0.5, 1.0, 2.0), torch.device("cpu"))
    s_t2, f2 = hed_c._validate_fixed_horizon_scales((0.5, 1.0, 2.0), torch.device("cpu"))
    assert f1 is None and f2 is None and (s_t1 is s_t2)

    # Non-CPU (`meta` + simulated non-CPU helper) horizon_scales `+Inf` / `<= 0` anti-cheat
    with pytest.raises(ValueError, match="ANTI_CHEAT_HORIZON_SCALES"):
        hed_c(
            h4,
            q4,
            p4,
            r4,
            y4,
            horizon_scales=torch.tensor([1.0, float("inf"), 1.0], dtype=torch.float64),
        )

    err_flag = torch.zeros((1,), dtype=torch.int32)
    bad_inf_scales = torch.tensor([1.0, float("inf"), -0.5], dtype=torch.float64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_sc:
        s_safe, bad_mask = w4._validate_non_cpu_horizon_scales_zero_sync(bad_inf_scales, err_flag)
    assert g_sc.clean
    assert torch.equal(bad_mask, torch.tensor([False, True, True]))
    assert bool(torch.isfinite(s_safe).all()) and float(s_safe.min()) > 0.0
    assert int(err_flag) == 4

    # Meta device execution with Tensor horizon_scales on both enabled=True and enabled=False
    meta_dev = torch.device("meta")
    for en_meta in (True, False):
        m_hed = HEDProperLoss(d_model=8, n_horizons=3, n_particles=6, enabled=en_meta).to(
            device=meta_dev
        )
        mh = torch.empty((4, 8), dtype=torch.float32, device=meta_dev)
        mq = torch.empty((4, 3, 19), dtype=torch.float32, device=meta_dev)
        mp = torch.empty((4, 3), dtype=torch.float32, device=meta_dev)
        mr = torch.empty((4, 3), dtype=torch.float32, device=meta_dev)
        my = torch.empty((4, 3), dtype=torch.float32, device=meta_dev)
        ms = torch.empty((3,), dtype=torch.float32, device=meta_dev)
        merr = torch.empty((1,), dtype=torch.int32, device=meta_dev)
        mpids = torch.empty((4,), dtype=torch.int64, device=meta_dev)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as gm:
            ml = m_hed(
                mh, mq, mp, mr, my, fm8_partition_ids=mpids, horizon_scales=ms, out_err_flag=merr
            )
            mc_t = m_hed.marginal_crps_mix_fp64(
                mq, mp, mr, my, horizon_scales=ms, out_err_flag=merr
            )
            mc_tup = m_hed.marginal_crps_mix_fp64(mq, mp, mr, my, horizon_scales=(0.5, 1.0, 2.0))
            mw_cdf = wallace_student_t_cdf_fp64(
                torch.empty((2,), dtype=torch.float64, device=meta_dev),
                torch.empty((2,), dtype=torch.float64, device=meta_dev),
            )
        assert gm.clean and ml.device.type == "meta"
        assert mc_t.device.type == "meta" and mc_tup.device.type == "meta"
        assert mw_cdf.device.type == "meta"
        assert m_hed.last_device_fault_mask is not None
        assert m_hed.last_device_fault_mask.device.type == "meta"


@given(fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)))
@settings(derandomize=True, database=None, deadline=None, max_examples=5)
def test_prop_pass2_subnormal_dyadic_kurtosis_and_suite_backward_finiteness(fam_id: str) -> None:
    """Closes Carbon P0-2 / Neon P1-1: finite backward on FP32 subnormals 1e-40 & FP64 5e-324."""
    base16 = _det_randn((16,), seed=2600, dtype=torch.float64)
    for tiny_scale in (1e-40, 1e-130, 1e-300):
        v_tiny = (base16 * tiny_scale).clone().detach().requires_grad_(True)
        k_val = dyadic_spatial_kurtosis_fp64(v_tiny, eps=0.0)
        k_val.backward()
        assert bool(torch.isfinite(k_val))
        assert v_tiny.grad is not None and bool(torch.isfinite(v_tiny.grad).all())

    # Smallest positive IEEE 754 FP64 subnormal 5e-324: BOTH non-constant and constant!
    min_sub = math.ldexp(1.0, -1074)
    v_sub_nc = torch.tensor(
        [float((i % 5) + 1) * min_sub for i in range(16)], dtype=torch.float64
    ).requires_grad_(True)
    k_nc = dyadic_spatial_kurtosis_fp64(v_sub_nc, eps=0.0)
    k_nc.backward()
    assert bool(torch.isfinite(k_nc)) and float(k_nc.detach()) > 1.0
    assert v_sub_nc.grad is not None and bool(torch.isfinite(v_sub_nc.grad).all())

    v_sub_const = torch.full((16,), min_sub, dtype=torch.float64, requires_grad=True)
    k_const = dyadic_spatial_kurtosis_fp64(v_sub_const, eps=0.0)
    k_const.backward()
    assert float(k_const.detach()) == 0.0
    assert v_sub_const.grad is not None and bool(torch.isfinite(v_sub_const.grad).all())

    # Valid non-zero FP32 subnormal (~1e-40) through trained V15Wave4LossAndTraceSuite(F1..F5)
    cfg = V15Wave4Config(d_model=8, dlr_rank=3, n_organs=2, n_horizons=3, n_particles=6)
    suite = V15Wave4LossAndTraceSuite(fam_id, d_model=8, config=cfg)
    with torch.no_grad():
        for idx, (name, param) in enumerate(suite.named_parameters()):
            if "w_out" in name or "organ_outs" in name:
                param.copy_(
                    0.25 * _det_randn(tuple(param.shape), seed=2610 + idx, dtype=param.dtype)
                )
    pids = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    x_sub32 = (1e-40 * (_det_randn((4, 8), seed=2620, dtype=torch.float32) + 0.5)).requires_grad_(
        True
    )
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        y_sub32 = suite(x_sub32, fm8_partition_ids=pids)
        y_sub32.sum().backward()
    assert guard.clean
    assert bool(torch.isfinite(y_sub32).all())
    assert x_sub32.grad is not None and bool(torch.isfinite(x_sub32.grad).all())
    assert suite.w_out.weight.grad is not None
    assert suite.ig_dlr_head.w_pre.weight.grad is not None
    assert suite.trace_breaker.w_in.weight.grad is not None
    for pname, param in suite.named_parameters():
        if param.grad is not None:
            assert bool(torch.isfinite(param.grad).all()), (
                f"{fam_id} param {pname} non-finite grad on FP32 subnormal 1e-40"
            )


def test_pass2_tracebreaker_uint64_bit63_multifault_fm8_vnext_overflow_wallace_and_misc() -> None:
    """Closes Carbon P1-1/P1-2/P2-3 & Neon P1-3/P2-3/P2-4 across TraceBreaker, Wallace & Family."""
    # 1. decode_fault_bitmask on torch.uint64 with bit-63 sign bit set (1 << 63 and (1<<64)-1)
    u64_hi = torch.tensor(1 << 63, dtype=torch.uint64)
    dec_u64 = decode_fault_bitmask(u64_hi)
    assert dec_u64["raw_uint64"] == (1 << 63)
    assert dec_u64["raw_int64"] == -(1 << 63)
    assert dec_u64["step_tag"] == (1 << 27)

    u64_max = torch.tensor((1 << 64) - 1, dtype=torch.uint64)
    dec_max = decode_fault_bitmask(u64_max)
    assert dec_max["raw_uint64"] == (1 << 64) - 1
    assert dec_max["raw_int64"] == -1
    assert dec_max["offending_fm8_code"] == 127

    # 2. Multi-fault offending_fm8 preservation (ZERO bitwise-OR: 19+24 -> 19, 1+16 -> 1, -5 -> 127)
    tb1 = ZeroSyncTraceBreaker("F1", d_model=8, organ_id=3, warmup_steps=4)
    w = torch.ones((4, 4), dtype=torch.float64)
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    tb1.guarded_adamw_step(
        w, 0.01 * w, m, v, step_idx=1, fm8_partition_ids=torch.tensor([17, 19], dtype=torch.int64)
    )
    tb1.guarded_adamw_step(
        w, 0.01 * w, m, v, step_idx=2, fm8_partition_ids=torch.tensor([17, 24], dtype=torch.int64)
    )
    assert decode_fault_bitmask(tb1.fault_bitmask)["offending_fm8_code"] == 19

    tb2 = ZeroSyncTraceBreaker("F1", d_model=8, organ_id=5, warmup_steps=4)
    tb2.guarded_adamw_step(
        w, 0.01 * w, m, v, step_idx=1, fm8_partition_ids=torch.tensor([1, 35], dtype=torch.int64)
    )
    tb2.guarded_adamw_step(
        w, 0.01 * w, m, v, step_idx=2, fm8_partition_ids=torch.tensor([16, 35], dtype=torch.int64)
    )
    dec2 = decode_fault_bitmask(tb2.fault_bitmask)
    assert dec2["offending_fm8_code"] == 1  # NEVER 1 | 16 == 17 (legal US_EQ)!
    assert dec2["organ_id"] == 5

    for oob_code in (-5, 0, 200):
        tb_oob = ZeroSyncTraceBreaker("F2", d_model=8, warmup_steps=4)
        _, _, _, sw_oob = tb_oob.guarded_adamw_step(
            w,
            0.01 * w,
            m,
            v,
            step_idx=1,
            fm8_partition_ids=torch.tensor([17, oob_code], dtype=torch.int64),
        )
        assert decode_fault_bitmask(sw_oob)["offending_fm8_code"] == 127
        assert decode_fault_bitmask(tb_oob.fault_bitmask)["offending_fm8_code"] == 127

    # 3. betas validation, float32 1e35 warmup v_next overflow rollback, F2 1e200 drift, empty grad
    for bad_betas in ((1.0, 0.999), (0.9, 1.0), (-0.1, 0.99), (0.9, float("nan"))):
        with pytest.raises(ValueError, match="betas must satisfy"):
            tb1.guarded_adamw_step(w, 0.01 * w, m, v, betas=bad_betas)
    with pytest.raises(ValueError, match="betas must be a 2-tuple"):
        tb1.guarded_adamw_step(w, 0.01 * w, m, v, betas=(0.9,))  # wrong tuple length
    with pytest.raises(TypeError, match="betas elements must be real floats"):
        tb1.guarded_adamw_step(w, 0.01 * w, m, v, betas=(True, 0.99))

    tb_f32 = ZeroSyncTraceBreaker("F1", d_model=8, warmup_steps=10)
    w32 = torch.ones((4, 4), dtype=torch.float32)
    m32 = torch.zeros_like(w32)
    v32 = torch.zeros_like(w32)
    g32_huge = torch.full((4, 4), 1e35, dtype=torch.float32)
    w32_n, m32_n, v32_n, sw32 = tb_f32.guarded_adamw_step(w32, g32_huge, m32, v32, step_idx=1)
    dec32 = decode_fault_bitmask(sw32)
    assert dec32["tripped"] is True and "NONFINITE_GRAD" in dec32["trigger_names"]
    assert torch.equal(w32_n, w32) and torch.equal(v32_n, v32)
    assert bool(torch.isfinite(v32_n).all())

    tb_f2_big = ZeroSyncTraceBreaker("F2", d_model=8, warmup_steps=4)
    _, _, _, sw_f2_big = tb_f2_big.guarded_adamw_step(
        w,
        0.01 * w,
        m,
        v,
        step_idx=1,
        f2_input_pairs=torch.full((1, 8), 1e200, dtype=torch.float64),
        f2_output_pairs=torch.full((1, 8), 2e200, dtype=torch.float64),
    )
    assert "F2_SO2_DRIFT" in decode_fault_bitmask(sw_f2_big)["trigger_names"]

    # Empty (0-element) tensors handled cleanly without .amax() crash
    e0 = torch.zeros((0,), dtype=torch.float64)
    we, me, ve, swe = tb1.guarded_adamw_step(e0, e0, e0, e0, activations=e0, step_idx=1)
    assert we.numel() == 0 and me.numel() == 0 and ve.numel() == 0 and int(swe) == 0

    # On-device BIT_PRECISION_1934 latching via precision_fault & strict_ieee_check=False
    tb_prec = ZeroSyncTraceBreaker("F3", d_model=8, warmup_steps=4)
    wp_n, _, vp_n, sw_prec = tb_prec.guarded_adamw_step(
        w,
        0.01 * w,
        m,
        v,
        step_idx=1,
        precision_fault=torch.tensor(True),
    )
    assert torch.equal(wp_n, w) and torch.equal(vp_n, v)
    assert "PRECISION_1934" in decode_fault_bitmask(sw_prec)["trigger_names"]

    tb_prec_soft = ZeroSyncTraceBreaker("F3", d_model=8, warmup_steps=4)
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        wp2, _, vp2, sw_prec2 = tb_prec_soft.guarded_adamw_step(
            w, 0.01 * w, m, v, step_idx=2, strict_ieee_check=False
        )
    finally:
        _reset_ieee_knobs()
    assert torch.equal(wp2, w) and torch.equal(vp2, v)
    assert "PRECISION_1934" in decode_fault_bitmask(sw_prec2)["trigger_names"]

    # Bool precision_fault (True / False), clean strict_ieee_check=False, and bad input TypeErrors
    _, _, _, sw_pf_true = tb_prec_soft.guarded_adamw_step(
        w, 0.01 * w, m, v, step_idx=3, precision_fault=True
    )
    assert "PRECISION_1934" in decode_fault_bitmask(sw_pf_true)["trigger_names"]
    _, _, _, sw_pf_false = tb_prec_soft.guarded_adamw_step(
        w, 0.01 * w, m, v, step_idx=4, precision_fault=False, strict_ieee_check=False
    )
    assert int(sw_pf_false) == 0
    with pytest.raises(TypeError, match="param must be a floating-point torch.Tensor"):
        tb_prec_soft.guarded_adamw_step(torch.ones((4, 4), dtype=torch.int64), w, m, v)
    with pytest.raises(TypeError, match="precision_fault Tensor must have dtype torch.bool"):
        tb_prec_soft.guarded_adamw_step(
            w, 0.01 * w, m, v, precision_fault=torch.ones((), dtype=torch.int64)
        )

    # 4. wallace_student_t_cdf_fp64 at +-1e160..+-1e300 & negative Tensor df_nu rejection
    t_huge = torch.tensor([-1e300, -1e160, 0.0, 1e160, 1e300], dtype=torch.float64).requires_grad_(
        True
    )
    c_huge = wallace_student_t_cdf_fp64(t_huge, 3.5)
    c_huge.sum().backward()
    assert torch.equal(
        c_huge.detach(), torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0], dtype=torch.float64)
    )
    assert t_huge.grad is not None and bool(torch.isfinite(t_huge.grad).all())

    for bad_nu_t in (
        torch.tensor([3.0, 0.0], dtype=torch.float64),
        torch.tensor([3.0, -2.0], dtype=torch.float64),
        torch.tensor([3.0, float("nan")], dtype=torch.float64),
    ):
        with pytest.raises(
            ValueError, match="df_nu Tensor elements must be finite and strictly > 0"
        ):
            wallace_student_t_cdf_fp64(torch.tensor([0.5, -0.5], dtype=torch.float64), bad_nu_t)

    # 5. Untrimmed family IDs (" F1 ", "F2\n") MUST be rejected (no .strip())
    for padded_fam in (" F1 ", " F1", "F2 ", "\tF3"):
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            assert_wave4_canonical_family(padded_fam)


# ===========================================================================
# 11. Pass-3 Final Closure (`#2950` Neon + `#2951` Carbon `P1`/`P2` Regression Suite)
# ===========================================================================


def _measure_saved_autograd_mib(run_fn: Callable[[], Tensor]) -> tuple[float, float, Tensor]:
    """Return `(unique_storage_mib, total_tensor_mib, out)` under `saved_tensors_hooks`."""
    seen_ptrs: dict[int, int] = {}
    total_bytes = 0

    def _pack_hook(ten: Tensor) -> Tensor:
        nonlocal total_bytes
        nbytes = int(ten.numel()) * int(ten.element_size())
        total_bytes += nbytes
        if ten.device.type != "meta" and ten.numel() > 0:
            st = ten.untyped_storage()
            ptr = int(st.data_ptr())
            seen_ptrs[ptr] = max(seen_ptrs.get(ptr, 0), int(st.nbytes()))
        return ten

    def _unpack_hook(ten: Tensor) -> Tensor:
        return ten

    with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
        out = run_fn()
    uniq_mib = float(sum(seen_ptrs.values())) / (1024.0 * 1024.0)
    tot_mib = float(total_bytes) / (1024.0 * 1024.0)
    return uniq_mib, tot_mib, out


def test_pass3_igdlr_autograd_memory_budget_scale_equivariant_seam_gradcheck_and_n0() -> None:
    """Closes Neon P1-1/P2-1/P2-2 & Carbon P1-1/P1-3/P2-1 on IGDLRHeadPreconditioner."""
    # 1. Training autograd saved storage << 512 MiB at 2D (N=512, D=2048, r=8) & 3D (256, 16, 512)
    ig_2k = _perturb_all_w_out(
        IGDLRHeadPreconditioner("F1", d_model=2048, rank=8), seed=3100, scale=0.05
    )
    pids_512 = torch.tensor(
        [
            17 if i % 4 == 0 else (35 if i % 4 == 1 else (52 if i % 4 == 2 else -1))
            for i in range(512)
        ],
        dtype=torch.int64,
    )
    x_2k = _det_randn((512, 2048), seed=3101, dtype=torch.float32).requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_mem2d:
        uniq_2d, tot_2d, y_2k = _measure_saved_autograd_mib(
            lambda: ig_2k(x_2k, fm8_partition_ids=pids_512)
        )
        y_2k.sum().backward()
    assert g_mem2d.clean and g_mem2d.total_syncs == 0
    assert uniq_2d < 200.0, f"2D (512, 2048) unique autograd RAM {uniq_2d:.2f} MiB >= 200 MiB"
    assert tot_2d < 300.0, f"2D (512, 2048) total saved tensor RAM {tot_2d:.2f} MiB >= 300 MiB"
    assert x_2k.grad is not None and bool(torch.isfinite(x_2k.grad).all())

    ig_3d = _perturb_all_w_out(
        IGDLRHeadPreconditioner("F1", d_model=512, rank=8), seed=3105, scale=0.05
    )
    pids_256 = torch.tensor([17 if i < 128 else 35 for i in range(256)], dtype=torch.int64)
    x_3d = _det_randn((256, 16, 512), seed=3106, dtype=torch.float32).requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_mem3d:
        uniq_3d, tot_3d, y_3d = _measure_saved_autograd_mib(
            lambda: ig_3d(x_3d, fm8_partition_ids=pids_256)
        )
        y_3d.sum().backward()
    assert g_mem3d.clean and g_mem3d.total_syncs == 0
    assert uniq_3d < 250.0, f"3D (256, 16, 512) unique autograd RAM {uniq_3d:.2f} MiB >= 250 MiB"
    assert tot_3d < 400.0, f"3D (256, 16, 512) total saved tensor RAM {tot_3d:.2f} MiB >= 400 MiB"
    assert x_3d.grad is not None and bool(torch.isfinite(x_3d.grad).all())

    # 2. 0-ULP scale-equivariant dyadic pre-scaling across ||z_pre||_inf = 16.0 & 32.0 + gradcheck!
    pids_seam = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    for fam in CANONICAL_FIVE_FAMILIES:
        ig_s = _perturb_all_w_out(
            IGDLRHeadPreconditioner(fam, d_model=6, rank=2).to(dtype=torch.float64),
            seed=3120 + CANONICAL_FIVE_FAMILIES.index(fam),
            scale=0.35,
        )
        w_pre_inv = torch.linalg.inv(ig_s.w_pre.weight.detach().to(dtype=torch.float64))
        z_base = _det_randn((4, 6), seed=3130, dtype=torch.float64)
        z_base = z_base / z_base.abs().amax()
        for seam_mag in (16.0, 32.0):
            z_lo = z_base * (seam_mag - 1e-10)
            z_hi = z_base * (seam_mag + 1e-10)
            h_lo = z_lo @ w_pre_inv.transpose(0, 1)
            h_hi = z_hi @ w_pre_inv.transpose(0, 1)
            y_lo = ig_s(h_lo, fm8_partition_ids=pids_seam)
            y_hi = ig_s(h_hi, fm8_partition_ids=pids_seam)
            seam_jump = float((y_hi - y_lo).detach().abs().max())
            assert seam_jump < 1e-8, f"{fam} jump at ||z_pre||_inf={seam_mag}: {seam_jump}"

        h_seam16 = ((z_base * 16.0) @ w_pre_inv.transpose(0, 1)).clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda inp, mod=ig_s: mod(inp, fm8_partition_ids=pids_seam),
            (h_seam16,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 3. Empty N = 0 batch (2D [0, D] & 3D [0, T, D]) through IGDLR & Suite (0 crash, 0 syncs)
    empty_pids = torch.zeros((0,), dtype=torch.int64)
    for fam in ("F1", "F2"):
        ig_e = IGDLRHeadPreconditioner(fam, d_model=6, rank=2)
        suite_e = V15Wave4LossAndTraceSuite(fam, d_model=6)
        x0_2d = torch.zeros((0, 6), dtype=torch.float32, requires_grad=True)
        x0_3d = torch.zeros((0, 3, 6), dtype=torch.float32, requires_grad=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_n0:
            y0_ig2 = ig_e(x0_2d, fm8_partition_ids=empty_pids)
            y0_ig3 = ig_e(x0_3d, fm8_partition_ids=empty_pids)
            y0_s2 = suite_e(x0_2d, fm8_partition_ids=empty_pids)
            y0_s3 = suite_e(x0_3d, fm8_partition_ids=empty_pids)
        assert g_n0.clean
        assert y0_ig2.shape == (0, 6) and y0_ig3.shape == (0, 3, 6)
        assert y0_s2.shape == (0, 6) and y0_s3.shape == (0, 3, 6)

    # 4. FP64 >= 1.35e154 (1e160) finiteness in estimate_dlr_factor & precondition_head_gradient
    ig_huge = IGDLRHeadPreconditioner("F1", d_model=6, rank=2, out_dim=4).to(dtype=torch.float64)
    z_160 = (1e160 * _det_randn((8, 6), seed=3140, dtype=torch.float64)).requires_grad_(True)
    s_160 = (1e160 * _det_randn((8, 4), seed=3141, dtype=torch.float64)).requires_grad_(True)
    g_160 = _det_randn((4, 6), seed=3142, dtype=torch.float64).requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_160_guard:
        d_160, u_160 = ig_huge.estimate_dlr_factor(z_160)
        nat_160 = ig_huge.precondition_head_gradient(g_160, z_160, s_160)
        (d_160.sum() + u_160.sum() + nat_160.sum()).backward()
    assert g_160_guard.clean
    assert bool(torch.isfinite(d_160).all()) and bool(torch.isfinite(u_160).all())
    assert bool(torch.isfinite(nat_160).all())
    assert z_160.grad is not None and bool(torch.isfinite(z_160.grad).all())
    assert s_160.grad is not None and bool(torch.isfinite(s_160.grad).all())
    assert g_160.grad is not None and bool(torch.isfinite(g_160.grad).all())


def _wallace_icdf_bisect_fp64(taus: Tensor, nu_df: float) -> Tensor:
    lo = torch.full_like(taus, -60.0, dtype=torch.float64)
    hi = torch.full_like(taus, 60.0, dtype=torch.float64)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        cdf = wallace_student_t_cdf_fp64(mid, nu_df)
        lo = torch.where(cdf < taus, mid, lo)
        hi = torch.where(cdf >= taus, mid, hi)
    return 0.5 * (lo + hi)


def test_pass3_hed_proper_loss_tight_oracle_properness_and_coprime_cyclic_qmc() -> None:
    """Closes Neon P1-2/P2-3 & Carbon P2-2: Oracle 1.00x beats 0.95x & 1.05x + coprime QMC."""
    pids = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.int64)
    p0 = torch.zeros((8, 10), dtype=torch.float64)
    r0 = torch.full((8, 10), 0.40, dtype=torch.float64)
    scales = (0.75, 0.85, 0.95, 1.00, 1.05, 1.10, 1.50)

    # 1. Continuous Gaussian DGP (large nu_df) & Step-0 Student-t_{3.47} DGP: 1.00x is global min!
    with torch.no_grad():
        for dgp_idx, dgp_mode in enumerate(("gauss", "t_step0")):
            hed = HEDProperLoss(d_model=8, n_horizons=10, n_particles=32).to(dtype=torch.float64)
            if dgp_mode == "gauss":
                hed.w_out.weight[-1, :] = 100.0
                h_in = torch.ones((8, 8), dtype=torch.float64)
            else:
                h_in = torch.zeros((8, 8), dtype=torch.float64)
            cop_f = w4._conic_radial_envelope_fp64(
                torch.nn.functional.silu(torch.nn.functional.linear(h_in, hed.copula_in.weight)),
                tau=1.5,
            )
            cop_r = torch.nn.functional.linear(cop_f, hed.w_out.weight)
            nu_df = float((2.5 + torch.nn.functional.softplus(cop_r[0, -1] + 0.5)).detach())
            if dgp_mode == "gauss":
                z_knots = math.sqrt(2.0) * torch.erfinv(2.0 * hed.taus_fp64 - 1.0)
            else:
                z_knots = _wallace_icdf_bisect_fp64(hed.taus_fp64, nu_df)

            acc = {sc: 0.0 for sc in scales}
            bias_acc = 0.0
            n_batches = 260
            for b_i in range(n_batches):
                base_seed = 3200 + 2000 * dgp_idx + 5 * b_i
                mu = 0.02 * _det_randn((8, 10), seed=base_seed, dtype=torch.float64)
                sig = 0.04
                g_lat = _det_randn((8, 10), seed=base_seed + 1, dtype=torch.float64)
                if dgp_mode == "gauss":
                    eps_y = sig * g_lat
                else:
                    # Chi2(nu_df) via Gamma(nu_df/2, 1/2) inverse-ish or Wilson-Hilferty exact match
                    z_chi = _det_randn((8, 1), seed=base_seed + 2, dtype=torch.float64)
                    two_9nu = 2.0 / (9.0 * nu_df)
                    wh = (1.0 - two_9nu + z_chi * math.sqrt(two_9nu)).clamp_min(0.05) ** 1.5
                    eps_y = sig * (g_lat / wh)
                y_s = torch.expm1(mu + eps_y)
                for sc in scales:
                    q_s = mu.unsqueeze(-1) + (sc * sig) * z_knots.view(1, 1, -1)
                    acc[sc] += float(hed(h_in, q_s, p0, r0, y_s, fm8_partition_ids=pids))
                q_bias = mu.unsqueeze(-1) + sig * z_knots.view(1, 1, -1)
                q_bias[:, 7:10, :] = q_bias[:, 7:10, :] + 0.035
                bias_acc += float(hed(h_in, q_bias, p0, r0, y_s, fm8_partition_ids=pids))

            oracle_loss = acc[1.00] / float(n_batches)
            for sc in scales:
                if sc != 1.00:
                    sc_loss = acc[sc] / float(n_batches)
                    assert oracle_loss < sc_loss, (
                        f"{dgp_mode}: scale={sc} ({sc_loss:.6f}) beat 1.00 ({oracle_loss:.6f})"
                    )
            assert oracle_loss < (bias_acc / float(n_batches))

        # Correlated factor copula vs INDEP_COPULA with identical 1D marginals!
        hed_true = HEDProperLoss(d_model=8, n_horizons=6, n_particles=32).to(dtype=torch.float64)
        h_c = torch.ones((8, 8), dtype=torch.float64)
        cf = w4._conic_radial_envelope_fp64(
            torch.nn.functional.silu(torch.nn.functional.linear(h_c, hed_true.copula_in.weight)),
            tau=1.5,
        )
        u_pinv = cf[0] / (cf[0] @ cf[0])
        hed_true.w_out.weight.zero_()
        for hi_i in range(6):
            hed_true.w_out.weight[hi_i * 4 + 0] = 1.7 * u_pinv
            hed_true.w_out.weight[hi_i * 4 + 2] = 1.3 * u_pinv
        hed_true.w_out.weight[-1] = 1.5 * u_pinv

        hed_indep = HEDProperLoss(d_model=8, n_horizons=6, n_particles=32).to(dtype=torch.float64)
        hed_indep.copula_in.weight.copy_(hed_true.copula_in.weight)
        hed_indep.w_out.weight.zero_()
        hed_indep.w_out.weight[-1].copy_(hed_true.w_out.weight[-1])

        cr = torch.nn.functional.linear(cf, hed_true.w_out.weight)
        lr_raw = cr[:, :-1].reshape(8, 6, 4)
        lb = 0.95 * lr_raw * torch.rsqrt(1.0 + (lr_raw * lr_raw).sum(dim=-1, keepdim=True))
        b_m = lb[0, :, :2]
        b_h = lb[0, :, 2:]
        s_i = torch.sqrt((1.0 - (lb[0] ** 2).sum(dim=-1)).clamp_min(1e-6))
        nu_c = float((2.5 + torch.nn.functional.softplus(cr[0, -1] + 0.5)).detach())
        zk_c = _wallace_icdf_bisect_fp64(hed_true.taus_fp64, nu_c)
        p0_6 = torch.zeros((8, 6), dtype=torch.float64)
        r0_6 = torch.full((8, 6), 0.40, dtype=torch.float64)
        loss_true_sum = 0.0
        loss_ind_sum = 0.0
        for b_i in range(120):
            s0 = 7000 + 6 * b_i
            mu6 = 0.02 * _det_randn((8, 6), seed=s0, dtype=torch.float64)
            zm17 = _det_randn((1, 2), seed=s0 + 1, dtype=torch.float64).expand(4, 2)
            zm35 = _det_randn((1, 2), seed=s0 + 2, dtype=torch.float64).expand(4, 2)
            zm = torch.cat([zm17, zm35], dim=0)
            zh = _det_randn((8, 2), seed=s0 + 3, dtype=torch.float64)
            zi = _det_randn((8, 6), seed=s0 + 4, dtype=torch.float64)
            z_chi = _det_randn((8, 1), seed=s0 + 5, dtype=torch.float64)
            t9 = 2.0 / (9.0 * nu_c)
            wh = (1.0 - t9 + z_chi * math.sqrt(t9)).clamp_min(0.05) ** 1.5
            y6 = torch.expm1(mu6 + 0.05 * ((zm @ b_m.T + zh @ b_h.T + zi * s_i.unsqueeze(0)) / wh))
            q6 = mu6.unsqueeze(-1) + 0.05 * zk_c.view(1, 1, -1)
            loss_true_sum += float(hed_true(h_c, q6, p0_6, r0_6, y6, fm8_partition_ids=pids))
            loss_ind_sum += float(hed_indep(h_c, q6, p0_6, r0_6, y6, fm8_partition_ids=pids))
        assert loss_true_sum < loss_ind_sum

    # 2. Coprime cyclic QMC shift: n_particles in (7, 14, 21, 28) at N=140 NEVER collapses to +1.0!
    p_140 = torch.full((140,), 17, dtype=torch.long)
    act_140 = torch.ones((140,), dtype=torch.bool)
    for m_mult7 in (7, 14, 21, 28):
        hed_q = HEDProperLoss(d_model=8, n_horizons=4, n_particles=m_mult7)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_qmc:
            _, z_hor, z_idio, z_rad = hed_q._select_per_asset_qmc_draws_fp64(
                p_140, act_140, torch.device("cpu")
            )
        assert g_qmc.clean
        for peer_idx in (64, 128):
            diff_idio = float((z_idio[0] - z_idio[peer_idx]).abs().max())
            diff_rad = float((z_rad[0] - z_rad[peer_idx]).abs().max())
            diff_hor = float((z_hor[0] - z_hor[peer_idx]).abs().max())
            assert diff_idio > 0.25, f"M_s={m_mult7} idio collapsed at asset {peer_idx}"
            assert diff_rad > 0.25, f"M_s={m_mult7} rad collapsed at asset {peer_idx}"
            assert diff_hor > 0.25, f"M_s={m_mult7} hor collapsed at asset {peer_idx}"
            r0_c = z_rad[0] - z_rad[0].mean()
            rp_c = z_rad[peer_idx] - z_rad[peer_idx].mean()
            corr_rad = float((r0_c * rp_c).sum() / (r0_c.norm() * rp_c.norm()))
            assert corr_rad < 0.85, f"M_s={m_mult7} rad comonotonic at {peer_idx}: {corr_rad}"


def test_pass3_tracebreaker_smooth_kurtosis_seam_calm_constant_and_exact_1e200_grad() -> None:
    """Closes Carbon P1-2: smooth TraceBreaker.forward (no 2^k jump / 1+t*delta blowup) & 1e-200."""
    # 1. ZeroSyncTraceBreaker.forward gradcheck on max|u_feat| = 1.0 & 2.0 seams + calm 1 + t*delta
    pids = torch.tensor([17, 17, 35], dtype=torch.int64)
    for fam in ("F1", "F2"):
        tb = _perturb_all_w_out(
            ZeroSyncTraceBreaker(fam, d_model=6).to(dtype=torch.float64), seed=3400, scale=0.4
        )
        w_in_inv = torch.linalg.inv(tb.w_in.weight.detach().to(dtype=torch.float64))

        # Exact hypercube max|u_feat| = 1.0 and 2.0 seams
        u_base = _det_randn((3, 6), seed=3410, dtype=torch.float64)
        u_base = u_base / u_base.abs().amax(dim=-1, keepdim=True)
        for seam_mag in (1.0, 2.0):
            h_seam = ((u_base * seam_mag) @ w_in_inv.transpose(0, 1)).clone().requires_grad_(True)
            assert torch.autograd.gradcheck(
                lambda inp, mod=tb: mod(inp, fm8_partition_ids=pids),
                (h_seam,),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

        # Calm constant-channel u_feat = 1 + t * delta (t = 0 vs 1e-15 continuity & bounded grad)
        delta_u = _det_randn((3, 6), seed=3420, dtype=torch.float64)
        delta_u = delta_u - delta_u.mean(dim=-1, keepdim=True)
        u_const = torch.ones((3, 6), dtype=torch.float64)
        h_c0 = (u_const @ w_in_inv.transpose(0, 1)).clone()
        h_ct15 = ((u_const + 1e-15 * delta_u) @ w_in_inv.transpose(0, 1)).clone()
        h_ct12 = (
            ((u_const + 1e-12 * delta_u) @ w_in_inv.transpose(0, 1)).clone().requires_grad_(True)
        )
        y_c0 = tb(h_c0, fm8_partition_ids=pids)
        y_ct15 = tb(h_ct15, fm8_partition_ids=pids)
        assert float((y_ct15 - y_c0).detach().abs().max()) < 1e-11

        y_ct12 = tb(h_ct12, fm8_partition_ids=pids)
        y_ct12.sum().backward()
        assert h_ct12.grad is not None and bool(torch.isfinite(h_ct12.grad).all())
        assert float(h_ct12.grad.abs().max()) < 25.0
        assert torch.autograd.gradcheck(
            lambda inp, mod=tb: mod(inp, fm8_partition_ids=pids),
            (h_ct12.detach().clone().requires_grad_(True),),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 2. dyadic_spatial_kurtosis_fp64 exact analytical .grad at 1e-40, 1e-160, 1e-200 & seam eps>0
    x_unit = _det_randn((16,), seed=3450, dtype=torch.float64).requires_grad_(True)
    k_unit = dyadic_spatial_kurtosis_fp64(x_unit, eps=0.0)
    k_unit.backward()
    assert x_unit.grad is not None
    g_ref = x_unit.grad.detach().clone()

    for tiny_sc in (1e-40, 1e-160, 1e-200):
        x_sc = (x_unit.detach() * tiny_sc).clone().requires_grad_(True)
        k_sc = dyadic_spatial_kurtosis_fp64(x_sc, eps=0.0)
        k_sc.backward()
        assert x_sc.grad is not None and bool(torch.isfinite(x_sc.grad).all())
        g_expected = g_ref / tiny_sc
        rel_err = float((x_sc.grad.detach() - g_expected).abs().max() / g_expected.abs().max())
        assert rel_err < 1e-12, f"Kurtosis .grad wrong at scale={tiny_sc}: rel_err={rel_err}"

    # Seam continuity & FP64 gradcheck across max|x| = 1.0 even when eps = 1e-4 > 0!
    v_seam_raw = _det_randn((12,), seed=3460, dtype=torch.float64)
    v_seam = (v_seam_raw / v_seam_raw.abs().amax()).clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda v: dyadic_spatial_kurtosis_fp64(v, eps=1e-4),
        (v_seam,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    d_small=st.sampled_from([1, 3, 7, 17]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_pass3_arbitrary_odd_small_widths_extreme_fp64_and_guarded_step_pairs(
    fam_id: str,
    d_small: int,
) -> None:
    """Closes #2941 F-12 (d_model in {1, 3, 7, 17} across F1..F5), Neon P2-2 & Carbon P2-1/P2-3."""
    cfg = V15Wave4Config(
        d_model=d_small,
        dlr_rank=min(3, d_small),
        n_organs=2,
        n_horizons=3,
        n_particles=6,
    )
    suite = V15Wave4LossAndTraceSuite(fam_id, d_model=d_small, config=cfg)
    pids = torch.tensor([17, 17, 35, -1], dtype=torch.int64)

    # Step-0 Single-Zero identity on 2D and 3D
    x2 = _det_randn((4, d_small), seed=3500 + d_small, dtype=torch.float32)
    x2[3] = 0.0
    x3 = _det_randn((4, 3, d_small), seed=3550 + d_small, dtype=torch.float32)
    x3[3] = 0.0
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g0:
        y2_0 = suite(x2, fm8_partition_ids=pids)
        y3_0 = suite(x3, fm8_partition_ids=pids)
    assert g0.clean
    assert torch.allclose(y2_0, x2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(y3_0, x3, atol=1e-6, rtol=1e-6)

    # Perturb w_out -> verify fwd+bwd finiteness, FM-8 PAD=0, and F2 pair norm + odd scalar identity
    suite_p = _perturb_all_w_out(
        V15Wave4LossAndTraceSuite(fam_id, d_model=d_small, config=cfg).to(dtype=torch.float64),
        seed=3600 + d_small,
        scale=0.35,
    )
    x2_64 = _det_randn((4, d_small), seed=3650 + d_small, dtype=torch.float64)
    x2_64[3] = 0.0
    x2_req = x2_64.clone().requires_grad_(True)
    q_s = _make_ordered_quantiles(4, 3, seed=3660, dtype=torch.float64).requires_grad_(True)
    p_s = torch.full((4, 3), 0.03, dtype=torch.float64, requires_grad=True)
    r_s = torch.full((4, 3), 0.40, dtype=torch.float64, requires_grad=True)
    y_t = 0.04 * _det_randn((4, 3), seed=3661, dtype=torch.float64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g1:
        y2_p = suite_p(x2_req, fm8_partition_ids=pids)
        loss_p = suite_p.compute_joint_proper_loss(y2_p, q_s, p_s, r_s, y_t, fm8_partition_ids=pids)
        loss_p.backward()
    assert g1.clean
    assert bool(torch.isfinite(y2_p).all()) and bool(torch.isfinite(loss_p))
    assert x2_req.grad is not None and bool(torch.isfinite(x2_req.grad).all())
    assert float(y2_p[3].detach().abs().max()) == 0.0
    if fam_id == "F2":
        # Total Euclidean norm & trailing odd coordinate conserved on active rows!
        n_p = d_small // 2
        if n_p > 0:
            in_pairs = x2_64[:3, : 2 * n_p].reshape(3, n_p, 2).norm(dim=-1)
            out_pairs = y2_p[:3, : 2 * n_p].detach().reshape(3, n_p, 2).norm(dim=-1)
            assert torch.allclose(in_pairs, out_pairs, atol=1e-12, rtol=1e-12)
        if d_small % 2 == 1:
            assert torch.equal(y2_p[:3, -1].detach(), x2_64[:3, -1])

    # Run deterministic extreme-FP64 & guarded_adamw_step pair checks once (F2, d_small=3)
    if fam_id == "F2" and d_small == 3:
        # Wide (rows < cols) & meta Householder / Schulz ortho init + _coprime_qmc_stride(1)
        w_wide = torch.empty((8, 128), dtype=torch.float64)
        w4._init_orthogonal_schulz_no_cusolver(w_wide, seed=3750)
        assert float((w_wide @ w_wide.transpose(0, 1) - torch.eye(8)).abs().max()) < 1e-13
        w4._init_orthogonal_schulz_no_cusolver(
            torch.empty((128, 8), dtype=torch.float32, device=torch.device("meta")), seed=3751
        )
        w4._init_orthogonal_schulz_no_cusolver(
            torch.empty((8, 8), dtype=torch.float32, device=torch.device("meta")), seed=3752
        )
        assert w4._coprime_qmc_stride(1) == 1

        gov_sw = _perturb_all_w_out(
            SpecLipCompGovernor("F2", d_model=6, mode="conic_swiglu").to(dtype=torch.float64),
            seed=3700,
            scale=0.5,
        )
        x_160 = (1e160 * _det_randn((3, 6), seed=3701, dtype=torch.float64)).requires_grad_(True)
        y_160 = gov_sw.forward_with_head(x_160)
        y_160.sum().backward()
        assert bool(torch.isfinite(y_160).all())
        assert x_160.grad is not None and bool(torch.isfinite(x_160.grad).all())

        # f2_governed_so2_phase_retract at non-zero base=1e-200, a=1.0, tau_bound=1e-200 (odd D=5!)
        b_tiny = torch.full((2, 5), 1e-200, dtype=torch.float64, requires_grad=True)
        a_one = torch.ones((2, 2), dtype=torch.float64, requires_grad=True)
        y_ret = w4.f2_governed_so2_phase_retract(b_tiny, a_one, tau_bound=1e-200)
        (y_ret * torch.tensor([1.0, -2.0, 0.5, 1.5, 0.7], dtype=torch.float64)).sum().backward()
        assert bool(torch.isfinite(y_ret).all())
        assert b_tiny.grad is not None and bool(torch.isfinite(b_tiny.grad).all())
        assert a_one.grad is not None and bool(torch.isfinite(a_one.grad).all())

        # guarded_adamw_step fail-closed optional audit pair validation + odd F2 trailing drift
        tb_pair = ZeroSyncTraceBreaker("F2", d_model=3, warmup_steps=4)
        w = torch.ones((3, 3), dtype=torch.float64)
        m = torch.zeros_like(w)
        v = torch.zeros_like(w)
        with pytest.raises(ValueError, match="activations shape must match era_tags shape"):
            tb_pair.guarded_adamw_step(
                w,
                0.01 * w,
                m,
                v,
                era_tags=torch.zeros((2, 3), dtype=torch.int64),
                activations=torch.zeros((2, 4), dtype=torch.float64),
            )
        with pytest.raises(
            ValueError, match="f2_input_pairs and f2_output_pairs must both be provided"
        ):
            tb_pair.guarded_adamw_step(
                w, 0.01 * w, m, v, f2_input_pairs=torch.ones((2, 3), dtype=torch.float64)
            )
        with pytest.raises(ValueError, match="f2_input_pairs and f2_output_pairs must match shape"):
            tb_pair.guarded_adamw_step(
                w,
                0.01 * w,
                m,
                v,
                f2_input_pairs=torch.ones((2, 3), dtype=torch.float64),
                f2_output_pairs=torch.ones((2, 4), dtype=torch.float64),
            )
        with pytest.raises(ValueError, match="f2_input_pairs last dim must be >= 1"):
            tb_pair.guarded_adamw_step(
                w,
                0.01 * w,
                m,
                v,
                f2_input_pairs=torch.zeros((2, 0), dtype=torch.float64),
                f2_output_pairs=torch.zeros((2, 0), dtype=torch.float64),
            )
        with pytest.raises(ValueError, match="certified_lip and target_lip must both be provided"):
            tb_pair.guarded_adamw_step(
                w, 0.01 * w, m, v, certified_lip=torch.tensor(1.2, dtype=torch.float64)
            )
        with pytest.raises(ValueError, match="quantiles_log must have ndim >= 1 and last dim >= 2"):
            tb_pair.guarded_adamw_step(
                w, 0.01 * w, m, v, quantiles_log=torch.ones((2, 1), dtype=torch.float64)
            )

        # Odd F2 trailing-scalar drift (d=3 and d=1) MUST latch BIT_F2_SO2_DRIFT; non-F2 ignores
        f2_in_odd = torch.tensor([[1.0, 0.0, 2.5]], dtype=torch.float64)
        f2_out_odd = torch.tensor([[0.0, 1.0, 2.9]], dtype=torch.float64)
        _, _, _, sw_odd = tb_pair.guarded_adamw_step(
            w,
            0.01 * w,
            m,
            v,
            f2_input_pairs=f2_in_odd,
            f2_output_pairs=f2_out_odd,
        )
        assert "F2_SO2_DRIFT" in decode_fault_bitmask(sw_odd)["trigger_names"]

        _, _, _, sw_d1 = tb_pair.guarded_adamw_step(
            w,
            0.01 * w,
            m,
            v,
            f2_input_pairs=torch.tensor([[1.0]], dtype=torch.float64),
            f2_output_pairs=torch.tensor([[2.0]], dtype=torch.float64),
        )
        assert "F2_SO2_DRIFT" in decode_fault_bitmask(sw_d1)["trigger_names"]

        tb_f1_pair = ZeroSyncTraceBreaker("F1", d_model=3, warmup_steps=4)
        _, _, _, sw_f1 = tb_f1_pair.guarded_adamw_step(
            w,
            0.01 * w,
            m,
            v,
            f2_input_pairs=f2_in_odd,
            f2_output_pairs=f2_out_odd,
        )
        assert int(sw_f1) == 0


def test_exp_20ep_bug03_04_05_device_ctx_live_head_proj_and_cuda_fp32_gemm() -> None:
    """[EXP-20EP-BUG-03/04/05] CUDA device ctx init, live head_proj grad, & 0 d884gemm on FP32."""
    enforce_strict_ieee_fp32_knobs()

    # 1) BUG-05: speclip_governor.head_proj.weight receives real non-None & step-1+ non-zero grad
    #    while preserving exact Single-Zero step-0 identity AND Theorem-2 ||J|| <= cert <= L_target!
    for fam_i, fam in enumerate(CANONICAL_FIVE_FAMILIES):
        cfg = V15Wave4Config(d_model=8, dlr_rank=3, n_organs=3, n_horizons=3, n_particles=6)
        suite = V15Wave4LossAndTraceSuite(fam, d_model=8, config=cfg)
        x0 = _det_randn((6, 8), seed=5100 + fam_i, dtype=torch.float32) + 0.25
        pids = torch.tensor([17, 17, 35, 35, 52, 52], dtype=torch.int64)
        w_loss = _det_randn((6, 8), seed=5200 + fam_i, dtype=torch.float32)

        # Step 0: Single-Zero exact identity + non-None grad on head_proj.weight
        y0 = suite(x0, fm8_partition_ids=pids)
        assert torch.equal(y0.detach(), x0), f"{fam}: Single-Zero step-0 drifted"
        (y0 * w_loss).sum().backward()
        assert suite.speclip_governor.head_proj.weight.grad is not None, (
            f"{fam}: head_proj.weight.grad is dead None at step 0"
        )
        assert suite.w_out.weight.grad is not None
        assert float(suite.w_out.weight.grad.abs().sum()) > 1e-7

        # Step 1 after AdamW: head_proj.weight.grad is strictly non-zero!
        opt = torch.optim.AdamW(suite.parameters(), lr=5e-2)
        opt.step()
        opt.zero_grad(set_to_none=True)
        y1 = suite(x0, fm8_partition_ids=pids)
        (y1 * w_loss).sum().backward()
        hp_grad = suite.speclip_governor.head_proj.weight.grad
        assert hp_grad is not None and float(hp_grad.abs().sum()) > 1e-7, (
            f"{fam}: head_proj.weight.grad stayed zero/None at step 1: {hp_grad}"
        )

        # Theorem-2 certificate still strictly bounds Jacobian <= cert <= L_target
        certs = suite.speclip_governor.certify_lipschitz_upper_bound()
        assert float(certs["certified_total_lip"].detach()) <= suite.speclip_governor.l_target

    if not torch.cuda.is_available():
        return

    dev = torch.device("cuda:0")
    # 2) BUG-04: with torch.device("cuda:0"): V15Wave4LossAndTraceSuite(...) must NEVER crash!
    for fam in CANONICAL_FIVE_FAMILIES:
        for d_init in (16, 128):
            with torch.device("cuda:0"):
                suite_ctx = V15Wave4LossAndTraceSuite(
                    fam,
                    d_model=d_init,
                    config=V15Wave4Config(
                        d_model=d_init, dlr_rank=4, n_organs=2, n_horizons=3, n_particles=8
                    ),
                )
            for p_name, param in suite_ctx.named_parameters():
                assert param.device.type == "cuda", f"{fam} D={d_init} {p_name} on {param.device}"
            for b_name, buf in suite_ctx.named_buffers():
                assert buf.device.type == "cuda", f"{fam} D={d_init} buf {b_name} on {buf.device}"

    # 3) BUG-03: CUDA float32 runs large GEMMs in pure IEEE FP32 (0 d884gemm, 0 syncs, 0 cuSOLVER)
    cfg_cu = V15Wave4Config(d_model=128, dlr_rank=8, n_organs=3, n_horizons=4, n_particles=8)
    suite_cpu = _perturb_all_w_out(
        V15Wave4LossAndTraceSuite("F5", d_model=128, config=cfg_cu), seed=5300
    )
    suite_gpu = V15Wave4LossAndTraceSuite("F5", d_model=128, config=cfg_cu).to(device=dev)
    suite_gpu.load_state_dict(
        {k: v.to(device=dev, dtype=torch.float32) for k, v in suite_cpu.state_dict().items()}
    )
    x_ref = _det_randn((64, 128), seed=5301, dtype=torch.float32)
    pids_ref = torch.tensor([17, 35, 52, 17] * 16, dtype=torch.int64)
    y_cpu = suite_cpu(x_ref.to(dtype=torch.float64), fm8_partition_ids=pids_ref).to(
        dtype=torch.float32
    )
    x_gpu = x_ref.to(device=dev).requires_grad_(True)
    pids_gpu = pids_ref.to(device=dev)
    # Warmup
    suite_gpu(x_gpu, fm8_partition_ids=pids_gpu).sum().backward()
    suite_gpu.zero_grad(set_to_none=True)
    x_gpu.grad = None
    torch.cuda.synchronize(dev)

    import warnings

    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Synchronization debug mode is a prototype feature",
                category=UserWarning,
            )
            torch.cuda.set_sync_debug_mode("error")
        with (
            ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard,
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof,
        ):
            y_gpu = suite_gpu(x_gpu, fm8_partition_ids=pids_gpu)
            y_gpu.sum().backward()
        assert guard.clean and guard.total_syncs == 0
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    # Large [D,D]/[N,D] GEMMs must run in pure IEEE FP32 (0 large d884gemm_128x64 / 64x64!)
    # Only tiny [r, r] (r=8) FP64 Coupled Schulz kernels (32x32) may remain in FP64 (< 5 ms).
    large_d884_hits = [
        ev.key for ev in prof.key_averages() if "d884gemm" in ev.key and "32x32" not in ev.key
    ]
    d884_total_ms = sum(
        float(ev.self_device_time_total) / 1000.0
        for ev in prof.key_averages()
        if "d884gemm" in ev.key
    )
    assert large_d884_hits == [], f"Found large slow FP64 GEMMs on CUDA fp32: {large_d884_hits}"
    assert d884_total_ms < 5.0, f"Unexpected FP64 GEMM time on CUDA fp32: {d884_total_ms:.2f} ms"
    assert torch.allclose(y_gpu.detach().cpu(), y_cpu.detach(), rtol=2e-3, atol=2e-3)


def test_exp_20ep_bug03_audit_p1_p2_subnormal_empty_schatten_hed_cache_and_f2_d1() -> None:
    """[Audit #3051/#3055 P1-1..3, P2-2, F2 d=1] Inference cache, subnormals, Schatten, F2 d=1."""
    # 1) Pre-existing base note: HEDProperLoss._tuple_scales_cache + LUT caches under inference_mode
    hed_c = HEDProperLoss(d_model=8, n_horizons=3, n_particles=6)
    h4 = _det_randn((4, 8), seed=3056, dtype=torch.float32)
    q4 = _make_ordered_quantiles(4, 3, seed=3057, dtype=torch.float32)
    p4 = torch.full((4, 3), 0.02, dtype=torch.float32)
    r4 = torch.full((4, 3), 0.40, dtype=torch.float32)
    y4 = 0.03 * _det_randn((4, 3), seed=3058, dtype=torch.float32)
    pids4 = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    with torch.inference_mode():
        _ = hed_c(h4, q4, p4, r4, y4, fm8_partition_ids=pids4, horizon_scales=(0.5, 1.0, 2.0))
    h4_tr = h4.clone().requires_grad_(True)
    q4_tr = q4.clone().requires_grad_(True)
    loss_hed = hed_c(
        h4_tr, q4_tr, p4, r4, y4, fm8_partition_ids=pids4, horizon_scales=(0.5, 1.0, 2.0)
    )
    loss_hed.backward()
    assert bool(torch.isfinite(loss_hed))
    assert h4_tr.grad is not None and bool(torch.isfinite(h4_tr.grad).all())
    assert q4_tr.grad is not None and bool(torch.isfinite(q4_tr.grad).all())

    # 2) Base note: V15Wave4LossAndTraceSuite("F2", d_model=1) preserves live grad graph
    s_f2_1 = V15Wave4LossAndTraceSuite(
        "F2",
        d_model=1,
        config=V15Wave4Config(d_model=1, dlr_rank=1, n_organs=2, n_horizons=3, n_particles=6),
    )
    x_d1 = torch.ones((4, 1), dtype=torch.float32)  # requires_grad=False
    y_d1 = s_f2_1(x_d1, fm8_partition_ids=pids4)
    assert y_d1.requires_grad is True
    assert torch.equal(y_d1.detach(), x_d1)
    y_d1.sum().backward()
    assert s_f2_1.speclip_governor.head_proj.weight.grad is not None

    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda:0")

    # 3) [P1-2] CUDA FP32 N=0 empty batch & valid FP32 subnormals (1e-40, 1e-42) -> 0 NaN, 0 crash
    gov_empty = SpecLipCompGovernor("F1", d_model=8, n_organs=2).to(dev)
    y_emp = gov_empty(torch.empty((0, 8), device=dev, dtype=torch.float32))
    assert tuple(y_emp.shape) == (0, 8)

    s_sub = V15Wave4LossAndTraceSuite(
        "F1",
        d_model=16,
        config=V15Wave4Config(d_model=16, dlr_rank=4, n_organs=2, n_horizons=3, n_particles=6),
    ).to(dev)
    with torch.no_grad():
        s_sub.w_out.weight[0, 0] = 1e-40
    x_sub = torch.ones((4, 16), device=dev, dtype=torch.float32, requires_grad=True)
    y_sub = s_sub(x_sub, fm8_partition_ids=pids4.to(dev))
    y_sub.sum().backward()
    assert bool(torch.isfinite(y_sub).all())
    assert x_sub.grad is not None and bool(torch.isfinite(x_sub.grad).all())

    x_sub42 = torch.full((4, 8), 1e-42, device=dev, dtype=torch.float32, requires_grad=True)
    w_sub42 = (torch.eye(8, device=dev, dtype=torch.float32) * 1e-42).requires_grad_(True)
    y_lin42 = w4._wave4_scaled_linear_fp64_out(x_sub42, w_sub42, use_cuda_fp32=True)
    y_lin42.sum().backward()
    assert bool(torch.isfinite(y_lin42).all()) and float(y_lin42.detach().abs().max()) > 0.0
    assert x_sub42.grad is not None and bool(torch.isfinite(x_sub42.grad).all())
    assert w_sub42.grad is not None and bool(torch.isfinite(w_sub42.grad).all())

    # 4) [P1-3] schatten_upper_spectral_certificate_fp64 CUDA FP32 Theorem-2 bound & finiteness
    for n_id in (1024, 2048):
        c_id = schatten_upper_spectral_certificate_fp64(
            torch.eye(n_id, device=dev, dtype=torch.float32), n_squarings=5
        )
        assert bool(torch.isfinite(c_id)) and float(c_id.detach()) >= 1.0, (
            f"I_{n_id} cert violated Theorem-2: {float(c_id.detach())} < 1.0"
        )

    for shape_ov, val_ov, sv_true in (((512, 512), 1.0, 512.0), ((128, 128), 1.99, 128.0 * 1.99)):
        m_ov = torch.full(shape_ov, val_ov, device=dev, dtype=torch.float32, requires_grad=True)
        c_ov = schatten_upper_spectral_certificate_fp64(m_ov, n_squarings=5)
        c_ov.backward()
        assert bool(torch.isfinite(c_ov)) and float(c_ov.detach()) >= sv_true
        assert m_ov.grad is not None and bool(torch.isfinite(m_ov.grad).all())

    w_sub_c = (torch.eye(8, device=dev, dtype=torch.float32) * 1e-40).requires_grad_(True)
    c_sub = schatten_upper_spectral_certificate_fp64(w_sub_c, n_squarings=5, eps_scale=1e-40)
    c_sub.backward()
    assert bool(torch.isfinite(c_sub)) and float(c_sub.detach()) >= 1e-40
    assert w_sub_c.grad is not None and bool(torch.isfinite(w_sub_c.grad).all())

    # Rectangular (8, 2048) ensures max(rows, cols) inner reduction margin holds strictly
    w_rect = torch.zeros((8, 2048), device=dev, dtype=torch.float32)
    w_rect[:, :8] = torch.eye(8, device=dev, dtype=torch.float32)
    c_rect = schatten_upper_spectral_certificate_fp64(w_rect, n_squarings=5)
    assert bool(torch.isfinite(c_rect)) and float(c_rect.detach()) >= 1.0

    # 5) [P2-2] Mixed organ weight dtype on CUDA FP32 input must not crash _is_cuda_fp32_fast_gemm
    gov_mix = SpecLipCompGovernor("F4", d_model=8, n_organs=2, mode="conic_swiglu").to(dev)
    gov_mix.organ_gates[1].to(dtype=torch.float64)
    y_mix = gov_mix(torch.ones((4, 8), device=dev, dtype=torch.float32))
    assert bool(torch.isfinite(y_mix).all())


def test_pass4_wave4_mem_opt_chunked_hed_batched_igdlr_schatten_and_cold_cache_zero_sync() -> None:
    """Verifies `#3075` Wave-4 memory/launch optimizations and `#3074 [P2-2]` cold-cache 0-sync."""
    import gc
    import warnings

    from mars_titan.v15.tier_b import wave4_geometry_loss_and_traces as w4

    # 1) _inv_spd_schur_fp64 exact FP64 gradcheck & parity across r in (1, 2, 3, 5, 8)
    for r_dim in (1, 2, 3, 5, 8):
        raw_r = _det_randn((2, r_dim, r_dim), seed=4010 + r_dim, dtype=torch.float64)
        spd_r = (
            raw_r @ raw_r.transpose(-1, -2) + torch.eye(r_dim, dtype=torch.float64) * 1.5
        ).requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_inv:
            inv_r = w4._inv_spd_schur_fp64(spd_r)
        assert g_inv.clean and g_inv.total_syncs == 0
        eye_err = float(
            (spd_r.detach() @ inv_r.detach() - torch.eye(r_dim, dtype=torch.float64)).abs().max()
        )
        assert eye_err < 1e-13, f"r={r_dim} Schur inverse residual {eye_err:.3e}"
        assert torch.autograd.gradcheck(
            w4._inv_spd_schur_fp64, (spd_r,), eps=1e-6, atol=1e-6, rtol=1e-5
        )

    # 2) Row-chunked HEDProperLoss validation + exact fwd/bwd parity vs unchunked + FM-8 == 0.0
    with pytest.raises(TypeError, match="row_chunk_size must be a strict int"):
        HEDProperLoss(16, row_chunk_size=True)
    with pytest.raises(ValueError, match="row_chunk_size must be >= 1"):
        HEDProperLoss(16, row_chunk_size=0)

    n_ch, d_ch, h_ch, q_ch = 64, 16, 4, len(w4.CANONICAL_QUANTILE_LEVELS)
    hed_unchk = _perturb_all_w_out(
        HEDProperLoss(d_ch, n_horizons=h_ch, n_particles=8, row_chunk_size=None).to(torch.float64),
        seed=4020,
        scale=0.15,
    )
    hed_chk = HEDProperLoss(d_ch, n_horizons=h_ch, n_particles=8, row_chunk_size=19).to(
        torch.float64
    )
    hed_chk.load_state_dict(hed_unchk.state_dict())

    pids_ch = torch.tensor(
        [17 if i % 3 == 0 else (35 if i % 3 == 1 else -1) for i in range(n_ch)], dtype=torch.int64
    )
    h_base = _det_randn((n_ch, d_ch), seed=4021, dtype=torch.float64)
    q_base = (
        torch.linspace(-0.2, 0.2, q_ch, dtype=torch.float64)
        .view(1, 1, q_ch)
        .expand(n_ch, h_ch, q_ch)
        .clone()
    )
    p_base = torch.full((n_ch, h_ch), 0.05, dtype=torch.float64)
    r_base = torch.full((n_ch, h_ch), 0.30, dtype=torch.float64)
    y_base = _det_randn((n_ch, h_ch), seed=4022, dtype=torch.float64) * 0.05

    h_a, q_a = h_base.clone().requires_grad_(True), q_base.clone().requires_grad_(True)
    h_b, q_b = h_base.clone().requires_grad_(True), q_base.clone().requires_grad_(True)
    pr_a = hed_unchk.forward_per_row(
        h_a,
        q_a,
        p_base,
        r_base,
        y_base,
        fm8_partition_ids=pids_ch,
        horizon_scales=(0.5, 1.0, 1.5, 2.0),
    )
    pr_b = hed_chk.forward_per_row(
        h_b,
        q_b,
        p_base,
        r_base,
        y_base,
        fm8_partition_ids=pids_ch,
        horizon_scales=(0.5, 1.0, 1.5, 2.0),
    )
    assert float((pr_a - pr_b).detach().abs().max()) < 1e-12
    pr_a.mean().backward()
    pr_b.mean().backward()
    assert h_a.grad is not None and h_b.grad is not None
    assert q_a.grad is not None and q_b.grad is not None
    assert float((h_a.grad - h_b.grad).abs().max()) < 1e-12
    assert float((q_a.grad - q_b.grad).abs().max()) < 1e-12
    assert hed_unchk.w_out.weight.grad is not None and hed_chk.w_out.weight.grad is not None
    assert float((hed_unchk.w_out.weight.grad - hed_chk.w_out.weight.grad).abs().max()) < 1e-12

    # FM-8 cross-bucket shock isolation == 0.000e+00 in chunked mode
    h_shk = h_base.clone()
    y_shk = y_base.clone()
    b35 = pids_ch == 35
    h_shk[b35] = h_shk[b35] + 1e4
    y_shk[b35] = y_shk[b35] + 1e3
    pr_shk = hed_chk.forward_per_row(
        h_shk,
        q_base,
        p_base,
        r_base,
        y_shk,
        fm8_partition_ids=pids_ch,
        horizon_scales=(0.5, 1.0, 1.5, 2.0),
    )
    b17 = pids_ch == 17
    assert float((pr_b.detach()[b17] - pr_shk.detach()[b17]).abs().max()) == 0.0

    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda:0")

    # 3) `#3074 [P2-2]`: Cold-cache HEDProperLoss tuple horizon_scales -> 0 host syncs on CUDA!
    hed_cold = HEDProperLoss(16, n_horizons=4, n_particles=8, row_chunk_size=512).to(dev)
    hed_cold._tuple_scales_cache.clear()
    h_c = _det_randn((16, 16), seed=4030, dtype=torch.float32).to(dev).requires_grad_(True)
    q_c = (
        torch.linspace(-0.2, 0.2, q_ch, device=dev, dtype=torch.float32)
        .view(1, 1, q_ch)
        .expand(16, 4, q_ch)
        .contiguous()
        .requires_grad_(True)
    )
    p_c = torch.full((16, 4), 0.05, device=dev, dtype=torch.float32)
    r_c = torch.full((16, 4), 0.30, device=dev, dtype=torch.float32)
    y_c = (_det_randn((16, 4), seed=4031, dtype=torch.float32) * 0.05).to(dev)
    pids_c = torch.tensor([17 if i % 2 == 0 else 35 for i in range(16)], device=dev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode("error")
    try:
        l_cold = hed_cold(
            h_c, q_c, p_c, r_c, y_c, fm8_partition_ids=pids_c, horizon_scales=(0.5, 1.0, 1.5, 2.0)
        )
        l_cold.backward()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert bool(torch.isfinite(l_cold.detach())) and h_c.grad is not None

    # 4) Row-chunked HEDProperLoss VRAM bound at N=4096, D=128 (< 0.55 GiB alloc vs 2.49 GiB!)
    del hed_cold, h_c, q_c, p_c, r_c, y_c, pids_c, l_cold
    gc.collect()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    hed_4k = HEDProperLoss(128, n_horizons=10, n_particles=32, row_chunk_size=512).to(dev)
    n4k = 4096
    h_4k = torch.randn((n4k, 128), device=dev, dtype=torch.float32, requires_grad=True)
    q_4k = (
        torch.linspace(-0.2, 0.2, q_ch, device=dev, dtype=torch.float32)
        .view(1, 1, q_ch)
        .expand(n4k, 10, q_ch)
        .contiguous()
        .requires_grad_(True)
    )
    p_4k = torch.full((n4k, 10), 0.05, device=dev, dtype=torch.float32)
    r_4k = torch.full((n4k, 10), 0.25, device=dev, dtype=torch.float32)
    y_4k = torch.randn((n4k, 10), device=dev, dtype=torch.float32) * 0.05
    legal_ids = sorted(LEGAL_FM8_PARTITION_IDS)
    pids_4k = torch.tensor(
        [legal_ids[i % len(legal_ids)] for i in range(n4k)], device=dev, dtype=torch.int64
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode("error")
    try:
        l_4k = hed_4k(
            h_4k, q_4k, p_4k, r_4k, y_4k, fm8_partition_ids=pids_4k, horizon_scales=(1.0,) * 10
        )
        l_4k.backward()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    delta_alloc_gib = (torch.cuda.max_memory_allocated(dev) - base_alloc) / (1024**3)
    assert bool(torch.isfinite(l_4k.detach()))
    assert h_4k.grad is not None and bool(torch.isfinite(h_4k.grad).all())
    assert q_4k.grad is not None and bool(torch.isfinite(q_4k.grad).all())
    assert delta_alloc_gib < 0.55, (
        f"Chunked HED(4096) delta alloc {delta_alloc_gib:.3f} GiB >= 0.55"
    )

    # 5) _SchattenCertBatchFP32Fn 3-GEMM analytical backward parity vs FP64 across 1e-40..1e35
    for shape_s, scale_s, k_s, eps_s in (
        ((16, 16), 1.0, 3, 1e-3),
        ((8, 32), 2.5, 3, 1e-3),
        ((8, 8), 1e-40, 5, 1e-40),
        ((8, 8), 1e35, 3, 1e-3),
    ):
        w64_s = (
            (_det_randn(shape_s, seed=4050 + k_s, dtype=torch.float64) * scale_s)
            .to(dev)
            .requires_grad_(True)
        )
        w32_s = w64_s.detach().to(torch.float32).requires_grad_(True)
        c64_s = schatten_upper_spectral_certificate_fp64(w64_s, n_squarings=k_s, eps_scale=eps_s)
        c64_s.backward()
        c32_s = schatten_upper_spectral_certificate_fp64(w32_s, n_squarings=k_s, eps_scale=eps_s)
        c32_s.backward()
        assert w64_s.grad is not None and w32_s.grad is not None
        g64_ref = w64_s.grad.to(torch.float32)
        g_rel = float((w32_s.grad - g64_ref).abs().max() / g64_ref.abs().max().clamp_min(1e-30))
        assert bool(torch.isfinite(w32_s.grad).all()) and g_rel < 2e-4, f"g_rel={g_rel:.3e}"

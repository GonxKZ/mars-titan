"""Deterministic Hypothesis, `FP64` `gradcheck`, and Invariant Tests for Wave-3 Innovations.

Covers all 5 Wave-3 mathematical pillars in
`mars_titan.v15.tier_b.wave3_mathematical_innovations`:
  1. AST & clean-boot import purity (`0` bare `ast.Assert`, zero lint-suppression comments,
     zero type-suppression comments, `0` `complex*`, `0` import-time PyTorch precision knob
     mutations, works cleanly when ONLY `torch.backends.fp32_precision = 'ieee'` is set).
  2. `#1934` 9-knob PyTorch `2.14` `'ieee'` fail-closed runtime + mid-graph `.backward()` guard
     and forbidden dtype rejections (`bfloat16`, `float16`, `complex64`, `complex128`, `autocast`).
  3. Strict 5-family contract (`F1`..`F5` only; `ValueError` on `"F6"` or unknown family).
  4. `enabled=False => 0.000e+00` bit-identical `torch.equal` passthrough (`0` RNG advances) and
     `Single-Zero` step-0 output identity + strictly non-zero `dL/dW_out` across EVERY `nn.Module`
     block and `V15Wave3ArchitectureSuite` (`F1`..`F5`).
  5. `torch.autograd.gradcheck` in `FP64` across EVERY differentiable Wave-3 block.
  6. `FM-8 = 0.000e+00` 128-bucket cross-partition shock isolation, `PAD = -1` zero neutralization,
     and fail-closed rejection of `< -1`, `>= 128`, non-canonical Chimera `19`/`33`, and malformed
     dtypes/shapes under `ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True)`.
  7. `EraTag == -1` (`MISSING_ERA`) `0.000e+00` forward & backward leak immunity under `NaN`/`1e35`
     poison across `NIPEEraEncoder`, `HWtSSADenoiser`, `CATTabMEncoder`, `HSRNorm`,
     `DualTRIEWoodburyEstimator`, and `V15Wave3ArchitectureSuite`.
  8. Exact mathematical theorems across all 24 Wave-3 classes & primitives via deterministic
     `@given` (`@settings(derandomize=True, database=None, deadline=None)`) property tests.
"""

from __future__ import annotations

import ast
import io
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
from torch.nn import functional as F

from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.ops.blackwell_async_concurrency import (
    StrictFP32ViolationError,
    _iter_fp32_precision_nodes,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.v15.tier_b import wave3_mathematical_innovations as w3
from mars_titan.v15.tier_b.wave3_mathematical_innovations import (
    CANONICAL_FIVE_FAMILIES,
    LEGAL_FM8_PARTITION_IDS,
    BMDCRoPE,
    CATTabMEncoder,
    CBEAGAbstentionHead,
    CHHolonicRealHermitian,
    CIKNEKernelNashLeague,
    CKSMoERouter,
    ConicGLU,
    DualTRIEWoodburyEstimator,
    GWFIACrossAttention,
    HSRNorm,
    HWtSSADenoiser,
    ISOmHCResidual,
    KMFPRContractiveLoop,
    MPMuonStep,
    NIPEEraEncoder,
    NSSPGRegenerator,
    OPTILOTORouter,
    PHDMTTTMemory,
    PSDiffMAC,
    SACDCAGate,
    SDHuberMAC,
    STPeriNorm,
    TCLOOGRPOAdvantage,
    TPeRankLoss,
    V15Wave3ArchitectureSuite,
    V15Wave3Config,
    assert_wave3_canonical_family,
    assert_wave3_strict_ieee_fp32,
    f2_pairwise_so2_retract_residual,
    strict_device_check,
    validate_era_tags_with_fault_mask,
    validate_era_tags_zero_sync,
    validate_fm8_128_with_fault_mask,
    validate_fm8_128_zero_sync,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROD_FILE = REPO_ROOT / "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py"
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


def _det_randn(shape: tuple[int, ...], *, seed: int, dtype: torch.dtype = torch.float64) -> Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randn(shape, generator=gen, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. AST Hygiene, Clean-Boot Import Purity & `#1934` 9-Knob Policy Enforcement
# ---------------------------------------------------------------------------


def test_ast_zero_bare_assert_zero_noqa_zero_type_ignore_zero_complex_and_cusolver() -> None:
    prod_src = PROD_FILE.read_text(encoding="utf-8")
    test_src = TEST_FILE.read_text(encoding="utf-8")

    noqa_tag = "no" + "qa"
    type_ign_tag = "type:" + " ignore"
    for label, src in (("prod", prod_src), ("test", test_src)):
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                low = tok.string.lower()
                assert noqa_tag not in low, f"{label} contains forbidden noqa comment: {tok.string}"
                assert type_ign_tag not in low, (
                    f"{label} contains forbidden type-ignore comment: {tok.string}"
                )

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
        "import mars_titan.v15.tier_b.wave3_mathematical_innovations as w3\n"
        "after = snap()\n"
        "assert before == after, f'Import mutated knobs: {before} -> {after}'\n"
        "# Now set ONLY root torch.backends.fp32_precision = 'ieee' and run full suite!\n"
        "torch.backends.fp32_precision = 'ieee'\n"
        "suite = w3.V15Wave3ArchitectureSuite('F1', d_model=8)\n"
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
    block = ConicGLU(8)
    for bad_dt in (torch.float16, torch.bfloat16, torch.complex64, torch.complex128):
        bad_x = torch.ones((2, 8), dtype=bad_dt)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            block(bad_x)

    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        assert_wave3_strict_ieee_fp32("not_a_tensor")  # type_err check without ignore

    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        block(torch.ones((2, 8), dtype=torch.int64))

    # Corrupted module parameter / buffer detection
    bad_mod = STPeriNorm(8)
    bad_mod.register_buffer("bad_buf", torch.ones((2,), dtype=torch.float16))
    with pytest.raises(
        TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\): buffer 'bad_buf'"
    ):
        assert_wave3_strict_ieee_fp32(module=bad_mod)

    bad_param_mod = STPeriNorm(8)
    bad_param_mod.w_out.weight = nn.Parameter(bad_param_mod.w_out.weight.to(dtype=torch.bfloat16))
    with pytest.raises(
        TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\): parameter 'w_out\.weight'"
    ):
        assert_wave3_strict_ieee_fp32(module=bad_param_mod)

    # CPU autocast rejected fail-closed
    x_ok = torch.randn((2, 8), dtype=torch.float32)
    with (
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"),
    ):
        block(x_ok)

    # Default dtype sub-FP32 rejected fail-closed
    try:
        torch.set_default_dtype(torch.bfloat16)
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            block(x_ok)
    finally:
        _reset_ieee_knobs()

    # All 9 PyTorch 2.14 fp32_precision knobs rejected when flipped to 'tf32'
    for _label, node in _iter_fp32_precision_nodes():
        if node is None:
            continue
        try:
            node.fp32_precision = "tf32"
            with pytest.raises(
                StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
            ):
                block(x_ok)
        finally:
            _reset_ieee_knobs()

    # Mid-graph flip to 'tf32' after forward MUST fail closed inside .backward()!
    x_grad = torch.randn((3, 8), dtype=torch.float32, requires_grad=True)
    y_grad = block(x_grad)
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            y_grad.sum().backward()
    finally:
        _reset_ieee_knobs()


# ---------------------------------------------------------------------------
# 2. Strict 5-Family Contract, Opt-In `enabled=False`, & `Single-Zero` Step-0 Identity
# ---------------------------------------------------------------------------


def test_strict_five_family_contract_rejects_f6_and_invalid_configs() -> None:
    for fam in CANONICAL_FIVE_FAMILIES:
        assert assert_wave3_canonical_family(fam) == fam

    for illegal_fam in ("F6", "F0", "F7", "OMNI", "", "f1"):
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            assert_wave3_canonical_family(illegal_fam)
        with pytest.raises(ValueError, match="INVALID_CANONICAL_FAMILY"):
            V15Wave3ArchitectureSuite(illegal_fam, d_model=8)

    with pytest.raises(TypeError, match="family_id must be a str"):
        assert_wave3_canonical_family(5)  # runtime type validation

    with pytest.raises(ValueError, match="F2 requires even d_model >= 6"):
        V15Wave3ArchitectureSuite("F2", d_model=5)

    with pytest.raises(TypeError, match="config must be V15Wave3Config or None"):
        V15Wave3ArchitectureSuite("F1", d_model=8, config={"bad": 1})  # runtime type check

    with pytest.raises(ValueError, match="top_k=4 must be < n_experts=4"):
        V15Wave3Config(d_model=8, n_experts=4, top_k=4)

    with pytest.raises(TypeError, match="enabled must be a strict bool"):
        V15Wave3Config(d_model=8, enabled=1)  # runtime bool check


def _build_all_blocks_for_identity(d: int = 8) -> list[tuple[str, Callable[..., nn.Module]]]:
    return [
        ("HSRNorm_b1", lambda en: HSRNorm(d, block_size=1, enabled=en)),
        ("HSRNorm_b2", lambda en: HSRNorm(d, block_size=2, enabled=en)),
        ("STPeriNorm", lambda en: STPeriNorm(d, enabled=en)),
        ("ConicGLU", lambda en: ConicGLU(d, d_ff=12, enabled=en)),
        ("CKSMoERouter", lambda en: CKSMoERouter(d, n_experts=4, top_k=2, enabled=en)),
        ("ISOmHCResidual_s4", lambda en: ISOmHCResidual(d, n_streams=4, enabled=en)),
        (
            "ISOmHCResidual_s3",
            lambda en: ISOmHCResidual(d, n_streams=3, learnable_rho=True, rho_init=0.9, enabled=en),
        ),
        ("KMFPR_km", lambda en: KMFPRContractiveLoop(d, n_steps=2, mode="km_fpr", enabled=en)),
        ("KMFPR_csc", lambda en: KMFPRContractiveLoop(d, n_steps=2, mode="csc_loop", enabled=en)),
        ("PHDMTTTMemory", lambda en: PHDMTTTMemory(d, n_heads=2, enabled=en)),
        ("SDHuberMAC", lambda en: SDHuberMAC(d, enabled=en)),
        ("PSDiffMAC", lambda en: PSDiffMAC(d, n_heads=2, enabled=en)),
        ("CHHolonicRealHermitian", lambda en: CHHolonicRealHermitian(d, enabled=en)),
        ("SACDCAGate", lambda en: SACDCAGate(d, enabled=en)),
        ("OPTILOTORouter", lambda en: OPTILOTORouter(d, n_tools=4, enabled=en)),
        ("GWFIACrossAttention", lambda en: GWFIACrossAttention(d, n_factors=3, enabled=en)),
        ("NIPEEraEncoder", lambda en: NIPEEraEncoder(d, latent_rank=4, enabled=en)),
        ("BMDCRoPE", lambda en: BMDCRoPE(d, enabled=en)),
        ("HWtSSADenoiser", lambda en: HWtSSADenoiser(d, enabled=en)),
        ("CATTabMEncoder", lambda en: CATTabMEncoder(d, n_harmonics=3, n_members=3, enabled=en)),
        (
            "CBEAGAbstentionHead",
            lambda en: CBEAGAbstentionHead(d, n_members=3, n_atoms=6, enabled=en),
        ),
        ("TPeRankLoss", lambda en: TPeRankLoss(d, enabled=en)),
        ("TCLOOGRPOAdvantage", lambda en: TCLOOGRPOAdvantage(d, enabled=en)),
        ("NSSPGRegenerator", lambda en: NSSPGRegenerator(d, enabled=en)),
        ("CIKNEKernelNashLeague", lambda en: CIKNEKernelNashLeague(d, n_agents=3, enabled=en)),
        ("DualTRIEWoodburyEstimator", lambda en: DualTRIEWoodburyEstimator(d, enabled=en)),
        ("MPMuonStep", lambda en: MPMuonStep(d, enabled=en)),
        ("Suite_F1", lambda en: V15Wave3ArchitectureSuite("F1", d_model=d, enabled=en)),
        ("Suite_F2", lambda en: V15Wave3ArchitectureSuite("F2", d_model=d, enabled=en)),
        ("Suite_F3", lambda en: V15Wave3ArchitectureSuite("F3", d_model=d, enabled=en)),
        ("Suite_F4", lambda en: V15Wave3ArchitectureSuite("F4", d_model=d, enabled=en)),
        ("Suite_F5", lambda en: V15Wave3ArchitectureSuite("F5", d_model=d, enabled=en)),
    ]


def test_every_block_and_suite_enabled_false_passthrough_and_single_zero_live_grad() -> None:
    d_dim = 8
    x_base = _det_randn((6, d_dim), seed=901, dtype=torch.float32) + 0.35
    weights_loss = _det_randn((6, d_dim), seed=902, dtype=torch.float32)

    for name, factory in _build_all_blocks_for_identity(d_dim):
        # 1. enabled=False => bit-identical torch.equal passthrough & 0 RNG advances
        mod_off = factory(False)
        x_in = x_base.clone().requires_grad_(True)
        rng_before = torch.get_rng_state()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_off:
            y_off = mod_off(x_in)
        rng_after = torch.get_rng_state()
        assert guard_off.clean and guard_off.total_syncs == 0, f"{name} off triggered sync"
        assert torch.equal(y_off, x_in), f"{name} enabled=False failed torch.equal passthrough"
        assert torch.equal(rng_before, rng_after), f"{name} enabled=False mutated RNG state"

        # 2. enabled=True (Single-Zero) => step-0 delta == 0.000e+00 & live non-zero dL/dW_out
        mod_on = factory(True)
        x_on = x_base.clone().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_on:
            y_on = mod_on(x_on)
            loss = (y_on * weights_loss).sum()
            loss.backward()
        assert guard_on.clean and guard_on.total_syncs == 0, f"{name} on triggered sync/cuSOLVER"
        assert torch.equal(y_on.detach(), x_base), (
            f"{name} Single-Zero step-0 drifted: max_diff={float((y_on - x_base).abs().max())}"
        )
        w_out = getattr(mod_on, "w_out", None)
        assert isinstance(w_out, nn.Linear) and w_out.weight.grad is not None
        grad_norm = float(w_out.weight.grad.detach().abs().sum())
        assert grad_norm > 1e-7, f"{name} Single-Zero FM-5 deadlock: dL/dW_out={grad_norm}"
        assert x_on.grad is not None and torch.allclose(
            x_on.grad, weights_loss, rtol=1e-6, atol=1e-6
        )


def test_suite_3d_sequence_and_post_step1_f2_phase_norm_preservation() -> None:
    cfg = V15Wave3Config(d_model=8, n_heads=2, n_experts=4, top_k=2, n_tools=4, loop_steps=2)
    for fam in CANONICAL_FIVE_FAMILIES:
        suite = V15Wave3ArchitectureSuite(fam, d_model=8, config=cfg)
        x3 = _det_randn((2, 4, 8), seed=910, dtype=torch.float32).requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g3:
            y3 = suite(x3)
            (y3 * 0.7).sum().backward()
        assert g3.clean
        assert torch.equal(y3.detach(), x3.detach())

    # After 1 gradient step on F2, pairwise SO(2) radii remain invariant to 1e-13 (FP64)
    suite_f2 = V15Wave3ArchitectureSuite("F2", d_model=8, config=cfg).to(dtype=torch.float64)
    z0 = _det_randn((5, 8), seed=915, dtype=torch.float64)
    # Normalize each 2D pair of z0 to distinct radii [1.0, 2.0, 0.5, 1.5]
    radii_target = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)
    zp = z0.reshape(5, 4, 2)
    zp = (zp / torch.sqrt((zp * zp).sum(dim=-1, keepdim=True))) * radii_target.unsqueeze(-1)
    z_in = zp.reshape(5, 8).requires_grad_(True)

    loss0 = (suite_f2(z_in) * _det_randn((5, 8), seed=916)).sum()
    loss0.backward()
    with torch.no_grad():
        for param in suite_f2.parameters():
            if param.grad is not None:
                param.add_(-0.05 * param.grad)
    pids = torch.tensor([17, 17, 35, 35, -1], dtype=torch.long)
    z_out = suite_f2(z_in.detach(), fm8_partition_ids=pids).detach()
    assert float((z_out[:4] - z_in.detach()[:4]).abs().max()) > 1e-4
    assert float(z_out[4].abs().max()) == 0.0
    out_radii = torch.sqrt((z_out[:4].reshape(4, 4, 2) ** 2).sum(dim=-1))
    assert float((out_radii - radii_target).abs().max()) < 1e-13


# ---------------------------------------------------------------------------
# 3. `FP64` `torch.autograd.gradcheck` Across EVERY Differentiable Wave-3 Block
# ---------------------------------------------------------------------------


def _perturb_w_out(mod: nn.Module, seed: int = 777) -> nn.Module:
    """Set non-zero `w_out` in FP64 so gradcheck verifies full inner + outer Jacobian chains."""
    mod64 = mod.to(dtype=torch.float64)
    mod64.eval()
    with torch.no_grad():
        for idx, (name, p) in enumerate(mod64.named_parameters()):
            if "w_out" in name:
                p.copy_(0.25 * _det_randn(tuple(p.shape), seed=seed + idx, dtype=torch.float64))
    return mod64


def test_fp64_gradcheck_pillar1_and_pillar2_blocks() -> None:
    d = 6
    x = (_det_randn((4, d), seed=1001, dtype=torch.float64) * 0.6 + 0.2).requires_grad_(True)

    # HSRNorm (b=1 & b=2 with EraTag)
    hsr1 = _perturb_w_out(HSRNorm(d, block_size=1), seed=10)
    assert torch.autograd.gradcheck(lambda t: hsr1(t), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)
    tags2 = torch.tensor([[1, 0, -1], [1, 1, 0], [0, 1, 1], [1, -1, 1]], dtype=torch.long)
    hsr2 = _perturb_w_out(HSRNorm(d, block_size=2), seed=11)
    assert torch.autograd.gradcheck(
        lambda t: hsr2.normalize(t, era_tags=tags2), (x,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    # STPeriNorm & ConicGLU
    stp = _perturb_w_out(STPeriNorm(d), seed=12)
    assert torch.autograd.gradcheck(
        lambda t, r: F.linear(
            t * (F.softplus(r) * torch.rsqrt(F.softplus(r) ** 2 + (t * t).mean(-1, keepdim=True))),
            stp.w_out.weight,
        ),
        (x, stp.raw_rho.clone().detach().requires_grad_(True)),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(lambda t: stp(t), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)

    cglu = _perturb_w_out(ConicGLU(d, d_ff=8), seed=13)
    assert torch.autograd.gradcheck(lambda t: cglu(t), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # CKSMoERouter (away from exact ties)
    cks = _perturb_w_out(CKSMoERouter(d, n_experts=4, top_k=2), seed=14)
    scores_distinct = torch.tensor(
        [[1.4, 0.7, -0.2, -0.9], [0.9, -0.4, 1.5, -1.1], [-0.8, -1.2, -0.6, -1.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(
        lambda s: cks.cks_probabilities_from_scores(s)[0],
        (scores_distinct,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(lambda t: cks(t), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # ISOmHCResidual (S=4 Rodrigues & S=3 Schulz-Cayley)
    iso4 = _perturb_w_out(ISOmHCResidual(d, n_streams=4), seed=15)
    assert torch.autograd.gradcheck(lambda t: iso4(t), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)
    iso3 = _perturb_w_out(
        ISOmHCResidual(d, n_streams=3, learnable_rho=True, rho_init=0.85), seed=16
    )
    s3_in = _det_randn((2, 3, d), seed=1002, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: iso3(t), (s3_in,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # KMFPRContractiveLoop (km_fpr & csc_loop, plus odd d=5 csc_loop)
    pids = torch.tensor([17, 17, 35, 35], dtype=torch.long)
    km = _perturb_w_out(KMFPRContractiveLoop(d, n_steps=2, mode="km_fpr"), seed=17)
    assert torch.autograd.gradcheck(
        lambda t: km(t, fm8_partition_ids=pids), (x,), eps=1e-6, atol=1e-6, rtol=1e-4
    )
    csc = _perturb_w_out(KMFPRContractiveLoop(5, n_steps=2, mode="csc_loop"), seed=18)
    x_odd = _det_randn((3, 5), seed=1003, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: csc(t), (x_odd,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # PHDMTTTMemory (3D sequence, both smooth_huber & exact_huber away from kink)
    phdm = _perturb_w_out(PHDMTTTMemory(d, n_heads=2, prox_mode="smooth_huber"), seed=19)
    x_seq = (_det_randn((2, 3, d), seed=1004, dtype=torch.float64) * 0.5).requires_grad_(True)
    dt_seq = torch.tensor([[1.0, 3.0, 1.0], [2.0, 1.0, 5.0]], dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda t: phdm(t, delta_t=dt_seq), (x_seq,), eps=1e-6, atol=1e-6, rtol=1e-4
    )
    phdm_ex = _perturb_w_out(
        PHDMTTTMemory(d, n_heads=2, huber_delta=0.2, prox_mode="exact_huber"), seed=20
    )
    x_big = (_det_randn((2, 2, d), seed=1005, dtype=torch.float64) * 4.0).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: phdm_ex(t), (x_big,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # SDHuberMAC, PSDiffMAC, CHHolonicRealHermitian, SACDCAGate, OPTILOTORouter, GWFIACrossAttention
    sdh = _perturb_w_out(SDHuberMAC(d), seed=21)
    v_tar = (_det_randn((4, d), seed=1006, dtype=torch.float64) * 3.0).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t, v: sdh(t) + sdh.huber_gradient_bounded(t, t, v),
        (x, v_tar),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    psd = _perturb_w_out(PSDiffMAC(d, n_heads=2), seed=22)
    assert torch.autograd.gradcheck(
        lambda t: psd(t, fm8_partition_ids=pids), (x,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    chh = _perturb_w_out(CHHolonicRealHermitian(d), seed=23)
    assert torch.autograd.gradcheck(
        lambda t: chh(t, fm8_partition_ids=pids), (x,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    sac = _perturb_w_out(SACDCAGate(d), seed=24)
    assert torch.autograd.gradcheck(lambda t: sac(t), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)

    opti = _perturb_w_out(OPTILOTORouter(d, n_tools=3), seed=25)
    sig_m = _det_randn((4, 3), seed=1007, dtype=torch.float64).requires_grad_(True)
    y_m = _det_randn((4,), seed=1008, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda s, y: opti.compute_opti_loto_credits(s, y, fm8_partition_ids=pids),
        (sig_m, y_m),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda t: opti(t, fm8_partition_ids=pids), (x,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    gwf = _perturb_w_out(GWFIACrossAttention(d, n_factors=3, n_modalities=4), seed=26)
    e_mod = torch.tensor(
        [[1, 0, -1, 1], [1, 1, 0, 0], [0, 1, 1, -1], [1, 1, 1, 1]], dtype=torch.long
    )
    assert torch.autograd.gradcheck(
        lambda t: gwf(t, fm8_partition_ids=pids, era_tags=e_mod),
        (x,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )


def test_fp64_gradcheck_pillar3_pillar4_and_all_5_family_suites() -> None:
    d = 6
    pids = torch.tensor([17, 17, 35, 35], dtype=torch.long)
    x = (_det_randn((4, d), seed=2001, dtype=torch.float64) * 0.7 + 0.15).requires_grad_(True)
    tags = torch.tensor(
        [[1, 0, -1, 1, 0, 1], [1, 1, 0, 1, -1, 1], [0, 1, 1, 0, 1, -1], [1, 1, 1, 1, 0, 0]],
        dtype=torch.long,
    )

    # NIPEEraEncoder
    nipe = _perturb_w_out(NIPEEraEncoder(d, latent_rank=3), seed=31)
    ages = torch.full((4, d), 2.5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, a: nipe(t, era_tags=tags, ages=a), (x, ages), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    # BMDCRoPE
    rope = _perturb_w_out(BMDCRoPE(8, n_scales=2), seed=32)
    x8 = (_det_randn((2, 3, 8), seed=2002, dtype=torch.float64) * 0.5).requires_grad_(True)
    ts_ns = torch.tensor(
        [
            [0, 86_400_000_000_000, 345_600_000_000_000],
            [100, 259_200_000_000_100, 604_800_000_000_100],
        ],
        dtype=torch.int64,
    )
    assert torch.autograd.gradcheck(
        lambda t: rope(t, timestamps_ns=ts_ns), (x8,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    # HWtSSADenoiser (with distinct coordinates so median gather indices are strictly interior)
    hw = _perturb_w_out(HWtSSADenoiser(4, weiszfeld_iters=2), seed=33)
    x_distinct = torch.tensor(
        [
            [-1.3, 0.2, 1.7, -0.5],
            [-0.4, 1.1, -0.8, 0.9],
            [0.7, -0.9, 0.3, -1.4],
            [1.6, -1.8, -1.5, 1.8],
            [0.1, 1.9, -0.2, 0.2],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(lambda t: hw(t), (x_distinct,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # CATTabMEncoder & CBEAGAbstentionHead
    cat = _perturb_w_out(CATTabMEncoder(d, n_harmonics=2, d_emb=2, n_members=3), seed=34)
    assert torch.autograd.gradcheck(
        lambda t: cat(t, era_tags=tags), (x,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    cbe = _perturb_w_out(CBEAGAbstentionHead(d, n_members=3, n_atoms=5), seed=35)
    y_obs = torch.tensor([-1.75, 0.13, 0.89, 2.11], dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda t: cbe(t).sum() + cbe.evaluate_distributions(t, target_y=y_obs)["cb_loss"],
        (x,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # TPeRankLoss, TCLOOGRPOAdvantage, NSSPGRegenerator
    tpe = _perturb_w_out(TPeRankLoss(d, ns_iters=2), seed=36)
    assert torch.autograd.gradcheck(
        lambda t: (
            tpe(t, fm8_partition_ids=pids).sum() + tpe.barrier_loss(t, fm8_partition_ids=pids)
        ),
        (x,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    tcl = _perturb_w_out(TCLOOGRPOAdvantage(d), seed=37)
    rew = (_det_randn((4, 4, 3), seed=2003, dtype=torch.float64) * 0.4).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda r: tcl.compute_advantages(r, fm8_partition_ids=pids)[0],
        (rew,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda t: tcl(t, fm8_partition_ids=pids), (x,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    nss = _perturb_w_out(NSSPGRegenerator(4), seed=38)
    a_cov = _det_randn((4, 4), seed=2004, dtype=torch.float64)
    sig_in = (
        a_cov @ a_cov.transpose(0, 1) + 0.1 * torch.eye(4, dtype=torch.float64)
    ).requires_grad_(True)
    w_in = _det_randn((3, 4), seed=2005, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda s, w: nss.null_space_projector(s).sum() + nss.parseval_retract_weight(w).sum(),
        (sig_in, w_in),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # CIKNEKernelNashLeague (interior Nash solution on 3-cycle)
    cik = _perturb_w_out(CIKNEKernelNashLeague(4, n_agents=3, tau_init=0.35), seed=39)
    payoff_3 = torch.tensor(
        [[0.0, 0.30, -0.50], [-0.30, 0.0, 0.30], [0.50, -0.30, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    ker_3 = torch.tensor(
        [[1.0, 0.15, 0.10], [0.15, 1.0, 0.20], [0.10, 0.20, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    tau_p = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda p_m, k_m, t_v: cik.solve_equilibrium(p_m, k_m, tau_override=t_v)[0],
        (payoff_3, ker_3, tau_p),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # DualTRIEWoodburyEstimator & MPMuonStep
    dtrie = _perturb_w_out(DualTRIEWoodburyEstimator(4, tyler_iters=4, schulz_iters=12), seed=40)
    z_pan = (_det_randn((3, 5), seed=2006, dtype=torch.float64) + 0.2).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda z: dtrie.estimate_tyler_scatter(z)[1],
        (z_pan,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    x4 = (_det_randn((4, 4), seed=2007, dtype=torch.float64) + 0.25).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: dtrie(t, fm8_partition_ids=pids), (x4,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    mpm = _perturb_w_out(MPMuonStep(4, ns_iters=4, bh_stages=1, cautious=False), seed=41)
    g_mat = (_det_randn((3, 4), seed=2008, dtype=torch.float64) * 0.5 + 0.1).requires_grad_(True)
    m_mat = (_det_randn((3, 4), seed=2009, dtype=torch.float64) * 0.3).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda g, m: mpm.compute_update(g, m)[0],
        (g_mat, m_mat),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # Top-level V15Wave3ArchitectureSuite across F1..F5 (using distinct inputs for median safety)
    cfg6 = V15Wave3Config(
        d_model=6,
        n_heads=2,
        n_streams=3,
        n_experts=3,
        top_k=1,
        n_tools=3,
        n_factors=2,
        latent_rank=2,
        loop_steps=1,
    )
    x_suite = torch.tensor(
        [
            [-1.4, 0.3, 1.5, -0.7, 0.9, -1.1],
            [-0.5, 1.2, -0.9, 1.1, -0.3, 0.6],
            [0.8, -1.1, 0.4, -1.5, 1.4, -0.2],
            [1.7, -1.9, -1.6, 1.8, -1.2, 1.5],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    for fam_idx, fam in enumerate(CANONICAL_FIVE_FAMILIES):
        suite = _perturb_w_out(
            V15Wave3ArchitectureSuite(fam, d_model=6, config=cfg6), seed=500 + 20 * fam_idx
        )
        assert torch.autograd.gradcheck(
            lambda t, s=suite: s(t, fm8_partition_ids=pids),
            (x_suite,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-3,
        ), f"gradcheck failed on V15Wave3ArchitectureSuite({fam})"


# ---------------------------------------------------------------------------
# 4. `FM-8 = 0.000e+00` Isolation, Chimera Rejection & `EraTag = -1` Poison Immunity
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=25)
@given(
    bad_code=st.integers(min_value=-300, max_value=300).filter(
        lambda c: c != -1 and c not in LEGAL_FM8_PARTITION_IDS
    ),
    slot=st.integers(min_value=0, max_value=5),
)
def test_property_fm8_validator_rejects_every_non_canonical_and_out_of_range_code_zero_sync(
    bad_code: int, slot: int
) -> None:
    pids = torch.tensor([17, 18, 22, 35, 52, -1], dtype=torch.int64)
    pids[slot] = int(bad_code)
    with (
        ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard,
        pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"),
    ):
        validate_fm8_128_zero_sync(pids, 6, torch.device("cpu"))
    assert guard.clean and guard.total_syncs == 0


def test_fm8_validator_explicit_chimera_19_33_and_malformed_type_shape_errors() -> None:
    for chimera in (19, 33, -2, 0, 16, 128, 255):
        bad = torch.tensor([17, chimera, 35, -1], dtype=torch.long)
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            validate_fm8_128_zero_sync(bad, 4, torch.device("cpu"))

    with pytest.raises(TypeError, match="fm8_partition_ids must be a signed integer torch.Tensor"):
        validate_fm8_128_zero_sync([17, 17], 2, torch.device("cpu"))  # runtime list rejection

    for bad_dt in (torch.float32, torch.float64, torch.bool, torch.uint8):
        t_bad = torch.ones((4,), dtype=bad_dt)
        with pytest.raises(TypeError, match="signed integer dtype"):
            validate_fm8_128_zero_sync(t_bad, 4, torch.device("cpu"))

    with pytest.raises(ValueError, match=r"1D with shape \(4,\)"):
        validate_fm8_128_zero_sync(torch.full((2, 2), 17, dtype=torch.long), 4, torch.device("cpu"))
    with pytest.raises(ValueError, match=r"1D with shape \(4,\)"):
        validate_fm8_128_zero_sync(torch.full((3,), 17, dtype=torch.long), 4, torch.device("cpu"))

    vp0, ps0 = validate_fm8_128_zero_sync(
        torch.zeros((0,), dtype=torch.long), 0, torch.device("cpu")
    )
    assert vp0.numel() == 0 and ps0.numel() == 0


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(shock_scale=st.floats(min_value=1e3, max_value=1e8, allow_nan=False, allow_infinity=False))
def test_property_fm8_zero_cross_partition_bleed_and_pad_neutralization_all_organs(
    shock_scale: float,
) -> None:
    d = 8
    # Rows 0..2: US_EQ (17), Rows 3..5: CN_A (35), Rows 6..7: PAD (-1)
    pids = torch.tensor([17, 17, 17, 35, 35, 35, -1, -1], dtype=torch.int64)
    x_a = _det_randn((8, d), seed=3001, dtype=torch.float64)
    x_b = x_a.clone()
    x_b[3:6] = x_b[3:6] + shock_scale
    x_b[6:8] = float("nan")  # PAD=-1 rows poisoned with NaN must neutralize to 0.000e+00!

    cross_modules: list[nn.Module] = [
        _perturb_w_out(GWFIACrossAttention(d, n_factors=3), seed=61),
        _perturb_w_out(OPTILOTORouter(d, n_tools=4), seed=62),
        _perturb_w_out(TPeRankLoss(d), seed=63),
        _perturb_w_out(DualTRIEWoodburyEstimator(d, tyler_iters=4), seed=64),
        _perturb_w_out(PSDiffMAC(d, n_heads=2), seed=65),
        _perturb_w_out(CKSMoERouter(d, n_experts=4, top_k=2), seed=66),
        _perturb_w_out(KMFPRContractiveLoop(d, mode="km_fpr"), seed=67),
        _perturb_w_out(CHHolonicRealHermitian(d), seed=68),
        _perturb_w_out(HWtSSADenoiser(d), seed=69),
    ]
    cfg = V15Wave3Config(d_model=d, n_heads=2, n_experts=4, top_k=2, n_tools=4, loop_steps=1)
    for fam_i, fam in enumerate(CANONICAL_FIVE_FAMILIES):
        cross_modules.append(
            _perturb_w_out(V15Wave3ArchitectureSuite(fam, d_model=d, config=cfg), seed=80 + fam_i)
        )

    for mod in cross_modules:
        xa = x_a.clone().requires_grad_(True)
        xb = x_b.clone().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            ya = mod(xa, fm8_partition_ids=pids)
            yb = mod(xb, fm8_partition_ids=pids)
            ya[:3].sum().backward()
            yb[:3].sum().backward()
        assert guard.clean
        assert torch.equal(ya[:3].detach(), yb[:3].detach()), (
            f"{type(mod).__name__} leaked FM-8 forward diff={float((ya[:3] - yb[:3]).abs().max())}"
        )
        assert float(ya[6:8].detach().abs().max()) == 0.0
        assert float(yb[6:8].detach().abs().max()) == 0.0
        assert xa.grad is not None and xb.grad is not None
        assert torch.equal(xa.grad[:3], xb.grad[:3])
        assert float(xa.grad[3:].abs().max()) == 0.0
        assert float(xb.grad[3:].abs().max()) == 0.0

    # Also test TCLOOGRPOAdvantage & OPTILOTORouter cross-partition isolation
    tcl = TCLOOGRPOAdvantage(d).to(dtype=torch.float64)
    ra = _det_randn((8, 4, 5), seed=3002, dtype=torch.float64)
    rb = ra.clone()
    rb[3:6] = rb[3:6] + shock_scale
    rb[6:8] = 1e30
    adv_a, _ = tcl.compute_advantages(ra.requires_grad_(True), fm8_partition_ids=pids)
    adv_b, _ = tcl.compute_advantages(rb.requires_grad_(True), fm8_partition_ids=pids)
    assert torch.equal(adv_a[:3].detach(), adv_b[:3].detach())
    assert float(adv_b[6:8].detach().abs().max()) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(poison_exp=st.integers(min_value=10, max_value=35))
def test_property_eratag_minus_one_nan_and_1e35_poison_immunity(poison_exp: int) -> None:
    d = 8
    poison_mag = 10.0 ** float(poison_exp)
    tags = torch.tensor(
        [
            [1, 0, -1, 1, -1, 0, 1, -1],
            [1, 1, 0, -1, 1, 1, -1, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1],  # All-absent row!
            [0, 1, 1, 0, 1, -1, 1, 1],
        ],
        dtype=torch.long,
    )
    x_clean = _det_randn((4, d), seed=4001, dtype=torch.float64)
    x_clean = torch.where(tags >= 0, x_clean, torch.zeros_like(x_clean))
    x_poison = x_clean.clone()
    x_poison[0, 2] = float("nan")
    x_poison[0, 4] = poison_mag
    x_poison[0, 7] = -poison_mag
    x_poison[1, 3] = float("inf")
    x_poison[1, 6] = float("-inf")
    x_poison[2, :] = float("nan")
    x_poison[3, 5] = poison_mag

    era_modules: list[nn.Module] = [
        _perturb_w_out(NIPEEraEncoder(d, latent_rank=4), seed=71),
        _perturb_w_out(HWtSSADenoiser(d), seed=72),
        _perturb_w_out(CATTabMEncoder(d, n_harmonics=3, n_members=3), seed=73),
        _perturb_w_out(HSRNorm(d, block_size=1), seed=74),
        _perturb_w_out(DualTRIEWoodburyEstimator(d, tyler_iters=4), seed=75),
        _perturb_w_out(
            V15Wave3ArchitectureSuite(
                "F5",
                d_model=d,
                config=V15Wave3Config(
                    d_model=d, n_heads=2, n_experts=4, top_k=2, n_tools=4, loop_steps=1
                ),
            ),
            seed=76,
        ),
    ]

    for mod in era_modules:
        xc = x_clean.clone().requires_grad_(True)
        xp = x_poison.clone().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            yc = mod(xc, era_tags=tags)
            yp = mod(xp, era_tags=tags)
            yc.sum().backward()
            yp.sum().backward()
        assert guard.clean
        assert bool(torch.isfinite(yp).all()), f"{type(mod).__name__} produced non-finite output"
        assert torch.equal(yc.detach(), yp.detach()), (
            f"{type(mod).__name__} leaked EraTag=-1 poison: diff={float((yc - yp).abs().max())}"
        )
        assert xc.grad is not None and xp.grad is not None
        assert bool(torch.isfinite(xp.grad).all()), (
            f"{type(mod).__name__} non-finite grad on poison"
        )
        absent_grad = float(xp.grad[tags == -1].abs().max())
        assert absent_grad == 0.0, f"{type(mod).__name__} non-zero grad on EraTag=-1: {absent_grad}"

    # EraTag validator error branches
    with pytest.raises(TypeError, match="era_tags must be a signed integer torch.Tensor"):
        validate_era_tags_zero_sync([[1, 0]], (1, 2), torch.device("cpu"))  # runtime list check
    with pytest.raises(TypeError, match="signed integer dtype"):
        validate_era_tags_zero_sync(
            torch.ones((2, 2), dtype=torch.float32), (2, 2), torch.device("cpu")
        )
    with pytest.raises(ValueError, match=r"must have shape \(2, 3\)"):
        validate_era_tags_zero_sync(
            torch.ones((2, 2), dtype=torch.long), (2, 3), torch.device("cpu")
        )
    for bad_tag in (-2, 2, 99):
        with pytest.raises(ValueError, match="ILLEGAL_ERA_TAG"):
            validate_era_tags_zero_sync(
                torch.tensor([[1, bad_tag]], dtype=torch.long), (1, 2), torch.device("cpu")
            )


# ---------------------------------------------------------------------------
# 5. Pillar-by-Pillar Mathematical Theorem & Property Tests (`@given`)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    scale_mult=st.floats(min_value=0.05, max_value=200.0, allow_nan=False, allow_infinity=False),
    angle=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
)
def test_property_pillar1_hsr_stperi_conic_cks_isomhc_theorems(
    scale_mult: float, angle: float
) -> None:
    d = 16
    x = _det_randn((3, d), seed=5001, dtype=torch.float64) + 0.4

    # 1. HSRNorm: scale equivariance, 50% breakdown (<50% 1e8 outliers), SO(2) equivariance
    with torch.no_grad():
        hsr_b1 = HSRNorm(d, block_size=1, eps=1e-24).to(dtype=torch.float64)
        y_1 = hsr_b1.normalize(x)
        y_c = hsr_b1.normalize(scale_mult * x)
        assert float((y_1 - y_c).abs().max()) < 1e-8

        x_out = x.clone()
        x_out[:, :7] = 1e8  # 7/16 = 43.75% < 50% breakdown point!
        y_out = hsr_b1.normalize(x_out)
        healthy_std = float(y_out[:, 7:].std())
        assert healthy_std > 0.10, f"HSRNorm healthy channels collapsed: std={healthy_std}"
        assert bool(torch.isfinite(hsr_b1.normalize(x * 1e140)).all())

        hsr_b2 = HSRNorm(d, block_size=2).to(dtype=torch.float64)
        c_a, s_a = math.cos(angle), math.sin(angle)
        xp = x.reshape(3, d // 2, 2)
        xp_rot = torch.stack(
            (c_a * xp[..., 0] - s_a * xp[..., 1], s_a * xp[..., 0] + c_a * xp[..., 1]), dim=-1
        )
        y_rot_in = hsr_b2.normalize(xp_rot.reshape(3, d)).reshape(3, d // 2, 2)
        yp = hsr_b2.normalize(x).reshape(3, d // 2, 2)
        yp_rot_out = torch.stack(
            (c_a * yp[..., 0] - s_a * yp[..., 1], s_a * yp[..., 0] + c_a * yp[..., 1]), dim=-1
        )
        assert float((y_rot_in - yp_rot_out).abs().max()) < 1e-13

        # 2. STPeriNorm: low-SNR 1.000x gain (no 994.8x amplification) & 1e150 overflow safety
        stp = STPeriNorm(d, rho_init=1.0, learnable_rho=False).to(dtype=torch.float64)
        tiny = 1e-6 * x
        tiny_out = stp.trust_project(tiny)
        ratio = float(tiny_out.norm() / tiny.norm())
        assert abs(ratio - 1.0) < 1e-9
        huge_out = stp.trust_project(1e150 * x)
        assert bool(torch.isfinite(huge_out).all())

    # 3. ConicGLU: global Lipschitz constant <= 1.09984 * tau & 1e150 overflow safety
    cglu = ConicGLU(d, tau_init=2.0, learnable_tau=False).to(dtype=torch.float64)
    g1 = (_det_randn((12, d), seed=5002, dtype=torch.float64) * scale_mult).requires_grad_(True)
    u1 = (_det_randn((12, d), seed=5003, dtype=torch.float64) * 50.0).requires_grad_(True)
    phi = cglu.conic_activation(g1, u1)
    phi.sum().backward()
    assert g1.grad is not None and u1.grad is not None
    grad_lip = float(torch.sqrt(g1.grad**2 + u1.grad**2).max())
    assert grad_lip <= 1.1005 * 2.0 + 1e-9
    with torch.no_grad():
        assert bool(torch.isfinite(cglu.conic_activation(1e150 * x, -1e150 * x)).all())

        # 4. CKSMoERouter: exact-K sparsity, continuity across tie hyperplane, OOD abstention
        cks = CKSMoERouter(d, n_experts=6, top_k=2, tau0_init=-0.1).to(dtype=torch.float64)
        sc_tie_a = torch.tensor([[1.2, 0.8 + 1e-7, 0.8, 0.1, -0.4, -0.9]], dtype=torch.float64)
        sc_tie_b = torch.tensor([[1.2, 0.8, 0.8 + 1e-7, 0.1, -0.4, -0.9]], dtype=torch.float64)
        pa, _ = cks.cks_probabilities_from_scores(sc_tie_a)
        pb, _ = cks.cks_probabilities_from_scores(sc_tie_b)
        assert int((pa > 0.0).sum()) <= 2
        assert float((pa - pb).norm()) < 1e-6  # Zero tie-boundary jump discontinuity!
        p_ood, p_sh_ood = cks.cks_probabilities_from_scores(
            torch.full((4, 6), -2.0, dtype=torch.float64)
        )
        assert float(p_ood.abs().max()) == 0.0 and float((p_sh_ood - 1.0).abs().max()) == 0.0
        cks.train(True)
        pids_cks = torch.tensor([17, 17, 35], dtype=torch.long)
        _ = cks.route_weights(x, fm8_partition_ids=pids_cks)
        _ = cks.route_weights(x, fm8_partition_ids=None)
        assert float(cks.fm8_balance_bias[17].sum().abs()) < 1e-6

        # 5. ISOmHCResidual: consensus conservation H_res * 1 = 1, 1^T H_res = 1^T, exact spectrum
        iso = ISOmHCResidual(d, n_streams=4, rho_init=0.85, learnable_rho=False).to(
            dtype=torch.float64
        )
        h_res = iso.mixing_matrix(dtype=torch.float64)
        ones4 = torch.ones((4,), dtype=torch.float64)
        assert float((h_res @ ones4 - ones4).abs().max()) < 1e-14
        assert float((ones4 @ h_res - ones4).abs().max()) < 1e-14
        gram_h = h_res.transpose(0, 1) @ h_res
        # Eigenvalues of H_res^T H_res are {1, rho^2, rho^2, rho^2} => tr(H^T H) = 1 + 3 * 0.85^2
        assert abs(float(gram_h.diagonal().sum()) - (1.0 + 3.0 * (0.85**2))) < 1e-13
        s_tensor = _det_randn((2, 4, d), seed=5004, dtype=torch.float64)
        s_mixed = iso.mix_streams(s_tensor)
        assert float((s_mixed.mean(dim=-2) - s_tensor.mean(dim=-2)).abs().max()) < 1e-13


def test_pillar2_contractive_loops_phdm_sdhuber_psdiff_chholonic_sacdca_optiloto_gwfia() -> None:
    d = 8
    x0 = _det_randn((6, d), seed=6001, dtype=torch.float64)
    z_a = _det_randn((6, d), seed=6002, dtype=torch.float64) * 3.0
    z_b = _det_randn((6, d), seed=6003, dtype=torch.float64) * 3.0

    # 1. KMFPRContractiveLoop: strict contraction ||G(z_a) - G(z_b)||_F <= (1 - eta) ||z_a - z_b||_F
    km = KMFPRContractiveLoop(d, n_steps=4, mode="km_fpr", eta_init=0.25).to(dtype=torch.float64)
    eta_val = float(km.effective_eta().detach())
    a_hat = km._schur_anchor_attention_2d(x0, None, None).detach()
    gz_a = km.step_operator(z_a, x0, a_hat=a_hat).detach()
    gz_b = km.step_operator(z_b, x0, a_hat=a_hat).detach()
    lip_emp = float((gz_a - gz_b).norm() / (z_a - z_b).norm())
    assert lip_emp <= (1.0 - eta_val) + 1e-12

    # CSC-Loop: simultaneous upper contraction <= L_max AND lower bi-Lipschitz floor >= sigma_min
    csc = KMFPRContractiveLoop(
        d, n_steps=3, mode="csc_loop", step_h=0.25, potential_eta=0.5, l_max=0.90
    ).to(dtype=torch.float64)
    _, sig_min_floor, sig_max_ceil = csc.csc_bounds()
    cz_a = csc.step_operator(z_a, x0).detach()
    cz_b = csc.step_operator(z_b, x0).detach()
    ratio_csc = float((cz_a - cz_b).norm() / (z_a - z_b).norm())
    assert sig_min_floor - 1e-12 <= ratio_csc <= sig_max_ceil + 1e-12

    # 2. PHDMTTTMemory: global contraction under 1e6 outlier shock & semigroup Delta t1 + Delta t2
    m1 = _det_randn((2, 4, 4), seed=6004, dtype=torch.float64)
    m2 = _det_randn((2, 4, 4), seed=6005, dtype=torch.float64)
    k_u = _det_randn((2, 4), seed=6006, dtype=torch.float64)
    k_u = k_u / torch.sqrt((k_u * k_u).sum(dim=-1, keepdim=True))
    v_shock = _det_randn((2, 4), seed=6007, dtype=torch.float64) * 1e6
    gam_t = torch.full((2,), 0.88, dtype=torch.float64)
    eta_t = torch.full((2,), 12.0, dtype=torch.float64)
    om_t = torch.full((2,), 1.0, dtype=torch.float64)
    for pmode in ("exact_huber", "smooth_huber"):
        m1_n = PHDMTTTMemory.reflected_prox_step(
            m1, k_u, v_shock, gamma_t=gam_t, eta_t=eta_t, omega_t=om_t, delta=1.5, prox_mode=pmode
        )
        m2_n = PHDMTTTMemory.reflected_prox_step(
            m2, k_u, v_shock, gamma_t=gam_t, eta_t=eta_t, omega_t=om_t, delta=1.5, prox_mode=pmode
        )
        assert float((m1_n - m2_n).norm()) <= 0.88 * float((m1 - m2).norm()) + 1e-11
        # Uniform O(1) shock bound ||M_t - gamma M_{t-1}||_F <= 2 * omega * eta * delta
        shock_step = float((m1_n[0] - 0.88 * m1[0]).norm())
        assert shock_step <= 2.0 * 1.0 * 12.0 * 1.5 + 1e-9

    # 3. SDHuberMAC: 1e6 shock gradient containment & negative crash-vs-rally parity cosine
    sdh = _perturb_w_out(SDHuberMAC(d), seed=601)
    g_shock = sdh.huber_gradient_bounded(
        torch.zeros((2, d), dtype=torch.float64),
        torch.zeros((2, d), dtype=torch.float64),
        torch.full((2, d), 1e6, dtype=torch.float64),
        update_scale=True,
    ).detach()
    assert float(g_shock.abs().max()) <= 2.0
    o_rally = torch.full((1, d), 50.0, dtype=torch.float64)
    y_pos = sdh(o_rally).detach()
    y_neg = sdh(-o_rally).detach()
    cos_par = float(F.cosine_similarity(y_pos, y_neg, dim=-1))
    assert cos_par < -0.5, f"SDHuberMAC failed odd sign preservation: cos={cos_par}"

    # 4. PSDiffMAC: exact 0.000e+00 common-mode noise cancellation across all volatility scales
    psd = PSDiffMAC(d, n_heads=2).to(dtype=torch.float64)
    u_cm = _det_randn((1, 2, 4), seed=6008, dtype=torch.float64)
    for sigma_v in (0.01, 1.0, 100.0):
        h_cm = (sigma_v * u_cm).expand(5, 2, 4)
        d_cm = psd.differential_combine(h_cm, h_cm, lambda_override=1.0).detach()
        assert float(d_cm.abs().max()) == 0.0
    # Also test 3D sequence causal path
    x3_seq = _det_randn((2, 4, d), seed=6009, dtype=torch.float64)
    assert torch.equal(psd(x3_seq), x3_seq)

    # 5. CHHolonicRealHermitian: Parseval identity, live real & imag idio, rotating Kuramoto R=1
    chh = CHHolonicRealHermitian(12).to(dtype=torch.float64)
    z12 = _det_randn((5, 12), seed=6010, dtype=torch.float64)
    pu = _det_randn((5, 12), seed=6011, dtype=torch.float64)
    ph = _det_randn((5, 12), seed=6012, dtype=torch.float64)
    pg = _det_randn((5, 12), seed=6013, dtype=torch.float64)
    zm, zg, zi = chh.hermitian_decompose(z12, pu, ph, pg)
    lhs_e = (z12 * z12).sum(dim=-1)
    rhs_e = (zm * zm).sum(dim=-1) + (zg * zg).sum(dim=-1) + (zi * zi).sum(dim=-1)
    assert float((lhs_e - rhs_e).abs().max()) < 1e-8
    assert float(zi[..., 0::2].std()) > 0.05 and float(zi[..., 1::2].std()) > 0.05

    omega_step = math.pi / 3.0  # 60 deg/day coherent rotating wave!
    psi_last = torch.zeros((6, 2), dtype=torch.float64)
    r_last = torch.zeros((), dtype=torch.float64)
    for t_step in range(30):
        ang = omega_step * float(t_step)
        wave = torch.stack(
            (
                torch.full((6,), math.cos(ang), dtype=torch.float64),
                torch.full((6,), math.sin(ang), dtype=torch.float64),
            ),
            dim=-1,
        )
        psi_last, r_last = chh.step_rotating_kuramoto_ema(wave, bucket_id=17)
    assert abs(float(r_last) - 1.0) < 1e-6
    true_tip = torch.tensor(
        [math.cos(omega_step * 29.0), math.sin(omega_step * 29.0)], dtype=torch.float64
    )
    assert float((psi_last[0] - true_tip).norm()) < 1e-2

    # 6. SACDCAGate: uniform O(1) convergence Jacobian at eps=1e-5 & convex-hull gain <= 1.0
    sac = SACDCAGate(d, tau_ref=0.25).to(dtype=torch.float64)
    h_base = _det_randn((4, d), seed=6014, dtype=torch.float64) + 0.5
    h_eps = (h_base + 1e-5 * _det_randn((4, d), seed=6015, dtype=torch.float64)).requires_grad_(
        True
    )
    stack_conv = torch.stack((h_base, h_base + 1e-4, h_eps), dim=0)
    hull_c, alpha_c = sac.mix_depth_states(stack_conv)
    alpha_c.sum().backward()
    assert h_eps.grad is not None and float(h_eps.grad.norm()) < 20.0
    assert float((alpha_c.detach().sum(dim=0) - 1.0).abs().max()) < 1e-14
    alt_states = torch.stack((h_base, -h_base, h_base, -h_base), dim=0)
    hull_alt, _ = sac.mix_depth_states(alt_states)
    assert float(hull_alt.detach().norm()) <= float(h_base.norm()) + 1e-12

    # 7. OPTILOTORouter: zero credit on high-variance orthogonal noise during negative-IC drawdown!
    opti = OPTILOTORouter(d, n_tools=4).to(dtype=torch.float64)
    # Build exact 4 orthogonal zero-mean vectors in R^8 inside partition 17
    q_orth = torch.eye(8, dtype=torch.float64) - (1.0 / 8.0)
    # Gram-Schmidt 4 columns
    cols: list[Tensor] = []
    for k in range(4):
        v_c = q_orth[:, k].clone()
        for prev in cols:
            v_c = v_c - (v_c @ prev) * prev
        cols.append(v_c / v_c.norm())
    e0, e1, e2, _ = cols[0], cols[1], cols[2], cols[3]
    y_true = e0
    # Tool 0: small-scale true +alpha (+0.05 * e0); Tool 1: huge-scale pure 0-IC noise (10.0 * e1);
    # Tool 2 & 3: drawdown legacy tools (-2.0 * e0 +- 0.5 * e2) making IC_full < 0!
    sa_mat = torch.stack((0.05 * e0, 10.0 * e1, -2.0 * e0 + 0.5 * e2, -2.0 * e0 - 0.5 * e2), dim=-1)
    pids_17 = torch.full((8,), 17, dtype=torch.long)
    credits = opti.compute_opti_loto_credits(sa_mat, y_true, fm8_partition_ids=pids_17).detach()
    assert abs(float(credits[1])) < 1e-10, (
        f"Pure noise tool got non-zero credit {float(credits[1])}"
    )
    # Exact analytical Gram-orthogonalized marginal IC = 1 - (-8/9)^2 = 17/81 = 0.20987654...
    assert abs(float(credits[0]) - (17.0 / 81.0)) < 1e-7
    assert int(credits.argmax()) == 0

    # 8. GWFIACrossAttention: exact O(M) orthogonal factor-basis invariance
    gwf = GWFIACrossAttention(d, n_factors=3).to(dtype=torch.float64)
    f_raw = _det_randn((8, 3), seed=6016, dtype=torch.float64)
    h_pan = _det_randn((8, d), seed=6017, dtype=torch.float64)
    skew3 = torch.tensor(
        [[0.0, 0.4, -0.3], [-0.4, 0.0, 0.5], [0.3, -0.5, 0.0]], dtype=torch.float64
    )
    q_rot3 = w3._cayley_orthogonal_schulz_fp64(skew3, n_iters=14)
    rec_a = gwf.reconstruct_factor_field(h_pan, fm8_partition_ids=pids_17, factors=f_raw).detach()
    rec_b = gwf.reconstruct_factor_field(
        h_pan, fm8_partition_ids=pids_17, factors=f_raw @ q_rot3
    ).detach()
    assert float((rec_a - rec_b).abs().max()) < 1e-11


@torch.no_grad()
def test_pillar3_nipe_bmdcrope_hwtssa_cattabm_cbeag_theorems() -> None:
    # 1. NIPEEraEncoder: STALE_PIT (age -> inf) == ERA_ABSENT continuity & all-absent u_miss == 1.0
    nipe = NIPEEraEncoder(8, n_features=6, latent_rank=3, schulz_iters=14).to(dtype=torch.float64)
    v_in = _det_randn((3, 6), seed=7001, dtype=torch.float64)
    tags_stale = torch.tensor(
        [[1, 1, 0, 0, 1, 0], [1, 0, 1, 0, 0, 1], [-1, -1, -1, -1, -1, -1]], dtype=torch.long
    )
    tags_abs = torch.where(tags_stale == 0, torch.full_like(tags_stale, -1), tags_stale)
    z_aged, u_aged = nipe.encode_posterior(
        v_in, tags_stale, ages=torch.full((3, 6), 500.0, dtype=torch.float64)
    )
    z_abs, u_abs = nipe.encode_posterior(v_in, tags_abs)
    assert float((z_aged - z_abs).abs().max()) < 1e-12
    assert float((u_aged - u_abs).abs().max()) < 1e-12
    assert abs(float(u_abs[2, 0]) - 1.0) < 1e-12 and float(z_abs[2].abs().max()) == 0.0

    # 2. BMDCRoPE: 100-year int64 ns norm isometry, separable Morlet envelope & halt alias kill
    rope = BMDCRoPE(8, n_scales=1, gate_init=2.0).to(dtype=torch.float64)
    with torch.no_grad():
        rope.theta_gate.fill_(5.0)  # g ~ 0.9999
        rope.raw_omega.fill_(0.6)
        rope.raw_sigma.fill_(0.2)
    u_q = _det_randn((4, 1, 2), seed=7002, dtype=torch.float64)
    u_k = _det_randn((4, 1, 2), seed=7003, dtype=torch.float64)
    # 100-year span = 36,525 days
    tau_100y = torch.tensor([[0.0], [365.25], [18262.5], [36525.0]], dtype=torch.float64)
    rot_q = rope.rotate_isometric(u_q, tau_100y)
    norm_in = torch.sqrt((u_q * u_q).sum(dim=-1))
    norm_out = torch.sqrt((rot_q * rot_q).sum(dim=-1))
    assert float((norm_in - norm_out).abs().max()) < 1e-14

    # Separable Morlet factorization: <Phi(t_q) q, Phi(t_k) k> == G_4(g*sig*dt) <R(g*om*dt) q, k>
    tq = torch.tensor([[12.5]], dtype=torch.float64)
    tk = torch.tensor([[4.0]], dtype=torch.float64)
    dt = float((tq - tk).squeeze())
    pq = rope.rotate_isometric(u_q[:1], tq)
    pk = rope.rotate_isometric(u_k[:1], tk)
    lhs_ip = float((pq * pk).sum())
    g_val = float(torch.tanh(rope.theta_gate.to(torch.float64)))
    om_val = float((0.5 * math.pi) * torch.tanh(rope.raw_omega.to(torch.float64)))
    sig_val = float(
        torch.minimum(
            F.softplus(rope.raw_sigma.to(torch.float64)),
            torch.clamp(0.45 * abs(om_val) * torch.ones(1, dtype=torch.float64), min=2.5 / 256.0),
        )
    )
    z_env = g_val * sig_val * dt
    w_gh = [w3._GH4_WEIGHT_OUTER, w3._GH4_WEIGHT_INNER, w3._GH4_WEIGHT_INNER, w3._GH4_WEIGHT_OUTER]
    g4_val = sum(
        w_r * math.cos(xi_r * z_env) for w_r, xi_r in zip(w_gh, w3._GH4_NODES_TUPLE, strict=True)
    )
    ang_c = g_val * om_val * dt
    q0, q1 = float(u_q[0, 0, 0]), float(u_q[0, 0, 1])
    rq0 = math.cos(ang_c) * q0 - math.sin(ang_c) * q1
    rq1 = math.sin(ang_c) * q0 + math.cos(ang_c) * q1
    rhs_ip = g4_val * (rq0 * float(u_k[0, 0, 0]) + rq1 * float(u_k[0, 0, 1]))
    assert abs(lhs_ip - rhs_ip) < 1e-12

    # 3. HWtSSADenoiser: 50% finite-sample breakdown point up to 10^250 outliers!
    hw = HWtSSADenoiser(4, weiszfeld_iters=3).to(dtype=torch.float64)
    v_clean = _det_randn((10, 4), seed=7004, dtype=torch.float64)
    alpha_unif = torch.full((2, 10), 0.10, dtype=torch.float64)
    # Corrupt 4/10 = 40% (< 50%) peers with 1e8, 1e100, and 1e240!
    norms_by_scale: list[float] = []
    for bad_mag in (1e8, 1e100, 1e240):
        v_cor = v_clean.clone()
        v_cor[:4] = bad_mag
        agg = hw.spatial_median_aggregate(alpha_unif, v_cor)
        assert bool(torch.isfinite(agg).all())
        norms_by_scale.append(float(agg.norm()))
    assert max(norms_by_scale) < 20.0
    assert abs(norms_by_scale[0] - norms_by_scale[2]) < 1e-5

    # 4. CATTabMEncoder: observed zero (x=0, EraTag=+1) != absent (EraTag=-1) & crash non-aliasing
    cat = CATTabMEncoder(8, n_features=4, n_harmonics=3, n_members=4).to(dtype=torch.float64)
    x_zero = torch.zeros((1, 4), dtype=torch.float64)
    h_obs_zero = cat.encode_tabular(x_zero, era_tags=torch.ones((1, 4), dtype=torch.long))
    h_abs_zero = cat.encode_tabular(x_zero, era_tags=torch.full((1, 4), -1, dtype=torch.long))
    assert float(h_abs_zero.abs().max()) == 0.0
    assert float(h_obs_zero.norm()) > 0.05  # Observed neutral market reading is strictly live!
    h_calm = cat.encode_tabular(torch.full((1, 4), 0.2, dtype=torch.float64))
    h_crash = cat.encode_tabular(torch.full((1, 4), 50.2, dtype=torch.float64))
    assert float((h_calm - h_crash).norm()) > 0.10  # Zero 2*pi Fourier wraparound aliasing!

    # 5. CBEAGAbstentionHead: exact pointwise 20-atom CRPS-Bregman identity to 1e-14!
    cbe = CBEAGAbstentionHead(8, n_members=4, n_atoms=20, lambda_mix=0.5).to(dtype=torch.float64)
    h_cb = _det_randn((6, 8), seed=7005, dtype=torch.float64)
    y_cb = _det_randn((6,), seed=7006, dtype=torch.float64)
    res = cbe.evaluate_distributions(h_cb, target_y=y_cb)
    locs = res["locs"]  # [6, 4, 20]
    probs = res["probs"]
    crps_members = CBEAGAbstentionHead.discrete_crps_fp64(
        locs, probs, y_cb.unsqueeze(-1).expand(6, 4)
    ).mean(dim=-1)
    identity_err = (res["crps_mix"] - (crps_members - res["u_epi"])).abs().max()
    assert float(identity_err) < 1e-13
    assert bool((res["u_epi"] >= 0.0).all())


@torch.no_grad()
def test_pillar4_tperank_tcloo_nsspg_cikne_dualtrie_mpmuon_theorems() -> None:
    # 1. TPeRankLoss: finite-K Roy-Vetterli spectral eRank strictly increases on panic spike panel!
    tpe = TPeRankLoss(8, gamma_init=2.0, ns_iters=3).to(dtype=torch.float64)
    spike = _det_randn((16, 1), seed=8001, dtype=torch.float64) * 10.0
    idio = _det_randn((16, 8), seed=8002, dtype=torch.float64) * 0.25
    h_panic = spike.expand(16, 8) + idio
    e_tilde, h_tilde, _ = tpe.disperse(h_panic)

    def _pr_erank(mat: Tensor) -> float:
        cov = mat.detach().transpose(0, 1) @ mat.detach()
        tr = float(cov.diagonal().sum())
        frob2 = float((cov * cov).sum())
        return (tr * tr) / frob2

    # Extreme 6130:1 panic spike: excess effective dimensions (PR - 1) expand by > 5x!
    assert (_pr_erank(e_tilde) - 1.0) > 5.0 * (_pr_erank(h_tilde) - 1.0)
    # Moderate panic panel: total effective rank increases by > 1.25x!
    h_mod_in = (spike * 0.20).expand(16, 8) + idio * 2.4
    e_mod, h_mod, _ = tpe.disperse(h_mod_in)
    assert _pr_erank(e_mod) > _pr_erank(h_mod) * 1.25
    assert float(tpe.barrier_loss(h_panic)) > 0.0
    tpe_off = TPeRankLoss(8, enabled=False).to(dtype=torch.float64)
    assert float(tpe_off.barrier_loss(h_panic)) == 0.0

    # 2. TCLOOGRPOAdvantage: exact prefix-CVaR telescoping & zero bias on pure crash-lottery noise
    tcl = TCLOOGRPOAdvantage(8, lambda_cvar=0.4).to(dtype=torch.float64)
    rew = _det_randn((3, 6, 8), seed=8003, dtype=torch.float64)
    dd = F.relu(-rew)
    _, delta_c = tcl.compute_advantages(rew, step_drawdowns=dd)
    c_full = tcl._prefix_smooth_cvar_fp64(dd)
    assert float((delta_c.sum(dim=-1) - c_full[..., -1]).abs().max()) < 1e-14

    # Toxic zero-alpha skewed crash lottery Monte Carlo check (Dr. GRPO has +bias; TC-LOO is ~0!)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(8004)
    n_mc, g_sz = 4000, 8
    actions = torch.bernoulli(torch.full((n_mc, g_sz), 0.5, dtype=torch.float64), generator=gen)
    crash = (torch.rand((n_mc, g_sz), generator=gen, dtype=torch.float64) < 0.10).to(torch.float64)
    # Action == 1: +0.10 (90%) / -0.90 (10%) => exact E[R | a=1] = 0.00 == E[R | a=0]!
    r_lot = actions * (0.10 * (1.0 - crash) - 0.90 * crash) + 0.01 * torch.randn(
        (n_mc, g_sz), generator=gen, dtype=torch.float64
    )
    tcl_nocvar = TCLOOGRPOAdvantage(8, lambda_cvar=0.0, sigma_floor=1e-3).to(dtype=torch.float64)
    adv_loo, _ = tcl_nocvar.compute_advantages(r_lot.unsqueeze(-1))
    # Score function grad log pi(a) for Bernoulli(0.5) is (a - 0.5)
    pg_loo = float((adv_loo.squeeze(-1) * (actions - 0.5)).mean())
    assert abs(pg_loo) < 0.015, f"TC-LOO exhibited crash-lottery bias: {pg_loo}"

    # 3. NSSPGRegenerator: exact unit gain on Ker(Sigma), low active churn, Parseval & layer CAGrad
    nss = NSSPGRegenerator(8, schulz_iters=12, eps_ratio=1e-5).to(dtype=torch.float64)
    x_act = _det_randn((20, 3), seed=8005, dtype=torch.float64)
    # Active data lives ONLY in first 3 coordinates; coordinates 3..7 are pure kernel Ker(Sigma)!
    x_pad = torch.cat((x_act, torch.zeros((20, 5), dtype=torch.float64)), dim=-1)
    sigma_l = (x_pad.transpose(0, 1) @ x_pad) / 20.0
    p_null = nss.null_space_projector(sigma_l)
    v_ker = torch.cat((torch.zeros((3,), dtype=torch.float64), _det_randn((5,), seed=8006)), dim=0)
    assert float((p_null @ v_ker - v_ker).abs().max()) < 1e-13

    w_orig = _det_randn((6, 8), seed=8007, dtype=torch.float64)
    xi = _det_randn((6, 8), seed=8008, dtype=torch.float64)
    dorm = torch.tensor([True, True, False, False, True, False])
    p_n = nss.null_space_projector(sigma_l)
    delta_only = 0.25 * ((dorm.to(torch.float64).unsqueeze(-1) * xi) @ p_n)
    churn_rms = float(((x_pad @ delta_only.transpose(0, 1)) ** 2).mean().sqrt())
    assert churn_rms < 1e-4
    _ = nss.regenerate_dormant_rows(w_orig, sigma_l, xi, dorm)
    # Also test tall matrix (rows > cols) branch in parseval_retract_weight
    w_tall = _det_randn((10, 4), seed=8009, dtype=torch.float64) * 2.5
    w_tall_ret = nss.parseval_retract_weight(w_tall)
    assert float(w_tall_ret.norm()) < float(w_tall.norm())

    # Layer-wise CAGrad counterexample: trunk CRPS gradient never reverses even under 20x head norm!
    g_crps = [
        torch.tensor([0.20, 0.0], dtype=torch.float64),
        torch.tensor([20.0, 0.0], dtype=torch.float64),
    ]
    g_dfl = [
        torch.tensor([-2.0, 0.0], dtype=torch.float64),
        torch.tensor([1.0, 0.0], dtype=torch.float64),
    ]
    dirs = NSSPGRegenerator.solve_layerwise_cagrad(g_crps, g_dfl, c=0.15)
    for d_l, gc_l in zip(dirs, g_crps, strict=True):
        assert float((d_l * gc_l).sum()) >= (1.0 - 0.15 - 1e-6) * float((gc_l * gc_l).sum())

    # 4. CIKNEKernelNashLeague: 10x clone invariance on correlated PSD kernel & exploit bound
    cik = CIKNEKernelNashLeague(8, n_agents=3, tau_init=0.25, extragradient_iters=320).to(
        dtype=torch.float64
    )
    m_base = torch.tensor(
        [[0.0, 0.40, -1.60], [-0.40, 0.0, 0.40], [1.60, -0.40, 0.0]], dtype=torch.float64
    )
    s_base = torch.tensor(
        [[1.0, 0.20, 0.15], [0.20, 1.0, 0.25], [0.15, 0.25, 1.0]], dtype=torch.float64
    )
    p_quot, exp_q, bnd_q = cik.solve_equilibrium(m_base, s_base, tau_override=0.25)
    assert float(exp_q) <= float(bnd_q) + 1e-6

    # Clone strategy 0 ten times (K = 12: 10 clones of A, 1 of B, 1 of C)
    idx_map = torch.tensor([0] * 10 + [1, 2], dtype=torch.long)
    m_cloned = m_base.index_select(0, idx_map).index_select(1, idx_map)
    s_cloned = s_base.index_select(0, idx_map).index_select(1, idx_map)
    p_cl, _, _ = cik.solve_equilibrium(m_cloned, s_cloned, tau_override=0.25)
    p_agg = torch.stack((p_cl[:10].sum(), p_cl[10], p_cl[11]))
    assert float((p_agg - p_quot).abs().max()) < 1e-4

    # 5. DualTRIEWoodburyEstimator: primal N x N vs dual T_w x T_w parity & 1e6x shock invariance!
    dtrie = DualTRIEWoodburyEstimator(6, tyler_rho=0.20, tyler_iters=14, schulz_iters=18).to(
        dtype=torch.float64
    )
    z_tw_n = _det_randn((5, 14), seed=8010, dtype=torch.float64)
    _, sig_dual = dtrie.estimate_tyler_scatter(z_tw_n)
    shock_xi = torch.tensor([1.0, 1e6, 0.01, 5e5, 1.0], dtype=torch.float64).unsqueeze(-1)
    _, sig_shock = dtrie.estimate_tyler_scatter(shock_xi * z_tw_n)
    assert float((sig_dual - sig_shock).abs().max()) < 1e-11

    # Verify exact step-for-step 14-step primal N x N vs dual T_w x T_w Woodbury equivalence!
    z_sph = z_tw_n / torch.sqrt((z_tw_n * z_tw_n).sum(dim=-1, keepdim=True))
    eye_14 = torch.eye(14, dtype=torch.float64)
    d_p = torch.ones((5,), dtype=torch.float64)
    sig_primal = eye_14
    for _ in range(14):
        w_p = ((1.0 - 0.20) * (14.0 / 5.0)) / d_p
        raw_p = 0.20 * eye_14 + (z_sph.transpose(0, 1) * w_p) @ z_sph
        sig_primal = (14.0 / raw_p.diagonal().sum()) * raw_p
        sig_inv_p = w3._coupled_schulz_inverse_fp64(sig_primal, n_iters=22)
        d_p = ((z_sph @ sig_inv_p) * z_sph).sum(dim=-1)
    w_p_fin = ((1.0 - 0.20) * (14.0 / 5.0)) / d_p
    raw_p_fin = 0.20 * eye_14 + (z_sph.transpose(0, 1) * w_p_fin) @ z_sph
    sig_primal_fin = (14.0 / raw_p_fin.diagonal().sum()) * raw_p_fin
    assert float((sig_dual - sig_primal_fin).abs().max()) < 1e-12

    # 6. MPMuonStep: exact 0.000e+00 zero-grad idle drift across 200 steps + MP noise-bulk rejection
    mpm = MPMuonStep(8, beta=0.95, c_mp=1.0, ns_iters=6, bh_stages=2).to(dtype=torch.float64)
    w_moe = _det_randn((16, 24), seed=8011, dtype=torch.float64)
    g_step1 = 1e-6 * _det_randn((16, 24), seed=8012, dtype=torch.float64)
    dw1, mom, v_st = mpm.compute_update(g_step1, torch.zeros_like(w_moe), lr=0.05)
    w_after1 = w_moe + dw1
    zero_g = torch.zeros_like(w_moe)
    w_cur = w_after1.clone()
    for _ in range(50):
        dw_idle, mom, v_st = mpm.compute_update(zero_g, mom, prev_innov_var=v_st, lr=0.05)
        assert float(dw_idle.abs().max()) == 0.0
        w_cur = w_cur + dw_idle
    assert torch.equal(w_cur, w_after1)

    # Low-SNR spiked matrix alignment: MP-Muon beats c_mp=0 pure Polar on rank-2 signal + noise!
    u_sig = _det_randn((32, 2), seed=8013, dtype=torch.float64)
    v_sig = _det_randn((64, 2), seed=8014, dtype=torch.float64)
    u_sig = u_sig / torch.sqrt((u_sig * u_sig).sum(dim=0, keepdim=True))
    v_sig = v_sig / torch.sqrt((v_sig * v_sig).sum(dim=0, keepdim=True))
    s_clean = 12.0 * (u_sig[:, :1] @ v_sig[:, :1].transpose(0, 1)) + 4.0 * (
        u_sig[:, 1:2] @ v_sig[:, 1:2].transpose(0, 1)
    )
    noisy_m = s_clean + 0.35 * _det_randn((32, 64), seed=8015, dtype=torch.float64)
    theta_mp_edge = 0.35 * (math.sqrt(32.0) + math.sqrt(64.0))
    u_mp_filt = mpm.soft_polar_filter(noisy_m, theta=theta_mp_edge)
    u_polar = mpm.soft_polar_filter(noisy_m, theta=0.0)
    s_target = u_sig @ v_sig.transpose(0, 1)
    cos_mp = float((u_mp_filt * s_target).sum() / (u_mp_filt.norm() * s_target.norm()))
    cos_pol = float((u_polar * s_target).sum() / (u_polar.norm() * s_target.norm()))
    assert cos_mp > cos_pol * 1.8


def test_input_validation_error_branches_with_tight_literal_matches() -> None:
    with pytest.raises(TypeError, match="d_model must be a strict int"):
        HSRNorm(True)  # bool rejected as int
    with pytest.raises(ValueError, match="d_model must be >= 2"):
        HSRNorm(1)
    with pytest.raises(ValueError, match="block_size must be 1 or 2"):
        HSRNorm(8, block_size=4)
    with pytest.raises(ValueError, match="d_model=5 must be divisible by block_size=2"):
        HSRNorm(5, block_size=2)
    with pytest.raises(TypeError, match="kappa_c must be a real float"):
        HSRNorm(8, kappa_c=True)
    with pytest.raises(ValueError, match="kappa_c must be finite and > 0"):
        HSRNorm(8, kappa_c=-1.0)
    with pytest.raises(ValueError, match="HSRNorm expected trailing dim 8"):
        HSRNorm(8).normalize(torch.ones((2, 4)))

    with pytest.raises(ValueError, match="STPeriNorm expected trailing dim 8"):
        STPeriNorm(8).trust_project(torch.ones((2, 6)))
    with pytest.raises(ValueError, match="g and u shapes must match"):
        ConicGLU(8).conic_activation(torch.ones((2, 4)), torch.ones((2, 5)))
    with pytest.raises(ValueError, match="ConicGLU expected trailing dim 8"):
        ConicGLU(8)(torch.ones((2, 4)))

    with pytest.raises(ValueError, match="top_k=3 must be strictly < n_experts=3"):
        CKSMoERouter(8, n_experts=3, top_k=3)
    with pytest.raises(ValueError, match="tau0_init must be finite float"):
        CKSMoERouter(8, tau0_init=float("nan"))
    with pytest.raises(ValueError, match="scores last dim must equal n_experts=4"):
        CKSMoERouter(8, n_experts=4, top_k=2).cks_probabilities_from_scores(torch.ones((2, 3)))
    with pytest.raises(ValueError, match="CKSMoERouter expected trailing dim 8"):
        CKSMoERouter(8, n_experts=4, top_k=2)(torch.ones((2, 5)))
    with pytest.raises(ValueError, match="CKSMoERouter expected trailing dim 8"):
        CKSMoERouter(8, n_experts=4, top_k=2).route_weights(torch.ones((2, 5)))

    with pytest.raises(ValueError, match=r"rho_init must be in \(0, 1\]"):
        ISOmHCResidual(8, rho_init=1.5)
    with pytest.raises(ValueError, match=r"mix_streams expected shape \[\.\.\., 4, D\]"):
        ISOmHCResidual(8, n_streams=4).mix_streams(torch.ones((2, 3, 8)))
    with pytest.raises(ValueError, match="ISOmHCResidual expected trailing dim 8"):
        ISOmHCResidual(8)(torch.ones((2, 6)))

    with pytest.raises(ValueError, match="mode must be 'km_fpr' or 'csc_loop'"):
        KMFPRContractiveLoop(8, mode="unknown")  # runtime mode validation
    with pytest.raises(ValueError, match=r"eta_init must lie in \(0\.08, 1\.0\)"):
        KMFPRContractiveLoop(8, eta_init=0.01)
    with pytest.raises(ValueError, match=r"l_max must lie in \(0, 1\)"):
        KMFPRContractiveLoop(8, l_max=1.0)
    with pytest.raises(ValueError, match="fm8_partition_ids requires 2D"):
        KMFPRContractiveLoop(8)(torch.ones((2, 3, 8)), fm8_partition_ids=torch.tensor([17, 17]))
    with pytest.raises(ValueError, match="KMFPRContractiveLoop expected trailing dim 8"):
        KMFPRContractiveLoop(8)(torch.ones((2, 4)))

    with pytest.raises(ValueError, match=r"ema_decay must be in \(0, 1\)"):
        SDHuberMAC(8, ema_decay=1.0)
    with pytest.raises(ValueError, match="SDHuberMAC expected trailing dim 8"):
        SDHuberMAC(8)(torch.ones((2, 4)))

    with pytest.raises(ValueError, match="d_model=7 must be divisible by n_heads=2"):
        PSDiffMAC(7, n_heads=2)
    with pytest.raises(ValueError, match="PSDiffMAC expected 2D/3D tensor"):
        PSDiffMAC(8, n_heads=2)(torch.ones((8,)))
    with pytest.raises(ValueError, match="fm8_partition_ids in PSDiffMAC requires 2D"):
        PSDiffMAC(8, n_heads=2)(torch.ones((2, 3, 8)), fm8_partition_ids=torch.tensor([17, 17]))

    with pytest.raises(ValueError, match="d_model=7 must be divisible by n_heads=2"):
        PHDMTTTMemory(7, n_heads=2)
    with pytest.raises(ValueError, match="gamma_min must be strictly < 1 - alpha_min"):
        PHDMTTTMemory(8, n_heads=2, gamma_min=0.95, alpha_min=0.10)
    with pytest.raises(ValueError, match="prox_mode must be 'smooth_huber' or 'exact_huber'"):
        PHDMTTTMemory(8, n_heads=2, prox_mode="bad")  # runtime mode validation
    with pytest.raises(ValueError, match="PHDMTTTMemory expected 2D"):
        PHDMTTTMemory(8, n_heads=2)(torch.ones((8,)))
    with pytest.raises(ValueError, match="delta_t shape"):
        PHDMTTTMemory(8, n_heads=2)(torch.ones((2, 3, 8)), delta_t=torch.ones((2, 2)))

    with pytest.raises(ValueError, match="CHHolonicRealHermitian requires even d_model=2P"):
        CHHolonicRealHermitian(7)
    with pytest.raises(ValueError, match="ema_rho and omega_rho must lie strictly in"):
        CHHolonicRealHermitian(8, ema_rho=1.0)
    with pytest.raises(ValueError, match=r"carrier_p2 must have shape \(4, 2\)"):
        CHHolonicRealHermitian(8).step_rotating_kuramoto_ema(torch.ones((3, 2)))
    with pytest.raises(ValueError, match="bucket_id must be < 128"):
        CHHolonicRealHermitian(8).step_rotating_kuramoto_ema(torch.ones((4, 2)), bucket_id=128)
    with pytest.raises(ValueError, match="fm8_partition_ids in CHHolonicRealHermitian requires 2D"):
        CHHolonicRealHermitian(8)(
            torch.ones((2, 2, 2, 8)), fm8_partition_ids=torch.tensor([17, 17])
        )
    with pytest.raises(
        ValueError, match="f2_pairwise_so2_retract_residual requires matching even-D"
    ):
        f2_pairwise_so2_retract_residual(torch.ones((2, 5)), torch.ones((2, 5)))

    with pytest.raises(ValueError, match=r"depth L=1 must be in \[2, 8\]"):
        SACDCAGate(8).mix_depth_states(torch.ones((1, 2, 8)))
    with pytest.raises(ValueError, match="SACDCAGate expected trailing dim 8"):
        SACDCAGate(8)(torch.ones((2, 4)))
    assert torch.equal(
        SACDCAGate(8)(torch.ones((2, 8)), depth_states=torch.ones((3, 2, 8))),
        torch.ones((2, 8)),
    )

    with pytest.raises(ValueError, match="ema_decay must lie strictly in"):
        OPTILOTORouter(8, ema_decay=1.0)
    with pytest.raises(ValueError, match=r"tool_signals expected shape \[N, 4\]"):
        OPTILOTORouter(8, n_tools=4).compute_opti_loto_credits(
            torch.ones((3, 2)), torch.ones((3,)), fm8_partition_ids=torch.full((3,), 17)
        )
    with pytest.raises(ValueError, match=r"targets expected shape \(3,\)"):
        OPTILOTORouter(8, n_tools=4).compute_opti_loto_credits(
            torch.ones((3, 4)), torch.ones((2,)), fm8_partition_ids=torch.full((3,), 17)
        )
    with pytest.raises(ValueError, match="tool_outputs expected shape"):
        OPTILOTORouter(8, n_tools=4)(torch.ones((2, 8)), tool_outputs=torch.ones((2, 3, 8)))

    with pytest.raises(ValueError, match=r"GWFIACrossAttention expected \[N, 8\]"):
        GWFIACrossAttention(8)(torch.ones((2, 3, 8)))
    with pytest.raises(ValueError, match="factors shape"):
        GWFIACrossAttention(8).reconstruct_factor_field(
            torch.ones((3, 8)),
            fm8_partition_ids=torch.full((3,), 17),
            factors=torch.ones((2, 3)),
        )

    with pytest.raises(ValueError, match="feature_values last dim must be 8"):
        NIPEEraEncoder(8).encode_posterior(torch.ones((2, 4)), torch.ones((2, 4), dtype=torch.long))
    with pytest.raises(ValueError, match="ages shape"):
        NIPEEraEncoder(8).encode_posterior(
            torch.ones((2, 8)), torch.ones((2, 8), dtype=torch.long), ages=torch.ones((2, 4))
        )

    with pytest.raises(ValueError, match="gate_init must be finite float"):
        BMDCRoPE(8, gate_init=float("inf"))
    with pytest.raises(ValueError, match="u_pairs expected trailing shape"):
        BMDCRoPE(8, n_scales=2).rotate_isometric(torch.ones((2, 3, 2)), torch.ones((2, 2)))
    with pytest.raises(ValueError, match="tau_days shape"):
        BMDCRoPE(8, n_scales=2).rotate_isometric(torch.ones((2, 2, 2)), torch.ones((2, 3)))
    with pytest.raises(TypeError, match="timestamps_ns must be a signed int or IEEE float Tensor"):
        BMDCRoPE(8)(torch.ones((2, 8)), timestamps_ns=torch.ones((2,), dtype=torch.bool))
    with pytest.raises(ValueError, match="timestamps_ns expected shape"):
        BMDCRoPE(8)(torch.ones((2, 3, 8)), timestamps_ns=torch.ones((2, 2)))
    assert torch.equal(
        BMDCRoPE(8)(torch.ones((2, 3, 8)), timestamps_ns=torch.ones((2, 3), dtype=torch.float64)),
        torch.ones((2, 3, 8)),
    )

    with pytest.raises(ValueError, match="nu_init must be > 1.0"):
        HWtSSADenoiser(8, nu_init=0.9)
    with pytest.raises(ValueError, match="fm8_partition_ids in HWtSSADenoiser requires 2D"):
        HWtSSADenoiser(8)(torch.ones((2, 2, 3, 8)), fm8_partition_ids=torch.tensor([17, 17]))
    # Token-level EraTag shape [N] in HWtSSADenoiser
    assert torch.equal(
        HWtSSADenoiser(8)(torch.ones((3, 8)), era_tags=torch.tensor([1, 0, 1], dtype=torch.long)),
        torch.ones((3, 8)),
    )

    with pytest.raises(ValueError, match="x_raw last dim must be 8"):
        CATTabMEncoder(8).encode_tabular(torch.ones((2, 4)))

    with pytest.raises(ValueError, match="lambda_mix must lie strictly in"):
        CBEAGAbstentionHead(8, lambda_mix=1.0)
    with pytest.raises(ValueError, match="target_y expected shape"):
        CBEAGAbstentionHead(8).evaluate_distributions(torch.ones((3, 8)), target_y=torch.ones((2,)))

    with pytest.raises(ValueError, match="TPeRankLoss expected 2D"):
        TPeRankLoss(8)(torch.ones((2, 3, 8)))

    with pytest.raises(ValueError, match="cvar_alpha must lie in"):
        TCLOOGRPOAdvantage(8, cvar_alpha=1.0)
    with pytest.raises(ValueError, match="step_rewards expected 3D"):
        TCLOOGRPOAdvantage(8).compute_advantages(torch.ones((3, 4)))
    with pytest.raises(ValueError, match="requires group size G >= 3"):
        TCLOOGRPOAdvantage(8).compute_advantages(torch.ones((3, 2, 4)))
    with pytest.raises(ValueError, match="step_drawdowns must match"):
        TCLOOGRPOAdvantage(8).compute_advantages(
            torch.ones((3, 4, 5)), step_drawdowns=torch.ones((3, 4, 4))
        )

    with pytest.raises(ValueError, match="lambda_parseval must be <= 0.35"):
        NSSPGRegenerator(8, lambda_parseval=0.4)
    with pytest.raises(ValueError, match="sigma_cov must be square 2D"):
        NSSPGRegenerator(8).null_space_projector(torch.ones((3, 4)))
    with pytest.raises(ValueError, match="weight must be 2D"):
        NSSPGRegenerator(8).parseval_retract_weight(torch.ones((4,)))
    with pytest.raises(ValueError, match="c must lie in"):
        NSSPGRegenerator.solve_layerwise_cagrad([torch.ones(2)], [torch.ones(2)], c=1.0)
    with pytest.raises(ValueError, match="equal length"):
        NSSPGRegenerator.solve_layerwise_cagrad([torch.ones(2)], [])

    with pytest.raises(ValueError, match="payoff_matrix must be square 2D"):
        CIKNEKernelNashLeague(8).solve_equilibrium(torch.ones((2, 3)), torch.ones((2, 3)))
    with pytest.raises(ValueError, match="kernel_matrix must match"):
        CIKNEKernelNashLeague(8).solve_equilibrium(torch.ones((2, 2)), torch.ones((3, 3)))

    with pytest.raises(ValueError, match="tyler_rho must lie strictly in"):
        DualTRIEWoodburyEstimator(8, tyler_rho=1.0)
    with pytest.raises(ValueError, match="z_panel must be 2D"):
        DualTRIEWoodburyEstimator(8).estimate_tyler_scatter(torch.ones((4,)))

    with pytest.raises(ValueError, match="beta must lie in"):
        MPMuonStep(8, beta=1.0)
    with pytest.raises(ValueError, match="bh_stages must be 0, 1, or 2"):
        MPMuonStep(8, bh_stages=3)
    with pytest.raises(ValueError, match="rho_v must lie in"):
        MPMuonStep(8, rho_v=1.0)
    with pytest.raises(ValueError, match="soft_polar_filter expected 2D"):
        MPMuonStep(8).soft_polar_filter(torch.ones((4,)), theta=0.1)
    with pytest.raises(ValueError, match="grad and prev_momentum must be matching 2D"):
        MPMuonStep(8).compute_update(torch.ones((2, 3)), torch.ones((3, 2)))
    # Tall matrix branch (rows > cols) in soft_polar_filter + tensor prev_innov_var
    mpm = MPMuonStep(8)
    tall_out = mpm.soft_polar_filter(torch.ones((6, 3)), theta=0.1)
    assert tall_out.shape == (6, 3)
    dw_f, _, v_ten = mpm.compute_update(torch.ones((4, 3)), torch.zeros((4, 3)), prev_innov_var=0.5)
    assert dw_f.shape == (4, 3)
    dw_f2, _, _ = mpm.compute_update(torch.ones((4, 3)), torch.zeros((4, 3)), prev_innov_var=v_ten)
    assert dw_f2.shape == (4, 3)

    # Extra branch coverage: HSRNorm block_size=2 with full-shape era_tags, 1D CHHolonic,
    # OPTILOTORouter route_priors & tool_outputs, PHDMTTTMemory 2D delta_t
    hsr_b2_full = HSRNorm(4, block_size=2)
    assert hsr_b2_full.normalize(
        torch.ones((2, 4)), era_tags=torch.tensor([[1, 1, 0, -1], [1, 0, 1, 1]], dtype=torch.long)
    ).shape == (2, 4)
    assert torch.equal(CHHolonicRealHermitian(6)(torch.ones((6,))), torch.ones((6,)))
    opti4 = OPTILOTORouter(8, n_tools=4)
    c_pri = opti4.compute_opti_loto_credits(
        torch.ones((3, 4)),
        torch.tensor([1.0, -0.5, 0.2]),
        fm8_partition_ids=torch.full((3,), 17, dtype=torch.long),
        route_priors=torch.full((4,), 0.25),
    )
    assert c_pri.shape == (4,)
    assert torch.equal(
        opti4(torch.ones((2, 8)), tool_outputs=torch.ones((2, 4, 8))),
        torch.ones((2, 8)),
    )
    assert torch.equal(
        PHDMTTTMemory(8, n_heads=2)(torch.ones((2, 8)), delta_t=torch.ones((2,))),
        torch.ones((2, 8)),
    )

    with pytest.raises(ValueError, match="V15Wave3ArchitectureSuite expected"):
        V15Wave3ArchitectureSuite("F1", d_model=8)(torch.ones((8,)))


# ===========================================================================
# 10. Wave-3 Blocker Closure Regressions (N=4 ISOmHC, Reversed BMDCRoPE,
#     3D Causal+FM-8 HW-tSSA/Suite, Non-CPU/Meta Fault-Mask Firewall)
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=5)
@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    shock_mag=st.floats(min_value=1e3, max_value=1e5, allow_nan=False, allow_infinity=False),
)
def test_property_isomhc_n4_and_all_families_post_adamw_bidirectional_fm8_zero_bleed(
    fam_id: str,
    shock_mag: float,
) -> None:
    """[Neon P0-1 / Carbon P1-02] N == n_streams == 4 must NEVER alias assets to streams."""
    d = 8
    pids = torch.tensor([17, 17, 52, 52], dtype=torch.int64)
    ts_ns = torch.tensor(
        [
            1_672_531_200_000_000_000,
            1_672_617_600_000_000_000,
            1_672_704_000_000_000_000,
            1_672_790_400_000_000_000,
        ],
        dtype=torch.int64,
    )
    cfg = V15Wave3Config(
        d_model=d, n_heads=2, n_streams=4, n_experts=4, top_k=2, n_tools=4, loop_steps=1
    )
    suite = V15Wave3ArchitectureSuite(fam_id, d_model=d, config=cfg)
    iso = ISOmHCResidual(d, n_streams=4)
    x_train = _det_randn((4, d), seed=8101, dtype=torch.float32)

    # 2 genuine AdamW steps so every Single-Zero organ (including iso_mhc & suite) is fully awake!
    for mod in (iso, suite):
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-2)
        mod.train()
        for step_i in range(2):
            opt.zero_grad(set_to_none=True)
            x_s = x_train + 0.1 * float(step_i)
            out_s = (
                mod(x_s)
                if isinstance(mod, ISOmHCResidual)
                else mod(x_s, fm8_partition_ids=pids, timestamps_ns=ts_ns)
            )
            (out_s * _det_randn((4, d), seed=8120 + step_i, dtype=torch.float32)).sum().backward()
            if isinstance(mod, ISOmHCResidual):
                assert mod.stream_lift.weight.grad is not None
                assert mod.stream_collapse.weight.grad is not None
            opt.step()
        mod.eval()

    x_base = _det_randn((4, d), seed=8150, dtype=torch.float32)
    # Direction A: shock bucket 52 (rows 2..3) -> check bucket 17 (rows 0..1) == 0.000e+00
    x_sh52 = x_base.clone()
    x_sh52[2:] = x_sh52[2:] + shock_mag
    # Direction B (reversed): shock bucket 17 (rows 0..1) -> check bucket 52 == 0.000e+00
    x_sh17 = x_base.clone()
    x_sh17[:2] = x_sh17[:2] + shock_mag

    for mod in (iso, suite):
        for x_pert, check_slice, shock_slice in (
            (x_sh52, slice(0, 2), slice(2, 4)),
            (x_sh17, slice(2, 4), slice(0, 2)),
        ):
            xa = x_base.clone().requires_grad_(True)
            xb = x_pert.clone().requires_grad_(True)
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
                if isinstance(mod, ISOmHCResidual):
                    ya = mod(xa)
                    yb = mod(xb)
                else:
                    ya = mod(xa, fm8_partition_ids=pids, timestamps_ns=ts_ns)
                    yb = mod(xb, fm8_partition_ids=pids, timestamps_ns=ts_ns)
                ya[check_slice].sum().backward()
                yb[check_slice].sum().backward()
            assert guard.clean
            assert torch.equal(ya[check_slice].detach(), yb[check_slice].detach())
            assert xa.grad is not None and xb.grad is not None
            assert torch.equal(xa.grad[check_slice], xb.grad[check_slice])
            assert float(xa.grad[shock_slice].abs().max()) == 0.0
            assert float(xb.grad[shock_slice].abs().max()) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=5)
@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    pad0_ts_delta=st.integers(min_value=1, max_value=50_000),
)
def test_property_bmdc_rope_reversed_17_to_35_and_pad0_timestamps_post_adamw_zero_bleed(
    fam_id: str,
    pad0_ts_delta: int,
) -> None:
    """[Carbon P1-01] 2D BMDCRoPE never cumsums across assets or anchors civil time to row 0."""
    d = 8
    cfg = V15Wave3Config(
        d_model=d, n_heads=2, n_streams=4, n_experts=4, top_k=2, n_tools=4, loop_steps=1
    )
    suite = V15Wave3ArchitectureSuite(fam_id, d_model=d, config=cfg)
    pids_a = torch.tensor([17, 17, 35, 35, -1, -1], dtype=torch.int64)
    ts_a = torch.tensor(
        [
            1_672_531_200_000_000_000,
            1_672_531_200_000_000_000,
            1_672_617_600_000_000_000,
            1_672_617_600_000_000_000,
            1_672_704_000_000_000_000,
            1_672_704_000_000_000_000,
        ],
        dtype=torch.int64,
    )
    opt = torch.optim.AdamW(suite.parameters(), lr=1e-2)
    suite.train()
    x_tr = _det_randn((6, d), seed=8201, dtype=torch.float32)
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out_s = suite(x_tr + 0.05 * float(step_i), fm8_partition_ids=pids_a, timestamps_ns=ts_a)
        (out_s * _det_randn((6, d), seed=8210 + step_i, dtype=torch.float32)).sum().backward()
        opt.step()
    suite.eval()

    # Case 1: Reversed shock on earlier bucket 17 (rows 0..1) -> check later bucket 35 (rows 2..3)
    x_base = _det_randn((6, d), seed=8250, dtype=torch.float32)
    x_sh17 = x_base.clone()
    x_sh17[:2] = x_sh17[:2] + 1e4
    xa = x_base.clone().requires_grad_(True)
    xb = x_sh17.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        ya = suite(xa, fm8_partition_ids=pids_a, timestamps_ns=ts_a)
        yb = suite(xb, fm8_partition_ids=pids_a, timestamps_ns=ts_a)
        ya[2:4].sum().backward()
        yb[2:4].sum().backward()
    assert guard.clean
    assert torch.equal(ya[2:4].detach(), yb[2:4].detach())
    assert xa.grad is not None and xb.grad is not None
    assert torch.equal(xa.grad[2:4], xb.grad[2:4])
    assert float(xa.grad[:2].abs().max()) == 0.0
    assert float(xb.grad[:2].abs().max()) == 0.0

    # Case 2: PAD=-1 at row 0 with shocked timestamps_ns[0] -> 0.000e+00 bleed to active rows 1..4
    pids_pad0 = torch.tensor([-1, 17, 17, 35, 35, -1], dtype=torch.int64)
    ts_pad0_a = ts_a.clone()
    ts_pad0_b = ts_a.clone()
    ts_pad0_b[0] = ts_pad0_b[0] + pad0_ts_delta * 86_400_000_000_000
    x_p0_a = x_base.clone().requires_grad_(True)
    x_p0_b = x_base.clone()
    x_p0_b[0] = float("nan")
    x_p0_b = x_p0_b.requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard2:
        ypa = suite(x_p0_a, fm8_partition_ids=pids_pad0, timestamps_ns=ts_pad0_a)
        ypb = suite(x_p0_b, fm8_partition_ids=pids_pad0, timestamps_ns=ts_pad0_b)
        ypa[1:5].sum().backward()
        ypb[1:5].sum().backward()
    assert guard2.clean
    assert torch.equal(ypa[1:5].detach(), ypb[1:5].detach())
    assert float(ypb[0].detach().abs().max()) == 0.0
    assert x_p0_a.grad is not None and x_p0_b.grad is not None
    assert torch.equal(x_p0_a.grad[1:5], x_p0_b.grad[1:5])
    assert float(x_p0_b.grad[0].abs().max()) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=5)
@given(
    fam_id=st.sampled_from(list(CANONICAL_FIVE_FAMILIES)),
    cut_t=st.integers(min_value=1, max_value=3),
)
def test_property_3d_hwtssa_and_suite_strict_causal_prefix_and_fm8_zero_bleed(
    fam_id: str,
    cut_t: int,
) -> None:
    """[Carbon P2-01] 3D [N, T, D] inputs enforce strict causality along T and FM-8=0.000e+00."""
    d = 8
    n_assets, t_len = 4, 4  # Both N=4 and T=4 hit n_streams=4 simultaneously!
    pids = torch.tensor([17, 17, 35, -1], dtype=torch.int64)
    cfg = V15Wave3Config(
        d_model=d, n_heads=2, n_streams=4, n_experts=4, top_k=2, n_tools=4, loop_steps=1
    )
    suite = V15Wave3ArchitectureSuite(fam_id, d_model=d, config=cfg)
    hw = HWtSSADenoiser(d, weiszfeld_iters=2)

    x_tr = _det_randn((n_assets, t_len, d), seed=8301, dtype=torch.float32)
    for mod in (hw, suite):
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-2)
        mod.train()
        for step_i in range(2):
            opt.zero_grad(set_to_none=True)
            out_s = mod(x_tr + 0.05 * float(step_i), fm8_partition_ids=pids)
            (
                out_s * _det_randn((n_assets, t_len, d), seed=8320 + step_i, dtype=torch.float32)
            ).sum().backward()
            opt.step()
        mod.eval()

    x_base = _det_randn((n_assets, t_len, d), seed=8350, dtype=torch.float32)
    # Future shock at t >= cut_t must cause 0.000e+00 change at t < cut_t (fwd & bwd!)
    x_fut = x_base.clone()
    x_fut[:, cut_t:, :] = x_fut[:, cut_t:, :] + 1e4
    # Cross-bucket shock on bucket 17 (rows 0..1) must cause 0.000e+00 change in bucket 35 (row 2)
    x_b17 = x_base.clone()
    x_b17[:2, :, :] = x_b17[:2, :, :] + 1e4
    x_b17[3, :, :] = float("nan")

    for mod in (hw, suite):
        xa = x_base.clone().requires_grad_(True)
        xf = x_fut.clone().requires_grad_(True)
        xb = x_b17.clone().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            ya = mod(xa, fm8_partition_ids=pids)
            yf = mod(xf, fm8_partition_ids=pids)
            yb = mod(xb, fm8_partition_ids=pids)
            ya[:, :cut_t, :].sum().backward()
            yf[:, :cut_t, :].sum().backward()
        assert guard.clean
        assert torch.equal(ya[:, :cut_t, :].detach(), yf[:, :cut_t, :].detach())
        assert xa.grad is not None and xf.grad is not None
        assert torch.equal(xa.grad[:, :cut_t, :], xf.grad[:, :cut_t, :])
        assert float(xa.grad[:, cut_t:, :].abs().max()) == 0.0
        assert float(xf.grad[:, cut_t:, :].abs().max()) == 0.0

        # FM-8 bucket 17 shock + PAD=-1 NaN -> 0.000e+00 change on bucket 35 (row 2) & PAD=0
        assert torch.equal(ya[2].detach(), yb[2].detach())
        assert float(yb[3].detach().abs().max()) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    bad_fm8=st.sampled_from([-5, -2, 0, 19, 33, 64, 128, 255]),
    bad_era=st.sampled_from([-99, -2, 2, 17, 99]),
)
def test_property_non_cpu_and_meta_fault_mask_firewall_zero_sync(
    bad_fm8: int,
    bad_era: int,
) -> None:
    """[Carbon P1-03] Non-CPU/meta firewall flags Chimera FM-8 & OOR EraTag with 0 host syncs."""
    # 1. Exact concrete verification of the non-CPU mask logic + out_err_flag + strict_device_check
    _, _, legal_bool = w3._get_fm8_luts(torch.device("cpu"))
    part_mix = torch.tensor([17, -1, bad_fm8, 35, 52], dtype=torch.long)
    err_flag = torch.zeros((1,), dtype=torch.int32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_c:
        vp, p_safe, fm8_fault = w3._compute_fm8_non_cpu_masks(part_mix, legal_bool)
        w3._latch_out_err_flag_zero_sync(fm8_fault, err_flag, bit=1)
        era_mix = torch.tensor([[-1, 0, 1, bad_era]], dtype=torch.long)
        tags_safe, era_fault = w3._compute_era_non_cpu_masks(era_mix)
        w3._latch_out_err_flag_zero_sync(era_fault, err_flag, bit=2)
    assert guard_c.clean
    assert torch.equal(vp, torch.tensor([True, False, False, True, True]))
    assert torch.equal(p_safe, torch.tensor([17, 0, 0, 35, 52]))
    assert torch.equal(fm8_fault, torch.tensor([False, False, True, False, False]))
    assert torch.equal(era_fault, torch.tensor([[False, False, False, True]]))
    assert torch.equal(tags_safe, torch.tensor([[-1, 0, 1, -1]]))
    assert int(err_flag.item()) == 3  # Both bit 1 (FM-8) and bit 2 (EraTag) latched!

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_chk:
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            strict_device_check(fm8_fault, "ILLEGAL_FM8_PARTITION_ID")
        with pytest.raises(ValueError, match="ILLEGAL_ERA_TAG"):
            strict_device_check(era_fault, "ILLEGAL_ERA_TAG")
        # Clean masks pass strict_device_check with 0 host syncs
        strict_device_check(torch.zeros((4,), dtype=torch.bool), "should not raise")
    assert guard_chk.clean

    # 2. Live `meta` tensor execution through validators & V15Wave3ArchitectureSuite (0 host syncs!)
    meta_dev = torch.device("meta")
    m_pids = torch.empty((4,), dtype=torch.int64, device=meta_dev)
    m_era = torch.empty((4, 8), dtype=torch.int64, device=meta_dev)
    m_err = torch.empty((1,), dtype=torch.int32, device=meta_dev)
    cfg = V15Wave3Config(
        d_model=8, n_heads=2, n_streams=4, n_experts=4, top_k=2, n_tools=4, loop_steps=1
    )
    m_suite = V15Wave3ArchitectureSuite("F1", d_model=8, config=cfg).to(device=meta_dev)
    m_h = torch.empty((4, 8), dtype=torch.float32, device=meta_dev)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_m:
        m_vp, m_ps, m_ff = validate_fm8_128_with_fault_mask(m_pids, 4, meta_dev, out_err_flag=m_err)
        m_ts, m_ef = validate_era_tags_with_fault_mask(m_era, (4, 8), meta_dev, out_err_flag=m_err)
        m_out = m_suite(m_h, fm8_partition_ids=m_pids, era_tags=m_era, out_err_flag=m_err)
        m_suite.strict_device_check()
    assert guard_m.clean
    assert m_vp.device.type == "meta" and m_ps.shape == (4,) and m_ff.dtype == torch.bool
    assert m_ts.device.type == "meta" and m_ef.shape == (4, 8) and m_ef.dtype == torch.bool
    assert m_out.device.type == "meta" and m_out.shape == (4, 8) and m_out.dtype == torch.float32
    assert m_suite.last_device_fault_mask is not None
    assert m_suite.last_device_fault_mask.device.type == "meta"
    assert m_suite.last_device_fault_mask.shape == (4, 8)

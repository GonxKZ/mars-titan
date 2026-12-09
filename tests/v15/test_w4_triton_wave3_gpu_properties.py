"""Comprehensive GPU (`NVIDIA GB10 sm_121`) + Triple-Arch (`sm_90`/`sm_120`/`sm_121`) + CPU Suite.

Verifies all 5 fused Wave-3 Blackwell IEEE ``FP32`` Triton kernels and pure-IEEE CPU fallbacks in
``mars_titan.v15.kernels.triton_v15_wave3_kernels``:
  1. ``triton_hsr_norm_fp32`` (``HSRNorm``)
  2. ``triton_conic_glu_fp32`` (``ConicGLU``)
  3. ``triton_bmdc_rope_fp32`` (``BMDCRoPE``)
  4. ``triton_iso_mhc_mix_fp32`` (``ISOmHCResidual``)
  5. ``triton_cks_moe_gate_fp32`` & ``triton_cks_moe_route_weights_fp32`` (``CKSMoERouter``)

Verification Gates Covered:
  1. AST purity (0 bare ``ast.Assert`` in prod, 0 lint/type suppression comments in prod & tests,
     0 ``complex*``/sync/``cuSOLVER`` attrs in prod, 0 narrowed FP64->FP32 float literals in
     ``@triton.jit``, 100% ``tl.dot(..., input_precision="ieee")``).
  2. Virgin clean-boot subprocess import (``-B -W error``): 0 PyTorch precision knob mutations
     across all 9 knobs + default dtype + matmul precision, ``cuda.is_initialized() == False``,
     and clean execution when ONLY root ``torch.backends.fp32_precision = 'ieee'`` is set.
  3. Strict ``#1934`` fail-closed runtime + mid-graph ``.backward()`` checks (rejects ``float16``,
     ``bfloat16``, ``float8_e4m3fn``, ``complex64``, ``complex128``, ``autocast``, ``allow_tf32``,
     non-``highest`` matmul precision, all 9 knobs flipped to ``'tf32'``, and ``float64`` on
     explicit ``backend='triton'``).
  4. Triple-architecture ``cuobjdump`` / PTX / SASS verification across ``sm_90`` (H100),
     ``sm_120`` (RTX PRO 6000 Blackwell G4), and ``sm_121`` (NVIDIA GB10): 0 sub-FP32/TF32 MMA
     instructions (``HMMA``/``QMMA``/``GMMA``/``MMA`` = 0), ``STACK = 0 B`` on EVERY kernel
     (including ``HSRNorm`` up to ``BLOCK_B = 2048`` and fused backward epilogues), and
     ``SMEM < 101,376 B``.
  5. Exact differential parity vs eager ``wave3_mathematical_innovations.py`` (forward & backward),
     ``FP64`` ``torch.autograd.gradcheck`` on CPU fallbacks, live ``cuda:0`` ``FP32`` finite-diff
     & ``gradcheck`` parity, non-power-of-2 / non-contiguous / empty shapes, and mathematical
     theorems via deterministic Hypothesis ``@given`` tests.
  6. ``enabled=False => 0.000e+00`` (0 RNG advances), ``FM-8 = 0.000e+00`` + ``PAD=-1`` + Chimera
     rejection/bitmask, ``EraTag == -1 => 0.000e+00`` under ``NaN``/``1e35`` poison, ``0.0000``
     OOD leak, ``0.000e+00`` 2D ``[N, D]`` cross-asset bleed, ``0`` CUDA host syncs
     (``set_sync_debug_mode("error")`` + ``ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True)``),
     and full ``torch.cuda.CUDAGraph`` capture + zero-sync replay (forward & backward).
"""

from __future__ import annotations

import ast
import io
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor
from torch.nn import functional as F

from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.ops.blackwell_async_concurrency import (
    StrictFP32ViolationError,
    _iter_fp32_precision_nodes,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.v15.kernels import triton_v15_wave3_kernels as w4k
from mars_titan.v15.kernels.triton_v15_wave3_kernels import (
    FM8_NUM_BUCKETS,
    LEGAL_FM8_PARTITION_IDS,
    WAVE3_ARCH_SPECS,
    select_wave3_arch_config,
    triton_bmdc_rope_fp32,
    triton_cks_moe_gate_fp32,
    triton_cks_moe_route_weights_fp32,
    triton_conic_glu_fp32,
    triton_hsr_norm_fp32,
    triton_iso_mhc_mix_fp32,
)
from mars_titan.v15.tier_b.wave3_mathematical_innovations import (
    BMDCRoPE,
    CKSMoERouter,
    ConicGLU,
    HSRNorm,
    ISOmHCResidual,
)

try:
    import triton

    _HAS_TRITON = triton is not None
except Exception:
    _HAS_TRITON = False

HAS_CUDA: bool = bool(torch.cuda.is_available())
HAS_CUDA_TRITON: bool = bool(HAS_CUDA and _HAS_TRITON)
CUOBJDUMP_BIN: str | None = shutil.which("cuobjdump") or (
    "/usr/local/cuda/bin/cuobjdump"
    if pathlib.Path("/usr/local/cuda/bin/cuobjdump").is_file()
    else None
)
HAS_CUOBJDUMP: bool = CUOBJDUMP_BIN is not None

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
PROD_FILE: pathlib.Path = REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_wave3_kernels.py"
TEST_FILE: pathlib.Path = pathlib.Path(__file__).resolve()

BACKEND_TARGETS: list[tuple[str, str]] = [("cpu", "cpu")]
if HAS_CUDA_TRITON:
    BACKEND_TARGETS.append(("cuda", "triton"))

LEGAL_FM8_SORTED: tuple[int, ...] = tuple(sorted(LEGAL_FM8_PARTITION_IDS))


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


def _det_randn(
    shape: tuple[int, ...],
    *,
    seed: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randn(shape, generator=gen, dtype=dtype).to(device=device)


def _assert_close(
    actual: Tensor,
    expected: Tensor,
    *,
    atol: float,
    rtol: float,
    label: str,
) -> None:
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert tuple(actual.shape) == tuple(expected.shape), (
        f"{label}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    )
    a64 = actual.detach().to(device="cpu", dtype=torch.float64)
    e64 = expected.detach().to(device="cpu", dtype=torch.float64)
    assert bool(torch.isfinite(a64).all()), f"{label}: non-finite output"
    diff = (a64 - e64).abs()
    bound = atol + rtol * e64.abs()
    if diff.numel() > 0:
        max_excess = float((diff - bound).max())
        assert max_excess <= 0.0, (
            f"{label}: max_abs={float(diff.max()):.3e}, "
            f"max_rel={float((diff / e64.abs().clamp_min(1e-12)).max()):.3e} "
            f"exceeded atol={atol}, rtol={rtol}"
        )


def _central_fd_check_gpu(
    fn_scalar: Callable[[Tensor], Tensor],
    x: Tensor,
    analytic_grad: Tensor,
    *,
    eps: float = 2e-3,
    tol: float = 5e-3,
    max_probes: int = 12,
) -> None:
    """Verify live CUDA FP32 Triton analytical backward via central finite differences."""
    flat_x = x.detach().clone().reshape(-1)
    flat_g = analytic_grad.detach().to(dtype=torch.float64).reshape(-1)
    n = flat_x.numel()
    step = max(1, n // max_probes)
    for idx in range(0, n, step):
        xp = flat_x.clone()
        xm = flat_x.clone()
        xp[idx] = xp[idx] + eps
        xm[idx] = xm[idx] - eps
        fp = float(fn_scalar(xp.view_as(x)).detach().to(dtype=torch.float64).item())
        fm = float(fn_scalar(xm.view_as(x)).detach().to(dtype=torch.float64).item())
        fd = (fp - fm) / (2.0 * eps)
        ag = float(flat_g[idx].item())
        err = abs(ag - fd)
        scale = max(1.0, abs(ag), abs(fd))
        assert err <= tol * scale, (
            f"GPU central-FD mismatch at idx={idx}: analytic={ag:.6e}, fd={fd:.6e}, err={err:.3e}"
        )


# ---------------------------------------------------------------------------
# 1. AST Purity, Zero Narrowed Literals, IEEE tl.dot & Clean-Boot Import
# ---------------------------------------------------------------------------


def test_ast_purity_zero_assert_zero_suppressions_zero_narrowed_literals_and_ieee_dot() -> None:
    prod_src = PROD_FILE.read_text(encoding="utf-8")
    test_src = TEST_FILE.read_text(encoding="utf-8")

    noqa_tag = "no" + "qa"
    type_ign_tag = "type:" + " ignore"
    for label, src in (("prod", prod_src), ("test", test_src)):
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                low = tok.string.lower()
                assert noqa_tag not in low, f"{label} has forbidden noqa comment: {tok.string}"
                assert type_ign_tag not in low, (
                    f"{label} has forbidden type-ignore comment: {tok.string}"
                )

    tree = ast.parse(prod_src, filename=str(PROD_FILE))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare ast.Assert in prod at lines {bare_asserts}"

    forbidden_sync = {"item", "tolist", "cpu", "numpy", "nonzero"}
    forbidden_complex = {
        "complex32",
        "complex64",
        "complex128",
        "cfloat",
        "cdouble",
        "view_as_complex",
        "polar",
    }
    forbidden_linalg = {"svd", "eigh", "eigvalsh", "solve", "solve_ex", "cholesky", "inv", "qr"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_sync, (
                f"Forbidden sync attr {node.attr} L{node.lineno}"
            )
            assert node.attr not in forbidden_complex, (
                f"Forbidden complex attr {node.attr} L{node.lineno}"
            )
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "linalg"
                and node.attr in forbidden_linalg
            ):
                raise AssertionError(
                    f"Forbidden cuSOLVER torch.linalg.{node.attr} at L{node.lineno}"
                )

    narrowed: list[str] = []
    dot_total = 0
    dot_non_ieee: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            is_jit = any(
                (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and d.func.attr == "jit"
                )
                for d in node.decorator_list
            )
            if not is_jit:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    v = sub.value
                    if math.isfinite(v) and v != 0.0 and float(np.float32(v)) != v:
                        narrowed.append(f"{node.name}:L{sub.lineno} {v!r}")
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "dot"
                ):
                    dot_total += 1
                    kw_map = {kw.arg: kw.value for kw in sub.keywords}
                    ip = kw_map.get("input_precision")
                    if not (isinstance(ip, ast.Constant) and ip.value == "ieee"):
                        dot_non_ieee.append(f"{node.name}:L{sub.lineno}")

    assert narrowed == [], f"Narrowed FP64->FP32 float literals in @triton.jit: {narrowed}"
    assert dot_total >= 2, f"Expected >= 2 tl.dot calls, saw {dot_total}"
    assert dot_non_ieee == [], f"Non-IEEE tl.dot calls: {dot_non_ieee}"


def test_virgin_clean_boot_subprocess_zero_knob_mutations_and_cuda_init_false() -> None:
    script = "\n".join(
        [
            "import torch",
            "def snap():",
            "    be = torch.backends",
            "    return (",
            "        torch.cuda.is_initialized(),",
            "        torch.get_default_dtype(),",
            "        torch.get_float32_matmul_precision(),",
            "        be.fp32_precision,",
            "        be.cuda.matmul.fp32_precision,",
            "        be.cudnn.fp32_precision,",
            "        be.cudnn.conv.fp32_precision,",
            "        be.cudnn.rnn.fp32_precision,",
            "        be.mkldnn.fp32_precision,",
            "        be.mkldnn.matmul.fp32_precision,",
            "        be.mkldnn.conv.fp32_precision,",
            "        be.mkldnn.rnn.fp32_precision,",
            "    )",
            "before = snap()",
            "assert before[0] is False",
            "import mars_titan.v15.kernels.triton_v15_wave3_kernels as k",
            "after = snap()",
            "assert before == after, f'Import mutated state: {before} -> {after}'",
            "assert after[0] is False, 'CUDA initialized on import!'",
            "# Verify pure PyTorch 2.14 root-knob-only 'ieee' boot runs all 5 kernels on CPU:",
            "torch.backends.fp32_precision = 'ieee'",
            "x = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)",
            "y1 = k.triton_hsr_norm_fp32(x)",
            "y2 = k.triton_conic_glu_fp32(x, x, 2.0)",
            "up = torch.randn(4, 2, 2, dtype=torch.float32, requires_grad=True)",
            "y3 = k.triton_bmdc_rope_fp32(",
            "    up, torch.zeros(2), torch.zeros(2), torch.ones(1), tau_days=torch.ones(4, 2)",
            ")",
            "stx = torch.randn(4, 4, 8, dtype=torch.float32, requires_grad=True)",
            "y4 = k.triton_iso_mhc_mix_fp32(stx, skew_vec=torch.tensor([0.1, -0.2, 0.3]))",
            "pr, ps = k.triton_cks_moe_gate_fp32(x, -0.1, 0.5, top_k=2)",
            "(y1.sum() + y2.sum() + y3.sum() + y4.sum() + pr.sum() + ps.sum()).backward()",
            "assert torch.cuda.is_initialized() is False",
        ]
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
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
    assert res.returncode == 0, f"Clean-boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


# ---------------------------------------------------------------------------
# 2. Triple-Architecture cuobjdump / PTX / SASS Audit (sm_90, sm_120, sm_121)
# ---------------------------------------------------------------------------


def test_arch_specs_and_config_selector_all_three_targets() -> None:
    assert set(WAVE3_ARCH_SPECS.keys()) == {"sm_90", "sm_120", "sm_121"}
    assert WAVE3_ARCH_SPECS["sm_90"].sm_count == 132
    assert WAVE3_ARCH_SPECS["sm_120"].sm_count == 188
    assert WAVE3_ARCH_SPECS["sm_121"].sm_count == 48
    assert WAVE3_ARCH_SPECS["sm_120"].max_dynamic_smem_bytes < 101_376
    assert WAVE3_ARCH_SPECS["sm_121"].max_dynamic_smem_bytes < 101_376
    for arch in ("sm_90", "sm_120", "sm_121"):
        for kname in (
            "hsr_norm",
            "conic_glu",
            "bmdc_rope",
            "iso_mhc",
            "cks_moe",
            "fp64_safe_rmsnorm",
        ):
            cfg = select_wave3_arch_config(
                kname, arch, n_rows=1024, dim=512, n_streams=4, n_experts=8
            )
            assert cfg.num_warps in (1, 2, 4, 8)
            assert cfg.num_stages >= 1
    with pytest.raises(ValueError, match="Unsupported arch"):
        select_wave3_arch_config("hsr_norm", "sm_70")
    with pytest.raises(ValueError, match="Unknown Wave-3 kernel_name"):
        select_wave3_arch_config("unknown_kernel", "sm_121")


@pytest.mark.skipif(
    not (_HAS_TRITON and HAS_CUOBJDUMP),
    reason="Requires Triton + cuobjdump for triple-arch cubin audit",
)
@pytest.mark.parametrize("arch_num,arch_name", [(90, "sm_90"), (120, "sm_120"), (121, "sm_121")])
def test_triple_arch_cuobjdump_zero_subfp32_mma_zero_stack_spill_and_smem_cap(
    arch_num: int, arch_name: str
) -> None:
    """Compile all 17 Wave-3 kernels (39 specs -> 117 cubins) for sm_90/120/121 via cuobjdump."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    assert CUOBJDUMP_BIN is not None
    bad_ptx_re = re.compile(
        r"\b(mma|wgmma|tcgen05\.mma)\b[^\n]*\b(tf32|bf16|f16|f8|f4|e4m3|e5m2)\b"
    )
    bad_sass_re = re.compile(r"\b(HMMA|QMMA|GMMA|HGMMA|QGMMA|BMMA|IMMA|OMMA|UTCHMMA|UTCQMMA)\b")
    bad_local_re = re.compile(r"\b(STL|LDL)(\.\w+)*\b")
    target = GPUTarget("cuda", arch_num, 32)
    smem_cap = WAVE3_ARCH_SPECS[arch_name].max_dynamic_smem_bytes

    hsr_fwd_sig = {
        "x_ptr": "*fp32",
        "gamma_ptr": "*fp32",
        "theta_ptr": "*fp32",
        "era_ptr": "*i32",
        "out_ptr": "*fp32",
        "t_star_ptr": "*fp32",
        "err_flag_ptr": "*i32",
        "M": "i32",
        "B": "i32",
        "KAPPA_C_F32": "fp32",
        "SQRT_EPS_F32": "fp32",
        "STALE_W_F32": "fp32",
        "NEWTON_ITERS": "i32",
        "BLOCK_SIZE_ARG": "constexpr",
        "HAS_ERA": "constexpr",
        "ERA_FULL_D": "constexpr",
        "HAS_ERR_FLAG": "constexpr",
        "BLOCK_B": "constexpr",
    }
    hsr_bwd_sig = {
        "x_ptr": "*fp32",
        "gamma_ptr": "*fp32",
        "theta_ptr": "*fp32",
        "era_ptr": "*i32",
        "t_star_ptr": "*fp32",
        "dy_ptr": "*fp32",
        "dx_ptr": "*fp32",
        "dgamma_part_ptr": "*fp64",
        "dtheta_part_ptr": "*fp64",
        "M": "i32",
        "B": "i32",
        "KAPPA_C_F32": "fp32",
        "SQRT_EPS_F32": "fp32",
        "STALE_W_F32": "fp32",
        "BLOCK_SIZE_ARG": "constexpr",
        "HAS_ERA": "constexpr",
        "ERA_FULL_D": "constexpr",
        "NEED_DGAMMA": "constexpr",
        "NEED_DTHETA": "constexpr",
        "BLOCK_B": "constexpr",
    }

    cfg_hsr1k = select_wave3_arch_config("hsr_norm", arch_name, dim=1024)
    cfg_hsr2k = select_wave3_arch_config("hsr_norm", arch_name, dim=2048)
    cfg_hsr_b2 = select_wave3_arch_config("hsr_norm", arch_name, dim=512)
    cfg_conic = select_wave3_arch_config("conic_glu", arch_name, n_rows=4096, dim=1024)
    cfg_bmdc = select_wave3_arch_config("bmdc_rope", arch_name, n_rows=1024, dim=128)
    cfg_iso4 = select_wave3_arch_config("iso_mhc", arch_name, dim=1024, n_streams=4)
    cfg_iso16 = select_wave3_arch_config("iso_mhc", arch_name, dim=512, n_streams=16)
    cfg_cks = select_wave3_arch_config("cks_moe", arch_name, n_rows=1024, n_experts=8)

    kernel_specs: list[tuple[str, Any, dict[str, str], dict[str, Any], int, int]] = [
        (
            "hsr_fwd_b1_d1024",
            w4k._hsr_norm_fwd_kernel,
            hsr_fwd_sig,
            {
                "BLOCK_SIZE_ARG": 1,
                "HAS_ERA": True,
                "ERA_FULL_D": False,
                "HAS_ERR_FLAG": True,
                "BLOCK_B": 1024,
            },
            cfg_hsr1k.num_warps,
            cfg_hsr1k.num_stages,
        ),
        (
            "hsr_fwd_b2_d1024",
            w4k._hsr_norm_fwd_kernel,
            hsr_fwd_sig,
            {
                "BLOCK_SIZE_ARG": 2,
                "HAS_ERA": True,
                "ERA_FULL_D": True,
                "HAS_ERR_FLAG": True,
                "BLOCK_B": 512,
            },
            cfg_hsr_b2.num_warps,
            cfg_hsr_b2.num_stages,
        ),
        (
            "hsr_bwd_b1_d1024",
            w4k._hsr_norm_bwd_kernel,
            hsr_bwd_sig,
            {
                "BLOCK_SIZE_ARG": 1,
                "HAS_ERA": True,
                "ERA_FULL_D": False,
                "NEED_DGAMMA": True,
                "NEED_DTHETA": True,
                "BLOCK_B": 1024,
            },
            cfg_hsr1k.num_warps,
            cfg_hsr1k.num_stages,
        ),
        (
            "hsr_bwd_b1_d2048",
            w4k._hsr_norm_bwd_kernel,
            hsr_bwd_sig,
            {
                "BLOCK_SIZE_ARG": 1,
                "HAS_ERA": True,
                "ERA_FULL_D": False,
                "NEED_DGAMMA": True,
                "NEED_DTHETA": True,
                "BLOCK_B": 2048,
            },
            cfg_hsr2k.num_warps,
            cfg_hsr2k.num_stages,
        ),
        (
            "hsr_bwd_b2_d1024",
            w4k._hsr_norm_bwd_kernel,
            hsr_bwd_sig,
            {
                "BLOCK_SIZE_ARG": 2,
                "HAS_ERA": True,
                "ERA_FULL_D": True,
                "NEED_DGAMMA": True,
                "NEED_DTHETA": True,
                "BLOCK_B": 512,
            },
            cfg_hsr_b2.num_warps,
            cfg_hsr_b2.num_stages,
        ),
        (
            "conic_fwd",
            w4k._conic_glu_fwd_kernel,
            {
                "g_ptr": "*fp32",
                "u_ptr": "*fp32",
                "tau_ptr": "*fp32",
                "out_ptr": "*fp32",
                "N_TOTAL": "i32",
                "TAU_SCALAR_F32": "fp32",
                "TAU_IS_TENSOR": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"TAU_IS_TENSOR": True, "BLOCK_N": cfg_conic.block_n},
            cfg_conic.num_warps,
            cfg_conic.num_stages,
        ),
        (
            "conic_bwd",
            w4k._conic_glu_bwd_kernel,
            {
                "g_ptr": "*fp32",
                "u_ptr": "*fp32",
                "tau_ptr": "*fp32",
                "dy_ptr": "*fp32",
                "dg_ptr": "*fp32",
                "du_ptr": "*fp32",
                "dtau_part_ptr": "*fp64",
                "N_TOTAL": "i32",
                "TAU_SCALAR_F32": "fp32",
                "TAU_IS_TENSOR": "constexpr",
                "NEED_DTAU": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"TAU_IS_TENSOR": True, "NEED_DTAU": True, "BLOCK_N": cfg_conic.block_n},
            cfg_conic.num_warps,
            cfg_conic.num_stages,
        ),
        (
            "bmdc_fwd",
            w4k._bmdc_rope_fwd_kernel,
            {
                "u_ptr": "*fp32",
                "tau_hi_ptr": "*fp32",
                "tau_lo_ptr": "*fp32",
                "raw_om_ptr": "*fp32",
                "raw_sig_ptr": "*fp32",
                "theta_gate_ptr": "*fp32",
                "out_ptr": "*fp32",
                "M": "i32",
                "P": "i32",
                "SIGMA_CAP_BITS": "i64",
                "TAU_BROADCAST_P": "constexpr",
                "HAS_TAU_LO": "constexpr",
                "M_TILE": "constexpr",
                "BLOCK_P": "constexpr",
            },
            {
                "TAU_BROADCAST_P": False,
                "HAS_TAU_LO": True,
                "M_TILE": cfg_bmdc.block_m,
                "BLOCK_P": 128,
            },
            cfg_bmdc.num_warps,
            cfg_bmdc.num_stages,
        ),
        (
            "bmdc_bwd",
            w4k._bmdc_rope_bwd_kernel,
            {
                "u_ptr": "*fp32",
                "tau_hi_ptr": "*fp32",
                "tau_lo_ptr": "*fp32",
                "raw_om_ptr": "*fp32",
                "raw_sig_ptr": "*fp32",
                "theta_gate_ptr": "*fp32",
                "dout_ptr": "*fp32",
                "du_ptr": "*fp32",
                "dtau_ptr": "*fp32",
                "domeff_part_ptr": "*fp64",
                "M": "i32",
                "P": "i32",
                "G_M": "i32",
                "SIGMA_CAP_BITS": "i64",
                "TAU_BROADCAST_P": "constexpr",
                "HAS_TAU_LO": "constexpr",
                "NEED_DTAU": "constexpr",
                "NEED_DOMEFF": "constexpr",
                "BLOCK_P": "constexpr",
            },
            {
                "TAU_BROADCAST_P": False,
                "HAS_TAU_LO": True,
                "NEED_DTAU": True,
                "NEED_DOMEFF": True,
                "BLOCK_P": 128,
            },
            cfg_bmdc.num_warps,
            cfg_bmdc.num_stages,
        ),
        (
            "bmdc_param_epilogue",
            w4k._bmdc_rope_param_epilogue_kernel,
            {
                "domeff_part_ptr": "*fp64",
                "raw_om_ptr": "*fp32",
                "raw_sig_ptr": "*fp32",
                "theta_gate_ptr": "*fp32",
                "draw_om_ptr": "*fp32",
                "draw_sig_ptr": "*fp32",
                "dth_part_ptr": "*fp64",
                "G_M": "i32",
                "P": "i32",
                "SIGMA_CAP_BITS": "i64",
                "NEED_DRAW_OM": "constexpr",
                "NEED_DRAW_SIG": "constexpr",
                "NEED_DTH": "constexpr",
                "BLOCK_P": "constexpr",
            },
            {"NEED_DRAW_OM": True, "NEED_DRAW_SIG": True, "NEED_DTH": True, "BLOCK_P": 128},
            2,
            1,
        ),
        (
            "iso_s4_fwd",
            w4k._iso_mhc_s4_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "h_ptr": "*fp32",
                "skew_vec_ptr": "*fp32",
                "rho_ptr": "*fp32",
                "out_ptr": "*fp32",
                "M": "i32",
                "D": "i32",
                "N_D_TILES": "i32",
                "RHO_SCALAR_F32": "fp32",
                "FROM_SKEW_VEC": "constexpr",
                "RHO_IS_TENSOR": "constexpr",
                "BLOCK_D": "constexpr",
            },
            {"FROM_SKEW_VEC": True, "RHO_IS_TENSOR": True, "BLOCK_D": cfg_iso4.block_n},
            cfg_iso4.num_warps,
            cfg_iso4.num_stages,
        ),
        (
            "iso_s4_bwd",
            w4k._iso_mhc_s4_bwd_kernel,
            {
                "x_ptr": "*fp32",
                "dy_ptr": "*fp32",
                "h_ptr": "*fp32",
                "skew_vec_ptr": "*fp32",
                "rho_ptr": "*fp32",
                "dx_ptr": "*fp32",
                "dh_part_ptr": "*fp64",
                "M": "i32",
                "D": "i32",
                "N_D_TILES": "i32",
                "TOTAL_TILES": "i32",
                "RHO_SCALAR_F32": "fp32",
                "FROM_SKEW_VEC": "constexpr",
                "RHO_IS_TENSOR": "constexpr",
                "NEED_DH": "constexpr",
                "BLOCK_D": "constexpr",
            },
            {
                "FROM_SKEW_VEC": True,
                "RHO_IS_TENSOR": True,
                "NEED_DH": True,
                "BLOCK_D": cfg_iso4.block_n,
            },
            cfg_iso4.num_warps,
            cfg_iso4.num_stages,
        ),
        (
            "iso_s4_param_epilogue",
            w4k._iso_mhc_s4_param_epilogue_kernel,
            {
                "dh_part_ptr": "*fp64",
                "skew_vec_ptr": "*fp32",
                "rho_ptr": "*fp32",
                "dskew_ptr": "*fp32",
                "drho_ptr": "*fp32",
                "N_GROUPS": "i32",
                "RHO_SCALAR_BITS": "i64",
                "RHO_IS_TENSOR": "constexpr",
                "NEED_DSKEW": "constexpr",
                "NEED_DRHO": "constexpr",
            },
            {"RHO_IS_TENSOR": True, "NEED_DSKEW": True, "NEED_DRHO": True},
            1,
            1,
        ),
        (
            "iso_small_s",
            w4k._iso_mhc_small_s_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "h_ptr": "*fp32",
                "out_ptr": "*fp32",
                "M": "i32",
                "S": "i32",
                "D": "i32",
                "N_D_TILES": "i32",
                "TRANSPOSE_H": "constexpr",
                "BLOCK_D": "constexpr",
            },
            {"TRANSPOSE_H": False, "BLOCK_D": 256},
            4,
            2,
        ),
        (
            "iso_dot_fwd",
            w4k._iso_mhc_tiled_dot_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "h_ptr": "*fp32",
                "out_ptr": "*fp32",
                "M": "i32",
                "S": "i32",
                "D": "i32",
                "N_D_TILES": "i32",
                "N_S_TILES": "i32",
                "TRANSPOSE_H": "constexpr",
                "BLOCK_S": "constexpr",
                "BLOCK_D": "constexpr",
                "BLOCK_K": "constexpr",
            },
            {"TRANSPOSE_H": False, "BLOCK_S": 16, "BLOCK_D": cfg_iso16.block_n, "BLOCK_K": 16},
            cfg_iso16.num_warps,
            cfg_iso16.num_stages,
        ),
        (
            "iso_dot_dh",
            w4k._iso_mhc_dh_tiled_dot_kernel,
            {
                "dy_ptr": "*fp32",
                "x_ptr": "*fp32",
                "dh_part_ptr": "*fp64",
                "M": "i32",
                "S": "i32",
                "D": "i32",
                "N_S_TILES": "i32",
                "BLOCK_S": "constexpr",
                "BLOCK_D": "constexpr",
            },
            {"BLOCK_S": 16, "BLOCK_D": 64},
            4,
            2,
        ),
        (
            "cks_fwd",
            w4k._cks_moe_gate_fwd_kernel,
            {
                "scores_ptr": "*fp32",
                "tau0_ptr": "*fp32",
                "kappa_ptr": "*fp32",
                "fm8_ptr": "*i64",
                "bias_ptr": "*fp32",
                "p_routed_ptr": "*fp32",
                "p_shared_ptr": "*fp32",
                "lam_ptr": "*fp32",
                "akp1_ptr": "*fp32",
                "idx_kp1_ptr": "*i32",
                "denom_ptr": "*fp32",
                "err_flag_ptr": "*i32",
                "M": "i32",
                "E": "i32",
                "TOP_K": "i32",
                "ROWS_PER_N": "i32",
                "TAU0_SCALAR_F32": "fp32",
                "KAPPA_SCALAR_F32": "fp32",
                "TAU0_IS_TENSOR": "constexpr",
                "KAPPA_IS_TENSOR": "constexpr",
                "HAS_FM8": "constexpr",
                "HAS_BIAS": "constexpr",
                "BIAS_PER_FM8": "constexpr",
                "HAS_ERR_FLAG": "constexpr",
                "BLOCK_M": "constexpr",
                "BLOCK_E": "constexpr",
            },
            {
                "TAU0_IS_TENSOR": True,
                "KAPPA_IS_TENSOR": True,
                "HAS_FM8": True,
                "HAS_BIAS": True,
                "BIAS_PER_FM8": True,
                "HAS_ERR_FLAG": True,
                "BLOCK_M": cfg_cks.block_m,
                "BLOCK_E": cfg_cks.block_n,
            },
            cfg_cks.num_warps,
            cfg_cks.num_stages,
        ),
        (
            "cks_bwd",
            w4k._cks_moe_gate_bwd_kernel,
            {
                "scores_ptr": "*fp32",
                "tau0_ptr": "*fp32",
                "kappa_ptr": "*fp32",
                "fm8_ptr": "*i64",
                "bias_ptr": "*fp32",
                "p_routed_ptr": "*fp32",
                "p_shared_ptr": "*fp32",
                "lam_ptr": "*fp32",
                "akp1_ptr": "*fp32",
                "idx_kp1_ptr": "*i32",
                "denom_ptr": "*fp32",
                "dpr_ptr": "*fp32",
                "dps_ptr": "*fp32",
                "dscores_ptr": "*fp32",
                "dtau0_part_ptr": "*fp64",
                "dkappa_part_ptr": "*fp64",
                "M": "i32",
                "E": "i32",
                "ROWS_PER_N": "i32",
                "TAU0_SCALAR_F32": "fp32",
                "TAU0_IS_TENSOR": "constexpr",
                "HAS_FM8": "constexpr",
                "HAS_BIAS": "constexpr",
                "BIAS_PER_FM8": "constexpr",
                "HAS_DPR": "constexpr",
                "HAS_DPS": "constexpr",
                "NEED_DTAU0": "constexpr",
                "NEED_DKAPPA": "constexpr",
                "BLOCK_M": "constexpr",
                "BLOCK_E": "constexpr",
            },
            {
                "TAU0_IS_TENSOR": True,
                "HAS_FM8": True,
                "HAS_BIAS": True,
                "BIAS_PER_FM8": True,
                "HAS_DPR": True,
                "HAS_DPS": True,
                "NEED_DTAU0": True,
                "NEED_DKAPPA": True,
                "BLOCK_M": cfg_cks.block_m,
                "BLOCK_E": cfg_cks.block_n,
            },
            cfg_cks.num_warps,
            cfg_cks.num_stages,
        ),
    ]

    # Add multi-tile arbitrary-width HSRNorm specs (HAS_ERA=True/False, ERA_FULL_D=True/False)
    # + extreme runtime specs -> 39 specs x 3 arches = 117 cubins verified with 0 sub-FP32 MMA
    # and 0 B stack spill (0 STL/LDL)!
    hsr_tiled_fwd_sig = {k: v for k, v in hsr_fwd_sig.items() if k != "BLOCK_B"}
    hsr_tiled_fwd_sig["TILE_B"] = "constexpr"
    hsr_tiled_bwd_sig = {k: v for k, v in hsr_bwd_sig.items() if k != "BLOCK_B"}
    hsr_tiled_bwd_sig["TILE_B"] = "constexpr"
    cks_fwd_sig = kernel_specs[-2][2]
    cks_bwd_sig = kernel_specs[-1][2]
    iso_small_sig = kernel_specs[13][2]
    iso_dot_sig = kernel_specs[14][2]

    kernel_specs.extend(
        [
            (
                "hsr_fwd_b1_d2048",
                w4k._hsr_norm_fwd_kernel,
                hsr_fwd_sig,
                {
                    "BLOCK_SIZE_ARG": 1,
                    "HAS_ERA": True,
                    "ERA_FULL_D": False,
                    "HAS_ERR_FLAG": True,
                    "BLOCK_B": 2048,
                },
                cfg_hsr2k.num_warps,
                cfg_hsr2k.num_stages,
            ),
            (
                "hsr_bwd_b1_d2048_noera",
                w4k._hsr_norm_bwd_kernel,
                hsr_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 1,
                    "HAS_ERA": False,
                    "ERA_FULL_D": False,
                    "NEED_DGAMMA": True,
                    "NEED_DTHETA": True,
                    "BLOCK_B": 2048,
                },
                cfg_hsr2k.num_warps,
                cfg_hsr2k.num_stages,
            ),
            (
                "hsr_bwd_b2_d1024_noera",
                w4k._hsr_norm_bwd_kernel,
                hsr_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 2,
                    "HAS_ERA": False,
                    "ERA_FULL_D": False,
                    "NEED_DGAMMA": True,
                    "NEED_DTHETA": True,
                    "BLOCK_B": 512,
                },
                cfg_hsr_b2.num_warps,
                cfg_hsr_b2.num_stages,
            ),
            (
                "hsr_tiled_fwd_b1",
                w4k._hsr_norm_fwd_tiled_kernel,
                hsr_tiled_fwd_sig,
                {
                    "BLOCK_SIZE_ARG": 1,
                    "HAS_ERA": True,
                    "ERA_FULL_D": False,
                    "HAS_ERR_FLAG": True,
                    "TILE_B": 1024,
                },
                8,
                1,
            ),
            (
                "hsr_tiled_fwd_b1_noera",
                w4k._hsr_norm_fwd_tiled_kernel,
                hsr_tiled_fwd_sig,
                {
                    "BLOCK_SIZE_ARG": 1,
                    "HAS_ERA": False,
                    "ERA_FULL_D": False,
                    "HAS_ERR_FLAG": False,
                    "TILE_B": 1024,
                },
                8,
                1,
            ),
            (
                "hsr_tiled_fwd_b2",
                w4k._hsr_norm_fwd_tiled_kernel,
                hsr_tiled_fwd_sig,
                {
                    "BLOCK_SIZE_ARG": 2,
                    "HAS_ERA": True,
                    "ERA_FULL_D": True,
                    "HAS_ERR_FLAG": True,
                    "TILE_B": 512,
                },
                4,
                1,
            ),
            (
                "hsr_tiled_fwd_b2_noera",
                w4k._hsr_norm_fwd_tiled_kernel,
                hsr_tiled_fwd_sig,
                {
                    "BLOCK_SIZE_ARG": 2,
                    "HAS_ERA": False,
                    "ERA_FULL_D": False,
                    "HAS_ERR_FLAG": False,
                    "TILE_B": 512,
                },
                4,
                1,
            ),
            (
                "hsr_tiled_bwd_b1",
                w4k._hsr_norm_bwd_tiled_kernel,
                hsr_tiled_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 1,
                    "HAS_ERA": True,
                    "ERA_FULL_D": False,
                    "NEED_DGAMMA": True,
                    "NEED_DTHETA": True,
                    "TILE_B": 1024,
                },
                8,
                1,
            ),
            (
                "hsr_tiled_bwd_b1_noera",
                w4k._hsr_norm_bwd_tiled_kernel,
                hsr_tiled_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 1,
                    "HAS_ERA": False,
                    "ERA_FULL_D": False,
                    "NEED_DGAMMA": True,
                    "NEED_DTHETA": True,
                    "TILE_B": 1024,
                },
                8,
                1,
            ),
            (
                "hsr_tiled_bwd_b2",
                w4k._hsr_norm_bwd_tiled_kernel,
                hsr_tiled_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 2,
                    "HAS_ERA": True,
                    "ERA_FULL_D": True,
                    "NEED_DGAMMA": True,
                    "NEED_DTHETA": True,
                    "TILE_B": 512,
                },
                8,
                1,
            ),
            (
                "hsr_tiled_bwd_b2_erablk",
                w4k._hsr_norm_bwd_tiled_kernel,
                hsr_tiled_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 2,
                    "HAS_ERA": True,
                    "ERA_FULL_D": False,
                    "NEED_DGAMMA": True,
                    "NEED_DTHETA": True,
                    "TILE_B": 512,
                },
                8,
                1,
            ),
            (
                "hsr_tiled_bwd_b2_noera",
                w4k._hsr_norm_bwd_tiled_kernel,
                hsr_tiled_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 2,
                    "HAS_ERA": False,
                    "ERA_FULL_D": False,
                    "NEED_DGAMMA": True,
                    "NEED_DTHETA": True,
                    "TILE_B": 512,
                },
                8,
                1,
            ),
            (
                "hsr_tiled_bwd_b2_nograd",
                w4k._hsr_norm_bwd_tiled_kernel,
                hsr_tiled_bwd_sig,
                {
                    "BLOCK_SIZE_ARG": 2,
                    "HAS_ERA": False,
                    "ERA_FULL_D": False,
                    "NEED_DGAMMA": False,
                    "NEED_DTHETA": False,
                    "TILE_B": 512,
                },
                8,
                1,
            ),
            (
                "iso_small_s_tr",
                w4k._iso_mhc_small_s_fwd_kernel,
                iso_small_sig,
                {"TRANSPOSE_H": True, "BLOCK_D": 256},
                4,
                2,
            ),
            (
                "iso_dot_bwd_dx",
                w4k._iso_mhc_tiled_dot_fwd_kernel,
                iso_dot_sig,
                {
                    "TRANSPOSE_H": True,
                    "BLOCK_S": 16,
                    "BLOCK_D": cfg_iso16.block_n,
                    "BLOCK_K": 16,
                },
                cfg_iso16.num_warps,
                cfg_iso16.num_stages,
            ),
        ]
    )
    for e_ext in (128, 512, 1024):
        cfg_ext = select_wave3_arch_config("cks_moe", arch_name, n_rows=1024, n_experts=e_ext)
        kernel_specs.append(
            (
                f"cks_fwd_e{e_ext}",
                w4k._cks_moe_gate_fwd_kernel,
                cks_fwd_sig,
                {
                    "TAU0_IS_TENSOR": True,
                    "KAPPA_IS_TENSOR": True,
                    "HAS_FM8": True,
                    "HAS_BIAS": True,
                    "BIAS_PER_FM8": True,
                    "HAS_ERR_FLAG": True,
                    "BLOCK_M": cfg_ext.block_m,
                    "BLOCK_E": cfg_ext.block_n,
                },
                cfg_ext.num_warps,
                cfg_ext.num_stages,
            )
        )
        kernel_specs.append(
            (
                f"cks_bwd_e{e_ext}",
                w4k._cks_moe_gate_bwd_kernel,
                cks_bwd_sig,
                {
                    "TAU0_IS_TENSOR": True,
                    "HAS_FM8": True,
                    "HAS_BIAS": True,
                    "BIAS_PER_FM8": True,
                    "HAS_DPR": True,
                    "HAS_DPS": True,
                    "NEED_DTAU0": True,
                    "NEED_DKAPPA": True,
                    "BLOCK_M": cfg_ext.block_m,
                    "BLOCK_E": cfg_ext.block_n,
                },
                cfg_ext.num_warps,
                cfg_ext.num_stages,
            )
        )

    cfg_rms = select_wave3_arch_config("fp64_safe_rmsnorm", arch_name, n_rows=2048, dim=2048)
    rms_fwd_base_sig = {
        "x_ptr": "*fp32",
        "w_ptr": "*fp32",
        "r_hi_ptr": "*fp64",
        "r_lo_ptr": "*fp64",
        "nsq_hi_ptr": "*fp64",
        "nsq_lo_ptr": "*fp64",
        "flags_ptr": "*i32",
        "M": "i32",
        "D": "i32",
        "eps_bits_i64": "i64",
        "OUT_FP64": "constexpr",
        "TILE_D": "constexpr",
    }
    rms_dx_base_sig = {
        "x_ptr": "*fp32",
        "w_ptr": "*fp32",
        "r_hi_ptr": "*fp64",
        "r_lo_ptr": "*fp64",
        "nsq_hi_ptr": "*fp64",
        "nsq_lo_ptr": "*fp64",
        "flags_ptr": "*i32",
        "dx_ptr": "*fp32",
        "M": "i32",
        "D": "i32",
        "eps_bits_i64": "i64",
        "DX_FP64": "constexpr",
        "TILE_D": "constexpr",
    }
    rms_dw_base_sig = {
        "x_ptr": "*fp32",
        "r_hi_ptr": "*fp64",
        "r_lo_ptr": "*fp64",
        "flags_ptr": "*i32",
        "dw_ptr": "*fp32",
        "M": "i32",
        "D": "i32",
        "DW_FP64": "constexpr",
        "TILE_M": "constexpr",
        "TILE_D": "constexpr",
    }
    kernel_specs.extend(
        [
            (
                "rmsnorm_efdd_fwd_fp32",
                w4k._rmsnorm_efdd_fwd_kernel,
                {"out_ptr": "*fp32", **rms_fwd_base_sig},
                {"OUT_FP64": False, "TILE_D": cfg_rms.block_n},
                cfg_rms.num_warps,
                cfg_rms.num_stages,
            ),
            (
                "rmsnorm_efdd_fwd_fp64",
                w4k._rmsnorm_efdd_fwd_kernel,
                {"out_ptr": "*fp64", **rms_fwd_base_sig},
                {"OUT_FP64": True, "TILE_D": cfg_rms.block_n},
                cfg_rms.num_warps,
                cfg_rms.num_stages,
            ),
            (
                "rmsnorm_efdd_bwd_dx_dy32",
                w4k._rmsnorm_efdd_bwd_dx_kernel,
                {"dy_ptr": "*fp32", **rms_dx_base_sig},
                {"DX_FP64": False, "TILE_D": cfg_rms.block_n},
                cfg_rms.num_warps,
                cfg_rms.num_stages,
            ),
            (
                "rmsnorm_efdd_bwd_dx_dy64",
                w4k._rmsnorm_efdd_bwd_dx_kernel,
                {"dy_ptr": "*fp64", **rms_dx_base_sig},
                {"DX_FP64": False, "TILE_D": cfg_rms.block_n},
                cfg_rms.num_warps,
                cfg_rms.num_stages,
            ),
            (
                "rmsnorm_efdd_bwd_dw_dy32",
                w4k._rmsnorm_efdd_bwd_dw_kernel,
                {"dy_ptr": "*fp32", **rms_dw_base_sig},
                {"DW_FP64": False, "TILE_M": cfg_rms.block_m, "TILE_D": cfg_rms.block_k},
                cfg_rms.num_warps,
                cfg_rms.num_stages,
            ),
            (
                "rmsnorm_efdd_bwd_dw_dy64",
                w4k._rmsnorm_efdd_bwd_dw_kernel,
                {"dy_ptr": "*fp64", **rms_dw_base_sig},
                {"DW_FP64": False, "TILE_M": cfg_rms.block_m, "TILE_D": cfg_rms.block_k},
                cfg_rms.num_warps,
                cfg_rms.num_stages,
            ),
        ]
    )

    assert len(kernel_specs) == 45, f"Expected 45 specs/arch (135 cubins), got {len(kernel_specs)}"

    for label, fn, sig, cst, n_warps, n_stages in kernel_specs:
        comp = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=cst),
            target=target,
            options={"num_warps": n_warps, "num_stages": n_stages},
        )
        ptx_hits = bad_ptx_re.findall(comp.asm["ptx"])
        assert ptx_hits == [], f"{arch_name} {label} emitted forbidden PTX MMA: {ptx_hits}"
        smem = int(comp.metadata.shared)
        assert smem <= smem_cap, f"{arch_name} {label} SMEM={smem} > cap={smem_cap}"
        if arch_num >= 120:
            assert smem < 101_376, f"{arch_name} {label} SMEM={smem} >= 101376"
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as tf:
            tf.write(comp.asm["cubin"])
            tf.flush()
            res_u = subprocess.run(
                [CUOBJDUMP_BIN, "-res-usage", tf.name],
                capture_output=True,
                text=True,
                check=True,
            )
            res_s = subprocess.run(
                [CUOBJDUMP_BIN, "-sass", tf.name],
                capture_output=True,
                text=True,
                check=True,
            )
        m_stack = re.search(r"STACK:(\d+)", res_u.stdout)
        assert m_stack is not None, f"{arch_name} {label}: missing STACK in {res_u.stdout}"
        assert int(m_stack.group(1)) == 0, f"{arch_name} {label} spilled stack: {res_u.stdout}"
        sass_hits = bad_sass_re.findall(res_s.stdout)
        assert sass_hits == [], f"{arch_name} {label} emitted sub-FP32 SASS MMA: {sass_hits}"
        local_hits = bad_local_re.findall(res_s.stdout)
        assert local_hits == [], f"{arch_name} {label} emitted local-mem spill ops: {local_hits}"


# ---------------------------------------------------------------------------
# 3. Strict `#1934` 9-Knob Fail-Closed Runtime & Mid-Graph Backward Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_1934_rejects_bad_dtypes_autocast_9knobs_and_midgraph_backward(
    device_str: str, backend: str
) -> None:
    x = _det_randn((8, 16), seed=1934, device=device_str)
    g = _det_randn((8, 16), seed=1935, device=device_str)
    u = _det_randn((8, 16), seed=1936, device=device_str)
    up = _det_randn((8, 4, 2), seed=1937, device=device_str)
    tau_d = _det_randn((8, 4), seed=1938, device=device_str)
    rom = torch.zeros((4,), device=device_str, dtype=torch.float32)
    rsig = torch.zeros((4,), device=device_str, dtype=torch.float32)
    thg = torch.ones((1,), device=device_str, dtype=torch.float32)
    stx = _det_randn((8, 4, 16), seed=1939, device=device_str)
    skv = torch.tensor([0.2, -0.1, 0.3], device=device_str, dtype=torch.float32)
    sc = _det_randn((8, 6), seed=1940, device=device_str)

    bad_dtypes: list[torch.dtype] = [
        torch.float16,
        torch.bfloat16,
        torch.complex64,
        torch.complex128,
        torch.int64,
    ]
    if hasattr(torch, "float8_e4m3fn"):
        bad_dtypes.append(torch.float8_e4m3fn)

    for bad_dt in bad_dtypes:
        bx = x.to(dtype=bad_dt)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            triton_hsr_norm_fp32(bx, backend=backend)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            triton_conic_glu_fp32(bx, u, 2.0, backend=backend)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            triton_bmdc_rope_fp32(
                up.to(dtype=bad_dt), rom, rsig, thg, tau_days=tau_d, backend=backend
            )
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            triton_iso_mhc_mix_fp32(stx.to(dtype=bad_dt), skew_vec=skv, backend=backend)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            triton_cks_moe_gate_fp32(sc.to(dtype=bad_dt), -0.1, 0.5, top_k=2, backend=backend)

    # Explicit backend="triton" rejects float64
    if backend == "triton":
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            triton_hsr_norm_fp32(x.to(torch.float64), backend="triton")

    # Active autocast rejected fail-closed
    ac_dev = "cuda" if device_str == "cuda" else "cpu"
    with torch.amp.autocast(device_type=ac_dev, dtype=torch.bfloat16):
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            triton_hsr_norm_fp32(x, backend=backend)
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            triton_conic_glu_fp32(g, u, 2.0, backend=backend)
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            triton_bmdc_rope_fp32(up, rom, rsig, thg, tau_days=tau_d, backend=backend)
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            triton_iso_mhc_mix_fp32(stx, skew_vec=skv, backend=backend)
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            triton_cks_moe_gate_fp32(sc, -0.1, 0.5, top_k=2, backend=backend)

    # All 9 PyTorch 2.14 fp32_precision knobs flipped to 'tf32' rejected fail-closed
    for _lbl, node in _iter_fp32_precision_nodes():
        if node is None:
            continue
        try:
            node.fp32_precision = "tf32"
        except (AttributeError, RuntimeError):
            continue
        try:
            with pytest.raises(
                StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
            ):
                triton_conic_glu_fp32(g, u, 2.0, backend=backend)
        finally:
            _reset_ieee_knobs()

    # Mid-graph backward drift caught fail-closed across all 5 kernels!
    xg = x.detach().clone().requires_grad_(True)
    gg = g.detach().clone().requires_grad_(True)
    ug = u.detach().clone().requires_grad_(True)
    upg = up.detach().clone().requires_grad_(True)
    stxg = stx.detach().clone().requires_grad_(True)
    scg = sc.detach().clone().requires_grad_(True)
    outs = [
        triton_hsr_norm_fp32(xg, backend=backend).sum(),
        triton_conic_glu_fp32(gg, ug, 2.0, backend=backend).sum(),
        triton_bmdc_rope_fp32(upg, rom, rsig, thg, tau_days=tau_d, backend=backend).sum(),
        triton_iso_mhc_mix_fp32(stxg, skew_vec=skv, backend=backend).sum(),
        triton_cks_moe_gate_fp32(scg, -0.1, 0.5, top_k=2, backend=backend)[0].sum(),
    ]
    for loss_t in outs:
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            with pytest.raises(
                StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
            ):
                loss_t.backward()
        finally:
            _reset_ieee_knobs()


def test_strict_validation_errors_tight_matches() -> None:
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(TypeError, match="enabled must be a strict bool"):
        triton_hsr_norm_fp32(x, enabled=1)
    with pytest.raises(ValueError, match="block_size must be 1 or 2"):
        triton_hsr_norm_fp32(x, block_size=4)
    with pytest.raises(ValueError, match="divisible by block_size=2"):
        triton_hsr_norm_fp32(torch.randn(4, 5), block_size=2)
    with pytest.raises(ValueError, match="kappa_c must be finite and > 0"):
        triton_hsr_norm_fp32(x, kappa_c=-1.0)
    with pytest.raises(ValueError, match="g and u shapes must match"):
        triton_conic_glu_fp32(x, torch.randn(4, 6), 2.0)
    with pytest.raises(ValueError, match="tau must be finite and > 0"):
        triton_conic_glu_fp32(x, x, 0.0)
    with pytest.raises(ValueError, match="trailing dim 2"):
        triton_bmdc_rope_fp32(
            torch.randn(4, 2, 3),
            torch.zeros(2),
            torch.zeros(2),
            torch.ones(1),
            tau_days=torch.ones(4, 2),
        )
    with pytest.raises(ValueError, match="Pass either tau_days OR dual-clock"):
        triton_bmdc_rope_fp32(
            torch.randn(4, 2, 2),
            torch.zeros(2),
            torch.zeros(2),
            torch.ones(1),
            tau_days=torch.ones(4, 2),
            timestamps_ns=torch.zeros(4, dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="Provide exactly one of skew_vec, skew_mat, or h_res"):
        triton_iso_mhc_mix_fp32(torch.randn(4, 4, 8))
    with pytest.raises(ValueError, match="rho must be in"):
        triton_iso_mhc_mix_fp32(torch.randn(4, 4, 8), skew_vec=torch.zeros(3), rho=1.5)
    with pytest.raises(ValueError, match="strictly < n_experts"):
        triton_cks_moe_gate_fp32(torch.randn(4, 4), -0.1, 0.5, top_k=4)
    with pytest.raises(ValueError, match="Unsupported backend"):
        triton_conic_glu_fp32(x, x, 2.0, backend="invalid")
    if _HAS_TRITON:
        with pytest.raises(RuntimeError, match="Triton backend requires CUDA tensors"):
            triton_conic_glu_fp32(x, x, 2.0, backend="triton")


# ---------------------------------------------------------------------------
# 4. enabled=False => 0.000e+00 (0 RNG Advances) Across All 5 Kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_enabled_false_zero_drift_and_zero_rng_advance(device_str: str, backend: str) -> None:
    x = _det_randn((12, 16), seed=101, device=device_str).requires_grad_(True)
    g = _det_randn((12, 16), seed=102, device=device_str).requires_grad_(True)
    u = _det_randn((12, 16), seed=103, device=device_str).requires_grad_(True)
    up = _det_randn((12, 4, 2), seed=104, device=device_str).requires_grad_(True)
    tau_d = _det_randn((12, 4), seed=105, device=device_str).requires_grad_(True)
    rom = _det_randn((4,), seed=106, device=device_str).requires_grad_(True)
    rsig = _det_randn((4,), seed=107, device=device_str).requires_grad_(True)
    thg = torch.tensor([1.5], device=device_str, dtype=torch.float32, requires_grad=True)
    stx = _det_randn((12, 4, 16), seed=108, device=device_str).requires_grad_(True)
    skv = torch.tensor([0.3, -0.2, 0.1], device=device_str, dtype=torch.float32, requires_grad=True)
    sc = _det_randn((12, 6), seed=109, device=device_str).requires_grad_(True)
    fm8 = torch.tensor(
        [17, -1, 18, 22, -1, 52, 53, 35, 38, 39, -1, 23], device=device_str, dtype=torch.int64
    )

    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state() if device_str == "cuda" else None

    y_hsr = triton_hsr_norm_fp32(x, enabled=False, backend=backend)
    y_cglu = triton_conic_glu_fp32(g, u, 2.0, enabled=False, backend=backend)
    y_rope = triton_bmdc_rope_fp32(
        up, rom, rsig, thg, tau_days=tau_d, enabled=False, backend=backend
    )
    y_iso = triton_iso_mhc_mix_fp32(stx, skew_vec=skv, enabled=False, backend=backend)
    pr, ps = triton_cks_moe_gate_fp32(
        sc, -0.1, 0.5, top_k=2, fm8_partition_ids=fm8, enabled=False, backend=backend
    )

    assert torch.equal(torch.get_rng_state(), cpu_rng_before)
    if cuda_rng_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_rng_before)

    assert torch.equal(y_hsr, x)
    assert torch.equal(y_cglu, u)
    assert torch.equal(y_iso, stx)
    # BMDC-RoPE enabled=False matches zero-rotation lift (exact isometry, 0 phase)
    y_rope_zero_gate = triton_bmdc_rope_fp32(
        up, rom, rsig, torch.zeros_like(thg), tau_days=tau_d, enabled=True, backend="cpu"
    )
    _assert_close(y_rope, y_rope_zero_gate, atol=1e-6, rtol=1e-6, label="bmdc_disabled")
    assert float(pr.detach().abs().max()) == 0.0
    valid_rows = fm8 >= 0
    assert torch.equal(ps.detach()[valid_rows], torch.ones_like(ps.detach()[valid_rows]))
    assert float(ps.detach()[~valid_rows].abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 5. Exact Differential Parity vs Eager Wave-3 + Mathematical Properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_rows=st.sampled_from([1, 7, 33, 64]),
    d_model=st.sampled_from([6, 32, 130, 512]),
    block_size=st.sampled_from([1, 2]),
    use_era=st.booleans(),
)
def test_hsr_norm_parity_and_era_zero_leak(
    device_str: str,
    backend: str,
    seed: int,
    n_rows: int,
    d_model: int,
    block_size: int,
    use_era: bool,
) -> None:
    mod = HSRNorm(d_model, block_size=block_size).to(device=device_str)
    x = _det_randn((n_rows, d_model), seed=seed, device=device_str)
    era: Tensor | None = None
    if use_era:
        gen = torch.Generator(device="cpu").manual_seed(seed + 17)
        era = torch.randint(
            -1, 2, (n_rows, d_model // block_size), generator=gen, dtype=torch.int32
        ).to(device=device_str)
        # Inject extreme NaN / 1e35 poison strictly in EraTag == -1 slots!
        if block_size == 1:
            x = torch.where(era == -1, torch.full_like(x, float("nan")), x)
        else:
            e2 = era.unsqueeze(-1).expand(n_rows, d_model // 2, 2).reshape(n_rows, d_model)
            x = torch.where(e2 == -1, torch.full_like(x, 1e35), x)

    x_ref = x.detach().clone().requires_grad_(True)
    x_ker = x.detach().clone().requires_grad_(True)
    y_ref = mod.normalize(x_ref, era_tags=era)
    y_ker = triton_hsr_norm_fp32(
        x_ker,
        mod.gamma,
        mod.theta_rad,
        block_size=block_size,
        era_tags=era,
        backend=backend,
    )
    _assert_close(y_ker, y_ref, atol=3e-5, rtol=3e-5, label="hsr_fwd")

    dy = _det_randn((n_rows, d_model), seed=seed + 31, device=device_str)
    (y_ref * dy).sum().backward()
    gx_ref = x_ref.grad.clone()
    gg_ref = mod.gamma.grad.clone()
    gt_ref = mod.theta_rad.grad.clone()
    mod.zero_grad()

    (y_ker * dy).sum().backward()
    _assert_close(x_ker.grad, gx_ref, atol=5e-5, rtol=5e-5, label="hsr_dx")
    _assert_close(mod.gamma.grad, gg_ref, atol=1e-4, rtol=1e-4, label="hsr_dgamma")
    _assert_close(mod.theta_rad.grad, gt_ref, atol=1e-4, rtol=1e-4, label="hsr_dtheta")

    if use_era and era is not None:
        absent_mask = (
            era == -1
            if block_size == 1
            else era.unsqueeze(-1).expand(n_rows, d_model // 2, 2).reshape(n_rows, d_model) == -1
        )
        if bool(absent_mask.any()):
            assert float(y_ker.detach()[absent_mask].abs().max()) == 0.0
            assert float(x_ker.grad.detach()[absent_mask].abs().max()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_hsr_norm_50pct_breakdown_outlier_immunity_and_illegal_era_latch(
    device_str: str, backend: str
) -> None:
    d_model = 128
    x = _det_randn((16, d_model), seed=5050, device=device_str)
    # Contaminate 49% of coordinates (62 / 128) with massive 1e35 heavy-tail shocks!
    x_shocked = x.clone()
    x_shocked[:, :62] = 1e35
    x_shocked.requires_grad_(True)
    y = triton_hsr_norm_fp32(x_shocked, kappa_c=4.0, backend=backend)
    assert bool(torch.isfinite(y).all())
    assert float(y.detach().abs().max()) <= 4.05  # Huber radial cap kappa_c=4.0
    y.sum().backward()
    assert bool(torch.isfinite(x_shocked.grad).all())

    # Illegal EraTag (+99 / -2): fail-closed on CPU, zero-sync bit-2 latch on CUDA
    bad_era = torch.ones((4, 16), device=device_str, dtype=torch.int32)
    bad_era[1, 3] = 99
    xs = _det_randn((4, 16), seed=5051, device=device_str)
    if device_str == "cpu":
        with pytest.raises(ValueError, match="ILLEGAL_ERA_TAG"):
            triton_hsr_norm_fp32(xs, era_tags=bad_era, backend=backend)
    else:
        flag = torch.zeros((1,), device=device_str, dtype=torch.int32)
        ys = triton_hsr_norm_fp32(xs, era_tags=bad_era, out_err_flag=flag, backend=backend)
        assert (int(flag.item()) & 2) == 2
        assert float(ys[1, 3].abs().item()) == 0.0
        with pytest.raises(ValueError, match="ILLEGAL_ERA_TAG"):
            triton_hsr_norm_fp32(xs, era_tags=bad_era, strict_check=True, backend=backend)


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_rows=st.sampled_from([1, 7, 63, 129]),
    d_ff=st.sampled_from([5, 64, 257]),
    tau_val=st.sampled_from([0.5, 2.0, 4.5]),
)
def test_conic_glu_parity_and_global_lipschitz_bound(
    device_str: str, backend: str, seed: int, n_rows: int, d_ff: int, tau_val: float
) -> None:
    mod = ConicGLU(8, d_ff=8, tau_init=tau_val).to(device=device_str)
    g = _det_randn((n_rows, d_ff), seed=seed, device=device_str)
    u = _det_randn((n_rows, d_ff), seed=seed + 11, device=device_str)
    tau_eff = mod.effective_tau().detach().to(dtype=torch.float32)

    g_ref = g.detach().clone().requires_grad_(True)
    u_ref = u.detach().clone().requires_grad_(True)
    g_ker = g.detach().clone().requires_grad_(True)
    u_ker = u.detach().clone().requires_grad_(True)
    tau_ker = tau_eff.clone().requires_grad_(True)

    y_ref = mod.conic_activation(g_ref, u_ref)
    y_ker = triton_conic_glu_fp32(g_ker, u_ker, tau_ker, backend=backend)
    _assert_close(y_ker, y_ref, atol=2e-6, rtol=2e-6, label="conic_fwd")

    dy = _det_randn((n_rows, d_ff), seed=seed + 23, device=device_str)
    (y_ref * dy).sum().backward()
    (y_ker * dy).sum().backward()
    _assert_close(g_ker.grad, g_ref.grad, atol=5e-6, rtol=5e-6, label="conic_dg")
    _assert_close(u_ker.grad, u_ref.grad, atol=5e-6, rtol=5e-6, label="conic_du")

    # Verify global Lipschitz bound L = 1.099839... * tau and 1e35 overflow immunity
    g2 = _det_randn((n_rows, d_ff), seed=seed + 41, device=device_str) * 20.0
    u2 = _det_randn((n_rows, d_ff), seed=seed + 43, device=device_str) * 20.0
    y2 = triton_conic_glu_fp32(g2, u2, float(tau_eff.item()), backend=backend)
    num = (y2 - y_ker.detach()).abs()
    den = torch.hypot(g2 - g, u2 - u).clamp_min(1e-7)
    lip_cap = 1.1005 * float(tau_eff.item())
    assert float((num / den).max()) <= lip_cap

    # Extreme 1e35 overflow immunity
    g_big = torch.tensor(
        [1e35, -1e35, 0.0, 1e35], device=device_str, dtype=torch.float32, requires_grad=True
    )
    u_big = torch.tensor(
        [1e35, 1e35, 1e35, -1e35], device=device_str, dtype=torch.float32, requires_grad=True
    )
    y_big = triton_conic_glu_fp32(g_big, u_big, 2.0, backend=backend)
    assert bool(torch.isfinite(y_big).all())
    assert float(y_big.detach()[1].item()) == 0.0
    y_big.sum().backward()
    assert bool(torch.isfinite(g_big.grad).all()) and bool(torch.isfinite(u_big.grad).all())


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_rows=st.sampled_from([1, 7, 33, 64]),
    n_scales=st.sampled_from([1, 5, 16, 48]),
    broadcast_tau=st.booleans(),
)
def test_bmdc_rope_parity_100yr_isometry_and_zero_cross_asset_bleed(
    device_str: str, backend: str, seed: int, n_rows: int, n_scales: int, broadcast_tau: bool
) -> None:
    mod = BMDCRoPE(max(8, 8 * n_scales), n_scales=n_scales).to(device=device_str)
    up = _det_randn((n_rows, n_scales, 2), seed=seed, device=device_str)
    tau_shape = (n_rows,) if broadcast_tau else (n_rows, n_scales)
    tau_d = _det_randn(tau_shape, seed=seed + 7, device=device_str) * 50.0 + 36_525.0

    up_r = up.detach().clone().requires_grad_(True)
    tau_r = tau_d.detach().clone().requires_grad_(True)
    up_k = up.detach().clone().requires_grad_(True)
    tau_k = tau_d.detach().clone().requires_grad_(True)

    y_ref = mod.rotate_isometric(up_r, tau_r)
    y_ker = triton_bmdc_rope_fp32(
        up_k,
        mod.raw_omega,
        mod.raw_sigma,
        mod.theta_gate,
        tau_days=tau_k,
        max_span_days=mod.max_span_days,
        backend=backend,
    )
    _assert_close(y_ker, y_ref, atol=5e-6, rtol=5e-6, label="bmdc_fwd_100yr")

    # Exact isometric norm preservation ||Phi(tau) u||_2 == ||u||_2
    norm_diff = (y_ker.detach().norm(dim=-1) - up_k.detach().norm(dim=-1)).abs().max()
    assert float(norm_diff) <= 5e-6

    dy = _det_randn((n_rows, n_scales, 8), seed=seed + 19, device=device_str)
    (y_ref * dy).sum().backward()
    gu_r = up_r.grad.clone()
    gt_r = tau_r.grad.clone()
    gom_r = mod.raw_omega.grad.clone()
    gsig_r = mod.raw_sigma.grad.clone()
    gth_r = mod.theta_gate.grad.clone()
    mod.zero_grad()

    (y_ker * dy).sum().backward()
    _assert_close(up_k.grad, gu_r, atol=5e-6, rtol=5e-6, label="bmdc_du")
    _assert_close(tau_k.grad, gt_r, atol=1e-5, rtol=1e-5, label="bmdc_dtau")
    # At 100-year tau (~36,525 days), ~2e-7 FP32 trig ULP * 36,525 gives ~1e-2 abs error
    _assert_close(mod.raw_omega.grad, gom_r, atol=2e-2, rtol=1e-4, label="bmdc_draw_omega")
    _assert_close(mod.raw_sigma.grad, gsig_r, atol=2e-2, rtol=1e-4, label="bmdc_draw_sigma")
    _assert_close(mod.theta_gate.grad, gth_r, atol=2e-2, rtol=1e-4, label="bmdc_dtheta_gate")

    # 0.000e+00 cross-asset bleed on 2D [N, D] panels with int64 timestamps (1926..2026)
    if n_rows >= 3:
        ts = torch.arange(n_rows, device=device_str, dtype=torch.int64) * 86_400_000_000_000 + (
            1_704_067_200_000_000_000
        )
        act = _det_randn((n_rows,), seed=seed + 55, device=device_str).abs()
        cmix = _det_randn((n_scales,), seed=seed + 57, device=device_str)
        y_a = triton_bmdc_rope_fp32(
            up,
            mod.raw_omega,
            mod.raw_sigma,
            mod.theta_gate,
            timestamps_ns=ts,
            act_inc=act,
            raw_clock_mix=cmix,
            backend=backend,
        )
        # Mutate row 0 violently (timestamp back to 1926 + huge activity + huge u_pairs[0])
        ts_b = ts.clone()
        ts_b[0] = -1_388_534_400_000_000_000  # 1926-01-01
        act_b = act.clone()
        act_b[0] = 1e6
        up_b = up.clone()
        up_b[0] = 1e5
        y_b = triton_bmdc_rope_fp32(
            up_b,
            mod.raw_omega,
            mod.raw_sigma,
            mod.theta_gate,
            timestamps_ns=ts_b,
            act_inc=act_b,
            raw_clock_mix=cmix,
            backend=backend,
        )
        assert float((y_a.detach()[1:] - y_b.detach()[1:]).abs().max()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_rows=st.sampled_from([1, 7, 32]),
    n_streams=st.sampled_from([3, 4, 6, 16, 20]),
    d_model=st.sampled_from([13, 64, 129]),
    rho_val=st.sampled_from([0.85, 1.0]),
)
def test_iso_mhc_mix_parity_isometry_consensus_and_tiled_ieee_dot(
    device_str: str,
    backend: str,
    seed: int,
    n_rows: int,
    n_streams: int,
    d_model: int,
    rho_val: float,
) -> None:
    learn_rho = rho_val < 1.0
    mod = ISOmHCResidual(2, n_streams=n_streams, rho_init=rho_val, learnable_rho=learn_rho).to(
        device=device_str
    )
    stx = _det_randn((n_rows, n_streams, d_model), seed=seed, device=device_str)
    st_r = stx.detach().clone().requires_grad_(True)
    st_k = stx.detach().clone().requires_grad_(True)

    y_ref = mod.mix_streams(st_r)
    if n_streams == 4:
        rho_arg: Tensor | float = (
            torch.sigmoid(mod.raw_rho.detach().clone()).requires_grad_(True)
            if learn_rho
            else rho_val
        )
        y_ker = triton_iso_mhc_mix_fp32(st_k, skew_vec=mod.skew_vec, rho=rho_arg, backend=backend)
    else:
        rho_arg = (
            torch.sigmoid(mod.raw_rho.detach().clone()).requires_grad_(True)
            if learn_rho
            else rho_val
        )
        y_ker = triton_iso_mhc_mix_fp32(st_k, skew_mat=mod.skew_mat, rho=rho_arg, backend=backend)

    _assert_close(y_ker, y_ref, atol=2e-5, rtol=2e-5, label=f"iso_fwd_S{n_streams}")

    # Consensus preservation: sum_s y_s == sum_s x_s
    _assert_close(y_ker.sum(dim=-2), stx.sum(dim=-2), atol=5e-5, rtol=5e-5, label="iso_consensus")
    # Exact isometry when rho == 1.0, contraction when rho < 1.0
    if rho_val == 1.0:
        _assert_close(y_ker.norm(dim=-2), stx.norm(dim=-2), atol=5e-5, rtol=5e-5, label="iso_norm")
    else:
        assert float((y_ker.detach().norm(dim=-2) - stx.norm(dim=-2)).max()) <= 5e-5

    dy = _det_randn((n_rows, n_streams, d_model), seed=seed + 37, device=device_str)
    (y_ref * dy).sum().backward()
    gx_r = st_r.grad.clone()
    gsk_r = (mod.skew_vec.grad if n_streams == 4 else mod.skew_mat.grad).clone()
    mod.zero_grad()

    (y_ker * dy).sum().backward()
    _assert_close(st_k.grad, gx_r, atol=5e-5, rtol=5e-5, label=f"iso_dx_S{n_streams}")
    gsk_k = mod.skew_vec.grad if n_streams == 4 else mod.skew_mat.grad
    _assert_close(gsk_k, gsk_r, atol=2e-4, rtol=2e-4, label=f"iso_dskew_S{n_streams}")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_rows=st.sampled_from([2, 9, 48]),
    n_experts=st.sampled_from([4, 6, 12, 32]),
    top_k=st.sampled_from([1, 2, 3]),
)
def test_cks_moe_gate_parity_exact_k_sparsity_zero_ood_leak_and_fm8_isolation(
    device_str: str, backend: str, seed: int, n_rows: int, n_experts: int, top_k: int
) -> None:
    k_eff = min(top_k, n_experts - 1)
    mod = CKSMoERouter(8, n_experts=n_experts, top_k=k_eff).to(device=device_str)
    sc = _det_randn((n_rows, n_experts), seed=seed, device=device_str)
    kap = (F.softplus(mod.raw_kappa.detach()) + 1e-4).requires_grad_(True)

    sc_r = sc.detach().clone().requires_grad_(True)
    sc_k = sc.detach().clone().requires_grad_(True)
    pr_ref, ps_ref = mod.cks_probabilities_from_scores(sc_r)
    pr_ker, ps_ker = triton_cks_moe_gate_fp32(sc_k, mod.tau0, kap, top_k=k_eff, backend=backend)

    _assert_close(pr_ker, pr_ref, atol=5e-6, rtol=5e-6, label="cks_pr")
    _assert_close(ps_ker, ps_ref, atol=5e-6, rtol=5e-6, label="cks_ps")

    # Exact <= K sparsity & simplex sum == 1
    assert int((pr_ker > 0.0).sum(dim=-1).max().item()) <= k_eff
    _assert_close(
        pr_ker.sum(dim=-1, keepdim=True) + ps_ker,
        torch.ones_like(ps_ker),
        atol=2e-6,
        rtol=2e-6,
        label="cks_simplex",
    )

    dpr = _det_randn((n_rows, n_experts), seed=seed + 13, device=device_str)
    dps = _det_randn((n_rows, 1), seed=seed + 17, device=device_str)
    ((pr_ref * dpr).sum() + (ps_ref * dps).sum()).backward()
    gsc_r = sc_r.grad.clone()
    gt0_r = mod.tau0.grad.clone()
    mod.zero_grad()

    ((pr_ker * dpr).sum() + (ps_ker * dps).sum()).backward()
    _assert_close(sc_k.grad, gsc_r, atol=2e-5, rtol=2e-5, label="cks_dscores")
    _assert_close(mod.tau0.grad, gt0_r, atol=2e-5, rtol=2e-5, label="cks_dtau0")

    # Exact 0.0000 OOD leak when all scores <= tau0
    sc_ood = torch.full((8, n_experts), -1.0, device=device_str, dtype=torch.float32)
    pr_ood, ps_ood = triton_cks_moe_gate_fp32(sc_ood, -0.25, 0.5, top_k=k_eff, backend=backend)
    assert float(pr_ood.abs().max()) == 0.0
    assert torch.equal(ps_ood, torch.ones_like(ps_ood))


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_cks_moe_fm8_zero_bleed_pad_poison_and_chimera_rejection(
    device_str: str, backend: str
) -> None:
    n_rows, n_experts, d_model = 10, 6, 16
    fm8 = torch.tensor(
        [17, 17, -1, 35, 35, 52, -1, 53, 22, 38], device=device_str, dtype=torch.int64
    )
    bias = _det_randn((FM8_NUM_BUCKETS, n_experts), seed=707, device=device_str) * 0.2
    sc_a = _det_randn((n_rows, n_experts), seed=708, device=device_str)
    sc_b = sc_a.clone()
    # Poison PAD rows with NaN/1e35 and shock partition 35 violently
    sc_b[2] = float("nan")
    sc_b[6] = 1e35
    sc_b[3] = 50.0
    sc_b[4] = -50.0

    sc_a.requires_grad_(True)
    sc_b.requires_grad_(True)
    pr_a, ps_a = triton_cks_moe_gate_fp32(
        sc_a, -0.2, 0.5, top_k=2, fm8_partition_ids=fm8, fm8_balance_bias=bias, backend=backend
    )
    pr_b, ps_b = triton_cks_moe_gate_fp32(
        sc_b, -0.2, 0.5, top_k=2, fm8_partition_ids=fm8, fm8_balance_bias=bias, backend=backend
    )
    # PAD rows have literal 0.000e+00 forward and backward leak even under NaN/1e35!
    pad_idx = [2, 6]
    keep_idx = [0, 1, 5, 7, 8, 9]
    assert float(pr_b.detach()[pad_idx].abs().max()) == 0.0
    assert float(ps_b.detach()[pad_idx].abs().max()) == 0.0
    assert float((pr_a.detach()[keep_idx] - pr_b.detach()[keep_idx]).abs().max()) == 0.0
    assert float((ps_a.detach()[keep_idx] - ps_b.detach()[keep_idx]).abs().max()) == 0.0

    dpr = _det_randn((n_rows, n_experts), seed=709, device=device_str)
    dpr[pad_idx] = float("nan")
    (pr_b * torch.where(fm8.unsqueeze(-1) >= 0, dpr, torch.zeros_like(dpr))).sum().backward()
    assert float(sc_b.grad[pad_idx].abs().max()) == 0.0
    assert bool(torch.isfinite(sc_b.grad).all())

    # Full route_weights parity + FM-8 isolation
    mod_r = CKSMoERouter(d_model, n_experts=n_experts, top_k=2).to(device=device_str)
    x_r = _det_randn((n_rows, d_model), seed=710, device=device_str)
    kap_r = F.softplus(mod_r.raw_kappa.detach()) + 1e-4
    pr_r0, ps_r0 = mod_r.route_weights(x_r, fm8_partition_ids=fm8, update_balance=False)
    pr_r1, ps_r1 = triton_cks_moe_route_weights_fp32(
        x_r,
        mod_r.prototypes,
        mod_r.tau0,
        kap_r,
        top_k=2,
        fm8_partition_ids=fm8,
        fm8_balance_bias=mod_r.fm8_balance_bias,
        backend=backend,
    )
    _assert_close(pr_r1, pr_r0, atol=2e-5, rtol=2e-5, label="cks_route_pr")
    _assert_close(ps_r1, ps_r0, atol=2e-5, rtol=2e-5, label="cks_route_ps")

    # Reject non-canonical Chimera codes (0, 19, 33) and OOR (-2, 128)
    for illegal_code in (-2, 0, 19, 33, 128):
        bad_fm8 = fm8.clone()
        bad_fm8[0] = illegal_code
        if device_str == "cpu":
            with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
                triton_cks_moe_gate_fp32(
                    sc_a.detach(), -0.2, 0.5, top_k=2, fm8_partition_ids=bad_fm8, backend=backend
                )
        else:
            flag = torch.zeros((1,), device=device_str, dtype=torch.int32)
            pr_ill, ps_ill = triton_cks_moe_gate_fp32(
                sc_a.detach(),
                -0.2,
                0.5,
                top_k=2,
                fm8_partition_ids=bad_fm8,
                out_err_flag=flag,
                backend=backend,
            )
            assert (int(flag.item()) & 1) == 1
            assert float(pr_ill[0].abs().max()) == 0.0
            assert float(ps_ill[0].abs().max()) == 0.0
            with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
                triton_cks_moe_gate_fp32(
                    sc_a.detach(),
                    -0.2,
                    0.5,
                    top_k=2,
                    fm8_partition_ids=bad_fm8,
                    strict_check=True,
                    backend=backend,
                )


# ---------------------------------------------------------------------------
# 6. FP64 torch.autograd.gradcheck & Live GPU FP32 Central Finite-Diff Checks
# ---------------------------------------------------------------------------


def test_fp64_autograd_gradcheck_all_5_cpu_fallbacks() -> None:
    x = _det_randn((3, 6), seed=801, dtype=torch.float64).requires_grad_(True)
    gam = _det_randn((6,), seed=802, dtype=torch.float64).requires_grad_(True)
    th = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: triton_hsr_norm_fp32(a, b, c, block_size=1, backend="cpu"),
        (x, gam, th),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    gam2 = _det_randn((3,), seed=803, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: triton_hsr_norm_fp32(a, b, c, block_size=2, backend="cpu"),
        (x, gam2, th),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    g = _det_randn((3, 5), seed=804, dtype=torch.float64).requires_grad_(True)
    u = _det_randn((3, 5), seed=805, dtype=torch.float64).requires_grad_(True)
    tau = torch.tensor([1.8], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: triton_conic_glu_fp32(a, b, c, backend="cpu"),
        (g, u, tau),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    up = _det_randn((3, 2, 2), seed=806, dtype=torch.float64).requires_grad_(True)
    td = _det_randn((3, 2), seed=807, dtype=torch.float64).requires_grad_(True)
    rom = torch.tensor([0.3, -0.5], dtype=torch.float64, requires_grad=True)
    rsig = torch.tensor([-0.8, -1.2], dtype=torch.float64, requires_grad=True)
    thg = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e: triton_bmdc_rope_fp32(a, c, d, e, tau_days=b, backend="cpu"),
        (up, td, rom, rsig, thg),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    st4 = _det_randn((3, 4, 5), seed=808, dtype=torch.float64).requires_grad_(True)
    skv = torch.tensor([0.25, -0.35, 0.15], dtype=torch.float64, requires_grad=True)
    rho = torch.tensor([0.85], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: triton_iso_mhc_mix_fp32(a, skew_vec=b, rho=c, backend="cpu"),
        (st4, skv, rho),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # Distinct scores away from kinks for smooth gradcheck
    sc = torch.tensor(
        [[1.5, 0.9, 0.1, -0.6, -1.1], [1.2, 0.4, -0.8, -1.2, -1.7]],
        dtype=torch.float64,
        requires_grad=True,
    )
    t0 = torch.tensor([-0.2], dtype=torch.float64, requires_grad=True)
    kap = torch.tensor([0.6], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: triton_cks_moe_gate_fp32(a, b, c, top_k=2, backend="cpu"),
        (sc, t0, kap),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.skipif(not HAS_CUDA_TRITON, reason="Requires live CUDA + Triton GPU")
def test_gpu_live_triton_central_finite_diff_all_5_kernels() -> None:
    dev = "cuda:0"
    # 1. HSRNorm (bs=1 and bs=2)
    for bs in (1, 2):
        x = _det_randn((4, 8), seed=901 + bs, device=dev).requires_grad_(True)
        gam = _det_randn((8 // bs,), seed=905 + bs, device=dev).requires_grad_(True)
        th = torch.tensor([0.3], device=dev, dtype=torch.float32, requires_grad=True)
        w = _det_randn((4, 8), seed=909 + bs, device=dev)
        (triton_hsr_norm_fp32(x, gam, th, block_size=bs, backend="triton") * w).sum().backward()
        _central_fd_check_gpu(
            lambda z, _bs=bs, _g=gam, _t=th, _w=w: (
                triton_hsr_norm_fp32(z, _g.detach(), _t.detach(), block_size=_bs, backend="triton")
                * _w
            ).sum(),
            x,
            x.grad,
        )

    # 2. ConicGLU
    g = _det_randn((4, 8), seed=911, device=dev).requires_grad_(True)
    u = _det_randn((4, 8), seed=912, device=dev).requires_grad_(True)
    tau = torch.tensor([1.75], device=dev, dtype=torch.float32, requires_grad=True)
    w = _det_randn((4, 8), seed=913, device=dev)
    (triton_conic_glu_fp32(g, u, tau, backend="triton") * w).sum().backward()
    _central_fd_check_gpu(
        lambda z: (triton_conic_glu_fp32(z, u.detach(), tau.detach(), backend="triton") * w).sum(),
        g,
        g.grad,
    )
    _central_fd_check_gpu(
        lambda z: (triton_conic_glu_fp32(g.detach(), z, tau.detach(), backend="triton") * w).sum(),
        u,
        u.grad,
    )
    _central_fd_check_gpu(
        lambda z: (triton_conic_glu_fp32(g.detach(), u.detach(), z, backend="triton") * w).sum(),
        tau,
        tau.grad,
    )

    # 3. BMDCRoPE
    up = _det_randn((4, 4, 2), seed=921, device=dev).requires_grad_(True)
    td = _det_randn((4, 4), seed=922, device=dev).requires_grad_(True)
    rom = torch.tensor([0.2, -0.3, 0.5, -0.4], device=dev, dtype=torch.float32, requires_grad=True)
    rsig = torch.tensor(
        [-1.0, -0.8, -1.2, -0.9], device=dev, dtype=torch.float32, requires_grad=True
    )
    thg = torch.tensor([0.8], device=dev, dtype=torch.float32, requires_grad=True)
    wb = _det_randn((4, 4, 8), seed=923, device=dev)
    (triton_bmdc_rope_fp32(up, rom, rsig, thg, tau_days=td, backend="triton") * wb).sum().backward()
    _central_fd_check_gpu(
        lambda z: (
            triton_bmdc_rope_fp32(
                z, rom.detach(), rsig.detach(), thg.detach(), tau_days=td.detach(), backend="triton"
            )
            * wb
        ).sum(),
        up,
        up.grad,
    )
    _central_fd_check_gpu(
        lambda z: (
            triton_bmdc_rope_fp32(
                up.detach(), z, rsig.detach(), thg.detach(), tau_days=td.detach(), backend="triton"
            )
            * wb
        ).sum(),
        rom,
        rom.grad,
    )

    # 4. ISOmHCResidual (S=4 and S=16 tl.dot ieee)
    st4 = _det_randn((4, 4, 8), seed=931, device=dev).requires_grad_(True)
    skv = torch.tensor([0.3, -0.25, 0.2], device=dev, dtype=torch.float32, requires_grad=True)
    rho = torch.tensor([0.85], device=dev, dtype=torch.float32, requires_grad=True)
    wi = _det_randn((4, 4, 8), seed=932, device=dev)
    (triton_iso_mhc_mix_fp32(st4, skew_vec=skv, rho=rho, backend="triton") * wi).sum().backward()
    _central_fd_check_gpu(
        lambda z: (
            triton_iso_mhc_mix_fp32(st4.detach(), skew_vec=z, rho=rho.detach(), backend="triton")
            * wi
        ).sum(),
        skv,
        skv.grad,
    )
    _central_fd_check_gpu(
        lambda z: (
            triton_iso_mhc_mix_fp32(st4.detach(), skew_vec=skv.detach(), rho=z, backend="triton")
            * wi
        ).sum(),
        rho,
        rho.grad,
    )

    # 5. CKSMoERouter
    sc = torch.tensor(
        [[1.4, 0.8, 0.1, -0.5, -1.0, -1.4], [1.1, 0.3, -0.7, -1.1, -1.5, -1.9]],
        device=dev,
        dtype=torch.float32,
        requires_grad=True,
    )
    t0 = torch.tensor([-0.2], device=dev, dtype=torch.float32, requires_grad=True)
    kap = torch.tensor([0.6], device=dev, dtype=torch.float32, requires_grad=True)
    wpr = _det_randn((2, 6), seed=941, device=dev)
    wps = _det_randn((2, 1), seed=942, device=dev)
    pr, ps = triton_cks_moe_gate_fp32(sc, t0, kap, top_k=2, backend="triton")
    ((pr * wpr).sum() + (ps * wps).sum()).backward()
    _central_fd_check_gpu(
        lambda z: (
            (
                triton_cks_moe_gate_fp32(z, t0.detach(), kap.detach(), top_k=2, backend="triton")[0]
                * wpr
            ).sum()
            + (
                triton_cks_moe_gate_fp32(z, t0.detach(), kap.detach(), top_k=2, backend="triton")[1]
                * wps
            ).sum()
        ),
        sc,
        sc.grad,
    )
    _central_fd_check_gpu(
        lambda z: (
            (
                triton_cks_moe_gate_fp32(sc.detach(), z, kap.detach(), top_k=2, backend="triton")[0]
                * wpr
            ).sum()
            + (
                triton_cks_moe_gate_fp32(sc.detach(), z, kap.detach(), top_k=2, backend="triton")[1]
                * wps
            ).sum()
        ),
        t0,
        t0.grad,
    )


# ---------------------------------------------------------------------------
# 7. Zero Host Syncs + torch.cuda.CUDAGraph Capture & Zero-Sync Replay
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA_TRITON, reason="Requires live CUDA + Triton GPU")
def test_zero_host_syncs_and_cudagraph_capture_replay_all_5_kernels() -> None:
    """Verify 0 CUDA host syncs (sync_debug_mode='error' + DispatchGuard) + CUDAGraph replay."""
    dev = torch.device("cuda:0")
    n_rows, d_model, n_scales, n_experts = 64, 128, 16, 8

    # Static buffers for warmup, zero-sync check, and CUDAGraph capture + replay
    x_hsr = _det_randn((n_rows, d_model), seed=1001, device="cuda:0").requires_grad_(True)
    gam = torch.ones((d_model,), device=dev, dtype=torch.float32, requires_grad=True)
    th = torch.tensor([0.2], device=dev, dtype=torch.float32, requires_grad=True)
    era = torch.ones((n_rows, d_model), device=dev, dtype=torch.int32)
    era[:, -4:] = -1
    era_flag = torch.zeros((1,), device=dev, dtype=torch.int32)

    g_cg = _det_randn((n_rows, d_model), seed=1002, device="cuda:0").requires_grad_(True)
    u_cg = _det_randn((n_rows, d_model), seed=1003, device="cuda:0").requires_grad_(True)
    tau_cg = torch.tensor([2.0], device=dev, dtype=torch.float32, requires_grad=True)

    up_bm = _det_randn((n_rows, n_scales, 2), seed=1004, device="cuda:0").requires_grad_(True)
    td_bm = _det_randn((n_rows, n_scales), seed=1005, device="cuda:0").requires_grad_(True)
    rom = torch.linspace(0.15, 1.15, n_scales, device=dev, dtype=torch.float32, requires_grad=True)
    rsig = torch.full((n_scales,), -0.5, device=dev, dtype=torch.float32, requires_grad=True)
    thg = torch.tensor([1.0], device=dev, dtype=torch.float32, requires_grad=True)

    st_iso = _det_randn((n_rows, 4, d_model), seed=1006, device="cuda:0").requires_grad_(True)
    skv = torch.tensor([0.35, -0.25, 0.2], device=dev, dtype=torch.float32, requires_grad=True)
    rho = torch.tensor([0.9], device=dev, dtype=torch.float32, requires_grad=True)

    sc_ck = _det_randn((n_rows, n_experts), seed=1007, device="cuda:0").requires_grad_(True)
    t0_ck = torch.tensor([-0.25], device=dev, dtype=torch.float32, requires_grad=True)
    kap_ck = torch.tensor([0.5], device=dev, dtype=torch.float32, requires_grad=True)
    fm8 = torch.tensor(
        [LEGAL_FM8_SORTED[i % len(LEGAL_FM8_SORTED)] if i % 7 != 0 else -1 for i in range(n_rows)],
        device=dev,
        dtype=torch.int64,
    )
    bias = torch.zeros((FM8_NUM_BUCKETS, n_experts), device=dev, dtype=torch.float32)
    fm8_flag = torch.zeros((1,), device=dev, dtype=torch.int32)

    all_leaves = [
        x_hsr,
        gam,
        th,
        g_cg,
        u_cg,
        tau_cg,
        up_bm,
        td_bm,
        rom,
        rsig,
        thg,
        st_iso,
        skv,
        rho,
        sc_ck,
        t0_ck,
        kap_ck,
    ]

    def _run_step() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        for t in all_leaves:
            t.grad = None
        era_flag.zero_()
        fm8_flag.zero_()
        y1 = triton_hsr_norm_fp32(
            x_hsr, gam, th, era_tags=era, out_err_flag=era_flag, backend="triton"
        )
        y2 = triton_conic_glu_fp32(g_cg, u_cg, tau_cg, backend="triton")
        y3 = triton_bmdc_rope_fp32(up_bm, rom, rsig, thg, tau_days=td_bm, backend="triton")
        y4 = triton_iso_mhc_mix_fp32(st_iso, skew_vec=skv, rho=rho, backend="triton")
        y5_r, y5_s = triton_cks_moe_gate_fp32(
            sc_ck,
            t0_ck,
            kap_ck,
            top_k=2,
            fm8_partition_ids=fm8,
            fm8_balance_bias=bias,
            out_err_flag=fm8_flag,
            backend="triton",
        )
        loss = y1.sum() + y2.sum() + y3.sum() + y4.sum() + y5_r.sum() + y5_s.sum()
        loss.backward()
        return y1, y2, y3, y4, y5_r, y5_s

    # Warmup (compile all cubins before strict zero-sync and CUDAGraph capture)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _run_step()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    # 1) Eager zero-sync audit under set_sync_debug_mode("error") + ZeroSyncAndCuSolverDispatchGuard
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Synchronization debug mode is a prototype feature",
                category=UserWarning,
            )
            torch.cuda.set_sync_debug_mode("error")
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            _run_step()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()

    # 2) CUDAGraph capture of all 5 kernels (forward + backward)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cg_outs = _run_step()

    # Mutate all static inputs in-place with fresh values + inject illegal FM-8 code in row 0
    with torch.no_grad():
        x_hsr.copy_(_det_randn((n_rows, d_model), seed=2001, device="cuda:0"))
        g_cg.copy_(_det_randn((n_rows, d_model), seed=2002, device="cuda:0"))
        u_cg.copy_(_det_randn((n_rows, d_model), seed=2003, device="cuda:0"))
        up_bm.copy_(_det_randn((n_rows, n_scales, 2), seed=2004, device="cuda:0"))
        td_bm.copy_(_det_randn((n_rows, n_scales), seed=2005, device="cuda:0"))
        st_iso.copy_(_det_randn((n_rows, 4, d_model), seed=2006, device="cuda:0"))
        sc_ck.copy_(_det_randn((n_rows, n_experts), seed=2007, device="cuda:0"))
        fm8[0] = 19  # illegal Chimera code -> must latch bit 1 inside CUDAGraph replay!

    # 3) Zero-sync CUDAGraph replay!
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Synchronization debug mode is a prototype feature",
                category=UserWarning,
            )
            torch.cuda.set_sync_debug_mode("error")
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            cg.replay()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()

    assert (int(fm8_flag.item()) & 1) == 1
    assert int(era_flag.item()) == 0
    cg_outs_snap = [t.detach().clone() for t in cg_outs]
    cg_grads_snap = [t.grad.detach().clone() for t in all_leaves]

    # Compare CUDAGraph replay outputs & gradients against fresh eager Triton on detached clones
    # (avoids cross-stream AccumulateGrad reference warning from retained capture-stream graph)
    del cg_outs
    e_leaves = [t.detach().clone().requires_grad_(True) for t in all_leaves]
    (
        ex_hsr,
        egam,
        eth,
        eg_cg,
        eu_cg,
        etau_cg,
        eup_bm,
        etd_bm,
        erom,
        ersig,
        ethg,
        est_iso,
        eskv,
        erho,
        esc_ck,
        et0_ck,
        ekap_ck,
    ) = e_leaves
    e_era_flag = torch.zeros_like(era_flag)
    e_fm8_flag = torch.zeros_like(fm8_flag)
    ey1 = triton_hsr_norm_fp32(
        ex_hsr, egam, eth, era_tags=era, out_err_flag=e_era_flag, backend="triton"
    )
    ey2 = triton_conic_glu_fp32(eg_cg, eu_cg, etau_cg, backend="triton")
    ey3 = triton_bmdc_rope_fp32(eup_bm, erom, ersig, ethg, tau_days=etd_bm, backend="triton")
    ey4 = triton_iso_mhc_mix_fp32(est_iso, skew_vec=eskv, rho=erho, backend="triton")
    ey5_r, ey5_s = triton_cks_moe_gate_fp32(
        esc_ck,
        et0_ck,
        ekap_ck,
        top_k=2,
        fm8_partition_ids=fm8,
        fm8_balance_bias=bias,
        out_err_flag=e_fm8_flag,
        backend="triton",
    )
    (ey1.sum() + ey2.sum() + ey3.sum() + ey4.sum() + ey5_r.sum() + ey5_s.sum()).backward()
    eager_outs = (ey1, ey2, ey3, ey4, ey5_r, ey5_s)
    torch.cuda.synchronize()
    assert torch.equal(e_fm8_flag, fm8_flag)
    assert torch.equal(e_era_flag, era_flag)
    for idx, (co, eo) in enumerate(zip(cg_outs_snap, eager_outs, strict=True)):
        assert torch.equal(co, eo.detach()), f"CUDAGraph output[{idx}] drifted from eager Triton!"
    for idx, (cg_g, leaf) in enumerate(zip(cg_grads_snap, e_leaves, strict=True)):
        assert torch.equal(cg_g, leaf.grad.detach()), (
            f"CUDAGraph grad[{idx}] drifted from eager Triton!"
        )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_empty_and_non_contiguous_inputs_all_5_kernels(device_str: str, backend: str) -> None:
    # Empty tensors (N=0) must not crash or launch 0-CTA grids
    x0 = torch.empty((0, 16), device=device_str, dtype=torch.float32, requires_grad=True)
    y0_h = triton_hsr_norm_fp32(x0, backend=backend)
    assert y0_h.shape == (0, 16)
    y0_h.sum().backward()
    assert x0.grad.shape == (0, 16)

    g0 = torch.empty((0, 16), device=device_str, dtype=torch.float32, requires_grad=True)
    u0 = torch.empty((0, 16), device=device_str, dtype=torch.float32, requires_grad=True)
    assert triton_conic_glu_fp32(g0, u0, 2.0, backend=backend).shape == (0, 16)

    up0 = torch.empty((0, 4, 2), device=device_str, dtype=torch.float32)
    td0 = torch.empty((0, 4), device=device_str, dtype=torch.float32)
    assert triton_bmdc_rope_fp32(
        up0,
        torch.zeros(4, device=device_str),
        torch.zeros(4, device=device_str),
        torch.ones(1, device=device_str),
        tau_days=td0,
        backend=backend,
    ).shape == (0, 4, 8)

    st0 = torch.empty((0, 4, 16), device=device_str, dtype=torch.float32)
    assert triton_iso_mhc_mix_fp32(
        st0, skew_vec=torch.zeros(3, device=device_str), backend=backend
    ).shape == (0, 4, 16)

    sc0 = torch.empty((0, 6), device=device_str, dtype=torch.float32)
    pr0, ps0 = triton_cks_moe_gate_fp32(sc0, -0.1, 0.5, top_k=2, backend=backend)
    assert pr0.shape == (0, 6) and ps0.shape == (0, 1)

    # Non-contiguous transposed / strided slices
    base = _det_randn((24, 32), seed=3030, device=device_str)
    x_nc = base.transpose(0, 1)[::2, ::2]  # [16, 12], non-contiguous!
    assert not x_nc.is_contiguous()
    y_nc = triton_hsr_norm_fp32(x_nc, backend=backend)
    y_c = triton_hsr_norm_fp32(x_nc.contiguous(), backend=backend)
    assert torch.equal(y_nc, y_c)

    y_cg_nc = triton_conic_glu_fp32(x_nc, x_nc * 0.5, 2.0, backend=backend)
    y_cg_c = triton_conic_glu_fp32(
        x_nc.contiguous(), (x_nc * 0.5).contiguous(), 2.0, backend=backend
    )
    assert torch.equal(y_cg_nc, y_cg_c)


# ---------------------------------------------------------------------------
# 8. Pass-2 Hostile Audit Regressions (W4-GPU-P0-01 .. W4-GPU-P2-02)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA_TRITON, reason="Requires live CUDA GPU + Triton")
@pytest.mark.parametrize(
    "n_streams,use_tensor_rho",
    [(2, False), (6, False), (8, True), (16, True), (32, False)],
)
def test_w4_gpu_p0_01_iso_mhc_s_ne_4_zero_sync_and_cudagraph(
    n_streams: int, use_tensor_rho: bool
) -> None:
    """W4-GPU-P0-01: ISOmHC S != 4 skew_mat triggers 0 H2D syncs & captures in CUDAGraph."""
    dev = "cuda:0"
    x = _det_randn((16, n_streams, 64), seed=7100 + n_streams, device=dev).requires_grad_(True)
    sm = (
        _det_randn((n_streams - 1, n_streams - 1), seed=7200 + n_streams, device=dev) * 0.15
    ).requires_grad_(True)
    rho_arg: Tensor | float = (
        torch.tensor(0.92, device=dev, dtype=torch.float32, requires_grad=True)
        if use_tensor_rho
        else 0.92
    )

    def _step() -> Tensor:
        x.grad = None
        sm.grad = None
        if isinstance(rho_arg, Tensor):
            rho_arg.grad = None
        y = triton_iso_mhc_mix_fp32(x, skew_mat=sm, rho=rho_arg, backend="triton")
        y.sum().backward()
        return y.detach()

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            _step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.graph(cg, stream=cap_stream):
                y_det = _step()
            cg.replay()
        finally:
            torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(y_det).all())
    assert bool(torch.isfinite(x.grad).all())
    if n_streams >= 3:
        assert sm.grad is not None and bool(torch.isfinite(sm.grad).all())
    else:
        assert sm.grad is None or bool(torch.isfinite(sm.grad).all())
    if isinstance(rho_arg, Tensor):
        assert bool(torch.isfinite(rho_arg.grad).all())
    del cg


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu_p0_02_cks_moe_disabled_midgraph_tf32_guard_and_nan_safe_zero_grads(
    device_str: str, backend: str
) -> None:
    """W4-GPU-P0-02: CKSMoE enabled=False enforces #1934 mid-graph backward & NaN-safe 0 grads."""
    sc = _det_randn((8, 6), seed=7301, device=device_str).requires_grad_(True)
    x_r = _det_randn((8, 16), seed=7302, device=device_str).requires_grad_(True)
    proto = _det_randn((6, 16), seed=7303, device=device_str).requires_grad_(True)
    t0 = torch.tensor(-0.25, device=device_str, dtype=torch.float32, requires_grad=True)
    kp = torch.tensor(0.5, device=device_str, dtype=torch.float32, requires_grad=True)
    fm8 = torch.tensor([17, -1, 18, 22, 35, 38, 52, 53], device=device_str, dtype=torch.int64)

    for mode in ("gate", "route"):
        if mode == "gate":
            pr, ps = triton_cks_moe_gate_fp32(
                sc, t0, kp, top_k=2, fm8_partition_ids=fm8, enabled=False, backend=backend
            )
        else:
            pr, ps = triton_cks_moe_route_weights_fp32(
                x_r, proto, t0, kp, top_k=2, fm8_partition_ids=fm8, enabled=False, backend=backend
            )
        assert pr.requires_grad and ps.requires_grad
        assert float(pr.detach().abs().max()) == 0.0
        assert float(ps.detach()[1].abs().max()) == 0.0  # PAD=-1 row zeroed
        assert float((ps.detach()[0] - 1.0).abs().max()) == 0.0

        # Mid-graph 'tf32' flip MUST raise StrictFP32ViolationError before .backward()!
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                (pr.sum() + ps.sum()).backward()
        finally:
            enforce_strict_ieee_fp32_knobs()

    # NaN / Inf inputs in disabled mode must still yield exact 0.000e+00 outputs and grads!
    sc_bad = torch.tensor(
        [[float("inf"), float("nan"), -float("inf"), 1.0, 0.0, 2.0]],
        device=device_str,
        dtype=torch.float32,
        requires_grad=True,
    )
    pr_b, ps_b = triton_cks_moe_gate_fp32(
        sc_bad, -0.2, 0.5, top_k=2, enabled=False, backend=backend
    )
    assert float(pr_b.detach().abs().max()) == 0.0
    assert torch.equal(ps_b.detach(), torch.ones_like(ps_b.detach()))
    (pr_b.sum() + ps_b.sum()).backward()
    assert bool(torch.isfinite(sc_bad.grad).all()) and float(sc_bad.grad.abs().max()) == 0.0

    x_bad = torch.tensor(
        [[float("inf"), float("nan"), 1.0, -1.0]],
        device=device_str,
        dtype=torch.float32,
        requires_grad=True,
    )
    p_bad = _det_randn((4, 4), seed=7309, device=device_str).requires_grad_(True)
    pr_rb, ps_rb = triton_cks_moe_route_weights_fp32(
        x_bad, p_bad, -0.2, 0.5, top_k=2, enabled=False, backend=backend
    )
    (pr_rb.sum() + ps_rb.sum()).backward()
    assert bool(torch.isfinite(x_bad.grad).all()) and float(x_bad.grad.abs().max()) == 0.0
    assert bool(torch.isfinite(p_bad.grad).all()) and float(p_bad.grad.abs().max()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu_p1_01_hsr_norm_1e35_scale_and_bimodal_50_50_ift_parity(
    device_str: str, backend: str
) -> None:
    """W4-GPU-P1-01: 1e35-scaled rows (<1e-5) + 40% 1e35 spike on 0.0 + bimodal 50/50 IFT."""
    mod = HSRNorm(16, block_size=1).to(device=device_str)
    x_1e35 = _det_randn((4, 16), seed=7401, device=device_str) * 1e35
    xe = x_1e35.clone().requires_grad_(True)
    xt = x_1e35.clone().requires_grad_(True)
    dy = _det_randn((4, 16), seed=7402, device=device_str)
    ye = mod.normalize(xe)
    ye.backward(dy)
    gx_e = xe.grad.clone()
    mod.zero_grad()
    yt = triton_hsr_norm_fp32(xt, mod.gamma, mod.theta_rad, backend=backend)
    yt.backward(dy)
    _assert_close(yt, ye, atol=1e-5, rtol=1e-5, label="hsr_1e35_fwd")
    _assert_close(xt.grad, gx_e, atol=1e-40, rtol=1e-4, label="hsr_1e35_dx")

    # Bimodal 50/50 [1.0, 2.0, 1e35, 2e35] exact sign & magnitude parity (log-space softmax IFT)
    mod_bi = HSRNorm(4, block_size=1).to(device=device_str)
    x_bi = torch.tensor([[1.0, 2.0, 1e35, 2e35]], device=device_str, dtype=torch.float32)
    dy_bi = torch.ones_like(x_bi)
    # At theta=0.0 (g_rad == 1.0): exact parity vs eager HSRNorm.normalize (no tanh saturation)
    with torch.no_grad():
        mod_bi.theta_rad.fill_(0.0)
    xbe0 = x_bi.clone().requires_grad_(True)
    xbt0 = x_bi.clone().requires_grad_(True)
    ybe0 = mod_bi.normalize(xbe0)
    ybe0.backward(dy_bi)
    gbi_e0 = xbe0.grad.clone()
    mod_bi.zero_grad()
    ybt0 = triton_hsr_norm_fp32(xbt0, mod_bi.gamma, mod_bi.theta_rad, backend=backend)
    ybt0.backward(dy_bi)
    _assert_close(ybt0, ybe0, atol=1e-5, rtol=1e-5, label="hsr_bimodal_t0_fwd")
    _assert_close(xbt0.grad, gbi_e0, atol=1e-22, rtol=1e-4, label="hsr_bimodal_t0_dx")
    # At theta=0.8 (log_s_m=40.9): Triton & CPU both use cancellation-free sech^2 (< 1e-5 rel!)
    with torch.no_grad():
        mod_bi.theta_rad.fill_(0.8)
    xbc = x_bi.clone().requires_grad_(True)
    xbt = x_bi.clone().requires_grad_(True)
    ybc = triton_hsr_norm_fp32(xbc, mod_bi.gamma, mod_bi.theta_rad, backend="cpu")
    ybc.backward(dy_bi)
    ybt = triton_hsr_norm_fp32(xbt, mod_bi.gamma, mod_bi.theta_rad, backend=backend)
    ybt.backward(dy_bi)
    _assert_close(ybt, ybc, atol=1e-5, rtol=1e-5, label="hsr_bimodal_fwd")
    _assert_close(xbt.grad, xbc.grad, atol=1e-22, rtol=1e-5, label="hsr_bimodal_dx")
    assert float(xbt.grad[0, 0].item()) > 0.0 and float(xbt.grad[0, 1].item()) > 0.0

    # 40% 1e35 spike on 0.0 background (x_tilde overflows to +inf -> exact +-kappa_c, 0 NaN)
    x_sp = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e35, -1e35, 1e35, -1e35]],
        device=device_str,
        dtype=torch.float32,
        requires_grad=True,
    )
    y_sp = triton_hsr_norm_fp32(x_sp, block_size=1, backend=backend)
    assert bool(torch.isfinite(y_sp.detach()).all())
    y_sp.sum().backward()
    assert bool(torch.isfinite(x_sp.grad).all())


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("d_model,block_size", [(4096, 1), (8192, 2)])
def test_w4_gpu_p1_02_hsr_norm_large_width_era_nan_grad_output_isolation(
    device_str: str, backend: str, d_model: int, block_size: int
) -> None:
    """W4-GPU-P1-02: D=4096 bs=1 & D=8192 bs=2 native tiled Triton + CPU EraTag=-1 NaN dy."""
    n_blocks = d_model // block_size
    x = _det_randn((3, d_model), seed=7500 + d_model, device=device_str)
    era = torch.ones((3, d_model), device=device_str, dtype=torch.int32)
    era[:, :16] = -1
    era[:, 16:32] = 0
    x = torch.where(era == -1, torch.full_like(x, float("nan")), x).requires_grad_(True)
    gam = torch.ones((n_blocks,), device=device_str, dtype=torch.float32, requires_grad=True)
    th = torch.full((1,), 0.2, device=device_str, dtype=torch.float32, requires_grad=True)

    y = triton_hsr_norm_fp32(x, gam, th, block_size=block_size, era_tags=era, backend=backend)
    dy_clean = _det_randn((3, d_model), seed=7600 + d_model, device=device_str)
    dy_clean[:, :16] = 0.0
    dy_nan = dy_clean.clone()
    dy_nan[:, :16] = float("nan")
    y.backward(dy_nan)

    assert bool(torch.isfinite(y.detach()).all())
    assert float(y.detach()[:, :16].abs().max()) == 0.0
    assert bool(torch.isfinite(x.grad).all())
    assert bool(torch.isfinite(gam.grad).all())
    assert bool(torch.isfinite(th.grad).all())
    assert float(x.grad[:, :16].abs().max()) == 0.0

    # Verify exact parity against FP64 CPU fallback when running Triton tiled kernel
    if backend == "triton":
        xr = x.detach().clone().requires_grad_(True)
        gr = gam.detach().clone().requires_grad_(True)
        tr = th.detach().clone().requires_grad_(True)
        yr = triton_hsr_norm_fp32(xr, gr, tr, block_size=block_size, era_tags=era, backend="cpu")
        yr.backward(dy_clean)
        _assert_close(y, yr, atol=1e-5, rtol=1e-5, label=f"hsr_tiled_d{d_model}_fwd")
        _assert_close(x.grad, xr.grad, atol=2e-5, rtol=2e-5, label=f"hsr_tiled_d{d_model}_dx")
        _assert_close(gam.grad, gr.grad, atol=2e-5, rtol=2e-5, label=f"hsr_tiled_d{d_model}_dg")
        _assert_close(th.grad, tr.grad, atol=2e-4, rtol=2e-4, label=f"hsr_tiled_d{d_model}_dth")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu_p1_03_bmdc_rope_cancelling_1e35_100yr_zero_nan(
    device_str: str, backend: str
) -> None:
    """W4-GPU-P1-03: Cancelling +-1e35 rows at tau=36,525 return exact [0.0, 0.0] (0 NaN)."""
    bmod = BMDCRoPE(16, n_scales=2).to(device=device_str)
    u_row = torch.tensor([[[1e35, -1e35], [1e35, 1e35]]], device=device_str, dtype=torch.float32)
    u_can = torch.cat([u_row, -u_row], dim=0).requires_grad_(True)
    tau_c = torch.full((2,), 36_525.0, device=device_str, dtype=torch.float32)
    dy_c = torch.ones((2, 2, 8), device=device_str, dtype=torch.float32)

    yt = triton_bmdc_rope_fp32(
        u_can,
        bmod.raw_omega,
        bmod.raw_sigma,
        bmod.theta_gate,
        tau_days=tau_c,
        max_span_days=bmod.max_span_days,
        backend=backend,
    )
    yt.backward(dy_c)
    assert bool(torch.isfinite(u_can.grad).all())
    assert bool(torch.isfinite(bmod.raw_omega.grad).all())
    assert bool(torch.isfinite(bmod.raw_sigma.grad).all())
    assert bool(torch.isfinite(bmod.theta_gate.grad).all())
    assert float(bmod.raw_omega.grad.abs().max()) == 0.0
    assert float(bmod.theta_gate.grad.abs().max()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu_p1_04_iso_mhc_s4_1e35_rotation_and_s16_large_skew_schulz(
    device_str: str, backend: str
) -> None:
    """W4-GPU-P1-04: S=4 |skew|=1e35 exact 180-deg rotation (0 NaN) + S=16 ||skew||=25 Schulz."""
    imod4 = ISOmHCResidual(2, n_streams=4, rho_init=1.0).to(device=device_str)
    with torch.no_grad():
        imod4.skew_vec.copy_(torch.tensor([1e35, 0.0, 0.0], device=device_str))
    x4 = _det_randn((4, 4, 16), seed=7701, device=device_str)
    xe = x4.clone().requires_grad_(True)
    xt = x4.clone().requires_grad_(True)
    ye = imod4.mix_streams(xe)
    ye.backward(torch.ones_like(ye))
    gxe = xe.grad.clone()
    imod4.zero_grad()

    yt = triton_iso_mhc_mix_fp32(xt, skew_vec=imod4.skew_vec, rho=1.0, backend=backend)
    yt.backward(torch.ones_like(yt))
    assert bool(torch.isfinite(yt.detach()).all())
    assert bool(torch.isfinite(xt.grad).all())
    assert bool(torch.isfinite(imod4.skew_vec.grad).all())
    _assert_close(yt, ye, atol=1e-5, rtol=1e-5, label="iso_s4_1e35_fwd")
    _assert_close(xt.grad, gxe, atol=1e-5, rtol=1e-5, label="iso_s4_1e35_dx")

    imod16 = ISOmHCResidual(2, n_streams=16, rho_init=1.0).to(device=device_str)
    with torch.no_grad():
        imod16.skew_mat.zero_()
        imod16.skew_mat[0, 1] = 25.0
        imod16.skew_mat[1, 0] = -25.0
    x16 = _det_randn((8, 16, 32), seed=7702, device=device_str)
    ye16 = imod16.mix_streams(x16)
    yt16 = triton_iso_mhc_mix_fp32(x16, skew_mat=imod16.skew_mat, rho=1.0, backend=backend)
    _assert_close(yt16, ye16, atol=1e-4, rtol=1e-4, label="iso_s16_skew25_fwd")
    iso_err = float((yt16.detach().double().norm(dim=-2) - x16.double().norm(dim=-2)).abs().max())
    assert iso_err < 5e-4, f"ISOmHC S=16 ||skew||=25 isometry drift too high: {iso_err}"


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu_p2_01_cks_moe_3e37_bias_fm8_none_and_large_e_fail_closed(
    device_str: str, backend: str
) -> None:
    """W4-GPU-P2-01: route_weights x=3e37 D=257 (0 overflow) + (128,E) bias w/ fm8=None."""
    rmod = CKSMoERouter(257, n_experts=8, top_k=2).to(device=device_str)
    with torch.no_grad():
        rmod.fm8_balance_bias[0].copy_(
            torch.linspace(-0.08, 0.08, 8, device=device_str, dtype=torch.float32)
        )
    xr = torch.full((4, 257), 3e37, device=device_str, dtype=torch.float32)
    xe = xr.clone().requires_grad_(True)
    xt = xr.clone().requires_grad_(True)
    kap = F.softplus(rmod.raw_kappa.detach()) + 1e-4

    pre, pse = rmod.route_weights(xe, fm8_partition_ids=None, update_balance=False)
    prt, pst = triton_cks_moe_route_weights_fp32(
        xt,
        rmod.prototypes,
        rmod.tau0,
        kap,
        top_k=2,
        gamma_r=rmod.gamma_r,
        tau_r=rmod.tau_r,
        fm8_partition_ids=None,
        fm8_balance_bias=rmod.fm8_balance_bias,
        backend=backend,
    )
    _assert_close(prt, pre, atol=1e-5, rtol=1e-5, label="cks_3e37_pr")
    _assert_close(pst, pse, atol=1e-5, rtol=1e-5, label="cks_3e37_ps")
    dpr = _det_randn((4, 8), seed=7801, device=device_str)
    (prt * dpr).sum().backward()
    assert bool(torch.isfinite(xt.grad).all()) and float(xt.grad.abs().max()) > 0.0

    if backend == "triton":
        sc_huge = _det_randn((2, 1030), seed=7802, device=device_str)
        with pytest.raises(ValueError, match="supports n_experts <= 1024"):
            triton_cks_moe_gate_fp32(sc_huge, -0.1, 0.5, top_k=2, backend="triton")
        # backend="auto" falls back cleanly without error
        pr_a, ps_a = triton_cks_moe_gate_fp32(sc_huge, -0.1, 0.5, top_k=2, backend="auto")
        assert pr_a.shape == (2, 1030) and ps_a.shape == (2, 1)


@pytest.mark.skipif(not HAS_CUDA_TRITON, reason="Requires live CUDA GPU + Triton")
def test_w4_gpu_p2_02_extended_branches_zero_sync_cudagraph_and_retained_detached_outputs() -> None:
    """W4-GPU-P2-02: Zero-sync CUDAGraph on dual-clock BMDC + CKS route_weights + HSR D=4096."""
    dev = "cuda:0"
    # 1. Dual-clock BMDC-RoPE (timestamps_ns + act_inc + raw_clock_mix)
    up = _det_randn((4, 8, 16, 2), seed=7901, device=dev).requires_grad_(True)
    ts_ns = (
        torch.arange(8, device=dev, dtype=torch.int64).unsqueeze(0).expand(4, 8)
        * 86_400_000_000_000
    )
    act = torch.full((4, 8), 0.25, device=dev, dtype=torch.float32, requires_grad=True)
    rcm = torch.zeros((16,), device=dev, dtype=torch.float32, requires_grad=True)
    rom = torch.zeros((16,), device=dev, dtype=torch.float32, requires_grad=True)
    rsig = torch.zeros((16,), device=dev, dtype=torch.float32, requires_grad=True)
    thg = torch.ones((1,), device=dev, dtype=torch.float32, requires_grad=True)

    # 2. CKS route_weights with (128, E) fm8_balance_bias & fm8_partition_ids
    xr = _det_randn((16, 64), seed=7902, device=dev).requires_grad_(True)
    proto = _det_randn((8, 64), seed=7903, device=dev).requires_grad_(True)
    t0 = torch.tensor(-0.2, device=dev, dtype=torch.float32, requires_grad=True)
    kp = torch.tensor(0.5, device=dev, dtype=torch.float32, requires_grad=True)
    fm8 = torch.tensor([17, 18, 22, 23, 35, 38, 39, 52] * 2, device=dev, dtype=torch.int64)
    bias128 = torch.zeros((FM8_NUM_BUCKETS, 8), device=dev, dtype=torch.float32)

    # 3. HSRNorm D=4096 tiled Triton path
    xh = _det_randn((4, 4096), seed=7904, device=dev).requires_grad_(True)
    gh = torch.ones((4096,), device=dev, dtype=torch.float32, requires_grad=True)
    thh = torch.zeros((1,), device=dev, dtype=torch.float32, requires_grad=True)

    leaves = (up, act, rcm, rom, rsig, thg, xr, proto, t0, kp, xh, gh, thh)

    def _run_ext() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        for t in leaves:
            t.grad = None
        y_bm = triton_bmdc_rope_fp32(
            up,
            rom,
            rsig,
            thg,
            timestamps_ns=ts_ns,
            act_inc=act,
            raw_clock_mix=rcm,
            backend="triton",
        )
        pr_rw, ps_rw = triton_cks_moe_route_weights_fp32(
            xr,
            proto,
            t0,
            kp,
            top_k=2,
            fm8_partition_ids=fm8,
            fm8_balance_bias=bias128,
            backend="triton",
        )
        y_hsr = triton_hsr_norm_fp32(xh, gh, thh, block_size=1, backend="triton")
        (y_bm.sum() + pr_rw.sum() + ps_rw.sum() + y_hsr.sum()).backward()
        return (y_bm.detach(), pr_rw.detach(), ps_rw.detach(), y_hsr.detach())

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            _run_ext()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.graph(cg, stream=cap_stream):
                retained_det = _run_ext()
            cg.replay()
        finally:
            torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()

    # Keep retained_det alive and run eager .backward() on the SAME leaves under -W error (0 warn!)
    snap_out = tuple(t.clone() for t in retained_det)
    snap_grad = tuple(t.grad.detach().clone() for t in leaves)
    eager_det = _run_ext()
    torch.cuda.synchronize()
    for a, b in zip(snap_out, eager_det, strict=True):
        assert torch.equal(a, b)
    for g_cg, leaf in zip(snap_grad, leaves, strict=True):
        assert torch.equal(g_cg, leaf.grad.detach())
    del cg, retained_det


# ---------------------------------------------------------------------------
# 11. Pass-3 Final Closure Regression Gates (W4-GPU2-P1-01..P2-04 & Carbon P2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu2_p1_01_dense_iso_mhc_schulz_ift_parity_and_gradcheck(
    device_str: str, backend: str
) -> None:
    """W4-GPU2-P1-01: Dense skew_mat ||skew||_2=25,50 across S=6,16,20,32 + FP64 gradcheck."""
    for s_val in (6, 16, 20, 32):
        r_dim = s_val - 1
        up = w4k._build_helmert_complement_fp64(s_val, torch.device(device_str))
        cons = torch.full(
            (s_val, s_val), 1.0 / float(s_val), device=device_str, dtype=torch.float64
        )
        eye = torch.eye(r_dim, device=device_str, dtype=torch.float64)
        for norm_target in (25.0, 50.0):
            raw = _det_randn((r_dim, r_dim), seed=8100 + s_val * 10 + int(norm_target)).to(
                device=device_str, dtype=torch.float64
            )
            skew64 = 0.5 * (raw - raw.T)
            sv_max = float(torch.linalg.matrix_norm(skew64, ord=2).item())
            skew_f32 = (skew64 * (norm_target / sv_max)).to(dtype=torch.float32)

            x = _det_randn((8, s_val, 32), seed=8200 + s_val, device=device_str)
            dy = _det_randn((8, s_val, 32), seed=8300 + s_val, device=device_str)
            xe = x.clone().requires_grad_(True)
            ske = skew_f32.clone().requires_grad_(True)
            s_ref = 0.5 * (ske.to(dtype=torch.float64) - ske.to(dtype=torch.float64).T)
            q_ref = torch.linalg.solve(eye + s_ref, eye - s_ref)
            h_ref = cons + (up @ q_ref @ up.T)
            ye = torch.einsum("st,...td->...sd", h_ref, xe.to(dtype=torch.float64)).to(
                dtype=torch.float32
            )
            ye.backward(dy)

            xt = x.clone().requires_grad_(True)
            skt = skew_f32.clone().requires_grad_(True)
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                yt = triton_iso_mhc_mix_fp32(xt, skew_mat=skt, rho=1.0, backend=backend)
                yt.backward(dy)

            _assert_close(yt, ye, atol=1e-5, rtol=1e-5, label=f"iso_s{s_val}_n{int(norm_target)}_y")
            iso_err = float(
                (yt.detach().double().norm(dim=-2) - x.double().norm(dim=-2)).abs().max()
            )
            assert iso_err < 1e-5, f"S={s_val} ||sk||={norm_target} iso_err={iso_err}"
            _assert_close(
                xt.grad,
                xe.grad,
                atol=1e-5,
                rtol=1e-5,
                label=f"iso_s{s_val}_n{int(norm_target)}_dx",
            )
            _assert_close(
                skt.grad,
                ske.grad,
                atol=5e-5,
                rtol=5e-5,
                label=f"iso_s{s_val}_n{int(norm_target)}_dsk",
            )

    if device_str == "cpu":
        raw6 = _det_randn((5, 5), seed=8401, dtype=torch.float64)
        sk6 = 0.5 * (raw6 - raw6.T)
        sk6 = (sk6 * (25.0 / float(torch.linalg.matrix_norm(sk6, ord=2).item()))).requires_grad_(
            True
        )
        assert torch.autograd.gradcheck(
            lambda s: w4k._cayley_orthogonal_schulz_fp64(s),
            (sk6,),
            atol=1e-5,
            rtol=1e-4,
        )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu2_p1_03_hsr_norm_asymmetric_50_50_bimodal_parity(
    device_str: str, backend: str
) -> None:
    """W4-GPU2-P1-03: Asymmetric 50/50 bimodal [1, 3, 1*S, 1.5*S] S=1e6..1e10 (single & tiled)."""
    for scale_s in (1e6, 1e8, 1e10):
        mod = HSRNorm(4, block_size=1).to(device=device_str)
        with torch.no_grad():
            mod.theta_rad.fill_(0.8)
        xb = torch.tensor(
            [[1.0, 3.0, 1.0 * scale_s, 1.5 * scale_s]], device=device_str, dtype=torch.float32
        )
        xe = xb.clone().requires_grad_(True)
        xt = xb.clone().requires_grad_(True)
        dy = torch.ones_like(xb)
        ye = mod.normalize(xe)
        ye.backward(dy)
        gxe = xe.grad.clone()
        mod.zero_grad()

        yt = triton_hsr_norm_fp32(xt, mod.gamma, mod.theta_rad, backend=backend)
        yt.backward(dy)
        _assert_close(yt, ye, atol=1e-5, rtol=1e-5, label=f"hsr_asym_fwd_{scale_s:.0e}")
        _assert_close(xt.grad, gxe, atol=1e-22, rtol=1e-5, label=f"hsr_asym_dx_{scale_s:.0e}")

    # Tiled D=4096 asymmetric 50/50 bimodal at S=1e10
    x4k = torch.cat(
        [
            torch.full((1, 1024), 1.0, device=device_str, dtype=torch.float32),
            torch.full((1, 1024), 3.0, device=device_str, dtype=torch.float32),
            torch.full((1, 1024), 1e10, device=device_str, dtype=torch.float32),
            torch.full((1, 1024), 1.5e10, device=device_str, dtype=torch.float32),
        ],
        dim=1,
    )
    g4k = torch.ones((4096,), device=device_str, dtype=torch.float32)
    t4k = torch.full((1,), 0.8, device=device_str, dtype=torch.float32)
    x4t = x4k.clone().requires_grad_(True)
    x4c = x4k.clone().requires_grad_(True)
    y4t = triton_hsr_norm_fp32(x4t, g4k, t4k, backend=backend)
    y4t.sum().backward()
    y4c = triton_hsr_norm_fp32(x4c, g4k, t4k, backend="cpu")
    y4c.sum().backward()
    _assert_close(y4t, y4c, atol=1e-5, rtol=1e-5, label="hsr_asym_tiled4k_fwd")
    _assert_close(x4t.grad, x4c.grad, atol=5e-22, rtol=1e-5, label="hsr_asym_tiled4k_dx")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu2_p2_01_cks_moe_trainable_fm8_balance_bias_grad(
    device_str: str, backend: str
) -> None:
    """W4-GPU2-P2-01: Trainable fm8_balance_bias returns exact non-None grad for (E,) & (128,E)."""
    fm8 = torch.tensor([17, 18, 22, -1, 35, 38, 39, 52] * 2, device=device_str, dtype=torch.int64)
    for shape_tag, sc_shape in (("2d", (16, 6)), ("3d", (16, 3, 6))):
        sc = _det_randn(sc_shape, seed=8500 + len(sc_shape), device=device_str)
        dpr = _det_randn(sc_shape, seed=8600 + len(sc_shape), device=device_str)
        for tag, bshape, use_fm8 in (
            ("1d", (6,), False),
            ("2d_fm8", (FM8_NUM_BUCKETS, 6), True),
            ("2d_nofm8", (FM8_NUM_BUCKETS, 6), False),
        ):
            b_t = _det_randn(bshape, seed=8700 + int(use_fm8), device=device_str).requires_grad_(
                True
            )
            b_c = b_t.detach().clone().requires_grad_(True)
            fm8_arg = fm8 if use_fm8 else None
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                pr_t, _ = triton_cks_moe_gate_fp32(
                    sc,
                    -0.2,
                    0.5,
                    top_k=2,
                    fm8_partition_ids=fm8_arg,
                    fm8_balance_bias=b_t,
                    backend=backend,
                )
                (pr_t * dpr).sum().backward()
            pr_c, _ = triton_cks_moe_gate_fp32(
                sc,
                -0.2,
                0.5,
                top_k=2,
                fm8_partition_ids=fm8_arg,
                fm8_balance_bias=b_c,
                backend="cpu",
            )
            (pr_c * dpr).sum().backward()
            assert b_t.grad is not None and b_c.grad is not None
            _assert_close(
                b_t.grad,
                b_c.grad,
                atol=1e-5,
                rtol=1e-5,
                label=f"cks_dbias_{shape_tag}_{tag}",
            )
            assert float(b_t.grad.abs().max()) > 0.05
            if tag == "2d_nofm8":
                assert float(b_t.grad[1:].abs().max()) == 0.0
            if tag == "2d_fm8":
                # Unused FM-8 buckets must receive strictly 0.0 gradient
                assert float(b_t.grad[0].abs().max()) == 0.0
                assert float(b_t.grad[127].abs().max()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu2_p2_02_conic_dtau_and_hsr_dgamma_fp64_cancelling_extremes(
    device_str: str, backend: str
) -> None:
    """W4-GPU2-P2-02: FP64 dtau & dgamma accumulation keeps cancelling +-1e37/+-1e38 exact 0.0."""
    g_c = torch.ones((2048,), device=device_str, dtype=torch.float32)
    u_c = torch.ones((2048,), device=device_str, dtype=torch.float32)
    tau_c = torch.tensor(2.0, device=device_str, dtype=torch.float32, requires_grad=True)
    dy_c = torch.cat(
        [
            torch.full((1024,), 1e37, device=device_str, dtype=torch.float32),
            torch.full((1024,), -1e37, device=device_str, dtype=torch.float32),
        ]
    )
    y_cg = triton_conic_glu_fp32(g_c, u_c, tau_c, backend=backend)
    y_cg.backward(dy_c)
    assert bool(torch.isfinite(tau_c.grad).all())
    if backend == "triton":
        assert float(tau_c.grad.abs().max()) == 0.0
    else:
        assert float(tau_c.grad.abs().max()) <= 1e-14 * 2048.0 * 1e37

    for d_w in (64, 4096):
        m_rows = 2048 if d_w == 64 else 16
        xh = torch.ones((m_rows, d_w), device=device_str, dtype=torch.float32)
        gh = torch.ones((d_w,), device=device_str, dtype=torch.float32, requires_grad=True)
        thh = torch.zeros((1,), device=device_str, dtype=torch.float32, requires_grad=True)
        dy_h = torch.cat(
            [
                torch.full((m_rows // 2, d_w), 1e38, device=device_str, dtype=torch.float32),
                torch.full((m_rows // 2, d_w), -1e38, device=device_str, dtype=torch.float32),
            ],
            dim=0,
        )
        yh = triton_hsr_norm_fp32(xh, gh, thh, backend=backend)
        yh.backward(dy_h)
        assert bool(torch.isfinite(gh.grad).all())
        if backend == "triton":
            assert float(gh.grad.abs().max()) == 0.0
        else:
            assert float(gh.grad.abs().max()) <= 1e-14 * float(m_rows) * 1e38


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu2_p2_03_hsr_cpu_fallback_analytical_radial_clip_parity(
    device_str: str, backend: str
) -> None:
    """W4-GPU2-P2-03 + Carbon P2-2: Analytical cos_k^3 radial clip & sech^2 at 1e35 bimodal."""
    for bsz, row_vals in (
        (2, [1.0, 0.0, 2.0, 0.0, 1e35, 0.0, 2e35, 0.0]),
        (1, [1.0, 2.0, 1e35, 2e35]),
    ):
        xb = torch.tensor([row_vals], device=device_str, dtype=torch.float32)
        gb = torch.ones((len(row_vals) // bsz,), device=device_str, dtype=torch.float32)
        tb = torch.full((1,), 0.8, device=device_str, dtype=torch.float32)
        xt = xb.clone().requires_grad_(True)
        xc = xb.clone().requires_grad_(True)
        yt = triton_hsr_norm_fp32(xt, gb, tb, block_size=bsz, backend=backend)
        yt.sum().backward()
        yc = triton_hsr_norm_fp32(xc, gb, tb, block_size=bsz, backend="cpu")
        yc.sum().backward()
        _assert_close(yt, yc, atol=1e-5, rtol=1e-5, label=f"hsr_p203_bs{bsz}_fwd")
        _assert_close(xt.grad, xc.grad, atol=1e-23, rtol=1e-5, label=f"hsr_p203_bs{bsz}_dx")
        assert float(xc.grad[0, 0].item()) > 0.0 and float(xt.grad[0, 0].item()) > 0.0

    if device_str == "cpu":
        for bsz in (1, 2):
            xg = _det_randn((2, 8), seed=8800 + bsz, dtype=torch.float64).requires_grad_(True)
            gg = torch.ones((8 // bsz,), dtype=torch.float64, requires_grad=True)
            tg = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradcheck(
                lambda a, b, c, bs=bsz: triton_hsr_norm_fp32(a, b, c, block_size=bs, backend="cpu"),
                (xg, gg, tg),
                atol=1e-5,
                rtol=1e-4,
            )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_w4_gpu2_p2_04_bmdc_rope_extreme_tau_1e20_1e30_zero_nan_isometry(
    device_str: str, backend: str
) -> None:
    """W4-GPU2-P2-04: Cody-Waite |p64| >= 2^50 guard keeps tau=1e20/1e30 finite & isometric."""
    bmod = BMDCRoPE(16, n_scales=2).to(device=device_str)
    u_e = _det_randn((4, 2, 2), seed=8901, device=device_str).requires_grad_(True)
    tau_e = torch.tensor([1e20, -1e20, 1e30, 36_525.0], device=device_str, dtype=torch.float32)
    y_e = triton_bmdc_rope_fp32(
        u_e,
        bmod.raw_omega,
        bmod.raw_sigma,
        bmod.theta_gate,
        tau_days=tau_e,
        max_span_days=bmod.max_span_days,
        backend=backend,
    )
    assert bool(torch.isfinite(y_e.detach()).all())
    iso_e = float(
        (y_e.detach().double().norm(dim=-1) - u_e.detach().double().norm(dim=-1)).abs().max()
    )
    assert iso_e < 1e-5, f"BMDCRoPE extreme tau isometry drift={iso_e}"
    y_e.sum().backward()
    assert bool(torch.isfinite(u_e.grad).all())
    assert bool(torch.isfinite(bmod.raw_omega.grad).all())
    assert bool(torch.isfinite(bmod.raw_sigma.grad).all())
    assert bool(torch.isfinite(bmod.theta_gate.grad).all())


def _decimal_rmsnorm_800_ref(
    xv: list[float], wv: list[float], gv: list[float], eps: float
) -> tuple[list[float], list[float], list[float]]:
    """800-digit exact Decimal oracle for RMSNorm fwd + VJP."""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 800
        d = len(xv)
        dd = Decimal(d)
        xs = [Decimal.from_float(float(v)) for v in xv]
        ws = [Decimal.from_float(float(v)) for v in wv]
        gs = [Decimal.from_float(float(v)) for v in gv]
        ed = Decimal.from_float(float(eps))
        nsq = sum((a * a for a in xs), Decimal(0))
        rsq = nsq / dd + ed
        r = rsq.sqrt()
        if r == 0:
            return [0.0] * d, [0.0] * d, [0.0] * d
        ys = [float(a * b / r) for a, b in zip(xs, ws, strict=True)]
        gws = [float(c * a / r) for a, c in zip(xs, gs, strict=True)]
        us = [c * b for c, b in zip(gs, ws, strict=True)]
        if d == 1:
            gxs = [float(us[0] * ed / (r * r * r))] if ed > 0 else [0.0]
        elif nsq == 0:
            gxs = [float(u / r) for u in us]
        else:
            dot = sum((u * a for u, a in zip(us, xs, strict=True)), Decimal(0))
            r3 = r * rsq
            gxs = [float(u / r - (dot * a) / (dd * r3)) for u, a in zip(us, xs, strict=True)]
        return ys, gxs, gws


def test_exp_20ep_bug02_triton_fp64_safe_rmsnorm_decimal_parity_shapes_and_cudagraph() -> None:
    """[EXP-20EP-BUG-02] Fused Triton EFDD RMSNorm fwd+bwd parity, shapes, Graph, <=4 launches."""
    from mars_titan.v15.kernels.triton_v15_wave3_kernels import triton_fp64_safe_rmsnorm_fp32
    from mars_titan.v15.tier_b import candle_image_denoised_signals as cids

    enforce_strict_ieee_fp32_knobs()

    # 1) Enabled=False exact 0.000e+00 passthrough + strict #1934 checks on CPU & CUDA
    x_cpu = _det_randn((4, 16), seed=202602, device="cpu").requires_grad_(True)
    w_cpu = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    y_off = triton_fp64_safe_rmsnorm_fp32(x_cpu, w_cpu, enabled=False, backend="cpu")
    assert torch.equal(y_off, x_cpu)
    y_off.sum().backward()
    assert x_cpu.grad is not None and torch.allclose(x_cpu.grad, torch.ones_like(x_cpu))
    assert w_cpu.grad is not None and float(w_cpu.grad.abs().max()) == 0.0

    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        triton_fp64_safe_rmsnorm_fp32(
            torch.ones((2, 4), dtype=torch.bfloat16), torch.ones((4,), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match=r"eps must be finite >= 0\.0"):
        triton_fp64_safe_rmsnorm_fp32(x_cpu.detach(), w_cpu.detach(), eps=-1e-6)

    if not (torch.cuda.is_available() and _HAS_TRITON):
        return

    dev = torch.device("cuda:0")
    # 2) Adversarial 800-digit Decimal parity on CUDA float32 (1e38, 1e-40, cancel, D=1, near-1hot)
    adv_cases: list[tuple[str, list[float], list[float], list[float], float]] = [
        ("cx_cids_1_d1", [1e10], [1e30], [1.0], 1.0),
        ("huge_1e38", [1e38, -1e38], [1.5, 2.5], [1.0, -0.5], 1.0),
        ("tiny_1e_40", [1e-40, -2e-40], [1.5, 2.5], [1.0, -0.5], 0.0),
        ("tiny_1e_40_eps", [1e-40, -2e-40], [1.5, 2.5], [1.0, -0.5], 1e-6),
        ("near_1hot_cancel", [1e10, 1e-20], [1e30, 1e30], [1.0, 0.0], 1.0),
        ("opposing_1e17", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1e17, 1.0, -1e17], 0.0),
        ("opposing_1e38_gap252", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1e38, 1e-38, -1e38], 0.0),
        ("tiny_x_huge_eps", [1e-20, 1e-20], [1.0, 1.0], [1.0, 0.0], 1.0),
        ("zero_x_eps1e_6", [0.0, 0.0, 0.0], [2.0, -3.0, 4.0], [1.0, 0.5, -2.0], 1e-6),
        ("zero_x_eps0", [0.0, 0.0], [1.0, 2.0], [1.0, -1.0], 0.0),
        (
            "d64_xd_sum",
            [1.0, 1.0] + [1e-20] * 61 + [-1.0],
            [1.0] * 64,
            [0.0, 1.0] + [1.0] * 62,
            0.0,
        ),
    ]
    for name, xv, wv, gv, ev in adv_cases:
        # Quantize inputs to exact float32 first so 800-digit oracle evaluates exact float32 inputs
        x32 = torch.tensor(xv, device=dev, dtype=torch.float32, requires_grad=True)
        w32 = torch.tensor(wv, device=dev, dtype=torch.float32, requires_grad=True)
        g32 = torch.tensor(gv, device=dev, dtype=torch.float32)
        xv32 = x32.detach().cpu().double().tolist()
        wv32 = w32.detach().cpu().double().tolist()
        gv32 = g32.detach().cpu().double().tolist()
        ey, egx, egw = _decimal_rmsnorm_800_ref(xv32, wv32, gv32, ev)

        y64 = cids._fp64_safe_rmsnorm(x32, w32, eps=ev)
        assert y64.dtype == torch.float64
        y64.backward(g32.to(dtype=torch.float64))
        assert x32.grad is not None and w32.grad is not None
        for tag, got, exp, rtol in (
            ("y64", y64.detach().cpu().tolist(), ey, 1e-13),
            ("gx", x32.grad.detach().cpu().double().tolist(), egx, 1e-6),
            ("gw", w32.grad.detach().cpu().double().tolist(), egw, 1e-6),
        ):
            for a, b in zip(got, exp, strict=True):
                if math.isfinite(b):
                    if b == 0.0:
                        assert abs(a) <= 1e-30, f"{name}.{tag}: expected 0, got {a}"
                    elif abs(b) < 3.4e38 and abs(b) > 1e-37:
                        rel = abs(a - b) / abs(b)
                        assert rel <= rtol, f"{name}.{tag}: got={a!r} exp={b!r} rel={rel:.3e}"

    # 3) NaN & +-Inf propagation + batch isolation on CUDA float32
    xb = torch.tensor(
        [[float("nan"), 1.0], [float("inf"), 1.0], [3.0, 4.0]],
        device=dev,
        dtype=torch.float32,
        requires_grad=True,
    )
    wb = torch.ones((2,), device=dev, dtype=torch.float32, requires_grad=True)
    yb = cids._fp64_safe_rmsnorm(xb, wb, eps=1.0)
    yb.sum().backward()
    assert bool(torch.isnan(yb[0]).all().item())
    assert math.isnan(float(yb[1, 0].item())) and float(yb[1, 1].item()) == 0.0
    assert bool(torch.isfinite(yb[2]).all().item())
    assert xb.grad is not None and bool(torch.isnan(xb.grad[0]).all().item())
    assert bool(torch.isnan(xb.grad[1]).all().item())
    assert bool(torch.isfinite(xb.grad[2]).all().item())

    # 4) Arbitrary width sweep (single-tile + multi-tile D=1..8192) & non-contiguous layout parity
    for d_w in (1, 7, 127, 128, 129, 256, 1009, 2048, 4097, 8192):
        x_t = _det_randn((3, d_w), seed=7000 + d_w, device="cuda").requires_grad_(True)
        w_t = _det_randn((d_w,), seed=8000 + d_w, device="cuda").requires_grad_(True)
        g_t = _det_randn((3, d_w), seed=9000 + d_w, device="cuda")
        y_t = triton_fp64_safe_rmsnorm_fp32(x_t, w_t, eps=1e-6, backend="triton")
        y_t.backward(g_t)
        x_c = x_t.detach().cpu().requires_grad_(True)
        w_c = w_t.detach().cpu().requires_grad_(True)
        y_c = triton_fp64_safe_rmsnorm_fp32(x_c, w_c, eps=1e-6, backend="cpu")
        y_c.backward(g_t.detach().cpu())
        _assert_close(y_t, y_c, atol=1e-5, rtol=1e-5, label=f"rmsnorm_d{d_w}_fwd")
        _assert_close(x_t.grad, x_c.grad, atol=1e-5, rtol=1e-5, label=f"rmsnorm_d{d_w}_dx")
        _assert_close(w_t.grad, w_c.grad, atol=1e-5, rtol=1e-5, label=f"rmsnorm_d{d_w}_dw")

    # Non-contiguous transposed layout
    x_nc = _det_randn((2, 13, 5), seed=7077, device="cuda").transpose(1, 2)
    assert not x_nc.is_contiguous()
    x_nc_g = x_nc.detach().clone().transpose(1, 2).transpose(1, 2).requires_grad_(True)
    w_nc = _det_randn((13,), seed=7078, device="cuda").requires_grad_(True)
    y_nc = cids._fp64_safe_rmsnorm(x_nc_g, w_nc, eps=1e-6)
    y_nc.sum().backward()
    assert bool(torch.isfinite(y_nc).all()) and x_nc_g.grad is not None and w_nc.grad is not None

    # 5) Live (N=2048, D=2048) launch count <= 4 + zero syncs + CUDAGraph
    x_big = _det_randn((2048, 2048), seed=2048, device="cuda").requires_grad_(True)
    w_big = torch.ones((2048,), device=dev, dtype=torch.float32, requires_grad=True)
    dy_big = _det_randn((2048, 2048), seed=2049, device="cuda").to(dtype=torch.float64)
    # Warmup JIT
    y_w = cids._fp64_safe_rmsnorm(x_big, w_big, eps=1e-6)
    y_w.backward(dy_big)
    x_big.grad = None
    w_big.grad = None
    torch.cuda.synchronize(dev)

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
            y_p = cids._fp64_safe_rmsnorm(x_big, w_big, eps=1e-6)
            y_p.backward(dy_big)
        assert guard.clean and guard.total_syncs == 0
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    launch_calls = sum(int(ev.count) for ev in prof.key_averages() if "LaunchKernel" in ev.key)
    rmsnorm_kernels = sum(
        int(ev.count) for ev in prof.key_averages() if ev.key.startswith("_rmsnorm_efdd_")
    )
    assert 1 <= launch_calls <= 4, f"Expected 1..4 kernel launches for fwd+bwd, got {launch_calls}"
    assert rmsnorm_kernels == 3, f"Expected 3 fused _rmsnorm_efdd_* kernels, got {rmsnorm_kernels}"

    # 6) Batched grad_w cancellation ([1e38, 1.0, -1e38] -> exact sqrt(2)) & CUDAGraph replay
    x_gw = torch.tensor([[1.0, 0.0]] * 3, device=dev, dtype=torch.float32)
    w_gw = torch.ones((2,), device=dev, dtype=torch.float32, requires_grad=True)
    g_gw = torch.tensor([[1e38, 0.0], [1.0, 0.0], [-1e38, 0.0]], device=dev, dtype=torch.float64)
    cids._fp64_safe_rmsnorm(x_gw, w_gw, eps=0.0).backward(g_gw)
    assert w_gw.grad is not None
    assert abs(float(w_gw.grad[0].item()) - math.sqrt(2.0)) <= 1e-6
    assert float(w_gw.grad[1].item()) == 0.0

    x_cg = _det_randn((64, 256), seed=2050, device="cuda").requires_grad_(True)
    w_cg = torch.ones((256,), device=dev, dtype=torch.float32, requires_grad=True)
    g_cg = _det_randn((64, 256), seed=2051, device="cuda").to(dtype=torch.float64)
    cap_s = torch.cuda.Stream(device=dev)
    cap_s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(cap_s):
        y_w2 = cids._fp64_safe_rmsnorm(x_cg, w_cg, eps=1e-6)
        y_w2.backward(g_cg)
        del y_w2
    torch.cuda.current_stream(dev).wait_stream(cap_s)
    x_cg.grad = None
    w_cg.grad = None
    cg = torch.cuda.CUDAGraph()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Synchronization debug mode is a prototype feature",
                category=UserWarning,
            )
            torch.cuda.set_sync_debug_mode("error")
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            with torch.cuda.graph(cg, stream=cap_s):
                y_cg = cids._fp64_safe_rmsnorm(x_cg, w_cg, eps=1e-6)
                y_cg.backward(g_cg)
            cg.replay()
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize(dev)
    assert bool(torch.isfinite(y_cg).all())
    assert x_cg.grad is not None and bool(torch.isfinite(x_cg.grad).all())
    assert w_cg.grad is not None and bool(torch.isfinite(w_cg.grad).all())


def test_exp_20ep_bug02_audit_p0_p1_p2_partial_cancel_large_eps_gshift_and_auto_route() -> None:
    """[Audit #3051/#3055 P0-1, P1-4, P2-1, P2-3] Partial cancellation, eps=1e308, g_shift, auto."""
    from mars_titan.v15.kernels.triton_v15_wave3_kernels import triton_fp64_safe_rmsnorm_fp32
    from mars_titan.v15.tier_b import candle_image_denoised_signals as cids

    enforce_strict_ieee_fp32_knobs()
    if not (torch.cuda.is_available() and _HAS_TRITON):
        return
    dev = torch.device("cuda:0")

    def _check_gpu_vs_cpu_efdd(
        xv: torch.Tensor, wv: torch.Tensor, gv: torch.Tensor, eps_v: float, label: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xg = xv.to(device=dev, dtype=torch.float32).detach().clone().requires_grad_(True)
        wg = wv.to(device=dev, dtype=torch.float32).detach().clone().requires_grad_(True)
        gg = gv.to(device=dev, dtype=torch.float64)
        yg = cids._fp64_safe_rmsnorm(xg, wg, eps=eps_v)
        yg.backward(gg)

        xc = xv.cpu().to(dtype=torch.float32).detach().clone().requires_grad_(True)
        wc = wv.cpu().to(dtype=torch.float32).detach().clone().requires_grad_(True)
        gc = gv.cpu().to(dtype=torch.float64)
        yc = cids._fp64_safe_rmsnorm(xc, wc, eps=eps_v)
        yc.backward(gc)

        assert xg.grad is not None and xc.grad is not None
        assert wg.grad is not None and wc.grad is not None
        assert bool(torch.isfinite(yg).all()), f"{label}: non-finite y"
        _assert_close(yg.detach().cpu(), yc.detach(), atol=1e-38, rtol=1e-12, label=f"{label}_y")
        dx_g, dx_c = xg.grad.detach().cpu(), xc.grad.detach()
        fin_dx = torch.isfinite(dx_c)
        if bool(fin_dx.any()):
            assert bool(torch.isfinite(dx_g[fin_dx]).all()), f"{label}: non-finite dx"
            _assert_close(dx_g[fin_dx], dx_c[fin_dx], atol=1e-38, rtol=1e-5, label=f"{label}_dx")
        if bool((~fin_dx).any()):
            assert torch.equal(dx_g[~fin_dx], dx_c[~fin_dx]), (
                f"{label}: expected matching non-finite FP32 overflow dx"
            )
        dw_g, dw_c = wg.grad.detach().cpu(), wc.grad.detach()
        fin_dw = torch.isfinite(dw_c)
        if bool(fin_dw.any()):
            assert bool(torch.isfinite(dw_g[fin_dw]).all()), f"{label}: non-finite dw"
            _assert_close(dw_g[fin_dw], dw_c[fin_dw], atol=1e-38, rtol=1e-5, label=f"{label}_dw")
        if bool((~fin_dw).any()):
            assert torch.equal(dw_g[~fin_dw], dw_c[~fin_dw]), (
                f"{label}: expected matching non-finite FP32 overflow dw"
            )
        return dx_g, dw_g

    # 1) [P0-1] #3051 D=256 cross-tile 2^48 partial cancellation (`g=[2^48, 1.03125, -2^48]`)
    x_p0a = torch.ones((1, 256), dtype=torch.float32)
    w_p0a = torch.ones((256,), dtype=torch.float32)
    g_p0a = torch.zeros((1, 256), dtype=torch.float64)
    g_p0a[0, 0] = float(2**48)
    g_p0a[0, 1] = 1.03125
    g_p0a[0, 128] = -float(2**48)
    dx_p0a, _ = _check_gpu_vs_cpu_efdd(x_p0a, w_p0a, g_p0a, 0.0, "p0_2pow48_dx")
    assert abs(float(dx_p0a[0, 2].item()) - (-1.03125 / 256.0)) / (1.03125 / 256.0) <= 1e-6

    # 2) [P0-1] #3051 compound opposite-sign cancel (D=4 & D=256 cross-tile, 0 sign flips!)
    for d_cmp, idx_hi2 in ((4, 2), (256, 128)):
        x_cmp = torch.ones((1, d_cmp), dtype=torch.float32)
        w_cmp = torch.ones((d_cmp,), dtype=torch.float32)
        g_cmp = torch.zeros((1, d_cmp), dtype=torch.float64)
        g_cmp[0, 0] = float(2**36)
        g_cmp[0, 1] = 3.0 + float(2**-17)
        g_cmp[0, idx_hi2] = -float(2**36)
        g_cmp[0, idx_hi2 + 1] = 1.0 + float(2**-23)
        dx_cmp, _ = _check_gpu_vs_cpu_efdd(x_cmp, w_cmp, g_cmp, 0.0, f"p0_compound_d{d_cmp}")
        if d_cmp == 4:
            # True dx[3] = -1.81794e-6 (strictly NEGATIVE!)
            assert float(dx_cmp[0, 3].item()) < -1.5e-6

    # 3) [P0-1] #3055 D=256 cross-tile pure-FP32 partial cancellation
    x_p0c = torch.zeros((1, 256), dtype=torch.float32)
    g_p0c = torch.zeros((1, 256), dtype=torch.float64)
    x_p0c[0, 0] = 1.0
    g_p0c[0, 0] = 1.0
    x_p0c[0, 1] = float(2**-27)
    g_p0c[0, 1] = float(2**-26)
    x_p0c[0, 128] = -1.0
    g_p0c[0, 128] = 1.0
    x_p0c[0, 129] = float(2**-23)
    g_p0c[0, 129] = float(2**-22)
    x_p0c[0, 130] = 1.0
    _check_gpu_vs_cpu_efdd(x_p0c, torch.ones((256,), dtype=torch.float32), g_p0c, 0.0, "p0_3055_dx")

    # 4) [P0-1] bwd_dw M=64 2-tile cross-tile partial cancellation (`#3051` + `#3055`)
    x_dw1 = torch.ones((64, 1), dtype=torch.float32)
    g_dw1 = torch.zeros((64, 1), dtype=torch.float64)
    g_dw1[0, 0] = float(2**48)
    g_dw1[1, 0] = 1.03125
    g_dw1[32, 0] = -float(2**48)
    _, dw1 = _check_gpu_vs_cpu_efdd(
        x_dw1, torch.ones((1,), dtype=torch.float32), g_dw1, 0.0, "p0_dw1"
    )
    assert abs(float(dw1[0].item()) - 1.03125) / 1.03125 <= 1e-6

    x_dw2 = torch.zeros((64, 1), dtype=torch.float32)
    g_dw2 = torch.zeros((64, 1), dtype=torch.float64)
    x_dw2[0, 0] = 1.0
    g_dw2[0, 0] = 1.0
    x_dw2[1, 0] = float(2**-27)
    g_dw2[1, 0] = float(2**-26)
    x_dw2[32, 0] = -1.0
    g_dw2[32, 0] = 1.0
    x_dw2[33, 0] = float(2**-23)
    g_dw2[33, 0] = float(2**-22)
    _check_gpu_vs_cpu_efdd(x_dw2, torch.ones((1,), dtype=torch.float32), g_dw2, 0.0, "p0_dw2")

    # 5) [P1-4] Large eps (`1e308 D=2`, `1e306 D=2048`), D=1 underflow, and bwd_dw `g=+-1e308`
    _check_gpu_vs_cpu_efdd(
        torch.ones((1, 2), dtype=torch.float32),
        torch.ones((2,), dtype=torch.float32),
        torch.ones((1, 2), dtype=torch.float64),
        1e308,
        "p14_eps1e308_d2",
    )
    _check_gpu_vs_cpu_efdd(
        torch.ones((1, 2048), dtype=torch.float32),
        torch.ones((2048,), dtype=torch.float32),
        torch.ones((1, 2048), dtype=torch.float64),
        1e306,
        "p14_eps1e306_d2048",
    )
    dx_d1, _ = _check_gpu_vs_cpu_efdd(
        torch.tensor([[1e38]], dtype=torch.float32),
        torch.tensor([1e38], dtype=torch.float32),
        torch.tensor([[1e300]], dtype=torch.float64),
        1e-250,
        "p14_d1_underflow",
    )
    assert abs(float(dx_d1[0, 0].item()) - 1e-26) / 1e-26 <= 1e-5

    _, dw_big = _check_gpu_vs_cpu_efdd(
        torch.ones((5, 1), dtype=torch.float32),
        torch.ones((1,), dtype=torch.float32),
        torch.tensor([[1e308], [1e308], [-1e308], [-1e308], [1.0]], dtype=torch.float64),
        0.0,
        "p14_dw_1e308",
    )
    assert abs(float(dw_big[0].item()) - 1.0) <= 1e-6

    # 6) [P2-1] backend="auto" with (CUDA FP32 x, CUDA FP64 weight) auto-routes to reference path
    x_mix = _det_randn((4, 16), seed=3056, device="cuda").requires_grad_(True)
    w_mix = _det_randn((16,), seed=3057, device="cuda", dtype=torch.float64).requires_grad_(True)
    y_mix = triton_fp64_safe_rmsnorm_fp32(x_mix, w_mix, eps=1e-6, backend="auto")
    y_mix.sum().backward()
    assert y_mix.dtype == torch.float32 and bool(torch.isfinite(y_mix).all())
    assert x_mix.grad is not None and w_mix.grad is not None
    assert bool(torch.isfinite(x_mix.grad).all()) and bool(torch.isfinite(w_mix.grad).all())

    # 7) [P2-3] Post-16-band residual fold parity (>16 cancelling exponent bands + tail)
    n_clusters = 18
    d_fold = 2 * n_clusters + 2
    x_fld = torch.ones((1, d_fold), dtype=torch.float32)
    w_fld = torch.ones((d_fold,), dtype=torch.float32)
    g_fld = torch.zeros((1, d_fold), dtype=torch.float64)
    for k_c in range(n_clusters):
        mag = math.ldexp(1.0, 760 - 40 * k_c)
        g_fld[0, 2 * k_c] = mag
        g_fld[0, 2 * k_c + 1] = -mag
    g_fld[0, 2 * n_clusters] = 1.0
    _check_gpu_vs_cpu_efdd(x_fld, w_fld, g_fld, 0.0, "p23_post16_fold")


def test_pass3_rmsnorm_p2_butterfly_d8192_and_d2_550dec_exact_parity() -> None:
    """Closes `#3073 [P2-1..3]` & `#3074 [P2-1/P2-3]` on Triton Safe-EFDD RMSNorm."""
    import decimal

    from mars_titan.v15.kernels import triton_v15_wave3_kernels as w3k
    from mars_titan.v15.tier_b.candle_image_denoised_signals import _FP64SafeRMSNormFn

    # Dead unused constants pruned (`#3073 [P2-3]` & `#3074 [P2-3]`)
    assert not hasattr(w3k, "_W3_F64_BITS_POW2_NEG48")
    assert not hasattr(w3k, "_W3_F64_BITS_POW2_NEG25")

    if not (_HAS_TRITON and torch.cuda.is_available()):
        pytest.skip("CUDA + Triton required for Safe-EFDD RMSNorm GPU regression")
    dev = torch.device("cuda:0")

    # 1) `#3073 [P2-1]`: D=2 10^550 dynamic-range Pass-3 combined shift (exact 1.0e-26)
    x_2 = torch.tensor([[1e38, 1e38]], device=dev, dtype=torch.float32)
    w_2 = torch.tensor([1e38, 1e38], device=dev, dtype=torch.float32)
    g_2 = torch.tensor([[1e300, 1e300]], device=dev, dtype=torch.float64)
    _, xc, wc, r_hi, r_lo, nsq_h, nsq_l, fl = w3k._triton_fp64_safe_rmsnorm_fwd_raw(
        x_2, w_2, 1e-250, out_dtype=torch.float32
    )
    dx_2, dw_2 = w3k._triton_fp64_safe_rmsnorm_bwd_raw(
        xc,
        wc,
        g_2,
        r_hi,
        r_lo,
        nsq_h,
        nsq_l,
        fl,
        1e-250,
        (1, 2),
        need_dx=True,
        need_dw=True,
        x_dtype=torch.float64,
        w_dtype=torch.float64,
        w_device=dev,
    )
    assert dx_2 is not None and dw_2 is not None
    assert bool(torch.isfinite(dx_2).all())
    for col in range(2):
        assert abs(float(dx_2[0, col].item()) - 1e-26) / 1e-26 <= 1e-5

    # 2) `#3074 [P2-1]`: D=8192 32-tile butterfly-aligned double-boundary (<= 1 FP32 ULP!)
    d8 = 8192
    x8 = torch.ones((1, d8), device=dev, dtype=torch.float32)
    w8 = torch.ones((d8,), device=dev, dtype=torch.float32)
    g8_base = torch.empty((1, d8), device=dev, dtype=torch.float32)
    g8_base[0, : d8 // 2] = 1048576.0
    g8_base[0, d8 // 2 :] = -1048576.0
    for mean_val in (16.0, 64.0, 256.0):
        g_t = g8_base.clone()
        g_t[0, 1] = mean_val * (1.0 + 2.0**-19)
        g_t[0, 0] = 1048576.0 + mean_val * d8 - (g_t[0, 1] - 1048576.0)
        g_cpu = [decimal.Decimal.from_float(float(v)) for v in g_t[0].cpu().tolist()]
        with decimal.localcontext() as ctx:
            ctx.prec = 200
            ref_dx1 = float(g_cpu[1] - sum(g_cpu) / decimal.Decimal(d8))
        xi8 = x8.clone().requires_grad_(True)
        wi8 = w8.clone().requires_grad_(True)
        out8 = _FP64SafeRMSNormFn.apply(xi8, wi8, 0.0)
        out8.backward(g_t)
        assert xi8.grad is not None and wi8.grad is not None
        got_dx1 = float(xi8.grad[0, 1].item())
        rel8 = abs(got_dx1 - ref_dx1) / max(abs(ref_dx1), 1e-30)
        assert rel8 <= 1e-6, f"D=8192 butterfly mean={mean_val}: rel={rel8:.3e}"


def test_pass5_rmsnorm_dx_fp64_double_boundary_high_precision() -> None:
    """Closes `#3096/#3099 [P2-2]`: DX_FP64=True achieves <= 1e-14 on D=8192 butterfly."""
    import decimal

    from mars_titan.v15.kernels import triton_v15_wave3_kernels as w3k

    if not (_HAS_TRITON and torch.cuda.is_available()):
        pytest.skip("CUDA + Triton required for DX_FP64 high-precision RMSNorm regression")
    dev = torch.device("cuda:0")
    d8 = 8192
    x8 = torch.ones((1, d8), device=dev, dtype=torch.float32)
    w8 = torch.ones((d8,), device=dev, dtype=torch.float32)
    g8_base = torch.empty((1, d8), device=dev, dtype=torch.float32)
    g8_base[0, : d8 // 2] = 1048576.0
    g8_base[0, d8 // 2 :] = -1048576.0

    for mean_val in (16.0, 64.0, 256.0):
        g_t = g8_base.clone()
        g_t[0, 1] = mean_val * (1.0 + 2.0**-19)
        g_t[0, 0] = 1048576.0 + mean_val * d8 - (g_t[0, 1] - 1048576.0)
        g_cpu = [decimal.Decimal.from_float(float(v)) for v in g_t[0].cpu().tolist()]
        with decimal.localcontext() as ctx:
            ctx.prec = 200
            ref_dx1 = float(g_cpu[1] - sum(g_cpu) / decimal.Decimal(d8))

        _, xc, wc, r_hi, r_lo, nsq_h, nsq_l, fl = w3k._triton_fp64_safe_rmsnorm_fwd_raw(
            x8, w8, 0.0, out_dtype=torch.float32
        )
        dx64, _ = w3k._triton_fp64_safe_rmsnorm_bwd_raw(
            xc,
            wc,
            g_t.to(dtype=torch.float64),
            r_hi,
            r_lo,
            nsq_h,
            nsq_l,
            fl,
            0.0,
            (1, d8),
            need_dx=True,
            need_dw=False,
            x_dtype=torch.float64,
            w_dtype=torch.float32,
            w_device=dev,
        )
        assert dx64 is not None and dx64.dtype == torch.float64
        got_dx1 = float(dx64[0, 1].item())
        rel64 = abs(got_dx1 - ref_dx1) / max(abs(ref_dx1), 1e-30)
        assert rel64 <= 1e-14, f"DX_FP64=True D=8192 butterfly mean={mean_val}: rel={rel64:.3e}"

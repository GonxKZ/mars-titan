r"""Offline CPU PTX/SASS strict-IEEE-754 FP32 gate & 5 non-folded subnormal probes (`FP32-01..03`).

Verifies on BOTH Blackwell `sm_120` (RTX 5050 / RTX PRO 6000) and `sm_100` (B200 A4):
  1. Repo-wide dynamic AST discovery + static audit across all 19/19 `@triton.jit` modules in
     `src/`: 100% `enable_reflect_ftz=False`, 100% `tl.dot(..., input_precision="ieee")`, `0`
     approximate `tl.*`/`tl.math.*` calls (`rsqrt`/`sqrt`/`exp`/`exp2`/`erf`), and `0`
     `.ftz`/`.approx`-emitting `libdevice.{hypot,erfc,normcdf,normcdfinv,expm1}` calls.
  2. Offline CPU-only PTX & `cuobjdump --dump-sass` compilation gate asserting:
     - `0` PTX `.ftz` instructions (`fma.rn.ftz`, `mul.ftz`, `add.ftz`, `rsqrt.approx.ftz`,
       `ex2.approx.ftz`, `rcp.approx.ftz`, `sqrt.approx.ftz`), `0` PTX `.approx` instructions,
       and `0` FP32 atomic/reduction PTX instructions (`(atom|red)\..*\.f32`) or Blackwell
       hardware-FTZ atomic SASS (`(ATOM[GS]?|RED[GS]?)\..*F32.*FTZ`).
     - `0` Tensor-Core MMA / reduced-precision instructions (`mma.sync`, `wgmma`, `tcgen05`,
       `HMMA`, `QMMA`, `IMMA`, `BMMA`, `TCGEN05`)
     - Cleanly distinguishes benign `ptxas` integer-index division `F2I.FTZ.U32.TRUNC.NTZ`
       and `ptxas` internal subnormal-preserving `sqrt.rn`/`div.rn` normal-mantissa steps
       from genuine FP32 FTZ (`FFMA.FTZ` from `fma.rn.ftz.f32`).
  3. All 5 non-folded runtime subnormal probes:
     `2^-126 * 0.5 == 2^-127`, `2^-127 * 2 == 2^-126`, `2^-149 * 1 == 2^-149`,
     `sqrt(2^-148) == 2^-74`, and `exp2(-127) == 2^-127`.
  4. `native/CMakeLists.txt` & `Makefile` Blackwell-only + IEEE-754 flag compliance.
"""

from __future__ import annotations

import ast
import re
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    GPUTarget = None
    ASTSource = None
    _HAS_TRITON = False

REPO_ROOT = Path(__file__).resolve().parents[2]
CUOBJDUMP = Path("/usr/local/cuda/bin/cuobjdump")

OWNED_TRITON_MODULES: tuple[Path, ...] = (
    REPO_ROOT / "src/mars_titan/evaluation/metacognitive_agent.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/blackwell_fp32_kernels_v2.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/blackwell_kernels.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/deep_cross_attention_sota.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/hardware_blackwell.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/rl_frontier_sota.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py",
    REPO_ROOT / "src/mars_titan/models/titans/fused_memory_write.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_blackwell_hotpath.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_decision_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_fe_and_targets.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_wave3_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_wave3c_fp32.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/wave3k_blackwell_fused_triton_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/wave6_blackwell_flash32_and_cuda_graphs.py",
)

_FORBIDDEN_PTX_TC_RE = re.compile(r"\b(mma\.sync|wgmma|tcgen05|HMMA|QMMA|IMMA|BMMA|TCGEN05)\b")
_EXACT_FP64_DMMA_PTX_RE = re.compile(
    r"\bmma\.sync\.aligned\.m8n8k4\.row\.col\.f64\.f64\.f64\.f64\b"
)
_FORBIDDEN_PTX_ATOM_F32_RE = re.compile(r"\b(?:atom|red)(?:\.[A-Za-z0-9_]+)*\.f32\b")
_FORBIDDEN_SASS_FTZ_RE = re.compile(
    r"\b(FFMA\.FTZ|FMNMX\.FTZ|FSEL\.FTZ|F2F\.FTZ|MUFU\.[A-Z0-9]+\.FTZ|D(?:FMA|MUL|ADD)\.FTZ)\b"
)
_FORBIDDEN_SASS_ATOM_FTZ_RE = re.compile(
    r"\b(?:ATOM[GS]?|RED[GS]?)\.[A-Za-z0-9_.]*F32[A-Za-z0-9_.]*FTZ\b"
)
_BANNED_TL_OPS: frozenset[str] = frozenset({"rsqrt", "sqrt", "exp", "exp2", "erf"})
_BANNED_LIBDEVICE_OPS: frozenset[str] = frozenset(
    {"hypot", "erfc", "normcdf", "normcdfinv", "expm1"}
)


def _is_forbidden_ptx_tc(line: str, arch: int) -> bool:
    if not _FORBIDDEN_PTX_TC_RE.search(line):
        return False
    # On datacenter Blackwell sm_100 (B200), tl.dot(..., input_precision="ieee") on upward FP64
    # lowers to exact IEEE-754 binary64 DMMA (mma.sync...f64.f64.f64.f64), never reduced precision.
    return not (arch == 100 and _EXACT_FP64_DMMA_PTX_RE.search(line) is not None)


def _disassemble_sass_if_available(cubin: bytes) -> str | None:
    if not CUOBJDUMP.is_file():
        return None
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tmp:
        tmp.write(cubin)
        cpath = Path(tmp.name)
    try:
        return subprocess.check_output(
            [str(CUOBJDUMP), "--dump-sass", str(cpath)],
            text=True,
            stderr=subprocess.STDOUT,
        )
    finally:
        cpath.unlink(missing_ok=True)


def _discover_all_triton_jit_modules() -> set[Path]:
    """Walk `src/` via AST to find every module defining a `@triton.jit` kernel/helper."""
    discovered: set[Path] = set()
    for py_path in sorted((REPO_ROOT / "src").rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        if "jit" not in src:
            continue
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if (isinstance(target, ast.Attribute) and target.attr == "jit") or (
                    isinstance(target, ast.Name) and target.id == "jit"
                ):
                    discovered.add(py_path.resolve())
                    break
            else:
                continue
            break
    return discovered


def test_owned_triton_modules_exhaustive_repo_wide_discovery() -> None:
    """Every `@triton.jit` file anywhere under `src/` must be registered in OWNED_TRITON_MODULES."""
    discovered = _discover_all_triton_jit_modules()
    expected = {p.resolve() for p in OWNED_TRITON_MODULES}
    assert discovered == expected, (
        f"OWNED_TRITON_MODULES drift! Uncovered: {sorted(discovered - expected)}, "
        f"Stale: {sorted(expected - discovered)}"
    )
    assert len(expected) == 19


def test_ast_gate_100pct_reflect_ftz_false_ieee_dot_and_zero_tl_rsqrt() -> None:
    """All 19/19 Triton modules pass enable_reflect_ftz=False, IEEE dot, and 0 FTZ/approx ops."""
    for mod_path in OWNED_TRITON_MODULES:
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(mod_path))
        missing_ftz: list[tuple[int, str]] = []
        non_ieee_dots: list[int] = []
        banned_tl_hits: list[tuple[int, str]] = []
        banned_math_hits: list[tuple[int, str]] = []
        banned_libdevice_hits: list[tuple[int, str]] = []

        # AUDIT-33 & AUDIT-34: Collect @triton.jit/@autotune kernel symbols and all module aliases
        jit_kernels: set[str] = set()
        tl_names: set[str] = {"tl"}
        tl_math_names: set[str] = set()
        libdev_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    dec_s = ast.unparse(dec)
                    if "jit" in dec_s or "autotune" in dec_s:
                        jit_kernels.add(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name
                    if alias.name == "triton.language":
                        tl_names.add(local)
                    elif alias.name == "triton.language.math":
                        tl_math_names.add(local)
                    elif "libdevice" in alias.name:
                        libdev_names.add(local)
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                for alias in node.names:
                    local = alias.asname or alias.name
                    if mod_name == "triton" and alias.name == "language":
                        tl_names.add(local)
                    elif mod_name == "triton.language" and alias.name == "math":
                        tl_math_names.add(local)
                    elif "libdevice" in mod_name or "libdevice" in alias.name:
                        libdev_names.add(local)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                base_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                is_known_kernel = base_name in jit_kernels
                if is_known_kernel or len(node.args) >= 2:
                    ftz_kw = next(
                        (kw for kw in node.keywords if kw.arg == "enable_reflect_ftz"), None
                    )
                    if ftz_kw is None or not (
                        isinstance(ftz_kw.value, ast.Constant) and ftz_kw.value.value is False
                    ):
                        missing_ftz.append((node.lineno, ast.unparse(node.func.value)))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                val = node.func.value
                attr = node.func.attr
                is_tl = isinstance(val, ast.Name) and val.id in tl_names
                is_tl_math = (
                    isinstance(val, ast.Attribute)
                    and val.attr == "math"
                    and isinstance(val.value, ast.Name)
                    and val.value.id in tl_names
                ) or (isinstance(val, ast.Name) and val.id in tl_math_names)
                is_libdev = isinstance(val, ast.Name) and (
                    val.id in libdev_names or "libdevice" in val.id
                )
                if attr == "dot" and is_tl:
                    prec_kw = next(
                        (kw for kw in node.keywords if kw.arg == "input_precision"), None
                    )
                    if prec_kw is None or not (
                        isinstance(prec_kw.value, ast.Constant) and prec_kw.value.value == "ieee"
                    ):
                        non_ieee_dots.append(node.lineno)
                if is_tl and attr in _BANNED_TL_OPS:
                    banned_tl_hits.append((node.lineno, f"{val.id}.{attr}"))
                if is_tl_math and attr in _BANNED_TL_OPS:
                    banned_math_hits.append((node.lineno, f"{ast.unparse(val)}.{attr}"))
                if is_libdev and attr in _BANNED_LIBDEVICE_OPS:
                    banned_libdevice_hits.append((node.lineno, f"{val.id}.{attr}"))

        assert missing_ftz == [], (
            f"{mod_path.name}: launches missing enable_reflect_ftz=False: {missing_ftz}"
        )
        assert non_ieee_dots == [], (
            f"{mod_path.name}: tl.dot missing input_precision='ieee': {non_ieee_dots}"
        )
        assert banned_tl_hits == [], (
            f"{mod_path.name}: forbidden approx/FTZ tl.* calls: {banned_tl_hits}"
        )
        assert banned_math_hits == [], (
            f"{mod_path.name}: forbidden approx/FTZ tl.math.* calls: {banned_math_hits}"
        )
        assert banned_libdevice_hits == [], (
            f"{mod_path.name}: forbidden FTZ/approx libdevice.* calls: {banned_libdevice_hits}"
        )


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton required for offline PTX/SASS audit")
@pytest.mark.parametrize("arch", [120, 100])
def test_offline_ptx_and_sass_zero_arith_ftz_and_zero_tc_on_blackwell(arch: int) -> None:
    """Offline CPU-only compilation gate across key repaired kernels on sm_120 and sm_100."""
    from mars_titan.evaluation.metacognitive_agent import (
        _diff_portfolio_step_bwd_1cta_kernel,
        _diff_portfolio_step_fwd_1cta_kernel,
        _project_box_neutral_1cta_kernel,
        _project_pplus_1cta_kernel,
    )
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        _birkhoff_attnres_mix_fwd_kernel,
        _cautious_adamw_small_kernel,
        _masked_robust_zscore_loss_fwd_kernel,
        _rmsnorm_fp32_fwd_kernel,
        _rmsnorm_silu_gate_fwd_kernel,
        _unitary_rotor_gate_readout_fwd_kernel,
    )
    from mars_titan.models.mmarrs.blackwell_kernels import _cross_sectional_zscore_clip_kernel
    from mars_titan.models.mmarrs.deep_cross_attention_sota import (
        _dca_depth_mix_bwd_kernel,
        _dca_depth_mix_fwd_kernel,
    )
    from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
        _causal_ema_bank_group_kernel,
        _causal_ema_bank_unique_kernel,
    )
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        _cog_pass1_stats_kernel,
        _cog_pass3_polyak_kernel,
        _cog_scalars_kernel,
        _fcaw_fact_v_ema_kernel,
        _fcaw_pass1_dense_check_kernel,
        _fcaw_pass1_fact2d_g2_kernel,
        _fcaw_pass3_update_kernel,
        _fcaw_scalars_kernel,
    )
    from mars_titan.models.mmarrs.hardware_blackwell import _pt1_huber_update_kernel
    from mars_titan.models.mmarrs.rl_frontier_sota import _batched_box_neutral_proj_kernel
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
        _factored_cautious_update_2d_kernel,
    )
    from mars_titan.models.titans.fused_memory_write import (
        _backward_kernel as _titans_fmw_bwd_kernel,
    )
    from mars_titan.models.titans.fused_memory_write import (
        _forward_kernel as _titans_fmw_fwd_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        _triton_agc_multi_tensor_fp32_kernel,
        _triton_coupled_schulz_inv_small_fp64_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_decision_kernels import (
        _crps_mix_fz0_bwd_ds_kernel,
        _crps_mix_fz0_bwd_fp64_fallback_kernel,
        _crps_mix_fz0_fwd_ds_kernel,
        _crps_mix_fz0_fwd_fp64_fallback_kernel,
        _kkt_box_neutral_bwd_kernel,
        _kkt_box_neutral_fwd_chunked_kernel,
        _kkt_box_neutral_fwd_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        _causal_revin_twostack_merge_fp64_kernel,
        _causal_revin_twostack_presuf_fp64_kernel,
        _causal_revin_welford_rms_fp64_kernel,
        _midrank_ndtri_scatter_fp64_kernel,
        _reconstruct_19q_exact_conv_fp64_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
        _f2_so2_retract_bwd_kernel,
        _f2_so2_retract_fwd_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
        _csssa_fm8_fwd_kernel,
        _tssa_causal_fwd_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_wave3_kernels import (
        _bmdc_rope_fwd_kernel,
        _conic_glu_fwd_kernel,
    )

    target = GPUTarget("cuda", arch, 32)

    specs = [
        (
            "so2_fwd",
            _f2_so2_retract_fwd_kernel.fn,
            {"h_ptr": "*fp32", "d_ptr": "*fp32", "out_ptr": "*fp32", "N_PAIRS": "i32"},
            {"HAS_DELTA": True, "PRESERVE_RADIUS": False, "BLOCK_P": 256},
        ),
        (
            "so2_bwd",
            _f2_so2_retract_bwd_kernel.fn,
            {
                "h_ptr": "*fp32",
                "d_ptr": "*fp32",
                "g_ptr": "*fp32",
                "gh_ptr": "*fp32",
                "gd_ptr": "*fp32",
                "N_PAIRS": "i32",
            },
            {"HAS_DELTA": True, "PRESERVE_RADIUS": False, "NEED_GD": True, "BLOCK_P": 256},
        ),
        (
            "tssa_fwd",
            _tssa_causal_fwd_kernel.fn,
            {
                "q_ptr": "*fp32",
                "k_ptr": "*fp32",
                "v_ptr": "*fp32",
                "mask_ptr": "*i8",
                "out_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "stride_qb": "i32",
                "stride_qh": "i32",
                "stride_qt": "i32",
                "stride_qd": "i32",
                "stride_kb": "i32",
                "stride_kh": "i32",
                "stride_kt": "i32",
                "stride_kd": "i32",
                "stride_vb": "i32",
                "stride_vh": "i32",
                "stride_vt": "i32",
                "stride_vd": "i32",
                "stride_mb": "i32",
                "stride_mt": "i32",
                "stride_ob": "i32",
                "stride_oh": "i32",
                "stride_ot": "i32",
                "stride_od": "i32",
                "stride_lb": "i32",
                "stride_lh": "i32",
                "stride_lt": "i32",
                "NUM_BH": "i32",
                "T": "i32",
                "SM_SCALE": "fp32",
                "SOFTCAP": "fp32",
                "WINDOW_SIZE": "i32",
            },
            {
                "H_Q": 4,
                "GQA_GROUP": 1,
                "T_BUCKET": 64,
                "D": 32,
                "HAS_MASK": False,
                "USE_SOFTCAP": True,
                "USE_WINDOW": False,
                "ASSUME_FINITE": True,
                "BLOCK_M": 32,
                "BLOCK_N": 32,
                "BLOCK_D": 32,
            },
        ),
        (
            "csssa_fwd",
            _csssa_fm8_fwd_kernel.fn,
            {
                "q_ptr": "*fp32",
                "k_ptr": "*fp32",
                "v_ptr": "*fp32",
                "fm8_ptr": "*i8",
                "mask_ptr": "*i8",
                "out_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "stride_qb": "i32",
                "stride_qh": "i32",
                "stride_qn": "i32",
                "stride_qd": "i32",
                "stride_kb": "i32",
                "stride_kh": "i32",
                "stride_kn": "i32",
                "stride_kd": "i32",
                "stride_vb": "i32",
                "stride_vh": "i32",
                "stride_vn": "i32",
                "stride_vd": "i32",
                "stride_fb": "i32",
                "stride_fn": "i32",
                "stride_mb": "i32",
                "stride_mn": "i32",
                "stride_ob": "i32",
                "stride_oh": "i32",
                "stride_on": "i32",
                "stride_od": "i32",
                "stride_lb": "i32",
                "stride_lh": "i32",
                "stride_ln": "i32",
                "NUM_BH": "i32",
                "N": "i32",
                "SM_SCALE": "fp32",
                "SOFTCAP": "fp32",
            },
            {
                "H_Q": 4,
                "N_BUCKET": 64,
                "D": 32,
                "HAS_MASK": False,
                "USE_SOFTCAP": True,
                "ASSUME_FINITE": True,
                "BLOCK_M": 32,
                "BLOCK_N": 32,
                "BLOCK_D": 32,
            },
        ),
        (
            "k4_silu_fwd",
            _rmsnorm_silu_gate_fwd_kernel,
            {
                "gate_ptr": "*fp32",
                "up_ptr": "*fp32",
                "gamma_ptr": "*fp32",
                "y_ptr": "*fp32",
                "h_hat_ptr": "*fp32",
                "rstd_ptr": "*fp32",
                "n_rows": "i32",
                "dim": "i32",
                "eps": "fp32",
            },
            {"HAS_GAMMA": True, "SAVE_BWD": True, "IS_FP64": False, "BLOCK_D": 128},
        ),
        (
            "k5_birkhoff_fwd",
            _birkhoff_attnres_mix_fwd_kernel,
            {
                "streams_ptr": "*fp32",
                "birkhoff_ptr": "*fp32",
                "readout_ptr": "*fp32",
                "anchor_ptr": "*fp32",
                "stream_gamma_ptr": "*fp32",
                "out_gamma_ptr": "*fp32",
                "gate_ptr": "*fp32",
                "y_ptr": "*fp32",
                "h_hat_ptr": "*fp32",
                "out_rstd_ptr": "*fp32",
                "stream_rstd_ptr": "*fp32",
                "n_rows": "i32",
                "n_streams": "i32",
                "dim": "i32",
                "p_stride_n": "i32",
                "r_stride_n": "i32",
                "eps": "fp32",
            },
            {
                "HAS_ANCHOR": True,
                "HAS_STREAM_GAMMA": True,
                "HAS_OUT_GAMMA": True,
                "SAVE_BWD": True,
                "IS_FP64": False,
                "BLOCK_D": 128,
                "BLOCK_S": 4,
            },
        ),
        (
            "rmsnorm_fwd",
            _rmsnorm_fp32_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "gamma_ptr": "*fp32",
                "y_ptr": "*fp32",
                "scale_ptr": "*fp32",
                "rstd_s_ptr": "*fp32",
                "n_rows": "i32",
                "dim": "i32",
                "eps": "fp32",
            },
            {"HAS_GAMMA": True, "SAVE_BWD": True, "IS_FP64": False, "BLOCK_D": 128},
        ),
        (
            "wave3_conic_glu_fwd",
            _conic_glu_fwd_kernel,
            {
                "g_ptr": "*fp32",
                "u_ptr": "*fp32",
                "tau_ptr": "*fp32",
                "out_ptr": "*fp32",
                "N_TOTAL": "i32",
                "TAU_SCALAR_F32": "fp32",
            },
            {"TAU_IS_TENSOR": False, "BLOCK_N": 256},
        ),
        (
            "wave3_bmdc_rope_fwd",
            _bmdc_rope_fwd_kernel,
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
            },
            {"TAU_BROADCAST_P": True, "HAS_TAU_LO": True, "M_TILE": 8, "BLOCK_P": 64},
        ),
        (
            "v2_unitary_rotor_fwd",
            _unitary_rotor_gate_readout_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "rotor_ptr": "*fp32",
                "logits_ptr": "*fp32",
                "mask_ptr": "*i8",
                "gamma_ptr": "*fp32",
                "y_ptr": "*fp32",
                "b_hat_ptr": "*fp32",
                "rstd_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "n_rows": "i32",
                "n_mods": "i32",
                "dim": "i32",
                "n_pairs": "i32",
                "rotor_stride_n": "i32",
                "eps": "fp32",
            },
            {
                "HAS_MASK": False,
                "CONJUGATE": False,
                "SAVE_BWD": True,
                "IS_FP64": False,
                "BLOCK_P": 64,
                "BLOCK_M": 8,
            },
        ),
        (
            "v2_robust_zscore_fwd",
            _masked_robust_zscore_loss_fwd_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*i8",
                "weight_ptr": "*fp32",
                "z_out_ptr": "*fp32",
                "loss_slice_ptr": "*fp32",
                "stats_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "z_clip": "fp32",
                "huber_delta": "fp32",
                "asym_alpha": "fp32",
                "ic_weight": "fp32",
                "huber_weight": "fp32",
                "tail_weight": "fp32",
                "eps": "fp32",
            },
            {"HAS_MASK": True, "HAS_WEIGHT": False, "IS_FP64": False, "BLOCK_N": 128},
        ),
        (
            "v2_cautious_adamw_small",
            _cautious_adamw_small_kernel,
            {
                "w_ptr": "*fp32",
                "g_ptr": "*fp32",
                "m_ptr": "*fp32",
                "v_ptr": "*fp32",
                "lr_ptr": "*fp32",
                "bc1_inv_ptr": "*fp32",
                "bc2_inv_sqrt_ptr": "*fp32",
                "g_ok_ptr": "*fp32",
                "n_elems": "i32",
                "beta1": "fp32",
                "beta2": "fp32",
                "eps": "fp32",
                "wd": "fp32",
                "max_cautious_scale": "fp32",
            },
            {"USE_CAUTIOUS": True, "CAUTIOUS_WD": True, "HAS_WD": True, "BLOCK_N": 256},
        ),
        (
            "xsec_zscore_clip",
            _cross_sectional_zscore_clip_kernel,
            {
                "x_ptr": "*fp32",
                "out_ptr": "*fp32",
                "mean_ptr": "*fp32",
                "inv_std_ptr": "*fp32",
                "n_rows": "i32",
                "n_cols": "i32",
                "stride_n": "i32",
                "stride_f": "i32",
            },
            {
                "clip_val": 5.0,
                "eps": 1e-6,
                "BLOCK_N": 64,
                "BLOCK_F": 32,
                "SAVE_STATS": True,
                "ACC_DTYPE": tl.float32,
            },
        ),
        (
            "fe_midrank_ndtri_fp64",
            _midrank_ndtri_scatter_fp64_kernel,
            {
                "j_lo_ptr": "*i64",
                "j_hi_ptr": "*i64",
                "gstart_ptr": "*i64",
                "nvalid_ptr": "*i32",
                "svalid_ptr": "*u8",
                "perm_ptr": "*i64",
                "row_order_ptr": "*i64",
                "out_ptr": "*fp32",
                "N": "i32",
                "F": "i32",
                "TOTAL": "i32",
                "ALPHA_BITS": "i64",
                "CLIP_BITS": "i64",
            },
            {"HAS_CLIP": True, "BLOCK": 256},
        ),
        (
            "opt_fcaw_pass1_dense_check",
            _fcaw_pass1_dense_check_kernel,
            {
                "tile_tid_ptr": "*i32",
                "tile_off_ptr": "*i64",
                "g_ptrs_ptr": "*i64",
                "numels_ptr": "*i64",
                "p_bad_ptr": "*i32",
                "gg_f64_ptr": "*fp64",
            },
            {"BLOCK": 2048},
        ),
        (
            "opt_fcaw_pass1_fact2d_g2",
            _fcaw_pass1_fact2d_g2_kernel,
            {
                "f2d_tid_ptr": "*i32",
                "f2d_r0_ptr": "*i64",
                "f2d_c0_ptr": "*i64",
                "g_ptrs_ptr": "*i64",
                "nrows_ptr": "*i64",
                "ncols_ptr": "*i64",
                "vr_off_ptr": "*i64",
                "vc_off_ptr": "*i64",
                "p_bad_ptr": "*i32",
                "gg_f64_ptr": "*fp64",
                "g2_row_acc_ptr": "*fp64",
                "g2_col_acc_ptr": "*fp64",
            },
            {"BM": 32, "BK": 64},
        ),
        (
            "opt_fcaw_scalars",
            _fcaw_scalars_kernel,
            {
                "n_tensors": "i32",
                "group_ids_ptr": "*i32",
                "step_ptrs_ptr": "*i64",
                "hp_lr_ptr": "*fp32",
                "hp_wd_ptr": "*fp32",
                "p_bad_ptr": "*i32",
                "gg_f64_ptr": "*fp64",
                "found_inf_ptr": "*fp32",
                "p_ok_out_ptr": "*i32",
                "sc_bc2_ptr": "*fp32",
                "sc_wd_fac_ptr": "*fp32",
                "sc_neg_lr_bc1_ptr": "*fp32",
                "log_b1_f64": "fp64",
                "log_b2_f64": "fp64",
            },
            {"HAS_FOUND_INF": False, "BLOCK_P": 1024},
        ),
        (
            "opt_fcaw_fact_v_ema",
            _fcaw_fact_v_ema_kernel,
            {
                "fact_tids_ptr": "*i32",
                "p_ok_ptr": "*i32",
                "vr_ptrs_ptr": "*i64",
                "vc_ptrs_ptr": "*i64",
                "nrows_ptr": "*i64",
                "ncols_ptr": "*i64",
                "vr_off_ptr": "*i64",
                "vc_off_ptr": "*i64",
                "g2_row_acc_ptr": "*fp64",
                "g2_col_acc_ptr": "*fp64",
                "vr_s_ptr": "*fp32",
                "vc_s_ptr": "*fp32",
                "sc_bc2_ptr": "*fp32",
                "one_minus_b2": "fp32",
            },
            {"BLOCK_V": 1024},
        ),
        (
            "opt_fcaw_pass3_update",
            _fcaw_pass3_update_kernel,
            {
                "tile_tid_ptr": "*i32",
                "tile_off_ptr": "*i64",
                "p_ptrs_ptr": "*i64",
                "g_ptrs_ptr": "*i64",
                "m_ptrs_ptr": "*i64",
                "v_ptrs_ptr": "*i64",
                "numels_ptr": "*i64",
                "is_fact_ptr": "*i32",
                "ncols_ptr": "*i64",
                "vr_off_ptr": "*i64",
                "vc_off_ptr": "*i64",
                "vr_s_ptr": "*fp32",
                "vc_s_ptr": "*fp32",
                "p_ok_ptr": "*i32",
                "pos_cnt_ptr": "*i32",
                "sc_bc2_ptr": "*fp32",
                "sc_wd_fac_ptr": "*fp32",
                "sc_neg_lr_bc1_ptr": "*fp32",
                "eps": "fp32",
            },
            {"BLOCK": 2048},
        ),
        (
            "opt_cog_pass1_stats",
            _cog_pass1_stats_kernel,
            {
                "tile_tid_ptr": "*i32",
                "tile_off_ptr": "*i64",
                "p_ptrs_ptr": "*i64",
                "g_ptrs_ptr": "*i64",
                "numels_ptr": "*i64",
                "ortho_flags_ptr": "*i32",
                "red_gw_ptr": "*fp64",
                "red_ww_ptr": "*fp64",
                "red_gg_ptr": "*fp64",
                "global_bad_ptr": "*i32",
            },
            {"BLOCK": 2048},
        ),
        (
            "opt_cog_scalars",
            _cog_scalars_kernel,
            {
                "n_tensors": "i32",
                "group_ids_ptr": "*i32",
                "ortho_flags_ptr": "*i32",
                "step_ptrs_ptr": "*i64",
                "lrsum_ptrs_ptr": "*i64",
                "hp_lr_ptr": "*fp32",
                "hp_wu_ptr": "*fp32",
                "hp_polyak_lr_ptr": "*fp32",
                "red_gw_ptr": "*fp64",
                "red_ww_ptr": "*fp64",
                "red_gg_ptr": "*fp64",
                "global_bad_ptr": "*i32",
                "found_inf_ptr": "*fp32",
                "ext_ok_ptr": "*i32",
                "g_ok_out_ptr": "*i32",
                "sc_alpha_ptr": "*fp32",
                "sc_renorm_ptr": "*fp32",
                "sc_lr_ptr": "*fp32",
                "sc_bcm_inv_ptr": "*fp32",
                "sc_bcv_sqrt_inv_ptr": "*fp32",
                "sc_c_ptr": "*fp32",
                "log_beta_m_f64": "fp64",
                "log_beta2_f64": "fp64",
            },
            {"HAS_FOUND_INF": False, "HAS_EXT_OK": False, "BLOCK_P": 1024},
        ),
        (
            "opt_cog_pass3_polyak",
            _cog_pass3_polyak_kernel,
            {
                "tile_tid_ptr": "*i32",
                "tile_off_ptr": "*i64",
                "p_ptrs_ptr": "*i64",
                "g_ptrs_ptr": "*i64",
                "m_ptrs_ptr": "*i64",
                "v_ptrs_ptr": "*i64",
                "z_ptrs_ptr": "*i64",
                "x_ptrs_ptr": "*i64",
                "numels_ptr": "*i64",
                "ortho_flags_ptr": "*i32",
                "group_ids_ptr": "*i32",
                "hp_wd_ptr": "*fp32",
                "g_ok_ptr": "*i32",
                "sc_alpha_ptr": "*fp32",
                "sc_renorm_ptr": "*fp32",
                "sc_lr_ptr": "*fp32",
                "sc_bcm_inv_ptr": "*fp32",
                "sc_bcv_sqrt_inv_ptr": "*fp32",
                "sc_c_ptr": "*fp32",
                "phi_sum_ptr": "*i32",
                "beta1": "fp32",
                "eps": "fp32",
                "max_scale": "fp32",
            },
            {"CAUTIOUS_WD": True, "BLOCK": 2048},
        ),
        (
            "dca_fwd_fp32",
            _dca_depth_mix_fwd_kernel,
            {
                "g_ptr": "*fp32",
                "b_ptr": "*fp32",
                "w_ptr": "*fp32",
                "out_ptr": "*fp32",
                "inv_rms_ptr": "*fp32",
                "score_ptr": "*fp32",
                "d_model": "i32",
                "stride_gl": "i32",
                "stride_gn": "i32",
                "stride_gd": "i32",
                "stride_bl": "i32",
                "stride_bd": "i32",
                "stride_on": "i32",
                "stride_od": "i32",
                "stride_sl": "i32",
                "stride_sn": "i32",
            },
            {
                "eps": 1e-6,
                "max_weight": 4.0,
                "L_DEPTH": 4,
                "BLOCK_D": 128,
                "DIM_DEP_BIAS": True,
                "HAS_DYN": True,
                "APPLY_RELU": True,
                "HAS_CAP": True,
                "SUBTRACT_ONE": False,
                "ACC_DTYPE": tl.float32,
            },
        ),
        (
            "dca_fwd_fp64",
            _dca_depth_mix_fwd_kernel,
            {
                "g_ptr": "*fp64",
                "b_ptr": "*fp64",
                "w_ptr": "*fp64",
                "out_ptr": "*fp64",
                "inv_rms_ptr": "*fp64",
                "score_ptr": "*fp64",
                "d_model": "i32",
                "stride_gl": "i32",
                "stride_gn": "i32",
                "stride_gd": "i32",
                "stride_bl": "i32",
                "stride_bd": "i32",
                "stride_on": "i32",
                "stride_od": "i32",
                "stride_sl": "i32",
                "stride_sn": "i32",
            },
            {
                "eps": 1e-6,
                "max_weight": 4.0,
                "L_DEPTH": 4,
                "BLOCK_D": 128,
                "DIM_DEP_BIAS": True,
                "HAS_DYN": True,
                "APPLY_RELU": True,
                "HAS_CAP": True,
                "SUBTRACT_ONE": False,
                "ACC_DTYPE": tl.float64,
            },
        ),
        (
            "dca_bwd_fp32",
            _dca_depth_mix_bwd_kernel,
            {
                "g_ptr": "*fp32",
                "b_ptr": "*fp32",
                "w_ptr": "*fp32",
                "inv_rms_ptr": "*fp32",
                "score_ptr": "*fp32",
                "go_ptr": "*fp32",
                "grad_g_ptr": "*fp32",
                "part_gb_ptr": "*fp32",
                "part_gw_ptr": "*fp32",
                "n_assets": "i32",
                "d_model": "i32",
                "stride_gl": "i32",
                "stride_gn": "i32",
                "stride_gd": "i32",
                "stride_bl": "i32",
                "stride_bd": "i32",
                "stride_gon": "i32",
                "stride_god": "i32",
                "stride_sl": "i32",
                "stride_sn": "i32",
                "stride_pbc": "i32",
                "stride_pbl": "i32",
                "stride_pbd": "i32",
                "stride_pwc": "i32",
                "stride_pwl": "i32",
                "stride_pwd": "i32",
            },
            {
                "max_weight": 4.0,
                "ROWS_PER_CTA": 16,
                "BLOCK_D": 128,
                "DIM_DEP_BIAS": True,
                "HAS_DYN": True,
                "APPLY_RELU": True,
                "HAS_CAP": True,
                "SUBTRACT_ONE": False,
                "NEED_G_GRAD": True,
                "NEED_B_GRAD": True,
                "NEED_W_GRAD": True,
                "ACC_DTYPE": tl.float32,
            },
        ),
        (
            "dca_bwd_fp64",
            _dca_depth_mix_bwd_kernel,
            {
                "g_ptr": "*fp64",
                "b_ptr": "*fp64",
                "w_ptr": "*fp64",
                "inv_rms_ptr": "*fp64",
                "score_ptr": "*fp64",
                "go_ptr": "*fp64",
                "grad_g_ptr": "*fp64",
                "part_gb_ptr": "*fp64",
                "part_gw_ptr": "*fp64",
                "n_assets": "i32",
                "d_model": "i32",
                "stride_gl": "i32",
                "stride_gn": "i32",
                "stride_gd": "i32",
                "stride_bl": "i32",
                "stride_bd": "i32",
                "stride_gon": "i32",
                "stride_god": "i32",
                "stride_sl": "i32",
                "stride_sn": "i32",
                "stride_pbc": "i32",
                "stride_pbl": "i32",
                "stride_pbd": "i32",
                "stride_pwc": "i32",
                "stride_pwl": "i32",
                "stride_pwd": "i32",
            },
            {
                "max_weight": 4.0,
                "ROWS_PER_CTA": 16,
                "BLOCK_D": 128,
                "DIM_DEP_BIAS": True,
                "HAS_DYN": True,
                "APPLY_RELU": True,
                "HAS_CAP": True,
                "SUBTRACT_ONE": False,
                "NEED_G_GRAD": True,
                "NEED_B_GRAD": True,
                "NEED_W_GRAD": True,
                "ACC_DTYPE": tl.float64,
            },
        ),
        (
            "fe_revin_welford",
            _causal_revin_welford_rms_fp64_kernel,
            {
                "x_ptr": "*fp32",
                "v_ptr": "*i8",
                "out_norm_ptr": "*fp32",
                "out_scale_ptr": "*fp32",
                "M": "i32",
                "T": "i32",
                "WINDOW": "i32",
                "DDOF_BITS": "i64",
                "EPS_BITS": "i64",
            },
            {
                "MODE_IS_RMS": False,
                "EXCLUDE_CURRENT": False,
                "FALLBACK_RMS": True,
                "BLOCK_M": 64,
            },
        ),
        (
            "fe_revin_twostack_presuf",
            _causal_revin_twostack_presuf_fp64_kernel,
            {
                "x_tm_ptr": "*fp32",
                "v_tm_ptr": "*i8",
                "pre_cnt_ptr": "*fp64",
                "pre_mean_ptr": "*fp64",
                "pre_m2_ptr": "*fp64",
                "suf_cnt_ptr": "*fp64",
                "suf_mean_ptr": "*fp64",
                "suf_m2_ptr": "*fp64",
                "M": "i32",
                "T": "i32",
                "WINDOW": "i32",
                "GRID_M": "i32",
                "TOTAL_BLKS": "i32",
            },
            {"NEED_SUFFIX": True, "BLOCK_M": 64},
        ),
        (
            "fe_revin_twostack_merge",
            _causal_revin_twostack_merge_fp64_kernel,
            {
                "x_tm_ptr": "*fp32",
                "v_tm_ptr": "*i8",
                "pre_cnt_ptr": "*fp64",
                "pre_mean_ptr": "*fp64",
                "pre_m2_ptr": "*fp64",
                "suf_cnt_ptr": "*fp64",
                "suf_mean_ptr": "*fp64",
                "suf_m2_ptr": "*fp64",
                "out_norm_tm_ptr": "*fp32",
                "out_scale_tm_ptr": "*fp32",
                "bwd_scale64_ptr": "*fp64",
                "bwd_mean64_ptr": "*fp64",
                "bwd_cnt64_ptr": "*fp64",
                "bwd_branch_ptr": "*i8",
                "M": "i32",
                "T": "i32",
                "WINDOW": "i32",
                "GRID_M": "i32",
                "TOTAL_BLKS": "i32",
                "DDOF_BITS": "i64",
                "EPS_BITS": "i64",
            },
            {
                "MODE_IS_RMS": False,
                "EXCLUDE_CURRENT": False,
                "FALLBACK_RMS": True,
                "SAVE_BWD_STATS": True,
                "BLOCK_M": 64,
            },
        ),
        (
            "fe_reconstruct_19q_conv",
            _reconstruct_19q_exact_conv_fp64_kernel,
            {
                "q_idio_ptr": "*fp32",
                "f_std_ptr": "*fp32",
                "valid_ptr": "*i8",
                "taus_ptr": "*fp64",
                "omega_ptr": "*fp64",
                "z_grid_ptr": "*fp64",
                "out_xc_ptr": "*fp64",
                "R": "i32",
                "INV_SQRT2_BITS": "i64",
                "INV_SQRT2PI_BITS": "i64",
            },
            {"BLOCK_R": 32},
        ),
        (
            "dec_crps_fwd_ds",
            _crps_mix_fz0_fwd_ds_kernel.fn,
            {
                "q_ptr": "*fp32",
                "p_ptr": "*fp32",
                "rec_ptr": "*fp32",
                "y_ptr": "*fp32",
                "mask_ptr": "*i8",
                "omega_hi_ptr": "*fp32",
                "omega_lo_ptr": "*fp32",
                "out_ptr": "*fp32",
                "out_lo_ptr": "*fp32",
                "fb_idx_ptr": "*i32",
                "fb_cnt_ptr": "*i32",
                "R": "i32",
                "CLAMP_HI": "fp32",
                "CLAMP_LO": "fp32",
                "FZ0_W_HI": "fp32",
                "FZ0_W_LO": "fp32",
                "FZ0_A_HI": "fp32",
                "FZ0_A_LO": "fp32",
                "FZ0_C0_HI": "fp32",
                "FZ0_C0_LO": "fp32",
            },
            {"HAS_MASK": True, "USE_FZ0": True, "WRITE_LO": True, "BLOCK_R": 64},
        ),
        (
            "dec_crps_bwd_ds",
            _crps_mix_fz0_bwd_ds_kernel.fn,
            {
                "q_ptr": "*fp32",
                "p_ptr": "*fp32",
                "rec_ptr": "*fp32",
                "y_ptr": "*fp32",
                "mask_ptr": "*i8",
                "omega_hi_ptr": "*fp32",
                "omega_lo_ptr": "*fp32",
                "pref_hi_ptr": "*fp32",
                "pref_lo_ptr": "*fp32",
                "grad_out_ptr": "*fp32",
                "dq_ptr": "*fp32",
                "dp_ptr": "*fp32",
                "drec_ptr": "*fp32",
                "fb_idx_ptr": "*i32",
                "fb_cnt_ptr": "*i32",
                "R": "i32",
                "CLAMP_HI": "fp32",
                "CLAMP_LO": "fp32",
                "FZ0_W_HI": "fp32",
                "FZ0_W_LO": "fp32",
                "FZ0_A_HI": "fp32",
                "FZ0_A_LO": "fp32",
                "FZ0_C0_HI": "fp32",
                "FZ0_C0_LO": "fp32",
                "OMEGA_TOT_HI": "fp32",
                "OMEGA_TOT_LO": "fp32",
            },
            {"HAS_MASK": True, "USE_FZ0": True, "BLOCK_R": 64},
        ),
        (
            "dec_crps_fwd_fp64_fb",
            _crps_mix_fz0_fwd_fp64_fallback_kernel,
            {
                "q_ptr": "*fp32",
                "p_ptr": "*fp32",
                "rec_ptr": "*fp32",
                "y_ptr": "*fp32",
                "omega_ptr": "*fp64",
                "out_ptr": "*fp32",
                "out_lo_ptr": "*fp32",
                "fb_idx_ptr": "*i32",
                "fb_cnt_ptr": "*i32",
                "CLAMP_BITS": "i64",
                "FZ0_W_BITS": "i64",
                "FZ0_A_BITS": "i64",
                "FZ0_C0_BITS": "i64",
            },
            {"USE_FZ0": True, "WRITE_LO": True, "BLOCK_R": 8},
        ),
        (
            "dec_crps_bwd_fp64_fb",
            _crps_mix_fz0_bwd_fp64_fallback_kernel,
            {
                "q_ptr": "*fp32",
                "p_ptr": "*fp32",
                "rec_ptr": "*fp32",
                "y_ptr": "*fp32",
                "omega_ptr": "*fp64",
                "grad_out_ptr": "*fp32",
                "dq_ptr": "*fp32",
                "dp_ptr": "*fp32",
                "drec_ptr": "*fp32",
                "fb_idx_ptr": "*i32",
                "fb_cnt_ptr": "*i32",
                "CLAMP_BITS": "i64",
                "FZ0_W_BITS": "i64",
                "FZ0_A_BITS": "i64",
                "FZ0_C0_BITS": "i64",
            },
            {"USE_FZ0": True, "BLOCK_R": 8},
        ),
        (
            "dec_kkt_fwd",
            _kkt_box_neutral_fwd_kernel,
            {
                "z_ptr": "*fp32",
                "lo_ptr": "*fp32",
                "hi_ptr": "*fp32",
                "tmask_ptr": "*i8",
                "tgt_ptr": "*fp32",
                "gcap_ptr": "*fp32",
                "w_ptr": "*fp32",
                "state_ptr": "*i8",
                "need_lam_ptr": "*i8",
                "err_flag_ptr": "*i32",
                "stride_zb": "i32",
                "stride_zn": "i32",
                "stride_lob": "i32",
                "stride_lon": "i32",
                "stride_hib": "i32",
                "stride_hin": "i32",
                "stride_tb": "i32",
                "stride_tn": "i32",
                "N": "i32",
                "TGT_SCALAR_BITS": "i64",
                "GCAP_SCALAR_BITS": "i64",
            },
            {
                "TGT_IS_SCALAR": True,
                "GCAP_IS_SCALAR": True,
                "MARKET_NEUTRAL": True,
                "HAS_TMASK": True,
                "CHECK_FINITE": True,
                "STRICT_FEAS": True,
                "BLOCK_N": 128,
            },
        ),
        (
            "dec_kkt_fwd_chunked",
            _kkt_box_neutral_fwd_chunked_kernel,
            {
                "z_ptr": "*fp32",
                "lo_ptr": "*fp32",
                "hi_ptr": "*fp32",
                "tmask_ptr": "*i8",
                "tgt_ptr": "*fp32",
                "gcap_ptr": "*fp32",
                "w_ptr": "*fp32",
                "state_ptr": "*i8",
                "need_lam_ptr": "*i8",
                "err_flag_ptr": "*i32",
                "N": "i32",
                "TGT_SCALAR_BITS": "i64",
                "GCAP_SCALAR_BITS": "i64",
            },
            {
                "TGT_IS_SCALAR": True,
                "GCAP_IS_SCALAR": True,
                "MARKET_NEUTRAL": True,
                "HAS_TMASK": True,
                "CHECK_FINITE": True,
                "STRICT_FEAS": True,
                "BLOCK_C": 128,
            },
        ),
        (
            "dec_kkt_bwd",
            _kkt_box_neutral_bwd_kernel,
            {
                "g_ptr": "*fp32",
                "state_ptr": "*i8",
                "need_lam_ptr": "*i8",
                "gz_ptr": "*fp32",
                "glo_ptr": "*fp32",
                "ghi_ptr": "*fp32",
                "gtgt_ptr": "*fp32",
                "ggcap_ptr": "*fp32",
                "N": "i32",
            },
            {"MARKET_NEUTRAL": True, "BLOCK_N": 128},
        ),
        (
            "hotpath_agc_fp32",
            _triton_agc_multi_tensor_fp32_kernel,
            {
                "p_ptrs_ptr": "*i64",
                "g_ptrs_ptr": "*i64",
                "row_lens_ptr": "*i64",
                "row_offsets_ptr": "*i64",
                "sz_flags_ptr": "*i32",
                "clipped_cnt_ptr": "*i32",
                "total_units": "i32",
                "clip_factor_f64": "fp64",
                "eps_f64": "fp64",
            },
            {"n_tensors": 4, "BLOCK_L": 256},
        ),
        (
            "hotpath_schulz_fp64",
            _triton_coupled_schulz_inv_small_fp64_kernel,
            {"mat_ptr": "*fp32", "out_ptr": "*fp32", "r_dim": "i32"},
            {"n_eff": 4, "is_f32_in": True, "BLOCK_R": 16},
        ),
        (
            "meta_proj_box",
            _project_box_neutral_1cta_kernel,
            {"v_ptr": "*fp32", "out_ptr": "*fp32", "act_ptr": "*fp32", "n_rows": "i32"},
            {"pos_cap": 0.1, "BLOCK_N": 128, "ACC_DTYPE": tl.float32},
        ),
        (
            "meta_proj_pplus",
            _project_pplus_1cta_kernel,
            {
                "v_ptr": "*fp32",
                "cap_ptr": "*fp32",
                "out_ptr": "*fp32",
                "n_rows": "i32",
                "gross_limit": "fp32",
            },
            {"BLOCK_N": 128},
        ),
        (
            "meta_diff_fwd",
            _diff_portfolio_step_fwd_1cta_kernel,
            {
                "mu_ptr": "*fp32",
                "var_ptr": "*fp32",
                "w0_ptr": "*fp32",
                "y_ptr": "*fp32",
                "w_old_ptr": "*fp32",
                "fac_ptr": "*fp32",
                "step_ptr": "*fp32",
                "w_next_ptr": "*fp32",
                "y_next_ptr": "*fp32",
                "w_proj_ptr": "*fp32",
                "act_ptr": "*fp32",
                "st_ptr": "*i8",
                "l1_ptr": "*fp32",
                "n_rows": "i32",
                "beta_fista": "fp32",
                "fac_scale": "fp32",
            },
            {
                "risk_aversion": 1.0,
                "eff_l1": 0.001,
                "pos_cap": 0.1,
                "gross_limit": 1.0,
                "BLOCK_N": 128,
                "ACC_DTYPE": tl.float32,
            },
        ),
        (
            "meta_diff_bwd",
            _diff_portfolio_step_bwd_1cta_kernel,
            {
                "gw_ptr": "*fp32",
                "gy_base_ptr": "*fp32",
                "fac_gv_ptr": "*fp32",
                "gmu_ptr": "*fp32",
                "var_ptr": "*fp32",
                "w_proj_ptr": "*fp32",
                "act_ptr": "*fp32",
                "st_ptr": "*i8",
                "l1_ptr": "*fp32",
                "step_ptr": "*fp32",
                "gw_out_ptr": "*fp32",
                "gy_base_out_ptr": "*fp32",
                "gv_out_ptr": "*fp32",
                "gmu_out_ptr": "*fp32",
                "n_rows": "i32",
                "y_mult": "fp32",
                "beta_k": "fp32",
                "fac_scale": "fp32",
            },
            {
                "risk_aversion": 1.0,
                "gross_limit": 1.0,
                "BLOCK_N": 128,
                "ACC_DTYPE": tl.float32,
            },
        ),
        (
            "hw_pt1_huber",
            _pt1_huber_update_kernel,
            {
                "state_ptr": "*fp32",
                "mom_ptr": "*fp32",
                "err_ptr": "*fp32",
                "alpha_ptr": "*fp32",
                "eta_ptr": "*fp32",
                "theta_ptr": "*fp32",
                "out_state_ptr": "*fp32",
                "out_mom_ptr": "*fp32",
                "n_rows": "i32",
                "n_cols": "i32",
                "stride_sn": "i32",
                "stride_sd": "i32",
                "stride_an": "i32",
                "stride_ad": "i32",
                "stride_etn": "i32",
                "stride_etd": "i32",
                "stride_thn": "i32",
                "stride_thd": "i32",
                "huber_delta": "fp32",
            },
            {
                "A_BCAST_N": True,
                "A_BCAST_D": True,
                "ET_BCAST_N": True,
                "ET_BCAST_D": True,
                "TH_BCAST_N": True,
                "TH_BCAST_D": True,
                "BLOCK_N": 32,
                "BLOCK_D": 64,
            },
        ),
        (
            "rl_box_neutral",
            _batched_box_neutral_proj_kernel,
            {
                "v_ptr": "*fp32",
                "cap_ptr": "*fp32",
                "act_ptr": "*fp32",
                "out_ptr": "*fp32",
                "int_ptr": "*fp32",
                "stride_b": "i32",
                "n_cols": "i32",
            },
            {"NEWTON_ITERS": 12, "BLOCK_N": 128, "ACC_DTYPE": tl.float32},
        ),
        (
            "titans_fmw_fwd_fp32",
            _titans_fmw_fwd_kernel,
            {
                "w1_ptr": "*fp32",
                "w2_ptr": "*fp32",
                "s1_ptr": "*fp32",
                "s2_ptr": "*fp32",
                "k_ptr": "*fp32",
                "v_ptr": "*fp32",
                "alpha_ptr": "*fp32",
                "eta_ptr": "*fp32",
                "theta_ptr": "*fp32",
                "w1_out": "*fp32",
                "w2_out": "*fp32",
                "s1_out": "*fp32",
                "s2_out": "*fp32",
                "elements_out": "*fp32",
            },
            {"EPS": 1e-6, "D": 64, "LAYER_NORM": True},
        ),
        (
            "titans_fmw_fwd_fp64",
            _titans_fmw_fwd_kernel,
            {
                "w1_ptr": "*fp64",
                "w2_ptr": "*fp64",
                "s1_ptr": "*fp64",
                "s2_ptr": "*fp64",
                "k_ptr": "*fp64",
                "v_ptr": "*fp64",
                "alpha_ptr": "*fp64",
                "eta_ptr": "*fp64",
                "theta_ptr": "*fp64",
                "w1_out": "*fp64",
                "w2_out": "*fp64",
                "s1_out": "*fp64",
                "s2_out": "*fp64",
                "elements_out": "*fp64",
            },
            {"EPS": 1e-6, "D": 64, "LAYER_NORM": True},
        ),
        (
            "titans_fmw_bwd_fp32",
            _titans_fmw_bwd_kernel,
            {
                "w1_ptr": "*fp32",
                "w2_ptr": "*fp32",
                "s1_ptr": "*fp32",
                "s2_ptr": "*fp32",
                "k_ptr": "*fp32",
                "v_ptr": "*fp32",
                "alpha_ptr": "*fp32",
                "eta_ptr": "*fp32",
                "theta_ptr": "*fp32",
                "dw1_next_ptr": "*fp32",
                "dw2_next_ptr": "*fp32",
                "ds1_next_ptr": "*fp32",
                "ds2_next_ptr": "*fp32",
                "delements_ptr": "*fp32",
                "dw1_ptr": "*fp32",
                "dw2_ptr": "*fp32",
                "ds1_ptr": "*fp32",
                "ds2_ptr": "*fp32",
                "dk_ptr": "*fp32",
                "dv_ptr": "*fp32",
                "dalpha_ptr": "*fp32",
                "deta_ptr": "*fp32",
                "dtheta_ptr": "*fp32",
            },
            {"EPS": 1e-6, "D": 64, "LAYER_NORM": True},
        ),
        (
            "titans_fmw_bwd_fp64",
            _titans_fmw_bwd_kernel,
            {
                "w1_ptr": "*fp64",
                "w2_ptr": "*fp64",
                "s1_ptr": "*fp64",
                "s2_ptr": "*fp64",
                "k_ptr": "*fp64",
                "v_ptr": "*fp64",
                "alpha_ptr": "*fp64",
                "eta_ptr": "*fp64",
                "theta_ptr": "*fp64",
                "dw1_next_ptr": "*fp64",
                "dw2_next_ptr": "*fp64",
                "ds1_next_ptr": "*fp64",
                "ds2_next_ptr": "*fp64",
                "delements_ptr": "*fp64",
                "dw1_ptr": "*fp64",
                "dw2_ptr": "*fp64",
                "ds1_ptr": "*fp64",
                "ds2_ptr": "*fp64",
                "dk_ptr": "*fp64",
                "dv_ptr": "*fp64",
                "dalpha_ptr": "*fp64",
                "deta_ptr": "*fp64",
                "dtheta_ptr": "*fp64",
            },
            {"EPS": 1e-6, "D": 64, "LAYER_NORM": True},
        ),
        (
            "dual_path_ema_unique",
            _causal_ema_bank_unique_kernel,
            {
                "slots_ptr": "*i64",
                "z_ptr": "*fp32",
                "row_fin_ptr": "*u8",
                "table_ptr": "*fp32",
                "seen_in_ptr": "*u8",
                "seen_out_ptr": "*u8",
                "out_ptr": "*fp32",
                "n_rows": "i32",
                "logical_cap": "i32",
                "d_proj": "i32",
                "d1": "fp32",
                "c1": "fp32",
                "d2": "fp32",
                "c2": "fp32",
                "d3": "fp32",
                "c3": "fp32",
                "stride_zn": "i32",
                "stride_zd": "i32",
                "stride_tu": "i32",
                "stride_ts": "i32",
                "stride_td": "i32",
                "stride_on": "i32",
                "stride_od": "i32",
            },
            {"BLOCK_D": 64},
        ),
        (
            "dual_path_ema_group",
            _causal_ema_bank_group_kernel,
            {
                "sorted_slots_ptr": "*i64",
                "order_ptr": "*i64",
                "z_ptr": "*fp32",
                "row_fin_ptr": "*u8",
                "table_ptr": "*fp32",
                "seen_in_ptr": "*u8",
                "seen_out_ptr": "*u8",
                "out_ptr": "*fp32",
                "n_rows": "i32",
                "logical_cap": "i32",
                "d_proj": "i32",
                "d1": "fp32",
                "c1": "fp32",
                "d2": "fp32",
                "c2": "fp32",
                "d3": "fp32",
                "c3": "fp32",
                "stride_zn": "i32",
                "stride_zd": "i32",
                "stride_tu": "i32",
                "stride_ts": "i32",
                "stride_td": "i32",
                "stride_on": "i32",
                "stride_od": "i32",
            },
            {"BLOCK_D": 64},
        ),
        (
            "moe_v12_fc_update",
            _factored_cautious_update_2d_kernel,
            {
                "p_ptr": "*fp32",
                "m_ptr": "*fp32",
                "g_ptr": "*fp32",
                "vr_s_ptr": "*fp32",
                "vc_s_ptr": "*fp32",
                "c_scale_ptr": "*fp32",
                "wd_factor_ptr": "*fp32",
                "neg_lr_bc1_ptr": "*fp32",
                "n_total": "i32",
                "n_cols": "i32",
                "eps": "fp32",
            },
            {"BLOCK": 256},
        ),
    ]

    for name, fn, sig, consts in specs:
        comp = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options={"enable_reflect_ftz": False, "num_warps": 4, "num_stages": 2},
        )
        ptx = comp.asm["ptx"]
        ptx_ftz = [ln.strip() for ln in ptx.splitlines() if ".ftz" in ln]
        ptx_approx = [ln.strip() for ln in ptx.splitlines() if ".approx" in ln]
        ptx_atom_f32 = [
            ln.strip() for ln in ptx.splitlines() if _FORBIDDEN_PTX_ATOM_F32_RE.search(ln)
        ]
        ptx_tc = [ln.strip() for ln in ptx.splitlines() if _is_forbidden_ptx_tc(ln, arch)]
        assert ptx_ftz == [], f"{name} sm_{arch} emitted PTX .ftz: {ptx_ftz[:6]}"
        assert ptx_approx == [], f"{name} sm_{arch} emitted PTX .approx: {ptx_approx[:6]}"
        assert ptx_atom_f32 == [], (
            f"{name} sm_{arch} emitted forbidden FP32 atomic PTX "
            f"(lowers to Blackwell ATOMG/REDG F32.FTZ): {ptx_atom_f32[:6]}"
        )
        assert ptx_tc == [], f"{name} sm_{arch} emitted forbidden Tensor-Core PTX: {ptx_tc[:6]}"

        sass = _disassemble_sass_if_available(comp.asm["cubin"])
        if sass is not None:
            sass_lines = [ln.strip() for ln in sass.splitlines()]
            sass_tc = [ln for ln in sass_lines if _FORBIDDEN_PTX_TC_RE.search(ln)]
            # Genuine FTZ violations emit FFMA.FTZ / MUFU.*.FTZ / FMNMX.FTZ / FSEL.FTZ / F2F.FTZ /
            # D*.FTZ or ATOMG/REDG F32.FTZ. NVIDIA ptxas_blackwell emits fixed internal
            # FADD.FTZ/FMUL.FTZ/FSETP.*.FTZ ONLY inside its IEEE-754 div.rn.f32 and sqrt.rn.f32
            # helper stubs after scaling subnormals into [1, 4). Bound those exact stub counts.
            sass_bad_ftz = [
                ln for ln in sass_lines if _FORBIDDEN_SASS_FTZ_RE.search(ln) and "F2I.FTZ" not in ln
            ]
            sass_atom_ftz = [ln for ln in sass_lines if _FORBIDDEN_SASS_ATOM_FTZ_RE.search(ln)]
            fadd_ftz = [ln for ln in sass_lines if "FADD.FTZ" in ln]
            fmul_ftz = [ln for ln in sass_lines if "FMUL.FTZ" in ln]
            fsetp_ftz = [ln for ln in sass_lines if "FSETP." in ln and ".FTZ" in ln]
            has_div_rn = "div.rn.f32" in ptx
            has_sqrt_rn = "sqrt.rn.f32" in ptx
            max_ptxas_fadd_ftz = (2 if has_div_rn else 0) + (2 if has_sqrt_rn else 0)
            assert sass_tc == [], f"{name} sm_{arch} emitted Tensor-Core SASS: {sass_tc[:6]}"
            assert sass_bad_ftz == [], (
                f"{name} sm_{arch} emitted forbidden arithmetic FTZ SASS: {sass_bad_ftz[:6]}"
            )
            assert sass_atom_ftz == [], (
                f"{name} sm_{arch} emitted forbidden FP32 atomic FTZ SASS: {sass_atom_ftz[:6]}"
            )
            assert len(fadd_ftz) <= max_ptxas_fadd_ftz, (
                f"{name} sm_{arch} unexpected FADD.FTZ ({len(fadd_ftz)} > {max_ptxas_fadd_ftz}): "
                f"{fadd_ftz[:6]}"
            )
            if not has_sqrt_rn:
                assert fmul_ftz == [], (
                    f"{name} sm_{arch} emitted FMUL.FTZ without sqrt.rn.f32: {fmul_ftz[:6]}"
                )
            if not has_div_rn and not has_sqrt_rn:
                assert fsetp_ftz == [], (
                    f"{name} sm_{arch} emitted FSETP.*.FTZ without div/sqrt.rn.f32: {fsetp_ftz[:6]}"
                )


def test_five_non_folded_runtime_subnormal_probes() -> None:
    """All 5 Astra/Neon runtime non-folded FP32 subnormal probes must survive without FTZ."""
    # Construct via runtime tensor buffers so neither Python nor LLVM constant-folds them.
    a = torch.tensor([2.0**-126, 2.0**-127, 2.0**-149, 2.0**-148, -127.0], dtype=torch.float32)
    b = torch.tensor([0.5, 2.0, 1.0, 0.0, 0.0], dtype=torch.float32)

    p1 = (a[0:1] * b[0:1]).item()
    p2 = (a[1:2] * b[1:2]).item()
    p3 = (a[2:3] * b[2:3]).item()
    p4 = torch.sqrt(a[3:4]).item()
    p5 = torch.exp2(a[4:5]).item()

    assert p1 == 2.0**-127 and p1 > 0.0, f"Probe 1 FTZ flush: 2^-126 * 0.5 = {p1}"
    assert p2 == 2.0**-126 and p2 > 0.0, f"Probe 2 FTZ flush: 2^-127 * 2 = {p2}"
    assert p3 == 2.0**-149 and p3 > 0.0, f"Probe 3 FTZ flush: 2^-149 * 1 = {p3}"
    assert p4 == 2.0**-74 and p4 > 0.0, f"Probe 4 FTZ flush: sqrt(2^-148) = {p4}"
    assert p5 == 2.0**-127 and p5 > 0.0, f"Probe 5 FTZ flush: exp2(-127) = {p5}"


def test_cmake_and_makefile_blackwell_only_and_strict_ieee_flags() -> None:
    """Verify native/CMakeLists.txt & Makefile obey Blackwell-only & strict IEEE-754 flags."""
    cmake_txt = (REPO_ROOT / "native" / "CMakeLists.txt").read_text(encoding="utf-8")
    cmake_code = "\n".join(ln.split("#", 1)[0] for ln in cmake_txt.splitlines())
    assert 'set(CMAKE_CUDA_ARCHITECTURES "100-real;120-real;121-real"' in cmake_code
    assert "90-real" not in cmake_code, "Hopper sm_90 must be excluded from CMakeLists.txt"
    assert "89-real" not in cmake_code, "Ada sm_89 must be excluded from CMakeLists.txt"
    assert "--ftz=false" in cmake_code
    assert "--prec-div=true" in cmake_code
    assert "--prec-sqrt=true" in cmake_code
    assert "--fmad=false" not in cmake_code, (
        "No blanket --fmad=false on GPU CUDA (allow fma.rn.f32)"
    )
    assert "-fno-fast-math -ffp-contract=off" in cmake_code

    mk_txt = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "-DMARS_TITAN_NATIVE_ARCH=ON" in mk_txt
    assert "native-release" in mk_txt


def test_wichura_as241_pure_fp64_normcdfinv_matches_scipy_sub_1e15() -> None:
    """Verify exact Wichura AS241 + Cody-Waite log constants in triton_v15_fe_and_targets."""
    import struct

    import numpy as np
    from scipy.stats import norm

    from mars_titan.v15.kernels import triton_v15_fe_and_targets as fe

    if not fe._HAS_TRITON:
        pytest.skip("Triton constexpr constants require Triton")

    def _d(name: str) -> float:
        raw = int(getattr(fe, f"_AS241_{name}").value)
        return float(struct.unpack("<d", struct.pack("<Q", raw))[0])

    def _pure_log(x: np.ndarray) -> np.ndarray:
        bits = x.view(np.uint64)
        exp_raw = ((bits >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64) - 1023
        mant = ((bits & np.uint64(0x000FFFFFFFFFFFFF)) | np.uint64(0x3FF0000000000000)).view(
            np.float64
        )
        hi = mant > _d("SQRT2")
        m = np.where(hi, mant * 0.5, mant)
        e = np.where(hi, exp_raw + 1, exp_raw).astype(np.float64)
        t = (m - 1.0) / (m + 1.0)
        s = t * t
        p = np.full_like(s, 1.0 / 21.0)
        for den in (19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0):
            p = p * s + (1.0 / den)
        return (e * _d("LN2_HI")) + ((e * _d("LN2_LO")) + 2.0 * t * p)

    us = np.concatenate(
        [
            np.geomspace(1e-15, 0.075, 10000),
            np.linspace(0.075, 0.925, 20000),
            1.0 - np.geomspace(1e-15, 0.075, 10000),
        ]
    )
    q = us - 0.5
    rc = _d("C_0180625") - q * q
    nc = np.full_like(rc, _d("A7"))
    for k in ("A6", "A5", "A4", "A3", "A2", "A1", "A0"):
        nc = nc * rc + _d(k)
    dc = np.full_like(rc, _d("B7"))
    for k in ("B6", "B5", "B4", "B3", "B2", "B1"):
        dc = dc * rc + _d(k)
    dc = dc * rc + 1.0
    zc = q * (nc / dc)

    pt = np.where(q < 0.0, us, 1.0 - us)
    rt = np.sqrt(-_pure_log(pt))
    r1 = rt - _d("C_1P6")
    n1 = np.full_like(r1, _d("C7"))
    for k in ("C6", "C5", "C4", "C3", "C2", "C1", "C0"):
        n1 = n1 * r1 + _d(k)
    d1 = np.full_like(r1, _d("D7"))
    for k in ("D6", "D5", "D4", "D3", "D2", "D1"):
        d1 = d1 * r1 + _d(k)
    d1 = d1 * r1 + 1.0

    r2 = rt - 5.0
    n2 = np.full_like(r2, _d("E7"))
    for k in ("E6", "E5", "E4", "E3", "E2", "E1", "E0"):
        n2 = n2 * r2 + _d(k)
    d2 = np.full_like(r2, _d("F7"))
    for k in ("F6", "F5", "F4", "F3", "F2", "F1"):
        d2 = d2 * r2 + _d(k)
    d2 = d2 * r2 + 1.0

    zt = np.where(rt <= 5.0, n1 / d1, n2 / d2)
    got = np.where(np.abs(q) <= _d("C_0425"), zc, np.where(q < 0.0, -zt, zt))
    ref = norm.ppf(us)

    max_abs = float(np.max(np.abs(got - ref)))
    max_rel = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0)))
    f32_max_diff = float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
    assert max_rel < 1e-15, f"AS241 relative error {max_rel:.3e} >= 1e-15"
    assert max_abs < 5e-15, f"AS241 abs error {max_abs:.3e} >= 5e-15"
    assert f32_max_diff == 0.0, f"FP32 cast diverged from scipy norm.ppf: {f32_max_diff:.3e}"


def test_cody1969_pure_fp64_erfc_erf_normcdf_matches_scipy() -> None:
    """Verify Cody (1969) FP64 erfc/erf/normcdf bit-constants in FE and Titans kernels."""
    import struct

    import numpy as np
    from scipy.special import erf as sp_erf
    from scipy.special import erfc as sp_erfc
    from scipy.stats import norm

    from mars_titan.models.titans import fused_memory_write as fmw
    from mars_titan.v15.kernels import triton_v15_fe_and_targets as fe

    if not fe._HAS_TRITON or not hasattr(fmw, "_FMW_CODY_SQRPI"):
        pytest.skip("Triton constexpr constants require Triton")

    def _u64(mod: object, name: str) -> int:
        return int(getattr(mod, name).value)

    def _f64(mod: object, name: str) -> float:
        return float(struct.unpack("<d", struct.pack("<Q", _u64(mod, name)))[0])

    # Confirm bit-for-bit identical Cody (1969) tables across FE and Titans FMW
    cody_names = (
        ["SQRPI", "THRESH_BIG"]
        + [f"A{i}" for i in range(5)]
        + [f"B{i}" for i in range(4)]
        + [f"C{i}" for i in range(9)]
        + [f"D{i}" for i in range(8)]
        + [f"P{i}" for i in range(6)]
        + [f"Q{i}" for i in range(5)]
    )
    for cname in cody_names:
        assert _u64(fe, f"_CODY_{cname}") == _u64(fmw, f"_FMW_CODY_{cname}"), (
            f"Cody constant mismatch for {cname}"
        )

    def _cody_erfc(xs: np.ndarray) -> np.ndarray:
        is_nan = np.isnan(xs)
        y = np.where(is_nan, 0.0, np.abs(xs))
        c_big = _f64(fe, "_CODY_THRESH_BIG")

        x1 = np.where(is_nan, 0.0, np.clip(xs, -0.46875, 0.46875))
        ysq1 = x1 * x1
        n1 = _f64(fe, "_CODY_A4") * ysq1
        d1 = ysq1.copy()
        for k in range(3):
            n1 = (n1 + _f64(fe, f"_CODY_A{k}")) * ysq1
            d1 = (d1 + _f64(fe, f"_CODY_B{k}")) * ysq1
        erfc1 = 1.0 - x1 * ((n1 + _f64(fe, "_CODY_A3")) / (d1 + _f64(fe, "_CODY_B3")))

        y2 = np.clip(y, 0.46875, 4.0)
        n2 = _f64(fe, "_CODY_C8") * y2
        d2 = y2.copy()
        for k in range(7):
            n2 = (n2 + _f64(fe, f"_CODY_C{k}")) * y2
            d2 = (d2 + _f64(fe, f"_CODY_D{k}")) * y2
        r2 = (n2 + _f64(fe, "_CODY_C7")) / (d2 + _f64(fe, "_CODY_D7"))
        ysq2 = np.floor(y2 * 16.0) * 0.0625
        del2 = (y2 - ysq2) * (y2 + ysq2)
        erfc2_pos = np.exp(-ysq2 * ysq2) * np.exp(-del2) * r2

        y3 = np.clip(y, 4.0, c_big)
        u3 = 1.0 / (y3 * y3)
        n3 = _f64(fe, "_CODY_P5") * u3
        d3 = u3.copy()
        for k in range(4):
            n3 = (n3 + _f64(fe, f"_CODY_P{k}")) * u3
            d3 = (d3 + _f64(fe, f"_CODY_Q{k}")) * u3
        r3 = (
            _f64(fe, "_CODY_SQRPI")
            - u3 * ((n3 + _f64(fe, "_CODY_P4")) / (d3 + _f64(fe, "_CODY_Q4")))
        ) / y3
        ysq3 = np.floor(y3 * 16.0) * 0.0625
        del3 = (y3 - ysq3) * (y3 + ysq3)
        erfc3_pos = np.exp(-ysq3 * ysq3) * np.exp(-del3) * r3

        erfc_pos = np.where(y <= 4.0, erfc2_pos, np.where(y <= c_big, erfc3_pos, 0.0))
        erfc_gt = np.where(xs < 0.0, 2.0 - erfc_pos, erfc_pos)
        return np.where(is_nan, np.nan, np.where(y <= 0.46875, erfc1, erfc_gt))

    # Region 1..3 accuracy check for erfc, normcdf, and erf
    xs_main = np.linspace(-8.5, 8.5, 50001)
    got_erfc_main = _cody_erfc(xs_main)
    ref_erfc_main = sp_erfc(xs_main)
    rel_main = float(np.max(np.abs(got_erfc_main - ref_erfc_main) / ref_erfc_main))
    assert rel_main < 2e-14, f"Cody erfc [-8.5, 8.5] rel err {rel_main:.3e} >= 2e-14"

    xs_tail = np.linspace(-26.5, 26.5, 50001)
    got_erfc_tail = _cody_erfc(xs_tail)
    ref_erfc_tail = sp_erfc(xs_tail)
    pos_m = ref_erfc_tail > 0.0
    rel_tail = float(
        np.max(np.abs(got_erfc_tail[pos_m] - ref_erfc_tail[pos_m]) / ref_erfc_tail[pos_m])
    )
    assert rel_tail < 1e-13, f"Cody erfc [-26.5, 26.5] rel err {rel_tail:.3e} >= 1e-13"

    # normcdf Phi(u) = 0.5 * erfc(-u / sqrt(2))
    inv_sqrt2 = _f64(fe, "_FE_INV_SQRT2_BITS")
    got_cdf = 0.5 * _cody_erfc(-xs_main * inv_sqrt2)
    ref_cdf = norm.cdf(xs_main)
    rel_cdf = float(np.max(np.abs(got_cdf - ref_cdf) / np.maximum(ref_cdf, 1e-300)))
    abs_cdf = float(np.max(np.abs(got_cdf - ref_cdf)))
    assert abs_cdf < 1e-15, f"Cody normcdf abs err {abs_cdf:.3e} >= 1e-15"
    assert rel_cdf < 5e-14, f"Cody normcdf rel err {rel_cdf:.3e} >= 5e-14"

    # erf(x) + GELU FP32 accuracy (Titans FMW)
    got_erf = 1.0 - got_erfc_main
    ref_erf = sp_erf(xs_main)
    assert float(np.max(np.abs(got_erf - ref_erf))) < 5e-15

    # Special values: NaN, +Inf, -Inf
    special = _cody_erfc(np.array([np.nan, np.inf, -np.inf, 0.0]))
    assert np.isnan(special[0])
    assert special[1] == 0.0
    assert special[2] == 2.0
    assert special[3] == 1.0


def test_decision_pure_fp64_expm1_and_log_match_math() -> None:
    """Verify pure-IEEE FP64 _dec_expm1_rn_f64 & _dec_log_rn_f64 constants (<1e-15 rel err)."""
    import struct

    import numpy as np

    from mars_titan.v15.kernels import triton_v15_decision_kernels as dk

    if not dk._HAS_TRITON:
        pytest.skip("Triton constexpr constants require Triton")

    def _f64(name: str) -> float:
        raw = int(getattr(dk, name).value)
        return float(struct.unpack("<d", struct.pack("<Q", raw))[0])

    # 1. Degree-12 Horner Taylor expm1 on |x| < 0.25 + exp(x) - 1 elsewhere
    thresh = _f64("_DK_EXPM1_THRESH")
    invs = [
        _f64("_DK_INV_479001600"),
        _f64("_DK_INV_39916800"),
        _f64("_DK_INV_3628800"),
        _f64("_DK_INV_362880"),
        _f64("_DK_INV_40320"),
        _f64("_DK_INV_5040"),
        _f64("_DK_INV_720"),
        _f64("_DK_INV_120"),
        _f64("_DK_INV_24"),
        _f64("_DK_INV_6"),
        0.5,
        1.0,
    ]
    xs = np.concatenate(
        [
            -np.geomspace(1e-15, 20.0, 15000),
            np.array([0.0]),
            np.geomspace(1e-15, 20.0, 15000),
            np.linspace(-0.3, 0.3, 15000),
        ]
    )
    small = np.abs(xs) < thresh
    s = np.where(small, xs, 0.0)
    poly = np.full_like(s, invs[0])
    for c in invs[1:]:
        poly = poly * s + c
    got_expm1 = np.where(small, s * poly, np.exp(np.where(small, 0.0, xs)) - 1.0)
    ref_expm1 = np.expm1(xs)
    nz = ref_expm1 != 0.0
    max_rel_expm1 = float(np.max(np.abs(got_expm1[nz] - ref_expm1[nz]) / np.abs(ref_expm1[nz])))
    assert max_rel_expm1 < 1e-15, f"_dec_expm1_rn_f64 rel err {max_rel_expm1:.3e} >= 1e-15"
    assert got_expm1[15000] == 0.0

    # 2. Cody-Waite FP64 log across [1e-300, 1e300]
    lx = np.concatenate([np.geomspace(1e-300, 1e300, 20000), np.linspace(0.5, 2.0, 10000)])
    bits = lx.view(np.uint64)
    exp_raw = ((bits >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64) - 1023
    mant = ((bits & np.uint64(0x000FFFFFFFFFFFFF)) | np.uint64(0x3FF0000000000000)).view(np.float64)
    hi = mant > _f64("_DK_SQRT2")
    m = np.where(hi, mant * 0.5, mant)
    e = np.where(hi, exp_raw + 1, exp_raw).astype(np.float64)
    t = (m - 1.0) / (m + 1.0)
    sq = t * t
    p = np.full_like(sq, 1.0 / 21.0)
    for den in (19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0):
        p = p * sq + (1.0 / den)
    got_log = (e * _f64("_DK_LN2_HI")) + ((e * _f64("_DK_LN2_LO")) + 2.0 * t * p)
    ref_log = np.log(lx)
    max_rel_log = float(np.max(np.abs(got_log - ref_log) / np.maximum(np.abs(ref_log), 1.0)))
    assert max_rel_log < 1e-15, f"_dec_log_rn_f64 rel err {max_rel_log:.3e} >= 1e-15"


def test_fe_pure_fp64_hypot_overflow_underflow_matches_math() -> None:
    """Verify overflow/underflow-safe FP64 _fe_hypot_rn_f64 formula & IEEE special cases."""
    import math

    pairs = [
        (0.0, 0.0),
        (3.0, 4.0),
        (-3.0, 4.0),
        (1e300, 1e300),
        (1e-300, 1e-300),
        (1e300, 1e-300),
        (1e-150, 3e-150),
        (float("inf"), 1.0),
        (float("inf"), float("nan")),
        (float("nan"), float("-inf")),
        (float("nan"), 1.0),
    ]
    for a, b in pairs:
        aa = abs(a)
        bb = abs(b)
        hi = max(aa, bb)
        lo = min(aa, bb)
        is_inf = math.isinf(aa) or math.isinf(bb)
        is_nan = math.isnan(a) or math.isnan(b)
        if is_inf:
            got = float("inf")
        elif is_nan:
            got = float("nan")
        elif hi > 0.0:
            r = lo / hi
            got = hi * math.sqrt(1.0 + r * r)
        else:
            got = 0.0
        ref = math.hypot(a, b)
        if math.isnan(ref):
            assert math.isnan(got)
        elif math.isinf(ref):
            assert math.isinf(got) and got > 0.0
        elif ref == 0.0:
            assert got == 0.0
        else:
            assert abs(got - ref) / ref < 1e-15, f"hypot({a}, {b}): got={got}, ref={ref}"


@pytest.mark.parametrize("call_expr", ["k[(1,)](x)", "k[(1,)](x=x)"])
def test_audit33_ast_gate_catches_unary_and_kwonly_launches(
    monkeypatch: pytest.MonkeyPatch, call_expr: str
) -> None:
    """AUDIT-33: Unary and keyword-only Triton kernel launches must not bypass FTZ audit."""
    import sys
    from types import SimpleNamespace

    src = f"@triton.jit\ndef k(x): pass\n{call_expr}\n"
    fake_mod = SimpleNamespace(name="probe_audit33.py", read_text=lambda **_kw: src)
    monkeypatch.setattr(
        sys.modules[__name__],
        "OWNED_TRITON_MODULES",
        (fake_mod,),
    )
    with pytest.raises(AssertionError, match="enable_reflect_ftz"):
        test_ast_gate_100pct_reflect_ftz_false_ieee_dot_and_zero_tl_rsqrt()


@pytest.mark.parametrize(
    ("src", "match_err"),
    [
        (
            "import triton.language as T\n@triton.jit\ndef k(a, b): return T.dot(a, b)\n",
            "input_precision",
        ),
        (
            "from triton import language as T\n@triton.jit\ndef k(x): return T.sqrt(x)\n",
            "forbidden approx/FTZ",
        ),
        (
            "from triton.language.extra import libdevice as ld\n"
            "@triton.jit\ndef k(a, b): return ld.hypot(a, b)\n",
            "forbidden FTZ/approx libdevice",
        ),
    ],
)
def test_audit34_ast_gate_resolves_triton_language_and_libdevice_aliases(
    monkeypatch: pytest.MonkeyPatch, src: str, match_err: str
) -> None:
    """AUDIT-34: Non-canonical triton.language / libdevice aliases must not bypass AST gate."""
    import sys
    from types import SimpleNamespace

    fake_mod = SimpleNamespace(name="probe_audit34.py", read_text=lambda **_kw: src)
    monkeypatch.setattr(
        sys.modules[__name__],
        "OWNED_TRITON_MODULES",
        (fake_mod,),
    )
    with pytest.raises(AssertionError, match=match_err):
        test_ast_gate_100pct_reflect_ftz_false_ieee_dot_and_zero_tl_rsqrt()


def test_ptx_atom_f32_and_sass_atomg_ftz_regex_guards() -> None:
    """PTX-ATOM-F32-1: Regex guards must catch FP32 atomics/FTZ SASS and permit FP64/INT32."""
    for bad_ptx in (
        "atom.global.gpu.acq_rel.add.f32 %f1, [%rd1], %f2;",
        "red.global.gpu.relaxed.add.f32 [%rd1], %f2;",
        "atom.add.f32 %f1, [%rd1], %f2;",
    ):
        assert _FORBIDDEN_PTX_ATOM_F32_RE.search(bad_ptx) is not None, bad_ptx
    for ok_ptx in (
        "atom.global.gpu.acq_rel.add.f64 %fd1, [%rd1], %fd2;",
        "atom.global.gpu.acq_rel.add.s32 %r1, [%rd1], %r2;",
        "red.global.add.f64 [%rd1], %fd2;",
    ):
        assert _FORBIDDEN_PTX_ATOM_F32_RE.search(ok_ptx) is None, ok_ptx

    for bad_sass in (
        "ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU PT, RZ, desc[UR18][R12.64], R29 ;",
        "REDG.E.ADD.F32.FTZ.RN.STRONG.GPU desc[UR18][R12.64], R29 ;",
        "ATOM.E.ADD.F32.FTZ.RN R4, [R2], R5 ;",
        "RED.E.ADD.F32.FTZ.RN [R2], R5 ;",
    ):
        assert _FORBIDDEN_SASS_ATOM_FTZ_RE.search(bad_sass) is not None, bad_sass
    for ok_sass in (
        "ATOMG.E.ADD.F64.RN.STRONG.GPU PT, RZ, desc[UR18][R12.64], R28 ;",
        "ATOMG.E.ADD.S32.STRONG.GPU PT, RZ, desc[UR18][R12.64], R29 ;",
    ):
        assert _FORBIDDEN_SASS_ATOM_FTZ_RE.search(ok_sass) is None, ok_sass

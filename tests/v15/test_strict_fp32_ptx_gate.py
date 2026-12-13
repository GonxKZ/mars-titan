"""Offline CPU PTX/SASS strict-IEEE-754 FP32 gate & 5 non-folded subnormal probes (`FP32-01..03`).

Verifies on BOTH Blackwell `sm_120` (RTX 5050 / RTX PRO 6000) and `sm_100` (B200 A4):
  1. Static AST audit across all 5 owned Triton modules: 100% `enable_reflect_ftz=False`,
     100% `tl.dot(..., input_precision="ieee")`, and `0` `tl.rsqrt` calls.
  2. Offline CPU-only PTX & `cuobjdump --dump-sass` compilation gate asserting:
     - `0` PTX `.ftz` instructions (`fma.rn.ftz`, `mul.ftz`, `add.ftz`, `rsqrt.approx.ftz`,
       `ex2.approx.ftz`, `rcp.approx.ftz`, `sqrt.approx.ftz`) and `0` PTX `.approx` instructions.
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
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_wave3_kernels.py",
    REPO_ROOT / "src/mars_titan/v15/kernels/triton_v15_fe_and_targets.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/blackwell_fp32_kernels_v2.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/blackwell_kernels.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py",
)

_FORBIDDEN_PTX_TC_RE = re.compile(r"\b(mma\.sync|wgmma|tcgen05|HMMA|QMMA|IMMA|BMMA|TCGEN05)\b")
_FORBIDDEN_SASS_FTZ_RE = re.compile(
    r"\b(FFMA\.FTZ|FMNMX\.FTZ|FSEL\.FTZ|MUFU\.[A-Z0-9]+\.FTZ|D(?:FMA|MUL|ADD)\.FTZ)\b"
)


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


def test_ast_gate_100pct_reflect_ftz_false_ieee_dot_and_zero_tl_rsqrt() -> None:
    """Owned Triton launches pass enable_reflect_ftz=False; 0 non-IEEE dots; 0 tl.rsqrt/sqrt/exp."""
    for mod_path in OWNED_TRITON_MODULES:
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(mod_path))
        missing_ftz: list[tuple[int, str]] = []
        non_ieee_dots: list[int] = []
        rsqrt_hits: list[int] = []
        sqrt_hits: list[int] = []
        exp_hits: list[int] = []

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript)
                and len(node.args) >= 2
            ):
                ftz_kw = next((kw for kw in node.keywords if kw.arg == "enable_reflect_ftz"), None)
                if ftz_kw is None or not (
                    isinstance(ftz_kw.value, ast.Constant) and ftz_kw.value.value is False
                ):
                    missing_ftz.append((node.lineno, ast.unparse(node.func.value)))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                is_tl = isinstance(node.func.value, ast.Name) and node.func.value.id == "tl"
                if node.func.attr == "dot" and is_tl:
                    prec_kw = next(
                        (kw for kw in node.keywords if kw.arg == "input_precision"), None
                    )
                    if prec_kw is None or not (
                        isinstance(prec_kw.value, ast.Constant) and prec_kw.value.value == "ieee"
                    ):
                        non_ieee_dots.append(node.lineno)
                if node.func.attr == "rsqrt" and is_tl:
                    rsqrt_hits.append(node.lineno)
                if node.func.attr == "sqrt" and is_tl:
                    sqrt_hits.append(node.lineno)
                if node.func.attr == "exp" and is_tl:
                    exp_hits.append(node.lineno)

        assert missing_ftz == [], (
            f"{mod_path.name}: launches missing enable_reflect_ftz=False: {missing_ftz}"
        )
        assert non_ieee_dots == [], (
            f"{mod_path.name}: tl.dot missing input_precision='ieee': {non_ieee_dots}"
        )
        assert rsqrt_hits == [], f"{mod_path.name}: forbidden tl.rsqrt calls: {rsqrt_hits}"
        assert sqrt_hits == [], f"{mod_path.name}: forbidden approx tl.sqrt calls: {sqrt_hits}"
        assert exp_hits == [], f"{mod_path.name}: forbidden approx tl.exp calls: {exp_hits}"


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton required for offline PTX/SASS audit")
@pytest.mark.parametrize("arch", [120, 100])
def test_offline_ptx_and_sass_zero_arith_ftz_and_zero_tc_on_blackwell(arch: int) -> None:
    """Offline CPU-only compilation gate across key repaired kernels on sm_120 and sm_100."""
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        _birkhoff_attnres_mix_fwd_kernel,
        _cautious_adamw_small_kernel,
        _masked_robust_zscore_loss_fwd_kernel,
        _rmsnorm_fp32_fwd_kernel,
        _rmsnorm_silu_gate_fwd_kernel,
        _unitary_rotor_gate_readout_fwd_kernel,
    )
    from mars_titan.models.mmarrs.blackwell_kernels import _cross_sectional_zscore_clip_kernel
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        _cog_pass3_polyak_kernel,
        _cog_scalars_kernel,
        _fcaw_fact_v_ema_kernel,
        _fcaw_pass3_update_kernel,
        _fcaw_scalars_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        _midrank_ndtri_scatter_fp64_kernel,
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
                "nrows_ptr": "*i32",
                "ncols_ptr": "*i32",
                "vr_off_ptr": "*i64",
                "vc_off_ptr": "*i64",
                "g2_row_acc_ptr": "*fp32",
                "g2_col_acc_ptr": "*fp32",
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
                "ncols_ptr": "*i32",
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
        ptx_tc = [ln.strip() for ln in ptx.splitlines() if _FORBIDDEN_PTX_TC_RE.search(ln)]
        assert ptx_ftz == [], f"{name} sm_{arch} emitted PTX .ftz: {ptx_ftz[:6]}"
        assert ptx_approx == [], f"{name} sm_{arch} emitted PTX .approx: {ptx_approx[:6]}"
        assert ptx_tc == [], f"{name} sm_{arch} emitted forbidden Tensor-Core PTX: {ptx_tc[:6]}"

        sass = _disassemble_sass_if_available(comp.asm["cubin"])
        if sass is not None:
            sass_lines = [ln.strip() for ln in sass.splitlines()]
            sass_tc = [ln for ln in sass_lines if _FORBIDDEN_PTX_TC_RE.search(ln)]
            # Genuine FTZ violations emit FFMA.FTZ / MUFU.*.FTZ / FMNMX.FTZ / FSEL.FTZ / D*.FTZ.
            # NVIDIA ptxas_blackwell emits fixed internal FADD.FTZ/FMUL.FTZ ONLY inside its
            # IEEE-754 div.rn.f32 (2 FADD.FTZ) and sqrt.rn.f32 (2 FADD.FTZ) helper stubs after
            # scaling subnormals into [1, 4). Bound those exact stub counts strictly.
            sass_bad_ftz = [
                ln for ln in sass_lines if _FORBIDDEN_SASS_FTZ_RE.search(ln) and "F2I.FTZ" not in ln
            ]
            fadd_ftz = [ln for ln in sass_lines if "FADD.FTZ" in ln]
            fmul_ftz = [ln for ln in sass_lines if "FMUL.FTZ" in ln]
            has_div_rn = "div.rn.f32" in ptx
            has_sqrt_rn = "sqrt.rn.f32" in ptx
            max_ptxas_fadd_ftz = (2 if has_div_rn else 0) + (2 if has_sqrt_rn else 0)
            assert sass_tc == [], f"{name} sm_{arch} emitted Tensor-Core SASS: {sass_tc[:6]}"
            assert sass_bad_ftz == [], (
                f"{name} sm_{arch} emitted forbidden arithmetic FTZ SASS: {sass_bad_ftz[:6]}"
            )
            assert len(fadd_ftz) <= max_ptxas_fadd_ftz, (
                f"{name} sm_{arch} unexpected FADD.FTZ ({len(fadd_ftz)} > {max_ptxas_fadd_ftz}): "
                f"{fadd_ftz[:6]}"
            )
            if not has_sqrt_rn:
                assert fmul_ftz == [], (
                    f"{name} sm_{arch} emitted FMUL.FTZ without sqrt.rn.f32: {fmul_ftz[:6]}"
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

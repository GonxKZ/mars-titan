"""Deterministic GPU, bytecode & Hypothesis property tests for Unit W2-D/E.

Covers:
- Blackwell Triton kernel tuning: FE-4 2D FP32-seeded / FP64-polished convolution,
  K5 2-CTA zero-spill backward + 2,048-CTA deadlock check, K4 large-N non-recursive fallback.
- S1-P2-14 & #1934 AST invariants (0 narrowed float literals, 44+/44+ IEEE ``tl.dot``)
  and offline ``sm_120`` + ``sm_121`` Triton/``cuobjdump`` bytecode checks.
- CX-W2-01 zero-sync vectorized FM-8 forward + ``PretrainCUDAGraphRunner`` (0 host syncs).
- CX-W2-08 compensated Kahan ``(hi, lo)`` pure-FP32 EMA (<= 1 ULP at ``tau=0.9999``).
- U-04 fresh per-step GPU ``SIGReg`` v2 (256-512 slices) & ``delta_z`` innovation target.
- FIX-11 ``SO(2)`` circular dispersion loss for ``F2``.
- P1-9 ``10**5000`` ``int_max_str_digits`` DoS protection.
- P1-11 multimodal SSL tri-state ``EraTag`` masking + read-only sealed Mode-A Parquet loader.
- K3-CRPS-FZ0 & FE-2 CUDA wiring parity + clean-boot subprocess knob purity.
"""

from __future__ import annotations

import ast
import dataclasses
import decimal
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MIN,
    PADDING_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    SealViolationError,
)
from mars_titan.v15.tier_b.pretrain_world_model_curriculum import (
    _FM8_LUT_CACHE,
    PretrainCUDAGraphRunner,
    PretrainWorldModelBatch,
    PretrainWorldModelConfig,
    PretrainWorldModelEngine,
    _align_numeric_table_causal,
    _read_bijective_era_table,
    _split_f64_to_f32_pair,
    apply_causal_revin_fe2_fp32,
    build_wsd_lr_multiplier,
    enforce_strict_ieee_fp32,
    load_sealed_multimodal_ssl_channels,
    project_so2_unit_pairs_fp64,
    quantile_crps_pinball_loss_fp64,
    sigreg_epps_pulley_loss_v2,
    so2_circular_dispersion_loss_fp64,
    validate_fm8_partition_ids_i64,
    validate_mode_a_timestamps_i64,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = REPO_ROOT / "src" / "mars_titan" / "v15" / "kernels"
SEALED_ROOT = Path("/home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed")
HAS_CUDA = torch.cuda.is_available()
HAS_CUOBJDUMP = (
    shutil.which("cuobjdump") is not None or Path("/usr/local/cuda/bin/cuobjdump").is_file()
)
CUOBJDUMP_BIN = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"

LEGAL_FM8_THREE = (17, 35, 52)


def _count_cuda_syncs(dev: torch.device, fn: object) -> int:
    assert callable(fn)
    torch.cuda.synchronize(dev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode(1)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn()
        return sum(
            1
            for w in caught
            if "prototype feature" not in str(w.message).lower()
            and (
                "synchroniz" in str(w.message).lower()
                or "blocking" in str(w.message).lower()
                or "sync" in str(w.message).lower()
            )
        )
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            torch.cuda.set_sync_debug_mode(0)
        torch.cuda.synchronize(dev)


def _make_ssl_batch(
    n: int,
    f_dim: int,
    *,
    device: torch.device,
    family: str = "F1",
    seed: int = 17,
    with_mm: bool = False,
) -> PretrainWorldModelBatch:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_ctx = torch.randn((n, f_dim), generator=g, dtype=torch.float32).to(device)
    x_tgt = torch.randn((n, f_dim), generator=g, dtype=torch.float32).to(device)
    fm8 = torch.tensor([LEGAL_FM8_THREE[i % 3] for i in range(n)], dtype=torch.int64, device=device)
    ts_ctx = torch.full((n,), 1_650_000_000_000_000_000, dtype=torch.int64, device=device)
    ts_tgt = torch.full((n,), 1_650_086_400_000_000_000, dtype=torch.int64, device=device)
    ts_obs = torch.full((n,), 1_650_086_400_000_000_000, dtype=torch.int64, device=device)
    era = torch.ones((n, f_dim), dtype=torch.int8, device=device)
    obs = torch.randn((n, 6), generator=g, dtype=torch.float32).to(device)
    obs_era = torch.ones((n, 6), dtype=torch.int8, device=device)
    extra: dict[str, object] = {}
    if family == "F5":
        extra["f5_quantile_targets"] = (
            torch.randn((n, 1), generator=g, dtype=torch.float32).to(device) * 0.02
        )
        extra["f5_quantile_era_tags"] = torch.ones((n, 1), dtype=torch.int8, device=device)
        extra["b1_teacher_oof_pred"] = (
            torch.randn((n, 1), generator=g, dtype=torch.float32).to(device) * 0.02
        )
        extra["b1_teacher_matured_ts_ns"] = torch.full(
            (n,), 1_649_900_000_000_000_000, dtype=torch.int64, device=device
        )
        extra["b1_teacher_era_tags"] = torch.ones((n, 1), dtype=torch.int8, device=device)
    if with_mm:
        extra["overlay_features"] = torch.randn((n, 8), generator=g, dtype=torch.float32).to(device)
        extra["overlay_era_tags"] = torch.zeros((n, 8), dtype=torch.int8, device=device)
        extra["intraday_1m_targets"] = torch.randn((n, 4), generator=g, dtype=torch.float32).to(
            device
        )
        extra["intraday_1m_era_tags"] = torch.ones((n, 4), dtype=torch.int8, device=device)
        extra["purifier_pit_weights"] = torch.full((n,), 0.75, dtype=torch.float32, device=device)
    return PretrainWorldModelBatch(
        context_features=x_ctx,
        target_features=x_tgt,
        fm8_partition_ids=fm8,
        context_ts_ns=ts_ctx,
        target_ts_ns=ts_tgt,
        context_era_tags=era,
        target_era_tags=era.clone(),
        observable_targets=obs,
        observable_era_tags=obs_era,
        target_obs_ts_ns=ts_obs,
        batch_max_train_ts_ns=1_650_086_400_000_000_000,
        horizon_slot=0,
        **extra,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 1. Clean-Boot Purity & Triton AST / S1-P2-14 / Offline sm_120+sm_121 Checks
# ---------------------------------------------------------------------------


def test_clean_boot_subprocess_import_mutates_zero_knobs() -> None:
    """Importing ``pretrain_world_model_curriculum`` on virgin Python mutates 0 PyTorch knobs."""
    code = "\n".join(
        [
            "import sys, torch",
            f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})",
            "def snap():",
            "    be = torch.backends",
            "    out = {",
            "        'dt': str(torch.get_default_dtype()),",
            "        'mm': torch.get_float32_matmul_precision(),",
            "    }",
            "    for n, o in [",
            "        ('be', be), ('cuda.mm', be.cuda.matmul), ('cudnn', be.cudnn),",
            "        ('cudnn.conv', be.cudnn.conv), ('cudnn.rnn', be.cudnn.rnn),",
            "        ('mkldnn', be.mkldnn), ('mkldnn.mm', be.mkldnn.matmul),",
            "        ('mkldnn.conv', be.mkldnn.conv), ('mkldnn.rnn', be.mkldnn.rnn),",
            "    ]:",
            "        out[n] = getattr(o, 'fp32_precision', None)",
            "    return out",
            "b = snap()",
            "import mars_titan.v15.tier_b.pretrain_world_model_curriculum as m",
            "a = snap()",
            "assert b == a, f'MUTATED: {b} != {a}'",
            "assert all(getattr(m, k) is not None for k in m.__all__)",
        ]
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_triton_ast_zero_narrowed_literals_and_all_ieee_tl_dot() -> None:
    """Verify S1-P2-14 (0 narrowed float literals in ``@triton.jit``) & 44+/44+ IEEE ``tl.dot``."""
    files = sorted(KERNELS_DIR.glob("triton_v15_*.py"))
    expected_names = (
        "triton_v15_blackwell_hotpath.py",
        "triton_v15_decision_kernels.py",
        "triton_v15_fe_and_targets.py",
        "triton_v15_geometry_kernels.py",
        "triton_v15_ssa_kernels.py",
        "triton_v15_wave3_kernels.py",
        "triton_v15_wave3c_fp32.py",
    )
    assert tuple(p.name for p in files) == expected_names
    narrowed: list[str] = []
    dot_total = 0
    dot_non_ieee: list[str] = []

    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                is_jit = any(
                    isinstance(d, ast.Attribute)
                    and d.attr == "jit"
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
                        if math.isfinite(v) and v != 0.0:
                            f32_v = float(np.float32(v))
                            if f32_v != v:
                                narrowed.append(f"{path.name}:{sub.lineno} ({node.name}) {v!r}")
                    elif (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "dot"
                    ):
                        dot_total += 1
                        kw_map = {kw.arg: kw.value for kw in sub.keywords}
                        ip = kw_map.get("input_precision")
                        if not (isinstance(ip, ast.Constant) and ip.value == "ieee"):
                            dot_non_ieee.append(f"{path.name}:{sub.lineno} ({node.name})")

    assert narrowed == [], f"Narrowed FP64->FP32 literals in @triton.jit: {narrowed[:10]}"
    assert dot_total >= 44, f"Expected >= 44 tl.dot calls, saw {dot_total}"
    assert dot_non_ieee == [], f"Non-IEEE tl.dot calls: {dot_non_ieee}"


@pytest.mark.skipif(not (HAS_CUDA and HAS_CUOBJDUMP), reason="Requires CUDA Triton + cuobjdump")
@pytest.mark.parametrize("arch", [120, 121])
def test_offline_blackwell_bytecode_sm120_and_sm121(arch: int) -> None:
    """Verify FE-4 & K5 2-CTA offline bytecode on sm_120 & sm_121 (0 bad MMA, valid SMEM)."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        _reconstruct_19q_exact_conv_fp64_kernel,
    )
    from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
        _gated_deltanet_bwd_2cta_kernel,
    )

    bad_mma_re = re.compile(r"\bmma\b[^\n]*\b(tf32|bf16|f16|f8|f4|e4m3|e5m2)\b")
    target = GPUTarget("cuda", arch, 32)

    # FE-4 2D kernel
    import struct

    inv_s2_bits = struct.unpack("<q", struct.pack("<d", 1.0 / math.sqrt(2.0)))[0]
    inv_s2p_bits = struct.unpack("<q", struct.pack("<d", 1.0 / math.sqrt(2.0 * math.pi)))[0]
    fe4_src = ASTSource(
        fn=_reconstruct_19q_exact_conv_fp64_kernel,
        signature={
            "q_idio_ptr": "*fp64",
            "f_std_ptr": "*fp64",
            "valid_ptr": "*i1",
            "taus_ptr": "*fp64",
            "omega_ptr": "*fp64",
            "z_grid_ptr": "*fp64",
            "out_xc_ptr": "*fp64",
            "R": "i32",
            "INV_SQRT2_BITS": "constexpr",
            "INV_SQRT2PI_BITS": "constexpr",
            "BLOCK_R": "constexpr",
        },
        constexprs={
            "INV_SQRT2_BITS": inv_s2_bits,
            "INV_SQRT2PI_BITS": inv_s2p_bits,
            "BLOCK_R": 64,
        },
    )
    c_fe4 = triton_compile(fe4_src, target=target, options={"num_warps": 2, "num_stages": 2})
    assert not bad_mma_re.search(c_fe4.asm["ptx"])
    assert int(c_fe4.metadata.shared) <= 101_376

    # K5 2-CTA BLOCK_DV=32 zero-spill kernel
    k5_ptrs = (
        "q_ptr",
        "khat_ptr",
        "v_ptr",
        "alpha_ptr",
        "beta_ptr",
        "ckpt_ptr",
        "scratch_ptr",
        "smk_ptr",
        "setilde_ptr",
        "do_ptr",
        "dfinal_ptr",
        "dq_part_ptr",
        "dkhat_part_ptr",
        "dv_ptr",
        "dalpha_part_ptr",
        "dbeta_part_ptr",
        "dinit_ptr",
    )
    k5_strides = (
        "stride_qbh",
        "stride_qt",
        "stride_qd",
        "stride_kbh",
        "stride_kt",
        "stride_kd",
        "stride_vbh",
        "stride_vt",
        "stride_vd",
        "stride_abh",
        "stride_at",
        "stride_bbh",
        "stride_bt",
        "stride_cbh",
        "stride_cc",
        "stride_cv",
        "stride_ck",
        "stride_sbh",
        "stride_ss",
        "stride_sv",
        "stride_sk",
        "stride_mk_bh",
        "stride_mk_s",
        "stride_dobh",
        "stride_dot",
        "stride_dod",
        "stride_dfbh",
        "stride_dfv",
        "stride_dfk",
        "stride_qp_tile",
        "stride_kp_tile",
        "stride_ap_tile",
    )
    k5_sig: dict[str, str] = {p: "*fp32" for p in k5_ptrs}
    k5_sig["dalpha_part_ptr"] = "*fp64"
    k5_sig["dbeta_part_ptr"] = "*fp64"
    unit_strides = {
        "stride_qd",
        "stride_kd",
        "stride_vd",
        "stride_at",
        "stride_bt",
        "stride_ck",
        "stride_sk",
        "stride_dod",
        "stride_dfk",
    }
    for s_nm in k5_strides:
        k5_sig[s_nm] = "constexpr" if s_nm in unit_strides else "i32"
    k5_sig.update(
        {
            "T": "i32",
            "D_K": "constexpr",
            "D_V": "constexpr",
            "CHUNK_SIZE": "constexpr",
            "HAS_DFINAL": "constexpr",
            "BLOCK_DK": "constexpr",
            "BLOCK_DV": "constexpr",
        }
    )
    for has_df in (False, True):
        c_dict: dict[str, object] = {s_nm: 1 for s_nm in unit_strides}
        c_dict.update(
            {
                "D_K": 64,
                "D_V": 64,
                "CHUNK_SIZE": 32,
                "HAS_DFINAL": has_df,
                "BLOCK_DK": 64,
                "BLOCK_DV": 32,
            }
        )
        k5_src = ASTSource(
            fn=_gated_deltanet_bwd_2cta_kernel,
            signature=k5_sig,
            constexprs=c_dict,
        )
        c_k5 = triton_compile(k5_src, target=target, options={"num_warps": 4, "num_stages": 1})
        assert not bad_mma_re.search(c_k5.asm["ptx"])
        assert int(c_k5.metadata.shared) <= 101_376

        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as tf:
            tf.write(c_k5.asm["cubin"])
            tf.flush()
            res = subprocess.run(
                [CUOBJDUMP_BIN, "-res-usage", tf.name],
                capture_output=True,
                text=True,
                check=True,
            )
        m_stack = re.search(r"STACK:(\d+)", res.stdout)
        assert m_stack is not None, f"Missing STACK report in cuobjdump:\n{res.stdout}"
        assert int(m_stack.group(1)) == 0, (
            f"sm_{arch} K5 2-CTA (HAS_DFINAL={has_df}) spilled stack: {res.stdout}"
        )


# ---------------------------------------------------------------------------
# 2. FE-4, K5 2-CTA & K4 Large-N Live CUDA Properties
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    sigma_scale=st.sampled_from([0.0, 1e-4, 0.02, 0.25, 2.0]),
    bimodal=st.booleans(),
)
def test_fe4_2d_kernel_parity_monotonicity_and_tail_skip(
    seed: int, sigma_scale: float, bimodal: bool
) -> None:
    """FE-4 2D FP32-seeded / FP64-polished kernel matches CPU FP64 oracle <= 1e-14 & is monotone."""
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        reconstruct_total_19q_from_idio_fp64,
    )

    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    rng = np.random.default_rng(seed)
    r_rows, k_fac = 32, 3
    if bimodal:
        lo_q = rng.normal(-0.4, 0.01, size=(r_rows, 9))
        mid_q = rng.normal(0.0, 0.01, size=(r_rows, 1))
        hi_q = rng.normal(0.4, 0.01, size=(r_rows, 9))
        q_np = np.sort(np.concatenate([lo_q, mid_q, hi_q], axis=1), axis=1)
    else:
        q_np = np.sort(rng.normal(0.0, 0.08, size=(r_rows, 19)), axis=1)
    fl_np = rng.normal(0.0, 0.5, size=(r_rows, k_fac)) * sigma_scale
    fc_np = np.eye(k_fac, dtype=np.float64) * 0.25

    q_cpu = torch.from_numpy(q_np)
    fl_cpu = torch.from_numpy(fl_np)
    fc_cpu = torch.from_numpy(fc_np)
    out_cpu = reconstruct_total_19q_from_idio_fp64(q_cpu, fl_cpu, fc_cpu, backend="cpu")
    out_gpu = reconstruct_total_19q_from_idio_fp64(
        q_cpu.to(dev), fl_cpu.to(dev), fc_cpu.to(dev), backend="cuda"
    ).cpu()

    scale_ref = max(1.0, float(out_cpu.abs().max().item()))
    diff = float((out_gpu - out_cpu).abs().max().item())
    # At tau=0.01/0.99, stopping |cdf - tau| <= 1e-15 maps to |dx| <= 1e-15 / pdf ≈ 3.8e-14 * sigma.
    tol = 1e-14 if sigma_scale <= 0.25 else 5e-14 * scale_ref
    assert diff <= tol, (
        f"FE-4 max|diff|={diff:.3e} > {tol:.3e} (sigma={sigma_scale}, bimodal={bimodal})"
    )
    assert bool((out_gpu[:, 1:] >= out_gpu[:, :-1]).all().item())
    if sigma_scale == 0.0:
        assert float((out_gpu - q_cpu).abs().max().item()) <= 1e-15


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_fe4_nan_handling_and_k4_large_n_no_recursion() -> None:
    """FE-4 propagates NaN when check_finite=False; K4 N=4213 runs without recursion."""
    from mars_titan.v15.kernels.triton_v15_decision_kernels import (
        fused_box_neutral_kkt_proj_fp32,
    )
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        reconstruct_total_19q_from_idio_fp64,
    )

    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    q = torch.linspace(-0.2, 0.2, 19, device=dev, dtype=torch.float64).repeat(4, 1)
    q[1, 5] = float("nan")
    fl = torch.full((4, 2), 0.1, device=dev, dtype=torch.float64)
    fc = torch.eye(2, device=dev, dtype=torch.float64) * 0.04
    with pytest.raises(ValueError, match="non-finite|NaN|finite|NON-FINITE"):
        reconstruct_total_19q_from_idio_fp64(q, fl, fc, check_finite=True, backend="cuda")
    out_nan = reconstruct_total_19q_from_idio_fp64(q, fl, fc, check_finite=False, backend="cuda")
    assert bool(torch.isnan(out_nan[1]).all().item())
    assert bool(torch.isfinite(out_nan[0]).all().item())

    z = (torch.randn((2, 4213), device=dev, dtype=torch.float32) * 0.01).requires_grad_(True)
    lo = torch.full_like(z, -0.005)
    hi = torch.full_like(z, 0.005)
    w = fused_box_neutral_kkt_proj_fp32(z, lo, hi, gross_cap=1.0, backend="triton")
    w.sum().backward()
    assert w.shape == (2, 4213) and bool(torch.isfinite(w).all().item())
    assert z.grad is not None and bool(torch.isfinite(z.grad).all().item())


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
@given(
    seed=st.integers(min_value=0, max_value=5000),
    normalize_k=st.booleans(),
    use_yaad=st.booleans(),
)
def test_k5_2cta_parity_and_2048_cta_deadlock_free(
    seed: int, normalize_k: bool, use_yaad: bool
) -> None:
    """K5 2-CTA zero-spill (``yaad=None``) & 1-CTA ``yaad=1.0`` match FP64 reference fwd+bwd."""
    from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
        fused_gated_deltanet_yaad_fp32,
        gated_deltanet_yaad_fp64_reference,
    )

    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((2, 2, 16, 64), generator=g) * 0.25).to(dev).requires_grad_(True)
    k = (torch.randn((2, 2, 16, 64), generator=g) * 0.25).to(dev).requires_grad_(True)
    v = (torch.randn((2, 2, 16, 64), generator=g) * 0.25).to(dev).requires_grad_(True)
    a = (0.7 + 0.2 * torch.rand((2, 2, 16), generator=g)).to(dev).requires_grad_(True)
    b = (0.1 + 0.3 * torch.rand((2, 2, 16), generator=g)).to(dev).requires_grad_(True)
    go = torch.randn((2, 2, 16, 64), generator=g).to(dev)
    yd = 1.0 if use_yaad else None

    o_g, _ = fused_gated_deltanet_yaad_fp32(
        q, k, v, a, b, yaad_delta=yd, normalize_k=normalize_k, backend="triton"
    )
    o_g.backward(go)

    qr = q.detach().double().requires_grad_(True)
    kr = k.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    ar = a.detach().double().requires_grad_(True)
    br = b.detach().double().requires_grad_(True)
    o_r, _ = gated_deltanet_yaad_fp64_reference(
        qr, kr, vr, ar, br, yaad_delta=yd, normalize_k=normalize_k
    )
    o_r.backward(go.double())

    assert float((o_g.double() - o_r).abs().max().item()) < 5e-5
    for got, ref in (
        (q.grad, qr.grad),
        (k.grad, kr.grad),
        (v.grad, vr.grad),
        (a.grad, ar.grad),
        (b.grad, br.grad),
    ):
        assert got is not None and ref is not None
        assert float((got.double() - ref).abs().max().item()) < 2e-4


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_k5_2048_ctas_zero_deadlock() -> None:
    """Launch exactly 2,048 CTAs on both K5 2-CTA (``BH=1024 x 2``) & 1-CTA (``BH=2048``)."""
    from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
        fused_gated_deltanet_yaad_fp32,
    )

    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    for bh, yd in ((1024, None), (2048, 1.0)):
        q = (torch.randn((bh, 1, 4, 64), device=dev) * 0.1).requires_grad_(True)
        k = (torch.randn((bh, 1, 4, 64), device=dev) * 0.1).requires_grad_(True)
        v = (torch.randn((bh, 1, 4, 64), device=dev) * 0.1).requires_grad_(True)
        a = torch.full((bh, 1, 4), 0.9, device=dev, requires_grad=True)
        b = torch.full((bh, 1, 4), 0.2, device=dev, requires_grad=True)
        out, _ = fused_gated_deltanet_yaad_fp32(q, k, v, a, b, yaad_delta=yd, check_finite=False)
        out.sum().backward()
        torch.cuda.synchronize(dev)
        assert q.grad is not None and bool(torch.isfinite(q.grad).all().item())


# ---------------------------------------------------------------------------
# 3. CX-W2-01 Zero-Sync GPU & CUDAGraph Runner + FM-8 Isolation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_cx_w2_01_encode_context_cudagraph_and_all_families_zero_sync() -> None:
    """Direct ``encode_context`` capture + ``PretrainCUDAGraphRunner`` (F1..F5, 0 syncs)."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")

    cfg0 = PretrainWorldModelConfig(
        family_id="F1", input_dim=32, hidden_dim=32, latent_dim=32, num_horizons=2, seed=5
    )
    eng0 = PretrainWorldModelEngine(cfg0).to(dev)
    x0 = torch.randn((16, 32), device=dev, dtype=torch.float32)
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        for _ in range(2):
            _ = eng0.jepa.encode_context(x0)
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s_cap):
        y0 = eng0.jepa.encode_context(x0)
    g.replay()
    torch.cuda.synchronize(dev)
    assert y0.shape == (16, 32) and bool(torch.isfinite(y0).all().item())

    for fam in ("F1", "F2", "F3", "F4", "F5"):
        cfg = PretrainWorldModelConfig(
            family_id=fam,
            input_dim=32,
            hidden_dim=32,
            latent_dim=32,
            num_horizons=1 if fam == "F5" else 2,
            seed=31,
            use_sigreg_v2=True,
            sigreg_num_slices=256,
            predict_innovation_residual=True,
            f2_use_so2_circular_vicreg=(fam == "F2"),
            overlay_dim=8,
            intraday_1m_dim=4,
        )
        eng = PretrainWorldModelEngine(cfg).to(dev)
        init_w = eng.jepa.context_encoder.fc1.weight.detach().clone()
        batch = _make_ssl_batch(24, 32, device=dev, family=fam, seed=31, with_mm=True)
        runner = PretrainCUDAGraphRunner(
            eng, batch, total_steps=20, base_lr=1e-3, warmup_iters=2, restore_initial_state=True
        )
        # restore_initial_state leaves weights pristine before step 0!
        assert torch.equal(eng.jepa.context_encoder.fc1.weight.detach(), init_w)

        batch2 = _make_ssl_batch(24, 32, device=dev, family=fam, seed=99, with_mm=True)
        syncs = _count_cuda_syncs(dev, lambda r=runner, b=batch2: r.step(b, check_fault=False))
        assert syncs == 0, f"{fam} CUDAGraph step incurred {syncs} CUDA host syncs!"
        assert runner.read_and_reset_fault_flag() == 0
        assert not torch.equal(eng.jepa.context_encoder.fc1.weight.detach(), init_w)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_cudagraph_runner_fail_closed_validation_and_fault_flag() -> None:
    """Validate strict error paths & deferred non-finite ``fault_flag_i32`` detection."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=7
    )
    eng_cpu = PretrainWorldModelEngine(cfg)
    b_cpu = _make_ssl_batch(12, 16, device=torch.device("cpu"), seed=7)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        PretrainCUDAGraphRunner(eng_cpu, b_cpu)

    eng = eng_cpu.to(dev)
    b_gpu = _make_ssl_batch(12, 16, device=dev, seed=7)
    opt_bad = torch.optim.AdamW(eng.parameters(), lr=1e-4, capturable=False)
    with pytest.raises(ValueError, match="capturable=True"):
        PretrainCUDAGraphRunner(eng, b_gpu, optimizer=opt_bad)

    runner = PretrainCUDAGraphRunner(eng, b_gpu, total_steps=10, base_lr=1e-4, warmup_iters=2)
    b_wrong_shape = _make_ssl_batch(15, 16, device=dev, seed=8)
    with pytest.raises(ValueError, match="shape .* != captured"):
        runner.step(b_wrong_shape)

    b_extra = _make_ssl_batch(12, 16, device=dev, seed=8, with_mm=True)
    with pytest.raises(ValueError, match="was None at CUDAGraph capture"):
        runner.step(b_extra)

    b_nan = _make_ssl_batch(12, 16, device=dev, seed=9)
    b_nan.context_features[0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="fault_flag_i32"):
        runner.step(b_nan, check_fault=True)
    assert runner.read_and_reset_fault_flag() != 0


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@pytest.mark.parametrize("family", ["F1", "F2", "F3", "F4", "F5"])
def test_forward_zero_sync_matches_fp64_reference(family: str) -> None:
    """``forward_zero_sync`` matches FP64 ``forward`` across all 5 canonical families."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id=family,
        input_dim=32,
        hidden_dim=32,
        latent_dim=32,
        num_horizons=1 if family == "F5" else 2,
        mae_mask_ratio=0.0,
        seed=19,
        f2_use_so2_circular_vicreg=(family == "F2"),
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b = _make_ssl_batch(24, 32, device=dev, family=family, seed=19)
    ref = eng.forward(b)
    l_zs, zc_zs, _, _ = eng.forward_zero_sync(b, step=0, validate_knobs=True)
    tol = 2e-2 if family == "F4" else 1e-4
    assert abs(float(ref.total_loss.item()) - float(l_zs.item())) <= tol
    assert float((ref.context_latents - zc_zs).abs().max().item()) <= 5e-6


@settings(derandomize=True, database=None, deadline=None, max_examples=10)
@given(
    seed=st.integers(min_value=0, max_value=5000),
    shift=st.floats(min_value=-500.0, max_value=500.0),
)
def test_forward_zero_sync_zero_fm8_cross_partition_bleed(seed: int, shift: float) -> None:
    """Perturbing partition B in ``forward_zero_sync`` causes 0.0 grad bleed into partition A."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        use_sigreg_v2=True,
        sigreg_num_slices=64,
        predict_innovation_residual=True,
        seed=seed,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b1 = _make_ssl_batch(18, 16, device=dev, seed=seed)
    b1.context_features.requires_grad_(True)
    l1, z1, _, _ = eng.forward_zero_sync(b1, step=3, validate_knobs=False)
    g1 = torch.autograd.grad(l1, b1.context_features)[0]

    b2 = _make_ssl_batch(18, 16, device=dev, seed=seed)
    part_b = b2.fm8_partition_ids == 35
    x2 = b2.context_features.clone()
    x2[part_b] = x2[part_b] + float(shift)
    b2.context_features = x2.requires_grad_(True)
    l2, z2, _, _ = eng.forward_zero_sync(b2, step=3, validate_knobs=False)
    g2 = torch.autograd.grad(l2, b2.context_features)[0]

    part_a = b1.fm8_partition_ids == 17
    assert torch.equal(z1[part_a], z2[part_a])
    assert float((g1[part_a] - g2[part_a]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. CX-W2-08 Kahan (hi, lo) Pure-FP32 EMA
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    tau=st.sampled_from([0.999, 0.9999, 0.99995]),
    delta=st.sampled_from([1e-5, 2e-4, 5e-4, -3e-4]),
    n_steps=st.sampled_from([200, 1000]),
)
def test_cx_w2_08_kahan_ema_sub_ulp_vs_decimal_120(tau: float, delta: float, n_steps: int) -> None:
    """Compensated Kahan ``(hi, lo)`` FP32 EMA matches 120-digit Decimal within <= 1 ULP."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    p0 = np.float32(1.0)
    pc = np.float32(1.0 + delta)

    with decimal.localcontext() as ctx:
        ctx.prec = 120
        t_d = decimal.Decimal.from_float(tau)
        a_d = decimal.Decimal(1) - t_d
        cur = decimal.Decimal.from_float(float(p0))
        tgt_d = decimal.Decimal.from_float(float(pc))
        for _ in range(n_steps):
            cur = t_d * cur + a_d * tgt_d
        ref_f32 = np.float32(float(cur))

    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=8, hidden_dim=8, latent_dim=8, num_horizons=1, seed=1
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    with torch.no_grad():
        for p in eng.jepa.target_encoder.parameters():
            p.fill_(float(p0))
        for p in eng.jepa.context_encoder.parameters():
            p.fill_(float(pc))
        eng.jepa.reset_ema_compensation_()

    ah, al = _split_f64_to_f32_pair(1.0 - tau)
    for _ in range(n_steps):
        eng.jepa.update_ema_target_compensated_(alpha_hi=ah, alpha_lo=al)

    got = np.float32(next(eng.jepa.target_encoder.parameters()).view(-1)[0].item())
    ulp = abs(float(np.nextafter(ref_f32, np.float32(2.0)) - ref_f32))
    assert abs(float(got) - float(ref_f32)) <= ulp


def test_cx_w2_08_kahan_ema_overflow_safe_near_flt_max() -> None:
    """0.25 dyadic scaling prevents ``(+FLT_MAX) - (-FLT_MAX)`` overflow in Kahan EMA."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=8, hidden_dim=8, latent_dim=8, num_horizons=1, seed=2
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    big = float(np.float32(3.0e38))
    with torch.no_grad():
        for p in eng.jepa.target_encoder.parameters():
            p.fill_(-big)
        for p in eng.jepa.context_encoder.parameters():
            p.fill_(big)
        eng.jepa.reset_ema_compensation_()
    ah, al = _split_f64_to_f32_pair(1e-4)
    eng.jepa.update_ema_target_compensated_(alpha_hi=ah, alpha_lo=al)
    for p in eng.jepa.target_encoder.parameters():
        assert bool(torch.isfinite(p).all().item())
    for lb in eng.jepa._get_ema_lo_buffers():
        assert bool(torch.isfinite(lb).all().item())


# ---------------------------------------------------------------------------
# 5. U-04 SIGReg v2 + Δz Innovation & FIX-11 SO(2) Circular Dispersion
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=10)
@given(seed=st.integers(min_value=0, max_value=5000), n_slices=st.sampled_from([256, 512]))
def test_u04_sigreg_v2_fresh_per_step_and_deterministic(seed: int, n_slices: int) -> None:
    """SIGReg v2 is non-negative, deterministic for ``(step, seed)``, & fresh across steps."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((32, 24), generator=g, dtype=torch.float32).to(dev)
    fm8 = torch.tensor([17] * 16 + [35] * 16, dtype=torch.int64, device=dev)

    l0a = sigreg_epps_pulley_loss_v2(
        z, fm8_partition_ids=fm8, num_slices=n_slices, step=0, seed=seed, fresh_per_step=True
    )
    l0b = sigreg_epps_pulley_loss_v2(
        z, fm8_partition_ids=fm8, num_slices=n_slices, step=0, seed=seed, fresh_per_step=True
    )
    l1 = sigreg_epps_pulley_loss_v2(
        z, fm8_partition_ids=fm8, num_slices=n_slices, step=1, seed=seed, fresh_per_step=True
    )
    assert float(l0a.item()) >= 0.0
    assert float(l0a.item()) == float(l0b.item())
    assert float(l0a.item()) != float(l1.item())


def test_u04_innovation_head_single_zero_init() -> None:
    """Innovation head initializes with ``W_out == 0`` (exact 0 prediction at step 0)."""
    enforce_strict_ieee_fp32()
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        predict_innovation_residual=True,
        seed=13,
    )
    eng = PretrainWorldModelEngine(cfg)
    assert eng.innovation_head is not None
    x = torch.randn((10, 16), dtype=torch.float32)
    out = eng.innovation_head(x)
    assert float(out.abs().max().item()) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    theta=st.floats(min_value=-math.pi, max_value=math.pi),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_fix11_so2_circular_dispersion_rotation_invariance_and_extrema(
    theta: float, seed: int
) -> None:
    """``SO(2)`` circular dispersion is rotation-invariant, 0 on antipodal pairs, & tangent-only."""
    enforce_strict_ieee_fp32()
    rng = np.random.default_rng(seed)
    z = torch.from_numpy(rng.normal(size=(20, 12)).astype(np.float32))
    zu = project_so2_unit_pairs_fp64(z)
    c, s = math.cos(theta), math.sin(theta)
    rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    z_rot = (zu.view(20, 6, 2) @ rot.T).reshape(20, 12)

    l_orig = so2_circular_dispersion_loss_fp64(zu, cov_weight=0.0)
    l_rot = so2_circular_dispersion_loss_fp64(z_rot, cov_weight=0.0)
    assert abs(float(l_orig.item()) - float(l_rot.item())) <= 1e-12

    # Antipodal balanced circle has R == 0 -> loss == 0
    angles = torch.linspace(0.0, 2.0 * math.pi, 17, dtype=torch.float64)[:-1]
    anti = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).repeat(1, 3).reshape(16, 6)
    assert float(so2_circular_dispersion_loss_fp64(anti, cov_weight=0.0).item()) <= 1e-12

    # Collapsed identical angles have R == 1 -> smooth finite tangent gradient
    z_raw = z.clone().requires_grad_(True)
    zu_g = project_so2_unit_pairs_fp64(z_raw)
    loss_g = so2_circular_dispersion_loss_fp64(zu_g)
    grad = torch.autograd.grad(loss_g, z_raw)[0]
    assert bool(torch.isfinite(grad).all().item())
    radial = (grad.view(20, 6, 2).double() * zu_g.detach().view(20, 6, 2)).sum(dim=-1)
    assert float(radial.abs().max().item()) <= 1e-6


# ---------------------------------------------------------------------------
# 6. P1-9 Huge-Int DoS (10**5000) & K3-CRPS-FZ0 / FE-2 CUDA Wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("huge", [10**5000, -(10**5000)], ids=["pos_1e5000", "neg_1e5000"])
def test_p1_9_huge_int_dos_never_triggers_int_max_str_digits(huge: int) -> None:
    """Validators reject ``±10**5000`` cleanly without ``int_max_str_digits`` formatting DoS."""
    with pytest.raises(ValueError, match="bit_length="):
        PretrainWorldModelConfig(family_id="F1", input_dim=huge, latent_dim=16)
    with pytest.raises(ValueError, match="bit_length=|out of.*int64"):
        validate_mode_a_timestamps_i64([huge], "ts")
    with pytest.raises(ValueError, match="bit_length=|ILLEGAL_FM8|out of.*int64"):
        validate_fm8_partition_ids_i64([huge], "fm8")
    with pytest.raises(ValueError, match="bit_length="):
        build_wsd_lr_multiplier(huge, 10)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_k3_crps_fz0_and_fe2_revin_cuda_wiring_parity() -> None:
    """``K3-CRPS-FZ0`` & ``FE-2`` RevIN wire cleanly on CUDA with exact parity."""
    from mars_titan.v15.kernels.triton_v15_decision_kernels import (
        fused_crps_mix_fz0_loss_fp32,
    )
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        scale_only_causal_revin_fp32,
    )

    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(55)
    q = torch.sort(torch.randn((16, 1, 19), generator=g) * 0.05, dim=-1).values.to(dev)
    y = (torch.randn((16, 1), generator=g) * 0.05).to(dev)
    era = torch.ones((16, 1), dtype=torch.int8, device=dev)

    fm8 = torch.full((16,), 17, dtype=torch.int64, device=dev)
    got_dict, got_cnt = quantile_crps_pinball_loss_fp64(
        q,
        y,
        fm8_partition_ids=fm8,
        era_tags=era,
        loss_mode="crps_mix_fz0",
        fz0_weight=0.25,
        fz0_c0=11.0,
    )
    assert got_cnt == 16 and 17 in got_dict
    ref_k3 = fused_crps_mix_fz0_loss_fp32(
        q.reshape(-1, 19),
        torch.zeros((16,), dtype=torch.float32, device=dev),
        torch.zeros((16,), dtype=torch.float32, device=dev),
        y.reshape(-1),
        fz0_weight=0.25,
    )
    assert abs(float(got_dict[17].item()) - float(ref_k3.item())) <= 1e-5

    x = torch.randn((4, 32, 16), generator=g, dtype=torch.float32).to(dev)
    mask = torch.ones((4, 32, 16), dtype=torch.int8, device=dev)
    got_fe2 = apply_causal_revin_fe2_fp32(x, era_tag=mask, window=8, time_dim=1)
    assert isinstance(got_fe2, torch.Tensor)
    ref_fe2 = scale_only_causal_revin_fp32(
        x, valid_mask=torch.ones_like(x, dtype=torch.bool), window=8, time_dim=1
    )
    assert isinstance(ref_fe2, torch.Tensor)
    assert float((got_fe2 - ref_fe2).abs().max().item()) <= 1e-6


# ---------------------------------------------------------------------------
# 7. P1-11 Multimodal SSL Tri-State Masking & Read-Only Sealed Loader
# ---------------------------------------------------------------------------


def test_p1_11_multimodal_tristate_masking_and_pit_weights() -> None:
    """``FRESH (+1)`` & ``STALE_PIT (0)`` are active; ``ERA_ABSENT (-1)`` w/ NaN gives 0.0 grad."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=12,
        hidden_dim=16,
        latent_dim=12,
        num_horizons=1,
        mae_mask_ratio=0.0,
        overlay_dim=4,
        candle_image_dim=4,
        high_density_dim=4,
        intraday_1m_dim=4,
        nsf_dim=4,
        deg_dim=4,
        seed=23,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b = _make_ssl_batch(12, 12, device=dev, seed=23)
    for feat_nm, era_nm in (
        ("overlay_features", "overlay_era_tags"),
        ("candle_image_features", "candle_image_era_tags"),
        ("high_density_features", "high_density_era_tags"),
        ("intraday_1m_targets", "intraday_1m_era_tags"),
        ("nsf_surprise_features", "nsf_surprise_era_tags"),
        ("deg_neighbor_latents", "deg_neighbor_era_tags"),
    ):
        ft = torch.full((12, 4), 1.25, dtype=torch.float32, device=dev)
        et = torch.full((12, 4), int(EraTag.STALE_PIT), dtype=torch.int8, device=dev)
        # Mark half absent & poison with NaN/Inf to prove exact masking!
        et[:, 2:] = ERA_ABSENT
        ft[:, 2] = float("nan")
        ft[:, 3] = float("inf")
        setattr(b, feat_nm, ft)
        setattr(b, era_nm, et)
    b.purifier_pit_weights = torch.full((12,), 0.5, dtype=torch.float32, device=dev)

    out = eng.forward(b)
    assert bool(torch.isfinite(out.total_loss).item())
    out.total_loss.backward()
    for head in eng.mm_heads.values():
        g_out = head.fc_out.weight.grad
        assert g_out is not None
        assert bool(torch.isfinite(g_out).all().item())
        # STALE_PIT (0) cols 0..1 get nonzero grad; ERA_ABSENT (-1) cols 2..3 stay 0.0!
        assert float(g_out[:2].abs().sum().item()) > 0.0
        assert float(g_out[2:].abs().max().item()) == 0.0

    eng.zero_grad(set_to_none=True)
    l_zs, _, _, _ = eng.forward_zero_sync(b, step=0, validate_knobs=True)
    assert bool(torch.isfinite(l_zs).item())
    l_zs.backward()
    for head in eng.mm_heads.values():
        g_out = head.fc_out.weight.grad
        assert g_out is not None and bool(torch.isfinite(g_out).all().item())
        assert float(g_out[:2].abs().sum().item()) > 0.0
        assert float(g_out[2:].abs().max().item()) == 0.0


def test_p1_11_sealed_loader_synthetic_seal_sentinels_and_pre1970(tmp_path: Path) -> None:
    """Synthetic Parquet audit: Mode A seal, pre-1970 negative ts, 0 ns, & sentinels."""
    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    w1_dir = tmp_path / "encyclopedia_overlays" / "modeA_pre2024"
    m1_dir = tmp_path / "v15_clean_data_layer" / "intraday_1m_rescued" / "modeA_pre2024"
    w1_dir.mkdir(parents=True)
    m1_dir.mkdir(parents=True)

    # Includes valid pre-1970 negative UTC timestamp AND exact 0 ns Unix epoch!
    ts_grid = np.array([-86_400_000_000_000, 0, 86_400_000_000_000], dtype=np.int64)
    pq.write_table(
        pyarrow.table(
            {
                "avail_ts_ns": pyarrow.array(ts_grid, type=pyarrow.int64()),
                "feat_a": pyarrow.array([1.5, 2.5, np.nan], type=pyarrow.float64()),
                "feat_a__era_i8": pyarrow.array([1, 0, -1], type=pyarrow.int8()),
            }
        ),
        w1_dir / "fm8_market_breadth_physics_encyclopedia_US.parquet",
    )
    pq.write_table(
        pyarrow.table(
            {
                "avail_ts_ns": pyarrow.array([-86_400_000_000_000], type=pyarrow.int64()),
                "macro_x": pyarrow.array([4.0], type=pyarrow.float64()),
                "macro_x__era_i8": pyarrow.array([1], type=pyarrow.int8()),
            }
        ),
        w1_dir / "macro_curve_credit_cycle_encyclopedia.parquet",
    )
    # 1m close_window sentinel {-1, INT64_MIN, INT64_MIN+1} vs valid pre-1970 negative timestamp
    pq.write_table(
        pyarrow.table(
            {
                "market": pyarrow.array(["US", "US", "US"]),
                "avail_ts_ns": pyarrow.array(ts_grid, type=pyarrow.int64()),
                "close_window_avail_ts_ns": pyarrow.array(
                    [-86_400_000_000_000, -1, INT64_MIN], type=pyarrow.int64()
                ),
                "mean_vwap_rel_close": pyarrow.array([0.1, 0.2, 0.3], type=pyarrow.float64()),
                "mean_rv_30m": pyarrow.array([0.5, 0.6, 0.7], type=pyarrow.float64()),
            }
        ),
        m1_dir / "market_session_1m_rescued_fp64.parquet",
    )

    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        load_sealed_multimodal_ssl_channels(tmp_path, data_mode=DataMode.MODE_B_LIVE_T0)

    bnd = load_sealed_multimodal_ssl_channels(
        tmp_path,
        market="US",
        include_wave2_overlays=False,
        include_intraday_1m=True,
        include_high_density=False,
    )
    assert bnd.grid_avail_ts_ns.tolist() == [-86_400_000_000_000, 0, 86_400_000_000_000]
    # macro_x exact match at row 0 -> FRESH (+1); carried forward at rows 1,2 -> STALE_PIT (0)
    idx_mx = bnd.overlay_feature_names.index("macro_x")
    assert bnd.overlay_era_tags[:, idx_mx].tolist() == [1, 0, 0]
    # Pre-1970 close_window stays FRESH (+1); sentinels -1 & INT64_MIN map to ERA_ABSENT (-1).
    assert bnd.intraday_1m_era_tags is not None
    idx_cw = bnd.intraday_1m_feature_names.index("mean_vwap_rel_close")
    assert bnd.intraday_1m_era_tags[:, idx_cw].tolist() == [1, -1, -1]
    idx_rv = bnd.intraday_1m_feature_names.index("mean_rv_30m")
    assert bnd.intraday_1m_era_tags[:, idx_rv].tolist() == [1, 1, 1]

    # Mode B timestamp >= SEAL_CUTOFF_TS_NS must raise SealViolationError
    pq.write_table(
        pyarrow.table(
            {
                "avail_ts_ns": pyarrow.array([SEAL_CUTOFF_TS_NS], type=pyarrow.int64()),
                "macro_x": pyarrow.array([4.0], type=pyarrow.float64()),
                "macro_x__era_i8": pyarrow.array([1], type=pyarrow.int8()),
            }
        ),
        w1_dir / "macro_curve_credit_cycle_encyclopedia.parquet",
    )
    with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
        load_sealed_multimodal_ssl_channels(
            tmp_path,
            market="US",
            include_wave2_overlays=False,
            include_intraday_1m=False,
            include_high_density=False,
        )


@pytest.mark.skipif(not SEALED_ROOT.is_dir(), reason="Sealed Mode-A dataset not mounted")
def test_p1_11_sealed_loader_live_readonly_smoke() -> None:
    """Read-only smoke test against real sealed Wave-1 overlays + 1m rescued + 5 HD packs."""
    bnd = load_sealed_multimodal_ssl_channels(
        SEALED_ROOT,
        market="US",
        include_wave2_overlays=False,
        include_intraday_1m=True,
        include_high_density=True,
        max_rows=128,
    )
    assert bnd.num_rows == 128
    assert bnd.overlay_features.shape == (128, 330)
    assert bool((bnd.grid_avail_ts_ns < SEAL_CUTOFF_TS_NS).all().item())
    assert bool(torch.isfinite(bnd.overlay_features).all().item())
    assert bnd.intraday_1m_targets is not None and bnd.intraday_1m_targets.shape[1] > 0
    assert bnd.high_density_features is not None and len(bnd.high_density_packs_loaded) == 4
    assert len(bnd.high_density_feature_names) == 80
    kw = bnd.to_batch_kwargs(slice(0, 16))
    assert kw["overlay_features"].dtype == torch.float32
    assert kw["overlay_era_tags"].dtype == torch.int8


# ---------------------------------------------------------------------------
# 8. Pass-2 Audit Closure Tests (#2701: 2 P0 + 8 P1 + 6 P2 = 16 defects)
# ---------------------------------------------------------------------------


def _snapshot_engine_and_opt(
    eng: PretrainWorldModelEngine, opt: torch.optim.Optimizer
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[int, dict[str, object]]]:
    params = {k: v.detach().clone() for k, v in eng.named_parameters()}
    buffers = {k: v.detach().clone() for k, v in eng.named_buffers()}
    opt_state: dict[int, dict[str, object]] = {}
    for p, st_dict in opt.state.items():
        opt_state[id(p)] = {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in st_dict.items()
        }
    return params, buffers, opt_state


def _diff_engine_and_opt(
    s0: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[int, dict[str, object]]],
    s1: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[int, dict[str, object]]],
) -> tuple[int, int, int, int, int, int]:
    ps0, bs0, ost0 = s0
    ps1, bs1, ost1 = s1
    changed_p = sum(1 for k in ps0 if not torch.equal(ps0[k], ps1[k]))
    nonfin_p = sum(int((~torch.isfinite(v)).sum().item()) for v in ps1.values())
    changed_ema = sum(1 for k in bs0 if "ema" in k and not torch.equal(bs0[k], bs1[k]))
    nonfin_ema = sum(int((~torch.isfinite(v)).sum().item()) for k, v in bs1.items() if "ema" in k)
    changed_o = 0
    nonfin_o = 0
    for pid, st1 in ost1.items():
        st0 = ost0.get(pid, {})
        for k, v1 in st1.items():
            if isinstance(v1, torch.Tensor):
                nonfin_o += int((~torch.isfinite(v1)).sum().item())
                v0 = st0.get(k)
                if not isinstance(v0, torch.Tensor) or not torch.equal(v0, v1):
                    changed_o += 1
    return changed_p, nonfin_p, changed_ema, nonfin_ema, changed_o, nonfin_o


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@pytest.mark.parametrize(
    ("family", "bad_val"),
    [
        ("F1", float("nan")),
        ("F2", float("inf")),
        ("F3", float("nan")),
        ("F4", float("inf")),
        ("F5", float("nan")),
    ],
)
def test_p0_1_cudagraph_fault_injection_bit_exact_rollback_and_recovery(
    family: str, bad_val: float
) -> None:
    """P0-1: Non-finite step rolls back params, Kahan EMA & AdamW state bit-for-bit & recovers."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id=family,
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=1 if family == "F5" else 2,
        seed=11,
        use_sigreg_v2=(family in ("F1", "F2")),
        sigreg_num_slices=16,
        f2_use_so2_circular_vicreg=(family == "F2"),
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b_clean = _make_ssl_batch(12, 16, device=dev, family=family, seed=11)
    opt = torch.optim.AdamW(
        [p for p in eng.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
    )
    runner = PretrainCUDAGraphRunner(
        eng,
        b_clean,
        optimizer=opt,
        total_steps=20,
        base_lr=1e-3,
        warmup_iters=2,
        restore_initial_state=True,
    )
    r0 = runner.step(b_clean, check_fault=True)
    assert math.isfinite(float(r0.total_loss.item()))
    snap_before = _snapshot_engine_and_opt(eng, opt)

    b_bad = _make_ssl_batch(12, 16, device=dev, family=family, seed=12)
    b_bad.context_features[0, 0] = bad_val
    with pytest.raises(FloatingPointError, match="fault_flag_i32"):
        runner.step(b_bad, check_fault=True)
    snap_after = _snapshot_engine_and_opt(eng, opt)
    assert _diff_engine_and_opt(snap_before, snap_after) == (0, 0, 0, 0, 0, 0)
    assert runner.read_and_reset_fault_flag() != 0

    r1 = runner.step(b_clean, check_fault=True)
    assert math.isfinite(float(r1.total_loss.item()))
    assert runner.read_and_reset_fault_flag() == 0
    cp, np_, _, ne, _, no = _diff_engine_and_opt(snap_after, _snapshot_engine_and_opt(eng, opt))
    assert cp > 0 and (np_, ne, no) == (0, 0, 0)


@pytest.mark.skipif(not SEALED_ROOT.is_dir(), reason="Sealed Mode-A dataset not mounted")
def test_p0_2_sealed_1m_zero_false_active_and_partial_session_preserved() -> None:
    """P0-2: Full-table 1m rescued check has 0 false-active pre-era cells & preserves era_tag=0."""
    pq = pytest.importorskip("pyarrow.parquet")
    p_1m = (
        SEALED_ROOT
        / "v15_clean_data_layer"
        / "intraday_1m_rescued"
        / "modeA_pre2024"
        / "market_session_1m_rescued_fp64.parquet"
    )
    t_1m = pq.read_table(p_1m)
    mkt_arr = np.array(t_1m["market"].to_pylist())
    ts_all = t_1m["avail_ts_ns"].to_numpy(zero_copy_only=False)
    era_all = t_1m["era_tag"].to_numpy(zero_copy_only=False)
    av_all = t_1m["intraday_1m_avail"].to_numpy(zero_copy_only=False)
    cw_all = t_1m["close_window_avail_flag"].to_numpy(zero_copy_only=False)

    for mkt in ("US", "CN", "CRYPTO"):
        bnd = load_sealed_multimodal_ssl_channels(
            SEALED_ROOT,
            market=mkt,
            include_wave2_overlays=False,
            include_intraday_1m=True,
            include_high_density=False,
            strict_pit_only=True,
            max_rows=None,
        )
        assert bnd.intraday_1m_era_tags is not None
        assert bnd.intraday_1m_targets is not None
        era_1m = bnd.intraday_1m_era_tags.numpy()
        vals_1m = bnd.intraday_1m_targets.numpy()
        g_ts = bnd.grid_avail_ts_ns.numpy()

        sm = (mkt_arr == mkt) & (ts_all < SEAL_CUTOFF_TS_NS)
        m_ts, m_era, m_av, m_cw = ts_all[sm], era_all[sm], av_all[sm], cw_all[sm]
        act_ts = m_ts[(m_era >= 0) & (m_av == 1)]
        first_act = int(act_ts.min()) if act_ts.size else SEAL_CUTOFF_TS_NS
        pre_mask = g_ts < first_act
        assert int((era_1m[pre_mask] >= 0).sum()) == 0
        assert float(np.abs(vals_1m[pre_mask]).max()) == 0.0

        absent_ts = set(m_ts[(m_era == -1) | (m_av == 0)].tolist())
        partial_ts = set(m_ts[(m_era == 0) & (m_av == 1)].tolist())
        cw_zero_ts = set(m_ts[(m_cw == 0) & (m_av == 1)].tolist())
        cw_col_idx = [
            i
            for i, nm in enumerate(bnd.intraday_1m_feature_names)
            if "close" in nm.lower() or "last_" in nm.lower()
        ]
        for ri, tv in enumerate(g_ts.tolist()):
            if tv in absent_ts:
                assert int((era_1m[ri] >= 0).sum()) == 0
            if tv in partial_ts:
                assert int((era_1m[ri] == 1).sum()) == 0
                assert int((era_1m[ri] == 0).sum()) > 0
            if tv in cw_zero_ts and cw_col_idx:
                assert all(
                    era_1m[ri, ci] == ERA_ABSENT
                    for ci in cw_col_idx
                    if "vwap_rel_close" in bnd.intraday_1m_feature_names[ci]
                )

        # Direct alignment onto all partial-session timestamps (4 US + 1 CRYPTO = 5) keeps era=0
        if partial_ts:
            p_grid = np.sort(m_ts[(m_era == 0) & (m_av == 1)])
            row_era = np.where(m_av == 0, -1, m_era).astype(np.int8)
            _, e_dir = _align_numeric_table_causal(
                m_ts,
                [np.ones(m_ts.shape[0], dtype=np.float64)],
                p_grid,
                col_names=["mean_rv_30m"],
                src_label=mkt,
                row_era_tags=row_era,
            )
            assert e_dir[:, 0].tolist() == [0] * int(p_grid.shape[0])


def test_p1_1_sealed_loader_rejects_symlinks_in_wave2_and_hd(tmp_path: Path) -> None:
    """P1-1: Symlinks anywhere under sealed root (even non-w2_ names or HD dirs) fail closed."""
    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    w1d = tmp_path / "encyclopedia_overlays" / "modeA_pre2024"
    w2d = tmp_path / "wave2_overlays" / "modeA_pre2024"
    w1d.mkdir(parents=True)
    w2d.mkdir(parents=True)
    tbl = pyarrow.table(
        {
            "avail_ts_ns": pyarrow.array([100], type=pyarrow.int64()),
            "fa": pyarrow.array([1.0], type=pyarrow.float64()),
            "fa__era_i8": pyarrow.array([1], type=pyarrow.int8()),
        }
    )
    pq.write_table(tbl, w1d / "fm8_market_breadth_physics_encyclopedia_US.parquet")

    outside = tmp_path.parent / f"outside_{tmp_path.name}.parquet"
    sym_w2 = w2d / "evil_non_w2.parquet"
    sym_w2.symlink_to(outside)
    with pytest.raises(ValueError, match="(?i)symlink"):
        load_sealed_multimodal_ssl_channels(
            tmp_path,
            market="US",
            include_wave2_overlays=True,
            include_intraday_1m=False,
            include_high_density=False,
        )
    sym_w2.unlink()

    hd_dir = tmp_path / "v15_high_density_sources" / "modeA_pre2024"
    hd_dir.mkdir(parents=True)
    sym_pack = hd_dir / "evil_pack"
    sym_pack.symlink_to(tmp_path.parent)
    with pytest.raises(ValueError, match="(?i)symlink"):
        load_sealed_multimodal_ssl_channels(
            tmp_path,
            market="US",
            include_wave2_overlays=False,
            include_intraday_1m=False,
            include_high_density=True,
        )


@pytest.mark.skipif(not SEALED_ROOT.is_dir(), reason="Sealed Mode-A dataset not mounted")
def test_p1_2_sealed_loader_strict_pit_excludes_revised_fred_proxies() -> None:
    """P1-2/P1-A: ``strict_pit_only=True`` drops revised FRED & Ken French across US/CN/CRYPTO."""
    from mars_titan.v15.tier_b.high_density_public_sources import NON_STRICT_PIT_FEATURE_SET

    banned_tokens = set(NON_STRICT_PIT_FEATURE_SET) | {
        "fred_ANFCI",
        "fred_NFCI",
        "fred_PCOPPUSDM",
        "fred_STLFSI4",
        "fred_USEPUINDXD",
        "pack3_ken_french",
        "ken_french",
        "kf_",
    }
    for mkt in ("US", "CN", "CRYPTO"):
        bnd_strict = load_sealed_multimodal_ssl_channels(
            SEALED_ROOT,
            market=mkt,
            include_wave2_overlays=False,
            include_intraday_1m=False,
            include_high_density=True,
            strict_pit_only=True,
            max_rows=32,
        )
        assert len(bnd_strict.high_density_packs_loaded) == 4
        assert "pack3_ken_french" not in bnd_strict.high_density_packs_loaded
        assert len(bnd_strict.high_density_feature_names) == 80
        assert not any(
            tok in nm for nm in bnd_strict.high_density_feature_names for tok in banned_tokens
        )

    bnd_all = load_sealed_multimodal_ssl_channels(
        SEALED_ROOT,
        market="US",
        include_wave2_overlays=False,
        include_intraday_1m=False,
        include_high_density=True,
        strict_pit_only=False,
        max_rows=32,
    )
    assert len(bnd_all.high_density_packs_loaded) == 5
    assert len(bnd_all.high_density_feature_names) == 112


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@pytest.mark.parametrize(
    ("ts_offsets_days", "parts"),
    [
        ([0, 0, 0, 0, 1, 1, 1, 1], [17] * 8),
        ([0, 1, 2, 3, 4, 5], [17] * 6),
        ([0] * 6, [17] * 6),
        ([0, 0, 1, 1, 0, 0], [17, 17, 17, 17, 35, 35]),
    ],
    ids=["two_day_same_bkt", "six_unique_ts", "single_ts_grad", "mixed_bkt_ts"],
)
def test_p1_3_f3_loo_scoping_and_non_detached_grad_parity(
    ts_offsets_days: list[int], parts: list[int]
) -> None:
    """P1-3: F3 ``forward_zero_sync`` scopes LOO by ``(FM-8, context_ts_ns)`` w/ full grad."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    base_ts = 1_650_000_000_000_000_000
    day = 86_400_000_000_000
    cfg = PretrainWorldModelConfig(
        family_id="F3",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=33,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    n = len(parts)
    ba = _make_ssl_batch(n, 16, device=dev, family="F3", seed=33)
    bb = _make_ssl_batch(n, 16, device=dev, family="F3", seed=33)
    fm8_t = torch.tensor(parts, dtype=torch.int64, device=dev)
    ctx_ts = torch.tensor(
        [base_ts + d * day for d in ts_offsets_days], dtype=torch.int64, device=dev
    )
    for b in (ba, bb):
        b.fm8_partition_ids = fm8_t.clone()
        b.context_ts_ns = ctx_ts.clone()
        b.target_ts_ns = ctx_ts + day
        b.target_obs_ts_ns = ctx_ts + day
        b.batch_max_train_ts_ns = int((ctx_ts + day).max().item())
        b.context_features.requires_grad_(True)

    o_ref = eng.forward(ba)
    g_ref = (
        torch.autograd.grad(o_ref.total_loss, ba.context_features)[0]
        if o_ref.total_loss.requires_grad
        else None
    )
    l_zs, _, _, _ = eng.forward_zero_sync(bb, step=0, validate_knobs=True)
    g_zs = torch.autograd.grad(l_zs, bb.context_features)[0] if l_zs.requires_grad else None
    assert abs(float(o_ref.total_loss.item()) - float(l_zs.item())) <= 1e-4
    if g_ref is None:
        assert g_zs is None
    else:
        assert g_zs is not None
        assert float((g_ref - g_zs).abs().max().item()) <= 1e-4


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p1_4_cudagraph_mode_a_seal_and_b1_maturity_firewall_rollback() -> None:
    """P1-4: ``CUDAGraphRunner`` catches Mode-A seal & strict-``<`` B1 maturity w/ 0 param drift."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F5", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=1, seed=21
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b_ok = _make_ssl_batch(12, 16, device=dev, family="F5", seed=21)
    opt = torch.optim.AdamW(
        [p for p in eng.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
    )
    runner = PretrainCUDAGraphRunner(
        eng,
        b_ok,
        optimizer=opt,
        total_steps=20,
        base_lr=1e-3,
        warmup_iters=2,
        restore_initial_state=True,
    )
    runner.step(b_ok, check_fault=True)
    s0 = _snapshot_engine_and_opt(eng, opt)

    day = 86_400_000_000_000
    for bad_mat in (
        b_ok.context_ts_ns + day,
        b_ok.context_ts_ns.clone(),
        torch.full_like(b_ok.context_ts_ns, PADDING_TS_NS),
    ):
        b_bad = _make_ssl_batch(12, 16, device=dev, family="F5", seed=22)
        b_bad.b1_teacher_matured_ts_ns = bad_mat
        with pytest.raises(ValueError, match="B1_MATURITY_FIREWALL_VIOLATION"):
            runner.step(b_bad, check_fault=True)
        assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(eng, opt)) == (0, 0, 0, 0, 0, 0)
        runner.read_and_reset_fault_flag()

    b_seal = _make_ssl_batch(12, 16, device=dev, family="F5", seed=23)
    b_seal.context_ts_ns[0] = SEAL_CUTOFF_TS_NS
    with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS|Mode A"):
        runner.step(b_seal, check_fault=True)
    assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(eng, opt)) == (0, 0, 0, 0, 0, 0)
    runner.read_and_reset_fault_flag()


@settings(derandomize=True, database=None, deadline=None, max_examples=18)
@given(
    tau=st.sampled_from([0.0, 0.2, 0.4, 0.5, 0.9999, 1.0]),
    pair=st.sampled_from(
        [
            (-float(np.float32(3.0e38)), float(np.float32(3.0e38))),
            (-float(np.finfo(np.float32).max), float(np.finfo(np.float32).max)),
            (float(np.finfo(np.float32).max), -float(np.finfo(np.float32).max)),
        ]
    ),
)
def test_p1_5_kahan_ema_quarter_dyadic_flt_max_property(
    tau: float, pair: tuple[float, float]
) -> None:
    """P1-5: 0.25-scaled Kahan EMA never overflows at ``±FLT_MAX`` across all ``tau in [0, 1]``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    v0, v1 = pair
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=8, hidden_dim=8, latent_dim=8, num_horizons=1, seed=1
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    with torch.no_grad():
        for p in eng.jepa.target_encoder.parameters():
            p.fill_(v0)
        for p in eng.jepa.context_encoder.parameters():
            p.fill_(v1)
        eng.jepa.reset_ema_compensation_()
    ah, al = _split_f64_to_f32_pair(1.0 - tau)
    eng.jepa.update_ema_target_compensated_(alpha_hi=ah, alpha_lo=al)
    for p in eng.jepa.target_encoder.parameters():
        assert bool(torch.isfinite(p).all().item())
        if tau == 0.0:
            assert float(p.view(-1)[0].item()) == v1
        elif tau == 1.0:
            assert float(p.view(-1)[0].item()) == v0
    for lb in eng.jepa._get_ema_lo_buffers():
        assert bool(torch.isfinite(lb).all().item())
        if tau in (0.0, 1.0):
            assert float(lb.view(-1)[0].item()) == 0.0


@pytest.mark.parametrize(
    ("p_tgt", "p_ctx"),
    [
        ((0.0, 0.0), (3.0, 4.0)),
        ((3.0, 4.0), (0.0, 0.0)),
        ((1.0, 0.0), (-1.0, 0.0)),
        ((1e-40, 0.0), (3.0, 4.0)),
    ],
)
@pytest.mark.parametrize("tau", [0.0, 0.5, 0.99])
def test_p1_6_f2_polar_so2_ema_zero_sync_parity(
    p_tgt: tuple[float, float], p_ctx: tuple[float, float], tau: float
) -> None:
    """P1-6: F2 polar SO(2) EMA tensor path (``momentum_f64=None``) matches eager ``<= 1e-7``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    cfg = PretrainWorldModelConfig(
        family_id="F2", input_dim=4, hidden_dim=4, latent_dim=4, num_horizons=1, seed=3
    )
    ea = PretrainWorldModelEngine(cfg).to(dev)
    eb = PretrainWorldModelEngine(cfg).to(dev)
    with torch.no_grad():
        for pa, pb in zip(ea.parameters(), eb.parameters(), strict=True):
            pb.copy_(pa)
        t_vec = torch.tensor(p_tgt, dtype=torch.float32, device=dev)
        c_vec = torch.tensor(p_ctx, dtype=torch.float32, device=dev)
        for eng_i in (ea, eb):
            for p in eng_i.jepa.target_encoder.parameters():
                if p.numel() >= 2 and p.shape[-1] % 2 == 0:
                    p.view(-1, 2)[:] = t_vec
            for p in eng_i.jepa.context_encoder.parameters():
                if p.numel() >= 2 and p.shape[-1] % 2 == 0:
                    p.view(-1, 2)[:] = c_vec
        ah, al = _split_f64_to_f32_pair(1.0 - tau)
        ea.jepa.update_ema_target_compensated_(alpha_hi=ah, alpha_lo=al, momentum_f64=tau)
        eb.jepa.update_ema_target_compensated_(
            alpha_hi=torch.tensor(ah, dtype=torch.float32, device=dev),
            alpha_lo=torch.tensor(al, dtype=torch.float32, device=dev),
            momentum_f64=None,
        )
        max_diff = max(
            float((pa - pb).abs().max().item())
            for pa, pb in zip(
                ea.jepa.target_encoder.parameters(),
                eb.jepa.target_encoder.parameters(),
                strict=True,
            )
        )
        assert max_diff <= 1e-7


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p1_7_nan_times_zero_elimination_sigreg_so2_and_mae_2d_pw() -> None:
    """P1-7: Double-where prevents ``NaN * 0.0`` & single-asset ``1e38`` ``cos(inf)`` bleed."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    z_base = torch.tensor(
        [
            [0.1, -0.2, 0.3, 0.4],
            [-0.4, 0.5, -0.1, 0.2],
            [0.2, 0.1, -0.3, -0.5],
            [1e38, -1e38, 1e38, 1e38],
        ],
        dtype=torch.float32,
        device=dev,
    )
    fm8 = torch.tensor([17, 17, 17, 52], dtype=torch.int64, device=dev)
    act = torch.ones((4,), dtype=torch.bool, device=dev)
    for zs in (False, True):
        z_in = z_base.clone().requires_grad_(True)
        lv = sigreg_epps_pulley_loss_v2(
            z_in, fm8_partition_ids=fm8, active_mask=act, num_slices=16, seed=7, zero_sync=zs
        )
        lv.backward()
        assert bool(torch.isfinite(lv).item())
        assert z_in.grad is not None and bool(torch.isfinite(z_in.grad).all().item())
        assert float(z_in.grad[3].abs().max().item()) == 0.0

    z_n1 = torch.tensor(
        [[float("nan"), 1.0, 2.0, 3.0]], dtype=torch.float32, device=dev
    ).requires_grad_(True)
    lv1 = sigreg_epps_pulley_loss_v2(
        z_n1,
        fm8_partition_ids=torch.tensor([17], dtype=torch.int64, device=dev),
        active_mask=torch.tensor([False], dtype=torch.bool, device=dev),
        num_slices=8,
        seed=7,
        zero_sync=True,
    )
    lv1.backward()
    assert bool(torch.isfinite(lv1).item())
    assert z_n1.grad is not None and bool(torch.isfinite(z_n1.grad).all().item())

    z_so2 = torch.tensor(
        [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [float("nan"), float("nan"), 1.0, 0.0]],
        dtype=torch.float32,
        device=dev,
    ).requires_grad_(True)
    ls = so2_circular_dispersion_loss_fp64(
        z_so2, active_mask=torch.tensor([True, True, False], device=dev), zero_sync=True
    )
    ls.backward()
    assert bool(torch.isfinite(ls).item())
    assert z_so2.grad is not None and bool(torch.isfinite(z_so2.grad).all().item())
    assert float(z_so2.grad[2].abs().max().item()) == 0.0

    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.5,
        seed=41,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b = _make_ssl_batch(12, 16, device=dev, family="F1", seed=41)
    pw_2d = torch.ones((12, 16), dtype=torch.float32, device=dev)
    pw_2d[0, 0] = float("nan")
    b.purifier_pit_weights = pw_2d
    b.context_era_tags[0, 0] = ERA_ABSENT
    b.target_era_tags[0, 0] = ERA_ABSENT
    l_pw, _, _, _ = eng.forward_zero_sync(b, step=0, validate_knobs=True)
    l_pw.backward()
    assert bool(torch.isfinite(l_pw).item())
    assert all(
        bool(torch.isfinite(p.grad).all().item()) for p in eng.parameters() if p.grad is not None
    )


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p1_8_zero_cuda_host_syncs_eager_standalone_cold_graph_and_nan_safe() -> None:
    """P1-8: 0 CUDA sync warnings across eager, standalone losses, cold CUDAGraph & NaN backward."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    for fam, use_sig in (
        ("F1", False),
        ("F1", True),
        ("F2", False),
        ("F2", True),
        ("F3", False),
        ("F4", False),
        ("F5", False),
    ):
        cfg = PretrainWorldModelConfig(
            family_id=fam,
            input_dim=16,
            hidden_dim=16,
            latent_dim=16,
            num_horizons=1 if fam == "F5" else 2,
            seed=55,
            use_sigreg_v2=use_sig,
            sigreg_num_slices=16,
            f2_use_so2_circular_vicreg=(fam == "F2"),
        )
        eng = PretrainWorldModelEngine(cfg).to(dev)
        opt = torch.optim.AdamW(
            [p for p in eng.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
        )
        b = _make_ssl_batch(12, 16, device=dev, family=fam, seed=55)
        eng.train_step_zero_sync(b, opt, step=0, total_steps=10, base_lr=1e-3, validate_knobs=False)
        n_sync = _count_cuda_syncs(
            dev,
            lambda e=eng, o=opt, bb=b: e.train_step_zero_sync(
                bb, o, step=1, total_steps=10, base_lr=1e-3, validate_knobs=False
            ),
        )
        assert n_sync == 0, f"{fam} sig={use_sig} incurred {n_sync} syncs"

    fm8 = torch.tensor([17, 35, 52] * 4, dtype=torch.int64, device=dev)
    act = torch.ones((12,), dtype=torch.bool, device=dev)
    z1 = torch.randn((12, 16), device=dev, requires_grad=True)
    sigreg_epps_pulley_loss_v2(
        z1, fm8_partition_ids=fm8, active_mask=act, num_slices=16, seed=7, zero_sync=True
    ).backward()
    z1.grad = None
    assert (
        _count_cuda_syncs(
            dev,
            lambda: sigreg_epps_pulley_loss_v2(
                z1, fm8_partition_ids=fm8, active_mask=act, num_slices=16, seed=7, zero_sync=True
            ).backward(),
        )
        == 0
    )

    z2 = torch.randn((12, 16), device=dev, requires_grad=True)
    so2_circular_dispersion_loss_fp64(z2, active_mask=act, zero_sync=True).backward()
    z2.grad = None
    assert (
        _count_cuda_syncs(
            dev,
            lambda: so2_circular_dispersion_loss_fp64(
                z2, active_mask=act, zero_sync=True
            ).backward(),
        )
        == 0
    )

    # Cold CUDAGraph capture without pre-populated _FM8_LUT_CACHE
    _FM8_LUT_CACHE.clear()
    zc1 = torch.randn((12, 16), device=dev, requires_grad=True)
    zc2 = torch.randn((12, 16), device=dev, requires_grad=True)
    g_cold = torch.cuda.CUDAGraph()
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        with torch.cuda.graph(g_cold):
            oc1 = sigreg_epps_pulley_loss_v2(
                zc1, fm8_partition_ids=fm8, active_mask=act, num_slices=16, seed=7, zero_sync=True
            )
            oc2 = so2_circular_dispersion_loss_fp64(zc2, active_mask=act, zero_sync=True)
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    g_cold.replay()
    torch.cuda.synchronize(dev)
    assert bool(torch.isfinite(oc1).item()) and bool(torch.isfinite(oc2).item())

    # Eager F2+SIGReg NaN does not raise in C++ autograd thread; flags & rolls back bit-exact
    cfg2 = PretrainWorldModelConfig(
        family_id="F2",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        seed=56,
        use_sigreg_v2=True,
        sigreg_num_slices=16,
        f2_use_so2_circular_vicreg=True,
    )
    e2 = PretrainWorldModelEngine(cfg2).to(dev)
    o2 = torch.optim.AdamW(
        [p for p in e2.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
    )
    b_ok = _make_ssl_batch(12, 16, device=dev, family="F2", seed=56)
    e2.train_step_zero_sync(b_ok, o2, step=0, total_steps=10, base_lr=1e-3, validate_knobs=False)
    s2 = _snapshot_engine_and_opt(e2, o2)
    b_nan = _make_ssl_batch(12, 16, device=dev, family="F2", seed=57)
    b_nan.context_features[1, 2] = float("nan")
    ff = torch.zeros((), dtype=torch.int32, device=dev)
    e2.train_step_zero_sync(
        b_nan, o2, step=1, total_steps=10, base_lr=1e-3, fault_flag_i32=ff, validate_knobs=False
    )
    assert int(ff.item()) != 0
    assert _diff_engine_and_opt(s2, _snapshot_engine_and_opt(e2, o2)) == (0, 0, 0, 0, 0, 0)


def test_p2_1_p2_2_p2_6_loader_empty_parquet_dup_ts_and_w2_glob(tmp_path: Path) -> None:
    """P2-1/P2-2/P2-6: 0-row era Parquet, dup-ts max/all close-window, & ``w2_`` glob filter."""
    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    empty_pq = tmp_path / "empty.parquet"
    pq.write_table(
        pyarrow.table(
            {
                "avail_ts_ns": pyarrow.array([], type=pyarrow.int64()),
                "f1": pyarrow.array([], type=pyarrow.float64()),
                "f1__era_i8": pyarrow.array([], type=pyarrow.int8()),
            }
        ),
        empty_pq,
    )
    anchor = np.array([1_600_000_000_000_000_000, 1_600_086_400_000_000_000], dtype=np.int64)
    vals_e, era_e, cols_e, n_san = _read_bijective_era_table(
        pq, empty_pq, anchor, prefix="emp", seen_names=set(), sanitize_known_inactive_finite=False
    )
    assert vals_e.shape == (2, 1) and bool((vals_e == 0.0).all())
    assert bool((era_e == ERA_ABSENT).all()) and cols_e == ["f1"] and n_san == 0

    src_ts = np.array([100, 100], dtype=np.int64)
    cols_f64 = [np.array([1.0, 2.0], dtype=np.float64)]
    cw_ts = np.array([0, 200], dtype=np.int64)
    _, e_inv = _align_numeric_table_causal(
        src_ts,
        cols_f64,
        np.array([100, 250], dtype=np.int64),
        col_names=["mean_vwap_rel_close"],
        src_label="dup_test",
        close_window_ts=cw_ts,
        close_window_valid=np.array([True, False], dtype=bool),
    )
    assert e_inv[:, 0].tolist() == [-1, -1]
    _, e_max = _align_numeric_table_causal(
        src_ts,
        cols_f64,
        np.array([100, 250], dtype=np.int64),
        col_names=["mean_vwap_rel_close"],
        src_label="dup_test",
        close_window_ts=cw_ts,
        close_window_valid=np.array([True, True], dtype=bool),
    )
    assert e_max[:, 0].tolist() == [-1, 0]

    w1d = tmp_path / "encyclopedia_overlays" / "modeA_pre2024"
    w2d = tmp_path / "wave2_overlays" / "modeA_pre2024"
    w1d.mkdir(parents=True)
    w2d.mkdir(parents=True)
    for dst, col in (
        (w1d / "fm8_market_breadth_physics_encyclopedia_US.parquet", "fa"),
        (w2d / "w2_ok_US.parquet", "w2_feat"),
        (w2d / "not_wave2.parquet", "skip_feat"),
    ):
        pq.write_table(
            pyarrow.table(
                {
                    "avail_ts_ns": pyarrow.array([100], type=pyarrow.int64()),
                    col: pyarrow.array([1.0], type=pyarrow.float64()),
                    f"{col}__era_i8": pyarrow.array([1], type=pyarrow.int8()),
                }
            ),
            dst,
        )
    bnd = load_sealed_multimodal_ssl_channels(
        tmp_path,
        market="US",
        include_wave2_overlays=True,
        include_intraday_1m=False,
        include_high_density=False,
    )
    assert any("w2_feat" in c for c in bnd.overlay_feature_names)
    assert not any("skip_feat" in c for c in bnd.overlay_feature_names)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p2_3_f4_collapsed_router_entropy_hinge_parity() -> None:
    """P2-3: Collapsed F4 router matches ``router_entropy_kl_loss_fp64`` hinge to ``< 1e-5``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F4",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=61,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    assert eng.f4_contractive_core is not None
    with torch.no_grad():
        eng.f4_contractive_core.weight.zero_()
        for nm, p in eng.named_parameters():
            if "router" in nm and p.ndim == 1:
                p.zero_()
                p[0] = 20.0
    b = _make_ssl_batch(12, 16, device=dev, family="F4", seed=61)
    o_ref = eng.forward(b)
    l_zs, _, _, _ = eng.forward_zero_sync(b, step=0, validate_knobs=True)
    assert abs(float(o_ref.total_loss.item()) - float(l_zs.item())) <= 1e-5


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p2_4_zero_sync_k3_fe2_gap_isolation_neg_pw_and_f2_pw_parity() -> None:
    """P2-4: K3 CRPS+FZ0, gap-padded FE-2 isolation, negative ``pw`` rollback & F2 ``pw``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")

    # K3 CRPS+FZ0 parity & 0 syncs
    cfg5k = PretrainWorldModelConfig(
        family_id="F5",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=1,
        mae_mask_ratio=0.0,
        seed=62,
        use_k3_crps_on_cuda=True,
        f5_fz0_weight=0.5,
    )
    e5k = PretrainWorldModelEngine(cfg5k).to(dev)
    b5k = _make_ssl_batch(12, 16, device=dev, family="F5", seed=62)
    b5k.b1_teacher_oof_pred = None
    b5k.b1_teacher_matured_ts_ns = None
    b5k.b1_teacher_era_tags = None
    assert (
        abs(
            float(e5k.forward(b5k).total_loss.item())
            - float(e5k.forward_zero_sync(b5k, step=0, validate_knobs=True)[0].item())
        )
        <= 1e-4
    )
    assert (
        _count_cuda_syncs(
            dev, lambda: e5k.forward_zero_sync(b5k, step=0, validate_knobs=False)[0].backward()
        )
        == 0
    )

    # FE-2 gap-padded isolation: contiguous, interleaved, & 1-row partition + 0 syncs + CUDAGraph
    cfg1f = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=63,
        use_fe2_revin_on_cuda=True,
        fe2_revin_window=4,
    )
    e1f = PretrainWorldModelEngine(cfg1f).to(dev)
    for parts in (
        [17] * 4 + [35] * 4 + [52] * 4,
        [17, 35, 52] * 4,
        [17] * 4 + [35] * 4 + [52],
    ):
        ba = _make_ssl_batch(len(parts), 16, device=dev, family="F1", seed=63)
        bb = _make_ssl_batch(len(parts), 16, device=dev, family="F1", seed=63)
        ba.fm8_partition_ids = torch.tensor(parts, dtype=torch.int64, device=dev)
        bb.fm8_partition_ids = torch.tensor(parts, dtype=torch.int64, device=dev)
        ba.context_features.requires_grad_(True)
        bb.context_features.requires_grad_(True)
        o_r = e1f.forward(ba)
        g_r = torch.autograd.grad(o_r.total_loss, ba.context_features)[0]
        l_z, _, _, _ = e1f.forward_zero_sync(bb, step=0, validate_knobs=True)
        g_z = torch.autograd.grad(l_z, bb.context_features)[0]
        assert abs(float(o_r.total_loss.item()) - float(l_z.item())) <= 1e-4
        assert float((g_r - g_z).abs().max().item()) <= 1e-4
    bi = _make_ssl_batch(12, 16, device=dev, family="F1", seed=63)
    assert (
        _count_cuda_syncs(
            dev, lambda: e1f.forward_zero_sync(bi, step=0, validate_knobs=False)[0].backward()
        )
        == 0
    )
    e1f_cg = PretrainWorldModelEngine(cfg1f).to(dev)
    r_cg = PretrainCUDAGraphRunner(
        e1f_cg, bi, total_steps=10, base_lr=1e-4, warmup_iters=2, restore_initial_state=True
    )
    res_cg = r_cg.step(_make_ssl_batch(12, 16, device=dev, family="F1", seed=64), check_fault=True)
    assert math.isfinite(float(res_cg.total_loss.item()))

    # Negative purifier_pit_weights fails closed with rollback
    cfg5 = PretrainWorldModelConfig(
        family_id="F5", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=1, seed=21
    )
    eng_n = PretrainWorldModelEngine(cfg5).to(dev)
    opt_n = torch.optim.AdamW(
        [p for p in eng_n.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
    )
    b_pos = _make_ssl_batch(12, 16, device=dev, family="F5", seed=64)
    b_pos.purifier_pit_weights = torch.ones((12, 16), dtype=torch.float32, device=dev)
    run_n = PretrainCUDAGraphRunner(
        eng_n, b_pos, optimizer=opt_n, total_steps=10, base_lr=1e-3, warmup_iters=2
    )
    run_n.step(b_pos, check_fault=True)
    sn0 = _snapshot_engine_and_opt(eng_n, opt_n)
    b_neg = _make_ssl_batch(12, 16, device=dev, family="F5", seed=64)
    b_neg.purifier_pit_weights = torch.ones((12, 16), dtype=torch.float32, device=dev)
    b_neg.purifier_pit_weights[0, 1] = -0.25
    with pytest.raises(ValueError, match="purifier_pit_weights"):
        run_n.step(b_neg, check_fault=True)
    assert _diff_engine_and_opt(sn0, _snapshot_engine_and_opt(eng_n, opt_n)) == (0, 0, 0, 0, 0, 0)

    # F2 2D purifier_pit_weights parity forward() vs forward_zero_sync()
    cfg2 = PretrainWorldModelConfig(
        family_id="F2",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=65,
        f2_use_so2_circular_vicreg=True,
    )
    e2 = PretrainWorldModelEngine(cfg2).to(dev)
    b2 = _make_ssl_batch(12, 16, device=dev, family="F2", seed=65)
    b2.purifier_pit_weights = torch.linspace(0.2, 2.0, 12 * 16, device=dev).view(12, 16)
    assert (
        abs(
            float(e2.forward(b2).total_loss.item())
            - float(e2.forward_zero_sync(b2, step=0, validate_knobs=True)[0].item())
        )
        <= 1e-4
    )


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p2_5_sigreg_v2_cudagraph_fixed_vs_fresh_and_seed_sensitivity() -> None:
    """P2-5: ``fresh_per_step=False`` is constant across replays; ``True`` varies; seed honored."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    fm8 = torch.tensor([17, 35, 52] * 4, dtype=torch.int64, device=dev)
    act = torch.ones((12,), dtype=torch.bool, device=dev)
    z = torch.randn((12, 16), device=dev)
    sc = torch.zeros((), dtype=torch.int64, device=dev)
    g_fix, g_fr = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        with torch.cuda.graph(g_fix):
            o_fix = sigreg_epps_pulley_loss_v2(
                z,
                fm8_partition_ids=fm8,
                active_mask=act,
                num_slices=32,
                seed=101,
                fresh_per_step=False,
                zero_sync=True,
                step_counter_i64=sc,
            )
        with torch.cuda.graph(g_fr):
            o_fr = sigreg_epps_pulley_loss_v2(
                z,
                fm8_partition_ids=fm8,
                active_mask=act,
                num_slices=32,
                seed=101,
                fresh_per_step=True,
                zero_sync=True,
                step_counter_i64=sc,
            )
            sc.add_(1)
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    g_fix.replay()
    vf1 = float(o_fix.item())
    g_fix.replay()
    vf2 = float(o_fix.item())
    assert vf1 == vf2
    g_fr.replay()
    vr1 = float(o_fr.item())
    g_fr.replay()
    vr2 = float(o_fr.item())
    assert vr1 != vr2

    va = float(
        sigreg_epps_pulley_loss_v2(
            z,
            fm8_partition_ids=fm8,
            active_mask=act,
            num_slices=32,
            seed=101,
            fresh_per_step=False,
            zero_sync=True,
        ).item()
    )
    vb = float(
        sigreg_epps_pulley_loss_v2(
            z,
            fm8_partition_ids=fm8,
            active_mask=act,
            num_slices=32,
            seed=202,
            fresh_per_step=False,
            zero_sync=True,
        ).item()
    )
    assert va != vb
    with pytest.raises(ValueError, match="bit_length="):
        sigreg_epps_pulley_loss_v2(
            z, fm8_partition_ids=fm8, active_mask=act, num_slices=16, seed=10**5000, zero_sync=True
        )


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p2_6_strict_bool_int_and_caller_optimizer_state_restore() -> None:
    """P2-6: Strict bool/int checks & caller optimizer restore on ``restore_initial_state``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=41
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    opt = torch.optim.AdamW(
        [p for p in eng.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
    )
    b = _make_ssl_batch(12, 16, device=dev, family="F1", seed=66)
    res0 = eng.train_step_zero_sync(
        b, opt, step=0, total_steps=10, base_lr=1e-3, validate_knobs=False
    )
    assert not res0.total_loss.requires_grad
    snap0 = _snapshot_engine_and_opt(eng, opt)

    runner = PretrainCUDAGraphRunner(
        eng,
        b,
        optimizer=opt,
        total_steps=10,
        base_lr=1e-3,
        warmup_iters=3,
        restore_initial_state=True,
    )
    assert _diff_engine_and_opt(snap0, _snapshot_engine_and_opt(eng, opt)) == (0, 0, 0, 0, 0, 0)

    with pytest.raises(TypeError, match="bool"):
        runner.step(b, validate_knobs=0)  # type: ignore[arg-type]
    b_bad_h = _make_ssl_batch(12, 16, device=dev, family="F1", seed=66)
    b_bad_h.horizon_slot = True  # type: ignore[assignment]
    with pytest.raises(TypeError, match="(?i)int|bool"):
        runner.copy_batch_into_static_(b_bad_h)


# ---------------------------------------------------------------------------
# 9. Pass-3 Audit Closure Tests (#2729/#2731: 3 P1 + 4 P2 = 7 defects)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@pytest.mark.parametrize("shared", [False, True], ids=["separate_lr", "shared_lr"])
def test_p1_b_train_step_zero_sync_nonfinite_and_negative_lr_tensor_rollback(
    shared: bool,
) -> None:
    """P1-B: Non-finite or negative ``lr_tensor`` flags fault, incurs 0 syncs, & rolls back."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=11
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    lr_t = torch.tensor(1e-3, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(
        [p for p in eng.parameters() if p.requires_grad],
        lr=(lr_t if shared else lr_t.clone()),
        capturable=True,
        fused=True,
    )
    b = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
    eng.train_step_zero_sync(b, opt, lr_tensor=lr_t, validate_knobs=False)
    snap0 = _snapshot_engine_and_opt(eng, opt)

    for bad_lr, exp_bit in (
        (float("nan"), 1),
        (float("inf"), 1),
        (float("-inf"), 1),
        (-1.0, 16),
    ):
        lr_bad = lr_t if shared else torch.tensor(bad_lr, dtype=torch.float32, device=dev)
        if shared:
            lr_bad.fill_(bad_lr)
        ff = torch.zeros((), dtype=torch.int32, device=dev)
        n_sync = _count_cuda_syncs(
            dev,
            lambda lb=lr_bad, f=ff: eng.train_step_zero_sync(
                b, opt, lr_tensor=lb, fault_flag_i32=f, validate_knobs=False
            ),
        )
        assert n_sync == 0
        assert (int(ff.item()) & exp_bit) != 0
        assert _diff_engine_and_opt(snap0, _snapshot_engine_and_opt(eng, opt)) == (0, 0, 0, 0, 0, 0)
        if shared:
            if math.isnan(bad_lr):
                assert math.isnan(float(lr_bad.item()))
            else:
                assert float(lr_bad.item()) == bad_lr


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p1_c_timestamp_firewalls_non_tensor_causality_padding_and_obs_maturity() -> None:
    """P1-C: Non-Tensor seal, ``target<=ctx``, active ``PADDING_TS_NS``, F3 LOO, & obs maturity."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg1 = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=17
    )
    eng1 = PretrainWorldModelEngine(cfg1).to(dev)
    b_np_seal = _make_ssl_batch(12, 16, device=dev, family="F1", seed=17)
    b_np_seal.context_ts_ns = np.full((12,), SEAL_CUTOFF_TS_NS, dtype=np.int64)
    with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
        eng1.forward_zero_sync(b_np_seal)

    eng_cg = PretrainWorldModelEngine(cfg1).to(dev)
    opt_cg = torch.optim.AdamW(
        [p for p in eng_cg.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
    )
    b_ok = _make_ssl_batch(12, 16, device=dev, family="F1", seed=17)
    runner = PretrainCUDAGraphRunner(
        eng_cg,
        b_ok,
        optimizer=opt_cg,
        total_steps=20,
        base_lr=1e-3,
        warmup_iters=2,
        restore_initial_state=True,
    )
    assert _count_cuda_syncs(dev, lambda: runner.step(b_ok, check_fault=False)) == 0
    assert runner.read_and_reset_fault_flag() == 0
    s0 = _snapshot_engine_and_opt(eng_cg, opt_cg)

    for delta_ns in (-1, 0):
        b_tc = _make_ssl_batch(12, 16, device=dev, family="F1", seed=18)
        b_tc.target_ts_ns = b_tc.context_ts_ns + delta_ns
        with pytest.raises(ValueError, match="TEMPORAL_CAUSALITY_VIOLATION"):
            runner.step(b_tc, check_fault=True)
        assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(eng_cg, opt_cg)) == (
            0,
            0,
            0,
            0,
            0,
            0,
        )
        runner.read_and_reset_fault_flag()

    b_pad = _make_ssl_batch(12, 16, device=dev, family="F1", seed=19)
    b_pad.context_ts_ns[0] = PADDING_TS_NS
    with pytest.raises(ValueError, match="PADDING_TS_NS"):
        runner.step(b_pad, check_fault=True)
    assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(eng_cg, opt_cg)) == (0, 0, 0, 0, 0, 0)
    runner.read_and_reset_fault_flag()

    b_om = _make_ssl_batch(12, 16, device=dev, family="F1", seed=20)
    assert b_om.target_obs_ts_ns is not None and b_om.batch_max_train_ts_ns is not None
    b_om.target_obs_ts_ns[0] = int(b_om.batch_max_train_ts_ns) + 1
    with pytest.raises(ValueError, match="OBSERVABLE_MATURITY_VIOLATION"):
        runner.step(b_om, check_fault=True)
    assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(eng_cg, opt_cg)) == (0, 0, 0, 0, 0, 0)
    runner.read_and_reset_fault_flag()

    b_dyn = _make_ssl_batch(12, 16, device=dev, family="F1", seed=21)
    b_dyn.batch_max_train_ts_ns = int(b_dyn.context_ts_ns[0].item())
    with pytest.raises(ValueError, match="MATURITY_VIOLATION"):
        runner.step(b_dyn, check_fault=True)
    assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(eng_cg, opt_cg)) == (0, 0, 0, 0, 0, 0)
    runner.read_and_reset_fault_flag()

    # F3 active PADDING_TS_NS rows never pool together into one LOO centroid
    cfg3 = PretrainWorldModelConfig(
        family_id="F3",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=33,
    )
    eng3 = PretrainWorldModelEngine(cfg3).to(dev)
    b3 = _make_ssl_batch(6, 16, device=dev, family="F3", seed=33)
    b3.fm8_partition_ids = torch.full((6,), 17, dtype=torch.int64, device=dev)
    b3.context_ts_ns = torch.full((6,), PADDING_TS_NS, dtype=torch.int64, device=dev)
    ff3 = torch.zeros((), dtype=torch.int32, device=dev)
    l3, _, _, _ = eng3.forward_zero_sync(b3, fault_flag_i32=ff3)
    assert (int(ff3.item()) & 32) != 0 and float(l3.item()) == 0.0


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p2_a_eager_default_adamw_capturable_false_cpu_step_rollback() -> None:
    """P2-A: Default eager ``AdamW(capturable=False)`` restores CPU ``step`` on fault."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=11
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    opt = torch.optim.AdamW([p for p in eng.parameters() if p.requires_grad], lr=1e-3)
    b_ok = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
    eng.train_step_zero_sync(b_ok, opt, step=0, total_steps=10, base_lr=1e-3, validate_knobs=False)
    s0 = _snapshot_engine_and_opt(eng, opt)

    b_nan = _make_ssl_batch(12, 16, device=dev, family="F1", seed=12)
    b_nan.context_features[0, 0] = float("nan")
    ff = torch.zeros((), dtype=torch.int32, device=dev)
    eng.train_step_zero_sync(
        b_nan, opt, step=1, total_steps=10, base_lr=1e-3, fault_flag_i32=ff, validate_knobs=False
    )
    assert int(ff.item()) != 0
    assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(eng, opt)) == (0, 0, 0, 0, 0, 0)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p2_b_fe2_revin_row_valid_mask_false_parity() -> None:
    """P2-B: FE-2 ``raw_cnt`` ignores ``row_valid_mask=False`` so ``forward`` == zero-sync."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=63,
        use_fe2_revin_on_cuda=True,
        fe2_revin_window=4,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b = _make_ssl_batch(5, 16, device=dev, family="F1", seed=63)
    b.fm8_partition_ids = torch.tensor([17, 17, 35, 35, 35], dtype=torch.int64, device=dev)
    b.row_valid_mask = torch.tensor([True, False, True, True, True], dtype=torch.bool, device=dev)
    lf = float(eng.forward(b).total_loss.item())
    lz = float(eng.forward_zero_sync(b, step=0, validate_knobs=True)[0].item())
    assert abs(lf - lz) <= 1e-5


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p2_c_cold_cache_standalone_sigreg_v2_zero_cuda_syncs() -> None:
    """P2-C: Cold-cache standalone ``sigreg_epps_pulley_loss_v2(..., zero_sync=True)`` = 0 syncs."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    z = torch.randn((12, 16), device=dev, requires_grad=True)
    fm8 = torch.tensor([17, 35, 52] * 4, dtype=torch.int64, device=dev)
    act = torch.ones((12,), dtype=torch.bool, device=dev)
    sigreg_epps_pulley_loss_v2(
        z, fm8_partition_ids=fm8, active_mask=act, num_slices=16, seed=7, zero_sync=True
    ).backward()
    z.grad = None
    _FM8_LUT_CACHE.clear()
    n_sync = _count_cuda_syncs(
        dev,
        lambda: sigreg_epps_pulley_loss_v2(
            z, fm8_partition_ids=fm8, active_mask=act, num_slices=16, seed=7, zero_sync=True
        ).backward(),
    )
    assert n_sync == 0


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    tau=st.sampled_from([2.9e-8, 1e-8, 1e-10, 1e-12]),
    use_tensor=st.booleans(),
    pred_inn=st.booleans(),
)
def test_p2_d_all_zero_pit_weights_parity_and_tiny_tau_two_stage_kahan_ema(
    tau: float, use_tensor: bool, pred_inn: bool
) -> None:
    """P2-D: All-zero ``purifier_pit_weights`` parity w/ ``log_vars=0.7`` & tiny-``tau`` Kahan."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0" if HAS_CUDA else "cpu")
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=71,
        predict_innovation_residual=pred_inn,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    with torch.no_grad():
        eng.balancer.log_vars.fill_(0.7)
    b = _make_ssl_batch(12, 16, device=dev, family="F1", seed=71)
    b.purifier_pit_weights = torch.zeros((12,), dtype=torch.float32, device=dev)
    lf = float(eng.forward(b).total_loss.item())
    lz = float(eng.forward_zero_sync(b, step=0, validate_knobs=True)[0].item())
    assert abs(lf - lz) <= 1e-4

    with torch.no_grad():
        for p in eng.jepa.target_encoder.parameters():
            p.fill_(1.0)
        for p in eng.jepa.context_encoder.parameters():
            p.fill_(2.0)
        eng.jepa.reset_ema_compensation_()
    ah, al = _split_f64_to_f32_pair(1.0 - tau)
    ah_arg: float | torch.Tensor = (
        torch.tensor(ah, dtype=torch.float32, device=dev) if use_tensor else ah
    )
    al_arg: float | torch.Tensor = (
        torch.tensor(al, dtype=torch.float32, device=dev) if use_tensor else al
    )
    eng.jepa.update_ema_target_compensated_(alpha_hi=ah_arg, alpha_lo=al_arg)
    hi_got = float(next(eng.jepa.target_encoder.parameters()).view(-1)[0].item())
    lo_got = float(eng.jepa._get_ema_lo_buffers()[0].view(-1)[0].item())
    expected = tau * 1.0 + (1.0 - tau) * 2.0
    assert abs((hi_got + lo_got) - expected) <= 1e-13


# ---------------------------------------------------------------------------
# 10. Pass-4 Audit Closure Tests (#2744/#2746: 2 P1 + 5 P2 = 7 defects)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p4_p1_1_nat_pre1926_none_ts_and_disabled_seal_firewalls() -> None:
    """Pass-4 P1-1: ``INT64_MIN`` (NaT), pre-1926, ``None`` ts, F3/F5 NaT, & ``enabled=False``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    day = 86_400_000_000_000
    cfg1 = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=11
    )
    e1 = PretrainWorldModelEngine(cfg1).to(dev)
    o1 = torch.optim.AdamW(
        [p for p in e1.parameters() if p.requires_grad], lr=1e-3, capturable=True, fused=True
    )
    b0 = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
    runner = PretrainCUDAGraphRunner(
        e1,
        b0,
        optimizer=o1,
        total_steps=10,
        base_lr=1e-3,
        warmup_iters=2,
        restore_initial_state=True,
    )
    runner.step(b0, check_fault=True)
    s0 = _snapshot_engine_and_opt(e1, o1)

    # INT64_MIN (NaT) & pre-1926 on CUDA Tensor fail closed with bit-exact rollback
    b_nat = _make_ssl_batch(12, 16, device=dev, family="F1", seed=12)
    b_nat.context_ts_ns[0] = INT64_MIN
    with pytest.raises(ValueError, match="INT64_MIN"):
        runner.step(b_nat, check_fault=True)
    assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(e1, o1)) == (0, 0, 0, 0, 0, 0)
    runner.read_and_reset_fault_flag()

    b_pre = _make_ssl_batch(12, 16, device=dev, family="F1", seed=13)
    b_pre.context_ts_ns[0] = EARLIEST_VALID_TS_NS - day
    with pytest.raises(ValueError, match="pre-1926"):
        runner.step(b_pre, check_fault=True)
    assert _diff_engine_and_opt(s0, _snapshot_engine_and_opt(e1, o1)) == (0, 0, 0, 0, 0, 0)
    runner.read_and_reset_fault_flag()

    # F5 B1 INT64_MIN rejected on-device
    cfg5 = PretrainWorldModelConfig(
        family_id="F5", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=1, seed=11
    )
    e5 = PretrainWorldModelEngine(cfg5).to(dev)
    b5 = _make_ssl_batch(12, 16, device=dev, family="F5", seed=11)
    assert b5.b1_teacher_matured_ts_ns is not None
    b5.b1_teacher_matured_ts_ns[0] = INT64_MIN
    ff5 = torch.zeros((), dtype=torch.int32, device=dev)
    e5.forward_zero_sync(b5, fault_flag_i32=ff5)
    assert int(ff5.item()) != 0

    # F3 all-INT64_MIN rows never pool into one LOO centroid
    cfg3 = PretrainWorldModelConfig(
        family_id="F3",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=11,
    )
    e3 = PretrainWorldModelEngine(cfg3).to(dev)
    b3 = _make_ssl_batch(6, 16, device=dev, family="F3", seed=11)
    b3.fm8_partition_ids = torch.full((6,), 17, dtype=torch.int64, device=dev)
    b3.context_ts_ns = torch.full((6,), INT64_MIN, dtype=torch.int64, device=dev)
    ff3 = torch.zeros((), dtype=torch.int32, device=dev)
    l3, _, _, _ = e3.forward_zero_sync(b3, fault_flag_i32=ff3)
    assert int(ff3.item()) != 0 and float(l3.item()) == 0.0

    # None context_ts_ns / target_ts_ns rejected fail-closed
    for attr in ("context_ts_ns", "target_ts_ns"):
        bn = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
        setattr(bn, attr, None)
        with pytest.raises(ValueError, match="is required"):
            e1.forward_zero_sync(bn)

    # enabled=False still enforces Mode-A SEAL_CUTOFF_TS_NS
    cfg_dis = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        enabled=False,
        seed=11,
    )
    e_dis = PretrainWorldModelEngine(cfg_dis).to(dev)
    b_np = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
    b_np.context_ts_ns = np.full((12,), SEAL_CUTOFF_TS_NS, dtype=np.int64)
    with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
        e_dis.forward_zero_sync(b_np)
    b_t = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
    b_t.context_ts_ns[0] = SEAL_CUTOFF_TS_NS
    ff_dis = torch.zeros((), dtype=torch.int32, device=dev)
    e_dis.forward_zero_sync(b_t, fault_flag_i32=ff_dis)
    assert (int(ff_dis.item()) & 2) != 0


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p4_p1_2_non_tensor_era_absent_masks_coerced_across_all_heads() -> None:
    """Pass-4 P1-2: ``np.ndarray`` ``ERA_ABSENT (-1)`` masks never become all-active ``True``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg_mm = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        overlay_dim=8,
        intraday_1m_dim=4,
        seed=11,
    )
    e_mm = PretrainWorldModelEngine(cfg_mm).to(dev)
    b_mm = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11, with_mm=True)
    assert b_mm.observable_targets is not None and b_mm.overlay_features is not None
    assert b_mm.intraday_1m_targets is not None
    b_mm.observable_targets.fill_(float("nan"))
    b_mm.observable_era_tags = np.full((12, 6), ERA_ABSENT, dtype=np.int8)
    b_mm.overlay_features.fill_(999.0)
    b_mm.overlay_era_tags = np.full((12, 8), ERA_ABSENT, dtype=np.int8)
    b_mm.intraday_1m_targets.fill_(float("nan"))
    b_mm.intraday_1m_era_tags = np.full((12, 4), ERA_ABSENT, dtype=np.int8)
    lf = float(e_mm.forward(b_mm).total_loss.item())
    lz = float(e_mm.forward_zero_sync(b_mm)[0].item())
    assert math.isfinite(lz) and abs(lf - lz) <= 1e-4

    cfg5 = PretrainWorldModelConfig(
        family_id="F5",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=1,
        mae_mask_ratio=0.0,
        seed=11,
    )
    e5 = PretrainWorldModelEngine(cfg5).to(dev)
    b5 = _make_ssl_batch(12, 16, device=dev, family="F5", seed=11)
    assert b5.f5_quantile_targets is not None and b5.b1_teacher_oof_pred is not None
    b5.f5_quantile_targets.fill_(999.0)
    b5.f5_quantile_era_tags = np.full((12, 1), ERA_ABSENT, dtype=np.int8)
    b5.b1_teacher_oof_pred.fill_(999.0)
    b5.b1_teacher_era_tags = np.full((12, 1), ERA_ABSENT, dtype=np.int8)
    assert (
        abs(float(e5.forward(b5).total_loss.item()) - float(e5.forward_zero_sync(b5)[0].item()))
        <= 1e-4
    )


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
@given(
    case=st.sampled_from(
        [
            (2, (17, 17, 17, 17), (True, False, True, True)),
            (2, (17, 17, 17, 17, 17), (True, False, False, True, True)),
            (4, (17, 17, 17, 17, 17), (True, False, False, True, True)),
            (2, (17, 35, 17, 35, 17, 35), (True, True, False, True, True, False)),
        ]
    )
)
def test_p4_p2_1_fe2_interior_invalid_rows_routed_to_trash(
    case: tuple[int, tuple[int, ...], tuple[bool, ...]],
) -> None:
    """Pass-4 P2-1: Interior ``row_valid_mask=False`` rows never displace FE-2 causal windows."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    win, parts, rvm = case
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        use_fe2_revin_on_cuda=True,
        fe2_revin_window=win,
        seed=63,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b = _make_ssl_batch(len(parts), 16, device=dev, family="F1", seed=63)
    b.fm8_partition_ids = torch.tensor(parts, dtype=torch.int64, device=dev)
    b.row_valid_mask = torch.tensor(rvm, dtype=torch.bool, device=dev)
    lf = float(eng.forward(b).total_loss.item())
    lz = float(eng.forward_zero_sync(b, step=0, validate_knobs=True)[0].item())
    assert abs(lf - lz) <= 1e-5


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@pytest.mark.parametrize("pred_inn", [False, True])
def test_p4_p2_2_mae_fin_all_zero_pit_weights_parity(pred_inn: bool) -> None:
    """Pass-4 P2-2: ``mae_fin`` all-zero ``purifier_pit_weights`` matches zero-sync parity."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.5,
        predict_innovation_residual=pred_inn,
        seed=71,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    with torch.no_grad():
        eng.balancer.log_vars.fill_(0.7)
    b = _make_ssl_batch(12, 16, device=dev, family="F1", seed=71)
    b.purifier_pit_weights = torch.zeros((12,), dtype=torch.float32, device=dev)
    lf = float(eng.forward(b).total_loss.item())
    lz = float(eng.forward_zero_sync(b, step=0, validate_knobs=True)[0].item())
    assert abs(lf - lz) <= 1e-4


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p4_p2_3_aliased_lr_view_and_param_group_lr_rollback() -> None:
    """Pass-4 P2-3: Aliased ``lr_tensor`` view & separate ``param_groups['lr']`` both roll back."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=11
    )
    b = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)

    ea = PretrainWorldModelEngine(cfg).to(dev)
    base_lr_t = torch.tensor([1e-3], dtype=torch.float32, device=dev)
    opt_a = torch.optim.AdamW(
        [p for p in ea.parameters() if p.requires_grad],
        lr=base_lr_t.view(()),
        capturable=True,
        fused=True,
    )
    ea.train_step_zero_sync(b, opt_a, lr_tensor=base_lr_t, validate_knobs=False)
    sa0 = _snapshot_engine_and_opt(ea, opt_a)
    base_lr_t.fill_(float("nan"))
    ff_a = torch.zeros((), dtype=torch.int32, device=dev)
    assert (
        _count_cuda_syncs(
            dev,
            lambda: ea.train_step_zero_sync(
                b, opt_a, lr_tensor=base_lr_t, fault_flag_i32=ff_a, validate_knobs=False
            ),
        )
        == 0
    )
    assert (int(ff_a.item()) & 1) != 0 and bool(torch.isnan(base_lr_t).item())
    assert _diff_engine_and_opt(sa0, _snapshot_engine_and_opt(ea, opt_a)) == (0, 0, 0, 0, 0, 0)

    eb = PretrainWorldModelEngine(cfg).to(dev)
    opt_b = torch.optim.AdamW(
        [p for p in eb.parameters() if p.requires_grad],
        lr=torch.tensor(1e-3, dtype=torch.float32, device=dev),
        capturable=True,
        fused=True,
    )
    eb.train_step_zero_sync(
        b,
        opt_b,
        lr_tensor=torch.tensor(1e-3, dtype=torch.float32, device=dev),
        validate_knobs=False,
    )
    sb0 = _snapshot_engine_and_opt(eb, opt_b)
    ff_b = torch.zeros((), dtype=torch.int32, device=dev)
    eb.train_step_zero_sync(
        b,
        opt_b,
        lr_tensor=torch.tensor(float("nan"), dtype=torch.float32, device=dev),
        fault_flag_i32=ff_b,
        validate_knobs=False,
    )
    assert (int(ff_b.item()) & 1) != 0
    assert abs(float(opt_b.param_groups[0]["lr"].item()) - 1e-3) <= 1e-9
    assert _diff_engine_and_opt(sb0, _snapshot_engine_and_opt(eb, opt_b)) == (0, 0, 0, 0, 0, 0)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p4_p2_4_cudagraph_runner_accepts_padded_and_pre1926_templates() -> None:
    """Pass-4 P2-4: ``PretrainCUDAGraphRunner`` accepts legal padded & pre-1926 templates."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg1 = PretrainWorldModelConfig(
        family_id="F1", input_dim=16, hidden_dim=16, latent_dim=16, num_horizons=2, seed=11
    )
    b_pad = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
    b_pad.row_valid_mask = torch.tensor([False] + [True] * 11, dtype=torch.bool, device=dev)
    b_pad.fm8_partition_ids[0] = -1
    b_pad.context_ts_ns[0] = PADDING_TS_NS
    b_pad.target_ts_ns[0] = PADDING_TS_NS
    assert b_pad.target_obs_ts_ns is not None
    b_pad.target_obs_ts_ns[0] = PADDING_TS_NS
    r_pad = PretrainCUDAGraphRunner(
        PretrainWorldModelEngine(cfg1).to(dev), b_pad, total_steps=10, base_lr=1e-3, warmup_iters=2
    )
    r_pad.step(b_pad, check_fault=True)
    assert r_pad.read_and_reset_fault_flag() == 0

    cfg_pre = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        allow_pre_1926=True,
        seed=11,
    )
    day = 86_400_000_000_000
    ts_1900 = -2_208_988_800_000_000_000
    b_pre = _make_ssl_batch(12, 16, device=dev, family="F1", seed=11)
    b_pre.context_ts_ns = torch.full((12,), ts_1900, dtype=torch.int64, device=dev)
    b_pre.target_ts_ns = b_pre.context_ts_ns + day
    b_pre.target_obs_ts_ns = b_pre.context_ts_ns + day
    b_pre.batch_max_train_ts_ns = ts_1900 + day
    r_pre = PretrainCUDAGraphRunner(
        PretrainWorldModelEngine(cfg_pre).to(dev),
        b_pre,
        total_steps=10,
        base_lr=1e-3,
        warmup_iters=2,
    )
    r_pre.step(b_pre, check_fault=True)
    assert r_pre.read_and_reset_fault_flag() == 0


def test_p4_p2_5_virgin_subprocess_pure_new_api_ieee_accepted_and_tf32_rejected() -> None:
    """Pass-4 P2-5: Pure ``fp32_precision='ieee'`` passes; ``cudnn.allow_tf32=True`` fails."""
    code = "\n".join(
        [
            "import sys, torch",
            f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})",
            "import mars_titan.v15.tier_b.pretrain_world_model_curriculum as pm",
            "torch.backends.fp32_precision = 'ieee'",
            "pm.assert_strict_ieee_fp32_runtime()",
            "torch.backends.cudnn.allow_tf32 = True",
            "try:",
            "    pm.assert_strict_ieee_fp32_runtime()",
            "    raise SystemExit(2)",
            "except RuntimeError as exc:",
            "    assert 'tf32' in str(exc).lower(), str(exc)",
        ]
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


# ---------------------------------------------------------------------------
# 11. Pass-5 Audit Closure Tests (#2773/#2774: 2 P1 + 2 P2, 0 CUDA syncs)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p5_p1_1_unconditional_fp32_and_signed_int_metadata_validation() -> None:
    """Pass-5 P1-1: Unconditional host-only #1934 dtype/shape/device checks (0 CUDA syncs)."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F5",
        input_dim=8,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        overlay_dim=4,
        candle_image_dim=4,
        high_density_dim=4,
        intraday_1m_dim=4,
        nsf_dim=4,
        deg_dim=4,
        seed=51,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    opt = torch.optim.AdamW(eng.parameters(), lr=1e-3, capturable=True, fused=True)
    b_ok = _make_ssl_batch(8, 8, device=dev, family="F5", seed=51)
    t0 = int(b_ok.context_ts_ns[0].item())
    b_ok = dataclasses.replace(
        b_ok,
        f5_quantile_targets=torch.randn((8, 2), dtype=torch.float32, device=dev),
        f5_quantile_era_tags=torch.ones((8, 2), dtype=torch.int8, device=dev),
        b1_teacher_oof_pred=torch.randn((8, 2), dtype=torch.float32, device=dev),
        b1_teacher_era_tags=torch.ones((8, 2), dtype=torch.int8, device=dev),
        b1_teacher_matured_ts_ns=torch.full(
            (8,), t0 - 86_400_000_000_000, dtype=torch.int64, device=dev
        ),
        purifier_pit_weights=torch.ones((8,), dtype=torch.float32, device=dev),
        overlay_features=torch.randn((8, 4), dtype=torch.float32, device=dev),
        overlay_era_tags=torch.ones((8, 4), dtype=torch.int8, device=dev),
        candle_image_features=torch.randn((8, 4), dtype=torch.float32, device=dev),
        candle_image_era_tags=torch.ones((8, 4), dtype=torch.int8, device=dev),
        high_density_features=torch.randn((8, 4), dtype=torch.float32, device=dev),
        high_density_era_tags=torch.ones((8, 4), dtype=torch.int8, device=dev),
        intraday_1m_targets=torch.randn((8, 4), dtype=torch.float32, device=dev),
        intraday_1m_era_tags=torch.ones((8, 4), dtype=torch.int8, device=dev),
        nsf_surprise_features=torch.randn((8, 4), dtype=torch.float32, device=dev),
        nsf_surprise_era_tags=torch.ones((8, 4), dtype=torch.int8, device=dev),
        deg_neighbor_latents=torch.randn((8, 4), dtype=torch.float32, device=dev),
        deg_neighbor_era_tags=torch.ones((8, 4), dtype=torch.int8, device=dev),
    )
    # Clean multimodal forward_zero_sync stays strictly 0 CUDA host syncs.
    ff_clean = torch.zeros((), dtype=torch.int32, device=dev)
    eng.forward_zero_sync(b_ok, fault_flag_i32=ff_clean, validate_knobs=False)
    assert (
        _count_cuda_syncs(
            dev, lambda: eng.forward_zero_sync(b_ok, fault_flag_i32=ff_clean, validate_knobs=False)
        )
        == 0
    )
    assert int(ff_clean.item()) == 0

    snap0 = _snapshot_engine_and_opt(eng, opt)
    # Reject bfloat16 & float16 across ALL 12 float fields even with validate_knobs=False.
    float_fields = (
        "context_features",
        "target_features",
        "observable_targets",
        "f5_quantile_targets",
        "b1_teacher_oof_pred",
        "purifier_pit_weights",
        "overlay_features",
        "candle_image_features",
        "high_density_features",
        "intraday_1m_targets",
        "nsf_surprise_features",
        "deg_neighbor_latents",
    )
    for fname in float_fields:
        orig_t = getattr(b_ok, fname)
        assert isinstance(orig_t, torch.Tensor)
        for bad_dt in (torch.bfloat16, torch.float16):
            b_bad = dataclasses.replace(b_ok, **{fname: orig_t.to(bad_dt)})
            with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
                eng.forward_zero_sync(b_bad, validate_knobs=False)
    # Confirm train_step_zero_sync(validate_knobs=True/False) rejects bf16 with 0 weight mutations.
    b_q_bf16 = dataclasses.replace(
        b_ok, f5_quantile_targets=b_ok.f5_quantile_targets.to(torch.bfloat16)
    )
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        eng.train_step_zero_sync(b_q_bf16, opt, validate_knobs=True)
    assert _diff_engine_and_opt(snap0, _snapshot_engine_and_opt(eng, opt)) == (0, 0, 0, 0, 0, 0)

    # Reject non-None multimodal features/era_tags when config.<dim_attr> == 0.
    cfg_no_mm = PretrainWorldModelConfig(
        family_id="F1", input_dim=8, hidden_dim=16, latent_dim=16, num_horizons=2, seed=51
    )
    eng_no_mm = PretrainWorldModelEngine(cfg_no_mm).to(dev)
    b1 = _make_ssl_batch(8, 8, device=dev, family="F1", seed=51)
    with pytest.raises(ValueError, match="overlay_dim == 0"):
        eng_no_mm.forward_zero_sync(
            dataclasses.replace(
                b1, overlay_features=torch.zeros((8, 4), dtype=torch.float32, device=dev)
            ),
            validate_knobs=False,
        )

    # Reject uint8(255) / bool / bfloat16 / float32 / wrong-shape on EraTags & fm8_partition_ids.
    for bad_era in (
        torch.full((8, 8), 255, dtype=torch.uint8, device=dev),
        torch.ones((8, 8), dtype=torch.bool, device=dev),
        torch.ones((8, 8), dtype=torch.bfloat16, device=dev),
        torch.ones((8, 8), dtype=torch.float32, device=dev),
    ):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            eng_no_mm.forward_zero_sync(
                dataclasses.replace(b1, context_era_tags=bad_era), validate_knobs=False
            )
    with pytest.raises(ValueError, match="context_era_tags shape"):
        eng_no_mm.forward_zero_sync(
            dataclasses.replace(
                b1, context_era_tags=torch.ones((8, 1), dtype=torch.int8, device=dev)
            ),
            validate_knobs=False,
        )
    for bad_fm8 in (
        torch.full((8,), 17, dtype=torch.uint8, device=dev),
        torch.ones((8,), dtype=torch.bool, device=dev),
        torch.full((8,), 17.9, dtype=torch.float32, device=dev),
    ):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            eng_no_mm.forward_zero_sync(
                dataclasses.replace(b1, fm8_partition_ids=bad_fm8), validate_knobs=False
            )
    with pytest.raises(TypeError, match="era_reset_mask must be torch.bool"):
        eng_no_mm.forward_zero_sync(
            dataclasses.replace(b1, era_reset_mask=torch.ones((8,), dtype=torch.int8, device=dev)),
            validate_knobs=False,
        )


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@settings(max_examples=8, derandomize=True, database=None, deadline=None)
@given(
    bad_fm8=st.sampled_from([-99, -1, 0, 19, 20, 63, 999]),
    bad_era=st.sampled_from([-128, -2, 2, 99, 127]),
)
def test_p5_p1_2_on_device_fm8_chimera_and_eratag_firewalls(bad_fm8: int, bad_era: int) -> None:
    """Pass-5 P1-2: On-device FM-8 Chimera/active -1 & EraTag range firewalls with 0 drift."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=8,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        use_sigreg_v2=True,
        sigreg_num_slices=32,
        seed=52,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b_ok = _make_ssl_batch(8, 8, device=dev, family="F1", seed=52)
    runner = PretrainCUDAGraphRunner(
        eng, b_ok, total_steps=10, base_lr=1e-3, warmup_iters=2, restore_initial_state=True
    )
    runner.step(b_ok, check_fault=True)
    assert runner.step_cursor == 1
    assert int(eng._sigreg_step_i64.item()) == 1
    snap_ok = _snapshot_engine_and_opt(eng, runner.optimizer)
    lr_ok = runner.optimizer.param_groups[0]["lr"].detach().clone()

    # 1) Illegal Chimera / active -1 FM-8 ID
    fm8_corrupt = b_ok.fm8_partition_ids.clone()
    fm8_corrupt[0] = bad_fm8
    b_chim = dataclasses.replace(b_ok, fm8_partition_ids=fm8_corrupt)
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        runner.step(b_chim, check_fault=True)
    assert runner.step_cursor == 1
    assert int(eng._sigreg_step_i64.item()) == 1
    assert torch.equal(runner.optimizer.param_groups[0]["lr"], lr_ok)
    assert _diff_engine_and_opt(snap_ok, _snapshot_engine_and_opt(eng, runner.optimizer)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert (runner.read_and_reset_fault_flag() & 128) != 0

    # 2) Out-of-range EraTag outside {-1, 0, +1}
    era_corrupt = b_ok.context_era_tags.clone()
    era_corrupt[0, 0] = bad_era
    b_er = dataclasses.replace(b_ok, context_era_tags=era_corrupt)
    with pytest.raises(ValueError, match="Illegal EraTag"):
        runner.step(b_er, check_fault=True)
    assert runner.step_cursor == 1
    assert int(eng._sigreg_step_i64.item()) == 1
    assert torch.equal(runner.optimizer.param_groups[0]["lr"], lr_ok)
    assert _diff_engine_and_opt(snap_ok, _snapshot_engine_and_opt(eng, runner.optimizer)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert (runner.read_and_reset_fault_flag() & 256) != 0

    # 3) Concurrent Chimera FM-8 + active PADDING_TS_NS must NOT mask temporal violation!
    ts_pad = b_ok.context_ts_ns.clone()
    ts_pad[0] = PADDING_TS_NS
    ff_both = torch.zeros((), dtype=torch.int32, device=dev)
    eng.forward_zero_sync(
        dataclasses.replace(b_chim, context_ts_ns=ts_pad),
        fault_flag_i32=ff_both,
        validate_knobs=False,
    )
    fv = int(ff_both.item())
    assert (fv & 128) != 0 and (fv & 32) != 0


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p5_p2_1_zero_state_drift_lr_sigreg_step_and_cursor_on_faults() -> None:
    """Pass-5 P2-1: Zero drift of lr, _sigreg_step_i64 & step_cursor on faulted steps."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=8,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        use_sigreg_v2=True,
        sigreg_num_slices=64,
        seed=53,
    )
    b0 = _make_ssl_batch(8, 8, device=dev, family="F1", seed=53)
    b_nan = dataclasses.replace(b0, context_features=b0.context_features.clone())
    b_nan.context_features[0, 0] = float("nan")

    # 1) PretrainCUDAGraphRunner: NaN batch + poisoned _lr_table roll back lr, sigreg_step & cursor
    eng_g = PretrainWorldModelEngine(cfg).to(dev)
    runner = PretrainCUDAGraphRunner(
        eng_g, b0, total_steps=20, base_lr=1e-3, warmup_iters=2, restore_initial_state=True
    )
    runner.step(b0, check_fault=True)
    assert runner.step_cursor == 1
    assert int(eng_g._sigreg_step_i64.item()) == 1
    snap_g = _snapshot_engine_and_opt(eng_g, runner.optimizer)
    lr_g = runner.optimizer.param_groups[0]["lr"].detach().clone()

    with pytest.raises(FloatingPointError, match="fault_flag_i32"):
        runner.step(b_nan, check_fault=True)
    assert runner.step_cursor == 1
    assert int(eng_g._sigreg_step_i64.item()) == 1
    assert torch.equal(runner.optimizer.param_groups[0]["lr"], lr_g)
    assert _diff_engine_and_opt(snap_g, _snapshot_engine_and_opt(eng_g, runner.optimizer)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert runner.read_and_reset_fault_flag() == 1

    saved_tbl1 = runner._lr_table[1].detach().clone()
    runner._lr_table[1].fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="fault_flag_i32"):
        runner.step(b0, check_fault=True)
    assert runner.step_cursor == 1
    assert int(eng_g._sigreg_step_i64.item()) == 1
    assert torch.equal(runner.optimizer.param_groups[0]["lr"], lr_g)
    assert _diff_engine_and_opt(snap_g, _snapshot_engine_and_opt(eng_g, runner.optimizer)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert runner.read_and_reset_fault_flag() == 1
    runner._lr_table[1].copy_(saved_tbl1)
    assert _count_cuda_syncs(dev, lambda: runner.step(b0, check_fault=False)) == 0
    assert runner.step_cursor == 2
    assert int(eng_g._sigreg_step_i64.item()) == 2
    assert runner.read_and_reset_fault_flag() == 0

    # 2) train_step_zero_sync(lr_tensor=None) on capturable=True float lr (0 CUDA syncs!)
    eng_c = PretrainWorldModelEngine(cfg).to(dev)
    opt_c = torch.optim.AdamW(eng_c.parameters(), lr=2.5e-3, capturable=True, fused=True)
    r_c0 = eng_c.train_step_zero_sync(
        b0, opt_c, step=0, total_steps=20, base_lr=1e-3, lr_tensor=None
    )
    assert int(r_c0.fault_flag_i32.item()) == 0
    assert (
        _count_cuda_syncs(
            dev,
            lambda: eng_c.train_step_zero_sync(
                b0, opt_c, step=1, total_steps=20, base_lr=1e-3, lr_tensor=None
            ),
        )
        == 0
    )
    snap_c = _snapshot_engine_and_opt(eng_c, opt_c)
    lr_c = opt_c.param_groups[0]["lr"].detach().clone()
    sr_c = int(eng_c._sigreg_step_i64.item())
    r_cf = eng_c.train_step_zero_sync(
        b_nan, opt_c, step=10, total_steps=20, base_lr=1e-3, lr_tensor=None
    )
    assert (int(r_cf.fault_flag_i32.item()) & 1) != 0
    assert int(eng_c._sigreg_step_i64.item()) == sr_c
    assert torch.equal(opt_c.param_groups[0]["lr"], lr_c)
    assert _diff_engine_and_opt(snap_c, _snapshot_engine_and_opt(eng_c, opt_c)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )

    # 3) train_step_zero_sync(lr_tensor=None) on default eager capturable=False float lr
    eng_e = PretrainWorldModelEngine(cfg).to(dev)
    opt_e = torch.optim.AdamW(eng_e.parameters(), lr=2.5e-3)
    r_e0 = eng_e.train_step_zero_sync(
        b0, opt_e, step=0, total_steps=20, base_lr=1e-3, lr_tensor=None
    )
    assert int(r_e0.fault_flag_i32.item()) == 0
    snap_e = _snapshot_engine_and_opt(eng_e, opt_e)
    lr_e = opt_e.param_groups[0]["lr"]
    assert isinstance(lr_e, float)
    sr_e = int(eng_e._sigreg_step_i64.item())
    r_ef = eng_e.train_step_zero_sync(
        b_nan, opt_e, step=10, total_steps=20, base_lr=1e-3, lr_tensor=None
    )
    assert (int(r_ef.fault_flag_i32.item()) & 1) != 0
    assert int(eng_e._sigreg_step_i64.item()) == sr_e
    assert isinstance(opt_e.param_groups[0]["lr"], float)
    assert opt_e.param_groups[0]["lr"] == lr_e
    assert _diff_engine_and_opt(snap_e, _snapshot_engine_and_opt(eng_e, opt_e)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p5_p2_2_zero_sync_firewall_parity_pw_b1_and_atomic_cpu_copy() -> None:
    """Pass-5 P2-2: Non-finite pw, global B1 maturity on absent ctx & atomic CPU copy reject."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")

    # 1) purifier_pit_weights NaN faults even with target_era_tags==-1 & mae_mask_ratio==0.0
    cfg_nm = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=8,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        mae_mask_ratio=0.0,
        seed=54,
    )
    eng_nm = PretrainWorldModelEngine(cfg_nm).to(dev)
    b_pw = _make_ssl_batch(8, 8, device=dev, family="F1", seed=54)
    pw_nan = torch.ones((8,), dtype=torch.float32, device=dev)
    pw_nan[0] = float("nan")
    b_pw = dataclasses.replace(
        b_pw,
        target_era_tags=torch.full((8, 8), ERA_ABSENT, dtype=torch.int8, device=dev),
        purifier_pit_weights=pw_nan,
    )
    ff_pw = torch.zeros((), dtype=torch.int32, device=dev)
    eng_nm.forward_zero_sync(b_pw, fault_flag_i32=ff_pw, validate_knobs=False)
    assert (int(ff_pw.item()) & 1) != 0

    # Also faults when enabled=False (matches forward() L4638-4655).
    eng_dis = PretrainWorldModelEngine(dataclasses.replace(cfg_nm, enabled=False)).to(dev)
    ff_dis = torch.zeros((), dtype=torch.int32, device=dev)
    eng_dis.forward_zero_sync(b_pw, fault_flag_i32=ff_dis, validate_knobs=False)
    assert (int(ff_dis.item()) & 1) != 0

    # 2) Global B1 maturity firewall on absent-context F5 row & non-F5 (F1) with oof_pred=None
    cfg_f5 = PretrainWorldModelConfig(
        family_id="F5", input_dim=8, hidden_dim=16, latent_dim=16, num_horizons=2, seed=54
    )
    eng_f5 = PretrainWorldModelEngine(cfg_f5).to(dev)
    b_f5 = _make_ssl_batch(8, 8, device=dev, family="F5", seed=54)
    t0 = int(b_f5.context_ts_ns[0].item())
    b_f5 = dataclasses.replace(
        b_f5,
        f5_quantile_targets=torch.randn((8, 2), dtype=torch.float32, device=dev),
        f5_quantile_era_tags=torch.ones((8, 2), dtype=torch.int8, device=dev),
        b1_teacher_oof_pred=torch.randn((8, 2), dtype=torch.float32, device=dev),
        b1_teacher_era_tags=torch.ones((8, 2), dtype=torch.int8, device=dev),
        b1_teacher_matured_ts_ns=torch.full(
            (8,), t0 - 86_400_000_000_000, dtype=torch.int64, device=dev
        ),
    )
    runner = PretrainCUDAGraphRunner(
        eng_f5, b_f5, total_steps=10, base_lr=1e-3, warmup_iters=2, restore_initial_state=True
    )
    runner.step(b_f5, check_fault=True)
    snap5 = _snapshot_engine_and_opt(eng_f5, runner.optimizer)
    b_b1_abs = dataclasses.replace(
        b_f5,
        context_era_tags=torch.full((8, 8), ERA_ABSENT, dtype=torch.int8, device=dev),
        b1_teacher_matured_ts_ns=torch.full((8,), t0, dtype=torch.int64, device=dev),
    )
    with pytest.raises(ValueError, match="B1_MATURITY_FIREWALL_VIOLATION"):
        runner.step(b_b1_abs, check_fault=True)
    assert runner.step_cursor == 1
    assert _diff_engine_and_opt(snap5, _snapshot_engine_and_opt(eng_f5, runner.optimizer)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert (runner.read_and_reset_fault_flag() & 4) != 0

    ff_f1 = torch.zeros((), dtype=torch.int32, device=dev)
    b_f1 = _make_ssl_batch(8, 8, device=dev, family="F1", seed=54)
    b_f1_b1 = dataclasses.replace(b_f1, b1_teacher_matured_ts_ns=b_f1.context_ts_ns.clone())
    eng_nm.forward_zero_sync(b_f1_b1, fault_flag_i32=ff_f1, validate_knobs=False)
    assert (int(ff_f1.item()) & 4) != 0

    # 3) copy_batch_into_static_ rejects CPU slab atomically (leaves prior slabs untouched!)
    ctx_before = runner.static_batch.context_features.detach().clone()
    b_cpu = dataclasses.replace(
        b_f5,
        context_features=torch.full_like(b_f5.context_features, 777.0),
        target_features=b_f5.target_features.cpu(),
    )
    with pytest.raises(ValueError, match="device"):
        runner.copy_batch_into_static_(b_cpu)
    assert torch.equal(runner.static_batch.context_features, ctx_before)


# ---------------------------------------------------------------------------
# 12. Pass-6 Audit Closure Tests (#2795/#2796: 1 P1 + 2 P2, 0 CUDA syncs)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p6_p1_1_empty_batch_n0_full_validation_and_seal_firewall() -> None:
    """Pass-6 P1-1: ``n == 0`` validates rvm, ts, non-Tensor EraTags, horizon & Mode-A seal."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F5",
        input_dim=8,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        overlay_dim=4,
        seed=61,
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    opt = torch.optim.AdamW(eng.parameters(), lr=1e-3, capturable=True, fused=True)
    b0 = PretrainWorldModelBatch(
        context_features=torch.empty((0, 8), dtype=torch.float32, device=dev),
        target_features=torch.empty((0, 8), dtype=torch.float32, device=dev),
        fm8_partition_ids=torch.empty((0,), dtype=torch.int64, device=dev),
        context_ts_ns=torch.empty((0,), dtype=torch.int64, device=dev),
        target_ts_ns=torch.empty((0,), dtype=torch.int64, device=dev),
        context_era_tags=torch.empty((0, 8), dtype=torch.int8, device=dev),
        target_era_tags=torch.empty((0, 8), dtype=torch.int8, device=dev),
        row_valid_mask=torch.empty((0,), dtype=torch.bool, device=dev),
    )
    l0, zc, _, _ = eng.forward_zero_sync(b0, validate_knobs=False)
    assert float(l0.item()) == 0.0 and tuple(zc.shape) == (0, 16)

    with pytest.raises(TypeError, match="row_valid_mask must be torch.bool"):
        eng.forward_zero_sync(
            dataclasses.replace(
                b0, row_valid_mask=torch.empty((0,), dtype=torch.bfloat16, device=dev)
            ),
            validate_knobs=False,
        )
    with pytest.raises(ValueError, match="row_valid_mask shape"):
        eng.forward_zero_sync(
            dataclasses.replace(b0, row_valid_mask=torch.ones((5,), dtype=torch.bool, device=dev)),
            validate_knobs=False,
        )
    with pytest.raises(ValueError, match="context_ts_ns is required"):
        eng.forward_zero_sync(dataclasses.replace(b0, context_ts_ns=None), validate_knobs=False)
    with pytest.raises(TypeError, match="signed integer Tensor"):
        eng.forward_zero_sync(
            dataclasses.replace(
                b0, context_ts_ns=torch.empty((0,), dtype=torch.bfloat16, device=dev)
            ),
            validate_knobs=False,
        )
    with pytest.raises(ValueError, match="context_ts_ns shape"):
        eng.forward_zero_sync(
            dataclasses.replace(b0, context_ts_ns=torch.zeros((5,), dtype=torch.int64, device=dev)),
            validate_knobs=False,
        )
    with pytest.raises(TypeError, match="signed integer"):
        eng.forward_zero_sync(
            dataclasses.replace(b0, overlay_era_tags=np.empty((0, 4), dtype=np.uint8)),
            validate_knobs=False,
        )
    with pytest.raises(ValueError, match="shape"):
        eng.forward_zero_sync(
            dataclasses.replace(b0, overlay_era_tags=np.ones((9, 99), dtype=np.int8)),
            validate_knobs=False,
        )
    with pytest.raises(ValueError, match="batch.horizon_slot"):
        eng.forward_zero_sync(dataclasses.replace(b0, horizon_slot=999), validate_knobs=False)
    with pytest.raises(ValueError, match="OBSERVABLE_CAUSALITY_VIOLATION"):
        eng.forward_zero_sync(
            dataclasses.replace(
                b0,
                observable_targets=torch.empty(
                    (0, cfg.num_observables), dtype=torch.float32, device=dev
                ),
            ),
            validate_knobs=False,
        )
    with pytest.raises(ValueError, match="B1_MATURITY_FIREWALL_VIOLATION"):
        eng.forward_zero_sync(
            dataclasses.replace(
                b0, b1_teacher_oof_pred=torch.empty((0, 2), dtype=torch.float32, device=dev)
            ),
            validate_knobs=False,
        )

    ff_seal = torch.zeros((), dtype=torch.int32, device=dev)
    seal_t = torch.tensor(SEAL_CUTOFF_TS_NS, dtype=torch.int64, device=dev)
    eng.forward_zero_sync(
        b0, fault_flag_i32=ff_seal, batch_max_train_ts_t=seal_t, validate_knobs=False
    )
    assert (int(ff_seal.item()) & 2) != 0
    r_seal = eng.train_step_zero_sync(b0, opt, batch_max_train_ts_t=seal_t, validate_knobs=False)
    assert (int(r_seal.fault_flag_i32.item()) & 2) != 0


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p6_p2_1_no_lr_drift_on_host_error_and_caller_tensor_lr_restore() -> None:
    """Pass-6 P2-1: Host errors never mutate ``lr``; ``restore_initial_state`` keeps caller LR."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F5", input_dim=8, hidden_dim=16, latent_dim=16, num_horizons=1, seed=62
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b_ok = _make_ssl_batch(8, 8, device=dev, family="F5", seed=62)
    assert b_ok.f5_quantile_targets is not None
    b_bf16 = dataclasses.replace(
        b_ok, f5_quantile_targets=b_ok.f5_quantile_targets.to(torch.bfloat16)
    )

    opt_check = torch.optim.AdamW(eng.parameters(), lr=5e-5, capturable=True, fused=True)
    bad_ctx_none: object = None
    with pytest.raises(TypeError, match="context_features must be torch.Tensor"):
        eng.train_step_zero_sync(
            dataclasses.replace(b_ok, context_features=bad_ctx_none),
            opt_check,
            validate_knobs=False,
        )
    for cap in (True, False):
        o_fl = torch.optim.AdamW(eng.parameters(), lr=5e-5, capturable=cap, fused=cap)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            eng.train_step_zero_sync(
                b_bf16, o_fl, step=10, total_steps=20, base_lr=1e-3, lr_tensor=None
            )
        assert isinstance(o_fl.param_groups[0]["lr"], float)
        assert o_fl.param_groups[0]["lr"] == 5e-5

    lr_init = torch.tensor(5e-5, dtype=torch.float32, device=dev)
    o_t = torch.optim.AdamW(eng.parameters(), lr=lr_init.clone(), capturable=True, fused=True)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        eng.train_step_zero_sync(
            b_bf16, o_t, lr_tensor=torch.tensor(9.9e-4, dtype=torch.float32, device=dev)
        )
    assert torch.equal(o_t.param_groups[0]["lr"], lr_init)

    lr_caller = torch.tensor(7.77e-4, dtype=torch.float32, device=dev)
    o_caller = torch.optim.AdamW(
        eng.parameters(), lr=lr_caller.clone(), capturable=True, fused=True
    )
    PretrainCUDAGraphRunner(
        eng,
        b_ok,
        optimizer=o_caller,
        total_steps=10,
        base_lr=1e-3,
        warmup_iters=2,
        restore_initial_state=True,
    )
    assert torch.equal(o_caller.param_groups[0]["lr"], lr_caller)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p6_p2_2_coerce_static_cuda_field_clamps_wide_eratag_before_int8() -> None:
    """Pass-6 P2-2: ``int16(256)/int16(-256)`` clamp to ``+2/-2`` (never mod-256 wrap to ``0``)."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=8, hidden_dim=16, latent_dim=16, num_horizons=2, seed=63
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b0 = _make_ssl_batch(8, 8, device=dev, family="F1", seed=63)
    bad_i16 = torch.ones((8, 8), dtype=torch.int16, device=dev)
    bad_i16[0, 0] = 256
    bad_i16[0, 1] = -256
    b_i16 = dataclasses.replace(b0, context_era_tags=bad_i16)
    runner = PretrainCUDAGraphRunner(
        eng,
        b_i16,
        total_steps=10,
        base_lr=1e-3,
        warmup_iters=2,
        validate_template=False,
        restore_initial_state=True,
    )
    assert int(runner.static_batch.context_era_tags[0, 0].item()) == 2
    assert int(runner.static_batch.context_era_tags[0, 1].item()) == -2
    snap0 = _snapshot_engine_and_opt(eng, runner.optimizer)
    with pytest.raises(ValueError, match="Illegal EraTag"):
        runner.step(None, check_fault=True)
    assert (runner.read_and_reset_fault_flag() & 256) != 0
    assert _diff_engine_and_opt(snap0, _snapshot_engine_and_opt(eng, runner.optimizer)) == (
        0,
        0,
        0,
        0,
        0,
        0,
    )


# ---------------------------------------------------------------------------
# 13. Pass-7 Audit Closure Tests (#2801/#2802: 2 P2, 0 CUDA syncs)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p7_p2_1_detached_zero_sync_outputs_cross_stream_and_recapture() -> None:
    """Pass-7 P2-1: Retained ``PretrainZeroSyncStepResult`` pins zero autograd stream refs."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=8, hidden_dim=16, latent_dim=16, num_horizons=2, seed=71
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    opt = torch.optim.AdamW(
        [p for p in eng.parameters() if p.requires_grad],
        lr=torch.tensor(1e-3, dtype=torch.float32, device=dev),
        capturable=True,
        fused=True,
    )
    b1 = _make_ssl_batch(8, 8, device=dev, family="F1", seed=71)
    b2 = _make_ssl_batch(8, 8, device=dev, family="F1", seed=72)

    # 1) Retain eager res0 in caller scope across CUDAGraph capture (NO del res0!).
    res0 = eng.train_step_zero_sync(
        b1, opt, step=0, total_steps=10, base_lr=1e-3, validate_knobs=False
    )
    for t_out in (
        res0.total_loss,
        res0.grad_norm,
        res0.fault_flag_i32,
        res0.context_latents,
        res0.predicted_latents,
        res0.target_latents,
    ):
        assert not t_out.requires_grad

    # Early no-grad path (enabled=False) also returns strictly detached tensors.
    eng_dis = PretrainWorldModelEngine(dataclasses.replace(cfg, enabled=False)).to(dev)
    res_dis = eng_dis.train_step_zero_sync(
        b1,
        torch.optim.AdamW(eng_dis.parameters(), lr=1e-3, capturable=True, fused=True),
        step=0,
        total_steps=10,
        base_lr=1e-3,
        validate_knobs=False,
    )
    for t_out in (
        res_dis.total_loss,
        res_dis.grad_norm,
        res_dis.fault_flag_i32,
        res_dis.context_latents,
        res_dis.predicted_latents,
        res_dis.target_latents,
    ):
        assert not t_out.requires_grad

    # 2) Capture & replay with res0 retained; static storage updates cleanly with 0 CUDA syncs.
    runner = PretrainCUDAGraphRunner(
        eng, b1, optimizer=opt, total_steps=10, base_lr=1e-3, warmup_iters=2
    )
    out_g1 = runner.step(b1, check_fault=True)
    for t_out in (
        out_g1.total_loss,
        out_g1.grad_norm,
        out_g1.fault_flag_i32,
        out_g1.context_latents,
        out_g1.predicted_latents,
        out_g1.target_latents,
    ):
        assert not t_out.requires_grad
    loss_g1 = float(out_g1.total_loss.item())
    assert _count_cuda_syncs(dev, lambda: runner.step(b2, check_fault=False)) == 0
    assert runner.read_and_reset_fault_flag() == 0
    loss_g2 = float(out_g1.total_loss.item())
    assert math.isfinite(loss_g1) and math.isfinite(loss_g2) and loss_g1 != loss_g2

    # 3) Retain out_g1 & runner across subsequent eager tail-batch AND fresh re-capture (-W error).
    b_tail = _make_ssl_batch(6, 8, device=dev, family="F1", seed=73)
    res_tail = eng.train_step_zero_sync(
        b_tail, opt, step=2, total_steps=10, base_lr=1e-3, validate_knobs=False
    )
    assert not res_tail.total_loss.requires_grad and int(res_tail.fault_flag_i32.item()) == 0
    runner2 = PretrainCUDAGraphRunner(
        eng, b2, optimizer=opt, total_steps=10, base_lr=1e-3, warmup_iters=2
    )
    out_g3 = runner2.step(b2, check_fault=True)
    assert not out_g3.total_loss.requires_grad and runner2.read_and_reset_fault_flag() == 0
    assert float(res0.total_loss.item()) >= 0.0 and float(out_g1.total_loss.item()) >= 0.0


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_p7_p2_2_multigroup_shared_aliased_lr_restore_and_forward_zero_sync_type_error() -> None:
    """Pass-7 P2-2: 2-pass multi-group shared/aliased LR restore & ``forward_zero_sync(None)``."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda:0")
    cfg = PretrainWorldModelConfig(
        family_id="F1", input_dim=8, hidden_dim=16, latent_dim=16, num_horizons=2, seed=74
    )
    eng = PretrainWorldModelEngine(cfg).to(dev)
    b_ok = _make_ssl_batch(8, 8, device=dev, family="F1", seed=74)

    # 1) forward_zero_sync(None / non-batch) raises TypeError (never AttributeError).
    for bad_batch in (None, "not_a_batch", {}):
        with pytest.raises(TypeError, match="batch must be PretrainWorldModelBatch"):
            eng.forward_zero_sync(bad_batch)

    decay = [p for n, p in eng.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for n, p in eng.named_parameters() if p.requires_grad and p.ndim < 2]
    assert decay and no_decay

    # 2a) Canonical 2-group AdamW sharing one Tensor lr (g0['lr'] is g1['lr'] == 7.77e-4).
    lr_want = torch.tensor(7.77e-4, dtype=torch.float32, device=dev)
    lr_shared = lr_want.clone()
    opt_shared = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr_shared,
        capturable=True,
        fused=True,
    )
    assert opt_shared.param_groups[0]["lr"] is opt_shared.param_groups[1]["lr"]
    PretrainCUDAGraphRunner(
        eng,
        b_ok,
        optimizer=opt_shared,
        total_steps=10,
        base_lr=1e-3,
        warmup_iters=2,
        restore_initial_state=True,
    )
    assert torch.equal(opt_shared.param_groups[0]["lr"], lr_want)
    assert torch.equal(opt_shared.param_groups[1]["lr"], lr_want)

    # 2b) Aliased view(()) Tensor lr across 2 param_groups.
    lr_buf = torch.tensor([7.77e-4], dtype=torch.float32, device=dev)
    opt_alias = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01, "lr": lr_buf.view(())},
            {"params": no_decay, "weight_decay": 0.0, "lr": lr_buf.view(())},
        ],
        capturable=True,
        fused=True,
    )
    PretrainCUDAGraphRunner(
        eng,
        b_ok,
        optimizer=opt_alias,
        total_steps=10,
        base_lr=1e-3,
        warmup_iters=2,
        restore_initial_state=True,
    )
    assert torch.equal(opt_alias.param_groups[0]["lr"], lr_want)
    assert torch.equal(opt_alias.param_groups[1]["lr"], lr_want)

    # 2c) Exception during warmup/capture rolls back caller multi-group Tensor & float LRs!
    b_bad_dim = dataclasses.replace(
        b_ok, context_features=torch.randn((8, 6), dtype=torch.float32, device=dev)
    )
    lr_exc_t = lr_want.clone()
    opt_exc_t = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr_exc_t,
        capturable=True,
        fused=True,
    )
    with pytest.raises(ValueError, match="context_features dim"):
        PretrainCUDAGraphRunner(
            eng,
            b_bad_dim,
            optimizer=opt_exc_t,
            total_steps=10,
            base_lr=1e-3,
            warmup_iters=2,
            validate_template=False,
            restore_initial_state=True,
        )
    assert torch.equal(opt_exc_t.param_groups[0]["lr"], lr_want)
    assert torch.equal(opt_exc_t.param_groups[1]["lr"], lr_want)

    opt_exc_fl = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=7.77e-4,
        capturable=True,
        fused=True,
    )
    with pytest.raises(ValueError, match="context_features dim"):
        PretrainCUDAGraphRunner(
            eng,
            b_bad_dim,
            optimizer=opt_exc_fl,
            total_steps=10,
            base_lr=1e-3,
            warmup_iters=2,
            validate_template=False,
            restore_initial_state=True,
        )
    assert isinstance(opt_exc_fl.param_groups[0]["lr"], float)
    assert opt_exc_fl.param_groups[0]["lr"] == 7.77e-4
    assert isinstance(opt_exc_fl.param_groups[1]["lr"], float)
    assert opt_exc_fl.param_groups[1]["lr"] == 7.77e-4

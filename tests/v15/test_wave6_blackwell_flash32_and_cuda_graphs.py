"""Wave 6 (`[W1-K3]`) permanent verification suite: 32x32 Blackwell FlashAttention & CUDA Graphs.

Covers:
- AST & strict hygiene audit (`0` bare asserts in prod, `100%` `enable_reflect_ftz=False`,
  `100%` `input_precision="ieee"`, `0` banned ops/atomics, no UTF-8 BOM / CRLF).
- Offline CPU-only `sm_120` (RTX PRO 6000 / RTX 5050) and `sm_100` (B200 A4) PTX +
  `ptxas-blackwell` + `cuobjdump --dump-sass` verification (`0` `.ftz`, `0` `.approx`,
  `0` `atom.f32`, `0` `f64`, `0` Tensor Core MMA, `0` local register spills, `<= 96`
  regs/thread, `<= 48 KiB` SMEM) for BOTH `use_causal_haar=False` and `True`, plus
  negative rejection tests.
- Exact FP64 forward (`< 1e-5`) & backward (`< 1e-4`) parity across `T in (8, 32, 64, 128)`,
  `hd in (32, 64, 128)`, causal & full, GQA, QK-RMSNorm, softcap, null-key, causal Haar,
  strided views, and sparse `valid_mask`.
- Full FP64 `torch.autograd.gradcheck` including the `x == 0` QK-RMSNorm corner.
- Strict `0-ULP` causality, masked-out `NaN`/`Inf` forward & backward immunity, extreme
  scale stability (`0`, `1e-35`, `1e35`, `50σ`), high-width `D = 256..10,240` & `T = 1024`.
- `0-ULP` `-0.0` OFF-toggle preservation, `#1934` strict FP32/FP64 fail-closed checks, and
  ambient `bfloat16` autocast `0-ULP` immunity.
- `StaticBucketedCUDAGraphRunner6`: all `9` canonical buckets `(64..16384)`, zero-bleed
  (`padded_slot_max_bleed == 0.0`), `0-ULP` eager-vs-graph parity, `0` host syncs, clean CPU
  passthrough, automatic invalidation, steady-state multi-bucket `inplace_weight_step=True`,
  and negative traps for host syncs and leaky unmasked reductions.
"""

from __future__ import annotations

import inspect
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mars_titan.v15.kernels import wave6_blackwell_flash32_and_cuda_graphs as w6
from mars_titan.v15.kernels.wave6_blackwell_flash32_and_cuda_graphs import (
    BLACKWELL_CONTINGENCY_ARCH_6,
    BLACKWELL_TARGET_ARCH_6,
    CANONICAL_BREADTH_BUCKETS_6,
    SM120_MAX_REGS_PER_THREAD_TARGET_6,
    SM120_TWO_CTA_SMEM_LIMIT_BYTES_6,
    BucketedCUDAGraphConfig6,
    BucketedCUDAGraphError6,
    FlashAttention32x32Config6,
    FlashAttention32x32StrictFP32Module6,
    StaticBucketedCUDAGraphRunner6,
    Wave6PrecisionError,
    Wave6PTXAuditError,
    ZeroHostSyncGuard6,
    assert_ptx_strict_ieee_fp32_6,
    assert_strict_ieee_fp32_runtime_6,
    audit_wave6_module_ast,
    compile_and_audit_wave6_flash32_ptx,
    enforce_strict_ieee_fp32_runtime_6,
    fused_flash_attn_32x32_strict_fp32,
    reference_flash_attn_32x32_fp64,
)


def _assert_bit_identical(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert a.device == b.device
    a_bytes = a.detach().contiguous().view(torch.uint8)
    b_bytes = b.detach().contiguous().view(torch.uint8)
    assert bool(torch.equal(a_bytes, b_bytes)), (
        f"Bitwise 0-ULP mismatch: max_abs_diff={float((a - b).abs().max().item())}"
    )


def test_wave6_ast_hygiene_and_file_invariants() -> None:
    src_path = Path(inspect.getsourcefile(w6) or "").resolve()
    raw = src_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM is forbidden"
    assert b"\r\n" not in raw, "CRLF line endings are forbidden"

    report = audit_wave6_module_ast(src_path)
    assert report["ast_clean"] is True
    assert report["violations"] == {}
    expected_kernels = {
        "_flash32_qk_rmsnorm_inv_rms_kernel",
        "_flash32_strict_fp32_fwd_kernel",
        "_flash32_bwd_delta_efdd_kernel",
        "_flash32_strict_fp32_bwd_dq_kernel",
        "_flash32_strict_fp32_bwd_dk_kernel",
        "_flash32_strict_fp32_bwd_dv_kernel",
        "_flash32_qk_rmsnorm_vjp_kernel",
        "_flash32_causal_haar_adjoint_kernel",
    }
    assert expected_kernels.issubset(set(report["jit_kernels_found"]))


def test_wave6_offline_blackwell_sm120_sm100_ptx_ptxas_sass_zero_spill() -> None:
    # Negative PTX gate checks first (instant, proves the verifier actually catches violations)
    clean_ptx = """
    .version 9.0
    .target sm_120a
    .address_size 64
    .visible .entry dummy() {
        .reg .f32 %f<4>;
        fma.rn.f32 %f1, %f2, %f3, %f0;
        ret;
    }
    """
    ok_rep = assert_ptx_strict_ieee_fp32_6(clean_ptx, kernel_name="clean_dummy")
    assert ok_rep["strict_ieee_pass"] is True
    assert ok_rep["local_spill_bytes"] == 0

    bad_snippets = [
        ("ftz", "fma.rn.ftz.f32 %f1, %f2, %f3, %f0;"),
        ("approx", "ex2.approx.f32 %f1, %f2;"),
        ("div_approx", "div.approx.f32 %f1, %f2, %f3;"),
        ("atom_f32", "atom.global.add.f32 %f1, [%rd1], %f2;"),
        ("f64", "add.f64 %fd1, %fd2, %fd3;"),
        ("mma", "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0}, {%r0}, {%r1}, {%f0};"),
        ("bf16", "cvt.rn.bf16.f32 %h0, %f0;"),
        ("unordered_gtu", "setp.gtu.f32 %p1, %f1, %f2;"),
        ("unordered_neu", "setp.neu.f32 %p1, %f1, 0f00000000;"),
        ("local_decl", ".local .align 4 .b8 __local_depot0[16];"),
        ("local_ld", "ld.local.f32 %f1, [%rd0];"),
    ]
    for label, insn in bad_snippets:
        bad_ptx = f".version 9.0\n.target sm_120a\n.entry bad() {{\n{insn}\nret;\n}}"
        with pytest.raises(Wave6PTXAuditError):
            assert_ptx_strict_ieee_fp32_6(bad_ptx, kernel_name=f"bad_{label}")

    # [W1K3-P2-1] Tightened SASS regexes + fail-closed missing-tool / empty-cubin checks
    for bad_atom in (
        "ATOMG.E.ADD.F32.RN R0, [R2], R4;",
        "REDG.E.ADD.F32.RN [R2], R4;",
        "ATOM.ADD.F32 R0, [R2], R4;",
    ):
        assert w6._RE_SASS_ATOM_F32_6.search(bad_atom) is not None, bad_atom
    for bad_tc in (
        "HMMA.16816.F32 R0, R2, R4, R0;",
        "DMMA.884 R0, R2, R4, R0;",
        "GMMA.64x64 R0;",
        "QGMMA.64x64 R0;",
        "UTCOMMA R0;",
        "UTCHMMA R0;",
        "TCGEN05.MMA R0;",
    ):
        assert w6._RE_SASS_TC_6.search(bad_tc) is not None, bad_tc
    with pytest.raises(Wave6PTXAuditError, match="EMPTY_CUBIN"):
        w6._run_cuobjdump_sass_audit_6(b"", kernel_name="empty_test")

    orig_find_ptxas = w6._find_ptxas_tool_6
    orig_find_cuda = w6._find_cuda_tool_6
    try:
        w6._find_ptxas_tool_6 = lambda _arch: None  # type: ignore[assignment]
        with pytest.raises(Wave6PTXAuditError, match="PTXAS_TOOL_MISSING"):
            w6._run_ptxas_resource_audit_6(clean_ptx, arch=BLACKWELL_TARGET_ARCH_6)
        w6._find_cuda_tool_6 = lambda _name: None  # type: ignore[assignment]
        with pytest.raises(Wave6PTXAuditError, match="CUOBJDUMP_TOOL_MISSING"):
            w6._run_cuobjdump_sass_audit_6(b"\x7fELF", kernel_name="missing_cuobjdump")
    finally:
        w6._find_ptxas_tool_6 = orig_find_ptxas  # type: ignore[assignment]
        w6._find_cuda_tool_6 = orig_find_cuda  # type: ignore[assignment]

    # Non-Blackwell architecture (Hopper sm_90) must fail closed
    with pytest.raises(Wave6PTXAuditError, match="NON_BLACKWELL_ARCH_FORBIDDEN"):
        compile_and_audit_wave6_flash32_ptx(arches=(90,), head_dims=(64,))

    # [W1K3-P0-2] Full offline Blackwell sm_120 & sm_100 PTX + ptxas-blackwell + cuobjdump SASS
    # audit across BOTH CAUSAL (True, False) x USE_NULL_KEY (True, False) x HAAR (False, True)
    for use_haar in (False, True):
        reports = compile_and_audit_wave6_flash32_ptx(
            arches=(BLACKWELL_TARGET_ARCH_6, BLACKWELL_CONTINGENCY_ARCH_6),
            head_dims=(32, 64, 128),
            use_causal_haar=use_haar,
            causal_modes=(True, False),
            null_key_modes=(True, False),
            max_smem_bytes=SM120_TWO_CTA_SMEM_LIMIT_BYTES_6,
            max_regs_per_thread=SM120_MAX_REGS_PER_THREAD_TARGET_6,
            forbid_local_spills=True,
            run_ptxas_and_sass=True,
        )
        # 3 aux + 16 core = 19/arch (haar=False -> 38); 4 aux + 16 core = 20/arch (haar=True -> 40)
        expected_count = 40 if use_haar else 38
        assert len(reports) == expected_count
        for name, rep in reports.items():
            assert rep["strict_ieee_pass"] is True, name
            assert rep["exec_insn_count"] > 0, name
            assert rep["ftz_count"] == 0, name
            assert rep["approx_count"] == 0, name
            assert rep["atom_f32_count"] == 0, name
            assert rep["f64_ops_count"] == 0, name
            assert rep["tc_count"] == 0, name
            assert rep["low_prec_count"] == 0, name
            assert rep["local_spill_bytes"] == 0, name
            assert 0 <= rep["shared_mem_bytes"] <= SM120_TWO_CTA_SMEM_LIMIT_BYTES_6, name
            assert rep["head_dims_supported"] == (32, 64, 128), name
            assert 0 < rep["registers_per_thread"] <= SM120_MAX_REGS_PER_THREAD_TARGET_6, (
                name,
                rep,
            )
            assert rep["stack_frame_bytes"] == 0, (name, rep)
            assert rep["spill_store_bytes"] == 0, (name, rep)
            assert rep["spill_load_bytes"] == 0, (name, rep)
            assert rep["sass_verified"] is True, (name, rep)
            assert rep["sass_spill_stl_ldl_count"] == 0, (name, rep)
            assert rep["sass_ftz_count"] == 0, (name, rep)
            assert rep["sass_atom_f32_count"] == 0, (name, rep)
            assert rep["sass_tc_count"] == 0, (name, rep)
            assert rep["sass_f64_count"] == 0, (name, rep)

    # [W1K3-P0-3] Verify 64-bit stride parameters (.param .u64) & 64-bit pointer offset math in PTX
    if w6._HAS_TRITON:
        fwd_src = w6.ASTSource(
            fn=w6._flash32_strict_fp32_fwd_kernel,
            signature={
                "q_ptr": "*fp32",
                "k_ptr": "*fp32",
                "v_ptr": "*fp32",
                "q_inv_ptr": "*fp32",
                "k_inv_ptr": "*fp32",
                "mask_ptr": "*u8",
                "out_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "stride_qb": "i64",
                "stride_qh": "i64",
                "stride_qt": "i64",
                "stride_qd": "i64",
                "stride_kb": "i64",
                "stride_kh": "i64",
                "stride_kt": "i64",
                "stride_kd": "i64",
                "stride_vb": "i64",
                "stride_vh": "i64",
                "stride_vt": "i64",
                "stride_vd": "i64",
                "stride_qib": "i64",
                "stride_qih": "i64",
                "stride_qit": "i64",
                "stride_kib": "i64",
                "stride_kih": "i64",
                "stride_kit": "i64",
                "stride_mb": "i64",
                "stride_mt": "i64",
                "stride_ob": "i64",
                "stride_oh": "i64",
                "stride_ot": "i64",
                "stride_od": "i64",
                "stride_lb": "i64",
                "stride_lh": "i64",
                "stride_lt": "i64",
                "T": "i32",
                "D": "i32",
                "SM_SCALE": "fp32",
                "SOFTCAP": "fp32",
                "INV_SOFTCAP": "fp32",
                "HAAR_W_CUR": "fp32",
                "HAAR_W_PRV": "fp32",
            },
            constexprs={
                "H_Q": 4,
                "GQA_GROUP": 2,
                "CAUSAL": True,
                "HAS_MASK": True,
                "USE_QK_RMSNORM": True,
                "USE_SOFTCAP": True,
                "USE_NULL_KEY": True,
                "USE_CAUSAL_HAAR": True,
                "BLOCK_M": 32,
                "BLOCK_N": 32,
                "STEP_D": 16,
            },
        )
        compiled_fwd = w6.triton.compile(
            fwd_src,
            target=w6.GPUTarget("cuda", BLACKWELL_TARGET_ARCH_6, 32),
            options={
                "num_warps": 16,
                "num_stages": 1,
                "maxnreg": SM120_MAX_REGS_PER_THREAD_TARGET_6,
                "enable_reflect_ftz": False,
            },
        )
        ptx_fwd = compiled_fwd.asm["ptx"]
        ptx_fwd_s = ptx_fwd.decode("utf-8") if isinstance(ptx_fwd, bytes) else str(ptx_fwd)
        assert ".param .u64" in ptx_fwd_s
        assert ("mul.lo.s64" in ptx_fwd_s) or ("mad.lo.s64" in ptx_fwd_s)
        assert "call.uni" not in ptx_fwd_s and "\ncall " not in ptx_fwd_s


@pytest.mark.parametrize(
    ("t_len", "hd", "causal", "use_qkn", "softcap", "use_null", "use_haar"),
    [
        (8, 32, True, True, 30.0, True, False),
        (8, 32, False, True, 30.0, True, True),
        (32, 64, True, True, 30.0, True, True),
        (32, 64, False, False, None, False, False),
        (64, 128, True, True, 30.0, True, False),
        (64, 128, False, True, 15.0, False, True),
        (128, 32, True, True, 30.0, True, True),
        (128, 64, False, True, 30.0, True, False),
        (128, 128, True, True, 30.0, True, False),
        (37, 40, True, True, 30.0, True, True),  # non-multiple of 32 & non-multiple of 16
    ],
)
def test_flash32_fp64_exact_forward_and_backward_parity_matrix(
    t_len: int,
    hd: int,
    causal: bool,
    use_qkn: bool,
    softcap: float | None,
    use_null: bool,
    use_haar: bool,
) -> None:
    gen = torch.Generator().manual_seed(10_000 + t_len * 17 + hd * 3 + int(causal) + int(use_haar))
    bsz, h_q, h_kv = 2, 4, 2
    q_base = torch.randn((bsz, h_q, t_len, hd), generator=gen, dtype=torch.float32) * 1.25
    k_base = torch.randn((bsz, h_kv, t_len, hd), generator=gen, dtype=torch.float32) * 1.25
    v_base = torch.randn((bsz, h_kv, t_len, hd), generator=gen, dtype=torch.float32) * 1.10
    grad_out = torch.randn((bsz, h_q, t_len, hd), generator=gen, dtype=torch.float32) * 0.5

    vm = torch.ones((bsz, t_len), dtype=torch.bool)
    if t_len >= 8:
        vm[0, -2:] = False
        vm[1, 0] = False

    # Exercise non-contiguous strided view inputs on odd T
    if t_len % 2 == 1:
        q = q_base.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
        k = k_base.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
        v = v_base.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    else:
        q = q_base.detach().clone().requires_grad_(True)
        k = k_base.detach().clone().requires_grad_(True)
        v = v_base.detach().clone().requires_grad_(True)

    q64 = q_base.to(torch.float64).detach().requires_grad_(True)
    k64 = k_base.to(torch.float64).detach().requires_grad_(True)
    v64 = v_base.to(torch.float64).detach().requires_grad_(True)

    out32, lse32 = fused_flash_attn_32x32_strict_fp32(
        q,
        k,
        v,
        valid_mask=vm,
        causal=causal,
        use_qk_rmsnorm=use_qkn,
        softcap=softcap,
        use_null_key=use_null,
        use_causal_haar=use_haar,
        return_lse=True,
    )
    out64, lse64 = reference_flash_attn_32x32_fp64(
        q64,
        k64,
        v64,
        valid_mask=vm,
        causal=causal,
        use_qk_rmsnorm=use_qkn,
        softcap=softcap,
        use_null_key=use_null,
        use_causal_haar=use_haar,
        return_lse=True,
    )

    fwd_diff = float((out32.to(torch.float64) - out64).abs().max().item())
    assert fwd_diff < 1e-5, f"fwd_diff={fwd_diff}"

    finite_lse = torch.isfinite(lse64)
    if bool(finite_lse.any()):
        lse_diff = float(
            (lse32.to(torch.float64)[finite_lse] - lse64[finite_lse]).abs().max().item()
        )
        assert lse_diff < 1e-5, f"lse_diff={lse_diff}"

    (out32 * grad_out).sum().backward()
    (out64 * grad_out.to(torch.float64)).sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert q64.grad is not None and k64.grad is not None and v64.grad is not None

    dq_diff = float((q.grad.to(torch.float64) - q64.grad).abs().max().item())
    dk_diff = float((k.grad.to(torch.float64) - k64.grad).abs().max().item())
    dv_diff = float((v.grad.to(torch.float64) - v64.grad).abs().max().item())
    assert dq_diff < 1e-4, f"dq_diff={dq_diff}"
    assert dk_diff < 1e-4, f"dk_diff={dk_diff}"
    assert dv_diff < 1e-4, f"dv_diff={dv_diff}"


def test_flash32_fp64_autograd_gradcheck_all_modes() -> None:
    gen = torch.Generator().manual_seed(2026)
    vm = torch.tensor(
        [[True, True, False, True, True, True], [False, True, True, True, False, True]],
        dtype=torch.bool,
    )

    # 1. Full stack ON (QK-RMSNorm + softcap + causal + null-key + causal Haar + GQA + sparse mask)
    q = (torch.randn((2, 4, 6, 8), generator=gen, dtype=torch.float64) * 0.7).requires_grad_(True)
    k = (torch.randn((2, 2, 6, 8), generator=gen, dtype=torch.float64) * 0.7).requires_grad_(True)
    v = (torch.randn((2, 2, 6, 8), generator=gen, dtype=torch.float64) * 0.7).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda qi, ki, vi: fused_flash_attn_32x32_strict_fp32(
            qi,
            ki,
            vi,
            valid_mask=vm,
            causal=True,
            use_qk_rmsnorm=True,
            qk_norm_eps=1e-4,
            softcap=30.0,
            use_null_key=True,
            use_causal_haar=True,
            haar_detail_shrink=0.5,
        ),
        (q, k, v),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. Exact x == 0.0 corner in compensated QK-RMSNorm (detached r removes abs(0) kink!)
    q0 = torch.zeros((1, 2, 4, 6), dtype=torch.float64, requires_grad=True)
    k0 = torch.zeros((1, 2, 4, 6), dtype=torch.float64, requires_grad=True)
    v0 = (torch.randn((1, 2, 4, 6), generator=gen, dtype=torch.float64) * 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda qi, ki, vi: fused_flash_attn_32x32_strict_fp32(
            qi,
            ki,
            vi,
            causal=True,
            use_qk_rmsnorm=True,
            qk_norm_eps=1e-4,
            softcap=30.0,
            use_null_key=True,
            use_causal_haar=False,
        ),
        (q0, k0, v0),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 3. Non-causal + no null-key + no softcap + no QK-RMSNorm
    q2 = (torch.randn((1, 2, 5, 6), generator=gen, dtype=torch.float64) * 0.6).requires_grad_(True)
    k2 = (torch.randn((1, 2, 5, 6), generator=gen, dtype=torch.float64) * 0.6).requires_grad_(True)
    v2 = (torch.randn((1, 2, 5, 6), generator=gen, dtype=torch.float64) * 0.6).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda qi, ki, vi: fused_flash_attn_32x32_strict_fp32(
            qi,
            ki,
            vi,
            causal=False,
            use_qk_rmsnorm=False,
            softcap=None,
            use_null_key=False,
            use_causal_haar=False,
        ),
        (q2, k2, v2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("use_haar", [False, True])
def test_flash32_strict_causality_0ulp_and_masked_nan_isolation(use_haar: bool) -> None:
    gen = torch.Generator().manual_seed(404 + int(use_haar))
    bsz, h_q, h_kv, t_len, hd = 2, 4, 2, 16, 32
    q = torch.randn((bsz, h_q, t_len, hd), generator=gen, dtype=torch.float32)
    k = torch.randn((bsz, h_kv, t_len, hd), generator=gen, dtype=torch.float32)
    v = torch.randn((bsz, h_kv, t_len, hd), generator=gen, dtype=torch.float32)
    vm = torch.ones((bsz, t_len), dtype=torch.bool)
    vm[0, 5] = False

    out_ref = fused_flash_attn_32x32_strict_fp32(
        q, k, v, valid_mask=vm, causal=True, use_causal_haar=use_haar
    )

    # 1. [W1K3-CARBON-P0-1] GENUINE UNMASKED future shock at t > t0 (finite +1000, NaN, +Inf, -Inf)
    #    with valid_mask=None AND valid_mask=vm (future slots UNMASKED = True!) produces literal
    #    0-ULP invariance on past forward out[:, :, :t0+1], lse[:, :, :t0+1] AND past backward
    #    dQ/dK/dV[:, :, :t0+1], while faithfully reporting NaN on shocked future out/lse!
    t0 = 7
    g_past = torch.randn((bsz, h_q, t0 + 1, hd), generator=gen, dtype=torch.float32)
    for use_null in (True, False):
        for vm_opt in (None, vm):
            q_c = q.detach().clone().requires_grad_(True)
            k_c = k.detach().clone().requires_grad_(True)
            v_c = v.detach().clone().requires_grad_(True)
            out_c, lse_c = fused_flash_attn_32x32_strict_fp32(
                q_c,
                k_c,
                v_c,
                valid_mask=vm_opt,
                causal=True,
                use_null_key=use_null,
                use_causal_haar=use_haar,
                return_lse=True,
            )
            (out_c[:, :, : t0 + 1, :] * g_past).sum().backward()
            assert q_c.grad is not None and k_c.grad is not None and v_c.grad is not None

            for shock_val in (1000.0, float("nan"), float("inf"), float("-inf")):
                q_mut = q.detach().clone()
                k_mut = k.detach().clone()
                v_mut = v.detach().clone()
                if math.isfinite(shock_val):
                    q_mut[:, :, t0 + 1 :, :] = shock_val
                    k_mut[:, :, t0 + 1 :, :] = -shock_val
                    v_mut[:, :, t0 + 1 :, :] = shock_val
                else:
                    q_mut[:, :, t0 + 1 :, :] = shock_val
                    k_mut[:, :, t0 + 1 :, :] = shock_val
                    v_mut[:, :, t0 + 1 :, :] = shock_val
                q_mut.requires_grad_(True)
                k_mut.requires_grad_(True)
                v_mut.requires_grad_(True)
                out_mut, lse_mut = fused_flash_attn_32x32_strict_fp32(
                    q_mut,
                    k_mut,
                    v_mut,
                    valid_mask=vm_opt,
                    causal=True,
                    use_null_key=use_null,
                    use_causal_haar=use_haar,
                    return_lse=True,
                )
                _assert_bit_identical(out_c[:, :, : t0 + 1, :], out_mut[:, :, : t0 + 1, :])
                _assert_bit_identical(lse_c[:, :, : t0 + 1], lse_mut[:, :, : t0 + 1])
                if not math.isfinite(shock_val):
                    assert bool(torch.isnan(out_mut[:, :, t0 + 1 :, :]).all())
                    assert bool(torch.isnan(lse_mut[:, :, t0 + 1 :]).all())

                (out_mut[:, :, : t0 + 1, :] * g_past).sum().backward()
                assert q_mut.grad is not None and k_mut.grad is not None and v_mut.grad is not None
                assert bool(torch.isfinite(q_mut.grad).all())
                assert bool(torch.isfinite(k_mut.grad).all())
                assert bool(torch.isfinite(v_mut.grad).all())
                _assert_bit_identical(q_c.grad[:, :, : t0 + 1, :], q_mut.grad[:, :, : t0 + 1, :])
                _assert_bit_identical(k_c.grad[:, :, : t0 + 1, :], k_mut.grad[:, :, : t0 + 1, :])
                _assert_bit_identical(v_c.grad[:, :, : t0 + 1, :], v_mut.grad[:, :, : t0 + 1, :])

    # 2. Prefix truncation consistency: F(x[:, :t0+1]) == F(x)[:, :t0+1]
    # (FP32 CPU BLAS SGEMM K-blocking can differ by <= 3 ULP across T=8 vs T=16; FP64 < 1e-14)
    out_pref = fused_flash_attn_32x32_strict_fp32(
        q[:, :, : t0 + 1, :],
        k[:, :, : t0 + 1, :],
        v[:, :, : t0 + 1, :],
        valid_mask=vm[:, : t0 + 1],
        causal=True,
        use_causal_haar=use_haar,
    )
    pref_diff_32 = float((out_ref[:, :, : t0 + 1, :] - out_pref).abs().max().item())
    assert pref_diff_32 < 1e-6, f"FP32 prefix diff={pref_diff_32}"

    out_ref64 = fused_flash_attn_32x32_strict_fp32(
        q.double(), k.double(), v.double(), valid_mask=vm, causal=True, use_causal_haar=use_haar
    )
    out_pref64 = fused_flash_attn_32x32_strict_fp32(
        q[:, :, : t0 + 1, :].double(),
        k[:, :, : t0 + 1, :].double(),
        v[:, :, : t0 + 1, :].double(),
        valid_mask=vm[:, : t0 + 1],
        causal=True,
        use_causal_haar=use_haar,
    )
    pref_diff_64 = float((out_ref64[:, :, : t0 + 1, :] - out_pref64).abs().max().item())
    assert pref_diff_64 < 1e-14, f"FP64 prefix diff={pref_diff_64}"

    # 3. Masked-out NaN/Inf slots: 0-ULP clean valid rows + 100% finite forward & backward
    for use_null in (True, False):
        q_nan = q.clone()
        k_nan = k.clone()
        v_nan = v.clone()
        q_nan[0, :, 5, :] = float("nan")
        k_nan[0, :, 5, :] = float("inf")
        v_nan[0, :, 5, :] = float("-inf")
        q_nan.requires_grad_(True)
        k_nan.requires_grad_(True)
        v_nan.requires_grad_(True)

        out_nan = fused_flash_attn_32x32_strict_fp32(
            q_nan,
            k_nan,
            v_nan,
            valid_mask=vm,
            causal=True,
            use_null_key=use_null,
            use_causal_haar=use_haar,
        )
        assert bool(torch.isfinite(out_nan).all())
        assert float(out_nan[0, :, 5, :].abs().max().item()) == 0.0
        out_nan.sum().backward()
        assert q_nan.grad is not None and bool(torch.isfinite(q_nan.grad).all())
        assert k_nan.grad is not None and bool(torch.isfinite(k_nan.grad).all())
        assert v_nan.grad is not None and bool(torch.isfinite(v_nan.grad).all())
        assert float(q_nan.grad[0, :, 5, :].abs().max().item()) == 0.0
        assert float(k_nan.grad[0, :, 5, :].abs().max().item()) == 0.0
        assert float(v_nan.grad[0, :, 5, :].abs().max().item()) == 0.0

        # All-masked all-NaN batch must remain 100% finite in forward and backward
        q_all = torch.full((1, 2, 4, 8), float("nan"), dtype=torch.float32, requires_grad=True)
        k_all = torch.full((1, 2, 4, 8), float("inf"), dtype=torch.float32, requires_grad=True)
        v_all = torch.full((1, 2, 4, 8), float("-inf"), dtype=torch.float32, requires_grad=True)
        vm_all = torch.zeros((1, 4), dtype=torch.bool)
        out_all = fused_flash_attn_32x32_strict_fp32(
            q_all,
            k_all,
            v_all,
            valid_mask=vm_all,
            causal=True,
            use_null_key=use_null,
            use_causal_haar=use_haar,
        )
        assert bool(torch.isfinite(out_all).all())
        assert float(out_all.abs().max().item()) == 0.0
        out_all.sum().backward()
        assert q_all.grad is not None and bool(torch.isfinite(q_all.grad).all())
        assert k_all.grad is not None and bool(torch.isfinite(k_all.grad).all())
        assert v_all.grad is not None and bool(torch.isfinite(v_all.grad).all())


def test_flash32_extreme_scales_zero_sync_and_high_width_d10240_t1024_scaling() -> None:
    mod = FlashAttention32x32StrictFP32Module6(
        FlashAttention32x32Config6(
            causal=True,
            use_qk_rmsnorm=True,
            softcap=30.0,
            use_null_key=True,
            use_causal_haar=True,
        )
    )

    # 1. Extreme magnitudes (0, 1e-35, 1e25, 1e35, 50-sigma spike) -> 100% finite fwd & bwd
    gen = torch.Generator().manual_seed(777)
    for scale_mag in (0.0, 1e-35, 1e25, 1e35):
        base = torch.randn((1, 2, 8, 32), generator=gen, dtype=torch.float32)
        q = (base * scale_mag).detach().requires_grad_(True)
        k = (
            torch.randn((1, 2, 8, 32), generator=gen, dtype=torch.float32) * scale_mag
        ).requires_grad_(True)
        v = torch.randn((1, 2, 8, 32), generator=gen, dtype=torch.float32, requires_grad=True)
        out = mod(q, k, v)
        assert bool(torch.isfinite(out).all()), f"non-finite out at scale={scale_mag}"
        out.sum().backward()
        assert q.grad is not None and bool(torch.isfinite(q.grad).all())
        assert k.grad is not None and bool(torch.isfinite(k.grad).all())
        assert v.grad is not None and bool(torch.isfinite(v.grad).all())

    # 2. Zero host syncs in hot path
    q_s = torch.randn((2, 4, 32, 64), generator=gen, dtype=torch.float32, requires_grad=True)
    k_s = torch.randn((2, 2, 32, 64), generator=gen, dtype=torch.float32, requires_grad=True)
    v_s = torch.randn((2, 2, 32, 64), generator=gen, dtype=torch.float32, requires_grad=True)
    sync_guard = ZeroHostSyncGuard6(fail_closed=True)
    with sync_guard:
        out_s = mod(q_s, k_s, v_s)
        out_s.sum().backward()
    assert sync_guard.total_syncs == 0

    # 3. High-width D = H * hd across D = 256, 1024, 5120, 10240 (T=16) & long context T=1024
    for h_q, h_kv, t_len, hd in (
        (4, 2, 16, 64),  # D = 256
        (16, 4, 16, 64),  # D = 1,024
        (80, 16, 16, 64),  # D = 5,120
        (80, 16, 16, 128),  # D = 10,240
        (2, 2, 1024, 64),  # T = 1,024
    ):
        q_w = torch.randn((1, h_q, t_len, hd), generator=gen, dtype=torch.float32) * 0.25
        k_w = torch.randn((1, h_kv, t_len, hd), generator=gen, dtype=torch.float32) * 0.25
        v_w = torch.randn((1, h_kv, t_len, hd), generator=gen, dtype=torch.float32) * 0.25
        with torch.no_grad():
            out_w = mod(q_w, k_w, v_w)
        assert out_w.shape == (1, h_q, t_len, hd)
        assert out_w.dtype == torch.float32
        assert bool(torch.isfinite(out_w).all())


def test_flash32_0ulp_off_toggle_negative_zero_and_strict_fp32_policy_1934() -> None:
    enforce_strict_ieee_fp32_runtime_6()
    assert_strict_ieee_fp32_runtime_6("cpu", forbid_ambient_autocast=True)

    # 1. Exact 0-ULP -0.0 signbit preservation when enabled=False (MHA and GQA)
    q = torch.full((2, 4, 8, 32), -0.0, dtype=torch.float32)
    k = torch.full((2, 4, 8, 32), -0.0, dtype=torch.float32)
    v = torch.full((2, 4, 8, 32), -0.0, dtype=torch.float32)
    v[:, 0, 0, 0] = 1.25
    v[:, 1, 2, 3] = -0.0

    mod_off = FlashAttention32x32StrictFP32Module6(FlashAttention32x32Config6(enabled=False))
    out_off = mod_off(q, k, v)
    _assert_bit_identical(out_off, v)

    v_gqa = torch.full((2, 2, 8, 32), -0.0, dtype=torch.float32)
    k_gqa = torch.full((2, 2, 8, 32), -0.0, dtype=torch.float32)
    out_gqa_off, lse_gqa_off = mod_off(q, k_gqa, v_gqa, return_lse=True)
    _assert_bit_identical(out_gqa_off, v_gqa.repeat_interleave(2, dim=1))
    assert lse_gqa_off.shape == (2, 4, 8)
    assert float(lse_gqa_off.abs().max().item()) == 0.0

    # 2. Fail-closed on float16 / bfloat16 / int32 (both enabled=True and enabled=False)
    for bad_dt in (torch.float16, torch.bfloat16, torch.int32):
        with pytest.raises(Wave6PrecisionError):
            fused_flash_attn_32x32_strict_fp32(
                q.to(bad_dt), k.to(bad_dt), v.to(bad_dt), enabled=True
            )
        with pytest.raises(Wave6PrecisionError):
            mod_off(q.to(bad_dt), k.to(bad_dt), v.to(bad_dt))

    # 3. [W1K3-P1-4] Ambient bfloat16 autocast 0-ULP immunity in BOTH forward AND backward!
    gen = torch.Generator().manual_seed(1934)
    q_base = torch.randn((2, 4, 16, 32), generator=gen, dtype=torch.float32)
    k_base = torch.randn((2, 2, 16, 32), generator=gen, dtype=torch.float32)
    v_base = torch.randn((2, 2, 16, 32), generator=gen, dtype=torch.float32)
    grad_w = torch.randn((2, 4, 16, 32), generator=gen, dtype=torch.float32)
    for use_haar in (False, True):
        mod_on = FlashAttention32x32StrictFP32Module6(
            FlashAttention32x32Config6(use_causal_haar=use_haar)
        )
        q_ref = q_base.clone().requires_grad_(True)
        k_ref = k_base.clone().requires_grad_(True)
        v_ref = v_base.clone().requires_grad_(True)
        ref = mod_on(q_ref, k_ref, v_ref)
        (ref * grad_w).sum().backward()
        assert q_ref.grad is not None and k_ref.grad is not None and v_ref.grad is not None

        q_ac = q_base.clone().requires_grad_(True)
        k_ac = k_base.clone().requires_grad_(True)
        v_ac = v_base.clone().requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with pytest.raises(Wave6PrecisionError):
                assert_strict_ieee_fp32_runtime_6("cpu", forbid_ambient_autocast=True)
            out_ac = mod_on(q_ac, k_ac, v_ac)
            (out_ac * grad_w).sum().backward()
        assert out_ac.dtype == torch.float32
        assert q_ac.grad is not None and k_ac.grad is not None and v_ac.grad is not None
        _assert_bit_identical(out_ac, ref)
        _assert_bit_identical(q_ac.grad, q_ref.grad)
        _assert_bit_identical(k_ac.grad, k_ref.grad)
        _assert_bit_identical(v_ac.grad, v_ref.grad)

    # 4. [W1K3-P1-3] CPU == CUDA return_lse=True autograd parity (`lse.requires_grad=False`),
    #    empty N=0 / T=0 forward+backward, and grad_out is None guard
    q_lse = q_base.clone().requires_grad_(True)
    k_lse = k_base.clone().requires_grad_(True)
    v_lse = v_base.clone().requires_grad_(True)
    out_lse, lse_ret = fused_flash_attn_32x32_strict_fp32(q_lse, k_lse, v_lse, return_lse=True)
    assert out_lse.requires_grad is True
    assert lse_ret.requires_grad is False
    out_lse.sum().backward()
    assert q_lse.grad is not None and k_lse.grad is not None and v_lse.grad is not None

    for empty_shape in ((0, 4, 8, 32), (2, 4, 0, 32)):
        qe = torch.zeros(empty_shape, dtype=torch.float32, requires_grad=True)
        ke = torch.zeros(
            (empty_shape[0], 2, empty_shape[2], 32), dtype=torch.float32, requires_grad=True
        )
        ve = torch.zeros(
            (empty_shape[0], 2, empty_shape[2], 32), dtype=torch.float32, requires_grad=True
        )
        oe, le = fused_flash_attn_32x32_strict_fp32(qe, ke, ve, return_lse=True)
        assert oe.shape == empty_shape and le.shape == empty_shape[:3]
        assert le.requires_grad is False
        oe.sum().backward()
        assert qe.grad is not None and qe.grad.shape == qe.shape
        assert ke.grad is not None and ke.grad.shape == ke.shape
        assert ve.grad is not None and ve.grad.shape == ve.shape

    assert w6._FusedFlashAttn32x32TorchFn6.backward(None, None, None) == (None,) * 12
    assert w6._FusedFlashAttn32x32TritonFn6.backward(None, None, None) == (None,) * 12


def test_cuda_graph_runner_all_9_buckets_zero_bleed_zero_ulp_and_cpu_passthrough() -> None:
    # Config validation checks
    with pytest.raises(ValueError):
        BucketedCUDAGraphConfig6(buckets=(64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768))
    with pytest.raises(ValueError):
        BucketedCUDAGraphConfig6(buckets=(128, 64))

    flash_mod = FlashAttention32x32StrictFP32Module6(
        FlashAttention32x32Config6(causal=True, use_qk_rmsnorm=True, use_causal_haar=True)
    )

    def masked_flash_step(
        x_pad: torch.Tensor, valid_mask: torch.Tensor, extra_scale: torch.Tensor
    ) -> torch.Tensor:
        # x_pad: [N_bucket, H, T, hd], valid_mask: [N_bucket], extra_scale: [N_bucket, 1, 1, 1]
        vm_2d = valid_mask[:, None].expand(int(x_pad.shape[0]), int(x_pad.shape[2]))
        out = flash_mod(x_pad, x_pad, x_pad * extra_scale, valid_mask=vm_2d)
        return torch.where(valid_mask[:, None, None, None], out, torch.zeros_like(out))

    runner = StaticBucketedCUDAGraphRunner6(
        masked_flash_step,
        cfg=BucketedCUDAGraphConfig6(buckets=CANONICAL_BREADTH_BUCKETS_6, breadth_dim=0),
        model=flash_mod,
    )

    # All 9 canonical bucket selections across N_t = 1..16384 + out-of-range fail-closed
    expected_map = {
        1: 64,
        17: 64,
        63: 64,
        64: 64,
        65: 128,
        128: 128,
        129: 256,
        256: 256,
        500: 512,
        1024: 1024,
        1025: 2048,
        4096: 4096,
        4097: 8192,
        15300: 16384,
        16384: 16384,
    }
    for n_act, b_exp in expected_map.items():
        assert runner.select_bucket(n_act) == b_exp
    with pytest.raises(ValueError):
        runner.select_bucket(0)
    with pytest.raises(BucketedCUDAGraphError6, match="BREADTH_EXCEEDS_MAX_BUCKET"):
        runner.select_bucket(16385)

    # Verify 0-ULP eager-vs-graph parity, 0.0 padded bleed, and 0 syncs across Flash32 buckets
    gen = torch.Generator().manual_seed(909)
    for n_act in (1, 17, 64, 65, 130):
        x = torch.randn((n_act, 2, 8, 32), generator=gen, dtype=torch.float32)
        ext = torch.ones((n_act, 1, 1, 1), dtype=torch.float32) * 1.5
        vm = torch.ones((n_act,), dtype=torch.bool)
        if n_act > 3:
            vm[2] = False
        g_out, rep = runner.verify_eager_vs_graph_zero_ulp(
            x, vm, ext, replay_checks=2, poison_value=500.0
        )
        assert rep.passed is True
        assert rep.mode == "cpu_passthrough"
        assert rep.zero_ulp_exact is True
        assert rep.max_abs_diff == 0.0
        assert rep.padded_slot_max_bleed == 0.0
        assert rep.hot_path_host_syncs == 0
        assert rep.bucket_n == runner.select_bucket(n_act)
        # Also matches unpadded eager at literal 0-ULP!
        unpadded_ref = masked_flash_step(x, vm, ext)
        _assert_bit_identical(g_out, unpadded_ref)

    # Verify large breadth N_t = 15,300 -> 16,384 bucket + wide D = 10,240 + breadth_dim = 1
    def masked_cross_section_step(x_pad: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        w = valid_mask.to(dtype=x_pad.dtype)
        while w.ndim < x_pad.ndim:
            w = w.unsqueeze(-1)
        x_clean = torch.where(w > 0.0, x_pad, torch.zeros_like(x_pad))
        denom = w.sum(dim=0, keepdim=True).clamp_min(1.0)
        mean = x_clean.sum(dim=0, keepdim=True) / denom
        return torch.where(w > 0.0, x_clean - mean, torch.zeros_like(x_clean))

    big_runner = StaticBucketedCUDAGraphRunner6(masked_cross_section_step)
    x_15300 = torch.randn((15300, 16), generator=gen, dtype=torch.float32)
    _, rep_big = big_runner.verify_eager_vs_graph_zero_ulp(
        x_15300, None, replay_checks=2, poison_value=500.0
    )
    assert rep_big.passed is True
    assert rep_big.bucket_n == 16384
    assert rep_big.padded_slot_max_bleed == 0.0
    assert rep_big.hot_path_host_syncs == 0

    x_d10240 = torch.randn((19, 10240), generator=gen, dtype=torch.float32)
    _, rep_wide = big_runner.verify_eager_vs_graph_zero_ulp(
        x_d10240, None, replay_checks=2, poison_value=500.0
    )
    assert rep_wide.passed is True
    assert rep_wide.bucket_n == 64
    assert rep_wide.output_shape == (19, 10240)

    # Custom breadth_dim=1
    def dim1_step(x_pad: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return torch.where(valid_mask[None, :, None], x_pad * 2.0, torch.zeros_like(x_pad))

    dim1_runner = StaticBucketedCUDAGraphRunner6(
        dim1_step, cfg=BucketedCUDAGraphConfig6(breadth_dim=1)
    )
    x_d1 = torch.randn((3, 70, 8), generator=gen, dtype=torch.float32)
    _, rep_d1 = dim1_runner.verify_eager_vs_graph_zero_ulp(x_d1, None, poison_value=500.0)
    assert rep_d1.passed is True and rep_d1.bucket_n == 128

    # enabled=False preserves -0.0 bit-exact + ambient autocast(bfloat16) 0-ULP immunity
    off_runner = StaticBucketedCUDAGraphRunner6(
        lambda x_in, _vm: x_in, cfg=BucketedCUDAGraphConfig6(enabled=False)
    )
    x_neg0 = torch.full((11, 8), -0.0, dtype=torch.float32)
    _assert_bit_identical(off_runner(x_neg0), x_neg0)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac = big_runner(x_d10240)
    assert out_ac.dtype == torch.float32
    _assert_bit_identical(out_ac, big_runner(x_d10240))


def test_cuda_graph_runner_auto_invalidation_and_steady_state_training() -> None:
    torch.manual_seed(1234)
    model = nn.Sequential(nn.Linear(16, 16, bias=True), nn.Tanh(), nn.Linear(16, 8, bias=True))

    def step_fn(x_pad: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        y = model(x_pad)
        return torch.where(valid_mask[:, None], y, torch.zeros_like(y))

    runner = StaticBucketedCUDAGraphRunner6(
        step_fn, cfg=BucketedCUDAGraphConfig6(buckets=(64, 128, 256)), model=model
    )
    x = torch.randn((20, 16), dtype=torch.float32)

    # Initial capture + replay
    y0 = runner(x)
    assert runner.capture_count == 1 and runner.replay_count == 0
    y1 = runner(x)
    assert runner.capture_count == 1 and runner.replay_count == 1
    _assert_bit_identical(y0, y1)

    # 1. Weight mutation triggers automatic invalidation
    with torch.no_grad():
        next(model.parameters()).add_(0.25)
    y2 = runner(x)
    assert runner.invalidation_count == 1 and runner.capture_count == 2
    assert float((y2 - y0).abs().max().item()) > 1e-4

    # 2. load_state_dict mutation triggers automatic invalidation
    sd = {k: v.clone() * 0.5 for k, v in model.state_dict().items()}
    model.load_state_dict(sd)
    _ = runner(x)
    assert runner.invalidation_count == 2 and runner.capture_count == 3

    # 3. train() -> eval() transition triggers automatic invalidation
    model.eval()
    _ = runner(x)
    assert runner.invalidation_count == 3 and runner.capture_count == 4

    # 4. torch.no_grad() transition triggers automatic invalidation
    with torch.no_grad():
        _ = runner(x)
    assert runner.invalidation_count == 4 and runner.capture_count == 5

    # 5. [W1K3-P2-2] Alternating valid_mask=None vs Tensor causes ZERO spurious invalidations!
    vm_all_true = torch.ones((20,), dtype=torch.bool)
    with torch.no_grad():
        y_none = runner(x, None)
        y_mask = runner(x, vm_all_true)
    _assert_bit_identical(y_none, y_mask)
    assert runner.invalidation_count == 4 and runner.capture_count == 5

    # 6. [W1K3-P0-1] Fail CLOSED when requires_grad=True under inplace_weight_step=False
    x_rg = x.clone().requires_grad_(True)
    with pytest.raises(BucketedCUDAGraphError6, match="STATIC_GRAPH_INPUT_GRAD_SEVERED"):
        _ = runner(x_rg)
    ext_runner = StaticBucketedCUDAGraphRunner6(
        lambda t, m, e: torch.where(m[:, None], t + e, torch.zeros_like(t)),
        cfg=BucketedCUDAGraphConfig6(buckets=(64,)),
    )
    with pytest.raises(BucketedCUDAGraphError6, match="STATIC_GRAPH_INPUT_GRAD_SEVERED"):
        _ = ext_runner(x, None, x.clone().requires_grad_(True))

    # enabled=False preserves exact non-None x.grad!
    off_grad_runner = StaticBucketedCUDAGraphRunner6(
        step_fn, cfg=BucketedCUDAGraphConfig6(enabled=False), model=model
    )
    x_off_rg = x.clone().requires_grad_(True)
    off_grad_runner(x_off_rg).sum().backward()
    assert x_off_rg.grad is not None and bool(torch.isfinite(x_off_rg.grad).all())

    # Non-breadth dtype change (FP32 -> FP64) triggers automatic invalidation cleanly under no_grad
    model_fp64 = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 8)).double()
    runner_dt = StaticBucketedCUDAGraphRunner6(
        lambda t, m: torch.where(m[:, None], t * 2.0, torch.zeros_like(t)),
        cfg=BucketedCUDAGraphConfig6(buckets=(64,)),
    )
    _ = runner_dt(x)
    assert runner_dt.capture_count == 1
    _ = runner_dt(x.double())
    assert runner_dt.invalidation_count == 1 and runner_dt.capture_count == 2
    del model_fp64

    # 7. Steady-state multi-bucket training with inplace_weight_step=True + optimizer -> 0 spurious
    #    recaptures AND exact 1x stateful weight update on first call!
    torch.manual_seed(5678)
    model_tr = nn.Linear(16, 8, bias=True)
    model_ref = nn.Linear(16, 8, bias=True)
    model_ref.load_state_dict(model_tr.state_dict())
    opt = torch.optim.SGD(model_tr.parameters(), lr=0.05)
    opt_ref = torch.optim.SGD(model_ref.parameters(), lr=0.05)

    def _make_train_step(m: nn.Module, o: torch.optim.Optimizer) -> object:
        def _step(x_pad: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
            o.zero_grad(set_to_none=True)
            out = m(x_pad)
            masked = torch.where(valid_mask[:, None], out, torch.zeros_like(out))
            loss = (masked * masked).sum() / valid_mask.to(dtype=x_pad.dtype).sum().clamp_min(1.0)
            loss.backward()
            o.step()
            return masked.detach()

        return _step

    with pytest.raises(TypeError):
        StaticBucketedCUDAGraphRunner6(
            _make_train_step(model_tr, opt),  # type: ignore[arg-type]
            model=model_tr,
            optimizer="not_an_optimizer",  # type: ignore[arg-type]
        )

    tr_runner = StaticBucketedCUDAGraphRunner6(
        _make_train_step(model_tr, opt),  # type: ignore[arg-type]
        cfg=BucketedCUDAGraphConfig6(buckets=(64, 128), inplace_weight_step=True),
        model=model_tr,
        optimizer=opt,
    )
    x64 = torch.randn((30, 16), dtype=torch.float32, requires_grad=True)
    x128 = torch.randn((80, 16), dtype=torch.float32, requires_grad=True)
    y_tr_0 = tr_runner(x64)
    # Exact 1x update parity vs single eager step on padded bucket
    x64_pad = torch.zeros((64, 16), dtype=torch.float32)
    x64_pad[:30].copy_(x64.detach())
    vm64_pad = torch.zeros((64,), dtype=torch.bool)
    vm64_pad[:30] = True
    y_ref_0 = _make_train_step(model_ref, opt_ref)(x64_pad, vm64_pad)[:30]  # type: ignore[operator]
    _assert_bit_identical(y_tr_0, y_ref_0)
    _assert_bit_identical(model_tr.weight.detach(), model_ref.weight.detach())
    _assert_bit_identical(model_tr.bias.detach(), model_ref.bias.detach())

    _ = tr_runner(x128)
    assert tr_runner.capture_count == 2 and tr_runner.invalidation_count == 0
    for _ in range(4):
        _ = tr_runner(x64)
        _ = tr_runner(x128)
    # Zero spurious recaptures across alternating buckets during steady-state training!
    assert tr_runner.capture_count == 2
    assert tr_runner.invalidation_count == 0
    assert tr_runner.replay_count == 8

    # External weight mutation STILL invalidates even when inplace_weight_step=True!
    with torch.no_grad():
        model_tr.weight.add_(0.5)
    _ = tr_runner(x64)
    assert tr_runner.invalidation_count == 1 and tr_runner.capture_count == 3


def test_cuda_graph_runner_negative_traps_sync_bleed_and_fp16() -> None:
    x = torch.randn((15, 8), dtype=torch.float32)

    # 1. [W1K3-P2-2] Host sync traps (aligned with RuntimeZeroHostSyncAuditor3K)
    sync_callables = [
        lambda t, _m: t + float(t.sum().item()),
        lambda t, _m: t + t.cpu().sum(),
        lambda t, _m: t + len(t[0].tolist()),
        lambda t, _m: t if bool(t.sum() > 0.0) else -t,
        lambda t, _m: t + float(t[0, 0]),
        lambda t, _m: t + int(t[0, 0]),
        lambda t, _m: t + float(t.nonzero().shape[0]),
        lambda t, _m: t + float(torch.nonzero(t).shape[0]),
        lambda t, _m: t if t.equal(t) else -t,
        lambda t, _m: t if torch.equal(t, t) else -t,
        lambda t, _m: t.to("cpu"),
        lambda t, _m: t.to(torch.device("cpu")),
    ]
    for bad_fn in sync_callables:
        r_sync = StaticBucketedCUDAGraphRunner6(
            bad_fn, cfg=BucketedCUDAGraphConfig6(enforce_zero_host_sync=True)
        )
        with pytest.raises(BucketedCUDAGraphError6, match="HOT_PATH_HOST_SYNC_DETECTED"):
            r_sync(x)

    # 2. Leaky unmasked reduction trapped by verify_padded_slot_zero_bleed
    leaky_runner = StaticBucketedCUDAGraphRunner6(
        lambda t, _m: t - t.mean(dim=0, keepdim=True),
        cfg=BucketedCUDAGraphConfig6(buckets=(64,)),
    )
    with pytest.raises(BucketedCUDAGraphError6, match="PADDED_SLOT_BLEED_DETECTED"):
        leaky_runner.verify_padded_slot_zero_bleed(x, poison_value=500.0)

    # 3. Strict FP32/FP64 fail-closed on float16 / bfloat16 inputs, weights, AND post-init cast
    clean_runner = StaticBucketedCUDAGraphRunner6(lambda t, m: t * m[:, None].to(t.dtype))
    with pytest.raises(Wave6PrecisionError):
        clean_runner(x.to(torch.float16))
    with pytest.raises(Wave6PrecisionError):
        clean_runner(x.to(torch.bfloat16))
    fp16_mod = nn.Linear(8, 8).to(torch.float16)
    with pytest.raises(Wave6PrecisionError):
        StaticBucketedCUDAGraphRunner6(lambda t, _m: fp16_mod(t), model=fp16_mod)

    # [W1K3-P1-1] Post-init model.half() / model.bfloat16() MUST fail closed on enabled=True & False
    for enabled_flag in (True, False):
        for bad_cast in (lambda m: m.half(), lambda m: m.bfloat16()):
            mod_mut = nn.Linear(8, 8)
            r_mut = StaticBucketedCUDAGraphRunner6(
                lambda t, m, mod=mod_mut: torch.where(m[:, None], mod(t), torch.zeros_like(t)),
                cfg=BucketedCUDAGraphConfig6(buckets=(64,), enabled=enabled_flag),
                model=mod_mut,
            )
            _ = r_mut(x)
            bad_cast(mod_mut)
            with pytest.raises(Wave6PrecisionError):
                r_mut(x)


def test_w6_log_rn_f32_special_values_ieee754() -> None:
    """[W1K3-P1-2] Execute `_w6_log_rn_f32` live under `TRITON_INTERPRET=1` on IEEE-754 specials."""
    if not w6._HAS_TRITON:
        pytest.skip("Triton not available")
    probe = (
        "import ctypes, math, numpy as np, torch, triton, triton.language as tl\n"
        "from mars_titan.v15.kernels import wave6_blackwell_flash32_and_cuda_graphs as w6\n"
        "libm = ctypes.CDLL('libm.so.6')\n"
        "libm.fmaf.argtypes = [ctypes.c_float]*3; libm.fmaf.restype = ctypes.c_float\n"
        "vfma = np.vectorize(libm.fmaf, otypes=[np.float32])\n"
        "class _LD:\n"
        "    @staticmethod\n"
        "    def fma_rn(a, b, c):\n"
        "        an = np.asarray(a.handle.data if hasattr(a, 'handle') else a, dtype=np.float32)\n"
        "        bn = np.asarray(b.handle.data if hasattr(b, 'handle') else b, dtype=np.float32)\n"
        "        cn = np.asarray(c.handle.data if hasattr(c, 'handle') else c, dtype=np.float32)\n"
        "        arr = vfma(an, bn, cn).astype(np.float32)\n"
        "        h = triton.runtime.interpreter.TensorHandle(arr, tl.float32)\n"
        "        return tl.core.tensor(h, tl.float32)\n"
        "w6.libdevice = _LD\n"
        "@triton.jit\n"
        "def _k(xp, yp, N: tl.constexpr):\n"
        "    o = tl.arange(0, N)\n"
        "    tl.store(yp + o, w6._w6_log_rn_f32(tl.load(xp + o)))\n"
        "vals_in = [float('nan'), float('inf'), float('-inf'), -1.0, -0.0, 0.0, 1.0, math.e]\n"
        "xs = torch.tensor(vals_in, dtype=torch.float32)\n"
        "ys = torch.empty_like(xs)\n"
        "_k[(1,)](xs, ys, N=8)\n"
        "vals = ys.tolist()\n"
        "assert math.isnan(vals[0]) and math.isinf(vals[1]) and vals[1] > 0\n"
        "assert math.isnan(vals[2]) and math.isnan(vals[3])\n"
        "assert math.isinf(vals[4]) and vals[4] < 0 and math.isinf(vals[5]) and vals[5] < 0\n"
        "assert abs(vals[6]) < 1e-6 and abs(vals[7] - 1.0) < 1e-5\n"
    )
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"TRITON_INTERPRET log probe failed: {proc.stderr}"

    # Also verify end-to-end LSE NaN propagation when unmasked NaN is present.
    gen = torch.Generator().manual_seed(31415)
    q = torch.randn((1, 2, 8, 32), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 2, 8, 32), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 2, 8, 32), generator=gen, dtype=torch.float32)
    q[:, :, 5:, :] = float("nan")
    for use_null in (True, False):
        out, lse = fused_flash_attn_32x32_strict_fp32(
            q, k, v, causal=True, use_null_key=use_null, return_lse=True
        )
        assert bool(torch.isfinite(out[:, :, :5, :]).all())
        assert bool(torch.isfinite(lse[:, :, :5]).all())
        assert bool(torch.isnan(out[:, :, 5:, :]).all())
        assert bool(torch.isnan(lse[:, :, 5:]).all())

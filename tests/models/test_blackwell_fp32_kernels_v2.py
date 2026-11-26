"""Comprehensive CPU + AOT Blackwell tests for `blackwell_fp32_kernels_v2.py` (`#452` + `#454`).

Covers:
  1. Static hygiene: `audit_zero_host_syncs == 0`, `0` runtime `torch.tensor()`, and strict
     exclusion of quarantined `CUDAGraphStaticStepRunner`.
  2. Live `TorchDispatchMode` `0` host-device syncs across all 3 kernels (fwd + bwd).
  3. `#452` P1 regression (`k1`): `AssociativeDeltaScanV2.forward_session_with_asset_ids` with
     OOB `-1` / `cap + 5` IDs following `asset_id=0` produces bit-exact `0.0` diff on `bank[0]`.
  4. `#452` P1 + P2 regression (`k2`): `fused_unitary_rotor_gate_readout` with `logits[i, m] = NaN`
     and `x[i, m] = NaN` under BOTH `present_mask=None` and `present_mask=True` produces exact
     finite `y`, `dx`, `drotor`, `dlogits`, `dgamma` (zero `0 * NaN` poisoning!).
  5. Strict `< t` temporal causality (`k1`), shift/cancellation/permutation equivariance (`k3`),
     unitary norm isometry & exact conjugate invertibility (`k2`).
  6. FP64 `gradcheck` & 2nd-order `gradgradcheck` across ALL 3 kernels.
  7. Uncapped full-universe `N = 6,000` linear `O(N)` scaling & `32,768` canonical asset IDs.
  8. CPU-only Triton AOT `cubin` compilation check for BOTH `sm_120` (RTX PRO 6000) and `sm_121`
     (DGX GB10) verifying `<= 98,304 B` SMEM and `0` local register spills / `0` `atom.` ops.
  9. Guarded `@pytest.mark.cuda` live strict-`FP32` Triton-vs-PyTorch parity test.
"""

from __future__ import annotations

import ast
import statistics
import time
from pathlib import Path

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs import blackwell_fp32_kernels_v2 as bkv2
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs

_MOD_PATH = Path(bkv2.__file__).resolve()


class _HostSyncDetector(TorchDispatchMode):
    """Detects any host-device synchronization op inside live tensor execution."""

    _SYNC_OPS = frozenset(
        {
            "aten._local_scalar_dense.default",
            "aten.item.default",
            "aten.nonzero.default",
            "aten.to_list.default",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self.sync_hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        op_name = str(func)
        if op_name in self._SYNC_OPS:
            self.sync_hits.append(op_name)
        return func(*args, **(kwargs or {}))


def test_static_zero_sync_zero_runtime_torch_tensor_and_quarantine() -> None:
    """Verify 0 host-sync findings, 0 runtime `torch.tensor(`, and no quarantined CUDA graph."""
    src = _MOD_PATH.read_text(encoding="utf-8")
    audit = audit_zero_host_syncs(_MOD_PATH)
    assert audit["clean"] is True, audit
    assert audit["total_findings"] == 0, audit

    # Zero runtime torch.tensor(...) AST calls anywhere in module code
    tree = ast.parse(src, filename=str(_MOD_PATH))
    tensor_calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "tensor"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
        ):
            tensor_calls.append(node.lineno)
    assert tensor_calls == [], f"Unexpected runtime torch.tensor() at lines: {tensor_calls}"

    # CUDAGraphStaticStepRunner MUST remain strictly excluded (quarantined per #452)
    assert not hasattr(bkv2, "CUDAGraphStaticStepRunner")
    assert "class CUDAGraphStaticStepRunner" not in src


def test_k1_oob_asset_ids_never_clobber_valid_asset_zero_regression() -> None:
    """#452 P1 regression: OOB `-1` / `>= cap` IDs after `asset_id=0` MUST NOT clobber `bank[0]`."""
    torch.manual_seed(11)
    mod = bkv2.AssociativeDeltaScanV2(
        hidden_dim=16, num_heads=4, canonical_capacity=64, use_triton=False
    )
    bank0 = torch.randn(64, 4, 4, 4, dtype=torch.float32)

    x_clean = torch.randn(3, 16, dtype=torch.float32)
    ids_clean = torch.tensor([0, 5, 12], dtype=torch.long)
    out_clean, bank_clean = mod.forward_session_with_asset_ids(
        x_clean, ids_clean, canonical_state=bank0.clone()
    )

    # Append OOB IDs (-1 and cap + 9) AFTER valid asset_id=0 (exact #452 reproducer!)
    x_oob = torch.cat([x_clean, torch.randn(2, 16, dtype=torch.float32)], dim=0)
    ids_oob = torch.tensor([0, 5, 12, -1, 73], dtype=torch.long)
    out_oob, bank_oob = mod.forward_session_with_asset_ids(
        x_oob, ids_oob, canonical_state=bank0.clone()
    )

    # Bit-exact 0.0 difference on asset_id=0 and every other valid slot!
    assert float((bank_clean[0] - bank_oob[0]).abs().max().item()) == 0.0
    assert float((bank_clean - bank_oob).abs().max().item()) == 0.0
    assert float((out_clean - out_oob[:3]).abs().max().item()) == 0.0
    assert torch.isfinite(out_oob).all()
    assert torch.isfinite(bank_oob).all()

    # Masked duplicate of asset_id=0 MUST NOT clobber unmasked asset_id=0 either
    x_dup = torch.cat([x_clean, torch.randn(1, 16, dtype=torch.float32)], dim=0)
    ids_dup = torch.tensor([0, 5, 12, 0], dtype=torch.long)
    vm_dup = torch.tensor([True, True, True, False], dtype=torch.bool)
    _, bank_dup = mod.forward_session_with_asset_ids(
        x_dup, ids_dup, canonical_state=bank0.clone(), valid_mask=vm_dup
    )
    assert float((bank_clean[0] - bank_dup[0]).abs().max().item()) == 0.0


def test_k1_strict_causality_and_gradcheck_gradgradcheck() -> None:
    """Verify strict `< t` causality, masked NaN immunity, and FP64 1st/2nd-order gradcheck."""
    torch.manual_seed(22)
    b, t_len, h, dk, dv = 2, 10, 2, 4, 4
    q = torch.randn(b, t_len, h, dk, dtype=torch.float32)
    k = torch.randn(b, t_len, h, dk, dtype=torch.float32)
    v = torch.randn(b, t_len, h, dv, dtype=torch.float32)
    alpha = torch.sigmoid(torch.randn(b, t_len, h, dtype=torch.float32))
    beta = 1.5 * torch.sigmoid(torch.randn(b, t_len, h, dtype=torch.float32))

    y_ref, _ = bkv2.fused_associative_delta_scan(q, k, v, alpha, beta, use_triton=False)
    t_cut = 5
    q_mut, k_mut, v_mut = q.clone(), k.clone(), v.clone()
    q_mut[:, t_cut:] = 99.0
    k_mut[:, t_cut:] = -77.0
    v_mut[:, t_cut:] = 55.0
    y_mut, _ = bkv2.fused_associative_delta_scan(q_mut, k_mut, v_mut, alpha, beta, use_triton=False)
    assert float((y_ref[:, :t_cut] - y_mut[:, :t_cut]).abs().max().item()) == 0.0

    # FP64 gradcheck + 2nd-order gradgradcheck
    q64 = torch.randn(1, 4, 2, 3, dtype=torch.float64, requires_grad=True)
    k64 = torch.randn(1, 4, 2, 3, dtype=torch.float64, requires_grad=True)
    v64 = torch.randn(1, 4, 2, 3, dtype=torch.float64, requires_grad=True)
    a64 = (0.3 + 0.4 * torch.rand(1, 4, 2, dtype=torch.float64)).requires_grad_(True)
    b64 = (0.2 + 0.6 * torch.rand(1, 4, 2, dtype=torch.float64)).requires_grad_(True)

    def _fn(q_i, k_i, v_i, a_i, b_i):  # type: ignore[no-untyped-def]
        out_i, s_i = bkv2.fused_associative_delta_scan(
            q_i, k_i, v_i, a_i, b_i, use_triton=False
        )
        return out_i.sum() + 0.5 * s_i.sum()

    assert gradcheck(_fn, (q64, k64, v64, a64, b64), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert gradgradcheck(_fn, (q64, k64, v64, a64, b64), eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("use_present_mask", [False, True])
def test_k2_nan_logits_and_nan_x_no_poison_regression(use_present_mask: bool) -> None:
    """#452 P1 regression: `logits[i,m]=NaN` + `x[i,m]=NaN` with mask=True/None stays finite."""
    torch.manual_seed(33)
    n_rows, n_mods, dim = 6, 5, 16
    x = torch.randn(n_rows, n_mods, dim, dtype=torch.float32)
    x[1, 2, :] = float("nan")
    x[4, 0, :] = float("inf")
    x.requires_grad_(True)

    # Unit-norm S^1 rotors
    ang = torch.randn(n_mods, dim // 2, dtype=torch.float32)
    rotor = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).reshape(n_mods, dim)
    rotor = rotor.detach().requires_grad_(True)

    logits = torch.randn(n_rows, n_mods, dtype=torch.float32)
    logits[1, 2] = float("nan")
    logits[4, 0] = float("nan")
    logits.requires_grad_(True)

    gamma = torch.ones(dim, dtype=torch.float32, requires_grad=True)
    pmask = torch.ones((n_rows, n_mods), dtype=torch.bool) if use_present_mask else None

    y = bkv2.fused_unitary_rotor_gate_readout(
        x, rotor, logits, present_mask=pmask, gamma=gamma, use_triton=False
    )
    assert isinstance(y, torch.Tensor)
    assert torch.isfinite(y).all()

    loss = (y * y).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert rotor.grad is not None and torch.isfinite(rotor.grad).all()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert gamma.grad is not None and torch.isfinite(gamma.grad).all()
    # Poisoned slots must have exact 0.0 gradient
    assert float(x.grad[1, 2].abs().max().item()) == 0.0
    assert float(logits.grad[1, 2].abs().item()) == 0.0


def test_k2_isometry_invertibility_and_gradcheck() -> None:
    """Verify 2D unitary planar norm preservation, exact conjugate inverse, and FP64 gradcheck."""
    torch.manual_seed(44)
    x = torch.randn(8, 16, dtype=torch.float64)
    ang = torch.randn(1, 8, dtype=torch.float64)
    rot = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).reshape(1, 16)
    u = bkv2.unitary_planar_pair_rotate(x, rot, conjugate=False)
    x_rec = bkv2.unitary_planar_pair_rotate(u, rot, conjugate=True)
    assert float((x.norm(dim=-1) - u.norm(dim=-1)).abs().max().item()) < 1e-12
    assert float((x - x_rec).abs().max().item()) < 1e-12

    x64 = torch.randn(3, 4, 8, dtype=torch.float64, requires_grad=True)
    ang64 = torch.randn(4, 4, dtype=torch.float64)
    r64 = (
        torch.stack((torch.cos(ang64), torch.sin(ang64)), dim=-1)
        .reshape(4, 8)
        .detach()
        .requires_grad_(True)
    )
    l64 = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    g64 = torch.ones(8, dtype=torch.float64, requires_grad=True)

    def _fn(xi, ri, li, gi):  # type: ignore[no-untyped-def]
        return bkv2.fused_unitary_rotor_gate_readout(xi, ri, li, gamma=gi, use_triton=False)

    assert gradcheck(_fn, (x64, r64, l64, g64), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert gradgradcheck(_fn, (x64, r64, l64, g64), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_k3_cancellation_permutation_and_gradcheck_gradgradcheck() -> None:
    """Verify k3 shift invariance (+1e5 cancellation), permutation equivariance & HVP gradcheck."""
    torch.manual_seed(55)
    pred = torch.randn(32, 4, dtype=torch.float32)
    target = torch.randn(32, 4, dtype=torch.float32)
    mask = torch.ones(32, 4, dtype=torch.bool)
    mask[0, :] = False
    pred_masked = pred.clone()
    pred_masked[0, :] = float("nan")

    l0, z0 = bkv2.fused_masked_robust_zscore_huber_tail_loss(
        pred_masked, target, valid_mask=mask, cross_section_dim=0, use_triton=False
    )
    l_shift, z_shift = bkv2.fused_masked_robust_zscore_huber_tail_loss(
        pred_masked + 1.0e5, target + 1.0e5, valid_mask=mask, cross_section_dim=0, use_triton=False
    )
    assert torch.isfinite(z0).all() and torch.isfinite(l0)
    assert float((z0 - z_shift).abs().max().item()) < 5e-3
    assert float((l0 - l_shift).abs().item()) < 5e-3

    # Permutation equivariance
    perm = torch.randperm(32)
    l_p, z_p = bkv2.fused_masked_robust_zscore_huber_tail_loss(
        pred_masked[perm],
        target[perm],
        valid_mask=mask[perm],
        cross_section_dim=0,
        use_triton=False,
    )
    assert float((z_p - z0[perm]).abs().max().item()) < 1e-5
    assert float((l_p - l0).abs().item()) < 1e-5

    # FP64 1st & 2nd order gradcheck
    p64 = torch.randn(10, 2, dtype=torch.float64, requires_grad=True)
    t64 = torch.randn(10, 2, dtype=torch.float64, requires_grad=True)
    w64 = torch.rand(10, 2, dtype=torch.float64) + 0.5

    def _fn(pi, ti):  # type: ignore[no-untyped-def]
        li, zi = bkv2.fused_masked_robust_zscore_huber_tail_loss(
            pi, ti, sample_weight=w64, cross_section_dim=0, use_triton=False
        )
        return li + 0.1 * (zi * zi).mean()

    assert gradcheck(_fn, (p64, t64), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert gradgradcheck(_fn, (p64, t64), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_live_zero_host_syncs_and_full_universe_n6000_linear_scaling() -> None:
    """Verify 0 live host-syncs across all 3 kernels (fwd+bwd) and O(N) scaling at N=6,000."""
    torch.manual_seed(66)
    mod_k1 = bkv2.AssociativeDeltaScanV2(
        16, num_heads=4, canonical_capacity=32_768, use_triton=False
    )
    mod_k2 = bkv2.UnitaryRotorReadoutV2(num_modalities=5, dim=16, use_triton=False)
    mod_k3 = bkv2.CrossSectionalRobustLossV2(cross_section_dim=0, use_triton=False)

    with _HostSyncDetector() as det:
        x1 = torch.randn(32, 16, requires_grad=True)
        aids = torch.arange(32, dtype=torch.long)
        aids[-1] = -1
        bank = mod_k1.init_canonical_state(capacity=64)
        y1, _ = mod_k1.forward_session_with_asset_ids(x1, aids, canonical_state=bank)
        y1.sum().backward()

        x2 = torch.randn(32, 5, 16, requires_grad=True)
        pm2 = torch.ones(32, 5, dtype=torch.bool)
        pm2[0, 1] = False
        y2 = mod_k2(x2, present_mask=pm2)
        assert isinstance(y2, torch.Tensor)
        y2.sum().backward()

        p3 = torch.randn(32, 6, requires_grad=True)
        t3 = torch.randn(32, 6)
        l3, _ = mod_k3(p3, t3)
        l3.backward()

    assert det.sync_hits == [], f"Live host-sync detected: {det.sync_hits}"

    # Full-universe N=1,500 -> N=6,000 linear O(N) scaling across ALL 3 kernels (strict FP32)
    k1_n = bkv2.AssociativeDeltaScanV2(32, num_heads=4, canonical_capacity=8192, use_triton=False)
    k2_n = bkv2.UnitaryRotorReadoutV2(num_modalities=5, dim=32, use_triton=False)
    bank_n = k1_n.init_canonical_state(capacity=8192)
    times = {}
    with torch.no_grad():
        for n_assets in (1500, 6000):
            x1_n = torch.randn(n_assets, 32)
            aids_n = torch.arange(n_assets, dtype=torch.long)
            x2_n = torch.randn(n_assets, 5, 32)
            p3_n = torch.randn(n_assets, 6)
            t3_n = torch.randn(n_assets, 6)
            # Warmup + median of 5 runs to avoid shared-host OS jitter
            _ = k1_n.forward_session_with_asset_ids(x1_n, aids_n, canonical_state=bank_n)
            _ = k2_n(x2_n)
            _ = mod_k3(p3_n, t3_n)
            samples = []
            for _ in range(5):
                t0 = time.perf_counter()
                _ = k1_n.forward_session_with_asset_ids(x1_n, aids_n, canonical_state=bank_n)
                _ = k2_n(x2_n)
                _ = mod_k3(p3_n, t3_n)
                samples.append(time.perf_counter() - t0)
            times[n_assets] = statistics.median(samples)
    ratio = times[6000] / max(times[1500], 1e-6)
    assert ratio < 8.0, f"Super-linear O(N^2) suspected: 4x assets took {ratio:.2f}x"


def test_aot_triton_cubin_compilation_sm120_and_sm121() -> None:
    """CPU-only AOT Triton cubin compile for BOTH sm_120 (RTX PRO 6000) & sm_121 (GB10)."""
    if not bkv2._HAS_TRITON:
        pytest.skip("Triton not available in this environment")

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    targets = [GPUTarget("cuda", 120, 32), GPUTarget("cuda", 121, 32)]
    specs = [
        (
            bkv2._associative_delta_scan_fwd_kernel,
            {
                "q_ptr": "*fp32",
                "k_ptr": "*fp32",
                "v_ptr": "*fp32",
                "alpha_ptr": "*fp32",
                "beta_ptr": "*fp32",
                "mask_ptr": "*u8",
                "s0_ptr": "*fp32",
                "out_ptr": "*fp32",
                "s_final_ptr": "*fp32",
                "v_hat_ptr": "*fp32",
                "s_chk_ptr": "*fp32",
                "s_chk_err_ptr": "*fp32",
                "seq_len": "i32",
                "n_heads": "i32",
                "key_dim": "i32",
                "val_dim": "i32",
                "n_chunks": "i32",
            },
            {
                "HAS_INIT": True,
                "HAS_MASK": True,
                "SAVE_BWD": True,
                "COMPENSATED": True,
                "IS_FP64": False,
                "CHUNK_T": 8,
                "BLOCK_K": 64,
                "BLOCK_V": 16,
            },
        ),
        (
            bkv2._associative_delta_scan_bwd_kernel,
            {
                "q_ptr": "*fp32",
                "k_ptr": "*fp32",
                "v_ptr": "*fp32",
                "alpha_ptr": "*fp32",
                "beta_ptr": "*fp32",
                "mask_ptr": "*u8",
                "v_hat_ptr": "*fp32",
                "s_chk_ptr": "*fp32",
                "s_chk_err_ptr": "*fp32",
                "do_ptr": "*fp32",
                "ds_final_ptr": "*fp32",
                "s_ws_ptr": "*fp32",
                "dq_part_ptr": "*fp32",
                "dk_part_ptr": "*fp32",
                "dv_ptr": "*fp32",
                "dalpha_part_ptr": "*fp32",
                "dbeta_part_ptr": "*fp32",
                "ds_init_ptr": "*fp32",
                "batch_size": "i32",
                "seq_len": "i32",
                "n_heads": "i32",
                "key_dim": "i32",
                "val_dim": "i32",
                "n_chunks": "i32",
            },
            {
                "HAS_MASK": True,
                "HAS_DS_FINAL": True,
                "COMPENSATED": True,
                "IS_FP64": False,
                "CHUNK_T": 8,
                "BLOCK_K": 64,
                "BLOCK_V": 16,
            },
        ),
        (
            bkv2._unitary_rotor_gate_readout_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "rotor_ptr": "*fp32",
                "logits_ptr": "*fp32",
                "mask_ptr": "*u8",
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
                "HAS_MASK": True,
                "CONJUGATE": False,
                "SAVE_BWD": True,
                "IS_FP64": False,
                "BLOCK_P": 128,
                "BLOCK_M": 16,
            },
        ),
        (
            bkv2._unitary_rotor_gate_readout_bwd_kernel,
            {
                "x_ptr": "*fp32",
                "rotor_ptr": "*fp32",
                "mask_ptr": "*u8",
                "gamma_ptr": "*fp32",
                "b_hat_ptr": "*fp32",
                "rstd_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "dy_ptr": "*fp32",
                "dx_ptr": "*fp32",
                "drotor_row_ptr": "*fp32",
                "dlogits_ptr": "*fp32",
                "n_rows": "i32",
                "n_mods": "i32",
                "dim": "i32",
                "n_pairs": "i32",
                "rotor_stride_n": "i32",
            },
            {
                "HAS_MASK": True,
                "CONJUGATE": False,
                "IS_FP64": False,
                "BLOCK_P": 128,
                "BLOCK_M": 16,
            },
        ),
        (
            bkv2._masked_robust_zscore_loss_fwd_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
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
            {"HAS_MASK": True, "HAS_WEIGHT": True, "IS_FP64": False, "BLOCK_N": 1024},
        ),
        (
            bkv2._masked_robust_zscore_loss_bwd_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "stats_ptr": "*fp32",
                "dloss_slice_ptr": "*fp32",
                "dz_ptr": "*fp32",
                "dpred_ptr": "*fp32",
                "dtarget_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "z_clip": "fp32",
                "huber_delta": "fp32",
                "asym_alpha": "fp32",
                "ic_weight": "fp32",
                "huber_weight": "fp32",
                "tail_weight": "fp32",
            },
            {
                "HAS_MASK": True,
                "HAS_WEIGHT": True,
                "NEED_DTARGET": True,
                "IS_FP64": False,
                "BLOCK_N": 1024,
            },
        ),
        (
            bkv2._xsec_robust_split_p1a_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "part_p1a_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "split_n": "i32",
                "cols_per_split": "i32",
            },
            {"HAS_MASK": True, "HAS_WEIGHT": True, "IS_FP64": False, "BLOCK_N": 128},
        ),
        (
            bkv2._xsec_robust_split_p1b_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "s1_ptr": "*fp32",
                "part_p1b_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "split_n": "i32",
                "cols_per_split": "i32",
            },
            {"HAS_MASK": True, "HAS_WEIGHT": True, "IS_FP64": False, "BLOCK_N": 128},
        ),
        (
            bkv2._xsec_robust_split_p2_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "s2_ptr": "*fp32",
                "part_p2_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "split_n": "i32",
                "cols_per_split": "i32",
                "huber_delta": "fp32",
                "asym_alpha": "fp32",
            },
            {"HAS_MASK": True, "HAS_WEIGHT": True, "IS_FP64": False, "BLOCK_N": 128},
        ),
        (
            bkv2._xsec_robust_split_p3_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "s3_ptr": "*fp32",
                "z_out_ptr": "*fp32",
                "part_p3_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "split_n": "i32",
                "cols_per_split": "i32",
                "z_clip": "fp32",
            },
            {"HAS_MASK": True, "HAS_WEIGHT": True, "IS_FP64": False, "BLOCK_N": 128},
        ),
        (
            bkv2._xsec_robust_bwd_split_p1_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "stats_ptr": "*fp32",
                "dloss_slice_ptr": "*fp32",
                "dz_ptr": "*fp32",
                "part_b1_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "split_n": "i32",
                "cols_per_split": "i32",
                "z_clip": "fp32",
                "ic_weight": "fp32",
            },
            {
                "HAS_MASK": True,
                "HAS_WEIGHT": True,
                "NEED_DTARGET": True,
                "IS_FP64": False,
                "BLOCK_N": 128,
            },
        ),
        (
            bkv2._xsec_robust_bwd_split_p2_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "stats_ptr": "*fp32",
                "dloss_slice_ptr": "*fp32",
                "dz_ptr": "*fp32",
                "b1_red_ptr": "*fp32",
                "part_b2_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "split_n": "i32",
                "cols_per_split": "i32",
                "z_clip": "fp32",
                "huber_delta": "fp32",
                "asym_alpha": "fp32",
                "ic_weight": "fp32",
                "huber_weight": "fp32",
                "tail_weight": "fp32",
            },
            {
                "HAS_MASK": True,
                "HAS_WEIGHT": True,
                "NEED_DTARGET": True,
                "IS_FP64": False,
                "BLOCK_N": 128,
            },
        ),
        (
            bkv2._xsec_robust_bwd_split_p3_kernel,
            {
                "pred_ptr": "*fp32",
                "target_ptr": "*fp32",
                "mask_ptr": "*u8",
                "weight_ptr": "*fp32",
                "stats_ptr": "*fp32",
                "dloss_slice_ptr": "*fp32",
                "dz_ptr": "*fp32",
                "b1_red_ptr": "*fp32",
                "b2_red_ptr": "*fp32",
                "dpred_ptr": "*fp32",
                "dtarget_ptr": "*fp32",
                "n_slices": "i32",
                "n_cols": "i32",
                "split_n": "i32",
                "cols_per_split": "i32",
                "z_clip": "fp32",
                "huber_delta": "fp32",
                "asym_alpha": "fp32",
                "ic_weight": "fp32",
                "huber_weight": "fp32",
                "tail_weight": "fp32",
            },
            {
                "HAS_MASK": True,
                "HAS_WEIGHT": True,
                "NEED_DTARGET": True,
                "IS_FP64": False,
                "BLOCK_N": 128,
            },
        ),
        (
            bkv2._rmsnorm_silu_gate_fwd_kernel,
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
            {"HAS_GAMMA": True, "SAVE_BWD": True, "IS_FP64": False, "BLOCK_D": 512},
        ),
        (
            bkv2._rmsnorm_silu_gate_bwd_kernel,
            {
                "gate_ptr": "*fp32",
                "up_ptr": "*fp32",
                "gamma_ptr": "*fp32",
                "h_hat_ptr": "*fp32",
                "rstd_ptr": "*fp32",
                "dy_ptr": "*fp32",
                "dgate_ptr": "*fp32",
                "dup_ptr": "*fp32",
                "n_rows": "i32",
                "dim": "i32",
            },
            {"HAS_GAMMA": True, "IS_FP64": False, "BLOCK_D": 512},
        ),
        (
            bkv2._rmsnorm_silu_gate_fwd_kernel,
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
            {"HAS_GAMMA": True, "SAVE_BWD": True, "IS_FP64": False, "BLOCK_D": 2048},
        ),
        (
            bkv2._rmsnorm_silu_gate_bwd_kernel,
            {
                "gate_ptr": "*fp32",
                "up_ptr": "*fp32",
                "gamma_ptr": "*fp32",
                "h_hat_ptr": "*fp32",
                "rstd_ptr": "*fp32",
                "dy_ptr": "*fp32",
                "dgate_ptr": "*fp32",
                "dup_ptr": "*fp32",
                "n_rows": "i32",
                "dim": "i32",
            },
            {"HAS_GAMMA": True, "IS_FP64": False, "BLOCK_D": 2048},
        ),
        (
            bkv2._unitary_rotor_gate_readout_bwd_kernel,
            {
                "x_ptr": "*fp32",
                "rotor_ptr": "*fp32",
                "mask_ptr": "*u8",
                "gamma_ptr": "*fp32",
                "b_hat_ptr": "*fp32",
                "rstd_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "dy_ptr": "*fp32",
                "dx_ptr": "*fp32",
                "drotor_row_ptr": "*fp32",
                "dlogits_ptr": "*fp32",
                "n_rows": "i32",
                "n_mods": "i32",
                "dim": "i32",
                "n_pairs": "i32",
                "rotor_stride_n": "i32",
            },
            {
                "HAS_MASK": True,
                "CONJUGATE": False,
                "IS_FP64": False,
                "BLOCK_P": 1024,
                "BLOCK_M": 16,
            },
        ),
        (
            bkv2._birkhoff_attnres_mix_fwd_kernel,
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
                "BLOCK_D": 2048,
                "BLOCK_S": 16,
            },
        ),
        (
            bkv2._birkhoff_attnres_mix_bwd_kernel,
            {
                "streams_ptr": "*fp32",
                "birkhoff_ptr": "*fp32",
                "readout_ptr": "*fp32",
                "stream_gamma_ptr": "*fp32",
                "out_gamma_ptr": "*fp32",
                "gate_ptr": "*fp32",
                "h_hat_ptr": "*fp32",
                "out_rstd_ptr": "*fp32",
                "stream_rstd_ptr": "*fp32",
                "dy_ptr": "*fp32",
                "dstreams_ptr": "*fp32",
                "c_out_ptr": "*fp32",
                "dstream_gamma_row_ptr": "*fp32",
                "n_rows": "i32",
                "n_streams": "i32",
                "dim": "i32",
                "p_stride_n": "i32",
                "r_stride_n": "i32",
            },
            {
                "HAS_STREAM_GAMMA": True,
                "HAS_OUT_GAMMA": True,
                "SAVE_DSTREAM_GAMMA": True,
                "IS_FP64": False,
                "BLOCK_D": 2048,
                "BLOCK_S": 16,
            },
        ),
    ]

    import re
    import subprocess
    import tempfile

    import triton as triton_mod

    ptxas_bin = next(Path(triton_mod.__file__).parent.rglob("ptxas-blackwell"), None)

    for tgt in targets:
        arch_flag = f"-arch=sm_{tgt.arch}a"
        for fn, sig, constexprs in specs:
            bk_bv = int(constexprs.get("BLOCK_K", 0)) * int(constexprs.get("BLOCK_V", 0))
            is_ultra_wide = (
                int(constexprs.get("BLOCK_D", 0)) >= 2048
                or int(constexprs.get("BLOCK_P", 0)) >= 1024
            )
            if is_ultra_wide:
                n_warps = 16 if tgt.arch == 120 else 8
            elif (
                int(constexprs.get("BLOCK_D", 0)) >= 256
                or int(constexprs.get("BLOCK_N", 0)) >= 1024
                or bk_bv >= 1024
            ):
                n_warps = 8
            else:
                n_warps = 4
            compiled = triton_compile(
                ASTSource(fn=fn, signature=sig, constexprs=constexprs),
                target=tgt,
                options={"num_warps": n_warps, "num_stages": 2},
            )
            assert len(compiled.asm.get("cubin", b"")) > 0
            assert compiled.metadata.shared <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X
            ptx = compiled.asm.get("ptx", "")
            assert re.search(r"\batom\.", ptx) is None
            # Verify 0 register spills to local memory in PTX
            assert (
                re.search(r"(?:^|\s)(?:\.local\b|(?:ld|st)\.local\b)", ptx, flags=re.MULTILINE)
                is None
            )
            # Verify 0 SASS register spills via ptxas-blackwell -v when available
            if ptxas_bin is not None:
                with (
                    tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as fp,
                    tempfile.NamedTemporaryFile(suffix=".cubin") as fo,
                ):
                    fp.write(ptx)
                    fp.flush()
                    res = subprocess.run(
                        [str(ptxas_bin), arch_flag, "-v", fp.name, "-o", fo.name],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    m_sp = re.search(
                        r"(\d+) bytes spill stores, (\d+) bytes spill loads", res.stderr
                    )
                    if m_sp is not None:
                        assert int(m_sp.group(1)) == 0, f"SASS spill store in {fn}: {res.stderr}"
                        assert int(m_sp.group(2)) == 0, f"SASS spill load in {fn}: {res.stderr}"


def test_k2_fp64_dim0_bwd_n5600_precision_and_warps_d256() -> None:
    """Verify k2 N=5,600 backward FP64 dim=0 reduction (< 1e-5) & num_warps=8 at D>=256."""
    # Launch geometry check for D >= 256 on BOTH sm_120 and sm_121
    for prof in ("RTX_PRO_6000_SM120", "GB10_SM121"):
        disp = bkv2.DualBlackwellHardwareDispatcher(profile=prof)
        for dim_val in (256, 384, 512):
            cfg_k2 = disp.select_rotor_config(n_modalities=5, dim=dim_val, dtype=torch.float32)
            assert cfg_k2.num_warps == 8, f"{prof} D={dim_val} expected num_warps=8, got {cfg_k2}"
            assert cfg_k2.estimated_smem_bytes <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X
            cfg_k4 = disp.select_rmsnorm_silu_gate_config(dim=dim_val, dtype=torch.float32)
            assert cfg_k4.num_warps == 8, f"{prof} k4 D={dim_val} expected num_warps=8"
            assert cfg_k4.estimated_smem_bytes <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X
        cfg_k2_small = disp.select_rotor_config(n_modalities=5, dim=128, dtype=torch.float32)
        assert cfg_k2_small.num_warps == 4

    # High-N (N=5,600) FP32 vs FP64 backward accuracy on shared rotor & gamma dim=0 sums
    torch.manual_seed(91)
    n_big, n_mods, dim = 5600, 5, 128
    x32 = torch.randn(n_big, n_mods, dim, dtype=torch.float32, requires_grad=True)
    ang = torch.randn(n_mods, dim // 2, dtype=torch.float32)
    r32 = (
        torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1)
        .reshape(n_mods, dim)
        .detach()
        .requires_grad_(True)
    )
    l32 = torch.randn(n_big, n_mods, dtype=torch.float32, requires_grad=True)
    g32 = torch.ones(dim, dtype=torch.float32, requires_grad=True)
    # 1) Realistic unit-variance / mean-scaled upstream gradient (dy / sqrt(N)) -> < 1e-6 abs & rel
    dy_unit = torch.randn(n_big, dim, dtype=torch.float32) / (float(n_big) ** 0.5)

    y32 = bkv2.fused_unitary_rotor_gate_readout(x32, r32, l32, gamma=g32, use_triton=False)
    assert isinstance(y32, torch.Tensor)
    y32.backward(dy_unit)

    x64 = x32.detach().double().requires_grad_(True)
    r64 = r32.detach().double().requires_grad_(True)
    l64 = l32.detach().double().requires_grad_(True)
    g64 = g32.detach().double().requires_grad_(True)
    y64 = bkv2.fused_unitary_rotor_gate_readout(x64, r64, l64, gamma=g64, use_triton=False)
    assert isinstance(y64, torch.Tensor)
    y64.backward(dy_unit.double())

    assert x32.grad is not None and x64.grad is not None
    assert r32.grad is not None and r64.grad is not None
    assert l32.grad is not None and l64.grad is not None
    assert g32.grad is not None and g64.grad is not None

    for name, t32, t64 in (
        ("y", y32.detach(), y64.detach()),
        ("dx", x32.grad, x64.grad),
        ("drotor", r32.grad, r64.grad),
        ("dlogits", l32.grad, l64.grad),
        ("dgamma", g32.grad, g64.grad),
    ):
        diff = (t32.double() - t64).abs()
        max_abs = float(diff.max().item())
        l2_rel = float((diff.norm() / t64.norm().clamp_min(1e-12)).item())
        assert max_abs < 1e-5, f"k2 N=5600 {name} max_abs={max_abs:.3e} >= 1e-5"
        assert l2_rel < 1e-6, f"k2 N=5600 {name} l2_rel={l2_rel:.3e} >= 1e-6"

    # 2) Same-sign N=5,600 dim=0 reduction stress (proves FP64 dim=0 beats FP32 accumulation!)
    x_pos = torch.ones(n_big, n_mods, dim, dtype=torch.float32, requires_grad=True)
    r_pos = r32.detach().clone().requires_grad_(True)
    l_pos = torch.zeros(n_big, n_mods, dtype=torch.float32, requires_grad=True)
    g_pos = torch.ones(dim, dtype=torch.float32, requires_grad=True)
    dy_pos = torch.full((n_big, dim), 1.0 / float(n_big), dtype=torch.float32)
    y_pos = bkv2.fused_unitary_rotor_gate_readout(
        x_pos, r_pos, l_pos, gamma=g_pos, use_triton=False
    )
    assert isinstance(y_pos, torch.Tensor)
    y_pos.backward(dy_pos)

    x_pos64 = x_pos.detach().double().requires_grad_(True)
    r_pos64 = r_pos.detach().double().requires_grad_(True)
    l_pos64 = l_pos.detach().double().requires_grad_(True)
    g_pos64 = g_pos.detach().double().requires_grad_(True)
    y_pos64 = bkv2.fused_unitary_rotor_gate_readout(
        x_pos64, r_pos64, l_pos64, gamma=g_pos64, use_triton=False
    )
    assert isinstance(y_pos64, torch.Tensor)
    y_pos64.backward(dy_pos.double())
    assert g_pos.grad is not None and g_pos64.grad is not None
    assert r_pos.grad is not None and r_pos64.grad is not None
    assert float((g_pos.grad.double() - g_pos64.grad).abs().max().item()) < 1e-6
    assert float((r_pos.grad.double() - r_pos64.grad).abs().max().item()) < 1e-6


@pytest.mark.parametrize("n_prime", [1, 7, 127, 129, 1009])
def test_non_contiguous_and_prime_shapes_across_all_4_kernels(n_prime: int) -> None:
    """Verify non-contiguous strided views and prime shapes [1,7,127,129,1009] across k1..k4."""
    torch.manual_seed(100 + n_prime)
    dim = 18  # non-power-of-2 even dim
    # Non-contiguous slices via [..., ::2] (strided even when n_prime == 1!)
    x1_src = torch.randn(2 * n_prime, 3, 2, 4, 2)
    q_nc = x1_src[::2, :, :, :, 0].requires_grad_(True)
    k_nc = x1_src[1::2, :, :, :, 0].requires_grad_(True)
    v_nc = x1_src[::2, :, :, :, 1].requires_grad_(True)
    a_nc = torch.sigmoid(torch.randn(2 * n_prime, 3, 2)[::2]).requires_grad_(True)
    b_nc = (1.5 * torch.sigmoid(torch.randn(2 * n_prime, 3, 2)[1::2])).requires_grad_(True)
    assert not q_nc.is_contiguous()
    y1, s1 = bkv2.fused_associative_delta_scan(q_nc, k_nc, v_nc, a_nc, b_nc, use_triton=False)
    assert y1.shape == (n_prime, 3, 2, 4) and torch.isfinite(y1).all() and torch.isfinite(s1).all()
    (y1.sum() + 0.1 * s1.sum()).backward()
    assert q_nc.grad is not None and torch.isfinite(q_nc.grad).all()

    # k2 non-contiguous
    x2_src = torch.randn(5, n_prime, 2 * dim)
    x2_nc = x2_src.transpose(0, 1)[:, :, ::2].requires_grad_(True)
    assert not x2_nc.is_contiguous()
    ang = torch.randn(5, dim // 2)
    r2 = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).reshape(5, dim).requires_grad_(True)
    l2_nc = torch.randn(n_prime, 10)[:, ::2].requires_grad_(True)
    g2 = torch.ones(dim, requires_grad=True)
    y2 = bkv2.fused_unitary_rotor_gate_readout(x2_nc, r2, l2_nc, gamma=g2, use_triton=False)
    assert isinstance(y2, torch.Tensor) and y2.shape == (n_prime, dim) and torch.isfinite(y2).all()
    y2.sum().backward()
    assert x2_nc.grad is not None and torch.isfinite(x2_nc.grad).all()

    # k3 non-contiguous (strided last dim stays non-contiguous even at n_prime == 1)
    p3_nc = torch.randn(n_prime, 12)[:, ::2].requires_grad_(True)
    t3_nc = torch.randn(n_prime, 12)[:, 1::2]
    assert not p3_nc.is_contiguous()
    l3, z3 = bkv2.fused_masked_robust_zscore_huber_tail_loss(
        p3_nc, t3_nc, cross_section_dim=0, use_triton=False
    )
    assert z3.shape == (n_prime, 6) and torch.isfinite(l3) and torch.isfinite(z3).all()
    l3.backward()
    assert p3_nc.grad is not None and torch.isfinite(p3_nc.grad).all()

    # k4 non-contiguous (prime dim = 19!)
    dim_p = 19
    g4_nc = torch.randn(n_prime, 2 * dim_p)[:, ::2].requires_grad_(True)
    u4_nc = torch.randn(n_prime, 2 * dim_p)[:, 1::2].requires_grad_(True)
    gam4 = torch.ones(dim_p, requires_grad=True)
    assert not g4_nc.is_contiguous()
    y4 = bkv2.fused_rmsnorm_silu_gate(g4_nc, u4_nc, gam4, use_triton=False)
    assert y4.shape == (n_prime, dim_p) and torch.isfinite(y4).all()
    y4.sum().backward()
    assert g4_nc.grad is not None and torch.isfinite(g4_nc.grad).all()
    assert u4_nc.grad is not None and torch.isfinite(u4_nc.grad).all()
    assert gam4.grad is not None and torch.isfinite(gam4.grad).all()


@pytest.mark.parametrize("adv_val", [0.0, 1.0, -1.0, 1.0e4, 1.0e-38])
def test_adversarial_extreme_values_across_k1_k2_k3_k4(adv_val: float) -> None:
    """Verify zero NaNs/Infs under adversarial extremes {0, 1, -1, 1e4, 1e-38} across k1..k4."""
    n_rows, n_mods, dim = 17, 5, 16
    # k1
    q = torch.full((2, 4, 2, 4), adv_val, dtype=torch.float32, requires_grad=True)
    k = torch.full((2, 4, 2, 4), adv_val, dtype=torch.float32, requires_grad=True)
    v = torch.full((2, 4, 2, 4), adv_val, dtype=torch.float32, requires_grad=True)
    a = torch.full((2, 4, 2), 0.5, dtype=torch.float32, requires_grad=True)
    b = torch.full((2, 4, 2), 0.5, dtype=torch.float32, requires_grad=True)
    y1, s1 = bkv2.fused_associative_delta_scan(q, k, v, a, b, use_triton=False)
    assert torch.isfinite(y1).all() and torch.isfinite(s1).all()

    # k2
    x2 = torch.full((n_rows, n_mods, dim), adv_val, dtype=torch.float32, requires_grad=True)
    r2 = torch.ones((n_mods, dim), dtype=torch.float32, requires_grad=True)
    clamped_l = max(min(adv_val, 100.0), -100.0)
    l2 = torch.full((n_rows, n_mods), clamped_l, dtype=torch.float32, requires_grad=True)
    g2 = torch.ones((dim,), dtype=torch.float32, requires_grad=True)
    y2 = bkv2.fused_unitary_rotor_gate_readout(x2, r2, l2, gamma=g2, use_triton=False)
    assert isinstance(y2, torch.Tensor) and torch.isfinite(y2).all()
    y2.sum().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()
    assert r2.grad is not None and torch.isfinite(r2.grad).all()
    assert l2.grad is not None and torch.isfinite(l2.grad).all()
    assert g2.grad is not None and torch.isfinite(g2.grad).all()

    # k3
    p3 = torch.full((n_rows, 3), adv_val, dtype=torch.float32, requires_grad=True)
    t3 = torch.full((n_rows, 3), -adv_val, dtype=torch.float32)
    l3, z3 = bkv2.fused_masked_robust_zscore_huber_tail_loss(
        p3, t3, cross_section_dim=0, use_triton=False
    )
    assert torch.isfinite(l3) and torch.isfinite(z3).all()
    l3.backward()
    assert p3.grad is not None and torch.isfinite(p3.grad).all()

    # k4
    g4 = torch.full((n_rows, dim), adv_val, dtype=torch.float32, requires_grad=True)
    u4_val = -adv_val if adv_val != 0.0 else 1.0
    u4 = torch.full((n_rows, dim), u4_val, dtype=torch.float32, requires_grad=True)
    gam4 = torch.ones((dim,), dtype=torch.float32, requires_grad=True)
    y4 = bkv2.fused_rmsnorm_silu_gate(g4, u4, gam4, use_triton=False)
    assert torch.isfinite(y4).all()
    y4.sum().backward()
    assert g4.grad is not None and torch.isfinite(g4.grad).all()
    assert u4.grad is not None and torch.isfinite(u4.grad).all()
    assert gam4.grad is not None and torch.isfinite(gam4.grad).all()


def test_k4_rmsnorm_silu_gate_parity_gradcheck_syncs_and_n5600() -> None:
    """Verify k4 < 1e-6 FP32 parity, FP64 gradcheck/gradgradcheck, 0 syncs, N=5,600 dgamma."""
    torch.manual_seed(123)
    # 1. Exact strict-FP32 parity vs naive PyTorch FP32 formula & FP64 N=5,600 accuracy
    n_big = 5600
    gate = torch.randn(n_big, 128, dtype=torch.float32, requires_grad=True)
    up = torch.randn(n_big, 128, dtype=torch.float32, requires_grad=True)
    gamma = torch.randn(128, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(n_big, 128, dtype=torch.float32) / (float(n_big) ** 0.5)

    with _HostSyncDetector() as det:
        y_k4 = bkv2.fused_rmsnorm_silu_gate(gate, up, gamma, eps=1e-6, use_triton=False)
        y_k4.backward(dy)
    assert det.sync_hits == [], f"Live sync in k4: {det.sync_hits}"

    # Naive PyTorch FP32 formula parity (< 1e-6 exact strict-FP32 parity!)
    g32_ref = gate.detach().clone().requires_grad_(True)
    u32_ref = up.detach().clone().requires_grad_(True)
    gam32_ref = gamma.detach().clone().requires_grad_(True)
    h32 = torch.nn.functional.silu(g32_ref) * u32_ref
    y32_ref = h32 * torch.rsqrt((h32 * h32).mean(dim=-1, keepdim=True) + 1e-6) * gam32_ref
    y32_ref.backward(dy)
    assert float((y_k4.detach() - y32_ref.detach()).abs().max().item()) < 1e-6
    assert gate.grad is not None and g32_ref.grad is not None
    assert up.grad is not None and u32_ref.grad is not None
    assert gamma.grad is not None and gam32_ref.grad is not None
    assert float((gate.grad - g32_ref.grad).abs().max().item()) < 1e-6
    assert float((up.grad - u32_ref.grad).abs().max().item()) < 1e-6

    # FP64 ground truth parity across N=5,600 (verifies FP64 dim=0 dgamma reduction!)
    g64 = gate.detach().double().requires_grad_(True)
    u64 = up.detach().double().requires_grad_(True)
    gam64 = gamma.detach().double().requires_grad_(True)
    h_ref = torch.nn.functional.silu(g64) * u64
    y_ref = h_ref * torch.rsqrt((h_ref * h_ref).mean(dim=-1, keepdim=True) + 1e-6) * gam64
    y_ref.backward(dy.double())

    assert g64.grad is not None and u64.grad is not None and gam64.grad is not None
    y_num = (y_k4.detach().double() - y_ref.detach()).norm()
    y_l2_rel = float((y_num / y_ref.detach().norm()).item())
    assert y_l2_rel < 1e-6
    assert float((gate.grad.double() - g64.grad).abs().max().item()) < 1e-6
    assert float((up.grad.double() - u64.grad).abs().max().item()) < 1e-6
    assert float((gamma.grad.double() - gam64.grad).abs().max().item()) < 1e-5

    # 2. FP64 1st- and 2nd-order gradcheck + module wrapper
    g_s = torch.randn(5, 11, dtype=torch.float64, requires_grad=True)
    u_s = torch.randn(5, 11, dtype=torch.float64, requires_grad=True)
    gam_s = torch.randn(11, dtype=torch.float64, requires_grad=True)

    def _fn(gi, ui, gami):  # type: ignore[no-untyped-def]
        return bkv2.fused_rmsnorm_silu_gate(gi, ui, gami, eps=1e-6, use_triton=False)

    assert gradcheck(_fn, (g_s, u_s, gam_s), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert gradgradcheck(_fn, (g_s, u_s, gam_s), eps=1e-6, atol=1e-4, rtol=1e-3)

    mod_k4 = bkv2.FusedRMSNormSiLUGateV2(dim=32, use_triton=False)
    out_m = mod_k4(torch.randn(7, 3, 32), torch.randn(7, 3, 32))
    assert out_m.shape == (7, 3, 32) and torch.isfinite(out_m).all()

    # 3. Regression #524-1: gamma=None autograd (must NOT alias h_hat in custom_op) + gradcheck
    g_ng = torch.randn(5, 11, dtype=torch.float32, requires_grad=True)
    u_ng = torch.randn(5, 11, dtype=torch.float32, requires_grad=True)
    y_ng = bkv2.fused_rmsnorm_silu_gate(g_ng, u_ng, None, eps=1e-6, use_triton=False)
    y_ng.sum().backward()
    assert g_ng.grad is not None and torch.isfinite(g_ng.grad).all()
    assert u_ng.grad is not None and torch.isfinite(u_ng.grad).all()
    g_ng64 = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
    u_ng64 = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda gi, ui: bkv2.fused_rmsnorm_silu_gate(gi, ui, None, eps=1e-6, use_triton=False),
        (g_ng64, u_ng64),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 4. Regression #524-2: N=0 empty tensor with requires_grad=True preserves autograd graph
    g_e = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    u_e = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    gam_e = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    y_e = bkv2.fused_rmsnorm_silu_gate(g_e, u_e, gam_e, eps=1e-6, use_triton=False)
    assert y_e.shape == (0, 16) and y_e.requires_grad
    y_e.sum().backward()
    assert g_e.grad is not None and g_e.grad.shape == (0, 16)
    assert u_e.grad is not None and u_e.grad.shape == (0, 16)
    assert gam_e.grad is not None and gam_e.grad.shape == (16,) and torch.isfinite(gam_e.grad).all()


def test_k3_split_n_launch_geometry_saturates_sm120() -> None:
    """Verify Split-N k3 achieves >=188 CTAs on sm_120 for full-universe N>=4,213."""
    for n_cols in (4213, 5600, 6000):
        s_n = bkv2.compute_xsec_split_n(6, n_cols, target_ctas=188, block_n=128)
        assert 6 * s_n >= 188, f"Under-occupied sm_120: 6 * {s_n} < 188 for N={n_cols}"
    assert bkv2.compute_xsec_split_n(6, 512, target_ctas=188, block_n=128) == 1
    assert bkv2.compute_xsec_split_n(6, 1024, target_ctas=188, block_n=128) >= 8


def test_k5_birkhoff_attnres_mix_parity_gradcheck_syncs_and_n6000() -> None:
    """Verify k5 strict-FP32 <1e-6 parity, FP64 gradcheck/gradgradcheck, 0 syncs, & N=6000."""
    torch.manual_seed(705)
    n_big, n_streams, dim = 6000, 4, 64
    streams = torch.randn(n_big, n_streams, dim, dtype=torch.float32, requires_grad=True)
    # Doubly-stochastic Birkhoff matrix via Sinkhorn
    p_raw = torch.exp(torch.randn(n_big, n_streams, n_streams, dtype=torch.float32))
    for _ in range(5):
        p_raw = p_raw / p_raw.sum(dim=-1, keepdim=True)
        p_raw = p_raw / p_raw.sum(dim=-2, keepdim=True)
    p_mat = p_raw.detach().requires_grad_(True)
    r_w = torch.softmax(torch.randn(n_streams, dtype=torch.float32), dim=0).detach().requires_grad_(
        True
    )
    anchor = torch.randn(n_big, dim, dtype=torch.float32, requires_grad=True)
    s_gam = torch.randn(dim, dtype=torch.float32, requires_grad=True)
    o_gam = torch.randn(dim, dtype=torch.float32, requires_grad=True)
    gate = torch.full((1,), 0.25, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(n_big, dim, dtype=torch.float32) / (float(n_big) ** 0.5)

    with _HostSyncDetector() as det:
        y_k5 = bkv2.k5_fused_birkhoff_attnres_mix(
            streams,
            p_mat,
            r_w,
            anchor=anchor,
            stream_gamma=s_gam,
            out_gamma=o_gam,
            gate=gate,
            eps=1e-6,
            use_triton=False,
        )
        y_k5.backward(dy)
    assert det.sync_hits == [], f"Live sync in k5: {det.sync_hits}"

    # Unfused Wave-7F IntermediateDepthAggregator-equivalent FP64 ground truth
    s64 = streams.detach().double().requires_grad_(True)
    p64 = p_mat.detach().double().requires_grad_(True)
    r64 = r_w.detach().double().requires_grad_(True)
    a64 = anchor.detach().double().requires_grad_(True)
    sg64 = s_gam.detach().double().requires_grad_(True)
    og64 = o_gam.detach().double().requires_grad_(True)
    g64 = gate.detach().double().requires_grad_(True)

    s_norm = s64 * torch.rsqrt((s64 * s64).mean(dim=-1, keepdim=True) + 1e-6) * sg64
    mixed = torch.bmm(p64, s_norm)
    h_depth = (r64.view(1, n_streams, 1) * mixed).sum(dim=1)
    h_out = h_depth * torch.rsqrt((h_depth * h_depth).mean(dim=-1, keepdim=True) + 1e-6) * og64
    y64 = a64 + g64 * h_out
    y64.backward(dy.double())

    assert streams.grad is not None and p_mat.grad is not None and r_w.grad is not None
    assert anchor.grad is not None and s_gam.grad is not None and o_gam.grad is not None
    assert gate.grad is not None
    for name, t32, t64 in (
        ("y", y_k5.detach(), y64.detach()),
        ("dstreams", streams.grad, s64.grad),
        ("dbirkhoff", p_mat.grad, p64.grad),
        ("dreadout", r_w.grad, r64.grad),
        ("danchor", anchor.grad, a64.grad),
        ("dstream_gamma", s_gam.grad, sg64.grad),
        ("dout_gamma", o_gam.grad, og64.grad),
        ("dgate", gate.grad, g64.grad),
    ):
        assert t64 is not None
        max_abs = float((t32.double() - t64).abs().max().item())
        assert max_abs < 1e-5, f"k5 N=6000 {name} drift={max_abs:.3e}"

    # FP64 1st- and 2nd-order gradcheck (all inputs + None optional inputs + shared P)
    st_gc = torch.randn(4, 3, 7, dtype=torch.float64, requires_grad=True)
    p_gc = torch.softmax(torch.randn(4, 3, 3, dtype=torch.float64), dim=-1).detach().requires_grad_(
        True
    )
    r_gc = torch.softmax(torch.randn(3, dtype=torch.float64), dim=0).detach().requires_grad_(True)
    anc_gc = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)
    sg_gc = torch.randn(7, dtype=torch.float64, requires_grad=True)
    og_gc = torch.randn(7, dtype=torch.float64, requires_grad=True)
    gt_gc = torch.full((1,), 0.3, dtype=torch.float64, requires_grad=True)

    def _fn_all(si, pi, ri, ai, sgi, ogi, gi):  # type: ignore[no-untyped-def]
        return bkv2.fused_birkhoff_attnres_mix(
            si,
            pi,
            ri,
            anchor=ai,
            stream_gamma=sgi,
            out_gamma=ogi,
            gate=gi,
            eps=1e-6,
            use_triton=False,
        )

    gc_args = (st_gc, p_gc, r_gc, anc_gc, sg_gc, og_gc, gt_gc)
    assert gradcheck(_fn_all, gc_args, eps=1e-6, atol=1e-4, rtol=1e-3)
    assert gradgradcheck(_fn_all, gc_args, eps=1e-6, atol=1e-4, rtol=1e-3)

    # Optional None tensors + shared 2D birkhoff_mat
    p_sh = (
        torch.softmax(torch.randn(3, 3, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    )
    assert gradcheck(
        lambda si, pi, ri: bkv2.fused_birkhoff_attnres_mix(si, pi, ri, use_triton=False),
        (st_gc, p_sh, r_gc),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # Module wrapper check
    mod_k5 = bkv2.FusedBirkhoffAttnResMixV2(dim=32, num_streams=4, use_triton=False)
    p_eye = torch.eye(4).unsqueeze(0).expand(17, 4, 4)
    out_m = mod_k5(torch.randn(17, 4, 32), p_eye, anchor=torch.randn(17, 32))
    assert out_m.shape == (17, 32) and torch.isfinite(out_m).all()


def test_wide_model_dispatcher_and_n0_n1_prime_non_contiguous_all_5_kernels() -> None:
    """Verify wide D=768..2048 dispatcher (sm_120/sm_121) & N=0/1/prime/non-contig across k1..k5."""
    # 1) Wide D=768..2048 zero-spill launch configs on BOTH sm_120 and sm_121
    for prof in ("RTX_PRO_6000_SM120", "GB10_SM121"):
        disp = bkv2.DualBlackwellHardwareDispatcher(profile=prof)
        for kd in (64, 128):
            c1 = disp.select_scan_config(key_dim=kd, val_dim=kd, dtype=torch.float32)
            assert c1.num_warps == 8, f"{prof} k1 K={kd} must use w=8 to avoid SASS spills"
            assert c1.estimated_smem_bytes <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X
        for wide_d in bkv2.WIDE_MODEL_BENCHMARK_DIMS:
            c2 = disp.select_rotor_config(n_modalities=5, dim=wide_d, dtype=torch.float32)
            c4 = disp.select_rmsnorm_silu_gate_config(dim=wide_d, dtype=torch.float32)
            c5 = disp.select_birkhoff_attnres_mix_config(
                n_streams=4, dim=wide_d, dtype=torch.float32
            )
            expected_w = 16 if (prof == "RTX_PRO_6000_SM120" and wide_d >= 1280) else 8
            assert c2.num_warps == expected_w
            assert c4.num_warps == expected_w
            assert c5.num_warps == expected_w
            assert c2.estimated_smem_bytes <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X
            assert c4.estimated_smem_bytes <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X
            assert c5.estimated_smem_bytes <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X
        for n_big in bkv2.WIDE_MODEL_BENCHMARK_NS:
            c3 = disp.select_xsec_loss_config(n_assets=n_big, dtype=torch.float32)
            assert c3.num_warps == 8
            assert c3.estimated_smem_bytes <= bkv2.MAX_DYNAMIC_SMEM_BYTES_SM12X

    # 2) N=0 with requires_grad=True across ALL 5 kernels (k1..k5)
    q0 = torch.empty((0, 3, 2, 4), dtype=torch.float32, requires_grad=True)
    k0 = torch.empty((0, 3, 2, 4), dtype=torch.float32, requires_grad=True)
    v0 = torch.empty((0, 3, 2, 4), dtype=torch.float32, requires_grad=True)
    a0 = torch.empty((0, 3, 2), dtype=torch.float32, requires_grad=True)
    b0 = torch.empty((0, 3, 2), dtype=torch.float32, requires_grad=True)
    y1_0, s1_0 = bkv2.fused_associative_delta_scan(q0, k0, v0, a0, b0, use_triton=False)
    assert y1_0.shape == (0, 3, 2, 4) and s1_0.shape == (0, 2, 4, 4)
    (y1_0.sum() + s1_0.sum()).backward()
    assert q0.grad is not None and q0.grad.shape == q0.shape

    x2_0 = torch.empty((0, 5, 16), dtype=torch.float32, requires_grad=True)
    r2_0 = torch.ones((5, 16), dtype=torch.float32, requires_grad=True)
    l2_0 = torch.empty((0, 5), dtype=torch.float32, requires_grad=True)
    g2_0 = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    y2_0 = bkv2.fused_unitary_rotor_gate_readout(x2_0, r2_0, l2_0, gamma=g2_0, use_triton=False)
    assert isinstance(y2_0, torch.Tensor) and y2_0.shape == (0, 16)
    y2_0.sum().backward()
    assert x2_0.grad is not None and g2_0.grad is not None

    p3_0 = torch.empty((0, 6), dtype=torch.float32, requires_grad=True)
    t3_0 = torch.empty((0, 6), dtype=torch.float32)
    l3_0, z3_0 = bkv2.fused_masked_robust_zscore_huber_tail_loss(
        p3_0, t3_0, cross_section_dim=0, use_triton=False
    )
    assert z3_0.shape == (0, 6) and torch.isfinite(l3_0)
    l3_0.backward()
    assert p3_0.grad is not None and p3_0.grad.shape == (0, 6)

    s5_0 = torch.empty((0, 4, 16), dtype=torch.float32, requires_grad=True)
    p5_0 = torch.empty((0, 4, 4), dtype=torch.float32, requires_grad=True)
    r5_0 = torch.full((4,), 0.25, dtype=torch.float32, requires_grad=True)
    anc5_0 = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    y5_0 = bkv2.k5_fused_birkhoff_attnres_mix(
        s5_0, p5_0, r5_0, anchor=anc5_0, use_triton=False
    )
    assert y5_0.shape == (0, 16)
    y5_0.sum().backward()
    assert s5_0.grad is not None and r5_0.grad is not None

    # 3) N=1 / prime N=127 / prime D=769 + non-contiguous strided views on k5
    for n_sz, d_sz in ((1, 19), (127, 769)):
        s_nc = torch.randn(n_sz, 4, 2 * d_sz)[:, :, ::2].requires_grad_(True)
        p_nc = (
            torch.softmax(torch.randn(n_sz, 4, 8)[:, :, ::2], dim=-1).detach().requires_grad_(True)
        )
        r_nc = torch.softmax(torch.randn(8)[::2], dim=0).detach().requires_grad_(True)
        anc_nc = torch.randn(n_sz, 2 * d_sz)[:, 1::2].requires_grad_(True)
        assert not s_nc.is_contiguous() and not anc_nc.is_contiguous()
        y_nc = bkv2.k5_fused_birkhoff_attnres_mix(
            s_nc, p_nc, r_nc, anchor=anc_nc, use_triton=False
        )
        assert y_nc.shape == (n_sz, d_sz) and torch.isfinite(y_nc).all()
        y_nc.sum().backward()
        assert s_nc.grad is not None and torch.isfinite(s_nc.grad).all()
        assert anc_nc.grad is not None and torch.isfinite(anc_nc.grad).all()


@pytest.mark.cuda
def test_cuda_strict_fp32_triton_vs_pytorch_parity() -> None:
    """Guarded live CUDA strict-FP32 Triton vs PyTorch/FP64 parity & 0-sync across k1..k5."""
    if not torch.cuda.is_available() or not bkv2._HAS_TRITON:
        pytest.skip("CUDA + Triton required")
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
        ZeroSyncAndCuSolverDispatchGuard,
    )

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0")
    torch.manual_seed(77)

    def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        denom = float(b.double().norm().item())
        diff = float((a.double() - b.double()).norm().item())
        return diff / max(denom, 1e-12)

    # k1 wide-head (K=128) strict FP32 parity + 0-sync
    q1 = torch.randn(4, 8, 8, 128, device=dev, dtype=torch.float32) * 0.25
    k1 = torch.randn(4, 8, 8, 128, device=dev, dtype=torch.float32) * 0.25
    v1 = torch.randn(4, 8, 8, 128, device=dev, dtype=torch.float32) * 0.25
    a1 = torch.sigmoid(torch.randn(4, 8, 8, device=dev, dtype=torch.float32)) * 0.9 + 0.05
    b1 = torch.sigmoid(torch.randn(4, 8, 8, device=dev, dtype=torch.float32)) * 0.2
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_k1:
        y1_t, s1_t = bkv2.fused_associative_delta_scan(
            q1, k1, v1, a1, b1, use_triton=True
        )
    assert guard_k1.total_syncs == 0
    y1_r, s1_r = bkv2.fused_associative_delta_scan(
        q1, k1, v1, a1, b1, use_triton=False
    )
    assert _rel_l2(y1_t, y1_r) <= 1e-6
    assert _rel_l2(s1_t, s1_r) <= 1e-6

    # k2 with NaN logits + NaN x under present_mask=True + wide D=1024 + 0-sync
    x = torch.randn(64, 5, 1024, device=dev, dtype=torch.float32)
    x[3, 1, :] = float("nan")
    ang = torch.randn(5, 512, device=dev, dtype=torch.float32)
    rot = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).reshape(5, 1024)
    logits = torch.randn(64, 5, device=dev, dtype=torch.float32)
    logits[3, 1] = float("nan")
    gamma = torch.ones(1024, device=dev, dtype=torch.float32)
    pm = torch.ones(64, 5, device=dev, dtype=torch.bool)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_k2:
        y_tri = bkv2.fused_unitary_rotor_gate_readout(
            x.clone().requires_grad_(True),
            rot.clone().requires_grad_(True),
            logits.clone().requires_grad_(True),
            present_mask=pm,
            gamma=gamma.clone().requires_grad_(True),
            use_triton=True,
        )
    assert guard_k2.total_syncs == 0
    y_ref = bkv2.fused_unitary_rotor_gate_readout(
        x.clone().requires_grad_(True),
        rot.clone().requires_grad_(True),
        logits.clone().requires_grad_(True),
        present_mask=pm,
        gamma=gamma.clone().requires_grad_(True),
        use_triton=False,
    )
    assert isinstance(y_tri, torch.Tensor) and isinstance(y_ref, torch.Tensor)
    assert torch.isfinite(y_tri).all()
    assert _rel_l2(y_tri, y_ref) <= 1e-6
    assert float((y_tri - y_ref).abs().max().item()) <= 5e-6

    # k3 wide N=6000 single-pass xsec loss + 0-sync
    pred3 = torch.randn(6, 6000, device=dev, dtype=torch.float32)
    tgt3 = torch.randn(6, 6000, device=dev, dtype=torch.float32)
    msk3 = torch.ones(6, 6000, device=dev, dtype=torch.bool)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_k3:
        loss3_t, z3_t = bkv2.fused_masked_robust_zscore_huber_tail_loss(
            pred3, tgt3, valid_mask=msk3, use_triton=True
        )
    assert guard_k3.total_syncs == 0
    loss3_r, z3_r = bkv2.fused_masked_robust_zscore_huber_tail_loss(
        pred3, tgt3, valid_mask=msk3, use_triton=False
    )
    assert float((loss3_t - loss3_r).abs().max().item()) <= 1e-6
    assert _rel_l2(z3_t, z3_r) <= 1e-6

    # k4 wide D=1024 fused RMSNorm + SiLU gate + 0-sync
    x4 = torch.randn(256, 1024, device=dev, dtype=torch.float32)
    g4 = torch.randn(256, 1024, device=dev, dtype=torch.float32)
    w4 = torch.randn(1024, device=dev, dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_k4:
        y4_t = bkv2.fused_rmsnorm_silu_gate(x4, g4, w4, use_triton=True)
    assert guard_k4.total_syncs == 0
    y4_r = bkv2.fused_rmsnorm_silu_gate(x4, g4, w4, use_triton=False)
    assert _rel_l2(y4_t, y4_r) <= 1e-6
    assert float((y4_t - y4_r).abs().max().item()) <= 5e-6

    # k5 wide D=1024 fwd + bwd Triton vs FP64 exact ground truth & PyTorch + 0-sync
    s5 = torch.randn(256, 4, 1024, device=dev, dtype=torch.float32)
    p5 = torch.softmax(torch.randn(256, 4, 4, device=dev, dtype=torch.float32), dim=-1)
    r5 = torch.softmax(torch.randn(4, device=dev, dtype=torch.float32), dim=0)
    anc5 = torch.randn(256, 1024, device=dev, dtype=torch.float32)
    sg5 = torch.randn(1024, device=dev, dtype=torch.float32)
    og5 = torch.randn(1024, device=dev, dtype=torch.float32)
    gt5 = torch.full((1,), 0.2, device=dev, dtype=torch.float32)
    dy5 = torch.randn(256, 1024, device=dev, dtype=torch.float32) / 16.0

    in_t = [t.clone().requires_grad_(True) for t in (s5, p5, r5, anc5, sg5, og5, gt5)]
    in_r64 = [
        t.detach().double().requires_grad_(True)
        for t in (s5, p5, r5, anc5, sg5, og5, gt5)
    ]
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_k5:
        y5_t = bkv2.k5_fused_birkhoff_attnres_mix(
            in_t[0],
            in_t[1],
            in_t[2],
            anchor=in_t[3],
            stream_gamma=in_t[4],
            out_gamma=in_t[5],
            gate=in_t[6],
            use_triton=True,
        )
        y5_t.backward(dy5)
    assert guard_k5.total_syncs == 0

    y5_r64 = bkv2.k5_fused_birkhoff_attnres_mix(
        in_r64[0],
        in_r64[1],
        in_r64[2],
        anchor=in_r64[3],
        stream_gamma=in_r64[4],
        out_gamma=in_r64[5],
        gate=in_r64[6],
        use_triton=False,
    )
    y5_r64.backward(dy5.double())
    assert _rel_l2(y5_t, y5_r64) <= 1e-6
    assert float((y5_t.double() - y5_r64).abs().max().item()) <= 5e-6
    for idx, (at, ar) in enumerate(zip(in_t, in_r64, strict=True)):
        assert at.grad is not None and ar.grad is not None
        assert _rel_l2(at.grad, ar.grad) <= 1e-6, f"k5 grad[{idx}] rel_l2 drift"
        assert float((at.grad.double() - ar.grad).abs().max().item()) <= 5e-6, (
            f"k5 grad[{idx}] max_abs drift"
        )

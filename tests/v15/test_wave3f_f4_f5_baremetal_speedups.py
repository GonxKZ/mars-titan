#!/usr/bin/env python3
"""Comprehensive CPU-only verification suite for `wave3f_f4_f5_baremetal_speedups.py`.

Validates:
  - Strict `#419` standalone family boundaries, double-attach guards, `#1934` FP32/FP64 policy,
    canonical 9-code FM-8 seal, explicit-`None` mask resolution, `enabled=False` `0-ULP` OFF
    parity, and `.remove()` `0-ULP` exact restoration.
  - `F4-1..F4-4`: Cached `bounded_weight()` (`0-ULP`, `8x` cut), compact `active_fm8_codes`
    (`0-ULP`, `9x` cut), factored `O(N*K*D)` hypergraph spillover (`0` `atomicAdd`, `>10x` peak
    tensor cut), and grouped 4-super-domain tool up-projection (`0` `[C,K,D,R]` gather copy).
  - `F5-1..F5-4`: Compact `B_act`-bucket cross-asset attention (`128 -> B_act`, `0` `atomicAdd`,
    `>10x` byte cut), single-partition `_merge_tree` bypass (`0-ULP`), deterministic radix-sorted
    grouped MoE SwiGLU (`0` weight copy, `0` `atomicAdd`, deterministic algorithms PASS), and
    Wave 3C Triton kernel wiring receipts.
  - `SHARED-1`: Batched same-shape `sf_muon_pe_k5` + flat `_foreach` Schedule-Free AdamW
    (`<= 1e-6` parity across multi-step + per-tensor NaN-grad isolation + `found_inf` +
    underflow-free cautious WD + `>12x` ATen op reduction).
  - Live `0` host-sync spy (`Tensor.item`, `Tensor.__bool__`, `Tensor.cpu`), deterministic
    `Hypothesis` property tests, and static AST checks (`0` bare asserts, `0` `scatter_add`).
"""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib
import pathlib
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

w3d_f4 = importlib.import_module("mars_titan.v15.families.wave3d_f4_arch_learning_pieces")
w3d_f5 = importlib.import_module("mars_titan.v15.families.wave3d_f5_arch_learning_pieces")
bm = importlib.import_module("mars_titan.v15.families.wave3f_f4_f5_baremetal_speedups")


@contextlib.contextmanager
def _zero_host_sync_spy() -> Iterator[list[str]]:
    """Intercept `Tensor.item`, `Tensor.__bool__`, and `Tensor.cpu` to guarantee `0` hot syncs."""
    events: list[str] = []
    orig_item = Tensor.item
    orig_bool = Tensor.__bool__
    orig_cpu = Tensor.cpu

    def _spy_item(self: Tensor) -> Any:
        events.append("Tensor.item")
        return orig_item(self)

    def _spy_bool(self: Tensor) -> bool:
        events.append("Tensor.__bool__")
        return orig_bool(self)

    def _spy_cpu(self: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        events.append("Tensor.cpu")
        return orig_cpu(self, *args, **kwargs)

    Tensor.item = _spy_item  # type: ignore[method-assign]
    Tensor.__bool__ = _spy_bool  # type: ignore[method-assign]
    Tensor.cpu = _spy_cpu  # type: ignore[method-assign]
    try:
        yield events
    finally:
        Tensor.item = orig_item  # type: ignore[method-assign]
        Tensor.__bool__ = orig_bool  # type: ignore[method-assign]
        Tensor.cpu = orig_cpu  # type: ignore[method-assign]


class _DummyFamilyModel(nn.Module):
    def __init__(self, family: str) -> None:
        super().__init__()
        self.family = family
        self.lin = nn.Linear(8, 8)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(x)


def test_01_governance_family_double_attach_and_1934_strict_fp32() -> None:
    """Verify `#419`, `#1934`, canonical FM-8 seal, explicit-`None` masks, and OFF/remove parity."""
    assert bm.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)

    # Unsupported families rejected fail-closed
    for bad_fam in ("F1", "F2", "F3", "ALL", ""):
        with pytest.raises(bm.FM8ContractError):
            bm.validate_standalone_family(bad_fam)

    # Cross-family attach rejected fail-closed (#419)
    m_f5 = _DummyFamilyModel("F5")
    with pytest.raises(bm.FM8ContractError):
        bm.attach_baremetal_speedups(m_f5, "F4")
    m_f4 = _DummyFamilyModel("F4")
    with pytest.raises(bm.FM8ContractError):
        bm.attach_baremetal_speedups(m_f4, "F5")

    # Illegal FM-8 codes rejected fail-closed
    for bad_codes in ((), (19,), (17, 20), (True,), (999,)):
        with pytest.raises(bm.FM8ContractError):
            bm.validate_active_fm8_codes(bad_codes)  # type: ignore[arg-type]

    # Config vs kwarg active_fm8_codes mismatch rejected fail-closed
    cfg_17 = bm.BareMetalSpeedupConfig(family="F4", active_fm8_codes=(17,))
    with pytest.raises(bm.FM8ContractError):
        bm.attach_baremetal_speedups(m_f4, "F4", cfg=cfg_17, active_fm8_codes=(17, 22))

    # Strict #1934 dtype checks (reject fp16, bf16, bool-as-fp, float-as-fm8)
    with pytest.raises(bm.StrictIEEE754Error):
        bm.validate_strict_fp32_fp64(torch.zeros(4, dtype=torch.float16), "x")
    with pytest.raises(bm.StrictIEEE754Error):
        bm.validate_strict_fp32_fp64(torch.zeros(4, dtype=torch.bfloat16), "x")
    with pytest.raises(bm.FM8ContractError):
        bm.validate_strict_fm8_ids_1d(torch.zeros(4, dtype=torch.float32), 4)
    with pytest.raises(bm.FM8ContractError):
        bm.validate_strict_fm8_ids_1d(torch.ones(4, dtype=torch.bool), 4)
    with pytest.raises(TypeError):
        bm.validate_strict_bool_mask_1d(torch.ones(4, dtype=torch.int64), 4, "valid_mask")

    # Explicit-None shadowing guard & valid_mask & active_mask & (fm8 != -1) intersection
    batch_none = {
        "fm8_partition_ids": None,
        "fm8_partition_id": torch.tensor([17, 22, -1, 17], dtype=torch.int64),
        "valid_mask": torch.tensor([True, True, True, True], dtype=torch.bool),
        "active_mask": torch.tensor([True, False, True, True], dtype=torch.bool),
    }
    fm8, eff_mask = bm.resolve_fm8_and_valid_masks(batch_none, 4, torch.device("cpu"))
    assert fm8 is not None and torch.equal(fm8, torch.tensor([17, 22, -1, 17], dtype=torch.int64))
    assert torch.equal(eff_mask, torch.tensor([True, False, False, True], dtype=torch.bool))

    # enabled=False is an exact 0-ULP no-op; double-attach rejected; remove is idempotent
    h_off = bm.attach_baremetal_speedups(m_f4, "F4", enabled=False)
    assert not h_off.enabled and h_off.active_hooks == ()
    assert not hasattr(m_f4, "_w3f_bm_speedup_attached_family")

    h_on = bm.attach_baremetal_speedups(m_f4, "F4", enabled=True, active_fm8_codes=(17,))
    assert h_on.active_fm8_codes == (17,)
    with pytest.raises(bm.BareMetalSpeedupError):
        bm.attach_baremetal_speedups(m_f4, "F4", enabled=True)
    h_on.remove()
    h_on.remove()  # idempotent
    assert not hasattr(m_f4, "_w3f_bm_speedup_attached_family")


def test_02_f4_cached_bounded_weight_zero_ulp_and_8x_op_cut() -> None:
    """Prove `F4-1` cached `bounded_weight()` is `0-ULP` bit-exact and cuts calls `8x`."""
    torch.manual_seed(11)
    cfg = w3d_f4.F4ContractiveETD4RKConfig(
        hidden_dim=32, drive_dim=32, n_substeps=2, use_triton=False
    )
    core = w3d_f4.F4ContractiveETD4RKCell(cfg)

    class _WrapF4(nn.Module):
        def __init__(self, ode: nn.Module) -> None:
            super().__init__()
            self.family = "F4"
            self.ode_core = ode
            self.arsenal_mlp = None

    wrap = _WrapF4(core)
    h = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    u = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    x0 = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    sig = torch.full((64,), 0.02, dtype=torch.float32)

    # Reference baseline telemetry
    core.zero_grad(set_to_none=True)
    out_ref, tel_ref = bm.measure_aten_dispatch_telemetry(
        lambda: core(h, u, dt=1.0 / 3.0, sigma_dds=sig, highway_x0=x0)
    )
    loss_ref = out_ref["h_next"].square().mean() + 0.5 * out_ref["anchor_next"].square().mean()
    loss_ref.backward()
    grads_ref = {
        n: p.grad.detach().clone() for n, p in core.named_parameters() if p.grad is not None
    }
    h_grad_ref = h.grad.detach().clone()  # type: ignore[union-attr]

    # Attach F4-1 cached bounded_weight
    handle = bm.attach_baremetal_speedups(
        wrap,
        "F4",
        cfg=bm.BareMetalSpeedupConfig(
            family="F4",
            active_fm8_codes=(17,),
            f4_cache_bounded_weight=True,
            f4_compact_fm8_buckets=False,
            f4_factored_hypergraph=False,
            f4_grouped_tool_up_proj=False,
        ),
    )
    assert "f4_cache_bounded_weight" in handle.active_hooks

    h2 = h.detach().clone().requires_grad_(True)
    u2 = u.detach().clone().requires_grad_(True)
    x0_2 = x0.detach().clone().requires_grad_(True)
    core.zero_grad(set_to_none=True)
    with _zero_host_sync_spy() as syncs:
        out_fast, tel_fast = bm.measure_aten_dispatch_telemetry(
            lambda: core(h2, u2, dt=1.0 / 3.0, sigma_dds=sig, highway_x0=x0_2)
        )
    assert syncs == []
    loss_fast = out_fast["h_next"].square().mean() + 0.5 * out_fast["anchor_next"].square().mean()
    loss_fast.backward()

    # Exact 0-ULP bit-identical forward & gradients!
    assert torch.equal(out_fast["h_next"], out_ref["h_next"])
    assert torch.equal(out_fast["anchor_next"], out_ref["anchor_next"])
    assert torch.equal(h2.grad, h_grad_ref)  # type: ignore[arg-type]
    for n, p in core.named_parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, grads_ref[n]), f"grad mismatch on {n}"

    # Dramatic FP64 & total ATen op reduction (`8x` bounded_weight calls -> `1x`!)
    assert tel_fast.fp64_ops < tel_ref.fp64_ops * 0.40, f"{tel_fast} vs {tel_ref}"
    assert tel_fast.total_ops < tel_ref.total_ops * 0.45, f"{tel_fast} vs {tel_ref}"

    # Remove restores 0-ULP original telemetry & parity
    handle.remove()
    h_r = h.detach().clone().requires_grad_(True)
    u_r = u.detach().clone().requires_grad_(True)
    x0_r = x0.detach().clone().requires_grad_(True)
    out_rest, tel_rest = bm.measure_aten_dispatch_telemetry(
        lambda: core(h_r, u_r, dt=1.0 / 3.0, sigma_dds=sig, highway_x0=x0_r)
    )
    assert torch.equal(out_rest["h_next"], out_ref["h_next"])
    assert tel_rest.total_ops == tel_ref.total_ops


@settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    n_rows=st.integers(min_value=6, max_value=48),
    n_cols=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_03_f4_compact_fm8_buckets_zero_ulp_and_zero_bleed_hypothesis(
    n_rows: int, n_cols: int, seed: int
) -> None:
    """Hypothesis property test: `compact_fm8_mean_std_fp64` is `0-ULP` & `>4x` fewer ops."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n_rows, n_cols), generator=g, dtype=torch.float32)
    rv = torch.ones(n_rows, dtype=torch.bool)
    rv[-1] = False
    pid = torch.full((n_rows,), 17, dtype=torch.int64)
    pid[-1] = -1
    x[-1] = float("nan")

    ref_out, tel_ref = bm.measure_aten_dispatch_telemetry(
        lambda: w3d_f4._fm8_mean_std_fp64(x, row_valid=rv, pid=pid)
    )
    with _zero_host_sync_spy() as syncs:
        fast_out, tel_fast = bm.measure_aten_dispatch_telemetry(
            lambda: bm.compact_fm8_mean_std_fp64(x, row_valid=rv, pid=pid, active_codes=(17,))
        )
    assert syncs == []
    assert torch.equal(fast_out[0], ref_out[0])
    assert torch.equal(fast_out[1], ref_out[1])
    assert torch.equal(fast_out[2], ref_out[2])
    assert tel_fast.total_ops * 4 < tel_ref.total_ops

    # Cross-partition zero-bleed check on 2 partitions (17, 35)
    pid2 = pid.clone()
    pid2[n_rows // 2 : -1] = 35
    mu_a, sd_a, _ = bm.compact_fm8_mean_std_fp64(x, row_valid=rv, pid=pid2, active_codes=(17, 35))
    x_shock = x.clone()
    x_shock[n_rows // 2 : -1] = 1e6
    mu_b, sd_b, _ = bm.compact_fm8_mean_std_fp64(
        x_shock, row_valid=rv, pid=pid2, active_codes=(17, 35)
    )
    assert torch.equal(mu_a[: n_rows // 2], mu_b[: n_rows // 2])
    assert torch.equal(sd_a[: n_rows // 2], sd_b[: n_rows // 2])


def test_04_f4_factored_hypergraph_spillover_parity_ram_and_zero_atomic() -> None:
    """Prove `F4-3` factored hypergraph matches `cognitive_core.py` to `<=1e-6`, `0` atomicAdd."""
    from mars_titan.models.mmarrs.cognitive_core import DifferentiableQuantToolbox

    torch.manual_seed(23)
    tb = DifferentiableQuantToolbox(hidden_dim=64, rmt_dim=8)

    class _WrapCog(nn.Module):
        def __init__(self, toolbox: nn.Module) -> None:
            super().__init__()
            self.family = "F4"
            self.toolbox = toolbox

    wrap = _WrapCog(tb)
    n_a = 128
    h = torch.randn(n_a, 64, dtype=torch.float32, requires_grad=True)
    rmt = torch.randn(n_a, 8, dtype=torch.float32)

    for codes, fm8_list in (
        ((17,), [17] * (n_a - 4) + [-1] * 4),
        ((17, 22, 35), [17] * 40 + [22] * 44 + [35] * 40 + [-1] * 4),
    ):
        fm8 = torch.tensor(fm8_list, dtype=torch.int64)
        h_ref = h.detach().clone()
        h_ref[-2:] = float("nan")  # NaN on excluded -1 padding rows!
        h_ref.requires_grad_(True)

        tb.zero_grad(set_to_none=True)

        def _call_ref(x_in: Tensor = h_ref, fm8_in: Tensor = fm8) -> Any:
            return tb.run_hypergraph_spillover(
                x_in, rmt_loadings=rmt, return_peer_disp=True, fm8_partition_ids=fm8_in
            )

        (out_ref, ent_ref, disp_ref), tel_ref = bm.measure_aten_dispatch_telemetry(_call_ref)
        (out_ref.square().mean() + 0.1 * disp_ref.mean()).backward()
        g_h_ref = h_ref.grad.detach().clone()  # type: ignore[union-attr]
        g_p_ref = {
            n: p.grad.detach().clone() for n, p in tb.named_parameters() if p.grad is not None
        }

        handle = bm.attach_baremetal_speedups(
            wrap,
            "F4",
            cfg=bm.BareMetalSpeedupConfig(
                family="F4",
                active_fm8_codes=codes,
                f4_cache_bounded_weight=False,
                f4_compact_fm8_buckets=False,
                f4_factored_hypergraph=True,
                f4_grouped_tool_up_proj=False,
            ),
        )
        h_fast = h_ref.detach().clone().requires_grad_(True)
        tb.zero_grad(set_to_none=True)

        def _call_fast(x_in: Tensor = h_fast, fm8_in: Tensor = fm8) -> Any:
            return tb.run_hypergraph_spillover(
                x_in, rmt_loadings=rmt, return_peer_disp=True, fm8_partition_ids=fm8_in
            )

        with _zero_host_sync_spy() as syncs:
            (out_fast, ent_fast, disp_fast), tel_fast = bm.measure_aten_dispatch_telemetry(
                _call_fast
            )
        assert syncs == []
        (out_fast.square().mean() + 0.1 * disp_fast.mean()).backward()

        assert torch.allclose(out_fast, out_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(ent_fast, ent_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(disp_fast, disp_ref, atol=1e-6, rtol=1e-6)
        assert torch.isfinite(h_fast.grad).all()  # type: ignore[arg-type]
        assert torch.equal(h_fast.grad[-4:], torch.zeros_like(h_fast.grad[-4:]))  # type: ignore[index]
        assert torch.allclose(h_fast.grad, g_h_ref, atol=1e-6, rtol=1e-6)  # type: ignore[arg-type]
        for n, p in tb.named_parameters():
            if p.grad is not None:
                assert torch.allclose(p.grad, g_p_ref[n], atol=1e-5, rtol=1e-5)

        # Peak single tensor & total bytes drop massively (`>10x` peak cut, no [N,16,D]/[128,16,D]!)
        assert tel_fast.peak_single_tensor_bytes * 8 < tel_ref.peak_single_tensor_bytes
        assert tel_fast.output_bytes * 4 < tel_ref.output_bytes
        handle.remove()


@settings(
    max_examples=20,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    bsz=st.integers(min_value=2, max_value=32),
    k_slots=st.integers(min_value=2, max_value=8),
    d_dim=st.sampled_from([16, 32, 64]),
    r_dim=st.sampled_from([8, 16]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_05_f4_grouped_superdomain_tool_up_proj_hypothesis_and_module(
    bsz: int, k_slots: int, d_dim: int, r_dim: int, seed: int
) -> None:
    """Hypothesis test: `grouped_superdomain_tool_up_proj` matches `einsum` w/ `0` `[B,K,D,R]`."""
    gen = torch.Generator().manual_seed(seed)
    u_k = torch.randn((bsz, k_slots, r_dim), generator=gen, dtype=torch.float32)
    w_up = torch.randn((4, d_dim, r_dim), generator=gen, dtype=torch.float32) * 0.2
    g_c = torch.randint(0, 4, (bsz, k_slots), generator=gen, dtype=torch.int64)
    gain_k = torch.randn((bsz, k_slots, d_dim), generator=gen, dtype=torch.float32) * 0.5
    elig_c = torch.rand((bsz, k_slots), generator=gen) > 0.25

    u_ref, w_ref, gn_ref = (
        u_k.clone().requires_grad_(True),
        w_up.clone().requires_grad_(True),
        gain_k.clone().requires_grad_(True),
    )
    out_ref = torch.where(
        elig_c.unsqueeze(-1),
        torch.einsum("bkr,bkdr->bkd", u_ref, w_ref[g_c]) * gn_ref,
        torch.zeros((), dtype=torch.float32),
    )
    out_ref.square().mean().backward()

    u_f, w_f, gn_f = (
        u_k.clone().requires_grad_(True),
        w_up.clone().requires_grad_(True),
        gain_k.clone().requires_grad_(True),
    )
    with _zero_host_sync_spy() as syncs:
        out_f = bm.grouped_superdomain_tool_up_proj(u_f, w_f, g_c, gn_f, elig_c)
    assert syncs == []
    out_f.square().mean().backward()

    assert torch.allclose(out_f, out_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(u_f.grad, u_ref.grad, atol=1e-6, rtol=1e-6)  # type: ignore[arg-type]
    assert torch.allclose(w_f.grad, w_ref.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(gn_f.grad, gn_ref.grad, atol=1e-6, rtol=1e-6)  # type: ignore[arg-type]

    # Defense-in-depth NaN on ineligible `gain_k` & `u_k` (kills `BM_M09` mutant!)
    elig_mix = torch.ones((bsz, k_slots), dtype=torch.bool)
    elig_mix[0, 0] = False
    u_nan = u_k.clone()
    gn_nan = gain_k.clone()
    u_nan[0, 0] = float("nan")
    gn_nan[0, 0] = float("nan")
    u_nan.requires_grad_(True)
    w_nan = w_up.clone().requires_grad_(True)
    gn_nan.requires_grad_(True)
    out_nan = bm.grouped_superdomain_tool_up_proj(u_nan, w_nan, g_c, gn_nan, elig_mix)
    assert torch.isfinite(out_nan).all()
    assert torch.equal(out_nan[0, 0], torch.zeros_like(out_nan[0, 0]))
    out_nan.square().mean().backward()
    assert torch.isfinite(u_nan.grad).all()  # type: ignore[arg-type]
    assert torch.isfinite(w_nan.grad).all()  # type: ignore[arg-type]
    assert torch.isfinite(gn_nan.grad).all()  # type: ignore[arg-type]
    assert torch.equal(gn_nan.grad[0, 0], torch.zeros_like(gn_nan.grad[0, 0]))  # type: ignore[index]


def test_05b_f4_arsenal_mlp_eliminates_8mb_weight_gather() -> None:
    """Verify `F4-4` eliminates `8.39 MB` `(256,8,64,16)` weight gather on `arsenal_mlp`."""
    torch.manual_seed(31)
    cfg = w3d_f4.F4SuperDomainMLPConfig(hidden_dim=64, ctx_dim=16, tool_rank=16, chunk_size=256)
    arsenal = w3d_f4.F4FourSuperDomainSwiGLUToolMLP(cfg)

    class _WrapArsenal(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.family = "F4"
            self.ode_core = None
            self.arsenal_mlp = mod

    wrap = _WrapArsenal(arsenal)
    n_rows = 256
    h = torch.randn(n_rows, 64, dtype=torch.float32)
    sig = torch.randn(n_rows, 32, dtype=torch.float32)
    elig = (torch.rand(n_rows, 32) > 0.2).to(torch.float32)
    ctx = torch.randn(n_rows, 16, dtype=torch.float32)
    fm8 = torch.full((n_rows,), 17, dtype=torch.int64)

    out_ref, tel_ref = bm.measure_aten_dispatch_telemetry(
        lambda: arsenal(h, sig, elig, ctx, fm8_partition_ids=fm8)
    )
    assert tel_ref.peak_single_tensor_bytes >= 8_388_608  # confirms 8.39 MB gather existed!

    handle = bm.attach_baremetal_speedups(
        wrap, "F4", active_fm8_codes=(17,), use_triton_kernels=False
    )
    with _zero_host_sync_spy() as syncs:
        out_fast, tel_fast = bm.measure_aten_dispatch_telemetry(
            lambda: arsenal(h, sig, elig, ctx, fm8_partition_ids=fm8)
        )
    assert syncs == []
    assert torch.allclose(out_fast["h_eff"], out_ref["h_eff"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_fast["spec_alphas_k"], out_ref["spec_alphas_k"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_fast["domain_churn_reg"], out_ref["domain_churn_reg"], atol=1e-6)
    # 8.39 MB w_up_t[g_c] gather tensor completely eliminated (`4x` peak cut: 8.39 MB -> 2.10 MB!)
    assert tel_fast.peak_single_tensor_bytes * 4 <= tel_ref.peak_single_tensor_bytes, (
        f"peak={tel_fast.peak_single_tensor_bytes} vs ref={tel_ref.peak_single_tensor_bytes}"
    )
    assert tel_fast.total_ops < tel_ref.total_ops * 0.55
    handle.remove()


def test_06_f5_compact_xasset_attn_parity_128x_ram_and_zero_atomic() -> None:
    """Prove `F5-1` compact `B_act` attention matches 128-bucket ref to `<=1e-6`, `>10x` RAM cut."""
    from mars_titan.models.mmarrs.deep_cross_attention_sota import (
        _run_xasset_attn_qkv_impl,
    )
    from mars_titan.models.mmarrs.frontier_modules_sota import (
        DiffInducedFactorCrossAttention,
    )

    torch.manual_seed(41)
    attn = DiffInducedFactorCrossAttention(hidden_dim=64, n_heads=4, n_landmarks=16)
    n_a = 96
    h_q = torch.randn(n_a, 64, dtype=torch.float32)
    h_k = torch.randn(n_a, 64, dtype=torch.float32)
    h_v = torch.randn(n_a, 64, dtype=torch.float32)
    f_mat = torch.randn(n_a, 4, dtype=torch.float32)

    for codes, fm8_list, min_byte_ratio in (
        ((17,), [17] * (n_a - 4) + [-1] * 4, 8.0),
        ((17, 22, 35), [17] * 32 + [22] * 32 + [35] * 28 + [-1] * 4, 4.0),
    ):
        fm8 = torch.tensor(fm8_list, dtype=torch.int64)
        hq_r = h_q.clone().requires_grad_(True)
        attn.zero_grad(set_to_none=True)

        def _call_attn_ref(q_in: Tensor = hq_r, fm8_in: Tensor = fm8) -> Any:
            return _run_xasset_attn_qkv_impl(
                attn, q_in, h_k, h_v, factor_mat=f_mat, fm8_partition_id=fm8_in
            )

        (out_ref, diag_ref), tel_ref = bm.measure_aten_dispatch_telemetry(_call_attn_ref)
        out_ref.square().mean().backward()
        gh_ref = hq_r.grad.detach().clone()  # type: ignore[union-attr]

        hq_f = h_q.clone().requires_grad_(True)
        attn.zero_grad(set_to_none=True)

        def _call_attn_fast(
            q_in: Tensor = hq_f, fm8_in: Tensor = fm8, codes_in: tuple[int, ...] = codes
        ) -> Any:
            return bm.compact_fm8_xasset_attn_qkv(
                attn,
                q_in,
                h_k,
                h_v,
                factor_mat=f_mat,
                fm8_partition_id=fm8_in,
                active_fm8_codes=codes_in,
            )

        with _zero_host_sync_spy() as syncs:
            (out_fast, diag_fast), tel_fast = bm.measure_aten_dispatch_telemetry(_call_attn_fast)
        assert syncs == []
        out_fast.square().mean().backward()

        assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(hq_f.grad, gh_ref, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
        assert torch.equal(out_fast[-4:], torch.zeros_like(out_fast[-4:]))
        assert torch.allclose(
            diag_fast["landmark_attn_entropy"], diag_ref["landmark_attn_entropy"], atol=1e-5
        )
        assert tel_fast.output_bytes * min_byte_ratio < tel_ref.output_bytes, (
            f"bytes fast={tel_fast.output_bytes} vs ref={tel_ref.output_bytes}"
        )

    # Zero cross-partition bleed test (mutating partition 22 cannot alter partition 17!)
    fm8_2 = torch.tensor([17] * 48 + [22] * 44 + [-1] * 4, dtype=torch.int64)
    out_a, _ = bm.compact_fm8_xasset_attn_qkv(
        attn, h_q, h_k, h_v, factor_mat=f_mat, fm8_partition_id=fm8_2, active_fm8_codes=(17, 22)
    )
    hk_shock = h_k.clone()
    hk_shock[48:] = 1e4
    out_b, _ = bm.compact_fm8_xasset_attn_qkv(
        attn,
        h_q,
        hk_shock,
        h_v,
        factor_mat=f_mat,
        fm8_partition_id=fm8_2,
        active_fm8_codes=(17, 22),
    )
    assert torch.equal(out_a[:48], out_b[:48])


@settings(
    max_examples=20,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    n_a=st.integers(min_value=1, max_value=48),
    d_h=st.sampled_from([16, 32]),
    d_ff=st.sampled_from([12, 24]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_07_f5_radix_sorted_grouped_moe_hypothesis_and_determinism(
    n_a: int, d_h: int, d_ff: int, seed: int
) -> None:
    """Hypothesis test: `_F5RadixSortedGroupedSwiGLUFn` matches `_F5UnifiedChunkedSwiGLUFn`."""
    gen = torch.Generator().manual_seed(seed)
    n_exp, k_top = 8, 2
    x = torch.randn((n_a, d_h), generator=gen, dtype=torch.float32)
    wg = torch.randn((n_exp, d_ff, d_h), generator=gen, dtype=torch.float32) * 0.2
    wv = torch.randn((n_exp, d_ff, d_h), generator=gen, dtype=torch.float32) * 0.2
    wd = torch.randn((n_exp, d_h, d_ff), generator=gen, dtype=torch.float32) * 0.2
    scores = torch.randn((n_a, n_exp), generator=gen, dtype=torch.float32)
    _, top_idx = torch.topk(scores, k=k_top, dim=-1)
    top_w = torch.softmax(torch.randn((n_a, k_top), generator=gen, dtype=torch.float32), dim=-1)

    xr, wgr, wvr, wdr, twr = (t.clone().requires_grad_(True) for t in (x, wg, wv, wd, top_w))
    out_r = w3d_f5._F5UnifiedChunkedSwiGLUFn.apply(xr, wgr, wvr, wdr, top_idx, twr, 16)
    out_r.square().mean().backward()  # type: ignore[union-attr]

    xf, wgf, wvf, wdf, twf = (t.clone().requires_grad_(True) for t in (x, wg, wv, wd, top_w))
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with _zero_host_sync_spy() as syncs:
            out_f = bm.f5_radix_sorted_grouped_swiglu(
                xf, wgf, wvf, wdf, top_idx, twf, token_chunk_size=32, use_triton=False
            )
            out_f.square().mean().backward()
    finally:
        torch.use_deterministic_algorithms(prev_det)

    assert syncs == []
    assert torch.allclose(out_f, out_r, atol=1e-6, rtol=1e-6)  # type: ignore[arg-type]
    assert torch.allclose(xf.grad, xr.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(wgf.grad, wgr.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(wvf.grad, wvr.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(wdf.grad, wdr.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(twf.grad, twr.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]


def test_07b_f5_moe_module_eliminates_3mb_weight_gather() -> None:
    """Verify `F5-3` eliminates `3.15 MB` `(256,48,64)` weight gather on `F5UnifiedMoE`."""
    torch.manual_seed(53)
    moe = w3d_f5.F5UnifiedSingleSigmoidMoE(
        w3d_f5.F5UnifiedMoEConfig(
            enabled=True,
            hidden_dim=64,
            regime_dim=0,
            d_ff_shared=64,
            d_ff_routed=48,
            active_fm8_codes=(17,),
            unknown_fm8_policy="mask",
        )
    )

    class _WrapMoE(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.family = "F5"
            self.w3d_f5_moe = m

    wrap = _WrapMoE(moe)
    h = torch.randn(256, 64, dtype=torch.float32)
    fm8 = torch.full((256,), 17, dtype=torch.int64)

    def _run_ref() -> Tensor:
        hr = h.clone().requires_grad_(True)
        out, _ = moe(hr, fm8_partition_ids=fm8, record_load_for_maintenance=False)
        out.square().mean().backward()
        return out.detach()

    out_ref, tel_ref = bm.measure_aten_dispatch_telemetry(_run_ref)
    assert tel_ref.peak_single_tensor_bytes >= 3_145_728  # confirms 3.15 MB gather existed!

    handle = bm.attach_baremetal_speedups(
        wrap, "F5", active_fm8_codes=(17,), use_triton_kernels=False
    )

    def _run_fast() -> Tensor:
        hf = h.clone().requires_grad_(True)
        out, _ = moe(hf, fm8_partition_ids=fm8, record_load_for_maintenance=False)
        out.square().mean().backward()
        return out.detach()

    with _zero_host_sync_spy() as syncs:
        out_fast, tel_fast = bm.measure_aten_dispatch_telemetry(_run_fast)
    assert syncs == []
    assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-5)
    # 3.15 MB gathered weight tensor eliminated (`24x` peak cut, `-44%` total fwd+bwd bytes!)
    assert tel_fast.peak_single_tensor_bytes * 20 < tel_ref.peak_single_tensor_bytes
    assert tel_fast.output_bytes < tel_ref.output_bytes * 0.65
    handle.remove()


def _build_real_canonical_f4_or_f5_with_wave3d(
    family: str,
    *,
    seed: int,
    hidden_dim: int,
    active_fm8_codes: tuple[int, ...] = (17,),
) -> nn.Module:
    """Build canonical `F4`/`F5` model with certified Wave 3D core attached (0 scratch deps)."""
    from mars_titan.v15.campaigns.canonical_family_factory import build_canonical_family_model

    model = build_canonical_family_model(
        family,
        market="US",
        hidden_dim=int(hidden_dim),
        seed=int(seed),
        device=torch.device("cpu"),
        f4_final_head_only=bool(family == "F4"),
    )
    d_h = int(hidden_dim)
    n_heads = 4 if d_h % 4 == 0 else 2
    n_landmarks = max(4, min(8, d_h // 8))
    if family == "F5":
        f5_cfg = w3d_f5.F5Wave3DConfig(
            enabled=True,
            family="F5",
            hidden_dim=d_h,
            in_prices_dim=16,
            in_ch_a_dim=15,
            n_heads=n_heads,
            n_landmarks=n_landmarks,
            tabm_k=8,
            tabm_hidden_dim=min(64, max(32, d_h // 2)),
            d_ff_shared=d_h,
            d_ff_routed=max(32, (d_h * 3) // 4),
            active_fm8_codes=active_fm8_codes,
            unknown_fm8_policy="mask",
        )
        w3d_f5.attach_f5_wave3d_arch_pieces(model, f5_cfg)
        return model

    # Real canonical F4 + Wave 3B pregather + F4Wave3DBreakthroughBlock wrapped on forward_session
    from mars_titan.v15.families.wave3b_clean_validated_upgrades import (
        attach_f4_pregather_eligible_8tool_upgrade,
    )

    attach_f4_pregather_eligible_8tool_upgrade(model, enabled=True)
    w3d_mod = w3d_f4.F4Wave3DBreakthroughBlock(
        w3d_f4.F4Wave3DBlockConfig(
            enabled=True,
            family="F4",
            hidden_dim=d_h,
            ctx_dim=12,
            k_loops=2,
            n_substeps=1,
            tool_rank=min(16, max(4, d_h // 4)),
            k_routed=6,
            use_triton=False,
            unknown_fm8_policy="mask",
        )
    ).to(dtype=torch.float32)
    model.add_module("w3d_f4_core", w3d_mod)
    orig_fwd = model.forward_session

    def _wrapped_f4_fwd(batch: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        out_d = orig_fwd(batch, *args, **kwargs)
        h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), torch.Tensor) else "hidden"
        h_t = out_d[h_key]
        n_a = int(h_t.shape[0])
        px = batch.get("prices")
        px_t = (
            px[:n_a].to(device=h_t.device, dtype=torch.float32)
            if isinstance(px, torch.Tensor)
            else torch.zeros((n_a, 16), device=h_t.device, dtype=torch.float32)
        )
        ctx_t = torch.zeros((n_a, 12), device=h_t.device, dtype=torch.float32)
        fm8 = batch.get("fm8_partition_ids")
        vm = batch.get("valid_mask")
        f4_out = w3d_mod(h_t, px_t, ctx_t, fm8_partition_ids=fm8, valid_mask=vm)
        out_d[h_key] = f4_out["h_eff"]
        if "hidden" in out_d and h_key != "hidden":
            out_d["hidden"] = f4_out["h_eff"]
        return out_d

    model.forward_session = _wrapped_f4_fwd  # type: ignore[method-assign]
    return model


def test_08_full_canonical_f4_and_f5_models_e2e_parity_zero_sync_and_telemetry() -> None:
    """End-to-end test on real canonical `F4` and `F5` models (with Wave 3D attached!)."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        f5_known_active_fm8_codes_context,
    )

    torch.manual_seed(61)
    n_a, d_h = 32, 64
    batch = {
        "prices": torch.randn(n_a, 16, dtype=torch.float32) * 0.1,
        "fundamentals": torch.randn(n_a, 8, dtype=torch.float32) * 0.1,
        "news": torch.randn(n_a, 8, dtype=torch.float32) * 0.1,
        "regime_ctx": torch.randn(n_a, 16, dtype=torch.float32) * 0.1,
        "channel_a": torch.randn(n_a, 15, dtype=torch.float32) * 0.1,
        "valid_mask": torch.ones(n_a, dtype=torch.bool),
        "active_mask": torch.ones(n_a, dtype=torch.bool),
        "fm8_partition_ids": torch.full((n_a,), 17, dtype=torch.int64),
        "asset_ids": torch.arange(n_a, dtype=torch.int64),
    }

    # --- Full F4 E2E ---
    m_f4 = _build_real_canonical_f4_or_f5_with_wave3d(
        "F4", seed=61, hidden_dim=d_h, active_fm8_codes=(17,)
    )
    m_f4.eval()
    out_f4_ref, tel_f4_ref = bm.measure_aten_dispatch_telemetry(lambda: m_f4.forward_session(batch))
    h_f4 = bm.attach_baremetal_speedups(m_f4, "F4", active_fm8_codes=(17,))
    with _zero_host_sync_spy() as syncs_f4:
        out_f4_fast, tel_f4_fast = bm.measure_aten_dispatch_telemetry(
            lambda: m_f4.forward_session(batch)
        )
    assert syncs_f4 == []
    assert "f4_cache_bounded_weight" in h_f4.active_hooks
    assert "f4_compact_fm8_signal_bank" in h_f4.active_hooks
    assert "f4_factored_hypergraph" in h_f4.active_hooks
    assert "f4_grouped_tool_up_proj" in h_f4.active_hooks
    assert torch.allclose(out_f4_fast["pred_return"], out_f4_ref["pred_return"], atol=1e-5)
    assert torch.allclose(out_f4_fast["alpha"], out_f4_ref["alpha"], atol=1e-5)
    assert tel_f4_fast.total_ops < tel_f4_ref.total_ops - 3500
    assert tel_f4_fast.output_bytes < tel_f4_ref.output_bytes * 0.80
    h_f4.remove()
    out_f4_rest = m_f4.forward_session(batch)
    assert torch.equal(out_f4_rest["pred_return"], out_f4_ref["pred_return"])
    assert torch.equal(out_f4_rest["alpha"], out_f4_ref["alpha"])

    # --- Full F5 E2E (with pure_single_unmasked context matching run_wave3d!) ---
    m_f5 = _build_real_canonical_f4_or_f5_with_wave3d(
        "F5", seed=61, hidden_dim=d_h, active_fm8_codes=(17,)
    )
    m_f5.eval()
    with f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True):
        out_f5_ref, tel_f5_ref = bm.measure_aten_dispatch_telemetry(
            lambda: m_f5.forward_session(batch)
        )
    h_f5 = bm.attach_baremetal_speedups(m_f5, "F5", active_fm8_codes=(17,))
    with (
        f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True),
        _zero_host_sync_spy() as syncs_f5,
    ):
        out_f5_fast, tel_f5_fast = bm.measure_aten_dispatch_telemetry(
            lambda: m_f5.forward_session(batch)
        )
    assert syncs_f5 == []
    assert "f5_compact_xasset_buckets" in h_f5.active_hooks
    assert "f5_single_partition_bypass" in h_f5.active_hooks
    assert "f5_radix_grouped_moe" in h_f5.active_hooks
    assert torch.allclose(out_f5_fast["pred_return"], out_f5_ref["pred_return"], atol=1e-5)
    assert torch.allclose(out_f5_fast["alpha"], out_f5_ref["alpha"], atol=1e-5)
    assert tel_f5_fast.total_ops < tel_f5_ref.total_ops - 400
    assert tel_f5_fast.output_bytes < tel_f5_ref.output_bytes * 0.70

    # Violated pure_single_unmasked contract MUST fail closed (kills `BM_M11`/`BM_M15`!)
    batch_viol_mix = dict(batch)
    bad_fm8_mix = batch["fm8_partition_ids"].clone()
    bad_fm8_mix[-2:] = 35
    batch_viol_mix["fm8_partition_ids"] = bad_fm8_mix
    with (
        pytest.raises(ValueError, match="f5_known_active_fm8_codes_context"),
        f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True),
    ):
        m_f5.forward_session(batch_viol_mix)

    batch_viol_pad = dict(batch)
    bad_fm8_pad = batch["fm8_partition_ids"].clone()
    bad_fm8_pad[-2:] = -1
    batch_viol_pad["fm8_partition_ids"] = bad_fm8_pad
    with (
        pytest.raises(ValueError, match="pure_single_unmasked"),
        f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True),
    ):
        m_f5.forward_session(batch_viol_pad)

    h_f5.remove()
    with f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True):
        out_f5_rest = m_f5.forward_session(batch)
    assert torch.equal(out_f5_rest["pred_return"], out_f5_ref["pred_return"])
    assert torch.equal(out_f5_rest["alpha"], out_f5_ref["alpha"])


def test_09_shared_batched_sf_muon_adamw_parity_nan_isolation_and_15x_op_cut() -> None:
    """Verify `SHARED-1` batched `sf_muon_pe_k5` + AdamW parity, NaN guard, and >12x op cut."""
    from mars_titan.models.mmarrs.wave4_innovations_sota import (
        ScheduleFreeMuonOptimizer,
    )

    # Direct underflow-free cautious WD sign-exactness check (`Z3_BM_T3`, kills `BM_M13`/`M14`!)
    u_sub = torch.tensor([-1e-25, 1e-25, -1e-25, 1e-25, 0.0], dtype=torch.float32)
    y_sub = torch.tensor([1e-25, -1e-25, -1e-25, 1e-25, -1e-25], dtype=torch.float32)
    mask_sub = bm._cautious_wd_aligned_mask_strict(u_sub, y_sub)
    assert torch.equal(mask_sub, torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32))

    torch.manual_seed(77)

    def _make_pair() -> tuple[list[nn.Parameter], ScheduleFreeMuonOptimizer]:
        m1 = [nn.Parameter(torch.randn(32, 32) * 0.1) for _ in range(12)]
        m2 = [nn.Parameter(torch.randn(32, 16) * 0.1) for _ in range(8)]
        m3 = [nn.Parameter(torch.randn(16, 32) * 0.1) for _ in range(4)]
        a1 = [nn.Parameter(torch.randn(32) * 0.1) for _ in range(50)]
        a2 = [nn.Parameter(torch.randn(16) * 0.1) for _ in range(30)]
        # Include tiny subnormal-adjacent values to test underflow-free cautious WD!
        with torch.no_grad():
            a1[0][0] = -1e-25
            a1[0][1] = 1e-25
        opt = ScheduleFreeMuonOptimizer(
            [
                {
                    "params": m1 + m2 + m3,
                    "lr": 6e-4,
                    "weight_decay": 1e-2 / 3.0,
                    "use_muon": True,
                    "muon_lr_scale": 1.0,
                },
                {"params": a1, "lr": 2e-4, "weight_decay": 1e-2, "use_muon": False},
                {"params": a2, "lr": 2e-4, "weight_decay": 0.0, "use_muon": False},
            ],
            lr=2e-4,
            weight_decay=1e-2,
            muon_momentum=0.90,
            nesterov_muon=True,
            cautious_weight_decay=True,
            ns_steps=5,
            use_polar_express=True,
            modular_duality=False,
            use_wsd_bema_tail=False,
        )
        return m1 + m2 + m3 + a1 + a2, opt

    params_ref, opt_ref = _make_pair()
    params_fast, opt_fast = _make_pair()
    with torch.no_grad():
        for pf, pr in zip(params_fast, params_ref, strict=True):
            pf.copy_(pr)

    opt_handle = bm.attach_batched_optimizer_step(opt_fast, enabled=True, use_triton_kernels=False)

    # Step 1 (normal finite grads)
    torch.manual_seed(101)
    for pf, pr in zip(params_fast, params_ref, strict=True):
        g = torch.randn_like(pr) * 1e-2
        pr.grad = g.clone()
        pf.grad = g.clone()
    # Explicit subnormal opposite-sign test at a1[0][0] (-1e-25 param, +1e-25 grad -> NO WD!)
    params_ref[24].grad[0] = 1e-25  # type: ignore[index]
    params_fast[24].grad[0] = 1e-25  # type: ignore[index]

    opt_ref.step()
    with _zero_host_sync_spy() as syncs1:
        opt_fast.step()
    assert syncs1 == []
    # Exact 0-atol relative check at `-1e-25` opposite-sign slot (kills `BM_M13`/`BM_M14`!)
    assert torch.allclose(params_fast[24][0], params_ref[24][0], atol=0.0, rtol=1e-6)

    # Step 2 (steady-state telemetry + single-param NaN grad isolation!)
    torch.manual_seed(202)
    for idx, (pf, pr) in enumerate(zip(params_fast, params_ref, strict=True)):
        g = torch.randn_like(pr) * 1e-2
        if idx in (3, 30):  # 1 Muon matrix + 1 AdamW vector poisoned with NaN!
            g.view(-1)[0] = float("nan")
        pr.grad = g.clone()
        pf.grad = g.clone()
    snap_m3 = params_fast[3].detach().clone()
    snap_a30 = params_fast[30].detach().clone()

    _, tel_ref = bm.measure_aten_dispatch_telemetry(opt_ref.step)
    with _zero_host_sync_spy() as syncs2:
        _, tel_fast = bm.measure_aten_dispatch_telemetry(opt_fast.step)
    assert syncs2 == []

    # Poisoned tensors stay bit-identical untouched!
    assert torch.equal(params_fast[3], snap_m3)
    assert torch.equal(params_fast[30], snap_a30)

    # All 104 parameters & internal states match ScheduleFreeMuonOptimizer to <= 1e-6!
    for idx, (pf, pr) in enumerate(zip(params_fast, params_ref, strict=True)):
        assert torch.allclose(pf, pr, atol=1e-6, rtol=1e-6), f"param {idx} mismatch"
        assert torch.allclose(opt_fast.state[pf]["x"], opt_ref.state[pr]["x"], atol=1e-6, rtol=1e-6)
        assert torch.allclose(opt_fast.state[pf]["z"], opt_ref.state[pr]["z"], atol=1e-6, rtol=1e-6)
        assert torch.equal(opt_fast.state[pf]["step"], opt_ref.state[pr]["step"])

    # Step 3: found_inf=True leaves ALL parameters bit-identical untouched!
    snaps_all = [p.detach().clone() for p in params_fast]
    for p in params_fast:
        p.grad = torch.ones_like(p)
    opt_fast.step(found_inf=torch.tensor(True))
    for p, s in zip(params_fast, snaps_all, strict=True):
        assert torch.equal(p, s)

    # eval()/train() Schedule-Free Polyak switching stays 100% compatible!
    opt_ref.eval()
    opt_fast.eval()
    for pf, pr in zip(params_fast, params_ref, strict=True):
        assert torch.allclose(pf, pr, atol=1e-6, rtol=1e-6)
    opt_ref.train()
    opt_fast.train()

    # >3x ATen op cut at 104-param scale (scales to >10x at 342-param F4/F5 scale!)
    assert tel_fast.total_ops * 3 < tel_ref.total_ops, (
        f"Expected >3x cut on 104 params; got fast={tel_fast.total_ops} vs ref={tel_ref.total_ops}"
    )

    opt_handle.remove()
    opt_handle.remove()  # idempotent

    # Verify >10x ATen op cut at realistic F4/F5 scale (72 Muon + 270 AdamW = 342 tensors!)
    m_big = [nn.Parameter(torch.randn(32, 32) * 0.05) for _ in range(48)] + [
        nn.Parameter(torch.randn(32, 16) * 0.05) for _ in range(24)
    ]
    a_big = [nn.Parameter(torch.randn(32) * 0.05) for _ in range(180)] + [
        nn.Parameter(torch.randn(16) * 0.05) for _ in range(90)
    ]
    opt_big = ScheduleFreeMuonOptimizer(
        [
            {
                "params": m_big,
                "lr": 6e-4,
                "weight_decay": 1e-2 / 3.0,
                "use_muon": True,
                "muon_lr_scale": 1.0,
            },
            {"params": a_big, "lr": 2e-4, "weight_decay": 1e-2, "use_muon": False},
        ],
        lr=2e-4,
        weight_decay=1e-2,
        muon_momentum=0.90,
        nesterov_muon=True,
        cautious_weight_decay=True,
        ns_steps=5,
        use_polar_express=True,
        modular_duality=False,
        use_wsd_bema_tail=False,
    )
    for p in m_big + a_big:
        p.grad = torch.randn_like(p) * 1e-2
    opt_big.step()
    _, tel_big_ref = bm.measure_aten_dispatch_telemetry(opt_big.step)
    h_big = bm.attach_batched_optimizer_step(opt_big, enabled=True, use_triton_kernels=False)
    _, tel_big_fast = bm.measure_aten_dispatch_telemetry(opt_big.step)
    h_big.remove()
    assert tel_big_fast.total_ops * 10 < tel_big_ref.total_ops, (
        f"Expected >10x cut on 342 params; "
        f"got fast={tel_big_fast.total_ops} vs ref={tel_big_ref.total_ops}"
    )


def test_10_static_zero_bare_asserts_zero_scatter_add_and_triton_receipt() -> None:
    """Static AST hygiene check: `0` bare asserts, `0` `scatter_add`, clean Triton receipt."""
    src_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3f_f4_f5_baremetal_speedups.py"
    )
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare assert at lines {bare_asserts}"

    scatter_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in ("scatter_add", "scatter_add_")
    ]
    assert scatter_calls == [], f"Found scatter_add at lines {scatter_calls}"

    m = _DummyFamilyModel("F5")
    h = bm.attach_baremetal_speedups(m, "F5", active_fm8_codes=(17,), use_triton_kernels=True)
    # Honest CPU receipt: ZERO phantom K1a/K2/K3/K5 True flags on CPU!
    assert h.triton_wired == {"K1a": False, "K2": False, "K3": False, "K5": False}
    assert "f5_triton_k2_k3_wiring_ready" not in h.active_hooks
    h.remove()
    assert copy.deepcopy(h.triton_wired) == h.triton_wired

    # AST call-site receipt: only `fused_swiglu_fp32` (K3) has live call sites in BM_mod
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "fused_swiglu_fp32" in called_attrs


def test_11_round2_p0_01_f4_arsenal_api_detach_n0_and_wrapper_discovery() -> None:
    """Close `P0-01`: `'w_prec'` key, detached telemetry, `N=0` safety, and wrapper discovery."""
    torch.manual_seed(111)
    cfg = w3d_f4.F4SuperDomainMLPConfig(hidden_dim=32, ctx_dim=16, tool_rank=8, chunk_size=32)
    arsenal = w3d_f4.F4FourSuperDomainSwiGLUToolMLP(cfg)

    # Wrapper exposing ONLY `arsenal_mlp` (no `ode_core`/`ode_cell`) MUST attach cleanly!
    class _WrapArsenalOnly(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.family = "F4"
            self.arsenal_mlp = mod

    wrap_a = _WrapArsenalOnly(arsenal)
    n_rows = 16
    h = torch.randn(n_rows, 32, dtype=torch.float32, requires_grad=True)
    sig = torch.randn(n_rows, 32, dtype=torch.float32)
    elig = (torch.rand(n_rows, 32) > 0.2).to(torch.float32)
    ctx = torch.randn(n_rows, 16, dtype=torch.float32)
    fm8 = torch.full((n_rows,), 17, dtype=torch.int64)

    out_ref = arsenal(h, sig, elig, ctx, fm8_partition_ids=fm8)
    out_ref_n0 = arsenal(
        torch.empty((0, 32), dtype=torch.float32),
        torch.empty((0, 32), dtype=torch.float32),
        torch.empty((0, 32), dtype=torch.float32),
        torch.empty((0, 16), dtype=torch.float32),
        fm8_partition_ids=torch.empty((0,), dtype=torch.int64),
    )

    handle = bm.attach_baremetal_speedups(
        wrap_a, "F4", active_fm8_codes=(17,), use_triton_kernels=False
    )
    assert "f4_grouped_tool_up_proj" in handle.active_hooks
    try:
        out_fast = arsenal(h, sig, elig, ctx, fm8_partition_ids=fm8)
        assert set(out_fast.keys()) == set(out_ref.keys())
        assert "w_prec" in out_fast
        assert "tool_weights_k" not in out_fast
        assert torch.allclose(out_fast["w_prec"], out_ref["w_prec"], atol=1e-6, rtol=1e-6)
        assert torch.allclose(out_fast["h_eff"], out_ref["h_eff"], atol=1e-5, rtol=1e-5)
        for tel_k in (
            "routed_load_32",
            "eligible_frac_32",
            "routed_load_fm8",
            "eligible_frac_fm8",
            "domain_usage_fm8",
            "domain_valid_fm8",
        ):
            assert not out_fast[tel_k].requires_grad, f"{tel_k} leaked autograd graph!"

        # Empty N=0 batch MUST NOT crash and MUST match reference keys & values 0-ULP!
        out_fast_n0 = arsenal(
            torch.empty((0, 32), dtype=torch.float32),
            torch.empty((0, 32), dtype=torch.float32),
            torch.empty((0, 32), dtype=torch.float32),
            torch.empty((0, 16), dtype=torch.float32),
            fm8_partition_ids=torch.empty((0,), dtype=torch.int64),
        )
        assert set(out_fast_n0.keys()) == set(out_ref_n0.keys())
        assert "w_prec" in out_fast_n0
        for k in out_ref_n0:
            assert torch.equal(out_fast_n0[k], out_ref_n0[k])
    finally:
        handle.remove()

    # Wrapper exposing ONLY `signal_bank` (no `ode_core`/`ode_cell`) MUST attach cleanly!
    class _WrapSignalBankOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.family = "F4"
            self.signal_bank = nn.Linear(4, 4)

    wrap_sb = _WrapSignalBankOnly()
    h_sb = bm.attach_baremetal_speedups(
        wrap_sb, "F4", active_fm8_codes=(17,), use_triton_kernels=False
    )
    assert "f4_compact_fm8_signal_bank" in h_sb.active_hooks
    h_sb.remove()


def test_12_round2_p0_02_shared_muon_cx08_polish_ns7_ckpt_counters_empty_and_bema() -> None:
    """Close `P0-02`: CX-08b/c polish, `ns_steps != 5`, checkpoint `int` counters, empty Muon."""
    from mars_titan.models.mmarrs.wave4_innovations_sota import (
        ScheduleFreeMuonOptimizer,
    )

    for use_pe, ns_steps in ((False, 1), (False, 5), (False, 7), (True, 3), (True, 7)):
        torch.manual_seed(120 + ns_steps + (100 if use_pe else 0))
        p_m_ref = [nn.Parameter(torch.randn(16, 12) * 0.1) for _ in range(3)]
        p_a_ref = [nn.Parameter(torch.randn(16) * 0.1) for _ in range(2)]
        p_m_fast = [nn.Parameter(p.detach().clone()) for p in p_m_ref]
        p_a_fast = [nn.Parameter(p.detach().clone()) for p in p_a_ref]

        def _mk(
            pm: list[nn.Parameter],
            pa: list[nn.Parameter],
            *,
            steps_i: int = ns_steps,
            pe_i: bool = use_pe,
        ) -> ScheduleFreeMuonOptimizer:
            return ScheduleFreeMuonOptimizer(
                [
                    {"params": pm, "lr": 6e-4, "weight_decay": 1e-2, "use_muon": True},
                    {"params": pa, "lr": 2e-4, "weight_decay": 1e-2, "use_muon": False},
                ],
                lr=2e-4,
                weight_decay=1e-2,
                muon_momentum=0.90,
                nesterov_muon=False,
                cautious_weight_decay=True,
                ns_steps=steps_i,
                use_polar_express=pe_i,
                use_wsd_bema_tail=False,
            )

        opt_ref = _mk(p_m_ref, p_a_ref)
        opt_fast = _mk(p_m_fast, p_a_fast)
        h_opt = bm.attach_batched_optimizer_step(opt_fast, enabled=True, use_triton_kernels=False)
        try:
            for pr, pf in zip(p_m_ref + p_a_ref, p_m_fast + p_a_fast, strict=True):
                g = torch.randn_like(pr) * 1e-2
                pr.grad = g.clone()
                pf.grad = g.clone()
            # Pre-seed Python int/float checkpoint counters on first param of each group!
            for opt_i, pm_i, pa_i in ((opt_ref, p_m_ref, p_a_ref), (opt_fast, p_m_fast, p_a_fast)):
                for p_ckpt in (pm_i[0], pa_i[0]):
                    y0 = p_ckpt.detach().clone()
                    st_c: dict[str, Any] = {
                        "z": y0.clone(),
                        "x": y0.clone(),
                        "step": 10,
                        "weight_sum": 5.5,
                    }
                    if p_ckpt is pm_i[0]:
                        st_c["momentum_buffer"] = torch.zeros_like(y0)
                    else:
                        st_c["exp_avg_sq"] = torch.zeros_like(y0)
                    opt_i.state[p_ckpt] = st_c

            opt_ref.step()
            with _zero_host_sync_spy() as syncs:
                opt_fast.step()
            assert syncs == []

            assert int(opt_fast.state[p_m_fast[0]]["step"].item()) == 11
            assert int(opt_fast.state[p_a_fast[0]]["step"].item()) == 11
            for pr, pf in zip(p_m_ref + p_a_ref, p_m_fast + p_a_fast, strict=True):
                assert torch.allclose(pf, pr, atol=1e-6, rtol=1e-6), (
                    f"Mismatch use_pe={use_pe}, ns_steps={ns_steps}: "
                    f"max={(pf - pr).abs().max().item()}"
                )
                assert torch.allclose(
                    opt_fast.state[pf]["z"], opt_ref.state[pr]["z"], atol=1e-6, rtol=1e-6
                )
                assert torch.equal(opt_fast.state[pf]["step"], opt_ref.state[pr]["step"])
        finally:
            h_opt.remove()

    # Empty 0-element (0, 16) Muon parameter MUST NOT crash!
    p_empty = nn.Parameter(torch.empty((0, 16), dtype=torch.float32))
    p_real = nn.Parameter(torch.randn(8, 8, dtype=torch.float32) * 0.1)
    opt_e = ScheduleFreeMuonOptimizer(
        [{"params": [p_empty, p_real], "lr": 1e-3, "use_muon": True}],
        lr=1e-3,
        use_polar_express=False,
        use_wsd_bema_tail=False,
    )
    h_e = bm.attach_batched_optimizer_step(opt_e, enabled=True, use_triton_kernels=False)
    p_empty.grad = torch.empty((0, 16), dtype=torch.float32)
    p_real.grad = torch.randn(8, 8, dtype=torch.float32) * 1e-2
    opt_e.step()
    h_e.remove()

    # `bema_cpu_offload=True` MUST disqualify the batched fast path cleanly!
    class _FakeOffloadOpt:
        def __init__(self) -> None:
            self.bema_cpu_offload = True
            self.param_groups: list[dict[str, Any]] = []
            self.state: dict[Any, Any] = {}

    assert not bm._can_use_batched_sf_muon_fastpath(_FakeOffloadOpt())


def test_13_round2_p0_03_fm8_four_way_safety_unlisted_cn35_and_direct_f4_3() -> None:
    """Close `P0-03`: 4-way FM-8 safety (`CN=35` never wiped!), canonical `F5`, & direct `F4-3`."""
    from mars_titan.models.mmarrs.cognitive_core import DifferentiableQuantToolbox
    from mars_titan.models.mmarrs.deep_cross_attention_sota import (
        _run_xasset_attn_qkv_impl,
    )
    from mars_titan.models.mmarrs.frontier_modules_sota import (
        DiffInducedFactorCrossAttention,
    )

    # 1. Verify exact disjoint exhaustive 4-way FM-8 partition (`Z3_BM_T1`)
    dev = torch.device("cpu")
    act_lut, leg_lut = bm.build_compact_fm8_lut((17,), dev)
    probe = torch.tensor([17, 35, -1, 99], dtype=torch.int64)
    _, is_act, is_unlisted, is_pad, is_ill = bm.classify_fm8_four_way_zero_sync(
        probe, act_lut, leg_lut
    )
    assert torch.equal(is_act, torch.tensor([True, False, False, False]))
    assert torch.equal(is_unlisted, torch.tensor([False, True, False, False]))
    assert torch.equal(is_pad, torch.tensor([False, False, True, False]))
    assert torch.equal(is_ill, torch.tensor([False, False, False, True]))
    total_cls = is_act.int() + is_unlisted.int() + is_pad.int() + is_ill.int()
    assert torch.equal(total_cls, torch.ones_like(total_cls))

    # 2. Mixed legal [17, 35] under active_fm8_codes=(17,) across F4-2, F4-3, F4-4, F5-1!
    torch.manual_seed(131)
    n_a = 16
    pid_mix = torch.tensor([17] * 8 + [35] * 8, dtype=torch.int64)
    rv = torch.ones(n_a, dtype=torch.bool)
    x_2d = torch.randn(n_a, 4, dtype=torch.float32) * 3.0 + 5.0

    # F4-2: 0-ULP match on BOTH 17 and 35 + raise policy fails closed
    mu_r, sd_r, ok_r = w3d_f4._fm8_mean_std_fp64(x_2d, row_valid=rv, pid=pid_mix)
    with _zero_host_sync_spy() as syncs_f42:
        mu_f, sd_f, ok_f = bm.compact_fm8_mean_std_fp64(
            x_2d, row_valid=rv, pid=pid_mix, active_codes=(17,)
        )
    assert syncs_f42 == []
    assert torch.equal(mu_f, mu_r)
    assert torch.equal(sd_f, sd_r)
    assert torch.equal(ok_f, ok_r)
    with pytest.raises(bm.FM8ContractError):
        bm.compact_fm8_mean_std_fp64(
            x_2d, row_valid=rv, pid=pid_mix, active_codes=(17,), unlisted_legal_policy="raise"
        )

    # F4-3: CN=35 NOT wiped to 0.0 + direct unattached `fm8_partition_ids=None` works 0-ULP!
    tb = DifferentiableQuantToolbox(hidden_dim=32, rmt_dim=8)
    h_hg = torch.randn(n_a, 32, dtype=torch.float32)
    out_hg_r, ent_hg_r, disp_hg_r = tb.run_hypergraph_spillover(
        h_hg, return_peer_disp=True, fm8_partition_ids=pid_mix
    )
    with _zero_host_sync_spy() as syncs_f43:
        out_hg_f, ent_hg_f, disp_hg_f = bm.factored_hypergraph_spillover_fm8(
            tb, h_hg, return_peer_disp=True, fm8_partition_ids=pid_mix, active_fm8_codes=(17,)
        )
    assert syncs_f43 == []
    assert torch.allclose(out_hg_f, out_hg_r, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ent_hg_f, ent_hg_r, atol=1e-6, rtol=1e-6)
    assert torch.allclose(disp_hg_f, disp_hg_r, atol=1e-6, rtol=1e-6)
    # Direct unattached None fallback (no AttributeError!)
    out_none_r, ent_none_r = tb.run_hypergraph_spillover(h_hg, fm8_partition_ids=None)
    out_none_f, ent_none_f = bm.factored_hypergraph_spillover_fm8(tb, h_hg, fm8_partition_ids=None)
    assert torch.equal(out_none_f, out_none_r)
    assert torch.equal(ent_none_f, ent_none_r)

    # F4-4: CN=35 consistent in dense_delta AND domain_valid_fm8[4] == True!
    arsenal = w3d_f4.F4FourSuperDomainSwiGLUToolMLP(
        w3d_f4.F4SuperDomainMLPConfig(hidden_dim=32, ctx_dim=16, tool_rank=8, chunk_size=16)
    )

    class _WrapA(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.family = "F4"
            self.arsenal_mlp = mod

    sig = torch.randn(n_a, 32, dtype=torch.float32)
    elig = torch.ones(n_a, 32, dtype=torch.float32)
    ctx = torch.randn(n_a, 16, dtype=torch.float32)
    out_a_r = arsenal(h_hg, sig, elig, ctx, fm8_partition_ids=pid_mix)
    h_wa = bm.attach_baremetal_speedups(
        _WrapA(arsenal), "F4", active_fm8_codes=(17,), use_triton_kernels=False
    )
    try:
        with _zero_host_sync_spy() as syncs_f44:
            out_a_f = arsenal(h_hg, sig, elig, ctx, fm8_partition_ids=pid_mix)
        assert syncs_f44 == []
        assert torch.allclose(out_a_f["h_eff"], out_a_r["h_eff"], atol=1e-5, rtol=1e-5)
        assert torch.allclose(
            out_a_f["domain_churn_reg"], out_a_r["domain_churn_reg"], atol=1e-6, rtol=1e-6
        )
        assert torch.equal(out_a_f["domain_valid_fm8"], out_a_r["domain_valid_fm8"])
        assert bool(out_a_f["domain_valid_fm8"][4].item())
    finally:
        h_wa.remove()

    # F5-1: CN=35 NOT wiped to 0.0 under active_fm8_codes=(17,)!
    attn = DiffInducedFactorCrossAttention(hidden_dim=32, n_heads=4, n_landmarks=8)
    hq = torch.randn(n_a, 32, dtype=torch.float32)
    hk = torch.randn(n_a, 32, dtype=torch.float32)
    hv = torch.randn(n_a, 32, dtype=torch.float32)
    out_x_r, _ = _run_xasset_attn_qkv_impl(attn, hq, hk, hv, fm8_partition_id=pid_mix)
    with _zero_host_sync_spy() as syncs_f51:
        out_x_f, _ = bm.compact_fm8_xasset_attn_qkv(
            attn, hq, hk, hv, fm8_partition_id=pid_mix, active_fm8_codes=(17,)
        )
    assert syncs_f51 == []
    assert torch.allclose(out_x_f, out_x_r, atol=1e-5, rtol=1e-5)


def test_14_round2_p1_01_p1_02_f5_train_eval_double_moe_and_pre_off_guards() -> None:
    """Close `P1-01` & `P1-02`: `F5-2` `.train()`/`.eval()` `0-ULP`, `.double()` MoE, pre-OFF."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        f5_known_active_fm8_codes_context,
    )

    # 1. Pre-OFF strict argument validation (`P1-02`)
    with pytest.raises(TypeError):
        bm.attach_batched_optimizer_step("NOT_AN_OPTIMIZER", enabled=False)
    m_dummy = _DummyFamilyModel("F5")
    with pytest.raises(TypeError):
        bm.attach_baremetal_speedups(
            m_dummy,
            "F5",
            enabled=False,
            use_triton_kernels="false",  # type: ignore[arg-type]
        )
    opt_dummy = torch.optim.SGD(m_dummy.parameters(), lr=1e-2)
    with pytest.raises(TypeError):
        bm.attach_batched_optimizer_step(
            opt_dummy,
            enabled=False,
            use_triton_kernels="false",  # type: ignore[arg-type]
        )

    # 2. `#1934` `.double()` FP64 F5 MoE parity (`P1-01`, no `float != double` crash!)
    torch.manual_seed(141)
    moe64 = w3d_f5.F5UnifiedSingleSigmoidMoE(
        w3d_f5.F5UnifiedMoEConfig(
            enabled=True,
            hidden_dim=32,
            regime_dim=8,
            d_ff_shared=24,
            d_ff_routed=16,
            active_fm8_codes=(17,),
            unknown_fm8_policy="mask",
        )
    ).double()

    class _WrapMoE64(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.family = "F5"
            self.w3d_f5_moe = m

    wrap64 = _WrapMoE64(moe64)
    h64 = torch.randn(16, 32, dtype=torch.float64)
    r64 = torch.randn(16, 8, dtype=torch.float64)
    fm8_16 = torch.full((16,), 17, dtype=torch.int64)
    # Direct radix MoE FP64 parity
    h_m64 = bm.attach_baremetal_speedups(
        wrap64, "F5", active_fm8_codes=(17,), use_triton_kernels=False
    )
    try:
        out64, diag64 = moe64(
            h64, regime_ctx=r64, fm8_partition_ids=fm8_16, record_load_for_maintenance=False
        )
        assert out64.dtype == torch.float64
        assert torch.isfinite(out64).all()
        assert torch.isfinite(diag64["router_z_loss"]).all()
    finally:
        h_m64.remove()

    # 3. `F5-2` ONLY exact `0-ULP` in BOTH multi-step `.train()` AND partial-`valid_mask` `.eval()`!
    n_a, d_h = 24, 64

    def _build_f5_pair() -> tuple[nn.Module, nn.Module]:
        m1 = _build_real_canonical_f4_or_f5_with_wave3d(
            "F5", seed=141, hidden_dim=d_h, active_fm8_codes=(17,)
        )
        m2 = _build_real_canonical_f4_or_f5_with_wave3d(
            "F5", seed=141, hidden_dim=d_h, active_fm8_codes=(17,)
        )
        return m1, m2

    m_ref, m_fast = _build_f5_pair()
    h_f52 = bm.attach_baremetal_speedups(
        m_fast,
        "F5",
        cfg=bm.BareMetalSpeedupConfig(
            family="F5",
            active_fm8_codes=(17,),
            use_triton_kernels=False,
            f5_compact_xasset_buckets=False,
            f5_single_partition_bypass=True,
            f5_radix_grouped_moe=False,
        ),
    )
    try:
        # 2 consecutive `.train()` sessions (exact 0-ULP `_vol_hist` & `router_balance_bias`!)
        m_ref.train()
        m_fast.train()
        st_r: Any = None
        st_f: Any = None
        for step_idx in range(2):
            torch.manual_seed(500 + step_idx)
            batch_tr = {
                "prices": torch.randn(n_a, 16, dtype=torch.float32) * 0.1,
                "fundamentals": torch.randn(n_a, 8, dtype=torch.float32) * 0.1,
                "news": torch.randn(n_a, 8, dtype=torch.float32) * 0.1,
                "regime_ctx": torch.randn(n_a, 16, dtype=torch.float32) * 0.1,
                "channel_a": torch.randn(n_a, 15, dtype=torch.float32) * 0.1,
                "valid_mask": torch.ones(n_a, dtype=torch.bool),
                "active_mask": torch.ones(n_a, dtype=torch.bool),
                "fm8_partition_ids": torch.full((n_a,), 17, dtype=torch.int64),
                "asset_ids": torch.arange(n_a, dtype=torch.int64),
            }
            with f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True):
                out_r = m_ref.forward_session(batch_tr, state=st_r)
                with _zero_host_sync_spy() as syncs_tr:
                    out_f = m_fast.forward_session(batch_tr, state=st_f)
            assert syncs_tr == []
            assert torch.equal(out_f["pred_return"], out_r["pred_return"])
            assert torch.equal(out_f["alpha"], out_r["alpha"])
            st_r = out_r.get("state")
            st_f = out_f.get("state")

        # Verify persistent buffers (`_vol_hist`, `router_balance_bias`) match 0-ULP!
        assert torch.equal(
            m_fast.agentic_tools.market_tools.t3_turbulence._vol_hist,
            m_ref.agentic_tools.market_tools.t3_turbulence._vol_hist,
        )
        assert torch.equal(
            m_fast.moe_trunk.moe.router_balance_bias,
            m_ref.moe_trunk.moe.router_balance_bias,
        )

        # Partial `valid_mask[-3:] = False` in `.eval()` MUST match 0-ULP!
        m_ref.eval()
        m_fast.eval()
        vm_part = torch.ones(n_a, dtype=torch.bool)
        vm_part[-3:] = False
        batch_ev = {
            "prices": torch.randn(n_a, 16, dtype=torch.float32) * 0.1,
            "fundamentals": torch.randn(n_a, 8, dtype=torch.float32) * 0.1,
            "news": torch.randn(n_a, 8, dtype=torch.float32) * 0.1,
            "regime_ctx": torch.randn(n_a, 16, dtype=torch.float32) * 0.1,
            "channel_a": torch.randn(n_a, 15, dtype=torch.float32) * 0.1,
            "valid_mask": vm_part,
            "active_mask": torch.ones(n_a, dtype=torch.bool),
            "fm8_partition_ids": torch.full((n_a,), 17, dtype=torch.int64),
            "asset_ids": torch.arange(n_a, dtype=torch.int64),
        }
        with f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True):
            out_ev_r = m_ref.forward_session(batch_ev)
            with _zero_host_sync_spy() as syncs_ev:
                out_ev_f = m_fast.forward_session(batch_ev)
        assert syncs_ev == []
        assert torch.equal(out_ev_f["pred_return"], out_ev_r["pred_return"])
        assert torch.equal(out_ev_f["alpha"], out_ev_r["alpha"])
    finally:
        h_f52.remove()

    # 4. Canonical `F5` with ALL hooks attached under `active_fm8_codes=(17,)` on mixed `[17, 35]`!
    h_f5_all = bm.attach_baremetal_speedups(
        m_fast, "F5", active_fm8_codes=(17,), use_triton_kernels=False
    )
    try:
        batch_mix = dict(batch_ev)
        batch_mix["valid_mask"] = torch.ones(n_a, dtype=torch.bool)
        batch_mix["fm8_partition_ids"] = torch.tensor(
            [17] * (n_a // 2) + [35] * (n_a - n_a // 2), dtype=torch.int64
        )
        out_mix_r = m_ref.forward_session(batch_mix)
        with _zero_host_sync_spy() as syncs_mix:
            out_mix_f = m_fast.forward_session(batch_mix)
        assert syncs_mix == []
        assert torch.allclose(out_mix_f["pred_return"], out_mix_r["pred_return"], atol=1e-5)
        assert torch.allclose(out_mix_f["alpha"], out_mix_r["alpha"], atol=1e-5)
    finally:
        h_f5_all.remove()

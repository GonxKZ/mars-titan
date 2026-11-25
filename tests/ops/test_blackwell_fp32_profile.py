"""CPU-only unit tests for Dual-Blackwell strict-FP32 hardware profile & budgeter."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.ops.blackwell_fp32_profile import (
    FULL_HISTORY_MARKETS,
    HARDWARE_SPECS,
    PRODUCTION_MODEL_CATALOG,
    BlackwellProfile,
    apply_blackwell_fp32_profile,
    blackwell_precision_context,
    budget_full_universe_fp32,
    build_blackwell_profile,
    build_full_campaign_budget_report,
    compute_mps_worker_packing,
    detect_hardware_target,
    estimate_strict_fp32_vram_gb,
    normalize_precision_mode,
    render_launcher_env_and_plan,
    run_precision_comparison,
    validate_compile_mode,
    verify_lossless_fp32_parity,
    verify_module_fp32_fwd_bwd_parity,
)

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mars_titan"
    / "ops"
    / "blackwell_fp32_profile.py"
)


class _ZeroSyncDispatchGuard(TorchDispatchMode):
    """Fails immediately if any aten host-sync op runs during parity verification."""

    _FORBIDDEN = ("_local_scalar_dense", "nonzero", "unique")

    def __init__(self) -> None:
        super().__init__()
        self.sync_hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        name = str(func)
        if any(tok in name for tok in self._FORBIDDEN):
            self.sync_hits.append(name)
        return func(*args, **(kwargs or {}))


# ---------------------------------------------------------------------------
# 1. Auto-Detection & Platform Selection (sm_120 vs sm_121 vs cpu)
# ---------------------------------------------------------------------------


def test_detect_hardware_target_all_platforms() -> None:
    t120, i120 = detect_hardware_target(
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        compute_capability=(12, 0),
        vram_gb=96.0,
    )
    assert t120 == "sm_120"
    assert i120["is_native_blackwell"] is True
    assert i120["vram_gb"] == pytest.approx(96.0)

    t121, i121 = detect_hardware_target(
        device_name="NVIDIA GB10",
        compute_capability=(12, 1),
        vram_gb=128.0,
    )
    assert t121 == "sm_121"
    assert i121["is_native_blackwell"] is True
    assert i121["vram_gb"] == pytest.approx(128.0)

    t_cpu, i_cpu = detect_hardware_target(device_name="cpu", compute_capability=(0, 0), vram_gb=0.0)
    assert t_cpu == "cpu"
    assert i_cpu["is_native_blackwell"] is False

    # Non-Blackwell discrete GPU fallback marks is_native_blackwell=False
    t_old, i_old = detect_hardware_target(
        device_name="NVIDIA A100-SXM4-80GB", compute_capability=(8, 0), vram_gb=80.0
    )
    assert t_old == "sm_120"
    assert i_old["is_native_blackwell"] is False


def test_sm120_vs_sm121_vs_cpu_profiles_and_safety_guards() -> None:
    p120 = build_blackwell_profile("sm_120")
    assert p120.precision == "fp32_strict"
    assert p120.allow_tf32 is False
    assert p120.autocast_enabled is False
    assert p120.matmul_precision == "highest"
    assert p120.sdpa_backend == "MATH"
    assert p120.compute_dtype is torch.float32
    assert p120.master_dtype is torch.float32
    assert p120.use_pinned_prefetch is True
    assert p120.non_blocking_h2d is True
    assert p120.gc_freeze_after_step0 is True
    assert p120.mps_enabled is True
    assert "expandable_segments:True" in p120.allocator_conf
    assert p120.cuda_arch_list == "12.0"

    p121 = build_blackwell_profile("sm_121")
    assert p121.precision == "fp32_strict"
    assert p121.allocator_conf == "max_split_size_mb:64"
    assert "expandable_segments" not in p121.allocator_conf
    assert p121.cuda_module_loading == "LAZY"
    assert p121.omp_num_threads == 2
    assert p121.mkl_num_threads == 2
    assert p121.use_pinned_prefetch is False
    assert p121.non_blocking_h2d is False
    assert p121.gc_freeze_after_step0 is True
    assert p121.session_store_mode == "slab64"
    assert p121.cuda_arch_list == "12.1"

    p_cpu = build_blackwell_profile("cpu")
    assert p_cpu.precision == "fp32_strict"
    assert p_cpu.use_triton_fused_ops is False
    assert p_cpu.use_fused_adamw is False
    assert p_cpu.gc_freeze_after_step0 is False
    assert BlackwellProfile().gc_freeze_after_step0 is True
    assert p_cpu.to_runtime_config().precision_mode == "fp32_strict"

    # F3 catalog calibration & canonical family label (`mmarrs_titan`, 1,676,719 params @ D=128)
    f3_spec = PRODUCTION_MODEL_CATALOG["F3_mor_loom_pc"]
    assert f3_spec.params_at_d128 == 1_676_719
    assert f3_spec.family == "mmarrs_titan"
    f3_budget_128 = budget_full_universe_fp32(
        "F3_mor_loom_pc", market="US", target="sm_120", hidden_dim=128
    )
    assert f3_budget_128["family"] == "mmarrs_titan"
    assert f3_budget_128["n_params"] == 1_676_719

    # Guard 1: sm_121 MUST reject expandable_segments:True
    with pytest.raises(ValueError, match="expandable_segments"):
        BlackwellProfile(
            target="sm_121",
            allocator_conf="expandable_segments:True,max_split_size_mb:64",
        )

    # Guard 2: PyTorch 2.14 reduce-overhead + dynamic=True SIGSEGV blocked
    with pytest.raises(ValueError, match="reduce-overhead"):
        validate_compile_mode("reduce-overhead", dynamic=True)
    assert validate_compile_mode("default", dynamic=True) == "default"
    assert validate_compile_mode("reduce-overhead", dynamic=False) == "reduce-overhead"

    # Alias normalization
    assert normalize_precision_mode("fp32") == "fp32_strict"
    assert normalize_precision_mode("tf32_fast") == "tf32"
    assert normalize_precision_mode("bf16_amp") == "bf16"
    with pytest.raises(ValueError):
        normalize_precision_mode("fp8_e4m3")


# ---------------------------------------------------------------------------
# 2. Strict FP32 Enforcement, Flag Restoration & Scoped Context
# ---------------------------------------------------------------------------


def test_apply_strict_fp32_profile_and_context_restoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k in (
        "TORCH_CUDA_ARCH_LIST",
        "CMAKE_CUDA_ARCHITECTURES",
        "PYTORCH_CUDA_ALLOC_CONF",
        "CUDA_MODULE_LOADING",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        monkeypatch.delenv(k, raising=False)

    prof = build_blackwell_profile("sm_121", precision="fp32_strict")
    info = apply_blackwell_fp32_profile(prof, apply_env=True, override_env=True, device="cpu")
    try:
        assert info["precision"] == "fp32_strict"
        assert info["autocast_enabled"] is False
        assert info["allow_tf32"] is False
        assert info["matmul_precision"] == "highest"
        assert info["sdpa_backend"] == "MATH"
        assert torch.get_float32_matmul_precision() == "highest"
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            assert torch.backends.cuda.matmul.allow_tf32 is False
        if hasattr(torch.backends, "cudnn"):
            assert torch.backends.cudnn.allow_tf32 is False
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:64"
        assert os.environ["CUDA_MODULE_LOADING"] == "LAZY"
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["MKL_NUM_THREADS"] == "2"

        # Scoped tf32 context must temporarily flip flags and restore fp32_strict on exit
        with blackwell_precision_context("tf32", device="cpu"):
            assert torch.get_float32_matmul_precision() == "high"
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "highest"
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            assert torch.backends.cuda.matmul.allow_tf32 is False
    finally:
        prev = info["previous_flags"]
        torch.set_float32_matmul_precision(prev["float32_matmul_precision"])
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = prev["cuda_matmul_allow_tf32"]
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = prev["cudnn_allow_tf32"]
            torch.backends.cudnn.deterministic = prev["cudnn_deterministic"]
            torch.backends.cudnn.benchmark = prev["cudnn_benchmark"]
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(prev["deterministic_algorithms"], warn_only=True)


# ---------------------------------------------------------------------------
# 3. Zero-Sync Static AST Audit & Live Lossless Parity Verifier
# ---------------------------------------------------------------------------


def test_audit_zero_host_syncs_exact_zero() -> None:
    res = audit_zero_host_syncs(MODULE_PATH)
    assert res["files_scanned"] == 1
    assert res["total_findings"] == 0, f"Host-sync findings: {res['findings']}"
    assert res["forward_findings"] == 0
    assert res["clean"] is True


def test_lossless_parity_verifier_zero_sync_and_edge_cases() -> None:
    torch.manual_seed(42)
    ref = torch.randn(64, 32, dtype=torch.float32)
    cand_ok = ref + 1e-7 * torch.randn_like(ref)
    cand_bad = ref + 1e-2 * torch.ones_like(ref)
    cand_nan = ref.clone()
    cand_nan[0, 0] = float("nan")
    cand_inf = ref.clone()
    cand_inf[1, 2] = float("inf")

    with _ZeroSyncDispatchGuard() as guard:
        rep_ok = verify_lossless_fp32_parity(ref, cand_ok, max_abs_tol=1e-5)
        rep_bad = verify_lossless_fp32_parity(ref, cand_bad, max_abs_tol=1e-5)
        rep_nan = verify_lossless_fp32_parity(ref, cand_nan, max_abs_tol=1e-5)
        rep_inf = verify_lossless_fp32_parity(ref, cand_inf, max_abs_tol=1e-5)
        rep_empty = verify_lossless_fp32_parity(
            torch.empty(0, 8, dtype=torch.float32),
            torch.empty(0, 8, dtype=torch.float32),
        )
    assert guard.sync_hits == [], f"Unexpected host-sync ops: {guard.sync_hits}"

    assert bool(rep_ok["passed"].item()) is True
    assert float(rep_ok["max_abs_err"].item()) < 1e-5
    assert int(rep_ok["nan_count"].item()) == 0
    assert int(rep_ok["inf_count"].item()) == 0

    assert bool(rep_bad["passed"].item()) is False
    assert float(rep_bad["max_abs_err"].item()) >= 9e-3

    assert bool(rep_nan["passed"].item()) is False
    assert int(rep_nan["nan_count"].item()) == 1

    assert bool(rep_inf["passed"].item()) is False
    assert int(rep_inf["inf_count"].item()) == 1

    assert bool(rep_empty["passed"].item()) is True
    assert float(rep_empty["max_abs_err"].item()) == 0.0

    with pytest.raises(ValueError, match="shape mismatch"):
        verify_lossless_fp32_parity(ref, torch.zeros(4, 4))


def test_precision_comparison_and_module_fwd_bwd_parity_zero_sync() -> None:
    torch.manual_seed(7)
    lin = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 16))
    x = torch.randn(48, 32, dtype=torch.float32)

    with _ZeroSyncDispatchGuard() as guard:
        comp = run_precision_comparison(
            lin,
            x,
            device="cpu",
            precisions=("fp32_strict", "tf32", "bf16"),
            max_abs_tol=1e-5,
            rel_l2_tol=1e-4,
        )
        fb_rep = verify_module_fp32_fwd_bwd_parity(lin, lin, x, max_abs_tol=1e-5, rel_l2_tol=1e-4)
    assert guard.sync_hits == [], f"Unexpected host-sync ops: {guard.sync_hits}"

    assert bool(comp["fp32_strict"]["passed"].item()) is True
    assert float(comp["fp32_strict"]["max_abs_err"].item()) == 0.0
    assert int(comp["bf16"]["nan_count"].item()) == 0
    # BF16 downcast on linear MLP shows genuine quantization drift vs strict FP32
    assert float(comp["bf16"]["max_abs_err"].item()) > 1e-4

    assert bool(fb_rep["passed"].item()) is True
    assert float(fb_rep["fwd_max_abs_err"].item()) == 0.0
    assert float(fb_rep["bwd_max_abs_err"].item()) == 0.0
    assert int(fb_rep["nan_count"].item()) == 0


# ---------------------------------------------------------------------------
# 4. Full-Universe N=6,000 × 5-Modality × D3 × Full 2000–2023 Budgeter
# ---------------------------------------------------------------------------


def test_unclamped_vram_model_distinguishes_fp32_vs_bf16_and_surfaces_oom() -> None:
    v_fp32 = estimate_strict_fp32_vram_gb(
        n_params=2_900_000,
        n_assets=6000,
        hidden_dim=256,
        backbone_layers=4,
        max_loops=2,
        tabm_k=8,
        bptt_steps=2,
        is_3mem=True,
        has_consolidation_emas=True,
        precision="fp32_strict",
    )
    v_bf16 = estimate_strict_fp32_vram_gb(
        n_params=2_900_000,
        n_assets=6000,
        hidden_dim=256,
        backbone_layers=4,
        max_loops=2,
        tabm_k=8,
        bptt_steps=2,
        is_3mem=True,
        has_consolidation_emas=True,
        precision="bf16",
    )
    # Strict FP32 uses strictly more activation VRAM than BF16, yet still fits comfortably on 96 GB!
    assert v_fp32 > v_bf16 > 1.2
    assert v_fp32 < HARDWARE_SPECS["sm_120"].usable_vram_gb

    # Monster config MUST NOT clamp downward — cleanly surfaces OOM (>84 GB usable)
    v_monster = estimate_strict_fp32_vram_gb(
        n_params=4_000_000_000,
        n_assets=6000,
        hidden_dim=4096,
        backbone_layers=12,
        max_loops=3,
        tabm_k=16,
        bptt_steps=2,
        is_3mem=True,
        precision="fp32_strict",
    )
    assert v_monster > 96.0
    pack = compute_mps_worker_packing(v_monster, profile=build_blackwell_profile("sm_120"))
    assert pack["fits_vram_zero_oom"] is False
    assert pack["recommended_mps_workers"] == 0


def test_full_campaign_strict_fp32_budget_all_6_models_us_and_cn() -> None:
    report_120 = build_full_campaign_budget_report(
        target="sm_120",
        precision="fp32_strict",
        hidden_dim_us=256,
        hidden_dim_cn=256,
        bptt_steps=2,
        n_seeds=3,
        stress_n_assets=6000,
    )
    assert report_120["default_precision"] == "fp32_strict"
    assert report_120["strictly_pre_2024_sealed"] is True
    assert report_120["fm8_markets_strictly_separate"] is True
    assert report_120["full_universe_zero_asset_caps"] is True
    assert report_120["full_5_modality_d3_active"] is True
    assert report_120["all_models_fit_vram_zero_oom"] is True
    assert report_120["all_models_fit_n6000_zero_oom"] is True
    assert report_120["within_2000_ccu_budget"] is True
    assert report_120["fallback_precision_needed"] is False
    assert report_120["ccu_headroom"] is not None and report_120["ccu_headroom"] > 0.0

    # Covers ALL 6 production architectures across BOTH separated FM-8 markets
    for mkt in ("US", "CN"):
        assert mkt in report_120["markets"]
        models = report_120["markets"][mkt]["models"]
        assert set(models.keys()) == set(PRODUCTION_MODEL_CATALOG.keys())
        for mk, entry in models.items():
            assert entry["fits_vram_zero_oom"] is True, f"{mkt}/{mk} OOM"
            assert entry["fits_n6000_zero_oom"] is True, f"{mkt}/{mk} N=6000 OOM"
            assert entry["recommended_mps_workers"] >= 1
            assert entry["vram_fraction_per_worker"] is not None

    assert FULL_HISTORY_MARKETS["US"].stamp_tax_bps == 0.0
    assert FULL_HISTORY_MARKETS["CN"].stamp_tax_bps == 10.0

    # Precision comparison table shows monotonic speedup/CCU ordering fp32_strict >= tf32 >= bf16
    pcomp = report_120["precision_comparison"]
    assert set(pcomp.keys()) == {"fp32_strict", "tf32", "bf16"}
    assert (
        pcomp["fp32_strict"]["total_estimated_ccu"]
        > pcomp["tf32"]["total_estimated_ccu"]
        > pcomp["bf16"]["total_estimated_ccu"]
    )

    # Local DGX GB10 report has 0.0 CCU cost & fits N=6,000 strict FP32 cleanly
    report_121 = build_full_campaign_budget_report(
        target="sm_121", precision="fp32_strict", hidden_dim_us=256, hidden_dim_cn=256
    )
    assert report_121["total_estimated_ccu"] == 0.0
    assert report_121["all_models_fit_n6000_zero_oom"] is True

    # Single-model budget sanity + launcher rendering
    m7_us = budget_full_universe_fp32("M7_mars_titan_v4_crown", market="US", target="sm_120")
    assert m7_us["agc_mode"] == "exclude_f4"
    assert m7_us["fits_n6000_zero_oom"] is True

    plan_120 = render_launcher_env_and_plan("sm_120", precision="fp32_strict", workers=6)
    assert plan_120["mps_start_cmd"] is not None
    assert "nvidia-cuda-mps-control" in plan_120["mps_start_cmd"]
    assert "expandable_segments:True" in plan_120["env"]["PYTORCH_CUDA_ALLOC_CONF"]

    plan_121 = render_launcher_env_and_plan("sm_121", precision="fp32_strict", workers=2)
    assert plan_121["mps_start_cmd"] is None
    assert plan_121["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:64"
    assert "expandable_segments" not in plan_121["shell_exports"]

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
    DEFAULT_CUDA_ALLOCATOR_CONF,
    FULL_HISTORY_MARKETS,
    HARDWARE_SPECS,
    PRODUCTION_MODEL_CATALOG,
    WIDE_MODEL_D_BUCKETS,
    BlackwellProfile,
    WideModelActivationAndVRAMController,
    apply_blackwell_fp32_profile,
    blackwell_precision_context,
    budget_full_universe_fp32,
    build_blackwell_profile,
    build_full_campaign_budget_report,
    build_inductor_cache_key,
    compute_mps_worker_packing,
    detect_hardware_target,
    estimate_strict_fp32_vram_gb,
    normalize_precision_mode,
    render_launcher_env_and_plan,
    resolve_d_bucket,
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
    assert p120.allocator_conf == DEFAULT_CUDA_ALLOCATOR_CONF
    assert p120.allocator_conf == "expandable_segments:True,garbage_collection_threshold:0.6"
    assert p120.cuda_arch_list == "12.0"

    assert HARDWARE_SPECS["sm_121"].usable_vram_gb == pytest.approx(54.0)
    assert HARDWARE_SPECS["sm_121"].max_mps_workers == 1

    p121 = build_blackwell_profile("sm_121")
    assert p121.precision == "fp32_strict"
    assert p121.allow_tf32 is False
    assert p121.autocast_enabled is False
    assert p121.allocator_conf == DEFAULT_CUDA_ALLOCATOR_CONF
    assert p121.allocator_conf == "expandable_segments:True,garbage_collection_threshold:0.6"
    assert p121.cuda_module_loading == "LAZY"
    assert p121.omp_num_threads == 2
    assert p121.mkl_num_threads == 2
    assert p121.mps_enabled is False
    assert p121.vram_fraction_per_worker == pytest.approx(0.45)
    assert p121.use_pinned_prefetch is False
    assert p121.non_blocking_h2d is False
    assert p121.gc_freeze_after_step0 is True
    assert p121.session_store_mode == "slab64"
    assert p121.cuda_arch_list == "12.1"

    p121_cn = build_blackwell_profile("sm_121", vram_fraction_per_worker=0.55)
    assert p121_cn.vram_fraction_per_worker == pytest.approx(0.55)

    p_cpu = build_blackwell_profile("cpu")
    assert p_cpu.precision == "fp32_strict"
    assert p_cpu.use_triton_fused_ops is False
    assert p_cpu.use_fused_adamw is False
    assert p_cpu.gc_freeze_after_step0 is False
    assert BlackwellProfile().gc_freeze_after_step0 is True
    assert BlackwellProfile().allocator_conf == DEFAULT_CUDA_ALLOCATOR_CONF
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

    # Guard 1: sm_121 allows Wave-9G expandable_segments:True; invalid/empty allocator_conf fails
    p121_custom = BlackwellProfile(
        target="sm_121",
        allocator_conf="expandable_segments:True,garbage_collection_threshold:0.6",
    )
    assert p121_custom.allocator_conf == DEFAULT_CUDA_ALLOCATOR_CONF
    for bad_target in ("sm_120", "sm_121"):
        for bad_alloc in (
            "",
            "   ",
            "expandable_segments_only",
            "expandable_segments:",
            ":True",
            "expandable_segments:True,",
            "bad key:True",
        ):
            with pytest.raises(ValueError, match="allocator_conf"):
                BlackwellProfile(target=bad_target, allocator_conf=bad_alloc)
    # CPU profile permits empty allocator_conf
    assert BlackwellProfile(target="cpu", allocator_conf="").allocator_conf == ""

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
        "MMARRS_VRAM_FRACTION",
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
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == DEFAULT_CUDA_ALLOCATOR_CONF
        assert os.environ["CUDA_MODULE_LOADING"] == "LAZY"
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["MKL_NUM_THREADS"] == "2"
        assert os.environ["MMARRS_VRAM_FRACTION"] == "0.450"

        # Phase 1 G05: live reduced-precision doors (tf32/bf16) MUST fail closed;
        # fp32_strict context preserves strict IEEE-754 knobs and restores prior flags on exit.
        with pytest.raises(ValueError, match="Strict IEEE-754 FP32"):
            with blackwell_precision_context("tf32", device="cpu"):
                pass
        with pytest.raises(ValueError, match="Strict IEEE-754 FP32"):
            with blackwell_precision_context("bf16", device="cpu"):
                pass
        with blackwell_precision_context("fp32_strict", device="cpu"):
            assert torch.get_float32_matmul_precision() == "highest"
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                assert torch.backends.cuda.matmul.allow_tf32 is False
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
            precisions=("fp32_strict",),
            max_abs_tol=1e-5,
            rel_l2_tol=1e-4,
        )
        fb_rep = verify_module_fp32_fwd_bwd_parity(lin, lin, x, max_abs_tol=1e-5, rel_l2_tol=1e-4)
    assert guard.sync_hits == [], f"Unexpected host-sync ops: {guard.sync_hits}"

    assert bool(comp["fp32_strict"]["passed"].item()) is True
    assert float(comp["fp32_strict"]["max_abs_err"].item()) == 0.0
    # Phase 1 G05: live tf32 / bf16 execution doors must reject fail-closed
    for forbidden_mode in ("tf32", "bf16"):
        with pytest.raises(ValueError, match="Strict IEEE-754 FP32"):
            run_precision_comparison(lin, x, device="cpu", precisions=(forbidden_mode,))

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

    # Local DGX GB10 report has 0.0 CCU cost, usable_vram_gb=54.0, strictly W=1, fits N=6,000
    report_121 = build_full_campaign_budget_report(
        target="sm_121", precision="fp32_strict", hidden_dim_us=256, hidden_dim_cn=256
    )
    assert report_121["total_estimated_ccu"] == 0.0
    assert report_121["all_models_fit_n6000_zero_oom"] is True
    assert report_121["hardware_spec"]["usable_vram_gb"] == pytest.approx(54.0)
    assert report_121["hardware_spec"]["max_mps_workers"] == 1
    for mkt in ("US", "CN"):
        for entry in report_121["markets"][mkt]["models"].values():
            assert entry["max_mps_workers"] == 1
            assert entry["recommended_mps_workers"] == 1

    # Single-model budget sanity + launcher rendering
    m7_us = budget_full_universe_fp32("M7_mars_titan_v4_crown", market="US", target="sm_120")
    assert m7_us["agc_mode"] == "exclude_f4"
    assert m7_us["fits_n6000_zero_oom"] is True

    plan_120 = render_launcher_env_and_plan("sm_120", precision="fp32_strict", workers=6)
    assert plan_120["mps_start_cmd"] is not None
    assert "nvidia-cuda-mps-control" in plan_120["mps_start_cmd"]
    assert plan_120["env"]["PYTORCH_CUDA_ALLOC_CONF"] == DEFAULT_CUDA_ALLOCATOR_CONF

    plan_121 = render_launcher_env_and_plan("sm_121", precision="fp32_strict", workers=2)
    assert plan_121["mps_start_cmd"] is None
    assert plan_121["worker_packing"]["max_mps_workers"] == 1
    assert plan_121["worker_packing"]["recommended_mps_workers"] == 1
    assert plan_121["env"]["PYTORCH_CUDA_ALLOC_CONF"] == DEFAULT_CUDA_ALLOCATOR_CONF
    assert DEFAULT_CUDA_ALLOCATOR_CONF in plan_121["shell_exports"]


# ---------------------------------------------------------------------------
# 5. WideModelActivationAndVRAMController & Hardware JSON Envelope Audits
# ---------------------------------------------------------------------------


def test_wide_model_controller_strict_fp32_checkpoint_and_compile_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1) Controller strictly rejects non-FP32 reduced precision and unsafe compile modes
    with pytest.raises(ValueError, match="strict IEEE FP32"):
        WideModelActivationAndVRAMController("sm_120", precision="bf16")
    with pytest.raises(ValueError, match="strict IEEE FP32"):
        WideModelActivationAndVRAMController("sm_120", precision="tf32")
    with pytest.raises(ValueError, match="reduce-overhead"):
        WideModelActivationAndVRAMController(
            "sm_120", compile_mode="reduce-overhead", compile_dynamic=True
        )

    c120 = WideModelActivationAndVRAMController(
        "sm_120", cache_root=tmp_path / "ind_cache", git_sha="deadbeef1234"
    )
    c121 = WideModelActivationAndVRAMController(
        "sm_121", cache_root=tmp_path / "ind_cache", git_sha="deadbeef1234"
    )
    assert c120.checkpoint_trigger_vram_gb == pytest.approx(58.8)  # 70% of 84 GB
    assert c121.checkpoint_trigger_vram_gb == pytest.approx(37.8)  # 70% of 54 GB
    assert c121.min_headroom_gb == pytest.approx(74.0)  # 128 - 54 GB (>= 67 GiB OS/desktop)

    # 2) Strict IEEE FP32 runtime enforcement & silent autocast detection
    info = c120.enforce_strict_fp32(device="cpu", apply_env=True, override_env=True)
    try:
        assert c120.assert_strict_fp32_active()["strict_fp32_verified"] is True
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            with pytest.raises(RuntimeError, match="autocast"):
                c120.assert_strict_fp32_active()
        with c120.strict_fp32_context(device="cpu"):
            assert c120.assert_strict_fp32_active()["strict_fp32_verified"] is True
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

    # 3) Selective checkpoint triggers automatically at D >= 768 OR peak VRAM > 70% usable
    en_256, _ = c120.should_enable_selective_checkpoint(hidden_dim=256, est_peak_vram_gb=40.0)
    en_vram, r_vram = c120.should_enable_selective_checkpoint(hidden_dim=512, est_peak_vram_gb=60.0)
    en_768, r_768 = c120.should_enable_selective_checkpoint(hidden_dim=768, est_peak_vram_gb=20.0)
    assert en_256 is False
    assert en_vram is True and "70pct_usable" in r_vram
    assert en_768 is True and "768" in r_768

    # 4) Bit-exact FP32 fwd+bwd parity under selective non-reentrant checkpointing + 0 syncs
    torch.manual_seed(19)
    block = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
    x_a = torch.randn(32, 64, dtype=torch.float32, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    with _ZeroSyncDispatchGuard() as guard:
        y_direct = c120.checkpoint_block(block, x_a, enabled=False)
        y_ckpt = c120.checkpoint_block(block, x_b, hidden_dim=1024)
        y_direct.square().mean().backward()
        g_direct = [p.grad.detach().clone() for p in block.parameters() if p.grad is not None]
        block.zero_grad(set_to_none=True)
        y_ckpt.square().mean().backward()
        g_ckpt = [p.grad.detach().clone() for p in block.parameters() if p.grad is not None]
    assert guard.sync_hits == []
    assert float((y_direct - y_ckpt).abs().max().item()) < 1e-6
    assert x_a.grad is not None and x_b.grad is not None
    assert float((x_a.grad - x_b.grad).abs().max().item()) < 1e-6
    for gd, gc in zip(g_direct, g_ckpt, strict=True):
        assert float((gd - gc).abs().max().item()) < 1e-6

    # 5) ZeroCopySessionStore vs --gpu-preload-sessions crossover & headroom guard (D=256..2048)
    p_us_512 = c120.plan_runtime(hidden_dim=512, market="US", gpu_preload_sessions=True)
    p_us_1536 = c120.plan_runtime(
        hidden_dim=1536, n_assets=6000, market="US", gpu_preload_sessions=True
    )
    p_gb10_1024 = c121.plan_runtime(
        hidden_dim=1024, n_assets=6000, market="US", gpu_preload_sessions=True
    )
    assert p_us_512.session_store_backend == "gpu_resident_preload"
    assert p_us_512.selective_checkpoint_enabled is False
    assert p_us_1536.selective_checkpoint_enabled is True
    assert p_us_1536.selective_checkpoint_use_reentrant is False
    assert p_us_1536.session_store_backend == "ZeroCopySessionStore"
    assert p_us_1536.est_packed_vram_gb <= 84.0 and p_us_1536.est_headroom_gb >= 12.0
    assert p_us_1536.within_headroom_guard is True
    assert p_gb10_1024.session_store_backend == "ZeroCopySessionStore"
    assert p_gb10_1024.recommended_mps_workers == 1
    assert p_gb10_1024.max_safe_mps_workers == 1
    assert p_gb10_1024.est_packed_vram_gb <= 54.0 and p_gb10_1024.est_headroom_gb >= 74.0
    assert p_gb10_1024.within_headroom_guard is True

    # 6) Persistent Inductor cache key (git_sha, sm_arch, D_bucket) + torch.compile guard
    for k in (
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCHINDUCTOR_FX_GRAPH_CACHE",
        "TORCHINDUCTOR_AUTOGRAD_CACHE",
        "TRITON_CACHE_DIR",
        "MARS_TITAN_INDUCTOR_CACHE_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    assert resolve_d_bucket(768) == "D768"
    assert resolve_d_bucket(1536) == "D1536"
    assert resolve_d_bucket(2048) == "D2048"
    key_info = build_inductor_cache_key(
        git_sha="deadbeef1234", sm_arch="sm_120", hidden_dim=1536, cache_root=tmp_path / "c"
    )
    assert key_info["cache_key_tuple"] == ("deadbeef1234", "sm_120", "D1536")
    mod_out, meta = c120.guard_torch_compile(
        block, hidden_dim=1536, enable_compile=False, create_cache_dirs=True
    )
    assert mod_out is block and meta["compiled"] is False
    assert meta["compile_mode"] == "default" and meta["compile_dynamic"] is True
    assert meta["cache_key_tuple"] == ("deadbeef1234", "sm_120", "D1536")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == meta["inductor_cache_dir"]
    assert os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"
    assert os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "1"
    assert Path(meta["inductor_cache_dir"]).is_dir()


def test_tuned_hardware_json_configs_wide_envelopes_and_headroom_guards() -> None:
    """Audit configs/hardware/*.json wide D=256..2048 envelopes, crossovers, & MPS tables."""
    import json

    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        CARBON_HARDWARE_PROFILES,
        sanitize_allocator_conf_for_profile,
    )

    repo_root = Path(__file__).resolve().parents[2]
    for fname, target, max_vram, min_hr in (
        ("rtx_pro_6000_96gb_fp32_strict.json", "sm_120", 84.0, 12.0),
        ("dgx_gb10_128gb_fp32_strict.json", "sm_121", 54.0, 74.0),
    ):
        cfg = json.loads((repo_root / "configs" / "hardware" / fname).read_text(encoding="utf-8"))
        assert cfg["target"] == target
        assert cfg["usable_vram_gb"] == pytest.approx(max_vram)
        assert cfg["precision"]["mode"] == "fp32_strict"
        assert cfg["precision"]["allow_tf32"] is False
        assert cfg["precision"]["autocast"] is False
        assert cfg["allocator"]["expandable_segments_allowed"] is True
        assert cfg["allocator"]["expandable_segments_forbidden"] is False
        assert "expandable_segments:True" in cfg["allocator"]["pytorch_cuda_alloc_conf"]
        assert cfg["activation_checkpointing"]["enabled_min_hidden_dim"] == 768
        assert cfg["activation_checkpointing"]["use_reentrant"] is False
        assert cfg["activation_checkpointing"]["usable_vram_gb"] == pytest.approx(max_vram)
        assert cfg["activation_checkpointing"]["min_headroom_gb"] == pytest.approx(min_hr)
        assert cfg["activation_checkpointing"]["trigger_vram_gb"] == pytest.approx(0.70 * max_vram)
        assert cfg["torch_compile_inductor"]["mode"] == "default"
        assert cfg["torch_compile_inductor"]["dynamic"] is True
        assert cfg["torch_compile_inductor"]["cache_key_tuple"] == [
            "git_sha",
            "sm_arch",
            "D_bucket",
        ]
        assert "k5_fused_birkhoff_attnres_mix" in cfg["triton_wide_model_tuning"]["kernels_enabled"]
        assert cfg["triton_wide_model_tuning"]["zero_register_spills_verified"] is True

        ctrl = WideModelActivationAndVRAMController(target)
        table = ctrl.build_wide_model_envelope_table(
            dims=WIDE_MODEL_D_BUCKETS, markets=("US", "CN"), stress_n_assets=6000
        )
        assert table["usable_vram_gb"] == pytest.approx(max_vram)
        assert table["min_headroom_gb"] == pytest.approx(min_hr)
        assert table["checkpoint_vram_trigger_gb"] == pytest.approx(0.70 * max_vram)
        expected = table["envelopes"]
        assert cfg["wide_model_vram_envelopes"] == expected

        for mkt in ("US", "CN"):
            for d_val in WIDE_MODEL_D_BUCKETS:
                row = cfg["mps_concurrency_table"][mkt][f"D{d_val}"]
                assert row["within_headroom_guard"] is True
                assert row["est_packed_vram_gb"] <= max_vram + 1e-6
                assert row["est_headroom_gb"] >= min_hr - 1e-6
                assert row["est_packed_vram_n6000_gb"] <= max_vram + 1e-6
                assert row["est_headroom_n6000_gb"] >= min_hr - 1e-6
                if d_val >= 768:
                    assert row["selective_checkpoint_enabled"] is True
                if target == "sm_121":
                    assert row["session_store_backend"] == "ZeroCopySessionStore"
                    assert row["recommended_mps_workers"] == 1
                    assert row["max_safe_mps_workers"] == 1
                    assert row["recommended_mps_workers_n6000"] == 1
                elif mkt == "US" and d_val >= 1024:
                    assert row["session_store_backend"] == "ZeroCopySessionStore"

    # Kernels v2 hardware specs harmonized with Wave-9G/10 zero-fragmentation VMM allocator
    gb10_k = CARBON_HARDWARE_PROFILES["GB10_SM121"]
    rtx_k = CARBON_HARDWARE_PROFILES["RTX_PRO_6000_SM120"]
    assert gb10_k.forbid_expandable_segments is False
    assert gb10_k.recommended_alloc_conf == DEFAULT_CUDA_ALLOCATOR_CONF
    assert rtx_k.forbid_expandable_segments is False
    assert rtx_k.recommended_alloc_conf == DEFAULT_CUDA_ALLOCATOR_CONF
    assert (
        sanitize_allocator_conf_for_profile(DEFAULT_CUDA_ALLOCATOR_CONF, "GB10_SM121")
        == DEFAULT_CUDA_ALLOCATOR_CONF
    )

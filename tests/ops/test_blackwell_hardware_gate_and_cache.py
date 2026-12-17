"""CPU-only unit tests for Blackwell-only 3-profile gate, live FP32 closure & cache (`G05`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from mars_titan.models.mmarrs import blackwell_fp32_kernels_v2 as bkv2
from mars_titan.ops.blackwell_fp32_profile import (
    BLACKWELL_ONLY_HARDWARE_TARGETS,
    HARDWARE_SPECS,
    UnsupportedHardwareError,
    apply_blackwell_fp32_profile,
    assert_blackwell_hardware_only,
    blackwell_precision_context,
    build_blackwell_profile,
    build_inductor_cache_key,
    detect_hardware_target,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_blackwell_only_disambiguation_rtx5050_vs_rtx_pro_6000_vs_b200_vs_gb10() -> None:
    """sm_120 RTX 5050 (8 GiB, 20 SMs) MUST NEVER be misclassified as 96 GiB RTX PRO 6000."""
    t5050, i5050 = assert_blackwell_hardware_only(
        device_name="NVIDIA GeForce RTX 5050 Laptop GPU",
        compute_capability=(12, 0),
        vram_gb=8.0,
        sm_count=20,
    )
    assert t5050 == "sm_120_rtx5050"
    assert i5050["is_native_blackwell"] is True
    assert i5050["sm_count"] == 20
    p5050 = build_blackwell_profile("sm_120_rtx5050", strict_blackwell=True)
    assert p5050.spec.usable_vram_gb == pytest.approx(6.5)
    assert p5050.spec.sms == 20
    assert p5050.mps_enabled is False
    assert p5050.session_store_mode == "slab64"
    assert p5050.cuda_arch_list == "12.0"

    t6000, i6000 = assert_blackwell_hardware_only(
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        compute_capability=(12, 0),
        vram_gb=96.0,
        sm_count=188,
    )
    assert t6000 == "sm_120"
    assert i6000["is_native_blackwell"] is True
    assert i6000["sm_count"] == 188
    p6000 = build_blackwell_profile("rtx_pro_6000", strict_blackwell=True)
    assert p6000.spec.usable_vram_gb == pytest.approx(84.0)
    assert p6000.spec.sms == 188

    tb200, ib200 = assert_blackwell_hardware_only(
        device_name="NVIDIA B200",
        compute_capability=(10, 0),
        vram_gb=180.0,
        sm_count=148,
    )
    assert tb200 == "sm_100"
    assert ib200["is_native_blackwell"] is True
    pb200 = build_blackwell_profile("b200_a4", strict_blackwell=True)
    assert pb200.spec.usable_vram_gb == pytest.approx(160.0)
    assert pb200.cuda_arch_list == "10.0"

    tgb10, igb10 = assert_blackwell_hardware_only(
        device_name="NVIDIA GB10",
        compute_capability=(12, 1),
        vram_gb=128.0,
        sm_count=48,
    )
    assert tgb10 == "sm_121"
    assert igb10["is_native_blackwell"] is True
    assert set(BLACKWELL_ONLY_HARDWARE_TARGETS) == {"sm_120_rtx5050", "sm_120", "sm_100", "sm_121"}


@pytest.mark.parametrize(
    "name,cc,vram,sms",
    [
        ("NVIDIA H100 80GB HBM3", (9, 0), 80.0, 132),
        ("NVIDIA H200 SXM", (9, 0), 141.0, 132),
        ("NVIDIA A100-SXM4-80GB", (8, 0), 80.0, 108),
        ("NVIDIA GeForce RTX 4070 Laptop GPU", (8, 9), 8.0, 36),
        ("NVIDIA GeForce RTX 5060", (12, 0), 8.0, 30),
        ("NVIDIA GeForce RTX 5060 Ti", (12, 0), 16.0, 36),
        ("NVIDIA GeForce RTX 5070", (12, 0), 12.0, None),
        ("NVIDIA GeForce RTX 5070", (12, 0), 12.0, 48),
        ("NVIDIA GeForce RTX 5080", (12, 0), 16.0, 84),
        ("NVIDIA GeForce RTX 5090", (12, 0), None, 170),
        ("NVIDIA GeForce RTX 5090", (12, 0), 32.0, 170),
        ("NVIDIA Unverified sm_120 Card", (12, 0), 24.0, 60),
        ("NVIDIA Unverified sm_100 Card", (10, 0), 64.0, 80),
        ("NVIDIA B200", (9, 0), 180.0, 148),
        ("NVIDIA GeForce RTX 5050 Laptop GPU", (8, 9), 8.0, 20),
    ],
)
def test_fail_closed_rejects_hopper_ada_ampere_and_unverified_cards(
    name: str, cc: tuple[int, int], vram: float | None, sms: int | None
) -> None:
    """Hopper sm_90, Ada sm_89, A100 sm_80, & unverified SKUs raise UnsupportedHardwareError."""
    with pytest.raises(UnsupportedHardwareError, match="Unsupported|Unverified"):
        assert_blackwell_hardware_only(
            device_name=name, compute_capability=cc, vram_gb=vram, sm_count=sms
        )
    with pytest.raises(UnsupportedHardwareError, match="Unsupported|Unverified"):
        detect_hardware_target(
            device_name=name,
            compute_capability=cc,
            vram_gb=vram,
            sm_count=sms,
            strict_blackwell=True,
        )


def test_detect_carbon_hardware_profile_rejects_unverified_consumer_skus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_carbon_hardware_profile(strict_blackwell=True) rejects RTX 5060/5060Ti/5090."""
    import torch

    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import detect_carbon_hardware_profile

    class _FakeProps:
        def __init__(self, name: str, major: int, minor: int, mem_gb: float, sms: int) -> None:
            self.name = name
            self.major = major
            self.minor = minor
            self.total_memory = int(mem_gb * (1 << 30))
            self.multi_processor_count = sms

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    for bad_name, mem_gb, sms in [
        ("NVIDIA GeForce RTX 5060", 8.0, 30),
        ("NVIDIA GeForce RTX 5060 Ti", 16.0, 36),
        ("NVIDIA GeForce RTX 5070", 12.0, 48),
        ("NVIDIA GeForce RTX 5090", 32.0, 170),
    ]:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _idx, n=bad_name, m=mem_gb, s=sms: _FakeProps(n, 12, 0, m, s),
        )
        with pytest.raises(UnsupportedHardwareError, match="Unverified"):
            detect_carbon_hardware_profile(device="cuda:0", strict_blackwell=True)

    # Positive controls: verified RTX 5050 & RTX PRO 6000
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: _FakeProps("NVIDIA GeForce RTX 5050 Laptop GPU", 12, 0, 8.0, 20),
    )
    assert (
        detect_carbon_hardware_profile(device="cuda:0", strict_blackwell=True) == "RTX_5050_SM120"
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: _FakeProps("NVIDIA RTX PRO 6000 Blackwell Server Edition", 12, 0, 96.0, 188),
    )
    assert (
        detect_carbon_hardware_profile(device="cuda:0", strict_blackwell=True)
        == "RTX_PRO_6000_SM120"
    )


def test_fail_closed_forbids_silent_cpu_fallback_and_hopper_target_alias() -> None:
    """strict_blackwell=True MUST forbid silent CPU fallback and explicit h100_80gb targets."""
    with pytest.raises(UnsupportedHardwareError, match="silent CPU fallback"):
        assert_blackwell_hardware_only(device_name="cpu", compute_capability=(0, 0), vram_gb=0.0)
    with pytest.raises(UnsupportedHardwareError, match="rejected under strict_blackwell=True"):
        build_blackwell_profile("h100_80gb", strict_blackwell=True)
    with pytest.raises(UnsupportedHardwareError, match="rejected under strict_blackwell=True"):
        build_blackwell_profile("sm_90", strict_blackwell=True)
    with pytest.raises(UnsupportedHardwareError, match="rejected under strict_blackwell=True"):
        build_blackwell_profile("cpu", strict_blackwell=True)

    # Explicit opt-in allow_cpu=True works for CPU-only unit tests
    t_cpu, _ = assert_blackwell_hardware_only(
        allow_cpu=True, device_name="cpu", compute_capability=(0, 0), vram_gb=0.0
    )
    assert t_cpu == "cpu"


def test_live_tf32_and_bf16_execution_doors_are_closed() -> None:
    """apply_blackwell_fp32_profile & blackwell_precision_context MUST reject tf32 & bf16."""
    for bad_prec in ("tf32", "bf16"):
        bad_prof = build_blackwell_profile("sm_120_rtx5050", precision=bad_prec)
        with pytest.raises(ValueError, match="Strict IEEE-754 FP32"):
            apply_blackwell_fp32_profile(bad_prof, apply_env=False, device="cpu")
        with pytest.raises(ValueError, match="Strict IEEE-754 FP32"):
            with blackwell_precision_context(bad_prec, device="cpu"):
                pass


def test_inductor_and_triton_cache_keys_separate_all_3_blackwell_skus(
    tmp_path: Path,
) -> None:
    """RTX 5050 (sm_120, 20SM, 8G) and RTX PRO 6000 (sm_120, 188SM, 96G) MUST NEVER collide."""
    k5050 = build_inductor_cache_key(
        git_sha="2b3e3102abcd",
        sm_arch="sm_120",
        hidden_dim=512,
        device_name="NVIDIA GeForce RTX 5050 Laptop GPU",
        sm_count=20,
        vram_gb=8.0,
        ftz_disabled=True,
        cache_root=tmp_path,
    )
    k6000 = build_inductor_cache_key(
        git_sha="2b3e3102abcd",
        sm_arch="sm_120",
        hidden_dim=512,
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        sm_count=188,
        vram_gb=96.0,
        ftz_disabled=True,
        cache_root=tmp_path,
    )
    kb200 = build_inductor_cache_key(
        git_sha="2b3e3102abcd",
        sm_arch="sm_100",
        hidden_dim=512,
        device_name="NVIDIA B200",
        sm_count=148,
        vram_gb=180.0,
        ftz_disabled=True,
        cache_root=tmp_path,
    )
    assert k5050["cache_key"] != k6000["cache_key"]
    assert k5050["inductor_cache_dir"] != k6000["inductor_cache_dir"]
    assert k5050["triton_cache_dir"] != k6000["triton_cache_dir"]
    assert k6000["cache_key"] != kb200["cache_key"]
    assert "sm20_8g_ftz0" in k5050["cache_key"]
    assert "sm188_96g_ftz0" in k6000["cache_key"]
    assert "sm148_180g_ftz0" in kb200["cache_key"]


def test_carbon_hardware_profile_disambiguates_5050_6000_b200_and_rejects_hopper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """blackwell_fp32_kernels_v2 detects RTX_5050_SM120, RTX_PRO_6000_SM120, B200_SM100 cleanly."""
    assert "RTX_5050_SM120" in bkv2.CARBON_HARDWARE_PROFILES
    assert "B200_SM100" in bkv2.CARBON_HARDWARE_PROFILES
    monkeypatch.delenv("CARBON_BLACKWELL_PROFILE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _Props:
        def __init__(self, major: int, minor: int, name: str, sms: int, mem_gb: float) -> None:
            self.major = major
            self.minor = minor
            self.name = name
            self.multi_processor_count = sms
            self.total_memory = int(mem_gb * (1 << 30))

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i: _Props(12, 0, "NVIDIA GeForce RTX 5050 Laptop GPU", 20, 8.0),
    )
    assert bkv2.detect_carbon_hardware_profile("cuda:0", strict_blackwell=True) == "RTX_5050_SM120"

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i: _Props(10, 0, "NVIDIA B200", 148, 180.0),
    )
    assert bkv2.detect_carbon_hardware_profile("cuda:0", strict_blackwell=True) == "B200_SM100"

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i: _Props(9, 0, "NVIDIA H100 80GB HBM3", 132, 80.0),
    )
    with pytest.raises(UnsupportedHardwareError):
        bkv2.detect_carbon_hardware_profile("cuda:0", strict_blackwell=True)


def test_hardware_json_configs_rtx5050_rtxpro6000_b200_contracts() -> None:
    """Audit all 3 Blackwell JSON configs (RTX 5050, RTX PRO 6000 1x/2x G4, B200 A4)."""
    c5050 = json.loads(
        (REPO_ROOT / "configs/hardware/rtx_5050_8gb_fp32_strict.json").read_text(encoding="utf-8")
    )
    assert c5050["target"] == "sm_120_rtx5050"
    assert c5050["vram_gb"] == pytest.approx(8.0)
    assert c5050["usable_vram_gb"] == pytest.approx(6.5)
    assert c5050["sms"] == 20
    assert c5050["precision"]["enable_reflect_ftz"] is False
    assert c5050["concurrency"]["use_cuda_mps"] is False
    assert c5050["session_store_crossover"]["gpu_preload_allowed"] is False

    cb200 = json.loads(
        (REPO_ROOT / "configs/hardware/b200_a4_180gb_fp32_strict.json").read_text(encoding="utf-8")
    )
    assert cb200["target"] == "sm_100"
    assert cb200["vram_gb"] == pytest.approx(180.0)
    assert cb200["usable_vram_gb"] == pytest.approx(160.0)
    assert cb200["sms"] == 148
    assert cb200["precision"]["enable_reflect_ftz"] is False
    assert cb200["env_defaults"]["TORCH_CUDA_ARCH_LIST"] == "10.0"

    c6000 = json.loads(
        (REPO_ROOT / "configs/hardware/rtx_pro_6000_96gb_fp32_strict.json").read_text(
            encoding="utf-8"
        )
    )
    assert "sm_120" not in c6000["hardware_aliases"], "Bare sm_120 must NOT alias RTX PRO 6000!"
    assert c6000["precision"]["enable_reflect_ftz"] is False
    assert c6000["gcp_g4_profiles"]["g4-standard-48"]["num_gpus"] == 1
    assert c6000["gcp_g4_profiles"]["g4-standard-96"]["num_gpus"] == 2
    assert "sm_120_rtx5050" in HARDWARE_SPECS and "sm_100" in HARDWARE_SPECS

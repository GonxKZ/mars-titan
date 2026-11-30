"""Custom-kernel gate of the V13 campaign: logic, receipts and fallback on CPU."""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from mars_titan.training.campaign_v13 import kernel_gate as KG
from mars_titan.training.campaign_v13.worker import (
    CampaignPaths,
    WorkerConfig,
    ensure_kernel_decision,
)


class FakeKernels:
    """A stand-in kernel module: a fused path that the monitor can see launch."""

    def __init__(self) -> None:
        self.compiled = True
        self.bias = 0.0
        self.slow = 0
        self.reference_cost = 60  # the reference path does more work than the fused one
        self.tweak: Any = None  # optional change applied to the fused output only
        self.on_launch: Any = None  # called when the fused path really runs

    def launch(self, x: torch.Tensor) -> torch.Tensor:
        out = x * 2.0 + self.bias
        return self.tweak(out) if self.tweak is not None else out

    def op(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        if use_triton and self.compiled:
            if self.on_launch is not None:
                self.on_launch()
            for _ in range(self.slow):
                x.square().sum()
            return self.launch(x)
        for _ in range(self.reference_cost):
            x.square().sum()
        return x * 2.0


def _fake_spec(
    fake: FakeKernels, monitor_ref: list[KG.KernelMonitor], name: str = "fake", **spec_kw: Any
) -> KG.KernelSpec:
    def build(device: torch.device, n: int, d: int) -> dict[str, Any]:
        return dict(x=torch.arange(float(n * 4)).reshape(n, 4))

    def run(_module: Any, t: dict[str, Any], use_triton: bool) -> list[torch.Tensor]:
        if use_triton and fake.compiled:
            monitor_ref[0].bump(name, "launches")
        return [fake.op(t["x"], use_triton)]

    return KG.KernelSpec(name, "math", (), r"^$", build, run, **spec_kw)


def _gate(fake: FakeKernels, **kw: Any) -> dict[str, Any]:
    ref: list[KG.KernelMonitor] = []
    spec = _fake_spec(fake, ref, **kw.pop("spec_kw", {}))
    monitor = KG.KernelMonitor((spec,))
    ref.append(monitor)
    base: dict[str, Any] = dict(
        hardware="rtx_pro_6000",
        device=torch.device("cpu"),
        monitor=monitor,
        n=32,
        d=16,
        expected=("fake",),
        on_gpu=True,
        bench_iters=3,
        min_repeat_ms=2.0,
        environment={"profile_matches_hardware": True},
    )
    base.update(kw)
    report = KG.run_kernel_gate(**base)
    report["_monitor"] = monitor
    return report


def test_an_active_kernel_passes_with_parity_and_a_measured_speed() -> None:
    report = _gate(FakeKernels())
    (entry,) = report["kernels"]
    assert report["ok"] and report["blocking"] == [] and report["active"] == ["fake"]
    assert entry["status"] == "active" and entry["active"] is True and entry["launches"] >= 1
    assert entry["max_abs_error"] == 0.0 and entry["rel_l2_error"] == 0.0
    assert entry["ms_reference"] > 0.0 and entry["ms_fused"] > 0.0 and entry["speedup"] > 0.0


def test_a_fallback_of_an_expected_kernel_fails_closed_unless_allowed() -> None:
    fake = FakeKernels()
    fake.compiled = False
    with pytest.raises(KG.KernelGateError) as info:
        _gate(fake)
    assert info.value.report["blocking"] == ["fake"]
    assert info.value.report["kernels"][0]["status"] == "fallback"
    allowed = _gate(fake, allow_fallback=True)
    assert allowed["ok"] is False and allowed["blocking"] == ["fake"]
    assert allowed["kernels"][0]["active"] is False and allowed["kernels"][0]["reason"]
    unexpected = _gate(fake, expected=())
    assert unexpected["ok"] is True and unexpected["kernels"][0]["status"] == "fallback"


def test_a_parity_break_is_blocking_and_reports_the_error() -> None:
    fake = FakeKernels()
    fake.bias = 1e-3
    with pytest.raises(KG.KernelGateError) as info:
        _gate(fake)
    entry = info.value.report["kernels"][0]
    assert entry["status"] == "parity_fail" and entry["max_abs_error"] == pytest.approx(
        1e-3, rel=0.02
    )


def test_a_measured_slower_kernel_is_sent_to_the_reference_path_by_policy() -> None:
    fake = FakeKernels()
    fake.slow = 400
    measured = _gate(fake, policy="measured")
    entry = measured["kernels"][0]
    assert entry["status"] == "disabled_slower" and entry["active"] is False
    assert entry["speedup"] < KG.SLOWER_MARGIN and "reference path" in entry["reason"]
    assert measured["ok"] is True and measured["forced_reference"] == ["fake"]
    always = _gate(fake, policy="always")
    assert (
        always["kernels"][0]["status"] == "active" and always["kernels"][0]["slower_than_reference"]
    )
    with pytest.raises(ValueError, match="policy"):
        _gate(fake, policy="sometimes")


def test_on_cpu_nothing_is_expected_and_every_real_kernel_reports_its_fallback() -> None:
    device = torch.device("cpu")
    with KG.KernelMonitor() as monitor:
        report = KG.run_kernel_gate(
            hardware="rtx_pro_6000",
            device=device,
            monitor=monitor,
            n=64,
            d=32,
            expected=("k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"),
        )
    assert report["ok"] is True and report["on_gpu"] is False and report["active"] == []
    by_name = {e["name"]: e for e in report["kernels"]}
    assert set(by_name) == {spec.name for spec in KG.CATALOG}
    errors = {n: e["reason"] for n, e in by_name.items() if e["status"] == "error"}
    assert errors == {}  # every harness calls its kernel with a valid signature
    for name in (
        "k1_assoc_delta_scan",
        "k4_rmsnorm_silu_gate",
        "k6_rmsnorm_fp32",
        "bk_pinball_crps",
    ):
        assert by_name[name]["status"] == "fallback" and by_name[name]["reason"] == "cpu_device"
        assert by_name[name]["max_abs_error"] == 0.0  # both runs took the reference path
        assert by_name[name]["expected"] is False
    assert by_name["k8_cautious_adamw"]["status"] == "not_gated"
    assert report["environment"]["hardware"] == "rtx_pro_6000"
    assert report["environment"]["expected_profile"] == "RTX_PRO_6000_SM120"


def test_the_monitor_sees_model_calls_and_restores_the_kernel_modules() -> None:
    from mars_titan.models.mmarrs import blackwell_fp32_kernels_v2 as kv2

    original = kv2._launch_rmsnorm_fp32_fwd
    norm = kv2.FusedRMSNormFP32V2(8)
    monitor = KG.KernelMonitor()
    with monitor:
        assert kv2._launch_rmsnorm_fp32_fwd is not original
        norm(torch.randn(4, 8))
        assert monitor.calls("k6_rmsnorm_fp32") == 1 and monitor.launches("k6_rmsnorm_fp32") == 0
        assert monitor.fallbacks() == ["k6_rmsnorm_fp32"]
        on_gpu = dict(device=torch.device("cpu"), on_gpu=True)
        with pytest.raises(KG.KernelGateError, match="k6_rmsnorm_fp32"):
            KG.verify_runtime(monitor, allow_fallback=False, **on_gpu)
        accepted = KG.verify_runtime(monitor, allow_fallback=True, **on_gpu)
        assert accepted["fallbacks"] == ["k6_rmsnorm_fp32"] and accepted["used"] == [
            "k6_rmsnorm_fp32"
        ]
        cpu = KG.verify_runtime(monitor, device=torch.device("cpu"), allow_fallback=False)
        assert cpu["fallbacks"] == [] and cpu["counts"]["k6_rmsnorm_fp32"]["calls"] == 1
        # A kernel the gate proved on this GPU but that the trainer only reaches on its own
        # reference path is reported with its counts and does not stop the job.
        proven = {"kernels": [{"name": "k6_rmsnorm_fp32", "status": "active"}]}
        noted = KG.verify_runtime(monitor, allow_fallback=False, gate_report=proven, **on_gpu)
        assert noted["fallbacks"] == []
        assert noted["reference_only_at_runtime"] == ["k6_rmsnorm_fp32"]
        broken = {"kernels": [{"name": "k6_rmsnorm_fp32", "status": "fallback"}]}
        with pytest.raises(KG.KernelGateError):
            KG.verify_runtime(monitor, allow_fallback=False, gate_report=broken, **on_gpu)
        assert monitor.can_force_reference("k6_rmsnorm_fp32") is True
        assert monitor.can_force_reference("bk_pinball_crps") is True  # custom op signature
        assert monitor.can_force_reference("titans_fused_memory_write") is False
    assert kv2._launch_rmsnorm_fp32_fwd is original
    norm(torch.randn(4, 8))
    assert monitor.calls("k6_rmsnorm_fp32") == 1  # nothing is counted after removal


def test_a_forced_reference_overrides_the_fused_request() -> None:
    from mars_titan.models.mmarrs import blackwell_fp32_kernels_v2 as kv2

    seen: list[bool] = []
    original = kv2._launch_rmsnorm_fp32_fwd

    def spy(x_2d, gamma, *, eps, save_bwd, use_triton, profile=None):
        seen.append(bool(use_triton))
        return original(
            x_2d, gamma, eps=eps, save_bwd=save_bwd, use_triton=use_triton, profile=profile
        )

    kv2._launch_rmsnorm_fp32_fwd = spy
    try:
        with KG.KernelMonitor() as monitor:
            kv2.fused_rmsnorm_fp32(torch.randn(4, 8), use_triton=True)
            monitor.force_reference("k6_rmsnorm_fp32")
            kv2.fused_rmsnorm_fp32(torch.randn(4, 8), use_triton=True)
            assert monitor.fallbacks() == []  # a measured decision is not a silent fallback
    finally:
        kv2._launch_rmsnorm_fp32_fwd = original
    assert seen == [True, False]


def test_environment_and_activation_reports_never_raise_on_cpu() -> None:
    env = KG.environment_report("dgx_gb10")
    assert env["expected_profile"] == "GB10_SM121" and env["allow_tf32_matmul"] is False
    assert "native" in env and "posttraining_library_loaded" in env["native"]
    act = KG.activate_custom_kernels("dgx_gb10", torch.device("cpu"))
    assert act["activated"] is False and act["reason"] == "cpu_device"


def test_summary_table_lists_activity_parity_speed_and_reason() -> None:
    fake = FakeKernels()
    fake.slow = 400
    rows = KG.summary_table(_gate(fake, policy="measured"))
    (row,) = rows
    assert row["kernel"] == "fake" and row["active"] is False and row["parity_ok"] is True
    assert row["speedup"] < KG.SLOWER_MARGIN and "reference path" in row["reason"]
    text = KG.format_table(rows)
    assert text.splitlines()[0].split()[:3] == ["kernel", "active", "status"]
    assert "fake" in text and "disabled_slower" in text
    with KG.KernelMonitor() as monitor:
        cpu = KG.run_kernel_gate(
            hardware="dgx_gb10", device=torch.device("cpu"), monitor=monitor, n=32, d=16
        )
    by_name = {row["kernel"]: row for row in KG.summary_table(cpu)}
    assert by_name["k6_rmsnorm_fp32"]["active"] is False
    assert by_name["k6_rmsnorm_fp32"]["reason"] == "cpu_device"
    assert by_name["k8_cautious_adamw"]["parity_ok"] is None


def test_a_hardware_profile_mismatch_blocks_the_gate() -> None:
    with pytest.raises(KG.KernelGateError) as info:
        _gate(FakeKernels(), environment={"profile_matches_hardware": False})
    assert "hardware_profile_mismatch" in info.value.report["blocking"]


def test_session_caches_the_gate_per_shape_and_builds_the_receipt() -> None:
    session = KG.KernelSession(hardware="rtx_pro_6000", device=torch.device("cpu"))
    with session.installed():
        first = session.gate(n=64, d=32, expected=("k6_rmsnorm_fp32",))
        assert session.gate(n=64, d=32) is first
        receipt = session.receipt()
    assert receipt["gate"]["ok"] is True and receipt["policy"] == "measured"
    assert receipt["runtime"]["fallbacks"] == [] and receipt["allow_fallback"] is False


def test_custom_op_kernels_can_also_be_sent_to_their_reference_path() -> None:
    from mars_titan.models.mmarrs import blackwell_kernels as bk

    seen: list[bool] = []
    original = bk._zscore_clip_fwd_op

    def spy(x, clip_val, eps, use_triton):
        seen.append(bool(use_triton))
        return original(x, clip_val, eps, use_triton)

    spy._init_fn = original._init_fn  # the monitor reads the Python signature from here
    bk._zscore_clip_fwd_op = spy
    try:
        with KG.KernelMonitor() as monitor:
            x = torch.randn(16, 4)
            first = bk.fused_cross_sectional_zscore_clip(x, use_triton=True)
            monitor.force_reference("bk_zscore_clip")
            second = bk.fused_cross_sectional_zscore_clip(x, use_triton=True)
            assert monitor.calls("bk_zscore_clip") == 2
    finally:
        bk._zscore_clip_fwd_op = original
    assert seen == [True, False] and torch.equal(first, second)


def test_triton_launches_are_counted_at_the_launch_entry_point_without_touching_kernels() -> None:
    jit = pytest.importorskip("triton.runtime.jit")
    from mars_titan.models.mmarrs import blackwell_fp32_kernels_v2 as kv2

    class Recorder(jit.KernelInterface):
        """A kernel object that records its launch instead of compiling for a GPU."""

        def __init__(self, name: str) -> None:
            self.__name__ = name
            self.launched: list[tuple[Any, ...]] = []

        def run(self, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> str:
            self.launched.append((grid, args, warmup))
            return "ran"

    class Tuner(jit.KernelInterface):
        """Stands for an autotuner: the function name lives one level down, in .fn."""

        def __init__(self, inner: Recorder) -> None:
            self.fn = inner

        def run(self, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> str:
            return self.fn.run(*args, grid=grid, warmup=warmup, **kwargs)

    original_getitem = jit.KernelInterface.__getitem__
    real_kernel = kv2._rmsnorm_fp32_fwd_kernel
    assert KG.kernel_function_name(real_kernel) == "_rmsnorm_fp32_fwd_kernel"
    assert KG.kernel_function_name(kv2._rmsnorm_silu_gate_fwd_autotuned).startswith(
        "_rmsnorm_silu_gate_fwd"
    )
    fwd = Recorder("_rmsnorm_fp32_fwd_kernel")
    tuned = Tuner(Recorder("_associative_delta_scan_fwd_autotuned"))
    other = Recorder("_some_unrelated_kernel")
    with KG.KernelMonitor() as monitor:
        assert kv2._rmsnorm_fp32_fwd_kernel is real_kernel  # module globals are untouched
        assert fwd[(4,)](1, 2) == "ran" and tuned[(2,)](3) == "ran" and other[(1,)]() == "ran"
        assert fwd[(4,)](5) == "ran"
        assert monitor.launches("k6_rmsnorm_fp32") == 2
        assert monitor.launches("k1_assoc_delta_scan") == 1
        assert sum(c["launches"] for c in monitor.counts().values()) == 3
        with monitor.gating():
            fwd[(1,)]()
        assert monitor.launches("k6_rmsnorm_fp32") == 2  # the gate's own runs are kept apart
        assert monitor.launches("k6_rmsnorm_fp32", "gate") == 1
    assert jit.KernelInterface.__getitem__ is original_getitem
    assert fwd.launched[0] == ((4,), (1, 2), False) and len(fwd.launched) == 3
    fwd[(1,)]()
    assert len(fwd.launched) == 4  # the kernel still runs once the monitor is gone
    assert monitor.launches("k6_rmsnorm_fp32") == 2  # and nothing is counted any more


# ------------------------------------------------------------------ parity criterion
def test_parity_follows_assert_close_instead_of_a_fixed_absolute_maximum() -> None:
    kv2_like = KG.KernelSpec(
        "k", "math", (), r"^$", outputs=("y",), tolerances=(KG.TOL_KV2,), rel_l2=KG.REL_L2_KV2
    )
    ref = torch.tensor([0.001, 1.0, 20.0, -48.0], dtype=torch.float32)

    # The k4 case measured on the GB10: 5.72e-06 off on a large value, relative L2 near 1e-7.
    fused = ref.clone()
    fused[2] += 5.72e-6
    close = KG.parity_report([fused], [ref], kv2_like)
    assert close["ok"] and close["max_abs"] == pytest.approx(5.72e-6, rel=0.05)
    assert close["max_abs"] > 5e-6  # the fixed maximum of the first gate failed exactly this
    assert close["rel_l2"] < 2e-7 and 0.0 < close["tolerance_used"] < 1.0
    assert close["outputs"][0]["worst_reference"] == pytest.approx(20.0)

    # The same kind of error on a value near zero is a real mismatch.
    fused = ref.clone()
    fused[0] += 3.0e-5
    broken = KG.parity_report([fused], [ref], kv2_like)
    assert not broken["ok"] and broken["tolerance_used"] > 1.0
    assert "y:" in broken["reason"] and "atol=1e-05" in broken["reason"]

    # A uniform relative bias passes element by element but not the relative L2 bound of k1..k5.
    small = torch.tensor([0.5, 1.0, -2.0, 1.5], dtype=torch.float32)
    biased = small * (1.0 + 4e-6)
    drift = KG.parity_report([biased], [small], kv2_like)
    assert not drift["ok"] and "rel_l2" in drift["reason"] and drift["tolerance_used"] < 1.0
    bk_like = KG.KernelSpec("b", "math", (), r"^$")
    assert KG.parity_report([biased], [small], bk_like)["ok"]  # those tests bound elements only

    # Non-finite values must sit in the same places.
    nan_ref = torch.tensor([1.0, float("nan")])
    assert KG.parity_report([nan_ref.clone()], [nan_ref], bk_like)["ok"]
    assert not KG.parity_report([torch.tensor([1.0, 2.0])], [nan_ref], bk_like)["ok"]
    # A reference below the absolute tolerance has no meaningful relative norm.
    tiny = torch.full((8,), 1e-7)
    noise = KG.parity_report([tiny * 1.5], [tiny], kv2_like)
    assert noise["ok"] and noise["outputs"][0]["rel_l2_skipped"]


def test_catalogue_tolerances_are_the_ones_of_the_kernel_tests() -> None:
    by_name = {spec.name: spec for spec in KG.CATALOG}
    for name in (
        "k1_assoc_delta_scan",
        "k2_unitary_rotor",
        "k4_rmsnorm_silu_gate",
        "k5_birkhoff_attnres_mix",
    ):
        assert by_name[name].tolerances == ((1e-5, 1e-6),) and by_name[name].rel_l2 == 1e-6
    assert by_name["k3_xsec_robust_loss"].tolerances == ((1e-6, 1e-6), (1e-5, 1e-6))
    for name in ("k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"):
        assert by_name[name].tolerances == ((2e-5, 2e-5), (5e-5, 5e-5))
        assert by_name[name].rel_l2 is None
    assert by_name["bk_zscore_clip"].tolerances == ((1e-5, 1e-5), (2e-5, 2e-5))
    for name in (
        "bk_soft_moe_combine",
        "bk_pinball_crps",
        "bk_neuromod_update",
        "hw_pt1_huber_update",
    ):
        assert by_name[name].tolerances == ((1e-5, 1e-5),)
    assert all(spec.outputs for spec in KG.CATALOG if spec.run is not None)


def test_a_few_float32_steps_on_a_large_output_keep_the_kernel_active() -> None:
    fake = FakeKernels()

    def three_steps_on_twenty(out: torch.Tensor) -> torch.Tensor:
        out = out.clone()
        out[2, 2] += 5.72e-6  # the value is 20.0: three float32 steps, as k4 showed on the GB10
        return out

    fake.tweak = three_steps_on_twenty
    spec_kw = dict(outputs=("y",), tolerances=(KG.TOL_KV2,), rel_l2=KG.REL_L2_KV2)
    report = _gate(fake, spec_kw=spec_kw)
    (entry,) = report["kernels"]
    assert entry["status"] == "active" and entry["max_abs_error"] > 5e-6
    assert entry["parity"]["outputs"][0]["worst_reference"] == pytest.approx(20.0)
    (row,) = KG.summary_table(report)
    assert row["parity_ok"] is True and 0.0 < row["tolerance_used"] < 1.0


def test_the_zscore_harness_compares_the_output_and_a_gradient_of_order_one() -> None:
    from mars_titan.models.mmarrs import blackwell_kernels as bk

    spec = {s.name: s for s in KG.CATALOG}["bk_zscore_clip"]
    inputs = spec.build(torch.device("cpu"), 810, 512)
    z, grad = spec.run(bk, inputs, False)
    assert spec.outputs == ("z", "grad_x") and z.shape == grad.shape == inputs["x"].shape
    assert float(z.abs().max()) == 8.0  # the two outliers make the clip act
    assert float(grad.pow(2).mean().sqrt()) > 0.1  # a real gradient, not rounding noise

    # What the first harness compared: the gradient of sum(z*z). The squared z-scores of a
    # column add up to a constant, so that gradient is zero and its relative error was noise.
    plain = torch.randn(810, 64, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
    out = bk.fused_cross_sectional_zscore_clip(plain, 8.0, 1e-6, use_triton=False)
    (cancelled,) = torch.autograd.grad((out * out).sum(), plain)
    assert float(cancelled.abs().max()) < 1e-4


def test_every_parity_harness_is_well_conditioned_in_fp32() -> None:
    """The FP32 reference must agree with its own FP64 evaluation well inside the tolerance.

    A harness whose outputs are rounding noise (as the first z-score harness was) fails here
    on CPU, before any GPU is involved.
    """
    device = torch.device("cpu")
    for spec in KG.CATALOG:
        if spec.build is None or spec.run is None:
            continue
        module = importlib.import_module(spec.module)
        inputs = spec.build(device, 810, 512)
        wide = {
            key: value.double()
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value
            for key, value in inputs.items()
        }
        narrow = [t.detach() for t in spec.run(module, inputs, False)]
        exact = [t.detach() for t in spec.run(module, wide, False)]
        assert all(t.dtype == torch.float32 for t in narrow), spec.name
        assert all(t.dtype == torch.float64 for t in exact), spec.name
        report = KG.parity_report(narrow, exact, spec)
        assert report["ok"], (spec.name, report["reason"])
        assert report["tolerance_used"] <= 0.5, (spec.name, report["tolerance_used"])
        assert report["rel_l2"] <= 1e-6, (spec.name, report["rel_l2"])


# ------------------------------------------------------------------ stable speed decision
def test_confidence_bounds_of_the_median_need_enough_repeats() -> None:
    assert KG._order_statistic_bounds(9) == (1, 7)
    assert KG._order_statistic_bounds(7) == (0, 6)
    assert KG._order_statistic_bounds(5) is None  # too few repeats: never "clearly slower"


def test_bench_pair_reports_the_median_its_bounds_and_the_dispersion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    warm_up = [0.001] * 4  # three warm-up calls and the one that sizes the repeats
    runs_ms = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.8, 4.0, 0.5]  # one fused call per repeat
    fused_costs = iter(warm_up + [ms / 1000.0 for ms in runs_ms])
    monkeypatch.setattr(KG.time, "perf_counter", lambda: clock[0])

    def reference() -> None:
        clock[0] += 0.002

    def fused() -> None:
        clock[0] += next(fused_costs)

    out = KG.bench_pair(
        reference, fused, torch.device("cpu"), iters=1, repeats=9, min_repeat_ms=0.0
    )
    assert out["bench"]["iters"] == 1 and out["bench"]["repeats"] == 9
    assert out["bench"]["ms_fused_runs"] == pytest.approx(runs_ms)
    assert out["ms_reference"] == pytest.approx(2.0) and out["ms_fused"] == pytest.approx(1.0)
    # Paired ratios, sorted: 0.5, 1, 2, 2, 2, 2, 2, 2.5, 4. The median is the speed-up and its
    # bounds are the second smallest and the second largest of the nine.
    assert out["speedup"] == pytest.approx(2.0)
    assert out["speedup_low"] == pytest.approx(1.0) and out["speedup_high"] == pytest.approx(2.5)
    assert out["bench"]["ms_fused_spread"] == pytest.approx(3.5)  # (4.0 - 0.5) / 1.0
    assert out["bench"]["ms_reference_spread"] == pytest.approx(0.0, abs=1e-9)
    assert out["bench"]["speedup_spread"] == pytest.approx(1.75)  # (4.0 - 0.5) / 2.0
    assert out["bench"]["confidence"] == pytest.approx(0.95)
    # The real clock, a few repeats of at least 2 ms each: the call count adapts to the cost.
    monkeypatch.undo()
    real = KG.bench_pair(
        lambda: torch.ones(64).sum(),
        lambda: torch.ones(64).sum(),
        torch.device("cpu"),
        iters=1,
        repeats=7,
        min_repeat_ms=2.0,
    )
    assert real["bench"]["iters"] > 1 and real["bench"]["repeats"] == 7
    assert real["speedup_low"] <= real["speedup"] <= real["speedup_high"]


def test_speed_switches_a_kernel_off_only_when_it_is_clearly_slower() -> None:
    def decide(**kw: Any) -> dict[str, Any]:
        entry = dict(name="k", measured_status="active", speedup=1.2, speedup_low=1.1)
        entry.update(speedup_high=1.3)
        rule = dict(policy="measured", exclusive=True, can_force=True)
        entry.update({k: v for k, v in kw.items() if k not in rule})
        rule.update({k: v for k, v in kw.items() if k in rule})
        return KG.decide_activation(entry, **rule)

    assert decide()["status"] == "active" and decide()["reason"] is None
    # k6 on the GB10: 0.93x with noise around it. Not distinguishable from 1.0x: stays active.
    noisy = decide(speedup=0.93, speedup_low=0.88, speedup_high=1.04)
    assert noisy["status"] == "active" and noisy["active"] is True
    assert noisy["slower_than_reference"] and not noisy["clearly_slower"]
    assert "not clearly slower" in noisy["reason"] and "0.88-1.04" in noisy["reason"]
    # Clearly slower on a stable measurement with the GPU to itself: reference path.
    slow = decide(speedup=0.56, speedup_low=0.54, speedup_high=0.58)
    assert slow["status"] == "disabled_slower" and slow["active"] is False
    assert slow["clearly_slower"] and "reference path used" in slow["reason"]
    # The same numbers taken while something else used the GPU decide nothing.
    shared = decide(speedup=0.56, speedup_low=0.54, speedup_high=0.58, exclusive=False)
    assert shared["status"] == "active" and "other processes" in shared["reason"]
    # Too few repeats to bound the median: nothing is switched off.
    unbounded = decide(speedup=0.56, speedup_low=None, speedup_high=None)
    assert unbounded["status"] == "active" and "not clearly slower" in unbounded["reason"]
    always = decide(speedup=0.56, speedup_low=0.54, speedup_high=0.58, policy="always")
    assert always["status"] == "active" and "policy" in always["reason"]
    stuck = decide(speedup=0.56, speedup_low=0.54, speedup_high=0.58, can_force=False)
    assert stuck["status"] == "active" and "cannot be redirected" in stuck["reason"]
    # Parity decides first: no speed makes a mismatching kernel active.
    off = decide(measured_status="parity_fail", speedup=3.0)
    assert off["status"] == "parity_fail" and off["active"] is False


def test_gpu_contention_lists_the_other_compute_processes() -> None:
    def smi(table: str | None, load: str | None = "3\n"):
        return lambda args: table if "compute-apps" in args[0] else load

    alone = KG.gpu_contention([111], run=smi("111, python, 300 MiB\n"))
    assert alone["exclusive"] is True and alone["other_compute_processes"] == []
    shared = KG.gpu_contention([111], run=smi("111, python, 300 MiB\n222, python, 9000 MiB\n"))
    assert shared["exclusive"] is False
    assert [p["pid"] for p in shared["other_compute_processes"]] == [222]
    busy = KG.gpu_contention([111], run=smi("", load="97\n"))
    assert busy["exclusive"] is False and busy["utilization_gpu_pct"] == 97.0
    after = KG.gpu_contention([111], run=smi("", load="97\n"), use_utilization=False)
    assert after["exclusive"] is True  # our own benchmark is what loads the GPU afterwards
    unknown = KG.gpu_contention([111], run=smi(None, load=None))
    assert unknown["exclusive"] is None
    # Under CUDA MPS nvidia-smi also lists the MPS server: it carries our own processes, so it
    # must not make an otherwise idle GPU look shared (seen on the Colab G4, 2026-11-30).
    mps = "14411, nvidia-cuda-mps-server, 58 MiB\n111, /content/work/venv/bin/python, 300 MiB\n"
    alone_mps = KG.gpu_contention([111], run=smi(mps))
    assert alone_mps["exclusive"] is True and alone_mps["other_compute_processes"] == []
    shared_mps = KG.gpu_contention([111], run=smi(mps + "222, /usr/bin/python3, 900 MiB\n"))
    assert shared_mps["exclusive"] is False
    assert [p["pid"] for p in shared_mps["other_compute_processes"]] == [222]


# ------------------------------------------------------------------ one decision per campaign
def _fake_decision(fake: FakeKernels, shapes: list[tuple[int, int]], **row_kw: Any):
    ref: list[KG.KernelMonitor] = []
    spec = _fake_spec(fake, ref)
    monitor = KG.KernelMonitor((spec,))
    ref.append(monitor)
    rows = KG.measure_rows(
        shapes,
        device=torch.device("cpu"),
        monitor=monitor,
        on_gpu=True,
        bench_iters=1,
        min_repeat_ms=1.0,
    )
    base = dict(exclusive=True, measured_utc="2026-11-29T21:00:00Z")
    base.update(row_kw)
    decision = dict(
        schema=KG.DECISION_SCHEMA,
        campaign_id="camp",
        hardware="rtx_pro_6000",
        policy="measured",
        path="kernels/decision.json",
        rows=[dict(row, **base) for row in rows],
    )
    return decision, monitor, spec


def _apply(decision: dict, monitor: KG.KernelMonitor, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        hardware="rtx_pro_6000",
        device=torch.device("cpu"),
        monitor=monitor,
        n=32,
        d=16,
        expected=("fake",),
        on_gpu=True,
        environment={"profile_matches_hardware": True},
        decision=decision,
    )
    base.update(kw)
    return KG.run_kernel_gate(**base)


def test_a_campaign_decision_is_applied_as_it_is_and_nothing_is_measured_again() -> None:
    fake = FakeKernels()
    decision, monitor, _spec = _fake_decision(fake, [(32, 16), (64, 16)])
    assert [(row["n"], row["d"]) for row in decision["rows"]] == [(32, 16), (64, 16)]
    launches = monitor.launches("fake", "gate")
    fake.bias = 1.0  # measured again, the kernel would now fail its parity
    report = _apply(decision, monitor)
    assert monitor.launches("fake", "gate") == launches  # no kernel ran: the table decides
    assert report["ok"] and report["active"] == ["fake"] and report["forced_reference"] == []
    assert report["source"] == dict(
        kind="campaign_decision",
        path="kernels/decision.json",
        measured_utc="2026-11-29T21:00:00Z",
        row_shape=dict(n=32, d=16),
        exact_shape=True,
        gpu_exclusive=True,
    )
    # A shape that was not measured uses the nearest row and says so.
    near = _apply(decision, monitor, n=70, d=16)
    assert near["source"]["row_shape"] == dict(n=64, d=16)
    assert near["source"]["exact_shape"] is False and near["shape"] == dict(n=70, d=16)
    assert KG.select_decision_row(decision, 45, 16)[0]["n"] == 32  # nearest in log distance
    with pytest.raises(KG.KernelGateError, match="no measured shape"):
        _apply(dict(decision, rows=[]), monitor)


def test_a_kernel_that_failed_parity_in_the_decision_stays_on_its_reference_path() -> None:
    fake = FakeKernels()
    fake.bias = 1e-3
    decision, monitor, _spec = _fake_decision(fake, [(32, 16)])
    assert decision["rows"][0]["kernels"][0]["measured_status"] == "parity_fail"
    with pytest.raises(KG.KernelGateError) as info:
        _apply(decision, monitor)
    assert info.value.report["blocking"] == ["fake"]
    # Not needed by this job, or accepted with --allow-kernel-fallback: it runs, on the reference.
    for kw in (dict(expected=()), dict(allow_fallback=True)):
        report = _apply(decision, monitor, **kw)
        assert report["forced_reference"] == ["fake"] and report["active"] == []
        assert monitor.forced_reference == ("fake",)
    # If such a kernel launches anyway, the job stops whatever the flags say.
    gate_report = _apply(decision, monitor, allow_fallback=True)
    monitor.bump("fake", "launches")
    with pytest.raises(KG.KernelGateError, match="failed parity"):
        KG.verify_runtime(
            monitor,
            device=torch.device("cpu"),
            allow_fallback=True,
            on_gpu=True,
            gate_report=gate_report,
        )


def test_a_session_puts_the_row_of_each_model_size_in_force() -> None:
    fake = FakeKernels()
    decision, monitor, spec = _fake_decision(fake, [(32, 16), (32, 64)])
    wide = decision["rows"][1]["kernels"][0]
    wide.update(speedup=0.5, speedup_low=0.48, speedup_high=0.52)  # clearly slower when wide
    session = KG.KernelSession(
        hardware="rtx_pro_6000",
        device=torch.device("cpu"),
        monitor=monitor,
        decision=decision,
        environment={"profile_matches_hardware": True},
    )
    narrow = session.gate(n=32, d=16, expected=("fake",))
    assert narrow["active"] == ["fake"] and monitor.forced_reference == ()
    widened = session.gate(n=32, d=64, expected=("fake",))
    assert widened["kernels"][0]["status"] == "disabled_slower"
    assert monitor.forced_reference == ("fake",)
    assert session.gate(n=32, d=16) is narrow and monitor.forced_reference == ()
    receipt = session.receipt()
    assert [s["shape"] for s in receipt["shapes"]] == [dict(n=32, d=16), dict(n=32, d=64)]
    assert receipt["shapes"][1]["forced_reference"] == ["fake"]
    # "always" keeps the same measured kernel active: the rule is applied when the row is read.
    session.policy = "always"
    session._reports.clear()
    assert session.gate(n=32, d=64)["active"] == ["fake"]
    summary = KG.decision_summary(decision)
    assert summary[0]["kernel"] == "fake" and summary[0]["shapes"] == 2
    assert summary[0]["active"] == 1 and summary[0]["off"] == ["32x64:disabled_slower"]
    text = KG.format_decision(decision)
    assert "32x16, 32x64" in text and "32x64:disabled_slower" in text
    assert spec.name in text


def test_decision_key_names_the_kernel_code_and_a_mismatch_says_what_changed() -> None:
    fingerprint = KG.kernel_code_fingerprint()
    assert set(fingerprint["files"]) == {KG.KV2, KG.BK, KG.HW, KG.FMW, KG.__name__}
    assert all(len(str(sha)) == 64 for sha in fingerprint["files"].values())
    key = KG.decision_key("dgx_gb10", torch.device("cpu"))
    assert key["hardware"] == "dgx_gb10" and key["kernel_code_sha256"] == fingerprint["sha256"]
    assert key["torch"] == torch.__version__
    decision = dict(schema=KG.DECISION_SCHEMA, campaign_id="camp", key=dict(key), rows=[])
    assert KG.decision_mismatch(decision, campaign_id="camp", key=key) is None
    assert "campaign" in KG.decision_mismatch(decision, campaign_id="other", key=key)
    changed = dict(key, kernel_code_sha256="0" * 64, hardware="rtx_pro_6000")
    reason = KG.decision_mismatch(decision, campaign_id="camp", key=changed)
    assert "hardware" in reason and "kernel_code_sha256" in reason
    assert "schema" in KG.decision_mismatch(dict(decision, schema=0), campaign_id="camp", key=key)
    assert KG.decision_mismatch(None, campaign_id="camp", key=key) == "not a kernel decision"


def _module_fake_spec(monkeypatch: pytest.MonkeyPatch, fake: FakeKernels) -> KG.KernelSpec:
    """A fake kernel behind a module-level entry point, which the monitor can redirect."""
    module = types.ModuleType("campaign_v13_fake_kernels")

    def launch_fwd(x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        return fake.op(x, use_triton)

    module.launch_fwd = launch_fwd  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)

    def build(device: torch.device, n: int, d: int) -> dict[str, Any]:
        return dict(x=torch.arange(float(n * 4)).reshape(n, 4))

    def run(mod: Any, t: dict[str, Any], use_triton: bool) -> list[torch.Tensor]:
        return [mod.launch_fwd(t["x"], use_triton=use_triton)]

    return KG.KernelSpec("fake", module.__name__, ("launch_fwd",), r"^$", build, run)


def _decision_setup(
    tmp_path: Path, fake: FakeKernels, *, exclusive: bool = True, spec: KG.KernelSpec | None = None
):
    ref: list[KG.KernelMonitor] = []
    if spec is None:
        spec = _fake_spec(fake, ref)
    else:
        fake.on_launch = lambda: ref[0].bump("fake", "launches")
    monitor = KG.KernelMonitor((spec,))
    ref.append(monitor)
    cfg = WorkerConfig(
        node="f3",
        hardware="rtx_pro_6000",
        data_root=str(tmp_path / "data"),
        out_root=str(tmp_path / "out"),
        campaign_id="camp",
        session_id="s1",
        session_start=0.0,
        relay_hours=1.0,
        knobs=dict(kernel_bench_iters=1),
    )
    state = dict(exclusive=exclusive)

    def contention(**_kw: Any) -> dict[str, Any]:
        others = [] if state["exclusive"] else [dict(pid=4242, name="python")]
        return dict(
            exclusive=state["exclusive"], other_compute_processes=others, utilization_gpu_pct=0.0
        )

    kw: dict[str, Any] = dict(
        runtime=(torch.device("cpu"), None, {"profile_matches_hardware": True}),
        monitor=monitor,
        on_gpu=True,
        contention=contention,
        min_repeat_ms=1.0,
        log=lambda _line: None,
    )
    return cfg, monitor, kw, state


def test_the_campaign_measures_its_kernels_once_and_every_relay_reuses_the_table(
    tmp_path: Path,
) -> None:
    fake = FakeKernels()
    cfg, monitor, kw, _state = _decision_setup(tmp_path, fake)
    path = CampaignPaths.from_config(cfg).kernels_dir / "decision.json"
    first = ensure_kernel_decision(cfg, [(32, 16), (64, 16)], **kw)
    assert path.is_file() and first == json.loads(path.read_text(encoding="utf-8"))
    assert first["campaign_id"] == "camp" and first["node"] == "f3"
    assert first["hardware"] == "rtx_pro_6000" and first["policy"] == "measured"
    assert first["key"]["kernel_code_sha256"] == KG.kernel_code_fingerprint()["sha256"]
    assert first["code_fingerprint"]["sha256"] and first["path"] == str(path)
    assert [(row["n"], row["d"]) for row in first["rows"]] == [(32, 16), (64, 16)]
    for row in first["rows"]:
        (entry,) = row["kernels"]
        assert row["exclusive"] is True and row["measured_utc"] and row["measurement"] == 1
        assert entry["status"] == "active" and entry["speedup"] > 0.0
        assert entry["bench"]["repeats"] == KG.BENCH_REPEATS
        assert entry["bench"]["speedup_spread"] is not None and entry["speedup_high"] is not None
    assert first["measurements"][0]["gpu_before"]["exclusive"] is True

    # A later relay (or another worker) finds the table and measures nothing, even though the
    # kernel would now fail its parity.
    fake.bias = 1.0
    launches = monitor.launches("fake", "gate")
    again = ensure_kernel_decision(cfg, [(64, 16), (32, 16)], **kw)
    assert again == first and monitor.launches("fake", "gate") == launches

    # A shape that no earlier relay planned is measured and added; the old rows do not change.
    grown = ensure_kernel_decision(cfg, [(32, 16), (128, 16)], **kw)
    assert [(row["n"], row["d"]) for row in grown["rows"]] == [(32, 16), (64, 16), (128, 16)]
    assert grown["rows"][:2] == first["rows"] and grown["rows"][2]["measurement"] == 2
    assert grown["rows"][2]["kernels"][0]["status"] == "parity_fail"

    # --remeasure-kernels measures everything again and keeps the previous table aside.
    fake.bias = 0.0
    fresh = ensure_kernel_decision(cfg, [(32, 16)], remeasure=True, **kw)
    assert [(row["n"], row["d"]) for row in fresh["rows"]] == [(32, 16)]
    assert fresh["rows"][0]["kernels"][0]["status"] == "active"
    assert fresh["replaced"]["reason"] == "remeasure requested"
    assert len(list((path.parent / "history").glob("decision-*.json"))) == 1

    # Kernel code that changed since the measurement makes the stored table unusable.
    stale = json.loads(path.read_text(encoding="utf-8"))
    stale["key"]["kernel_code_sha256"] = "0" * 64
    path.write_text(json.dumps(stale), encoding="utf-8")
    renewed = ensure_kernel_decision(cfg, [(32, 16)], **kw)
    assert renewed["key"]["kernel_code_sha256"] == KG.kernel_code_fingerprint()["sha256"]
    assert renewed["replaced"]["reason"].startswith("changed since it was measured")
    # Without a GPU there is nothing to decide.
    assert ensure_kernel_decision(cfg, [(32, 16)], **dict(kw, on_gpu=False)) is None


def test_a_measurement_on_a_shared_gpu_never_switches_a_kernel_off_for_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeKernels()
    fake.slow = 400  # the fused path is several times slower than the reference
    spec = _module_fake_spec(monkeypatch, fake)
    cfg, monitor, kw, state = _decision_setup(tmp_path, fake, exclusive=False, spec=spec)
    shared = ensure_kernel_decision(cfg, [(32, 16)], **kw)
    (entry,) = shared["rows"][0]["kernels"]
    assert shared["rows"][0]["exclusive"] is False and entry["speedup"] < KG.SLOWER_MARGIN
    assert entry["status"] == "active" and "other processes" in entry["reason"]
    assert shared["measurements"][0]["gpu_before"]["other_compute_processes"][0]["pid"] == 4242
    state["exclusive"] = True
    alone = ensure_kernel_decision(cfg, [(32, 16)], remeasure=True, **kw)
    (entry,) = alone["rows"][0]["kernels"]
    assert entry["status"] == "disabled_slower" and "reference path used" in entry["reason"]
    assert entry["speedup_high"] < KG.SLOWER_MARGIN and entry["bench"]["speedup_spread"] >= 0.0

    # Measuring never inherits what is in force: the fused path itself is what gets timed.
    monitor.force_reference("fake")
    with monitor:
        (row,) = KG.measure_rows(
            [(32, 16)],
            device=torch.device("cpu"),
            monitor=monitor,
            on_gpu=True,
            bench_iters=1,
            min_repeat_ms=1.0,
        )
        assert row["kernels"][0]["measured_status"] == "active" and row["kernels"][0]["launches"]
        assert monitor.forced_reference == ("fake",)
    monitor.set_forced_reference(())

    # A job that reads that table really runs the kernel on its reference path.
    session = KG.KernelSession(
        hardware="rtx_pro_6000",
        device=torch.device("cpu"),
        monitor=monitor,
        decision=alone,
        environment={"profile_matches_hardware": True},
    )
    module = sys.modules[spec.module]
    x = torch.ones(4, 4)
    with session.installed():
        taken: list[str] = []
        fake.on_launch = lambda: taken.append("fused")
        module.launch_fwd(x, use_triton=True)
        assert taken == ["fused"]  # before the table is applied the fused path runs
        session.gate(n=32, d=16, expected=("fake",))
        module.launch_fwd(x, use_triton=True)
        assert taken == ["fused"] and monitor.forced_reference == ("fake",)

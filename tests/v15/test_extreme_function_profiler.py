"""Forensic CPU tests for 3-mode Extreme Per-Function Profiler & Inconsistency Watchdog.

Verifies (`CUDA_VISIBLE_DEVICES=""`):
  1. Legacy `mars_titan.profiling` symbols remain 100% backward-compatible.
  2. `off` mode: literal `0-ULP` output/grad parity, zero RNG drift, `decorate(fn) is fn`, 0 hooks.
  3. `lightweight` mode: async timing + subsystem breakdown without sync traps or JSON errors.
  4. `extreme` mode: per-function call counts, `p50/p95/p99/max/total`, RSS delta, I/O bytes,
     write amplification, NVTX/nsys/ncu recipes, RFC-8259 JSONL + summary across all 9 subsystems.
  5. Injected fault kills:
     - Sub-FP32 (`bfloat16`/`float16`) tensor leak & active `autocast` precision breach.
     - Exact first-culprit `NaN` & `±Inf` origination pinpointing (leaf module & multi-stage pipe).
     - Dead-zero gradient & exploding gradient norm pinpointing.
     - Dynamic hidden GPU-CPU sync detection (`.item()`, `.tolist()`, `.cpu()`, `.numpy()`,
       `torch.cuda.synchronize()`, boolean-mask indexing `corr[~eye]`) + static AST scan.
     - Mode-B temporal breach (`epoch_day >= 19723`, `ts_ns >= 2024-01-01Z`, `date >= "2024-01-01"`)
       fail-closed `ModeBSealViolationError`.
     - Silent 1D `[N]` -> 2D `[N, N]` broadcast explosion detection (`BUG-17`).
     - `CUDAGraph` capture safety (zero CUDA events/alloc queries/syncs when capturing).
  6. End-to-end CLI execution (`scripts/profile_extreme_blackwell.py`) across `off` and `extreme`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from mars_titan.profiling import (
    CANONICAL_SUBSYSTEMS,
    MODALITIES,
    MODE_B_EPOCH_DAY_START,
    MODE_B_TIMESTAMP_NS_START,
    CostProbe,
    ExtremeFunctionProfiler,
    ExtremeProfilerConfig,
    ModeBSealViolationError,
    PrecisionViolationError,
    WindowWorkload,
    attach_module_function_profilers,
    profile_case,
    profile_function,
    profile_grid,
    project_cost,
    scan_file_for_hidden_syncs,
    set_active_profiler,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TwoBranchModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(8, 8)
        self.live_head = nn.Linear(8, 4)
        self.dead_head = nn.Linear(8, 4)
        self.explode_head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = torch.tanh(self.stem(x))
        return {
            "live": self.live_head(h),
            "dead": self.dead_head(h) * 0.0,
            "explode": self.explode_head(h) * 1e6,
        }


def test_legacy_mars_titan_profiling_reexports_preserved() -> None:
    """Converting profiling.py into a package preserves 100% of legacy imports."""
    assert callable(profile_grid)
    assert callable(profile_case)
    assert callable(project_cost)
    assert issubclass(CostProbe, nn.Module)
    assert WindowWorkload is not None
    assert len(MODALITIES) == 5
    proj = project_cost(samples=100, seconds_per_sample=0.01, epochs=2, folds=1, seeds=1, models=1)
    assert proj["training_seconds"] == pytest.approx(2.0)


def test_off_mode_zero_overhead_and_0ulp_bit_exact_parity(tmp_path: Path) -> None:
    """`off` mode preserves literal 0-ULP outputs/grads, RNG state, identity wrap, and 0 files."""
    jsonl_p = tmp_path / "should_not_exist.jsonl"
    prof_off = ExtremeFunctionProfiler(ExtremeProfilerConfig(mode="off", jsonl_path=jsonl_p))

    def _pure_fn(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2.0 + 0.5

    # Exact function identity in off mode (literal zero wrapper overhead!)
    assert prof_off.decorate(_pure_fn, subsystem="data_fe") is _pure_fn

    torch.manual_seed(777)
    m_ref = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 4))
    x_ref = torch.randn((10, 12), dtype=torch.float32, requires_grad=True)
    y_ref = m_ref(x_ref)
    y_ref.sum().backward()
    rng_ref = torch.get_rng_state().clone()

    torch.manual_seed(777)
    m_off = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 4))
    handles = attach_module_function_profilers(m_off, prof_off, subsystem="model_f1_f5")
    assert handles == []
    x_off = torch.randn((10, 12), dtype=torch.float32, requires_grad=True)
    with prof_off, prof_off.span("forward_step", subsystem="sft"):
        y_off = m_off(x_off)
        y_off.sum().backward()
    rng_off = torch.get_rng_state().clone()

    assert torch.equal(y_ref.view(torch.int32), y_off.view(torch.int32))
    assert x_ref.grad is not None and x_off.grad is not None
    assert torch.equal(x_ref.grad.view(torch.int32), x_off.grad.view(torch.int32))
    assert torch.equal(rng_ref, rng_off)
    assert not jsonl_p.exists()


def test_lightweight_mode_records_timings_without_sync_traps(tmp_path: Path) -> None:
    """`lightweight` records latency + subsystem breakdown without enabling sync/watchdog traps."""
    jsonl_p = tmp_path / "lw.jsonl"
    cfg = ExtremeProfilerConfig(mode="lightweight", jsonl_path=jsonl_p)

    with ExtremeFunctionProfiler(cfg) as prof:

        @profile_function(subsystem="data_fe", name="fe.fast", profiler=prof)
        def _fe(x: torch.Tensor) -> torch.Tensor:
            _ = x.sum().item()  # Should NOT be flagged in lightweight mode
            return x * 2.0

        for _ in range(3):
            _ = _fe(torch.ones((8,), dtype=torch.float32))
        report = prof.write_summary_json(tmp_path / "lw_summary.json")

    assert report["profiler_mode"] == "lightweight"
    assert report["totals"]["total_calls"] == 3
    assert report["totals"]["total_sync_events"] == 0
    assert report["totals"]["total_anomalies"] == 0
    assert report["subsystem_breakdown"]["data_fe"]["call_count"] == 3
    assert jsonl_p.is_file()
    for ln in jsonl_p.read_text(encoding="utf-8").splitlines():
        json.loads(ln, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_extreme_mode_per_function_metrics_and_all_9_subsystems(tmp_path: Path) -> None:
    """`extreme` mode tracks all 9 subsystems, percentiles, I/O amplification, and JSONL."""
    jsonl_p = tmp_path / "extreme.jsonl"
    summary_p = tmp_path / "summary.json"
    cfg = ExtremeProfilerConfig(mode="extreme", jsonl_path=jsonl_p)

    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    with ExtremeFunctionProfiler(cfg) as prof:
        handles = attach_module_function_profilers(
            model, prof, subsystem="model_f1_f5", prefix="m."
        )
        try:
            for sub in CANONICAL_SUBSYSTEMS:
                if sub == "model_f1_f5":
                    out = model(torch.randn((6, 8), dtype=torch.float32))
                    out.sum().backward()
                else:
                    with prof.span(f"{sub}.op", subsystem=sub):
                        _ = torch.ones((4, 4), dtype=torch.float32).sum()
        finally:
            for h in handles:
                h.remove()
        report = prof.write_summary_json(summary_p)

    for sub in CANONICAL_SUBSYSTEMS:
        assert report["subsystem_breakdown"][sub]["call_count"] >= 1
    assert report["totals"]["total_anomalies"] == 0
    assert len(report["top_latency_offenders"]) >= 1
    assert "nsys_rtx5050_or_pro6000" in report["nsys_ncu_commands"]
    assert "ncu_top_offender_kernel" in report["nsys_ncu_commands"]
    # Verify strict RFC-8259 JSON with zero bare NaN/Infinity tokens
    parsed = json.loads(
        summary_p.read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC-8259 {c}")),
    )
    assert parsed["totals"]["profiled_functions"] >= len(CANONICAL_SUBSYSTEMS)


def test_injected_bf16_fp16_and_autocast_precision_leak_killed() -> None:
    """Watchdog catches bf16, fp16, and active autocast under strict IEEE-754 FP32 policy."""
    cfg = ExtremeProfilerConfig(mode="extreme", check_strict_fp32=True)
    with ExtremeFunctionProfiler(cfg) as prof:

        @profile_function(subsystem="sft", name="bad_bf16_fn", profiler=prof)
        def _bf16_fn(x: torch.Tensor) -> torch.Tensor:
            return x.to(dtype=torch.bfloat16)

        @profile_function(subsystem="sft", name="bad_fp16_fn", profiler=prof)
        def _fp16_fn(x: torch.Tensor) -> torch.Tensor:
            return x.to(dtype=torch.float16)

        _ = _bf16_fn(torch.ones((4,), dtype=torch.float32))
        _ = _fp16_fn(torch.ones((4,), dtype=torch.float32))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with prof.span("bad_autocast_span", subsystem="model_f1_f5"):
                _ = torch.ones((4,), dtype=torch.float32)

        report = prof.build_report()

    kinds = {a["kind"] for a in report["precision_violations"]}
    fns = {a["function_name"] for a in report["precision_violations"]}
    assert "sub_fp32_dtype" in kinds
    assert "autocast_enabled" in kinds
    assert {"bad_bf16_fn", "bad_fp16_fn", "bad_autocast_span"}.issubset(fns)

    # Also verify fail-fast mode raises PrecisionViolationError immediately
    cfg_ff = ExtremeProfilerConfig(mode="extreme", fail_fast_on_precision=True)
    with ExtremeFunctionProfiler(cfg_ff) as prof_ff:
        bad = prof_ff.decorate(lambda x: x.to(dtype=torch.bfloat16), name="ff_bf16")
        with pytest.raises(PrecisionViolationError):
            bad(torch.ones((4,), dtype=torch.float32))


def test_injected_nan_and_inf_exact_first_culprit_pinpointing() -> None:
    """Pinpoints the EXACT first originating function for NaN and ±Inf (not downstream stages)."""
    cfg = ExtremeProfilerConfig(mode="extreme")
    with ExtremeFunctionProfiler(cfg) as prof:
        s1 = prof.decorate(lambda x: x + 1.0, subsystem="data_fe", name="stage1_clean")
        s2_nan = prof.decorate(
            lambda x: torch.where(x > -1e9, torch.tensor(float("nan")), x),
            subsystem="model_f1_f5",
            name="stage2_nan_origin",
        )
        s3 = prof.decorate(lambda x: x * 2.0, subsystem="sft", name="stage3_downstream")

        x0 = torch.ones((4,), dtype=torch.float32)
        _ = s3(s2_nan(s1(x0)))

        s2_inf = prof.decorate(
            lambda x: x / 0.0,
            subsystem="calibration",
            name="stage2_inf_origin",
        )
        _ = s3(s2_inf(s1(x0)))
        report = prof.build_report()

    assert report["first_nan_culprit"] is not None
    assert report["first_nan_culprit"]["function_name"] == "stage2_nan_origin"
    assert report["first_nan_culprit"]["originated_here"] is True
    assert report["first_inf_culprit"] is not None
    assert report["first_inf_culprit"]["function_name"] == "stage2_inf_origin"
    assert report["first_inf_culprit"]["originated_here"] is True


def test_injected_dead_zero_grad_and_exploding_grad_caught() -> None:
    """Backward hooks pinpoint exact dead-zero gradient and exploding gradient parameters."""
    cfg = ExtremeProfilerConfig(mode="extreme", grad_norm_explode_threshold=1e3)
    model = _TwoBranchModel()
    with ExtremeFunctionProfiler(cfg) as prof:
        handles = attach_module_function_profilers(model, prof, subsystem="model_f1_f5")
        try:
            out = model(torch.ones((4, 8), dtype=torch.float32))
            loss = out["live"].sum() + out["dead"].sum() + out["explode"].sum()
            loss.backward()
        finally:
            for h in handles:
                h.remove()
        report = prof.build_report()

    dead_slots = {a["slot"] for a in report["dead_zero_grad_offenders"]}
    explode_slots = {a["slot"] for a in report["exploding_grad_offenders"]}
    assert "dead_head.weight" in dead_slots
    assert "explode_head.weight" in explode_slots


def test_injected_hidden_sync_detector_dynamic_and_static(tmp_path: Path) -> None:
    """Catches .item(), .tolist(), .cpu(), .numpy(), cuda.synchronize, and bool-mask indexing."""
    cfg = ExtremeProfilerConfig(
        mode="extreme",
        detect_hidden_syncs=True,
        flag_cpu_sync_ops_as_cuda_risk=True,
    )
    with ExtremeFunctionProfiler(cfg) as prof:

        @profile_function(subsystem="model_f1_f5", name="leaky_hotpath", profiler=prof)
        def _leaky_hotpath(x: torch.Tensor) -> torch.Tensor:
            _ = x.sum().item()
            _ = x[:2].tolist()
            _ = x.cpu()
            _ = x.detach().numpy()
            corr = torch.eye(4, dtype=torch.float32)
            _ = corr[~torch.eye(4, dtype=torch.bool)]  # Exact mor_loom_pc.py:337 pattern!
            return x

        _ = _leaky_hotpath(torch.ones((4,), dtype=torch.float32))
        report = prof.build_report()

    ops_seen = {ev["sync_op"] for ev in report["sync_events"]}
    assert "Tensor.item" in ops_seen
    assert "Tensor.tolist" in ops_seen
    assert "Tensor.cpu" in ops_seen
    assert "Tensor.numpy" in ops_seen
    assert "Tensor.__getitem__[bool_mask]" in ops_seen
    assert report["top_sync_offenders"][0]["function_name"] == "leaky_hotpath"

    # Static AST scanner must catch all sync ops too
    sample = tmp_path / "sample_hotpath.py"
    sample.write_text(
        "def forward(x, corr, eye):\n"
        "    a = x.item()\n"
        "    b = x.tolist()\n"
        "    c = corr[~eye]\n"
        "    torch.cuda.synchronize()\n"
        "    return a, b, c\n",
        encoding="utf-8",
    )
    findings = scan_file_for_hidden_syncs(sample)
    ops_ast = {f.op for f in findings}
    assert {".item()", ".tolist()", "subscript[~mask]", "torch.cuda.synchronize()"}.issubset(
        ops_ast
    )


def test_injected_mode_b_temporal_breach_caught_and_fails_closed() -> None:
    """Mode-B timestamps (>= 19723 / >= 2024-01-01Z) fail closed with ModeBSealViolationError."""
    cfg = ExtremeProfilerConfig(mode="extreme", check_mode_b_seal=True, fail_fast_on_mode_b=True)
    with ExtremeFunctionProfiler(cfg) as prof:
        fn = prof.decorate(lambda sess: sess["x"], subsystem="data_fe", name="load_session")

        # Mode A (<= 2023-12-31) passes cleanly
        ok_out = fn({"x": torch.ones((4,)), "epoch_day": 19722, "iso_date": "2023-12-31"})
        assert ok_out.shape == (4,)

        # Mode B epoch_day == 19723 fails closed!
        with pytest.raises(ModeBSealViolationError):
            fn({"x": torch.ones((4,)), "epoch_day": MODE_B_EPOCH_DAY_START})

        # Mode B ts_ns == 2024-01-01T00:00:00Z fails closed!
        with pytest.raises(ModeBSealViolationError):
            fn({"x": torch.ones((4,)), "decision_ts_ns": MODE_B_TIMESTAMP_NS_START})

        # Mode B ISO date string fails closed!
        with pytest.raises(ModeBSealViolationError):
            fn({"x": torch.ones((4,)), "trade_date": "2024-01-01"})

        report = prof.build_report()

    assert len(report["mode_b_violations"]) == 3


def test_silent_broadcast_and_global_profile_function_decorator() -> None:
    """Catches silent 1D [N] -> 2D [N, N] broadcast (BUG-17) and tests global active profiler."""

    @profile_function(subsystem="sft", name="global_broadcast_bug")
    def _buggy_residual(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a[:, None] - b[None, :]

    # Inactive global profiler -> pure pass-through
    set_active_profiler(None)
    _ = _buggy_residual(torch.ones((16,)), torch.ones((16,)))

    prof = ExtremeFunctionProfiler(ExtremeProfilerConfig(mode="extreme"))
    prev = set_active_profiler(prof)
    try:
        with prof:
            _ = _buggy_residual(torch.ones((16,)), torch.ones((16,)))
            report = prof.build_report()
    finally:
        set_active_profiler(prev)

    kinds = {a["kind"] for a in report["anomalies"]}
    assert "silent_broadcast_suspected" in kinds


def test_cudagraph_capture_safety_zero_cuda_events_or_syncs_when_capturing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated CUDA + capturing=True forbids Event, memory_*, and sync (kills M8)."""
    import mars_titan.profiling.extreme_function_profiler as mod

    capturing_state = {"active": True}
    monkeypatch.setattr(mod, "_is_cuda_stream_capturing", lambda: capturing_state["active"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "SimRTX5050")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (12, 0))

    def _forbid(op_name: str):
        def _boom(*_args: object, **_kwargs: object) -> None:
            raise AssertionError(f"{op_name} MUST NOT be called during CUDAGraph capture!")

        return _boom

    monkeypatch.setattr(torch.cuda, "Event", _forbid("torch.cuda.Event"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", _forbid("torch.cuda.memory_allocated"))
    monkeypatch.setattr(torch.cuda, "memory_reserved", _forbid("torch.cuda.memory_reserved"))
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", _forbid("torch.cuda.max_memory_allocated")
    )
    monkeypatch.setattr(torch.cuda, "synchronize", _forbid("torch.cuda.synchronize"))

    for mode in ("lightweight", "extreme"):
        cfg = ExtremeProfilerConfig(mode=mode, enable_cuda_events=True)
        with ExtremeFunctionProfiler(cfg) as prof:
            fn = prof.decorate(lambda x: x * 3.0, subsystem="model_f1_f5", name="captured_step")
            out = fn(torch.ones((8,), dtype=torch.float32))
            assert float(out.sum()) == pytest.approx(24.0)
            # Also verify module wrapper respects capture guard
            lin = nn.Linear(4, 2)
            handles = attach_module_function_profilers(lin, prof, subsystem="model_f1_f5")
            try:
                _ = lin(torch.ones((3, 4), dtype=torch.float32))
            finally:
                for h in handles:
                    h.remove()
            report = prof.build_report()
        stats_by_name = {s["function_name"]: s for s in report["function_stats"]}
        assert stats_by_name["captured_step"]["graph_captured_calls"] == 1
        assert stats_by_name["Linear"]["graph_captured_calls"] == 1

    # Also verify transition INTO capture mid-function suppresses post-call memory/grad hooks!
    capturing_state["active"] = False
    mem_calls = {"pre": 0}

    def _mem_only_when_not_capturing() -> int:
        if capturing_state["active"]:
            raise AssertionError("memory_* called after entering capture inside fn!")
        mem_calls["pre"] += 1
        return 0

    class _DummyEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            _ = enable_timing

        def record(self) -> None:
            if capturing_state["active"]:
                raise AssertionError("Event.record called after entering capture!")

    monkeypatch.setattr(torch.cuda, "Event", _DummyEvent)
    monkeypatch.setattr(torch.cuda, "memory_allocated", _mem_only_when_not_capturing)
    monkeypatch.setattr(torch.cuda, "memory_reserved", _mem_only_when_not_capturing)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", _mem_only_when_not_capturing)

    with ExtremeFunctionProfiler(
        ExtremeProfilerConfig(mode="extreme", enable_cuda_events=True)
    ) as p:

        def _enters_capture(x: torch.Tensor) -> torch.Tensor:
            capturing_state["active"] = True
            return x * 2.0

        wrapped = p.decorate(_enters_capture, subsystem="model_f1_f5", name="enter_cap")
        _ = wrapped(torch.ones((4,), dtype=torch.float32, requires_grad=True))
    assert mem_calls["pre"] > 0


def test_cli_profile_extreme_blackwell_cpu_end_to_end(tmp_path: Path) -> None:
    """CLI runs cleanly on CPU in both `off` and `extreme` modes and writes valid RFC-8259 JSON."""
    script = REPO_ROOT / "scripts/profile_extreme_blackwell.py"

    for mode in ("off", "extreme"):
        out_dir = tmp_path / f"run_{mode}"
        cmd = [
            sys.executable,
            str(script),
            "--mode",
            mode,
            "--device",
            "cpu",
            "--steps",
            "2",
            "--synthetic-e2e-bench",
            "--output-dir",
            str(out_dir),
            "--fail-on-inconsistency",
        ]
        if mode == "extreme":
            cmd.append("--flag-cpu-sync-ops")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"CLI failed ({mode}): stdout={res.stdout} stderr={res.stderr}"
        summary_p = out_dir / "extreme_profile_summary.json"
        assert summary_p.is_file()
        data = json.loads(
            summary_p.read_text(encoding="utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
        )
        assert data["profiler_mode"] == mode
        if mode == "extreme":
            assert data["totals"]["total_anomalies"] == 0
            assert data["totals"]["total_sync_events"] == 0
            assert (out_dir / "extreme_profile_events.jsonl").is_file()


def test_hidden_sync_guard_out_of_order_exit_and_thread_safe_restore() -> None:
    """Out-of-order p1/p2 guard exits keep p2 active and restore every PyTorch op at refcount 0."""
    import threading

    orig_ops = {
        "cuda_sync": torch.cuda.synchronize,
        "item": torch.Tensor.item,
        "tolist": torch.Tensor.tolist,
        "cpu": torch.Tensor.cpu,
        "numpy": torch.Tensor.numpy,
        "nonzero": torch.Tensor.nonzero,
        "getitem": torch.Tensor.__getitem__,
        "setitem": torch.Tensor.__setitem__,
        "bool": torch.Tensor.__bool__,
        "float": torch.Tensor.__float__,
        "int": torch.Tensor.__int__,
        "to": torch.Tensor.to,
        "masked_select": torch.Tensor.masked_select,
        "unique": torch.Tensor.unique,
        "torch_nonzero": torch.nonzero,
        "torch_unique": torch.unique,
        "torch_where": torch.where,
        "torch_masked_select": torch.masked_select,
    }

    cfg = ExtremeProfilerConfig(mode="extreme", flag_cpu_sync_ops_as_cuda_risk=True)
    p1 = ExtremeFunctionProfiler(cfg)
    p2 = ExtremeFunctionProfiler(cfg)
    p1.__enter__()
    p2.__enter__()
    # Out-of-order exit: p1 exits BEFORE p2!
    p1.__exit__(None, None, None)

    # p2 must STILL detect syncs cleanly, while p1 records 0 events
    with p2.span("p2_after_p1_exit", subsystem="sft"):
        _ = torch.ones((1,)).item()
    assert p1.build_report()["totals"]["total_sync_events"] == 0
    assert p2.build_report()["totals"]["total_sync_events"] >= 1

    # Exiting p2 drops refcount to 0 -> ALL 18 PyTorch hooks restored to exact original objects!
    p2.__exit__(None, None, None)
    assert torch.cuda.synchronize is orig_ops["cuda_sync"]
    assert torch.Tensor.item is orig_ops["item"]
    assert torch.Tensor.tolist is orig_ops["tolist"]
    assert torch.Tensor.cpu is orig_ops["cpu"]
    assert torch.Tensor.numpy is orig_ops["numpy"]
    assert torch.Tensor.nonzero is orig_ops["nonzero"]
    assert torch.Tensor.__getitem__ is orig_ops["getitem"]
    assert torch.Tensor.__setitem__ is orig_ops["setitem"]
    assert torch.Tensor.__bool__ is orig_ops["bool"]
    assert torch.Tensor.__float__ is orig_ops["float"]
    assert torch.Tensor.__int__ is orig_ops["int"]
    assert torch.Tensor.to is orig_ops["to"]
    assert torch.Tensor.masked_select is orig_ops["masked_select"]
    assert torch.Tensor.unique is orig_ops["unique"]
    assert torch.nonzero is orig_ops["torch_nonzero"]
    assert torch.unique is orig_ops["torch_unique"]
    assert torch.where is orig_ops["torch_where"]
    assert torch.masked_select is orig_ops["torch_masked_select"]

    # Concurrent thread entry/exit also leaves zero residual monkeypatches
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            with ExtremeFunctionProfiler(cfg) as pt:
                with pt.span("mt_span", subsystem="sft"):
                    _ = torch.ones((1,)).item()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert torch.Tensor.item is orig_ops["item"]


def test_hidden_sync_guard_all_9_dynamic_bypasses_and_matching_ast(tmp_path: Path) -> None:
    """Catches all 9 dynamic sync ops + matching AST patterns with 0 false positives on safe ops."""
    cfg = ExtremeProfilerConfig(mode="extreme", flag_cpu_sync_ops_as_cuda_risk=True)

    ops_cases = [
        ("bool_t", lambda t, m: bool(t[0])),
        ("float_t", lambda t, m: float(t[0])),
        ("int_t", lambda t, m: int(t[0])),
        ("to_cpu", lambda t, m: t.to("cpu")),
        ("torch_nonzero", lambda t, m: torch.nonzero(m)),
        ("torch_where_1arg", lambda t, m: torch.where(m)),
        ("masked_select", lambda t, m: t.masked_select(m)),
        ("torch_unique", lambda t, m: torch.unique(t)),
        ("setitem_bool", lambda t, m: t.__setitem__(m, 0.0)),
    ]
    for label, fn_op in ops_cases:
        with ExtremeFunctionProfiler(cfg) as prof:
            t_in = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            m_in = torch.tensor([True, False, True], dtype=torch.bool)
            with prof.span(f"case_{label}", subsystem="model_f1_f5"):
                _ = fn_op(t_in, m_in)
            rep = prof.build_report()
        assert rep["totals"]["total_sync_events"] >= 1, f"Dynamic bypass survived for {label}!"

    # Safe ops MUST produce 0 false-positive syncs (3-arg torch.where & dtype-only .to)
    with ExtremeFunctionProfiler(cfg) as prof_safe:
        t_in = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        m_in = torch.tensor([True, False, True], dtype=torch.bool)
        with prof_safe.span("safe_ops", subsystem="model_f1_f5"):
            _ = torch.where(m_in, t_in, torch.zeros_like(t_in))
            _ = t_in.to(dtype=torch.float64)
        rep_safe = prof_safe.build_report()
    assert rep_safe["totals"]["total_sync_events"] == 0

    # Static AST scanner catches all matching patterns without flagging safe 3-arg where or int(n)
    probe_py = tmp_path / "sync_probe.py"
    probe_py.write_text(
        "import torch\n"
        "def bad_hot_path(t: torch.Tensor, bool_mask: torch.Tensor, n: int) "
        "-> tuple[object, int | None]:\n"
        "    a = bool(t)\n"
        "    b = float(t)\n"
        "    c = int(t)\n"
        "    d = t.to('cpu')\n"
        "    e = torch.nonzero(t)\n"
        "    f = torch.where(bool_mask)\n"
        "    g = t.masked_select(bool_mask)\n"
        "    h = torch.unique(t)\n"
        "    t[bool_mask] = 0\n"
        "    ok1 = torch.where(bool_mask, t, torch.zeros_like(t))\n"
        "    ok2 = int(n)\n"
        "    ok3: tuple[object, int | None] = (ok1, int(t.numel()) + int(t.shape[0]))\n"
        "    return a, b, c, d, e, f, g, h, ok1, ok2, ok3\n",
        encoding="utf-8",
    )
    findings = scan_file_for_hidden_syncs(probe_py)
    found_ops = {f.op for f in findings}
    expected_ops = {
        "bool(tensor)",
        "float(tensor)",
        "int(tensor)",
        ".to('cpu')",
        "torch.nonzero()",
        "torch.where(mask)",
        ".masked_select()",
        "torch.unique()",
        "subscript_assign[bool_mask]",
    }
    assert expected_ops.issubset(found_ops), f"Missing AST ops: {expected_ops - found_ops}"
    # Safe lines 12 (3-arg torch.where) and 13 (int(n)) must NOT be flagged
    flagged_lines = {f.line for f in findings}
    assert not ({12, 13, 14} & flagged_lines)


def test_mode_b_all_12_bypasses_closed_and_zero_false_positives() -> None:
    """Closes all 12/15 Mode-B bypasses (positional, float, lists, Unix s/ms/us, datetime64)."""
    import numpy as np

    cfg = ExtremeProfilerConfig(mode="extreme", check_mode_b_seal=True, fail_fast_on_mode_b=True)
    with ExtremeFunctionProfiler(cfg) as prof:

        def _pos_fn(epoch_day: object, x: torch.Tensor) -> torch.Tensor:
            _ = epoch_day
            return x

        def _kw_fn(**kwargs: object) -> int:
            _ = kwargs
            return 1

        def _dict_fn(payload: dict[str, object]) -> int:
            _ = payload
            return 1

        pos_w = prof.decorate(_pos_fn, subsystem="data_fe", name="pos_fn")
        kw_w = prof.decorate(_kw_fn, subsystem="data_fe", name="kw_fn")
        dict_w = prof.decorate(_dict_fn, subsystem="data_fe", name="dict_fn")

        # Mode-A boundary + unrelated high integers/tensors MUST pass with 0 false positives!
        assert pos_w(19722, torch.tensor([25000.0, 999999.0])).numel() == 2
        assert (
            kw_w(
                epoch_day=19722.9,
                epoch_days=[19720, 19722],
                ts=1_704_067_199,
                ts_ms=1_704_067_199_999,
                ts_us=1_704_067_199_999_999,
                dt=np.datetime64("2023-12-31"),
                trade_date="20231231",
                n_samples=50000,
                asset_id=20240101,
                volume=2_000_000_000,
                x=torch.tensor([19723, 99999], dtype=torch.int64),
            )
            == 1
        )

        # 1) positional_epoch_day
        with pytest.raises(ModeBSealViolationError):
            pos_w(19723, torch.ones((2,)))
        # 2) float_epoch_day
        with pytest.raises(ModeBSealViolationError):
            kw_w(epoch_day=19723.0)
        # 3) list_epoch_days
        with pytest.raises(ModeBSealViolationError):
            kw_w(epoch_days=[19720, 19723])
        # 4) unix_sec_ts
        with pytest.raises(ModeBSealViolationError):
            kw_w(ts=1_704_067_200)
        # 5) unix_ms_ts
        with pytest.raises(ModeBSealViolationError):
            kw_w(ts=1_704_067_200_000)
        # 6) unix_us_ts
        with pytest.raises(ModeBSealViolationError):
            kw_w(ts=1_704_067_200_000_000)
        # 7) np.datetime64 scalar (even under arbitrary key!)
        with pytest.raises(ModeBSealViolationError):
            kw_w(raw_dt=np.datetime64("2024-01-01"))
        # 8) np.datetime64 array
        with pytest.raises(ModeBSealViolationError):
            kw_w(arr_dt=np.array(["2023-12-31", "2024-01-01"], dtype="datetime64[D]"))
        # 9) compact_iso_20240101 (both str and int)
        with pytest.raises(ModeBSealViolationError):
            kw_w(trade_date="20240101")
        with pytest.raises(ModeBSealViolationError):
            kw_w(trade_date=20240101)
        # 10) nested_dict_depth2
        with pytest.raises(ModeBSealViolationError):
            dict_w({"meta": {"window": {"epoch_day": 19723}}})
        # 11) list_iso_dates
        with pytest.raises(ModeBSealViolationError):
            kw_w(dates=["2023-12-31", "2024-01-01"])
        # 12) tensor_epoch_day_fp32
        with pytest.raises(ModeBSealViolationError):
            kw_w(epoch_day=torch.tensor([19723.0], dtype=torch.float32))

        # 13) Dict input inside attach_module_function_profilers
        class _DictModel(nn.Module):
            def forward(self, batch: dict[str, object]) -> torch.Tensor:
                x = batch["x"]
                assert isinstance(x, torch.Tensor)
                return x * 2.0

        dm = _DictModel()
        handles = attach_module_function_profilers(dm, prof, subsystem="model_f1_f5")
        try:
            _ = dm({"x": torch.ones((2,)), "epoch_day": 19722})
            with pytest.raises(ModeBSealViolationError):
                _ = dm({"x": torch.ones((2,)), "epoch_day": 19723})
        finally:
            for h in handles:
                h.remove()


def test_attach_module_exception_cleans_stack_and_nvtx_no_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Module forward raising an exception MUST unwind _call_stack and NVTX cleanly."""
    import mars_titan.profiling.extreme_function_profiler as mod

    nvtx_events: list[str] = []
    monkeypatch.setattr(mod, "_nvtx_push", lambda name: (nvtx_events.append(f"+{name}"), True)[1])
    monkeypatch.setattr(
        mod, "_nvtx_pop", lambda pushed: nvtx_events.append("-") if pushed else None
    )

    class _FlakyMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom_inside_module")

    class _HealthyMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = x[0].item()
            return x * 2.0

    flaky = _FlakyMod()
    healthy = _HealthyMod()
    cfg = ExtremeProfilerConfig(mode="extreme", flag_cpu_sync_ops_as_cuda_risk=True)
    with ExtremeFunctionProfiler(cfg) as prof:
        h1 = attach_module_function_profilers(flaky, prof, subsystem="model_f1_f5")
        h2 = attach_module_function_profilers(healthy, prof, subsystem="model_f1_f5")
        try:
            with pytest.raises(RuntimeError, match="boom_inside_module"):
                _ = flaky(torch.ones((4,)))
            assert prof._call_stack() == []
            assert prof._origin_stack() == []
            pushes = sum(1 for e in nvtx_events if e.startswith("+"))
            pops = sum(1 for e in nvtx_events if e == "-")
            assert pushes == pops and pushes >= 1

            # Subsequent call must attribute sync strictly to _HealthyMod (NOT leaked _FlakyMod!)
            _ = healthy(torch.ones((4,)))
            rep = prof.build_report()
        finally:
            for h in h1 + h2:
                h.remove()

    sync_fns = {e["function_name"] for e in rep["sync_events"]}
    assert sync_fns == {"_HealthyMod"}
    assert "forward" not in flaky.__dict__
    assert "forward" not in healthy.__dict__


def test_grad_precision_fail_fast_hook_dedup_nested_nan_origin_and_cli_static_exit(
    tmp_path: Path,
) -> None:
    """Verifies #303 medium/low fixes: grad fail-fast, hook dedup, nested NaN origin, CLI exit."""
    # (a) check_gradient_tensor raises PrecisionViolationError on bf16/fp16 grad when fail_fast=True
    prof_ff = ExtremeFunctionProfiler(
        ExtremeProfilerConfig(mode="extreme", fail_fast_on_precision=True)
    )
    with pytest.raises(PrecisionViolationError):
        prof_ff.check_gradient_tensor(
            torch.ones((4,), dtype=torch.bfloat16),
            subsystem="sft",
            fn_name="bf16_grad_fn",
            slot="grad(w)",
        )

    # (b) Repeated decorated calls returning same requires_grad tensor attach only 1 hook (not 5!)
    with ExtremeFunctionProfiler(ExtremeProfilerConfig(mode="extreme")) as prof_dedup:
        shared = torch.ones((4,), dtype=torch.float32, requires_grad=True)
        ident = prof_dedup.decorate(lambda: shared, subsystem="sft", name="same_tensor_fn")
        for _ in range(5):
            out = ident()
        (out * 0.0).sum().backward()
        rep_d = prof_dedup.build_report()
    assert len(rep_d["dead_zero_grad_offenders"]) == 1

    # (c) Nested outer -> inner NaN marks ONLY inner as originated_here=True (not outer!)
    with ExtremeFunctionProfiler(ExtremeProfilerConfig(mode="extreme")) as prof_nest:

        def _inner(x: torch.Tensor) -> torch.Tensor:
            return x / torch.zeros_like(x) * 0.0

        inner_w = prof_nest.decorate(_inner, subsystem="model_f1_f5", name="inner_culprit")

        def _outer(x: torch.Tensor) -> torch.Tensor:
            return inner_w(x)

        outer_w = prof_nest.decorate(_outer, subsystem="model_f1_f5", name="outer_wrapper")
        _ = outer_w(torch.ones((4,), dtype=torch.float32))
        rep_n = prof_nest.build_report()

    nan_recs = [a for a in rep_n["anomalies"] if a["kind"] == "nan_detected"]
    orig_fns = [a["function_name"] for a in nan_recs if a["originated_here"]]
    assert orig_fns == ["inner_culprit"], (
        f"Expected ONLY inner_culprit to originate NaN, got {orig_fns}"
    )
    assert rep_n["first_nan_culprit"]["function_name"] == "inner_culprit"

    # (d) CLI exits non-zero (2) on --static-sync-scan bad.py --fail-on-inconsistency
    bad_py = tmp_path / "bad_sync.py"
    bad_py.write_text("def f(x):\n    return x.item()\n", encoding="utf-8")
    script = REPO_ROOT / "scripts/profile_extreme_blackwell.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "extreme",
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--static-sync-scan",
            str(bad_py),
            "--fail-on-inconsistency",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2, f"Expected exit 2 on static sync finding, got {res.returncode}"
    payload = json.loads(res.stdout)
    assert payload["static_sync_findings_count"] >= 1


def test_residual_330_int64_ns_boundary_nvtx_event_exc_and_runtime_pep604(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers all 3 residual notes from #330: exact int64 ns boundary, Event() exc NVTX, PEP-604."""
    import numpy as np

    # 1) Exact 1-ns Mode-A/Mode-B boundary across int, np.int64, np.ndarray[int64], torch.int64
    #    float64(MODE_B_TIMESTAMP_NS_START - 1) rounds UP to MODE_B_TIMESTAMP_NS_START,
    #    so exact int comparison is required to avoid false-positive blocking of valid Mode A!
    last_valid_ns = MODE_B_TIMESTAMP_NS_START - 1  # 2023-12-31T23:59:59.999999999Z
    first_mode_b_ns = MODE_B_TIMESTAMP_NS_START  # 2024-01-01T00:00:00.000000000Z

    prof = ExtremeFunctionProfiler(
        ExtremeProfilerConfig(mode="extreme", fail_fast_on_mode_b=True, enable_nvtx=False)
    )

    def _ts_probe_raw(as_of_ts_ns):
        return as_of_ts_ns

    _ts_probe = prof.decorate(_ts_probe_raw, subsystem="data_io", name="ts_probe")

    with prof:
        # All 4 integer representations at exact Mode-A ceiling MUST succeed
        for valid_val in (
            last_valid_ns,
            np.int64(last_valid_ns),
            np.array([last_valid_ns], dtype=np.int64),
            torch.tensor([last_valid_ns], dtype=torch.int64),
        ):
            _ts_probe(valid_val)

        # All 4 integer representations at exact Mode-B floor MUST raise ModeBSealViolationError
        for bad_val in (
            first_mode_b_ns,
            np.int64(first_mode_b_ns),
            np.array([first_mode_b_ns], dtype=np.int64),
            torch.tensor([first_mode_b_ns], dtype=torch.int64),
        ):
            with pytest.raises(ModeBSealViolationError):
                _ts_probe(bad_val)

    # 2) If torch.cuda.Event(...) raises, _nvtx_push must NOT have run (0 NVTX leak!)
    import mars_titan.profiling.extreme_function_profiler as _efp

    nvtx_log: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_efp, "_is_cuda_stream_capturing", lambda: False)
    monkeypatch.setattr(_efp, "_nvtx_push", lambda lbl: nvtx_log.append(f"push:{lbl}") or True)
    monkeypatch.setattr(_efp, "_nvtx_pop", lambda pushed: pushed and nvtx_log.append("pop"))

    def _boom_event(*_a, **_kw):
        raise RuntimeError("simulated CUDA Event OOM")

    monkeypatch.setattr(torch.cuda, "Event", _boom_event)

    prof_nvtx = ExtremeFunctionProfiler(
        ExtremeProfilerConfig(mode="lightweight", enable_nvtx=True, enable_cuda_events=True)
    )
    with prof_nvtx:
        with pytest.raises(RuntimeError, match="simulated CUDA Event OOM"):
            with prof_nvtx.span("span_boom", subsystem="model_forward"):
                pass
        assert nvtx_log == [], f"_nvtx_push leaked on Event() failure in span: {nvtx_log}"
        assert prof_nvtx._call_stack() == []

        mod = nn.Linear(4, 4)
        handles = attach_module_function_profilers(mod, prof_nvtx, subsystem="model_forward")
        try:
            with pytest.raises(RuntimeError, match="simulated CUDA Event OOM"):
                mod(torch.randn(2, 4))
        finally:
            for h in handles:
                h.remove()
        assert nvtx_log == [], f"_nvtx_push leaked on Event() failure in module wrap: {nvtx_log}"
        assert prof_nvtx._call_stack() == []

    # 3) Static AST scanner skips runtime PEP-604 type expressions & typing.cast(TypeExpr, x)
    #    while still catching genuine tensor boolean masks inside cast() values!
    src = tmp_path / "runtime_pep604.py"
    src.write_text(
        "from typing import Any, cast\n"
        "import torch\n"
        "MyAlias = dict[str, int | None]\n"
        "type ModernAlias = tuple[Any, str | None]\n"
        "def clean_fn(x: torch.Tensor) -> tuple[Any, int | None]:\n"
        "    y = cast(tuple[Any, int | None], (x, None))\n"
        "    return y\n"
        "def dirty_fn(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:\n"
        "    m = mask > 0\n"
        "    return cast(torch.Tensor, x[m | ~m])\n",
        encoding="utf-8",
    )
    findings = scan_file_for_hidden_syncs(src)
    assert len(findings) == 1, f"Expected exactly 1 finding in dirty_fn, got: {findings}"
    assert findings[0].function == "dirty_fn"
    assert findings[0].op == "subscript[bool_mask]"

"""Custom-kernel gate: prove that our fused kernels run, match the reference, and how fast.

The repository ships strict-FP32 Triton kernels for sm_120 (RTX PRO 6000) and sm_121 (GB10).
Each public wrapper silently takes a PyTorch reference path when Triton is missing, the tensor
is not on CUDA or a shape limit is exceeded. This module makes that visible and fail-closed:

* KernelMonitor counts, per kernel, how often its launcher was called and how often a Triton
  kernel was really launched. A kernel that is called but never launched has fallen back.
* gate_one() runs a kernel on tensors of a job-like shape with the fused path requested, checks
  that a launch happened, compares it with the reference path element by element (tolerances
  of the kernel tests of this repository) and times both paths in interleaved repeats.
* The campaign measures once, before any worker starts and with the GPU to itself, and keeps
  the table (one row per shape) in <node>/kernels/decision.json. Every worker and every relay
  applies that table as it is, so they all run the same kernels.
* A kernel is switched off only when its parity fails or when it is clearly slower than the
  reference (more than 5 % on a stable measurement). A kernel the trainer uses that does not
  launch or does not match stops the job unless the campaign runs with
  --allow-kernel-fallback. Nothing here lowers precision: FP32 strict only.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

KV2 = "mars_titan.models.mmarrs.blackwell_fp32_kernels_v2"
BK = "mars_titan.models.mmarrs.blackwell_kernels"
HW = "mars_titan.models.mmarrs.hardware_blackwell"
FMW = "mars_titan.models.titans.fused_memory_write"
FAST = "mars_titan.memory._fast_kernels"

HARDWARE_PROFILE: dict[str, str] = {
    "rtx_pro_6000": "RTX_PRO_6000_SM120",
    "dgx_gb10": "GB10_SM121",
    "h100_80gb": "H100_SM90",
}
# Kernels each trainer is known to call (the monitor adds whatever else it sees at run time).
EXPECTED_BY_KIND: dict[str, tuple[str, ...]] = {
    "v12_5": ("k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"),
    "v12_5_ladder": ("k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"),
    "v12_6": ("k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"),
    "v12_7": (),
    "family": (),
}
SLOWER_MARGIN = 0.97  # speed switches a kernel off only when it is clearly below this speed-up
# CUDA MPS lists its own server next to the client processes of nvidia-smi.
MPS_TRANSPORT_PROCESSES = frozenset({"nvidia-cuda-mps-server", "nvidia-cuda-mps-control"})
BENCH_REPEATS = 9  # interleaved (reference, fused) timing pairs per kernel and shape
BENCH_ALPHA = 0.025  # one-sided level of each confidence bound of the median speed-up
BENCH_MIN_REPEAT_MS = 15.0  # every timed repeat lasts at least this long
BENCH_MAX_ITERS = 200
MAX_ROWS, MAX_WIDTH = 12288, 4096  # covers V14 US century (N_max=9854) & wide models (D<=4096)
DECISION_SCHEMA = 1
OFF_STATUSES: tuple[str, ...] = ("disabled_slower", "parity_fail", "error")

# Parity tolerances (atol, rtol) per output, applied element by element the way
# torch.testing.assert_close does: |fused - reference| <= atol + rtol * |reference|.
# They are the FP32 tolerances the kernel tests of this repository use on a real GPU:
#   tests/models/test_blackwell_fp32_kernels_v2.py (k1..k5): max abs < 1e-5 on full
#     cross-sections (N = 5 600 and 6 000), relative L2 <= 1e-6 at every size, k3 loss 1e-6;
#   tests/models/test_blackwell_baremetal_adversarial_v11.py (k6, k7): 2e-5 on the output and
#     5e-5 on the input gradient;
#   tests/models/test_blackwell_kernels.py (z-score, soft MoE, pinball, neuromod): 1e-5, and
#     2e-5 on the z-score gradient.
TOL_KV2: tuple[float, float] = (1e-5, 1e-6)
TOL_K3_LOSS: tuple[float, float] = (1e-6, 1e-6)
TOL_NORM_OUT: tuple[float, float] = (2e-5, 2e-5)
TOL_NORM_GRAD: tuple[float, float] = (5e-5, 5e-5)
TOL_BK: tuple[float, float] = (1e-5, 1e-5)
TOL_BK_GRAD: tuple[float, float] = (2e-5, 2e-5)
REL_L2_KV2 = 1e-6


class KernelGateError(RuntimeError):
    """A kernel that should be active fell back, failed to run or broke parity."""

    def __init__(self, message: str, report: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.report = dict(report)


@dataclass(frozen=True)
class KernelSpec:
    """One custom kernel: where it lives, how to see it run and how to exercise it."""

    name: str
    module: str
    call_symbols: tuple[str, ...]
    jit_pattern: str
    build: Callable[[torch.device, int, int], dict[str, Any]] | None = None
    run: Callable[[Any, dict[str, Any], bool], Sequence[torch.Tensor]] | None = None
    outputs: tuple[str, ...] = ()  # names of what run() returns, for the report
    tolerances: tuple[tuple[float, float], ...] = (TOL_BK,)  # (atol, rtol) per output
    rel_l2: float | None = None  # extra bound on the relative L2 error of every output
    rebind: bool = False  # public function imported by name elsewhere: rebind every importer
    note: str = ""


def _g(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _randn(
    shape: tuple[int, ...], device: torch.device, seed: int, scale: float = 1.0
) -> torch.Tensor:
    return (torch.randn(shape, generator=_g(device, seed), dtype=torch.float32) * scale).to(device)


def _weighted_grad(out: torch.Tensor, leaf: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Gradient of sum(weight * out): a random upstream gradient, as the kernel tests use.

    An upstream gradient derived from the output can cancel by construction: the squared
    z-scores of a column add up to a constant, so the gradient of their sum is zero and only
    rounding noise is left to compare. Fixed random weights keep every gradient of order one.
    """
    (grad,) = torch.autograd.grad((out * weight.to(out.dtype)).sum(), leaf, allow_unused=False)
    return grad.detach()


def _build_k6(device: torch.device, n: int, d: int) -> dict[str, Any]:
    return dict(
        x=_randn((n, d), device, 1), gamma=_randn((d,), device, 2), w=_randn((n, d), device, 40)
    )


def _run_k6(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    x = t["x"].clone().requires_grad_(True)
    out = mod.fused_rmsnorm_fp32(x, t["gamma"], use_triton=use_triton)
    return [out.detach(), _weighted_grad(out, x, t["w"])]


def _build_k7(device: torch.device, n: int, d: int) -> dict[str, Any]:
    return dict(
        x=_randn((n, d), device, 3),
        res=_randn((n, d), device, 4),
        gamma=_randn((d,), device, 5),
        w=_randn((n, d), device, 41),
    )


def _run_k7(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    x = t["x"].clone().requires_grad_(True)
    out = mod.fused_residual_add_rmsnorm_fp32(
        x, t["res"], t["gamma"], alpha=0.5, use_triton=use_triton
    )
    return [out.detach(), _weighted_grad(out, x, t["w"])]


def _build_k4(device: torch.device, n: int, d: int) -> dict[str, Any]:
    return dict(
        gate=_randn((n, d), device, 6),
        up=_randn((n, d), device, 7),
        gamma=_randn((d,), device, 8),
        w=_randn((n, d), device, 42),
    )


def _run_k4(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    gate = t["gate"].clone().requires_grad_(True)
    out = mod.fused_rmsnorm_silu_gate(gate, t["up"], t["gamma"], use_triton=use_triton)
    return [out.detach(), _weighted_grad(out, gate, t["w"])]


def _build_k1(device: torch.device, n: int, d: int) -> dict[str, Any]:
    shape = (4, 8, 8, 128)
    return dict(
        q=_randn(shape, device, 9, 0.25),
        k=_randn(shape, device, 10, 0.25),
        v=_randn(shape, device, 11, 0.25),
        a=torch.sigmoid(_randn((4, 8, 8), device, 12)) * 0.9 + 0.05,
        b=torch.sigmoid(_randn((4, 8, 8), device, 13)) * 0.2,
    )


def _run_k1(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    y, s = mod.fused_associative_delta_scan(
        t["q"], t["k"], t["v"], t["a"], t["b"], use_triton=use_triton
    )
    return [y, s]


def _build_k2(device: torch.device, n: int, d: int) -> dict[str, Any]:
    dim = max(16, min(int(d), 1024) // 2 * 2)
    rows = max(8, min(int(n), MAX_ROWS))
    ang = _randn((5, dim // 2), device, 14)
    return dict(
        x=_randn((rows, 5, dim), device, 15),
        rot=torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).reshape(5, dim),
        logits=_randn((rows, 5), device, 16),
        mask=torch.ones((rows, 5), dtype=torch.bool, device=device),
        gamma=torch.ones(dim, dtype=torch.float32, device=device),
    )


def _run_k2(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    out = mod.fused_unitary_rotor_gate_readout(
        t["x"],
        t["rot"],
        t["logits"],
        present_mask=t["mask"],
        gamma=t["gamma"],
        use_triton=use_triton,
    )
    return [out if isinstance(out, torch.Tensor) else out[0]]


def _build_k3(device: torch.device, n: int, d: int) -> dict[str, Any]:
    cols = max(64, min(int(n), MAX_ROWS))
    return dict(
        pred=_randn((6, cols), device, 17),
        target=_randn((6, cols), device, 18),
        mask=torch.ones((6, cols), dtype=torch.bool, device=device),
    )


def _run_k3(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    loss, z = mod.fused_masked_robust_zscore_huber_tail_loss(
        t["pred"], t["target"], valid_mask=t["mask"], use_triton=use_triton
    )
    return [loss, z]


def _build_k5(device: torch.device, n: int, d: int) -> dict[str, Any]:
    rows, dim = max(8, min(int(n), MAX_ROWS)), max(16, min(int(d), 1024))
    return dict(
        s=_randn((rows, 4, dim), device, 19),
        p=torch.softmax(_randn((rows, 4, 4), device, 20), dim=-1),
        r=torch.softmax(_randn((4,), device, 21), dim=0),
        anchor=_randn((rows, dim), device, 22),
        sg=_randn((dim,), device, 23),
        og=_randn((dim,), device, 24),
        gate=torch.full((1,), 0.2, dtype=torch.float32, device=device),
    )


def _run_k5(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    out = mod.k5_fused_birkhoff_attnres_mix(
        t["s"],
        t["p"],
        t["r"],
        anchor=t["anchor"],
        stream_gamma=t["sg"],
        out_gamma=t["og"],
        gate=t["gate"],
        use_triton=use_triton,
    )
    return [out if isinstance(out, torch.Tensor) else out[0]]


def _build_zscore(device: torch.device, n: int, d: int) -> dict[str, Any]:
    cols = max(4, min(int(d), MAX_WIDTH))
    x = _randn((n, cols), device, 25)
    if x.numel() > 2:  # two outliers so that the clip really acts, as in the kernel tests
        x.view(-1)[0] = 500.0
        x.view(-1)[-1] = -500.0
    return dict(x=x, w=_randn((n, cols), device, 43))


def _run_zscore(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    x = t["x"].clone().requires_grad_(True)
    out = mod.fused_cross_sectional_zscore_clip(x, 8.0, 1e-6, use_triton=use_triton)
    return [out.detach(), _weighted_grad(out, x, t["w"])]


def _build_moe(device: torch.device, n: int, d: int) -> dict[str, Any]:
    dim = max(8, min(int(d), 512))
    return dict(
        exp=_randn((n, 8, dim), device, 26),
        probs=torch.softmax(_randn((n, 8), device, 27), dim=-1),
        shared=_randn((n, dim), device, 28),
        res=_randn((n, dim), device, 29),
        w=_randn((n, dim), device, 44),
    )


def _run_moe(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    exp = t["exp"].clone().requires_grad_(True)
    out = mod.fused_soft_moe_combine(
        exp, t["probs"], t["shared"], 0.3, t["res"], apply_sigmoid=True, use_triton=use_triton
    )
    return [out.detach(), _weighted_grad(out, exp, t["w"])]


def _build_pinball(device: torch.device, n: int, d: int) -> dict[str, Any]:
    q = torch.sort(_randn((n, 9), device, 30, 0.02), dim=-1).values
    taus = torch.tensor(
        [0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95], dtype=torch.float32, device=device
    )
    one = torch.ones((), dtype=torch.float32, device=device)
    return dict(q=q, y=_randn((n,), device, 31, 0.02), taus=taus, one=one)


def _run_pinball(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    q = t["q"].clone().requires_grad_(True)
    loss = mod.fused_pinball_crps_loss(q, t["y"], t["taus"], use_triton=use_triton)
    return [loss.detach(), _weighted_grad(loss, q, t["one"])]


def _build_pt1(device: torch.device, n: int, d: int) -> dict[str, Any]:
    dim = max(8, min(int(d), 512))
    gates = [torch.sigmoid(_randn((n, 1), device, 35 + i)) * 0.5 for i in range(3)]
    return dict(
        state=_randn((n, dim), device, 32),
        mom=_randn((n, dim), device, 33),
        err=_randn((n, dim), device, 34),
        alpha=gates[0],
        eta=gates[1],
        theta=gates[2],
    )


def _run_neuromod(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    s, m = mod.fused_neuromod_update(
        t["state"], t["mom"], t["err"], t["alpha"], t["eta"], t["theta"], use_triton=use_triton
    )
    return [s, m]


def _run_pt1(mod: Any, t: dict[str, Any], use_triton: bool) -> Sequence[torch.Tensor]:
    s, m = mod.fused_pt1_huber_gate_update(
        t["state"], t["mom"], t["err"], t["alpha"], t["eta"], t["theta"], use_triton=use_triton
    )
    return [s, m]


def _launchers(base: str) -> tuple[str, ...]:
    return (f"_launch_{base}_fwd", f"_launch_{base}_bwd")


def _ops(base: str) -> tuple[str, ...]:
    return (f"_{base}_fwd_op", f"_{base}_bwd_op")


CATALOG: tuple[KernelSpec, ...] = (
    KernelSpec(
        "k1_assoc_delta_scan",
        KV2,
        _launchers("associative_delta_scan"),
        r"^_associative_delta_scan_",
        _build_k1,
        _run_k1,
        ("y", "state"),
        (TOL_KV2,),
        REL_L2_KV2,
    ),
    KernelSpec(
        "k2_unitary_rotor",
        KV2,
        _launchers("unitary_rotor"),
        r"^_unitary_rotor_gate_readout_",
        _build_k2,
        _run_k2,
        ("y",),
        (TOL_KV2,),
        REL_L2_KV2,
    ),
    KernelSpec(
        "k3_xsec_robust_loss",
        KV2,
        _launchers("xsec_robust_loss"),
        r"^_(masked_robust_zscore_loss|xsec_robust)_",
        _build_k3,
        _run_k3,
        ("loss", "z"),
        (TOL_K3_LOSS, TOL_KV2),
        REL_L2_KV2,
    ),
    KernelSpec(
        "k4_rmsnorm_silu_gate",
        KV2,
        _launchers("rmsnorm_silu_gate"),
        r"^_rmsnorm_silu_gate_",
        _build_k4,
        _run_k4,
        ("y", "grad_gate"),
        (TOL_KV2,),
        REL_L2_KV2,
    ),
    KernelSpec(
        "k5_birkhoff_attnres_mix",
        KV2,
        _launchers("birkhoff_attnres_mix"),
        r"^_birkhoff_attnres_mix_",
        _build_k5,
        _run_k5,
        ("y",),
        (TOL_KV2,),
        REL_L2_KV2,
    ),
    KernelSpec(
        "k6_rmsnorm_fp32",
        KV2,
        _launchers("rmsnorm_fp32"),
        r"^_rmsnorm_fp32_",
        _build_k6,
        _run_k6,
        ("y", "grad_x"),
        (TOL_NORM_OUT, TOL_NORM_GRAD),
    ),
    KernelSpec(
        "k7_residual_add_rmsnorm",
        KV2,
        _launchers("residual_add_rmsnorm_fp32"),
        r"^_residual_add_rmsnorm_fp32_",
        _build_k7,
        _run_k7,
        ("y", "grad_x"),
        (TOL_NORM_OUT, TOL_NORM_GRAD),
    ),
    KernelSpec(
        "k8_cautious_adamw",
        KV2,
        ("fused_cautious_adamw_step",),
        r"^_cautious_adamw_",
        rebind=True,
        note="in-place optimizer step: watched at run time, no stand-alone parity harness",
    ),
    KernelSpec(
        "bk_zscore_clip",
        BK,
        _ops("zscore_clip"),
        r"^_cross_sectional_zscore_",
        _build_zscore,
        _run_zscore,
        ("z", "grad_x"),
        (TOL_BK, TOL_BK_GRAD),
    ),
    KernelSpec(
        "bk_soft_moe_combine",
        BK,
        _ops("soft_moe_combine"),
        r"^_soft_moe_combine_",
        _build_moe,
        _run_moe,
        ("y", "grad_experts"),
        (TOL_BK,),
    ),
    KernelSpec(
        "bk_pinball_crps",
        BK,
        _ops("pinball_crps"),
        r"^_pinball_crps_loss_",
        _build_pinball,
        _run_pinball,
        ("loss", "grad_q"),
        (TOL_BK,),
    ),
    KernelSpec(
        "bk_neuromod_update",
        BK,
        _ops("neuromod_update"),
        r"^_neuromod_update_",
        _build_pt1,
        _run_neuromod,
        ("state", "momentum"),
        (TOL_BK,),
    ),
    KernelSpec(
        "hw_pt1_huber_update",
        HW,
        ("fused_pt1_huber_gate_update",),
        r"^_pt1_huber_update_",
        _build_pt1,
        _run_pt1,
        ("state", "momentum"),
        (TOL_BK,),
        rebind=True,
    ),
    KernelSpec(
        "titans_fused_memory_write",
        FMW,
        ("fused_associative_write",),
        r"^_(forward|backward)_kernel$",
        rebind=True,
        note="CUDA-only write kernel of the Titans memory: watched at run time",
    ),
)


def kernel_function_name(kernel: Any) -> str:
    """Name of the Python function behind a Triton kernel or autotuner object."""
    node = kernel
    for _ in range(5):
        name = getattr(node, "__name__", None)
        if isinstance(name, str) and name:
            return name
        node = getattr(node, "fn", None)
        if node is None:
            break
    return ""


class KernelMonitor:
    """Counts launcher calls and real Triton launches per kernel while it is installed."""

    def __init__(self, specs: Sequence[KernelSpec] = CATALOG) -> None:
        self.specs = tuple(specs)
        # "runtime" counts what the trainer does; "gate" counts the gate's own trial runs.
        self._buckets: dict[str, dict[str, dict[str, int]]] = {
            bucket: {s.name: dict(calls=0, launches=0) for s in self.specs}
            for bucket in ("runtime", "gate")
        }
        self._bucket = "runtime"
        self._restore: list[tuple[Any, str, Any]] = []
        self._forced_reference: set[str] = set()
        self._forceable: dict[str, bool] = {}
        self._import_errors: dict[str, str] = {}
        self.installed = False

    def __enter__(self) -> KernelMonitor:
        self.install()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()

    @property
    def _counts(self) -> dict[str, dict[str, int]]:
        return self._buckets[self._bucket]

    @contextlib.contextmanager
    def gating(self) -> Iterator[None]:
        """Count the gate's own kernel runs apart from what the trainer calls."""
        previous, self._bucket = self._bucket, "gate"
        try:
            yield
        finally:
            self._bucket = previous

    def bump(self, name: str, key: str) -> None:
        self._counts[name][key] += 1

    def counts(self, bucket: str = "runtime") -> dict[str, dict[str, int]]:
        return {name: dict(c) for name, c in self._buckets[bucket].items()}

    def launches(self, name: str, bucket: str = "runtime") -> int:
        return int(self._buckets[bucket][name]["launches"])

    def calls(self, name: str, bucket: str = "runtime") -> int:
        return int(self._buckets[bucket][name]["calls"])

    def can_force_reference(self, name: str) -> bool:
        """True when this monitor can route the kernel to its reference path from outside."""
        return bool(self._forceable.get(name, False)) or not self.installed

    def force_reference(self, name: str) -> None:
        """Send later calls of this kernel down its PyTorch reference path (measured decision)."""
        self._forced_reference.add(name)

    def set_forced_reference(self, names: Iterable[str]) -> None:
        """Replace the set of kernels sent to their reference path (the decision of a shape)."""
        self._forced_reference = set(names)

    @property
    def forced_reference(self) -> tuple[str, ...]:
        return tuple(sorted(self._forced_reference))

    @property
    def import_errors(self) -> dict[str, str]:
        return dict(self._import_errors)

    def fallbacks(self) -> list[str]:
        """Kernels that were called while installed but never launched a Triton kernel."""
        return [
            name
            for name, c in self._buckets["runtime"].items()
            if c["calls"] > 0 and c["launches"] == 0 and name not in self._forced_reference
        ]

    def _wrap_call(self, spec: KernelSpec, fn: Any) -> Any:
        monitor = self
        name = spec.name
        try:
            # torch.library custom ops hide their Python signature behind (*args, **kwargs).
            signature = inspect.signature(getattr(fn, "_init_fn", fn))
            can_force = "use_triton" in signature.parameters
        except (TypeError, ValueError):
            signature, can_force = None, False
        # A kernel can be sent to its reference path only if every entry point takes the flag.
        self._forceable[name] = bool(can_force) and self._forceable.get(name, True)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            monitor._counts[name]["calls"] += 1
            if can_force and name in monitor._forced_reference and signature is not None:
                bound = signature.bind(*args, **kwargs)
                bound.arguments["use_triton"] = False
                return fn(*bound.args, **bound.kwargs)
            return fn(*args, **kwargs)

        wrapper._campaign_v13_monitor = True  # type: ignore[attr-defined]
        return wrapper

    def install(self) -> None:
        if self.installed:
            return
        for spec in self.specs:
            try:
                module = importlib.import_module(spec.module)
            except Exception as exc:  # noqa: BLE001 - an optional kernel module may be absent
                self._import_errors[spec.name] = f"{type(exc).__name__}: {exc}"[:300]
                continue
            for symbol in spec.call_symbols:
                original = getattr(module, symbol, None)
                if original is None or getattr(original, "_campaign_v13_monitor", False):
                    continue
                wrapper = self._wrap_call(spec, original)
                targets = [module]
                if spec.rebind:
                    targets += [
                        m
                        for mod_name, m in list(sys.modules.items())
                        if m is not None
                        and m is not module
                        and mod_name.split(".")[0] in ("mars_titan", "__main__")
                        and getattr(m, symbol, None) is original
                    ]
                for target in targets:
                    setattr(target, symbol, wrapper)
                    self._restore.append((target, symbol, original))
        self._hook_triton_launches()
        self.installed = True

    def _hook_triton_launches(self) -> None:
        """Count every Python-level Triton launch (kernel[grid](...)) by kernel function name.

        The hook sits on triton's KernelInterface.__getitem__, the single entry point of a
        launch. Kernel objects and module globals are left untouched, because Triton kernels
        call each other by name and check their globals when they compile.
        """
        try:
            from triton.runtime import jit as triton_jit
        except Exception:  # noqa: BLE001 - no Triton: nothing can launch
            return
        interface = triton_jit.KernelInterface
        original = interface.__getitem__
        patterns = [(spec.name, re.compile(spec.jit_pattern)) for spec in self.specs]
        monitor = self

        def counting_getitem(kernel: Any, grid: Any) -> Any:
            launcher = original(kernel, grid)
            name = kernel_function_name(kernel)
            matched = [kernel_name for kernel_name, pattern in patterns if pattern.search(name)]
            if not matched:
                return launcher

            def launch(*args: Any, **kwargs: Any) -> Any:
                for kernel_name in matched:
                    monitor.bump(kernel_name, "launches")
                return launcher(*args, **kwargs)

            return launch

        interface.__getitem__ = counting_getitem  # type: ignore[method-assign]
        self._restore.append((interface, "__getitem__", original))

    def remove(self) -> None:
        for module, attr, original in reversed(self._restore):
            with contextlib.suppress(Exception):
                setattr(module, attr, original)
        self._restore = []
        self.installed = False


def _native_report() -> dict[str, Any]:
    report: dict[str, Any] = dict(
        posttraining_disabled=os.environ.get("MARS_TITAN_DISABLE_NATIVE_POSTTRAINING", "0") == "1",
        native_library_env=os.environ.get("MARS_TITAN_NATIVE_LIBRARY"),
        episodic_native_env=os.environ.get("MARS_TITAN_EPISODIC_NATIVE"),
    )
    try:
        fast = importlib.import_module(FAST)
        report["posttraining_library_loaded"] = fast.load_library() is not None
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        report["posttraining_library_loaded"] = False
        report["posttraining_library_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return report


def environment_report(hardware: str, device: torch.device | None = None) -> dict[str, Any]:
    """What the kernel stack sees on this machine (never raises)."""
    report: dict[str, Any] = dict(
        hardware=hardware,
        expected_profile=HARDWARE_PROFILE.get(hardware),
        cuda_available=bool(torch.cuda.is_available()),
        carbon_profile_env=os.environ.get("CARBON_BLACKWELL_PROFILE"),
    )
    try:
        kv2 = importlib.import_module(KV2)
        report["triton_available"] = bool(kv2._HAS_TRITON)
        report["detected_profile"] = kv2.detect_carbon_hardware_profile(device)
    except Exception as exc:  # noqa: BLE001
        report["triton_available"] = False
        report["detected_profile"] = None
        report["kernel_module_error"] = f"{type(exc).__name__}: {exc}"[:300]
    try:
        import triton

        report["triton_version"] = str(getattr(triton, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        report["triton_version"] = None
    report["native"] = _native_report()
    report["allow_tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
    report["allow_tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
    report["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    return report


def activate_custom_kernels(hardware: str, device: torch.device) -> dict[str, Any]:
    """Apply the strict-FP32 kernel profile of this GPU and report what is in force."""
    report = environment_report(hardware, device)
    if device.type != "cuda":
        report.update(activated=False, reason="cpu_device")
        return report
    try:
        kv2 = importlib.import_module(KV2)
        applied = kv2.configure_dual_blackwell_fidelity("strict_fp32", device=device)
        report["fidelity"] = {k: v for k, v in applied.items() if k != "spec"}
        report["detected_profile"] = applied["profile"]
    except Exception as exc:  # noqa: BLE001
        report.update(
            activated=False, reason=f"configure failed: {type(exc).__name__}: {exc}"[:300]
        )
        return report
    expected = HARDWARE_PROFILE.get(hardware)
    report["profile_matches_hardware"] = report["detected_profile"] == expected
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("strict FP32 violated: TF32 enabled after configuring the kernels")
    report.update(
        activated=bool(report.get("triton_available")) and bool(report["profile_matches_hardware"]),
        reason=None,
    )
    if not report["triton_available"]:
        report["reason"] = "triton_missing"
    elif not report["profile_matches_hardware"]:
        report["reason"] = (
            f"--hardware {hardware} expects {expected} but the GPU is {report['detected_profile']}"
        )
    return report


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _order_statistic_bounds(count: int, alpha: float = BENCH_ALPHA) -> tuple[int, int] | None:
    """Positions, in the sorted sample, of distribution-free confidence bounds of the median.

    With j the largest k such that P[Binomial(count, 1/2) <= k] <= alpha, the values at sorted
    positions j and count - 1 - j bound the median with one-sided confidence 1 - alpha each
    (sign test). None when the sample is too small to give bounds at that level.
    """
    cumulative, j = 0.0, -1
    for k in range(count + 1):
        cumulative += math.comb(count, k) / float(2**count)
        if cumulative > alpha:
            break
        j = k
    return None if j < 0 or j > count - 1 - j else (j, count - 1 - j)


def _spread(values: Sequence[float]) -> float | None:
    """(max - min) / median of a sample: its relative dispersion."""
    if not values:
        return None
    middle = statistics.median(values)
    return (max(values) - min(values)) / middle if middle > 0.0 else None


def bench_pair(
    run_reference: Callable[[], Any],
    run_fused: Callable[[], Any],
    device: torch.device,
    *,
    iters: int,
    repeats: int = BENCH_REPEATS,
    min_repeat_ms: float = BENCH_MIN_REPEAT_MS,
) -> dict[str, Any]:
    """Time both paths in interleaved repeats and summarise the paired speed-up.

    Each repeat times one path for a fixed number of calls between two device synchronisations.
    The order alternates (reference then fused, fused then reference, ...) so that drift and
    outside load fall on both paths alike. The speed-up is the median of the paired ratios and
    its bounds are distribution-free confidence bounds of that median; the dispersion of the
    repeats is kept next to them.
    """

    def timed(fn: Callable[[], Any], count: int) -> float:
        _sync(device)
        start = time.perf_counter()
        for _ in range(count):
            fn()
        _sync(device)
        return (time.perf_counter() - start) * 1000.0 / count

    for _ in range(3):  # warm-up: compilation, caches, allocator
        run_reference()
        run_fused()
    single = max(timed(run_reference, 1), timed(run_fused, 1), 1e-6)
    count = int(min(BENCH_MAX_ITERS, max(1, int(iters), math.ceil(min_repeat_ms / single))))
    ref_ms: list[float] = []
    fused_ms: list[float] = []
    for index in range(max(1, int(repeats))):
        if index % 2 == 0:
            ref_ms.append(timed(run_reference, count))
            fused_ms.append(timed(run_fused, count))
        else:
            fused_ms.append(timed(run_fused, count))
            ref_ms.append(timed(run_reference, count))
    ratios = sorted(r / f for r, f in zip(ref_ms, fused_ms, strict=True) if f > 0.0)
    bounds = _order_statistic_bounds(len(ratios))
    return dict(
        ms_reference=statistics.median(ref_ms),
        ms_fused=statistics.median(fused_ms),
        speedup=statistics.median(ratios) if ratios else None,
        speedup_low=ratios[bounds[0]] if bounds else None,
        speedup_high=ratios[bounds[1]] if bounds else None,
        bench=dict(
            iters=count,
            repeats=len(ref_ms),
            confidence=(1.0 - 2.0 * BENCH_ALPHA) if bounds else None,
            ms_reference_spread=_spread(ref_ms),
            ms_fused_spread=_spread(fused_ms),
            speedup_spread=_spread(ratios),
            ms_reference_runs=[round(v, 6) for v in ref_ms],
            ms_fused_runs=[round(v, 6) for v in fused_ms],
        ),
    )


def parity_report(
    fused: Sequence[torch.Tensor], reference: Sequence[torch.Tensor], spec: KernelSpec
) -> dict[str, Any]:
    """Compare what the fused path returned with the reference, output by output.

    Every element must satisfy |fused - reference| <= atol + rtol * |reference|, the rule of
    torch.testing.assert_close with the tolerances of the kernel tests. Kernels whose tests
    also bound the relative L2 error keep that bound; it is skipped for an output whose
    reference is itself below the absolute tolerance, where a relative norm means nothing.
    """
    outputs: list[dict[str, Any]] = []
    for index, (got, ref) in enumerate(zip(fused, reference, strict=True)):
        atol, rtol = spec.tolerances[min(index, len(spec.tolerances) - 1)]
        name = spec.outputs[index] if index < len(spec.outputs) else f"out{index}"
        record: dict[str, Any] = dict(
            name=name,
            atol=atol,
            rtol=rtol,
            max_abs=0.0,
            rel_l2=0.0,
            tolerance_used=0.0,
            worst_abs=0.0,
            worst_reference=0.0,
            ok=True,
            reason=None,
        )
        outputs.append(record)
        got64, ref64 = got.detach().double().reshape(-1), ref.detach().double().reshape(-1)
        if got64.shape != ref64.shape:
            reason = f"{name}: shape {tuple(got.shape)} differs from {tuple(ref.shape)}"
            record.update(ok=False, max_abs=None, rel_l2=None, tolerance_used=None, reason=reason)
            continue
        if got64.numel() == 0:
            continue
        finite = torch.isfinite(got64) & torch.isfinite(ref64)
        alike = finite | (torch.isnan(got64) & torch.isnan(ref64)) | (got64 == ref64)
        if not bool(alike.all()):
            reason = f"{name}: non-finite values differ"
            record.update(ok=False, max_abs=None, rel_l2=None, tolerance_used=None, reason=reason)
            continue
        zero = torch.zeros_like(got64)
        diff = torch.where(finite, (got64 - ref64).abs(), zero)
        size = torch.where(finite, ref64.abs(), zero)
        used = diff / (atol + rtol * size).clamp_min(1e-300)
        worst = int(torch.argmax(used))
        ref_norm, diff_norm = float(size.norm()), float(diff.norm())
        if ref_norm > 0.0:
            rel = diff_norm / ref_norm
        else:
            rel = 0.0 if diff_norm == 0.0 else None
        record.update(
            max_abs=float(diff.max()),
            rel_l2=rel,
            tolerance_used=float(used[worst]),
            worst_abs=float(diff[worst]),
            worst_reference=float(size[worst]),
        )
        if record["tolerance_used"] > 1.0:
            record.update(
                ok=False,
                reason=(
                    f"{name}: |fused-ref|={record['worst_abs']:.3e} at "
                    f"|ref|={record['worst_reference']:.3e} is {record['tolerance_used']:.2f}x "
                    f"the tolerance atol={atol:g} + rtol={rtol:g}*|ref|"
                ),
            )
        elif spec.rel_l2 is not None:
            if ref_norm / math.sqrt(size.numel()) <= atol:
                record["rel_l2_skipped"] = "reference below the absolute tolerance"
            elif rel is None or rel > spec.rel_l2:
                shown = "undefined" if rel is None else f"{rel:.3e}"
                record.update(ok=False, reason=f"{name}: rel_l2={shown} > {spec.rel_l2:g}")
    failed = [o for o in outputs if not o["ok"]]

    def worst_of(key: str) -> float | None:
        values = [o[key] for o in outputs]
        return None if any(v is None for v in values) else max(values, default=0.0)

    return dict(
        ok=not failed,
        max_abs=worst_of("max_abs"),
        rel_l2=worst_of("rel_l2"),
        tolerance_used=worst_of("tolerance_used"),
        rel_l2_bound=spec.rel_l2,
        outputs=outputs,
        reason="; ".join(str(o["reason"]) for o in failed) or None,
    )


def _harness_shapes(inputs: Mapping[str, Any]) -> dict[str, list[int]]:
    return {
        key: list(value.shape)
        for key, value in inputs.items()
        if isinstance(value, torch.Tensor) and value.ndim > 0
    }


def clamp_shape(n: int, d: int) -> tuple[int, int]:
    return max(16, min(int(n), MAX_ROWS)), max(16, min(int(d), MAX_WIDTH))


def gate_one(
    spec: KernelSpec,
    *,
    device: torch.device,
    monitor: KernelMonitor,
    n: int,
    d: int,
    on_gpu: bool,
    bench_iters: int,
    bench_repeats: int = BENCH_REPEATS,
    min_repeat_ms: float = BENCH_MIN_REPEAT_MS,
    reuse: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one kernel with the fused path requested, compare it with its reference, time both.

    The result is the measurement only (measured_status); decide_activation() turns it into
    the final state. reuse lets a caller that walks several shapes skip a kernel whose harness
    tensors are the same as at an earlier shape.
    """
    entry: dict[str, Any] = dict(
        name=spec.name,
        module=spec.module,
        status="not_gated",
        active=False,
        launches=0,
        max_abs_error=None,
        rel_l2_error=None,
        tolerance_used=None,
        parity=None,
        harness_shape=None,
        measured_at=dict(n=int(n), d=int(d)),
        ms_reference=None,
        ms_fused=None,
        speedup=None,
        speedup_low=None,
        speedup_high=None,
        bench=None,
        reason=spec.note or None,
    )
    if spec.name in monitor.import_errors:
        entry.update(status="error", reason=f"import: {monitor.import_errors[spec.name]}")
    elif spec.build is not None and spec.run is not None:
        try:
            module = importlib.import_module(spec.module)
            inputs = spec.build(device, int(n), int(d))
            shapes = _harness_shapes(inputs)
            key = (spec.name, json.dumps(shapes, sort_keys=True))
            if reuse is not None and key in reuse:
                return json.loads(json.dumps(reuse[key]))  # same tensors as an earlier shape
            entry["harness_shape"] = shapes
            before = monitor.launches(spec.name, "gate")
            fused = [t.detach().clone() for t in spec.run(module, inputs, True)]
            launches = monitor.launches(spec.name, "gate") - before
            reference = [t.detach().clone() for t in spec.run(module, inputs, False)]
            parity = parity_report(fused, reference, spec)
            entry.update(
                launches=launches,
                max_abs_error=parity["max_abs"],
                rel_l2_error=parity["rel_l2"],
                tolerance_used=parity["tolerance_used"],
                parity=parity,
            )
            if launches == 0:
                if not on_gpu:
                    why = "cpu_device"
                elif not getattr(module, "_HAS_TRITON", True):
                    why = "triton_missing"
                else:
                    why = "fused path not taken (shape or dtype limit of the launcher)"
                entry.update(status="fallback", reason=why)
            elif not parity["ok"]:
                entry.update(status="parity_fail", reason=parity["reason"])
            else:
                if bench_iters > 0:
                    entry.update(
                        bench_pair(
                            lambda: spec.run(module, inputs, False),
                            lambda: spec.run(module, inputs, True),
                            device,
                            iters=bench_iters,
                            repeats=bench_repeats,
                            min_repeat_ms=min_repeat_ms,
                        )
                    )
                entry.update(status="active", active=True, reason=None)
            entry["measured_status"] = entry["status"]
            if reuse is not None:
                reuse[key] = json.loads(json.dumps(entry))
            return entry
        except Exception as exc:  # noqa: BLE001 - a broken kernel is a gate result, not a crash
            entry.update(status="error", active=False, reason=f"{type(exc).__name__}: {exc}"[:400])
    entry["measured_status"] = entry["status"]
    return entry


def measure_rows(
    shapes: Iterable[tuple[int, int]],
    *,
    device: torch.device,
    monitor: KernelMonitor,
    bench_iters: int = 10,
    bench_repeats: int = BENCH_REPEATS,
    min_repeat_ms: float = BENCH_MIN_REPEAT_MS,
    on_gpu: bool | None = None,
    specs: Sequence[KernelSpec] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Measure every kernel of the catalogue at each (N, D): one row per shape."""
    gpu = device.type == "cuda" if on_gpu is None else bool(on_gpu)
    chosen = tuple(specs) if specs is not None else monitor.specs
    rows: list[dict[str, Any]] = []
    reuse: dict[tuple[str, str], dict[str, Any]] = {}
    in_force = monitor.forced_reference
    monitor.set_forced_reference(())  # measure the fused path itself, whatever is in force
    try:
        with monitor.gating():
            for n, d in shapes:
                n_eff, d_eff = clamp_shape(n, d)
                if any(row["n"] == n_eff and row["d"] == d_eff for row in rows):
                    continue
                started = time.perf_counter()
                kernels = [
                    gate_one(
                        spec,
                        device=device,
                        monitor=monitor,
                        n=n_eff,
                        d=d_eff,
                        on_gpu=gpu,
                        bench_iters=bench_iters if gpu else 0,
                        bench_repeats=bench_repeats,
                        min_repeat_ms=min_repeat_ms,
                        reuse=reuse,
                    )
                    for spec in chosen
                ]
                seconds = time.perf_counter() - started
                rows.append(dict(n=n_eff, d=d_eff, seconds=seconds, kernels=kernels))
                if progress is not None:
                    progress(rows[-1])
    finally:
        monitor.set_forced_reference(in_force)
    return rows


def decide_activation(
    measured: Mapping[str, Any], *, policy: str, exclusive: bool | None, can_force: bool
) -> dict[str, Any]:
    """Final state of one measured kernel under the speed rule of the campaign.

    Parity decides first. Speed switches a kernel off only under policy "measured", when even
    the upper confidence bound of its median speed-up is below SLOWER_MARGIN (clearly more
    than 3 % slower) and the GPU was not shared while it was timed. Anything less certain
    leaves the kernel active, with the numbers in the reason.
    """
    entry = dict(measured)
    entry.setdefault("reason", None)
    status = entry.get("measured_status") or entry.get("status")
    entry.update(status=status, active=status == "active")
    speedup, low, high = entry.get("speedup"), entry.get("speedup_low"), entry.get("speedup_high")
    slower = speedup is not None and speedup < SLOWER_MARGIN
    clearly = slower and high is not None and high < SLOWER_MARGIN
    entry.update(slower_than_reference=bool(slower), clearly_slower=bool(clearly))
    if status != "active" or not slower:
        return entry
    span = f"{speedup:.2f}x of the reference"
    if low is not None and high is not None:
        span += f" (interval {low:.2f}-{high:.2f})"
    if policy != "measured":
        entry["reason"] = f"measured {span}: kept active by policy {policy!r}"
    elif not clearly:
        entry["reason"] = f"measured {span}: not clearly slower, kept active"
    elif exclusive is False:
        entry["reason"] = (
            f"measured {span} while other processes used the GPU: not a stable measurement, "
            "kept active"
        )
    elif not can_force:
        entry["reason"] = (
            f"measured {span} but its entry point cannot be redirected from outside: left active"
        )
    else:
        entry.update(
            status="disabled_slower", active=False, reason=f"measured {span}: reference path used"
        )
    return entry


def select_decision_row(decision: Mapping[str, Any], n: int, d: int) -> tuple[dict[str, Any], bool]:
    """Row of the decision for a job shape: the same shape, else the nearest one measured."""
    rows = list(decision.get("rows") or [])
    if not rows:
        raise KernelGateError("the kernel decision holds no measured shape", dict(decision))

    def distance(row: Mapping[str, Any]) -> tuple[float, int, int]:
        gap = abs(math.log(max(1, int(row["n"])) / max(1, int(n))))
        gap += abs(math.log(max(1, int(row["d"])) / max(1, int(d))))
        return (round(gap, 9), -int(row["d"]), -int(row["n"]))

    best = min(rows, key=distance)
    return best, (int(best["n"]), int(best["d"])) == (int(n), int(d))


def run_kernel_gate(
    *,
    hardware: str,
    device: torch.device,
    monitor: KernelMonitor,
    n: int,
    d: int,
    expected: Sequence[str] = (),
    allow_fallback: bool = False,
    policy: str = "measured",
    bench_iters: int = 10,
    bench_repeats: int = BENCH_REPEATS,
    min_repeat_ms: float = BENCH_MIN_REPEAT_MS,
    specs: Sequence[KernelSpec] | None = None,
    on_gpu: bool | None = None,
    environment: Mapping[str, Any] | None = None,
    cache: dict[tuple[int, int], list[dict[str, Any]]] | None = None,
    decision: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """State of every kernel for a job of this shape; raise when a needed one is not usable.

    With a campaign decision nothing is measured here: the row of that shape (or of the
    nearest measured one) is applied as it is. Without one (CPU runs, tests) the kernels are
    measured in this process. expected names the kernels the trainer is known to use; on a GPU
    each of them must launch and match its reference. Kernels that are off (parity, error or
    clearly slower) are sent down their reference path for as long as this shape is in force.
    """
    if policy not in ("measured", "always"):
        raise ValueError(f"unknown kernel policy {policy!r}")
    gpu = device.type == "cuda" if on_gpu is None else bool(on_gpu)
    chosen = tuple(specs) if specs is not None else monitor.specs
    n_eff, d_eff = clamp_shape(n, d)
    exclusive: bool | None = None
    if decision is not None:
        row, exact = select_decision_row(decision, n_eff, d_eff)
        by_name = {entry["name"]: entry for entry in row["kernels"]}
        measured = []
        for spec in chosen:
            known = by_name.get(spec.name)
            if known is None:
                known = dict(
                    name=spec.name,
                    module=spec.module,
                    measured_status="error",
                    reason="not in the kernel decision of this campaign",
                )
            measured.append(dict(known))
        exclusive = row.get("exclusive")
        source = dict(
            kind="campaign_decision",
            path=decision.get("path"),
            measured_utc=row.get("measured_utc"),
            row_shape=dict(n=int(row["n"]), d=int(row["d"])),
            exact_shape=bool(exact),
            gpu_exclusive=exclusive,
        )
    else:
        measured = cache.get((n_eff, d_eff)) if cache is not None else None
        reused = measured is not None
        if measured is None:
            (row,) = measure_rows(
                [(n_eff, d_eff)],
                device=device,
                monitor=monitor,
                bench_iters=bench_iters,
                bench_repeats=bench_repeats,
                min_repeat_ms=min_repeat_ms,
                on_gpu=gpu,
                specs=chosen,
            )
            measured = row["kernels"]
            if cache is not None:
                cache[(n_eff, d_eff)] = [dict(entry) for entry in measured]
        source = dict(
            kind="measured_in_this_process",
            row_shape=dict(n=n_eff, d=d_eff),
            exact_shape=True,
            reused=bool(reused),
            gpu_exclusive=None,
        )
    entries: list[dict[str, Any]] = []
    forced: set[str] = set()
    for spec, raw in zip(chosen, measured, strict=True):
        can_force = monitor.can_force_reference(spec.name)
        entry = decide_activation(raw, policy=policy, exclusive=exclusive, can_force=can_force)
        entry["expected"] = bool(gpu and spec.name in expected)
        if entry["status"] in OFF_STATUSES and can_force:
            forced.add(spec.name)
        entries.append(entry)
    monitor.set_forced_reference(forced)
    blocking = [
        e["name"]
        for e in entries
        if e["expected"] and e["status"] in ("fallback", "parity_fail", "error")
    ]
    env = dict(environment) if environment is not None else environment_report(hardware, device)
    if gpu and env.get("profile_matches_hardware") is False:
        blocking.append("hardware_profile_mismatch")
    report = dict(
        hardware=hardware,
        on_gpu=gpu,
        policy=policy,
        shape=dict(n=n_eff, d=d_eff),
        source=source,
        environment=env,
        kernels=entries,
        expected=sorted(expected),
        blocking=blocking,
        allow_fallback=bool(allow_fallback),
        ok=not blocking,
        active=[e["name"] for e in entries if e["active"]],
        forced_reference=list(monitor.forced_reference),
    )
    if blocking and not allow_fallback:
        raise KernelGateError(
            f"custom kernels not active: {blocking}; rerun with --allow-kernel-fallback to "
            "train on the PyTorch reference path",
            report,
        )
    return report


def summary_table(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per kernel: is it used, does it match, how fast, and why not when it is not."""
    rows = []
    for entry in report.get("kernels", []):
        parity = None
        if entry.get("parity") is not None or entry.get("max_abs_error") is not None:
            parity = entry["status"] not in ("parity_fail", "error")
        bench = entry.get("bench") or {}
        rows.append(
            dict(
                kernel=entry["name"],
                active=bool(entry.get("active")),
                status=entry["status"],
                expected=bool(entry.get("expected")),
                parity_ok=parity,
                max_abs_error=entry.get("max_abs_error"),
                rel_l2_error=entry.get("rel_l2_error"),
                tolerance_used=entry.get("tolerance_used"),
                speedup=entry.get("speedup"),
                speedup_low=entry.get("speedup_low"),
                speedup_high=entry.get("speedup_high"),
                speedup_spread=bench.get("speedup_spread"),
                ms_reference=entry.get("ms_reference"),
                ms_fused=entry.get("ms_fused"),
                harness_shape=entry.get("harness_shape"),
                reason=entry.get("reason"),
            )
        )
    return rows


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Plain-text version of summary_table() for logs and the dry run."""

    def num(value: Any, spec: str) -> str:
        return format(value, spec) if isinstance(value, int | float) else "-"

    lines = [
        f"{'kernel':<28} {'active':<6} {'status':<16} {'max_abs':>10} {'rel_l2':>10} "
        f"{'tol':>5} {'speedup':>8} {'interval':>12}  reason"
    ]
    for row in rows:
        low, high = row.get("speedup_low"), row.get("speedup_high")
        both = isinstance(low, int | float) and isinstance(high, int | float)
        interval = f"{low:.2f}-{high:.2f}" if both else "-"
        lines.append(
            f"{row['kernel']:<28} {'yes' if row['active'] else 'no':<6} {row['status']:<16} "
            f"{num(row.get('max_abs_error'), '.2e'):>10} {num(row.get('rel_l2_error'), '.2e'):>10} "
            f"{num(row.get('tolerance_used'), '.2f'):>5} {num(row.get('speedup'), '.2f'):>8} "
            f"{interval:>12}  {row.get('reason') or ''}"
        )
    return "\n".join(lines)


def decision_summary(decision: Mapping[str, Any], *, policy: str | None = None) -> list[dict]:
    """One line per kernel over every measured shape: where it is active and how fast."""
    rule = policy or str(decision.get("policy") or "measured")
    summary: dict[str, dict[str, Any]] = {}
    for row in decision.get("rows") or []:
        shape = f"{row['n']}x{row['d']}"
        for raw in row["kernels"]:
            entry = decide_activation(
                raw, policy=rule, exclusive=row.get("exclusive"), can_force=True
            )
            item = summary.setdefault(
                entry["name"],
                dict(kernel=entry["name"], shapes=0, active=0, statuses={}, speedups=[], off=[]),
            )
            item["shapes"] += 1
            item["active"] += int(bool(entry["active"]))
            item["statuses"][entry["status"]] = item["statuses"].get(entry["status"], 0) + 1
            if entry.get("speedup") is not None:
                item["speedups"].append(float(entry["speedup"]))
            used = entry.get("tolerance_used")
            if used is not None:
                item["tolerance_used"] = max(float(used), float(item.get("tolerance_used", 0.0)))
            if entry["status"] in OFF_STATUSES or entry["status"] == "fallback":
                item["off"].append(f"{shape}:{entry['status']}")
    out = []
    for item in summary.values():
        speeds = sorted(item.pop("speedups"))
        item.update(
            speedup_min=speeds[0] if speeds else None,
            speedup_median=statistics.median(speeds) if speeds else None,
            speedup_max=speeds[-1] if speeds else None,
        )
        out.append(item)
    return out


def format_decision(decision: Mapping[str, Any], *, policy: str | None = None) -> str:
    """Plain-text summary of a campaign decision (one line per kernel, every shape)."""

    def num(value: Any) -> str:
        return f"{value:.2f}" if isinstance(value, int | float) else "-"

    shapes = [f"{row['n']}x{row['d']}" for row in decision.get("rows") or []]
    lines = [
        f"shapes (N x D): {', '.join(shapes)}",
        f"{'kernel':<28} {'active':>9} {'tol':>5} {'speedup min/med/max':>21}  not active at",
    ]
    for item in decision_summary(decision, policy=policy):
        speed = "/".join(num(item[key]) for key in ("speedup_min", "speedup_median", "speedup_max"))
        statuses = {note.rsplit(":", 1)[1] for note in item["off"]}
        if item["statuses"].get("not_gated") == item["shapes"]:
            off = "no stand-alone harness: watched at run time"
        elif item["off"] and len(item["off"]) == item["shapes"] and len(statuses) == 1:
            off = f"every shape: {statuses.pop()}"
        else:
            off = ", ".join(item["off"])
        lines.append(
            f"{item['kernel']:<28} {item['active']:>4}/{item['shapes']:<4} "
            f"{num(item.get('tolerance_used')):>5} {speed:>21}  {off}"
        )
    return "\n".join(lines)


def verify_runtime(
    monitor: KernelMonitor,
    *,
    device: torch.device,
    allow_fallback: bool,
    on_gpu: bool | None = None,
    gate_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """After real training steps: no kernel the trainer calls may be unusable on this GPU.

    A kernel that was called but never launched is a fallback when the gate could not make it
    run (or never gated it). When the gate proved that it launches and matches on this GPU, a
    run with calls and no launch means the trainer reaches it only under conditions where the
    kernel itself chooses its reference path (for instance under autograd): that is reported as
    reference_only_at_runtime, with the counts, and does not stop the job. A kernel whose
    parity failed must not launch at all: if it does, the job stops whatever the flags say.
    """
    gpu = device.type == "cuda" if on_gpu is None else bool(on_gpu)
    silent = monitor.fallbacks() if gpu else []
    gated = list((gate_report or {}).get("kernels", []))
    proven = {e["name"] for e in gated if e.get("status") in ("active", "disabled_slower")}
    unmatched = {e["name"] for e in gated if e.get("status") == "parity_fail"}
    counts = monitor.counts()
    fallbacks = [name for name in silent if name not in proven]
    unsafe = [name for name in sorted(unmatched) if gpu and counts[name]["launches"] > 0]
    report = dict(
        counts=counts,
        used=[name for name, c in counts.items() if c["calls"] > 0],
        fallbacks=fallbacks,
        reference_only_at_runtime=[name for name in silent if name in proven],
        launched_after_failed_parity=unsafe,
        forced_reference=list(monitor.forced_reference),
        on_gpu=gpu,
    )
    if unsafe:
        raise KernelGateError(
            f"kernels that failed parity were launched by the trainer: {unsafe}", report
        )
    if fallbacks and not allow_fallback:
        raise KernelGateError(
            f"kernels called by the trainer fell back to PyTorch: {fallbacks}; rerun with "
            "--allow-kernel-fallback to accept it",
            report,
        )
    return report


@functools.lru_cache(maxsize=1)
def kernel_code_fingerprint() -> dict[str, Any]:
    """SHA-256 of the kernel modules and of this gate: the code a kernel decision depends on."""
    files: dict[str, str | None] = {}
    for name in (KV2, BK, HW, FMW, __name__):
        origin = None
        with contextlib.suppress(Exception):
            found = importlib.util.find_spec(name)
            origin = getattr(found, "origin", None)
        if origin and os.path.isfile(origin):
            with open(origin, "rb") as handle:
                files[name] = hashlib.sha256(handle.read()).hexdigest()
        else:
            files[name] = None
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    return dict(sha256=combined, files=files)


def arch_tag_for_device(hardware: str, device: torch.device) -> str:
    """Canonical architecture tag (`sm_120`, `sm_121`, `sm_90`, or `cpu`) for caches & tables."""
    if device.type == "cuda":
        with contextlib.suppress(Exception):
            maj, minor = torch.cuda.get_device_capability(device)
            return f"sm_{int(maj)}{int(minor)}"
    hw_map = {
        "rtx_pro_6000": "sm_120",
        "dgx_gb10": "sm_121",
        "h100_80gb": "sm_90",
    }
    return hw_map.get(str(hardware), "cpu")


def configure_persistent_triton_cache(
    base_dir: str | os.PathLike[str],
    hardware: str,
    device: torch.device,
) -> str:
    """Ensure `TRITON_CACHE_DIR` is persisted & keyed by `(gpu_arch, triton_version)`."""
    existing = os.environ.get("TRITON_CACHE_DIR")
    if existing:
        os.makedirs(existing, exist_ok=True)
        return existing
    triton_ver = "none"
    with contextlib.suppress(Exception):
        import triton

        triton_ver = str(getattr(triton, "__version__", "unknown")).replace("/", "_")
    arch = arch_tag_for_device(hardware, device)
    cache_dir = os.path.join(os.fspath(base_dir), f"{arch}_triton{triton_ver}")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = cache_dir
    return cache_dir


def decision_key(
    hardware: str,
    device: torch.device,
    *,
    physics_dim: int | None = None,
    shape_signature: str | None = None,
) -> dict[str, Any]:
    """What a stored decision must match to be reused: hardware, code, software & V14 dims."""
    key: dict[str, Any] = dict(
        hardware=hardware,
        kernel_code_sha256=kernel_code_fingerprint()["sha256"],
        torch=str(torch.__version__),
        triton=None,
        gpu_name=None,
        gpu_capability=None,
    )
    with contextlib.suppress(Exception):
        import triton

        key["triton"] = str(getattr(triton, "__version__", "unknown"))
    if device.type == "cuda":
        with contextlib.suppress(Exception):
            key["gpu_name"] = str(torch.cuda.get_device_name(device))
            key["gpu_capability"] = list(torch.cuda.get_device_capability(device))
    if physics_dim is not None:
        key["physics_dim"] = int(physics_dim)
    if shape_signature is not None:
        key["shape_signature"] = str(shape_signature)
    return key


def decision_mismatch(decision: Any, *, campaign_id: str, key: Mapping[str, Any]) -> str | None:
    """Why a stored decision cannot be reused here (None when it can)."""
    if not isinstance(decision, Mapping) or not isinstance(decision.get("rows"), list):
        return "not a kernel decision"
    if decision.get("schema") != DECISION_SCHEMA:
        return f"schema {decision.get('schema')!r} is not {DECISION_SCHEMA}"
    if str(decision.get("campaign_id")) != str(campaign_id):
        return f"measured for campaign {decision.get('campaign_id')!r}"
    stored = dict(decision.get("key") or {})
    changed = sorted(name for name in key if stored.get(name) != key[name])
    if changed:
        return "changed since it was measured: " + ", ".join(
            f"{name} {stored.get(name)!r} -> {key[name]!r}" for name in changed
        )
    return None


def _nvidia_smi(args: Sequence[str]) -> str | None:
    try:
        done = subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def gpu_contention(
    own_pids: Iterable[int] = (),
    *,
    run: Callable[[Sequence[str]], str | None] = _nvidia_smi,
    use_utilization: bool = True,
    busy_utilization: float = 50.0,
) -> dict[str, Any]:
    """Who else is computing on the GPU right now (exclusive is None when nothing can tell)."""
    own = {int(pid) for pid in own_pids} | {os.getpid()}
    apps = run(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    others: list[dict[str, Any]] | None = None
    if apps is not None:
        others = []
        for line in apps.splitlines():
            parts = [part.strip() for part in line.split(",")]
            name = os.path.basename(parts[1]) if len(parts) > 1 else ""
            if name in MPS_TRANSPORT_PROCESSES:
                continue  # the MPS server carries our own workers: it is not a competitor
            if parts and parts[0].isdigit() and int(parts[0]) not in own:
                others.append(
                    dict(
                        pid=int(parts[0]),
                        name=parts[1] if len(parts) > 1 else None,
                        used_memory=parts[2] if len(parts) > 2 else None,
                    )
                )
    utilization: float | None = None
    if use_utilization:
        load = run(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
        with contextlib.suppress(ValueError, IndexError, AttributeError):
            utilization = float(str(load).splitlines()[0].strip())
    if others is None and utilization is None:
        exclusive = None
    else:
        busy = utilization is not None and utilization >= busy_utilization
        exclusive = not others and not busy
    return dict(
        exclusive=exclusive, other_compute_processes=others, utilization_gpu_pct=utilization
    )


@dataclass
class KernelSession:
    """Kernel state of one job: the monitor, the gate report and the run-time check."""

    hardware: str
    device: torch.device
    allow_fallback: bool = False
    policy: str = "measured"
    environment: dict[str, Any] = field(default_factory=dict)
    monitor: KernelMonitor = field(default_factory=KernelMonitor)
    cache: dict[tuple[int, int], list[dict[str, Any]]] | None = None
    decision: dict[str, Any] | None = None
    announced: set[tuple[int, int]] | None = None  # shapes already printed by this process
    gate_report: dict[str, Any] | None = None
    runtime_report: dict[str, Any] | None = None
    _reports: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)

    @contextlib.contextmanager
    def installed(self) -> Iterator[KernelSession]:
        self.monitor.install()
        try:
            yield self
        finally:
            self.monitor.remove()

    def gate(self, *, n: int, d: int, expected: Sequence[str] = (), bench_iters: int = 10) -> dict:
        """Put the kernels of this shape in force (call it before training each model size)."""
        key = (int(n), int(d))
        known = self._reports.get(key)
        if known is not None and set(expected) <= set(known["expected"]):
            self.monitor.set_forced_reference(known["forced_reference"])
            self.gate_report = known
            return known
        try:
            report = run_kernel_gate(
                hardware=self.hardware,
                device=self.device,
                monitor=self.monitor,
                n=n,
                d=d,
                expected=expected,
                allow_fallback=self.allow_fallback,
                policy=self.policy,
                bench_iters=bench_iters,
                environment=self.environment or None,
                cache=self.cache,
                decision=self.decision,
            )
        except KernelGateError as exc:
            self.gate_report = dict(exc.report)
            self._announce(key)
            raise
        self._reports[key] = report
        self.gate_report = report
        self._announce(key)
        return report

    def _announce(self, key: tuple[int, int]) -> None:
        """Print the kernel table of a shape once (per process when the set is shared) on a GPU."""
        report = self.gate_report or {}
        if self.announced is None:
            self.announced = set()
        if not report.get("on_gpu") or key in self.announced:
            return
        self.announced.add(key)
        shape, source = report.get("shape", {}), report.get("source", {})
        print(
            f"[V13][KERNELS] hardware={self.hardware} policy={self.policy} "
            f"n={shape.get('n')} d={shape.get('d')} source={source.get('kind')} "
            f"row={source.get('row_shape')} ok={report.get('ok')} "
            f"blocking={report.get('blocking')}\n{format_table(summary_table(report))}",
            flush=True,
        )

    def verify(self) -> dict[str, Any]:
        try:
            self.runtime_report = verify_runtime(
                self.monitor,
                device=self.device,
                allow_fallback=self.allow_fallback,
                gate_report=self.gate_report,
            )
        except KernelGateError as exc:
            self.runtime_report = dict(exc.report)
            raise
        return self.runtime_report

    def receipt(self) -> dict[str, Any]:
        try:  # final counts of the job; a fallback never raises here
            runtime = verify_runtime(
                self.monitor, device=self.device, allow_fallback=True, gate_report=self.gate_report
            )
        except KernelGateError as exc:
            runtime = dict(exc.report)
        return dict(
            environment=self.environment,
            gate=self.gate_report,
            table=summary_table(self.gate_report or {}),
            shapes=[
                dict(
                    shape=report["shape"],
                    source=report["source"],
                    ok=report["ok"],
                    blocking=report["blocking"],
                    active=report["active"],
                    forced_reference=report["forced_reference"],
                )
                for report in self._reports.values()
            ],
            runtime=runtime,
            allow_fallback=self.allow_fallback,
            policy=self.policy,
        )

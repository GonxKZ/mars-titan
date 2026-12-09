"""Hyper-Exhaustive Deterministic Property & Convergence Tests for Wave-4 WSD + Cooldown-Reset BEMA.

Covers `#3038` / `#3041` Cooldown-Reset Lag-Free Tail `BEMA` (`Block & Zhang 2025`,
`arXiv:2508.00180`) + `WSD` (`1-sqrt` cooldown, `Hu et al. 2024` / `Hagele et al. 2024`,
`arXiv:2405.18392`) inside `ScheduleFreeMuonOptimizer` (`wave4_innovations_sota.py`) in pure
CPU-only `#1934` IEEE `FP32`/`FP64`:

  1. AST purity, zero `# noqa` / `# type: ignore`, zero bare `ast.Assert`, zero `torch.tensor(`,
     zero `cuSOLVER`, `audit_zero_host_syncs == 0`, runtime `ZeroSyncAndCuSolverDispatchGuard`,
     and clean-boot subprocess zero-knob-mutation gate.
  2. Fail-closed hyperparameter validation (`ValueError` with tight literal `match=` on `NaN`,
     `±Inf`, `bool`, negative, and out-of-range `warmup_frac`, `cooldown_frac`, `bema_kappa`,
     `bema_eta`, `bema_lag_scale`, `min_lr_ratio`, `decay_shape`, `step`, `total_steps`).
  3. Property tests (`@given` + inline `@settings(derandomize=True, database=None, deadline=None)`)
     for `compute_wsd_lr_multiplier` warmup monotonicity, stable plateau `1.0`, cooldown endpoint
     exactness, and strict `1-sqrt < linear` interior valley-wall quenching dominance.
  4. `use_wsd_bema_tail=False` (default) `0.000e+00` (`torch.equal`) bit-exact legacy parity
     across `2D`/`3D` Muon (`PolarExpress` / `NS-5`, `modular_duality`, `cautious_weight_decay`)
     and `1D` `SF-AdamW` in `FP32` and `FP64`.
  5. Exact `FP64` closed-form Block & Zhang (2025) Tail `BEMA` trajectory equivalence, Polyak
     `weight_sum -> 0` reset (`0.000e+00` stale pre-cooldown weight), lag-elimination over plain
     tail EMA (`bema_lag_scale=1.0` vs `0.0`), and bit-exact equivalence between explicit
     `enter_wsd_cooldown()`, automatic `use_wsd_bema_tail=True` LR-drop detection, and on-device
     `wsd_total_steps` scheduling.
  6. `eval()` / `train()` swap idempotency (`0.000e+00` bit-exact restoration at `k=0` and `k>0`),
     `state_dict()` / `load_state_dict()` mid-cooldown round-trip fidelity (saved in both `train()`
     and `eval()` modes), and `NaN`/`Inf`/`found_inf` zero-sync bit-exact rollback with
     `PeriodicASAMController` and `step_optimizer_zero_sync_guarded`.
  7. `#1934` strict IEEE `FP32`/`FP64` enforcement on `use_wsd_bema_tail=True` and
     `enter_wsd_cooldown()` / `reset_polyak_for_cooldown()` (rejecting `FP16`/`BF16`/complex
     tensors, active autocast, and `TF32` backend precision mutations).
  8. Multi-seed empirical convergence proof on a noisy ill-conditioned rotated quadratic valley
     (`kappa(H) = 2,500`) + non-stationary regime shift in pure IEEE `FP64` and `FP32`, proving
     `WSD (1-sqrt cooldown) + Cooldown-Reset BEMA` achieves strictly lower final clean test loss
     than legacy pinned-Polyak (`80%` pre-cooldown valley-wall drag) and unpinned warmdown.
"""

from __future__ import annotations

import ast
import copy
import io
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
import types
import warnings
import weakref
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.autotuner_sota import zeropower_via_newtonschulz5
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.wave4_innovations_sota import (
    PeriodicASAMController,
    ScheduleFreeMuonOptimizer,
    compute_wsd_cooldown_start_step,
    compute_wsd_lr_multiplier,
    step_optimizer_zero_sync_guarded,
    validate_bema_cpu_offload_device_policy,
)
from mars_titan.ops.blackwell_async_concurrency import (
    StrictFP32ViolationError,
    _iter_fp32_precision_nodes,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
    ArbitraryWidthReferenceModel,
    MuPCompletePTransferSpec,
    build_v15_mup_muon_param_groups,
    transfer_hyperparams_mup_completep,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROD_FILE = REPO_ROOT / "src/mars_titan/models/mmarrs/wave4_innovations_sota.py"
AUTOTUNER_FILE = REPO_ROOT / "src/mars_titan/models/mmarrs/autotuner_sota.py"
TEST_FILE = pathlib.Path(__file__).resolve()


def _reset_ieee_knobs() -> None:
    for _lbl, node in _iter_fp32_precision_nodes():
        if node is None:
            continue
        try:
            node.fp32_precision = "none"
        except (AttributeError, RuntimeError):
            continue
    enforce_strict_ieee_fp32_knobs()
    torch.set_default_dtype(torch.float32)


@pytest.fixture(autouse=True)
def _ensure_ieee_knobs() -> None:
    _reset_ieee_knobs()


def _det_randn(shape: tuple[int, ...], *, seed: int, dtype: torch.dtype = torch.float64) -> Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randn(shape, generator=gen, dtype=dtype)


def _orthogonal_matrix_fp64(dim: int, *, seed: int) -> Tensor:
    """Build an exact orthogonal matrix via Householder reflections (0 cuSOLVER / linalg.qr)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    q = torch.eye(dim, dtype=torch.float64)
    for _k in range(min(dim, 6)):
        v = torch.randn((dim,), generator=gen, dtype=torch.float64)
        v_norm = torch.linalg.vector_norm(v).clamp_min(1e-12)
        u = v / v_norm
        q = q - 2.0 * torch.outer(u, u @ q)
    return q


# ===========================================================================
# 1. AST Hygiene, Zero-Sync / Zero-cuSOLVER Static Gate & Clean-Boot Import
# ===========================================================================


def test_ast_hygiene_zero_sync_zero_assert_zero_noqa_zero_mocks_and_clean_boot() -> None:
    assert PROD_FILE.is_file()
    assert TEST_FILE.is_file()

    prod_src = PROD_FILE.read_text(encoding="utf-8")
    test_src = TEST_FILE.read_text(encoding="utf-8")

    noqa_tag = "no" + "qa"
    type_ign_tag = "type:" + " ignore"
    for label, src in (("prod", prod_src), ("test", test_src)):
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                low = tok.string.lower()
                assert noqa_tag not in low, f"{label} contains forbidden comment: {tok.string}"
                assert type_ign_tag not in low, f"{label} contains forbidden comment: {tok.string}"

    prod_tree = ast.parse(prod_src, filename=str(PROD_FILE))
    bare_asserts = [n.lineno for n in ast.walk(prod_tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare ast.Assert in prod at lines {bare_asserts}"

    forbidden_linalg = {"svd", "eigh", "eigvalsh", "solve", "solve_ex", "cholesky", "inv", "qr"}
    forbidden_sync_methods = {"item", "tolist", "cpu", "numpy", "nonzero"}
    forbidden_complex_attrs = {
        "complex32",
        "complex64",
        "complex128",
        "cfloat",
        "cdouble",
        "view_as_complex",
        "polar",
    }
    for node in ast.walk(prod_tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_complex_attrs, f"Forbidden complex attr {node.attr}"
            assert node.attr not in forbidden_sync_methods, f"Forbidden sync attr {node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                assert node.attr != "tensor", f"Forbidden torch.tensor in prod at L{node.lineno}"
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "linalg"
                and node.attr in forbidden_linalg
            ):
                raise AssertionError(f"Forbidden cuSOLVER/linalg.{node.attr} at L{node.lineno}")

    audit = audit_zero_host_syncs(PROD_FILE)
    assert audit["files_scanned"] == 1
    assert audit["forward_findings"] == 0, f"Forward host-syncs: {audit['findings']}"
    assert audit["total_findings"] == 0, f"Host-syncs: {audit['findings']}"
    assert audit["clean"] is True

    # Also verify AST purity of zeropower_via_newtonschulz5 (& helpers) in autotuner_sota.py
    assert AUTOTUNER_FILE.is_file()
    auto_src = AUTOTUNER_FILE.read_text(encoding="utf-8")
    auto_tree = ast.parse(auto_src, filename=str(AUTOTUNER_FILE))
    ns_funcs = [
        n for n in auto_tree.body if isinstance(n, ast.FunctionDef) and "newtonschulz5" in n.name
    ]
    assert ns_funcs, "zeropower_via_newtonschulz5 not found in autotuner_sota.py"
    for fn_node in ns_funcs:
        fn_segment = ast.get_source_segment(auto_src, fn_node) or ""
        for tok in tokenize.generate_tokens(io.StringIO(fn_segment).readline):
            if tok.type == tokenize.COMMENT:
                low_c = tok.string.lower()
                assert noqa_tag not in low_c, f"NS5 contains forbidden comment: {tok.string}"
                assert type_ign_tag not in low_c, f"NS5 contains forbidden comment: {tok.string}"
        for sub in ast.walk(fn_node):
            assert not isinstance(sub, ast.Assert), f"Bare assert in {fn_node.name}"
            if isinstance(sub, ast.Attribute):
                assert sub.attr not in forbidden_complex_attrs
                assert sub.attr not in forbidden_sync_methods
                if isinstance(sub.value, ast.Name) and sub.value.id == "torch":
                    assert sub.attr != "tensor", f"Forbidden torch.tensor in {fn_node.name}"
                if (
                    isinstance(sub.value, ast.Attribute)
                    and sub.value.attr == "linalg"
                    and sub.attr in forbidden_linalg
                ):
                    raise AssertionError(f"Forbidden linalg.{sub.attr} in {fn_node.name}")

    test_tree = ast.parse(test_src, filename=str(TEST_FILE))
    forbidden_mock_names = {"mock", "MagicMock", "AsyncMock", "patch", "monkeypatch"}
    for node in ast.walk(test_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "mock" not in alias.name.lower(), f"Forbidden mock import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod_nm = node.module or ""
            assert "mock" not in mod_nm.lower(), f"Forbidden mock import from {mod_nm}"
            for alias in node.names:
                assert alias.name not in forbidden_mock_names
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in node.args.args:
                assert arg.arg != "monkeypatch", f"Forbidden monkeypatch fixture in {node.name}"
            has_given = any(
                isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "given"
                for d in node.decorator_list
            )
            if has_given:
                settings_calls = [
                    d
                    for d in node.decorator_list
                    if isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Name)
                    and d.func.id == "settings"
                ]
                assert len(settings_calls) == 1, f"{node.name} missing inline @settings(...)"
                kw_map = {kw.arg: kw.value for kw in settings_calls[0].keywords if kw.arg}
                assert isinstance(kw_map.get("derandomize"), ast.Constant)
                assert kw_map["derandomize"].value is True
                assert isinstance(kw_map.get("database"), ast.Constant)
                assert kw_map["database"].value is None
                assert isinstance(kw_map.get("deadline"), ast.Constant)
                assert kw_map["deadline"].value is None
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pytest"
            and node.func.attr == "raises"
        ):
            match_kws = [kw for kw in node.keywords if kw.arg == "match"]
            assert len(match_kws) == 1, f"pytest.raises missing match= at L{node.lineno}"
            m_val = match_kws[0].value
            assert isinstance(m_val, ast.Constant) and isinstance(m_val.value, str)
            assert len(m_val.value.strip()) >= 4

    # Subprocess clean-boot check: importing wave4_innovations_sota mutates 0 precision knobs
    script = (
        "import torch\n"
        "def snap():\n"
        "    return (\n"
        "        torch.backends.fp32_precision,\n"
        "        torch.backends.cuda.matmul.fp32_precision,\n"
        "        torch.backends.cudnn.fp32_precision,\n"
        "        torch.backends.cudnn.conv.fp32_precision,\n"
        "        torch.backends.cudnn.rnn.fp32_precision,\n"
        "        torch.backends.mkldnn.fp32_precision,\n"
        "        torch.get_default_dtype(),\n"
        "    )\n"
        "before = snap()\n"
        "import mars_titan.models.mmarrs.wave4_innovations_sota as w4\n"
        "after = snap()\n"
        "assert before == after, f'Import mutated knobs: {before} -> {after}'\n"
        "m = w4.compute_wsd_lr_multiplier(10, 100)\n"
        "assert m == 1.0\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    res = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


# ===========================================================================
# 2. Fail-Closed Hyperparameter Validation (WSD & BEMA)
# ===========================================================================


def test_fail_closed_hyperparameter_validation_wsd_and_bema() -> None:
    p = nn.Parameter(_det_randn((4, 4), seed=1, dtype=torch.float32))

    # compute_wsd_lr_multiplier invalid step & total_steps
    for bad_step in (-1, -100, True, False):
        with pytest.raises(ValueError, match="step must be a non-negative int"):
            compute_wsd_lr_multiplier(bad_step, 100)
    for bad_tot in (0, -5, True, False):
        with pytest.raises(ValueError, match="total_steps must be an int >= 1"):
            compute_wsd_lr_multiplier(0, bad_tot)
    with pytest.raises(ValueError, match="total_steps must be an int >= 1"):
        compute_wsd_cooldown_start_step(0)

    # warmup_frac validation
    for bad_warm in (float("nan"), float("inf"), float("-inf"), -0.01, 1.0, 1.2, True):
        with pytest.raises(ValueError, match="warmup_frac must be a finite float in"):
            compute_wsd_lr_multiplier(0, 100, warmup_frac=bad_warm)
        with pytest.raises(ValueError, match="warmup_frac must be a finite float in"):
            ScheduleFreeMuonOptimizer([p], lr=1e-3, wsd_warmup_frac=bad_warm)

    # cooldown_frac validation
    for bad_cool in (float("nan"), float("inf"), float("-inf"), -0.05, 1.01, False):
        with pytest.raises(ValueError, match="cooldown_frac must be a finite float in"):
            compute_wsd_lr_multiplier(0, 100, cooldown_frac=bad_cool)
        with pytest.raises(ValueError, match="cooldown_frac must be a finite float in"):
            ScheduleFreeMuonOptimizer([p], lr=1e-3, wsd_cooldown_frac=bad_cool)

    # warmup_frac + cooldown_frac > 1.0
    with pytest.raises(ValueError, match="warmup_frac \\+ cooldown_frac must be <= 1\\.0"):
        compute_wsd_lr_multiplier(0, 100, warmup_frac=0.60, cooldown_frac=0.50)
    with pytest.raises(ValueError, match="warmup_frac \\+ cooldown_frac must be <= 1\\.0"):
        ScheduleFreeMuonOptimizer([p], lr=1e-3, wsd_warmup_frac=0.55, wsd_cooldown_frac=0.50)

    # decay_shape & min_lr_ratio validation
    with pytest.raises(ValueError, match="decay_shape must be one of"):
        compute_wsd_lr_multiplier(0, 100, decay_shape="exponential")
    with pytest.raises(ValueError, match="decay_shape must be one of"):
        ScheduleFreeMuonOptimizer([p], lr=1e-3, wsd_decay_shape="cubic")

    for bad_min_lr in (float("nan"), float("inf"), -0.01, 1.05, True):
        with pytest.raises(ValueError, match="min_lr_ratio must be a finite float in"):
            compute_wsd_lr_multiplier(0, 100, min_lr_ratio=bad_min_lr)
        with pytest.raises(ValueError, match="min_lr_ratio must be a finite float in"):
            ScheduleFreeMuonOptimizer([p], lr=1e-3, wsd_min_lr_ratio=bad_min_lr)

    # bema_kappa, bema_eta, bema_lag_scale, use_wsd_bema_tail, wsd_total_steps validation
    for bad_kappa in (float("nan"), float("inf"), float("-inf"), -0.5, 0.0, 1.01, True):
        with pytest.raises(ValueError, match="bema_kappa must be a finite float in"):
            ScheduleFreeMuonOptimizer([p], lr=1e-3, bema_kappa=bad_kappa)

    for bad_eta in (float("nan"), float("inf"), float("-inf"), -0.2, 0.0, 1.25, False):
        with pytest.raises(ValueError, match="bema_eta must be a finite float in"):
            ScheduleFreeMuonOptimizer([p], lr=1e-3, bema_eta=bad_eta)

    for bad_lag in (float("nan"), float("inf"), float("-inf"), -1e-6, True):
        with pytest.raises(ValueError, match="bema_lag_scale must be a finite float >= 0"):
            ScheduleFreeMuonOptimizer([p], lr=1e-3, bema_lag_scale=bad_lag)

    with pytest.raises(ValueError, match="use_wsd_bema_tail must be a strict bool"):
        ScheduleFreeMuonOptimizer([p], lr=1e-3, use_wsd_bema_tail=1)  # runtime non-bool check

    for bad_wsd_tot in (0, -10, True):
        with pytest.raises(ValueError, match="wsd_total_steps must be None or an int >= 1"):
            ScheduleFreeMuonOptimizer([p], lr=1e-3, wsd_total_steps=bad_wsd_tot)

    # Base optimizer NaN guards (closing IEEE NaN comparison bypass!)
    with pytest.raises(ValueError, match="lr must be a finite float > 0"):
        ScheduleFreeMuonOptimizer([p], lr=float("nan"))
    with pytest.raises(ValueError, match="eps must be a finite float > 0"):
        ScheduleFreeMuonOptimizer([p], lr=1e-3, eps=float("nan"))
    with pytest.raises(ValueError, match="weight_decay must be a finite float >= 0"):
        ScheduleFreeMuonOptimizer([p], lr=1e-3, weight_decay=float("nan"))


@given(
    bad_val=st.one_of(
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.floats(max_value=-1e-6, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1.0001, max_value=1e6, allow_nan=False, allow_infinity=False),
    )
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_property_out_of_range_bema_and_wsd_hyperparams_always_raise(bad_val: float) -> None:
    p = nn.Parameter(torch.ones((2, 2), dtype=torch.float32))
    with pytest.raises(ValueError, match="bema_kappa must be a finite float in"):
        ScheduleFreeMuonOptimizer([p], lr=1e-3, bema_kappa=bad_val)
    with pytest.raises(ValueError, match="bema_eta must be a finite float in"):
        ScheduleFreeMuonOptimizer([p], lr=1e-3, bema_eta=bad_val)
    with pytest.raises(ValueError, match="cooldown_frac must be a finite float in"):
        compute_wsd_lr_multiplier(0, 50, cooldown_frac=bad_val)


# ===========================================================================
# 3. Deterministic Property Tests for WSD (`1-sqrt` Cooldown) Schedule
# ===========================================================================


@given(
    total_steps=st.integers(min_value=10, max_value=400),
    warmup_frac=st.floats(min_value=0.0, max_value=0.30, allow_nan=False, allow_infinity=False),
    cooldown_frac=st.floats(min_value=0.08, max_value=0.45, allow_nan=False, allow_infinity=False),
    min_lr_ratio=st.floats(min_value=0.0, max_value=0.30, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=60)
def test_property_wsd_lr_multiplier_phases_monotonicity_and_1_sqrt_dominance(
    total_steps: int,
    warmup_frac: float,
    cooldown_frac: float,
    min_lr_ratio: float,
) -> None:
    t_cool = compute_wsd_cooldown_start_step(
        total_steps, warmup_frac=warmup_frac, cooldown_frac=cooldown_frac
    )
    assert 0 <= t_cool < total_steps

    traj_sqrt = [
        compute_wsd_lr_multiplier(
            s,
            total_steps,
            warmup_frac=warmup_frac,
            cooldown_frac=cooldown_frac,
            decay_shape="1-sqrt",
            min_lr_ratio=min_lr_ratio,
        )
        for s in range(total_steps)
    ]
    traj_lin = [
        compute_wsd_lr_multiplier(
            s,
            total_steps,
            warmup_frac=warmup_frac,
            cooldown_frac=cooldown_frac,
            decay_shape="linear",
            min_lr_ratio=min_lr_ratio,
        )
        for s in range(total_steps)
    ]
    traj_cos = [
        compute_wsd_lr_multiplier(
            s,
            total_steps,
            warmup_frac=warmup_frac,
            cooldown_frac=cooldown_frac,
            decay_shape="cosine",
            min_lr_ratio=min_lr_ratio,
        )
        for s in range(total_steps)
    ]

    # Step 0 is strictly positive (> 0.0), never a wasted 0-LR step
    assert traj_sqrt[0] > 0.0
    for val in traj_sqrt + traj_lin + traj_cos:
        assert math.isfinite(val)
        assert 0.0 <= val <= 1.0 + 1e-12

    # Pre-cooldown [0, t_cool - 1] is monotonically non-decreasing up to 1.0
    for s in range(1, t_cool):
        assert traj_sqrt[s] >= traj_sqrt[s - 1] - 1e-12
    if t_cool > 0:
        assert math.isclose(traj_sqrt[t_cool - 1], 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Cooldown [t_cool, total_steps - 1] is strictly bounded by [min_lr_ratio, 1.0],
    # monotonically non-increasing, and reaches exact min_lr_ratio at final step T - 1!
    for s in range(t_cool, total_steps):
        assert traj_sqrt[s] >= min_lr_ratio - 1e-12
        if s > t_cool:
            assert traj_sqrt[s] <= traj_sqrt[s - 1] + 1e-12
        # Interior cooldown steps (s < total_steps - 1 when min_lr_ratio < 1.0):
        # 1 - sqrt(u) < 1 - u for all u in (0, 1) -> faster initial valley-wall quench!
        if s < total_steps - 1 and min_lr_ratio < 1.0 - 1e-9:
            assert traj_sqrt[s] < traj_lin[s] - 1e-12

    assert math.isclose(traj_sqrt[-1], min_lr_ratio, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(traj_lin[-1], min_lr_ratio, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(traj_cos[-1], min_lr_ratio, rel_tol=1e-12, abs_tol=1e-12)
    # Clamped cleanly beyond total_steps - 1
    over_val = compute_wsd_lr_multiplier(
        total_steps + 7,
        total_steps,
        warmup_frac=warmup_frac,
        cooldown_frac=cooldown_frac,
        decay_shape="1-sqrt",
        min_lr_ratio=min_lr_ratio,
    )
    assert math.isclose(over_val, min_lr_ratio, rel_tol=1e-12, abs_tol=1e-12)


# ===========================================================================
# 4. `use_wsd_bema_tail=False` => `0.000e+00` Bit-Exact Legacy Parity
# ===========================================================================


@given(
    n_steps=st.integers(min_value=2, max_value=14),
    use_polar=st.booleans(),
    cautious_wd=st.booleans(),
    use_fp64=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=24)
def test_property_use_wsd_bema_tail_false_bit_exact_legacy_parity(
    n_steps: int,
    use_polar: bool,
    cautious_wd: bool,
    use_fp64: bool,
) -> None:
    dt = torch.float64 if use_fp64 else torch.float32
    w2d_a = nn.Parameter(_det_randn((6, 4), seed=101, dtype=dt))
    w3d_a = nn.Parameter(_det_randn((2, 4, 5), seed=102, dtype=dt))
    b1d_a = nn.Parameter(_det_randn((6,), seed=103, dtype=dt))

    w2d_b = nn.Parameter(w2d_a.detach().clone())
    w3d_b = nn.Parameter(w3d_a.detach().clone())
    b1d_b = nn.Parameter(b1d_a.detach().clone())

    opt_default = ScheduleFreeMuonOptimizer(
        [w2d_a, w3d_a, b1d_a],
        lr=1.5e-2,
        weight_decay=1e-2,
        warmup_steps=2,
        muon_momentum=0.85,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=use_polar,
        cautious_weight_decay=cautious_wd,
    )
    opt_explicit_false = ScheduleFreeMuonOptimizer(
        [w2d_b, w3d_b, b1d_b],
        lr=1.5e-2,
        weight_decay=1e-2,
        warmup_steps=2,
        muon_momentum=0.85,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=use_polar,
        cautious_weight_decay=cautious_wd,
        use_wsd_bema_tail=False,
        bema_kappa=0.5,
        bema_eta=0.5,
        bema_lag_scale=1.0,
    )

    for s in range(n_steps):
        g2 = _det_randn((6, 4), seed=200 + 3 * s, dtype=dt)
        g3 = _det_randn((2, 4, 5), seed=201 + 3 * s, dtype=dt)
        g1 = _det_randn((6,), seed=202 + 3 * s, dtype=dt)

        w2d_a.grad, w3d_a.grad, b1d_a.grad = g2.clone(), g3.clone(), g1.clone()
        w2d_b.grad, w3d_b.grad, b1d_b.grad = g2.clone(), g3.clone(), g1.clone()
        opt_default.step()
        opt_explicit_false.step()

        # Verify 0.000e+00 bit-exact live y_t parity and absence of BEMA shadow allocations
        for pa, pb in ((w2d_a, w2d_b), (w3d_a, w3d_b), (b1d_a, b1d_b)):
            assert torch.equal(pa.detach(), pb.detach())
            st_a = opt_default.state[pa]
            st_b = opt_explicit_false.state[pb]
            assert set(st_a.keys()) == set(st_b.keys())
            assert "bema_anchor" not in st_a
            assert "bema_buf" not in st_a
            for k in st_a:
                assert torch.equal(st_a[k], st_b[k])

    opt_default.eval()
    opt_explicit_false.eval()
    for pa, pb in ((w2d_a, w2d_b), (w3d_a, w3d_b), (b1d_a, b1d_b)):
        assert torch.equal(pa.detach(), pb.detach())

    opt_default.train()
    opt_explicit_false.train()
    for pa, pb in ((w2d_a, w2d_b), (w3d_a, w3d_b), (b1d_a, b1d_b)):
        assert torch.equal(pa.detach(), pb.detach())


# ===========================================================================
# 5. Closed-Form Block & Zhang (2025) Tail BEMA Recurrence, Polyak Reset,
#    Lag Elimination & 3-Way Cooldown Entry Parity (`0` Host Syncs)
# ===========================================================================


@given(
    bema_kappa=st.floats(min_value=0.20, max_value=0.90, allow_nan=False, allow_infinity=False),
    bema_eta=st.floats(min_value=0.15, max_value=0.85, allow_nan=False, allow_infinity=False),
    bema_lag_scale=st.floats(min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False),
    cool_steps=st.integers(min_value=3, max_value=15),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_property_bema_closed_form_recurrence_polyak_reset_and_three_entry_modes_parity(
    bema_kappa: float,
    bema_eta: float,
    bema_lag_scale: float,
    cool_steps: int,
) -> None:
    stable_steps = 8
    total_steps = stable_steps + cool_steps
    cooldown_frac = float(cool_steps) / float(total_steps)
    base_lr = 2.0e-2

    # Three identical models testing:
    #   (A) Explicit `enter_wsd_cooldown()`
    #   (B) Automatic `use_wsd_bema_tail=True` external LR-drop detection
    #   (C) Built-in on-device `wsd_total_steps=total_steps` zero-sync schedule
    w_a = nn.Parameter(_det_randn((4, 4), seed=501, dtype=torch.float64))
    b_a = nn.Parameter(_det_randn((4,), seed=502, dtype=torch.float64))
    w_b = nn.Parameter(w_a.detach().clone())
    b_b = nn.Parameter(b_a.detach().clone())
    w_c = nn.Parameter(w_a.detach().clone())
    b_c = nn.Parameter(b_a.detach().clone())

    common_kw: dict[str, Any] = dict(
        lr=base_lr,
        weight_decay=1e-3,
        warmup_steps=0,
        muon_momentum=0.80,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        bema_kappa=bema_kappa,
        bema_eta=bema_eta,
        bema_lag_scale=bema_lag_scale,
    )
    opt_manual = ScheduleFreeMuonOptimizer([w_a, b_a], use_wsd_bema_tail=False, **common_kw)
    opt_auto_lr = ScheduleFreeMuonOptimizer([w_b, b_b], use_wsd_bema_tail=True, **common_kw)
    opt_builtin = ScheduleFreeMuonOptimizer(
        [w_c, b_c],
        use_wsd_bema_tail=True,
        wsd_total_steps=total_steps,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=cooldown_frac,
        wsd_decay_shape="1-sqrt",
        wsd_min_lr_ratio=0.05,
        **common_kw,
    )

    ref_anchor_w: Tensor | None = None
    ref_anchor_b: Tensor | None = None
    ref_ema_w: Tensor | None = None
    ref_ema_b: Tensor | None = None
    ref_bema_w: Tensor | None = None
    ref_bema_b: Tensor | None = None

    reset_wsum_snaps: list[Tensor] = []
    cool_wsum_snaps: list[tuple[int, Tensor]] = []

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for s in range(total_steps):
            mult = compute_wsd_lr_multiplier(
                s,
                total_steps,
                warmup_frac=0.0,
                cooldown_frac=cooldown_frac,
                decay_shape="1-sqrt",
                min_lr_ratio=0.05,
            )
            if s == stable_steps:
                ref_anchor_w = w_a.detach().clone()
                ref_anchor_b = b_a.detach().clone()
                ref_ema_w = ref_anchor_w.clone()
                ref_ema_b = ref_anchor_b.clone()
                ref_bema_w = ref_anchor_w.clone()
                ref_bema_b = ref_anchor_b.clone()
                opt_manual.enter_wsd_cooldown()
                reset_wsum_snaps.append(opt_manual.state[w_a]["weight_sum"].detach().clone())
                reset_wsum_snaps.append(opt_manual.state[b_a]["weight_sum"].detach().clone())

            for g in opt_manual.param_groups:
                g["lr"] = base_lr * mult
            for g in opt_auto_lr.param_groups:
                g["lr"] = base_lr * mult

            gw = _det_randn((4, 4), seed=700 + 2 * s, dtype=torch.float64)
            gb = _det_randn((4,), seed=701 + 2 * s, dtype=torch.float64)
            w_a.grad, b_a.grad = gw.clone(), gb.clone()
            w_b.grad, b_b.grad = gw.clone(), gb.clone()
            w_c.grad, b_c.grad = gw.clone(), gb.clone()

            opt_manual.step()
            opt_auto_lr.step()
            opt_builtin.step()

            if s >= stable_steps:
                assert ref_anchor_w is not None and ref_ema_w is not None
                assert ref_anchor_b is not None and ref_ema_b is not None
                k = s - stable_steps + 1
                beta_k = (1.0 + float(k)) ** (-bema_kappa)
                alpha_k = bema_lag_scale * ((1.0 + float(k)) ** (-bema_eta))
                ref_ema_w = (1.0 - beta_k) * ref_ema_w + beta_k * w_a.detach()
                ref_ema_b = (1.0 - beta_k) * ref_ema_b + beta_k * b_a.detach()
                ref_bema_w = ref_ema_w + alpha_k * (w_a.detach() - ref_anchor_w)
                ref_bema_b = ref_ema_b + alpha_k * (b_a.detach() - ref_anchor_b)
                cool_wsum_snaps.append((k, opt_manual.state[w_a]["weight_sum"].detach().clone()))

        live_wa, live_wb, live_wc = w_a.detach().clone(), w_b.detach().clone(), w_c.detach().clone()
        live_ba, live_bb, live_bc = b_a.detach().clone(), b_b.detach().clone(), b_c.detach().clone()

        opt_manual.eval()
        opt_auto_lr.eval()
        opt_builtin.eval()

    assert guard.total_syncs == 0
    assert guard.host_sync_hits == {}
    assert guard.cusolver_sync_hits == {}
    assert guard.clean is True
    assert len(reset_wsum_snaps) == 2
    assert float(reset_wsum_snaps[0]) == 0.0
    assert float(reset_wsum_snaps[1]) == 0.0
    for k_step, ws_snap in cool_wsum_snaps:
        assert math.isclose(
            float(ws_snap),
            float(k_step) * (base_lr**2),
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
    assert torch.allclose(live_wa, live_wb, rtol=0.0, atol=1e-14)
    assert torch.allclose(live_ba, live_bb, rtol=0.0, atol=1e-14)
    assert torch.allclose(live_wa, live_wc, rtol=0.0, atol=1e-13)
    assert torch.allclose(live_ba, live_bc, rtol=0.0, atol=1e-13)
    assert ref_bema_w is not None and ref_bema_b is not None

    # Exact match against closed-form Block & Zhang (2025) BEMA recurrence!
    assert torch.allclose(w_a.detach(), ref_bema_w, rtol=1e-13, atol=1e-14)
    assert torch.allclose(b_a.detach(), ref_bema_b, rtol=1e-13, atol=1e-14)
    assert torch.equal(w_a.detach(), w_b.detach())
    assert torch.equal(b_a.detach(), b_b.detach())
    assert torch.allclose(w_a.detach(), w_c.detach(), rtol=1e-13, atol=1e-13)
    assert torch.allclose(b_a.detach(), b_c.detach(), rtol=1e-13, atol=1e-13)


def test_bema_lead_term_strictly_reduces_drift_lag_over_plain_tail_ema() -> None:
    """Block & Zhang (2025): on a steadily advancing trajectory, BEMA beats plain EMA lag."""
    d = 8
    p_ema = nn.Parameter(torch.zeros((d,), dtype=torch.float64))
    p_bema = nn.Parameter(torch.zeros((d,), dtype=torch.float64))
    velocity = torch.linspace(0.5, 2.0, d, dtype=torch.float64)

    opt_ema = ScheduleFreeMuonOptimizer(
        [p_ema],
        lr=2e-2,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        bema_kappa=0.6,
        bema_eta=0.4,
        bema_lag_scale=0.0,  # plain tail EMA (no bias-correction lead term)
    )
    opt_bema = ScheduleFreeMuonOptimizer(
        [p_bema],
        lr=2e-2,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        bema_kappa=0.6,
        bema_eta=0.4,
        bema_lag_scale=1.0,  # full lag-free BEMA
    )

    opt_ema.enter_wsd_cooldown()
    opt_bema.enter_wsd_cooldown()

    for _ in range(25):
        p_ema.grad = (-velocity).clone()
        p_bema.grad = (-velocity).clone()
        opt_ema.step()
        opt_bema.step()

    live_target = p_bema.detach().clone()
    assert torch.equal(p_ema.detach(), live_target)

    opt_ema.eval()
    opt_bema.eval()
    lag_ema = float(torch.linalg.vector_norm(live_target - p_ema.detach()))
    lag_bema = float(torch.linalg.vector_norm(live_target - p_bema.detach()))
    assert lag_bema < lag_ema * 0.45, f"Expected BEMA lag {lag_bema:.4e} << EMA lag {lag_ema:.4e}"


# ===========================================================================
# 6. `eval()` / `train()` Swap Idempotency, `state_dict()` Round-Trip & NaN Guard
# ===========================================================================


def test_eval_train_swap_idempotency_state_dict_roundtrip_and_nan_asam_rollback() -> None:
    w2d = nn.Parameter(_det_randn((6, 6), seed=801, dtype=torch.float32))
    w3d = nn.Parameter(_det_randn((3, 4, 4), seed=802, dtype=torch.float32))
    b1d = nn.Parameter(_det_randn((6,), seed=803, dtype=torch.float32))
    params = [w2d, w3d, b1d]

    opt = ScheduleFreeMuonOptimizer(
        params,
        lr=1.5e-2,
        weight_decay=1e-3,
        warmup_steps=2,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        bema_kappa=0.5,
        bema_eta=0.5,
        bema_lag_scale=1.0,
    )

    # Run 5 stable steps
    for s in range(5):
        w2d.grad = _det_randn((6, 6), seed=810 + 3 * s, dtype=torch.float32)
        w3d.grad = _det_randn((3, 4, 4), seed=811 + 3 * s, dtype=torch.float32)
        b1d.grad = _det_randn((6,), seed=812 + 3 * s, dtype=torch.float32)
        opt.step()

    # Enter cooldown & test k=0 immediate eval()/train() bit-exact continuity!
    snap_k0 = [p.detach().clone() for p in params]
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g0:
        opt.enter_wsd_cooldown()
        for s0, p in zip(snap_k0, params, strict=True):
            assert torch.equal(s0, p.detach())
        opt.eval()
        for s0, p in zip(snap_k0, params, strict=True):
            assert torch.equal(s0, p.detach())
        opt.eval()  # idempotent
        for s0, p in zip(snap_k0, params, strict=True):
            assert torch.equal(s0, p.detach())
        opt.train()
        for s0, p in zip(snap_k0, params, strict=True):
            assert torch.equal(s0, p.detach())
        opt.train()  # idempotent
        for s0, p in zip(snap_k0, params, strict=True):
            assert torch.equal(s0, p.detach())
    assert g0.total_syncs == 0
    assert g0.clean is True

    # Advance 4 cooldown steps
    for k in range(4):
        mult = compute_wsd_lr_multiplier(5 + k, 15, warmup_frac=0.0, cooldown_frac=10.0 / 15.0)
        for grp in opt.param_groups:
            grp["lr"] = 1.5e-2 * mult
        w2d.grad = _det_randn((6, 6), seed=900 + 3 * k, dtype=torch.float32)
        w3d.grad = _det_randn((3, 4, 4), seed=901 + 3 * k, dtype=torch.float32)
        b1d.grad = _det_randn((6,), seed=902 + 3 * k, dtype=torch.float32)
        opt.step()

    # 1) Repeated eval() / train() swap idempotency at k=4 (0-ULP bit-exact!)
    train_snap_k4 = [p.detach().clone() for p in params]
    opt.eval()
    eval_snap_k4 = [p.detach().clone() for p in params]
    assert any(not torch.allclose(t, e) for t, e in zip(train_snap_k4, eval_snap_k4, strict=True))
    opt.eval()
    for e, p in zip(eval_snap_k4, params, strict=True):
        assert torch.equal(e, p.detach())
    opt.train()
    for t, p in zip(train_snap_k4, params, strict=True):
        assert torch.equal(t, p.detach())
    opt.eval()
    for e, p in zip(eval_snap_k4, params, strict=True):
        assert torch.equal(e, p.detach())
    opt.train()

    # 2) state_dict() / load_state_dict() mid-cooldown round-trip (BOTH train-mode and eval-mode!)
    sd_train = copy.deepcopy(opt.state_dict())
    opt.eval()
    sd_eval = copy.deepcopy(opt.state_dict())
    eval_params_saved = [p.detach().clone() for p in params]
    opt.train()

    # Clone into two fresh optimizers (even constructed with default use_wsd_bema_tail=False!)
    params_rt_tr = [nn.Parameter(p.detach().clone()) for p in params]
    opt_rt_tr = ScheduleFreeMuonOptimizer(
        params_rt_tr,
        lr=1.5e-2,
        weight_decay=1e-3,
        warmup_steps=2,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=True,
    )
    opt_rt_tr.load_state_dict(sd_train)

    params_rt_ev = [nn.Parameter(p.detach().clone()) for p in eval_params_saved]
    opt_rt_ev = ScheduleFreeMuonOptimizer(
        params_rt_ev,
        lr=1.5e-2,
        weight_decay=1e-3,
        warmup_steps=2,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=True,
    )
    opt_rt_ev.load_state_dict(sd_eval)
    # Loaded from eval-mode checkpoint -> calling train() restores exact live y_t!
    opt_rt_ev.train()
    for orig_p, p_ev in zip(params, params_rt_ev, strict=True):
        assert torch.equal(orig_p.detach(), p_ev.detach())

    # Step all three optimizers 3 more cooldown steps and verify 0.000e+00 bit-exact parity!
    for k in range(4, 7):
        mult = compute_wsd_lr_multiplier(5 + k, 15, warmup_frac=0.0, cooldown_frac=10.0 / 15.0)
        g2 = _det_randn((6, 6), seed=950 + 3 * k, dtype=torch.float32)
        g3 = _det_randn((3, 4, 4), seed=951 + 3 * k, dtype=torch.float32)
        g1 = _det_randn((6,), seed=952 + 3 * k, dtype=torch.float32)
        for o_i, ps_i in ((opt, params), (opt_rt_tr, params_rt_tr), (opt_rt_ev, params_rt_ev)):
            for grp in o_i.param_groups:
                grp["lr"] = 1.5e-2 * mult
            ps_i[0].grad, ps_i[1].grad, ps_i[2].grad = g2.clone(), g3.clone(), g1.clone()
            o_i.step()

    for p0, p1, p2 in zip(params, params_rt_tr, params_rt_ev, strict=True):
        assert torch.equal(p0.detach(), p1.detach())
        assert torch.equal(p0.detach(), p2.detach())

    opt.eval()
    opt_rt_tr.eval()
    opt_rt_ev.eval()
    for p0, p1, p2 in zip(params, params_rt_tr, params_rt_ev, strict=True):
        assert torch.equal(p0.detach(), p1.detach())
        assert torch.equal(p0.detach(), p2.detach())
    opt.train()

    # 3) NaN gradient & found_inf=True zero-sync bit-exact BEMA rollback (including PeriodicASAM)
    snap_pre_nan = [p.detach().clone() for p in params]
    state_pre_nan = {
        id(p): {k: v.detach().clone() for k, v in opt.state[p].items() if isinstance(v, Tensor)}
        for p in params
    }
    ctrl = PeriodicASAMController(opt, rho=0.05, period_k=1, eta=1e-2)

    w2d.grad = _det_randn((6, 6), seed=991, dtype=torch.float32)
    w2d.grad[0, 0] = float("nan")
    w3d.grad = _det_randn((3, 4, 4), seed=992, dtype=torch.float32)
    b1d.grad = _det_randn((6,), seed=993, dtype=torch.float32)

    def _clean_closure() -> Tensor:
        opt.zero_grad(set_to_none=True)
        loss_c = 0.5 * (w2d.pow(2).sum() + w3d.pow(2).sum() + b1d.pow(2).sum())
        loss_c.backward()
        return loss_c

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_nan:
        ctrl.step(_clean_closure)
        # Also test explicit step_optimizer_zero_sync_guarded with found_inf=True
        w2d.grad = _det_randn((6, 6), seed=994, dtype=torch.float32)
        w3d.grad = _det_randn((3, 4, 4), seed=995, dtype=torch.float32)
        b1d.grad = _det_randn((6,), seed=996, dtype=torch.float32)
        step_optimizer_zero_sync_guarded(opt, found_inf=torch.ones((), dtype=torch.bool))
    assert g_nan.total_syncs == 0
    assert g_nan.clean is True

    for pre_p, p in zip(snap_pre_nan, params, strict=True):
        assert torch.equal(pre_p, p.detach())
        for k, pre_v in state_pre_nan[id(p)].items():
            assert torch.equal(pre_v, opt.state[p][k]), f"State key {k} drifted under NaN/found_inf"

    # Also test reset_polyak_for_cooldown() standalone (resets weight_sum -> 0 without BEMA buffer)
    p_rp = nn.Parameter(_det_randn((4, 4), seed=997, dtype=torch.float32))
    opt_rp = ScheduleFreeMuonOptimizer([p_rp], lr=1e-2, use_wsd_bema_tail=False)
    p_rp.grad = _det_randn((4, 4), seed=998, dtype=torch.float32)
    opt_rp.step()
    assert float(opt_rp.state[p_rp]["weight_sum"]) > 0.0
    opt_rp.reset_polyak_for_cooldown()
    assert float(opt_rp.state[p_rp]["weight_sum"]) == 0.0
    assert "bema_buf" not in opt_rp.state[p_rp]


def test_zero_sync_device_wd_lr_mult_t_from_mup_and_frozen_param_invariance() -> None:
    """Verify `_wd_lr_mult_t` 0-sync warmdown trigger parity, `from_mup`, and `grad=None` safety."""
    # 1) `_wd_lr_mult_t` (device 0-D multiplier tensor, keeping Python `grp["lr"] == base_lr`)
    #    must auto-trigger `enter_wsd_cooldown()` identically to manual `enter_wsd_cooldown()`!
    w_man = nn.Parameter(_det_randn((4, 4), seed=1501, dtype=torch.float64))
    w_dev = nn.Parameter(w_man.detach().clone())
    base_lr = 1.5e-2

    opt_man = ScheduleFreeMuonOptimizer(
        [w_man], lr=base_lr, weight_decay=0.0, modular_duality=True, use_polar_express=True
    )
    opt_dev = ScheduleFreeMuonOptimizer(
        [w_dev],
        lr=base_lr,
        weight_decay=0.0,
        modular_duality=True,
        use_polar_express=True,
        use_wsd_bema_tail=True,
    )

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for s in range(10):
            g_s = _det_randn((4, 4), seed=1600 + s, dtype=torch.float64)
            if s == 6:
                opt_man.enter_wsd_cooldown()
            if s >= 6:
                mult = compute_wsd_lr_multiplier(s, 10, warmup_frac=0.0, cooldown_frac=0.40)
                for grp in opt_man.param_groups:
                    grp["lr"] = base_lr * mult
                mult_t = torch.full((), mult, dtype=torch.float64)
                for grp in opt_dev.param_groups:
                    grp["lr"] = base_lr
                    grp["polyak_lr"] = base_lr
                    grp["_wd_lr_mult_t"] = mult_t
            w_man.grad = g_s.clone()
            w_dev.grad = g_s.clone()
            opt_man.step()
            opt_dev.step()
        opt_man.eval()
        opt_dev.eval()
    assert guard.total_syncs == 0
    assert torch.allclose(w_man.detach(), w_dev.detach(), rtol=1e-14, atol=1e-15)

    # 2) `from_mup(..., use_wsd_bema_tail=True)` + frozen parameter (`requires_grad=False`)
    class _MiniMuPNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_in = nn.Linear(8, 16)
            self.hidden = nn.Linear(16, 16, bias=False)
            self.frozen_bias = nn.Parameter(
                torch.full((16,), 3.25, dtype=torch.float32), requires_grad=False
            )
            self.alpha_head = nn.Linear(16, 2)

        def forward(self, x: Tensor) -> Tensor:
            h = torch.nn.functional.silu(self.enc_in(x) + self.frozen_bias)
            h = h + torch.nn.functional.silu(self.hidden(h))
            return self.alpha_head(h)

    net = _MiniMuPNet()
    frozen_orig = net.frozen_bias.detach().clone()
    opt_mup = ScheduleFreeMuonOptimizer.from_mup(
        net,
        base_width=8,
        width=16,
        base_lr=2e-3,
        weight_decay=1e-2,
        use_wsd_bema_tail=True,
        bema_kappa=0.5,
        bema_eta=0.35,
    )
    x_in = _det_randn((12, 8), seed=1700, dtype=torch.float32)
    y_in = _det_randn((12, 2), seed=1701, dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_mup:
        # Step-0 immediate enter_wsd_cooldown() before any step + frozen param invariance
        opt_mup.enter_wsd_cooldown()
        for _ in range(4):
            opt_mup.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(net(x_in), y_in).backward()
            opt_mup.step()
        opt_mup.eval()
        assert torch.equal(net.frozen_bias.detach(), frozen_orig)
        opt_mup.train()
        assert torch.equal(net.frozen_bias.detach(), frozen_orig)
    assert g_mup.total_syncs == 0


# ===========================================================================
# 7. `#1934` Strict IEEE `FP32`/`FP64` Guard on WSD + Tail BEMA
# ===========================================================================


def test_strict_1934_ieee_fp32_fp64_guard_rejects_sub_fp32_complex_autocast_and_tf32() -> None:
    # 1) Sub-FP32 (FP16 / BF16) and complex parameters rejected on use_wsd_bema_tail=True
    for bad_dt in (torch.float16, torch.bfloat16, torch.complex64, torch.complex128):
        p_bad = nn.Parameter(torch.ones((4, 4), dtype=bad_dt))
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            ScheduleFreeMuonOptimizer([p_bad], lr=1e-3, use_wsd_bema_tail=True)

    # Also rejected if constructed with use_wsd_bema_tail=False and enter_wsd_cooldown() called
    p_bf = nn.Parameter(torch.ones((4, 4), dtype=torch.bfloat16))
    opt_bf = ScheduleFreeMuonOptimizer([p_bf], lr=1e-3, use_wsd_bema_tail=False)
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        opt_bf.enter_wsd_cooldown()
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        opt_bf.reset_polyak_for_cooldown()

    # 2) Sub-FP32 gradient rejected during WSD+BEMA step()
    p_ok = nn.Parameter(torch.ones((4, 4), dtype=torch.float32))
    opt_ok = ScheduleFreeMuonOptimizer([p_ok], lr=1e-3, use_wsd_bema_tail=True)
    if hasattr(p_ok, "grad_dtype"):
        p_ok.grad_dtype = None
    p_ok.grad = torch.ones((4, 4), dtype=torch.bfloat16)  # mismatched sub-FP32 grad
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        opt_ok.step()
    p_ok.grad = None
    if hasattr(p_ok, "grad_dtype"):
        p_ok.grad_dtype = torch.float32
    p_ok.grad = torch.ones((4, 4), dtype=torch.float32)

    # 3) Active CPU BF16 autocast rejected during WSD+BEMA step / enter_wsd_cooldown / eval
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            opt_ok.step()
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            opt_ok.enter_wsd_cooldown()

    # 4) Mid-run TF32 backend knob mutation rejected
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            opt_ok.step()
    finally:
        _reset_ieee_knobs()


# ===========================================================================
# 8. Empirical Convergence Proof: Noisy Ill-Conditioned Valley + Regime Shift
# ===========================================================================


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_empirical_convergence_noisy_ill_conditioned_valley_and_regime_shift(
    dtype: torch.dtype,
) -> None:
    """Prove WSD (`1-sqrt` cooldown) + Cooldown-Reset BEMA strictly beats pinned-Polyak legacy.

    Benchmark geometry (`#3038` / `#3041`):
      - Rotated ill-conditioned quadratic river-valley (`d = 16`, singular spectrum `0.5 .. 25.0`,
        Hessian condition number `kappa(H) = (25.0 / 0.5)^2 = 2,500`) optimizing BOTH a `2D`
        Spectral-Muon (`PolarExpress`, `modular_duality=True`) matrix `W` and a `1D` `SF-AdamW`
        vector `b`.
      - Non-stationary regime shift at `t_shift = 0.40 * T` (modeling pre-cooldown historical era
        drift + transverse valley-wall oscillations under stochastic observation noise).
      - `5%` linear warmup, `75%` constant-LR stable phase, `20%` `1-sqrt` WSD cooldown.
    """
    d = 16
    total_steps = 200
    t_shift = 80
    warmup_frac = 0.05
    cooldown_frac = 0.20
    t_cool = compute_wsd_cooldown_start_step(
        total_steps, warmup_frac=warmup_frac, cooldown_frac=cooldown_frac
    )
    assert t_cool == 160
    base_lr = 0.025

    losses_legacy_unpinned: list[float] = []
    losses_legacy_pinned: list[float] = []
    losses_wsd_bema: list[float] = []

    for seed in range(6):
        q_64 = _orthogonal_matrix_fp64(d, seed=1000 + seed)
        s_64 = torch.logspace(math.log10(0.5), math.log10(25.0), d, dtype=torch.float64)
        a_mat = (q_64 @ torch.diag(s_64) @ q_64.T).to(dtype=dtype)
        s_vec = s_64.to(dtype=dtype)

        scale = 0.25 / math.sqrt(float(d))
        w_early = (_det_randn((d, d), seed=1100 + seed, dtype=torch.float64) * scale).to(
            dtype=dtype
        )
        w_late = (
            -0.8 * w_early.to(dtype=torch.float64)
            + _det_randn((d, d), seed=1200 + seed, dtype=torch.float64) * scale
        ).to(dtype=dtype)
        b_early = (_det_randn((d,), seed=1300 + seed, dtype=torch.float64) * scale).to(dtype=dtype)
        b_late = (
            -0.8 * b_early.to(dtype=torch.float64)
            + _det_randn((d,), seed=1400 + seed, dtype=torch.float64) * scale
        ).to(dtype=dtype)

        noise_w_seq = [
            (_det_randn((d, d), seed=20_000 + 200 * seed + s, dtype=torch.float64) * 0.015).to(
                dtype=dtype
            )
            for s in range(total_steps)
        ]
        noise_b_seq = [
            (_det_randn((d,), seed=40_000 + 200 * seed + s, dtype=torch.float64) * 0.015).to(
                dtype=dtype
            )
            for s in range(total_steps)
        ]

        def _eval_clean_test_loss(
            w_p: Tensor,
            b_p: Tensor,
            *,
            w_ref: Tensor = w_late,
            b_ref: Tensor = b_late,
            a_ref: Tensor = a_mat,
            s_ref: Tensor = s_vec,
        ) -> float:
            dw = (w_p.to(dtype=torch.float64) - w_ref.to(dtype=torch.float64)) @ a_ref.to(
                dtype=torch.float64
            )
            db = (b_p.to(dtype=torch.float64) - b_ref.to(dtype=torch.float64)) * s_ref.to(
                dtype=torch.float64
            )
            return 0.5 * float(dw.pow(2).sum() + db.pow(2).sum())

        for variant in ("legacy_unpinned", "legacy_pinned", "wsd_bema"):
            w = nn.Parameter(torch.zeros((d, d), dtype=dtype))
            b = nn.Parameter(torch.zeros((d,), dtype=dtype))
            use_bema = variant == "wsd_bema"
            opt = ScheduleFreeMuonOptimizer(
                [
                    {"params": [w], "lr": base_lr, "weight_decay": 0.0, "use_muon": True},
                    {"params": [b], "lr": base_lr, "weight_decay": 0.0, "use_muon": False},
                ],
                warmup_steps=0,
                muon_momentum=0.85,
                nesterov_muon=True,
                modular_duality=True,
                use_polar_express=True,
                use_wsd_bema_tail=use_bema,
                bema_kappa=0.5,
                bema_eta=0.5,
                bema_lag_scale=1.0,
            )

            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as run_guard:
                for s in range(total_steps):
                    mult = compute_wsd_lr_multiplier(
                        s,
                        total_steps,
                        warmup_frac=warmup_frac,
                        cooldown_frac=cooldown_frac,
                        decay_shape="1-sqrt",
                        min_lr_ratio=0.05,
                    )
                    for grp in opt.param_groups:
                        grp["lr"] = base_lr * mult
                        if s >= t_cool and variant == "legacy_pinned":
                            grp["polyak_lr"] = base_lr

                    w_tgt = w_early if s < t_shift else w_late
                    b_tgt = b_early if s < t_shift else b_late
                    opt.zero_grad(set_to_none=True)
                    diff_w = (w - w_tgt + noise_w_seq[s]) @ a_mat
                    diff_b = (b - b_tgt + noise_b_seq[s]) * s_vec
                    loss = 0.5 * (diff_w.pow(2).sum() + diff_b.pow(2).sum())
                    loss.backward()
                    opt.step()

                opt.eval()
            assert run_guard.total_syncs == 0
            assert run_guard.cusolver_sync_hits == {}
            assert run_guard.clean is True

            final_loss = _eval_clean_test_loss(w.detach(), b.detach())
            if variant == "legacy_unpinned":
                losses_legacy_unpinned.append(final_loss)
            elif variant == "legacy_pinned":
                losses_legacy_pinned.append(final_loss)
            else:
                losses_wsd_bema.append(final_loss)

    # Every single seed AND mean must show strict test-loss compression vs BOTH legacy modes!
    for seed_idx, (l_unp, l_pin, l_bema) in enumerate(
        zip(losses_legacy_unpinned, losses_legacy_pinned, losses_wsd_bema, strict=True)
    ):
        assert l_bema < l_pin * 0.35, (
            f"Seed {seed_idx} ({dtype}): WSD+BEMA {l_bema:.4f} not < 0.35 * pinned {l_pin:.4f}"
        )
        assert l_bema < l_unp * 0.65, (
            f"Seed {seed_idx} ({dtype}): WSD+BEMA {l_bema:.4f} not < 0.65 * unpinned {l_unp:.4f}"
        )

    mean_unpinned = sum(losses_legacy_unpinned) / len(losses_legacy_unpinned)
    mean_pinned = sum(losses_legacy_pinned) / len(losses_legacy_pinned)
    mean_bema = sum(losses_wsd_bema) / len(losses_wsd_bema)
    assert mean_bema < mean_pinned * 0.25, (
        f"Mean ({dtype}) WSD+BEMA {mean_bema:.4f} not < 0.25 * legacy pinned {mean_pinned:.4f}"
    )
    assert mean_bema < mean_unpinned * 0.50, (
        f"Mean ({dtype}) WSD+BEMA {mean_bema:.4f} not < 0.50 * legacy unpinned {mean_unpinned:.4f}"
    )


# ===========================================================================
# 9. Pass-2 Audit Closures (`#3057`, `#3059`) & `#3065` Top-1..3 Breakthroughs
# ===========================================================================


class _AllocAndDispatchCounter(TorchDispatchMode):
    """Exact ATen dispatch & new-storage byte counter (`FP32` vs `FP64`)."""

    def __init__(self) -> None:
        super().__init__()
        self.ops: int = 0
        self.fp64_bytes: int = 0
        self.fp32_bytes: int = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = kwargs or {}
        self.ops += 1
        in_ptrs: set[int] = set()
        for a in args:
            if isinstance(a, Tensor):
                in_ptrs.add(a.untyped_storage().data_ptr())
            elif isinstance(a, (list, tuple)):
                for t in a:
                    if isinstance(t, Tensor):
                        in_ptrs.add(t.untyped_storage().data_ptr())
        for v in kw.values():
            if isinstance(v, Tensor):
                in_ptrs.add(v.untyped_storage().data_ptr())
        out = func(*args, **kw)

        def _record(t: Any) -> None:
            if isinstance(t, Tensor):
                ptr = t.untyped_storage().data_ptr()
                if ptr not in in_ptrs:
                    nb = t.untyped_storage().nbytes()
                    if t.dtype == torch.float64:
                        self.fp64_bytes += nb
                    elif t.dtype == torch.float32:
                        self.fp32_bytes += nb

        if isinstance(out, Tensor):
            _record(out)
        elif isinstance(out, (list, tuple)):
            for item in out:
                _record(item)
        return out


def test_p0_1_atomic_nan_and_found_inf_rollback_before_at_and_during_cooldown() -> None:
    """Close `#3057`/`#3059` `[P0-1]`: atomic NaN & `found_inf` rollback at all cooldown phases."""
    # Repro 1A: External LR drop (`1e-2 -> 5e-3`) on a rejected `found_inf=True` or `NaN` step
    # MUST NOT wipe `weight_sum`, overwrite `x`/`z`, flip `_in_wsd_cooldown`, or corrupt `eval()`.
    p_ext = nn.Parameter(_det_randn((4, 4), seed=2101, dtype=torch.float64))
    p_ref = nn.Parameter(p_ext.detach().clone())
    base_lr = 1.0e-2
    opt_ext = ScheduleFreeMuonOptimizer(
        [p_ext],
        lr=base_lr,
        weight_decay=1e-3,
        muon_momentum=0.85,
        modular_duality=True,
        use_polar_express=True,
        use_wsd_bema_tail=True,
    )
    opt_ref = ScheduleFreeMuonOptimizer(
        [p_ref],
        lr=base_lr,
        weight_decay=1e-3,
        muon_momentum=0.85,
        modular_duality=True,
        use_polar_express=True,
        use_wsd_bema_tail=True,
    )

    for s in range(4):
        g = _det_randn((4, 4), seed=2110 + s, dtype=torch.float64)
        p_ext.grad = g.clone()
        p_ref.grad = g.clone()
        opt_ext.step()
        opt_ref.step()

    wsum_pre = float(opt_ext.state[p_ext]["weight_sum"])
    step_pre = int(opt_ext.state[p_ext]["step"])
    x_pre = opt_ext.state[p_ext]["x"].detach().clone()
    z_pre = opt_ext.state[p_ext]["z"].detach().clone()
    y_pre = p_ext.detach().clone()
    assert wsum_pre > 0.0
    assert step_pre == 4

    # Drop LR into cooldown on TWO rejected steps (`found_inf=True` and direct `NaN` grad)
    for grp in opt_ext.param_groups:
        grp["lr"] = 5.0e-3
    p_ext.grad = _det_randn((4, 4), seed=2150, dtype=torch.float64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_rej:
        step_optimizer_zero_sync_guarded(opt_ext, found_inf=torch.ones((), dtype=torch.bool))
        g_nan = _det_randn((4, 4), seed=2151, dtype=torch.float64)
        g_nan[1, 2] = float("nan")
        p_ext.grad = g_nan
        opt_ext.step()  # direct step(found_inf=None) with NaN grad!
    assert g_rej.total_syncs == 0

    assert opt_ext._in_wsd_cooldown is False
    assert int(opt_ext.state[p_ext]["step"]) == step_pre
    assert float(opt_ext.state[p_ext]["weight_sum"]) == wsum_pre
    assert torch.equal(opt_ext.state[p_ext]["x"], x_pre)
    assert torch.equal(opt_ext.state[p_ext]["z"], z_pre)
    assert torch.equal(p_ext.detach(), y_pre)
    opt_ext.eval()
    assert torch.equal(p_ext.detach(), x_pre)
    opt_ext.train()
    assert torch.equal(p_ext.detach(), y_pre)

    # Next clean cooldown step MUST enter cooldown, reset weight_sum, and match clean reference!
    for grp in opt_ref.param_groups:
        grp["lr"] = 5.0e-3
    for k in range(3):
        gk = _det_randn((4, 4), seed=2160 + k, dtype=torch.float64)
        p_ext.grad = gk.clone()
        p_ref.grad = gk.clone()
        opt_ext.step()
        opt_ref.step()
    assert torch.equal(p_ext.detach(), p_ref.detach())
    opt_ext.eval()
    opt_ref.eval()
    assert torch.equal(p_ext.detach(), p_ref.detach())

    # Repro 1B: `wsd_total_steps=10` (`t_cool=8`) with single-param NaN on a 2-param model at
    # exact `step == 8` (`found_inf=None`): healthy param enters at step 8, poisoned param skips
    # step 8 cleanly and enters cooldown on its next healthy step 9 (NEVER stuck at step-0 anchor!).
    w_m = nn.Parameter(_det_randn((4, 4), seed=2201, dtype=torch.float64))
    b_m = nn.Parameter(_det_randn((4,), seed=2202, dtype=torch.float64))
    b0_init = b_m.detach().clone()
    opt_wsd = ScheduleFreeMuonOptimizer(
        [w_m, b_m],
        lr=1.5e-2,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        wsd_total_steps=10,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.20,
    )
    for s in range(8):
        w_m.grad = _det_randn((4, 4), seed=2210 + 2 * s, dtype=torch.float64)
        b_m.grad = _det_randn((4,), seed=2211 + 2 * s, dtype=torch.float64)
        opt_wsd.step()

    b_at_tcool = b_m.detach().clone()
    b_wsum_tcool = float(opt_wsd.state[b_m]["weight_sum"])
    assert not torch.allclose(b_at_tcool, b0_init)

    # Step 8 (t_cool): w_m is finite, b_m has NaN!
    w_m.grad = _det_randn((4, 4), seed=2250, dtype=torch.float64)
    b_bad = _det_randn((4,), seed=2251, dtype=torch.float64)
    b_bad[0] = float("nan")
    b_m.grad = b_bad
    opt_wsd.step()

    assert int(opt_wsd.state[b_m]["step"]) == 8
    assert float(opt_wsd.state[b_m]["weight_sum"]) == b_wsum_tcool
    assert torch.equal(b_m.detach(), b_at_tcool)

    # Step 9: b_m is healthy -> b_m MUST now reset weight_sum and anchor at `b_at_tcool`!
    w_m.grad = _det_randn((4, 4), seed=2252, dtype=torch.float64)
    b_m.grad = _det_randn((4,), seed=2253, dtype=torch.float64)
    opt_wsd.step()
    assert math.isclose(float(opt_wsd.state[b_m]["weight_sum"]), (1.5e-2) ** 2, rel_tol=1e-12)
    assert torch.equal(opt_wsd.state[b_m]["bema_anchor"], b_at_tcool)


@given(
    total_steps=st.integers(min_value=6, max_value=14),
    nan_pos=st.integers(min_value=0, max_value=14),
    use_found_inf=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=28)
def test_property_p0_1_nan_at_any_step_never_corrupts_or_skips_cooldown(
    total_steps: int,
    nan_pos: int,
    use_found_inf: bool,
) -> None:
    """Injected-NaN Transparency Invariant: a rejected step at ANY index is an exact identity."""
    inj_idx = nan_pos % (total_steps + 1)
    w_clean = nn.Parameter(_det_randn((4, 4), seed=2301, dtype=torch.float64))
    b_clean = nn.Parameter(_det_randn((4,), seed=2302, dtype=torch.float64))
    w_noisy = nn.Parameter(w_clean.detach().clone())
    b_noisy = nn.Parameter(b_clean.detach().clone())

    kw: dict[str, Any] = dict(
        lr=1.5e-2,
        weight_decay=1e-3,
        muon_momentum=0.80,
        modular_duality=True,
        use_polar_express=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=total_steps,
        wsd_warmup_frac=0.15,
        wsd_cooldown_frac=0.30,
    )
    opt_clean = ScheduleFreeMuonOptimizer([w_clean, b_clean], **kw)
    opt_noisy = ScheduleFreeMuonOptimizer([w_noisy, b_noisy], **kw)

    clean_grads = [
        (
            _det_randn((4, 4), seed=2400 + 2 * i, dtype=torch.float64),
            _det_randn((4,), seed=2401 + 2 * i, dtype=torch.float64),
        )
        for i in range(total_steps)
    ]

    for gw, gb in clean_grads:
        w_clean.grad, b_clean.grad = gw.clone(), gb.clone()
        opt_clean.step()

    c_ptr = 0
    for slot in range(total_steps + 1):
        if slot == inj_idx:
            if use_found_inf:
                w_noisy.grad = _det_randn((4, 4), seed=2598, dtype=torch.float64)
                b_noisy.grad = _det_randn((4,), seed=2599, dtype=torch.float64)
                opt_noisy.step(found_inf=torch.ones((), dtype=torch.bool))
            else:
                gw_bad = _det_randn((4, 4), seed=2598, dtype=torch.float64)
                gb_bad = _det_randn((4,), seed=2599, dtype=torch.float64)
                gw_bad[0, 0] = float("nan")
                gb_bad[0] = float("inf")
                w_noisy.grad, b_noisy.grad = gw_bad, gb_bad
                opt_noisy.step()
        else:
            gw, gb = clean_grads[c_ptr]
            c_ptr += 1
            w_noisy.grad, b_noisy.grad = gw.clone(), gb.clone()
            opt_noisy.step()

    assert torch.equal(w_clean.detach(), w_noisy.detach())
    assert torch.equal(b_clean.detach(), b_noisy.detach())
    opt_clean.eval()
    opt_noisy.eval()
    assert torch.equal(w_clean.detach(), w_noisy.detach())
    assert torch.equal(b_clean.detach(), b_noisy.detach())


def test_p0_2_state_dict_pre_cooldown_wsd_schedule_sticky_latch_rollback_and_custom_param_ids() -> (
    None
):
    """Close `#3057`/`#3059` `[P0-2 / B-P2-4]`: pre-cooldown `state_dict`, rollback & param IDs."""
    # 1) Pre-cooldown save/load under `wsd_total_steps` into a default-constructed optimizer
    w1 = nn.Parameter(_det_randn((4, 4), seed=2601, dtype=torch.float64))
    b1 = nn.Parameter(_det_randn((4,), seed=2602, dtype=torch.float64))
    opt1 = ScheduleFreeMuonOptimizer(
        [w1, b1],
        lr=2.0e-2,
        weight_decay=1e-3,
        muon_momentum=0.85,
        use_polar_express=True,
        use_wsd_bema_tail=True,
        bema_kappa=0.60,
        bema_eta=0.45,
        bema_lag_scale=0.90,
        bema_rho=6.0,
        wsd_total_steps=12,
        wsd_warmup_frac=0.25,
        wsd_cooldown_frac=0.25,
        wsd_decay_shape="1-sqrt",
        wsd_min_lr_ratio=0.05,
    )
    grads_all = [
        (
            _det_randn((4, 4), seed=2620 + 2 * s, dtype=torch.float64),
            _det_randn((4,), seed=2621 + 2 * s, dtype=torch.float64),
        )
        for s in range(12)
    ]
    for s in range(4):
        w1.grad, b1.grad = grads_all[s][0].clone(), grads_all[s][1].clone()
        opt1.step()

    sd_precool = copy.deepcopy(opt1.state_dict())
    w_saved_4 = w1.detach().clone()
    b_saved_4 = b1.detach().clone()

    # Load pre-cooldown checkpoint into a fresh DEFAULT optimizer (`use_wsd_bema_tail=False`)
    w2 = nn.Parameter(w_saved_4.clone())
    b2 = nn.Parameter(b_saved_4.clone())
    opt2 = ScheduleFreeMuonOptimizer(
        [w2, b2],
        lr=2.0e-2,
        weight_decay=1e-3,
        muon_momentum=0.85,
        use_polar_express=True,
    )
    opt2.load_state_dict(sd_precool)
    assert opt2.use_wsd_bema_tail is True
    assert opt2.wsd_total_steps == 12
    assert opt2.bema_rho == 6.0

    for s in range(4, 12):
        gw, gb = grads_all[s]
        w1.grad, b1.grad = gw.clone(), gb.clone()
        w2.grad, b2.grad = gw.clone(), gb.clone()
        opt1.step()
        opt2.step()

    assert torch.equal(w1.detach(), w2.detach())
    assert torch.equal(b1.detach(), b2.detach())
    opt1.eval()
    opt2.eval()
    assert torch.equal(w1.detach(), w2.detach())
    assert torch.equal(b1.detach(), b2.detach())
    opt1.train()

    # 2) Rolling an ALREADY-IN-COOLDOWN optimizer back to a pre-cooldown `state_dict` MUST clear
    #    sticky `_in_wsd_cooldown` / `_bema_active` latches!
    w_rb = nn.Parameter(_det_randn((4, 4), seed=2690, dtype=torch.float64))
    opt_rb = ScheduleFreeMuonOptimizer([w_rb], lr=1e-2, use_wsd_bema_tail=True)
    w_rb.grad = _det_randn((4, 4), seed=2691, dtype=torch.float64)
    opt_rb.step()
    sd_rb_pre = copy.deepcopy(opt_rb.state_dict())
    w_rb_pre = w_rb.detach().clone()

    opt_rb.enter_wsd_cooldown()
    assert opt_rb._in_wsd_cooldown is True
    assert opt_rb._bema_active is True

    w_rb.data.copy_(w_rb_pre)
    opt_rb.load_state_dict(sd_rb_pre)
    assert opt_rb._in_wsd_cooldown is False
    assert opt_rb._bema_active is False

    # 3) `[B-P2-4]` Custom non-0..N-1 param IDs in `state_dict` preserve `float64` `weight_sum`
    precise_ws = 1.2345678901234567e-5
    sd_custom = copy.deepcopy(sd_rb_pre)
    old_id = sd_custom["param_groups"][0]["params"][0]
    sd_custom["param_groups"][0]["params"] = [777]
    sd_custom["state"][777] = sd_custom["state"].pop(old_id)
    sd_custom["state"][777]["weight_sum"] = torch.full((), precise_ws, dtype=torch.float64)
    opt_rb.load_state_dict(sd_custom)
    assert opt_rb.state[w_rb]["weight_sum"].dtype == torch.float64
    assert float(opt_rb.state[w_rb]["weight_sum"]) == precise_ws


def test_p1_1_p1_2_inference_mode_safety_and_frozen_param_zero_bloat_no_clobber() -> None:
    """Close `#3057`/`#3059` `[P1-1/P1-2]`: `inference_mode()` & frozen `requires_grad=False`."""
    p_tr = nn.Parameter(_det_randn((4, 4), seed=2701, dtype=torch.float32))
    p_fr = nn.Parameter(torch.full((4,), 7.5, dtype=torch.float32), requires_grad=False)
    opt = ScheduleFreeMuonOptimizer(
        [p_tr, p_fr],
        lr=1e-2,
        weight_decay=1e-3,
        use_wsd_bema_tail=True,
    )

    # Step once before inference_mode
    (0.5 * p_tr.pow(2).sum()).backward()
    opt.step()
    assert len(opt.state[p_fr]) == 0

    # Call reset_polyak_for_cooldown(), enter_wsd_cooldown(), eval(), train() inside inference_mode!
    with torch.inference_mode():
        opt.reset_polyak_for_cooldown()
        opt.enter_wsd_cooldown()
        opt.eval()
        opt.train()

    # Frozen parameter STILL has 0 optimizer state tensors allocated!
    assert len(opt.state[p_fr]) == 0

    # Subsequent normal training step outside inference_mode MUST NOT crash on inference tensor
    opt.zero_grad(set_to_none=True)
    (0.5 * p_tr.pow(2).sum()).backward()
    opt.step()
    assert torch.isfinite(p_tr).all()

    # External mutation of frozen param MUST NOT be clobbered by eval()/train()
    with torch.no_grad():
        p_fr.fill_(99.0)
    opt.eval()
    assert torch.equal(p_fr.detach(), torch.full((4,), 99.0, dtype=torch.float32))
    opt.train()
    assert torch.equal(p_fr.detach(), torch.full((4,), 99.0, dtype=torch.float32))


@given(
    total_steps=st.integers(min_value=1, max_value=150),
    warmup_frac=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
    rem_frac=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_lr_ratio=st.floats(min_value=0.01, max_value=0.25, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=50)
def test_property_wsd_cooldown_floor_guarantees_nonempty_cooldown_and_exact_endpoint(
    total_steps: int,
    warmup_frac: float,
    rem_frac: float,
    min_lr_ratio: float,
) -> None:
    """Whenever `cooldown_frac > 0`, `t_cool < total_steps` and endpoint == `min_lr_ratio`."""
    cooldown_frac = max(1e-4, min(1.0 - warmup_frac, rem_frac * (1.0 - warmup_frac)))
    if cooldown_frac <= 0.0 or warmup_frac + cooldown_frac > 1.0:
        return
    t_cool = compute_wsd_cooldown_start_step(
        total_steps, warmup_frac=warmup_frac, cooldown_frac=cooldown_frac
    )
    assert 0 <= t_cool < total_steps
    end_mult = compute_wsd_lr_multiplier(
        total_steps - 1,
        total_steps,
        warmup_frac=warmup_frac,
        cooldown_frac=cooldown_frac,
        decay_shape="1-sqrt",
        min_lr_ratio=min_lr_ratio,
    )
    assert math.isclose(end_mult, min_lr_ratio, rel_tol=1e-12, abs_tol=1e-12)


def test_p1_2_p1_3_wsd_warmup_polyak_parity_sparse_grad_sync_and_group_overrides() -> None:
    """Close `[P1-2 / P1-3 / B-P2-3]`: warmup Polyak, double-warmup, sparse sync & overrides."""
    # 1) Explicit `(10, warmup_frac=0.99, cooldown_frac=0.01)` counterexample from `#3057`/`#3059`
    assert compute_wsd_cooldown_start_step(10, warmup_frac=0.99, cooldown_frac=0.01) == 9
    assert math.isclose(
        compute_wsd_lr_multiplier(9, 10, warmup_frac=0.99, cooldown_frac=0.01, min_lr_ratio=0.05),
        0.05,
        rel_tol=1e-12,
    )

    # 2) Double-warmup fail-closed ValueError
    p_dw = nn.Parameter(torch.ones((4, 4), dtype=torch.float32))
    with pytest.raises(ValueError, match="Cannot combine warmup_steps"):
        ScheduleFreeMuonOptimizer(
            [p_dw],
            lr=1e-3,
            warmup_steps=5,
            wsd_total_steps=20,
            wsd_warmup_frac=0.10,
        )

    # 3) `wsd_total_steps` with `wsd_warmup_frac > 0` matches external WSD schedule loop in FP64!
    total_steps = 20
    wf = 0.20
    cf = 0.25
    base_lr = 2.0e-2
    w_bi = nn.Parameter(_det_randn((4, 4), seed=2801, dtype=torch.float64))
    b_bi = nn.Parameter(_det_randn((4,), seed=2802, dtype=torch.float64))
    w_ex = nn.Parameter(w_bi.detach().clone())
    b_ex = nn.Parameter(b_bi.detach().clone())

    opt_bi = ScheduleFreeMuonOptimizer(
        [w_bi, b_bi],
        lr=base_lr,
        weight_decay=1e-3,
        muon_momentum=0.80,
        use_polar_express=True,
        use_wsd_bema_tail=True,
        bema_rho=4.0,
        wsd_total_steps=total_steps,
        wsd_warmup_frac=wf,
        wsd_cooldown_frac=cf,
    )
    opt_ex = ScheduleFreeMuonOptimizer(
        [w_ex, b_ex],
        lr=base_lr,
        weight_decay=1e-3,
        muon_momentum=0.80,
        use_polar_express=True,
        use_wsd_bema_tail=True,
        bema_rho=4.0,
    )
    for s in range(total_steps):
        mult = compute_wsd_lr_multiplier(s, total_steps, warmup_frac=wf, cooldown_frac=cf)
        for grp in opt_ex.param_groups:
            grp["lr"] = base_lr * mult
        gw = _det_randn((4, 4), seed=2820 + 2 * s, dtype=torch.float64)
        gb = _det_randn((4,), seed=2821 + 2 * s, dtype=torch.float64)
        w_bi.grad, b_bi.grad = gw.clone(), gb.clone()
        w_ex.grad, b_ex.grad = gw.clone(), gb.clone()
        opt_bi.step()
        opt_ex.step()
        if s == 2:  # verify mid-warmup Polyak x_t parity too!
            opt_bi.eval()
            opt_ex.eval()
            assert torch.allclose(w_bi.detach(), w_ex.detach(), rtol=1e-13, atol=1e-14)
            assert torch.allclose(b_bi.detach(), b_ex.detach(), rtol=1e-13, atol=1e-14)
            opt_bi.train()
            opt_ex.train()

    assert torch.allclose(w_bi.detach(), w_ex.detach(), rtol=1e-13, atol=1e-14)
    assert torch.allclose(b_bi.detach(), b_ex.detach(), rtol=1e-13, atol=1e-14)
    opt_bi.eval()
    opt_ex.eval()
    assert torch.allclose(w_bi.detach(), w_ex.detach(), rtol=1e-13, atol=1e-14)
    assert torch.allclose(b_bi.detach(), b_ex.detach(), rtol=1e-13, atol=1e-14)

    # 4) Sparse `p_sparse.grad = None` on early steps enters cooldown in lockstep with dense params!
    p_dense = nn.Parameter(torch.zeros((4,), dtype=torch.float64))
    p_sparse = nn.Parameter(torch.zeros((4,), dtype=torch.float64))
    opt_sp = ScheduleFreeMuonOptimizer(
        [p_dense, p_sparse],
        lr=1.0e-1,
        betas=(0.9, 0.0),
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        wsd_total_steps=5,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.40,  # t_cool = 3 (steps 0,1,2 stable; steps 3,4 cooldown)
    )
    for s in range(5):
        p_dense.grad = torch.ones((4,), dtype=torch.float64)
        p_sparse.grad = None if s < 2 else torch.ones((4,), dtype=torch.float64)
        opt_sp.step()
        if s == 3:
            # Step 3 is cooldown step 1 (`k = 1`): BOTH dense & sparse must have entered cooldown!
            assert int(opt_sp.state[p_dense]["bema_step"]) == 1
            assert int(opt_sp.state[p_sparse]["bema_step"]) == 1

    # 5) Per-group `bema_*` validation (fail-closed) & preservation of valid per-group overrides!
    p_g1 = nn.Parameter(_det_randn((4,), seed=2881, dtype=torch.float64))
    p_g2 = nn.Parameter(p_g1.detach().clone())
    with pytest.raises(ValueError, match="bema_kappa must be a finite float in"):
        ScheduleFreeMuonOptimizer(
            [{"params": [p_g1], "bema_kappa": float("nan")}],
            lr=1e-2,
            use_wsd_bema_tail=False,
        )
    with pytest.raises(ValueError, match="bema_rho must be a finite float > 0"):
        ScheduleFreeMuonOptimizer(
            [{"params": [p_g1], "bema_rho": -2.0}],
            lr=1e-2,
            use_wsd_bema_tail=True,
        )

    opt_ovr = ScheduleFreeMuonOptimizer(
        [
            {"params": [p_g1], "bema_eta": 0.25, "bema_rho": 2.0},
            {"params": [p_g2], "bema_eta": 0.85, "bema_rho": 20.0},
        ],
        lr=1e-2,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        bema_eta=0.50,
        bema_rho=5.0,
    )
    assert opt_ovr.param_groups[0]["bema_eta"] == 0.25
    assert opt_ovr.param_groups[0]["bema_rho"] == 2.0
    assert opt_ovr.param_groups[1]["bema_eta"] == 0.85
    assert opt_ovr.param_groups[1]["bema_rho"] == 20.0
    opt_ovr.enter_wsd_cooldown()
    for _ in range(3):
        p_g1.grad = torch.ones((4,), dtype=torch.float64)
        p_g2.grad = torch.ones((4,), dtype=torch.float64)
        opt_ovr.step()
    opt_ovr.eval()
    assert not torch.allclose(p_g1.detach(), p_g2.detach())
    opt_ovr.train()
    opt_ovr.param_groups[0]["bema_eta"] = float("nan")
    with pytest.raises(ValueError, match="bema_eta must be a finite float in"):
        opt_ovr.eval()

    # 6) Persistent `_wd_lr_mult_t = 1.0` at step 0 and 1-ULP FP32 LR jitter do NOT false-trigger!
    p_jit = nn.Parameter(_det_randn((4, 4), seed=2890, dtype=torch.float32))
    opt_jit = ScheduleFreeMuonOptimizer([p_jit], lr=1e-2, use_wsd_bema_tail=True)
    mult_buf = torch.ones((), dtype=torch.float64)
    opt_jit.param_groups[0]["_wd_lr_mult_t"] = mult_buf
    for s in range(3):
        # Apply 1-ULP FP32 (`1 - 1e-7`) jitter on step 2 -> must NOT trigger cooldown!
        opt_jit.param_groups[0]["lr"] = 1e-2 * (1.0 - 1e-7) if s == 2 else 1e-2
        p_jit.grad = _det_randn((4, 4), seed=2891 + s, dtype=torch.float32)
        opt_jit.step()
    if "bema_entered" in opt_jit.state[p_jit]:
        assert bool(opt_jit.state[p_jit]["bema_entered"]) is False
    # Now drop device multiplier `< 1 - 1e-6` -> triggers cooldown cleanly on device (`0` syncs!)
    mult_buf.fill_(0.5)
    p_jit.grad = _det_randn((4, 4), seed=2899, dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_jit:
        opt_jit.step()
    assert g_jit.total_syncs == 0
    assert bool(opt_jit.state[p_jit]["bema_entered"]) is True


def test_top1_newtonschulz5_zero_fp64_slab_extreme_scales_and_accuracy() -> None:
    """Verify `#3065` Top-1: `0.00x` FP64 slab, `max_diff <= 1e-6` (`1e-35..1e35`), `0` syncs."""
    g_batch = _det_randn((14, 64, 64), seed=3001, dtype=torch.float32)
    in_bytes = g_batch.numel() * g_batch.element_size()

    for use_pe in (True, False):
        with (
            ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as sync_g,
            _AllocAndDispatchCounter() as mem_c,
        ):
            out = zeropower_via_newtonschulz5(g_batch, steps=5, use_polar_express=use_pe)
        assert sync_g.total_syncs == 0
        assert sync_g.clean is True
        assert out.shape == g_batch.shape
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        # Scalar FP64 norm accumulator uses <= 128 bytes (`0.00056x`), NEVER a `30.0x` FP64 slab!
        assert mem_c.fp64_bytes <= 512, f"Unexpected FP64 slab allocation: {mem_c.fp64_bytes} B"
        assert mem_c.fp32_bytes <= int(2.5 * in_bytes), (
            f"Excessive FP32 churn: {mem_c.fp32_bytes / in_bytes:.2f}x"
        )

    # Extreme scale accuracy sweep `1e-35 .. 1e+35` (plus subnormal `1e-40`) vs FP64 reference
    base_shapes = ((24, 24), (36, 16), (16, 36), (7, 20, 28))
    for si, shp in enumerate(base_shapes):
        g64_base = _det_randn(shp, seed=3100 + si, dtype=torch.float64)
        ref64 = zeropower_via_newtonschulz5(g64_base, steps=5, use_polar_express=True).to(
            dtype=torch.float32
        )
        for scale in (1e-35, 1e-20, 1e-6, 1.0, 1e6, 1e20, 1e35):
            g32 = (g64_base * scale).to(dtype=torch.float32)
            out32 = zeropower_via_newtonschulz5(g32, steps=5, use_polar_express=True)
            max_diff = float((out32 - ref64).abs().max())
            assert max_diff <= 1e-6, f"Shape {shp} scale {scale:.0e}: max_diff={max_diff:.3e}"
        # Subnormal FP32 (`1e-40`) must stay 100% finite (no 1/amax overflow!)
        g_sub = (g64_base * 1e-40).to(dtype=torch.float32)
        out_sub = zeropower_via_newtonschulz5(g_sub, steps=5, use_polar_express=True)
        assert torch.isfinite(out_sub).all()

    # Exact 0.0 on zero matrices (even when `eps=0.0`!) & per-slice NaN isolation in 3D batches
    z0 = torch.zeros((6, 16, 16), dtype=torch.float32)
    uz0 = zeropower_via_newtonschulz5(z0, steps=5, eps=0.0, use_polar_express=True)
    assert torch.equal(uz0, z0)
    for bad_eps in (-1e-7, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="eps debe ser un float finito >= 0"):
            zeropower_via_newtonschulz5(z0, steps=5, eps=bad_eps)

    g_mix = _det_randn((6, 12, 12), seed=3200, dtype=torch.float32)
    ref_clean = zeropower_via_newtonschulz5(g_mix.clone(), steps=5, use_polar_express=True)
    g_mix[1, 0, 0] = float("nan")
    g_mix[4, 2, 3] = float("inf")
    out_mix = zeropower_via_newtonschulz5(g_mix, steps=5, use_polar_express=True)
    assert torch.isnan(out_mix[1]).all()
    assert torch.isnan(out_mix[4]).all()
    for clean_idx in (0, 2, 3, 5):
        assert torch.equal(out_mix[clean_idx], ref_clean[clean_idx])


@given(
    log10_scale=st.floats(min_value=-35.0, max_value=35.0, allow_nan=False, allow_infinity=False),
    use_pe=st.booleans(),
    tall=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_property_top1_newtonschulz5_scale_invariance_and_fp64_parity(
    log10_scale: float,
    use_pe: bool,
    tall: bool,
) -> None:
    shp = (20, 12) if tall else (12, 20)
    g64 = _det_randn(shp, seed=3301, dtype=torch.float64)
    ref = zeropower_via_newtonschulz5(g64, steps=5, use_polar_express=use_pe).to(torch.float32)
    scale = 10.0**log10_scale
    g32 = (g64 * scale).to(dtype=torch.float32)
    out32 = zeropower_via_newtonschulz5(g32, steps=5, use_polar_express=use_pe)
    assert torch.isfinite(out32).all()
    assert float((out32 - ref).abs().max()) <= 1e-6


def test_top2_top3_lazy_bema_byte_budget_and_aten_dispatch_fusion() -> None:
    """Verify `#3065` Top-2 (`_foreach` fusion) & Top-3 (`20 B/p` pre-cool, `28 B/p` cool)."""

    def _opt_bytes_per_param(opt: ScheduleFreeMuonOptimizer, ps: list[nn.Parameter]) -> float:
        p_elems = sum(p.numel() for p in ps)
        st_bytes = sum(
            v.numel() * v.element_size()
            for p in ps
            for v in opt.state[p].values()
            if isinstance(v, Tensor) and v.ndim > 0
        )
        return 8.0 + float(st_bytes) / float(p_elems)

    def _make_params(seed_base: int) -> list[nn.Parameter]:
        return [
            nn.Parameter(_det_randn((32, 32), seed=seed_base + i, dtype=torch.float32))
            for i in range(32)
        ] + [
            nn.Parameter(_det_randn((64,), seed=seed_base + 100 + i, dtype=torch.float32))
            for i in range(32)
        ]

    # 1) Legacy `use_wsd_bema_tail=False`: 20.0 B/param & fused ATen dispatch budget
    ps_leg = _make_params(4000)
    opt_leg = ScheduleFreeMuonOptimizer(
        ps_leg, lr=1e-3, muon_momentum=0.9, use_polar_express=True, use_wsd_bema_tail=False
    )
    for p in ps_leg:
        p.grad = torch.ones_like(p)
    opt_leg.step()
    assert math.isclose(_opt_bytes_per_param(opt_leg, ps_leg), 20.0, abs_tol=1e-6)
    for p in ps_leg:
        p.grad = torch.ones_like(p)
    with _AllocAndDispatchCounter() as c_leg:
        opt_leg.step()

    # 2) `use_wsd_bema_tail=True, wsd_total_steps=10` (`t_cool=8`):
    #    - Pre-cooldown steps `0..7`: `20.0 B/param` (`0` BEMA buffers!) & 0 BEMA dispatch overhead!
    #    - Cooldown steps `8..9`: `28.0 B/param` (`bema_anchor` + `bema_ema` only)!
    ps_wsd = _make_params(4200)
    opt_wsd = ScheduleFreeMuonOptimizer(
        ps_wsd,
        lr=1e-3,
        muon_momentum=0.9,
        use_polar_express=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=10,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.20,
    )
    for p in ps_wsd:
        p.grad = torch.ones_like(p)
    opt_wsd.step()  # step 0 (pre-cooldown)
    assert math.isclose(_opt_bytes_per_param(opt_wsd, ps_wsd), 20.0, abs_tol=1e-6)
    for p in ps_wsd:
        assert "bema_anchor" not in opt_wsd.state[p]
        assert "bema_buf" not in opt_wsd.state[p]
        assert "bema_live_y" not in opt_wsd.state[p]

    for p in ps_wsd:
        p.grad = torch.ones_like(p)
    with _AllocAndDispatchCounter() as c_precool:
        opt_wsd.step()  # step 1 (pre-cooldown)
    assert math.isclose(_opt_bytes_per_param(opt_wsd, ps_wsd), 20.0, abs_tol=1e-6)

    for _s in range(2, 9):
        for p in ps_wsd:
            p.grad = torch.ones_like(p)
        opt_wsd.step()
    # Now at step 8 (first cooldown step): lazy allocation to `28.0 B/param`!
    assert math.isclose(_opt_bytes_per_param(opt_wsd, ps_wsd), 28.0, abs_tol=1e-6)
    for p in ps_wsd:
        assert "bema_anchor" in opt_wsd.state[p]
        assert "bema_ema" in opt_wsd.state[p]
        assert "bema_buf" not in opt_wsd.state[p]
        assert "bema_live_y" not in opt_wsd.state[p]

    for p in ps_wsd:
        p.grad = torch.ones_like(p)
    with _AllocAndDispatchCounter() as c_cool:
        opt_wsd.step()  # step 9 (active cooldown)

    # Verify MEM-BUG-01 fix: `eval()` allocates 0 B/p (`bema_live_y` eliminated -> `28.0 B/p`)!
    opt_wsd.eval()
    assert math.isclose(_opt_bytes_per_param(opt_wsd, ps_wsd), 28.0, abs_tol=1e-6)
    for p in ps_wsd:
        assert "bema_live_y" not in opt_wsd.state[p]
    opt_wsd.train()
    assert math.isclose(_opt_bytes_per_param(opt_wsd, ps_wsd), 28.0, abs_tol=1e-6)

    # Verify massive ATen dispatch reduction vs Pass-1 (`48.41` legacy / `112.03` BEMA ops/param):
    assert (c_leg.ops / 64.0) < 18.0, f"Expected <18 ops/param legacy, got {c_leg.ops / 64.0:.2f}"
    assert (c_precool.ops / 64.0) < 19.0, (
        f"Expected <19 ops/param pre-cooldown, got {c_precool.ops / 64.0:.2f}"
    )
    assert (c_cool.ops / 64.0) < 22.0, (
        f"Expected <22 ops/param active BEMA, got {c_cool.ops / 64.0:.2f}"
    )

    # 3) When `wsd_cooldown_frac == 0.0` (`c_steps == 0`), BEMA buffers are NEVER allocated!
    ps_noc = [nn.Parameter(torch.ones((8, 8), dtype=torch.float32))]
    opt_noc = ScheduleFreeMuonOptimizer(
        ps_noc,
        lr=1e-3,
        use_wsd_bema_tail=True,
        wsd_total_steps=4,
        wsd_warmup_frac=0.25,
        wsd_cooldown_frac=0.0,
    )
    for _ in range(4):
        ps_noc[0].grad = torch.ones_like(ps_noc[0])
        opt_noc.step()
    assert "bema_anchor" not in opt_noc.state[ps_noc[0]]

    # 4) `bema_preallocate_for_cudagraph=True` preallocates stable pointers at step 0 while
    #    keeping pre-cooldown `eval()` equal to Polyak `x_t`!
    with pytest.raises(ValueError, match="bema_preallocate_for_cudagraph must be a strict bool"):
        ScheduleFreeMuonOptimizer(ps_noc, lr=1e-3, bema_preallocate_for_cudagraph=1)  # non-bool
    p_cg = nn.Parameter(_det_randn((6, 6), seed=4500, dtype=torch.float32))
    opt_cg = ScheduleFreeMuonOptimizer(
        [p_cg],
        lr=1e-2,
        use_wsd_bema_tail=True,
        bema_preallocate_for_cudagraph=True,
        wsd_total_steps=4,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,  # t_cool = 2
    )
    p_cg.grad = _det_randn((6, 6), seed=4501, dtype=torch.float32)
    opt_cg.step()  # pre-cooldown step 0
    anc_ptr = opt_cg.state[p_cg]["bema_anchor"].data_ptr()
    ema_ptr = opt_cg.state[p_cg]["bema_ema"].data_ptr()
    x_step0 = opt_cg.state[p_cg]["x"].detach().clone()
    opt_cg.eval()
    assert torch.equal(p_cg.detach(), x_step0)
    opt_cg.train()
    for s in range(1, 4):
        p_cg.grad = _det_randn((6, 6), seed=4501 + s, dtype=torch.float32)
        opt_cg.step()
    assert opt_cg.state[p_cg]["bema_anchor"].data_ptr() == anc_ptr
    assert opt_cg.state[p_cg]["bema_ema"].data_ptr() == ema_ptr


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_b_p2_2_bema_rho_stationary_no_overshoot_and_five_way_ablation(
    dtype: torch.dtype,
) -> None:
    """Close `#3059` `[B-P2-2]`: `bema_rho` stationary bias matching + 6-seed 5-way ablation."""
    # 1) Stationary minimum test: if theta_k == theta* throughout a 40-step cooldown after
    #    starting at theta_anchor != theta*, bias-matched `bema_rho=40.0, kappa=0.65, eta=0.65`
    #    keeps overshoot `< 1.0%` (vs `15.62%` at `rho=1.0, kappa=0.5, eta=0.5`).
    p_stat = nn.Parameter(torch.full((8,), 2.0, dtype=dtype))
    opt_stat = ScheduleFreeMuonOptimizer(
        [p_stat],
        lr=1e-2,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        bema_rho=40.0,
        bema_kappa=0.65,
        bema_eta=0.65,
        bema_lag_scale=1.0,
    )
    opt_stat.enter_wsd_cooldown()  # anchor = 2.0, target theta* = 0.0
    with torch.no_grad():
        p_stat.zero_()
        opt_stat.state[p_stat]["x"].zero_()
        opt_stat.state[p_stat]["z"].zero_()
    for _ in range(40):
        p_stat.grad = torch.zeros_like(p_stat)
        opt_stat.step()
    opt_stat.eval()
    rel_stationary_err = float(p_stat.detach().abs().max()) / 2.0
    assert rel_stationary_err < 0.01, f"Stationary BEMA error {rel_stationary_err:.4f} >= 1%"

    # 2) Full 6-seed 5-way Wen et al. (2024) River-Valley + regime-shift ablation:
    #    `legacy_unpinned`, `legacy_pinned`, `wsd_plain_ema`, `reset_polyak_only`, `wsd_bema`.
    d = 16
    total_steps = 200
    t_shift = 110
    warmup_frac = 0.05
    cooldown_frac = 0.20
    t_cool = compute_wsd_cooldown_start_step(
        total_steps, warmup_frac=warmup_frac, cooldown_frac=cooldown_frac
    )
    assert t_cool == 160
    base_lr = 0.020

    variants = (
        "legacy_unpinned",
        "legacy_pinned",
        "wsd_plain_ema",
        "reset_polyak_only",
        "wsd_bema",
    )
    losses: dict[str, list[float]] = {v: [] for v in variants}

    for seed in range(6):
        q_64 = _orthogonal_matrix_fp64(d, seed=1000 + seed)
        s_64 = torch.logspace(math.log10(0.20), math.log10(25.0), d, dtype=torch.float64)
        a_mat = (q_64 @ torch.diag(s_64) @ q_64.T).to(dtype=dtype)
        s_vec = s_64.to(dtype=dtype)

        scale = 0.30 / math.sqrt(float(d))
        w_early = (_det_randn((d, d), seed=1100 + seed, dtype=torch.float64) * scale).to(dtype)
        w_late = (
            -0.8 * w_early.to(torch.float64)
            + _det_randn((d, d), seed=1200 + seed, dtype=torch.float64) * scale
        ).to(dtype)
        b_early = (_det_randn((d,), seed=1300 + seed, dtype=torch.float64) * scale).to(dtype)
        b_late = (
            -0.8 * b_early.to(torch.float64)
            + _det_randn((d,), seed=1400 + seed, dtype=torch.float64) * scale
        ).to(dtype)
        nw_seq = [
            (_det_randn((d, d), seed=20_000 + 200 * seed + s, dtype=torch.float64) * 0.025).to(
                dtype
            )
            for s in range(total_steps)
        ]
        nb_seq = [
            (_det_randn((d,), seed=40_000 + 200 * seed + s, dtype=torch.float64) * 0.025).to(dtype)
            for s in range(total_steps)
        ]

        for variant in variants:
            w = nn.Parameter(torch.zeros((d, d), dtype=dtype))
            b = nn.Parameter(torch.zeros((d,), dtype=dtype))
            use_bema = variant in ("wsd_plain_ema", "wsd_bema")
            lag_sc = 0.0 if variant == "wsd_plain_ema" else 1.0
            opt = ScheduleFreeMuonOptimizer(
                [
                    {"params": [w], "lr": base_lr, "weight_decay": 0.0, "use_muon": True},
                    {"params": [b], "lr": base_lr, "weight_decay": 0.0, "use_muon": False},
                ],
                warmup_steps=0,
                muon_momentum=0.85,
                nesterov_muon=True,
                modular_duality=True,
                use_polar_express=True,
                use_wsd_bema_tail=use_bema,
                bema_rho=4.0,
                bema_kappa=0.55,
                bema_eta=0.45,
                bema_lag_scale=lag_sc,
            )
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as rg:
                for s in range(total_steps):
                    mult = compute_wsd_lr_multiplier(
                        s,
                        total_steps,
                        warmup_frac=warmup_frac,
                        cooldown_frac=cooldown_frac,
                        decay_shape="1-sqrt",
                        min_lr_ratio=0.05,
                    )
                    if s == t_cool and variant == "reset_polyak_only":
                        opt.reset_polyak_for_cooldown()
                    for grp in opt.param_groups:
                        grp["lr"] = base_lr * mult
                        if s >= t_cool and variant == "legacy_pinned":
                            grp["polyak_lr"] = base_lr
                    wt = w_early if s < t_shift else w_late
                    bt = b_early if s < t_shift else b_late
                    opt.zero_grad(set_to_none=True)
                    dw = (w - wt + nw_seq[s]) @ a_mat
                    db = (b - bt + nb_seq[s]) * s_vec
                    (0.5 * (dw.pow(2).sum() + db.pow(2).sum())).backward()
                    opt.step()
                opt.eval()
            assert rg.total_syncs == 0

            dw_clean = (w.detach().to(torch.float64) - w_late.to(torch.float64)) @ a_mat.to(
                torch.float64
            )
            db_clean = (b.detach().to(torch.float64) - b_late.to(torch.float64)) * s_vec.to(
                torch.float64
            )
            losses[variant].append(0.5 * float(dw_clean.pow(2).sum() + db_clean.pow(2).sum()))

    # Every single seed `0..5` must show strict `wsd_bema` dominance over ALL 4 baselines!
    for idx in range(6):
        lb = losses["wsd_bema"][idx]
        assert lb < losses["reset_polyak_only"][idx] * 0.90
        assert lb < losses["wsd_plain_ema"][idx] * 0.85
        assert lb < losses["legacy_pinned"][idx] * 0.65
        assert lb < losses["legacy_unpinned"][idx] * 0.35


# ===========================================================================
# 10. EXP-35EP Fixes (`#3160`/`#3161`):
#     - `EXP-35EP-BUG-05` (`P0`): Micro-chunked `step()` / 2-pass flat-slice commit
#       (`<= 20.5 B/p` pre-cooldown, `<= 28.5 B/p` active WSD+BEMA cooldown, `0.000e+00` parity)
#     - `EXP-35EP-BUG-01` (`P1`): Zero Epoch-29 `10x` WSD cooldown-reset shock
#     - `EXP-35EP-BUG-04` (`P2`): Opt-in `readout_lr_floor` preserving exact `1/m_N` `muP`
# ===========================================================================


class _PeakLiveStorageBytesMode(TorchDispatchMode):
    """Exact live-storage high-water mark tracker for `step()` / `eval()` / `train()`."""

    def __init__(self, external_ptrs: set[int]) -> None:
        super().__init__()
        self.external_ptrs: set[int] = set(external_ptrs)
        self.ptr_sizes: dict[int, int] = {}
        self.ptr_refs: dict[int, int] = {}
        self.tracked_ids: set[int] = set()
        self.cur_bytes: int = 0
        self.peak_bytes: int = 0

    def _release(self, tid: int, ptr: int) -> None:
        if tid not in self.tracked_ids:
            return
        self.tracked_ids.discard(tid)
        cnt = self.ptr_refs.get(ptr, 0) - 1
        if cnt <= 0:
            self.ptr_refs.pop(ptr, None)
            nb = self.ptr_sizes.pop(ptr, 0)
            self.cur_bytes -= nb
        else:
            self.ptr_refs[ptr] = cnt

    def _track(self, obj: Any) -> None:
        if not isinstance(obj, Tensor):
            return
        nb = int(obj.untyped_storage().nbytes())
        if nb <= 0:
            return
        ptr = int(obj.untyped_storage().data_ptr())
        if ptr in self.external_ptrs:
            return
        tid = id(obj)
        if tid in self.tracked_ids:
            return
        self.tracked_ids.add(tid)
        if ptr not in self.ptr_refs:
            self.ptr_refs[ptr] = 1
            self.ptr_sizes[ptr] = nb
            self.cur_bytes += nb
            if self.cur_bytes > self.peak_bytes:
                self.peak_bytes = self.cur_bytes
        else:
            self.ptr_refs[ptr] += 1
        weakref.finalize(obj, self._release, tid, ptr)

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        if isinstance(out, Tensor):
            self._track(out)
        elif isinstance(out, (list, tuple)):
            for item in out:
                self._track(item)
        return out


def _measure_peak_working_bytes_per_param(
    params: list[nn.Parameter],
    opt: ScheduleFreeMuonOptimizer,
    action: str = "step",
) -> tuple[float, float, float]:
    """Return `(static_bp, peak_new_bp, total_peak_bp)` with `0` host-syncs & `0` cuSOLVER."""
    ext_ptrs: set[int] = set()
    static_bytes = 0
    for p in params:
        tensors_p: list[Any] = [p, p.grad, *opt.state[p].values()]
        for t in tensors_p:
            if isinstance(t, Tensor):
                ptr = int(t.untyped_storage().data_ptr())
                if ptr not in ext_ptrs:
                    ext_ptrs.add(ptr)
                    static_bytes += int(t.untyped_storage().nbytes())
    with (
        ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard,
        _PeakLiveStorageBytesMode(ext_ptrs) as mem,
    ):
        if action == "step":
            opt.step()
        elif action == "eval":
            opt.eval()
        elif action == "train":
            opt.train()
        else:
            raise ValueError(f"Unsupported action: {action!r}")
    assert guard.total_syncs == 0
    assert guard.host_sync_hits == {}
    assert guard.cusolver_sync_hits == {}
    assert guard.clean is True
    n_el = sum(p.numel() for p in params)
    return (
        float(static_bytes) / float(n_el),
        float(mem.peak_bytes) / float(n_el),
        float(static_bytes + mem.peak_bytes) / float(n_el),
    )


def test_exp35_bug05_chunked_peak_working_memory_bound_multi_param_and_giant_tensor() -> None:
    """Prove `EXP-35EP-BUG-05` (`P0`): `O(chunk_bytes)` temps => `<= 20.5 / 28.5 B/p` at scale."""
    p_chk = nn.Parameter(torch.ones((4, 4), dtype=torch.float32))
    for bad_chunk in (0, -1, -1024, True, False, 1.5):
        with pytest.raises(ValueError, match="step_chunk_max_elems must be an int >= 1"):
            ScheduleFreeMuonOptimizer([p_chk], lr=1e-3, step_chunk_max_elems=bad_chunk)

    # 1) Multi-param scale model (`48` Muon `[128, 128]` + `48` SF-AdamW `[8192]` = `1,179,648`
    #    FP32 params; `step_chunk_max_elems=16_384` = `1/72` of model, `3x` stricter than `16 MiB`
    #    at `~1B`!). Unfixed code explodes to `58.4 B/p` pre-cool and `82.4 B/p` active cooldown.
    ps_multi = [
        nn.Parameter(_det_randn((128, 128), seed=5100 + i, dtype=torch.float32)) for i in range(48)
    ] + [nn.Parameter(_det_randn((8192,), seed=5200 + i, dtype=torch.float32)) for i in range(48)]
    opt_multi = ScheduleFreeMuonOptimizer(
        ps_multi,
        lr=1e-2,
        weight_decay=1e-2,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=10,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.30,  # t_cool = 7
        step_chunk_max_elems=16_384,
    )

    peak_precool_bp = 0.0
    peak_cool_bp = 0.0
    for s in range(10):
        for idx, p in enumerate(ps_multi):
            p.grad = _det_randn(tuple(p.shape), seed=5300 + 128 * s + idx, dtype=torch.float32)
        _st_bp, _tmp_bp, tot_bp = _measure_peak_working_bytes_per_param(ps_multi, opt_multi, "step")
        if s < 7:
            peak_precool_bp = max(peak_precool_bp, tot_bp)
        else:
            peak_cool_bp = max(peak_cool_bp, tot_bp)

    assert peak_precool_bp <= 20.50, (
        f"EXP-35EP-BUG-05 pre-cooldown peak {peak_precool_bp:.2f} B/p > 20.50 B/p budget!"
    )
    assert peak_cool_bp <= 28.50, (
        f"EXP-35EP-BUG-05 cooldown peak {peak_cool_bp:.2f} B/p > 28.50 B/p budget!"
    )

    # Also verify `eval()` and `train()` keep peak working memory <= 28.50 B/p (MEM-BUG-01:
    # 0 B/p `bema_live_y` via algebraic `y_t = (1 - beta1) * z_t + beta1 * x_t` in train()).
    _st_ev, _tmp_ev, tot_ev_bp = _measure_peak_working_bytes_per_param(ps_multi, opt_multi, "eval")
    st_tr, tmp_tr, tot_tr_bp = _measure_peak_working_bytes_per_param(ps_multi, opt_multi, "train")
    assert tot_ev_bp <= 28.50, f"MEM-BUG-01 eval() peak {tot_ev_bp:.2f} B/p > 28.50 B/p!"
    assert st_tr <= 28.05, f"MEM-BUG-01 eval() persistent footprint {st_tr:.2f} B/p > 28.05 B/p!"
    assert tmp_tr <= 0.50, f"train() temporary overhead {tmp_tr:.2f} B/p > 0.50 B/p!"
    assert tot_tr_bp <= 28.50, f"train() peak {tot_tr_bp:.2f} B/p > 28.50 B/p!"
    post_tr_static_bp = sum(
        int(t.untyped_storage().nbytes())
        for p in ps_multi
        for t in (p, p.grad, *opt_multi.state[p].values())
        if isinstance(t, Tensor)
    ) / float(sum(p.numel() for p in ps_multi))
    assert post_tr_static_bp <= 28.05, f"post-train static {post_tr_static_bp:.2f} B/p > 28.05 B/p!"

    # 2) Giant single-tensor 2-pass flat-slice commit (`numel >> step_chunk_max_elems`):
    #    Single `524,288`-elem SF-AdamW tensor (`2 MiB`) with `step_chunk_max_elems=8_192`
    #    (`32 KiB`) must keep peak temp `O(chunk_bytes)` (`<= 0.50 B/p`, vs `54.4 B/p` unchunked).
    p_giant = [nn.Parameter(_det_randn((524_288,), seed=5900, dtype=torch.float32))]
    opt_giant = ScheduleFreeMuonOptimizer(
        p_giant,
        lr=1e-2,
        weight_decay=1e-2,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=6,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=8_192,
    )
    giant_pre_bp = 0.0
    giant_cool_bp = 0.0
    for s in range(6):
        p_giant[0].grad = _det_randn((524_288,), seed=5910 + s, dtype=torch.float32)
        _st_g, _tmp_g, tot_g = _measure_peak_working_bytes_per_param(p_giant, opt_giant, "step")
        if s < 3:
            giant_pre_bp = max(giant_pre_bp, tot_g)
        else:
            giant_cool_bp = max(giant_cool_bp, tot_g)
    assert giant_pre_bp <= 20.50, f"Giant tensor pre-cool peak {giant_pre_bp:.2f} B/p > 20.50 B/p!"
    assert giant_cool_bp <= 28.50, f"Giant tensor cool peak {giant_cool_bp:.2f} B/p > 28.50 B/p!"

    # 3) Verify default `step_chunk_max_elems` is strictly memory-bounded (`<= 4_194_304` elems)
    opt_def = ScheduleFreeMuonOptimizer([p_chk], lr=1e-3)
    assert 1 <= int(opt_def.step_chunk_max_elems) <= 4_194_304


@given(
    cautious_wd=st.booleans(),
    nesterov=st.booleans(),
    use_fp64=st.booleans(),
    inject_nan_and_found_inf=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_property_exp35_bug05_chunked_and_flat_slice_commit_bit_exact_parity(
    cautious_wd: bool,
    nesterov: bool,
    use_fp64: bool,
    inject_nan_and_found_inf: bool,
) -> None:
    """Prove `0.000e+00` bit-exact equivalence between unchunked and chunked + flat-slice step."""
    dt = torch.float64 if use_fp64 else torch.float32
    shapes: tuple[tuple[int, ...], ...] = (
        (16, 16),  # 256 elems > 64 -> giant square Muon 2D block-slice path
        (20, 12),  # 240 elems > 64 -> giant TALL Muon 2D (non-contiguous NS-5 transpose!)
        (4, 4),  # 16 elems -> multi-param Muon chunking
        (4, 4),  # 16 elems -> same-shape batching
        (6, 4),  # 24 elems -> distinct-shape Muon chunk
        (2, 6, 6),  # 72 elems > 64 -> giant square Muon 3D MoE block-slice path
        (2, 10, 6),  # 120 elems > 64 -> giant TALL Muon 3D MoE (non-contiguous NS-5 transpose!)
        (192,),  # 192 elems > 64 -> giant SF-AdamW 1D block-slice path
        (20,),  # 20 elems -> multi-param SF-AdamW chunking
        (24,),  # 24 elems
        (28,),  # 28 elems
    )
    ps_ref = [nn.Parameter(_det_randn(sh, seed=6100 + i, dtype=dt)) for i, sh in enumerate(shapes)]
    ps_chk = [nn.Parameter(p.detach().clone()) for p in ps_ref]

    common_kw: dict[str, Any] = dict(
        lr=1.5e-2,
        weight_decay=1e-2,
        warmup_steps=0,
        muon_momentum=0.85,
        nesterov_muon=nesterov,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=cautious_wd,
        use_wsd_bema_tail=True,
        bema_kappa=0.55,
        bema_eta=0.45,
        bema_lag_scale=1.0,
        bema_rho=4.0,
        wsd_total_steps=10,
        wsd_warmup_frac=0.10,
        wsd_cooldown_frac=0.40,
    )
    opt_ref = ScheduleFreeMuonOptimizer(ps_ref, step_chunk_max_elems=4_194_304, **common_kw)
    opt_chk = ScheduleFreeMuonOptimizer(ps_chk, step_chunk_max_elems=64, **common_kw)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for s in range(10):
            grads = [
                _det_randn(sh, seed=6200 + 32 * s + i, dtype=dt) for i, sh in enumerate(shapes)
            ]
            if inject_nan_and_found_inf and s == 6:
                # Poison giant 2D Muon (square + tall) and giant 1D SF-AdamW at cooldown entry!
                grads[0] = grads[0].clone()
                grads[0][15, 15] = float("nan")
                grads[1] = grads[1].clone()
                grads[1][19, 11] = float("nan")
                grads[7] = grads[7].clone()
                grads[7][191] = float("inf")
            fi = torch.ones((), dtype=torch.bool) if (inject_nan_and_found_inf and s == 7) else None
            for p_r, p_c, g in zip(ps_ref, ps_chk, grads, strict=True):
                p_r.grad = g.clone()
                p_c.grad = g.clone()
            opt_ref.step(found_inf=fi)
            opt_chk.step(found_inf=fi)

        for p_r, p_c in zip(ps_ref, ps_chk, strict=True):
            assert torch.equal(p_r.detach(), p_c.detach())
            st_r = opt_ref.state[p_r]
            st_c = opt_chk.state[p_c]
            assert set(st_r.keys()) == set(st_c.keys())
            for k in st_r:
                assert torch.equal(st_r[k], st_c[k]), f"Chunked state drift in key {k!r}"

        opt_ref.eval()
        opt_chk.eval()
        for p_r, p_c in zip(ps_ref, ps_chk, strict=True):
            assert torch.equal(p_r.detach(), p_c.detach())
        opt_ref.train()
        opt_chk.train()
        for p_r, p_c in zip(ps_ref, ps_chk, strict=True):
            assert torch.equal(p_r.detach(), p_c.detach())

    assert guard.total_syncs == 0
    assert guard.host_sync_hits == {}
    assert guard.cusolver_sync_hits == {}
    assert guard.clean is True


@given(
    stable_steps=st.integers(min_value=100, max_value=320),
    cool_steps=st.integers(min_value=24, max_value=84),
    beta1=st.floats(min_value=0.80, max_value=0.95, allow_nan=False, allow_infinity=False),
    decay_shape=st.sampled_from(["1-sqrt", "linear", "cosine"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=24)
def test_property_exp35_bug01_cooldown_transition_zero_step_shock(
    stable_steps: int,
    cool_steps: int,
    beta1: float,
    decay_shape: str,
) -> None:
    """Prove `EXP-35EP-BUG-01` (`P1`): ZERO `10x` `c_{k+1}` step shock or EOS spike at `t_cool`."""
    total_steps = stable_steps + cool_steps
    cooldown_frac = float(cool_steps) / float(total_steps)
    t_cool = compute_wsd_cooldown_start_step(
        total_steps, warmup_frac=0.0, cooldown_frac=cooldown_frac
    )
    assert t_cool == stable_steps

    # Edge-of-Stability sharp quadratic (`lam * gamma = 15.0`) + noisy stochastic gradient:
    # Unfixed `weight_sum -> 0` creates `c_1 = 1.0`, causing a `10x` `y_t` step-size impulse
    # and a `~50x` loss explosion on step `t_cool`!
    base_lr = 0.015
    lam = 1000.0  # lam * base_lr = 15.0 (right inside Schedule-Free stable EOS band `2/(1-beta1)`)
    x_p = nn.Parameter(torch.full((8,), 0.05, dtype=torch.float64))
    opt = ScheduleFreeMuonOptimizer(
        [x_p],
        lr=base_lr,
        betas=(beta1, 0.0),
        eps=1e-8,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        wsd_total_steps=total_steps,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=cooldown_frac,
        wsd_decay_shape=decay_shape,
        wsd_min_lr_ratio=0.05,
    )

    loss_tensors: list[Tensor] = []
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for s in range(total_steps):
            noise = _det_randn((8,), seed=7000 + s, dtype=torch.float64) * 0.01
            loss_tensors.append(0.5 * lam * x_p.detach().pow(2).sum())
            x_p.grad = lam * x_p.detach() + noise
            opt.step()

    assert guard.total_syncs == 0
    assert guard.cusolver_sync_hits == {}
    assert guard.clean is True
    losses = [float(lt) for lt in loss_tensors]

    pre_win_max = max(losses[t_cool - 12 : t_cool])
    cool_win_max = max(losses[t_cool : t_cool + 12])
    assert cool_win_max <= pre_win_max * 1.15 + 1e-10, (
        f"EXP-35EP-BUG-01 EOS loss shock at t_cool={t_cool}: "
        f"cool_max={cool_win_max:.4e} vs pre_max={pre_win_max:.4e} "
        f"(ratio={cool_win_max / max(pre_win_max, 1e-15):.2f}x)"
    )

    # Direct single-step `||Delta y||` impulse check on constant unit-norm gradient across `t_cool`!
    p_imp = nn.Parameter(torch.zeros((8,), dtype=torch.float64))
    opt_imp = ScheduleFreeMuonOptimizer(
        [p_imp],
        lr=base_lr,
        betas=(beta1, 0.0),
        eps=1e-8,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        wsd_total_steps=total_steps,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=cooldown_frac,
        wsd_decay_shape=decay_shape,
        wsd_min_lr_ratio=0.05,
    )
    g_const = torch.ones((8,), dtype=torch.float64)
    dy_pre = 0.0
    dy_cool = 0.0
    for s in range(t_cool + 2):
        y_before = p_imp.detach().clone()
        p_imp.grad = g_const.clone()
        opt_imp.step()
        dy_norm = float(torch.linalg.vector_norm(p_imp.detach() - y_before))
        if s == t_cool - 1:
            dy_pre = dy_norm
        elif s == t_cool:
            dy_cool = dy_norm
    assert dy_cool <= dy_pre * 1.05, (
        f"EXP-35EP-BUG-01 instantaneous step-size shock: dy_cool={dy_cool:.4e} > 1.05 * "
        f"dy_pre={dy_pre:.4e} (ratio={dy_cool / max(dy_pre, 1e-15):.2f}x)"
    )


def test_exp35_bug01_35_epoch_pinball_nn_smooth_epoch29_cooldown() -> None:
    """Prove `EXP-35EP-BUG-01` (`P1`): 35-epoch Muon+SF-AdamW NN has ZERO Epoch-29 loss spike."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(8001)
    n_samples = 192
    d_in = 16
    d_hid = 64
    qs = torch.linspace(0.1, 0.9, 5, dtype=torch.float32)

    x_data = torch.randn((n_samples, d_in), generator=gen, dtype=torch.float32)
    w_true1 = torch.randn((d_in, 8), generator=gen, dtype=torch.float32) * 0.4
    w_true2 = torch.randn((8, 1), generator=gen, dtype=torch.float32) * 0.5
    y_clean = torch.tanh(x_data @ w_true1) @ w_true2
    y_data = y_clean + 0.15 * torch.randn((n_samples, 1), generator=gen, dtype=torch.float32)

    torch.manual_seed(8002)
    net = nn.Sequential(
        nn.Linear(d_in, d_hid),
        nn.SiLU(),
        nn.Linear(d_hid, d_hid),
        nn.SiLU(),
        nn.Linear(d_hid, 5),
    )

    n_epochs = 35
    steps_per_ep = 12  # batch size 16 -> 420 total steps, t_cool = 336 (exact Epoch 29!)
    total_steps = n_epochs * steps_per_ep
    assert compute_wsd_cooldown_start_step(total_steps, warmup_frac=0.05, cooldown_frac=0.20) == 336

    opt = ScheduleFreeMuonOptimizer(
        list(net.parameters()),
        lr=1.5e-2,
        weight_decay=1e-3,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        bema_kappa=0.55,
        bema_eta=0.45,
        bema_rho=4.0,
        wsd_total_steps=total_steps,
        wsd_warmup_frac=0.05,
        wsd_cooldown_frac=0.20,
        wsd_decay_shape="1-sqrt",
        wsd_min_lr_ratio=0.05,
    )

    def _pinball_loss(pred: Tensor, target: Tensor) -> Tensor:
        diff = target - pred
        return torch.maximum(qs * diff, (qs - 1.0) * diff).mean()

    ep_loss_tensors: list[list[Tensor]] = []
    dy_335_t: Tensor | None = None
    dy_336_t: Tensor | None = None

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        step_idx = 0
        for _ep in range(n_epochs):
            ep_vals: list[Tensor] = []
            for b_i in range(steps_per_ep):
                xb = x_data[b_i * 16 : (b_i + 1) * 16]
                yb = y_data[b_i * 16 : (b_i + 1) * 16]
                opt.zero_grad(set_to_none=True)
                loss = _pinball_loss(net(xb), yb)
                ep_vals.append(loss.detach())
                loss.backward()
                y_before = (
                    [p.detach().clone() for p in net.parameters()]
                    if step_idx in (335, 336)
                    else None
                )
                opt.step()
                if y_before is not None:
                    dy_sq = torch.stack(
                        [
                            (p.detach() - pb).pow(2).sum()
                            for p, pb in zip(net.parameters(), y_before, strict=True)
                        ]
                    ).sum()
                    if step_idx == 335:
                        dy_335_t = dy_sq.sqrt()
                    else:
                        dy_336_t = dy_sq.sqrt()
                step_idx += 1
            ep_loss_tensors.append(ep_vals)

        opt.eval()
        with torch.no_grad():
            eval_loss_t = _pinball_loss(net(x_data), y_clean).detach()
        opt.train()

    assert guard.total_syncs == 0
    assert guard.cusolver_sync_hits == {}
    assert guard.clean is True
    assert dy_335_t is not None and dy_336_t is not None
    step_dy_335 = float(dy_335_t)
    step_dy_336 = float(dy_336_t)
    eval_loss = float(eval_loss_t)
    ep_mean_losses = [sum(float(v) for v in evs) / float(len(evs)) for evs in ep_loss_tensors]
    ep_max_losses = [max(float(v) for v in evs) for evs in ep_loss_tensors]

    ep28_mean = ep_mean_losses[27]  # 0-indexed epoch 27 == Epoch 28
    ep29_mean = ep_mean_losses[28]  # 0-indexed epoch 28 == Epoch 29 (first cooldown epoch!)
    ep35_mean = ep_mean_losses[34]
    ep28_max = ep_max_losses[27]
    ep29_max = ep_max_losses[28]

    # Unfixed code: ep29_mean spikes `+78.4%`, ep29_max spikes `3.21x`, step_dy_336 jumps `4.52x`!
    assert ep29_mean <= ep28_mean * 1.05, (
        f"EXP-35EP-BUG-01 Epoch-29 mean loss shock: ep29={ep29_mean:.5f} vs ep28={ep28_mean:.5f} "
        f"({(ep29_mean / ep28_mean - 1.0) * 100.0:+.1f}%)"
    )
    assert ep29_max <= ep28_max * 1.15, (
        f"EXP-35EP-BUG-01 Epoch-29 max step shock: ep29_max={ep29_max:.5f} vs "
        f"ep28_max={ep28_max:.5f} ({ep29_max / ep28_max:.2f}x)"
    )
    assert step_dy_336 <= step_dy_335 * 1.15, (
        f"EXP-35EP-BUG-01 step-336 delta_y shock: dy336={step_dy_336:.4e} vs "
        f"dy335={step_dy_335:.4e} ({step_dy_336 / max(step_dy_335, 1e-15):.2f}x)"
    )
    assert ep35_mean < ep28_mean, (
        f"Expected cooldown convergence ep35={ep35_mean:.5f} < ep28={ep28_mean:.5f}"
    )
    assert math.isfinite(eval_loss) and eval_loss <= ep28_mean


def test_exp35_bug04_readout_lr_floor_opt_in_preserves_default_mup() -> None:
    """Prove `EXP-35EP-BUG-04` (`P2`): exact `1/m_N` default `muP` + opt-in `readout_lr_floor`."""
    model = ArbitraryWidthReferenceModel(family_id="F1", d_model=1024, depth=2)
    spec = MuPCompletePTransferSpec(
        family_id="F1",
        base_width=128,
        target_width=1024,
        base_depth=2,
        target_depth=2,
    )
    proxy_eta = 1.6e-3
    transferred = transfer_hyperparams_mup_completep(
        {"base_lr_adamw": proxy_eta, "muon_lr_mult": 5.0},
        spec,
    )
    # Exact Yang et al. (2022) `muP` readout scaling: `eta_0 / m_N` (`m_N = 1024/128 = 8.0`)
    expected_mup_readout_lr = proxy_eta / 8.0
    assert math.isclose(transferred.adamw_readout_lr, expected_mup_readout_lr, rel_tol=1e-12)

    # 1) Default (`readout_lr_floor=None`): exact `1/m_N` readout LR preserved `0.000e+00`!
    groups_default = build_v15_mup_muon_param_groups(model, transferred)
    readout_def = [g for g in groups_default if g.get("mup_role") == "readout"]
    assert len(readout_def) == 1
    assert math.isclose(float(readout_def[0]["lr"]), expected_mup_readout_lr, rel_tol=1e-12)

    # 2) Opt-in `readout_lr_floor=6e-4 > 2e-4`: lifts ONLY `readout`, preserves ALL other groups!
    floor_hi = 6.0e-4
    groups_floored = build_v15_mup_muon_param_groups(model, transferred, readout_lr_floor=floor_hi)
    assert len(groups_floored) == len(groups_default)
    for g_def, g_fl in zip(groups_default, groups_floored, strict=True):
        assert g_def["mup_role"] == g_fl["mup_role"]
        assert len(g_def["params"]) == len(g_fl["params"])
        if g_def["mup_role"] == "readout":
            assert math.isclose(float(g_fl["lr"]), floor_hi, rel_tol=1e-12)
        else:
            assert float(g_fl["lr"]) == float(g_def["lr"])

    # 3) Floor below `muP` readout LR (`1e-5 < 2e-4`): never reduces below exact `muP` LR!
    groups_lo = build_v15_mup_muon_param_groups(model, transferred, readout_lr_floor=1.0e-5)
    readout_lo = [g for g in groups_lo if g.get("mup_role") == "readout"]
    assert math.isclose(float(readout_lo[0]["lr"]), expected_mup_readout_lr, rel_tol=1e-12)

    # 4) Fail-closed validation on invalid `readout_lr_floor`
    for bad_val in (0.0, -1e-4, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="readout_lr_floor must be"):
            build_v15_mup_muon_param_groups(model, transferred, readout_lr_floor=bad_val)
    with pytest.raises(TypeError, match="readout_lr_floor must be a real float"):
        build_v15_mup_muon_param_groups(model, transferred, readout_lr_floor=True)


# ===========================================================================
# 11. Hostile Audit Closures (`#3166`/`#3170`/`#3171`):
#     `P0-1` (Tall 2D/3D Muon non-contiguous NS-5), `P1-1` (non-contiguous
#     `.grad` & `Parameter` block slicing), `P1-2` (`state_dict` persistence
#     of `step_chunk_max_elems`), `P2-1` (SF-AdamW `ok_v` atomic rollback),
#     `P2-2` (`eval()` `lag_scale == 0.0` & `ckp1 == 0.0` guard)
# ===========================================================================


def test_exp35_audit_p0_1_p1_1_tall_muon_and_non_contiguous_block_slicing() -> None:
    """Close `#3166`/`#3170` `P0-1` & `P1-1`: tall 2D/3D Muon & non-contiguous grads/params."""
    # 1) Tall 2D `(256, 128)` & tall 3D MoE `(4, 64, 32)` Muon (`rows > cols` => NS-5 returns
    #    non-contiguous `.transpose(-2, -1)`): verify ZERO crash, `0.000e+00` bit-exact parity
    #    vs unchunked across BOTH `wd > 0` and `wd == 0`, AND bounded peak commit memory!
    for wd_val in (1e-2, 0.0):
        p2_ref = nn.Parameter(_det_randn((256, 128), seed=9101, dtype=torch.float32))
        p3_ref = nn.Parameter(_det_randn((4, 64, 32), seed=9102, dtype=torch.float32))
        p2_chk = nn.Parameter(p2_ref.detach().clone())
        p3_chk = nn.Parameter(p3_ref.detach().clone())

        kw_m: dict[str, Any] = dict(
            lr=1e-2,
            weight_decay=wd_val,
            muon_momentum=0.85,
            nesterov_muon=True,
            modular_duality=True,
            use_polar_express=True,
            cautious_weight_decay=True,
            use_wsd_bema_tail=True,
            wsd_total_steps=6,
            wsd_warmup_frac=0.0,
            wsd_cooldown_frac=0.50,
        )
        opt_ref = ScheduleFreeMuonOptimizer(
            [p2_ref, p3_ref], step_chunk_max_elems=4_194_304, **kw_m
        )
        opt_chk = ScheduleFreeMuonOptimizer([p2_chk, p3_chk], step_chunk_max_elems=512, **kw_m)

        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            for s in range(6):
                # Alternate contiguous & non-contiguous transposed grads on tall matrices!
                if s % 2 == 0:
                    g2 = _det_randn((256, 128), seed=9110 + 2 * s, dtype=torch.float32)
                    g3 = _det_randn((4, 64, 32), seed=9111 + 2 * s, dtype=torch.float32)
                    assert g2.is_contiguous() and g3.is_contiguous()
                else:
                    g2 = _det_randn((128, 256), seed=9110 + 2 * s, dtype=torch.float32).t()
                    g3 = _det_randn((4, 32, 64), seed=9111 + 2 * s, dtype=torch.float32).transpose(
                        -2, -1
                    )
                    assert not g2.is_contiguous() and not g3.is_contiguous()
                p2_ref.grad, p3_ref.grad = g2.contiguous().clone(), g3.contiguous().clone()
                p2_chk.grad, p3_chk.grad = g2, g3
                opt_ref.step()
                opt_chk.step()
            for pr, pc in ((p2_ref, p2_chk), (p3_ref, p3_chk)):
                assert torch.equal(pr.detach(), pc.detach())
                for k in opt_ref.state[pr]:
                    assert torch.equal(opt_ref.state[pr][k], opt_chk.state[pc][k])
            opt_ref.eval()
            opt_chk.eval()
            for pr, pc in ((p2_ref, p2_chk), (p3_ref, p3_chk)):
                assert torch.equal(pr.detach(), pc.detach())
            opt_ref.train()
            opt_chk.train()
            for pr, pc in ((p2_ref, p2_chk), (p3_ref, p3_chk)):
                assert torch.equal(pr.detach(), pc.detach())
        assert guard.total_syncs == 0
        assert guard.clean is True

    # 2) Default-arg (`step_chunk_max_elems=4_194_304`) realistic tall `(2050, 2048)` Linear layer
    #    reproducer from `#3170` `P0-1`: MUST succeed on Step 1 (contiguous & transposed grad)!
    lin_tall = nn.Linear(2048, 2050, bias=False)
    opt_tall_def = ScheduleFreeMuonOptimizer(lin_tall)
    lin_tall.weight.grad = _det_randn((2050, 2048), seed=9150, dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_tall:
        opt_tall_def.step()
    assert g_tall.total_syncs == 0
    assert torch.isfinite(lin_tall.weight).all()

    # 3) `P1-1`: Non-contiguous `.grad = g.t()` & non-contiguous `Parameter` on giant `(1024, 512)`
    #    SF-AdamW (`524,288` elems, `chunk=8_192`) MUST stay strictly `<= 20.5 / 28.5 / 32.5 B/p`
    #    (unfixed fallback exploded to `36.0 / 52.0 / 43.0 B/p`!) and `0.000e+00` bit-exact!
    p_nc_base = _det_randn((512, 1024), seed=9201, dtype=torch.float32)
    p_nc = nn.Parameter(p_nc_base.clone().t())  # non-contiguous Parameter!
    p_ct = nn.Parameter(p_nc.detach().contiguous().clone())
    assert not p_nc.is_contiguous()
    opt_nc = ScheduleFreeMuonOptimizer(
        [{"params": [p_nc], "use_muon": False}],
        lr=1e-2,
        weight_decay=1e-2,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=6,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=8_192,
    )
    opt_ct = ScheduleFreeMuonOptimizer(
        [{"params": [p_ct], "use_muon": False}],
        lr=1e-2,
        weight_decay=1e-2,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=6,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=4_194_304,
    )
    nc_pre_bp = 0.0
    nc_cool_bp = 0.0
    for s in range(6):
        g_t = _det_randn((512, 1024), seed=9210 + s, dtype=torch.float32).t()
        assert not g_t.is_contiguous()
        p_nc.grad = g_t
        p_ct.grad = g_t.contiguous()
        _st, _nw, tot = _measure_peak_working_bytes_per_param([p_nc], opt_nc, "step")
        opt_ct.step()
        if s < 3:
            nc_pre_bp = max(nc_pre_bp, tot)
        else:
            nc_cool_bp = max(nc_cool_bp, tot)
        assert torch.equal(p_nc.detach(), p_ct.detach())

    assert nc_pre_bp <= 20.50, f"P1-1 non-contig pre-cool peak {nc_pre_bp:.2f} B/p > 20.50 B/p!"
    assert nc_cool_bp <= 28.50, f"P1-1 non-contig cool peak {nc_cool_bp:.2f} B/p > 28.50 B/p!"
    _st_e, _nw_e, tot_ev = _measure_peak_working_bytes_per_param([p_nc], opt_nc, "eval")
    opt_ct.eval()
    assert tot_ev <= 28.50, f"P1-1/MEM-BUG-01 non-contig eval peak {tot_ev:.2f} B/p > 28.50 B/p!"
    assert torch.equal(p_nc.detach(), p_ct.detach())
    opt_nc.train()
    opt_ct.train()
    assert torch.equal(p_nc.detach(), p_ct.detach())

    # 4) Tall 2D Muon multi-layer peak working bytes (`48` tall `[160, 96]` = `15,360` elems +
    #    `48` SF-AdamW `[8192]` = `1,130,496` params, `chunk=16_384`, non-contiguous grads)
    ps_tall48 = [
        nn.Parameter(_det_randn((160, 96), seed=9300 + i, dtype=torch.float32)) for i in range(48)
    ] + [nn.Parameter(_det_randn((8192,), seed=9400 + i, dtype=torch.float32)) for i in range(48)]
    opt_tall48 = ScheduleFreeMuonOptimizer(
        ps_tall48,
        lr=1e-2,
        weight_decay=1e-2,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=6,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=16_384,
    )
    t48_pre = 0.0
    t48_cool = 0.0
    for s in range(6):
        for idx, p in enumerate(ps_tall48):
            if p.ndim == 2:
                p.grad = _det_randn((96, 160), seed=9500 + 128 * s + idx, dtype=torch.float32).t()
            else:
                p.grad = _det_randn((8192,), seed=9500 + 128 * s + idx, dtype=torch.float32)
        _st, _nw, tot = _measure_peak_working_bytes_per_param(ps_tall48, opt_tall48, "step")
        if s < 3:
            t48_pre = max(t48_pre, tot)
        else:
            t48_cool = max(t48_cool, tot)
    assert t48_pre <= 20.50, f"Tall-48 pre-cool peak {t48_pre:.2f} B/p > 20.50 B/p!"
    assert t48_cool <= 28.50, f"Tall-48 cool peak {t48_cool:.2f} B/p > 28.50 B/p!"


def test_exp35_audit_p1_2_p2_1_p2_2_state_dict_chunk_ok_v_rollback_eval_lag0_and_ckp1_zero() -> (
    None
):
    """Close `#3166`/`#3170` `P1-2`, `P2-1`, and `P2-2`."""
    # 1) `P1-2`: `step_chunk_max_elems` MUST persist across `state_dict()` / `load_state_dict()`,
    #    keeping post-resume peak memory strictly bounded (`<= 28.5 B/p`), while preserving legacy
    #    checkpoints missing the key and failing closed on tampered values!
    p_sd1 = nn.Parameter(_det_randn((524_288,), seed=9601, dtype=torch.float32))
    opt_sd1 = ScheduleFreeMuonOptimizer(
        [p_sd1],
        lr=1e-2,
        weight_decay=1e-2,
        use_wsd_bema_tail=True,
        wsd_total_steps=6,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=8_192,
    )
    for s in range(4):
        p_sd1.grad = _det_randn((524_288,), seed=9610 + s, dtype=torch.float32)
        opt_sd1.step()
    sd_saved = copy.deepcopy(opt_sd1.state_dict())
    assert sd_saved["param_groups"][0]["step_chunk_max_elems"] == 8_192

    p_sd2 = nn.Parameter(p_sd1.detach().clone())
    opt_sd2 = ScheduleFreeMuonOptimizer([p_sd2], lr=1e-2, weight_decay=1e-2)
    assert opt_sd2.step_chunk_max_elems == 4_194_304
    opt_sd2.load_state_dict(sd_saved)
    assert opt_sd2.step_chunk_max_elems == 8_192
    assert opt_sd2.param_groups[0]["step_chunk_max_elems"] == 8_192

    p_sd2.grad = _det_randn((524_288,), seed=9620, dtype=torch.float32)
    _st_r, _nw_r, tot_resume = _measure_peak_working_bytes_per_param([p_sd2], opt_sd2, "step")
    assert tot_resume <= 28.50, f"P1-2 post-resume cooldown peak {tot_resume:.2f} B/p > 28.50 B/p!"

    # Legacy checkpoint without `step_chunk_max_elems` keeps default `4_194_304` cleanly
    sd_legacy = copy.deepcopy(sd_saved)
    sd_legacy["param_groups"][0].pop("step_chunk_max_elems", None)
    p_leg = nn.Parameter(p_sd1.detach().clone())
    opt_leg = ScheduleFreeMuonOptimizer([p_leg], lr=1e-2, weight_decay=1e-2)
    opt_leg.load_state_dict(sd_legacy)
    assert opt_leg.step_chunk_max_elems == 4_194_304
    assert opt_leg.param_groups[0]["step_chunk_max_elems"] == 4_194_304

    # Tampered `step_chunk_max_elems` in `state_dict` fails closed
    for bad_ck in (0, -4, True, 2.5):
        sd_bad = copy.deepcopy(sd_saved)
        sd_bad["param_groups"][0]["step_chunk_max_elems"] = bad_ck
        with pytest.raises(ValueError, match="step_chunk_max_elems must be an int >= 1"):
            opt_leg.load_state_dict(sd_bad)

    # 2) `P2-1`: Finite `g = 1e25` overflowing SF-AdamW `exp_avg_sq` (`g^2 = 1e50 -> +Inf` in FP32)
    #    at tiny `lr=1e-30` MUST atomically roll back BOTH `exp_avg_sq` AND `(p, x, z, BEMA)` in
    #    BOTH sliced (`chunk=8`) and unchunked (`chunk=4_194_304`) paths!
    for chunk_sz in (8, 4_194_304):
        p_ov = nn.Parameter(_det_randn((24,), seed=9701, dtype=torch.float32))
        opt_ov = ScheduleFreeMuonOptimizer(
            [p_ov],
            lr=1e-30,
            weight_decay=0.0,
            betas=(0.9, 0.95),
            use_wsd_bema_tail=True,
            wsd_total_steps=4,
            wsd_warmup_frac=0.0,
            wsd_cooldown_frac=0.50,
            step_chunk_max_elems=chunk_sz,
        )
        # Warm 2 normal steps + 1 cooldown step so all states & BEMA buffers exist
        for s in range(3):
            p_ov.grad = _det_randn((24,), seed=9710 + s, dtype=torch.float32)
            opt_ov.step()
        p_snap = p_ov.detach().clone()
        x_snap = opt_ov.state[p_ov]["x"].detach().clone()
        z_snap = opt_ov.state[p_ov]["z"].detach().clone()
        v_snap = opt_ov.state[p_ov]["exp_avg_sq"].detach().clone()
        ema_snap = opt_ov.state[p_ov]["bema_ema"].detach().clone()
        bstep_snap = opt_ov.state[p_ov]["bema_step"].detach().clone()

        # Inject finite `1e25` in slice 2 (index 20): finite `g`, overflows `v_new = g^2`!
        g_ov = _det_randn((24,), seed=9720, dtype=torch.float32)
        g_ov[20] = 1.0e25
        p_ov.grad = g_ov
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_ov_guard:
            opt_ov.step()
        assert g_ov_guard.total_syncs == 0
        assert torch.equal(opt_ov.state[p_ov]["exp_avg_sq"], v_snap)
        assert torch.equal(p_ov.detach(), p_snap), (
            f"P2-1 (chunk={chunk_sz}): p mutated despite exp_avg_sq overflow rollback!"
        )
        assert torch.equal(opt_ov.state[p_ov]["x"], x_snap)
        assert torch.equal(opt_ov.state[p_ov]["z"], z_snap)
        assert torch.equal(opt_ov.state[p_ov]["bema_ema"], ema_snap)
        assert torch.equal(opt_ov.state[p_ov]["bema_step"], bstep_snap)

    # 3) `P2-2a`: Giant tensor `eval()` with `bema_lag_scale == 0.0` MUST stay `<= 32.5 B/p`
    #    (unfixed code skipped sliced `eval()` and spiked to `36.0 B/p`!)
    p_l0 = nn.Parameter(_det_randn((524_288,), seed=9801, dtype=torch.float32))
    p_l0_ref = nn.Parameter(p_l0.detach().clone())
    opt_l0 = ScheduleFreeMuonOptimizer(
        [p_l0],
        lr=1e-2,
        use_wsd_bema_tail=True,
        bema_lag_scale=0.0,
        wsd_total_steps=4,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=8_192,
    )
    opt_l0_ref = ScheduleFreeMuonOptimizer(
        [p_l0_ref],
        lr=1e-2,
        use_wsd_bema_tail=True,
        bema_lag_scale=0.0,
        wsd_total_steps=4,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=4_194_304,
    )
    for s in range(4):
        g_l0 = _det_randn((524_288,), seed=9810 + s, dtype=torch.float32)
        p_l0.grad = g_l0
        p_l0_ref.grad = g_l0.clone()
        opt_l0.step()
        opt_l0_ref.step()
    _st_l0, _nw_l0, tot_l0_ev = _measure_peak_working_bytes_per_param([p_l0], opt_l0, "eval")
    opt_l0_ref.eval()
    assert tot_l0_ev <= 28.50, (
        f"P2-2a/MEM-BUG-01 eval(lag_scale=0) peak {tot_l0_ev:.2f} B/p > 28.50!"
    )
    assert torch.equal(p_l0.detach(), p_l0_ref.detach())

    # 4) `P2-2b`: `_compute_schedule_tensors` MUST preserve `ckp1_vec == 0.0` when `gf_vec=False`
    #    or `pinned_cool_lr == 0.0` even if `in_cool_vec=True` and `use_bema_ema_floor=True`!
    st_t = [torch.zeros((), dtype=torch.int64)]
    ws_t = [torch.zeros((), dtype=torch.float64)]
    lr_v, ck_v, _es, _vb = ScheduleFreeMuonOptimizer._compute_schedule_tensors(
        st_t,
        ws_t,
        lr=1e-2,
        warmup_steps=0,
        r_pow=2.0,
        device=torch.device("cpu"),
        found_inf=None,
        gf_vec=torch.zeros((1,), dtype=torch.bool),
        in_cool_vec=torch.ones((1,), dtype=torch.bool),
        enter_vec=torch.zeros((1,), dtype=torch.bool),
        pinned_cool_lr=1e-2,
        beta1=0.9,
        use_bema_ema_floor=True,
    )
    assert float(lr_v[0]) == 0.0
    assert float(ck_v[0]) == 0.0, f"P2-2b: expected ckp1_vec == 0.0 on skipped step, got {ck_v}"


# ===========================================================================
# 12. 4B Blackwell Deliverables:
#     - `MEM-BUG-01`: Zero-`bema_live_y` (`0 B/p`) algebraic `eval()` / `train()`
#     - Discrete-Only `bema_cpu_offload` (`<= 20.5 B/p` GPU VRAM, unified fail-closed)
#     - Decoupled `ns_batch_max_bytes` NS-5 shape-bucket batching
#     - Pure-IEEE `FP32` Fused Triton `ScheduleFreeMuon+BEMA` & `SF-AdamW+BEMA`
#       Commit Kernels + Triple-Arch (`sm_90`/`sm_120`/`sm_121`) `cuobjdump` Gate
# ===========================================================================


class _BmmBatchSizeRecorder(TorchDispatchMode):
    """Records `aten.bmm` batch sizes dispatched inside `zeropower_via_newtonschulz5`."""

    def __init__(self) -> None:
        super().__init__()
        self.bmm_batches: list[int] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if (
            str(func) in ("aten.bmm.default", "aten.bmm.out")
            and args
            and isinstance(args[0], Tensor)
        ):
            self.bmm_batches.append(int(args[0].shape[0]))
        return func(*args, **(kwargs or {}))


@given(
    lag_scale=st.sampled_from([0.0, 0.5, 1.0]),
    use_fp64=st.booleans(),
    cautious_wd=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_mem_bug01_zero_byte_eval_train_algebraic_reconstruction_exact(
    lag_scale: float,
    use_fp64: bool,
    cautious_wd: bool,
) -> None:
    """Prove `MEM-BUG-01`: `eval()` allocates 0 `bema_live_y` & `train()` restores `0.000e+00`."""
    dt = torch.float64 if use_fp64 else torch.float32
    ps = [
        nn.Parameter(_det_randn((64, 64), seed=10101, dtype=dt)),
        nn.Parameter(_det_randn((2, 32, 16), seed=10102, dtype=dt)),
        nn.Parameter(_det_randn((256,), seed=10103, dtype=dt)),
    ]
    opt = ScheduleFreeMuonOptimizer(
        ps,
        lr=1.5e-2,
        weight_decay=1e-2,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=cautious_wd,
        use_wsd_bema_tail=True,
        bema_lag_scale=lag_scale,
        wsd_total_steps=8,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=512,
    )

    # Pre-cooldown steps, then explicit k=0 cooldown entry check
    for s in range(3):
        for i, p in enumerate(ps):
            p.grad = _det_randn(tuple(p.shape), seed=10200 + 8 * s + i, dtype=dt)
        opt.step()

    opt.enter_wsd_cooldown()
    k0_snap = [p.detach().clone() for p in ps]
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_k0:
        opt.eval()
        for p in ps:
            assert "bema_live_y" not in opt.state[p]
        opt.train()
    assert g_k0.clean is True
    for ref_p, p in zip(k0_snap, ps, strict=True):
        assert torch.equal(ref_p, p.detach())

    # Active cooldown steps k=1..4: verify eval()/train() bit-exactness & 0 `bema_live_y`
    for k in range(4):
        for i, p in enumerate(ps):
            p.grad = _det_randn(tuple(p.shape), seed=10300 + 8 * k + i, dtype=dt)
        opt.step()
        live_snap = [p.detach().clone() for p in ps]
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_k:
            opt.eval()
            for p in ps:
                assert "bema_live_y" not in opt.state[p]
            eval_snap = [p.detach().clone() for p in ps]
            opt.eval()
            for e_ref, p in zip(eval_snap, ps, strict=True):
                assert torch.equal(e_ref, p.detach())
            opt.train()
            for t_ref, p in zip(live_snap, ps, strict=True):
                assert torch.equal(t_ref, p.detach())
        assert g_k.clean is True


def test_bema_cpu_offload_policy_fail_closed_and_bit_exact_parity() -> None:
    """Prove discrete-only `bema_cpu_offload`: unified guard, `0.000e+00` parity & `<=20.5B/p`."""
    p_val = nn.Parameter(_det_randn((4, 4), seed=11001, dtype=torch.float32))

    # 1) Fail-closed strict bool validation (constructor + add_param_group)
    for bad_offload in (1, 0, "true", None, 1.0):
        with pytest.raises(ValueError, match="bema_cpu_offload must be a strict bool"):
            ScheduleFreeMuonOptimizer([p_val], lr=1e-3, bema_cpu_offload=bad_offload)
    opt_add_chk = ScheduleFreeMuonOptimizer([p_val], lr=1e-3, bema_cpu_offload=False)
    p_val2 = nn.Parameter(_det_randn((4, 4), seed=11002, dtype=torch.float32))
    with pytest.raises(ValueError, match="bema_cpu_offload must be a strict bool"):
        opt_add_chk.add_param_group({"params": [p_val2], "bema_cpu_offload": 1})
    with pytest.raises(ValueError, match="ns_batch_max_bytes must be None or an int >= 1"):
        opt_add_chk.add_param_group({"params": [p_val2], "ns_batch_max_bytes": -1})
    with pytest.raises(ValueError, match="ns_batch_max_bytes must be None or an int >= 1"):
        opt_add_chk.add_param_group({"params": [p_val2], "ns_batch_max_bytes": True})
    assert len(opt_add_chk.param_groups) == 1

    # 2) Mock-free hardware policy checks across GB10 (sm_121), RTX PRO 6000 (sm_120), H100 (sm_90)
    gb10_props = types.SimpleNamespace(
        name="NVIDIA GB10",
        major=12,
        minor=1,
        total_memory=121 * (1024**3),
        is_integrated=True,
    )
    rtx6000_props = types.SimpleNamespace(
        name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        major=12,
        minor=0,
        total_memory=96 * (1024**3),
        is_integrated=False,
    )
    h100_props = types.SimpleNamespace(
        name="NVIDIA H100 80GB HBM3",
        major=9,
        minor=0,
        total_memory=80 * (1024**3),
        is_integrated=False,
    )
    with pytest.raises(ValueError, match="bema_cpu_offload is forbidden on unified-memory GPUs"):
        validate_bema_cpu_offload_device_policy(
            torch.device("cuda:0"),
            bema_cpu_offload=True,
            device_properties=gb10_props,
        )
    assert (
        validate_bema_cpu_offload_device_policy(
            torch.device("cuda:0"),
            bema_cpu_offload=False,
            device_properties=gb10_props,
        )
        is False
    )
    assert (
        validate_bema_cpu_offload_device_policy(
            torch.device("cuda:0"),
            bema_cpu_offload=True,
            device_properties=rtx6000_props,
        )
        is True
    )
    assert (
        validate_bema_cpu_offload_device_policy(
            torch.device("cuda:0"),
            bema_cpu_offload=True,
            device_properties=h100_props,
        )
        is True
    )
    assert (
        validate_bema_cpu_offload_device_policy(
            torch.device("cpu"),
            bema_cpu_offload=True,
        )
        is True
    )

    # 3) Bit-exact `0.000e+00` parity between `bema_cpu_offload=True` and `False` across
    #    pre-cool, auto-cooldown entry, steady cooldown, NaN rollback, `eval()`/`train()`,
    #    and `state_dict()`/`load_state_dict()` round-trip (0 host syncs!).
    shapes = ((32, 32), (40, 24), (2, 16, 16), (256,))
    ps_gpu = [
        nn.Parameter(_det_randn(sh, seed=11100 + i, dtype=torch.float32))
        for i, sh in enumerate(shapes)
    ]
    ps_off = [nn.Parameter(p.detach().clone()) for p in ps_gpu]

    kw_common: dict[str, Any] = dict(
        lr=1.5e-2,
        weight_decay=1e-2,
        muon_momentum=0.90,
        nesterov_muon=True,
        modular_duality=True,
        use_polar_express=True,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        bema_kappa=0.55,
        bema_eta=0.45,
        bema_lag_scale=1.0,
        bema_rho=4.0,
        wsd_total_steps=10,
        wsd_warmup_frac=0.10,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=256,
    )
    opt_gpu = ScheduleFreeMuonOptimizer(ps_gpu, bema_cpu_offload=False, **kw_common)
    opt_off = ScheduleFreeMuonOptimizer(ps_off, bema_cpu_offload=True, **kw_common)
    assert opt_off.bema_cpu_offload is True
    assert all(g["bema_cpu_offload"] is True for g in opt_off.param_groups)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for s in range(10):
            grads = [
                _det_randn(sh, seed=11200 + 16 * s + i, dtype=torch.float32)
                for i, sh in enumerate(shapes)
            ]
            if s == 6:
                grads[0] = grads[0].clone()
                grads[0][31, 31] = float("nan")
                grads[3] = grads[3].clone()
                grads[3][255] = 1.0e25  # finite grad overflowing exp_avg_sq!
            fi = torch.ones((), dtype=torch.bool) if s == 7 else None
            for pg, po, g in zip(ps_gpu, ps_off, grads, strict=True):
                pg.grad = g.clone()
                po.grad = g.clone()
            opt_gpu.step(found_inf=fi)
            opt_off.step(found_inf=fi)

        for pg, po in zip(ps_gpu, ps_off, strict=True):
            assert torch.equal(pg.detach(), po.detach())
            assert opt_off.state[po]["bema_anchor"].device.type == "cpu"
            assert opt_off.state[po]["bema_ema"].device.type == "cpu"
            for k in ("x", "z", "bema_anchor", "bema_ema", "bema_step", "bema_entered"):
                assert torch.equal(opt_gpu.state[pg][k], opt_off.state[po][k]), f"Drift in {k}"

        opt_gpu.eval()
        opt_off.eval()
        for pg, po in zip(ps_gpu, ps_off, strict=True):
            assert torch.equal(pg.detach(), po.detach())
        opt_gpu.train()
        opt_off.train()
        for pg, po in zip(ps_gpu, ps_off, strict=True):
            assert torch.equal(pg.detach(), po.detach())
    assert guard.clean is True

    # 4) `state_dict()` persistence & fail-closed tampered value rejection
    sd_off = copy.deepcopy(opt_off.state_dict())
    assert all(g["bema_cpu_offload"] is True for g in sd_off["param_groups"])
    ps_rt = [nn.Parameter(p.detach().clone()) for p in ps_off]
    opt_rt = ScheduleFreeMuonOptimizer(ps_rt, lr=1.5e-2, bema_cpu_offload=False)
    opt_rt.load_state_dict(sd_off)
    assert opt_rt.bema_cpu_offload is True
    assert all(opt_rt.state[p]["bema_anchor"].device.type == "cpu" for p in ps_rt)

    sd_bad = copy.deepcopy(sd_off)
    sd_bad["param_groups"][0]["bema_cpu_offload"] = 1
    with pytest.raises(ValueError, match="bema_cpu_offload must be a strict bool"):
        opt_rt.load_state_dict(sd_bad)


def test_ns_batch_max_bytes_decoupled_validation_persistence_and_bmm_batching() -> None:
    """Prove decoupled `ns_batch_max_bytes`: fail-closed validation, `state_dict`, batched `bmm`."""
    p0 = nn.Parameter(_det_randn((8, 8), seed=12001, dtype=torch.float32))
    for bad_ns in (0, -1, -1024, True, False, 1.5, "256"):
        with pytest.raises(ValueError, match="ns_batch_max_bytes must be None or an int >= 1"):
            ScheduleFreeMuonOptimizer([p0], lr=1e-3, ns_batch_max_bytes=bad_ns)

    # 6 identical [64, 64] matrices (6 * 16 KiB = 96 KiB) with tiny `step_chunk_max_elems=4096`
    # (16 KiB -> single matrix!) yet explicit `ns_batch_max_bytes=256 * 1024` (256 KiB):
    # MUST batch into multi-matrix `bmm` (`batch >= 4`) while commit STILL slices at `4096` elems!
    ps_batch = [
        nn.Parameter(_det_randn((64, 64), seed=12100 + i, dtype=torch.float32)) for i in range(6)
    ]
    ps_ref = [nn.Parameter(p.detach().clone()) for p in ps_batch]

    opt_batched = ScheduleFreeMuonOptimizer(
        ps_batch,
        lr=1e-2,
        weight_decay=1e-2,
        muon_momentum=0.85,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=4,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=4_096,
        ns_batch_max_bytes=256 * 1024,
    )
    opt_ref = ScheduleFreeMuonOptimizer(
        ps_ref,
        lr=1e-2,
        weight_decay=1e-2,
        muon_momentum=0.85,
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=4,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
        step_chunk_max_elems=4_194_304,
        ns_batch_max_bytes=256 * 1024,
    )
    assert opt_batched.ns_batch_max_bytes == 256 * 1024

    with (
        ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard,
        _BmmBatchSizeRecorder() as rec,
    ):
        for s in range(4):
            for i, (pb, pr) in enumerate(zip(ps_batch, ps_ref, strict=True)):
                g = _det_randn((64, 64), seed=12200 + 16 * s + i, dtype=torch.float32)
                pb.grad = g.clone()
                pr.grad = g.clone()
            opt_batched.step()
            opt_ref.step()
    assert guard.clean is True
    assert max(rec.bmm_batches, default=0) >= 4, (
        f"Expected decoupled ns_batch_max_bytes to batch >=4 matrices in bmm, got {rec.bmm_batches}"
    )
    for pb, pr in zip(ps_batch, ps_ref, strict=True):
        assert torch.allclose(pb.detach(), pr.detach(), rtol=1e-6, atol=1e-6)

    # Persistence in state_dict / load_state_dict + fail-closed on tampered checkpoint
    sd = copy.deepcopy(opt_batched.state_dict())
    assert sd["param_groups"][0]["ns_batch_max_bytes"] == 256 * 1024
    ps_rt = [nn.Parameter(p.detach().clone()) for p in ps_batch]
    opt_rt = ScheduleFreeMuonOptimizer(ps_rt, lr=1e-2)
    assert opt_rt.ns_batch_max_bytes is None
    opt_rt.load_state_dict(sd)
    assert opt_rt.ns_batch_max_bytes == 256 * 1024

    sd_bad = copy.deepcopy(sd)
    sd_bad["param_groups"][0]["ns_batch_max_bytes"] = True
    with pytest.raises(ValueError, match="ns_batch_max_bytes must be None or an int >= 1"):
        opt_rt.load_state_dict(sd_bad)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Requires CUDA GPU for live Triton FP32 ScheduleFreeMuon+BEMA commit parity",
)
def test_cuda_triton_sf_muon_and_adamw_bema_commit_zero_ulp_parity_rollback_and_unified_guard() -> (
    None
):
    """Prove `0.000e+00` GPU Triton parity, atomic rollback, degenerate shapes & GB10 guard."""
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        HAS_FUSED_OPT_TRITON,
        triton_sf_adamw_bema_commit_fp32,
        triton_sf_muon_bema_commit_fp32,
    )
    from mars_titan.ops.blackwell_fp32_profile import (
        detect_unified_memory_gpu_profile,
        enforce_unified_memory_hard_cap,
    )

    assert HAS_FUSED_OPT_TRITON is True
    assert callable(triton_sf_muon_bema_commit_fp32)
    assert callable(triton_sf_adamw_bema_commit_fp32)
    enforce_unified_memory_hard_cap(device=0, max_total_system_gib=117.0, requested_fraction=0.50)

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    is_unified = detect_unified_memory_gpu_profile(
        gpu_name=str(props.name),
        cc_major=int(props.major),
        cc_minor=int(props.minor),
        gpu_total_bytes=int(props.total_memory),
        host_total_bytes=int(props.total_memory),
        is_integrated=bool(getattr(props, "is_integrated", False)),
    )
    if is_unified:
        p_u = nn.Parameter(torch.ones((8, 8), device=dev, dtype=torch.float32))
        with pytest.raises(
            ValueError, match="bema_cpu_offload is forbidden on unified-memory GPUs"
        ):
            ScheduleFreeMuonOptimizer([p_u], lr=1e-3, bema_cpu_offload=True)
        # Also verify add_param_group cannot smuggle a unified-GPU param onto an offloaded opt.
        p_cpu_seed = nn.Parameter(torch.ones((8, 8), dtype=torch.float32))
        opt_cpu_off = ScheduleFreeMuonOptimizer([p_cpu_seed], lr=1e-3, bema_cpu_offload=True)
        with pytest.raises(
            ValueError, match="bema_cpu_offload is forbidden on unified-memory GPUs"
        ):
            opt_cpu_off.add_param_group({"params": [p_u]})
        assert len(opt_cpu_off.param_groups) == 1
        # P0-4: Moving a CPU model with bema_cpu_offload=True onto unified GB10 MUST fail closed
        # in step(), enter_wsd_cooldown(), and _ensure_bema_buffers()!
        mod_u = nn.Linear(16, 16, bias=False)
        opt_mv = ScheduleFreeMuonOptimizer(
            mod_u.parameters(),
            lr=1e-3,
            bema_cpu_offload=True,
            use_wsd_bema_tail=True,
            wsd_total_steps=4,
            wsd_warmup_frac=0.0,
            wsd_cooldown_frac=0.50,
        )
        mod_u.to(device=dev)
        mod_u.weight.grad = torch.ones_like(mod_u.weight)
        with pytest.raises(
            ValueError, match="bema_cpu_offload is forbidden on unified-memory GPUs"
        ):
            opt_mv.step()
        with pytest.raises(
            ValueError, match="bema_cpu_offload is forbidden on unified-memory GPUs"
        ):
            opt_mv.enter_wsd_cooldown()
        with pytest.raises(
            ValueError, match="bema_cpu_offload is forbidden on unified-memory GPUs"
        ):
            opt_mv._ensure_bema_buffers({}, p=mod_u.weight, y_cur=mod_u.weight.detach())
        # Post-init direct mutation of opt.bema_cpu_offload / group["bema_cpu_offload"] fails closed
        p_mut = nn.Parameter(torch.ones((8, 8), device=dev, dtype=torch.float32))
        opt_mut = ScheduleFreeMuonOptimizer([p_mut], lr=1e-3, bema_cpu_offload=False)
        p_mut.grad = torch.ones_like(p_mut)
        opt_mut.param_groups[0]["bema_cpu_offload"] = True
        with pytest.raises(ValueError, match="Mixed bema_cpu_offload flags"):
            opt_mut.step()
        opt_mut.bema_cpu_offload = True
        with pytest.raises(
            ValueError, match="bema_cpu_offload is forbidden on unified-memory GPUs"
        ):
            opt_mut.step()

    # 1) Full 0.000e+00 (`torch.equal`) parity: Triton commit vs forced-eager fallback across
    #    square/wide/tall 2D & 3D Muon + 1D SF-AdamW, pre-cool -> cooldown entry -> steady cool,
    #    cautious WD (float & tensor wd_mult_t), momentum=0 & 0.90, and last-elem NaN/1e25 guard!
    for cautious_wd, muon_mom, wd_val, use_wd_tensor in (
        (True, 0.90, 1e-2, False),
        (False, 0.0, 1e-2, True),
        (True, 0.0, 0.0, False),
    ):
        shapes: tuple[tuple[int, ...], ...] = (
            (128, 128),  # square 2D Muon
            (193, 97),  # tall prime 2D Muon (non-contiguous transposed NS-5 output!)
            (4, 65, 129),  # wide prime 3D MoE Muon
            (3, 129, 65),  # tall prime 3D MoE Muon (non-contiguous transposed NS-5!)
            (1,),  # 1-element SF-AdamW
            (8193,),  # multi-tile prime 1D SF-AdamW
        )
        ps_tr = [
            nn.Parameter(_det_randn(sh, seed=13000 + i, dtype=torch.float32).to(device=dev))
            for i, sh in enumerate(shapes)
        ]
        ps_ea = [nn.Parameter(p.detach().clone()) for p in ps_tr]

        kw_gpu: dict[str, Any] = dict(
            lr=1.5e-2,
            weight_decay=wd_val,
            muon_momentum=muon_mom,
            nesterov_muon=bool(muon_mom > 0.0),
            modular_duality=True,
            use_polar_express=True,
            cautious_weight_decay=cautious_wd,
            use_wsd_bema_tail=True,
            bema_kappa=0.55,
            bema_eta=0.45,
            bema_lag_scale=1.0,
            bema_rho=4.0,
            wsd_total_steps=8,
            wsd_warmup_frac=0.0,
            wsd_cooldown_frac=0.50,
            step_chunk_max_elems=4_096,
        )
        opt_tr = ScheduleFreeMuonOptimizer(ps_tr, **kw_gpu)
        opt_ea = ScheduleFreeMuonOptimizer(ps_ea, **kw_gpu)
        opt_ea._use_triton_commit = False
        if use_wd_tensor:
            wd_m = torch.full((), 0.75, device=dev, dtype=torch.float32)
            for grp in opt_tr.param_groups:
                grp["_wd_wd_mult_t"] = wd_m
            for grp in opt_ea.param_groups:
                grp["_wd_wd_mult_t"] = wd_m

        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            for s in range(8):
                grads = [
                    _det_randn(sh, seed=13100 + 32 * s + i, dtype=torch.float32).to(device=dev)
                    for i, sh in enumerate(shapes)
                ]
                # Step 5 (in cooldown): poison LAST element of giant tall Muon (idx=1) with NaN
                # and LAST element of giant SF-AdamW (idx=5) with finite 1e25 (exp_avg_sq overflow!)
                snap_1 = ps_tr[1].detach().clone()
                snap_5 = ps_tr[5].detach().clone()
                snap_1_x = opt_tr.state[ps_tr[1]]["x"].detach().clone() if s == 5 else None
                snap_5_v = opt_tr.state[ps_tr[5]]["exp_avg_sq"].detach().clone() if s == 5 else None
                if s == 5:
                    grads[1][-1, -1] = float("nan")
                    grads[5][-1] = 1.0e25
                for pt, pe, g in zip(ps_tr, ps_ea, grads, strict=True):
                    pt.grad = g.clone()
                    pe.grad = g.clone()
                opt_tr.step()
                opt_ea.step()
                if s == 5:
                    assert torch.equal(ps_tr[1].detach(), snap_1)
                    assert torch.equal(ps_tr[5].detach(), snap_5)
                    assert snap_1_x is not None
                    assert torch.equal(opt_tr.state[ps_tr[1]]["x"], snap_1_x)
                    assert snap_5_v is not None and torch.equal(
                        opt_tr.state[ps_tr[5]]["exp_avg_sq"], snap_5_v
                    )

            for pt, pe in zip(ps_tr, ps_ea, strict=True):
                assert torch.equal(pt.detach(), pe.detach()), (
                    f"Triton vs eager drift (caut={cautious_wd}, mom={muon_mom}, wd={wd_val}): "
                    f"max_diff={float((pt.detach() - pe.detach()).abs().max()):.3e}"
                )
                for k in opt_ea.state[pe]:
                    assert torch.equal(opt_tr.state[pt][k], opt_ea.state[pe][k]), (
                        f"Triton vs eager state[{k!r}] drift"
                    )
            opt_tr.eval()
            opt_ea.eval()
            for pt, pe in zip(ps_tr, ps_ea, strict=True):
                assert torch.equal(pt.detach(), pe.detach())
            opt_tr.train()
            opt_ea.train()
            for pt, pe in zip(ps_tr, ps_ea, strict=True):
                assert torch.equal(pt.detach(), pe.detach())
        assert guard.clean is True

    # 2) Degenerate geometries & non-contiguous CUDA views (0-D, 0-elem, transposed, strided, bcast)
    p_0d = nn.Parameter(torch.full((), 1.25, device=dev, dtype=torch.float32))
    p_0el = nn.Parameter(torch.empty((0,), device=dev, dtype=torch.float32))
    p_nc = nn.Parameter(_det_randn((16, 32), seed=13501, dtype=torch.float32).to(device=dev).t())
    p_strided = nn.Parameter(_det_randn((64,), seed=13502, dtype=torch.float32).to(device=dev)[::2])
    p_bcast = nn.Parameter(_det_randn((8, 8), seed=13503, dtype=torch.float32).to(device=dev))
    p_cl = nn.Parameter(
        _det_randn((2, 4, 4, 4), seed=13504, dtype=torch.float32)
        .to(device=dev)
        .to(memory_format=torch.channels_last)
    )
    deg_ps = [p_0d, p_0el, p_nc, p_strided, p_bcast, p_cl]
    opt_deg = ScheduleFreeMuonOptimizer(
        [{"params": deg_ps, "lr": 1e-2, "weight_decay": 1e-2, "use_muon": False}],
        cautious_weight_decay=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=4,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
    )
    for s in range(4):
        p_0d.grad = torch.full((), 0.25, device=dev, dtype=torch.float32)
        p_0el.grad = torch.empty((0,), device=dev, dtype=torch.float32)
        p_nc.grad = _det_randn((16, 32), seed=13600 + s, dtype=torch.float32).to(device=dev).t()
        p_strided.grad = _det_randn((64,), seed=13610 + s, dtype=torch.float32).to(device=dev)[::2]
        p_bcast.grad = (
            _det_randn((1, 8), seed=13620 + s, dtype=torch.float32).to(device=dev).expand(8, 8)
        )
        p_cl.grad = (
            _det_randn((2, 4, 4, 4), seed=13630 + s, dtype=torch.float32)
            .to(device=dev)
            .to(memory_format=torch.channels_last)
        )
        opt_deg.step()
    opt_deg.eval()
    opt_deg.train()
    for p_d in deg_ps:
        assert torch.isfinite(p_d).all()

    # 3) Direct fail-closed guards on Triton entrypoints (CPU device, non-FP32 dtype, len mismatch)
    t_f32 = torch.ones((8, 8), device=dev, dtype=torch.float32)
    t_f64 = torch.ones((8, 8), device=dev, dtype=torch.float64)
    sc1 = torch.ones((1,), device=dev, dtype=torch.float32)
    gf1 = torch.ones((1,), device=dev, dtype=torch.bool)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        triton_sf_muon_bema_commit_fp32(
            {},
            dev=dev,
            ps=[t_f64],
            upds=[t_f64],
            xs=[t_f64],
            zs=[t_f64],
            neg_lr_vec=-sc1,
            ckp1_vec=sc1,
            one_m_ckp1_vec=sc1,
            gf_vec=gf1,
            beta1=0.9,
            wd=0.0,
            cautious_wd=False,
            wd_eff_t=None,
            in_cool_vec=None,
            enter_vec=None,
            ancs=None,
            emas=None,
            bsteps=None,
            bents=None,
            beta_vec=None,
            one_m_beta_vec=None,
            k_cands=None,
        )
    with pytest.raises(ValueError, match="requires a CUDA device"):
        triton_sf_adamw_bema_commit_fp32(
            {},
            dev=torch.device("cpu"),
            ps=[t_f32],
            gs=[t_f32],
            xs=[t_f32],
            zs=[t_f32],
            vs=[t_f32],
            neg_lr_vec=-sc1,
            ckp1_vec=sc1,
            one_m_ckp1_vec=sc1,
            bc2_vec=sc1,
            gf_vec=gf1,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            wd=0.0,
            cautious_wd=False,
            wd_eff_t=None,
            in_cool_vec=None,
            enter_vec=None,
            ancs=None,
            emas=None,
            bsteps=None,
            bents=None,
            beta_vec=None,
            one_m_beta_vec=None,
            k_cands=None,
        )
    with pytest.raises(ValueError, match="length mismatch"):
        triton_sf_adamw_bema_commit_fp32(
            {},
            dev=dev,
            ps=[t_f32],
            gs=[t_f32, t_f32],
            xs=[t_f32],
            zs=[t_f32],
            vs=[t_f32],
            neg_lr_vec=-sc1,
            ckp1_vec=sc1,
            one_m_ckp1_vec=sc1,
            bc2_vec=sc1,
            gf_vec=gf1,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            wd=0.0,
            cautious_wd=False,
            wd_eff_t=None,
            in_cool_vec=None,
            enter_vec=None,
            ancs=None,
            emas=None,
            bsteps=None,
            bents=None,
            beta_vec=None,
            one_m_beta_vec=None,
            k_cands=None,
        )

    # 4) P1-5: Direct fail-closed numel, transposed-u shape & scalar vector metadata guards
    t_f32_32 = torch.ones((4, 8), device=dev, dtype=torch.float32)
    with pytest.raises(ValueError, match="numel mismatch"):
        triton_sf_muon_bema_commit_fp32(
            {},
            dev=dev,
            ps=[t_f32],
            upds=[t_f32],
            xs=[t_f32_32],
            zs=[t_f32],
            neg_lr_vec=-sc1,
            ckp1_vec=sc1,
            one_m_ckp1_vec=sc1,
            gf_vec=gf1,
            beta1=0.9,
            wd=0.0,
            cautious_wd=False,
            wd_eff_t=None,
            in_cool_vec=None,
            enter_vec=None,
            ancs=None,
            emas=None,
            bsteps=None,
            bents=None,
            beta_vec=None,
            one_m_beta_vec=None,
            k_cands=None,
        )
    u_bad_tr = torch.ones((16, 4), device=dev, dtype=torch.float32).t()  # (4, 16) != (8, 8)
    with pytest.raises(ValueError, match="transposed upds"):
        triton_sf_muon_bema_commit_fp32(
            {},
            dev=dev,
            ps=[t_f32],
            upds=[u_bad_tr],
            xs=[t_f32],
            zs=[t_f32],
            neg_lr_vec=-sc1,
            ckp1_vec=sc1,
            one_m_ckp1_vec=sc1,
            gf_vec=gf1,
            beta1=0.9,
            wd=0.0,
            cautious_wd=False,
            wd_eff_t=None,
            in_cool_vec=None,
            enter_vec=None,
            ancs=None,
            emas=None,
            bsteps=None,
            bents=None,
            beta_vec=None,
            one_m_beta_vec=None,
            k_cands=None,
        )
    with pytest.raises(ValueError, match="shape mismatch for neg_lr_vec"):
        triton_sf_muon_bema_commit_fp32(
            {},
            dev=dev,
            ps=[t_f32],
            upds=[t_f32],
            xs=[t_f32],
            zs=[t_f32],
            neg_lr_vec=torch.ones((2,), device=dev, dtype=torch.float32),
            ckp1_vec=sc1,
            one_m_ckp1_vec=sc1,
            gf_vec=gf1,
            beta1=0.9,
            wd=0.0,
            cautious_wd=False,
            wd_eff_t=None,
            in_cool_vec=None,
            enter_vec=None,
            ancs=None,
            emas=None,
            bsteps=None,
            bents=None,
            beta_vec=None,
            one_m_beta_vec=None,
            k_cands=None,
        )


def test_pass2_p0_p1_p2_cpu_mixed_offload_and_atomic_counter_v_rollback() -> None:
    """CPU regression for P0-4 mixed offload, P1-2 atomic step/wsum rollback, and P2-3 v gate."""
    p1 = nn.Parameter(_det_randn((8, 8), seed=14001, dtype=torch.float32))
    p2 = nn.Parameter(_det_randn((8, 8), seed=14002, dtype=torch.float32))

    # P0-4: Mixed bema_cpu_offload across param_groups fails closed in __init__, add_param_group,
    # and load_state_dict!
    with pytest.raises(ValueError, match="Mixed bema_cpu_offload flags"):
        ScheduleFreeMuonOptimizer(
            [
                {"params": [p1], "lr": 1e-3, "bema_cpu_offload": True},
                {"params": [p2], "lr": 1e-3, "bema_cpu_offload": False},
            ],
            lr=1e-3,
        )
    opt_mix = ScheduleFreeMuonOptimizer([p1], lr=1e-3, bema_cpu_offload=False)
    with pytest.raises(ValueError, match="Mixed bema_cpu_offload flags"):
        opt_mix.add_param_group({"params": [p2], "bema_cpu_offload": True})
    assert len(opt_mix.param_groups) == 1
    sd_bad = opt_mix.state_dict()
    sd_bad["param_groups"].append({**sd_bad["param_groups"][0], "bema_cpu_offload": True})
    with pytest.raises(ValueError, match="Mixed bema_cpu_offload flags"):
        opt_mix.load_state_dict(sd_bad)

    # P1-2: Exact `#3208` CPU reproducer — finite `1e25` overflow on step 1 MUST roll back
    # `step -> 0` and `weight_sum -> 0.0`, preserve `0.000e+00` eval()->train() across non-dyadic
    # `beta1 in (0.85, 0.91)`, and match `NaN` rollback on the subsequent clean step!
    for b1_val in (0.85, 0.91):
        p_ov = nn.Parameter(_det_randn((1024,), seed=14100, dtype=torch.float32))
        p_nan = nn.Parameter(p_ov.detach().clone())
        p_init = p_ov.detach().clone()
        opt_ov = ScheduleFreeMuonOptimizer(
            [p_ov],
            lr=1e-2,
            betas=(b1_val, 0.95),
            use_wsd_bema_tail=True,
            wsd_total_steps=8,
            wsd_warmup_frac=0.0,
            wsd_cooldown_frac=0.50,
        )
        opt_nan = ScheduleFreeMuonOptimizer(
            [p_nan],
            lr=1e-2,
            betas=(b1_val, 0.95),
            use_wsd_bema_tail=True,
            wsd_total_steps=8,
            wsd_warmup_frac=0.0,
            wsd_cooldown_frac=0.50,
        )
        g_ov = torch.ones_like(p_ov)
        g_ov[-1] = 1.0e25
        g_nan = torch.ones_like(p_nan)
        g_nan[-1] = float("nan")
        p_ov.grad = g_ov
        p_nan.grad = g_nan
        opt_ov.step()
        opt_nan.step()
        assert torch.equal(p_ov.detach(), p_init)
        assert int(opt_ov.state[p_ov]["step"]) == 0
        assert float(opt_ov.state[p_ov]["weight_sum"]) == 0.0
        opt_ov.eval()
        opt_ov.train()
        assert torch.equal(p_ov.detach(), p_init), f"P1-2 eval->train ULP drift at beta1={b1_val}"
        # Next clean step must match NaN-rolled-back optimizer bit-for-bit (`ckp1 == 1.0`)!
        p_ov.grad = torch.full_like(p_ov, 0.5)
        p_nan.grad = torch.full_like(p_nan, 0.5)
        opt_ov.step()
        opt_nan.step()
        assert torch.equal(p_ov.detach(), p_nan.detach())
        assert torch.equal(opt_ov.state[p_ov]["x"], opt_nan.state[p_nan]["x"])

    # P2-3: SF-AdamW `v_new` finite (`ok_v=True`) + `z_cand` overflow (`ok_z=False`) MUST NOT
    # mutate `exp_avg_sq`, `p`, `x`, `z`, `step`, or `weight_sum` (both chunked and giant-sliced)!
    for chunk_sz in (16, 1024):
        p_zc = nn.Parameter(torch.full((64,), 3.0e38, dtype=torch.float32))
        opt_zc = ScheduleFreeMuonOptimizer(
            [p_zc],
            lr=1.0e38,
            weight_decay=0.0,
            step_chunk_max_elems=chunk_sz,
        )
        p_zc.grad = torch.full((64,), -1.0, dtype=torch.float32)
        opt_zc.step()
        assert torch.equal(opt_zc.state[p_zc]["exp_avg_sq"], torch.zeros_like(p_zc))
        assert torch.equal(p_zc.detach(), torch.full((64,), 3.0e38, dtype=torch.float32))
        assert int(opt_zc.state[p_zc]["step"]) == 0
        assert float(opt_zc.state[p_zc]["weight_sum"]) == 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Requires live CUDA GPU for Pass-2 Triton & offload regression proofs",
)
def test_cuda_pass2_p0_p1_p2_zero_sync_subnormal_ftz_nan_wd0_and_offload_atomic() -> None:
    """Live GPU regression covering P0-1, P0-2, P0-3, P1-1, P1-3, P1-4, P2-2, P2-3 on GB10."""
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        HAS_FUSED_OPT_TRITON,
        triton_sf_muon_bema_commit_fp32,
    )
    from mars_titan.ops.blackwell_fp32_profile import enforce_unified_memory_hard_cap

    assert HAS_FUSED_OPT_TRITON is True
    enforce_unified_memory_hard_cap(device=0, max_total_system_gib=117.0, requested_fraction=0.50)
    dev = torch.device("cuda:0")

    # 1) P0-3: Zero synchronizing CUDA ops under `torch.cuda.set_sync_debug_mode("error")` on
    #    both `2x [32, 32]` batched Muon AND `40` distinct-shape Muon (no >=32 cache-wipe thrash)!
    ps_2 = [
        nn.Parameter(_det_randn((32, 32), seed=15000 + i, dtype=torch.float32).to(device=dev))
        for i in range(2)
    ]
    opt_2 = ScheduleFreeMuonOptimizer(
        [{"params": ps_2, "lr": 1e-2, "use_muon": True}],
        muon_momentum=0.90,
        use_wsd_bema_tail=True,
        wsd_total_steps=6,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
    )
    ps_40 = [
        nn.Parameter(
            _det_randn((16 + i, 16 + i), seed=15100 + i, dtype=torch.float32).to(device=dev)
        )
        for i in range(40)
    ]
    opt_40 = ScheduleFreeMuonOptimizer(
        [{"params": ps_40, "lr": 1e-2, "use_muon": True}],
        muon_momentum=0.0,
        use_wsd_bema_tail=True,
        wsd_total_steps=8,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
    )
    # Warmup step 0 compiles Triton JIT kernels; steady-state steps 1..4 MUST have 0 syncs!
    for p in ps_2:
        p.grad = _det_randn(tuple(p.shape), seed=15200, dtype=torch.float32).to(device=dev)
    opt_2.step()
    for p in ps_40:
        p.grad = _det_randn(tuple(p.shape), seed=15201, dtype=torch.float32).to(device=dev)
    opt_40.step()
    grads_2_steps = [
        [
            _det_randn(tuple(p.shape), seed=15300 + 10 * s + idx_p, dtype=torch.float32).to(
                device=dev
            )
            for idx_p, p in enumerate(ps_2)
        ]
        for s in range(1, 5)
    ]
    grads_40_steps = [
        [
            _det_randn(tuple(p.shape), seed=15400 + 50 * s + idx_p, dtype=torch.float32).to(
                device=dev
            )
            for idx_p, p in enumerate(ps_40)
        ]
        for s in range(1, 5)
    ]
    torch.cuda.synchronize()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Synchronization debug mode is a prototype feature",
                category=UserWarning,
            )
            torch.cuda.set_sync_debug_mode("error")
        for g2_list, g40_list in zip(grads_2_steps, grads_40_steps, strict=True):
            for p, g in zip(ps_2, g2_list, strict=True):
                p.grad = g
            opt_2.step()
            for p, g in zip(ps_40, g40_list, strict=True):
                p.grad = g
            opt_40.step()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert len(opt_40._sf_triton_topo_cache) >= 40

    # 2) P1-1: Pure `#1934` IEEE-754 subnormals (`enable_reflect_ftz=False`) — exact `0.000e+00`
    #    parity vs eager on normal `g = 1e-21` (`v_new = 5.0446745e-44` subnormal!) AND subnormal
    #    `g = 1e-40` (`eps = 1e-10 -> u = 1e-30`, NOT flushed to 0!).
    for g_val, eps_val, p_init_val, expect_v_pos, expect_p_move in (
        (1.0e-21, 1.0e-8, 1.0, True, False),
        (1.0e-40, 1.0e-10, 0.0, False, True),
    ):
        p_t = nn.Parameter(torch.full((128,), p_init_val, device=dev, dtype=torch.float32))
        p_e = nn.Parameter(p_t.detach().clone())
        kw_sub: dict[str, Any] = dict(lr=1.0, betas=(0.9, 0.95), eps=eps_val, weight_decay=0.0)
        o_t = ScheduleFreeMuonOptimizer([p_t], **kw_sub)
        o_e = ScheduleFreeMuonOptimizer([p_e], **kw_sub)
        o_e._use_triton_commit = False
        p_t.grad = torch.full((128,), g_val, device=dev, dtype=torch.float32)
        p_e.grad = torch.full((128,), g_val, device=dev, dtype=torch.float32)
        o_t.step()
        o_e.step()
        assert torch.equal(o_t.state[p_t]["exp_avg_sq"], o_e.state[p_e]["exp_avg_sq"])
        assert torch.equal(p_t.detach(), p_e.detach())
        if expect_v_pos:
            assert float(o_t.state[p_t]["exp_avg_sq"][0]) > 0.0
        if expect_p_move:
            assert float((p_t.detach() - p_init_val).abs().max()) > 0.0

    # 3) P1-4: Triton vs eager `0.000e+00` parity when `p[-1] = NaN` in steady cooldown `wd == 0.0`
    #    (both Muon AND SF-AdamW must roll back p, x, z, ema atomically!).
    pm_t = nn.Parameter(_det_randn((32, 32), seed=15501, dtype=torch.float32).to(device=dev))
    pa_t = nn.Parameter(_det_randn((256,), seed=15502, dtype=torch.float32).to(device=dev))
    pm_e = nn.Parameter(pm_t.detach().clone())
    pa_e = nn.Parameter(pa_t.detach().clone())
    kw_n: dict[str, Any] = dict(
        lr=1e-2,
        weight_decay=0.0,
        use_wsd_bema_tail=True,
        wsd_total_steps=6,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.50,
    )
    om_t = ScheduleFreeMuonOptimizer(
        [{"params": [pm_t], "use_muon": True}, {"params": [pa_t], "use_muon": False}], **kw_n
    )
    om_e = ScheduleFreeMuonOptimizer(
        [{"params": [pm_e], "use_muon": True}, {"params": [pa_e], "use_muon": False}], **kw_n
    )
    om_e._use_triton_commit = False
    for s in range(4):
        gm = _det_randn((32, 32), seed=15510 + s, dtype=torch.float32).to(device=dev)
        ga = _det_randn((256,), seed=15520 + s, dtype=torch.float32).to(device=dev)
        pm_t.grad, pm_e.grad = gm.clone(), gm.clone()
        pa_t.grad, pa_e.grad = ga.clone(), ga.clone()
        om_t.step()
        om_e.step()
    with torch.no_grad():
        pm_t[-1, -1] = float("nan")
        pm_e[-1, -1] = float("nan")
        pa_t[-1] = float("nan")
        pa_e[-1] = float("nan")
    gm_p = _det_randn((32, 32), seed=15599, dtype=torch.float32).to(device=dev)
    ga_p = _det_randn((256,), seed=15598, dtype=torch.float32).to(device=dev)
    pm_t.grad, pm_e.grad = gm_p.clone(), gm_p.clone()
    pa_t.grad, pa_e.grad = ga_p.clone(), ga_p.clone()
    om_t.step()
    om_e.step()
    assert bool(torch.isnan(pm_t[-1, -1])) and bool(torch.isnan(pm_e[-1, -1]))
    assert bool(torch.isnan(pa_t[-1])) and bool(torch.isnan(pa_e[-1]))
    assert torch.equal(om_t.state[pm_t]["z"], om_e.state[pm_e]["z"])
    assert torch.equal(om_t.state[pm_t]["bema_ema"], om_e.state[pm_e]["bema_ema"])
    assert torch.equal(om_t.state[pa_t]["z"], om_e.state[pa_e]["z"])
    assert torch.equal(om_t.state[pa_t]["bema_ema"], om_e.state[pa_e]["bema_ema"])

    # 4) P2-2 + P2-3(0-elem): Non-aliasing bad_mask return AND 0-elem tensor BEMA metadata update
    cache_dir: dict[Any, Any] = {}
    p0 = torch.empty((0,), device=dev, dtype=torch.float32)
    p1 = torch.ones((16,), device=dev, dtype=torch.float32)
    u_bad = torch.full((16,), float("nan"), device=dev, dtype=torch.float32)
    u_ok = torch.ones((16,), device=dev, dtype=torch.float32)
    bs0 = torch.zeros((), device=dev, dtype=torch.int64)
    bs1 = torch.zeros((), device=dev, dtype=torch.int64)
    be0 = torch.zeros((), device=dev, dtype=torch.bool)
    be1 = torch.zeros((), device=dev, dtype=torch.bool)
    sc2 = torch.full((2,), 0.1, device=dev, dtype=torch.float32)
    t2 = torch.ones((2,), device=dev, dtype=torch.bool)
    kc2 = torch.ones((2,), device=dev, dtype=torch.int64)
    bm1 = triton_sf_muon_bema_commit_fp32(
        cache_dir,
        dev=dev,
        ps=[p0, p1],
        upds=[p0.clone(), u_bad],
        xs=[p0.clone(), p1.clone()],
        zs=[p0.clone(), p1.clone()],
        neg_lr_vec=-sc2,
        ckp1_vec=sc2,
        one_m_ckp1_vec=1.0 - sc2,
        gf_vec=t2,
        beta1=0.9,
        wd=0.0,
        cautious_wd=False,
        wd_eff_t=None,
        in_cool_vec=t2,
        enter_vec=t2,
        ancs=[p0.clone(), p1.clone()],
        emas=[p0.clone(), p1.clone()],
        bsteps=[bs0, bs1],
        bents=[be0, be1],
        beta_vec=sc2,
        one_m_beta_vec=1.0 - sc2,
        k_cands=kc2,
    )
    assert int(bs0) == 1 and bool(be0) is True
    assert int(bm1[1]) != 0
    bm1_snap = bm1.clone()
    bm2 = triton_sf_muon_bema_commit_fp32(
        cache_dir,
        dev=dev,
        ps=[p0, p1],
        upds=[p0.clone(), u_ok],
        xs=[p0.clone(), p1.clone()],
        zs=[p0.clone(), p1.clone()],
        neg_lr_vec=-sc2,
        ckp1_vec=sc2,
        one_m_ckp1_vec=1.0 - sc2,
        gf_vec=t2,
        beta1=0.9,
        wd=0.0,
        cautious_wd=False,
        wd_eff_t=None,
        in_cool_vec=t2,
        enter_vec=t2,
        ancs=[p0.clone(), p1.clone()],
        emas=[p0.clone(), p1.clone()],
        bsteps=[bs0, bs1],
        bents=[be0, be1],
        beta_vec=sc2,
        one_m_beta_vec=1.0 - sc2,
        k_cands=kc2,
    )
    assert bm1.data_ptr() != bm2.data_ptr()
    assert torch.equal(bm1, bm1_snap)

    # 5) P0-1 + P0-2 + P1-3: Live CUDA cross-stream DMA offload determinism (`4x [256, 256]` x 5
    #    trials -> 0.000e+00 across ALL 5!) + 2-pass atomic rollback on `ema[-1,-1]=NaN` (`8`
    #    slices > 4-slot pinned ring -> 0 partial writes & `bema_step` stays 3!).
    opt_dma = ScheduleFreeMuonOptimizer(
        [nn.Parameter(torch.ones((4, 4), device=dev, dtype=torch.float32))], lr=1e-3
    )
    ref_emas: list[torch.Tensor] | None = None
    for _trial in range(5):
        opt_dma._bema_offload_entered_pids.clear()
        p_posts = [
            _det_randn((256, 256), seed=16000 + i, dtype=torch.float32).to(device=dev)
            for i in range(4)
        ]
        ancs_h = [torch.zeros((256, 256), dtype=torch.float32) for _ in range(4)]
        emas_h = [torch.zeros((256, 256), dtype=torch.float32) for _ in range(4)]
        bsteps_d = [torch.zeros((), device=dev, dtype=torch.int64) for _ in range(4)]
        bents_d = [torch.zeros((), device=dev, dtype=torch.bool) for _ in range(4)]
        for st_idx in range(1, 11):
            beta_s = torch.full((), 0.25 / st_idx, device=dev, dtype=torch.float32)
            omb_s = 1.0 - beta_s
            kc_s = torch.full((), st_idx, device=dev, dtype=torch.int64)
            ok_t = torch.ones((), device=dev, dtype=torch.bool)
            ent_s = (
                torch.ones((), device=dev, dtype=torch.bool)
                if st_idx == 1
                else torch.zeros((), device=dev, dtype=torch.bool)
            )
            for i in range(4):
                p_posts[i].add_(0.01 * (i + 1))
                yp_sl = (
                    [_det_randn((256, 256), seed=16100 + i, dtype=torch.float32)]
                    if st_idx == 1
                    else None
                )
                opt_dma._enqueue_cuda_bema_offload_slice(
                    dev=dev,
                    p_post=p_posts[i],
                    y_prev_host_slices=yp_sl,
                    anc_host=ancs_h[i],
                    ema_host=emas_h[i],
                    ok_y_s=ok_t,
                    in_cool_s=ok_t,
                    safe_ent_s=ent_s,
                    beta_dt=beta_s,
                    one_m_beta_dt=omb_s,
                    max_elems=65536,
                    b_step_t=bsteps_d[i],
                    ent_t=bents_d[i],
                    k_cand_s=kc_s,
                    param_id=9000 + i,
                )
            opt_dma._drain_bema_offload_queue()
        assert all(int(bs) == 10 and bool(be) for bs, be in zip(bsteps_d, bents_d, strict=True))
        assert all((9000 + i) in opt_dma._bema_offload_entered_pids for i in range(4))
        if ref_emas is None:
            ref_emas = [e.clone() for e in emas_h]
        else:
            for e_cur, e_ref in zip(emas_h, ref_emas, strict=True):
                assert torch.equal(e_cur, e_ref), "P0-1 cross-stream sc_dev UAF drift detected!"

    # P0-2: 8-slice (>4-slot ring!) tensor with `ema_host[-1, -1] = NaN` -> 0 partial writes!
    p_post_8 = _det_randn((64, 64), seed=16200, dtype=torch.float32).to(device=dev)
    anc_8 = torch.zeros((64, 64), dtype=torch.float32)
    ema_8 = _det_randn((64, 64), seed=16201, dtype=torch.float32)
    ema_8[-1, -1] = float("nan")
    ema_8_snap = ema_8.clone()
    anc_8_snap = anc_8.clone()
    bs_8 = torch.full((), 3, device=dev, dtype=torch.int64)
    be_8 = torch.zeros((), device=dev, dtype=torch.bool)
    opt_dma._enqueue_cuda_bema_offload_slice(
        dev=dev,
        p_post=p_post_8,
        y_prev_host_slices=None,
        anc_host=anc_8,
        ema_host=ema_8,
        ok_y_s=torch.ones((), device=dev, dtype=torch.bool),
        in_cool_s=torch.ones((), device=dev, dtype=torch.bool),
        safe_ent_s=torch.zeros((), device=dev, dtype=torch.bool),
        beta_dt=torch.full((), 0.2, device=dev, dtype=torch.float32),
        one_m_beta_dt=torch.full((), 0.8, device=dev, dtype=torch.float32),
        max_elems=512,
        b_step_t=bs_8,
        ent_t=be_8,
        k_cand_s=torch.full((), 4, device=dev, dtype=torch.int64),
    )
    opt_dma._drain_bema_offload_queue()
    assert torch.equal(ema_8[:8], ema_8_snap[:8]), "P0-2 partial write on slice 0!"
    assert torch.equal(anc_8, anc_8_snap)
    assert int(bs_8) == 3, f"P0-2 bema_step incremented on NaN rollback: {int(bs_8)}"
    assert bool(be_8) is False


_CUOBJDUMP_BIN: str | None = shutil.which("cuobjdump") or (
    "/usr/local/cuda/bin/cuobjdump"
    if pathlib.Path("/usr/local/cuda/bin/cuobjdump").is_file()
    else None
)


@pytest.mark.skipif(
    _CUOBJDUMP_BIN is None,
    reason="Requires cuobjdump for triple-arch cubin verification",
)
@pytest.mark.parametrize("arch_num,arch_name", [(90, "sm_90"), (120, "sm_120"), (121, "sm_121")])
def test_triton_sf_commit_triple_arch_cuobjdump_zero_spill_zero_subfp32_mma(
    arch_num: int,
    arch_name: str,
) -> None:
    """Compile all SF-Muon/SF-AdamW+BEMA Triton kernels on sm_90/sm_120/sm_121 via cuobjdump."""
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        HAS_FUSED_OPT_TRITON,
        SF_COMMIT_COMPILE_OPTIONS,
        get_sf_commit_cuobjdump_specs,
    )

    if not HAS_FUSED_OPT_TRITON:
        pytest.skip("Triton not installed")

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    assert _CUOBJDUMP_BIN is not None
    bad_ptx_re = re.compile(
        r"\b(mma|wgmma|tcgen05\.mma)\b[^\n]*\b(tf32|bf16|f16|f8|f4|e4m3|e5m2)\b"
    )
    bad_ftz_re = re.compile(r"\.ftz\.f32\b")
    bad_sass_re = re.compile(r"\b(HMMA|QMMA|GMMA|HGMMA|QGMMA|BMMA|IMMA|OMMA|UTCHMMA|UTCQMMA)\b")
    bad_local_re = re.compile(r"\b(STL|LDL)(\.\w+)*\b")
    target = GPUTarget("cuda", arch_num, 32)

    specs = get_sf_commit_cuobjdump_specs(arch_name)
    assert len(specs) >= 6
    for label, kernel_fn, sig, constants, num_warps, num_stages in specs:
        src = ASTSource(fn=kernel_fn, signature=sig, constexprs=constants)
        comp = triton_compile(
            src,
            target=target,
            options={
                "num_warps": num_warps,
                "num_stages": num_stages,
                **SF_COMMIT_COMPILE_OPTIONS,
            },
        )
        ptx_src = comp.asm["ptx"]
        ptx_hits = bad_ptx_re.findall(ptx_src)
        assert ptx_hits == [], f"{arch_name} {label} forbidden PTX MMA: {ptx_hits}"
        ftz_hits = bad_ftz_re.findall(ptx_src)
        assert ftz_hits == [], f"{arch_name} {label} forbidden PTX FTZ subnormal flush: {ftz_hits}"
        smem = int(comp.metadata.shared)
        assert smem <= 98_304, f"{arch_name} {label} SMEM={smem} > 98,304 B"
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as tf:
            tf.write(comp.asm["cubin"])
            tf.flush()
            res_u = subprocess.run(
                [_CUOBJDUMP_BIN, "-res-usage", tf.name],
                capture_output=True,
                text=True,
                check=True,
            )
            res_s = subprocess.run(
                [_CUOBJDUMP_BIN, "-sass", tf.name],
                capture_output=True,
                text=True,
                check=True,
            )
        m_stack = re.search(r"STACK:(\d+)", res_u.stdout)
        assert m_stack is not None, f"{arch_name} {label} missing STACK: {res_u.stdout}"
        assert int(m_stack.group(1)) == 0, f"{arch_name} {label} STACK spill: {res_u.stdout}"
        sass_hits = bad_sass_re.findall(res_s.stdout)
        assert sass_hits == [], f"{arch_name} {label} forbidden SASS MMA: {sass_hits}"
        local_hits = bad_local_re.findall(res_s.stdout)
        assert local_hits == [], f"{arch_name} {label} local-mem spill ops: {local_hits}"

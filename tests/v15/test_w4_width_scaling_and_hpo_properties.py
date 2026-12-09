"""Hyper-Exhaustive Deterministic Property & Invariant Tests for Wave-4 Width Scaling & V15 HPO.

Covers all 11 blueprint verification dimensions (`#2941` / `#2942`) in pure CPU IEEE `FP32`/`FP64`:
  - `T-W01`: Extreme, odd, prime, and giant width sweep (`d_model in 1..8192`, `N in 1..4096`)
             across all 5 canonical families `F1..F5` (`0` shape crashes, `0` NaN/Inf, `0` syncs,
             exact `F2` `SO(2)` pair norm conservation + odd trailing scalar preservation).
  - `T-W02`: Memory budget estimator flagging quadratic/cubic `O(N*D^2)` / `O(N^2*D)` buffers
             before allocation while approving `O(N*D*r)` low-rank/segmented allocations.
  - `T-W03`: `muP` + `Complete(d)P` + Spectral-Muon (`sqrt(d_out/d_in)`) coordinate-check
             invariance (`std(delta_h)` & `std(delta_y)` stay `Theta(1)` from `d=32 -> 256 -> 1024`
             and `L=2 -> 4`), vs broken `rms_match + 1/m_N` collapse & `SP` divergence.
  - `T-W04`: Power-iteration spectral-scaled Polar Express & adaptive Coupled Schulz SPD inverse
             convergence up to `D=2048` (`0` `cuSOLVER`, `0` host syncs).
  - `T-W05`: Hardware Triton SMEM cap (`sm_90/100` `227,328 B` vs `sm_120/121` `98,304 B`) &
             automatic multi-tile `BLOCK_TILE` dispatch across `D in 1..8192`.
  - `T-W06`: V15 `UnifiedHorizonHead`, 1-out scalar readout, & surgical 4-module integration
             (`dl_training_sota`, `wave4_innovations_sota`, `full_dataset_autosize_hpo_fp32`,
             `autotuner_sota`).
  - `T-H01`: Mode-A (`< 2024-01-01T00:00:00Z`) bitemporal decision + label-maturity seal,
             purged walk-forward & purged CPCV gap/embargo enforcement, `FM-8` & `EraTag` purity.
  - `T-H02`: Append-only `HPOTrialLedger`, `N_eff` (`max(PR, ONC)`), `DSR`, `Holm-Bonferroni`,
             and embargoed `CSCV PBO` fail-closed rejection of pure Gaussian & Student-t3 noise.
  - `T-H03`: Owen-Sobol QMC low-discrepancy + PriorBand + fidelity-pure HEBO (Kumaraswamy +
             Yeo-Johnson + heteroscedastic Matern-5/2 ARD-GP + `(EI, PI, UCB)` Pareto) + ASHA
             beating random search and certifying genuine Mode-A signal via Two-Stage `muTransfer`.
  - `T-H04`: Zero-Cheat Canary (loss-scale shrinking, padding dilution, abstention/cash-hiding,
             quantile crossing, `FM-8`/`EraTag` leak, sensitivity cliff, shuffled placebo canary)
             and floored loss-weight simplex invariance.
  - `T-H05`: `enabled=False => 0.000e+00` passthrough (`0` RNG/eval side effects), deterministic
             SHA-256 receipts, AST purity, clean-boot `0` knob mutation, and `#1934` IEEE `FP32`.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import math
import os
import pathlib
import subprocess
import sys
import tokenize
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.models.mmarrs.autotuner_sota import SearchSpaceSpec, TPEHyperbandAutoTuner
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.dl_training_sota import apply_mup_init_and_param_groups
from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer
from mars_titan.ops.blackwell_async_concurrency import (
    StrictFP32ViolationError,
    _iter_fp32_precision_nodes,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.v15.contracts.types import ERA_ABSENT, SEAL_CUTOFF_TS_NS, SealViolationError
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
    CANONICAL_FIVE_FAMILIES,
    COMPLETEP_ALPHA_DEFAULT,
    HARD_GROSS_FLOOR_MIN,
    MAX_SMEM_SM12X_BYTES,
    MAX_SMEM_SM90_BYTES,
    PROXY_BASE_DEPTH_DEFAULT,
    PROXY_BASE_WIDTH_DEFAULT,
    SCHEMA_VERSION,
    ArbitraryWidthReferenceModel,
    ArbitraryWidthScalingVerifier,
    CoordinateCheckReport,
    HEBOPriorBandASHASuggester,
    HPOAntiCheatViolationError,
    HPOSealViolationError,
    HPOStatisticalGateVerdict,
    HPOTrialLedger,
    HPOTrialLedgerViolationError,
    ModeABitemporalSplitContract,
    MuPCompletePTransferSpec,
    ParamAxisSpec,
    TransferredHyperparams,
    TrialOutcome,
    V15HPOAndScalingVerifier,
    WidthScalingInvariantError,
    adaptive_coupled_schulz_spd_inverse_fp64,
    assert_hpo_strict_ieee_fp32,
    build_sealed_mode_a_purged_folds,
    build_v15_family_search_space,
    build_v15_mup_muon_param_groups,
    compute_effective_independent_trials,
    compute_holm_bonferroni_pvalues,
    compute_mup_attention_scale,
    compute_mup_completep_param_scales,
    compute_spectral_muon_aspect_scale,
    decode_floored_simplex,
    encode_floored_simplex,
    estimate_memory_and_smem_budget,
    estimate_triton_kernel_smem_and_tile,
    evaluate_hpo_statistical_gate,
    kumaraswamy_warp_unit,
    pareto_nondominated_indices,
    polar_express_orthogonalize_fp32,
    power_iter_spectral_norm_fp64,
    resolve_safe_head_count,
    resolve_safe_head_layout,
    transfer_hyperparams_mup_completep,
    verify_mup_completep_coordinate_invariance,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROD_FILE = REPO_ROOT / "src/mars_titan/v15/tier_b/v15_hpo_and_scaling_verifier.py"
TEST_FILE = pathlib.Path(__file__).resolve()
AUTOSIZE_SCRIPT = REPO_ROOT / "scripts/full_dataset_autosize_hpo_fp32.py"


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


def _det_randn(shape: tuple[int, ...], *, seed: int, dtype: torch.dtype = torch.float32) -> Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randn(shape, generator=gen, dtype=dtype)


def _load_autosize_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "full_dataset_autosize_hpo_fp32_w4", AUTOSIZE_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load scripts/full_dataset_autosize_hpo_fp32.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_valid_mode_a_contract(
    *,
    n_sessions: int = 240,
    assets_per_session: int = 2,
    max_horizon_sessions: int = 5,
    embargo_sessions: int = 5,
    fm8_code: int = 17,
    n_folds: int = 6,
    cv_scheme: str = "purged_walk_forward",
) -> ModeABitemporalSplitContract:
    day_ns = 86_400_000_000_000
    # Anchor well before 2024-01-01T00:00:00Z (`SEAL_CUTOFF_TS_NS`)
    start_ts_ns = SEAL_CUTOFF_TS_NS - (n_sessions + max_horizon_sessions + 30) * day_ns
    s_ids = np.repeat(np.arange(n_sessions, dtype=np.int64), assets_per_session)
    dec_ts = start_ts_ns + s_ids * day_ns
    mat_ts = dec_ts + int(max_horizon_sessions) * day_ns
    fm8_ids = np.full(s_ids.shape, int(fm8_code), dtype=np.int64)
    era_tags = np.ones(s_ids.shape, dtype=np.int64)
    return ModeABitemporalSplitContract(
        decision_ts_ns=dec_ts,
        matured_at_ts_ns=mat_ts,
        session_ids=s_ids,
        fm8_partition_ids=fm8_ids,
        max_horizon_sessions=max_horizon_sessions,
        embargo_sessions=embargo_sessions,
        n_folds=n_folds,
        cv_scheme=cv_scheme,  # literal "purged_walk_forward" or "purged_cpcv"
        era_tags=era_tags,
    )


# ===========================================================================
# 1. AST Hygiene, Clean-Boot Import Purity & `#1934` IEEE FP32/FP64 Strictness
# ===========================================================================


def test_ast_purity_zero_assert_zero_noqa_zero_type_ignore_zero_mocks_zero_sync_and_cusolver() -> (
    None
):
    assert SCHEMA_VERSION == "v15.tier_b.hpo_and_scaling_verifier.1"
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    assert PROXY_BASE_WIDTH_DEFAULT == 64
    assert PROXY_BASE_DEPTH_DEFAULT == 2
    assert COMPLETEP_ALPHA_DEFAULT == 1.0
    assert HARD_GROSS_FLOOR_MIN == 0.65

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
                (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "given")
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


def test_clean_boot_zero_import_knob_mutations_subprocess() -> None:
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
        "import mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier as v15_hpo\n"
        "after = snap()\n"
        "assert before == after, f'Import mutated knobs: {before} -> {after}'\n"
        "torch.backends.fp32_precision = 'ieee'\n"
        "m = v15_hpo.ArbitraryWidthReferenceModel('F1', d_model=7, depth=2)\n"
        "x = torch.ones((3, 8), dtype=torch.float32, requires_grad=True)\n"
        "out = m(x)\n"
        "out.sum().backward()\n"
        "assert x.grad is not None and bool(torch.isfinite(x.grad).all())\n"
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


def test_strict_fp32_policy_rejects_sub_fp32_complex_autocast_default_dtype_and_midgraph_tf32() -> (
    None
):
    ref_mod = ArbitraryWidthReferenceModel("F1", d_model=16, depth=2)
    for bad_dt in (torch.float16, torch.bfloat16, torch.complex64, torch.complex128):
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            ref_mod(torch.ones((4, 8), dtype=bad_dt))

    with pytest.raises(TypeError, match=r"must be a torch\.Tensor"):
        assert_hpo_strict_ieee_fp32("not_a_tensor")  # runtime non-tensor check

    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        assert_hpo_strict_ieee_fp32(torch.ones((2, 4), dtype=torch.int64))

    bad_buf_mod = ArbitraryWidthReferenceModel("F1", d_model=8, depth=1)
    bad_buf_mod.register_buffer("bad_fp16_buf", torch.ones((2,), dtype=torch.float16))
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\): buffer"):
        assert_hpo_strict_ieee_fp32(module=bad_buf_mod)

    bad_param_mod = ArbitraryWidthReferenceModel("F1", d_model=8, depth=1)
    bad_param_mod.readout.weight = nn.Parameter(
        bad_param_mod.readout.weight.to(dtype=torch.bfloat16)
    )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\): parameter"):
        assert_hpo_strict_ieee_fp32(module=bad_param_mod)

    x_ok = _det_randn((4, 8), seed=19, dtype=torch.float32).requires_grad_(True)
    with (
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"),
    ):
        ref_mod(x_ok)

    try:
        torch.set_default_dtype(torch.bfloat16)
        with pytest.raises(
            StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
        ):
            ref_mod(x_ok)
    finally:
        _reset_ieee_knobs()

    # Mid-graph knob flip to 'tf32' BEFORE .backward() MUST fail closed across ALL precision nodes!
    for enabled_flag in (True, False):
        for _lbl, p_node in _iter_fp32_precision_nodes():
            if p_node is None:
                continue
            mod_g = ArbitraryWidthReferenceModel("F2", d_model=9, depth=2, enabled=enabled_flag)
            x_g = _det_randn((3, 8), seed=23, dtype=torch.float32).requires_grad_(True)
            y_g = mod_g(x_g)
            try:
                p_node.fp32_precision = "tf32"
                with pytest.raises(
                    StrictFP32ViolationError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"
                ):
                    y_g.sum().backward()
            finally:
                _reset_ieee_knobs()


# ===========================================================================
# 2. Pillar 1 (`T-W01..T-W06`): Arbitrary Width Invariance & Spectral-muP
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None)
@given(
    d_model=st.integers(min_value=1, max_value=8192),
    target_hd=st.sampled_from([32, 64, 128]),
    max_hd=st.sampled_from([64, 128, 256]),
    req_even=st.booleans(),
)
def test_tw01_resolve_safe_head_count_property_across_all_widths_and_primes(
    d_model: int,
    target_hd: int,
    max_hd: int,
    req_even: bool,
) -> None:
    eff_target = min(target_hd, max_hd)
    n_heads, padded_d = resolve_safe_head_count(
        d_model,
        target_head_dim=eff_target,
        max_head_dim=max_hd,
        require_even_head_dim=req_even,
    )
    layout = resolve_safe_head_layout(
        d_model,
        target_head_dim=eff_target,
        max_head_dim=max_hd,
        require_even_head_dim=req_even,
    )
    assert (n_heads, padded_d) == (layout.n_heads, layout.padded_d_model)
    assert n_heads >= 1
    assert padded_d >= d_model
    assert padded_d % n_heads == 0
    hd = padded_d // n_heads
    assert hd == layout.head_dim
    assert 1 <= hd <= max_hd
    if req_even:
        assert hd % 2 == 0
    assert padded_d - d_model < max_hd
    assert layout.attn_scale > 0.0 and math.isfinite(layout.attn_scale)


def test_tw01_extreme_odd_prime_giant_width_sweep_and_f2_so2_conservation() -> None:
    # Explicit check on hostile primes and powers of two up to 8192
    for d_explicit in (1, 2, 3, 7, 16, 17, 32, 64, 65, 128, 256, 257, 1024, 1031, 2048, 4096, 8192):
        nh, pd = resolve_safe_head_count(d_explicit, target_head_dim=64, max_head_dim=256)
        assert pd >= d_explicit and pd % nh == 0 and 1 <= (pd // nh) <= 256
        if d_explicit in (1, 3, 7, 16, 17, 32, 64, 65, 128, 256, 1024, 2048, 4096, 8192):
            assert pd == d_explicit
        if d_explicit == 257:
            assert nh < 32 and (pd // nh) <= 256

    with pytest.raises(TypeError, match=r"d_model must be a strict int"):
        resolve_safe_head_count(True)
    with pytest.raises(ValueError, match=r"d_model must be >= 1"):
        resolve_safe_head_count(0)
    with pytest.raises(ValueError, match=r"target_head_dim must be >= 1"):
        resolve_safe_head_count(64, target_head_dim=0)
    with pytest.raises(ValueError, match=r"max_head_dim must be >= target_head_dim"):
        resolve_safe_head_count(64, target_head_dim=128, max_head_dim=64)
    with pytest.raises(ValueError, match=r"require_even_head_dim=True requires max_head_dim >= 2"):
        resolve_safe_head_count(64, target_head_dim=1, max_head_dim=1, require_even_head_dim=True)

    # Disabled verifier returns exact deterministic passthrough report
    dis_ver = ArbitraryWidthScalingVerifier("F1", enabled=False)
    dis_rep = dis_ver.verify_width_sweep(widths=(1, 17, 64), batch_sizes=(2,))
    assert dis_rep["enabled"] is False
    assert dis_rep["max_abs_delta"] == 0.0
    assert dis_rep["passed"] is True

    with pytest.raises(ValueError, match=r"CANONICAL_FIVE_FAMILIES"):
        ArbitraryWidthScalingVerifier("F6")
    with pytest.raises(ValueError, match=r"CANONICAL_FIVE_FAMILIES"):
        ArbitraryWidthScalingVerifier(" F1 ")

    # Full 5-family forward + backward zero-sync proof across odd/prime/extreme widths & N
    bad_tensors: list[Tensor] = []
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        for fam in CANONICAL_FIVE_FAMILIES:
            ver_zs = ArbitraryWidthScalingVerifier(fam, input_dim=8, out_dim=3, seed=101)
            for w_zs in (1, 3, 7, 16, 17, 64, 65, 257, 1024):
                _, bad_t = ver_zs.forward_backward_zero_sync(d_model=w_zs, batch_size=3, depth=2)
                bad_tensors.append(bad_t)
    assert all(int(float(bt)) == 0 for bt in bad_tensors)

    for fam in CANONICAL_FIVE_FAMILIES:
        ver = ArbitraryWidthScalingVerifier(fam, input_dim=8, out_dim=3, seed=101)
        rep_small = ver.verify_width_sweep(
            widths=(1, 3, 7, 16, 17, 32, 64, 65, 128, 256, 257, 512),
            batch_sizes=(1, 2, 7),
        )
        assert rep_small["passed"] is True, f"{fam} small sweep failed: {rep_small}"
        assert rep_small["nan_or_inf_count"] == 0

    # Giant D=2048, 4096 (with N=8) and Giant N=4096 (with D=32) on CPU without OOM
    ver_f2 = ArbitraryWidthScalingVerifier("F2", input_dim=8, out_dim=3, seed=202)
    rep_giant_d = ver_f2.verify_width_sweep(widths=(2048, 4096), batch_sizes=(8,))
    assert rep_giant_d["passed"] is True
    rep_giant_n = ver_f2.verify_width_sweep(widths=(17, 32), batch_sizes=(512, 4096))
    assert rep_giant_n["passed"] is True

    # Explicit F2 planar SO(2) pair norm conservation & odd trailing scalar identity passthrough
    f2_odd = ArbitraryWidthReferenceModel("F2", d_model=7, depth=2, input_dim=8, out_dim=3)
    h_in = _det_randn((5, 7), seed=303, dtype=torch.float32) * 10.0
    h_rot = f2_odd.apply_f2_planar_so2(h_in)
    # 3 planar pairs (0..5) preserve exact Euclidean pair radius; index 6 is preserved identically!
    r_before = h_in[:, :6].reshape(5, 3, 2).to(torch.float64).norm(dim=-1)
    r_after = h_rot.detach()[:, :6].reshape(5, 3, 2).to(torch.float64).norm(dim=-1)
    assert float((r_before - r_after).abs().max()) < 1e-6
    assert torch.equal(h_rot.detach()[:, 6], h_in[:, 6])

    # d_model = 1 (0 pairs, 1 trailing scalar) preserves input bit-for-bit without empty Linear(1,0)
    f2_one = ArbitraryWidthReferenceModel("F2", d_model=1, depth=2, input_dim=8, out_dim=3)
    h1 = _det_randn((4, 1), seed=304, dtype=torch.float32)
    assert torch.equal(f2_one.apply_f2_planar_so2(h1), h1)

    # Overflow-safe dyadic RMSNorm handles |x| = 1e30 at D = 4096 without FP32 x^2 overflow!
    f1_wide = ArbitraryWidthReferenceModel("F1", d_model=4096, depth=1, input_dim=8, out_dim=2)
    x_extreme = (_det_randn((3, 4096), seed=305, dtype=torch.float32) * 1e30).requires_grad_(True)
    y_norm = f1_wide.dyadic_rmsnorm(x_extreme)
    assert bool(torch.isfinite(y_norm).all())
    y_norm.sum().backward()
    assert x_extreme.grad is not None and bool(torch.isfinite(x_extreme.grad).all())


def test_tw02_memory_budget_estimator_flags_quadratic_oom_and_approves_low_rank() -> None:
    # Low-rank / segmented formulation at N=4096, D=4096, rank=32 stays < 2.0 GiB!
    safe_est = estimate_memory_and_smem_budget(
        n_rows=4096,
        d_model=4096,
        low_rank=32,
        n_buckets=128,
        forbid_quadratic_materialization=True,
        max_ram_bytes=2 * (1024**3),
    )
    assert safe_est["quadratic_oom_risk"] is False
    assert safe_est["peak_working_bytes"] < 2 * (1024**3)

    safe_2048 = estimate_memory_and_smem_budget(
        n_rows=512,
        d_model=2048,
        low_rank=32,
        n_buckets=128,
        forbid_quadratic_materialization=True,
        max_ram_bytes=512 * (1024**2),
    )
    assert safe_2048["peak_working_bytes"] < 512 * (1024**2)

    # Dense [N, D*D] or [N, N, D] FP64 buffers (F-01..F-04) MUST be flagged & rejected pre-alloc!
    for bad_pattern in ("outer_n_d2_fp64", "bucket_128_d2_fp64", "pairwise_n2_d_fp64"):
        with pytest.raises(WidthScalingInvariantError, match=r"QUADRATIC_MEMORY_BLOWUP"):
            estimate_memory_and_smem_budget(
                n_rows=4096,
                d_model=4096,
                pattern=bad_pattern,
                forbid_quadratic_materialization=True,
                max_ram_bytes=2 * (1024**3),
            )

    # Non-raising diagnostic mode accurately reports 549+ GiB OOM risk
    diag_oom = estimate_memory_and_smem_budget(
        n_rows=4096,
        d_model=4096,
        pattern="outer_n_d2_fp64",
        forbid_quadratic_materialization=False,
        max_ram_bytes=2 * (1024**3),
    )
    assert diag_oom["quadratic_oom_risk"] is True
    assert diag_oom["naive_dense_bytes"] > 500 * (1024**3)


@settings(derandomize=True, database=None, deadline=None)
@given(
    d_base=st.sampled_from([32, 64, 128]),
    d_target=st.integers(min_value=1, max_value=8192),
    l_base=st.integers(min_value=1, max_value=4),
    l_target=st.integers(min_value=1, max_value=16),
    batch_ratio=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
    duration_ratio=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_tw03_mup_completep_param_scales_exact_modular_duality_laws(
    d_base: int,
    d_target: int,
    l_base: int,
    l_target: int,
    batch_ratio: float,
    duration_ratio: float,
) -> None:
    scales = compute_mup_completep_param_scales(
        d_base=d_base,
        d_target=d_target,
        L_base=l_base,
        L_target=l_target,
        alpha=1.0,
        batch_ratio=batch_ratio,
        duration_ratio=duration_ratio,
        optimizer_kind="muon_hybrid",
    )
    m_n = float(d_target) / float(d_base)
    m_l = float(l_target) / float(l_base)
    rho_sde = math.sqrt(batch_ratio / duration_ratio)

    # At CompleteP alpha = 1.0: depth LR mult m_L^(1-1) == 1.0, residual scale == 1/m_L!
    assert math.isclose(scales["residual_branch_scale"], 1.0 / m_l, rel_tol=1e-12)
    # Muon hidden LR scale is strictly INDEPENDENT of width multiplier m_N!
    assert math.isclose(scales["muon_hidden_lr_mult"], rho_sde, rel_tol=1e-12)
    # AdamW hidden & readout LR scale as 1/m_N * rho_SDE; embedding/input scales as 1.0 * rho_SDE!
    assert math.isclose(scales["adamw_hidden_lr_mult"], (1.0 / m_n) * rho_sde, rel_tol=1e-12)
    assert math.isclose(scales["adamw_readout_lr_mult"], (1.0 / m_n) * rho_sde, rel_tol=1e-12)
    assert math.isclose(scales["adamw_embedding_lr_mult"], 1.0 * rho_sde, rel_tol=1e-12)
    # Exact Modular Duality rectangular aspect ratio: [4D, D] : [D, 4D] == 2.0 : 0.5 == 4 : 1!
    s_tall = compute_spectral_muon_aspect_scale(4 * max(1, d_target), max(1, d_target))
    s_wide = compute_spectral_muon_aspect_scale(max(1, d_target), 4 * max(1, d_target))
    assert math.isclose(s_tall / s_wide, 4.0, rel_tol=1e-12)


def test_tw03_coordinate_invariance_32_to_1024_and_broken_baseline_disproof() -> None:
    # Safe muP attention logit scaling verification across tiny, anchor, and huge head_dims
    assert math.isclose(compute_mup_attention_scale(1, base_head_dim=64), 1.0, rel_tol=1e-12)
    assert math.isclose(compute_mup_attention_scale(64, base_head_dim=64), 1.0 / 8.0, rel_tol=1e-12)
    assert math.isclose(
        compute_mup_attention_scale(512, base_head_dim=64), 8.0 / 512.0, rel_tol=1e-12
    )
    assert math.isclose(
        compute_mup_attention_scale(512, base_head_dim=64, zero_init_q=True),
        1.0 / 512.0,
        rel_tol=1e-12,
    )

    proxy_p = {
        "base_lr_adamw": 1.5e-3,
        "muon_adamw_lr_ratio": 1.6,
        "weight_decay": 1e-2,
        "adamw_eps": 1e-10,
        "router_lr_scale": 0.333,
        "speclip_l_head": 1.5,
        "f2_phase_tau_mult": 1.5,
        "ema_decay": 0.995,
    }

    # 1) Spectral-Muon + Complete(d)P coord check across d in (32, 128, 256, 1024) & L in (2, 4)
    rep_muon: CoordinateCheckReport = verify_mup_completep_coordinate_invariance(
        lambda w, d_layers: ArbitraryWidthReferenceModel(
            "F1", d_model=w, depth=d_layers, input_dim=8, out_dim=2, base_depth=2
        ),
        "F1",
        proxy_p,
        widths=(32, 128, 256, 1024),
        depths=(2, 4),
        base_width=64,
        base_depth=2,
        n_steps=4,
        max_ratio_threshold=2.0,
        max_abs_log_slope=0.15,
        optimizer_mode="spectral_muon",
        seed=42,
    )
    assert rep_muon.all_finite is True
    assert rep_muon.passed is True, f"Spectral-Muon coord check failed: {rep_muon}"
    assert rep_muon.hidden_max_to_min_ratio <= 2.0
    assert rep_muon.out_max_to_min_ratio <= 2.0
    assert abs(rep_muon.hidden_log_width_slope) <= 0.15
    assert abs(rep_muon.out_log_width_slope) <= 0.15

    # 2) Complete(d)P AdamW fallback also achieves Theta(1) width & depth coordinate invariance!
    rep_adamw = verify_mup_completep_coordinate_invariance(
        lambda w, d_layers: ArbitraryWidthReferenceModel(
            "F3", d_model=w, depth=d_layers, input_dim=8, out_dim=2, base_depth=2
        ),
        "F3",
        proxy_p,
        widths=(32, 128, 256, 512),
        depths=(2, 4),
        base_width=64,
        base_depth=2,
        n_steps=4,
        max_ratio_threshold=2.0,
        max_abs_log_slope=0.15,
        optimizer_mode="completep_adamw",
        seed=42,
    )
    assert rep_adamw.passed is True, f"CompleteP-AdamW coord check failed: {rep_adamw}"

    # 3) Disproof control: broken `rms_match (0.2*sqrt(D)) + 1/m_N LR` collapses as O(D^-0.5)!
    rep_broken = verify_mup_completep_coordinate_invariance(
        lambda w, d_layers: ArbitraryWidthReferenceModel(
            "F1", d_model=w, depth=d_layers, input_dim=8, out_dim=2, base_depth=2
        ),
        "F1",
        proxy_p,
        widths=(32, 128, 512, 1024),
        depths=(2,),
        base_width=64,
        base_depth=2,
        n_steps=4,
        max_ratio_threshold=2.0,
        max_abs_log_slope=0.15,
        optimizer_mode="broken_double_scaled_muon",
        seed=42,
    )
    assert rep_broken.passed is False
    assert rep_broken.hidden_log_width_slope < -0.18
    assert rep_broken.hidden_max_to_min_ratio > 2.0


def test_tw04_schulz_orthogonalization_and_coupled_inverse_up_to_d2048_zero_cusolver() -> None:
    orth_results: list[tuple[tuple[int, int], Tensor]] = []
    inv_results: list[tuple[int, Tensor, Tensor, Tensor]] = []

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        # 1) Polar Express / Spectral-scaled NS5 orthogonalization on square, tall, wide, & D=2048
        for rows, cols in ((1, 1), (17, 17), (64, 256), (256, 64), (512, 512), (2048, 128)):
            g = _det_randn((rows, cols), seed=rows * 31 + cols, dtype=torch.float32) * 50.0
            q = polar_express_orthogonalize_fp32(g, n_power_iters=8, ns_steps=14)
            orth_results.append(((rows, cols), q))

        # 2) Adaptive power-iter scaled Coupled Schulz SPD inverse across odd/prime & D=1024
        for d_spd, kappa in (
            (1, 1.0),
            (17, 500.0),
            (64, 2000.0),
            (256, 2000.0),
            (512, 1000.0),
            (1024, 500.0),
        ):
            if d_spd == 1:
                a_spd = torch.tensor([[7.5]], dtype=torch.float64)
            else:
                u_raw = _det_randn((d_spd, min(d_spd, 16)), seed=700 + d_spd, dtype=torch.float64)
                u_unit = u_raw / torch.norm(u_raw, dim=0, keepdim=True).clamp_min(1e-12)
                a_spd = torch.eye(d_spd, dtype=torch.float64) + (
                    (kappa - 1.0) / float(u_unit.shape[1])
                ) * (u_unit @ u_unit.T)
            s_hat = power_iter_spectral_norm_fp64(a_spd, n_iters=8)
            a_inv = adaptive_coupled_schulz_spd_inverse_fp64(a_spd, kappa_ub=max(kappa * 2.0, 10.0))
            inv_results.append((d_spd, a_spd, s_hat, a_inv))

    for (rows, cols), q in orth_results:
        assert q.dtype == torch.float32 and q.shape == (rows, cols)
        q64 = q.to(torch.float64)
        gram = (q64 @ q64.T) if rows <= cols else (q64.T @ q64)
        m_min = min(rows, cols)
        eye = torch.eye(m_min, dtype=torch.float64)
        rel_orth_err = float(torch.norm(gram - eye, p="fro")) / math.sqrt(float(m_min))
        assert rel_orth_err < 1e-3, f"Shape {(rows, cols)} orth err={rel_orth_err}"

    for d_spd, a_spd, s_hat, a_inv in inv_results:
        assert float(s_hat) > 0.0
        eye_d = torch.eye(d_spd, dtype=torch.float64)
        rel_inv_err = float(torch.norm(a_spd @ a_inv - eye_d, p="fro")) / math.sqrt(float(d_spd))
        assert rel_inv_err < 1e-5, f"D={d_spd} Schulz SPD inv err={rel_inv_err}"


@settings(derandomize=True, database=None, deadline=None)
@given(
    dim=st.sampled_from([1, 7, 17, 64, 256, 1024, 2048, 4096, 8192, 10370]),
    elem_bytes=st.sampled_from([4, 8]),
    live_vectors=st.integers(min_value=1, max_value=8),
    arch=st.sampled_from(["sm_90", "sm_100", "sm_120", "sm_121", "cpu"]),
    num_stages=st.integers(min_value=1, max_value=4),
)
def test_tw05_triton_smem_ceiling_and_multitile_dispatch_property(
    dim: int,
    elem_bytes: int,
    live_vectors: int,
    arch: str,
    num_stages: int,
) -> None:
    cfg = estimate_triton_kernel_smem_and_tile(
        dim=dim,
        elem_bytes=elem_bytes,
        live_vectors=live_vectors,
        arch=arch,  # literal arch string
        num_stages=num_stages,
    )
    if arch in ("sm_120", "sm_121"):
        assert cfg["smem_cap_bytes"] == MAX_SMEM_SM12X_BYTES == 98_304
        assert cfg["est_smem_bytes"] <= 98_304
        assert cfg["num_warps"] <= 16
    elif arch in ("sm_90", "sm_100"):
        assert cfg["smem_cap_bytes"] == MAX_SMEM_SM90_BYTES == 227_328
        assert cfg["est_smem_bytes"] <= 227_328
    assert cfg["block_tile"] >= 1
    assert cfg["n_tiles"] == math.ceil(dim / cfg["block_tile"])
    # Verify F-15 (D=4096, 6 live FP32 vectors, stages=3 on sm_120) triggers multi-tile dispatch!
    if dim == 4096 and elem_bytes == 4 and live_vectors >= 6 and arch == "sm_120":
        assert cfg["use_multi_tile"] is True


def test_tw06_v15_readout_classification_and_4_owned_surgical_module_fixes() -> None:
    # 1) `dl_training_sota.py` + `build_v15_mup_muon_param_groups` classify ALL UnifiedHorizonHead
    #    and 1-out scalar readouts (`q_delta_lo`, `q_delta_hi`, `ruin_head`, `recovery_head`,
    #    `abstain_head`, `log_inc_head`, `head_proj`, `loc_base`) into `readout` with 1/m_N LR!
    class _CompositeV15HeadModel(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.enc_in = nn.Linear(8, d)
            self.trunk_fc = nn.Linear(d, d, bias=False)
            self.head_proj = nn.Linear(d, d, bias=False)
            self.loc_base = nn.Linear(d, 4)
            self.scalar_aux = nn.Linear(d, 1)
            self.uh_head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d))

    class _TinyOddReadoutModel(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.enc_in = nn.Linear(8, d)
            self.trunk_fc = nn.Linear(d, d, bias=False)
            self.ruin_head = nn.Linear(d, 2)
            self.scalar_aux = nn.Linear(d, 1)

    for d_tiny in (1, 3):
        mt = _TinyOddReadoutModel(d_tiny)
        g_tiny = apply_mup_init_and_param_groups(
            mt, base_width=64, width=d_tiny, base_lr=1.2e-3, weight_decay=1e-2
        )
        t_by_id = {id(p): g["mup_role"] for g in g_tiny for p in g["params"]}
        assert t_by_id[id(mt.ruin_head.weight)] == "readout"
        assert t_by_id[id(mt.trunk_fc.weight)] == "hidden_2d"
        if d_tiny >= 2:
            assert t_by_id[id(mt.scalar_aux.weight)] == "readout"

    for d_test in (4, 17, 64, 256):
        m = _CompositeV15HeadModel(d_test)
        base_lr = 1.2e-3
        base_w = 64
        expected_ro_lr = base_lr * (float(base_w) / float(d_test))
        groups = apply_mup_init_and_param_groups(
            m, base_width=base_w, width=d_test, base_lr=base_lr, weight_decay=1e-2
        )
        role_by_id = {id(p): (g["mup_role"], g["lr"]) for g in groups for p in g["params"]}
        for ro_mod in (
            m.head_proj,
            m.loc_base,
            m.scalar_aux,
            m.uh_head.q_median_head,
            m.uh_head.q_delta_lo_head,
            m.uh_head.q_delta_hi_head,
            m.uh_head.log_inc_head,
            m.uh_head.ruin_head,
            m.uh_head.recovery_head,
            m.uh_head.abstain_head,
        ):
            role_w, lr_w = role_by_id[id(ro_mod.weight)]
            assert role_w == "readout", f"d={d_test} misclassified readout weight into {role_w}"
            assert math.isclose(lr_w, expected_ro_lr, rel_tol=1e-9)
        assert role_by_id[id(m.trunk_fc.weight)][0] == "hidden_2d"
        assert role_by_id[id(m.enc_in.weight)][0] == "input_or_embed_decay"

        # Also verify `build_v15_mup_muon_param_groups` gives width-independent Muon LR on trunk_fc!
        spec = MuPCompletePTransferSpec(
            family_id="F1", base_width=base_w, target_width=d_test, base_depth=2, target_depth=4
        )
        tr = transfer_hyperparams_mup_completep(
            {"base_lr_adamw": base_lr, "muon_adamw_lr_ratio": 1.5, "weight_decay": 1e-2}, spec
        )
        v15_groups = build_v15_mup_muon_param_groups(m, tr)
        v15_by_id = {id(p): g for g in v15_groups for p in g["params"]}
        if d_test >= 2:
            assert v15_by_id[id(m.trunk_fc.weight)]["use_muon"] is True
            assert v15_by_id[id(m.trunk_fc.weight)]["modular_duality"] is True
            assert math.isclose(v15_by_id[id(m.trunk_fc.weight)]["lr"], base_lr * 1.5, rel_tol=1e-9)
        assert v15_by_id[id(m.uh_head.ruin_head.weight)]["use_muon"] is False
        assert math.isclose(
            v15_by_id[id(m.uh_head.ruin_head.weight)]["lr"], expected_ro_lr, rel_tol=1e-9
        )

    # 2) `wave4_innovations_sota.ScheduleFreeMuonOptimizer` with `modular_duality=True` enforces
    #    exact `sqrt(rows / cols)` aspect ratio (4:1 on [32, 8] vs [8, 32]) without 1/m_N collapse!
    w_tall = nn.Parameter(torch.zeros((32, 8), dtype=torch.float32))
    w_wide = nn.Parameter(torch.zeros((8, 32), dtype=torch.float32))
    opt_md = ScheduleFreeMuonOptimizer(
        [
            {"params": [w_tall, w_wide], "lr": 1e-2, "weight_decay": 0.0, "use_muon": True},
        ],
        modular_duality=True,
        warmup_steps=0,
    )
    g_eye8 = torch.zeros((32, 8), dtype=torch.float32)
    g_eye8[:8, :8] = torch.eye(8, dtype=torch.float32)
    w_tall.grad = g_eye8.clone()
    w_wide.grad = g_eye8.T.clone()
    opt_md.step()
    norm_tall = float(torch.linalg.matrix_norm(w_tall.detach(), ord=2))
    norm_wide = float(torch.linalg.matrix_norm(w_wide.detach(), ord=2))
    assert math.isclose(norm_tall / norm_wide, 4.0, rel_tol=1e-4)

    # 3) `scripts/full_dataset_autosize_hpo_fp32.py` CompleteP alpha=1.0, seal, & DSR trial count
    autosize_mod = _load_autosize_module()
    tr_cdp1 = autosize_mod.compute_mup_completep_transfer(
        base_lr=1.0e-3, hidden_dim=512, backbone_layers=8, depth_alpha=1.0
    )
    # At alpha=1.0 (CompleteP): depth_ratio^(1 - 1) == 1.0 -> completep_hidden_lr == mup_hidden_lr!
    assert math.isclose(tr_cdp1["completep_hidden_lr"], tr_cdp1["mup_hidden_lr"], rel_tol=1e-6)
    assert math.isclose(tr_cdp1["completep_residual_scale"], 2.0 / 8.0, rel_tol=1e-6)
    # Safe head count helper on autosize script avoids head_dim > 256 at D=2048!
    assert autosize_mod.resolve_autosize_memory_heads(2048) >= 16
    with pytest.raises(SealViolationError, match=r"SEAL_CUTOFF_TS_NS"):
        autosize_mod.validate_mode_a_bitemporal_seal_ns(
            decision_ts_ns=[SEAL_CUTOFF_TS_NS - 1000],
            matured_at_ts_ns=[SEAL_CUTOFF_TS_NS],
        )

    # 4) `autotuner_sota.py` bridge to V15 F1..F5 search spaces & fidelity-pure / N_eff DSR
    f5_space = SearchSpaceSpec.v15_family_space("F5")
    assert "cvar_alpha" in f5_space.param_names
    assert "g_cmp_floor" in f5_space.param_names
    tuner_v15 = TPEHyperbandAutoTuner(
        f5_space,
        min_resource=1,
        max_resource=9,
        reduction_factor=3,
        n_startup_trials=4,
        fidelity_pure_surrogate=True,
        seed=17,
    )
    rep_t = tuner_v15.optimize(
        lambda p, ctx: (
            ctx.check_prune(0.5 - abs(float(p["cvar_alpha"]) - 0.2), resource=1),
            {
                "score": 1.0 - abs(float(p["cvar_alpha"]) - 0.2),
                "returns": np.linspace(-0.01, 0.02, 60, dtype=np.float64),
            },
        )[1],
        n_trials=6,
        train_years=[2021, 2022],
        val_years=[2023],
    )
    assert rep_t["n_total_trials"] == 6
    assert "n_eff_trials" in rep_t["dsr_report"]


# ===========================================================================
# 3. Pillar 2 (`T-H01..T-H05`): Bitemporal Seal, QMC+HEBO+ASHA, & Anti-Cheat Gate
# ===========================================================================


def test_th01_mode_a_bitemporal_seal_purge_embargo_fm8_and_eratag_isolation() -> None:
    base = _make_valid_mode_a_contract(n_sessions=180, max_horizon_sessions=5, embargo_sessions=5)

    # (a) decision_ts_ns >= SEAL_CUTOFF_TS_NS fails closed
    bad_dec = ModeABitemporalSplitContract(
        decision_ts_ns=np.where(base.session_ids == 179, SEAL_CUTOFF_TS_NS, base.decision_ts_ns),
        matured_at_ts_ns=np.where(
            base.session_ids == 179, SEAL_CUTOFF_TS_NS + 100, base.matured_at_ts_ns
        ),
        session_ids=base.session_ids,
        fm8_partition_ids=base.fm8_partition_ids,
        max_horizon_sessions=5,
        embargo_sessions=5,
    )
    with pytest.raises(HPOSealViolationError, match=r"SEAL_CUTOFF_TS_NS"):
        build_sealed_mode_a_purged_folds(bad_dec)

    # (b) decision_ts_ns < SEAL_CUTOFF_TS_NS BUT matured_at_ts_ns >= SEAL_CUTOFF_TS_NS!
    bad_mat = ModeABitemporalSplitContract(
        decision_ts_ns=base.decision_ts_ns,
        matured_at_ts_ns=np.where(
            base.session_ids == 179, SEAL_CUTOFF_TS_NS, base.matured_at_ts_ns
        ),
        session_ids=base.session_ids,
        fm8_partition_ids=base.fm8_partition_ids,
        max_horizon_sessions=5,
        embargo_sessions=5,
    )
    with pytest.raises(HPOSealViolationError, match=r"matured_at_ts_ns"):
        build_sealed_mode_a_purged_folds(bad_mat)

    # (c) Time-travel maturity (matured_at_ts_ns < decision_ts_ns)
    bad_order = ModeABitemporalSplitContract(
        decision_ts_ns=base.decision_ts_ns,
        matured_at_ts_ns=base.decision_ts_ns - 1,
        session_ids=base.session_ids,
        fm8_partition_ids=base.fm8_partition_ids,
        max_horizon_sessions=5,
        embargo_sessions=5,
    )
    with pytest.raises(HPOSealViolationError, match=r"matured_at_ts_ns < decision_ts_ns"):
        build_sealed_mode_a_purged_folds(bad_order)

    # (d) Embargo < 5 sessions rejected fail-closed
    bad_emb = ModeABitemporalSplitContract(
        decision_ts_ns=base.decision_ts_ns,
        matured_at_ts_ns=base.matured_at_ts_ns,
        session_ids=base.session_ids,
        fm8_partition_ids=base.fm8_partition_ids,
        max_horizon_sessions=5,
        embargo_sessions=0,
    )
    with pytest.raises(HPOSealViolationError, match=r"embargo_sessions must be >= 5"):
        build_sealed_mode_a_purged_folds(bad_emb)

    # (e) Mixed FM-8 partitions & illegal FM-8 codes rejected fail-closed
    mixed_fm8 = base.fm8_partition_ids.copy()
    mixed_fm8[-1] = 35  # mixing CN_A into US_EQ
    bad_fm8 = ModeABitemporalSplitContract(
        decision_ts_ns=base.decision_ts_ns,
        matured_at_ts_ns=base.matured_at_ts_ns,
        session_ids=base.session_ids,
        fm8_partition_ids=mixed_fm8,
        max_horizon_sessions=5,
        embargo_sessions=5,
    )
    with pytest.raises(HPOSealViolationError, match=r"FM-8"):
        build_sealed_mode_a_purged_folds(bad_fm8)

    illegal_fm8 = np.full_like(base.fm8_partition_ids, 99)
    with pytest.raises(HPOSealViolationError, match=r"LEGAL_FM8_PARTITION_IDS"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base.decision_ts_ns,
                matured_at_ts_ns=base.matured_at_ts_ns,
                session_ids=base.session_ids,
                fm8_partition_ids=illegal_fm8,
                max_horizon_sessions=5,
                embargo_sessions=5,
            )
        )

    # (f) Illegal EraTag rejected; ERA_ABSENT (-1) rows are strictly excluded from active folds!
    era_with_absent = np.ones_like(base.session_ids)
    era_with_absent[:4] = ERA_ABSENT
    wf_folds = build_sealed_mode_a_purged_folds(
        ModeABitemporalSplitContract(
            decision_ts_ns=base.decision_ts_ns,
            matured_at_ts_ns=base.matured_at_ts_ns,
            session_ids=base.session_ids,
            fm8_partition_ids=base.fm8_partition_ids,
            max_horizon_sessions=5,
            embargo_sessions=5,
            n_folds=5,
            cv_scheme="purged_walk_forward",
            era_tags=era_with_absent,
        )
    )
    assert len(wf_folds) >= 4
    for tr_idx, val_idx in wf_folds:
        assert not bool(np.any(tr_idx < 4)) and not bool(np.any(val_idx < 4))
        assert int(np.max(base.matured_at_ts_ns[tr_idx])) < int(
            np.min(base.decision_ts_ns[val_idx])
        )
        assert int(np.min(base.session_ids[val_idx])) - int(np.max(base.session_ids[tr_idx])) >= 5

    # (g) Purged & embargoed CPCV (`C(6, 2) = 15` splits) enforces pre-val purge & post-val embargo!
    cpcv_contract = _make_valid_mode_a_contract(
        n_sessions=240,
        max_horizon_sessions=5,
        embargo_sessions=6,
        n_folds=6,
        cv_scheme="purged_cpcv",
    )
    cpcv_folds = build_sealed_mode_a_purged_folds(cpcv_contract)
    assert len(cpcv_folds) == 15
    for tr_idx, val_idx in cpcv_folds:
        assert np.intersect1d(tr_idx, val_idx).size == 0
        # No training sample's maturity window may overlap ANY validation decision timestamp
        for v_i in val_idx:
            t_v_dec = int(cpcv_contract.decision_ts_ns[v_i])
            s_v = int(cpcv_contract.session_ids[v_i])
            # Train samples decided <= t_v_dec MUST have matured strictly before t_v_dec
            prior_tr = tr_idx[cpcv_contract.decision_ts_ns[tr_idx] <= t_v_dec]
            if prior_tr.size > 0:
                assert int(np.max(cpcv_contract.matured_at_ts_ns[prior_tr])) < t_v_dec
            # Train samples after s_v MUST respect embargo_sessions >= 6
            after_tr = tr_idx[cpcv_contract.session_ids[tr_idx] >= s_v]
            if after_tr.size > 0:
                assert int(np.min(cpcv_contract.session_ids[after_tr])) >= s_v + 6


def test_th02_pure_noise_rejection_across_gaussian_and_student_t3_and_ledger_immutability() -> None:
    # Immutable append-only ledger check
    ledger = HPOTrialLedger()
    with pytest.raises(HPOTrialLedgerViolationError, match=r"empty trial ledger"):
        ledger.assert_intact(expected_min_trials=1)

    contract = _make_valid_mode_a_contract(n_sessions=300, assets_per_session=1, n_folds=6)
    n_val_sessions = 260

    # 1) Pure zero-alpha Gaussian noise across 32 trials MUST FAIL CLOSED!
    ver_gauss = V15HPOAndScalingVerifier(
        "F1",
        base_width=64,
        target_width=256,
        max_proxy_trials=24,
        n_transfer_finalists=2,
        r_min=1,
        r_max=9,
        asha_eta=3,
        seed=77,
    )

    def _pure_gaussian_eval(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        rng_i = np.random.default_rng(
            abs(hash((round(float(params["base_lr_adamw"]), 10), rung, width))) % (2**31 - 1)
        )
        rets = rng_i.normal(loc=0.0, scale=0.01, size=n_val_sessions)
        sr = float(np.mean(rets) / np.std(rets, ddof=1))
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sr, sr * 0.9, sr * 1.1, sr * 0.8),
            oos_session_returns=rets,
            oos_crpss=0.0,
            oos_sharpe_lo=sr,
            oos_sharpe_hac_se=1.0 / math.sqrt(n_val_sessions),
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    res_gauss = ver_gauss.run_sealed_hpo_and_transfer(
        split_contract=contract,
        evaluate_fn=_pure_gaussian_eval,
    )
    verdict_g: HPOStatisticalGateVerdict = res_gauss["verdict"]
    assert verdict_g.approved is False
    assert verdict_g.verdict_code in {
        "REJECTED_DSR",
        "REJECTED_HOLM_FWER",
        "REJECTED_PBO_OVERFIT",
        "REJECTED_SENSITIVITY_CLIFF",
    }
    assert verdict_g.k_total_logged_trials >= 24

    # 2) Pure zero-alpha heavy-tailed Student-t3 noise MUST ALSO FAIL CLOSED!
    ver_t3 = V15HPOAndScalingVerifier(
        "F2",
        base_width=64,
        target_width=256,
        max_proxy_trials=20,
        n_transfer_finalists=2,
        r_min=1,
        r_max=3,
        asha_eta=3,
        seed=88,
    )

    def _student_t3_eval(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        rng_i = np.random.default_rng(
            abs(hash((round(float(params["weight_decay"]), 10), rung, width))) % (2**31 - 1)
        )
        rets = rng_i.standard_t(df=3.0, size=n_val_sessions) * 0.01
        rets = rets - float(np.mean(rets)) * 0.85  # zero-skill noisy sample fluctuations
        sr = float(np.mean(rets) / max(np.std(rets, ddof=1), 1e-9))
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sr, -0.5 * sr, 0.4 * sr, 0.2 * sr),
            oos_session_returns=rets,
            oos_crpss=-0.01,
            oos_sharpe_lo=sr,
            oos_sharpe_hac_se=1.0 / math.sqrt(n_val_sessions),
            gross_exposure_mean=0.75,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    res_t3 = ver_t3.run_sealed_hpo_and_transfer(
        split_contract=contract,
        evaluate_fn=_student_t3_eval,
    )
    assert res_t3["verdict"].approved is False

    # 3) Verify post-hoc K-shrinkage tampering on evaluate_hpo_statistical_gate raises fail-closed!
    with pytest.raises(HPOTrialLedgerViolationError, match=r"k_total_override"):
        evaluate_hpo_statistical_gate(
            res_gauss["ledger"],
            winner_trial_id=0,
            k_total_override=1,
        )


def test_th03_owen_sobol_and_hebo_beat_random_search_and_certify_genuine_signal() -> None:
    # 1) Owen-scrambled Sobol discrepancy vs pseudo-random Monte Carlo in 6D
    from scipy.stats import qmc

    sobol_pts = qmc.Sobol(d=6, scramble=True, seed=42).random_base2(m=6)
    mc_pts = np.random.default_rng(42).uniform(0.0, 1.0, size=(64, 6))
    assert qmc.discrepancy(sobol_pts) < qmc.discrepancy(mc_pts)

    # 2) Fidelity-pure HEBO + PriorBand + Sobol beats pure random search on a non-convex
    #    multi-modal skewed financial proxy objective across multiple deterministic seeds!
    toy_space = (
        ParamAxisSpec("lr", "log_float", low=1e-4, high=1e-2, prior_center=8e-4),
        ParamAxisSpec("rho", "logit_float", low=0.50, high=0.99, prior_center=0.90),
        ParamAxisSpec("wd", "log_float", low=1e-4, high=5e-2, prior_center=1e-2),
        ParamAxisSpec("beta", "linear_float", low=0.2, high=1.6, prior_center=0.85),
    )

    def _multimodal_fin_obj(p: dict[str, Any]) -> float:
        x1 = (math.log10(float(p["lr"])) - (-2.65)) / 0.30
        x2 = (float(p["rho"]) - 0.945) / 0.03
        x3 = (math.log10(float(p["wd"])) - (-2.3)) / 0.45
        x4 = (float(p["beta"]) - 1.15) / 0.20
        r2 = x1 * x1 + x2 * x2 + 0.5 * x3 * x3 + 0.5 * x4 * x4
        # Sharp primary basin + deceptive secondary local trap + non-stationary boundary cliff
        primary = 2.5 * math.exp(-0.5 * r2)
        trap = 0.9 * math.exp(-2.0 * ((x1 + 2.5) ** 2 + (x2 + 3.0) ** 2))
        cliff = -1.5 if float(p["rho"]) > 0.982 else 0.0
        return primary + trap + cliff

    hebo_bests: list[float] = []
    rand_bests: list[float] = []
    for sd in (11, 22, 33):
        sug = HEBOPriorBandASHASuggester(
            toy_space, r_min=1, r_max=9, eta=3, total_budget_trials=28, seed=sd
        )
        # Inject noisy/inverted rung-1 scores to prove fidelity-pure GP ignores rung-1 corruption!
        best_h = -1e9
        for t_i in range(28):
            cand = sug.suggest(rung_fidelity=9)
            s_true = _multimodal_fin_obj(cand)
            sug.observe(cand, rung_fidelity=1, score=-s_true, score_var=1.0)
            sug.observe(cand, rung_fidelity=9, score=s_true, score_var=0.01)
            best_h = max(best_h, s_true)
            _ = sug.should_promote_asha(t_i, 1, s_true)
        hebo_bests.append(best_h)

        rng_r = np.random.default_rng(sd + 1000)
        best_r = -1e9
        for _ in range(28):
            u = rng_r.uniform(0.0, 1.0, size=4)
            cand_r = sug.decode_unit_vector(u)
            best_r = max(best_r, _multimodal_fin_obj(cand_r))
        rand_bests.append(best_r)

    assert float(np.mean(hebo_bests)) > float(np.mean(rand_bests)) + 0.25

    # 3) Full Two-Stage muTransfer (`d_base=64 -> d_target=512`) on genuine Mode-A signal certifies!
    contract = _make_valid_mode_a_contract(n_sessions=300, assets_per_session=1, n_folds=6)
    n_val = 280
    base_driver = np.random.default_rng(555).normal(loc=0.0, scale=0.008, size=n_val)

    ver_ok = V15HPOAndScalingVerifier(
        "F3",
        base_width=64,
        target_width=512,
        base_depth=2,
        target_depth=4,
        max_proxy_trials=20,
        n_transfer_finalists=2,
        r_min=1,
        r_max=9,
        asha_eta=3,
        seed=42,
    )

    def _genuine_signal_eval(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        # In stage 2 (width=512), `adamw_hidden_lr` was muTransferred as `base_lr * (64/512)`;
        # recover invariant proxy `eta_0` so a smooth plateau optimum transfers zero-shot!
        eta0 = float(params.get("proxy_base_lr_adamw", params["base_lr_adamw"]))
        rho = float(params["contraction_rho_max"])
        dist = ((math.log10(eta0) - math.log10(9e-4)) / 0.8) ** 2 + ((rho - 0.91) / 0.15) ** 2
        quality = math.exp(-0.5 * dist)
        fidelity_gain = 0.75 + 0.25 * (float(rung) / 9.0)
        alpha_mu = 0.0035 * quality * fidelity_gain
        idio_rng = np.random.default_rng(
            abs(hash((round(eta0, 11), round(rho, 8), rung, width))) % (2**31 - 1)
        )
        idio = idio_rng.normal(loc=0.0, scale=0.004 * (2.2 - quality), size=n_val)
        rets = alpha_mu + 0.5 * base_driver + idio
        sr = float(np.mean(rets) / np.std(rets, ddof=1))
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sr * 0.95, sr * 1.02, sr * 0.98, sr * 1.05),
            oos_session_returns=rets,
            oos_crpss=0.18 * quality,
            oos_sharpe_lo=sr,
            oos_sharpe_hac_se=1.0 / math.sqrt(n_val),
            gross_exposure_mean=0.82,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    def _shuffled_canary_eval(params: Any) -> TrialOutcome:
        rng_c = np.random.default_rng(9999)
        c_rets = rng_c.normal(loc=-0.0001, scale=0.01, size=n_val)
        sr_c = float(np.mean(c_rets) / np.std(c_rets, ddof=1))
        return TrialOutcome(
            trial_id=0,
            stage="canary_placebo",
            rung_fidelity=9,
            params=dict(params),
            oos_fold_scores=(sr_c,),
            oos_session_returns=c_rets,
            oos_crpss=0.0,
            oos_sharpe_lo=sr_c,
            oos_sharpe_hac_se=1.0 / math.sqrt(n_val),
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    res_ok = ver_ok.run_sealed_hpo_and_transfer(
        split_contract=contract,
        evaluate_fn=_genuine_signal_eval,
        model_factory=lambda w, d_l: ArbitraryWidthReferenceModel(
            "F3", d_model=w, depth=d_l, input_dim=8, out_dim=2, base_depth=2
        ),
        canary_evaluate_fn=_shuffled_canary_eval,
    )
    v_ok: HPOStatisticalGateVerdict = res_ok["verdict"]
    assert v_ok.approved is True, f"Genuine signal rejected: {v_ok}"
    assert v_ok.verdict_code == "APPROVED_CERTIFIED"
    assert v_ok.dsr_blp >= 0.95
    assert v_ok.holm_adjusted_p_value <= 0.05
    assert v_ok.cscv_pbo < 0.25
    assert v_ok.coordinate_check_passed is True
    assert v_ok.canary_placebo_passed is True
    transferred_ok: TransferredHyperparams = res_ok["transferred_hyperparams"]
    assert transferred_ok.target_width == 512
    assert transferred_ok.target_depth == 4
    assert len(transferred_ok.transfer_sha256) == 64


@settings(derandomize=True, database=None, deadline=None)
@given(
    u1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    u2=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    a_k=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
    b_k=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_th04_floored_simplex_and_kumaraswamy_bijection_properties(
    u1: float,
    u2: float,
    a_k: float,
    b_k: float,
) -> None:
    floors = (0.35, 0.05, 0.05)
    weights = decode_floored_simplex((u1, u2), floors=floors)
    assert len(weights) == 3
    assert weights[0] >= 0.35 - 1e-12
    assert weights[1] >= 0.05 - 1e-12
    assert weights[2] >= 0.05 - 1e-12
    assert math.isclose(math.fsum(weights), 1.0, abs_tol=1e-12)

    u_rec = encode_floored_simplex(weights, floors=floors)
    w_rec = decode_floored_simplex(u_rec, floors=floors)
    for w_a, w_b in zip(weights, w_rec, strict=True):
        assert math.isclose(w_a, w_b, abs_tol=1e-7)

    arr_u = np.asarray([[u1, u2]], dtype=np.float64)
    warped = kumaraswamy_warp_unit(arr_u, np.asarray([a_k, b_k]), np.asarray([b_k, a_k]))
    assert bool(np.all((warped >= 0.0) & (warped <= 1.0) & np.isfinite(warped)))


def test_th04_zero_cheat_canary_cliff_and_invariant_attack_rejections() -> None:
    # Verify all 5 canonical family spaces include floored simplex & family-specific axes
    for fam in CANONICAL_FIVE_FAMILIES:
        sp = build_v15_family_search_space(fam)
        names = {ax.name for ax in sp}
        assert "loss_simplex" in names
        assert "hed_tail_weight" in names
        assert "conformal_alpha" in names

    n_val = 240
    good_rets = 0.005 + np.random.default_rng(123).normal(0.0, 0.004, size=n_val)
    other_rets = 0.001 + np.random.default_rng(124).normal(0.0, 0.006, size=n_val)

    def _make_base_ledger(winner_outcome: TrialOutcome) -> HPOTrialLedger:
        ldg = HPOTrialLedger()
        ldg.append(
            TrialOutcome(
                trial_id=0,
                stage="stage1_proxy",
                rung_fidelity=9,
                params={"base_lr_adamw": 8e-4, "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
                oos_fold_scores=(0.2, 0.25, 0.18, 0.22),
                oos_session_returns=other_rets,
                oos_crpss=0.05,
                oos_sharpe_lo=0.2,
                oos_sharpe_hac_se=0.08,
                gross_exposure_mean=0.80,
                quantile_crossing_rate=0.0,
                p_ruin_oob_rate=0.0,
                fm8_bleed_max_abs=0.0,
                era_absent_leak_max_abs=0.0,
                nan_count=0,
            )
        )
        ldg.append(winner_outcome)
        return ldg

    # (a) Abstention abuse / cash-hiding (`gross_exposure = 0.20 < 0.65`)
    bad_gross = TrialOutcome(
        trial_id=1,
        stage="stage2_transfer",
        rung_fidelity=9,
        params={"base_lr_adamw": 1e-3, "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
        oos_fold_scores=(1.2, 1.1, 1.3, 1.2),
        oos_session_returns=good_rets,
        oos_crpss=0.2,
        oos_sharpe_lo=1.2,
        oos_sharpe_hac_se=0.08,
        gross_exposure_mean=0.20,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
    )
    with pytest.raises(HPOAntiCheatViolationError, match=r"gross_exposure_mean"):
        evaluate_hpo_statistical_gate(_make_base_ledger(bad_gross), winner_trial_id=1)

    # (b) Loss-scale shrinking / simplex floor violation (`w_crps = 0.01 < 0.35`)
    bad_scale = TrialOutcome(
        trial_id=1,
        stage="stage2_transfer",
        rung_fidelity=9,
        params={"base_lr_adamw": 1e-3, "w_crps": 0.01, "w_hed": 0.01, "w_dfl": 0.01},
        oos_fold_scores=(1.2, 1.1, 1.3, 1.2),
        oos_session_returns=good_rets,
        oos_crpss=0.2,
        oos_sharpe_lo=1.2,
        oos_sharpe_hac_se=0.08,
        gross_exposure_mean=0.80,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
    )
    with pytest.raises(HPOAntiCheatViolationError, match=r"SIMPLEX_OR_LOSS_SCALE_CHEAT"):
        evaluate_hpo_statistical_gate(_make_base_ledger(bad_scale), winner_trial_id=1)

    # (c) Padding dilution cheat (`pad_dilution_rate > 0`)
    bad_pad = TrialOutcome(
        trial_id=1,
        stage="stage2_transfer",
        rung_fidelity=9,
        params={"base_lr_adamw": 1e-3, "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
        oos_fold_scores=(1.2, 1.1, 1.3, 1.2),
        oos_session_returns=good_rets,
        oos_crpss=0.2,
        oos_sharpe_lo=1.2,
        oos_sharpe_hac_se=0.08,
        gross_exposure_mean=0.80,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
        pad_dilution_max_abs=1e-4,
    )
    with pytest.raises(HPOAntiCheatViolationError, match=r"pad_dilution"):
        evaluate_hpo_statistical_gate(_make_base_ledger(bad_pad), winner_trial_id=1)

    # (d) Quantile crossing, p_ruin OOB, FM-8 bleed, and EraTag=-1 leak fail closed!
    base_kw: dict[str, Any] = dict(
        trial_id=1,
        stage="stage2_transfer",
        rung_fidelity=9,
        params={"base_lr_adamw": 1e-3, "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
        oos_fold_scores=(1.2, 1.1, 1.3, 1.2),
        oos_session_returns=good_rets,
        oos_crpss=0.2,
        oos_sharpe_lo=1.2,
        oos_sharpe_hac_se=0.08,
        gross_exposure_mean=0.80,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
    )
    with pytest.raises(HPOAntiCheatViolationError, match=r"quantile_crossing_rate"):
        evaluate_hpo_statistical_gate(
            _make_base_ledger(TrialOutcome(**{**base_kw, "quantile_crossing_rate": 0.01})),
            winner_trial_id=1,
        )
    with pytest.raises(HPOAntiCheatViolationError, match=r"p_ruin_oob_rate"):
        evaluate_hpo_statistical_gate(
            _make_base_ledger(TrialOutcome(**{**base_kw, "p_ruin_oob_rate": 0.005})),
            winner_trial_id=1,
        )
    with pytest.raises(HPOAntiCheatViolationError, match=r"fm8_bleed"):
        evaluate_hpo_statistical_gate(
            _make_base_ledger(TrialOutcome(**{**base_kw, "fm8_bleed_max_abs": 1e-7})),
            winner_trial_id=1,
        )
    with pytest.raises(HPOAntiCheatViolationError, match=r"era_absent_leak"):
        evaluate_hpo_statistical_gate(
            _make_base_ledger(TrialOutcome(**{**base_kw, "era_absent_leak_max_abs": 1e-7})),
            winner_trial_id=1,
        )

    # (e) Sharp needle cliff (`±15%` drops 45% > 15%) -> REJECTED_SENSITIVITY_CLIFF
    clean_winner = TrialOutcome(
        trial_id=1,
        stage="stage2_transfer",
        rung_fidelity=9,
        params={"base_lr_adamw": 1e-3, "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
        oos_fold_scores=(1.2, 1.1, 1.3, 1.2),
        oos_session_returns=good_rets,
        oos_crpss=0.2,
        oos_sharpe_lo=1.2,
        oos_sharpe_hac_se=0.08,
        gross_exposure_mean=0.80,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
    )
    v_cliff = evaluate_hpo_statistical_gate(
        _make_base_ledger(clean_winner),
        winner_trial_id=1,
        cliff_neighbor_scores=(1.18, 0.55, 1.15, 1.19),
        cliff_max_rel_drop=0.15,
    )
    assert v_cliff.approved is False
    assert v_cliff.verdict_code == "REJECTED_SENSITIVITY_CLIFF"

    # (f) Shuffled-target placebo canary returning fake high Sharpe -> REJECTED_ANTI_CHEAT_OR_CANARY
    leaking_canary = TrialOutcome(
        trial_id=2,
        stage="canary_placebo",
        rung_fidelity=9,
        params=clean_winner.params,
        oos_fold_scores=(1.1,),
        oos_session_returns=good_rets,
        oos_crpss=0.19,
        oos_sharpe_lo=1.1,
        oos_sharpe_hac_se=0.08,
        gross_exposure_mean=0.80,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
    )
    v_canary = evaluate_hpo_statistical_gate(
        _make_base_ledger(clean_winner),
        winner_trial_id=1,
        canary_outcome=leaking_canary,
    )
    assert v_canary.approved is False
    assert v_canary.verdict_code == "REJECTED_ANTI_CHEAT_OR_CANARY"

    # Verify N_eff, Holm-Bonferroni monotony, & 3D Pareto helper edge cases
    p_holm = compute_holm_bonferroni_pvalues(np.asarray([0.04, 0.005, 0.20, 0.015]))
    assert p_holm.shape == (4,)
    assert p_holm[1] <= p_holm[3] <= p_holm[0] <= p_holm[2]
    assert bool(np.all((p_holm >= 0.0) & (p_holm <= 1.0)))

    # Identical duplicate columns -> N_eff collapses near 1.0; orthogonal columns -> N_eff ~ K
    r_dup = np.tile(good_rets[:, None], (1, 6))
    ne_dup = compute_effective_independent_trials(r_dup)
    assert 1.0 <= ne_dup["n_eff_participation_ratio"] <= 1.05
    r_ind = np.random.default_rng(77).normal(0.0, 1.0, size=(300, 5))
    ne_ind = compute_effective_independent_trials(r_ind)
    assert ne_ind["n_eff_conservative"] >= 4.0

    pts_3d = np.asarray(
        [[1.0, 0.2, 0.2], [0.2, 1.0, 0.2], [0.2, 0.2, 1.0], [0.1, 0.1, 0.1]], dtype=np.float64
    )
    p_front = pareto_nondominated_indices(pts_3d)
    assert tuple(sorted(p_front)) == (0, 1, 2)


def test_th05_enabled_false_zero_delta_passthrough_and_bit_exact_determinism() -> None:
    contract = _make_valid_mode_a_contract(n_sessions=240, assets_per_session=1, n_folds=6)
    eval_calls = 0

    def _counting_eval(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        nonlocal eval_calls
        del rung, width, folds
        eval_calls += 1
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy",
            rung_fidelity=1,
            params=dict(params),
            oos_fold_scores=(0.0,),
            oos_session_returns=np.zeros(200, dtype=np.float64),
            oos_crpss=0.0,
            oos_sharpe_lo=0.0,
            oos_sharpe_hac_se=0.1,
            gross_exposure_mean=0.75,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    # 1) `enabled=False` => 0.000e+00 delta passthrough, 0 evaluator calls, 0 global RNG mutations!
    torch_rng_before = torch.get_rng_state()
    ver_off = V15HPOAndScalingVerifier("F4", enabled=False, seed=42)
    res_off = ver_off.run_sealed_hpo_and_transfer(
        split_contract=contract,
        evaluate_fn=_counting_eval,
    )
    torch_rng_after = torch.get_rng_state()
    assert eval_calls == 0
    assert torch.equal(torch_rng_before, torch_rng_after)
    assert res_off["enabled"] is False
    assert res_off["max_abs_param_delta"] == 0.0
    assert res_off["verdict"].verdict_code == "DISABLED_PASSTHROUGH"
    assert res_off["best_proxy_params"] == ver_off.prior_anchor_params()

    # 2) Bit-identical determinism across two independent runs with identical seed=42!
    n_val = 240

    def _det_eval(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        eta0 = float(params.get("proxy_base_lr_adamw", params["base_lr_adamw"]))
        rng_d = np.random.default_rng(abs(hash((round(eta0, 11), rung, width))) % (2**31 - 1))
        rets = 0.003 + rng_d.normal(0.0, 0.005, size=n_val)
        sr = float(np.mean(rets) / np.std(rets, ddof=1))
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sr, sr * 0.98, sr * 1.01, sr * 0.99),
            oos_session_returns=rets,
            oos_crpss=0.12,
            oos_sharpe_lo=sr,
            oos_sharpe_hac_se=1.0 / math.sqrt(n_val),
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    r1 = V15HPOAndScalingVerifier(
        "F5", max_proxy_trials=12, r_min=1, r_max=3, seed=42
    ).run_sealed_hpo_and_transfer(
        split_contract=contract,
        evaluate_fn=_det_eval,
    )
    r2 = V15HPOAndScalingVerifier(
        "F5", max_proxy_trials=12, r_min=1, r_max=3, seed=42
    ).run_sealed_hpo_and_transfer(
        split_contract=contract,
        evaluate_fn=_det_eval,
    )
    assert r1["verdict"].verdict_sha256 == r2["verdict"].verdict_sha256
    assert (
        r1["transferred_hyperparams"].transfer_sha256
        == r2["transferred_hyperparams"].transfer_sha256
    )


def test_validation_guards_edge_branches_and_hostile_disabled_nan_safety() -> None:
    import mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier as v15_mod

    # 1) Hostile NaN/+-Inf inputs with enabled=False + requires_grad=True + .double()/.float()
    #    and torch.use_deterministic_algorithms(True)
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        m_dis = ArbitraryWidthReferenceModel("F1", d_model=17, depth=2, enabled=False).double()
        x_nan = torch.full((4, 8), float("nan"), dtype=torch.float64, requires_grad=True)
        y_nan = m_dis(x_nan)
        assert y_nan.dtype == torch.float64
        assert bool((y_nan == 0.0).all())
        y_nan.sum().backward()
        assert x_nan.grad is not None and bool((x_nan.grad == 0.0).all())

        m_dis32 = m_dis.float()
        x_inf = torch.full((3, 8), float("inf"), dtype=torch.float32, requires_grad=True)
        y_inf = m_dis32(x_inf)
        assert y_inf.dtype == torch.float32 and bool((y_inf == 0.0).all())
        y_inf.sum().backward()
        assert x_inf.grad is not None and bool((x_inf.grad == 0.0).all())

        # Enabled model forward under use_deterministic_algorithms(True)
        m_en = ArbitraryWidthReferenceModel("F4", d_model=17, depth=2, enabled=True)
        x_ok = _det_randn((4, 8), seed=404, dtype=torch.float32).requires_grad_(True)
        y_ok = m_en(x_ok)
        y_ok.sum().backward()
        assert x_ok.grad is not None and bool(torch.isfinite(x_ok.grad).all())
        with pytest.raises(ValueError, match=r"Expected 2D input"):
            m_en(torch.ones((2, 3, 8), dtype=torch.float32))
    finally:
        torch.use_deterministic_algorithms(prev_det)

    # 2) Scalar/array/JSON validation helpers
    with pytest.raises(TypeError, match=r"must be a strict bool"):
        v15_mod._require_strict_bool(1, "flag")
    with pytest.raises(TypeError, match=r"must be a real float"):
        v15_mod._require_finite_float(True, "alpha")
    with pytest.raises(ValueError, match=r"must be finite"):
        v15_mod._require_finite_float(float("nan"), "alpha")
    with pytest.raises(ValueError, match=r"must be > 0"):
        v15_mod._require_finite_float(0.0, "lr", min_open=0.0)
    with pytest.raises(ValueError, match=r"must be >= 0"):
        v15_mod._require_finite_float(-0.1, "wd", min_closed=0.0)

    san = v15_mod._canonical_json_sanitize(
        {
            "f_inf": float("inf"),
            "np_f": np.float32(1.25),
            "np_f_inf": np.float32("inf"),
            "np_i": np.int64(7),
            "arr0": np.asarray(3.5),
            "arr1": np.asarray([1.0, 2.0]),
            "tup": (1, "a"),
            "obj": object(),
        }
    )
    assert san["f_inf"] == "inf" and san["np_i"] == 7 and san["arr0"] == 3.5

    # Verify dyadic_rmsnorm 0-ULP seam smoothness (FP64 gradcheck right at ||x||_inf == 16.0!)
    # and extreme FP64 1e250 / 1e-250 forward+backward finiteness!
    m_seam = ArbitraryWidthReferenceModel("F1", d_model=8, depth=1).double()
    x_seam = torch.linspace(-8.0, 16.0, 8, dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: m_seam.dyadic_rmsnorm(z), (x_seam,), eps=1e-6)
    for scale_exp in (1e250, 1e-250):
        x_ext64 = (_det_randn((2, 8), seed=515, dtype=torch.float64) * scale_exp).requires_grad_(
            True
        )
        y_ext64 = m_seam.dyadic_rmsnorm(x_ext64)
        assert bool(torch.isfinite(y_ext64).all())
        y_ext64.sum().backward()
        assert x_ext64.grad is not None and bool(torch.isfinite(x_ext64.grad).all())
        s_ext = power_iter_spectral_norm_fp64(x_ext64.detach())
        assert bool(torch.isfinite(s_ext).all()) and float(s_ext) > 0.0
    assert float(power_iter_spectral_norm_fp64(torch.zeros((3, 3), dtype=torch.float64))) == 0.0

    assert_hpo_strict_ieee_fp32(None, torch.ones((2, 2), dtype=torch.float32))
    m_int_buf = ArbitraryWidthReferenceModel("F1", d_model=4, depth=1)
    m_int_buf.register_buffer("step_idx", torch.zeros((1,), dtype=torch.int64))
    assert_hpo_strict_ieee_fp32(module=m_int_buf)

    masked = np.ma.array([1.0, 2.0], mask=[False, True])
    with pytest.raises(TypeError, match=r"MaskedArray"):
        v15_mod._as_strict_fp64_ndarray(masked, "x")
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
        v15_mod._as_strict_fp64_ndarray(np.asarray([True, False]), "x")
    with pytest.raises(TypeError, match=r"forbids float dtype"):
        v15_mod._as_strict_fp64_ndarray(np.ones((2,), dtype=np.float16), "x")
    with pytest.raises(ValueError, match=r"must have ndim=2"):
        v15_mod._as_strict_fp64_ndarray(np.ones((3,), dtype=np.float64), "x", ndim=2)
    with pytest.raises(ValueError, match=r"non-finite"):
        v15_mod._as_strict_fp64_ndarray(np.asarray([1.0, float("nan")]), "x")

    with pytest.raises(TypeError, match=r"MaskedArray"):
        v15_mod._as_strict_int64_1d(np.ma.array([1, 2], mask=[False, False]), "ids")
    with pytest.raises(TypeError, match=r"signed integer dtype"):
        v15_mod._as_strict_int64_1d(np.asarray([1.0, 2.0]), "ids")
    with pytest.raises(ValueError, match=r"non-empty 1-D int64"):
        v15_mod._as_strict_int64_1d(np.asarray([], dtype=np.int64), "ids")

    # 3) Pillar 1 edge & error branches
    with pytest.raises(ValueError, match=r"optimizer_kind"):
        compute_mup_completep_param_scales(64, 128, 2, 4, optimizer_kind="sgd")  # bad opt
    with pytest.raises(ValueError, match=r"Unsupported arch"):
        estimate_triton_kernel_smem_and_tile(dim=64, elem_bytes=4, live_vectors=2, arch="sm_70")
    # Extreme live_vectors forces eff_stages=1 and block_tile halving below 32
    ext_tile = estimate_triton_kernel_smem_and_tile(
        dim=4096, elem_bytes=8, live_vectors=600, arch="sm_120", num_stages=3
    )
    assert ext_tile["num_stages"] == 1 and ext_tile["est_smem_bytes"] <= MAX_SMEM_SM12X_BYTES
    with pytest.raises(ValueError, match=r"Unknown memory allocation pattern"):
        estimate_memory_and_smem_budget(n_rows=8, d_model=16, pattern="bad_pat")

    with pytest.raises(ValueError, match=r"non-empty 2D tensor"):
        power_iter_spectral_norm_fp64(torch.ones((4,), dtype=torch.float32))
    with pytest.raises(ValueError, match=r"non-empty 2D tensor"):
        polar_express_orthogonalize_fp32(torch.ones((4,), dtype=torch.float32))
    z_orth = polar_express_orthogonalize_fp32(torch.zeros((4, 4), dtype=torch.float32))
    assert bool((z_orth == 0.0).all())
    # Subnormal FP32 1e-40 and extreme FP64 1e250 orthogonalization + 1e150/1e-150 SPD inverse!
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        g_sub = _det_randn((8, 8), seed=808, dtype=torch.float32) * 1e-40
        q_sub = polar_express_orthogonalize_fp32(g_sub, ns_steps=14)
        g_big = _det_randn((8, 8), seed=808, dtype=torch.float64) * 1e250
        q_big = polar_express_orthogonalize_fp32(g_big, ns_steps=14)
        u8 = _det_randn((8, 8), seed=809, dtype=torch.float64)
        spd_base = torch.eye(8, dtype=torch.float64) + 0.5 * (u8 @ u8.T)
        inv_hi = adaptive_coupled_schulz_spd_inverse_fp64(spd_base * 1e150, kappa_ub=1e3)
        inv_lo = adaptive_coupled_schulz_spd_inverse_fp64(spd_base * 1e-150, kappa_ub=1e3)
    eye8 = torch.eye(8, dtype=torch.float64)
    assert float(torch.norm(q_sub.to(torch.float64) @ q_sub.to(torch.float64).T - eye8)) < 1e-4
    assert float(torch.norm(q_big.to(torch.float64) @ q_big.to(torch.float64).T - eye8)) < 1e-4
    assert float(torch.norm((spd_base * 1e150) @ inv_hi - eye8)) < 1e-5
    assert float(torch.norm((spd_base * 1e-150) @ inv_lo - eye8)) < 1e-5

    # Disabled V15HPOAndScalingVerifier STILL enforces Mode-A bitemporal seal against Mode-B leak!
    bad_mb = ModeABitemporalSplitContract(
        decision_ts_ns=np.full(180, SEAL_CUTOFF_TS_NS, dtype=np.int64),
        matured_at_ts_ns=np.full(180, SEAL_CUTOFF_TS_NS + 100, dtype=np.int64),
        session_ids=np.arange(180, dtype=np.int64),
        fm8_partition_ids=np.full(180, 17, dtype=np.int64),
        max_horizon_sessions=5,
        embargo_sessions=5,
    )
    with pytest.raises(HPOSealViolationError, match=r"SEAL_CUTOFF_TS_NS"):
        V15HPOAndScalingVerifier("F1", enabled=False).run_sealed_hpo_and_transfer(
            split_contract=bad_mb,
            evaluate_fn=lambda *_a: None,  # never reached due to Stage-0 seal
        )
    with pytest.raises(ValueError, match=r"non-empty square 2D tensor"):
        adaptive_coupled_schulz_spd_inverse_fp64(torch.ones((3, 4), dtype=torch.float32))

    spec_tr = MuPCompletePTransferSpec(
        family_id="F1",
        base_width=64,
        target_width=128,
        base_depth=2,
        target_depth=4,
        scale_wd_mup=False,
        scale_eps_mup=False,
        use_spectral_muon=False,
    )
    with pytest.raises(ValueError, match=r"ema_decay must be < 1\.0"):
        transfer_hyperparams_mup_completep({"ema_decay": 1.0}, spec_tr)
    tr_nw = transfer_hyperparams_mup_completep(
        {"weight_decay": 0.02, "adamw_eps": 1e-8, "contraction_rho_max": 0.90}, spec_tr
    )
    assert tr_nw.adamw_hidden_wd == 0.02 and tr_nw.adamw_hidden_eps == 1e-8
    assert "contraction_rho_max_depth_scaled" in tr_nw.raw_transferred_dict

    # Router & 1x1 hidden fallback branches in build_v15_mup_muon_param_groups
    class _RouterAndTinyHidden(nn.Module):
        def __init__(self, w: int) -> None:
            super().__init__()
            self.enc_in = nn.Linear(4, w)
            self.hidden_fc = nn.Linear(w, w, bias=False)
            self.hidden_wide = nn.Linear(4, 4, bias=False)
            self.router_gate = nn.Linear(max(8, w), 2)
            self.head_out = nn.Linear(w, 1)

    spec_1 = MuPCompletePTransferSpec(family_id="F1", base_width=64, target_width=1)
    tr_1 = transfer_hyperparams_mup_completep({"base_lr_adamw": 1e-3}, spec_1)
    g_rtr1 = build_v15_mup_muon_param_groups(_RouterAndTinyHidden(1), tr_1)
    roles_seen_1 = {g["mup_role"] for g in g_rtr1}
    assert "hidden_2d" in roles_seen_1 and "hidden_2d_adamw" in roles_seen_1

    spec_64 = MuPCompletePTransferSpec(family_id="F1", base_width=64, target_width=64)
    tr_64 = transfer_hyperparams_mup_completep({"base_lr_adamw": 1e-3}, spec_64)
    g_rtr64 = build_v15_mup_muon_param_groups(_RouterAndTinyHidden(64), tr_64)
    roles_seen_64 = {g["mup_role"] for g in g_rtr64}
    assert "router_width_decay" in roles_seen_64 and "hidden_2d" in roles_seen_64

    # Coordinate check edge cases: <2 widths, equal widths (0 denom), disabled model (0 updates),
    # custom model without `last_hidden`, and readout/slope failure flags
    with pytest.raises(ValueError, match=r"at least 2 distinct widths"):
        verify_mup_completep_coordinate_invariance(
            lambda w, d_l: ArbitraryWidthReferenceModel("F1", d_model=w, depth=d_l),
            "F1",
            {"base_lr_adamw": 1e-3},
            widths=(64,),
        )
    rep_zero = verify_mup_completep_coordinate_invariance(
        lambda w, d_l: ArbitraryWidthReferenceModel("F1", d_model=w, depth=d_l, enabled=False),
        "F1",
        {"base_lr_adamw": 1e-3},
        widths=(64, 64),
        depths=(1,),
        n_steps=1,
    )
    assert rep_zero.passed is False
    assert "NON_FINITE_OR_ZERO_COORDINATE_UPDATES" in rep_zero.failure_reasons

    class _NoLastHiddenUnusedParam(nn.Module):
        def __init__(self, w: int) -> None:
            super().__init__()
            self.out_dim = 2
            self.fc1 = nn.Linear(8, w, bias=False)
            self.unused_hidden = nn.Linear(w, w, bias=False)
            self.readout = nn.Linear(w, 2, bias=False)

        def forward(self, x: Tensor) -> Tensor:
            return self.readout(torch.tanh(self.fc1(x)))

    rep_custom = verify_mup_completep_coordinate_invariance(
        lambda w, _d_l: _NoLastHiddenUnusedParam(w),
        "F1",
        {"base_lr_adamw": 1e-3, "weight_decay": 0.0},
        widths=(16, 256),
        depths=(1,),
        n_steps=2,
        max_ratio_threshold=1.01,
        max_abs_log_slope=0.001,
    )
    assert rep_custom.passed is False

    # 4) Simplex, ParamAxisSpec, and Mode-A contract validation branches
    with pytest.raises(ValueError, match=r"at least 2 simplex components"):
        decode_floored_simplex((), floors=(0.5,))
    with pytest.raises(ValueError, match=r"Expected 2 unit_coords"):
        decode_floored_simplex((0.5,), floors=(0.35, 0.05, 0.05))
    with pytest.raises(ValueError, match=r"sum\(floors\) must be strictly < 1\.0"):
        decode_floored_simplex((0.5, 0.5), floors=(0.5, 0.3, 0.2))
    with pytest.raises(ValueError, match=r"Expected 3 weights"):
        encode_floored_simplex((0.5, 0.5), floors=(0.35, 0.05, 0.05))
    with pytest.raises(ValueError, match=r"Invalid simplex floors"):
        encode_floored_simplex((0.5, 0.3, 0.2), floors=(0.5, 0.3, 0.2))
    assert len(encode_floored_simplex((0.35, 0.05, 0.05), floors=(0.35, 0.05, 0.05))) == 2
    assert len(encode_floored_simplex((0.90, 0.05, 0.05), floors=(0.35, 0.05, 0.05))) == 2

    with pytest.raises(ValueError, match=r"Invalid ParamAxisSpec\.name"):
        ParamAxisSpec(" bad ", "linear_float", low=0.0, high=1.0)
    with pytest.raises(ValueError, match=r"Invalid simplex_block"):
        ParamAxisSpec("s", "simplex_block", simplex_names=("a",), simplex_floors=(0.2,))
    with pytest.raises(ValueError, match=r"Simplex floors"):
        ParamAxisSpec("s", "simplex_block", simplex_names=("a", "b"), simplex_floors=(0.6, 0.5))
    with pytest.raises(ValueError, match=r">= 2 choices"):
        ParamAxisSpec("c", "categorical", choices=(16,))
    with pytest.raises(ValueError, match=r"low < high"):
        ParamAxisSpec("x", "linear_float", low=2.0, high=1.0)
    with pytest.raises(ValueError, match=r"low > 0"):
        ParamAxisSpec("x", "log_float", low=0.0, high=1.0)
    with pytest.raises(ValueError, match=r"0 < low < high < 2"):
        ParamAxisSpec("x", "logit_float", low=0.1, high=2.5)

    ax_noprior = ParamAxisSpec("cat_np", "categorical", choices=("a", "b", "c"), prior_center=None)
    assert ax_noprior.prior_unit_coords() == (0.5,)
    assert ax_noprior.decode_from_unit((0.0,)) == {"cat_np": "a"}
    assert ax_noprior.encode_to_unit({"cat_np": "c"}) == (1.0,)
    ax_int = ParamAxisSpec("steps_i", "int", low=2.0, high=6.0, prior_center=4)
    assert ax_int.decode_from_unit(ax_int.encode_to_unit({"steps_i": 5})) == {"steps_i": 5}

    base_c = _make_valid_mode_a_contract(n_sessions=90, n_folds=3)
    with pytest.raises(HPOSealViolationError, match=r"identical 1-D length"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base_c.decision_ts_ns[:-1],
                matured_at_ts_ns=base_c.matured_at_ts_ns,
                session_ids=base_c.session_ids,
                fm8_partition_ids=base_c.fm8_partition_ids,
                max_horizon_sessions=5,
            )
        )
    with pytest.raises(HPOSealViolationError, match=r"era_tags length mismatch"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base_c.decision_ts_ns,
                matured_at_ts_ns=base_c.matured_at_ts_ns,
                session_ids=base_c.session_ids,
                fm8_partition_ids=base_c.fm8_partition_ids,
                max_horizon_sessions=5,
                era_tags=np.ones(4, dtype=np.int64),
            )
        )
    with pytest.raises(HPOSealViolationError, match=r"illegal value outside"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base_c.decision_ts_ns,
                matured_at_ts_ns=base_c.matured_at_ts_ns,
                session_ids=base_c.session_ids,
                fm8_partition_ids=base_c.fm8_partition_ids,
                max_horizon_sessions=5,
                era_tags=np.full_like(base_c.session_ids, 2),
            )
        )
    with pytest.raises(HPOSealViolationError, match=r"No active non-padding"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base_c.decision_ts_ns,
                matured_at_ts_ns=base_c.matured_at_ts_ns,
                session_ids=base_c.session_ids,
                fm8_partition_ids=np.full_like(base_c.fm8_partition_ids, -1),
                max_horizon_sessions=5,
            )
        )
    short_c = _make_valid_mode_a_contract(n_sessions=12, n_folds=3)
    with pytest.raises(HPOSealViolationError, match=r"Insufficient Mode-A sessions"):
        build_sealed_mode_a_purged_folds(short_c)
    with pytest.raises(HPOSealViolationError, match=r"cpcv_k_test_blocks must be < n_folds"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base_c.decision_ts_ns,
                matured_at_ts_ns=base_c.matured_at_ts_ns,
                session_ids=base_c.session_ids,
                fm8_partition_ids=base_c.fm8_partition_ids,
                max_horizon_sessions=5,
                n_folds=3,
                cv_scheme="purged_cpcv",
                cpcv_k_test_blocks=3,
            )
        )
    with pytest.raises(HPOSealViolationError, match=r"Unsupported cv_scheme"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base_c.decision_ts_ns,
                matured_at_ts_ns=base_c.matured_at_ts_ns,
                session_ids=base_c.session_ids,
                fm8_partition_ids=base_c.fm8_partition_ids,
                max_horizon_sessions=5,
                n_folds=3,
                cv_scheme="random_kfold",  # illegal scheme
            )
        )
    with pytest.raises(HPOSealViolationError, match=r"exhausted all candidate folds"):
        build_sealed_mode_a_purged_folds(
            ModeABitemporalSplitContract(
                decision_ts_ns=base_c.decision_ts_ns,
                matured_at_ts_ns=np.full_like(base_c.matured_at_ts_ns, SEAL_CUTOFF_TS_NS - 1),
                session_ids=base_c.session_ids,
                fm8_partition_ids=base_c.fm8_partition_ids,
                max_horizon_sessions=5,
                n_folds=3,
            )
        )

    # 5) Suggester, Pareto, Ledger, N_eff, and all Statistical Gate verdict codes
    assert pareto_nondominated_indices(np.zeros((0, 3), dtype=np.float64)) == ()
    with pytest.raises(ValueError, match=r"at least 1 ParamAxisSpec"):
        HEBOPriorBandASHASuggester(())

    mini_sp = (ParamAxisSpec("lr", "log_float", low=1e-4, high=1e-2, prior_center=1e-3),)
    sug_m = HEBOPriorBandASHASuggester(mini_sp, r_min=1, r_max=3, eta=3, total_budget_trials=16)
    with pytest.raises(ValueError, match=r"Expected unit vector of length 1"):
        sug_m.decode_unit_vector([0.2, 0.3])
    # Non-finite score ignored in observe & returns False in should_promote_asha
    sug_m.observe({"lr": 1e-3}, rung_fidelity=1, score=float("nan"))
    assert sug_m.should_promote_asha(0, 1, float("nan")) is False
    assert sug_m.should_promote_asha(0, 3, 1.0) is False
    # Constant score vector triggers zero-std GP standardization fallback & lower-rung fallback
    for _idx_c in range(10):
        c_p = sug_m.suggest(rung_fidelity=3)
        sug_m.observe(c_p, rung_fidelity=1, score=0.5, score_var=-1.0)
    c_after_const = sug_m.suggest(rung_fidelity=3)
    assert 1e-4 <= float(c_after_const["lr"]) <= 1e-2

    ldg_e = HPOTrialLedger()
    assert ldg_e.total_trials == 0
    with pytest.raises(TypeError, match=r"Expected TrialOutcome"):
        ldg_e.append("bad")  # runtime type check

    base_out = TrialOutcome(
        trial_id=0,
        stage="stage1_proxy",
        rung_fidelity=3,
        params={"base_lr_adamw": 1e-3},
        oos_fold_scores=(0.8, 0.9),
        oos_session_returns=np.full(40, 0.002, dtype=np.float64),
        oos_crpss=0.1,
        oos_sharpe_lo=0.8,
        oos_sharpe_hac_se=0.1,
        gross_exposure_mean=0.80,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
    )
    ldg_e.append(base_out)
    assert ldg_e.total_trials == 1
    with pytest.raises(HPOTrialLedgerViolationError, match=r"expected_min_trials=3"):
        ldg_e.assert_intact(expected_min_trials=3)

    # Zero-cheat remaining branches: precision_policy, nan_count, non-finite scores, horizon_scales
    for bad_field in (
        {"precision_policy": "tf32"},
        {"nan_count": 2},
        {"oos_fold_scores": (float("nan"),)},
        {"horizon_scales_trainable": True},
    ):
        ldg_bad = HPOTrialLedger()
        ldg_bad.append(
            TrialOutcome(
                **{
                    "trial_id": 0,
                    "stage": "stage1_proxy",
                    "rung_fidelity": 3,
                    "params": {"base_lr_adamw": 1e-3},
                    "oos_fold_scores": (0.8,),
                    "oos_session_returns": np.linspace(0.001, 0.003, 30, dtype=np.float64),
                    "oos_crpss": 0.1,
                    "oos_sharpe_lo": 0.8,
                    "oos_sharpe_hac_se": 0.1,
                    "gross_exposure_mean": 0.80,
                    "quantile_crossing_rate": 0.0,
                    "p_ruin_oob_rate": 0.0,
                    "fm8_bleed_max_abs": 0.0,
                    "era_absent_leak_max_abs": 0.0,
                    "nan_count": 0,
                    **bad_field,
                }
            )
        )
        with pytest.raises(
            HPOAntiCheatViolationError,
            match=r"(STRICT_FP32_POLICY_VIOLATION|nan_count|Non-finite|horizon_scales_trainable)",
        ):
            evaluate_hpo_statistical_gate(ldg_bad, winner_trial_id=0)

    with pytest.raises(ValueError, match=r"raw_p_values must be non-empty"):
        compute_holm_bonferroni_pvalues([])
    with pytest.raises(ValueError, match=r"requires T >= 5"):
        compute_effective_independent_trials(np.ones((3, 2), dtype=np.float64))
    ne_one = compute_effective_independent_trials(np.ones((20, 1), dtype=np.float64))
    assert ne_one["n_eff_conservative"] == 1.0
    # 2 columns with 1 zero-variance column + high-dim K > 0.25*T shrinkage + clustered K=6
    r_two = np.column_stack(
        (np.zeros(20, dtype=np.float64), np.linspace(-1.0, 1.0, 20, dtype=np.float64))
    )
    assert compute_effective_independent_trials(r_two)["n_eff_onc_clusters"] >= 1
    rng_cl = np.random.default_rng(314)
    f_a = rng_cl.normal(0.0, 1.0, size=40)
    f_b = rng_cl.normal(0.0, 1.0, size=40)
    clustered_12 = np.column_stack(
        [f_a + 0.05 * rng_cl.normal(size=40) for _ in range(6)]
        + [f_b + 0.05 * rng_cl.normal(size=40) for _ in range(6)]
    )
    ne_cl = compute_effective_independent_trials(clustered_12)
    assert 1.5 <= ne_cl["n_eff_conservative"] <= 12.0

    # Statistical gate error & verdict branches: canary-only, missing winner, k_override > k_logged,
    # NaN cliff neighbor, REJECTED_COORDINATE_CHECK, REJECTED_HOLM_FWER, REJECTED_PBO_OVERFIT
    ldg_can_only = HPOTrialLedger()
    ldg_can_only.append(
        TrialOutcome(
            **{
                **base_out.__dict__,
                "stage": "canary_placebo",
            }
        )
        if hasattr(base_out, "__dict__")
        else TrialOutcome(
            trial_id=0,
            stage="canary_placebo",
            rung_fidelity=3,
            params={"base_lr_adamw": 1e-3},
            oos_fold_scores=(0.0,),
            oos_session_returns=np.zeros(40, dtype=np.float64),
            oos_crpss=0.0,
            oos_sharpe_lo=0.0,
            oos_sharpe_hac_se=0.1,
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )
    )
    with pytest.raises(HPOTrialLedgerViolationError, match=r"zero non-canary"):
        evaluate_hpo_statistical_gate(ldg_can_only, winner_trial_id=0)
    with pytest.raises(ValueError, match=r"not found in non-canary ledger"):
        evaluate_hpo_statistical_gate(ldg_e, winner_trial_id=99)

    v_coord_fail = evaluate_hpo_statistical_gate(
        ldg_e,
        winner_trial_id=0,
        k_total_override=3,
        coordinate_check_passed=False,
    )
    assert v_coord_fail.verdict_code == "REJECTED_COORDINATE_CHECK"

    v_nan_cliff = evaluate_hpo_statistical_gate(
        ldg_e,
        winner_trial_id=0,
        cliff_neighbor_scores=(float("nan"),),
    )
    assert v_nan_cliff.verdict_code == "REJECTED_SENSITIVITY_CLIFF"

    # Trigger REJECTED_HOLM_FWER (relax dsr_min so Holm gate fires specifically)
    r_mild = 0.001 + np.random.default_rng(91).normal(0.0, 0.015, size=140)
    ldg_holm = HPOTrialLedger()
    for j_h in range(2):
        ldg_holm.append(
            TrialOutcome(
                trial_id=j_h,
                stage="stage1_proxy",
                rung_fidelity=3,
                params={"base_lr_adamw": 1e-3 * (j_h + 1)},
                oos_fold_scores=(0.1, 0.1),
                oos_session_returns=r_mild * (1.0 + 0.05 * j_h),
                oos_crpss=0.01,
                oos_sharpe_lo=0.1,
                oos_sharpe_hac_se=0.1,
                gross_exposure_mean=0.80,
                quantile_crossing_rate=0.0,
                p_ruin_oob_rate=0.0,
                fm8_bleed_max_abs=0.0,
                era_absent_leak_max_abs=0.0,
                nan_count=0,
            )
        )
    v_holm = evaluate_hpo_statistical_gate(
        ldg_holm, winner_trial_id=1, dsr_min=0.0, holm_alpha=0.001
    )
    assert v_holm.verdict_code == "REJECTED_HOLM_FWER"

    # Trigger REJECTED_PBO_OVERFIT (half-sample regime flip: trial 1 wins first half, loses second,
    # trial 0 wins overall marginally, with relaxed dsr_min=0.0 and holm_alpha=1.0, pbo_max=0.05)
    t_pbo = 160
    rng_p = np.random.default_rng(92)
    r_p0 = np.concatenate(
        (rng_p.normal(0.008, 0.005, size=80), rng_p.normal(-0.006, 0.005, size=80))
    )
    r_p1 = np.concatenate(
        (rng_p.normal(-0.006, 0.005, size=80), rng_p.normal(0.008, 0.005, size=80))
    )
    ldg_pbo = HPOTrialLedger()
    for j_p, rp_vec in enumerate((r_p0, r_p1)):
        ldg_pbo.append(
            TrialOutcome(
                trial_id=j_p,
                stage="stage1_proxy",
                rung_fidelity=3,
                params={"base_lr_adamw": 1e-3 * (j_p + 1)},
                oos_fold_scores=(0.2, 0.2),
                oos_session_returns=rp_vec[:t_pbo],
                oos_crpss=0.01,
                oos_sharpe_lo=0.2,
                oos_sharpe_hac_se=0.1,
                gross_exposure_mean=0.80,
                quantile_crossing_rate=0.0,
                p_ruin_oob_rate=0.0,
                fm8_bleed_max_abs=0.0,
                era_absent_leak_max_abs=0.0,
                nan_count=0,
            )
        )
    v_pbo = evaluate_hpo_statistical_gate(
        ldg_pbo, winner_trial_id=0, dsr_min=0.0, holm_alpha=1.0, pbo_max=0.05
    )
    assert v_pbo.verdict_code == "REJECTED_PBO_OVERFIT"


# ===========================================================================
# 4. Pass-2 Hostile Audit Regression Suite (`#2964` Neon + `#2967` Carbon)
# ===========================================================================


def test_pass2_p0_cpcv_postval_maturity_embargo_weekend_gaps_and_monotonic_sessions() -> None:
    day_ns = 86_400_000_000_000

    # 1) Neon P0-01: 360-session CPCV with max_horizon_sessions=20, embargo_sessions=5, k_test=1.
    #    Val block 0 = sess 0..59 (maturing through sess 79); post-val train MUST exclude 60..84!
    n_s = 360
    start_ns = SEAL_CUTOFF_TS_NS - (n_s + 50) * day_ns
    s_ids = np.arange(n_s, dtype=np.int64)
    dec_ns = start_ns + s_ids * day_ns
    mat_ns = dec_ns + 20 * day_ns
    cpcv_360 = ModeABitemporalSplitContract(
        decision_ts_ns=dec_ns,
        matured_at_ts_ns=mat_ns,
        session_ids=s_ids,
        fm8_partition_ids=np.full(n_s, 17, dtype=np.int64),
        max_horizon_sessions=20,
        embargo_sessions=5,
        n_folds=6,
        cv_scheme="purged_cpcv",
        cpcv_k_test_blocks=1,
    )
    folds_360 = build_sealed_mode_a_purged_folds(cpcv_360)
    assert len(folds_360) == 6
    tr0, val0 = folds_360[0]
    assert int(np.max(s_ids[val0])) == 59
    val0_max_mat = int(np.max(mat_ns[val0]))
    assert not bool(
        np.any((dec_ns[tr0] <= val0_max_mat) & (mat_ns[tr0] >= int(np.min(dec_ns[val0]))))
    )
    assert int(np.min(s_ids[tr0])) == 85

    # Also verify interior validation block (block 2: sess 120..179, maturing through 199)
    tr2, val2 = folds_360[2]
    pre_tr2 = tr2[s_ids[tr2] < 120]
    post_tr2 = tr2[s_ids[tr2] > 179]
    assert int(np.max(mat_ns[pre_tr2])) < int(np.min(dec_ns[val2]))
    assert int(np.min(s_ids[post_tr2])) == 205

    # 2) Carbon P0-5.2: Calendar epoch-day `session_ids` with 2-day weekend gaps every 5 sessions!
    #    Embargo MUST drop >= 5 actual trading sessions (never 2 due to weekend calendar gaps!).
    n_trade = 180
    cal_days = np.asarray([(i // 5) * 7 + (i % 5) for i in range(n_trade)], dtype=np.int64)
    dec_cal = SEAL_CUTOFF_TS_NS - (int(cal_days[-1]) + 30) * day_ns + cal_days * day_ns
    mat_cal = dec_cal + 1 * day_ns
    cpcv_cal = ModeABitemporalSplitContract(
        decision_ts_ns=dec_cal,
        matured_at_ts_ns=mat_cal,
        session_ids=cal_days,
        fm8_partition_ids=np.full(n_trade, 17, dtype=np.int64),
        max_horizon_sessions=1,
        embargo_sessions=5,
        n_folds=6,
        cv_scheme="purged_cpcv",
        cpcv_k_test_blocks=1,
    )
    folds_cal = build_sealed_mode_a_purged_folds(cpcv_cal)
    tr_c0, val_c0 = folds_cal[0]
    max_val_idx = int(np.max(val_c0))
    first_post_tr_idx = int(np.min(tr_c0[tr_c0 > max_val_idx]))
    actual_trading_sessions_dropped = (first_post_tr_idx - max_val_idx) - 1
    assert actual_trading_sessions_dropped >= 5

    # 3) Carbon P0-5.3: Non-monotonic / inverted `session_ids` vs `decision_ts_ns` MUST fail closed!
    inv_contract = ModeABitemporalSplitContract(
        decision_ts_ns=dec_cal,
        matured_at_ts_ns=mat_cal,
        session_ids=cal_days[::-1].copy(),
        fm8_partition_ids=np.full(n_trade, 17, dtype=np.int64),
        max_horizon_sessions=1,
        embargo_sessions=5,
        n_folds=6,
        cv_scheme="purged_cpcv",
        cpcv_k_test_blocks=1,
    )
    with pytest.raises(HPOSealViolationError, match=r"NON_MONOTONIC_SESSION_TIMESTAMPS"):
        build_sealed_mode_a_purged_folds(inv_contract)


def test_pass2_p0_cryptographic_trial_ledger_immutability_and_tamper_detection() -> None:
    from types import MappingProxyType

    def _mk_trial(seed_i: int, *, crpss: float = 0.12) -> TrialOutcome:
        rets = np.random.default_rng(500 + seed_i).normal(0.001, 0.01, size=60)
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy",
            rung_fidelity=3,
            params={
                "base_lr_adamw": 1e-3 * (seed_i + 1),
                "nested_list": [1, 2],
                "nested_arr": np.asarray([0.5, 0.5], dtype=np.float64),
            },
            oos_fold_scores=(0.4, 0.5),
            oos_session_returns=rets,
            oos_crpss=crpss,
            oos_sharpe_lo=0.3,
            oos_sharpe_hac_se=0.1,
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    ldg_a = HPOTrialLedger()
    ldg_b = HPOTrialLedger()
    for idx in range(5):
        ldg_a.append(_mk_trial(idx, crpss=0.12))
        ldg_b.append(_mk_trial(idx, crpss=0.12 + (1e-12 if idx == 4 else 0.0)))
    assert ldg_a.chain_sha256 != ldg_b.chain_sha256

    e0 = ldg_a.entries[0]
    assert e0.oos_session_returns.flags.writeable is False
    assert isinstance(e0.params, MappingProxyType)
    assert isinstance(e0.params["nested_list"], tuple)
    assert e0.params["nested_arr"].flags.writeable is False
    with pytest.raises(ValueError, match=r"read-only"):
        e0.oos_session_returns[:] = 0.05
    with pytest.raises(TypeError, match=r"does not support item assignment"):
        e0.params["base_lr_adamw"] = 9.9  # runtime MappingProxyType immutability check

    # Post-hoc entry deletion (`del ldg._entries[2:]`) MUST fail closed on assert_intact & append!
    ldg_del = HPOTrialLedger()
    for idx in range(5):
        ldg_del.append(_mk_trial(idx))
    del ldg_del._entries[2:]
    with pytest.raises(HPOTrialLedgerViolationError, match=r"LEDGER_TAMPER_DETECTED"):
        ldg_del.assert_intact(expected_min_trials=1)
    with pytest.raises(HPOTrialLedgerViolationError, match=r"LEDGER_TAMPER_DETECTED"):
        ldg_del.append(_mk_trial(9))

    # Non-TrialOutcome injection, non-contiguous trial_id, unsealed buffer, link & head SHA tamper
    ldg_bad_type = HPOTrialLedger()
    ldg_bad_type.append(_mk_trial(0))
    ldg_bad_type._entries[0] = "forged"  # runtime tamper test
    with pytest.raises(HPOTrialLedgerViolationError, match=r"non-TrialOutcome"):
        ldg_bad_type.assert_intact()

    ldg_bad_id = HPOTrialLedger()
    ldg_bad_id.append(_mk_trial(0))
    ldg_bad_id.append(_mk_trial(1))
    ldg_bad_id._entries[1] = ldg_bad_id._entries[0]
    with pytest.raises(HPOTrialLedgerViolationError, match=r"non-contiguous trial_id"):
        ldg_bad_id.assert_intact()

    ldg_unsealed = HPOTrialLedger()
    ldg_unsealed.append(_mk_trial(0))
    ldg_unsealed._entries[0] = _mk_trial(0)  # raw writable array + plain dict
    with pytest.raises(HPOTrialLedgerViolationError, match=r"unsealed mutable buffer"):
        ldg_unsealed.assert_intact()

    ldg_sha = HPOTrialLedger()
    ldg_sha.append(_mk_trial(0))
    saved_entry_sha = ldg_sha._entry_shas[0]
    ldg_sha._entry_shas[0] = "0" * 64
    with pytest.raises(HPOTrialLedgerViolationError, match=r"SHA-256 chain link mismatch"):
        ldg_sha.assert_intact()
    ldg_sha._entry_shas[0] = saved_entry_sha
    ldg_sha._chain_sha256 = "f" * 64
    with pytest.raises(HPOTrialLedgerViolationError, match=r"head chain_sha256 mismatch"):
        ldg_sha.assert_intact()


def test_pass2_p0_p1_nan_anticheat_multifidelity_pbo_tridsr_srstd_regime_and_canary_gates() -> None:
    good_r = 0.005 + np.random.default_rng(701).normal(0.0, 0.004, size=180)
    peer_r = 0.001 + np.random.default_rng(702).normal(0.0, 0.006, size=180)

    base_kw: dict[str, Any] = dict(
        trial_id=1,
        stage="stage2_transfer",
        rung_fidelity=9,
        params={"base_lr_adamw": 1e-3, "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
        oos_fold_scores=(0.9, 1.0, 0.95, 1.05),
        oos_session_returns=good_r,
        oos_crpss=0.15,
        oos_sharpe_lo=1.0,
        oos_sharpe_hac_se=0.08,
        gross_exposure_mean=0.80,
        quantile_crossing_rate=0.0,
        p_ruin_oob_rate=0.0,
        fm8_bleed_max_abs=0.0,
        era_absent_leak_max_abs=0.0,
        nan_count=0,
    )

    def _pair_ledger(win_out: TrialOutcome, *, peer_len: int = 180) -> HPOTrialLedger:
        ldg = HPOTrialLedger()
        ldg.append(
            TrialOutcome(
                **{
                    **base_kw,
                    "trial_id": 0,
                    "stage": "stage1_proxy",
                    "oos_session_returns": peer_r[:peer_len],
                }
            )
        )
        ldg.append(win_out)
        return ldg

    # 1) Neon P0-03.1 + Carbon P0-2: IEEE-754 `NaN` comparisons in `_validate_zero_cheat_outcome`
    for nan_patch in (
        {"gross_exposure_mean": float("nan")},
        {"params": {"w_crps": float("nan"), "w_hed": 0.05, "w_dfl": 0.05}},
        {"oos_sharpe_hac_se": float("nan")},
        {"oos_sharpe_hac_se": 0.0},
        {"quantile_crossing_rate": float("nan")},
        {"p_ruin_oob_rate": float("nan")},
        {"fm8_bleed_max_abs": float("nan")},
        {"era_absent_leak_max_abs": float("nan")},
        {"pad_dilution_max_abs": float("nan")},
        {"oos_session_returns": np.ones(4, dtype=np.float64)},
    ):
        with pytest.raises(
            HPOAntiCheatViolationError,
            match=r"(CHEAT|VIOLATION|oos_sharpe_hac_se|OOS sessions)",
        ):
            evaluate_hpo_statistical_gate(
                _pair_ledger(TrialOutcome(**{**base_kw, **nan_patch})),
                winner_trial_id=1,
            )

    clean_ldg = _pair_ledger(TrialOutcome(**base_kw))
    for bad_gate_kw in (
        {"dsr_min": float("nan")},
        {"dsr_min": 1.2},
        {"holm_alpha": float("nan")},
        {"holm_alpha": 1.2},
        {"pbo_max": float("nan")},
        {"pbo_max": 1.2},
        {"cliff_max_rel_drop": float("nan")},
    ):
        with pytest.raises(
            ValueError,
            match=r"(dsr_min|holm_alpha|pbo_max|cliff_max_rel_drop)",
        ):
            evaluate_hpo_statistical_gate(clean_ldg, winner_trial_id=1, **bad_gate_kw)

    # 2) Carbon P0-1: 240-day money-loser (+2% first 25 days, -1.6% remaining 215 days -> -294%)
    #    paired with a 25-day pruned rung-1 trial MUST NOT truncate winner to [:25]!
    rng_m = np.random.default_rng(703)
    loser_240 = np.concatenate(
        (
            0.015 + rng_m.normal(0.0, 0.002, size=25),
            -0.016 + rng_m.normal(0.0, 0.004, size=215),
        )
    )
    assert float(np.sum(loser_240)) < -3.0
    ldg_trunc = HPOTrialLedger()
    ldg_trunc.append(
        TrialOutcome(
            **{
                **base_kw,
                "trial_id": 0,
                "stage": "stage1_proxy",
                "rung_fidelity": 1,
                "oos_session_returns": rng_m.normal(0.0, 0.01, size=25),
            }
        )
    )
    ldg_trunc.append(TrialOutcome(**{**base_kw, "trial_id": 1, "oos_session_returns": loser_240}))
    v_loser = evaluate_hpo_statistical_gate(ldg_trunc, winner_trial_id=1)
    assert v_loser.approved is False
    assert v_loser.observed_sharpe < -0.50

    # 3) Neon P0-03.2 + Carbon P0-1: short rung-1 trial (T=119 or T=25) MUST NOT disable CSCV PBO
    #    on T=160 regime-flip trials, AND T=119 two-trial overfit runs 6-block CSCV (PBO >= 0.50),
    #    AND T=40 (< 90) or K=1 fails closed with `cscv_pbo == 1.0` & `REJECTED_PBO_OVERFIT`!
    rng_rf = np.random.default_rng(92)
    rf0 = np.concatenate((rng_rf.normal(0.008, 0.005, 80), rng_rf.normal(-0.006, 0.005, 80)))
    rf1 = np.concatenate((rng_rf.normal(-0.006, 0.005, 80), rng_rf.normal(0.008, 0.005, 80)))
    ldg_mixed_pbo = HPOTrialLedger()
    ldg_mixed_pbo.append(TrialOutcome(**{**base_kw, "trial_id": 0, "oos_session_returns": rf0}))
    ldg_mixed_pbo.append(TrialOutcome(**{**base_kw, "trial_id": 1, "oos_session_returns": rf1}))
    ldg_mixed_pbo.append(
        TrialOutcome(
            **{
                **base_kw,
                "trial_id": 2,
                "stage": "stage1_proxy",
                "rung_fidelity": 1,
                "oos_session_returns": rng_rf.normal(0.0, 0.01, size=119),
            }
        )
    )
    v_mixed_pbo = evaluate_hpo_statistical_gate(
        ldg_mixed_pbo, winner_trial_id=0, dsr_min=0.0, holm_alpha=1.0, pbo_max=0.25
    )
    assert v_mixed_pbo.approved is False
    assert v_mixed_pbo.verdict_code == "REJECTED_PBO_OVERFIT"
    assert v_mixed_pbo.cscv_pbo >= 0.25

    rf119_a = np.concatenate((rng_rf.normal(0.010, 0.004, 60), rng_rf.normal(-0.008, 0.004, 59)))
    rf119_b = np.concatenate((rng_rf.normal(-0.008, 0.004, 60), rng_rf.normal(0.010, 0.004, 59)))
    ldg_119 = HPOTrialLedger()
    ldg_119.append(TrialOutcome(**{**base_kw, "trial_id": 0, "oos_session_returns": rf119_a}))
    ldg_119.append(TrialOutcome(**{**base_kw, "trial_id": 1, "oos_session_returns": rf119_b}))
    v_119 = evaluate_hpo_statistical_gate(
        ldg_119, winner_trial_id=0, dsr_min=0.0, holm_alpha=1.0, pbo_max=0.25
    )
    assert v_119.approved is False and v_119.verdict_code == "REJECTED_PBO_OVERFIT"
    assert v_119.cscv_pbo >= 0.50

    # T = 8 small horizon runs without bootstrap block_length ValueError & fails closed on PBO=1.0!
    ldg_t8 = HPOTrialLedger()
    for j8 in range(2):
        ldg_t8.append(
            TrialOutcome(
                **{
                    **base_kw,
                    "trial_id": j8,
                    "oos_session_returns": np.linspace(0.001, 0.008, 8, dtype=np.float64)
                    * (1.0 + 0.1 * j8),
                }
            )
        )
    v_t8 = evaluate_hpo_statistical_gate(
        ldg_t8, winner_trial_id=1, dsr_min=0.0, holm_alpha=1.0, pbo_max=0.25
    )
    assert v_t8.approved is False
    assert v_t8.cscv_pbo == 1.0
    assert v_t8.verdict_code == "REJECTED_PBO_OVERFIT"

    # 4) Carbon P1-3.1: Empirical `sr_std` collapse (`K=30`, `T=250`, clustered `SR in 0.17..0.199`)
    rng_sc = np.random.default_rng(42)
    ldg_sc = HPOTrialLedger()
    for k_sc in range(30):
        z_k = rng_sc.normal(0.0, 1.0, size=250)
        z_k = (z_k - float(np.mean(z_k))) / float(np.std(z_k, ddof=1))
        sr_t = 0.170 + 0.029 * (float(k_sc) / 29.0)
        ldg_sc.append(
            TrialOutcome(
                **{
                    **base_kw,
                    "trial_id": k_sc,
                    "oos_session_returns": (z_k + sr_t) * 0.01,
                }
            )
        )
    v_sc = evaluate_hpo_statistical_gate(ldg_sc, winner_trial_id=29, dsr_min=0.95)
    assert v_sc.approved is False
    assert v_sc.verdict_code == "REJECTED_DSR"
    assert v_sc.dsr_blp < 0.90

    # 5) Neon P1-04.3 & P1-04.4: negative CRPSS, negative fold scores, or single-regime collapse!
    v_neg_crpss = evaluate_hpo_statistical_gate(
        _pair_ledger(TrialOutcome(**{**base_kw, "oos_crpss": -99.0})),
        winner_trial_id=1,
        dsr_min=0.0,
        holm_alpha=1.0,
        pbo_max=0.99,
    )
    assert v_neg_crpss.approved is False and v_neg_crpss.verdict_code == "REJECTED_PBO_OVERFIT"

    v_neg_folds = evaluate_hpo_statistical_gate(
        _pair_ledger(
            TrialOutcome(
                **{**base_kw, "oos_fold_scores": (-99.0, -99.0)},
            )
        ),
        winner_trial_id=1,
        dsr_min=0.0,
        holm_alpha=1.0,
        pbo_max=0.99,
        cliff_max_rel_drop=1e6,
    )
    assert v_neg_folds.approved is False and v_neg_folds.verdict_code == "REJECTED_PBO_OVERFIT"

    v_split_folds = evaluate_hpo_statistical_gate(
        _pair_ledger(TrialOutcome(**{**base_kw, "oos_fold_scores": (1.5, 1.5, -1.0, -1.0)})),
        winner_trial_id=1,
        dsr_min=0.0,
        holm_alpha=1.0,
        pbo_max=0.99,
    )
    assert v_split_folds.approved is False and v_split_folds.verdict_code == "REJECTED_PBO_OVERFIT"

    rng_reg = np.random.default_rng(709)
    reg_collapse_r = np.concatenate(
        (
            0.025 + rng_reg.normal(0.0, 0.004, size=108),
            -0.005 + rng_reg.normal(0.0, 0.004, size=72),
        )
    )
    v_reg_collapse = evaluate_hpo_statistical_gate(
        _pair_ledger(TrialOutcome(**{**base_kw, "oos_session_returns": reg_collapse_r})),
        winner_trial_id=1,
        dsr_min=0.0,
        holm_alpha=1.0,
        pbo_max=0.99,
    )
    assert (
        v_reg_collapse.approved is False and v_reg_collapse.verdict_code == "REJECTED_PBO_OVERFIT"
    )

    # 6) Carbon P1-3.3: Two-sided `-4.02 sigma` inverted placebo canary & anti-cheat canary failure
    inv_canary_r = -0.0019 + np.random.default_rng(710).normal(0.0, 0.01, size=500)
    inv_canary = TrialOutcome(
        **{
            **base_kw,
            "trial_id": 9,
            "stage": "canary_placebo",
            "oos_session_returns": inv_canary_r,
        }
    )
    v_inv_can = evaluate_hpo_statistical_gate(
        clean_ldg, winner_trial_id=1, canary_outcome=inv_canary
    )
    assert v_inv_can.canary_executed is True
    assert v_inv_can.canary_placebo_passed is False
    assert v_inv_can.verdict_code == "REJECTED_ANTI_CHEAT_OR_CANARY"

    bleed_canary = TrialOutcome(
        **{
            **base_kw,
            "trial_id": 9,
            "stage": "canary_placebo",
            "oos_session_returns": np.random.default_rng(9999).normal(0.0, 0.01, size=180),
            "fm8_bleed_max_abs": 1e-5,
        }
    )
    v_bleed_can = evaluate_hpo_statistical_gate(
        clean_ldg, winner_trial_id=1, canary_outcome=bleed_canary
    )
    assert v_bleed_can.canary_placebo_passed is False
    assert v_bleed_can.verdict_code == "REJECTED_ANTI_CHEAT_OR_CANARY"


def test_pass2_p0_rotation_invariant_polar_express_and_coupled_schulz_kappa_1e8() -> None:
    # Build exact unit vector `u_orth` strictly orthogonal to Pass-1's fixed seed `v0` (`< 1e-15`)!
    d = 16
    idx = torch.arange(1, d + 1, dtype=torch.float64)
    v0 = torch.cos(idx * 0.6180339887498949) + 0.5 * torch.sin(idx * 1.4142135623730951)
    v0 = v0 / torch.norm(v0)
    raw_u = torch.zeros(d, dtype=torch.float64)
    raw_u[0] = 1.0
    raw_u[1] = -2.0
    u_orth = raw_u - torch.dot(raw_u, v0) * v0
    u_orth = u_orth / torch.norm(u_orth)
    assert abs(float(torch.dot(u_orth, v0))) < 1e-15

    eye16 = torch.eye(d, dtype=torch.float64)
    # 1) Neon P0-04: `I + 2 * outer(u_orth, u_orth)` (kappa=3.0, true ||W||_2 == 3.0)
    w_k3 = (eye16 + 2.0 * torch.outer(u_orth, u_orth)).to(dtype=torch.float32)
    # 2) Carbon P0-4: exact FP64 rank-1 `8.0 * outer(u_orth, u_orth)` (true ||W||_2 == 8.0)
    w_rank1 = 8.0 * torch.outer(u_orth, u_orth)
    # 3) Neon P0-04: `I + 9 * outer(u_orth, u_orth)` SPD (kappa=10.0, true lambda_max == 10.0)
    spd_k10 = eye16 + 9.0 * torch.outer(u_orth, u_orth)
    # 4) Carbon P0-4: `kappa = 1e8` ill-conditioned SPD with DEFAULT `kappa_ub`!
    diag_1e8 = torch.logspace(-8.0, 0.0, steps=d, dtype=torch.float64)
    # Orthogonal Householder reflection `H = I - 2 * u_orth u_orth^T` mixes all coordinates
    h_ref = eye16 - 2.0 * torch.outer(u_orth, u_orth)
    spd_1e8 = h_ref @ torch.diag(diag_1e8) @ h_ref.T

    # 5) Rectangular `[8, 4096]` and `[4096, 8]`
    g_wide = _det_randn((8, 4096), seed=911, dtype=torch.float32)
    g_tall = _det_randn((4096, 8), seed=912, dtype=torch.float32)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        s_k3 = power_iter_spectral_norm_fp64(w_k3)
        q_k3 = polar_express_orthogonalize_fp32(w_k3, ns_steps=14)
        s_r1 = power_iter_spectral_norm_fp64(w_rank1)
        q_r1 = polar_express_orthogonalize_fp32(w_rank1, ns_steps=14)
        inv_k10 = adaptive_coupled_schulz_spd_inverse_fp64(spd_k10)
        inv_1e8 = adaptive_coupled_schulz_spd_inverse_fp64(spd_1e8)  # default kappa_ub=1e8!
        q_wide = polar_express_orthogonalize_fp32(g_wide, ns_steps=8)
        q_tall = polar_express_orthogonalize_fp32(g_tall, ns_steps=8)

    assert float(s_k3) >= 3.0 - 1e-6
    assert bool(torch.isfinite(q_k3).all())
    assert float(torch.norm(q_k3.to(torch.float64) @ q_k3.to(torch.float64).T - eye16)) < 1e-4

    assert math.isclose(float(s_r1), 8.0, rel_tol=1e-12)
    assert bool(torch.isfinite(q_r1).all())
    assert math.isclose(float(torch.norm(q_r1.to(torch.float64))), 1.0, rel_tol=1e-5)

    assert bool(torch.isfinite(inv_k10).all())
    assert float(torch.norm(spd_k10 @ inv_k10 - eye16)) / math.sqrt(float(d)) < 1e-10

    assert bool(torch.isfinite(inv_1e8).all())
    rel_err_1e8 = float(torch.norm(spd_1e8 @ inv_1e8 - eye16)) / math.sqrt(float(d))
    assert rel_err_1e8 < 1e-7, f"kappa=1e8 default coupled Schulz failed: rel_err={rel_err_1e8}"

    eye8 = torch.eye(8, dtype=torch.float64)
    assert float(torch.norm(q_wide.to(torch.float64) @ q_wide.to(torch.float64).T - eye8)) < 1e-4
    assert float(torch.norm(q_tall.to(torch.float64).T @ q_tall.to(torch.float64) - eye8)) < 1e-4

    # Non-finite NaN/Inf inputs propagate NaN deterministically with 0 host syncs
    nan_mat = torch.full((4, 4), float("nan"), dtype=torch.float32)
    nan_1x1 = torch.full((1, 1), float("inf"), dtype=torch.float64)
    assert math.isnan(float(power_iter_spectral_norm_fp64(nan_mat)))
    assert bool(torch.isnan(polar_express_orthogonalize_fp32(nan_mat)).all())
    assert bool(torch.isnan(adaptive_coupled_schulz_spd_inverse_fp64(nan_mat)).all())
    assert bool(torch.isnan(adaptive_coupled_schulz_spd_inverse_fp64(nan_1x1)).all())


def test_pass2_p0_p1_3d_moe_modular_duality_sde_depth_and_4_surgical_modules() -> None:
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer

    # 1) Carbon P0-3: 3D MoE `[E, d_in, d_out]` (`[4, 8, 32]` vs `[4, 32, 8]`) MUST produce exact
    #    `4.0000` Modular Duality update norm ratio (`sqrt(32/8) / sqrt(8/32)`), NOT `0.2500`!
    g_moe_w1 = torch.zeros((4, 8, 32), dtype=torch.float32)
    g_moe_w2 = torch.zeros((4, 32, 8), dtype=torch.float32)
    for e_i in range(4):
        g_moe_w1[e_i, :8, :8] = torch.eye(8, dtype=torch.float32)
        g_moe_w2[e_i, :8, :8] = torch.eye(8, dtype=torch.float32)

    for opt_kind in ("sf_muon", "muon_hybrid"):
        p_w1 = nn.Parameter(torch.zeros((4, 8, 32), dtype=torch.float32))
        p_w2 = nn.Parameter(torch.zeros((4, 32, 8), dtype=torch.float32))
        if opt_kind == "sf_muon":
            opt = ScheduleFreeMuonOptimizer(
                [{"params": [p_w1, p_w2], "lr": 1e-2, "weight_decay": 0.0, "use_muon": True}],
                modular_duality=True,
                warmup_steps=0,
            )
        else:
            opt = MuonHybridOptimizer(
                [{"params": [p_w1, p_w2], "lr": 1e-2, "weight_decay": 0.0, "use_muon": True}],
                modular_duality=True,
            )
        p_w1.grad = g_moe_w1.clone()
        p_w2.grad = g_moe_w2.clone()
        opt.step()
        n1 = float(torch.linalg.matrix_norm(p_w1.detach()[0], ord=2))
        n2 = float(torch.linalg.matrix_norm(p_w2.detach()[0], ord=2))
        assert math.isclose(n1 / n2, 4.0, rel_tol=1e-3), f"{opt_kind} 3D MoE ratio={n1 / n2}"

    # 3D MoE model inside `verify_mup_completep_coordinate_invariance` (`0` RuntimeError crash!)
    class _Mini3DMoEOrgan(nn.Module):
        def __init__(self, d: int, depth: int) -> None:
            super().__init__()
            self.out_dim = 2
            self.enc_in = nn.Linear(8, d, bias=False)
            self.shared_w1 = nn.Parameter(
                _det_randn((2, d, 2 * d), seed=800 + d, dtype=torch.float32) / math.sqrt(float(d))
            )
            self.shared_w2 = nn.Parameter(
                _det_randn((2, 2 * d, d), seed=900 + d, dtype=torch.float32)
                / math.sqrt(float(2 * d))
            )
            self.depth = depth
            self.readout = nn.Linear(d, 2, bias=False)
            nn.init.zeros_(self.readout.weight)
            self.last_hidden: Tensor | None = None

        def forward(self, x: Tensor) -> Tensor:
            h = self.enc_in(x)
            u = torch.nn.functional.rms_norm(h, (int(h.shape[-1]),), eps=1e-6)
            e_act = torch.nn.functional.silu(torch.einsum("nd,edf->nef", u, self.shared_w1))
            e_out = torch.einsum("nef,efd->nd", e_act, self.shared_w2) * 0.5
            h = h + (2.0 / float(max(self.depth, 1))) * e_out
            self.last_hidden = h
            return self.readout(h)

    rep_moe = verify_mup_completep_coordinate_invariance(
        lambda w, dl: _Mini3DMoEOrgan(w, dl),
        "F3",
        {"base_lr_adamw": 1e-3, "muon_adamw_lr_ratio": 1.5, "weight_decay": 0.0},
        widths=(64, 128, 256),
        depths=(2,),
        n_steps=3,
    )
    assert rep_moe.all_finite is True and rep_moe.passed is True

    # 2) Neon P1-01 + Carbon P2-2: `ScheduleFreeMuonOptimizer(modular_duality=True)` preserves
    #    Complete(d)P depth `m_L^(alpha-1)` & batch SDE `sqrt(m_B/m_D)` AND undoes pre-tagged
    #    `use_muon=True` `mup_lr_scale`!
    m_256 = ArbitraryWidthReferenceModel("F1", d_model=256, depth=8)
    g_depth = apply_mup_init_and_param_groups(
        m_256,
        base_width=64,
        width=256,
        base_lr=1e-3,
        weight_decay=1e-2,
        base_depth=2,
        depth=8,
        depth_alpha=0.5,
        batch_ratio=1.0,
    )
    sf_depth = ScheduleFreeMuonOptimizer(g_depth, modular_duality=True)
    muon_lrs_depth = [g["lr"] for g in sf_depth.param_groups if g["use_muon"]]
    assert muon_lrs_depth and all(math.isclose(lr, 0.0005, rel_tol=1e-9) for lr in muon_lrs_depth)

    g_sde = apply_mup_init_and_param_groups(
        ArbitraryWidthReferenceModel("F1", d_model=256, depth=2),
        base_width=64,
        width=256,
        base_lr=1e-3,
        weight_decay=1e-2,
        base_depth=2,
        depth=2,
        depth_alpha=1.0,
        batch_ratio=4.0,
    )
    sf_sde = ScheduleFreeMuonOptimizer(g_sde, modular_duality=True)
    muon_lrs_sde = [g["lr"] for g in sf_sde.param_groups if g["use_muon"]]
    assert muon_lrs_sde and all(math.isclose(lr, 0.0020, rel_tol=1e-9) for lr in muon_lrs_sde)

    p_pre = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    sf_pre = ScheduleFreeMuonOptimizer(
        [{"params": [p_pre], "lr": 2.5e-4, "use_muon": True, "mup_lr_scale": 0.25}],
        modular_duality=True,
    )
    assert math.isclose(sf_pre.param_groups[0]["lr"], 1.0e-3, rel_tol=1e-9)

    # 3) Neon P1-06 + Carbon P1-5.2: `base_width=128 -> 256` readout scale == 0.50 (not 0.25),
    #    `width=1` `enc_in` == `input_or_embed_decay` & 1-out == `readout`, and unnamed multi-out
    #    `nn.Linear(64, 4)` alongside named readout == `readout`!
    class _Base128AndMultiOutModel(nn.Module):
        def __init__(self, w: int) -> None:
            super().__init__()
            self.enc_in = nn.Linear(8, w, bias=False)
            self.blocks_fc = nn.Linear(w, w, bias=False)
            self.ruin_head = nn.Linear(w, 1, bias=False)
            self.aux_multi_out = nn.Linear(w, 4, bias=False)

    m_256_b128 = _Base128AndMultiOutModel(256)
    nn.init.ones_(m_256_b128.ruin_head.weight)
    tr_b128 = transfer_hyperparams_mup_completep(
        {"base_lr_adamw": 1e-3},
        MuPCompletePTransferSpec(family_id="F1", base_width=128, target_width=256),
    )
    g_b128 = build_v15_mup_muon_param_groups(m_256_b128, tr_b128, apply_init=True)
    assert math.isclose(float(m_256_b128.ruin_head.weight.detach().mean()), 0.50, rel_tol=1e-6)
    by_id_256 = {id(p): g["mup_role"] for g in g_b128 for p in g["params"]}
    assert by_id_256[id(m_256_b128.aux_multi_out.weight)] == "readout"

    m_w1 = _Base128AndMultiOutModel(1)
    g_w1 = apply_mup_init_and_param_groups(
        m_w1, base_width=64, width=1, base_lr=1e-3, geometry_strict_mup=True
    )
    by_id_w1 = {id(p): g["mup_role"] for g in g_w1 for p in g["params"]}
    assert by_id_w1[id(m_w1.enc_in.weight)] == "input_or_embed_decay"
    assert by_id_w1[id(m_w1.ruin_head.weight)] == "readout"

    # 4) Neon P2-01 + Carbon P2-3: `verify_width_sweep(sync_host_summary=False)` is 100% zero-sync!
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        zs_rep = ArbitraryWidthScalingVerifier("F1").verify_width_sweep(
            widths=(1, 17, 64), batch_sizes=(2,), sync_host_summary=False
        )
    assert int(float(zs_rep["nan_or_inf_count_tensor"])) == 0

    # 5) Neon P0-05 & P1-05 + Carbon P0-5.1 & P2-1: `full_dataset_autosize_hpo_fp32.py`
    autosize_mod = _load_autosize_module()
    with pytest.raises(SealViolationError, match=r"SEAL_CUTOFF_TS_NS"):
        autosize_mod.compute_shared_dataset_fingerprint(
            {
                "train": [
                    {
                        "epoch_day": 19000,
                        "prices": np.ones((2, 1), dtype=np.float32),
                        "matured_at_ts_ns": SEAL_CUTOFF_TS_NS + 10**12,
                    }
                ],
                "val": [
                    {
                        "epoch_day": 19010,
                        "prices": np.ones((2, 1), dtype=np.float32),
                    }
                ],
            },
            market="US",
            regime="test",
        )
    with pytest.raises(SealViolationError, match=r"BITEMPORAL SHAPE MISMATCH"):
        autosize_mod.validate_mode_a_bitemporal_seal_ns(
            decision_ts_ns=[SEAL_CUTOFF_TS_NS - 100, SEAL_CUTOFF_TS_NS - 50],
            matured_at_ts_ns=[SEAL_CUTOFF_TS_NS - 10],
        )
    for d_prime in (257, 262, 65537):
        nh_div = autosize_mod.resolve_autosize_memory_heads(d_prime)
        assert d_prime % nh_div == 0 and (d_prime // nh_div) <= 128
        nh_pad, pad_d = autosize_mod.resolve_autosize_head_layout(d_prime)
        assert pad_d >= d_prime and pad_d % nh_pad == 0 and (pad_d // nh_pad) <= 128

    tr_v15_def = autosize_mod.compute_v15_completep_transfer(
        base_lr=1e-3, hidden_dim=512, backbone_layers=8
    )
    assert math.isclose(
        tr_v15_def["completep_hidden_lr"], tr_v15_def["mup_hidden_lr"], rel_tol=1e-6
    )
    tr_shallow = autosize_mod.compute_mup_completep_transfer(
        base_lr=1e-3, hidden_dim=64, backbone_layers=1, base_depth=2, depth_alpha=0.5
    )
    assert math.isclose(tr_shallow["completep_depth_ratio"], 0.5, rel_tol=1e-6)

    # 6) Neon P0-06, P1-02, P2-04 + Carbon P1-4.2, P1-5.1: `autotuner_sota.py`
    p_cpu = nn.Parameter(torch.ones((8, 8), dtype=torch.float32))
    try:
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        with pytest.raises(
            (StrictFP32ViolationError, RuntimeError), match=r"STRICT_FP32_POLICY_VIOLATION"
        ):
            MuonHybridOptimizer([{"params": [p_cpu], "lr": 1e-3}], strict_v15_fp32=True)
    finally:
        _reset_ieee_knobs()

    sp_f5 = SearchSpaceSpec.v15_family_space("F5")
    rng_sp = np.random.default_rng(77)
    for _ in range(25):
        s_draw = sp_f5.sample_random(rng_sp)
        w_sum = float(s_draw["w_crps"]) + float(s_draw["w_hed"]) + float(s_draw["w_dfl"])
        assert float(s_draw["w_crps"]) >= 0.35 - 1e-9
        assert float(s_draw["w_hed"]) >= 0.05 - 1e-9
        assert float(s_draw["w_dfl"]) >= 0.05 - 1e-9
        assert math.isclose(w_sum, 1.0, abs_tol=1e-9)

    tuner_pure = TPEHyperbandAutoTuner(
        sp_f5,
        min_resource=1,
        max_resource=9,
        reduction_factor=3,
        n_startup_trials=2,
        fidelity_pure_surrogate=True,
        seed=31,
    )
    # 2 completed + 3 pruned (`len(completed) == 2 < 4`): suggest() MUST NOT mix pruned trials
    # and MUST return projected unit-simplex weights!
    for idx_t in range(5):
        c_s = tuner_pure.suggest()
        assert math.isclose(
            float(c_s["w_crps"]) + float(c_s["w_hed"]) + float(c_s["w_dfl"]), 1.0, abs_tol=1e-9
        )
        is_pruned = idx_t >= 2
        tuner_pure.record_external_trial(
            params=c_s,
            score=-10.0 if is_pruned else 0.8 + 0.1 * idx_t,
            status="pruned" if is_pruned else "completed",
            returns=np.linspace(-0.005, 0.01, 12 if is_pruned else 80, dtype=np.float64),
        )
    tuner_pure._cliff_probe_evals = 4
    sum_pure = tuner_pure.summary()
    assert sum_pure["dsr_report"]["n_trials"] == 9
    assert sum_pure["dsr_report"]["n_cliff_probe_evals"] == 4
    assert sum_pure["dsr_report"]["n_eff_trials"] >= 4.0


def test_pass2_p1_hebo_nan_guard_extreme_yeojohnson_asha_and_multiaxis_cliff_probe() -> None:
    mini_sp = (
        ParamAxisSpec("lr", "log_float", low=1e-4, high=1e-2, prior_center=1e-3),
        ParamAxisSpec(
            "loss_simplex",
            "simplex_block",
            prior_center=(0.55, 0.25, 0.20),
            simplex_names=("w_crps", "w_hed", "w_dfl"),
            simplex_floors=(0.35, 0.05, 0.05),
        ),
    )
    sug = HEBOPriorBandASHASuggester(mini_sp, r_min=1, r_max=9, eta=3, total_budget_trials=20)

    # 1) Neon P1-03.1: `NaN` in `observe(params=...)` raises `ValueError` BEFORE poisoning state!
    with pytest.raises(ValueError, match=r"lr must be finite"):
        sug.observe(
            {"lr": float("nan"), "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
            rung_fidelity=9,
            score=1.0,
        )
    with pytest.raises(ValueError, match=r"w_crps must be finite"):
        sug.observe(
            {"lr": 1e-3, "w_crps": float("nan"), "w_hed": 0.25, "w_dfl": 0.20},
            rung_fidelity=9,
            score=1.0,
        )

    # 2) Carbon P1-2.2: `should_promote_asha` returns `False` while `len(bucket) < eta`!
    assert sug.should_promote_asha(0, 1, 10.0) is False
    assert sug.should_promote_asha(1, 1, 20.0) is False
    assert sug.should_promote_asha(2, 1, 30.0) is True

    # 3) Neon P1-03.2 + Carbon P1-4.1: All-zero scores AND extreme `±1e150..±1e200` finite scores
    #    fit HEBO under `-W error` with `0` overflow warnings and `0` Yeo-Johnson `ValueError`s!
    for _z_i in range(7):
        p_z = sug.suggest(rung_fidelity=1)
        sug.observe(p_z, rung_fidelity=1, score=0.0, score_var=0.0)
    p_after_zero = sug.suggest(rung_fidelity=1)
    assert math.isfinite(float(p_after_zero["lr"]))

    extreme_scores = (-1.5e200, -2.0e150, 0.0, 3.0e150, 1.2e200, -5.0e180, 8.0e195, 2.5e200)
    for sc_ext in extreme_scores:
        p_e = sug.suggest(rung_fidelity=9)
        sug.observe(p_e, rung_fidelity=9, score=sc_ext, score_var=1e190)
    p_after_ext = sug.suggest(rung_fidelity=9)
    assert 1e-4 <= float(p_after_ext["lr"]) <= 1e-2

    # 4) Neon P1-04.5 + Carbon P1-2.1: Multi-axis Stage-3 cliff probe catches a razor-thin needle
    #    cliff on `contraction_rho_max` even when `base_lr_adamw` is 100% flat!
    contract = _make_valid_mode_a_contract(n_sessions=240, assets_per_session=1, n_folds=6)
    ver_needle = V15HPOAndScalingVerifier(
        "F1",
        base_width=64,
        target_width=128,
        max_proxy_trials=12,
        n_transfer_finalists=1,
        r_min=1,
        r_max=3,
        asha_eta=3,
        seed=42,
    )
    prior_rho = float(ver_needle.prior_anchor_params()["contraction_rho_max"])
    good_rets = 0.006 + np.random.default_rng(811).normal(0.0, 0.004, size=200)
    bad_rets = -0.002 + np.random.default_rng(812).normal(0.0, 0.006, size=200)

    def _rho_needle_eval(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        rho_v = float(params["contraction_rho_max"])
        on_needle = abs(rho_v - prior_rho) < 0.004
        rets = good_rets if on_needle else bad_rets
        sc = 1.50 if on_needle else 0.10
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sc, sc, sc, sc),
            oos_session_returns=rets,
            oos_crpss=0.20 if on_needle else 0.01,
            oos_sharpe_lo=sc,
            oos_sharpe_hac_se=0.07,
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    res_needle = ver_needle.run_sealed_hpo_and_transfer(
        split_contract=contract,
        evaluate_fn=_rho_needle_eval,
    )
    assert res_needle["verdict"].approved is False
    assert res_needle["verdict"].verdict_code == "REJECTED_SENSITIVITY_CLIFF"
    assert res_needle["verdict"].max_cliff_relative_drop > 0.50

    # 5) Neon P2-03 + Carbon P1-2: Mismatched `rung_fidelity < r_max` from broken `evaluate_fn`
    #    raises clean `HPOTrialLedgerViolationError` instead of crashing on `finalists[0]`!
    ver_small = V15HPOAndScalingVerifier("F1", max_proxy_trials=4, r_min=1, r_max=3, seed=42)
    with pytest.raises(
        HPOTrialLedgerViolationError, match=r"(RUNG_FIDELITY_MISMATCH|zero full-rung)"
    ):
        ver_small.run_sealed_hpo_and_transfer(
            split_contract=contract,
            evaluate_fn=lambda p, _r, _w, _f: TrialOutcome(
                trial_id=0,
                stage="stage1_proxy",
                rung_fidelity=1,  # always < r_max=3!
                params=dict(p),
                oos_fold_scores=(0.5, 0.5),
                oos_session_returns=good_rets,
                oos_crpss=0.1,
                oos_sharpe_lo=0.5,
                oos_sharpe_hac_se=0.07,
                gross_exposure_mean=0.80,
                quantile_crossing_rate=0.0,
                p_ruin_oob_rate=0.0,
                fm8_bleed_max_abs=0.0,
                era_absent_leak_max_abs=0.0,
                nan_count=0,
            ),
        )


def test_final_patch_c_p1_stage_spoof_fidelity_peer_exclusion_and_p2_bounds_deepcopy() -> None:
    """[C-P1-1 Neon, C-P1-1/2 Carbon, C-P2-1 Neon/Carbon] Complete HPO gate & ledger hardening."""
    import copy
    from types import MappingProxyType

    contract = _make_valid_mode_a_contract(n_sessions=240, assets_per_session=1, n_folds=6)
    rng = np.random.default_rng(2026)
    rets_240 = 0.004 + rng.normal(0.0, 0.005, size=240)

    def _mk_outcome(
        *,
        trial_id: int = 0,
        stage: Any = "stage2_transfer",
        rung: int = 27,
        rets: np.ndarray = rets_240,
        params: dict[str, Any] | None = None,
    ) -> TrialOutcome:
        return TrialOutcome(
            trial_id=trial_id,
            stage=stage,
            rung_fidelity=rung,
            params=params or {"base_lr_adamw": 1e-3, "w_crps": 0.55, "w_hed": 0.25, "w_dfl": 0.20},
            oos_fold_scores=(0.8, 0.9, 0.85, 0.95),
            oos_session_returns=rets,
            oos_crpss=0.15,
            oos_sharpe_lo=0.9,
            oos_sharpe_hac_se=0.07,
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    # 1) [C-P1-1 Neon] Stage-1 / Stage-2 spoofed stage="canary_placebo" & rung mismatch fail closed!
    ver = V15HPOAndScalingVerifier(
        "F1", base_width=64, target_width=128, max_proxy_trials=4, r_min=1, r_max=3, seed=42
    )
    with pytest.raises(HPOTrialLedgerViolationError, match=r"STAGE_SPOOF_DETECTED"):
        ver.run_sealed_hpo_and_transfer(
            split_contract=contract,
            evaluate_fn=lambda p, r, _w, _f: _mk_outcome(
                stage="canary_placebo", rung=r, params=dict(p)
            ),
        )
    with pytest.raises(HPOTrialLedgerViolationError, match=r"STAGE_SPOOF_DETECTED"):
        ver.run_sealed_hpo_and_transfer(
            split_contract=contract,
            evaluate_fn=lambda p, r, w, _f: _mk_outcome(
                stage="stage1_proxy" if w == 64 else "canary_placebo", rung=r, params=dict(p)
            ),
        )
    with pytest.raises(HPOTrialLedgerViolationError, match=r"RUNG_FIDELITY_MISMATCH"):
        ver.run_sealed_hpo_and_transfer(
            split_contract=contract,
            evaluate_fn=lambda p, r, w, _f: _mk_outcome(
                stage="stage1_proxy" if w == 64 else "stage2_transfer",
                rung=r if w == 64 else 1,
                params=dict(p),
            ),
        )

    # 2) [C-P1-1 Carbon] Short-horizon / low-rung / stage1_proxy winner when stage2_transfer exists
    #    MUST raise HPOTrialLedgerViolationError (zero [:t_winner] peer truncation!).
    ldg_short_win = HPOTrialLedger()
    ldg_short_win.append(_mk_outcome(stage="stage1_proxy", rung=1, rets=rets_240[:95]))
    for _i in range(4):
        ldg_short_win.append(_mk_outcome(stage="stage2_transfer", rung=27, rets=rets_240))
    with pytest.raises(HPOTrialLedgerViolationError, match=r"INCOMPLETE_FIDELITY_WINNER"):
        evaluate_hpo_statistical_gate(ldg_short_win, winner_trial_id=0)

    ldg_s1_full_win = HPOTrialLedger()
    ldg_s1_full_win.append(_mk_outcome(stage="stage1_proxy", rung=27, rets=rets_240))
    ldg_s1_full_win.append(_mk_outcome(stage="stage2_transfer", rung=27, rets=rets_240))
    with pytest.raises(HPOTrialLedgerViolationError, match=r"INCOMPLETE_FIDELITY_WINNER"):
        evaluate_hpo_statistical_gate(ldg_s1_full_win, winner_trial_id=0)

    # 3) [C-P1-2 Carbon] +1-session length discrepancy on winner/twin vs stage2_transfer peers MUST
    #    raise HPOTrialLedgerViolationError (zero silent peer-dropping from CSCV/DSR!).
    rets_241 = np.concatenate((rets_240, np.asarray([0.005], dtype=np.float64)))
    ldg_len_skew = HPOTrialLedger()
    ldg_len_skew.append(_mk_outcome(stage="stage2_transfer", rung=27, rets=rets_241))
    ldg_len_skew.append(_mk_outcome(stage="stage2_transfer", rung=27, rets=rets_241 * 0.8))
    for _j in range(5):
        ldg_len_skew.append(_mk_outcome(stage="stage2_transfer", rung=27, rets=rets_240))
    with pytest.raises(
        HPOTrialLedgerViolationError, match=r"INCONSISTENT_FULL_FIDELITY_OOS_LENGTH"
    ):
        evaluate_hpo_statistical_gate(ldg_len_skew, winner_trial_id=0)

    # 4) [C-P2-1 Neon] Upper-bound <= 1.0 checks in V15HPOAndScalingVerifier.__init__ fail fast!
    for bad_kw in ({"dsr_min": 1.05}, {"holm_alpha": 1.05}, {"pbo_max": 1.05}):
        with pytest.raises(ValueError, match=r"must be <= 1\.0"):
            V15HPOAndScalingVerifier("F1", **bad_kw)

    # 5) [C-P2-1 Carbon] copy.deepcopy on HPOTrialLedger & TrialOutcome preserves immutability!
    ldg_cp = HPOTrialLedger()
    ldg_cp.append(_mk_outcome(stage="stage1_proxy", rung=3, rets=rets_240))
    ldg_cp.append(_mk_outcome(stage="stage2_transfer", rung=27, rets=rets_240))
    out_cp = copy.deepcopy(ldg_cp.entries[0])
    assert isinstance(out_cp.params, MappingProxyType)
    assert out_cp.oos_session_returns.flags.writeable is False
    assert not np.shares_memory(out_cp.oos_session_returns, ldg_cp.entries[0].oos_session_returns)

    cloned_ldg = copy.deepcopy(ldg_cp)
    assert cloned_ldg.chain_sha256 == ldg_cp.chain_sha256
    assert cloned_ldg.total_trials == ldg_cp.total_trials
    cloned_ldg.assert_intact(expected_min_trials=2)
    assert isinstance(cloned_ldg.entries[1].params, MappingProxyType)
    assert cloned_ldg.entries[1].oos_session_returns.flags.writeable is False
    cloned_ldg.append(_mk_outcome(stage="stage2_transfer", rung=27, rets=rets_240))
    assert cloned_ldg.total_trials == 3 and ldg_cp.total_trials == 2


def test_exp_v3_bug05b_asha_per_wave_min_rmax_keep_pruning_efficiency() -> None:
    """[EXP-V3-BUG-05b] ASHA divides min_rmax_keep across waves (no 8/12 over-retention)."""
    contract = _make_valid_mode_a_contract(n_sessions=240, assets_per_session=1, n_folds=6)
    rng = np.random.default_rng(3007)
    base_rets = 0.001 + rng.normal(0.0, 0.01, size=200)

    def _eval_counter(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        sc = float(math.log10(float(params["base_lr_adamw"]))) + 0.05 * float(rung)
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sc, sc, sc, sc),
            oos_session_returns=base_rets,
            oos_crpss=0.05,
            oos_sharpe_lo=sc,
            oos_sharpe_hac_se=0.07,
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    # 2-rung budget (r_min=1, r_max=3, eta=3, max_proxy=12, finalists=3):
    # Must promote 4/12 (33.3%, 24 rung-units) instead of 8/12 (66.7%, 36 rung-units)!
    ver_2r = V15HPOAndScalingVerifier(
        "F1",
        base_width=64,
        target_width=128,
        max_proxy_trials=12,
        n_transfer_finalists=3,
        r_min=1,
        r_max=3,
        asha_eta=3,
        seed=42,
    )
    res_2r = ver_2r.run_sealed_hpo_and_transfer(split_contract=contract, evaluate_fn=_eval_counter)
    s1_entries = [e for e in res_2r["ledger"].entries if e.stage == "stage1_proxy"]
    full_rung_2r = [e for e in s1_entries if e.rung_fidelity == 3]
    rung_units_2r = sum(int(e.rung_fidelity) for e in s1_entries)
    assert len(full_rung_2r) == 4, f"Expected 4/12 full-rung trials, got {len(full_rung_2r)}/12"
    assert rung_units_2r <= 24, f"Expected <= 24 rung-units, got {rung_units_2r}"

    # 3-rung budget (r_min=1, r_max=9, eta=3, max_proxy=12, finalists=2):
    # Must prune across ALL rungs (4/12 full-rung trials, <= 60 rung-units vs 120 before)!
    ver_3r = V15HPOAndScalingVerifier(
        "F1",
        base_width=64,
        target_width=128,
        max_proxy_trials=12,
        n_transfer_finalists=2,
        r_min=1,
        r_max=9,
        asha_eta=3,
        seed=42,
    )
    res_3r = ver_3r.run_sealed_hpo_and_transfer(split_contract=contract, evaluate_fn=_eval_counter)
    s1_3r = [e for e in res_3r["ledger"].entries if e.stage == "stage1_proxy"]
    full_rung_3r = [e for e in s1_3r if e.rung_fidelity == 9]
    rung_units_3r = sum(int(e.rung_fidelity) for e in s1_3r)
    assert 2 <= len(full_rung_3r) <= 4, f"Expected 2..4 full-rung trials, got {len(full_rung_3r)}"
    assert rung_units_3r <= 60, f"Expected <= 60 rung-units across 3 rungs, got {rung_units_3r}"


def test_pass2_asha_multi_rung_pruning_past_rung2_k12_k24_k48() -> None:
    """[Pass-2 P1-2] Multi-rung ASHA keeps pruning past Rung 2 for K=12/24/48."""
    contract = _make_valid_mode_a_contract(n_sessions=240, assets_per_session=1, n_folds=6)
    rng = np.random.default_rng(3016)
    base_rets = 0.001 + rng.normal(0.0, 0.01, size=200)

    def _eval_counter(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        sc = float(math.log10(float(params["base_lr_adamw"]))) + 0.05 * float(rung)
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sc, sc, sc, sc),
            oos_session_returns=base_rets,
            oos_crpss=0.05,
            oos_sharpe_lo=sc,
            oos_sharpe_hac_se=0.07,
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    # 1) K=24, eta=3, r=[1,3,9,27], n_fin=3 -> {1:24, 3:8, 9:4, 27:4} (192 units, NOT 336!)
    ver_24 = V15HPOAndScalingVerifier(
        "F1",
        base_width=64,
        target_width=128,
        max_proxy_trials=24,
        n_transfer_finalists=3,
        r_min=1,
        r_max=27,
        asha_eta=3,
        seed=42,
    )
    res_24 = ver_24.run_sealed_hpo_and_transfer(split_contract=contract, evaluate_fn=_eval_counter)
    s1_24 = [e for e in res_24["ledger"].entries if e.stage == "stage1_proxy"]
    by_rung_24 = {r: sum(1 for e in s1_24 if e.rung_fidelity == r) for r in (1, 3, 9, 27)}
    units_24 = sum(int(e.rung_fidelity) for e in s1_24)
    assert by_rung_24 == {1: 24, 3: 8, 9: 4, 27: 4}, f"Unexpected K=24 ASHA counts: {by_rung_24}"
    assert units_24 == 192, f"Expected 192 rung-units for K=24, got {units_24}"

    # 2) K=48, eta=3, r=[1,3,9,27], n_fin=3 -> {1:48, 3:16, 9:6, 27:4} (prunes every rung!)
    ver_48 = V15HPOAndScalingVerifier(
        "F1",
        base_width=64,
        target_width=128,
        max_proxy_trials=48,
        n_transfer_finalists=3,
        r_min=1,
        r_max=27,
        asha_eta=3,
        seed=42,
    )
    res_48 = ver_48.run_sealed_hpo_and_transfer(split_contract=contract, evaluate_fn=_eval_counter)
    s1_48 = [e for e in res_48["ledger"].entries if e.stage == "stage1_proxy"]
    by_rung_48 = {r: sum(1 for e in s1_48 if e.rung_fidelity == r) for r in (1, 3, 9, 27)}
    assert by_rung_48 == {1: 48, 3: 16, 9: 6, 27: 4}, f"Unexpected K=48 ASHA counts: {by_rung_48}"

    # 3) K=12, eta=2, r=[1,2,4,8,9], n_fin=3 -> {1:12, 2:6, 4:4, 8:4, 9:4} (NOT 6/12 stalled!)
    ver_12 = V15HPOAndScalingVerifier(
        "F1",
        base_width=64,
        target_width=128,
        max_proxy_trials=12,
        n_transfer_finalists=3,
        r_min=1,
        r_max=9,
        asha_eta=2,
        seed=42,
    )
    res_12 = ver_12.run_sealed_hpo_and_transfer(split_contract=contract, evaluate_fn=_eval_counter)
    s1_12 = [e for e in res_12["ledger"].entries if e.stage == "stage1_proxy"]
    by_rung_12 = {r: sum(1 for e in s1_12 if e.rung_fidelity == r) for r in (1, 2, 4, 8, 9)}
    assert by_rung_12[9] == 4, f"Expected 4/12 full-rung trials for K=12 eta=2, got {by_rung_12}"
    assert by_rung_12[4] < by_rung_12[2], f"ASHA stalled at rung 4: {by_rung_12}"


def test_exp_20ep_bug06_grace_min_rung_rank_reversal_and_verified_hpo_presets() -> None:
    """[EXP-20EP-BUG-06] Cosine-warmup ASHA grace_min_rung + verified F1..F5 muP presets."""
    from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
        get_v15_verified_hpo_presets,
        transfer_v15_preset_to_width,
    )

    # 1) grace_min_rung prevents sub-warmup pruning & builds cosine-warmup-safe rung ladder
    space = build_v15_family_search_space("F5")
    sug = HEBOPriorBandASHASuggester(
        space, r_min=1, r_max=20, eta=2, grace_min_rung=7, total_budget_trials=16, seed=42
    )
    assert sug.rungs == (7, 14, 20), f"Expected grace ladder (7, 14, 20), got {sug.rungs}"
    assert sug.grace_min_rung == 7
    # Below grace_min_rung, ASHA NEVER prunes even the lowest score!
    for tid, sc in enumerate((10.0, 9.0, 8.0, -5.0)):
        assert sug.should_promote_asha(tid, rung_fidelity=3, score=sc) is True

    with pytest.raises(ValueError, match="grace_min_rung must be <= r_max"):
        HEBOPriorBandASHASuggester(space, r_min=1, r_max=9, grace_min_rung=10)
    with pytest.raises(ValueError, match="grace_min_rung must be >= 1"):
        HEBOPriorBandASHASuggester(space, r_min=1, r_max=9, grace_min_rung=0)

    # 2) Rank-reversal benchmark: aggressive LR wins at rung<=3, crashes by rung=20;
    #    conservative LR lags at rung=3 and wins at rung=20. grace_min_rung=7 avoids trap!
    contract = _make_valid_mode_a_contract(n_sessions=240, assets_per_session=1, n_folds=6)
    rng = np.random.default_rng(2006)
    base_rets = 0.002 + rng.normal(0.0, 0.01, size=200)

    def _eval_rank_reversal(
        params: Any, rung: int, width: int, folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> TrialOutcome:
        del folds
        lr = float(params["base_lr_adamw"])
        log_lr = math.log10(lr)
        if rung <= 3:
            sc = 1.5 + 2.0 * (log_lr - math.log10(8e-4))
        else:
            sc = 2.0 - 4.0 * ((log_lr - math.log10(6e-4)) ** 2)
        return TrialOutcome(
            trial_id=0,
            stage="stage1_proxy" if width == 64 else "stage2_transfer",
            rung_fidelity=rung,
            params=dict(params),
            oos_fold_scores=(sc, sc, sc, sc),
            oos_session_returns=base_rets * (1.0 + 0.1 * max(sc, 0.0)),
            oos_crpss=0.05,
            oos_sharpe_lo=sc,
            oos_sharpe_hac_se=0.07,
            gross_exposure_mean=0.80,
            quantile_crossing_rate=0.0,
            p_ruin_oob_rate=0.0,
            fm8_bleed_max_abs=0.0,
            era_absent_leak_max_abs=0.0,
            nan_count=0,
        )

    ver_grace = V15HPOAndScalingVerifier(
        "F5",
        base_width=64,
        target_width=256,
        max_proxy_trials=12,
        n_transfer_finalists=2,
        r_min=1,
        r_max=20,
        asha_eta=2,
        grace_min_rung=7,
        seed=42,
    )
    res_g = ver_grace.run_sealed_hpo_and_transfer(
        split_contract=contract, evaluate_fn=_eval_rank_reversal
    )
    s1_rungs = {int(e.rung_fidelity) for e in res_g["ledger"].entries if e.stage == "stage1_proxy"}
    assert min(s1_rungs) >= 7, f"Expected all Stage-1 rungs >= 7, got {sorted(s1_rungs)}"
    best_lr = float(res_g["candidate_proxy_params"]["base_lr_adamw"])
    assert 2e-4 <= best_lr <= 1.2e-3, f"grace_min_rung failed to avoid high-LR trap: lr={best_lr}"

    # 3) Verified per-family F1..F5 presets + exact d_base=64 -> d_target transfer helper
    presets_64 = get_v15_verified_hpo_presets()
    assert tuple(sorted(presets_64.keys())) == CANONICAL_FIVE_FAMILIES
    presets_512 = get_v15_verified_hpo_presets(target_width=512, target_depth=4)
    for fam in CANONICAL_FIVE_FAMILIES:
        entry64 = presets_64[fam]
        entry512 = presets_512[fam]
        assert entry64["family_id"] == fam
        assert len(entry64["preset_sha256"]) == 64
        assert entry64["recommended_asha_schedule"]["grace_min_rung"] >= 6
        fam_space = build_v15_family_search_space(fam)
        sug_f = HEBOPriorBandASHASuggester(fam_space, r_min=7, r_max=20, eta=2, seed=7)
        u_vec = sug_f.encode_params_to_unit(entry64["proxy_params"])
        assert bool(np.all((u_vec >= 0.0) & (u_vec <= 1.0)))
        pp = entry64["proxy_params"]
        assert abs(pp["w_crps"] + pp["w_hed"] + pp["w_dfl"] - 1.0) <= 1e-12
        assert pp["w_crps"] >= 0.35 and pp["w_hed"] >= 0.05 and pp["w_dfl"] >= 0.05
        tr_helper = transfer_v15_preset_to_width(fam, target_width=512, target_depth=4)
        assert tr_helper.transfer_sha256 == entry512["transferred"].transfer_sha256
        tr_same_d = transfer_v15_preset_to_width(fam, target_width=512, target_depth=2)
        lr_64 = float(entry64["transferred"].adamw_hidden_lr)
        lr_512 = float(tr_same_d.adamw_hidden_lr)
        assert abs((lr_512 / lr_64) - (64.0 / 512.0)) <= 1e-12
        # Complete(d)P depth scaling: L=4 vs L=2 reduces residual_branch_scale by (4/2)^(-alpha)
        assert float(tr_helper.residual_branch_scale) < float(tr_same_d.residual_branch_scale)

    # 4) [Audit #3051 P2-2] Empty families sequence must fail closed with ValueError
    with pytest.raises(ValueError, match="families must not be empty"):
        get_v15_verified_hpo_presets(families=[])

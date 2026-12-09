"""Commit 4 Unit F (`#2513`): Self-Supervised Pre-Training & Multi-Dataset Curriculum Tests.

CPU-only, pure IEEE-754 ``FP32`` / upward ``FP64`` property-based verification suite proving:
  1. Exact ``0.000e+00`` ``FM-8`` cross-market bleed (Crypto ``+1e6`` & ``NaN`` isolation).
  2. Exact ``0.000e+00`` ``EraTag.ERA_ABSENT (-1)`` zero-loss & zero-grad invariance + LIVE
     nonzero ``EraTag.STALE_PIT (0)`` and ``EraTag.FRESH (+1)`` parity.
  3. Exact ``0.000e+00`` strict temporal causality & Mode A ``< 2024-01-01T00:00:00Z`` hard seal.
  4. ``F2`` unitary ``SO(2)`` phase invariance (``|z| == 1``, zero midpoint collapse at
     ``Delta_theta = pi``, finite nonzero escape gradient, exact analytical gradient).
  5. ``F5`` ``B1`` teacher distillation maturity firewall (``teacher_matured_ts_ns < decision``)
     and strictly monotonic 19-quantile ``CRPS``/pinball calibration.
  6. All 9 PyTorch ``2.14.0+cu130`` ``fp32_precision`` knobs (no ``hasattr`` on ``ContextProp``,
     no unconditional ``mkldnn.allow_tf32=False`` write, clean-boot safe), backward autograd
     guard, ``bf16``/``fp16``/``fp8``/``complex*`` rejection, ``enabled=False => 0.000e+00``,
     and Single-Zero ``W_out=0`` init with live Step-0 gradients.
  7. End-to-end deterministic convergence across ALL 5 families ``F1..F5`` with monotonic SSL
     physics loss reduction and ``effective_rank > 1.0``.
  8. Purged & embargoed ``MultiEraCurriculumSampler`` zero-overlap proof, 3-phase WSD curriculum,
     strictly past-only causal volatility balancing, ``build_wsd_lr_multiplier`` exact bounds &
     monotonicity, ``snr_r2_ceiling_check``, and strict container/type rejection.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import enum
import math
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_19Q_TAUS,
    CANONICAL_19Q_WEIGHTS,
    NS_PER_DAY,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_PRE_1926_TS_NS,
    EARLIEST_VALID_TS_NS,
    INT64_MIN,
    PADDING_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    SealViolationError,
)
from mars_titan.v15.tier_b.market_physics_jepa import vicreg_anticollapse_loss_fp64
from mars_titan.v15.tier_b.pretrain_world_model_curriculum import (
    CANONICAL_FIVE_FAMILIES,
    DATASET_WORLD_1926,
    DATASET_WORLD_2000,
    ENCYCLOPEDIA_OVERLAY_STREAM,
    ERA_BOUNDARY_TS_NS,
    FAMILY_PRETRAIN_RECIPES,
    FP32_PRECISION_KNOB_NAMES,
    HIGH_SNR_OBSERVABLE_NAMES,
    ILLEGAL_FM8_CHIMERA_IDS,
    INACTIVE_FM8_PARTITION_ID,
    LEGAL_FM8_PARTITION_IDS,
    NUM_HIGH_SNR_OBSERVABLES,
    CausalLatentJEPAPredictor,
    CurriculumPhase,
    CurriculumSessionStream,
    HighSNRObservablePhysicsHead,
    HomoscedasticUncertaintyBalancer,
    MAEFinReconstructor,
    MultiEraCurriculumConfig,
    MultiEraCurriculumSampler,
    PretrainWorldModelBatch,
    PretrainWorldModelConfig,
    PretrainWorldModelEngine,
    StrictIEEEFP32AutogradGuard,
    _Monotonic19QHead,
    _ProjectSO2UnitPairsFn,
    _SO2GeodesicCosLossFn,
    apply_f1_era_boundary_memory_reset,
    assert_strict_ieee_fp32_runtime,
    b1_oof_residual_distillation_loss_fp64,
    build_causal_block_feature_mask,
    build_wsd_lr_multiplier,
    compute_effective_rank_fp64,
    contractive_spectral_penalty_fp64,
    detect_era_boundary_resets,
    enforce_strict_ieee_fp32,
    get_agc_excluded_param_ids,
    get_family_pretrain_recipe,
    guarded_backward,
    loo_mc_jepa_factor_loss_fp64,
    project_so2_unit_pairs_fp64,
    quantile_crps_pinball_loss_fp64,
    resolve_pretrain_dataset_world,
    router_entropy_kl_loss_fp64,
    snr_r2_ceiling_check,
    so2_geodesic_angular_loss_fp64,
    so2_geodesic_ema_update_fp64,
    so2_geodesic_midpoint_fp64,
    validate_canonical_family_id,
    validate_era_tags_i8,
    validate_fm8_partition_ids_i64,
    validate_mode_a_timestamps_i64,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    MODERN_2000_START_TS_NS,
    UnifiedDatasetId,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    REPO_ROOT / "src" / "mars_titan" / "v15" / "tier_b" / "pretrain_world_model_curriculum.py"
)

_TS_2018_01_02_NS: int = 1_514_851_200_000_000_000
_TS_2020_06_01_NS: int = 1_590_969_600_000_000_000
_TS_1960_01_04_NS: int = -315_360_000_000_000_000
_TS_1900_01_01_NS: int = -2_208_988_800_000_000_000


class _ForeignIntEnum(enum.IntEnum):
    FAKE_US = 17
    FAKE_MODE_B = 1


class _StrSubclass(str):
    pass


@contextlib.contextmanager
def _restore_fp32_runtime() -> Iterator[None]:
    """Always restore strict IEEE FP32 state after tests that mutate backend knobs."""
    orig_dtype = torch.get_default_dtype()
    try:
        enforce_strict_ieee_fp32()
        yield
    finally:
        torch.set_default_dtype(orig_dtype)
        enforce_strict_ieee_fp32()


def _make_mixed_market_batch(
    *,
    n_us: int = 6,
    n_cn: int = 4,
    n_crypto: int = 4,
    input_dim: int = 8,
    num_horizons: int = 3,
    seed: int = 101,
    requires_grad_ctx: bool = False,
    with_f5_fields: bool = True,
    step: int = 0,
    include_era_absent: bool = True,
    include_stale_pit: bool = True,
) -> PretrainWorldModelBatch:
    """Build a deterministic Mode A multi-market batch with FM-8 partitions (17, 35, 52)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_total = n_us + n_cn + n_crypto
    ctx = torch.randn((n_total, input_dim), generator=gen, dtype=torch.float32) * 0.8
    # Construct correlated high-SNR target features so JEPA has genuine predictable physics.
    mix = torch.randn((input_dim, input_dim), generator=gen, dtype=torch.float32) * 0.35
    tgt = torch.tanh(ctx @ mix) + 0.10 * torch.randn(
        (n_total, input_dim), generator=gen, dtype=torch.float32
    )

    pids_list = [17] * n_us + [35] * n_cn + [52] * n_crypto
    pids = torch.tensor(pids_list, dtype=torch.int64)

    # Group pairs of rows onto shared timestamps so F3 LOO MC-JEPA has N_g >= 2 per session.
    ctx_ts_list: list[int] = []
    for k in range(n_us):
        ctx_ts_list.append(_TS_2018_01_02_NS + (k // 3) * NS_PER_DAY)
    for k in range(n_cn):
        ctx_ts_list.append(_TS_2018_01_02_NS + (k // 2) * NS_PER_DAY)
    for k in range(n_crypto):
        ctx_ts_list.append(_TS_2018_01_02_NS + (k // 2) * NS_PER_DAY)
    ctx_ts = torch.tensor(ctx_ts_list, dtype=torch.int64)
    tgt_ts = ctx_ts + NS_PER_DAY
    obs_ts = ctx_ts + NS_PER_DAY
    batch_max_ts = int(tgt_ts.max().item())

    ctx_era = torch.full((n_total, input_dim), int(EraTag.FRESH), dtype=torch.int8)
    if include_stale_pit and input_dim >= 4:
        ctx_era[:, 1] = int(EraTag.STALE_PIT)
    if include_era_absent and input_dim >= 4 and n_us >= 2:
        ctx_era[0, -1] = int(EraTag.ERA_ABSENT)
        ctx_era[n_us - 1, -2] = int(EraTag.ERA_ABSENT)

    obs_w = torch.randn((input_dim, NUM_HIGH_SNR_OBSERVABLES), generator=gen, dtype=torch.float32)
    obs_targets = torch.tanh((ctx * (ctx_era >= 0).to(torch.float32)) @ (obs_w * 0.4))
    obs_era = torch.full((n_total, NUM_HIGH_SNR_OBSERVABLES), int(EraTag.FRESH), dtype=torch.int8)
    if include_stale_pit:
        obs_era[:, 2] = int(EraTag.STALE_PIT)
    if include_era_absent and n_us >= 2:
        obs_era[0, 4] = int(EraTag.ERA_ABSENT)

    f5_q_tgt = None
    f5_q_era = None
    b1_pred = None
    b1_mat_ts = None
    b1_era = None
    if with_f5_fields:
        qw = torch.randn((input_dim, num_horizons), generator=gen, dtype=torch.float32) * 0.35
        clean_ctx = ctx * (ctx_era >= 0).to(torch.float32)
        f5_q_tgt = torch.tanh(clean_ctx @ qw)
        f5_q_era = torch.full((n_total, num_horizons), int(EraTag.FRESH), dtype=torch.int8)
        if include_stale_pit and num_horizons >= 2:
            f5_q_era[:, 1] = int(EraTag.STALE_PIT)
        if include_era_absent and num_horizons >= 3:
            f5_q_era[0, 2] = int(EraTag.ERA_ABSENT)
        b1_pred = 0.5 * f5_q_tgt + 0.05 * torch.randn(
            (n_total, num_horizons), generator=gen, dtype=torch.float32
        )
        b1_mat_ts = ctx_ts - NS_PER_DAY  # Strictly matured < decision_ts_ns!
        b1_era = f5_q_era.clone()

    if requires_grad_ctx:
        ctx = ctx.clone().detach().requires_grad_(True)

    return PretrainWorldModelBatch(
        context_features=ctx,
        target_features=tgt,
        fm8_partition_ids=pids,
        context_ts_ns=ctx_ts,
        target_ts_ns=tgt_ts,
        context_era_tags=ctx_era,
        target_era_tags=ctx_era.clone(),
        observable_targets=obs_targets,
        observable_era_tags=obs_era,
        target_obs_ts_ns=obs_ts,
        batch_max_train_ts_ns=batch_max_ts,
        horizon_slot=0,
        f5_quantile_targets=f5_q_tgt,
        f5_quantile_era_tags=f5_q_era,
        b1_teacher_oof_pred=b1_pred,
        b1_teacher_matured_ts_ns=b1_mat_ts,
        b1_teacher_era_tags=b1_era,
        step=step,
    )


def _get_backend_node_by_name(name: str) -> object:
    """Resolve one of the 9 canonical PyTorch backend knob owners by dotted path."""
    parts = name.split(".")
    obj: object = torch
    for part in parts[1:]:
        obj = getattr(obj, part)
    return obj


# ---------------------------------------------------------------------------
# 1. Pure IEEE FP32 (#1934), 9 PyTorch 2.14.0+cu130 Knobs & AST Hygiene
# ---------------------------------------------------------------------------


def test_clean_boot_subprocess_import_and_zero_warnings() -> None:
    """Import never mutates PyTorch state; strict 'ieee' fails closed until enforce() is called."""
    code_clean = (
        "import sys, torch\n"
        "sys.path.insert(0, 'src')\n"
        "before = (\n"
        "    torch.backends.cudnn.allow_tf32,\n"
        "    torch.backends.fp32_precision,\n"
        "    torch.backends.cudnn.conv.fp32_precision,\n"
        "    torch.backends.cudnn.rnn.fp32_precision,\n"
        ")\n"
        "from mars_titan.v15.tier_b.pretrain_world_model_curriculum import (\n"
        "    assert_strict_ieee_fp32_runtime,\n"
        "    enforce_strict_ieee_fp32,\n"
        ")\n"
        "after = (\n"
        "    torch.backends.cudnn.allow_tf32,\n"
        "    torch.backends.fp32_precision,\n"
        "    torch.backends.cudnn.conv.fp32_precision,\n"
        "    torch.backends.cudnn.rnn.fp32_precision,\n"
        ")\n"
        "assert before == after, f'Import mutated backend state: {before} -> {after}'\n"
        "try:\n"
        "    assert_strict_ieee_fp32_runtime()\n"
        "except RuntimeError as exc:\n"
        "    if 'V15 #1934' not in str(exc):\n"
        "        raise SystemExit(3)\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "enforce_strict_ieee_fp32()\n"
        "assert_strict_ieee_fp32_runtime()\n"
    )
    res_clean = subprocess.run(
        [sys.executable, "-W", "error", "-c", code_clean],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_clean.returncode == 0, f"Clean-boot import check failed: {res_clean.stderr}"

    # Verify explicit pre-import mkldnn TF32 mutation is NOT silently wiped at import time.
    code_dirty = (
        "import sys, torch\n"
        "sys.path.insert(0, 'src')\n"
        "torch.backends.mkldnn.matmul.fp32_precision = 'tf32'\n"
        "from mars_titan.v15.tier_b.pretrain_world_model_curriculum import "
        "assert_strict_ieee_fp32_runtime\n"
        "try:\n"
        "    assert_strict_ieee_fp32_runtime()\n"
        "except RuntimeError as exc:\n"
        "    if 'V15 #1934' not in str(exc):\n"
        "        raise SystemExit(3)\n"
        "else:\n"
        "    raise SystemExit(2)\n"
    )
    res_dirty = subprocess.run(
        [sys.executable, "-W", "error", "-c", code_dirty],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_dirty.returncode == 0, f"Pre-import TF32 mutation was masked: {res_dirty.stderr}"

    # CARBON-C4F-P0-2: explicit pre-import cudnn.allow_tf32=True after locking 'ieee' fails closed.
    code_hostile_cudnn = (
        "import sys, torch\n"
        "sys.path.insert(0, 'src')\n"
        "for b in (\n"
        "    torch.backends,\n"
        "    torch.backends.cuda.matmul,\n"
        "    torch.backends.cudnn,\n"
        "    torch.backends.cudnn.conv,\n"
        "    torch.backends.cudnn.rnn,\n"
        "    torch.backends.mkldnn,\n"
        "    torch.backends.mkldnn.matmul,\n"
        "    torch.backends.mkldnn.conv,\n"
        "    torch.backends.mkldnn.rnn,\n"
        "):\n"
        "    b.fp32_precision = 'ieee'\n"
        "torch.set_float32_matmul_precision('highest')\n"
        "torch.backends.cudnn.allow_tf32 = True\n"
        "from mars_titan.v15.tier_b.pretrain_world_model_curriculum import "
        "assert_strict_ieee_fp32_runtime\n"
        "assert torch.backends.cudnn.allow_tf32 is True, 'Import wiped cudnn.allow_tf32'\n"
        "try:\n"
        "    assert_strict_ieee_fp32_runtime()\n"
        "except RuntimeError as exc:\n"
        "    if 'V15 #1934' not in str(exc):\n"
        "        raise SystemExit(3)\n"
        "else:\n"
        "    raise SystemExit(2)\n"
    )
    res_cudnn = subprocess.run(
        [sys.executable, "-W", "error", "-c", code_hostile_cudnn],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_cudnn.returncode == 0, (
        f"Hostile pre-import cudnn.allow_tf32=True was masked: {res_cudnn.stderr}"
    )


def test_all_9_fp32_precision_knobs_detected_and_recovered() -> None:
    """Every single one of the 9 PyTorch 2.14 fp32_precision knobs rejects 'tf32' and 'none'."""
    assert len(FP32_PRECISION_KNOB_NAMES) == 9, (
        f"Expected exactly 9 fp32_precision knobs, got {len(FP32_PRECISION_KNOB_NAMES)}"
    )
    with _restore_fp32_runtime():
        none_checked: set[str] = set()
        for knob_name in FP32_PRECISION_KNOB_NAMES:
            enforce_strict_ieee_fp32()
            node = _get_backend_node_by_name(knob_name)
            node.fp32_precision = "tf32"  # type: ignore[attr-defined]
            with pytest.raises(RuntimeError, match="V15 #1934"):
                assert_strict_ieee_fp32_runtime()
            enforce_strict_ieee_fp32()
            assert node.fp32_precision == "ieee", (  # type: ignore[attr-defined]
                f"{knob_name} did not recover to literal 'ieee' from 'tf32'"
            )
            assert_strict_ieee_fp32_runtime()

            # In PyTorch 2.14, setting a child knob to 'none' inherits parent 'ieee', while
            # parent roots ('torch.backends', 'torch.backends.mkldnn') read back 'none'.
            node.fp32_precision = "none"  # type: ignore[attr-defined]
            if node.fp32_precision == "none":  # type: ignore[attr-defined]
                none_checked.add(knob_name)
                with pytest.raises(RuntimeError, match="V15 #1934"):
                    assert_strict_ieee_fp32_runtime()
            enforce_strict_ieee_fp32()
            assert node.fp32_precision == "ieee", (  # type: ignore[attr-defined]
                f"{knob_name} did not recover to literal 'ieee' from 'none'"
            )
            assert_strict_ieee_fp32_runtime()
        assert {"torch.backends", "torch.backends.mkldnn"}.issubset(none_checked), (
            f"Expected root knobs to reject 'none', only checked: {sorted(none_checked)}"
        )

        # Legacy matmul precision + allow_tf32 + default_dtype checks.
        for bad_mm in ("high", "medium"):
            torch.set_float32_matmul_precision(bad_mm)
            with pytest.raises(RuntimeError, match="V15 #1934"):
                assert_strict_ieee_fp32_runtime()
            enforce_strict_ieee_fp32()

        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime()
        enforce_strict_ieee_fp32()

        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime()
        enforce_strict_ieee_fp32()

        for bad_dt in (torch.bfloat16, torch.float16):
            torch.set_default_dtype(bad_dt)
            with pytest.raises(RuntimeError, match="V15 #1934"):
                assert_strict_ieee_fp32_runtime()
            enforce_strict_ieee_fp32()


def test_source_has_no_hasattr_no_bare_assert_no_sub_fp32_and_no_stubs() -> None:
    """AST hygiene gate on the implementation file."""
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(MODULE_PATH))
    forbidden_calls = {"hasattr"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            raise AssertionError(f"Found bare assert at line {node.lineno} in production module")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_calls, (
                f"Forbidden call {node.func.id}() at line {node.lineno}"
            )
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            if isinstance(node.exc.func, ast.Name):
                assert node.exc.func.id != "NotImplementedError", (
                    f"Stub NotImplementedError at line {node.lineno}"
                )
        if isinstance(node, ast.Attribute):
            assert node.attr not in {
                "bfloat16",
                "float16",
                "half",
                "float8_e4m3fn",
                "float8_e5m2",
                "complex64",
                "complex128",
                "autocast",
            }, f"Forbidden sub-FP32/complex/autocast attribute .{node.attr} at line {node.lineno}"


def test_autocast_bf16_rejected_in_forward_and_backward() -> None:
    """Active bf16 autocast is rejected both during forward and during `.backward()`."""
    with _restore_fp32_runtime():
        cfg = PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8, num_horizons=3)
        engine = PretrainWorldModelEngine(cfg)
        batch = _make_mixed_market_batch(input_dim=8, num_horizons=3)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                engine(batch)

        out = engine(batch)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                out.total_loss.backward()

        # Also verify sub-FP32 grad_output rejected inside backward guard.
        out2 = engine(batch)
        with pytest.raises(TypeError, match="V15 #1934"):
            guarded_backward(
                out2.total_loss,
                torch.tensor(1.0, dtype=torch.bfloat16),
                module=engine,
            )

        # Also verify mutated nn.Parameter dtype caught inside backward guard.
        out3 = engine(batch)
        first_param = next(engine.parameters())
        orig_data = first_param.data.clone()
        try:
            first_param.data = orig_data.to(dtype=torch.bfloat16)
            with pytest.raises(TypeError, match="V15 #1934.*nn.Parameter"):
                out3.total_loss.backward()
        finally:
            first_param.data = orig_data


def test_sub_fp32_and_complex_inputs_rejected() -> None:
    """Reject bf16, fp16, fp8 (if present), and complex64/128 tensors, arrays, and scalars."""
    with _restore_fp32_runtime():
        bad_torch_dtypes: list[torch.dtype] = [
            torch.bfloat16,
            torch.float16,
            torch.complex64,
            torch.complex128,
        ]
        for attr in (
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e5m2",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
            "float4_e2m1fn_x2",
        ):
            maybe_dt = getattr(torch, attr, None)
            if isinstance(maybe_dt, torch.dtype):
                bad_torch_dtypes.append(maybe_dt)
        for dt in bad_torch_dtypes:
            bad_t = torch.empty((2, 4), dtype=dt)
            with pytest.raises(TypeError, match="V15 #1934"):
                assert_strict_ieee_fp32_runtime(bad_t, require_float=False)

        for np_dt in (np.float16, np.complex64, np.complex128):
            bad_arr = np.zeros((2, 4), dtype=np_dt)
            with pytest.raises(TypeError, match="V15 #1934"):
                assert_strict_ieee_fp32_runtime(bad_arr)

        with pytest.raises(TypeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime(complex(1.0, 2.0))


def test_all_nn_parameters_strictly_fp32_and_rng_isolated() -> None:
    """All parameters across F1..F5 are strictly float32 and init does not mutate global RNG."""
    with _restore_fp32_runtime():
        torch.manual_seed(777)
        np.random.seed(777)
        t_state_before = torch.get_rng_state().clone()
        np_state_before = np.random.get_state()

        for fam in CANONICAL_FIVE_FAMILIES:
            cfg = PretrainWorldModelConfig(
                family_id=fam, input_dim=8, latent_dim=8, num_horizons=3, seed=42
            )
            engine = PretrainWorldModelEngine(cfg)
            params = list(engine.named_parameters())
            assert len(params) > 0, f"Family {fam} unexpectedly has 0 parameters"
            for pname, p in params:
                assert p.dtype == torch.float32, f"{fam}.{pname} has dtype {p.dtype} != float32"
                assert bool(torch.isfinite(p).all().item()), f"{fam}.{pname} is non-finite"

        t_state_after = torch.get_rng_state()
        np_state_after = np.random.get_state()
        assert torch.equal(t_state_before, t_state_after), "Global torch RNG state was mutated"
        assert np.array_equal(np_state_before[1], np_state_after[1]), (
            "Global numpy RNG state was mutated"
        )


def test_enabled_false_exact_zero_bypass_and_zero_grad() -> None:
    """`enabled=False` produces exact `0.000e+00` loss, residual, latents, and zero grads."""
    with _restore_fp32_runtime():
        with pytest.raises(TypeError, match="strict bool"):
            PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8, enabled=0)  # type: ignore[arg-type]

        batch = _make_mixed_market_batch(input_dim=8, num_horizons=3, requires_grad_ctx=True)
        for fam in CANONICAL_FIVE_FAMILIES:
            cfg = PretrainWorldModelConfig(
                family_id=fam, input_dim=8, latent_dim=8, num_horizons=3, enabled=False
            )
            engine = PretrainWorldModelEngine(cfg)
            out = engine(batch)
            assert out.enabled is False, f"{fam} output.enabled should be False"
            assert float(out.total_loss.item()) == 0.0, f"{fam} total_loss must be exact 0.0"
            assert out.raw_total_loss_fp64 == 0.0, f"{fam} raw_total_loss_fp64 must be exact 0.0"
            assert float(out.context_latents.abs().max().item()) == 0.0, (
                f"{fam} context_latents must be exact 0.0"
            )
            assert float(out.auxiliary_residual.abs().max().item()) == 0.0, (
                f"{fam} auxiliary_residual must be exact 0.0"
            )
            assert all(float(v.item()) == 0.0 for v in out.per_partition_losses.values()), (
                f"{fam} per_partition_losses must be exact 0.0"
            )
            assert out.total_loss.dtype == torch.float32, f"{fam} total_loss must be float32"
            for p in engine.parameters():
                assert p.grad is None, f"{fam} parameter should have no grad when disabled"


def test_single_zero_w_out_init_zero_output_live_step0_grad() -> None:
    """Single-Zero `W_out=0` emits literal `0.000e+00` at Step 0 with live nonzero Step-0 grad."""
    with _restore_fp32_runtime():
        batch = _make_mixed_market_batch(input_dim=8, num_horizons=3)
        for fam in CANONICAL_FIVE_FAMILIES:
            cfg = PretrainWorldModelConfig(
                family_id=fam, input_dim=8, latent_dim=8, num_horizons=3, seed=19
            )
            engine = PretrainWorldModelEngine(cfg)
            assert float(engine.aux_residual_out.weight.abs().max().item()) == 0.0, (
                f"{fam} aux_residual_out.weight must init to 0.0"
            )
            assert float(engine.aux_residual_out.bias.abs().max().item()) == 0.0, (
                f"{fam} aux_residual_out.bias must init to 0.0"
            )
            assert float(engine.aux_residual_in.weight.abs().max().item()) > 0.0, (
                f"{fam} aux_residual_in.weight must be nonzero (Single-Zero, not Double-Zero)"
            )
            out = engine(batch)
            assert float(out.auxiliary_residual.abs().max().item()) == 0.0, (
                f"{fam} Step-0 auxiliary_residual must be literal 0.000e+00"
            )
            out.total_loss.backward()
            w_grad = engine.aux_residual_out.weight.grad
            assert w_grad is not None, f"{fam} aux_residual_out.weight.grad must not be None"
            assert bool(torch.isfinite(w_grad).all().item()), f"{fam} w_grad must be finite"
            assert float(w_grad.abs().max().item()) > 0.0, (
                f"{fam} Step-0 aux_residual_out.weight.grad must be live nonzero"
            )


# ---------------------------------------------------------------------------
# 2. Canonical 5-Family Registry, Dataset Worlds & FM-8 Isolation
# ---------------------------------------------------------------------------


def test_canonical_five_families_registry_and_6th_family_rejected() -> None:
    """Strictly 5 canonical families `F1..F5` exist; any 6th family or bad type fails closed."""
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5"), (
        f"Unexpected family tuple: {CANONICAL_FIVE_FAMILIES}"
    )
    assert tuple(FAMILY_PRETRAIN_RECIPES.keys()) == CANONICAL_FIVE_FAMILIES, (
        "FAMILY_PRETRAIN_RECIPES keys mismatch canonical F1..F5"
    )
    with pytest.raises(TypeError, match="does not support item assignment"):
        FAMILY_PRETRAIN_RECIPES["F6"] = FAMILY_PRETRAIN_RECIPES["F1"]  # type: ignore[index]

    assert get_family_pretrain_recipe("F1").reset_fast_memory_at_era_boundary is True, (
        "F1 must reset fast memory at era boundaries"
    )
    f2 = get_family_pretrain_recipe("F2")
    assert f2.jepa_geometry == "so2_geodesic", "F2 must use SO(2) geodesic geometry"
    assert f2.preserve_unit_norm_so2 is True, "F2 must preserve unit norm on SO(2)"
    assert f2.allow_euclidean_model_soup is False, "F2 must ban Euclidean model soup"
    assert f2.allow_shrink_perturb is False, "F2 must ban Euclidean ShrinkPerturb"

    f3 = get_family_pretrain_recipe("F3")
    assert f3.enable_loo_mc_jepa is True, "F3 must enable LOO MC-JEPA"
    assert f3.allow_euclidean_model_soup is False, "F3 must ban Euclidean model soup"

    f4 = get_family_pretrain_recipe("F4")
    assert f4.enable_router_entropy_regularizer is True, "F4 must enable router entropy reg"
    assert f4.agc_mode == "exclude_f4", "F4 must exclude router from AGC"
    assert len(f4.agc_excluded_param_patterns) >= 2, "F4 must list AGC exclusion patterns"

    f5 = get_family_pretrain_recipe("F5")
    assert f5.enable_quantile_crps_head is True, "F5 must enable CRPS/pinball quantile head"
    assert f5.enable_b1_oof_distillation is True, "F5 must enable B1 OOF residual distillation"
    assert f5.agc_mode == "exclude_f4", "F5 must exclude router from AGC"

    for fam in CANONICAL_FIVE_FAMILIES:
        rec = get_family_pretrain_recipe(fam)
        assert rec.return_labels_in_stage1 is False, f"{fam} must not use raw returns in Stage 1"
        assert rec.dataset_worlds == (DATASET_WORLD_1926, DATASET_WORLD_2000), (
            f"{fam} dataset worlds mismatch"
        )
        assert rec.supports_encyclopedia_overlays is True, (
            f"{fam} must support encyclopedia_overlays"
        )

    for bad_fam in ("F6", "F0", "f1", "F1 ", "", "OMNI"):
        with pytest.raises(ValueError, match="canonical family"):
            validate_canonical_family_id(bad_fam)
        with pytest.raises(ValueError, match="canonical family"):
            PretrainWorldModelConfig(family_id=bad_fam, input_dim=8, latent_dim=8)

    for bad_type in (_StrSubclass("F1"), _ForeignIntEnum.FAKE_US, True, 1, None):
        with pytest.raises(TypeError, match="exact str"):
            validate_canonical_family_id(bad_type)  # type: ignore[arg-type]


def test_dataset_world_aliases_and_encyclopedia_overlay_constants() -> None:
    """Dataset world parser accepts V15_1926_HOY / V15_2000_HOY & rejects foreign enums."""
    assert ENCYCLOPEDIA_OVERLAY_STREAM == "encyclopedia_overlays", "Unexpected overlay stream name"
    assert resolve_pretrain_dataset_world(DATASET_WORLD_1926) == (
        UnifiedDatasetId.DATASET_1926_UNIFIED
    ), "V15_1926_HOY alias mismatch"
    assert resolve_pretrain_dataset_world(DATASET_WORLD_2000) == (
        UnifiedDatasetId.DATASET_2000_UNIFIED
    ), "V15_2000_HOY alias mismatch"
    assert resolve_pretrain_dataset_world(UnifiedDatasetId.DATASET_1926_UNIFIED) == (
        UnifiedDatasetId.DATASET_1926_UNIFIED
    ), "UnifiedDatasetId passthrough failed"
    with pytest.raises(ValueError, match="Unsupported pre-training dataset world"):
        resolve_pretrain_dataset_world("V15_1999_FAKE")
    with pytest.raises(TypeError, match="dataset_world"):
        resolve_pretrain_dataset_world(_ForeignIntEnum.FAKE_US)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dataset_world"):
        resolve_pretrain_dataset_world(_StrSubclass(DATASET_WORLD_1926))


def test_fm8_all_9_legal_accepted_and_all_12_chimeras_rejected() -> None:
    """Accept exact 9 legal FM-8 partitions and reject all 12 Chimeras fail-closed."""
    expected_legal = frozenset({17, 18, 22, 23, 35, 38, 39, 52, 53})
    expected_chimeras = frozenset({19, 20, 21, 33, 34, 36, 37, 49, 50, 51, 54, 55})
    assert LEGAL_FM8_PARTITION_IDS == expected_legal, (
        f"Legal FM-8 set mismatch: {LEGAL_FM8_PARTITION_IDS}"
    )
    assert ILLEGAL_FM8_CHIMERA_IDS == expected_chimeras, (
        f"Chimera set mismatch: {ILLEGAL_FM8_CHIMERA_IDS}"
    )
    assert len(ILLEGAL_FM8_CHIMERA_IDS) == 12, "Must define all 12 Chimeras"

    legal_arr = validate_fm8_partition_ids_i64(sorted(expected_legal), "fm8")
    assert legal_arr.dtype == np.int64, f"Expected int64 output, got {legal_arr.dtype}"

    for bad_pid in sorted(expected_chimeras) + [0, -2, 16, 64, 999]:
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            validate_fm8_partition_ids_i64([17, bad_pid], "fm8")

    # Sentinel -1 is rejected on active rows, accepted only on inactive masked rows.
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        validate_fm8_partition_ids_i64([17, INACTIVE_FM8_PARTITION_ID], "fm8")
    ok_masked = validate_fm8_partition_ids_i64(
        [17, INACTIVE_FM8_PARTITION_ID],
        "fm8",
        valid_mask=np.array([True, False], dtype=np.bool_),
    )
    assert int(ok_masked[1]) == INACTIVE_FM8_PARTITION_ID, "Masked -1 sentinel should pass"


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    family=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    shift=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_hypothesis_fm8_cross_market_bleed_zero_plus_1e6(
    family: str, shift: float, seed: int
) -> None:
    """Property #1: Perturbing Crypto by up to +-1e6 causes literal 0.000e+00 bleed into US."""
    with _restore_fp32_runtime():
        cfg = PretrainWorldModelConfig(
            family_id=family, input_dim=8, latent_dim=8, num_horizons=3, seed=seed
        )
        engine = PretrainWorldModelEngine(cfg)
        b_base = _make_mixed_market_batch(
            n_us=6, n_cn=4, n_crypto=4, input_dim=8, num_horizons=3, seed=seed
        )
        ctx_base = b_base.context_features.clone().detach().requires_grad_(True)
        b1 = replace(b_base, context_features=ctx_base)

        us_slice = slice(0, 6)
        crypto_slice = slice(10, 14)

        out1 = engine(b1)
        out1.total_loss.backward()
        assert ctx_base.grad is not None, "Expected non-None gradient on ctx_base"
        us_xgrad_1 = ctx_base.grad[us_slice].detach().clone()

        engine.zero_grad(set_to_none=True)
        out1_us_only = engine(
            replace(b_base, context_features=b_base.context_features.detach().clone())
        )
        out1_us_only.per_partition_losses[17].backward()
        us_wgrads_1 = {
            k: p.grad.detach().clone() for k, p in engine.named_parameters() if p.grad is not None
        }

        # Apply extreme finite perturbation (+1e6 scale) to EVERY Crypto tensor.
        engine.zero_grad(set_to_none=True)
        pert_val = shift if abs(shift) >= 1.0 else 1e6
        ctx_pert_data = b_base.context_features.detach().clone()
        ctx_pert_data[crypto_slice] = ctx_pert_data[crypto_slice] + float(pert_val)
        ctx_pert = ctx_pert_data.requires_grad_(True)
        tgt_pert = b_base.target_features.detach().clone()
        tgt_pert[crypto_slice] = tgt_pert[crypto_slice] - float(pert_val)
        assert b_base.observable_targets is not None, "Expected observable_targets"
        obs_pert = b_base.observable_targets.detach().clone()
        obs_pert[crypto_slice] = obs_pert[crypto_slice] + float(pert_val)
        assert b_base.f5_quantile_targets is not None, "Expected f5_quantile_targets"
        assert b_base.b1_teacher_oof_pred is not None, "Expected b1_teacher_oof_pred"
        q_pert = b_base.f5_quantile_targets.detach().clone()
        q_pert[crypto_slice] = q_pert[crypto_slice] + float(pert_val)
        b1_pert = b_base.b1_teacher_oof_pred.detach().clone()
        b1_pert[crypto_slice] = b1_pert[crypto_slice] - float(pert_val)

        b2 = replace(
            b_base,
            context_features=ctx_pert,
            target_features=tgt_pert,
            observable_targets=obs_pert,
            f5_quantile_targets=q_pert,
            b1_teacher_oof_pred=b1_pert,
        )
        out2 = engine(b2)
        out2.total_loss.backward()
        assert ctx_pert.grad is not None, "Expected non-None gradient on ctx_pert"
        us_xgrad_2 = ctx_pert.grad[us_slice].detach().clone()

        assert torch.equal(out1.context_latents[us_slice], out2.context_latents[us_slice]), (
            f"{family} US context_latents bled from Crypto"
        )
        assert torch.equal(out1.predicted_latents[us_slice], out2.predicted_latents[us_slice]), (
            f"{family} US predicted_latents bled from Crypto"
        )
        assert torch.equal(out1.target_latents[us_slice], out2.target_latents[us_slice]), (
            f"{family} US target_latents bled from Crypto"
        )
        assert torch.equal(out1.observable_preds[us_slice], out2.observable_preds[us_slice]), (
            f"{family} US observable_preds bled from Crypto"
        )
        assert float(out1.per_partition_losses[17].item()) == float(
            out2.per_partition_losses[17].item()
        ), f"{family} US partition loss bled from Crypto"
        assert torch.equal(us_xgrad_1, us_xgrad_2), f"{family} US input grad bled from Crypto"

        engine.zero_grad(set_to_none=True)
        out2_us = engine(replace(b2, context_features=ctx_pert_data.detach().clone()))
        out2_us.per_partition_losses[17].backward()
        for k, g1 in us_wgrads_1.items():
            g2 = dict(engine.named_parameters())[k].grad
            assert g2 is not None and torch.equal(g1, g2), (
                f"{family} US weight grad {k} bled from Crypto"
            )


def test_fm8_cross_market_bleed_zero_under_crypto_nan() -> None:
    """Injecting NaN/Inf into Crypto leaves US bit-exact 0.0 under `isolate`; raises on `raise`."""
    with _restore_fp32_runtime():
        for fam in CANONICAL_FIVE_FAMILIES:
            b_base = _make_mixed_market_batch(
                n_us=6, n_cn=4, n_crypto=4, input_dim=8, num_horizons=3, seed=31
            )
            ctx_nan = b_base.context_features.detach().clone()
            ctx_nan[10:12, :] = float("nan")
            ctx_nan[12:14, 0] = float("inf")
            b_nan = replace(b_base, context_features=ctx_nan)

            # Default strict mode fails closed on active NaN/Inf.
            eng_strict = PretrainWorldModelEngine(
                PretrainWorldModelConfig(
                    family_id=fam, input_dim=8, latent_dim=8, num_horizons=3, seed=31
                )
            )
            with pytest.raises(ValueError, match="Non-finite"):
                eng_strict(b_nan)

            # Isolate mode quarantines Crypto partition with bit-exact 0.0 US impact.
            eng_iso = PretrainWorldModelEngine(
                PretrainWorldModelConfig(
                    family_id=fam,
                    input_dim=8,
                    latent_dim=8,
                    num_horizons=3,
                    seed=31,
                    partition_nonfinite_policy="isolate",
                )
            )
            ctx_clean_g = b_base.context_features.detach().clone().requires_grad_(True)
            out_clean = eng_iso(replace(b_base, context_features=ctx_clean_g))
            out_clean.total_loss.backward()
            assert ctx_clean_g.grad is not None, "Expected clean grad"
            us_grad_clean = ctx_clean_g.grad[:6].detach().clone()

            eng_iso.zero_grad(set_to_none=True)
            ctx_nan_g = ctx_nan.detach().clone().requires_grad_(True)
            out_nan = eng_iso(replace(b_base, context_features=ctx_nan_g))
            out_nan.total_loss.backward()
            assert ctx_nan_g.grad is not None, "Expected isolated NaN grad"
            us_grad_nan = ctx_nan_g.grad[:6].detach().clone()

            assert 52 in out_nan.nonfinite_partition_ids, (
                f"{fam} should report partition 52 in nonfinite_partition_ids"
            )
            assert 17 not in out_nan.nonfinite_partition_ids, (
                f"{fam} must not quarantine clean US partition 17"
            )
            assert torch.equal(out_clean.context_latents[:6], out_nan.context_latents[:6]), (
                f"{fam} US latents corrupted by Crypto NaN"
            )
            assert float(out_clean.per_partition_losses[17].item()) == float(
                out_nan.per_partition_losses[17].item()
            ), f"{fam} US loss corrupted by Crypto NaN"
            assert torch.equal(us_grad_clean, us_grad_nan), f"{fam} US grad corrupted by Crypto NaN"


# ---------------------------------------------------------------------------
# 3. Honest Tri-State EraTag (ERA_ABSENT -1 = 0.0, STALE_PIT 0 = LIVE)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    family=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    garbage=st.one_of(
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.floats(min_value=-1e8, max_value=1e8, allow_nan=False, allow_infinity=False),
    ),
    seed=st.integers(min_value=1, max_value=3000),
)
def test_hypothesis_era_absent_zero_loss_and_zero_grad_even_with_nan(
    family: str, garbage: float, seed: int
) -> None:
    """Property #2: ERA_ABSENT (-1) cells contribute literal 0.0 loss & grad even if NaN/Inf."""
    with _restore_fp32_runtime():
        cfg = PretrainWorldModelConfig(
            family_id=family, input_dim=8, latent_dim=8, num_horizons=3, seed=seed
        )
        engine = PretrainWorldModelEngine(cfg)
        b_base = _make_mixed_market_batch(
            n_us=6, n_cn=4, n_crypto=0, input_dim=8, num_horizons=3, seed=seed
        )
        absent_ctx_mask = b_base.context_era_tags == int(EraTag.ERA_ABSENT)
        assert bool(absent_ctx_mask.any().item()), "Test batch must contain ERA_ABSENT cells"

        c1 = b_base.context_features.detach().clone()
        c1[absent_ctx_mask] = 0.0
        c1.requires_grad_(True)
        out1 = engine(replace(b_base, context_features=c1))
        out1.total_loss.backward()
        assert c1.grad is not None, "Expected non-None c1.grad"
        g1 = c1.grad.detach().clone()
        assert float(g1[absent_ctx_mask].abs().max().item()) == 0.0, (
            f"{family} non-zero grad on ERA_ABSENT cell (zero fill)"
        )

        engine.zero_grad(set_to_none=True)
        c2 = b_base.context_features.detach().clone()
        c2[absent_ctx_mask] = garbage
        c2.requires_grad_(True)
        t2 = b_base.target_features.detach().clone()
        t2[absent_ctx_mask] = garbage
        assert b_base.observable_targets is not None, "Expected observable_targets"
        assert b_base.observable_era_tags is not None, "Expected observable_era_tags"
        o2 = b_base.observable_targets.detach().clone()
        o2[b_base.observable_era_tags == int(EraTag.ERA_ABSENT)] = garbage
        assert b_base.f5_quantile_targets is not None, "Expected f5_quantile_targets"
        assert b_base.f5_quantile_era_tags is not None, "Expected f5_quantile_era_tags"
        q2 = b_base.f5_quantile_targets.detach().clone()
        q2[b_base.f5_quantile_era_tags == int(EraTag.ERA_ABSENT)] = garbage
        assert b_base.b1_teacher_oof_pred is not None, "Expected b1_teacher_oof_pred"
        assert b_base.b1_teacher_era_tags is not None, "Expected b1_teacher_era_tags"
        b1_2 = b_base.b1_teacher_oof_pred.detach().clone()
        b1_2[b_base.b1_teacher_era_tags == int(EraTag.ERA_ABSENT)] = garbage

        out2 = engine(
            replace(
                b_base,
                context_features=c2,
                target_features=t2,
                observable_targets=o2,
                f5_quantile_targets=q2,
                b1_teacher_oof_pred=b1_2,
            )
        )
        out2.total_loss.backward()
        assert c2.grad is not None, "Expected non-None c2.grad"
        g2 = c2.grad.detach().clone()

        assert float(out1.total_loss.item()) == float(out2.total_loss.item()), (
            f"{family} ERA_ABSENT garbage changed total_loss"
        )
        assert torch.equal(out1.context_latents, out2.context_latents), (
            f"{family} ERA_ABSENT garbage changed context_latents"
        )
        assert bool(torch.isfinite(g2).all().item()), (
            f"{family} ERA_ABSENT garbage produced non-finite grad"
        )
        assert float(g2[absent_ctx_mask].abs().max().item()) == 0.0, (
            f"{family} ERA_ABSENT cell leaked nonzero grad under garbage={garbage!r}"
        )
        assert torch.equal(g1, g2), f"{family} ERA_ABSENT garbage changed active grads"


def test_stale_pit_zero_is_live_nonzero_across_all_objectives() -> None:
    """`EraTag.STALE_PIT (0)` is LIVE active and matches `FRESH (+1)` loss & gradient exactly."""
    with _restore_fp32_runtime():
        b_base = _make_mixed_market_batch(
            n_us=6,
            n_cn=0,
            n_crypto=0,
            input_dim=8,
            num_horizons=3,
            seed=77,
            include_era_absent=False,
            include_stale_pit=False,
        )
        stale_ctx_era = torch.full_like(b_base.context_era_tags, int(EraTag.STALE_PIT))
        assert b_base.observable_era_tags is not None, "Expected observable_era_tags"
        stale_obs_era = torch.full_like(b_base.observable_era_tags, int(EraTag.STALE_PIT))
        assert b_base.f5_quantile_era_tags is not None, "Expected f5_quantile_era_tags"
        assert b_base.b1_teacher_era_tags is not None, "Expected b1_teacher_era_tags"
        stale_q_era = torch.full_like(b_base.f5_quantile_era_tags, int(EraTag.STALE_PIT))
        stale_b1_era = torch.full_like(b_base.b1_teacher_era_tags, int(EraTag.STALE_PIT))

        for fam in CANONICAL_FIVE_FAMILIES:
            cfg = PretrainWorldModelConfig(
                family_id=fam, input_dim=8, latent_dim=8, num_horizons=3, seed=77
            )
            engine = PretrainWorldModelEngine(cfg)

            c_fresh = b_base.context_features.detach().clone().requires_grad_(True)
            out_fresh = engine(replace(b_base, context_features=c_fresh))
            out_fresh.total_loss.backward()
            assert c_fresh.grad is not None, f"{fam} expected fresh grad"
            g_fresh = c_fresh.grad.detach().clone()

            engine.zero_grad(set_to_none=True)
            c_stale = b_base.context_features.detach().clone().requires_grad_(True)
            out_stale = engine(
                replace(
                    b_base,
                    context_features=c_stale,
                    context_era_tags=stale_ctx_era,
                    target_era_tags=stale_ctx_era,
                    observable_era_tags=stale_obs_era,
                    f5_quantile_era_tags=stale_q_era,
                    b1_teacher_era_tags=stale_b1_era,
                )
            )
            out_stale.total_loss.backward()
            assert c_stale.grad is not None, f"{fam} expected stale grad"
            g_stale = c_stale.grad.detach().clone()

            assert out_stale.raw_total_loss_fp64 > 0.0, (
                f"{fam} STALE_PIT (0) must yield strictly positive raw loss"
            )
            assert float(g_stale.abs().max().item()) > 0.0, (
                f"{fam} STALE_PIT (0) must yield strictly nonzero grad"
            )
            assert out_stale.raw_total_loss_fp64 == out_fresh.raw_total_loss_fp64, (
                f"{fam} STALE_PIT (0) and FRESH (+1) should match on identical values"
            )
            assert torch.equal(g_stale, g_fresh), f"{fam} STALE_PIT (0) grad must equal FRESH (+1)"


def test_era_tag_narrowing_overflow_and_invalid_values_rejected() -> None:
    """Range checks run before int8 narrowing so int16(257) cannot wrap to +1."""
    for bad_vals in (
        np.array([257], dtype=np.int16),
        np.array([255], dtype=np.int32),
        torch.tensor([2], dtype=torch.int64),
        torch.tensor([-2], dtype=torch.int8),
        [1, 0, -1, 3],
    ):
        with pytest.raises(ValueError, match="tri-state"):
            validate_era_tags_i8(bad_vals, "era_tags")

    for bad_typed in (
        np.array([1], dtype=np.uint8),
        np.array([True], dtype=np.bool_),
        torch.tensor([1.0], dtype=torch.float32),
        np.array([1], dtype="timedelta64[ns]"),
        np.ma.masked_array([1, 0], mask=[False, True]),
        collections.UserList([1, 0, -1]),
    ):
        with pytest.raises(
            TypeError, match="unsigned|bool|signed integer|timedelta64|MaskedArray|UserList"
        ):
            validate_era_tags_i8(bad_typed, "era_tags")

    cyc: list[object] = []
    cyc.append(cyc)
    with pytest.raises(ValueError, match="cyclic"):
        validate_era_tags_i8(cyc, "era_tags")


# ---------------------------------------------------------------------------
# 4. Mode A Hard Seal, Pre-1926 Strict-Bool, 0 ns UTC & Strict Container Checks
# ---------------------------------------------------------------------------


def test_mode_a_hard_seal_and_pre_1926_and_zero_ns_utc() -> None:
    """0 ns UTC is valid; >= SEAL_CUTOFF raises SealViolationError; allow_pre_1926 strict bool."""
    ok = validate_mode_a_timestamps_i64([EARLIEST_VALID_TS_NS, 0, SEAL_CUTOFF_TS_NS - 1], "ts")
    assert ok.tolist() == [EARLIEST_VALID_TS_NS, 0, SEAL_CUTOFF_TS_NS - 1], (
        "Valid Mode A timestamps incl. 0 ns UTC should pass unchanged"
    )

    for post_seal in (SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS + 1, SEAL_CUTOFF_TS_NS + NS_PER_DAY):
        with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS") as exc_info:
            validate_mode_a_timestamps_i64([0, post_seal], "ts")
        assert isinstance(exc_info.value, ValueError), (
            "SealViolationError must be a ValueError subclass"
        )

    # Pre-1926 macro history gated strictly by `allow_pre_1926: bool`.
    with pytest.raises(ValueError, match="outside valid UTC range"):
        validate_mode_a_timestamps_i64([_TS_1900_01_01_NS], "ts", allow_pre_1926=False)

    ok_pre = validate_mode_a_timestamps_i64(
        [EARLIEST_PRE_1926_TS_NS, _TS_1900_01_01_NS, 0], "ts", allow_pre_1926=True
    )
    assert int(ok_pre[0]) == EARLIEST_PRE_1926_TS_NS, (
        "1850-01-01Z must pass when allow_pre_1926=True"
    )

    with pytest.raises(ValueError, match="outside valid UTC range"):
        validate_mode_a_timestamps_i64([EARLIEST_PRE_1926_TS_NS - 1], "ts", allow_pre_1926=True)

    # Even with allow_pre_1926=True, Mode A seal remains strictly enforced!
    with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
        validate_mode_a_timestamps_i64([SEAL_CUTOFF_TS_NS], "ts", allow_pre_1926=True)

    for bad_bool in (1, 0, np.bool_(True), "true", None):
        with pytest.raises(TypeError, match="strict bool"):
            validate_mode_a_timestamps_i64([0], "ts", allow_pre_1926=bad_bool)  # type: ignore[arg-type]

    # Mode B forbidden for pre-training config.
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        PretrainWorldModelConfig(
            family_id="F1", input_dim=8, latent_dim=8, data_mode=DataMode.MODE_B_LIVE_T0
        )


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    ts_bad=st.integers(min_value=SEAL_CUTOFF_TS_NS, max_value=(1 << 62) - 1),
    ts_good=st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=SEAL_CUTOFF_TS_NS - 1),
)
def test_hypothesis_timestamp_seal_never_accepts_post_cutoff(ts_bad: int, ts_good: int) -> None:
    """Property #3: Every ts >= SEAL_CUTOFF fails closed; every valid Mode A ts passes."""
    arr = validate_mode_a_timestamps_i64([ts_good], "ts_good")
    assert int(arr[0]) == ts_good, "Valid timestamp mutated during validation"
    with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
        validate_mode_a_timestamps_i64([ts_good, ts_bad], "ts_bad")


def test_timestamp_rejects_sentinels_uint_bool_timedelta_masked_userlist_cycles() -> None:
    """Reject INT64_MIN, PADDING_TS_NS, uint*, bool, timedelta, MaskedArray, UserList, cycles."""
    with pytest.raises(ValueError, match="INT64_MIN"):
        validate_mode_a_timestamps_i64([INT64_MIN], "ts")
    with pytest.raises(ValueError, match="PADDING_TS_NS"):
        validate_mode_a_timestamps_i64([PADDING_TS_NS], "ts")
    with pytest.raises(ValueError, match="int64 range"):
        validate_mode_a_timestamps_i64([1 << 63], "ts")
    with pytest.raises(ValueError, match="int64 range"):
        validate_mode_a_timestamps_i64([-(1 << 63) - 1], "ts")

    for u_dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        with pytest.raises(TypeError, match="unsigned"):
            validate_mode_a_timestamps_i64(np.array([0, 1], dtype=u_dt), "ts")
    with pytest.raises(TypeError, match="unsigned|signed integer"):
        validate_mode_a_timestamps_i64(torch.tensor([0, 1], dtype=torch.uint8), "ts")

    for b_obj in (
        [True, False],
        [0, np.bool_(True)],
        np.array([True], dtype=np.bool_),
        torch.tensor([False], dtype=torch.bool),
    ):
        with pytest.raises(TypeError, match="bool"):
            validate_mode_a_timestamps_i64(b_obj, "ts")

    for td_obj in (
        np.array([0], dtype="timedelta64[ns]"),
        np.array(["2020-01-01"], dtype="datetime64[ns]"),
        [np.timedelta64(1, "ns")],
    ):
        with pytest.raises(TypeError, match="timedelta64|datetime64"):
            validate_mode_a_timestamps_i64(td_obj, "ts")

    with pytest.raises(TypeError, match="MaskedArray"):
        validate_mode_a_timestamps_i64(np.ma.masked_array([0, 1], mask=[False, True]), "ts")
    with pytest.raises(TypeError, match="UserList"):
        validate_mode_a_timestamps_i64(collections.UserList([0, 1]), "ts")
    with pytest.raises(TypeError, match="UserList"):
        validate_mode_a_timestamps_i64([collections.UserList([0])], "ts")
    with pytest.raises(TypeError, match="Enum|signed integer"):
        validate_mode_a_timestamps_i64([_ForeignIntEnum.FAKE_US], "ts")
    with pytest.raises(TypeError, match="signed integer"):
        validate_mode_a_timestamps_i64([0.0], "ts")

    # Cyclic containers: list, tuple-list, object ndarray.
    cyc_list: list[object] = []
    cyc_list.append(cyc_list)
    with pytest.raises(ValueError, match="cyclic"):
        validate_mode_a_timestamps_i64(cyc_list, "ts")

    cyc_inner: list[object] = []
    cyc_tup = (cyc_inner,)
    cyc_inner.append(cyc_tup)
    with pytest.raises(ValueError, match="cyclic"):
        validate_mode_a_timestamps_i64(cyc_inner, "ts")

    cyc_obj = np.empty(1, dtype=object)
    cyc_obj[0] = cyc_obj
    with pytest.raises(ValueError, match="cyclic"):
        validate_mode_a_timestamps_i64(cyc_obj, "ts")


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    family=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    future_delta=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=2000),
)
def test_hypothesis_strict_temporal_causality_future_perturbation_zero_bleed(
    family: str, future_delta: float, seed: int
) -> None:
    """Property #4: Perturbing future sessions causes 0.000e+00 change to earlier predictions."""
    with _restore_fp32_runtime():
        cfg = PretrainWorldModelConfig(
            family_id=family, input_dim=8, latent_dim=8, num_horizons=3, seed=seed
        )
        engine = PretrainWorldModelEngine(cfg)
        # Single FM-8 US partition: rows 0..2 at day 0, rows 3..5 at day 1 (strictly future).
        b1 = _make_mixed_market_batch(
            n_us=6, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3, seed=seed
        )
        out1 = engine(b1)

        delta = future_delta if abs(future_delta) >= 0.5 else 500.0
        ctx2 = b1.context_features.detach().clone()
        ctx2[3:] = ctx2[3:] + float(delta)
        tgt2 = b1.target_features.detach().clone()
        tgt2[3:] = tgt2[3:] - float(delta)
        b2 = replace(b1, context_features=ctx2, target_features=tgt2)
        out2 = engine(b2)

        assert torch.equal(out1.context_latents[:3], out2.context_latents[:3]), (
            f"{family} past context_latents affected by future session"
        )
        assert torch.equal(out1.predicted_latents[:3], out2.predicted_latents[:3]), (
            f"{family} past predicted_latents affected by future session"
        )
        assert torch.equal(out1.target_latents[:3], out2.target_latents[:3]), (
            f"{family} past target_latents affected by future session"
        )
        assert torch.equal(out1.observable_preds[:3], out2.observable_preds[:3]), (
            f"{family} past observable_preds affected by future session"
        )
        assert torch.equal(out1.auxiliary_residual[:3], out2.auxiliary_residual[:3]), (
            f"{family} past auxiliary_residual affected by future session"
        )
        if out1.router_probs is not None and out2.router_probs is not None:
            assert torch.equal(out1.router_probs[:3], out2.router_probs[:3]), (
                f"{family} past router_probs affected by future session"
            )
        if out1.f5_quantiles is not None and out2.f5_quantiles is not None:
            assert torch.equal(out1.f5_quantiles[:3], out2.f5_quantiles[:3]), (
                f"{family} past f5_quantiles affected by future session"
            )

        # Also verify target_ts_ns <= context_ts_ns fails closed.
        b_eq = replace(b1, target_ts_ns=b1.context_ts_ns.clone())
        with pytest.raises(ValueError, match="TEMPORAL_CAUSALITY_VIOLATION"):
            engine(b_eq)


def test_observable_head_maturity_and_batch_max_firewall() -> None:
    """High-SNR observable head enforces all 6 observables and strict maturity firewall."""
    assert len(HIGH_SNR_OBSERVABLE_NAMES) == 6, "Must have exactly 6 high-SNR observables"
    with _restore_fp32_runtime():
        engine = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8, num_horizons=3)
        )
        b = _make_mixed_market_batch(n_us=4, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)

        # target_obs_ts_ns == context_ts_ns -> lookahead/contemporaneous error.
        with pytest.raises(ValueError, match="OBSERVABLE_CAUSALITY_VIOLATION"):
            engine(replace(b, target_obs_ts_ns=b.context_ts_ns))

        # target_obs_ts_ns > batch_max_train_ts_ns -> unmatured observable error.
        assert b.target_obs_ts_ns is not None, "Expected target_obs_ts_ns"
        with pytest.raises(ValueError, match="OBSERVABLE_MATURITY_VIOLATION"):
            engine(replace(b, batch_max_train_ts_ns=int(b.target_obs_ts_ns.max().item()) - 1))

        # batch_max_train_ts_ns >= SEAL_CUTOFF_TS_NS -> hard Mode A seal error.
        with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
            engine(replace(b, batch_max_train_ts_ns=SEAL_CUTOFF_TS_NS))


# ---------------------------------------------------------------------------
# 5. Family-Specific Scientific Primitives (F1..F5)
# ---------------------------------------------------------------------------


def test_f1_era_boundary_memory_reset_and_orthogonality() -> None:
    """F1 detects canonical era boundaries & resets memory state without cross-partition bleed."""
    with _restore_fp32_runtime():
        assert len(ERA_BOUNDARY_TS_NS) >= 5, "Expected canonical historical era boundaries"
        b_2000 = MODERN_2000_START_TS_NS
        ts = torch.tensor(
            [b_2000 - 2 * NS_PER_DAY, b_2000 - NS_PER_DAY, b_2000, b_2000 + NS_PER_DAY],
            dtype=torch.int64,
        )
        pids = torch.tensor([17, 17, 17, 17], dtype=torch.int64)
        resets = detect_era_boundary_resets(ts, pids)
        assert resets.tolist() == [False, False, True, False], (
            f"Expected single reset at 2000-01-01Z crossing, got {resets.tolist()}"
        )

        mem = torch.ones((4, 8), dtype=torch.float32) * 3.5
        reset_mem, mask = apply_f1_era_boundary_memory_reset(mem, ts, pids)
        assert mask.tolist() == [False, False, True, False], "Returned reset mask mismatch"
        assert float(reset_mem[2].abs().max().item()) == 0.0, "Row 2 memory must reset to 0.0"
        assert float(reset_mem[1].min().item()) == 3.5, "Non-boundary row 1 must stay untouched"


@settings(derandomize=True, database=None, max_examples=30, deadline=None)
@given(
    angles_u=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    angles_v=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    phi=st.floats(min_value=-6.28, max_value=6.28, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.05, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_f2_so2_unit_norm_and_rotation_invariance(
    angles_u: list[float], angles_v: list[float], phi: float, scale: float
) -> None:
    """Property #5: SO(2) projection enforces |z| == 1 and loss is rotation/scale invariant."""
    with _restore_fp32_runtime():
        au = torch.tensor(angles_u, dtype=torch.float64)
        av = torch.tensor(angles_v, dtype=torch.float64)
        u_raw = (scale * torch.stack([torch.cos(au), torch.sin(au)], dim=-1)).reshape(1, -1)
        v_raw = torch.stack([torch.cos(av), torch.sin(av)], dim=-1).reshape(1, -1)

        u_proj = project_so2_unit_pairs_fp64(u_raw)
        norms = torch.linalg.vector_norm(u_proj.reshape(-1, 2), dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-13, rtol=0.0), (
            f"Projected SO(2) pair norms drifted from 1.0: {norms.tolist()}"
        )

        # Exact (0, 0) fallback maps to (1, 0) with unit norm.
        zero_proj = project_so2_unit_pairs_fp64(torch.zeros((1, 4), dtype=torch.float64))
        assert torch.equal(zero_proj, torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float64)), (
            "Zero pair must map cleanly to canonical unit vector (1, 0)"
        )

        # Global SO(2) rotation invariance: L(R(phi) u, R(phi) v) == L(u, v).
        u_rot = torch.stack([torch.cos(au + phi), torch.sin(au + phi)], dim=-1).reshape(1, -1)
        v_rot = torch.stack([torch.cos(av + phi), torch.sin(av + phi)], dim=-1).reshape(1, -1)
        l_orig = so2_geodesic_angular_loss_fp64(u_raw, v_raw)
        l_rot = so2_geodesic_angular_loss_fp64(u_rot, v_rot)
        assert 0.0 <= float(l_orig.item()) <= 2.0 + 1e-12, f"Loss out of [0, 2]: {l_orig.item()}"
        assert math.isclose(float(l_orig.item()), float(l_rot.item()), abs_tol=1e-11), (
            f"SO(2) rotation invariance violated: {l_orig.item()} vs {l_rot.item()}"
        )


def test_f2_so2_antipodal_delta_theta_pi_zero_midpoint_collapse_and_live_grad() -> None:
    """At exact Delta_theta = pi, midpoint has |z| == 1 (no collapse) and grad is finite nonzero."""
    with _restore_fp32_runtime():
        with pytest.raises(ValueError, match="even"):
            PretrainWorldModelConfig(family_id="F2", input_dim=8, latent_dim=7)

        for theta in (0.0, 0.7, -1.9, math.pi / 2.0):
            u = torch.tensor([[math.cos(theta), math.sin(theta)]], dtype=torch.float64)
            v = -u  # Exact antipodal Delta_theta == pi!

            # Contrast: linear midpoint collapses to norm 0.0.
            assert float(torch.linalg.vector_norm(0.5 * (u + v)).item()) == 0.0, (
                "Linear midpoint should vanish at antipodal point"
            )
            # Geodesic midpoint & EMA preserve exact unit norm |z| == 1.0!
            mid = so2_geodesic_midpoint_fp64(u, v, t=0.5)
            ema = so2_geodesic_ema_update_fp64(u, v, momentum=0.5)
            assert math.isclose(float(torch.linalg.vector_norm(mid).item()), 1.0, abs_tol=1e-14), (
                f"Geodesic midpoint collapsed at theta={theta}: {mid.tolist()}"
            )
            assert math.isclose(float(torch.linalg.vector_norm(ema).item()), 1.0, abs_tol=1e-14), (
                f"Geodesic EMA collapsed at theta={theta}: {ema.tolist()}"
            )

            # Loss equals exact 2.0, has finite nonzero grad, and 1 GD step strictly drops loss!
            u_var = u.clone().detach().requires_grad_(True)
            loss = so2_geodesic_angular_loss_fp64(u_var, v)
            assert math.isclose(float(loss.item()), 2.0, abs_tol=1e-14), (
                f"Antipodal loss must equal 2.0, got {loss.item()}"
            )
            loss.backward()
            assert u_var.grad is not None, "Expected non-None antipodal gradient"
            assert bool(torch.isfinite(u_var.grad).all().item()), "Antipodal grad must be finite"
            grad_norm = float(torch.linalg.vector_norm(u_var.grad).item())
            assert grad_norm > 0.0, f"Antipodal grad stalled at 0 for theta={theta}"

            u_next = project_so2_unit_pairs_fp64(u_var.detach() - 0.1 * u_var.grad.detach())
            assert math.isclose(
                float(torch.linalg.vector_norm(u_next).item()), 1.0, abs_tol=1e-14
            ), "Stepped vector lost unit norm"
            loss_next = float(so2_geodesic_angular_loss_fp64(u_next, v).item())
            assert loss_next < 2.0 - 1e-3, f"GD step did not escape antipodal maximum: {loss_next}"


def test_f2_so2_analytical_gradient_matches_finite_difference() -> None:
    """For non-antipodal angles, analytical gradient equals exact d(1 - cos(Delta_theta))/dtheta."""
    with _restore_fp32_runtime():
        eps = 1e-6
        for delta in (0.0, math.pi / 6.0, math.pi / 2.0, 2.0 * math.pi / 3.0, -0.8 * math.pi):
            th_t = 0.35
            th_p = torch.tensor(th_t + delta, dtype=torch.float64, requires_grad=True)
            u = torch.stack([torch.cos(th_p), torch.sin(th_p)]).reshape(1, 2)
            v = torch.tensor([[math.cos(th_t), math.sin(th_t)]], dtype=torch.float64)
            loss = so2_geodesic_angular_loss_fp64(u, v)
            loss.backward()
            assert th_p.grad is not None, "Expected non-None theta grad"
            g_ana = float(th_p.grad.item())
            l_plus = 1.0 - math.cos(delta + eps)
            l_minus = 1.0 - math.cos(delta - eps)
            g_fd = (l_plus - l_minus) / (2.0 * eps)
            assert math.isclose(g_ana, g_fd, abs_tol=1e-8), (
                f"Gradient mismatch at delta={delta}: ana={g_ana}, fd={g_fd}"
            )


def test_f2_ema_target_update_preserves_so2_unit_norm() -> None:
    """F2 EMA target update keeps stop-grad target_encoder and unit-pair target latents."""
    with _restore_fp32_runtime():
        cfg = PretrainWorldModelConfig(family_id="F2", input_dim=8, latent_dim=8, num_horizons=3)
        engine = PretrainWorldModelEngine(cfg)
        for p in engine.jepa.target_encoder.parameters():
            assert p.requires_grad is False, "Target encoder params must be stop-grad"
        with torch.no_grad():
            for p in engine.jepa.context_encoder.parameters():
                p.add_(0.25)
        mom = engine.update_ema_target(step=5, total_steps=20)
        assert 0.9 <= mom <= 1.0, f"Unexpected cosine EMA momentum: {mom}"
        batch = _make_mixed_market_batch(input_dim=8, num_horizons=3)
        out = engine(batch)
        for name, ten in (
            ("context_latents", out.context_latents),
            ("predicted_latents", out.predicted_latents),
            ("target_latents", out.target_latents),
        ):
            norms = torch.linalg.vector_norm(ten.reshape(-1, 2).to(torch.float64), dim=-1)
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6, rtol=0.0), (
                f"F2 {name} deviated from unit SO(2) norm: min={norms.min()}, max={norms.max()}"
            )


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    n_a=st.integers(min_value=2, max_value=6),
    n_b=st.integers(min_value=2, max_value=5),
    dim=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=1, max_value=2000),
)
def test_hypothesis_f3_loo_mc_jepa_self_exclusion_and_fm8_isolation(
    n_a: int, n_b: int, dim: int, seed: int
) -> None:
    """Property #6: O(N*D) LOO MC-JEPA matches naive O(N^2*D), excludes self, isolates FM-8."""
    with _restore_fp32_runtime():
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n = n_a + n_b + 1  # Last row is a singleton session (must contribute 0.0!).
        z = torch.randn((n, dim), generator=gen, dtype=torch.float32) * 1.5
        t = torch.randn((n, dim), generator=gen, dtype=torch.float32)
        pids = torch.tensor([17] * n_a + [52] * n_b + [17], dtype=torch.int64)
        ts = torch.tensor(
            [_TS_2018_01_02_NS] * n_a
            + [_TS_2018_01_02_NS] * n_b
            + [_TS_2018_01_02_NS + NS_PER_DAY],
            dtype=torch.int64,
        )
        loss_map, centroids, active_cnt = loo_mc_jepa_factor_loss_fp64(
            z, t, fm8_partition_ids=pids, session_ts_ns=ts, return_centroids=True
        )
        assert active_cnt == n_a + n_b, f"Singleton must be excluded: got {active_cnt}"
        assert float(centroids[-1].abs().max().item()) == 0.0, "Singleton centroid must be 0.0"

        # Exact naive O(N^2*D) comparison on partition 17 day 0.
        z64 = z.to(torch.float64)
        for i in range(n_a):
            others = torch.cat([z64[:i], z64[i + 1 : n_a]], dim=0)
            ref_c = others.mean(dim=0)
            assert torch.allclose(centroids[i], ref_c, atol=1e-12, rtol=1e-12), (
                f"LOO centroid mismatch at row {i}"
            )

        # Bit-exact self-exclusion gradient: d(centroid[0]) / d(z[0]) == 0.0.
        z_g = z.clone().detach().requires_grad_(True)
        _, c_g, _ = loo_mc_jepa_factor_loss_fp64(
            z_g, t, fm8_partition_ids=pids, session_ts_ns=ts, return_centroids=True
        )
        c_g[0].sum().backward()
        assert z_g.grad is not None, "Expected non-None z_g grad"
        assert float(z_g.grad[0].abs().max().item()) == 0.0, (
            "Self-gradient leaked into LOO centroid"
        )
        assert float(z_g.grad[n_a:].abs().max().item()) == 0.0, (
            "Cross-partition or future-session gradient leaked into LOO centroid"
        )
        assert 17 in loss_map and 52 in loss_map, "Both active partitions must report losses"


def test_f4_router_entropy_kl_prevents_collapse_and_contractive_penalty() -> None:
    """F4 KL-to-uniform + entropy hinge restores diversity; contractive penalty bounds sigma_max."""
    with _restore_fp32_runtime():
        pids = torch.tensor([17, 17, 17, 17], dtype=torch.int64)
        uniform_logits = torch.zeros((4, 8), dtype=torch.float32)
        loss_u, ent_u = router_entropy_kl_loss_fp64(
            uniform_logits, fm8_partition_ids=pids, min_entropy_ratio=0.45
        )
        assert math.isclose(float(loss_u[17].item()), 0.0, abs_tol=1e-12), (
            f"Uniform router must have 0.0 KL loss, got {loss_u[17].item()}"
        )
        assert math.isclose(ent_u[17], 1.0, abs_tol=1e-12), (
            f"Uniform router normalized entropy must be 1.0, got {ent_u[17]}"
        )

        # Collapsed spiky logits onto tool 0.
        collapsed = torch.tensor(
            [[12.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0]] * 4,
            dtype=torch.float32,
            requires_grad=True,
        )
        opt = torch.optim.Adam([collapsed], lr=0.5)
        l0_map, e0_map = router_entropy_kl_loss_fp64(
            collapsed, fm8_partition_ids=pids, min_entropy_ratio=0.45
        )
        init_loss = float(l0_map[17].item())
        init_ent = e0_map[17]
        assert init_loss > 1.0, f"Collapsed router must incur large positive penalty: {init_loss}"
        assert init_ent < 0.05, f"Expected collapsed initial entropy, got {init_ent}"
        for _ in range(30):
            opt.zero_grad()
            lm, _ = router_entropy_kl_loss_fp64(
                collapsed, fm8_partition_ids=pids, min_entropy_ratio=0.45
            )
            lm[17].backward()
            opt.step()
        _, e_final_map = router_entropy_kl_loss_fp64(
            collapsed.detach(), fm8_partition_ids=pids, min_entropy_ratio=0.45
        )
        assert e_final_map[17] > 0.50, (
            f"Router entropy did not recover from collapse: {e_final_map[17]}"
        )

        # Contractive spectral penalty.
        w_ok = torch.eye(4, dtype=torch.float32) * 0.80
        p_ok, s_ok = contractive_spectral_penalty_fp64(w_ok, spectral_cap=0.95)
        assert float(p_ok.item()) == 0.0 and math.isclose(s_ok, 0.80, abs_tol=1e-6), (
            f"Contractive matrix should have 0 penalty: p={p_ok.item()}, s={s_ok}"
        )
        w_big = (torch.eye(4, dtype=torch.float32) * 1.50).requires_grad_(True)
        p_big, s_big = contractive_spectral_penalty_fp64(w_big, spectral_cap=0.95)
        assert float(p_big.item()) > 0.25 and math.isclose(s_big, 1.50, abs_tol=1e-6), (
            f"Expansive matrix should be penalized: p={p_big.item()}, s={s_big}"
        )
        p_big.backward()
        assert w_big.grad is not None and float(w_big.grad.abs().max().item()) > 0.0, (
            "Expected nonzero contracting gradient"
        )


def test_f4_agc_exclusion_metadata_exact_param_ids() -> None:
    """AGC exclusion metadata captures exact `id(param)` of F4 router & Single-Zero `w_out`."""
    with _restore_fp32_runtime():
        engine = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F4", input_dim=8, latent_dim=8, num_tools=6)
        )
        excluded_ids, excluded_names = get_agc_excluded_param_ids(engine, family_id="F4")
        assert len(excluded_ids) == len(excluded_names) and len(excluded_ids) >= 4, (
            f"Expected >= 4 excluded params on F4, got {excluded_names}"
        )
        assert any("router" in nm for nm in excluded_names), (
            f"Router params missing from F4 AGC exclusion: {excluded_names}"
        )
        assert any("aux_residual_out" in nm for nm in excluded_names), (
            f"Single-Zero aux_residual_out missing from AGC exclusion: {excluded_names}"
        )
        assert engine.f4_tool_router is not None, "Expected F4 tool router module"
        for p in engine.f4_tool_router.parameters():
            assert id(p) in excluded_ids, "F4 tool router param id missing from exclusion set"
        enc_first = next(engine.jepa.context_encoder.parameters())
        assert id(enc_first) not in excluded_ids, "Context encoder param should not be excluded"


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    gap_ns=st.integers(min_value=-10 * NS_PER_DAY, max_value=10 * NS_PER_DAY),
    tag_val=st.sampled_from([int(EraTag.FRESH), int(EraTag.STALE_PIT)]),
)
def test_hypothesis_f5_b1_distillation_maturity_firewall(gap_ns: int, tag_val: int) -> None:
    """Property #7: B1 teacher distillation rejects teacher_matured_ts_ns >= decision_ts_ns."""
    with _restore_fp32_runtime():
        dec_ts = torch.tensor([_TS_2020_06_01_NS, _TS_2020_06_01_NS], dtype=torch.int64)
        mat_ts = torch.tensor(
            [_TS_2020_06_01_NS - NS_PER_DAY, _TS_2020_06_01_NS + gap_ns], dtype=torch.int64
        )
        s_pred = torch.tensor([[0.1, -0.2], [0.3, 0.4]], dtype=torch.float32, requires_grad=True)
        t_pred = torch.tensor([[0.2, 0.0], [-0.1, 0.2]], dtype=torch.float32, requires_grad=True)
        pids = torch.tensor([17, 17], dtype=torch.int64)
        era = torch.full((2, 2), tag_val, dtype=torch.int8)

        if gap_ns >= 0:
            with pytest.raises(ValueError, match="B1_MATURITY_FIREWALL_VIOLATION"):
                b1_oof_residual_distillation_loss_fp64(
                    s_pred,
                    t_pred,
                    teacher_matured_ts_ns=mat_ts,
                    decision_ts_ns=dec_ts,
                    fm8_partition_ids=pids,
                    era_tags=era,
                )
        else:
            lmap, n_act = b1_oof_residual_distillation_loss_fp64(
                s_pred,
                t_pred,
                teacher_matured_ts_ns=mat_ts,
                decision_ts_ns=dec_ts,
                fm8_partition_ids=pids,
                era_tags=era,
            )
            assert n_act == 4 and float(lmap[17].item()) > 0.0, (
                "Matured active B1 distillation must produce positive loss"
            )
            lmap[17].backward()
            assert s_pred.grad is not None and float(s_pred.grad.abs().max().item()) > 0.0, (
                "Student must receive live grad"
            )
            assert t_pred.grad is None, "Teacher OOF prediction must be stop-grad detached"


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=3000),
    shift=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_f5_crps_pinball_monotonic_quantiles_and_nonnegative(
    seed: int, shift: float
) -> None:
    """Property #8: F5 19Q head emits monotonic quantiles and exact nonnegative CRPS/pinball."""
    with _restore_fp32_runtime():
        cfg = PretrainWorldModelConfig(
            family_id="F5", input_dim=8, latent_dim=8, num_horizons=3, seed=seed
        )
        engine = PretrainWorldModelEngine(cfg)
        b = _make_mixed_market_batch(
            n_us=4, n_cn=2, n_crypto=0, input_dim=8, num_horizons=3, seed=seed
        )
        out = engine(b)
        assert out.f5_quantiles is not None, "F5 must emit 19-quantile tensor"
        assert tuple(out.f5_quantiles.shape) == (6, 3, 19), (
            f"Unexpected F5 quantile shape: {tuple(out.f5_quantiles.shape)}"
        )
        diffs = out.f5_quantiles[:, :, 1:] - out.f5_quantiles[:, :, :-1]
        assert bool((diffs >= 0.0).all().item()), (
            f"Crossed quantiles detected: min diff={float(diffs.min().item())}"
        )

        # Exact reference pinball check & exact zero on perfect point-mass forecast.
        y = torch.full((4, 2), float(shift), dtype=torch.float32)
        q_perfect = y.unsqueeze(-1).expand(4, 2, 19).clone()
        pids = torch.tensor([17, 17, 17, 17], dtype=torch.int64)
        l_zero, n_act = quantile_crps_pinball_loss_fp64(q_perfect, y, fm8_partition_ids=pids)
        assert n_act == 8 and float(l_zero[17].item()) == 0.0, (
            f"Perfect forecast CRPS/pinball must be 0.0, got {l_zero[17].item()}"
        )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        q_raw = torch.randn((4, 2, 19), generator=gen, dtype=torch.float32)
        q_sorted = torch.sort(q_raw, dim=-1).values
        l_map, _ = quantile_crps_pinball_loss_fp64(q_sorted, y, fm8_partition_ids=pids)
        taus = np.asarray(CANONICAL_19Q_TAUS, dtype=np.float64)
        weights = np.asarray(CANONICAL_19Q_WEIGHTS, dtype=np.float64)
        weights = weights / weights.sum()
        err = y.numpy().astype(np.float64)[:, :, None] - q_sorted.numpy().astype(np.float64)
        pb = np.maximum(taus * err, (taus - 1.0) * err)
        ref = float((2.0 * (pb * weights[None, None, :]).sum(axis=-1)).mean())
        assert float(l_map[17].item()) >= 0.0, "CRPS/pinball loss must be nonnegative"
        assert math.isclose(float(l_map[17].item()), ref, rel_tol=1e-12, abs_tol=1e-12), (
            f"CRPS/pinball mismatch: got {l_map[17].item()} vs ref {ref}"
        )


# ---------------------------------------------------------------------------
# 6. SSL Objectives: Effective Rank, VICReg, MAE-Fin & Uncertainty Balancer
# ---------------------------------------------------------------------------


def test_effective_rank_bounds_and_collapse_detection() -> None:
    """Effective rank is 1.0 for rank-1 collapse, D for isotropic orthogonal, overflow-safe."""
    with _restore_fp32_runtime():
        v = torch.tensor([[1.0, 2.0, -1.0, 0.5]], dtype=torch.float64)
        scales = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=torch.float64)
        rank1 = scales @ v
        er1 = compute_effective_rank_fp64(rank1)
        assert math.isclose(er1, 1.0, abs_tol=1e-11), f"Rank-1 expected 1.0, got {er1}"

        # Constant shift invariance under center=True.
        er1_shifted = compute_effective_rank_fp64(rank1 + 1e7, center=True)
        assert math.isclose(er1_shifted, 1.0, abs_tol=1e-7), (
            f"Centered rank-1 should stay 1.0 under shift, got {er1_shifted}"
        )

        # Full-rank simplex-centered orthogonal rows -> exact effective rank D.
        eye_sym = torch.cat([torch.eye(4, dtype=torch.float64), -torch.eye(4, dtype=torch.float64)])
        er_full = compute_effective_rank_fp64(eye_sym)
        assert math.isclose(er_full, 4.0, abs_tol=1e-12), f"Isotropic expected 4.0, got {er_full}"

        # Overflow-safe dyadic prescaling at 1e150.
        er_huge = compute_effective_rank_fp64(eye_sym * 1e150)
        assert math.isclose(er_huge, 4.0, abs_tol=1e-11), f"Huge scale expected 4.0, got {er_huge}"

        # Constant / empty -> 0.0.
        assert compute_effective_rank_fp64(torch.ones((4, 4), dtype=torch.float64)) == 0.0, (
            "Zero-variance matrix must have effective_rank 0.0"
        )
        assert compute_effective_rank_fp64(torch.zeros((0, 4), dtype=torch.float64)) == 0.0, (
            "Empty matrix must have effective_rank 0.0"
        )


def test_mae_fin_deterministic_causal_block_mask_and_era_absent_invariance() -> None:
    """MAE-Fin block mask is deterministic, partition-independent, and never masks ERA_ABSENT."""
    with _restore_fp32_runtime():
        era_us = torch.tensor(
            [
                [1, 1, 0, 0, 1, -1, -1, 1],
                [0, 1, 1, 1, -1, 1, 0, 1],
                [1, 0, 1, -1, 1, 1, 1, 0],
            ],
            dtype=torch.int8,
        )
        ts_us = torch.tensor(
            [_TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY, _TS_2018_01_02_NS + 2 * NS_PER_DAY],
            dtype=torch.int64,
        )
        pids_us = torch.tensor([17, 17, 17], dtype=torch.int64)

        m1 = build_causal_block_feature_mask(
            era_us,
            fm8_partition_ids=pids_us,
            session_ts_ns=ts_us,
            mask_ratio=0.4,
            block_size=2,
            seed=123,
            step=7,
        )
        m2 = build_causal_block_feature_mask(
            era_us,
            fm8_partition_ids=pids_us,
            session_ts_ns=ts_us,
            mask_ratio=0.4,
            block_size=2,
            seed=123,
            step=7,
        )
        assert torch.equal(m1, m2), "MAE-Fin mask must be deterministic"
        assert not bool((m1 & (era_us == int(EraTag.ERA_ABSENT))).any().item()), (
            "ERA_ABSENT (-1) cells must NEVER be masked for reconstruction"
        )
        assert bool(m1.any().item()), "Expected at least one valid cell masked"

        # Prepending Crypto rows must leave US mask bit-exact identical!
        era_cr = torch.ones((4, 8), dtype=torch.int8)
        ts_cr = torch.full((4,), _TS_2020_06_01_NS, dtype=torch.int64)
        pids_cr = torch.full((4,), 52, dtype=torch.int64)
        m_both = build_causal_block_feature_mask(
            torch.cat([era_cr, era_us], dim=0),
            fm8_partition_ids=torch.cat([pids_cr, pids_us], dim=0),
            session_ts_ns=torch.cat([ts_cr, ts_us], dim=0),
            mask_ratio=0.4,
            block_size=2,
            seed=123,
            step=7,
        )
        assert torch.equal(m1, m_both[4:]), "Crypto rows shifted US deterministic MAE-Fin mask"


@settings(derandomize=True, database=None, max_examples=30, deadline=None)
@given(
    s_raw=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    raw_loss=st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_homoscedastic_balancer_clamped_bounds_and_exact_kendall(
    s_raw: float, raw_loss: float
) -> None:
    """Property #9: Kendall balancer clamps s_i in [-4, 4], matches formula, zeroes inactive."""
    with _restore_fp32_runtime():
        bal = HomoscedasticUncertaintyBalancer(("jepa", "inactive_task"), s_min=-4.0, s_max=4.0)
        with torch.no_grad():
            bal.log_vars[0] = float(s_raw)
            bal.log_vars[1] = -25.0
        l_jepa = torch.tensor(raw_loss, dtype=torch.float64)
        l_dead = torch.tensor(0.0, dtype=torch.float64)
        tot, receipts = bal.combine(
            raw_losses={"jepa": l_jepa, "inactive_task": l_dead},
            active_counts={"jepa": (4, 8), "inactive_task": (0, 8)},
            effective_ranks={"jepa": 3.25, "inactive_task": 0.0},
        )
        s_clamped = max(-4.0, min(4.0, float(torch.tensor(s_raw, dtype=torch.float32).item())))
        expected_w = 0.5 * math.exp(-s_clamped)
        expected_wl = expected_w * raw_loss + 0.5 * s_clamped
        assert receipts["jepa"].log_var == s_clamped, "Clamped log_var mismatch"
        assert math.isclose(receipts["jepa"].weight, expected_w, rel_tol=1e-12), (
            "Task weight mismatch"
        )
        assert math.isclose(float(tot.item()), expected_wl, rel_tol=1e-12, abs_tol=1e-12), (
            f"Kendall loss mismatch: {tot.item()} vs {expected_wl}"
        )
        assert float(tot.item()) >= -2.0 - 1e-12, (
            f"Bounded Kendall loss fell below -2.0: {tot.item()}"
        )
        assert receipts["inactive_task"].weighted_loss == 0.0, (
            "Inactive task must contribute exact 0.0"
        )
        assert receipts["inactive_task"].weight == 0.0, "Inactive task weight must be exact 0.0"
        tot.backward()
        assert bal.log_vars.grad is not None, "Expected non-None log_vars grad"
        assert float(bal.log_vars.grad[1].item()) == 0.0, (
            "Inactive task must produce exact 0.0 grad on its log_var"
        )


# ---------------------------------------------------------------------------
# 7. WSD LR Schedule, Purged/Embargoed Multi-Era Curriculum Sampler & SNR Check
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    total_steps=st.integers(min_value=1, max_value=60),
    warmup_frac=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    decay_frac=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    min_lr_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    decay_style=st.sampled_from(("linear", "cosine", "sqrt")),
)
def test_hypothesis_wsd_lr_multiplier_bounds_and_monotonicity(
    total_steps: int,
    warmup_frac: float,
    decay_frac: float,
    min_lr_ratio: float,
    decay_style: str,
) -> None:
    """Property #10: WSD multiplier stays strictly in [min_lr_ratio, 1.0] & piecewise monotone."""
    vals = [
        build_wsd_lr_multiplier(
            s,
            total_steps,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
            decay_style=decay_style,  # type: ignore[arg-type]
        )
        for s in range(total_steps + 1)
    ]
    for s, v in enumerate(vals):
        assert math.isfinite(v), f"Non-finite WSD value at step {s}"
        assert min_lr_ratio <= v <= 1.0, (
            f"WSD value {v} outside [{min_lr_ratio}, 1.0] at step {s}/{total_steps}"
        )
        u = s / total_steps
        if warmup_frac <= u <= 1.0 - decay_frac:
            assert v == 1.0, f"Expected exact 1.0 in stable phase at u={u}, got {v}"
    for s in range(total_steps):
        u_lo = s / total_steps
        u_hi = (s + 1) / total_steps
        if u_hi <= warmup_frac:
            assert vals[s] <= vals[s + 1] + 1e-15, (
                f"Warmup not non-decreasing: {vals[s]} -> {vals[s + 1]}"
            )
        if u_lo >= 1.0 - decay_frac:
            assert vals[s] >= vals[s + 1] - 1e-15, (
                f"Decay not non-increasing: {vals[s]} -> {vals[s + 1]}"
            )


def test_wsd_lr_multiplier_rejects_invalid_args() -> None:
    """WSD schedule rejects bools, negative steps, step > total_steps, warmup+decay > 1."""
    with pytest.raises(TypeError, match="exact integer"):
        build_wsd_lr_multiplier(True, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="total_steps"):
        build_wsd_lr_multiplier(0, 0)
    with pytest.raises(ValueError, match="step"):
        build_wsd_lr_multiplier(11, 10)
    with pytest.raises(ValueError, match="warmup_frac \\+ decay_frac"):
        build_wsd_lr_multiplier(1, 10, warmup_frac=0.6, decay_frac=0.5)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        build_wsd_lr_multiplier(1, 10, min_lr_ratio=1.2)
    with pytest.raises(ValueError, match="decay_style"):
        build_wsd_lr_multiplier(1, 10, decay_style="cubic")  # type: ignore[arg-type]


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    window_len=st.integers(min_value=2, max_value=5),
    horizon_days=st.integers(min_value=1, max_value=6),
    embargo_days=st.integers(min_value=0, max_value=5),
    seed=st.integers(min_value=1, max_value=2000),
)
def test_hypothesis_curriculum_sampler_purge_embargo_zero_overlap(
    window_len: int, horizon_days: int, embargo_days: int, seed: int
) -> None:
    """Property #11: Every sampled training window obeys label_mat < val_start - embargo."""
    n_cent = 25
    n_mod = 25
    ts_cent = np.array([_TS_1960_01_04_NS + i * NS_PER_DAY for i in range(n_cent)], dtype=np.int64)
    ts_mod = np.array(
        [MODERN_2000_START_TS_NS + i * NS_PER_DAY for i in range(n_mod)], dtype=np.int64
    )
    horizon_ns = horizon_days * NS_PER_DAY
    embargo_ns = embargo_days * NS_PER_DAY
    # Place validation start near the end of ts_mod so the last few modern sessions MUST purge.
    val_start_ns = int(ts_mod[-6])

    s_1926 = CurriculumSessionStream(
        dataset_world=DATASET_WORLD_1926,
        session_ts_ns=np.concatenate([ts_cent, ts_mod]),
        label_mat_ts_ns=np.concatenate([ts_cent, ts_mod]) + horizon_ns,
        fm8_partition_ids=np.full(n_cent + n_mod, 17, dtype=np.int64),
        realized_vol_past=np.linspace(0.01, 0.08, n_cent + n_mod, dtype=np.float64),
    )
    # Intentionally overlap ts_mod inside V15_2000_HOY to test anti-double-count deduplication!
    s_2000 = CurriculumSessionStream(
        dataset_world=DATASET_WORLD_2000,
        session_ts_ns=ts_mod.copy(),
        label_mat_ts_ns=ts_mod.copy() + horizon_ns,
        fm8_partition_ids=np.full(n_mod, 17, dtype=np.int64),
        realized_vol_past=np.linspace(0.02, 0.09, n_mod, dtype=np.float64),
        has_encyclopedia_overlay=np.ones(n_mod, dtype=np.bool_),
    )
    cfg = MultiEraCurriculumConfig(
        window_len=window_len,
        val_start_ts_ns=val_start_ns,
        embargo_ns=embargo_ns,
        deduplicate_overlap=True,
        seed=seed,
    )
    sampler = MultiEraCurriculumSampler([s_1926, s_2000], cfg)
    cutoff = val_start_ns - embargo_ns
    assert sampler.audit_receipt.n_deduplicated_sessions == n_mod, (
        f"Expected {n_mod} overlapping 2000+ sessions deduplicated, "
        f"got {sampler.audit_receipt.n_deduplicated_sessions}"
    )
    assert sampler.audit_receipt.max_retained_label_mat_ts_ns < cutoff, (
        "Audit receipt max_retained_label_mat_ts_ns violated purge+embargo cutoff"
    )
    assert sampler.audit_receipt.max_retained_label_mat_ts_ns < SEAL_CUTOFF_TS_NS, (
        "Audit receipt violated Mode A seal"
    )

    for step in (0, 5, 19):
        cb = sampler.sample_batch(batch_size=8, step=step, total_steps=20)
        assert len(cb.windows) == 8, "Batch size mismatch"
        for win in cb.windows:
            assert len(win.session_ts_ns) == window_len, "Window length mismatch"
            assert win.fm8_partition_id in LEGAL_FM8_PARTITION_IDS, "Illegal FM-8 partition"
            assert bool(np.all(np.diff(win.session_ts_ns) > 0)), "Window not strictly chronological"
            assert int(win.label_mat_ts_ns.max()) < cutoff, (
                f"Purge/embargo breach: {int(win.label_mat_ts_ns.max())} >= {cutoff}"
            )
            assert int(win.label_mat_ts_ns.max()) < SEAL_CUTOFF_TS_NS, "Mode A seal breach"


def test_curriculum_sampler_3_phase_wsd_weights_and_causal_past_only_vol() -> None:
    """Phase 1=century macro, Phase 2=causal past-only vol balanced, Phase 3=recent era decay."""
    n_cent = 40
    n_mod = 40
    ts_cent = np.array([_TS_1960_01_04_NS + i * NS_PER_DAY for i in range(n_cent)], dtype=np.int64)
    ts_mod = np.array(
        [MODERN_2000_START_TS_NS + i * NS_PER_DAY for i in range(n_mod)], dtype=np.int64
    )
    ts_all = np.concatenate([ts_cent, ts_mod])
    rng = np.random.default_rng(42)
    vol_base = np.abs(rng.normal(0.015, 0.005, size=n_cent + n_mod)).astype(np.float64)
    vol_base[60:70] = 0.12  # Late crisis cluster

    overlay = np.zeros(n_cent + n_mod, dtype=np.bool_)
    overlay[n_cent:] = True
    s_base = CurriculumSessionStream(
        dataset_world=DATASET_WORLD_1926,
        session_ts_ns=ts_all,
        label_mat_ts_ns=ts_all + NS_PER_DAY,
        fm8_partition_ids=np.full(n_cent + n_mod, 17, dtype=np.int64),
        realized_vol_past=vol_base,
        has_encyclopedia_overlay=overlay,
    )
    cfg = MultiEraCurriculumConfig(
        window_len=4,
        val_start_ts_ns=int(ts_all[-1]) + 10 * NS_PER_DAY,
        embargo_ns=NS_PER_DAY,
        warmup_frac=0.2,
        decay_frac=0.2,
        seed=99,
    )
    sampler_base = MultiEraCurriculumSampler([s_base], cfg)

    assert sampler_base.resolve_phase(0, 100) == CurriculumPhase.WARMUP_MACRO_VOL, (
        "Phase 1 mismatch"
    )
    assert sampler_base.resolve_phase(50, 100) == CurriculumPhase.STABLE_REGIME_BALANCED, (
        "Phase 2 mismatch"
    )
    assert sampler_base.resolve_phase(95, 100) == CurriculumPhase.DECAY_RECENT_ERA, (
        "Phase 3 mismatch"
    )

    p1 = sampler_base.compute_window_probabilities(CurriculumPhase.WARMUP_MACRO_VOL)
    p3 = sampler_base.compute_window_probabilities(CurriculumPhase.DECAY_RECENT_ERA)
    is_modern = np.array(
        [int(w.session_ts_ns[-1]) >= MODERN_2000_START_TS_NS for w in sampler_base.windows]
    )
    assert float(p1[~is_modern].sum()) > float(p3[~is_modern].sum()) + 0.15, (
        "Phase 1 must allocate strictly more probability mass to century macro era than Phase 3"
    )
    assert float(p3[is_modern].sum()) > 0.70, (
        f"Phase 3 must concentrate on recent modern era: got {float(p3[is_modern].sum())}"
    )

    # STRICT ZERO-LOOKAHEAD PROOF FOR PHASE 2 CAUSAL VOLATILITY SCORES:
    # Perturb realized_vol_past for ALL indices >= split_idx (50) by +100x; every window
    # starting strictly BEFORE split_idx (start_ts <= ts_all[50] -> only reads indices < start)
    # MUST retain bit-exact identical causal tercile AND unnormalized Phase-2 score!
    split_idx = 50
    vol_future_mut = vol_base.copy()
    vol_future_mut[split_idx:] = 99.0
    s_mut = CurriculumSessionStream(
        dataset_world=DATASET_WORLD_1926,
        session_ts_ns=ts_all,
        label_mat_ts_ns=ts_all + NS_PER_DAY,
        fm8_partition_ids=np.full(n_cent + n_mod, 17, dtype=np.int64),
        realized_vol_past=vol_future_mut,
        has_encyclopedia_overlay=overlay,
    )
    sampler_mut = MultiEraCurriculumSampler([s_mut], cfg)
    scores_base = sampler_base.compute_unnormalized_scores(CurriculumPhase.STABLE_REGIME_BALANCED)
    scores_mut = sampler_mut.compute_unnormalized_scores(CurriculumPhase.STABLE_REGIME_BALANCED)
    split_ts = int(ts_all[split_idx])
    for idx, win in enumerate(sampler_base.windows):
        if int(win.session_ts_ns[0]) <= split_ts:
            assert win.causal_vol_regime == sampler_mut.windows[idx].causal_vol_regime, (
                f"Window {idx} causal vol regime leaked future volatility!"
            )
            assert float(scores_base[idx]) == float(scores_mut[idx]), (
                f"Window {idx} Phase-2 unnormalized score leaked future volatility!"
            )


def test_curriculum_sampler_rejects_post_seal_chimeras_and_bad_containers() -> None:
    """Sampler fails closed on post-seal clocks, inverted maturity, Chimeras, bad containers."""
    ts = np.array([_TS_2018_01_02_NS + i * NS_PER_DAY for i in range(6)], dtype=np.int64)
    vol = np.full(6, 0.02, dtype=np.float64)
    pids = np.full(6, 17, dtype=np.int64)

    with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
        CurriculumSessionStream(
            dataset_world=DATASET_WORLD_2000,
            session_ts_ns=np.append(ts, SEAL_CUTOFF_TS_NS),
            label_mat_ts_ns=np.append(ts, SEAL_CUTOFF_TS_NS),
            fm8_partition_ids=np.full(7, 17, dtype=np.int64),
            realized_vol_past=np.full(7, 0.02, dtype=np.float64),
        )

    with pytest.raises(ValueError, match="label_mat_ts_ns"):
        CurriculumSessionStream(
            dataset_world=DATASET_WORLD_2000,
            session_ts_ns=ts,
            label_mat_ts_ns=ts - NS_PER_DAY,
            fm8_partition_ids=pids,
            realized_vol_past=vol,
        )

    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        CurriculumSessionStream(
            dataset_world=DATASET_WORLD_2000,
            session_ts_ns=ts,
            label_mat_ts_ns=ts + NS_PER_DAY,
            fm8_partition_ids=np.full(6, 19, dtype=np.int64),
            realized_vol_past=vol,
        )

    with pytest.raises(TypeError, match="UserList"):
        CurriculumSessionStream(
            dataset_world=DATASET_WORLD_2000,
            session_ts_ns=collections.UserList(ts.tolist()),  # type: ignore[arg-type]
            label_mat_ts_ns=ts + NS_PER_DAY,
            fm8_partition_ids=pids,
            realized_vol_past=vol,
        )

    with pytest.raises(TypeError, match="strict bool"):
        CurriculumSessionStream(
            dataset_world=DATASET_WORLD_1926,
            session_ts_ns=ts,
            label_mat_ts_ns=ts + NS_PER_DAY,
            fm8_partition_ids=pids,
            realized_vol_past=vol,
            allow_pre_1926=1,  # type: ignore[arg-type]
        )

    valid_stream = CurriculumSessionStream(
        dataset_world=DATASET_WORLD_2000,
        session_ts_ns=ts,
        label_mat_ts_ns=ts + NS_PER_DAY,
        fm8_partition_ids=pids,
        realized_vol_past=vol,
    )
    with pytest.raises(ValueError, match="zero eligible training windows"):
        MultiEraCurriculumSampler(
            [valid_stream],
            MultiEraCurriculumConfig(
                window_len=4, val_start_ts_ns=int(ts[2]), embargo_ns=NS_PER_DAY
            ),
        )


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    noise_scale=st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False),
    const_shift=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=2000),
)
def test_hypothesis_snr_r2_ceiling_check_exact_fp64_and_alarm(
    noise_scale: float, const_shift: float, seed: int
) -> None:
    """Property #12: snr_r2_ceiling_check matches exact FP64 R^2 under shifts & alarms cleanly."""
    with _restore_fp32_runtime():
        rng = np.random.default_rng(seed)
        sig = rng.normal(0.0, 1.0, size=64)
        noise = rng.normal(0.0, noise_scale, size=64)
        y_true = sig + noise + const_shift
        y_pred = sig + const_shift
        # Append 4 ERA_ABSENT (-1) garbage rows that MUST be excluded.
        era = np.array(
            [1] * 32 + [0] * 32 + [-1] * 4, dtype=np.int8
        )  # Both FRESH (+1) & STALE_PIT (0) active!
        y_true_ext = np.concatenate([y_true, np.array([np.nan, 1e12, -1e12, np.inf])])
        y_pred_ext = np.concatenate([y_pred, np.array([0.0, np.nan, 0.0, 0.0])])

        diag = snr_r2_ceiling_check(
            y_true_ext, y_pred_ext, era_tags=era, max_plausible_r2=0.15, head_kind="return"
        )
        yc = (sig + noise) - float(np.mean(sig + noise))
        sst = float(np.sum(yc * yc))
        sse = float(np.sum(noise * noise))
        ref_r2 = 1.0 - sse / sst
        assert diag.n_active == 64, f"Expected 64 active (FRESH+STALE_PIT), got {diag.n_active}"
        assert math.isclose(diag.r2_fp64, ref_r2, abs_tol=1e-7), (
            f"Shift-invariant FP64 R^2 mismatch: {diag.r2_fp64} vs {ref_r2}"
        )
        assert diag.leakage_alarm is (diag.r2_fp64 > 0.15), "leakage_alarm flag inconsistent"
        if diag.leakage_alarm:
            with pytest.raises(ValueError, match="SNR_R2_CEILING_EXCEEDED"):
                snr_r2_ceiling_check(
                    y_true_ext,
                    y_pred_ext,
                    era_tags=era,
                    max_plausible_r2=0.15,
                    fail_on_alarm=True,
                )


# ---------------------------------------------------------------------------
# 8. End-to-End Deterministic Convergence Across ALL 5 Families (F1..F5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", CANONICAL_FIVE_FAMILIES)
def test_e2e_deterministic_convergence_all_five_families_f1_to_f5(family_id: str) -> None:
    """Real pure-FP32 AdamW + WSD + EMA training reduces loss monotonically with eff_rank > 1."""
    with _restore_fp32_runtime():
        total_steps = 20

        def _run_once() -> tuple[list[float], list[float], list[float], PretrainWorldModelEngine]:
            cfg = PretrainWorldModelConfig(
                family_id=family_id,
                input_dim=8,
                latent_dim=8,
                hidden_dim=32,
                num_horizons=3,
                num_tools=6,
                use_uncertainty_balancer=True,
                seed=42,
            )
            engine = PretrainWorldModelEngine(cfg)
            opt = torch.optim.AdamW(engine.parameters(), lr=8e-3, weight_decay=0.0)
            batch = _make_mixed_market_batch(
                n_us=8, n_cn=6, n_crypto=6, input_dim=8, num_horizons=3, seed=42, step=0
            )
            losses: list[float] = []
            raw_losses: list[float] = []
            eff_ranks: list[float] = []
            for s in range(total_steps):
                res = engine.train_step(
                    batch,
                    opt,
                    step=s,
                    total_steps=total_steps,
                    base_lr=8e-3,
                    warmup_frac=0.10,
                    decay_frac=0.20,
                    min_lr_ratio=0.10,
                    max_grad_norm=2.0,
                )
                lv = float(res.output.total_loss.item())
                assert math.isfinite(lv), f"{family_id} step {s} loss non-finite: {lv}"
                assert math.isfinite(res.output.raw_total_loss_fp64), (
                    f"{family_id} step {s} raw_loss non-finite"
                )
                assert res.output.effective_rank > 1.0, (
                    f"{family_id} step {s} collapsed: eff_rank={res.output.effective_rank}"
                )
                if family_id == "F2":
                    norms = torch.linalg.vector_norm(
                        res.output.context_latents.reshape(-1, 2).to(torch.float64), dim=-1
                    )
                    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5, rtol=0.0), (
                        f"F2 step {s} lost SO(2) unit norm"
                    )
                if family_id == "F4":
                    assert min(res.output.router_entropy_by_partition.values()) > 0.45, (
                        f"F4 step {s} router entropy collapsed: "
                        f"{res.output.router_entropy_by_partition}"
                    )
                if family_id == "F5":
                    assert res.output.f5_quantiles is not None, "Expected F5 quantiles tensor"
                    qdiff = res.output.f5_quantiles[:, :, 1:] - res.output.f5_quantiles[:, :, :-1]
                    assert bool((qdiff >= 0.0).all().item()), f"F5 step {s} crossed quantiles"
                losses.append(lv)
                raw_losses.append(res.output.raw_total_loss_fp64)
                eff_ranks.append(res.output.effective_rank)
            return losses, raw_losses, eff_ranks, engine

        losses_a, raw_a, ranks_a, eng_a = _run_once()
        losses_b, raw_b, ranks_b, _ = _run_once()

        # Bit-exact determinism across independent runs.
        assert losses_a == losses_b, f"{family_id} non-deterministic total_loss trajectory"
        assert raw_a == raw_b, f"{family_id} non-deterministic raw_loss trajectory"
        assert ranks_a == ranks_b, f"{family_id} non-deterministic effective_rank trajectory"

        # Strict monotonic decrease of total SSL objective + substantial drop in raw physics loss.
        for s in range(total_steps - 1):
            assert losses_a[s + 1] <= losses_a[s] + 1e-4, (
                f"{family_id} total_loss rose at step {s}->{s + 1}: "
                f"{losses_a[s]:.6f} -> {losses_a[s + 1]:.6f}"
            )
        assert losses_a[-1] < losses_a[0] - 0.15, (
            f"{family_id} insufficient total_loss drop: {losses_a[0]:.6f} -> {losses_a[-1]:.6f}"
        )
        assert raw_a[-1] < raw_a[0] * 0.70, (
            f"{family_id} insufficient raw physics loss drop: {raw_a[0]:.6f} -> {raw_a[-1]:.6f}"
        )
        assert min(ranks_a) > 1.5, f"{family_id} effective_rank too low: min={min(ranks_a):.3f}"

        for pname, p in eng_a.named_parameters():
            assert p.dtype == torch.float32, f"{family_id}.{pname} drifted from float32"
            assert bool(torch.isfinite(p).all().item()), f"{family_id}.{pname} non-finite"


def test_per_task_fp64_telemetry_receipt_complete_fields() -> None:
    """Task telemetry receipt records exact finite FP64 metrics per task and per FM-8 partition."""
    with _restore_fp32_runtime():
        engine = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F5", input_dim=8, latent_dim=8, num_horizons=3)
        )
        batch = _make_mixed_market_batch(n_us=6, n_cn=4, n_crypto=4, input_dim=8, num_horizons=3)
        out = engine(batch)
        expected_tasks = {
            "jepa",
            "vicreg",
            "obs_physics",
            "mae_fin",
            "f5_crps_quantiles",
            "f5_b1_distill",
        }
        assert expected_tasks.issubset(set(out.task_telemetry.keys())), (
            f"Missing telemetry keys: {expected_tasks - set(out.task_telemetry.keys())}"
        )
        for name, tel in out.task_telemetry.items():
            assert tel.task_name == name, "Telemetry task_name mismatch"
            assert isinstance(tel.raw_loss, float) and math.isfinite(tel.raw_loss), (
                f"{name}.raw_loss invalid"
            )
            assert isinstance(tel.weight, float) and tel.weight >= 0.0, f"{name}.weight invalid"
            assert isinstance(tel.weighted_loss, float) and math.isfinite(tel.weighted_loss), (
                f"{name}.weighted_loss invalid"
            )
            assert 0.0 <= tel.active_fraction <= 1.0, f"{name}.active_fraction out of [0, 1]"
            assert tel.effective_rank >= 0.0 and math.isfinite(tel.effective_rank), (
                f"{name}.effective_rank invalid"
            )
        assert set(out.per_partition_telemetry.keys()) == {17, 35, 52}, (
            f"Unexpected partition telemetry keys: {set(out.per_partition_telemetry.keys())}"
        )


def test_vicreg_within_partition_zero_cross_market_bleed() -> None:
    """Within-partition FM-8 VICReg prevents Crypto variance from touching US loss or grad."""
    with _restore_fp32_runtime():
        gen = torch.Generator(device="cpu").manual_seed(91)
        z_base = torch.randn((8, 6), generator=gen, dtype=torch.float32)
        pids = torch.tensor([17, 17, 17, 17, 52, 52, 52, 52], dtype=torch.int64)

        z1 = z_base.clone().requires_grad_(True)
        v1 = vicreg_anticollapse_loss_fp64(z1, fm8_partition_ids=pids)
        v1.total_anticollapse_loss.backward()
        assert z1.grad is not None, "Expected z1.grad"
        us_g1 = z1.grad[:4].detach().clone()

        z2_data = z_base.clone()
        z2_data[4:] = z2_data[4:] * 1e6 + 5e5
        z2 = z2_data.requires_grad_(True)
        v2 = vicreg_anticollapse_loss_fp64(z2, fm8_partition_ids=pids)
        v2.total_anticollapse_loss.backward()
        assert z2.grad is not None, "Expected z2.grad"
        assert torch.equal(us_g1, z2.grad[:4]), "Crypto variance bled into US VICReg gradient"


def test_all_era_absent_batch_produces_zero_loss_and_zero_grad() -> None:
    """A 100% ERA_ABSENT (-1) batch (even filled with NaN) yields exact 0.0 loss & grad."""
    with _restore_fp32_runtime():
        b = _make_mixed_market_batch(n_us=4, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)
        all_abs_ctx = torch.full_like(b.context_era_tags, int(EraTag.ERA_ABSENT))
        assert b.observable_era_tags is not None, "Expected observable_era_tags"
        assert b.f5_quantile_era_tags is not None, "Expected f5_quantile_era_tags"
        assert b.b1_teacher_era_tags is not None, "Expected b1_teacher_era_tags"
        all_abs_obs = torch.full_like(b.observable_era_tags, int(EraTag.ERA_ABSENT))
        all_abs_q = torch.full_like(b.f5_quantile_era_tags, int(EraTag.ERA_ABSENT))
        all_abs_b1 = torch.full_like(b.b1_teacher_era_tags, int(EraTag.ERA_ABSENT))
        ctx_nan = torch.full_like(b.context_features, float("nan")).requires_grad_(True)
        b_abs = replace(
            b,
            context_features=ctx_nan,
            target_features=torch.full_like(b.target_features, float("nan")),
            context_era_tags=all_abs_ctx,
            target_era_tags=all_abs_ctx,
            observable_targets=torch.full_like(b.observable_targets, float("nan")),  # type: ignore[arg-type]
            observable_era_tags=all_abs_obs,
            f5_quantile_targets=torch.full_like(b.f5_quantile_targets, float("nan")),  # type: ignore[arg-type]
            f5_quantile_era_tags=all_abs_q,
            b1_teacher_oof_pred=torch.full_like(b.b1_teacher_oof_pred, float("nan")),  # type: ignore[arg-type]
            b1_teacher_era_tags=all_abs_b1,
        )
        for fam in CANONICAL_FIVE_FAMILIES:
            eng = PretrainWorldModelEngine(
                PretrainWorldModelConfig(family_id=fam, input_dim=8, latent_dim=8, num_horizons=3)
            )
            out = eng(b_abs)
            assert float(out.total_loss.item()) == 0.0, f"{fam} all-absent loss must be 0.0"
            assert out.raw_total_loss_fp64 == 0.0, f"{fam} all-absent raw loss must be 0.0"
            assert float(out.context_latents.abs().max().item()) == 0.0, (
                f"{fam} all-absent latents must be 0.0"
            )


def test_f5_b1_distillation_post_seal_rejected_even_on_era_absent_rows() -> None:
    """Defense-in-depth Layer 1: post-seal timestamps fail closed even when EraTag == -1."""
    with _restore_fp32_runtime():
        s_pred = torch.zeros((2, 2), dtype=torch.float32)
        t_pred = torch.zeros((2, 2), dtype=torch.float32)
        dec_ts = torch.tensor([_TS_2020_06_01_NS, _TS_2020_06_01_NS], dtype=torch.int64)
        mat_ts = torch.tensor(
            [_TS_2020_06_01_NS - NS_PER_DAY, SEAL_CUTOFF_TS_NS], dtype=torch.int64
        )
        era_abs = torch.full((2, 2), int(EraTag.ERA_ABSENT), dtype=torch.int8)
        with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
            b1_oof_residual_distillation_loss_fp64(
                s_pred,
                t_pred,
                teacher_matured_ts_ns=mat_ts,
                decision_ts_ns=dec_ts,
                fm8_partition_ids=[17, 17],
                era_tags=era_abs,
            )


def test_balancer_disabled_uses_exact_fixed_recipe_weights() -> None:
    """`use_uncertainty_balancer=False` computes exact recipe-weighted sum without Kendall shift."""
    with _restore_fp32_runtime():
        eng = PretrainWorldModelEngine(
            PretrainWorldModelConfig(
                family_id="F1",
                input_dim=8,
                latent_dim=8,
                num_horizons=3,
                use_uncertainty_balancer=False,
            )
        )
        b = _make_mixed_market_batch(n_us=6, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)
        out = eng(b)
        manual_sum = sum(
            t.raw_loss * t.weight for t in out.task_telemetry.values() if t.n_active > 0
        )
        assert math.isclose(float(out.total_loss.item()), manual_sum, rel_tol=1e-6, abs_tol=1e-6), (
            f"Fixed-weight sum mismatch: {out.total_loss.item()} vs {manual_sum}"
        )


def test_curriculum_sampler_cpcv_post_val_embargo() -> None:
    """Interior CPCV fold retains strictly pre-val AND strictly post-val-plus-embargo windows."""
    ts = np.array([MODERN_2000_START_TS_NS + i * NS_PER_DAY for i in range(40)], dtype=np.int64)
    strm = CurriculumSessionStream(
        dataset_world=DATASET_WORLD_2000,
        session_ts_ns=ts,
        label_mat_ts_ns=ts + 2 * NS_PER_DAY,
        fm8_partition_ids=np.full(40, 17, dtype=np.int64),
        realized_vol_past=np.linspace(0.01, 0.05, 40, dtype=np.float64),
    )
    val_start = int(ts[16])
    val_end = int(ts[22])
    emb = 3 * NS_PER_DAY
    sampler = MultiEraCurriculumSampler(
        [strm],
        MultiEraCurriculumConfig(
            window_len=3,
            val_start_ts_ns=val_start,
            val_end_ts_ns=val_end,
            embargo_ns=emb,
            allow_post_val_windows=True,
        ),
    )
    has_pre = False
    has_post = False
    for w in sampler.windows:
        if int(w.label_mat_ts_ns.max()) < val_start - emb:
            has_pre = True
        elif int(w.session_ts_ns.min()) > val_end + emb:
            has_post = True
        else:
            raise AssertionError(
                f"Window leaked into purge/val/embargo gap: "
                f"[{int(w.session_ts_ns.min())}, {int(w.label_mat_ts_ns.max())}]"
            )
    assert has_pre and has_post, (
        f"Expected both pre and post windows: pre={has_pre}, post={has_post}"
    )


def test_curriculum_sampler_pre_1926_consistency_and_flat_vol_mid_regime() -> None:
    """Sampler rejects pre-1926 stream when config disallows it; flat vol maps to 'mid'."""
    ts_pre = np.array([_TS_1900_01_01_NS + i * NS_PER_DAY for i in range(10)], dtype=np.int64)
    strm_pre = CurriculumSessionStream(
        dataset_world=DATASET_WORLD_1926,
        session_ts_ns=ts_pre,
        label_mat_ts_ns=ts_pre + NS_PER_DAY,
        fm8_partition_ids=np.full(10, 17, dtype=np.int64),
        realized_vol_past=np.full(10, 0.02, dtype=np.float64),
        allow_pre_1926=True,
    )
    with pytest.raises(ValueError, match="pre-1926"):
        MultiEraCurriculumSampler(
            [strm_pre],
            MultiEraCurriculumConfig(
                window_len=3,
                val_start_ts_ns=MODERN_2000_START_TS_NS,
                allow_pre_1926=False,
            ),
        )
    ok_sampler = MultiEraCurriculumSampler(
        [strm_pre],
        MultiEraCurriculumConfig(
            window_len=3,
            val_start_ts_ns=int(ts_pre[-1]) + 5 * NS_PER_DAY,
            allow_pre_1926=True,
        ),
    )
    assert all(w.causal_vol_regime == "mid" for w in ok_sampler.windows), (
        "Constant flat volatility should classify strictly into 'mid' regime via mid-rank"
    )


def test_row_valid_mask_padding_allowed_but_post_seal_still_rejected() -> None:
    """Masked rows allow PADDING_TS_NS + fm8=-1, yet post-seal clocks still fail closed."""
    with _restore_fp32_runtime():
        eng = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8, num_horizons=3)
        )
        b = _make_mixed_market_batch(n_us=4, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)
        rm = torch.tensor([True, True, True, False], dtype=torch.bool)
        pids_pad = b.fm8_partition_ids.clone()
        pids_pad[3] = INACTIVE_FM8_PARTITION_ID
        ctx_ts_pad = b.context_ts_ns.clone()
        ctx_ts_pad[3] = PADDING_TS_NS
        tgt_ts_pad = b.target_ts_ns.clone()
        tgt_ts_pad[3] = PADDING_TS_NS
        assert b.target_obs_ts_ns is not None, "Expected target_obs_ts_ns"
        obs_ts_pad = b.target_obs_ts_ns.clone()
        obs_ts_pad[3] = PADDING_TS_NS
        out = eng(
            replace(
                b,
                fm8_partition_ids=pids_pad,
                context_ts_ns=ctx_ts_pad,
                target_ts_ns=tgt_ts_pad,
                target_obs_ts_ns=obs_ts_pad,
                row_valid_mask=rm,
            )
        )
        assert float(out.context_latents[3].abs().max().item()) == 0.0, (
            "Padded inactive row must emit exact 0.0 latent"
        )

        # Hidden post-seal timestamp inside inactive row MUST STILL raise SealViolationError!
        ctx_ts_leak = ctx_ts_pad.clone()
        ctx_ts_leak[3] = SEAL_CUTOFF_TS_NS
        with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
            eng(
                replace(
                    b,
                    fm8_partition_ids=pids_pad,
                    context_ts_ns=ctx_ts_leak,
                    target_ts_ns=tgt_ts_pad,
                    target_obs_ts_ns=obs_ts_pad,
                    row_valid_mask=rm,
                )
            )


# ---------------------------------------------------------------------------
# 10. Pass 2 Adversarial Audit Closure Tests (#2534 & #2537)
# ---------------------------------------------------------------------------


def test_pass2_p0_1_enabled_false_and_non_f5_validate_optional_fields() -> None:
    """P0-1 / CARBON-C4F-P0-3: optional batch tensors/timestamps fail closed even when bypassed."""
    with _restore_fp32_runtime():
        ts_ok = torch.tensor([_TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY], dtype=torch.int64)
        base = PretrainWorldModelBatch(
            context_features=torch.randn(2, 8),
            target_features=torch.randn(2, 8),
            fm8_partition_ids=torch.tensor([17, 17], dtype=torch.int64),
            context_ts_ns=ts_ok,
            target_ts_ns=ts_ok + NS_PER_DAY,
            context_era_tags=torch.ones(2, 8, dtype=torch.int8),
            target_era_tags=torch.ones(2, 8, dtype=torch.int8),
        )
        engines = [
            PretrainWorldModelEngine(
                PretrainWorldModelConfig(
                    family_id="F5",
                    input_dim=8,
                    hidden_dim=16,
                    latent_dim=8,
                    num_horizons=3,
                    enabled=False,
                )
            ),
            PretrainWorldModelEngine(
                PretrainWorldModelConfig(
                    family_id="F1",
                    input_dim=8,
                    hidden_dim=16,
                    latent_dim=8,
                    num_horizons=3,
                    enabled=True,
                )
            ),
            PretrainWorldModelEngine(
                PretrainWorldModelConfig(
                    family_id="F2",
                    input_dim=8,
                    hidden_dim=16,
                    latent_dim=8,
                    num_horizons=3,
                    enabled=False,
                )
            ),
        ]
        for eng in engines:
            with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
                eng(
                    replace(
                        base,
                        target_obs_ts_ns=torch.tensor(
                            [SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS + NS_PER_DAY], dtype=torch.int64
                        ),
                    )
                )
            with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
                eng(replace(base, batch_max_train_ts_ns=int(SEAL_CUTOFF_TS_NS)))
            with pytest.raises(ValueError, match="OBSERVABLE_CAUSALITY_VIOLATION"):
                eng(replace(base, target_obs_ts_ns=ts_ok))
            with pytest.raises(ValueError, match="OBSERVABLE_CAUSALITY_VIOLATION"):
                eng(replace(base, observable_targets=torch.randn(2, NUM_HIGH_SNR_OBSERVABLES)))
            with pytest.raises(ValueError, match="OBSERVABLE_MATURITY_VIOLATION"):
                eng(
                    replace(
                        base,
                        observable_targets=torch.randn(2, NUM_HIGH_SNR_OBSERVABLES),
                        target_obs_ts_ns=ts_ok + NS_PER_DAY,
                    )
                )
            with pytest.raises(TypeError, match="V15 #1934"):
                eng(
                    replace(
                        base,
                        observable_targets=torch.randn(
                            2, NUM_HIGH_SNR_OBSERVABLES, dtype=torch.bfloat16
                        ),
                        target_obs_ts_ns=ts_ok + NS_PER_DAY,
                        batch_max_train_ts_ns=int(ts_ok[-1].item()) + 2 * NS_PER_DAY,
                    )
                )
            with pytest.raises(TypeError, match="observable_targets must be torch.Tensor"):
                eng(
                    replace(
                        base,
                        observable_targets=np.zeros(
                            (2, NUM_HIGH_SNR_OBSERVABLES), dtype=np.float32
                        ),  # type: ignore[arg-type]
                    )
                )
            with pytest.raises(ValueError, match="observable_targets shape"):
                eng(replace(base, observable_targets=torch.randn(2, 2)))
            with pytest.raises(ValueError, match="tri-state values in"):
                eng(
                    replace(
                        base,
                        observable_era_tags=torch.full(
                            (2, NUM_HIGH_SNR_OBSERVABLES), 7, dtype=torch.int8
                        ),
                    )
                )
            with pytest.raises(TypeError, match="V15 #1934"):
                eng(replace(base, f5_quantile_targets=torch.randn(2, 3, dtype=torch.bfloat16)))
            with pytest.raises(TypeError, match="f5_quantile_targets must be torch.Tensor"):
                eng(
                    replace(
                        base,
                        f5_quantile_targets=np.zeros((2, 3), dtype=np.float32),  # type: ignore[arg-type]
                    )
                )
            with pytest.raises(ValueError, match="f5_quantile_targets shape"):
                eng(replace(base, f5_quantile_targets=torch.randn(2, 1)))
            with pytest.raises(ValueError, match="tri-state values in"):
                eng(replace(base, f5_quantile_era_tags=torch.full((2, 3), 2, dtype=torch.int8)))
            with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
                eng(
                    replace(
                        base,
                        b1_teacher_matured_ts_ns=torch.tensor(
                            [SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS], dtype=torch.int64
                        ),
                    )
                )
            with pytest.raises(ValueError, match="B1_MATURITY_FIREWALL_VIOLATION"):
                eng(replace(base, b1_teacher_matured_ts_ns=ts_ok))
            with pytest.raises(ValueError, match="PADDING_TS_NS"):
                eng(
                    replace(
                        base,
                        b1_teacher_matured_ts_ns=torch.tensor(
                            [PADDING_TS_NS, int(ts_ok[1].item()) - NS_PER_DAY], dtype=torch.int64
                        ),
                    )
                )
            with pytest.raises(TypeError, match="V15 #1934"):
                eng(
                    replace(
                        base,
                        b1_teacher_oof_pred=torch.randn(2, 3, dtype=torch.bfloat16),
                        b1_teacher_matured_ts_ns=ts_ok - NS_PER_DAY,
                    )
                )
            with pytest.raises(TypeError, match="b1_teacher_oof_pred must be torch.Tensor"):
                eng(
                    replace(
                        base,
                        b1_teacher_oof_pred=np.zeros((2, 3), dtype=np.float32),  # type: ignore[arg-type]
                        b1_teacher_matured_ts_ns=ts_ok - NS_PER_DAY,
                    )
                )
            with pytest.raises(ValueError, match="b1_teacher_oof_pred shape"):
                eng(
                    replace(
                        base,
                        b1_teacher_oof_pred=torch.randn(2, 1),
                        b1_teacher_matured_ts_ns=ts_ok - NS_PER_DAY,
                    )
                )
            with pytest.raises(ValueError, match="B1_MATURITY_FIREWALL_VIOLATION"):
                eng(replace(base, b1_teacher_oof_pred=torch.randn(2, 3)))
            with pytest.raises(ValueError, match="tri-state values in"):
                eng(replace(base, b1_teacher_era_tags=torch.full((2, 3), -2, dtype=torch.int8)))


def test_pass2_p0_2_exported_submodules_and_standalone_loss_backwards_guarded() -> None:
    """P0-2 / CARBON-C4F-P0-4: all public submodules, balancer, and standalone loss backwards."""
    with _restore_fp32_runtime():
        jepa = CausalLatentJEPAPredictor(
            input_dim=8,
            latent_dim=8,
            hidden_dim=16,
            num_horizons=2,
            is_so2_family=False,
            base_momentum=0.99,
            final_momentum=1.0,
            seed=5,
        )
        obs_h = HighSNRObservablePhysicsHead(latent_dim=8, hidden_dim=16, num_observables=4)
        mae_h = MAEFinReconstructor(input_dim=8, latent_dim=8, hidden_dim=16)
        q_h = _Monotonic19QHead(latent_dim=8, hidden_dim=16, num_horizons=2)

        x_bf16 = torch.randn(2, 8, dtype=torch.bfloat16)
        x_f32 = torch.randn(2, 8, dtype=torch.float32)
        m_bool = torch.ones(2, 8, dtype=torch.bool)

        with pytest.raises(TypeError, match="V15 #1934"):
            jepa.encode_context(x_bf16)
        with pytest.raises(TypeError, match="V15 #1934"):
            jepa.encode_target_nograd(x_bf16)
        with pytest.raises(TypeError, match="V15 #1934"):
            jepa.predict_target(x_bf16, 0)
        with pytest.raises(TypeError, match="V15 #1934"):
            obs_h(x_bf16)
        with pytest.raises(TypeError, match="V15 #1934"):
            mae_h(x_bf16, m_bool, jepa)
        with pytest.raises(TypeError, match="V15 #1934"):
            q_h(x_bf16)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                jepa.encode_context(x_f32)
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                jepa.encode_target_nograd(x_f32)
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                jepa.predict_target(x_f32, 0)
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                obs_h(x_f32)
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                mae_h(x_f32, m_bool, jepa)
            with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                q_h(x_f32)

        bal = HomoscedasticUncertaintyBalancer(("a",))
        for bad_loss, exc_t, pat in (
            (torch.tensor(1.0, dtype=torch.bfloat16), TypeError, "V15 #1934"),
            (torch.tensor(1.0 + 2.0j, dtype=torch.complex64), TypeError, "V15 #1934"),
            (torch.tensor(float("nan"), dtype=torch.float32), ValueError, "Non-finite"),
            (1.0, TypeError, "V15 #1934"),
            (torch.ones(2, dtype=torch.float32), ValueError, "scalar"),
        ):
            with pytest.raises(exc_t, match=pat):
                bal.combine(
                    raw_losses={"a": bad_loss},  # type: ignore[dict-item]
                    active_counts={"a": (1, 1)},
                    effective_ranks={"a": 1.0},
                )

        ts3 = np.full(3, _TS_2018_01_02_NS, dtype=np.int64)
        p3 = np.full(3, 17, dtype=np.int64)
        p2 = np.full(2, 17, dtype=np.int64)
        loss_factories = [
            lambda: so2_geodesic_angular_loss_fp64(
                torch.zeros((0, 4), requires_grad=True), torch.zeros((0, 4))
            ),
            lambda: so2_geodesic_angular_loss_fp64(
                torch.ones((2, 4), requires_grad=True),
                torch.ones((2, 4)),
                active_mask=torch.zeros(2, dtype=torch.bool),
            ),
            lambda: loo_mc_jepa_factor_loss_fp64(
                torch.randn((3, 4), requires_grad=True),
                torch.randn((3, 4)),
                fm8_partition_ids=p3,
                session_ts_ns=ts3,
            )[0][17],
            lambda: router_entropy_kl_loss_fp64(
                torch.randn((3, 4), requires_grad=True), fm8_partition_ids=p3
            )[0][17],
            lambda: contractive_spectral_penalty_fp64((torch.eye(4) * 2.0).requires_grad_(True))[0],
            lambda: quantile_crps_pinball_loss_fp64(
                torch.randn((2, 2, 19), requires_grad=True),
                torch.randn((2, 2)),
                fm8_partition_ids=p2,
            )[0][17],
            lambda: b1_oof_residual_distillation_loss_fp64(
                torch.randn((2, 2), requires_grad=True),
                torch.randn((2, 2)),
                teacher_matured_ts_ns=np.full(2, _TS_2018_01_02_NS - NS_PER_DAY, dtype=np.int64),
                decision_ts_ns=np.full(2, _TS_2018_01_02_NS, dtype=np.int64),
                fm8_partition_ids=p2,
            )[0][17],
            lambda: bal.combine(
                raw_losses={"a": torch.tensor(1.0, requires_grad=True)},
                active_counts={"a": (1, 1)},
                effective_ranks={"a": 1.0},
            )[0],
        ]
        for factory in loss_factories:
            loss_t = factory()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                    loss_t.backward()


def test_pass2_p0_3_so2_subnormal_and_extreme_fp64_finite_grads() -> None:
    """P0-3: SO(2) projection, geodesic loss, and full F2 train_step stay finite on subnormals."""
    with _restore_fp32_runtime():
        cases = [
            (torch.float32, 0.0),
            (torch.float32, 1e-40),
            (torch.float32, 1e-38),
            (torch.float32, 1e-30),
            (torch.float32, 3e38),
            (torch.float64, 0.0),
            (torch.float64, 1e-310),
            (torch.float64, 1e-150),
            (torch.float64, 1.5e308),
        ]
        for dt, val in cases:
            u = torch.tensor([[val, 0.0]], dtype=dt, requires_grad=True)
            proj = project_so2_unit_pairs_fp64(u)
            assert bool(torch.isfinite(proj).all().item()), f"Non-finite proj for {dt} {val}"
            assert abs(float(proj.norm().item()) - 1.0) < 1e-12, f"Unit norm broken for {dt} {val}"
            proj.sum().backward()
            assert u.grad is not None and bool(torch.isfinite(u.grad).all().item()), (
                f"Non-finite proj grad for {dt} {val}: {u.grad}"
            )
            u2 = torch.tensor([[val, 0.0]], dtype=dt, requires_grad=True)
            v2 = torch.tensor([[0.0, 1.0]], dtype=dt)
            loss = so2_geodesic_angular_loss_fp64(u2, v2)
            assert bool(torch.isfinite(loss).all().item()), f"Non-finite loss for {dt} {val}"
            loss.backward()
            assert u2.grad is not None and bool(torch.isfinite(u2.grad).all().item()), (
                f"Non-finite loss grad for {dt} {val}: {u2.grad}"
            )

        eng = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F2", input_dim=8, hidden_dim=16, latent_dim=8)
        )
        with torch.no_grad():
            eng.jepa.context_encoder.fc2.weight.zero_()
            assert eng.jepa.context_encoder.fc2.bias is not None, "Expected bias"
            eng.jepa.context_encoder.fc2.bias.fill_(1e-40)
        opt = torch.optim.AdamW(eng.parameters(), lr=1e-3)
        ts4 = torch.tensor(
            [_TS_2018_01_02_NS + k * NS_PER_DAY for k in range(4)], dtype=torch.int64
        )
        c_sub = torch.full((4, 8), 1e-40, dtype=torch.float32, requires_grad=True)
        b_sub = PretrainWorldModelBatch(
            context_features=c_sub,
            target_features=torch.full((4, 8), 1e-40, dtype=torch.float32),
            fm8_partition_ids=torch.full((4,), 17, dtype=torch.int64),
            context_ts_ns=ts4,
            target_ts_ns=ts4 + NS_PER_DAY,
            context_era_tags=torch.ones(4, 8, dtype=torch.int8),
        )
        res = eng.train_step(b_sub, opt, step=0, total_steps=10, base_lr=1e-3)
        assert res.step_applied is True, "Expected step_applied=True for finite active rows"
        assert math.isfinite(res.grad_norm_fp64), f"Non-finite grad_norm: {res.grad_norm_fp64}"
        assert c_sub.grad is not None and bool(torch.isfinite(c_sub.grad).all().item()), (
            "F2 context subnormal gradient must remain finite"
        )


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    exp_f32=st.integers(min_value=-44, max_value=37),
    angle=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_pass2_so2_extreme_radial_scales_finite_grads(
    exp_f32: int, angle: float
) -> None:
    """Property #13: SO(2) projection & angular loss maintain finite grads over [1e-44, 1e37]."""
    with _restore_fp32_runtime():
        r = float(10.0**exp_f32)
        u = torch.tensor(
            [[r * math.cos(angle), r * math.sin(angle)]], dtype=torch.float32, requires_grad=True
        )
        v = torch.tensor([[math.cos(angle + 1.0), math.sin(angle + 1.0)]], dtype=torch.float32)
        p = project_so2_unit_pairs_fp64(u)
        assert bool(torch.isfinite(p).all().item()), f"Non-finite proj at r=1e{exp_f32}"
        assert abs(float(p.norm().item()) - 1.0) < 1e-12, f"Unit norm drift at r=1e{exp_f32}"
        loss = so2_geodesic_angular_loss_fp64(u, v) + 0.1 * p.sum()
        loss.backward()
        assert u.grad is not None and bool(torch.isfinite(u.grad).all().item()), (
            f"Non-finite SO(2) grad at r=1e{exp_f32}: {u.grad}"
        )


def test_pass2_carbon_p0_1_curriculum_cross_stream_seam_and_resolve() -> None:
    """CARBON-C4F-P0-1: zero US OOB / CN future aliasing across 1999->2000 stream seam."""
    with _restore_fp32_runtime():
        for n1, n2 in ((10, 4), (4, 10)):
            ts1 = np.array(
                [MODERN_2000_START_TS_NS - (n1 - k) * NS_PER_DAY for k in range(n1)], dtype=np.int64
            )
            ts2 = np.array(
                [MODERN_2000_START_TS_NS + k * NS_PER_DAY for k in range(n2)], dtype=np.int64
            )
            s1 = CurriculumSessionStream(
                DATASET_WORLD_1926,
                ts1,
                ts1 + NS_PER_DAY,
                np.full(n1, 17, dtype=np.int64),
                np.full(n1, 0.015),
            )
            s2 = CurriculumSessionStream(
                DATASET_WORLD_2000,
                ts2,
                ts2 + NS_PER_DAY,
                np.full(n2, 17, dtype=np.int64),
                np.full(n2, 0.020),
            )
            cfg_no_seam = MultiEraCurriculumConfig(
                window_len=4,
                val_start_ts_ns=MODERN_2000_START_TS_NS + 100 * NS_PER_DAY,
                embargo_ns=NS_PER_DAY,
            )
            sampler_no_seam = MultiEraCurriculumSampler([s1, s2], cfg_no_seam)
            assert not any(w.is_cross_stream_seam for w in sampler_no_seam.windows), (
                "Default sampler must break sliding windows at cross-stream boundaries"
            )
            for w in sampler_no_seam.windows:
                resolved = w.resolve_source_rows([s1, s2])
                assert len({si for si, _, _ in resolved}) == 1, (
                    "Single-stream window must reference exactly one stream index"
                )
                assert all(wd == w.dataset_world for _, _, wd in resolved), (
                    "Window dataset_world must match every step when seam windows are disabled"
                )

            cfg_seam = MultiEraCurriculumConfig(
                window_len=4,
                val_start_ts_ns=MODERN_2000_START_TS_NS + 100 * NS_PER_DAY,
                embargo_ns=NS_PER_DAY,
                allow_cross_stream_seam_windows=True,
            )
            sampler_seam = MultiEraCurriculumSampler([s1, s2], cfg_seam)
            seams = [w for w in sampler_seam.windows if w.is_cross_stream_seam]
            assert len(seams) == 3, f"Expected 3 cross-stream seam windows, got {len(seams)}"
            for w in seams:
                resolved = w.resolve_source_rows([s1, s2])
                assert resolved[0][0] == 0 and resolved[-1][0] == 1, (
                    f"Seam window must map prefix to stream 0 and suffix to stream 1: {resolved}"
                )

        # Error paths on resolve_source_rows.
        sample_w = sampler_seam.windows[0]
        with pytest.raises(TypeError, match="exact list or tuple"):
            sample_w.resolve_source_rows(collections.UserList([s1, s2]))
        with pytest.raises(IndexError, match="source_stream_indices"):
            sample_w.resolve_source_rows([])
        with pytest.raises(TypeError, match="initialized CurriculumSessionStream"):
            sample_w.resolve_source_rows(["bad", s2])  # type: ignore[list-item]
        short_ts = np.array([MODERN_2000_START_TS_NS - 4 * NS_PER_DAY], dtype=np.int64)
        s_short = CurriculumSessionStream(
            DATASET_WORLD_1926,
            short_ts,
            short_ts + NS_PER_DAY,
            np.array([17], dtype=np.int64),
            np.array([0.01]),
        )
        with pytest.raises(IndexError, match="source_indices"):
            sample_w.resolve_source_rows([s_short, s2])
        with pytest.raises(ValueError, match="dataset_world"):
            sample_w.resolve_source_rows([s2, s2])
        shifted_ts = ts1 - NS_PER_DAY
        s_shift = CurriculumSessionStream(
            DATASET_WORLD_1926,
            shifted_ts,
            shifted_ts + NS_PER_DAY,
            np.full(len(ts1), 17, dtype=np.int64),
            np.full(len(ts1), 0.01),
        )
        with pytest.raises(ValueError, match="Timestamp mismatch"):
            sample_w.resolve_source_rows([s_shift, s2])


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    n1=st.integers(min_value=3, max_value=8),
    n2=st.integers(min_value=3, max_value=8),
    w_len=st.integers(min_value=2, max_value=3),
    allow_seam=st.booleans(),
)
def test_hypothesis_pass2_curriculum_resolve_source_rows_exact(
    n1: int, n2: int, w_len: int, allow_seam: bool
) -> None:
    """Property #14: every emitted CurriculumWindow resolves timestamp-exact to original stream."""
    with _restore_fp32_runtime():
        ts1 = np.array(
            [MODERN_2000_START_TS_NS - (n1 - k) * NS_PER_DAY for k in range(n1)], dtype=np.int64
        )
        ts2 = np.array(
            [MODERN_2000_START_TS_NS + k * NS_PER_DAY for k in range(n2)], dtype=np.int64
        )
        s1 = CurriculumSessionStream(
            DATASET_WORLD_1926,
            ts1,
            ts1 + NS_PER_DAY,
            np.full(n1, 35, dtype=np.int64),
            np.full(n1, 0.02),
        )
        s2 = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts2,
            ts2 + NS_PER_DAY,
            np.full(n2, 35, dtype=np.int64),
            np.full(n2, 0.03),
        )
        cfg = MultiEraCurriculumConfig(
            window_len=w_len,
            val_start_ts_ns=MODERN_2000_START_TS_NS + 200 * NS_PER_DAY,
            embargo_ns=NS_PER_DAY,
            allow_cross_stream_seam_windows=allow_seam,
        )
        samp = MultiEraCurriculumSampler([s1, s2], cfg)
        for w in samp.windows:
            assert not w.session_ts_ns.flags.writeable, "session_ts_ns must be read-only"
            assert not w.label_mat_ts_ns.flags.writeable, "label_mat_ts_ns must be read-only"
            assert not w.source_indices.flags.writeable, "source_indices must be read-only"
            assert not w.source_stream_indices.flags.writeable, "source_stream_indices read-only"
            if not allow_seam:
                assert w.is_cross_stream_seam is False, "Unexpected cross-stream seam window"
            resolved = w.resolve_source_rows([s1, s2])
            assert len(resolved) == w_len, f"Expected {w_len} resolved steps"


def test_pass2_carbon_p1_1_f1_f4_global_weight_penalty_kpart_invariance_and_wiring() -> None:
    """CARBON-C4F-P1-1 & P2-4(1): 1.000000x Step-0 grad across K=1..3 + live Step-1+ repr grad."""
    with _restore_fp32_runtime():
        gen = torch.Generator(device="cpu").manual_seed(123)
        x_us = torch.randn(4, 8, generator=gen)
        y_us = torch.randn(4, 8, generator=gen)
        x_cn = torch.randn(3, 8, generator=gen)
        y_cn = torch.randn(3, 8, generator=gen)
        x_cr = torch.randn(2, 8, generator=gen)
        y_cr = torch.randn(2, 8, generator=gen)
        ts9 = torch.tensor(
            [_TS_2018_01_02_NS + k * NS_PER_DAY for k in range(9)], dtype=torch.int64
        )

        for fam, attrs in (("F1", ("f1_k_proj", "f1_v_proj")), ("F4", ("f4_contractive_core",))):
            eng = PretrainWorldModelEngine(
                PretrainWorldModelConfig(family_id=fam, input_dim=8, hidden_dim=16, latent_dim=8)
            )
            if fam == "F4" and eng.f4_contractive_core is not None:
                with torch.no_grad():
                    eng.f4_contractive_core.weight.mul_(5.0)

            b1 = PretrainWorldModelBatch(
                x_us,
                y_us,
                torch.full((4,), 17, dtype=torch.int64),
                ts9[:4],
                ts9[:4] + NS_PER_DAY,
                torch.ones(4, 8, dtype=torch.int8),
            )
            b2 = PretrainWorldModelBatch(
                torch.cat([x_us, x_cn]),
                torch.cat([y_us, y_cn]),
                torch.tensor([17] * 4 + [35] * 3, dtype=torch.int64),
                ts9[:7],
                ts9[:7] + NS_PER_DAY,
                torch.ones(7, 8, dtype=torch.int8),
            )
            b3 = PretrainWorldModelBatch(
                torch.cat([x_us, x_cn, x_cr]),
                torch.cat([y_us, y_cn, y_cr]),
                torch.tensor([17] * 4 + [35] * 3 + [52] * 2, dtype=torch.int64),
                ts9,
                ts9 + NS_PER_DAY,
                torch.ones(9, 8, dtype=torch.int8),
            )
            eng.zero_grad(set_to_none=True)
            eng(b1).total_loss.backward()
            ref_grads = {a: getattr(eng, a).weight.grad.clone() for a in attrs}
            for k_idx, bk in ((2, b2), (3, b3)):
                eng.zero_grad(set_to_none=True)
                eng(bk).total_loss.backward()
                for a in attrs:
                    gk = getattr(eng, a).weight.grad
                    assert torch.equal(ref_grads[a], gk), (
                        f"{fam}.{a} grad scaled across K={k_idx} partitions!"
                    )

            # Live representation gradient at Step 1+ even with weight-penalty weight == 0.0!
            eng_live = PretrainWorldModelEngine(
                PretrainWorldModelConfig(
                    family_id=fam,
                    input_dim=8,
                    hidden_dim=16,
                    latent_dim=8,
                    use_uncertainty_balancer=False,
                )
            )
            eng_live._fixed_weights["f1_mem_ortho"] = 0.0
            eng_live._fixed_weights["f4_contractive"] = 0.0
            opt = torch.optim.SGD(eng_live.parameters(), lr=0.1)
            r0 = eng_live.train_step(b1, opt, step=0, total_steps=5, base_lr=0.1)
            assert float(r0.output.auxiliary_residual.abs().max().item()) == 0.0, (
                f"{fam} Single-Zero auxiliary_residual must remain exact 0.0 at Step 0"
            )
            eng_live.zero_grad(set_to_none=True)
            eng_live(b1).total_loss.backward()
            for a in attrs:
                g_step1 = getattr(eng_live, a).weight.grad
                assert g_step1 is not None and float(g_step1.abs().max().item()) > 0.0, (
                    f"{fam}.{a} must receive live nonzero representation grad at Step 1+"
                )


def test_pass2_p1_1_temporal_maturity_batch_max_train_ts_ns() -> None:
    """P1-1 / CARBON-C4F-P1-4: target_ts_ns & context_ts_ns must stay <= batch_max_train_ts_ns."""
    with _restore_fp32_runtime():
        eng = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8, num_horizons=3)
        )
        ts2 = torch.tensor([_TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY], dtype=torch.int64)
        base = PretrainWorldModelBatch(
            context_features=torch.randn(2, 8),
            target_features=torch.randn(2, 8),
            fm8_partition_ids=torch.tensor([17, 17], dtype=torch.int64),
            context_ts_ns=ts2,
            target_ts_ns=ts2 + 5 * NS_PER_DAY,
            context_era_tags=torch.ones(2, 8, dtype=torch.int8),
            batch_max_train_ts_ns=int(ts2[-1].item()) + NS_PER_DAY,
        )
        with pytest.raises(ValueError, match="TEMPORAL_MATURITY_VIOLATION"):
            eng(base)
        with pytest.raises(ValueError, match="TEMPORAL_MATURITY_VIOLATION"):
            eng(
                replace(
                    base,
                    observable_targets=torch.randn(2, NUM_HIGH_SNR_OBSERVABLES),
                    target_obs_ts_ns=ts2 + NS_PER_DAY,
                )
            )
        with pytest.raises(ValueError, match="TEMPORAL_MATURITY_VIOLATION"):
            eng(replace(base, batch_max_train_ts_ns=int(ts2[0].item())))


def test_pass2_p1_2_f2_polar_geodesic_ema_no_norm_jump() -> None:
    """P1-2 / CARBON-C4F-P1-2: F2 EMA preserves radii & is bit-exact identity at momentum=1.0."""
    with _restore_fp32_runtime():
        jepa = CausalLatentJEPAPredictor(
            input_dim=8,
            latent_dim=8,
            hidden_dim=16,
            num_horizons=2,
            is_so2_family=True,
            base_momentum=0.99,
            final_momentum=1.0,
            seed=9,
        )
        w0 = jepa.target_encoder.fc2.weight.clone()
        x = torch.randn(4, 8)
        z_ctx0 = jepa.encode_context(x)
        assert jepa.update_ema_target(step=10, total_steps=10) == 1.0, "Expected momentum==1.0"
        assert torch.equal(w0, jepa.target_encoder.fc2.weight), (
            "momentum==1.0 must be bit-identical no-op"
        )
        assert torch.equal(z_ctx0, jepa.encode_target_nograd(x)), (
            "target encoding must remain bit-identical to context encoding at momentum==1.0"
        )
        # Equal weights at mom < 1.0 also stay bit-identical.
        jepa.update_ema_target(step=0, total_steps=10)
        assert torch.equal(w0, jepa.target_encoder.fc2.weight), (
            "Equal ctx/tgt weights must not jump norm at mom < 1.0"
        )
        # Distinct weights interpolate pair radii smoothly (no explosion to sqrt(K*H)).
        with torch.no_grad():
            jepa.context_encoder.fc2.weight.add_(0.05)
        n_before = float(jepa.target_encoder.fc2.weight.norm().item())
        jepa.update_ema_target(step=0, total_steps=10)
        n_after = float(jepa.target_encoder.fc2.weight.norm().item())
        assert abs(n_after - n_before) < 0.05, f"Unexpected F2 EMA norm jump: {n_before}->{n_after}"


def test_pass2_p1_3_balancer_clamp_and_inward_recovery() -> None:
    """P1-3 / CARBON-C4F-P1-5: log_vars stay in [s_min, s_max] and recover inward at bounds."""
    with _restore_fp32_runtime():
        eng = PretrainWorldModelEngine(
            PretrainWorldModelConfig(
                family_id="F4", input_dim=8, hidden_dim=16, latent_dim=8, num_horizons=3
            )
        )
        opt = torch.optim.AdamW(eng.parameters(), lr=0.1)
        b = _make_mixed_market_batch(n_us=4, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)
        for s in range(60):
            eng.train_step(b, opt, step=s, total_steps=60, base_lr=0.1)
        assert float(eng.balancer.log_vars.min().item()) >= -4.0, "log_vars fell below s_min"
        assert float(eng.balancer.log_vars.max().item()) <= 4.0, "log_vars exceeded s_max"

        # Lower bound inward pass-through & outward block (at -4.0 and overshot -4.5).
        for s_lo in (-4.0, -4.5):
            with torch.no_grad():
                eng.balancer.log_vars.fill_(s_lo)
            eng.balancer.zero_grad(set_to_none=True)
            l_hi, _ = eng.balancer.combine(
                raw_losses={"jepa": torch.tensor(1e4)},
                active_counts={"jepa": (4, 4)},
                effective_ranks={"jepa": 2.0},
            )
            l_hi.backward()
            assert eng.balancer.log_vars.grad is not None, "Expected grad"
            assert float(eng.balancer.log_vars.grad[0].item()) < -1e5, (
                f"Expected strong inward recovery grad at s={s_lo}"
            )
            eng.balancer.zero_grad(set_to_none=True)
            l_zero, _ = eng.balancer.combine(
                raw_losses={"jepa": torch.tensor(0.0)},
                active_counts={"jepa": (4, 4)},
                effective_ranks={"jepa": 2.0},
            )
            l_zero.backward()
            assert float(eng.balancer.log_vars.grad[0].item()) == 0.0, (
                f"Expected 0.0 outward grad at s={s_lo}"
            )

        # Upper bound inward pass-through & outward block (at +4.0 and overshot +4.5).
        for s_hi in (4.0, 4.5):
            with torch.no_grad():
                eng.balancer.log_vars.fill_(s_hi)
            eng.balancer.zero_grad(set_to_none=True)
            l_small, _ = eng.balancer.combine(
                raw_losses={"jepa": torch.tensor(0.0)},
                active_counts={"jepa": (4, 4)},
                effective_ranks={"jepa": 2.0},
            )
            l_small.backward()
            assert float(eng.balancer.log_vars.grad[0].item()) > 0.0, (
                f"Expected positive inward recovery grad at s={s_hi}"
            )
            eng.balancer.zero_grad(set_to_none=True)
            l_big, _ = eng.balancer.combine(
                raw_losses={"jepa": torch.tensor(1e6)},
                active_counts={"jepa": (4, 4)},
                effective_ranks={"jepa": 2.0},
            )
            l_big.backward()
            assert float(eng.balancer.log_vars.grad[0].item()) == 0.0, (
                f"Expected 0.0 outward grad at s={s_hi}"
            )


def test_pass2_p1_4_strict_validator_boundaries() -> None:
    """P1-4 / CARBON-C4F-P1-3: close all strict input, buffer, mask, balancer & container holes."""
    with _restore_fp32_runtime():
        with pytest.raises(TypeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime("bad")
        with pytest.raises(TypeError, match="nn.Module"):
            assert_strict_ieee_fp32_runtime(module="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="torch.device"):
            assert_strict_ieee_fp32_runtime(device="cpu")  # type: ignore[arg-type]

        # named_buffers() rejection for sub-FP32, complex, and non-finite buffers.
        for bad_buf, exc_t, pat in (
            (torch.zeros(2, dtype=torch.bfloat16), TypeError, "V15 #1934"),
            (torch.zeros(2, dtype=torch.complex64), TypeError, "V15 #1934"),
            (torch.tensor([float("nan")], dtype=torch.float32), ValueError, "Non-finite"),
        ):
            mod = torch.nn.Module()
            mod.register_buffer("bad", bad_buf)
            with pytest.raises(exc_t, match=pat):
                assert_strict_ieee_fp32_runtime(module=mod)

        # StrictIEEEFP32AutogradGuard.backward direct non-Tensor / bad-dtype checks.
        class _DummyCtx:
            allow_fp64_grad = False
            module_ref = None

        with pytest.raises(TypeError, match="V15 #1934"):
            StrictIEEEFP32AutogradGuard.backward(_DummyCtx(), "bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="V15 #1934"):
            StrictIEEEFP32AutogradGuard.backward(_DummyCtx(), torch.ones(2, dtype=torch.bfloat16))
        with pytest.raises(TypeError, match="V15 #1934"):
            StrictIEEEFP32AutogradGuard.backward(_DummyCtx(), torch.ones(2, dtype=torch.float64))

        # guarded_backward non-Tensor grad_output.
        y = torch.tensor(1.0, requires_grad=True)
        with pytest.raises(TypeError, match="V15 #1934"):
            guarded_backward(y, "bad")  # type: ignore[arg-type]

        # Engine.forward non-Tensor ctx (str & ndarray) and oversized/wrong-dtype masks.
        eng_f1 = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8)
        )
        eng_f2 = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F2", input_dim=8, latent_dim=8)
        )
        b = _make_mixed_market_batch(n_us=4, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)
        with pytest.raises(TypeError, match="V15 #1934"):
            eng_f1(replace(b, context_features="bad"))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="must be torch.Tensor"):
            eng_f1(
                replace(b, context_features=np.zeros((4, 8), dtype=np.float32))  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="era_reset_mask shape"):
            eng_f1(replace(b, era_reset_mask=torch.zeros(9, dtype=torch.bool)))
        with pytest.raises(TypeError, match="era_reset_mask must have bool dtype"):
            eng_f2(replace(b, era_reset_mask=torch.tensor([1.5, -2.0, 0.0, 1.0])))
        with pytest.raises(ValueError, match="era_reset_mask shape"):
            eng_f2(replace(b, era_reset_mask=torch.zeros(2, dtype=torch.bool)))
        with pytest.raises(TypeError, match="row_valid_mask"):
            eng_f1(replace(b, row_valid_mask=torch.ones(4, dtype=torch.int64)))

        # active_mask rejects int64 Tensor, MaskedArray, UserList, deque.
        ts2 = np.array([_TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY], dtype=np.int64)
        for bad_mask in (
            torch.ones(2, dtype=torch.int64),
            np.ma.array([True, True], mask=[False, True]),
            collections.UserList([True, True]),
            collections.deque([True, True]),
        ):
            with pytest.raises(TypeError, match="active_mask"):
                validate_mode_a_timestamps_i64(ts2, "ts", active_mask=bad_mask)

        # _as_strict_float64_1d rejects uint* in list, 10**400 OverflowError->ValueError, cycles.
        with pytest.raises(TypeError, match="unsigned"):
            snr_r2_ceiling_check([np.uint64(1), np.uint64(2)], [1.0, 2.0])
        with pytest.raises(ValueError, match="overflow|finite"):
            snr_r2_ceiling_check([10**400, 1.0], [1.0, 2.0])
        cyc: list[object] = [1.0]
        cyc.append(cyc)
        with pytest.raises(ValueError, match="[Cc]yclic"):
            snr_r2_ceiling_check(cyc, [1.0, 2.0])

        # HomoscedasticUncertaintyBalancer init & fixed_weights validation.
        for bad_names, exc_t, pat in (
            ("abc", TypeError, "exact list or tuple"),
            (collections.UserList(["a"]), TypeError, "exact list or tuple"),
            ((), ValueError, "non-empty"),
            (("a", "a"), ValueError, "Duplicate"),
            (("",), TypeError, "non-empty exact str"),
        ):
            with pytest.raises(exc_t, match=pat):
                HomoscedasticUncertaintyBalancer(bad_names)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="s_min"):
            HomoscedasticUncertaintyBalancer(("a",), s_min=2.0, s_max=2.0)

        bal = HomoscedasticUncertaintyBalancer(("a",))
        with pytest.raises(TypeError, match="Mapping"):
            bal.combine(
                raw_losses={"a": torch.tensor(1.0)},
                active_counts={"a": (1, 1)},
                effective_ranks={"a": 1.0},
                fixed_weights=[1.0],  # type: ignore[arg-type]
            )
        for bad_fw, exc_t in ((float("nan"), ValueError), (-5.0, ValueError), (True, TypeError)):
            with pytest.raises(exc_t, match="fixed_weights"):
                bal.combine(
                    raw_losses={"a": torch.tensor(1.0)},
                    active_counts={"a": (1, 1)},
                    effective_ranks={"a": 1.0},
                    fixed_weights={"a": bad_fw},  # type: ignore[dict-item]
                    use_uncertainty=False,
                )

        # MultiEraCurriculumSampler rejects UserList, deque, generator.
        strm = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts2,
            ts2 + NS_PER_DAY,
            np.array([17, 17], dtype=np.int64),
            np.array([0.01, 0.02]),
        )
        cfg = MultiEraCurriculumConfig(
            window_len=1, val_start_ts_ns=_TS_2018_01_02_NS + 10 * NS_PER_DAY
        )
        for bad_streams in (
            collections.UserList([strm]),
            collections.deque([strm]),
            (s for s in [strm]),
        ):
            with pytest.raises(TypeError, match="exact list or tuple"):
                MultiEraCurriculumSampler(bad_streams, cfg)  # type: ignore[arg-type]


def test_pass2_p1_5_all_era_absent_skips_optimizer_and_ema() -> None:
    """P1-5 / CARBON-C4F-P1-5: 100% ERA_ABSENT batch is an exact no-op in train_step."""
    with _restore_fp32_runtime():
        ts4 = torch.tensor(
            [_TS_2018_01_02_NS + k * NS_PER_DAY for k in range(4)], dtype=torch.int64
        )
        b_abs = PretrainWorldModelBatch(
            context_features=torch.full((4, 8), float("nan"), dtype=torch.float32),
            target_features=torch.full((4, 8), float("inf"), dtype=torch.float32),
            fm8_partition_ids=torch.full((4,), 17, dtype=torch.int64),
            context_ts_ns=ts4,
            target_ts_ns=ts4 + NS_PER_DAY,
            context_era_tags=torch.full((4, 8), int(EraTag.ERA_ABSENT), dtype=torch.int8),
        )
        for fam in CANONICAL_FIVE_FAMILIES:
            eng = PretrainWorldModelEngine(
                PretrainWorldModelConfig(family_id=fam, input_dim=8, hidden_dim=16, latent_dim=8)
            )
            with torch.no_grad():
                eng.balancer.log_vars.fill_(1.0)
            snap = {k: v.detach().clone() for k, v in eng.state_dict().items()}
            opt = torch.optim.AdamW(eng.parameters(), lr=0.1, weight_decay=0.5)
            res = eng.train_step(b_abs, opt, step=0, total_steps=10, base_lr=0.1)
            assert res.step_applied is False, f"{fam} must skip step on 100% ERA_ABSENT batch"
            assert res.grad_norm_fp64 == 0.0 and res.ema_momentum_applied == 1.0, (
                f"{fam} unexpected non-zero grad_norm or EMA momentum on empty batch"
            )
            for k, v in eng.state_dict().items():
                assert torch.equal(snap[k], v), f"{fam} param {k} mutated on 100% ERA_ABSENT batch"


def test_pass2_p2_1_extreme_float64_snr_and_effective_rank() -> None:
    """P2-1: extreme float64 inputs (1e200, +-1e308, subnormals) + horizon_code & emit_warning."""
    with _restore_fp32_runtime():
        d_200 = snr_r2_ceiling_check([0.0, 1e200], [0.0, 1e200])
        assert d_200.r2_fp64 == 1.0 and math.isinf(d_200.sst_fp64) and d_200.sse_fp64 == 0.0, (
            f"Unexpected 1e200 diagnostic: {d_200}"
        )
        d_308 = snr_r2_ceiling_check([-1e308, 1e308], [-1e308, 1e308])
        assert (
            d_308.r2_fp64 == 1.0
            and math.isinf(d_308.sst_fp64)
            and d_308.sse_fp64 == 0.0
            and d_308.leakage_alarm is True
        ), f"Unexpected +-1e308 diagnostic: {d_308}"
        d_const = snr_r2_ceiling_check([1e308, 1e308], [1e308, 1e308])
        assert d_const.r2_fp64 == 0.0 and d_const.sst_fp64 == 0.0 and d_const.sse_fp64 == 0.0, (
            f"Unexpected constant 1e308 diagnostic: {d_const}"
        )
        d_h = snr_r2_ceiling_check([0.0, 1.0, 2.0], [0.1, 0.9, 1.8], horizon_code="H_1D")
        assert d_h.horizon_code == "H_1D" and d_h.leakage_alarm is True, "Expected H_1D alarm"
        with pytest.raises(ValueError, match="Unknown horizon_code"):
            snr_r2_ceiling_check([0.0, 1.0], [0.0, 1.0], horizon_code="H999")
        with pytest.raises(ValueError, match="head_kind"):
            snr_r2_ceiling_check([0.0, 1.0], [0.0, 1.0], head_kind="bad")  # type: ignore[arg-type]
        with pytest.warns(UserWarning, match="SNR_R2_CEILING_EXCEEDED"):
            snr_r2_ceiling_check([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], emit_warning=True)
        d_short = snr_r2_ceiling_check([1.0], [1.0])
        assert d_short.n_active == 1 and d_short.leakage_alarm is False, "Expected n_act<2 skip"

        er_308 = compute_effective_rank_fp64(
            torch.tensor([[-1e308, 0.0], [1e308, 0.0]], dtype=torch.float64)
        )
        assert abs(er_308 - 1.0) < 1e-12, f"Expected effective rank 1.0 on +-1e308, got {er_308}"
        er_nc = compute_effective_rank_fp64(torch.eye(3, dtype=torch.float32), center=False)
        assert abs(er_nc - 3.0) < 1e-6, f"Expected uncentered identity rank 3.0, got {er_nc}"
        assert compute_effective_rank_fp64(torch.zeros((0, 3))) == 0.0, "Empty must give 0.0"
        assert compute_effective_rank_fp64(torch.ones((1, 3)), center=True) == 0.0, "n=1 gives 0.0"


def test_pass2_p2_2_wsd_exact_endpoints_and_strict_sum() -> None:
    """P2-2: WSD returns exact min_lr_ratio at endpoints and enforces strict wf + df <= 1.0."""
    assert build_wsd_lr_multiplier(100, 100, 0.1, 0.2, 0.05) == 0.05, (
        "Expected exact 0.05 at step==total_steps without float64 rounding drift"
    )
    assert build_wsd_lr_multiplier(0, 100, 0.1, 0.2, 0.05) == 0.05, (
        "Expected exact 0.05 at step==0 when warmup_frac > 0"
    )
    for wf, df in ((0.5, 0.5 + 5e-13), (1.0, 1e-28), (1e-28, 1.0)):
        with pytest.raises(ValueError, match="warmup_frac \\+ decay_frac"):
            build_wsd_lr_multiplier(0, 10, wf, df, 0.05)
        with pytest.raises(ValueError, match="warmup_frac \\+ decay_frac"):
            MultiEraCurriculumConfig(
                window_len=1, val_start_ts_ns=_TS_2018_01_02_NS, warmup_frac=wf, decay_frac=df
            )


def test_pass2_p2_3_curriculum_dedup_priority_phase3_isolation_and_postval() -> None:
    """P2-3: 2000_UNIFIED never demoted; Phase-3 recency per-partition 0.0 bleed; post-val guard."""
    with _restore_fp32_runtime():
        with pytest.raises(ValueError, match="allow_post_val_windows=True requires explicit"):
            MultiEraCurriculumConfig(
                window_len=2, val_start_ts_ns=_TS_2018_01_02_NS, allow_post_val_windows=True
            )
        ts_ov = np.array(
            [MODERN_2000_START_TS_NS + k * NS_PER_DAY for k in range(5)], dtype=np.int64
        )
        s_2000 = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts_ov,
            ts_ov + NS_PER_DAY,
            np.full(5, 17, dtype=np.int64),
            np.full(5, 0.02),
            has_encyclopedia_overlay=np.zeros(5, dtype=np.bool_),
        )
        s_1926 = CurriculumSessionStream(
            DATASET_WORLD_1926,
            ts_ov,
            ts_ov + NS_PER_DAY,
            np.full(5, 17, dtype=np.int64),
            np.full(5, 0.02),
            has_encyclopedia_overlay=np.ones(5, dtype=np.bool_),
        )
        cfg = MultiEraCurriculumConfig(
            window_len=3,
            val_start_ts_ns=MODERN_2000_START_TS_NS + 1000 * NS_PER_DAY,
            embargo_ns=NS_PER_DAY,
        )
        sm_us = MultiEraCurriculumSampler([s_2000, s_1926], cfg)
        assert all(
            w.dataset_world == UnifiedDatasetId.DATASET_2000_UNIFIED
            and w.has_encyclopedia_overlay_frac == 1.0
            for w in sm_us.windows
        ), "2000_UNIFIED must never be demoted to 1926_UNIFIED while preserving overlay=True"

        ts_cr = np.array(
            [MODERN_2000_START_TS_NS + (500 + k) * NS_PER_DAY for k in range(5)], dtype=np.int64
        )
        s_cr = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts_cr,
            ts_cr + NS_PER_DAY,
            np.full(5, 52, dtype=np.int64),
            np.full(5, 0.05),
        )
        sm_mix = MultiEraCurriculumSampler([s_2000, s_1926, s_cr], cfg)
        sc_solo = sm_us.compute_unnormalized_scores(CurriculumPhase.DECAY_RECENT_ERA)
        us_idx = [i for i, w in enumerate(sm_mix.windows) if w.fm8_partition_id == 17]
        sc_mix = sm_mix.compute_unnormalized_scores(CurriculumPhase.DECAY_RECENT_ERA)[us_idx]
        assert np.array_equal(sc_solo, sc_mix), (
            f"Crypto perturbed US Phase-3 recency: max diff={np.max(np.abs(sc_solo - sc_mix))}"
        )


def test_pass2_p2_4_monotonic_19q_strict_fp32_and_f3_loo_extreme_peer() -> None:
    """P2-4(2,3): strict q_k > q_{k-1} at raw=-50 in FP32 and exact F3 LOO centroid under 1e16."""
    with _restore_fp32_runtime():
        qh = _Monotonic19QHead(latent_dim=4, hidden_dim=8, num_horizons=2, seed=1)
        with torch.no_grad():
            qh.proj.fc2.weight.zero_()
            assert qh.proj.fc2.bias is not None, "Expected bias"
            qh.proj.fc2.bias.fill_(-50.0)
            qh.proj.fc2.bias[0] = 100.0
            qh.proj.fc2.bias[19] = -1000.0
        q_out = qh(torch.zeros(2, 4, dtype=torch.float32))
        assert q_out.dtype == torch.float32, f"Expected float32, got {q_out.dtype}"
        assert bool((q_out[..., 1:] > q_out[..., :-1]).all().item()), (
            "Quantiles must be STRICTLY increasing even at raw=-50 in FP32"
        )

        z_loo = torch.tensor([[0.0], [1e16], [1.0]], dtype=torch.float64, requires_grad=True)
        _, cents, n_act = loo_mc_jepa_factor_loss_fp64(
            z_loo,
            z_loo.detach(),
            fm8_partition_ids=np.array([17, 17, 17], dtype=np.int64),
            session_ts_ns=np.full(3, _TS_2018_01_02_NS, dtype=np.int64),
            return_centroids=True,
        )
        assert n_act == 3 and cents is not None, "Expected 3 active LOO rows and centroids"
        assert float(cents[1, 0].item()) == 0.5, f"Expected exact 0.5, got {cents[1, 0].item()}"
        cents[1, 0].backward()
        assert z_loo.grad is not None, "Expected grad"
        assert float(z_loo.grad[1, 0].item()) == 0.0, "Self-gradient on LOO centroid must be 0.0"
        assert float(z_loo.grad[0, 0].item()) == 0.5, "Peer gradient on LOO centroid must be 0.5"


def test_pass2_explicit_era_reset_mask_branch() -> None:
    """Cover detect_era_boundary_resets explicit_reset_mask and engine integration."""
    with _restore_fp32_runtime():
        ts = np.array([_TS_2018_01_02_NS + k * NS_PER_DAY for k in range(4)], dtype=np.int64)
        pids = np.full(4, 17, dtype=np.int64)
        explicit = torch.tensor([False, True, False, True], dtype=torch.bool)
        rm = detect_era_boundary_resets(ts, pids, explicit_reset_mask=explicit)
        assert rm.tolist() == [False, True, False, True], f"Unexpected reset mask: {rm.tolist()}"
        eng = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8, num_horizons=3)
        )
        b = _make_mixed_market_batch(n_us=4, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)
        out = eng(replace(b, era_reset_mask=explicit))
        assert out.f1_reset_count >= 2, f"Expected >= 2 resets, got {out.f1_reset_count}"


def test_pass2_branch_cov_runtime_and_scalar_tree_validators() -> None:
    """Exercise remaining strict runtime, scalar, ndarray, and nested int/float tree branches."""
    with _restore_fp32_runtime():
        # assert_strict_ieee_fp32_runtime scalar, ndarray, parameter branches.
        with pytest.raises(TypeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime(
                torch.tensor([1, 2], dtype=torch.int64), require_float=True
            )
        with pytest.raises(ValueError, match="Non-finite"):
            assert_strict_ieee_fp32_runtime(np.array([float("nan")], dtype=np.float32))
        with pytest.raises(TypeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime(np.array([1, 2], dtype=np.int64), require_float=True)
        with pytest.raises(TypeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime(np.float16(1.0))
        with pytest.raises(ValueError, match="Non-finite scalar"):
            assert_strict_ieee_fp32_runtime(np.float32("nan"))
        with pytest.raises(ValueError, match="Non-finite float scalar"):
            assert_strict_ieee_fp32_runtime(float("nan"))
        with pytest.raises(TypeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime(1, require_float=True)
        bad_param_mod = torch.nn.Linear(2, 2, dtype=torch.float32)
        with torch.no_grad():
            bad_param_mod.weight[0, 0] = float("nan")
        with pytest.raises(ValueError, match="Non-finite nn.Parameter"):
            assert_strict_ieee_fp32_runtime(module=bad_param_mod)

        # guarded_backward non-Tensor loss and non-scalar explicit grad_output.
        with pytest.raises(TypeError, match="V15 #1934"):
            guarded_backward("bad")  # type: ignore[arg-type]
        xv = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
        guarded_backward(xv * 3.0, grad_output=torch.ones(2, dtype=torch.float32))
        assert xv.grad is not None and xv.grad.tolist() == [3.0, 3.0], (
            f"Unexpected vector guarded_backward grad: {xv.grad}"
        )

        # Strict int/float scalar validators via PretrainWorldModelConfig.
        for bad_int in (
            np.timedelta64(4, "ns"),
            _ForeignIntEnum.FAKE_US,
            np.uint64(8),
            "8",
        ):
            with pytest.raises(TypeError, match="input_dim"):
                PretrainWorldModelConfig(
                    family_id="F1",
                    input_dim=bad_int,  # type: ignore[arg-type]
                    latent_dim=8,
                )
        with pytest.raises(ValueError, match="signed int64"):
            PretrainWorldModelConfig(family_id="F1", input_dim=10**30, latent_dim=8)
        for bad_flt in (
            np.timedelta64(1, "ns"),
            np.float16(0.5),
            1.0 + 2.0j,
            np.uint64(1),
        ):
            with pytest.raises(TypeError, match="huber_delta"):
                PretrainWorldModelConfig(
                    family_id="F1",
                    input_dim=8,
                    latent_dim=8,
                    huber_delta=bad_flt,  # type: ignore[arg-type]
                )
        with pytest.raises(ValueError, match="overflows"):
            PretrainWorldModelConfig(family_id="F1", input_dim=8, latent_dim=8, huber_delta=10**400)
        with pytest.raises(ValueError, match="balancer_log_var_min"):
            PretrainWorldModelConfig(
                family_id="F1",
                input_dim=8,
                latent_dim=8,
                balancer_log_var_min=1.0,
                balancer_log_var_max=1.0,
            )
        with pytest.raises(TypeError, match="enabled"):
            PretrainWorldModelConfig(
                family_id="F1",
                input_dim=8,
                latent_dim=8,
                enabled=1,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="partition_nonfinite_policy"):
            PretrainWorldModelConfig(
                family_id="F1",
                input_dim=8,
                latent_dim=8,
                partition_nonfinite_policy="bad",  # type: ignore[arg-type]
            )

        # Nested int tree & object ndarray validators.
        assert validate_era_tags_i8([[1, 0], [0, -1]], "e", allowed_ndims=(2,)).shape == (2, 2), (
            "Valid 2-D Python int list must convert cleanly"
        )
        assert validate_mode_a_timestamps_i64([], "ts").shape == (0,), "Empty list allowed"
        with pytest.raises(ValueError, match="length"):
            validate_fm8_partition_ids_i64([17], "p", expected_len=2)
        with pytest.raises(ValueError, match="length"):
            validate_mode_a_timestamps_i64([_TS_2018_01_02_NS], "ts", expected_len=2)
        with pytest.raises(ValueError, match="PADDING_TS_NS"):
            validate_mode_a_timestamps_i64(
                [PADDING_TS_NS], "ts", allow_padding=True, active_mask=np.array([True])
            )
        assert validate_mode_a_timestamps_i64(
            [PADDING_TS_NS], "ts", allow_padding=True, active_mask=np.array([False])
        ).shape == (1,), "Inactive padding timestamp should pass"
        with pytest.raises(TypeError, match="bool dtype"):
            validate_mode_a_timestamps_i64(
                [_TS_2018_01_02_NS], "ts", active_mask=np.array([1], dtype=np.int64)
            )
        for bad_tree, exc_t, pat in (
            ([collections.UserList([1])], TypeError, "UserList"),
            ([np.ma.array([1], mask=[False])], TypeError, "MaskedArray"),
            ([np.datetime64("2020-01-01")], TypeError, "datetime64"),
            ([np.uint64(1)], TypeError, "unsigned"),
            ([[1], [1, 2]], ValueError, "ragged"),
            ([[1], 2], ValueError, "mixes nested"),
            ([np.array([1], dtype=object), np.array([1, 2], dtype=object)], ValueError, "ragged"),
            (np.array([1.5], dtype=np.float32), TypeError, "signed integer"),
            (123, TypeError, "must be a signed integer Tensor"),
        ):
            with pytest.raises(exc_t, match=pat):
                validate_era_tags_i8(bad_tree, "e", allowed_ndims=(1, 2))
        with pytest.raises(ValueError, match="ndim"):
            validate_era_tags_i8(np.ones((1, 1, 1), dtype=np.int8), "e", allowed_ndims=(1, 2))

        obj_ok = np.array([1, 0, -1], dtype=object)
        assert validate_era_tags_i8(obj_ok, "e", allowed_ndims=(1,)).tolist() == [1, 0, -1], (
            "Flat object ndarray of Python ints should validate"
        )
        obj_nested = np.empty((1,), dtype=object)
        obj_nested[0] = np.array([1], dtype=object)
        with pytest.raises(TypeError, match="nested object ndarray"):
            validate_era_tags_i8(obj_nested, "e", allowed_ndims=(1,))
        obj_list = np.empty((1,), dtype=object)
        obj_list[0] = [1]
        with pytest.raises(TypeError, match="nested sequence inside object"):
            validate_era_tags_i8(obj_list, "e", allowed_ndims=(1,))
        obj_cyc = np.empty((1,), dtype=object)
        obj_cyc[0] = obj_cyc
        with pytest.raises(ValueError, match="cyclic object ndarray"):
            validate_era_tags_i8(obj_cyc, "e", allowed_ndims=(1,))

        # _as_strict_float64_1d branches via snr_r2_ceiling_check & CurriculumSessionStream.
        assert (
            snr_r2_ceiling_check(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.5])).n_active == 2
        ), "1-D FP32 Tensor accepted by snr_r2_ceiling_check"
        for bad_f, exc_t, pat in (
            (np.ma.array([1.0, 2.0], mask=[False, True]), TypeError, "MaskedArray"),
            (collections.UserList([1.0, 2.0]), TypeError, "UserList"),
            ([obj_cyc], ValueError, "[Cc]yclic"),
            ([collections.UserList([1.0])], TypeError, "nested"),
            ([[1.0], [2.0]], TypeError, "real IEEE"),
            ([True, False], TypeError, "rejects bool"),
            ([np.timedelta64(1, "ns"), 1.0], TypeError, "rejects timedelta64"),
            ([np.float16(1.0), 2.0], TypeError, "V15 #1934"),
            (["x", "y"], TypeError, "real IEEE"),
            (123, TypeError, "unsupported|float|Tensor"),
            (torch.zeros((2, 2), dtype=torch.float32), ValueError, "1-D"),
        ):
            with pytest.raises(exc_t, match=pat):
                snr_r2_ceiling_check(bad_f, [1.0, 2.0])
        ts1 = np.array([_TS_2018_01_02_NS], dtype=np.int64)
        with pytest.raises(ValueError, match="Non-finite"):
            CurriculumSessionStream(DATASET_WORLD_2000, ts1, ts1 + NS_PER_DAY, [17], [float("nan")])


def test_pass2_branch_cov_ssl_primitives_and_submodules() -> None:
    """Exercise defensive validation & symmetric backward branches across SSL primitives."""
    with _restore_fp32_runtime():
        with pytest.raises(ValueError, match="memory_state"):
            apply_f1_era_boundary_memory_reset(torch.tensor(1.0), [_TS_2018_01_02_NS], [17])
        with pytest.raises(ValueError, match="leading dim"):
            apply_f1_era_boundary_memory_reset(torch.ones(2, 4), [_TS_2018_01_02_NS], [17])

        with pytest.raises(TypeError, match="torch.Tensor"):
            project_so2_unit_pairs_fp64(np.ones((2, 2), dtype=np.float32))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="even"):
            project_so2_unit_pairs_fp64(torch.ones(2, 3))
        with pytest.raises(ValueError, match="shape"):
            so2_geodesic_midpoint_fp64(torch.ones(2, 4), torch.ones(3, 4))

        # target_pairs.requires_grad=True exercises grad_v branch in _SO2GeodesicCosLossFn.
        up = torch.tensor([[1.0, 0.0]], dtype=torch.float32, requires_grad=True)
        vp = torch.tensor([[0.0, 1.0]], dtype=torch.float32, requires_grad=True)
        l_sym = so2_geodesic_angular_loss_fp64(up, vp)
        l_sym.backward()
        assert up.grad is not None and vp.grad is not None, "Both u and v must get gradients"
        assert (
            bool(torch.isfinite(vp.grad).all().item()) and float(vp.grad.abs().max().item()) > 0.0
        ), f"Expected finite nonzero target_pairs grad, got {vp.grad}"
        with pytest.raises(TypeError, match="torch.Tensor"):
            so2_geodesic_angular_loss_fp64(
                np.ones((2, 2), dtype=np.float32),
                torch.ones(2, 2),  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="shape"):
            so2_geodesic_angular_loss_fp64(torch.ones(2, 4), torch.ones(3, 4))
        with pytest.raises(ValueError, match="even"):
            so2_geodesic_angular_loss_fp64(torch.ones(2, 3), torch.ones(2, 3))
        with pytest.raises(TypeError, match="boolean"):
            so2_geodesic_angular_loss_fp64(
                torch.ones(2, 4), torch.ones(2, 4), active_mask=torch.ones(2, dtype=torch.int64)
            )
        with pytest.raises(ValueError, match="active_mask"):
            so2_geodesic_angular_loss_fp64(
                torch.ones(2, 4), torch.ones(2, 4), active_mask=torch.ones(3, dtype=torch.bool)
            )

        # loo_mc_jepa_factor_loss_fp64 branches.
        z3 = torch.randn(3, 4)
        p3 = np.array([17, 17, 17], dtype=np.int64)
        with pytest.raises(ValueError, match="2-D"):
            loo_mc_jepa_factor_loss_fp64(z3, torch.randn(2, 4), fm8_partition_ids=p3)
        with pytest.raises(TypeError, match="boolean"):
            loo_mc_jepa_factor_loss_fp64(
                z3, z3, fm8_partition_ids=p3, active_mask=torch.ones(3, dtype=torch.int64)
            )
        with pytest.raises(ValueError, match="active_mask shape"):
            loo_mc_jepa_factor_loss_fp64(
                z3, z3, fm8_partition_ids=p3, active_mask=torch.ones(2, dtype=torch.bool)
            )
        fp = torch.nn.Linear(4, 4, dtype=torch.float32)
        l_map, n_loo = loo_mc_jepa_factor_loss_fp64(
            z3,
            z3,
            fm8_partition_ids=np.array([17, 17, INACTIVE_FM8_PARTITION_ID], dtype=np.int64),
            active_mask=torch.tensor([True, True, False]),
            factor_proj=fp,
        )
        assert n_loo == 2 and 17 in l_map, "Expected session_ts_ns=None + factor_proj-only path"
        l_s, n_s = loo_mc_jepa_factor_loss_fp64(
            z3[:1], z3[:1], fm8_partition_ids=np.array([17], dtype=np.int64)
        )
        assert n_s == 0 and float(l_s[17].item()) == 0.0, "Singleton partition gives 0.0"

        # router_entropy_kl_loss_fp64 & contractive_spectral_penalty_fp64.
        with pytest.raises(ValueError, match="logits"):
            router_entropy_kl_loss_fp64(torch.randn(3, 1), fm8_partition_ids=p3)
        with pytest.raises(TypeError, match="boolean"):
            router_entropy_kl_loss_fp64(
                z3, fm8_partition_ids=p3, active_mask=torch.ones(3, dtype=torch.int64)
            )
        with pytest.raises(ValueError, match="active_mask shape"):
            router_entropy_kl_loss_fp64(
                z3, fm8_partition_ids=p3, active_mask=torch.ones(2, dtype=torch.bool)
            )
        with pytest.raises(ValueError, match="2-D"):
            contractive_spectral_penalty_fp64(torch.ones(4))

        # quantile_crps_pinball_loss_fp64.
        qp = torch.randn(2, 2, 19)
        qt = torch.randn(2, 2)
        p2 = np.array([17, 17], dtype=np.int64)
        with pytest.raises(ValueError, match="19"):
            quantile_crps_pinball_loss_fp64(torch.randn(2, 2, 5), qt, fm8_partition_ids=p2)
        with pytest.raises(ValueError, match="targets shape"):
            quantile_crps_pinball_loss_fp64(qp, torch.randn(2, 3), fm8_partition_ids=p2)
        with pytest.raises(TypeError, match="boolean"):
            quantile_crps_pinball_loss_fp64(
                qp, qt, fm8_partition_ids=p2, row_valid_mask=torch.ones(2, dtype=torch.int64)
            )
        with pytest.raises(ValueError, match="row_valid_mask shape"):
            quantile_crps_pinball_loss_fp64(
                qp, qt, fm8_partition_ids=p2, row_valid_mask=torch.ones(3, dtype=torch.bool)
            )
        with pytest.raises(ValueError, match="Non-finite active target"):
            quantile_crps_pinball_loss_fp64(
                qp, torch.tensor([[float("nan"), 0.0], [0.0, 0.0]]), fm8_partition_ids=p2
            )
        ql_empty, nq_empty = quantile_crps_pinball_loss_fp64(
            qp, qt, fm8_partition_ids=p2, era_tags=np.full((2, 2), -1, dtype=np.int8)
        )
        assert nq_empty == 0 and float(ql_empty[17].item()) == 0.0, "All-absent CRPS gives 0.0"

        # b1_oof_residual_distillation_loss_fp64.
        t_dec = np.full(2, _TS_2018_01_02_NS, dtype=np.int64)
        t_mat = t_dec - NS_PER_DAY
        with pytest.raises(ValueError, match="shape"):
            b1_oof_residual_distillation_loss_fp64(
                qt,
                torch.randn(2, 3),
                teacher_matured_ts_ns=t_mat,
                decision_ts_ns=t_dec,
                fm8_partition_ids=p2,
            )
        with pytest.raises(TypeError, match="boolean"):
            b1_oof_residual_distillation_loss_fp64(
                qt,
                qt,
                teacher_matured_ts_ns=t_mat,
                decision_ts_ns=t_dec,
                fm8_partition_ids=p2,
                row_valid_mask=torch.ones(2, dtype=torch.int64),
            )
        with pytest.raises(ValueError, match="row_valid_mask shape"):
            b1_oof_residual_distillation_loss_fp64(
                qt,
                qt,
                teacher_matured_ts_ns=t_mat,
                decision_ts_ns=t_dec,
                fm8_partition_ids=p2,
                row_valid_mask=torch.ones(3, dtype=torch.bool),
            )
        with pytest.raises(ValueError, match="PADDING_TS_NS"):
            b1_oof_residual_distillation_loss_fp64(
                qt,
                qt,
                teacher_matured_ts_ns=np.array([PADDING_TS_NS, t_mat[1]], dtype=np.int64),
                decision_ts_ns=t_dec,
                fm8_partition_ids=p2,
            )
        with pytest.raises(ValueError, match="Non-finite active teacher"):
            b1_oof_residual_distillation_loss_fp64(
                qt,
                torch.tensor([[float("inf"), 0.0], [0.0, 0.0]]),
                teacher_matured_ts_ns=t_mat,
                decision_ts_ns=t_dec,
                fm8_partition_ids=p2,
            )

        # compute_effective_rank_fp64 & build_causal_block_feature_mask.
        with pytest.raises(ValueError, match="2-D"):
            compute_effective_rank_fp64(torch.ones(4))
        with pytest.raises(TypeError, match="boolean"):
            compute_effective_rank_fp64(
                torch.ones(2, 2), active_mask=torch.ones(2, dtype=torch.int64)
            )
        with pytest.raises(ValueError, match="active_mask shape"):
            compute_effective_rank_fp64(
                torch.ones(2, 2), active_mask=torch.ones(3, dtype=torch.bool)
            )
        assert compute_effective_rank_fp64(torch.zeros(3, 3)) == 0.0, "Zero matrix gives 0.0"

        m_zero = build_causal_block_feature_mask(
            torch.ones(2, 4, dtype=torch.int8),
            fm8_partition_ids=p2,
            session_ts_ns=t_dec,
            mask_ratio=0.0,
        )
        assert not bool(m_zero.any().item()), "mask_ratio=0.0 must mask zero cells"
        m_hi = build_causal_block_feature_mask(
            np.array([[1, 1, -1, -1]], dtype=np.int8),
            fm8_partition_ids=np.array([17], dtype=np.int64),
            session_ts_ns=np.array([_TS_2018_01_02_NS], dtype=np.int64),
            mask_ratio=0.99,
            block_size=1,
        )
        assert int(m_hi.sum().item()) == 1, "Must leave >= 1 valid feature visible"

        # Public submodule non-Tensor / bad-mask rejections.
        jepa = CausalLatentJEPAPredictor(
            input_dim=4,
            latent_dim=4,
            hidden_dim=8,
            num_horizons=2,
            is_so2_family=False,
            base_momentum=0.99,
            final_momentum=1.0,
            seed=3,
        )
        obs_h = HighSNRObservablePhysicsHead(latent_dim=4, hidden_dim=8, num_observables=2)
        mae_h = MAEFinReconstructor(input_dim=4, latent_dim=4, hidden_dim=8)
        arr4 = np.zeros((2, 4), dtype=np.float32)
        with pytest.raises(TypeError, match="torch.Tensor"):
            jepa.encode_context(arr4)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="torch.Tensor"):
            jepa.encode_target_nograd(arr4)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="torch.Tensor"):
            jepa.predict_target(arr4, 0)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="torch.Tensor"):
            obs_h(arr4)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="torch.Tensor"):
            mae_h(arr4, torch.ones(2, 4, dtype=torch.bool), jepa)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="boolean"):
            mae_h(torch.zeros(2, 4), torch.ones(2, 4, dtype=torch.int64), jepa)
        with pytest.raises(ValueError, match="mae_mask"):
            mae_h(torch.zeros(2, 4), torch.ones(2, 3, dtype=torch.bool), jepa)
        with pytest.raises(TypeError, match="CausalLatentJEPAPredictor"):
            mae_h(torch.zeros(2, 4), torch.ones(2, 4, dtype=torch.bool), obs_h)  # type: ignore[arg-type]


def test_pass2_branch_cov_engine_and_curriculum_edges() -> None:
    """Exercise remaining Engine, CurriculumSessionStream, Sampler, and SNR edge branches."""
    with _restore_fp32_runtime():
        with pytest.raises(TypeError, match="PretrainWorldModelConfig"):
            PretrainWorldModelEngine("bad")  # type: ignore[arg-type]
        eng_f5 = PretrainWorldModelEngine(
            PretrainWorldModelConfig(family_id="F5", input_dim=8, latent_dim=8, num_horizons=3)
        )
        assert float(eng_f5._f1_orthogonality_penalty_fp64(torch.device("cpu")).item()) == 0.0, (
            "Non-F1 orthogonality helper returns 0.0"
        )
        with pytest.raises(TypeError, match="PretrainWorldModelBatch"):
            eng_f5("bad")  # type: ignore[arg-type]
        b = _make_mixed_market_batch(n_us=3, n_cn=0, n_crypto=0, input_dim=8, num_horizons=3)
        with pytest.raises(ValueError, match="matching 2-D"):
            eng_f5(replace(b, target_features=torch.randn(2, 8)))
        with pytest.raises(ValueError, match="input feature dim"):
            eng_f5(
                replace(b, context_features=torch.randn(3, 6), target_features=torch.randn(3, 6))
            )
        # Optional targets WITHOUT explicit *_era_tags default to FRESH (+1).
        out_def = eng_f5(
            replace(
                b, observable_era_tags=None, f5_quantile_era_tags=None, b1_teacher_era_tags=None
            )
        )
        assert math.isfinite(float(out_def.total_loss.item())), "Default era tags must succeed"
        # All-False row_valid_mask yields 0 active partitions & exact 0.0 total_loss.
        out_empty = eng_f5(replace(b, row_valid_mask=torch.zeros(3, dtype=torch.bool)))
        assert float(out_empty.total_loss.item()) == 0.0 and out_empty.task_telemetry == {}, (
            "All-False row_valid_mask must return 0.0 loss and empty telemetry"
        )

        # CurriculumSessionStream error & overlay-type branches.
        ts2 = np.array([_TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY], dtype=np.int64)
        with pytest.raises(ValueError, match="non-empty"):
            CurriculumSessionStream(DATASET_WORLD_2000, [], [], [], [])
        with pytest.raises(ValueError, match="realized_vol_past length"):
            CurriculumSessionStream(DATASET_WORLD_2000, ts2, ts2 + NS_PER_DAY, [17, 17], [0.01])
        with pytest.raises(ValueError, match=">= 0.0"):
            CurriculumSessionStream(
                DATASET_WORLD_2000, ts2, ts2 + NS_PER_DAY, [17, 17], [0.01, -0.1]
            )
        ok_t = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts2,
            ts2 + NS_PER_DAY,
            [17, 17],
            [0.01, 0.02],
            has_encyclopedia_overlay=torch.tensor([True, False], dtype=torch.bool),
        )
        ok_l = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts2,
            ts2 + NS_PER_DAY,
            [17, 17],
            [0.01, 0.02],
            has_encyclopedia_overlay=[True, np.bool_(False)],
        )
        assert ok_t._overlay_bool is not None and ok_l._overlay_bool is not None, (
            "Bool tensor and strict bool list overlays should initialize"
        )
        for bad_ov, exc_t, pat in (
            (np.ma.array([True, False], mask=[False, True]), TypeError, "MaskedArray"),
            (collections.UserList([True, False]), TypeError, "UserList"),
            (torch.tensor([1, 0], dtype=torch.int64), TypeError, "bool dtype"),
            (np.array([1, 0], dtype=np.int64), TypeError, "bool dtype"),
            ([True, 1], TypeError, "strict booleans"),
            (123, TypeError, "unsupported type"),
            ([True], ValueError, "shape"),
        ):
            with pytest.raises(exc_t, match=pat):
                CurriculumSessionStream(
                    DATASET_WORLD_2000,
                    ts2,
                    ts2 + NS_PER_DAY,
                    [17, 17],
                    [0.01, 0.02],
                    has_encyclopedia_overlay=bad_ov,
                )

        # MultiEraCurriculumConfig & MultiEraCurriculumSampler branches.
        with pytest.raises(ValueError, match="INT64_MIN"):
            MultiEraCurriculumConfig(window_len=1, val_start_ts_ns=INT64_MIN)
        with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
            MultiEraCurriculumConfig(window_len=1, val_start_ts_ns=SEAL_CUTOFF_TS_NS + 1)
        with pytest.raises(ValueError, match="earliest allowed"):
            MultiEraCurriculumConfig(window_len=1, val_start_ts_ns=EARLIEST_VALID_TS_NS - 1)
        with pytest.raises(ValueError, match="val_end_ts_ns"):
            MultiEraCurriculumConfig(
                window_len=1, val_start_ts_ns=_TS_2018_01_02_NS, val_end_ts_ns=_TS_2018_01_02_NS - 1
            )
        with pytest.raises(SealViolationError, match="SEAL_CUTOFF_TS_NS"):
            MultiEraCurriculumConfig(
                window_len=1, val_start_ts_ns=_TS_2018_01_02_NS, val_end_ts_ns=SEAL_CUTOFF_TS_NS + 1
            )
        cfg_ok = MultiEraCurriculumConfig(
            window_len=2,
            val_start_ts_ns=_TS_2018_01_02_NS + 10 * NS_PER_DAY,
            deduplicate_overlap=False,
        )
        with pytest.raises(ValueError, match="non-empty"):
            MultiEraCurriculumSampler([], cfg_ok)
        with pytest.raises(TypeError, match="MultiEraCurriculumConfig"):
            MultiEraCurriculumSampler([ok_t], "bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="CurriculumSessionStream"):
            MultiEraCurriculumSampler(["bad"], cfg_ok)  # type: ignore[list-item]
        ts_dup = np.array(
            [_TS_2018_01_02_NS, _TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY], dtype=np.int64
        )
        s_dup = CurriculumSessionStream(
            DATASET_WORLD_2000, ts_dup, ts_dup + NS_PER_DAY, [17, 17, 17], [0.01, 0.01, 0.02]
        )
        sm_dup = MultiEraCurriculumSampler([s_dup], cfg_ok)
        assert len(sm_dup.windows) == 1, (
            "Duplicate-ts window skipped while strictly increasing kept"
        )
        with pytest.raises(TypeError, match="CurriculumPhase"):
            sm_dup.compute_unnormalized_scores("WARMUP_MACRO_VOL")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="replace=False"):
            sm_dup.sample_batch(batch_size=5, step=0, total_steps=10, replace=False)

        # snr_r2_ceiling_check remaining branches.
        with pytest.raises(ValueError, match="shape"):
            snr_r2_ceiling_check([0.0, 1.0], [0.0])
        with pytest.raises(ValueError, match="Non-finite active"):
            snr_r2_ceiling_check([0.0, float("nan")], [0.0, 1.0])
        d_vol = snr_r2_ceiling_check([0.0, 1.0, 2.0], [0.0, 0.5, 1.5], head_kind="physics_vol")
        assert d_vol.max_plausible_r2 == 0.85, "Expected 0.85 ceiling for physics_vol"
        d_flat = snr_r2_ceiling_check([1.0, 1.0], [1.0, 2.0])
        assert d_flat.sst_fp64 == 0.0 and d_flat.sse_fp64 == 1.0 and d_flat.r2_fp64 == 0.0, (
            f"Unexpected flat-target diagnostic: {d_flat}"
        )


# ---------------------------------------------------------------------------
# 11. Pass 3 Adversarial Certification Polish Tests (#2557 / #2558)
# ---------------------------------------------------------------------------


def test_pass3_p1_1_resolve_source_rows_fm8_maturity_metadata_and_readonly() -> None:
    """P2-AUDIT-P1-1: resolve_source_rows rejects FM-8 swaps, tampered label_mat & bad shapes."""
    with _restore_fp32_runtime():
        ts = np.array([MODERN_2000_START_TS_NS + k * NS_PER_DAY for k in range(5)], dtype=np.int64)
        s_us = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts,
            ts + NS_PER_DAY,
            np.full(5, 17, dtype=np.int64),
            np.full(5, 0.02),
        )
        s_cn = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts,
            ts + NS_PER_DAY,
            np.full(5, 35, dtype=np.int64),
            np.full(5, 0.02),
        )
        for arr in (
            s_us._session_ts_i64,
            s_us._label_mat_i64,
            s_us._fm8_i64,
            s_us._vol_f64,
            s_us._overlay_bool,
        ):
            assert arr is not None and not arr.flags.writeable, (
                "CurriculumSessionStream internal copied arrays must be read-only"
            )

        cfg = MultiEraCurriculumConfig(
            window_len=4,
            val_start_ts_ns=MODERN_2000_START_TS_NS + 50 * NS_PER_DAY,
            embargo_ns=NS_PER_DAY,
        )
        sampler = MultiEraCurriculumSampler([s_us, s_cn], cfg)
        w_us = [w for w in sampler.windows if w.fm8_partition_id == 17][0]
        assert len(w_us.resolve_source_rows([s_us, s_cn])) == 4, "Valid order must succeed"

        # Swapped same-world [s_cn, s_us] sharing identical timestamps must fail closed!
        with pytest.raises(ValueError, match="FM-8 partition mismatch"):
            w_us.resolve_source_rows([s_cn, s_us])

        # Tampered unpurged label_mat_ts_ns stream must fail closed!
        s_us_unpurged = CurriculumSessionStream(
            DATASET_WORLD_2000,
            ts,
            ts + 200 * NS_PER_DAY,
            np.full(5, 17, dtype=np.int64),
            np.full(5, 0.02),
        )
        with pytest.raises(ValueError, match="Label maturity mismatch"):
            w_us.resolve_source_rows([s_us_unpurged, s_cn])

        # Deduplicated conservative max label_mat_ts_ns (strm.mat <= window.mat) stays valid.
        s_us_1926_longer = CurriculumSessionStream(
            DATASET_WORLD_1926,
            ts,
            ts + 3 * NS_PER_DAY,
            np.full(5, 17, dtype=np.int64),
            np.full(5, 0.02),
        )
        sm_dedup = MultiEraCurriculumSampler([s_us, s_us_1926_longer], cfg)
        assert len(sm_dedup.windows[0].resolve_source_rows([s_us, s_us_1926_longer])) == 4, (
            "Dedup window with conservative max label_mat_ts_ns must resolve cleanly"
        )

        # Malformed window metadata shapes fail closed.
        with pytest.raises(ValueError, match="1-D"):
            replace(w_us, session_ts_ns=w_us.session_ts_ns.reshape(2, 2)).resolve_source_rows(
                [s_us, s_cn]
            )
        with pytest.raises(ValueError, match="metadata shape mismatch"):
            replace(w_us, source_dataset_worlds=w_us.source_dataset_worlds[:2]).resolve_source_rows(
                [s_us, s_cn]
            )
        with pytest.raises(ValueError, match="metadata shape mismatch"):
            replace(w_us, label_mat_ts_ns=w_us.label_mat_ts_ns[:2]).resolve_source_rows(
                [s_us, s_cn]
            )


def test_pass3_p1_2_f1_reset_backward_guard_and_loo_proj_validation() -> None:
    """P2-AUDIT-P1-2: F1 reset bwd autocast guard & LOO proj module/output #1934 validation."""
    with _restore_fp32_runtime():
        ts2 = np.array([_TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY], dtype=np.int64)
        p2 = np.array([17, 17], dtype=np.int64)
        for dt in (torch.float32, torch.float64):
            ms = torch.ones((2, 4), dtype=dt, requires_grad=True)
            cleared, _ = apply_f1_era_boundary_memory_reset(ms, ts2, p2)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                with pytest.raises(RuntimeError, match="V15 #1934.*autocast"):
                    cleared.sum().backward()

        # Singleton N=1 partition must STILL reject bf16 self_proj / factor_proj!
        z1 = torch.randn(1, 4, dtype=torch.float32)
        lin_bf16 = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
        lin_f32 = torch.nn.Linear(4, 4, dtype=torch.float32)
        with pytest.raises(TypeError, match="V15 #1934"):
            loo_mc_jepa_factor_loss_fp64(
                z1, z1, fm8_partition_ids=[17], self_proj=lin_bf16, factor_proj=lin_f32
            )
        with pytest.raises(TypeError, match="V15 #1934"):
            loo_mc_jepa_factor_loss_fp64(z1, z1, fm8_partition_ids=[17], factor_proj=lin_bf16)

        # Custom nn.Module with no bad params that emits bf16 or non-Tensor at N_g >= 2.
        class _BF16OutputMod(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.to(dtype=torch.bfloat16)

        class _BadReturnMod(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> object:
                return "not_a_tensor"

        z2 = torch.randn(2, 4, dtype=torch.float32)
        ts_same = np.full(2, _TS_2018_01_02_NS, dtype=np.int64)
        with pytest.raises(TypeError, match="V15 #1934"):
            loo_mc_jepa_factor_loss_fp64(
                z2,
                z2,
                fm8_partition_ids=p2,
                session_ts_ns=ts_same,
                self_proj=_BF16OutputMod(),
                factor_proj=lin_f32,
            )
        with pytest.raises(TypeError, match="V15 #1934"):
            loo_mc_jepa_factor_loss_fp64(
                z2, z2, fm8_partition_ids=p2, session_ts_ns=ts_same, factor_proj=_BF16OutputMod()
            )
        with pytest.raises(TypeError, match="must be torch.Tensor"):
            loo_mc_jepa_factor_loss_fp64(
                z2, z2, fm8_partition_ids=p2, session_ts_ns=ts_same, factor_proj=_BadReturnMod()
            )


def test_pass3_p1_3_f2_polar_ema_flt_max_diagonal_and_mom_zero_exact() -> None:
    """P2-AUDIT-P1-3: F2 polar EMA stays finite on [3e38, ±3e38] and is bit-exact at mom==0.0."""
    with _restore_fp32_runtime():
        # Diagonal pairs with r = sqrt(2)*3e38 > FLT_MAX rotated onto x-axis at mom=0.5.
        j_half = CausalLatentJEPAPredictor(
            input_dim=4,
            latent_dim=4,
            hidden_dim=4,
            num_horizons=2,
            is_so2_family=True,
            base_momentum=0.5,
            final_momentum=0.5,
            seed=11,
        )
        with torch.no_grad():
            j_half.target_encoder.fc2.weight.zero_()
            j_half.context_encoder.fc2.weight.zero_()
            j_half.target_encoder.fc2.weight[0, 0] = 3.0e38
            j_half.target_encoder.fc2.weight[1, 0] = 3.0e38
            j_half.context_encoder.fc2.weight[0, 0] = 3.0e38
            j_half.context_encoder.fc2.weight[1, 0] = -3.0e38
        assert_strict_ieee_fp32_runtime(module=j_half)
        mom_applied = j_half.update_ema_target(step=0, total_steps=10)
        assert mom_applied == 0.5, f"Expected mom=0.5, got {mom_applied}"
        assert_strict_ieee_fp32_runtime(module=j_half)
        w00 = float(j_half.target_encoder.fc2.weight[0, 0].item())
        w10 = float(j_half.target_encoder.fc2.weight[1, 0].item())
        assert math.isfinite(w00) and w00 > 3.0e38 and abs(w10) < 1.0e24, (
            f"Expected finite x-axis-capped pair, got [{w00}, {w10}]"
        )

        # Bit-exact p_tgt == p_ctx copy at mom == 0.0 (antipodal, orthogonal, zero-tgt).
        j_zero = CausalLatentJEPAPredictor(
            input_dim=4,
            latent_dim=4,
            hidden_dim=4,
            num_horizons=2,
            is_so2_family=True,
            base_momentum=0.0,
            final_momentum=0.0,
            seed=13,
        )
        with torch.no_grad():
            j_zero.target_encoder.fc2.weight.copy_(
                torch.tensor(
                    [
                        [-1.0, 0.0, 0.0, 2.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, -3.0],
                        [0.0, 0.0, 0.0, 0.0],
                    ],
                    dtype=torch.float32,
                )
            )
            j_zero.context_encoder.fc2.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 1.0, 3.0, -2.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 3.0],
                        [2.0, 1.0, -1.0, 0.0],
                    ],
                    dtype=torch.float32,
                )
            )
        assert j_zero.update_ema_target(step=0, total_steps=10) == 0.0, "Expected mom==0.0"
        assert torch.equal(j_zero.target_encoder.fc2.weight, j_zero.context_encoder.fc2.weight), (
            "momentum==0.0 must copy context_encoder.fc2.weight bit-exactly with zero trig drift"
        )


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    exp_scale=st.integers(min_value=-40, max_value=38),
    ang1=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
    ang2=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
    mom=st.sampled_from((0.0, 0.25, 0.5, 0.9, 1.0)),
)
def test_hypothesis_pass3_f2_polar_ema_always_finite_and_endpoints_exact(
    exp_scale: int, ang1: float, ang2: float, mom: float
) -> None:
    """Property #15: F2 polar EMA is always finite in FP32 and bit-exact at mom in {0.0, 1.0}."""
    with _restore_fp32_runtime():
        f32_max = float(torch.finfo(torch.float32).max)
        r = min(float(10.0**exp_scale), f32_max)
        j = CausalLatentJEPAPredictor(
            input_dim=2,
            latent_dim=2,
            hidden_dim=2,
            num_horizons=1,
            is_so2_family=True,
            base_momentum=mom,
            final_momentum=mom,
            seed=1,
        )
        with torch.no_grad():
            j.target_encoder.fc2.weight.zero_()
            j.context_encoder.fc2.weight.zero_()
            j.target_encoder.fc2.weight[0, 0] = max(-f32_max, min(f32_max, r * math.cos(ang1)))
            j.target_encoder.fc2.weight[1, 0] = max(-f32_max, min(f32_max, r * math.sin(ang1)))
            j.context_encoder.fc2.weight[0, 0] = max(-f32_max, min(f32_max, r * math.cos(ang2)))
            j.context_encoder.fc2.weight[1, 0] = max(-f32_max, min(f32_max, r * math.sin(ang2)))
        w_t0 = j.target_encoder.fc2.weight.clone()
        w_c0 = j.context_encoder.fc2.weight.clone()
        j.update_ema_target(step=0, total_steps=5)
        assert bool(torch.isfinite(j.target_encoder.fc2.weight).all().item()), (
            f"F2 EMA produced non-finite weight at r={r}, mom={mom}"
        )
        if mom == 1.0:
            assert torch.equal(j.target_encoder.fc2.weight, w_t0), "mom=1.0 not bit-exact"
        if mom == 0.0:
            assert torch.equal(j.target_encoder.fc2.weight, w_c0), "mom=0.0 not bit-exact"


def test_pass3_p1_4_adjacent_validator_boundaries() -> None:
    """P2-AUDIT-P1-4: empty active_mask, timedelta64/datetime64, pre-.device checks, 0-D overlay."""
    with _restore_fp32_runtime():
        # (a) validate_mode_a_timestamps_i64([], active_mask=...) validates before early return.
        assert validate_mode_a_timestamps_i64(
            [], "ts", active_mask=np.zeros(0, dtype=np.bool_)
        ).shape == (0,), "Valid empty bool active_mask must succeed"
        for bad_am, exc_t in (
            ("bad", TypeError),
            (torch.zeros(0, dtype=torch.int64), TypeError),
            (np.array([True], dtype=np.bool_), ValueError),
            (np.ma.array([], mask=[], dtype=np.bool_), TypeError),
            (collections.UserList([]), TypeError),
            (collections.deque([]), TypeError),
        ):
            with pytest.raises(exc_t, match="active_mask"):
                validate_mode_a_timestamps_i64([], "ts", active_mask=bad_am)

        # (b) assert_strict_ieee_fp32_runtime(..., require_float=False) rejects timedelta/datetime.
        for bad_temp in (
            np.timedelta64(1, "ns"),
            np.datetime64("2020-01-01"),
            np.array([1, 2], dtype="timedelta64[ns]"),
            np.array(["2020-01-01"], dtype="datetime64[ns]"),
        ):
            with pytest.raises(TypeError, match="V15 #1934"):
                assert_strict_ieee_fp32_runtime(bad_temp, require_float=False)

        # (c) All pre-.device sites reject both "bad" and NumPy 2.5.3 ndarray (.device == "cpu").
        qh = _Monotonic19QHead(latent_dim=4, hidden_dim=8, num_horizons=2, seed=1)
        np22 = np.zeros((2, 2), dtype=np.float32)
        t22 = torch.zeros((2, 2), dtype=torch.float32)
        ts2 = np.full(2, _TS_2018_01_02_NS, dtype=np.int64)
        p2 = np.array([17, 17], dtype=np.int64)
        for bad_in in ("bad", np22):
            calls = [
                lambda b=bad_in: apply_f1_era_boundary_memory_reset(b, ts2, p2),  # type: ignore[arg-type]
                lambda b=bad_in: so2_geodesic_midpoint_fp64(b, t22),  # type: ignore[arg-type]
                lambda b=bad_in: so2_geodesic_ema_update_fp64(b, t22, 0.5),  # type: ignore[arg-type]
                lambda b=bad_in: loo_mc_jepa_factor_loss_fp64(b, t22, fm8_partition_ids=p2),  # type: ignore[arg-type]
                lambda b=bad_in: router_entropy_kl_loss_fp64(b, fm8_partition_ids=p2),  # type: ignore[arg-type]
                lambda b=bad_in: contractive_spectral_penalty_fp64(b),  # type: ignore[arg-type]
                lambda b=bad_in: quantile_crps_pinball_loss_fp64(b, t22, fm8_partition_ids=p2),  # type: ignore[arg-type]
                lambda b=bad_in: b1_oof_residual_distillation_loss_fp64(
                    b,
                    t22,
                    teacher_matured_ts_ns=ts2 - NS_PER_DAY,
                    decision_ts_ns=ts2,
                    fm8_partition_ids=p2,
                ),  # type: ignore[arg-type]
                lambda b=bad_in: compute_effective_rank_fp64(b),  # type: ignore[arg-type]
                lambda b=bad_in: qh(b),  # type: ignore[arg-type]
                lambda b=bad_in: _ProjectSO2UnitPairsFn.backward(object(), b),  # type: ignore[arg-type]
                lambda b=bad_in: _SO2GeodesicCosLossFn.backward(object(), b),  # type: ignore[arg-type]
            ]
            for fn in calls:
                with pytest.raises(TypeError, match="must be torch.Tensor"):
                    fn()

        # (d) 0-D and 2-D has_encyclopedia_overlay raise ValueError (never IndexError!).
        ts_s = np.array([_TS_2018_01_02_NS, _TS_2018_01_02_NS + NS_PER_DAY], dtype=np.int64)
        for bad_ov in (np.array(True), torch.tensor(True), np.ones((2, 1), dtype=np.bool_)):
            with pytest.raises(ValueError, match="has_encyclopedia_overlay shape"):
                CurriculumSessionStream(
                    DATASET_WORLD_2000,
                    ts_s,
                    ts_s + NS_PER_DAY,
                    [17, 17],
                    [0.01, 0.02],
                    has_encyclopedia_overlay=bad_ov,
                )


def test_pass3_p2_1_balancer_combine_mapping_unknown_keys_and_count_bounds() -> None:
    """P2-AUDIT-P2-1: enforce Mapping inputs, reject unknown raw_losses keys & n_act > n_tot."""
    with _restore_fp32_runtime():
        bal = HomoscedasticUncertaintyBalancer(("a", "b"))
        t1 = torch.tensor(1.0, dtype=torch.float32)
        with pytest.raises(TypeError, match="raw_losses must be a Mapping"):
            bal.combine(
                raw_losses=["a"],  # type: ignore[arg-type]
                active_counts={"a": (1, 1)},
                effective_ranks={"a": 1.0},
            )
        with pytest.raises(TypeError, match="active_counts must be a Mapping"):
            bal.combine(
                raw_losses={"a": t1},
                active_counts=[("a", (1, 1))],  # type: ignore[arg-type]
                effective_ranks={"a": 1.0},
            )
        with pytest.raises(TypeError, match="effective_ranks must be a Mapping"):
            bal.combine(
                raw_losses={"a": t1},
                active_counts={"a": (1, 1)},
                effective_ranks=[1.0],  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="unknown task key"):
            bal.combine(
                raw_losses={"a": t1, "extra": torch.tensor(1.0, dtype=torch.bfloat16)},
                active_counts={"a": (1, 1)},
                effective_ranks={"a": 1.0},
            )
        with pytest.raises(ValueError, match="n_active .* > n_total"):
            bal.combine(
                raw_losses={"a": t1},
                active_counts={"a": (10, 2)},
                effective_ranks={"a": 1.0},
            )
        # Superset valid keys in fixed_weights remain accepted.
        tot, _ = bal.combine(
            raw_losses={"a": t1},
            active_counts={"a": (1, 2)},
            effective_ranks={"a": 1.0},
            fixed_weights={"a": 2.0, "other_family_task": 0.5},
            use_uncertainty=False,
        )
        assert float(tot.item()) == 2.0, f"Expected 2.0, got {tot.item()}"


def test_pass3_p2_2_loo_strict_return_centroids_and_snr_cross_scale() -> None:
    """P2-AUDIT-P2-2: strict bool return_centroids, updated doc, & decoupled SNR prescaling."""
    with _restore_fp32_runtime():
        doc = loo_mc_jepa_factor_loss_fp64.__doc__ or ""
        assert "prefix_excl" in doc and "suffix_excl" in doc, (
            "LOO docstring must document median-anchored exclusive prefix+suffix cumsum"
        )
        z2 = torch.randn(2, 4)
        with pytest.raises(TypeError, match="return_centroids"):
            loo_mc_jepa_factor_loss_fp64(
                z2,
                z2,
                fm8_partition_ids=[17, 17],
                return_centroids=1,  # type: ignore[arg-type]
            )

        d_cs = snr_r2_ceiling_check([0.0, 1.0], [0.0, 1e308])
        assert d_cs.sst_fp64 == 0.5, f"Expected exact sst=0.5, got {d_cs.sst_fp64}"
        assert math.isinf(d_cs.sse_fp64) and d_cs.sse_fp64 > 0.0, f"Expected +inf sse: {d_cs}"
        assert d_cs.r2_fp64 == float("-inf"), f"Expected r2=-inf, got {d_cs.r2_fp64}"
        assert d_cs.implied_snr == 0.0 and d_cs.leakage_alarm is False, (
            f"Expected implied_snr=0.0 and leakage_alarm=False: {d_cs}"
        )

        d_both_inf = snr_r2_ceiling_check([-1e308, 1e308], [0.0, 0.0])
        assert math.isinf(d_both_inf.sst_fp64) and math.isinf(d_both_inf.sse_fp64), (
            f"Expected inf sst/sse: {d_both_inf}"
        )
        assert d_both_inf.r2_fp64 == 0.0, f"Expected exact r2=0.0, got {d_both_inf.r2_fp64}"

        d_rev = snr_r2_ceiling_check([0.0, 1e308], [0.0, 1e-320])
        assert d_rev.r2_fp64 == -1.0, f"Expected exact r2=-1.0, got {d_rev.r2_fp64}"


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(pred_exp=st.integers(min_value=-100, max_value=308))
def test_hypothesis_pass3_snr_cross_scale_exact_sst(pred_exp: int) -> None:
    """Property #16: sst_fp64 of [0.0, 1.0] stays exact 0.5 regardless of y_pred magnitude."""
    with _restore_fp32_runtime():
        yp = float(10.0**pred_exp)
        d = snr_r2_ceiling_check([0.0, 1.0], [0.0, yp])
        assert d.sst_fp64 == 0.5, f"sst drifted at yp=1e{pred_exp}: {d.sst_fp64}"
        assert not math.isnan(d.r2_fp64) and not math.isnan(d.sse_fp64), (
            f"Unexpected NaN at yp=1e{pred_exp}: {d}"
        )


# ---------------------------------------------------------------------------
# 12. Pass 4 Final Certification Polish Tests (#2572, #2576, #2577)
# ---------------------------------------------------------------------------


def test_pass4_loo_self_proj_only_and_exact_output_shapes() -> None:
    """CARBON-C4F-R3-P1-1 / P3-AUDIT-P2-1: standalone self_proj active & strict (ng, d) shapes."""
    with _restore_fp32_runtime():
        gen = torch.Generator(device="cpu").manual_seed(29)
        z = torch.randn(4, 6, generator=gen, dtype=torch.float32, requires_grad=True)
        tgt = torch.randn(4, 6, generator=gen, dtype=torch.float32)
        sp = torch.nn.Linear(6, 6, dtype=torch.float32)
        pids = [17, 17, 17, 17]
        l_map, n_act = loo_mc_jepa_factor_loss_fp64(
            z, tgt, fm8_partition_ids=pids, self_proj=sp, factor_proj=None
        )
        assert n_act == 4, f"Expected 4 active LOO rows, got {n_act}"
        l_map[17].backward()
        assert sp.weight.grad is not None and float(sp.weight.grad.abs().max().item()) > 0.0, (
            "Standalone self_proj must receive live nonzero gradient when factor_proj is None"
        )
        assert z.grad is not None and float(z.grad.abs().max().item()) > 0.0, (
            "Latents must receive live nonzero gradient through standalone self_proj"
        )

        # Custom bf16-returning module fails closed when factor_proj is None.
        class _BF16OutMod(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.to(dtype=torch.bfloat16)

        with pytest.raises(TypeError, match="V15 #1934"):
            loo_mc_jepa_factor_loss_fp64(
                z.detach(), tgt, fm8_partition_ids=pids, self_proj=_BF16OutMod(), factor_proj=None
            )

        # Mis-shaped (ng, 1) projections fail closed (no silent broadcasting across D).
        bad_sp = torch.nn.Linear(6, 1, dtype=torch.float32)
        bad_fp = torch.nn.Linear(6, 1, dtype=torch.float32)
        with pytest.raises(ValueError, match="self_proj output shape"):
            loo_mc_jepa_factor_loss_fp64(
                z.detach(), tgt, fm8_partition_ids=pids, self_proj=bad_sp, factor_proj=None
            )
        with pytest.raises(ValueError, match="factor_proj output shape"):
            loo_mc_jepa_factor_loss_fp64(
                z.detach(), tgt, fm8_partition_ids=pids, self_proj=None, factor_proj=bad_fp
            )


def test_pass4_exported_module_constructor_strict_validation() -> None:
    """CARBON-C4F-R3-P2-1: exported __init__ constructors strictly validate bool/int/float args."""
    with pytest.raises(TypeError, match="is_so2_family"):
        CausalLatentJEPAPredictor(
            input_dim=4,
            latent_dim=4,
            hidden_dim=8,
            num_horizons=2,
            is_so2_family="false",  # type: ignore[arg-type]
            base_momentum=0.99,
            final_momentum=1.0,
            seed=1,
        )
    with pytest.raises(ValueError, match="even latent_dim >= 2"):
        CausalLatentJEPAPredictor(
            input_dim=4,
            latent_dim=3,
            hidden_dim=8,
            num_horizons=2,
            is_so2_family=True,
            base_momentum=0.99,
            final_momentum=1.0,
            seed=1,
        )
    with pytest.raises(ValueError, match="base_momentum"):
        CausalLatentJEPAPredictor(
            input_dim=4,
            latent_dim=4,
            hidden_dim=8,
            num_horizons=2,
            is_so2_family=False,
            base_momentum=2.5,
            final_momentum=1.0,
            seed=1,
        )
    with pytest.raises(ValueError, match="final_momentum"):
        CausalLatentJEPAPredictor(
            input_dim=4,
            latent_dim=4,
            hidden_dim=8,
            num_horizons=2,
            is_so2_family=False,
            base_momentum=0.5,
            final_momentum=-0.1,
            seed=1,
        )
    with pytest.raises(ValueError, match="input_dim"):
        CausalLatentJEPAPredictor(
            input_dim=0,
            latent_dim=4,
            hidden_dim=8,
            num_horizons=2,
            is_so2_family=False,
            base_momentum=0.5,
            final_momentum=1.0,
            seed=1,
        )
    with pytest.raises(TypeError, match="num_observables"):
        HighSNRObservablePhysicsHead(latent_dim=4, hidden_dim=8, num_observables=True)
    with pytest.raises(ValueError, match="hidden_dim"):
        HighSNRObservablePhysicsHead(latent_dim=4, hidden_dim=0, num_observables=2)
    with pytest.raises(ValueError, match="input_dim"):
        MAEFinReconstructor(input_dim=0, latent_dim=4, hidden_dim=8)
    with pytest.raises(TypeError, match="seed"):
        MAEFinReconstructor(input_dim=4, latent_dim=4, hidden_dim=8, seed=False)


def test_pass4_resolve_source_rows_strict_signed_int_dtypes() -> None:
    """CARBON-C4F-R3-P2-2: resolve_source_rows rejects bool/float/uint/timedelta/object/masked."""
    with _restore_fp32_runtime():
        ts = np.array(
            [MODERN_2000_START_TS_NS, MODERN_2000_START_TS_NS + NS_PER_DAY], dtype=np.int64
        )
        s1 = CurriculumSessionStream(
            DATASET_WORLD_2000, ts, ts + NS_PER_DAY, [17, 17], [0.02, 0.02]
        )
        cfg = MultiEraCurriculumConfig(
            window_len=2, val_start_ts_ns=MODERN_2000_START_TS_NS + 10 * NS_PER_DAY
        )
        w = MultiEraCurriculumSampler([s1], cfg).windows[0]
        for field_name, bad_arr in (
            ("source_indices", np.array([0.9, 1.9], dtype=np.float64)),
            ("source_stream_indices", np.array([False, False], dtype=np.bool_)),
            ("source_indices", np.array([0, 1], dtype=np.uint64)),
            ("session_ts_ns", np.array([1, 2], dtype="timedelta64[ns]")),
            ("label_mat_ts_ns", np.array([1, 2], dtype=object)),
            ("source_indices", np.ma.array([0, 1], mask=[False, False])),
            ("session_ts_ns", [int(ts[0]), int(ts[1])]),
        ):
            with pytest.raises(TypeError, match=f"CurriculumWindow\\.{field_name}"):
                replace(w, **{field_name: bad_arr}).resolve_source_rows([s1])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="fm8_partition_id"):
            replace(w, fm8_partition_id=True).resolve_source_rows([s1])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="source_dataset_worlds must be a tuple"):
            replace(
                w,
                source_dataset_worlds=[s1.resolved_world, s1.resolved_world],  # type: ignore[arg-type]
            ).resolve_source_rows([s1])
        with pytest.raises(TypeError, match="source_dataset_worlds must be a tuple"):
            replace(w, source_dataset_worlds=123).resolve_source_rows([s1])  # type: ignore[arg-type]


def test_pass4_runtime_ndarray_kind_allowlist_and_remaining_exported_guards() -> None:
    """P3-AUDIT-P2-2 & P3-AUDIT-P2-3: ndarray kind allowlist + AutogradGuard.apply + AGC guard."""
    with _restore_fp32_runtime():
        bad_ndarrays = [
            np.zeros(2, dtype=[("a", "<f2")]),
            np.zeros(2, dtype=[("a", "<c8")]),
            np.array([np.float16(1.0)], dtype=object),
            np.array(["a", "b"], dtype="<U1"),
            np.array([b"a", b"b"], dtype="|S1"),
            np.array(["a", "b"], dtype=np.dtypes.StringDType()),
        ]
        for arr in bad_ndarrays:
            with pytest.raises(TypeError, match="V15 #1934.*non-numeric"):
                assert_strict_ieee_fp32_runtime(arr, require_float=False)
        # Valid bool/signed/unsigned/float32 still accepted when require_float=False.
        assert_strict_ieee_fp32_runtime(
            np.array([True], dtype=np.bool_),
            np.array([1], dtype=np.int64),
            np.array([1], dtype=np.uint8),
            np.array([1.0], dtype=np.float32),
            require_float=False,
        )

        for bad_x in ("bad", np.zeros((2, 2), dtype=np.float32)):
            with pytest.raises(TypeError, match="must be torch.Tensor"):
                StrictIEEEFP32AutogradGuard.apply(bad_x, None, False)

        with pytest.raises(TypeError, match="module must be torch.nn.Module"):
            get_agc_excluded_param_ids("bad")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 13. Pass 5 Final 10.0/10 Polish Tests (#2584, #2592, #2593)
# ---------------------------------------------------------------------------


def test_pass5_momentum_ordering_ndarray_subclass_and_strict_bool_flags() -> None:
    """P4-AUDIT-P2-1/2 & CARBON-C4F-R4-P2-1/2: base<=final momentum & exact np.ndarray rejection."""
    with _restore_fp32_runtime():
        # P4-AUDIT-P2-1 / CARBON-C4F-R4-P2-1: base_momentum > final_momentum fails at construction.
        with pytest.raises(ValueError, match="base_momentum .* <= final_momentum"):
            CausalLatentJEPAPredictor(
                input_dim=4,
                latent_dim=4,
                hidden_dim=8,
                num_horizons=2,
                is_so2_family=False,
                base_momentum=0.9,
                final_momentum=0.5,
                seed=1,
            )

        # P4-AUDIT-P2-2 / CARBON-C4F-R4-P2-2: ndarray subclasses overriding __getitem__ rejected.
        class _EvilMatSubArr(np.ndarray):
            def __getitem__(self, key: object) -> object:
                return 0

        ts = np.array(
            [MODERN_2000_START_TS_NS, MODERN_2000_START_TS_NS + NS_PER_DAY], dtype=np.int64
        )
        s1 = CurriculumSessionStream(
            DATASET_WORLD_2000, ts, ts + NS_PER_DAY, [17, 17], [0.02, 0.02]
        )
        cfg = MultiEraCurriculumConfig(
            window_len=2, val_start_ts_ns=MODERN_2000_START_TS_NS + 10 * NS_PER_DAY
        )
        w = MultiEraCurriculumSampler([s1], cfg).windows[0]
        evil_i64 = np.array([0, 1], dtype=np.int64).view(_EvilMatSubArr)
        evil_f32 = np.array([0.02, 0.02], dtype=np.float32).view(_EvilMatSubArr)
        evil_bool = np.array([True, False], dtype=np.bool_).view(_EvilMatSubArr)

        for field_name in (
            "session_ts_ns",
            "label_mat_ts_ns",
            "source_indices",
            "source_stream_indices",
        ):
            with pytest.raises(TypeError, match=f"CurriculumWindow\\.{field_name}.*exact"):
                replace(w, **{field_name: evil_i64}).resolve_source_rows([s1])  # type: ignore[arg-type]

        # Exact np.ndarray enforcement on runtime, int/float, bool mask, and overlay validators.
        with pytest.raises(TypeError, match="V15 #1934"):
            assert_strict_ieee_fp32_runtime(evil_f32)
        with pytest.raises(TypeError, match="signed integer Tensor"):
            validate_fm8_partition_ids_i64(evil_i64, "pids")
        with pytest.raises(TypeError, match="active_mask"):
            validate_mode_a_timestamps_i64(ts, "ts", active_mask=evil_bool)
        with pytest.raises(TypeError, match="y_true"):
            snr_r2_ceiling_check(evil_f32, [0.02, 0.02])
        with pytest.raises(TypeError, match="has_encyclopedia_overlay unsupported type"):
            CurriculumSessionStream(
                DATASET_WORLD_2000,
                ts,
                ts + NS_PER_DAY,
                [17, 17],
                [0.02, 0.02],
                has_encyclopedia_overlay=evil_bool,
            )

        # Strict bool flags on assert_strict_ieee_fp32_runtime and StrictIEEEFP32AutogradGuard.
        t1 = torch.ones(2, dtype=torch.float32)
        with pytest.raises(TypeError, match="allow_fp64_tensors"):
            assert_strict_ieee_fp32_runtime(t1, allow_fp64_tensors=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="require_finite"):
            assert_strict_ieee_fp32_runtime(t1, require_finite=0)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="require_float"):
            assert_strict_ieee_fp32_runtime(t1, require_float="yes")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="allow_fp64_grad"):
            StrictIEEEFP32AutogradGuard.apply(t1, None, 1)

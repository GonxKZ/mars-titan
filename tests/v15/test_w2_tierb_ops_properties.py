"""Deterministic Hypothesis property & regression tests for Wave-2 Unit W2-C2.

Covers every P0, P1, and P2 bug closure, math precision upgrade, kernel wiring site,
speedup invariant, and ``D <= 8192`` exact-``Fraction`` OOM feasibility ladder across:
- ``src/mars_titan/ops/{__init__,blackwell_async_concurrency,blackwell_fp32_profile}.py``
- Owned ``src/mars_titan/v15/tier_b/*.py`` modules (19 files)
- Owned ``scripts/v15_*.py`` modules (6 files)

Also lifts branch coverage on the 5 lowest-ratio owned modules:
``high_density_public_sources``, ``blackwell_fp32_profile``,
``v15_observability_traces``, ``frontier_rl_selfplay_prm``,
and ``candle_image_denoised_signals``.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import importlib
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan import ops as ops_pkg
from mars_titan.ops.blackwell_async_concurrency import (
    CANONICAL_FAMILY_EFFECTIVE_DEPTH,
    CANONICAL_FAMILY_PARAM_POLYNOMIALS,
    CANONICAL_WIDTH_LADDER,
    OPTIMIZER_STATE_BYTES_PER_PARAM,
    assert_strict_ieee_fp32_runtime_policy,
    enforce_strict_ieee_fp32_knobs,
    evaluate_ultrawide_family_feasibility,
    exact_family_param_count,
)
from mars_titan.ops.blackwell_fp32_profile import (
    BlackwellProfile,
    WideModelActivationAndVRAMController,
    _apply_strict_ieee_fp32_knobs,
    apply_blackwell_fp32_profile,
    blackwell_precision_context,
)
from mars_titan.v15.contracts.types import (
    DataMode,
    InstrumentType,
    LiquidityOrigin,
    MarketId,
)
from mars_titan.v15.tier_b import all_sources_signal_purifier as asp
from mars_titan.v15.tier_b import candle_image_denoised_signals as cds
from mars_titan.v15.tier_b import capacity_niche_router as cnr
from mars_titan.v15.tier_b import dynamic_economic_graph as deg
from mars_titan.v15.tier_b import external_sota_rivals_suite as esr
from mars_titan.v15.tier_b import factors_technical_indices_analytics as fti
from mars_titan.v15.tier_b import frontier_rl_selfplay_prm as frp
from mars_titan.v15.tier_b import gbdt_neural_residual as gbdt
from mars_titan.v15.tier_b import high_density_public_sources as hdps
from mars_titan.v15.tier_b import market_physics_jepa as mpj
from mars_titan.v15.tier_b import metrics_45_autosize_audit as m45
from mars_titan.v15.tier_b import narrative_surprise_fusion as nsf
from mars_titan.v15.tier_b import preopen_audit_ledger as pal
from mars_titan.v15.tier_b import regime_killswitch_ttt as rkt
from mars_titan.v15.tier_b import sota_decision_models as sdm
from mars_titan.v15.tier_b import tournament_rung123_runner as trr
from mars_titan.v15.tier_b import unified_2dataset_tape as u2t
from mars_titan.v15.tier_b import v15_observability_traces as vot

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import v15_complete_2datasets_encyclopedia as enc  # noqa: E402
import v15_harvest_high_density_sources as hhd  # noqa: E402
import v15_materialize_purified_dataset as mpd  # noqa: E402
import v15_rescue_1m_intraday_layer as r1m  # noqa: E402


class _SubArray(np.ndarray):
    """Custom ndarray subclass that must be rejected by strict array validators."""


class _SubInt(int):
    """Custom int subclass that must be rejected by strict int validators."""


class _SubFloat(float):
    """Custom float subclass that must be rejected by strict float validators."""


_EXCLUDED_TIER_B = frozenset(
    {
        "multiagent_selfplay_env.py",
        "intra_family_deep_coupling.py",
        "posttrain_sft_rl_engine.py",
        "pretrain_world_model_curriculum.py",
    }
)

_OWNED_FILES: tuple[Path, ...] = tuple(
    sorted(
        list((REPO_ROOT / "src/mars_titan/ops").glob("*.py"))
        + [
            p
            for p in (REPO_ROOT / "src/mars_titan/v15/tier_b").glob("*.py")
            if p.name not in _EXCLUDED_TIER_B
        ]
        + [
            REPO_ROOT / "scripts/v15_complete_2datasets_encyclopedia.py",
            REPO_ROOT / "scripts/v15_materialize_purified_dataset.py",
            REPO_ROOT / "scripts/v15_full_dataset_census_and_overlay.py",
            REPO_ROOT / "scripts/v15_harvest_clean_real_data.py",
            REPO_ROOT / "scripts/v15_harvest_high_density_sources.py",
            REPO_ROOT / "scripts/v15_rescue_1m_intraday_layer.py",
        ]
    )
)


# ---------------------------------------------------------------------------
# P0-1: Strict #1934 autocast(bf16) & mkldnn='bf16' fwd+bwd guards on 6 Commit-2 modules
# ---------------------------------------------------------------------------


def _make_commit2_fwd_bwd_targets() -> list[tuple[str, object]]:
    """Return ``(label, callable_returning_scalar_tensor_with_grad)`` across 6 C2 modules."""
    enforce_strict_ieee_fp32_knobs()

    def _call_rkt_expert() -> torch.Tensor:
        mod = rkt._RegimeSpecialistExpert(4, 8)
        x = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
        return mod(x).sum()

    def _call_rkt_router() -> torch.Tensor:
        cfg = rkt.OrthogonalRegimeMoEConfig(
            hidden_dim=4,
            regime_context_dim=4,
            expert_ffn_dim=8,
            enabled=True,
            isolate_init_rng=True,
        )
        mod = rkt.OrthogonalRegimeMoERouter(cfg)
        x = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)
        rc = torch.randn(2, 3, 4, dtype=torch.float32)
        ts = torch.full((2, 3), 1_600_000_000_000_000_000, dtype=torch.int64)
        out = mod(x, regime_context=rc, decision_ts_ns=ts, fm8_partition_id=17, enabled=True)
        return out.sum()

    def _call_jepa() -> torch.Tensor:
        cfg = mpj.MarketPhysicsJEPAConfig(
            input_dim=4,
            hidden_dim=4,
            latent_dim=4,
            enabled=True,
            isolate_init_rng=True,
        )
        mod = mpj.MarketPhysicsJEPA(cfg)
        x = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)
        return mod.encode_context(x).sum()

    def _call_gbdt_tree() -> torch.Tensor:
        cfg = gbdt.ObliviousTreeBranchConfig(
            hidden_dim=4,
            tabular_dim=4,
            n_trees=2,
            tree_depth=2,
            tree_out_dim=4,
        )
        mod = gbdt.DifferentiableObliviousTreeBranch(cfg)
        h = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
        tab = torch.randn(2, 4, dtype=torch.float32)
        return mod(h, tabular_features=tab, enabled=True).sum()

    def _call_gbdt_model() -> torch.Tensor:
        mod = gbdt.TabularNeuralResidualModel(
            tabular_dim=4,
            hidden_dim=4,
            gbdt_pred_dim=0,
            gbdt_leaf_dim=0,
            n_trees=2,
            tree_depth=2,
            tree_out_dim=4,
        )
        tab = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
        return mod(tab).sum()

    def _call_deg() -> torch.Tensor:
        g = deg.DynamicEconomicGraphV15(
            deg.DynamicEconomicGraphConfig(allow_cross_market_strict_utc=False)
        )
        cfg = deg.SupplyChainMessagePasserConfig(d_model=4, n_heads=1, enabled=True)
        mod = deg.CausalSupplyChainMessagePasser(cfg)
        st_t = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
        uids = torch.tensor([101, 102], dtype=torch.int64)
        mkts = torch.full((2,), int(MarketId.US_EQ), dtype=torch.int64)
        insts = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
        ts = torch.full((2,), 1_600_000_000_000_000_000, dtype=torch.int64)
        return mod(
            st_t,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=ts,
            decision_ts_ns=ts,
            graph=g,
            enabled=True,
            data_mode=DataMode.MODE_A_PRE2024,
        ).sum()

    def _call_nsf() -> torch.Tensor:
        cfg = nsf.NarrativeMicrostructureFuserConfig(
            d_model=4,
            surprise_dim=4,
            scalar_dim=4,
            micro_dim=4,
            n_heads=1,
            enabled=True,
        )
        mod = nsf.CausalNarrativeMicrostructureFuser(cfg)
        h = torch.randn(1, 4, dtype=torch.float32, requires_grad=True)
        se = torch.randn(1, 4, dtype=torch.float32)
        ss = torch.zeros(1, 4, dtype=torch.float32)
        mb = torch.randn(1, 2, 4, dtype=torch.float32)
        bar_ts = torch.full((1, 2), 1_600_000_000_000_000_000, dtype=torch.int64)
        ev_ts = torch.full((1,), 1_600_000_000_000_000_000, dtype=torch.int64)
        dec = torch.tensor([1_600_000_010_000_000_000], dtype=torch.int64)
        return mod(
            h,
            se,
            ss,
            mb,
            bar_ts,
            pub_ts_ns=ev_ts,
            arrival_ts_ns=ev_ts,
            decision_ts_ns=dec,
            enabled=True,
            data_mode=DataMode.MODE_A_PRE2024,
        ).sum()

    def _call_sdm_kelly() -> torch.Tensor:
        mod = sdm.DistributionalSpectralKellyHead(sdm.SpectralKellyConfig(enabled=True))
        q19 = torch.linspace(-0.05, 0.05, 19, dtype=torch.float32).view(1, 19).requires_grad_(True)
        base = torch.tensor([0.1], dtype=torch.float32, requires_grad=True)
        return mod(q19, base).score_out.sum()

    def _call_sdm_adahedge() -> torch.Tensor:
        mod = sdm.AdaHedgeFusionBridge(hidden_dim=4, enabled=True)
        ms = torch.randn(2, 3, dtype=torch.float32, requires_grad=True)
        w = torch.full((2, 3), 1.0 / 3.0, dtype=torch.float32)
        return mod(ms, w).fused_score.sum()

    def _call_sdm_stress() -> torch.Tensor:
        mod = sdm.SmoothPreTradeStressScreener(enabled=True)
        wc = torch.tensor([[0.1, -0.1, 0.05, -0.05]], dtype=torch.float32, requires_grad=True)
        wp = torch.zeros_like(wc)
        sc = torch.tensor([[0.02, -0.02, 0.01, -0.01]], dtype=torch.float32)
        vol = torch.full_like(wc, 0.02)
        adv = torch.full_like(wc, 1e7)
        return mod(wc, wp, sc, vol, adv).stress_pass_score.sum()

    def _call_sdm_dfl() -> torch.Tensor:
        mod = sdm.SmoothProximalFactorNeutralDFLLayer(sdm.ProximalDFLConfig(enabled=True))
        sc = torch.tensor([[0.2, -0.2, 0.1, -0.1]], dtype=torch.float32, requires_grad=True)
        rr = torch.tensor([[0.01, -0.01, 0.005, -0.005]], dtype=torch.float32)
        return mod(sc, rr).weights.sum()

    def _call_sdm_ow() -> torch.Tensor:
        mod = sdm.DifferentiableMultiHorizonOWScheduler(sdm.MultiHorizonOWConfig(enabled=True))
        mu = torch.tensor(
            [[[0.01, -0.01], [0.005, -0.005]]], dtype=torch.float32, requires_grad=True
        )
        w0 = torch.zeros(1, 2, dtype=torch.float32)
        return mod(mu, w0).weights.sum()

    def _call_sdm_nash() -> torch.Tensor:
        mod = sdm.DifferentiableEntropicNashLayer(enabled=True)
        pm = torch.tensor([[[0.0, 1.0], [-1.0, 0.0]]], dtype=torch.float32, requires_grad=True)
        return mod(pm).row_strategy.sum()

    return [
        ("rkt._RegimeSpecialistExpert", _call_rkt_expert),
        ("rkt.OrthogonalRegimeMoERouter", _call_rkt_router),
        ("mpj.MarketPhysicsJEPA", _call_jepa),
        ("gbdt.DifferentiableObliviousTreeBranch", _call_gbdt_tree),
        ("gbdt.TabularNeuralResidualModel", _call_gbdt_model),
        ("deg.CausalSupplyChainMessagePasser", _call_deg),
        ("nsf.CausalNarrativeMicrostructureFuser", _call_nsf),
        ("sdm.DistributionalSpectralKellyHead", _call_sdm_kelly),
        ("sdm.AdaHedgeFusionBridge", _call_sdm_adahedge),
        ("sdm.SmoothPreTradeStressScreener", _call_sdm_stress),
        ("sdm.SmoothProximalFactorNeutralDFLLayer", _call_sdm_dfl),
        ("sdm.DifferentiableMultiHorizonOWScheduler", _call_sdm_ow),
        ("sdm.DifferentiableEntropicNashLayer", _call_sdm_nash),
    ]


@pytest.mark.parametrize("idx", range(13))
def test_p0_1_commit2_modules_reject_bf16_autocast_fwd_and_bwd(idx: int) -> None:
    """Every Commit-2 nn.Module rejects CPU bf16 autocast in BOTH forward and backward."""
    label, fn = _make_commit2_fwd_bwd_targets()[idx]
    torch.manual_seed(1934 + idx)

    with pytest.raises(RuntimeError, match=r"(?i)(autocast|bf16|strict.*fp32|ieee)"):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            fn()

    loss = fn()
    with pytest.raises(RuntimeError, match=r"(?i)(autocast|bf16|strict.*fp32|ieee)"):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss.backward()

    # Also verify mkldnn.conv.fp32_precision='bf16' fails closed on forward
    try:
        torch.backends.mkldnn.conv.fp32_precision = "bf16"
        with pytest.raises(RuntimeError, match=r"(?i)(mkldnn|bf16|ieee|fp32)"):
            fn()
    finally:
        enforce_strict_ieee_fp32_knobs()
    assert label  # sanity keep label bound


# ---------------------------------------------------------------------------
# P0-2 & P0-5: Clean-boot subprocess import purity & 9-knob IEEE verification
# ---------------------------------------------------------------------------


def _hermetic_src_env() -> dict[str, str]:
    """Build hermetic subprocess env with ``REPO_ROOT/src`` on ``PYTHONPATH`` (C2-P2-4)."""
    env = dict(os.environ)
    src_str = str(REPO_ROOT / "src")
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{prev}" if prev else src_str
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@pytest.mark.parametrize(
    "mod_name",
    [
        "mars_titan.ops",
        "mars_titan.ops.blackwell_async_concurrency",
        "mars_titan.ops.blackwell_fp32_profile",
        "mars_titan.v15.tier_b.all_sources_signal_purifier",
        "mars_titan.v15.tier_b.external_sota_rivals_suite",
        "mars_titan.v15.tier_b.frontier_rl_selfplay_prm",
        "mars_titan.v15.tier_b.tournament_rung123_runner",
        "mars_titan.v15.tier_b.v15_observability_traces",
    ],
)
def test_p0_5_clean_boot_import_zero_knob_mutation(mod_name: str) -> None:
    """Fresh ``python -B -W error`` import leaves all 9 fp32_precision knobs untouched."""
    probe = (
        "import importlib, json, sys, torch\n"
        "snap = lambda: {\n"
        "  'backends': torch.backends.fp32_precision,\n"
        "  'cuda_mm': torch.backends.cuda.matmul.fp32_precision,\n"
        "  'cudnn': torch.backends.cudnn.fp32_precision,\n"
        "  'cudnn_conv': torch.backends.cudnn.conv.fp32_precision,\n"
        "  'cudnn_rnn': torch.backends.cudnn.rnn.fp32_precision,\n"
        "  'mkldnn': torch.backends.mkldnn.fp32_precision,\n"
        "  'mkldnn_mm': torch.backends.mkldnn.matmul.fp32_precision,\n"
        "  'mkldnn_conv': torch.backends.mkldnn.conv.fp32_precision,\n"
        "  'mkldnn_rnn': torch.backends.mkldnn.rnn.fp32_precision,\n"
        "  'mm': torch.get_float32_matmul_precision(),\n"
        "}\n"
        "b = snap(); importlib.import_module(sys.argv[1]); a = snap()\n"
        "print(json.dumps({k: [b[k], a[k]] for k in b if b[k] != a[k]}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", probe, mod_name],
        env=_hermetic_src_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"{mod_name} import failed: {proc.stderr}"
    assert proc.stdout.strip().splitlines()[-1] == "{}", f"{mod_name} mutated: {proc.stdout}"


def test_p0_2_tournament_import_under_tf32_and_9_knobs() -> None:
    """Tournament runner imports cleanly when ``cuda.matmul.fp32_precision='tf32'``."""
    probe = (
        "import torch\n"
        "torch.backends.cuda.matmul.fp32_precision = 'tf32'\n"
        "import mars_titan.v15.tier_b.tournament_rung123_runner as trr\n"
        "assert torch.backends.cuda.matmul.fp32_precision == 'tf32'\n"
        "trr.enforce_pure_ieee_fp32_runtime()\n"
        "trr.assert_pure_ieee_fp32_policy()\n"
        "assert torch.backends.fp32_precision == 'ieee'\n"
        "assert torch.backends.mkldnn.conv.fp32_precision == 'ieee'\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", probe],
        env=_hermetic_src_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("OK")

    # Verify all 4 mkldnn knobs set to 'bf16' are rejected by assert_pure_ieee_fp32_policy
    for attr_path in ("mkldnn", "mkldnn.matmul", "mkldnn.conv", "mkldnn.rnn"):
        try:
            obj = torch.backends
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            obj.fp32_precision = "bf16"
            with pytest.raises(
                (RuntimeError, trr.PrecisionPolicyViolationError),
                match=r"(?i)(mkldnn|bf16|ieee)",
            ):
                trr.assert_pure_ieee_fp32_policy()
        finally:
            enforce_strict_ieee_fp32_knobs()


# ---------------------------------------------------------------------------
# P0-4: Double-torch.where backward safety at gamma_min = 1e-310
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=8)
@given(
    theta_val=st.floats(min_value=-1200.0, max_value=-50.0, allow_nan=False, allow_infinity=False),
    gamma_min=st.sampled_from([1e-310, 1e-300, 1e-100, 1e-18]),
)
def test_p0_4_spectral_kelly_zero_times_nan_backward_fixed(
    theta_val: float, gamma_min: float
) -> None:
    """Both ``spectral_density_fp64()`` and ``forward()`` yield finite ``theta_gamma.grad``."""
    head = sdm.DistributionalSpectralKellyHead(
        sdm.SpectralKellyConfig(gamma_min=gamma_min, enabled=True)
    )
    with torch.no_grad():
        head.theta_gamma.fill_(theta_val)
    w_srm, _gamma = head.spectral_density_fp64()
    w_srm.sum().backward()
    assert head.theta_gamma.grad is not None
    assert bool(torch.isfinite(head.theta_gamma.grad).all())

    head.theta_gamma.grad.zero_()
    q19 = torch.linspace(-0.04, 0.04, 19, dtype=torch.float32).view(1, 19)
    base = torch.tensor([0.05], dtype=torch.float32)
    out = head(q19, base, p_ruin=torch.tensor([0.01]), p_abstain=torch.tensor([0.05]))
    out.score_out.sum().backward()
    assert bool(torch.isfinite(head.theta_gamma.grad).all())


# ---------------------------------------------------------------------------
# CX-W2-02: ZeroCopySessionStore event recording when can_pin=False + parity
# ---------------------------------------------------------------------------


def test_cx_w2_02_zero_copy_session_store_records_event_without_pin_and_matches_copy_out(
    tmp_path: Path,
) -> None:
    """When CUDA is active and ``can_pin=False`` (GB10), slot events MUST still be recorded."""
    src_text = Path(trr.__file__).read_text(encoding="utf-8")
    assert "ev.record()" not in src_text, "Bare ev.record() without stream forbidden"

    rng = np.random.default_rng(7)
    n_sess, n_feat, rows_per = 16, 8, 12
    store = trr.ZeroCopySessionStore(
        "dataset_2000_unified",
        data_mode=DataMode.MODE_A_PRE2024,
        store_mode="pinned_h2d",
    )
    try:
        n_tot = n_sess * rows_per
        sids = np.repeat(np.arange(n_sess, dtype=np.int64), rows_per)
        store.append_session_arrays(
            features=rng.standard_normal((n_tot, n_feat)).astype(np.float32),
            asset_uid=np.tile(np.arange(1, rows_per + 1, dtype=np.int64), n_sess),
            market_id=np.full(n_tot, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(n_tot, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=sids,
            decision_ts_ns=1_600_000_000_000_000_000 + sids * 86_400_000_000_000,
        )
        chunks_view_ptrs: list[int] = []
        chunks_view_snaps: list[torch.Tensor] = []
        for cv in store.iter_double_buffered_chunks(
            chunk_sessions=4, pin_memory=False, copy_out=False
        ):
            chunks_view_ptrs.append(cv.features_fp32.data_ptr())
            chunks_view_snaps.append(cv.features_fp32.clone())
        chunks_copy = list(
            store.iter_double_buffered_chunks(chunk_sessions=4, pin_memory=False, copy_out=True)
        )
        assert len(chunks_view_snaps) == len(chunks_copy) == 4
        # Confirm genuine 2-slot double-buffered staging ring (reuses slot 0/1, never raw slab)
        assert chunks_view_ptrs[0] == chunks_view_ptrs[2]
        assert chunks_view_ptrs[1] == chunks_view_ptrs[3]
        assert chunks_view_ptrs[0] != chunks_view_ptrs[1]
        for snap_v, cc in zip(chunks_view_snaps, chunks_copy, strict=True):
            assert torch.equal(snap_v, cc.features_fp32)

        # Verify CUDA event record fires even with pin_memory=False, copy_out=False, stream=None
        recorded_streams: list[object] = []

        class _FakeEvent:
            def __init__(self, **_kw: object) -> None:
                pass

            def record(self, stream: object = None) -> None:
                assert stream is not None
                recorded_streams.append(stream)

            def synchronize(self) -> None:
                pass

            def wait(self, _stream: object = None) -> None:
                pass

        fake_stream = object()
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "Event", _FakeEvent),
            mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        ):
            for _ in store.iter_double_buffered_chunks(
                chunk_sessions=4, pin_memory=False, copy_out=False, consumer_stream=None
            ):
                pass
        assert len(recorded_streams) >= 4
        assert all(s is fake_stream for s in recorded_streams)
    finally:
        store.close()
    assert tmp_path.is_dir()


# ---------------------------------------------------------------------------
# P1-1, P1-2, P1-6 & Coverage Lift: blackwell_fp32_profile + CX-W2-11 ladder
# ---------------------------------------------------------------------------


def _restore_exact_env(saved_env: dict[str, str]) -> None:
    for key in list(os.environ):
        if key not in saved_env:
            os.environ.pop(key, None)
    for key, val in saved_env.items():
        if os.environ.get(key) != val:
            os.environ[key] = val


def test_p1_1_p1_2_blackwell_fp32_profile_mixed_api_and_cpu_autocast_guard() -> None:
    """Mixed-API transition never raises; ``fp32_strict`` blocks outer CPU bf16 autocast."""
    from mars_titan.ops.blackwell_fp32_profile import (
        _restore_torch_precision_flags,
        _snapshot_torch_precision_flags,
    )

    saved_env = dict(os.environ)
    saved_snap = _snapshot_torch_precision_flags()
    try:
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cudnn.rnn.fp32_precision = "ieee"
        _apply_strict_ieee_fp32_knobs()
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.is_autocast_enabled("cpu")
            with blackwell_precision_context("fp32_strict", device="cuda"):
                assert not torch.is_autocast_enabled("cpu")
                assert not torch.is_autocast_enabled("cuda")
                assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    finally:
        _restore_torch_precision_flags(saved_snap)
        enforce_strict_ieee_fp32_knobs()
        _restore_exact_env(saved_env)


def test_blackwell_fp32_profile_validation_and_controller_coverage() -> None:
    """Strict bool validation on ``BlackwellProfile`` & wide-model controller plan branches."""
    from mars_titan.ops.blackwell_fp32_profile import (
        _restore_torch_precision_flags,
        _snapshot_torch_precision_flags,
    )

    saved_env = dict(os.environ)
    saved_snap = _snapshot_torch_precision_flags()
    try:
        with pytest.raises(TypeError, match=r"(?i)(bool|deterministic)"):
            BlackwellProfile(
                target="sm_121",
                precision="fp32_strict",
                deterministic="false",  # type: ignore[arg-type]
            )

        prof = BlackwellProfile(
            target="sm_121",
            precision="fp32_strict",
            deterministic=True,
        )
        applied = apply_blackwell_fp32_profile(prof, apply_env=False)
        assert applied["precision"] == "fp32_strict"

        ctrl = WideModelActivationAndVRAMController(target="sm_120")
        tbl = ctrl.build_wide_model_envelope_table()
        assert len(tbl) >= 1
        enable_ckpt, _reason = ctrl.should_enable_selective_checkpoint(
            hidden_dim=4096, est_peak_vram_gb=80.0
        )
        assert enable_ckpt is True
    finally:
        _restore_torch_precision_flags(saved_snap)
        enforce_strict_ieee_fp32_knobs()
        _restore_exact_env(saved_env)


@settings(derandomize=True, database=None, max_examples=20)
@given(
    family=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    width=st.sampled_from(list(CANONICAL_WIDTH_LADDER)),
)
def test_cx_w2_11_exact_fraction_ultrawide_feasibility_ladder(family: str, width: int) -> None:
    """``CANONICAL_WIDTH_LADDER`` reaches 8192; unified GB10 offload saves 0 B vs discrete 6000."""
    assert 6144 in CANONICAL_WIDTH_LADDER and 8192 in CANONICAL_WIDTH_LADDER
    assert CANONICAL_WIDTH_LADDER[-1] == 8192
    a, b, c = CANONICAL_FAMILY_PARAM_POLYNOMIALS[family]
    assert exact_family_param_count(family, width) == a * width * width + b * width + c
    assert family in CANONICAL_FAMILY_EFFECTIVE_DEPTH

    v_gb10_no = evaluate_ultrawide_family_feasibility(
        family, width, target="sm_121", optimizer_mode="adamw_16b"
    )
    v_gb10_off = evaluate_ultrawide_family_feasibility(
        family, width, target="sm_121", optimizer_mode="adamw_cpu_offload_8b"
    )
    # Unified memory: CPU offload saves strictly 0 bytes on GB10!
    assert v_gb10_off.cpu_offload_vram_saved_bytes_exact == 0
    assert v_gb10_no.unified_req_gib_exact == v_gb10_off.unified_req_gib_exact
    assert isinstance(v_gb10_no.required_pool_gib_exact, Fraction)
    if width == 8192:
        assert v_gb10_no.feasible is False
        assert v_gb10_off.feasible is False
        v_rtx_off = evaluate_ultrawide_family_feasibility(
            family, width, target="sm_120", optimizer_mode="adamw_cpu_offload_8b"
        )
        assert v_rtx_off.feasible is True
        assert v_rtx_off.cpu_offload_vram_saved_bytes_exact > 0
        v_rtx_muon = evaluate_ultrawide_family_feasibility(
            family, width, target="sm_120", optimizer_mode="muon_cpu_offload_8b"
        )
        assert v_rtx_muon.feasible is True
    assert OPTIMIZER_STATE_BYTES_PER_PARAM["adamw_16b"] == (16, 0)
    assert OPTIMIZER_STATE_BYTES_PER_PARAM["muon_12b"] == (12, 0)


def test_cx_w2_11_f1_d2048_exact_byte_anchor() -> None:
    """Byte-exact match vs §1.5 exact-Fraction table for F1 @ D=2048 & all F1..F5 @ 8192."""
    v = evaluate_ultrawide_family_feasibility(
        "F1", 2048, target="sm_121", optimizer_mode="adamw_16b", grad_ckpt=False
    )
    assert v.param_count == exact_family_param_count("F1", 2048)
    assert v.vram_bytes_exact == 3_516_935_184
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        vg = evaluate_ultrawide_family_feasibility(
            fam, 8192, target="sm_121", optimizer_mode="adamw_cpu_offload_8b"
        )
        assert vg.feasible is False and vg.cpu_offload_vram_saved_bytes_exact == 0
        vr = evaluate_ultrawide_family_feasibility(
            fam, 8192, target="sm_120", optimizer_mode="adamw_cpu_offload_8b"
        )
        assert vr.feasible is True and vr.cpu_offload_vram_saved_bytes_exact > 0


# ---------------------------------------------------------------------------
# P1-3, P1-4, P1-5, P1-6, P1-9: Dtype, timedelta64, uint64, MaskedArray, bool, 10**5000
# ---------------------------------------------------------------------------


def test_p1_3_p1_4_p1_9_scalar_validators_reject_fp16_td64_uint64_and_huge_ints() -> None:
    """Scalar helpers reject ``float16``, ``timedelta64``, ``uint64(2**63)``, subclasses, huge."""
    f16 = np.float16(1.5)
    td64 = np.timedelta64(1, "ns")
    u64 = np.uint64(1 << 63)
    huge = 10**5000

    with pytest.raises(TypeError, match=r"(?i)(float16|fp32|fp64|ieee|reduced)"):
        cds._require_finite_float(f16, "x")
    with pytest.raises(TypeError, match=r"(?i)(float16|fp32|fp64|ieee|reduced)"):
        fti._validate_finite_float(f16, "x")
    with pytest.raises(TypeError, match=r"(?i)(signed integer|int|float16)"):
        mpd.epoch_day_to_iso(f16)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"(?i)(signed integer|int|bool)"):
        mpd.epoch_day_to_iso(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"(?i)(signed integer|int|timedelta)"):
        mpd.epoch_day_to_iso(td64)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"bit_length="):
        mpd.epoch_day_to_iso(huge)
    with pytest.raises(ValueError, match=r"bit_length="):
        enc._require_strict_int(huge, "w", max_value=10)

    # CNR float16, strict bool, and 10**5000 safe repr
    with pytest.raises(TypeError, match=r"(?i)(fp32/fp64|reduced)"):
        cnr.CapacityCandidateAsset(
            asset_uid=1,
            symbol="AAPL",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=1_600_000_000_000_000_000,
            p_mid_primary=f16,  # type: ignore[arg-type]
            r_hat_cons_long=0.01,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=1e7,
            sigma_daily=0.02,
        )
    with pytest.raises(ValueError, match=r"bit_length="):
        cnr.CapacityCandidateAsset(
            asset_uid=huge,
            symbol="AAPL",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=1_600_000_000_000_000_000,
            p_mid_primary=100.0,
            r_hat_cons_long=0.01,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=1e7,
            sigma_daily=0.02,
        )
    tier_huge, adv_huge = cnr.classify_cpi_deflated_adv_tier(
        huge, cpi_as_of=310.0, liquidity_origin=LiquidityOrigin.REAL_DOLLAR_VOL
    )
    assert tier_huge == cnr.LiquidityTier.INDETERMINATE and adv_huge == 0.0

    # Strict signed int rejections across tier_b modules
    for mod_fn in (
        asp._require_strict_int,
        cds._require_strict_int,
        esr._require_strict_int,
        frp._require_strict_int,
        trr._require_strict_int,
        vot._require_strict_int,
    ):
        for bad in (td64, u64, True, _SubInt(3)):
            with pytest.raises((TypeError, ValueError), match=r"(?i)(int|unsigned|bool|timedelta)"):
                mod_fn(bad, "n")
        with pytest.raises(ValueError, match=r"(?i)(bit_length|range|int64|exceed|overflow)"):
            mod_fn(huge, "n")

    # SubFloat rejected where float checked
    with pytest.raises((TypeError, ValueError), match=r"(?i)(float|sub|timedelta|ieee)"):
        vot._require_strict_float(td64, "v")
    with pytest.raises(TypeError, match=r"(?i)(signed|timedelta|unsigned|int)"):
        rkt._coerce_moe_int64_tensor(td64, name="p", prefix=(1,), device=torch.device("cpu"))
    with pytest.raises(TypeError, match=r"(?i)(signed|unsigned)"):
        rkt._coerce_moe_int64_tensor(u64, name="p", prefix=(1,), device=torch.device("cpu"))
    with pytest.raises(ValueError, match=r"bit_length="):
        rkt._coerce_moe_int64_tensor(huge, name="p", prefix=(1,), device=torch.device("cpu"))


def test_p1_5_masked_array_subclass_container_and_cyclic_list_rejected() -> None:
    """``MaskedArray``, ndarray subclasses, ``UserList``, ``deque``, and cyclic lists rejected."""
    ma = np.ma.array([1.0, 2.0, 999999.0, 4.0], mask=[False, False, True, False])
    sub = np.array([1.0, 2.0, 3.0], dtype=np.float64).view(_SubArray)
    ulist = collections.UserList([1.0, 2.0, 3.0])
    dq = collections.deque([1.0, 2.0, 3.0])
    cyc: list[object] = [1.0]
    cyc.append(cyc)
    td_arr = np.array([1, 2, 3], dtype="timedelta64[ns]")

    with pytest.raises(TypeError, match=r"(?i)masked"):
        asp._as_fp64_reject_reduced(ma, "x")
    with pytest.raises(TypeError, match=r"(?i)(subclass|exact numpy\.ndarray)"):
        asp._as_fp64_reject_reduced(sub, "x")
    with pytest.raises(TypeError, match=r"(?i)masked"):
        cds._coerce_ieee_float_tensor(ma, "x")
    with pytest.raises(TypeError, match=r"(?i)(subclass|exact numpy\.ndarray)"):
        esr._validate_ieee_float_ndarray(sub, "x")
    with pytest.raises(TypeError, match=r"(?i)masked"):
        frp._coerce_strict_ieee_float64_nd(ma, "x")
    with pytest.raises(TypeError, match=r"(?i)(list|tuple|ndarray|container|unsupported|userlist)"):
        frp._coerce_strict_ieee_float64_nd(ulist, "x")
    with pytest.raises(TypeError, match=r"(?i)(list|tuple|ndarray|container|unsupported|deque)"):
        frp._coerce_strict_ieee_float64_nd(dq, "x")
    with pytest.raises(ValueError, match=r"(?i)(cycl|self-refer|depth|recursive)"):
        m45._as_strict_float64_nd(cyc, "x")
    with pytest.raises(TypeError, match=r"(?i)(masked|subclass|exact)"):
        nsf._as_finite_fp64_vec(ma, "x")
    with pytest.raises(TypeError, match=r"(?i)(float16|ieee|fp32|fp64|reduced)"):
        nsf._as_finite_fp64_vec(np.array([1.0, 2.0], dtype=np.float16), "x")
    with pytest.raises(ValueError, match=r"(?i)(integer|timedelta)"):
        pal._validate_int64_clock_array(td_arr, "ts")
    with pytest.raises(ValueError, match=r"out of valid signed int64"):
        pal._validate_int64_clock_array(np.array([1, 2], dtype=np.uint64), "ts")
    with pytest.raises(TypeError, match=r"(?i)masked"):
        pal._validate_int64_clock_array(
            np.ma.array([1, 2], dtype=np.int64, mask=[False, True]), "ts"
        )
    with pytest.raises(
        (TypeError, ValueError),
        match=r"(?i)(complex32|longdouble|float128|fp32|fp64|float32|float64)",
    ):
        trr.assert_tensor_or_array_fp32_or_fp64(np.array([1.0], dtype=np.longdouble), "ld")
    with pytest.raises((TypeError, ValueError), match=r"(?i)(int64|dtype)"):
        u2t._valid_non_sentinel_ts_mask(np.array([1.0, 2.0], dtype=np.float64))


def test_p1_6_strict_bool_rejects_truthy_string_false_across_configs() -> None:
    """Truthy string ``"false"`` is rejected across all owned public config dataclasses."""
    cases = [
        (deg.DynamicEconomicGraphConfig, {"allow_cross_market_strict_utc": "false"}),
        (deg.SupplyChainMessagePasserConfig, {"enabled": "false"}),
        (gbdt.PurgedGBDTTeacherConfig, {"calibrate_oof": "false"}),
        (mpj.MarketPhysicsJEPAConfig, {"enabled": "false"}),
        (nsf.NarrativeMicrostructureFuserConfig, {"enabled": "false"}),
        (pal.WWZ26AuditState, {"rejected": "false"}),
        (rkt.OrthogonalRegimeMoEConfig, {"enabled": "false"}),
        (sdm.SpectralKellyConfig, {"enabled": "false"}),
        (sdm.AdaHedgeConfig, {"enabled": "false"}),
        (sdm.ProximalDFLConfig, {"enabled": "false"}),
        (sdm.MultiHorizonOWConfig, {"enabled": "false"}),
        (sdm.ConformalEValueConfig, {"enabled": "false"}),
        (sdm.PDCFRPlusConfig, {"enabled": "false"}),
        (sdm.V15SotaDecisionStackConfig, {"enabled": "false"}),
    ]
    for cls, kw in cases:
        assert dataclasses.is_dataclass(cls)
        with pytest.raises(TypeError, match=r"(?i)strict bool"):
            cls(**kw)


# ---------------------------------------------------------------------------
# P1-7 + CX-W2-04/05 + P2-6: Scale-invariant Anti-Noise Gate, VR & rolling math
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=12)
@given(exp10=st.sampled_from([-200, -40, -20, -13, 0, 40, 80, 160, 280]))
def test_p1_7_anti_noise_gate_and_rolling_math_scale_invariant(exp10: int) -> None:
    """Exact duplicates are pruned & tiny signals kept across ``10**[-200, 280]``."""
    scale = 10.0**exp10
    n_a, n_b = 120, 12
    ts_a = np.arange(n_a, dtype=np.int64) * 86_400_000_000_000 + 1_000_000_000_000_000_000
    ts_b = np.arange(n_b, dtype=np.int64) * 86_400_000_000_000 + 1_704_067_200_000_000_000
    base = np.sin(np.linspace(0.0, 18.0, n_a))
    ta = pa.table(
        {
            "avail_ts_ns": pa.array(ts_a, type=pa.int64()),
            "f1": pa.array(base * scale, type=pa.float64()),
            "f2_dup": pa.array(base * scale, type=pa.float64()),
            "f3_const": pa.array(np.full(n_a, 3.0 * scale), type=pa.float64()),
            "p": pa.array(np.ones(n_a, dtype=np.int8), type=pa.int8()),
        }
    )
    tb = pa.table(
        {
            "avail_ts_ns": pa.array(ts_b, type=pa.int64()),
            "f1": pa.array(base[:n_b] * scale, type=pa.float64()),
            "f2_dup": pa.array(base[:n_b] * scale, type=pa.float64()),
            "f3_const": pa.array(np.full(n_b, 3.0 * scale), type=pa.float64()),
            "p": pa.array(np.ones(n_b, dtype=np.int8), type=pa.int8()),
        }
    )
    ka, _kb, rep = enc.run_mode_a_anti_noise_gate(
        ta,
        tb,
        feature_cols=["f1", "f2_dup", "f3_const"],
        presence_map={"f1": "p", "f2_dup": "p", "f3_const": "p"},
        table_name="prop",
    )
    assert rep["kept_features"] == 1
    assert "f1" in ka.schema.names and "f2_dup" not in ka.schema.names
    assert "f3_const" not in ka.schema.names

    # Rolling correlation == 1.0 & entropy invariant
    rc = enc.causal_rolling_corr(base * scale, base * scale, 20, min_obs=10)
    assert abs(float(rc[-1]) - 1.0) < 1e-12
    e_ref, er_ref = enc.compute_cross_sectional_var_entropy(np.array([1.0, 2.0, 3.0]))
    e_sc, er_sc = enc.compute_cross_sectional_var_entropy(np.array([1.0, 2.0, 3.0]) * scale)
    assert abs(e_ref - e_sc) < 1e-12 and abs(er_ref - er_sc) < 1e-12


def test_p1_7_variance_ratio_never_splices_nan_gaps_and_p2_6_direct_ratio() -> None:
    """``compute_variance_ratio`` never splices NaN gaps; forward-chain uses ``afi/af0``."""
    h1 = np.arange(40, dtype=np.float64) + 0.125 * np.sin(np.arange(40))
    h2 = h1 + 1024.0
    gapped = np.concatenate([h1, np.full(10, np.nan), h2])
    vr_h1 = enc.compute_variance_ratio(h1, k=5)
    vr_gap = enc.compute_variance_ratio(gapped, k=5)
    ddof_adj = (34.0 / 69.0) * (77.0 / 38.0)
    assert abs(vr_gap - vr_h1 * ddof_adj) < 1e-12

    # BVC at 1e308 dollar volume matches unit dollar volume
    bvc_big = enc.compute_bvc_bar_imbalance(
        np.array([9.0, 11.0, 12.5]),
        np.array([10.0, 12.0, 14.0]),
        np.array([8.0, 10.0, 11.0]),
        np.array([9.9, 11.9, 13.8]),
        np.array([1e308, 1e308, 1e308]),
        np.array([100.0, 200.0, 300.0]),
    )
    bvc_one = enc.compute_bvc_bar_imbalance(
        np.array([9.0, 11.0, 12.5]),
        np.array([10.0, 12.0, 14.0]),
        np.array([8.0, 10.0, 11.0]),
        np.array([9.9, 11.9, 13.8]),
        np.array([1.0, 1.0, 1.0]),
        np.array([100.0, 200.0, 300.0]),
    )
    assert abs(bvc_big["bvc_dvol_imb_agg"] - bvc_one["bvc_dvol_imb_agg"]) < 1e-12

    # P2-6 direct af[i]/af[0] ratio avoids O(T) multiplicative rounding drift
    t_len = 500
    af = np.linspace(1.0, 1.7, t_len)
    af[250] = np.nan
    raw = np.ones(t_len, dtype=np.float64)
    _, _, _, c_out = enc.forward_chain_holdout_ohlc_causal(raw, raw, raw, raw, af, 100.0, 100.0)
    assert c_out[-1] == af[-1] / af[0]
    assert c_out[250] == af[249] / af[0]


# ---------------------------------------------------------------------------
# P1-8 + CX-W2-09: Scale-safe Sharpe, correlation, observability, JEPA targets
# ---------------------------------------------------------------------------


def test_p1_8_cx_w2_09_tournament_observability_and_jepa_extreme_scales() -> None:
    """Sharpe/corr/observer/JEPA avoid overflow, underflow, and catastrophic cancellation."""
    s_cancel = trr._sharpe_col_fp64(np.array([[1e16], [1.0], [-1e16]], dtype=np.float64))
    assert float(s_cancel[0]) > 0.0 and math.isfinite(float(s_cancel[0]))

    s_shift = trr._sharpe_col_fp64(np.array([[1e15 + 1.0], [1e15 + 2.0], [1e15 + 3.0]]))
    assert abs(float(s_shift[0]) - 1e15) / 1e15 < 1e-10

    s_big = trr._sharpe_col_fp64(np.array([[1e308], [1e308], [1.5e308]]))
    s_ref = trr._sharpe_col_fp64(np.array([[1.0], [1.0], [1.5]]))
    assert math.isfinite(float(s_big[0])) and abs(float(s_big[0]) - float(s_ref[0])) < 1e-12

    s_tiny = trr._sharpe_col_fp64(np.array([[1e-310], [2e-310], [3e-310]]))
    s_123 = trr._sharpe_col_fp64(np.array([[1.0], [2.0], [3.0]]))
    assert abs(float(s_tiny[0]) - float(s_123[0])) < 1e-12

    base = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=np.float64)
    for sc in (1e200, 1e-200):
        cc = trr._scale_safe_corrcoef_fp64(base * sc)
        assert abs(float(cc[0, 1]) - 1.0) < 1e-12

    # JEPA vol/jump/VRP target at 1e200, 1e-20, float16 rejection, and one-sided implied var
    ctx_r = np.array([0.01, -0.02, 0.015, -0.01, 0.025, -0.005], dtype=np.float64)
    tgt_r = np.array([0.02, -0.01, 0.03, -0.015, 0.01, -0.02], dtype=np.float64)
    y_1 = mpj.produce_vol_jump_vrp_target_fp64(ctx_r, tgt_r)
    y_200 = mpj.produce_vol_jump_vrp_target_fp64(ctx_r * 1e200, tgt_r * 1e200)
    y_m20 = mpj.produce_vol_jump_vrp_target_fp64(ctx_r * 1e-20, tgt_r * 1e-20)
    assert np.all(np.isfinite(y_200)) and np.all(np.isfinite(y_m20))
    assert np.max(np.abs(y_1 - y_200)) < 1e-11
    assert np.max(np.abs(y_1 - y_m20)) < 1e-11

    with pytest.raises(TypeError, match=r"(?i)(float16|fp32|fp64|ieee|reduced)"):
        mpj.produce_vol_jump_vrp_target_fp64(ctx_r.astype(np.float16), tgt_r)
    with pytest.raises(ValueError, match=r"(?i)(implied_var|both|pair|partial)"):
        mpj.produce_vol_jump_vrp_target_fp64(ctx_r, tgt_r, context_implied_var=0.04)


def test_observability_traces_extreme_scales_and_coverage_lift(tmp_path: Path) -> None:
    """``AttentionStabilityObserver`` handles ``1e308``/``1e200`` without crash + Welford/ledger."""
    obs = vot.AttentionStabilityObserver()
    # [1e308, 1e308] has true l2 = sqrt(2)*1e308 = 1.414e308 <= DBL_MAX (finite, no crash!)
    g_ok = torch.tensor([1e308, 1e308], dtype=torch.float64)
    rec_ok = obs.observe(step=1, rmsnorm_scales={"g": g_ok})
    assert rec_ok["rmsnorm_scales"]["g"]["finite"] is True
    assert math.isfinite(rec_ok["rmsnorm_scales"]["g"]["l2_norm"])
    # [1.5e308, 1.5e308] has true l2 = 2.12e308 > DBL_MAX -> must report finite=False!
    g_ovf = torch.tensor([1.5e308, 1.5e308], dtype=torch.float64)
    rec_ovf = obs.observe(step=2, rmsnorm_scales={"g": g_ovf})
    assert rec_ovf["rmsnorm_scales"]["g"]["finite"] is False

    g_200 = torch.tensor([1e200, 2e200], dtype=torch.float64)
    rec2 = obs.observe(step=2, rmsnorm_scales={"g": g_200})
    assert rec2["rmsnorm_scales"]["g"]["finite"] is True
    assert math.isfinite(rec2["rmsnorm_scales"]["g"]["l2_norm"])

    wf = vot.OnlineWelfordFP64()
    for val in (1e15 + 1.0, 1e15 + 2.0, 1e15 + 3.0):
        wf.update(val)
    assert wf.count == 3
    assert math.isfinite(wf.variance())
    with pytest.raises((TypeError, ValueError), match=r"(?i)(timedelta|float|int|bool)"):
        wf.update(np.timedelta64(1, "ns"))  # type: ignore[arg-type]

    assert tmp_path.is_dir()


# ---------------------------------------------------------------------------
# P1-10 & Coverage Lift: high_density_public_sources URL/curl hardening
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=12)
@given(
    bad_url=st.sampled_from(
        [
            "http://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF",
            "https://fred.stlouisfed.org:8443/graph/fredgraph.csv?id=DFF",
            "https://user:pass@fred.stlouisfed.org/graph/fredgraph.csv?id=DFF",
            "https://fred.stlouisfed.org/graph/{a,b}[1-999].csv",
            "https://fred.stlouisfed.org/graph/fred\tgraph.csv",
            "https://fred.stlouisfed.org/graph/fred\ngraph.csv",
            "https://evil.example.com/payload.csv",
            "-o/tmp/pwned",
        ]
    )
)
def test_p1_10_high_density_url_hardening(bad_url: str) -> None:
    """Rejects non-https, non-443 ports, userinfo, glob chars, control/whitespace, bad hosts."""
    with pytest.raises(
        (ValueError, PermissionError),
        match=r"(?i)(https|port|glob|control|host|cred|user|url|scheme|white)",
    ):
        hdps.validate_public_source_url(bad_url)


def test_p1_10_curl_flags_and_high_density_helpers_coverage() -> None:
    """``curl_fetch_https_ipv4`` passes ``-g``, ``--tlsv1.2``, ``--`` and checks redirect rc==0."""
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[bytes]:
        seen_cmds.append(list(cmd))
        # Simulate HTTP 302 with non-zero curl exit code -> MUST fail closed!
        return subprocess.CompletedProcess(
            cmd,
            returncode=28,
            stdout=b"HTTP/1.1 302 Found\r\nLocation: https://fred.stlouisfed.org/ok\r\n\r\n",
            stderr=b"timeout",
        )

    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF"
    with mock.patch.object(subprocess, "run", side_effect=_fake_run):
        status_code, _body, _final_url = hdps.curl_fetch_https_ipv4(url, timeout=5, retries=1)
    # Non-zero curl returncode on 302 must NEVER follow the redirect location (/ok)!
    assert seen_cmds and all(c[c.index("--") + 1] == url for c in seen_cmds)
    assert all("/ok" not in " ".join(c) for c in seen_cmds)
    assert status_code != 200
    assert seen_cmds, "curl was not invoked"
    cmd0 = seen_cmds[0]
    assert "-g" in cmd0 and "--tlsv1.2" in cmd0 and "--" in cmd0
    assert cmd0[cmd0.index("--") + 1] == url

    # Exercise pure helpers in high_density_public_sources for real branch coverage
    lim = hdps.HostRateLimiter(min_interval_sec=0.0)
    lim.wait("fred.stlouisfed.org")
    z = hdps.causal_rolling_zscore_fp64(np.linspace(1.0, 50.0, 50), window=10, min_periods=5)
    assert z.shape == (50,) and math.isfinite(float(z[-1]))
    assert np.all(z[:4] == 0.0) and float(z[-1]) > 0.0


# ---------------------------------------------------------------------------
# CX-W2-03 + #7 QR/SVD neutralization accuracy & stale-ref hygiene
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=10)
@given(offset=st.sampled_from([1e6, 1e10, 1e13, -1e13]))
def test_cx_w2_03_neutralize_centers_before_prescaling(offset: float) -> None:
    """Shifting factor matrix ``B`` by ``±1e13`` leaves residual ``~0`` (NOT ``4.0``)."""
    f = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 0.5, -0.5, 1.5], dtype=np.float64)
    b = (offset + f)[:, None]
    res = m45._scale_safe_factor_neutralize_session(f, b, ridge_lambda=0.0, include_intercept=True)
    assert float(np.max(np.abs(res))) < 1e-10


def test_rank7_qr_svd_ill_conditioned_neutralization_and_stale_refs() -> None:
    """SVD ``lstsq(dgelsd)`` achieves ``>1e7x`` better residual at ``cond(B)=1.41e8``."""
    rng = np.random.default_rng(123)
    x = rng.standard_normal(64)
    b0 = np.column_stack([x, x + 1e-8 * rng.standard_normal(64)])
    y = (b0 @ np.array([1.0, -1.0])) * 1e8
    res = m45._scale_safe_factor_neutralize_session(y, b0, ridge_lambda=0.0, include_intercept=True)
    assert float(np.max(np.abs(res))) < 1e-5

    src_m45 = Path(m45.__file__).read_text(encoding="utf-8")
    assert "archived-pre-c5:" in src_m45


# ---------------------------------------------------------------------------
# SavGol causal FIR bank + masked WLS parity + CX-W2-12 radial-eps VJP
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=8)
@given(
    window=st.sampled_from([7, 11, 21]),
    poly_order=st.sampled_from([0, 1, 2]),
    exp_decay=st.sampled_from([1.0, 0.92, 0.75]),
)
def test_savgol_causal_invariance_and_prefix_exactness(
    window: int, poly_order: int, exp_decay: float
) -> None:
    """Modifying future ticks ``t >= cut`` changes prefix ``t < cut`` by strictly ``0.0``."""
    torch.manual_seed(42 + window + poly_order)
    x = torch.randn(4, 48, dtype=torch.float64, requires_grad=True)
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[0, 10] = False
    valid[1, 15:18] = False
    y0 = cds._apply_causal_sg_bank_fp64(
        x, valid, window=window, poly_order=poly_order, exp_decay=exp_decay
    )
    assert all(bool(torch.isfinite(t).all()) for t in y0)
    sum(t.sum() for t in y0).backward()
    assert x.grad is not None and bool(torch.isfinite(x.grad).all())

    cut = 28
    x2 = x.detach().clone()
    x2[:, cut:] += 100.0
    v2 = valid.clone()
    v2[:, cut:] = False
    y2 = cds._apply_causal_sg_bank_fp64(
        x2, v2, window=window, poly_order=poly_order, exp_decay=exp_decay
    )
    for t0, t2 in zip(y0, y2, strict=True):
        assert float((t0[:, :cut] - t2[:, :cut]).abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "name,fn",
    [
        ("candle", cds._fp64_safe_rmsnorm),
        ("nsf", nsf._fp64_safe_rmsnorm),
        ("deg", deg._fp64_safe_rmsnorm),
        ("fti", fti._fp64_safe_rmsnorm),
        ("gbdt", gbdt.fp64_safe_rmsnorm),
    ],
)
def test_cx_w2_12_exact_radial_eps_rmsnorm_vjp(name: str, fn: object) -> None:
    """At ``x=[1e10], w=[1e30], eps=1.0``, exact analytical ``dy/dx == 1.0`` (NOT ``0.0``)."""
    x = torch.tensor([1e10], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([1e30], dtype=torch.float64)
    y = fn(x, w, eps=1.0)  # type: ignore[operator]
    y.sum().backward()
    assert x.grad is not None
    assert abs(float(x.grad.item()) - 1.0) < 1e-9, f"{name}: got {x.grad.item()}"


# ---------------------------------------------------------------------------
# Kernel wiring CPU parity: K4, FE-2, FE-3
# ---------------------------------------------------------------------------


def test_kernel_wiring_cpu_parity_k4_fe2_fe3() -> None:
    """CPU parity for wired ``K4``, ``FE-2`` (asp & esr), and ``FE-3``."""
    torch.manual_seed(77)
    z = torch.randn(3, 12, dtype=torch.float32)
    lo = torch.full_like(z, -0.35)
    hi = torch.full_like(z, 0.35)
    w_ref = sdm.project_box_neutral_gross_exact(
        z, lo, hi, market_neutral=True, gross_cap=1.0, use_fused_k4=False
    )
    w_k4 = sdm.project_box_neutral_gross_exact(
        z, lo, hi, market_neutral=True, gross_cap=1.0, use_fused_k4=True
    )
    assert float((w_ref - w_k4).abs().max().item()) <= 1e-6

    # Large N > 4096 must NOT recurse infinitely!
    z_big = torch.randn(1, 4097, dtype=torch.float32)
    w_big = sdm.project_box_neutral_gross_exact(
        z_big,
        torch.full_like(z_big, -0.01),
        torch.full_like(z_big, 0.01),
        market_neutral=True,
        gross_cap=1.0,
        use_fused_k4=True,
    )
    assert w_big.shape == (1, 4097) and bool(torch.isfinite(w_big).all())

    # FE-2 parity between purifier & rivals wrappers
    xt = torch.randn(2, 16, 4, dtype=torch.float32)
    ya, sa = asp.purify_scale_only_causal_revin_fp32(
        xt, scale_mode="rms", time_dim=1, return_scale=True
    )
    ye, se = esr.causal_scale_only_revin_fe2_fp32(
        xt, scale_mode="rms", time_dim=1, return_scale=True
    )
    assert float((ya - ye).abs().max().item()) == 0.0
    assert float((sa - se).abs().max().item()) == 0.0

    # FE-3 SPD covariance parity against reference
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        devolatilized_ledoit_wolf_qis_fp64_reference,
    )

    rt = torch.randn(48, 8, dtype=torch.float64)
    cov = sdm.estimate_qis_covariance_fp64(rt)
    cov_ref = devolatilized_ledoit_wolf_qis_fp64_reference(rt, row_devolatilize=False, demean=False)
    assert cov.shape == (8, 8)
    assert float((cov - cov.T).abs().max().item()) == 0.0
    assert float(torch.linalg.eigvalsh(cov).min().item()) > 0.0
    assert float((cov - cov_ref).abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# P2 hygiene: 0-D ts, 0 bare asserts, strict JSON, ops.__init__, du -sb --, symlink skip
# ---------------------------------------------------------------------------


def test_p2_1_nsf_0d_decision_ts_raises_value_error() -> None:
    """0-D ``ts`` vs 1-D ``am`` raises clean ``ValueError`` (never boolean-index crash)."""
    ts_0d = torch.tensor(1_600_000_000_000_000_000, dtype=torch.int64)
    am_1d = torch.tensor([True, False], dtype=torch.bool)
    with pytest.raises(ValueError, match=r"(?i)(shape|dim|mismatch)"):
        nsf._assert_int64_ts_tensor(
            ts_0d, "decision_ts_ns", data_mode=DataMode.MODE_A_PRE2024, active_mask=am_1d
        )


def test_p2_4_p2_7_zero_bare_asserts_and_strict_json_across_all_28_owned_files() -> None:
    """AST gate: 0 bare ``assert``s, strict ``json.dump[s]`` & ``json.load[s]`` in all 28 files."""
    assert len(_OWNED_FILES) == 28
    for p in _OWNED_FILES:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), f"Bare assert in {p}:{node.lineno}"
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
            ):
                kws = {k.arg for k in node.keywords}
                if node.func.attr in ("dumps", "dump"):
                    assert "allow_nan" in kws, f"Missing allow_nan in {p}:{node.lineno}"
                elif node.func.attr in ("loads", "load"):
                    assert "parse_constant" in kws, f"Missing parse_constant in {p}:{node.lineno}"

    # Verify strict JSON helper rejects NaN/Infinity at runtime
    for tok in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match=r"Non-RFC-8259"):
            json.loads(tok, parse_constant=enc._reject_json_nonfinite)
        with pytest.raises(ValueError, match=r"Non-RFC-8259"):
            json.loads(tok, parse_constant=r1m._reject_json_nonfinite)


def test_p2_8_ops_init_exports_and_du_double_dash(tmp_path: Path) -> None:
    """``ops.__init__`` exports ``blackwell_async_concurrency``; ``du -sb`` passes ``--``."""
    assert importlib.import_module("mars_titan.ops.blackwell_async_concurrency") is (
        ops_pkg.blackwell_async_concurrency
    )
    assert hasattr(ops_pkg, "enforce_strict_ieee_fp32_knobs")

    seen: list[list[str]] = []

    def _fake_du(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="123\t.\n", stderr="")

    with mock.patch.object(subprocess, "run", side_effect=_fake_du):
        assert hhd._dir_du_sb_bytes(tmp_path) == 123
    assert seen == [["du", "-sb", "--", str(tmp_path)]]


# ---------------------------------------------------------------------------
# Pass-2 Hostile Audit Closure Regressions (#2694 Carbon + #2706 Neon)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("store_mode", ["pinned_h2d", "mmap_zero_copy"])
def test_pass2_c2_p1_1_zero_copy_store_no_slab_aliasing_or_mmap_sigsegv(
    store_mode: str,
) -> None:
    """Mutating ``copy_out=False`` chunks never mutates backing slabs or SIGSEGVs mmap."""
    rng = np.random.default_rng(2694)
    n_sess, rows_per, n_feat = 8, 10, 6
    n_tot = n_sess * rows_per
    sids = np.repeat(np.arange(n_sess, dtype=np.int64), rows_per)
    store = trr.ZeroCopySessionStore(
        "dataset_2000_unified",
        data_mode=DataMode.MODE_A_PRE2024,
        store_mode=store_mode,  # type: ignore[arg-type]
    )
    try:
        store.append_session_arrays(
            features=rng.standard_normal((n_tot, n_feat)).astype(np.float32),
            asset_uid=np.tile(np.arange(1, rows_per + 1, dtype=np.int64), n_sess),
            market_id=np.full(n_tot, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(n_tot, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=sids,
            decision_ts_ns=1_600_000_000_000_000_000 + sids * 86_400_000_000_000,
        )
        # Cached sorted index arrays must be strictly read-only
        c_sids, c_rows, c_dec, c_sess = store._build_sorted_row_index()
        assert not c_sids.flags.writeable and not c_rows.flags.writeable
        assert not c_dec.flags.writeable and not c_sess.flags.writeable
        with pytest.raises(ValueError, match=r"read-only"):
            c_rows[0] = 99

        sha_before = store.partition_content_sha256()
        first = next(
            store.iter_double_buffered_chunks(chunk_sessions=4, pin_memory=False, copy_out=False)
        )
        orig_f0 = float(first.features_fp32[0, 0].item())
        orig_ts0 = int(first.decision_ts_ns[0].item())
        # Must NOT corrupt store._slabs (pinned_h2d) or trigger SIGSEGV (mmap_zero_copy)!
        first.features_fp32[0, 0] = float("inf")
        first.decision_ts_ns[0] = 1_800_000_000_000_000_000
        assert store.partition_content_sha256() == sha_before

        check = next(
            store.iter_double_buffered_chunks(chunk_sessions=4, pin_memory=False, copy_out=True)
        )
        assert float(check.features_fp32[0, 0].item()) == orig_f0
        assert int(check.decision_ts_ns[0].item()) == orig_ts0
        assert bool(torch.isfinite(check.features_fp32).all())
    finally:
        store.close()


@settings(derandomize=True, database=None, max_examples=8)
@given(spike_exp=st.sampled_from([4, 8, 12, 16, 40, 80, 150]))
def test_pass2_c2_p1_5_anti_noise_gate_catches_spike_masked_exact_duplicates(
    spike_exp: int,
) -> None:
    """``[+10^e, -10^e, *sig]`` vs ``[NaN, NaN, *sig]`` (r=1.0) is pruned in both pf & pp paths."""
    n_a, n_b = 400, 16
    ts_a = np.arange(n_a, dtype=np.int64) * 86_400_000_000_000 + 1_000_000_000_000_000_000
    ts_b = np.arange(n_b, dtype=np.int64) * 86_400_000_000_000 + 1_704_067_200_000_000_000
    sig = np.sin(np.linspace(0.0, 25.0, n_a)) + 0.3 * np.cos(np.linspace(0.0, 11.0, n_a))
    spike = 10.0**spike_exp
    f_full = sig.copy()
    f_full[0] = spike
    f_full[1] = -spike
    f_part = sig.copy()
    f_part[:2] = np.nan
    f_part_spike = sig.copy()
    f_part_spike[0] = spike
    f_part_spike[1] = -spike
    f_part_spike[-1] = np.nan
    ta = pa.table(
        {
            "avail_ts_ns": pa.array(ts_a, type=pa.int64()),
            "f_full_spike": pa.array(f_full, type=pa.float64()),
            "f_part_dup": pa.array(f_part, type=pa.float64()),
            "p": pa.array(np.ones(n_a, dtype=np.int8), type=pa.int8()),
        }
    )
    tb = pa.table(
        {
            "avail_ts_ns": pa.array(ts_b, type=pa.int64()),
            "f_full_spike": pa.array(sig[:n_b], type=pa.float64()),
            "f_part_dup": pa.array(sig[:n_b], type=pa.float64()),
            "p": pa.array(np.ones(n_b, dtype=np.int8), type=pa.int8()),
        }
    )
    ka, _, rep = enc.run_mode_a_anti_noise_gate(
        ta,
        tb,
        feature_cols=["f_full_spike", "f_part_dup"],
        presence_map={"f_full_spike": "p", "f_part_dup": "p"},
        table_name="spike_pf",
    )
    assert rep["kept_features"] == 1 and "f_part_dup" not in ka.schema.names

    # Also partial-vs-partial path
    ta_pp = pa.table(
        {
            "avail_ts_ns": pa.array(ts_a, type=pa.int64()),
            "f_ps": pa.array(f_part_spike, type=pa.float64()),
            "f_pd": pa.array(f_part, type=pa.float64()),
            "p": pa.array(np.ones(n_a, dtype=np.int8), type=pa.int8()),
        }
    )
    tb_pp = pa.table(
        {
            "avail_ts_ns": pa.array(ts_b, type=pa.int64()),
            "f_ps": pa.array(sig[:n_b], type=pa.float64()),
            "f_pd": pa.array(sig[:n_b], type=pa.float64()),
            "p": pa.array(np.ones(n_b, dtype=np.int8), type=pa.int8()),
        }
    )
    ka_pp, _, rep_pp = enc.run_mode_a_anti_noise_gate(
        ta_pp,
        tb_pp,
        feature_cols=["f_ps", "f_pd"],
        presence_map={"f_ps": "p", "f_pd": "p"},
        table_name="spike_pp",
    )
    assert rep_pp["kept_features"] == 1 and "f_pd" not in ka_pp.schema.names


@settings(derandomize=True, database=None, max_examples=12)
@given(
    k=st.sampled_from([2, 3, 5, 7]),
    jump=st.sampled_from([1024.0, 1e6, -1e6, 1e9]),
)
def test_pass2_cn_p1_04_cn_p2_09_variance_ratio_no_interior_nan_straddle_and_strict_dtype(
    k: int, jump: float
) -> None:
    """``compute_variance_ratio`` never straddles a single interior NaN & rejects fp16/masked."""
    rng = np.random.default_rng(123)
    seg1 = np.cumsum(rng.standard_normal(50))
    seg2 = np.cumsum(rng.standard_normal(50))
    no_jump = np.concatenate([seg1, [np.nan], seg2])
    with_jump = np.concatenate([seg1, [np.nan], seg2 + jump])
    vr_no = enc.compute_variance_ratio(no_jump, k=k)
    vr_hi = enc.compute_variance_ratio(with_jump, k=k)
    assert math.isfinite(vr_no) and math.isfinite(vr_hi)
    # Only tiny float64 rounding of seg2 + jump (zero jump straddling across NaN!)
    assert abs(vr_hi - vr_no) < 1e-4

    with pytest.raises(TypeError, match=r"(?i)(float32/float64|reduced|extended)"):
        enc.compute_variance_ratio(no_jump.astype(np.float16), k=k)
    with pytest.raises(TypeError, match=r"(?i)masked"):
        enc.compute_variance_ratio(np.ma.array(seg1, mask=np.zeros(50, dtype=bool)), k=k)


@settings(derandomize=True, database=None, max_examples=10)
@given(
    ridge_lambda=st.sampled_from([1e40, 1e100, 1e200, 1e308, math.inf]),
    include_intercept=st.booleans(),
)
def test_pass2_cn_p2_07_neutralize_huge_ridge_no_overflow(
    ridge_lambda: float, include_intercept: bool
) -> None:
    """``ridge_lambda=1e308`` at ``n=40`` avoids ``+inf`` overflow & matches exact limit."""
    rng = np.random.default_rng(2706)
    n = 40
    p = rng.standard_normal(n) + 3.0
    b = rng.standard_normal((n, 3))
    res = m45._scale_safe_factor_neutralize_session(
        p, b, ridge_lambda=ridge_lambda, include_intercept=include_intercept
    )
    assert np.all(np.isfinite(res))
    expected = p - float(np.mean(p)) if include_intercept else p
    assert float(np.max(np.abs(res - expected))) < 1e-12


def test_pass2_c2_p2_2_and_cn_p2_08_atomic_writer_unicode_url_and_curl_args(
    tmp_path: Path,
) -> None:
    """Atomic writer uses exclusive uuid tmp + fsync + cleanup; URL/curl args strictly validated."""
    out_p = tmp_path / "sample.parquet"
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4, 5, 6]})
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    with mock.patch.object(os, "fsync", side_effect=_spy_fsync):
        digest, size_b = hdps.write_parquet_zstd_atomic(df, out_p)
    assert digest == hdps.sha256_file(out_p)
    assert size_b == int(out_p.stat().st_size)
    assert len(fsync_calls) >= 1
    assert [p.name for p in tmp_path.iterdir()] == ["sample.parquet"]

    # Orphan .tmp file MUST be removed when write_table raises!
    bad_p = tmp_path / "fail.parquet"
    with (
        mock.patch.object(hdps.pq, "write_table", side_effect=OSError("disk full")),
        pytest.raises(OSError, match=r"disk full"),
    ):
        hdps.write_parquet_zstd_atomic(df, bad_p)
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())
    assert not bad_p.exists()

    # CN-P2-08: Unicode whitespace & C1 control characters rejected
    for bad_ch in ("\u00a0", "\u0085", "\u2003", "\u0080", "\u009f"):
        with pytest.raises(ValueError, match=r"(?i)(whitespace|control)"):
            hdps.validate_public_source_url(
                f"https://fred.stlouisfed.org/graph/fred{bad_ch}graph.csv"
            )

    good_url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF"
    for bad_to in (True, False, np.timedelta64(1, "s"), "5"):
        with pytest.raises(TypeError, match=r"timeout"):
            hdps.curl_fetch_https_ipv4(good_url, timeout=bad_to)  # type: ignore[arg-type]
    for bad_to_v in (0, -1, float("nan"), float("inf"), 1e9, 10**5000):
        with pytest.raises(ValueError, match=r"timeout"):
            hdps.curl_fetch_https_ipv4(good_url, timeout=bad_to_v)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"retries"):
        hdps.curl_fetch_https_ipv4(good_url, retries=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"retries"):
        hdps.curl_fetch_https_ipv4(good_url, retries=-1)
    with pytest.raises(TypeError, match=r"max_redirects"):
        hdps.curl_fetch_https_ipv4(good_url, max_redirects=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"max_redirects"):
        hdps.curl_fetch_https_ipv4(good_url, max_redirects=-1)
    with pytest.raises(TypeError, match=r"use_research_ua"):
        hdps.curl_fetch_https_ipv4(good_url, use_research_ua="false")  # type: ignore[arg-type]

    # Verify docstring accuracy: F1 under muon_12b fits on sm_121 at D=8192 (45.87 <= 54.0 GiB)
    v_f1_muon = evaluate_ultrawide_family_feasibility(
        "F1", 8192, target="sm_121", optimizer_mode="muon_12b"
    )
    assert v_f1_muon.feasible is True and float(v_f1_muon.required_pool_gib_exact) < 54.0


# ---------------------------------------------------------------------------
# Pass-3 Regressions (#2755): zero det_warn/env leak + virgin new-API PRM
# ---------------------------------------------------------------------------


def test_p3_blackwell_precision_context_zero_det_warn_and_env_leak() -> None:
    """``blackwell_precision_context`` MUST restore exact det/warn_only/cudnn flags & env."""
    from mars_titan.ops.blackwell_fp32_profile import (
        _restore_torch_precision_flags,
        _snapshot_torch_precision_flags,
    )

    saved_env = dict(os.environ)
    saved_snap = _snapshot_torch_precision_flags()
    try:
        for init_det, init_warn, init_cdet, init_cbench in (
            (False, False, False, False),
            (True, False, True, False),
            (False, True, False, True),
        ):
            torch.use_deterministic_algorithms(init_det, warn_only=init_warn)
            torch.backends.cudnn.deterministic = init_cdet
            torch.backends.cudnn.benchmark = init_cbench
            env_before = dict(os.environ)
            state_before = (
                torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                bool(torch.backends.cudnn.deterministic),
                bool(torch.backends.cudnn.benchmark),
            )
            with blackwell_precision_context("fp32_strict", device="cpu"):
                assert torch.backends.cuda.matmul.fp32_precision == "ieee"
            state_after = (
                torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                bool(torch.backends.cudnn.deterministic),
                bool(torch.backends.cudnn.benchmark),
            )
            assert state_after == state_before
            assert dict(os.environ) == env_before
    finally:
        _restore_torch_precision_flags(saved_snap)
        enforce_strict_ieee_fp32_knobs()
        _restore_exact_env(saved_env)


def test_p3_frontier_rl_selfplay_prm_virgin_new_api_ieee() -> None:
    """Virgin subprocess with ONLY ``torch.backends.fp32_precision='ieee'`` passes PRM guard."""
    script = """
import torch
torch.backends.fp32_precision = "ieee"
from mars_titan.v15.tier_b import frontier_rl_selfplay_prm as prm
prm.assert_strict_ieee_fp32_runtime()
pol = prm.FrontierF5ExecutionPolicy()
assert pol is not None
# Mutating cudnn.conv to tf32 must still fail closed!
torch.backends.cudnn.conv.fp32_precision = "tf32"
try:
    prm.assert_strict_ieee_fp32_runtime()
except RuntimeError as exc:
    assert "cudnn.conv.fp32_precision" in str(exc)
else:
    raise AssertionError("Expected RuntimeError on cudnn.conv='tf32'")
print("VIRGIN_NEW_API_IEEE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", script],
        env=_hermetic_src_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "VIRGIN_NEW_API_IEEE_OK" in proc.stdout

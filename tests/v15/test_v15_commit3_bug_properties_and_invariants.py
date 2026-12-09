"""V15 Commit 3 Formal Invariants & Bug-to-Property Verification Suite (#1694).

Converts every fixed bug class across late Tier A (`D4`, `D6`), Tier B (`B5` C `_decimal` LU &
anchored demeaning, `B6 Phase 2` inside real `F1–F5` models), AND Commit 3 (`3A` C++20 SoA
rollout bridge, `3C` fast FE & targets, denoised candle image bridge, Rung 1–2–3 tournament
runner, frontier RL self-play & verifiable PRM, external SOTA rivals `EXT-2..6` + Kronos
quarantine (`EXT-1` GBDT documented in report §Unresolved), post-train SFT/RL engine, Blackwell
Triton CPU references, all-sources signal purifier, and observability traces) into **46
deterministic Hypothesis (`derandomize=True`) universal property tests**.

Strictly enforces:
- Pure IEEE-754 ``FP32`` policy (``#1934``), with upward ``FP64`` / ``fractions.Fraction`` /
  arbitrary-precision ``decimal.Decimal`` mathematical oracles.
- Zero vacuous tests (Single-Zero terminal weights ``W_out`` are explicitly activated with
  mandatory non-zero residual deltas before testing ``0.000e+00`` isolation/causality/bypass;
  non-zero current-bar sensitivity is checked before future-perturbation invariance).
- Zero silent ``pytest.xfail`` or skips on CPU properties; any active live counterexamples
  discovered during formal falsification are catalogued with minimal standalone repro commands
  in ``reports/v15_commit3_formal_invariants_and_counterexamples.md``.

Run:
    env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        MKL_NUM_THREADS=1 pytest -W error -q \\
        tests/v15/test_v15_commit3_bug_properties_and_invariants.py
"""

from __future__ import annotations

import datetime as dt
import decimal
import hashlib
import math
import os
import random
import struct
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy as sp
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.models.mmarrs import dl_training_sota as dlt
from mars_titan.models.mmarrs import massive_tool_arsenal_32_sota as mta
from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
    _dollar_neutral_optimal_bipartition,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.families import unified_horizon_head as uhh
from mars_titan.v15.kernels import triton_v15_decision_kernels as tdk
from mars_titan.v15.kernels import triton_v15_fe_and_targets as tfe
from mars_titan.v15.kernels import triton_v15_geometry_kernels as tgk
from mars_titan.v15.kernels import triton_v15_ssa_kernels as tsk
from mars_titan.v15.rl_worlds import rollout_soa_bridge as rsb
from mars_titan.v15.rl_worlds.exact_math_py import (
    LN2_Q32,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    V15_CN_BOARD_MAIN,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    AssetStateV3Py,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig
from mars_titan.v15.stats import certification_v15 as c15
from mars_titan.v15.tier_b import all_sources_signal_purifier as asp
from mars_titan.v15.tier_b import candle_image_denoised_signals as cids
from mars_titan.v15.tier_b import external_sota_rivals_suite as esr
from mars_titan.v15.tier_b import factors_technical_indices_analytics as ftia
from mars_titan.v15.tier_b import frontier_rl_selfplay_prm as frl
from mars_titan.v15.tier_b import intra_family_deep_coupling as idc
from mars_titan.v15.tier_b import market_physics_jepa as mpj
from mars_titan.v15.tier_b import metrics_45_autosize_audit as m45
from mars_titan.v15.tier_b import posttrain_sft_rl_engine as pte
from mars_titan.v15.tier_b import sota_decision_models as sdm
from mars_titan.v15.tier_b import tournament_rung123_runner as trr
from mars_titan.v15.tier_b import v15_observability_traces as vot
from mars_titan.v15.tier_b.regime_killswitch_ttt import encode_fm8_partition_id

# ---------------------------------------------------------------------------
# Constants, cached native bridges & Hypothesis deterministic profiles (#1694)
# ---------------------------------------------------------------------------

NS_PER_DAY = 86_400 * 1_000_000_000
NS_PER_HOUR = 3_600 * 1_000_000_000
BASE_MODE_A_TS_NS = 1_654_090_200_000_000_000  # 2022-06-01T13:30:00Z
INT64_MAX = (1 << 63) - 1
MAX_VALID_TS_NS = 1 << 62

FM8_US_STOCK = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
FM8_CN_STOCK = encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
FM8_CRYPTO_SPOT = encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)

FAST_SETTINGS = settings(derandomize=True, max_examples=20, deadline=None, database=None)
MED_SETTINGS = settings(derandomize=True, max_examples=10, deadline=None, database=None)
HEAVY_SETTINGS = settings(derandomize=True, max_examples=5, deadline=None, database=None)

_CACHED_SOA_BRIDGE: rsb.V15RolloutSoABridge | None = None
_CACHED_REG: trr.CanonicalTournamentRegistry | None = None


def _get_soa_bridge() -> rsb.V15RolloutSoABridge:
    global _CACHED_SOA_BRIDGE
    if _CACHED_SOA_BRIDGE is None:
        _CACHED_SOA_BRIDGE = rsb.V15RolloutSoABridge()
    return _CACHED_SOA_BRIDGE


def _get_registry() -> trr.CanonicalTournamentRegistry:
    global _CACHED_REG
    if _CACHED_REG is None:
        _CACHED_REG = trr.CanonicalTournamentRegistry.build_canonical()
    return _CACHED_REG


@pytest.fixture(autouse=True, scope="module")
def _enforce_pure_ieee_fp32_module() -> Iterator[None]:
    """Enforce mandatory #1934 pure IEEE-754 FP32 runtime flags and restore on teardown."""
    prev_default_dtype = torch.get_default_dtype()
    prev_matmul_prec = torch.get_float32_matmul_precision()
    prev_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    fp32_prec_targets: list[tuple[Any, str]] = [
        (torch.backends, "fp32_precision"),
        (torch.backends.cuda.matmul, "fp32_precision"),
        (torch.backends.cudnn, "fp32_precision"),
        (torch.backends.cudnn.conv, "fp32_precision"),
        (torch.backends.cudnn.rnn, "fp32_precision"),
        (torch.backends.mkldnn, "fp32_precision"),
        (torch.backends.mkldnn.matmul, "fp32_precision"),
    ]
    prev_fp32_prec: list[tuple[Any, str, Any]] = []
    for obj, attr in fp32_prec_targets:
        if hasattr(obj, attr):
            prev_fp32_prec.append((obj, attr, getattr(obj, attr)))

    try:
        torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if hasattr(torch.backends.cudnn.conv, "fp32_precision"):
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        if hasattr(torch.backends.cudnn.rnn, "fp32_precision"):
            torch.backends.cudnn.rnn.fp32_precision = "ieee"
        if hasattr(torch.backends.mkldnn, "fp32_precision"):
            torch.backends.mkldnn.fp32_precision = "ieee"
        if hasattr(torch.backends.mkldnn.matmul, "fp32_precision"):
            torch.backends.mkldnn.matmul.fp32_precision = "ieee"
        yield
    finally:
        torch.set_default_dtype(prev_default_dtype)
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.set_float32_matmul_precision(prev_matmul_prec)
        for obj, attr, prev_val in prev_fp32_prec:
            setattr(obj, attr, prev_val)


def _decimal_ctx_snapshot() -> tuple[int, str, int, int, dict[Any, bool]]:
    """Capture all 5 immutable-contract fields of the active thread-local decimal context."""
    ctx = decimal.getcontext()
    return (ctx.prec, ctx.rounding, ctx.Emax, ctx.Emin, dict(ctx.traps))


def _activate_weight(param: torch.Tensor, *, seed: int, scale: float = 0.25) -> None:
    """Deterministically activate a Single-Zero terminal projection weight without global RNG."""
    gen = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        w = torch.randn(param.shape, generator=gen, dtype=torch.float64) * float(scale)
        param.copy_(w.to(device=param.device, dtype=param.dtype))
    assert float(param.detach().abs().max().item()) > 0.0


def _fraction_gaussian_elim(
    a_mat: list[list[Fraction]],
    b_vec: list[Fraction],
) -> list[Fraction]:
    """Exact rational Gaussian elimination over Q (partial pivoting)."""
    n = len(b_vec)
    aug = [row[:] + [b_vec[i]] for i, row in enumerate(a_mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if aug[piv][col] == 0:
            raise ZeroDivisionError("Singular rational system")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for r in range(col + 1, n):
            fac = aug[r][col] / pv
            if fac != 0:
                for c in range(col, n + 1):
                    aug[r][c] -= fac * aug[col][c]
    x = [Fraction(0)] * n
    for r in range(n - 1, -1, -1):
        s = aug[r][n] - sum(aug[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / aug[r][r]
    return x


def _decimal_ridge_oracle(
    b_mat: torch.Tensor,
    z_vec: torch.Tensor,
    ridge_lambda: float,
    *,
    demean: bool = False,
    prec: int = 700,
) -> list[float]:
    """Independent high-precision Decimal oracle for (lam*I + B B^T) r = lam * z."""
    n_rows, k_fac = int(b_mat.shape[0]), int(b_mat.shape[1])
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        d_fn = ctx.create_decimal_from_float
        bd = [[d_fn(float(b_mat[i, j].item())) for j in range(k_fac)] for i in range(n_rows)]
        zd = [d_fn(float(z_vec[i].item())) for i in range(n_rows)]
        lam = d_fn(float(ridge_lambda))
        if demean:
            n_dec = Decimal(n_rows)
            zm = sum(zd, Decimal(0)) / n_dec
            zd = [v - zm for v in zd]
            for j in range(k_fac):
                cm = sum((bd[i][j] for i in range(n_rows)), Decimal(0)) / n_dec
                for i in range(n_rows):
                    bd[i][j] -= cm
        g_mat = [
            [
                (lam if i == j else Decimal(0))
                + sum((bd[i][c] * bd[j][c] for c in range(k_fac)), Decimal(0))
                for j in range(n_rows)
            ]
            for i in range(n_rows)
        ]
        rhs = [lam * v for v in zd]
        # Independent partial-pivoting elimination inside localcontext
        aug = [g_mat[i][:] + [rhs[i]] for i in range(n_rows)]
        for col in range(n_rows):
            piv = max(range(col, n_rows), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            for r in range(col + 1, n_rows):
                fac = aug[r][col] / pv
                for c in range(col + 1, n_rows + 1):
                    aug[r][c] -= fac * aug[col][c]
        sol = [Decimal(0)] * n_rows
        for r in range(n_rows - 1, -1, -1):
            s = aug[r][n_rows]
            for c in range(r + 1, n_rows):
                s -= aug[r][c] * sol[c]
            sol[r] = s / aug[r][r]
        return [float(v) for v in sol]


def _make_us_assets(n_assets: int, *, market_id: int = V15_MARKET_US_EQ) -> list[AssetStateV3Py]:
    lot = (
        100 * QTY_MICRO_SCALE
        if market_id == V15_MARKET_CN_A
        else (1 if market_id == V15_MARKET_CRYPTO_24X7 else QTY_MICRO_SCALE)
    )
    board = V15_CN_BOARD_MAIN if market_id == V15_MARKET_CN_A else 0
    return [
        AssetStateV3Py(
            asset_uid=0x062692A32FC91F00 + i + 1 + 100 * market_id,
            lot_size_micro=lot,
            market_id=market_id,
            board_type=board,
            odd_lot_exit=1 if market_id == V15_MARKET_CN_A else 0,
        )
        for i in range(n_assets)
    ]


def _make_soa_stepper_cfg(seed: int = 42) -> WorldStepperConfig:
    return WorldStepperConfig(
        world_seed=int(seed),
        env_id=1,
        rho_ow_step_q32=LN2_Q32,
        rho_refill_q32=Q32_ONE // 100,
        ow_lambda_trans_q32=Q32_ONE // 2,
        ow_lambda_perm_q32=Q32_ONE // 4,
        backend="cpp",
    )


def _make_frontier_tape(
    *,
    seed: int,
    n_steps: int = 4,
    fm8_ids: tuple[int, ...] = (FM8_US_STOCK, FM8_US_STOCK, FM8_US_STOCK),
    context_dim: int = 6,
    base_ts_ns: int = BASE_MODE_A_TS_NS,
    close_override: np.ndarray | None = None,
    w_dfl_override: np.ndarray | None = None,
    ks_caps: np.ndarray | None = None,
    window_id: str = "win_prop",
) -> frl.FrontierRolloutTape:
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_assets = len(fm8_ids)
    assets: list[AssetStateV3Py] = []
    for i, pid in enumerate(fm8_ids):
        mkt_id = pid >> 4
        if mkt_id == MarketId.US_EQ:
            vmkt, lot, brd, odd = V15_MARKET_US_EQ, QTY_MICRO_SCALE, 0, 0
        elif mkt_id == MarketId.CN_A:
            vmkt, lot, brd, odd = V15_MARKET_CN_A, 100 * QTY_MICRO_SCALE, V15_CN_BOARD_MAIN, 1
        else:
            vmkt, lot, brd, odd = V15_MARKET_CRYPTO_24X7, 1, 0, 0
        assets.append(
            AssetStateV3Py(
                asset_uid=0x1020304050000100 + i + 1 + 1000 * pid,
                lot_size_micro=lot,
                market_id=vmkt,
                board_type=brd,
                odd_lot_exit=odd,
            )
        )
    dec_ts = np.array([base_ts_ns + t * NS_PER_DAY for t in range(n_steps)], dtype=np.int64)
    open_ts = dec_ts + 60_000_000_000
    close_ts = open_ts + 6 * NS_PER_HOUR
    mat_ts = close_ts + 60_000_000_000

    base_px = 40.0 + 15.0 * np.arange(n_assets, dtype=np.float64)[None, :]
    rets = rng.normal(0.0005, 0.012, size=(n_steps, n_assets))
    close_f = (
        base_px * np.exp(np.cumsum(rets, axis=0))
        if close_override is None
        else np.asarray(close_override, dtype=np.float64)
    )
    prev_f = np.vstack([base_px, close_f[:-1]])
    open_noise = rng.normal(0.0, 0.002, size=(n_steps, n_assets))
    open_f = prev_f * (1.0 + open_noise)
    prev_i64 = np.maximum(1, np.rint(prev_f * PRICE_TICK_SCALE)).astype(np.int64)
    open_i64 = np.maximum(1, np.rint(open_f * PRICE_TICK_SCALE)).astype(np.int64)
    close_i64 = np.maximum(1, np.rint(close_f * PRICE_TICK_SCALE)).astype(np.int64)

    if w_dfl_override is None:
        w_dfl = np.zeros((n_steps, n_assets), dtype=np.float32)
        for i, pid in enumerate(fm8_ids):
            if (pid >> 4) == MarketId.CN_A:
                w_dfl[:, i] = 0.12
            else:
                w_dfl[:, i] = 0.12 if (i % 2 == 0) else -0.10
    else:
        w_dfl = np.asarray(w_dfl_override, dtype=np.float32)

    ctx = rng.normal(0.0, 0.5, size=(n_steps, n_assets, context_dim)).astype(np.float32)
    adv = np.full((n_steps, n_assets), 500_000 * QTY_MICRO_SCALE, dtype=np.int64)
    sig = np.full((n_steps, n_assets), Q32_ONE // 50, dtype=np.int64)
    comm = np.full((n_steps, n_assets), 200_000, dtype=np.int64)
    return frl.FrontierRolloutTape(
        initial_assets=assets,
        initial_cash_femto=1_000_000 * (10**15),
        decision_ts_ns=dec_ts,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        label_matured_ts_ns=mat_ts,
        prev_close_px_i64=prev_i64,
        open_px_i64=open_i64,
        close_px_i64=close_i64,
        fm8_partition_ids=np.array(fm8_ids, dtype=np.int32),
        w_dfl=w_dfl,
        context_features=ctx,
        adv_micro=adv,
        sigma_q32=sig,
        commission_ppb=comm,
        killswitch_gross_caps=ks_caps,
        stepper_config=_make_soa_stepper_cfg(seed=seed),
        data_mode=DataMode.MODE_A_PRE2024,
        window_id=window_id,
    )


def _make_minimal_verdict(reg: trr.CanonicalTournamentRegistry, seed: int) -> Any:
    """Build a valid Rung2SelectionVerdict for UserApprovalGate cryptographic testing."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    r_a = rng.normal(0.002, 0.01, size=120)
    r_b = rng.normal(0.0005, 0.01, size=120)
    mat = np.column_stack([r_a, r_b])
    cscv = trr.compute_cscv_pbo_fp64(mat, n_blocks=4, embargo_sessions=5, min_block_sessions=10)
    dsr_dep = c15.dsr_dependent_bootstrap(mat, n_bootstrap=25, block_length=4, seed=int(seed))
    spa_res = c15.hansen_spa_test(
        r_a[:, None] - r_b[:, None], n_bootstrap=25, block_length=4, seed=int(seed)
    )
    rw_res = c15.romano_wolf_stepm(
        r_a[:, None] - r_b[:, None], n_bootstrap=25, block_length=4, seed=int(seed)
    )
    hex_a = hashlib.sha256(f"ledger-{seed}".encode()).hexdigest()
    hex_b = hashlib.sha256(f"rung1-{seed}".encode()).hexdigest()
    hex_v = hashlib.sha256(f"verdict-{seed}".encode()).hexdigest()
    return trr.Rung2SelectionVerdict(
        registry_digest=reg.registry_digest,
        ledger_digest=hex_a,
        rung1_digest=hex_b,
        data_mode="MODE_A_PRE2024",
        mode_b_sealed=True,
        n_sessions=120,
        k_trials_preregistered=44,
        k_trials_logged=44,
        k_eff=12.5,
        cscv_pbo=cscv,
        dsr_dependent_1x=dsr_dep,
        spa_vs_b1_2x=spa_res,
        rw_vs_b1_2x=rw_res,
        b1_floor_arm_id="B1_BASELINE",
        b1_floor_sharpe_2x=0.5,
        b1_floor_crps_mix=0.01,
        arm_records=(),
        surviving_winners_by_family={"F1": "F1_BASE", "F5": "F5_BASE"},
        winning_stage_arms={"S3": "SFT_ARM_C"},
        stage4_rl_promoted=False,
        deployed_stage="STAGE_3_FROZEN_DFL",
        killed_arms=(),
        precision_policy="strict_ieee_fp32",
        verdict_sha256=hex_v,
    )


def _build_synthetic_ohlcv(
    *,
    seed: int,
    batch: int = 1,
    n_assets: int = 2,
    t_len: int = 20,
    vol: float = 0.015,
    base_price: float = 100.0,
) -> torch.Tensor:
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    rets = rng.normal(0.0, vol, size=(batch, n_assets, t_len))
    close_px = base_price * np.exp(np.cumsum(rets, axis=-1))
    open_px = close_px * (1.0 + rng.normal(0.0, vol * 0.35, size=(batch, n_assets, t_len)))
    high_px = np.maximum(open_px, close_px) * (
        1.0 + np.abs(rng.normal(0.0, vol * 0.5, size=(batch, n_assets, t_len)))
    )
    low_px = np.minimum(open_px, close_px) * (
        1.0 - np.abs(rng.normal(0.0, vol * 0.5, size=(batch, n_assets, t_len)))
    )
    volume = np.exp(rng.normal(12.0, 0.3, size=(batch, n_assets, t_len)))
    arr = np.stack([open_px, high_px, low_px, close_px, volume], axis=-1).astype(np.float32)
    return torch.from_numpy(arr)


# ===========================================================================
# PILLAR 1: Late Tier A Fixes — D4 Bipartition (n > 64) & D6 Sub-FP32 Losses
# ===========================================================================


class TestPillar1LateTierAD4D6:
    """Properties for D4 multi-cap bipartition DP (n > 64) and D6 sub-FP32 loss rejection."""

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=10_000),
        n_total=st.integers(min_value=65, max_value=105),
        n_head=st.integers(min_value=4, max_value=14),
        pow2_exp=st.integers(min_value=-20, max_value=20),
    )
    def test_prop_01_d4_bipartition_n_gt_64_sub_bps_residual(
        self,
        seed: int,
        n_total: int,
        n_head: int,
        pow2_exp: int,
    ) -> None:
        """D4 n>64 bipartition achieves <= 1 bps residual & 2^k scale equivariance."""
        rng = np.random.Generator(np.random.PCG64(seed))
        head = rng.uniform(0.05, 0.25, size=n_head)
        tail = rng.uniform(1e-4, 0.015, size=n_total - n_head)
        # Ensure max(cap) <= 0.45 * sum(caps) strictly (using complement sum, not stale total!)
        raw = np.concatenate([head, tail])
        if float(raw.max()) > 0.45 * float(raw.sum()):
            max_idx = int(np.argmax(raw))
            others_sum = float(raw.sum() - raw[max_idx])
            raw[max_idx] = (0.40 / 0.60) * others_sum
        assert float(raw.max()) <= 0.45 * float(raw.sum()) + 1e-15
        caps = torch.tensor(raw, dtype=torch.float64)
        total = float(caps.sum().item())

        gross, mask = _dollar_neutral_optimal_bipartition(caps)
        m_flat = mask.reshape(-1)
        assert m_flat.dtype == torch.bool
        assert int(m_flat.numel()) == n_total

        s_pos = float(math.fsum(caps[m_flat].tolist()))
        s_neg = float(math.fsum(caps[~m_flat].tolist()))
        expected_gross = 2.0 * min(s_pos, s_neg)
        assert math.isclose(float(gross.item()), expected_gross, rel_tol=1e-13, abs_tol=1e-15)
        assert float(gross.item()) <= total * (1.0 + 1e-14)

        # Compare against greedy LPT heuristic — DP must never be worse than LPT (up to 1e-12)
        sa, sb = 0.0, 0.0
        for v in sorted(caps.tolist(), reverse=True):
            if sa <= sb:
                sa += v
            else:
                sb += v
        lpt_gross = 2.0 * min(sa, sb)
        assert float(gross.item()) >= lpt_gross - 1e-12 * total

        # Residual imbalance must be <= 1.0 bps when sum(tail) >= max(tail) and balanced head
        res_bps = abs(s_pos - s_neg) / total * 1e4
        assert res_bps <= 1.0, f"D4 n={n_total} imbalance {res_bps:.4f} bps > 1.0 bps"

        # Exact dyadic scale equivariance (2^pow2_exp preserves IEEE mantissas bit-for-bit)
        scale = math.ldexp(1.0, pow2_exp)
        gross_sc, _ = _dollar_neutral_optimal_bipartition(caps * scale)
        assert math.isclose(
            float(gross_sc.item()),
            float(gross.item()) * scale,
            rel_tol=1e-13,
            abs_tol=0.0,
        )

    @FAST_SETTINGS
    @given(
        vals=st.lists(
            st.integers(min_value=0, max_value=200),
            min_size=2,
            max_size=9,
        ),
        perm_seed=st.integers(min_value=0, max_value=5000),
    )
    def test_prop_02_d4_bipartition_exact_bruteforce_parity_and_invariants(
        self,
        vals: list[int],
        perm_seed: int,
    ) -> None:
        """D4 bipartition matches exact 2^(n-1) brute-force optimum and is permutation-invariant."""
        n = len(vals)
        total = sum(vals)
        best_bf = 0
        for bits in range(1 << (n - 1)):
            s_a = sum(vals[i] for i in range(n) if (bits >> i) & 1)
            best_bf = max(best_bf, 2 * min(s_a, total - s_a))

        caps = torch.tensor([float(v) for v in vals], dtype=torch.float64)
        gross, mask = _dollar_neutral_optimal_bipartition(caps)
        m_flat = mask.reshape(-1)
        s_pos = sum(vals[i] for i in range(n) if bool(m_flat[i].item()))
        assert 2 * min(s_pos, total - s_pos) == best_bf
        assert math.isclose(float(gross.item()), float(best_bf), rel_tol=1e-14, abs_tol=1e-14)

        # Permutation invariance
        rng = np.random.Generator(np.random.PCG64(perm_seed))
        perm = rng.permutation(n).tolist()
        gross_p, _ = _dollar_neutral_optimal_bipartition(caps[perm])
        assert math.isclose(
            float(gross_p.item()), float(gross.item()), rel_tol=1e-14, abs_tol=1e-14
        )

        # Singleton invariance: n=1 cannot be dollar-neutral => gross == 0.0
        g_single, _ = _dollar_neutral_optimal_bipartition(torch.tensor([max(1.0, float(vals[0]))]))
        assert float(g_single.item()) == 0.0

    @FAST_SETTINGS
    @given(
        bad_dtype=st.sampled_from([torch.float16, torch.bfloat16]),
        target_val=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
        spread=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    )
    def test_prop_03_d6_sub_fp32_loss_rejection_and_crps_nonnegativity(
        self,
        bad_dtype: torch.dtype,
        target_val: float,
        spread: float,
    ) -> None:
        """D6 & #1934: sub-FP32 tensors fail closed across core loss heads; CRPS >= 0 in FP32."""
        q_ok = torch.linspace(-spread, spread, 19, dtype=torch.float32).unsqueeze(0)
        p_ok = torch.tensor([0.0], dtype=torch.float32)
        r_ok = torch.tensor([0.0], dtype=torch.float32)
        y_ok = torch.tensor([target_val], dtype=torch.float32)

        # Reject sub-FP32 on every argument of unified_horizon_head.crps_mix_loss_fp64
        for arg_idx in range(4):
            args = [q_ok, p_ok, r_ok, y_ok]
            args[arg_idx] = args[arg_idx].to(dtype=bad_dtype)
            with pytest.raises(TypeError, match=r"strict IEEE FP32/FP64 policy"):
                uhh.crps_mix_loss_fp64(*args)

        # Reject sub-FP32 on JEPA VICReg loss & Triton fused CRPS-mix/FZ0 CPU kernel
        with pytest.raises(TypeError, match=r"strict IEEE FP32/FP64 policy"):
            mpj.vicreg_anticollapse_loss_fp64(torch.ones((4, 4), dtype=bad_dtype))
        with pytest.raises(TypeError, match=r"#1934 strict IEEE FP32 policy"):
            tdk.fused_crps_mix_fz0_loss_fp32(
                q_ok.to(dtype=bad_dtype), p_ok, r_ok, y_ok, backend="cpu"
            )
        with pytest.raises(
            RuntimeError, match=r"#1934 precision violation: active mixed-precision"
        ):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                tdk.fused_crps_mix_fz0_loss_fp32(q_ok, p_ok, r_ok, y_ok, backend="cpu")

        # Valid IEEE FP32 yields finite non-negative proper scoring loss; exact 0 at point mass
        loss_val = uhh.crps_mix_loss_fp64(q_ok, p_ok, r_ok, y_ok)
        assert bool(torch.isfinite(loss_val).all().item())
        assert float(loss_val.item()) >= -1e-15

        q_exact = torch.full((1, 19), math.log1p(target_val), dtype=torch.float64)
        loss_zero = uhh.crps_mix_loss_fp64(
            q_exact,
            torch.zeros(1, dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
            torch.tensor([target_val], dtype=torch.float64),
        )
        assert abs(float(loss_zero.item())) <= 1e-14


# ===========================================================================
# PILLAR 2: Tier B5 C _decimal LU, Zero-Snap, Rank-1 PSD & Anchored Demean
# ===========================================================================


class TestPillar2TierB5DecimalLU:
    """Properties for sota_decision_models.py C _decimal LU & anchored demeaning."""

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=10_000),
        dim=st.integers(min_value=2, max_value=6),
        custom_prec=st.sampled_from([28, 34, 42]),
    )
    def test_prop_04_b5_dec_lu_exact_rational_parity_and_context_isolation(
        self,
        seed: int,
        dim: int,
        custom_prec: int,
    ) -> None:
        """_dec_lu_factor/_solve matches Fraction oracle to 1e-140 & leaves getcontext intact."""
        rng = np.random.Generator(np.random.PCG64(seed))
        raw_a = rng.integers(-9, 10, size=(dim, dim)).tolist()
        # Strictly diagonally dominant so guaranteed nonsingular over Q
        for i in range(dim):
            raw_a[i][i] = int(sum(abs(raw_a[i][j]) for j in range(dim) if j != i) + 1)
        raw_b = rng.integers(-15, 16, size=dim).tolist()

        a_q = [[Fraction(raw_a[i][j], 7) for j in range(dim)] for i in range(dim)]
        b_q = [Fraction(raw_b[i], 5) for i in range(dim)]
        x_q = _fraction_gaussian_elim(a_q, b_q)

        orig_ctx = decimal.getcontext().copy()
        try:
            decimal.getcontext().prec = custom_prec
            outer_before = _decimal_ctx_snapshot()
            with decimal.localcontext() as lctx:
                lctx.prec = 180
                lctx.rounding = decimal.ROUND_HALF_EVEN
                a_d = [[Decimal(raw_a[i][j]) / Decimal(7) for j in range(dim)] for i in range(dim)]
                b_d = [Decimal(raw_b[i]) / Decimal(5) for i in range(dim)]
                # Check all 5 context fields INSIDE localcontext immediately after each solver call
                # (checking only after exiting `with localcontext()` would be a tautology!).
                inner_before = _decimal_ctx_snapshot()
                lu, piv, _ = sdm._dec_lu_factor(a_d)
                assert _decimal_ctx_snapshot() == inner_before, (
                    "_dec_lu_factor mutated active decimal context"
                )
                x_d, _ = sdm._dec_lu_solve(lu, piv, b_d)
                assert _decimal_ctx_snapshot() == inner_before, (
                    "_dec_lu_solve mutated active decimal context"
                )
                for i in range(dim):
                    xq_d = Decimal(x_q[i].numerator) / Decimal(x_q[i].denominator)
                    assert abs(x_d[i] - xq_d) <= Decimal("1e-140") * max(abs(xq_d), Decimal(1))

            assert _decimal_ctx_snapshot() == outer_before
        finally:
            decimal.setcontext(orig_ctx)

    @MED_SETTINGS
    @given(
        e0=st.integers(min_value=30, max_value=60),
        step=st.sampled_from([3.5, 4.0, 10.0, 15.0]),
        k_cols=st.integers(min_value=3, max_value=6),
        lam=st.sampled_from([0.5, 1.0, 4.0]),
    )
    def test_prop_05_b5_dec_oblique_multibucket_chains_and_tiny_preservation(
        self,
        e0: int,
        step: float,
        k_cols: int,
        lam: float,
    ) -> None:
        """Oblique multi-bucket chains (1e50/1e35/1e20/1e5 & step<=4) match 700-digit oracle."""
        n_rows = k_cols + 1
        b_mat = torch.zeros((n_rows, k_cols), dtype=torch.float64)
        for j in range(k_cols):
            s = 10.0 ** (float(e0) - j * step)
            b_mat[j, j] = s
            b_mat[j + 1, j] = s
        z_vec = torch.zeros(n_rows, dtype=torch.float64)
        z_vec[0] = 1.0
        z_vec[1] = 0.25

        orig_ctx = decimal.getcontext().copy()
        try:
            ctx_before = _decimal_ctx_snapshot()
            r_dfn, _ = sdm._exact_dfn_factor_and_solve_dec(
                z_vec, b_mat, torch.ones(n_rows, dtype=torch.bool), lam
            )
            assert _decimal_ctx_snapshot() == ctx_before, (
                "_exact_dfn_factor_and_solve_dec mutated thread-local decimal context"
            )
            r_raw, _, _ = sdm._solve_ridge_dec_scaled_single(b_mat, [0] * k_cols, z_vec, 0, lam)
            assert _decimal_ctx_snapshot() == ctx_before, (
                "_solve_ridge_dec_scaled_single mutated thread-local decimal context"
            )
        finally:
            decimal.setcontext(orig_ctx)

        ex_dfn = _decimal_ridge_oracle(b_mat, z_vec, lam, demean=True, prec=700)
        ex_raw = _decimal_ridge_oracle(b_mat, z_vec, lam, demean=False, prec=700)

        for got, ex in ((r_dfn, ex_dfn), (r_raw, ex_raw)):
            assert bool(torch.isfinite(got).all().item())
            for i in range(n_rows):
                gv = float(got[i].item())
                ev = ex[i]
                if ev != 0.0:
                    assert gv != 0.0, f"False zero snap at idx={i}: expected {ev:.3e}"
                    assert abs(gv - ev) <= 1e-13 * abs(ev)
                else:
                    assert gv == 0.0

        # Demeaned residual MUST conserve zero-sum strictly
        l1_dfn = float(math.fsum(abs(x) for x in r_dfn.tolist()))
        sum_dfn = float(math.fsum(r_dfn.tolist()))
        assert abs(sum_dfn) <= 1e-13 * max(l1_dfn, 1e-300)

    @FAST_SETTINGS
    @given(
        tiny_exp=st.integers(min_value=-280, max_value=-20),
        delta_prec=st.integers(min_value=24, max_value=120),
        mant=st.floats(min_value=1.1, max_value=9.5, allow_nan=False, allow_infinity=False),
    )
    def test_prop_06_b5_dec_snap_exact_zeros_contract_and_true_zero_detection(
        self,
        tiny_exp: int,
        delta_prec: int,
        mant: float,
    ) -> None:
        """_dec_snap_exact_zeros keeps > -335 unsnapped & snaps dropping < -335 (P1-B5-15B)."""
        with decimal.localcontext() as lctx:
            lctx.prec = 520
            stable = Decimal(f"{mant:.12f}") * (Decimal(10) ** tiny_exp)
            stable_cur = stable * (Decimal(1) + Decimal("1e-18"))
            # Dropping entry STILL above underflow_floor=-335 MUST NOT snap & forces conv=False!
            above_prev = Decimal("1.5") * (Decimal(10) ** (-40))
            above_cur = Decimal("1.5") * (Decimal(10) ** (-40 - delta_prec))
            out_ab, conv_ab = sdm._dec_snap_exact_zeros(
                [stable_cur, above_cur],
                [stable, above_prev],
                delta_prec,
            )
            assert out_ab[0] == stable_cur
            assert out_ab[1] == above_cur
            assert conv_ab is False

            # Dropping entry strictly BELOW underflow_floor=-335 snaps cleanly to Decimal(0)
            below_prev = Decimal("1.5") * (Decimal(10) ** (-350))
            below_cur = Decimal("1.5") * (Decimal(10) ** (-350 - delta_prec))
            out_bl, conv_bl = sdm._dec_snap_exact_zeros(
                [stable_cur, below_cur],
                [stable, below_prev],
                delta_prec,
            )
            assert out_bl[0] == stable_cur
            assert out_bl[1] == Decimal(0)
            assert conv_bl is True

            # Non-converged normal entry flags conv == False
            _, conv_bad = sdm._dec_snap_exact_zeros(
                [Decimal("1.0") + Decimal("1e-6")], [Decimal("1.0")], delta_prec
            )
            assert conv_bad is False

            # Guard: prev_vals=None or delta_prec <= 12 never snaps and reports conv=False
            out_none, conv_none = sdm._dec_snap_exact_zeros([below_cur], None, delta_prec)
            assert out_none[0] == below_cur and conv_none is False
            out_small, conv_small = sdm._dec_snap_exact_zeros([below_cur], [below_prev], 12)
            assert out_small[0] == below_cur and conv_small is False

    @FAST_SETTINGS
    @given(
        scale_exp=st.integers(min_value=-5, max_value=5),
        u0=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
        u1=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_07_b5_sym_psd_rank1_clamp_vs_extreme_pd_preservation(
        self,
        scale_exp: int,
        u0: float,
        u1: float,
    ) -> None:
        """_assert_sym_psd_fp64 preserves diag(1, 1e-20, 1e-300) PD while rejecting rank-1 PD."""
        sc = 10.0**scale_exp
        diag_vals = torch.tensor([sc, sc * 1e-20, max(sc * 1e-300, 1e-300)], dtype=torch.float64)
        f_pd = torch.diag(diag_vals).unsqueeze(0)
        checked_pd = sdm._assert_sym_psd_fp64(f_pd, "factor_F", strict_pd=True)
        assert torch.equal(checked_pd[0].diagonal(), diag_vals)

        # Symmetric equal-magnitude rank-1 PSD matrix c * [1, ±1]^T [1, ±1] fails strict_pd=True
        # (Note: non-dyadic-norm rank-1 e.g. u=[1.0, 2.25] exposes live CX-B5-1 in report!)
        sign = 1.0 if u1 >= 0.0 else -1.0
        u = torch.tensor([u0, sign * u0], dtype=torch.float64)
        f_r1 = torch.outer(u, u).unsqueeze(0)
        with pytest.raises(ValueError, match=r"strictly positive definite"):
            sdm._assert_sym_psd_fp64(f_r1, "factor_F", strict_pd=True)
        checked_psd = sdm._assert_sym_psd_fp64(f_r1, "factor_F", strict_pd=False)
        assert bool(torch.isfinite(checked_psd).all().item())

        # Strictly negative eigenvalue fails even strict_pd=False
        f_neg = torch.diag(torch.tensor([1.0, -1e-4], dtype=torch.float64)).unsqueeze(0)
        with pytest.raises(ValueError, match=r"positive semidefinite"):
            sdm._assert_sym_psd_fp64(f_neg, "factor_F", strict_pd=False)

    @FAST_SETTINGS
    @given(
        # Includes constant rows (e.g. [1e16, 1e16, 1e16]) locking closed CX-B5-2 (exact VJP!)
        deltas=st.lists(
            st.integers(min_value=-20, max_value=20).map(lambda k: float(k * 2)),
            min_size=3,
            max_size=7,
        ),
        poison=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    )
    def test_prop_08_b5_anchored_demean_1e16_offset_and_masked_nan_inf(
        self,
        deltas: list[float],
        poison: float,
    ) -> None:
        """_anchored_demean_scaled_fp64 avoids 1e16 cancellation & NaN/Inf anchor poison."""
        base = 1e16
        # Place poison at slot 0 (anchor trap!) and at tail slot
        vals = [poison] + [base + d for d in deltas] + [poison]
        mask_l = [False] + [True] * len(deltas) + [False]
        x = torch.tensor([vals], dtype=torch.float64, requires_grad=True)
        m_bool = torch.tensor([mask_l], dtype=torch.bool)
        denom = torch.tensor([[float(len(deltas))]], dtype=torch.float64)
        has_act = torch.tensor([[True]], dtype=torch.bool)

        x_dm, exp_i64 = sdm._anchored_demean_scaled_fp64(x, m_bool, denom, has_act)
        recon = torch.ldexp(x_dm, exp_i64)
        assert bool(torch.isfinite(recon).all().item())
        assert float(recon[0, 0].item()) == 0.0 and float(recon[0, -1].item()) == 0.0

        # Exact Fraction oracle over the actual IEEE float64 active entries
        act_q = [Fraction(base + d) for d in deltas]
        mean_q = sum(act_q) / Fraction(len(deltas))
        for i, aq in enumerate(act_q):
            expected = float(aq - mean_q)
            got = float(recon[0, i + 1].item())
            assert abs(got - expected) <= 1e-13 * max(abs(expected), 1.0)

        # Backward pass: zero contamination from masked NaN/Inf and exact projection gradient
        w_cot = torch.arange(1, len(vals) + 1, dtype=torch.float64).unsqueeze(0)
        (recon * w_cot).sum().backward()
        assert x.grad is not None
        assert bool(torch.isfinite(x.grad).all().item())
        assert float(x.grad[0, 0].item()) == 0.0 and float(x.grad[0, -1].item()) == 0.0
        g_act_q = [Fraction(i + 2) for i in range(len(deltas))]
        g_mean_q = sum(g_act_q) / Fraction(len(deltas))
        for i, gq in enumerate(g_act_q):
            assert abs(float(x.grad[0, i + 1].item()) - float(gq - g_mean_q)) <= 1e-12

        # Extreme 1e307 scale stays overflow-free; constant [1e16,1e16,1e16] locks closed CX-B5-2
        x_const = torch.tensor([[1e16, 1e16, 1e16]], dtype=torch.float64, requires_grad=True)
        m3 = torch.ones((1, 3), dtype=torch.bool)
        u_c, e_c = sdm._anchored_demean_scaled_fp64(
            x_const, m3, torch.tensor([[3.0]], dtype=torch.float64), has_act
        )
        (
            torch.ldexp(u_c, e_c) * torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
        ).sum().backward()
        assert x_const.grad is not None
        assert torch.allclose(
            x_const.grad, torch.tensor([[-1.0, 0.0, 1.0]], dtype=torch.float64), atol=1e-12
        )

        x_huge = torch.tensor([[1e307, 1.5e307, 0.5e307]], dtype=torch.float64)
        u_h, e_h = sdm._anchored_demean_scaled_fp64(
            x_huge, m3, torch.tensor([[3.0]], dtype=torch.float64), has_act
        )
        assert bool(torch.isfinite(torch.ldexp(u_h, e_h)).all().item())


# ===========================================================================
# PILLAR 3: Tier B6 Phase 2 Inside Real F1–F5 Models
# ===========================================================================


class TestPillar3TierB6Phase2:
    """Properties for QK-Norm, FM-8 zero-sync Gaussian rank, T27, F2 SO(2), Single-Zero."""

    @FAST_SETTINGS
    @given(
        scale_exp=st.integers(min_value=-150, max_value=150),
        seed=st.integers(min_value=1, max_value=5000),
    )
    def test_prop_09_b6_qknorm_fp64_safe_rmsnorm_scale_and_grad_exactness(
        self,
        scale_exp: int,
        seed: int,
    ) -> None:
        """fp64_safe_rmsnorm stays finite across 1e-150..1e150 with exact radial-eps VJP."""
        rng = np.random.Generator(np.random.PCG64(seed))
        base = torch.tensor(rng.normal(0.0, 1.0, size=(2, 8)), dtype=torch.float64)
        base[:, 0] = 1.0  # guarantee non-zero norm
        sc = 10.0**scale_exp
        x = (base * sc).clone().requires_grad_(True)
        w = torch.ones(8, dtype=torch.float64)
        y = idc.fp64_safe_rmsnorm(x, w, eps=1e-6)
        assert bool(torch.isfinite(y).all().item())
        rms_y = torch.sqrt((y * y).mean(dim=-1))
        assert bool((rms_y <= 1.0 + 1e-12).all().item())
        (y * torch.arange(1, 9, dtype=torch.float64)).sum().backward()
        assert x.grad is not None and bool(torch.isfinite(x.grad).all().item())

        # Exact radial-epsilon derivative on 1D x=1e10, w=1e30, eps=1.0 (zero cancellation!)
        xr = torch.tensor([1e10], dtype=torch.float64, requires_grad=True)
        wr = torch.tensor([1e30], dtype=torch.float64)
        yr = idc.fp64_safe_rmsnorm(xr, wr, eps=1.0)
        gr = float(torch.autograd.grad(yr, xr)[0].item())
        assert math.isclose(gr, 1.0, rel_tol=1e-12)

        # TitansMAC QK-Norm attention finite under 18-sigma tail shock
        mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True, dtype=torch.float32)
        packed = torch.tensor(rng.normal(0.0, 1.0, size=(1, 4, 8)), dtype=torch.float32)
        packed[0, 2, :] = 1e6  # huge tail shock
        cmask = torch.triu(torch.ones((4, 4), dtype=torch.bool), diagonal=1)
        out = idc.titans_mac_qknorm_attention(packed, mha, heads=2, attn_mask=cmask)
        assert out.dtype == torch.float32 and bool(torch.isfinite(out).all().item())

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        shock=st.sampled_from([-1e30, 1e30, float("nan"), float("inf"), float("-inf")]),
    )
    def test_prop_10_b6_fm8_zero_sync_gaussian_rank_zero_bleed_and_parity(
        self,
        seed: int,
        shock: float,
    ) -> None:
        """fm8_partitioned_gaussian_rank_features achieves literal 0.000e+00 cross-market bleed."""
        rng = np.random.Generator(np.random.PCG64(seed))
        x = torch.tensor(rng.normal(0.0, 2.0, size=(2, 6, 4)), dtype=torch.float32)
        # Inject exact tie inside US partition
        x[:, 1, 0] = x[:, 0, 0]
        pids = torch.tensor(
            [FM8_US_STOCK, FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT],
            dtype=torch.int64,
        )
        out_base = idc.fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=pids)
        x_shock = x.clone()
        x_shock[:, 3:, :] = shock
        out_shock = idc.fm8_partitioned_gaussian_rank_features(x_shock, fm8_partition_ids=pids)

        # Literal 0.000e+00 drift on US partition
        assert torch.equal(out_base[:, :3, :], out_shock[:, :3, :])
        # Exact parity with US-only single-partition call
        out_us_only = idc.fm8_partitioned_gaussian_rank_features(
            x[:, :3, :], fm8_partition_ids=pids[:3]
        )
        assert torch.equal(out_base[:, :3, :], out_us_only)
        # Singleton Crypto partition maps to 0.0; untied US columns [1:] are exact zero-sum
        assert float(out_base[:, 5, :].abs().max().item()) == 0.0
        assert float(out_base[:, :3, 1:].sum(dim=1).abs().max().item()) <= 1e-5
        # Tied column 0 assigns identical Gaussian rank to the tied pair (0, 1)
        assert torch.equal(out_base[:, 0, 0], out_base[:, 1, 0])
        # Non-vacuous check: distinct US column produces strictly non-zero ranks
        assert float(out_base[:, :3, 1].abs().max().item()) > 0.1
        # Sub-FP32 rejected fail-closed for BOTH explicit fm8_partition_ids AND None (CX-B6-1a lock)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
            idc.fm8_partitioned_gaussian_rank_features(
                x.to(dtype=torch.bfloat16), fm8_partition_ids=pids
            )
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
            idc.fm8_partitioned_gaussian_rank_features(
                x.to(dtype=torch.bfloat16), fm8_partition_ids=None
            )

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        obsolete_shock=st.floats(
            min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False
        ),
        today_bump=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_11_b6_t27_causal_chart_delta_today_bar_only(
        self,
        seed: int,
        obsolete_shock: float,
        today_bump: float,
    ) -> None:
        """T27 in Arsenal32 (v15_coupling_enabled=True) reads [-8:] - [-16:-8] & ignores [0:-16]."""
        rng = np.random.Generator(np.random.PCG64(seed))
        n_assets, d_hid, ch_dim = 4, 16, 64
        bank = mta.VectorizedMarketSignalBank32(hidden_dim=d_hid, market="US")
        hc = torch.tensor(rng.normal(0.0, 0.5, size=(n_assets, d_hid)), dtype=torch.float32)
        charts = torch.tensor(rng.normal(0.0, 0.5, size=(n_assets, ch_dim)), dtype=torch.float32)
        mm = torch.ones((n_assets, 5), dtype=torch.float32)
        mm[3, 4] = 0.0  # missing chart mask on asset 3

        s_base = bank(hc, batch={"charts": charts, "modality_mask": mm}, v15_coupling_enabled=True)
        # Mutate obsolete prefix [0 : ch_dim - 16] -> literal 0.000e+00 drift on T27 (idx 26)
        charts_obs = charts.clone()
        charts_obs[:, : ch_dim - 16] = obsolete_shock
        s_obs = bank(
            hc, batch={"charts": charts_obs, "modality_mask": mm}, v15_coupling_enabled=True
        )
        assert float((s_base[:, 26] - s_obs[:, 26]).abs().max().item()) == 0.0

        # Mutate today's bar [-8:] on asset 0 ONLY (SignalBank32 cross-sectionally z-scores rows)
        charts_today = charts.clone()
        charts_today[0, -8:] += today_bump + 2.0
        s_today = bank(
            hc, batch={"charts": charts_today, "modality_mask": mm}, v15_coupling_enabled=True
        )
        assert float((s_today[0, 26] - s_base[0, 26]).item()) > 0.05
        # Mutating missing-chart asset 3 [-8:] MUST have literal 0.000e+00 effect on ALL assets!
        charts_masked = charts.clone()
        charts_masked[3, -8:] += 1000.0
        s_masked = bank(
            hc, batch={"charts": charts_masked, "modality_mask": mm}, v15_coupling_enabled=True
        )
        assert torch.equal(s_base[:, 26], s_masked[:, 26])

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        scale_exp=st.integers(min_value=-120, max_value=120),
        n_pairs=st.integers(min_value=1, max_value=6),
    )
    def test_prop_12_b6_f2_so2_pairwise_orthogonality_and_norm_preservation(
        self,
        seed: int,
        scale_exp: int,
        n_pairs: int,
    ) -> None:
        """F2 pairwise SO(2) retraction preserves ||z_k||_2 and induces orthogonal det=+1 Q_k."""
        rng = np.random.Generator(np.random.PCG64(seed))
        sc = 10.0**scale_exp
        h_raw = rng.normal(0.0, 1.0, size=(2, n_pairs * 2))
        # Guarantee each (re, im) pair is strictly non-zero
        for b in range(2):
            for k in range(n_pairs):
                if math.hypot(h_raw[b, 2 * k], h_raw[b, 2 * k + 1]) < 0.2:
                    h_raw[b, 2 * k] = 1.0
        h = torch.tensor(h_raw * sc, dtype=torch.float64, requires_grad=True)
        d_raw = rng.normal(0.0, 0.3, size=(2, n_pairs * 2))
        # Guarantee strictly non-zero transverse tangent component on pair (0, 0) (kills identity)
        d_raw[0, 0] = -0.35 * h_raw[0, 1]
        d_raw[0, 1] = 0.35 * h_raw[0, 0]
        delta = torch.tensor(d_raw * sc, dtype=torch.float64, requires_grad=True)
        y = idc.pairwise_phase_sphere_retract_fp64(h, delta)
        assert bool(torch.isfinite(y).all().item())

        hp = h.detach().reshape(2, n_pairs, 2)
        dp = delta.detach().reshape(2, n_pairs, 2)
        yp = y.detach().reshape(2, n_pairs, 2)
        # Measure pairwise norms in scaled coordinates (overflow-free across 1e-120..1e120)
        hp_s = hp / sc
        dp_s = dp / sc
        yp_s = yp / sc
        r_in = torch.linalg.norm(hp_s, dim=-1)
        r_out = torch.linalg.norm(yp_s, dim=-1)
        rel_err = ((r_out - r_in).abs() / r_in).max().item()
        assert rel_err <= 1e-13

        # Independent closed-form tangent-sphere retraction oracle:
        # d_tan = d - (d . u_in) u_in; y_ref = r_in * (h + d_tan) / ||h + d_tan||
        u_in = hp_s / r_in.unsqueeze(-1)
        d_tan = dp_s - (dp_s * u_in).sum(dim=-1, keepdim=True) * u_in
        y_tan = hp_s + d_tan
        y_ref_s = r_in.unsqueeze(-1) * (y_tan / torch.linalg.norm(y_tan, dim=-1, keepdim=True))
        oracle_rel = (torch.linalg.norm(yp_s - y_ref_s, dim=-1) / r_in).max().item()
        assert oracle_rel <= 1e-13
        # Positive control: pair (0, 0) undergoes genuine non-zero rotation (kills identity stub S3)
        rot_00 = float((torch.linalg.norm(yp_s[0, 0] - hp_s[0, 0]) / r_in[0, 0]).item())
        assert rot_00 > 0.25

        # Verify induced 2x2 SO(2) rotation matrix Q_k mapping u_in -> u_out
        u_out = yp_s / r_out.unsqueeze(-1)
        cos_t = (u_in * u_out).sum(dim=-1)
        sin_t = u_in[..., 0] * u_out[..., 1] - u_in[..., 1] * u_out[..., 0]
        eye2 = torch.eye(2, dtype=torch.float64)
        for b in range(2):
            for k in range(n_pairs):
                c_v, s_v = float(cos_t[b, k].item()), float(sin_t[b, k].item())
                q_mat = torch.tensor([[c_v, -s_v], [s_v, c_v]], dtype=torch.float64)
                assert float(torch.linalg.norm(q_mat.T @ q_mat - eye2, ord="fro").item()) <= 1e-12
                assert abs(float(torch.linalg.det(q_mat).item()) - 1.0) <= 1e-12
                assert float(torch.linalg.norm(q_mat @ u_in[b, k] - u_out[b, k]).item()) <= 1e-12

        # Non-radial tangent linear cotangent (||y||^2 is radially constant wrt delta => 0 grad!)
        cot_pairs = torch.stack([-u_out[..., 1], u_out[..., 0]], dim=-1)
        cot = (cot_pairs + 0.5 * u_out).reshape(2, n_pairs * 2)
        ((y / sc) * cot).sum().backward()
        assert h.grad is not None and bool(torch.isfinite(h.grad).all().item())
        assert delta.grad is not None and bool(torch.isfinite(delta.grad).all().item())
        assert float((h.grad * sc).abs().max().item()) > 0.1
        assert float((delta.grad * sc).abs().max().item()) > 0.1

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        grad_scale=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_13_b6_disabled_zero_drift_single_zero_and_agc_exempt(
        self,
        seed: int,
        grad_scale: float,
    ) -> None:
        """enabled=False => 0.000e+00; Single-Zero W_out=0 gives step-0 delta=0 & live AGC grad."""
        rng = np.random.Generator(np.random.PCG64(seed))
        cfg_on = ftia.FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=4, enabled=True)
        cfg_off = ftia.FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=4, enabled=False)
        br_on = ftia.FactorConditionedProjectionBridge(cfg_on)
        br_off = ftia.FactorConditionedProjectionBridge(cfg_off)

        h = torch.tensor(rng.normal(0.0, 1.0, size=(2, 3, 8)), dtype=torch.float32)
        f = torch.tensor(rng.normal(0.0, 1.0, size=(2, 3, 4)), dtype=torch.float32)
        # Guarantee non-zero factor signal
        f[:, :, 0] += 1.0

        # 1. Step-0 Single-Zero W_out=0: exact 0.0 output delta + live non-zero w_out.grad!
        y0 = idc.apply_v15_optional_factor_bridge(h, br_on, f)
        assert torch.equal(y0, h)
        cot = (
            torch.tensor(rng.normal(0.0, grad_scale, size=tuple(h.shape)), dtype=torch.float32)
            + 0.25 * grad_scale
        )
        (y0 * cot).sum().backward()
        w_out_params = [
            p for n, p in br_on.named_parameters() if "w_out" in n and p.grad is not None
        ]
        assert len(w_out_params) >= 1
        assert max(float(p.grad.abs().max().item()) for p in w_out_params) > 1e-6

        # 2. v15_adaptive_gradient_clip_ preserves Step-0 W_out=0 row gradients uncrushed!
        grad_before = [p.grad.detach().clone() for p in w_out_params]
        dlt.v15_adaptive_gradient_clip_(
            br_on, agc_mode="all", clip_factor=1e-4, eps=1e-4, exempt_single_zero_rows=True
        )
        for p, gb in zip(w_out_params, grad_before, strict=True):
            assert p.grad is not None and torch.equal(p.grad, gb)

        # 3. Activate W_out on BOTH copies: enabled=True changes output, enabled=False => 0.000e+00!
        for n, p in br_on.named_parameters():
            if "w_out" in n:
                _activate_weight(p, seed=seed)
        for n, p in br_off.named_parameters():
            if "w_out" in n:
                _activate_weight(p, seed=seed)
        y_active = idc.apply_v15_optional_factor_bridge(h, br_on, f)
        assert float((y_active - h).abs().max().item()) > 1e-4
        y_disabled = idc.apply_v15_optional_factor_bridge(h, br_off, f)
        assert torch.equal(y_disabled, h)


# ===========================================================================
# PILLAR 4: Commit 3A C++20 SoA Vectorized Rollout Bridge
# ===========================================================================


class TestPillar4Commit3ASoARollout:
    """Properties for C++20 WorldStepperV3SoA causality, FM-8, OpenMP determinism & security."""

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        open_shock_mult=st.floats(
            min_value=1.25, max_value=3.0, allow_nan=False, allow_infinity=False
        ),
    )
    def test_prop_14_c3a_soa_open_px_lookahead_invariance_0bit_sha(
        self,
        seed: int,
        open_shock_mult: float,
    ) -> None:
        """Future open_px/close_px shocks beyond t_cut leave prefix outputs 0-bit identical."""
        bridge = _get_soa_bridge()
        rng = np.random.Generator(np.random.PCG64(seed))
        t_full, t_cut, n_cnt = 5, 3, 2
        assets = _make_us_assets(n_cnt)
        cfg = _make_soa_stepper_cfg(seed)
        dec_ts = np.array([BASE_MODE_A_TS_NS + t * NS_PER_DAY for t in range(t_full)], np.int64)
        open_ts = dec_ts + 60_000_000_000
        close_ts = open_ts + 6 * NS_PER_HOUR
        base_px = np.array([[50.0, 80.0]], dtype=np.float64)
        cl = base_px * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_full, n_cnt)), axis=0))
        prev = np.vstack([base_px, cl[:-1]])
        op = prev * (1.0 + rng.normal(0.0, 0.002, size=(t_full, n_cnt)))
        tw = np.tile(np.array([[0.25, -0.20]], dtype=np.float64), (1, t_full, 1))

        def _run(op_arr: np.ndarray, cl_arr: np.ndarray, steps: int) -> rsb.SoARolloutResult:
            st_soa = rsb.WorldStepperV3SoA(
                assets,
                initial_cash_femto=1_000_000 * (10**15),
                n_worlds=1,
                config=cfg,
                data_mode=DataMode.MODE_A_PRE2024,
                enforce_fm8_single_market=True,
                bridge=bridge,
            )
            return st_soa.rollout_soa(
                decision_ts_ns=dec_ts[:steps],
                open_ts_ns=open_ts[:steps],
                close_ts_ns=close_ts[:steps],
                prev_close_px_i64=np.rint(prev[:steps] * PRICE_TICK_SCALE).astype(np.int64),
                open_px_i64=np.rint(op_arr[:steps] * PRICE_TICK_SCALE).astype(np.int64),
                close_px_i64=np.rint(cl_arr[:steps] * PRICE_TICK_SCALE).astype(np.int64),
                adv_micro=np.full((steps, n_cnt), 2_000_000 * QTY_MICRO_SCALE, np.int64),
                sigma_q32=np.full((steps, n_cnt), Q32_ONE // 50, np.int64),
                bar_tradability_bits=np.full((steps, n_cnt), TRAD_BITS_DEFAULT_OPEN, np.uint32),
                target_weights=tw[:, :steps, :],
                omp_num_threads=1,
                compute_sha256=True,
                record_trades=True,
            )

        res_base = _run(op, cl, t_full)
        op_fut = op.copy()
        op_fut[t_cut:] *= open_shock_mult
        cl_fut = cl.copy()
        cl_fut[t_cut:] *= open_shock_mult
        res_fut = _run(op_fut, cl_fut, t_full)

        # Exact 0-bit equality on prefix steps 0..t_cut-1!
        assert np.array_equal(res_base.out_nav[:, :t_cut], res_fut.out_nav[:, :t_cut])
        assert np.array_equal(res_base.out_cash[:, :t_cut], res_fut.out_cash[:, :t_cut])
        assert np.array_equal(res_base.out_positions[:, :t_cut], res_fut.out_positions[:, :t_cut])
        assert np.array_equal(
            res_base.out_exec_qty_micro[:, :t_cut], res_fut.out_exec_qty_micro[:, :t_cut]
        )
        # Non-vacuous check: trades executed & full-horizon SHA changed under future shock!
        assert int(np.abs(res_base.out_exec_qty_micro[:, :t_cut]).max()) > 0
        assert res_base.trajectory_sha256_hex(0) != res_fut.trajectory_sha256_hex(0)

        # Prefix-only rollout matches full rollout prefix bit-for-bit
        res_pref = _run(op, cl, t_cut)
        assert np.array_equal(res_base.out_nav[:, :t_cut], res_pref.out_nav)

        # Same-step target-weight sizing uses prev_close, NOT open_px (zero open_px lookahead!)
        op_s0 = op.copy()
        op_s0[0] *= open_shock_mult
        res_s0 = _run(op_s0, cl, 1)
        res_s0_ref = _run(op, cl, 1)
        assert np.array_equal(res_s0.out_exec_qty_micro[:, 0], res_s0_ref.out_exec_qty_micro[:, 0])

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        other_mkt=st.sampled_from([V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7]),
        world1_mult=st.floats(min_value=0.3, max_value=3.5, allow_nan=False, allow_infinity=False),
    )
    def test_prop_15_c3a_soa_fm8_single_market_isolation_and_rejection(
        self,
        seed: int,
        other_mkt: int,
        world1_mult: float,
    ) -> None:
        """enforce_fm8_single_market rejects mixed baskets; parallel worlds have 0-bit isolation."""
        bridge = _get_soa_bridge()
        mixed_assets = _make_us_assets(1, market_id=V15_MARKET_US_EQ) + _make_us_assets(
            1, market_id=other_mkt
        )
        with pytest.raises(ValueError, match=r"FM-8 single-market violation"):
            rsb.WorldStepperV3SoA(
                mixed_assets,
                initial_cash_femto=1_000_000 * (10**15),
                n_worlds=1,
                config=_make_soa_stepper_cfg(seed),
                enforce_fm8_single_market=True,
                bridge=bridge,
            )

        # 2 worlds: perturb world 1 target weights dramatically -> world 0 SHA is 0-bit invariant
        t_cnt, n_cnt = 3, 2
        assets = _make_us_assets(n_cnt)
        dec_ts = np.array([BASE_MODE_A_TS_NS + t * NS_PER_DAY for t in range(t_cnt)], np.int64)
        px = np.full((t_cnt, n_cnt), 60 * PRICE_TICK_SCALE, np.int64)
        tw_a = np.array(
            [
                [[0.2, -0.15]] * t_cnt,
                [[0.1, 0.1]] * t_cnt,
            ],
            dtype=np.float64,
        )
        tw_b = tw_a.copy()
        tw_b[1] = np.clip(tw_b[1] * (-world1_mult), -0.45, 0.45)

        def _run_pair(tw: np.ndarray) -> rsb.SoARolloutResult:
            soa = rsb.WorldStepperV3SoA(
                assets,
                initial_cash_femto=1_000_000 * (10**15),
                n_worlds=2,
                config=_make_soa_stepper_cfg(seed),
                enforce_fm8_single_market=True,
                bridge=bridge,
            )
            return soa.rollout_soa(
                decision_ts_ns=dec_ts,
                open_ts_ns=dec_ts + 60_000_000_000,
                close_ts_ns=dec_ts + 6 * NS_PER_HOUR,
                prev_close_px_i64=px,
                open_px_i64=px + 100_000_000,
                close_px_i64=px + 200_000_000,
                adv_micro=np.full((t_cnt, n_cnt), 2_000_000 * QTY_MICRO_SCALE, np.int64),
                sigma_q32=np.full((t_cnt, n_cnt), Q32_ONE // 50, np.int64),
                target_weights=tw,
                omp_num_threads=1,
                compute_sha256=True,
            )

        ra, rb = _run_pair(tw_a), _run_pair(tw_b)
        assert ra.trajectory_sha256_hex(0) == rb.trajectory_sha256_hex(0)
        assert np.array_equal(ra.out_nav[0], rb.out_nav[0])
        assert ra.trajectory_sha256_hex(1) != rb.trajectory_sha256_hex(1)

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        n_worlds=st.integers(min_value=2, max_value=6),
        n_steps=st.integers(min_value=2, max_value=4),
    )
    def test_prop_16_c3a_soa_openmp_1_vs_4_threads_0bit_determinism(
        self,
        seed: int,
        n_worlds: int,
        n_steps: int,
    ) -> None:
        """OpenMP 1 vs 4 threads produces exact 0-bit identical NAV, cash, positions & SHA-256."""
        bridge = _get_soa_bridge()
        rng = np.random.Generator(np.random.PCG64(seed))
        n_cnt = 3
        assets = _make_us_assets(n_cnt)
        dec_ts = np.array([BASE_MODE_A_TS_NS + t * NS_PER_DAY for t in range(n_steps)], np.int64)
        base = np.array([[45.0, 70.0, 110.0]])
        cl = base * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(n_steps, n_cnt)), axis=0))
        prev = np.vstack([base, cl[:-1]])
        op = prev * (1.0 + rng.normal(0.0, 0.003, size=(n_steps, n_cnt)))
        tw = rng.uniform(-0.25, 0.25, size=(n_worlds, n_steps, n_cnt))

        def _run_thr(n_thr: int) -> rsb.SoARolloutResult:
            soa = rsb.WorldStepperV3SoA(
                assets,
                initial_cash_femto=1_000_000 * (10**15),
                n_worlds=n_worlds,
                config=[_make_soa_stepper_cfg(seed + w) for w in range(n_worlds)],
                enforce_fm8_single_market=True,
                bridge=bridge,
            )
            return soa.rollout_soa(
                decision_ts_ns=dec_ts,
                open_ts_ns=dec_ts + 60_000_000_000,
                close_ts_ns=dec_ts + 6 * NS_PER_HOUR,
                prev_close_px_i64=np.rint(prev * PRICE_TICK_SCALE).astype(np.int64),
                open_px_i64=np.rint(op * PRICE_TICK_SCALE).astype(np.int64),
                close_px_i64=np.rint(cl * PRICE_TICK_SCALE).astype(np.int64),
                adv_micro=np.full((n_steps, n_cnt), 2_000_000 * QTY_MICRO_SCALE, np.int64),
                sigma_q32=np.full((n_steps, n_cnt), Q32_ONE // 50, np.int64),
                target_weights=tw,
                omp_num_threads=n_thr,
                compute_sha256=True,
            )

        r1, r4 = _run_thr(1), _run_thr(4)
        assert np.array_equal(r1.out_nav, r4.out_nav)
        assert np.array_equal(r1.out_cash, r4.out_cash)
        assert np.array_equal(r1.out_positions, r4.out_positions)
        for w in range(n_worlds):
            assert r1.trajectory_sha256_hex(w) == r4.trajectory_sha256_hex(w)

    @FAST_SETTINGS
    @given(
        u64_bad=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
        raw_w=st.floats(min_value=-0.9, max_value=0.9, allow_nan=False, allow_infinity=False),
    )
    def test_prop_17_c3a_soa_symlink_refusal_uint64_and_zero_gross_cap(
        self,
        u64_bad: int,
        raw_w: float,
    ) -> None:
        """SoA bridge refuses symlinks, rejects uint64 wrap, & enforces gross_leverage_cap==0.0."""
        with tempfile.TemporaryDirectory() as td:
            real_dir = Path(td) / "real"
            real_dir.mkdir(mode=0o700)
            sym_dir = Path(td) / "sym"
            sym_dir.symlink_to(real_dir)
            with pytest.raises(PermissionError, match=r"Refusing symlink native build directory"):
                rsb._verify_existing_secure_dir(sym_dir)

            real_so = real_dir / "lib.so"
            real_so.write_bytes(b"\x7fELF")
            os.chmod(real_so, 0o600)
            sym_so = real_dir / "link.so"
            sym_so.symlink_to(real_so)
            with pytest.raises(PermissionError, match=r"Refusing symlink shared library"):
                rsb._verify_secure_so_file(sym_so)

        # Reject uint64 wraparound & int64 -> int32 truncation
        with pytest.raises(OverflowError, match=r"exceed int64 bounds"):
            rsb._coerce_ts_sequence_i64(np.array([u64_bad], dtype=np.uint64), "ts", 1)
        with pytest.raises(OverflowError, match=r"int32.*bounds"):
            rsb._coerce_exact_int_array(
                np.array([(1 << 32) + 17], dtype=np.int64), "p", (1,), np.int32
            )
        with pytest.raises(TypeError, match=r"strict IEEE FP32/FP64 policy"):
            rsb._validate_ieee_scalar_f64(np.float16(1.0), "cap")

        # Documented v15_rollout_soa.hpp:52 contract: gross_leverage_cap == 0.0 => UNCAPPED
        # (bounded only by max_abs_weight), whereas max_abs_weight == 0.0 => exact flat 0,
        # and positive gross_leverage_cap == 0.20 strictly scales gross down!
        bridge = _get_soa_bridge()
        assets = _make_us_assets(2)
        dec_ts = np.array([BASE_MODE_A_TS_NS, BASE_MODE_A_TS_NS + NS_PER_DAY], np.int64)
        px = np.full((2, 2), 100 * PRICE_TICK_SCALE, np.int64)

        def _run_caps(max_w: float, gross_c: float) -> rsb.SoARolloutResult:
            soa = rsb.WorldStepperV3SoA(
                assets,
                initial_cash_femto=1_000_000 * (10**15),
                n_worlds=1,
                config=_make_soa_stepper_cfg(99),
                enforce_fm8_single_market=True,
                bridge=bridge,
            )
            return soa.rollout_soa(
                decision_ts_ns=dec_ts,
                open_ts_ns=dec_ts + 60_000_000_000,
                close_ts_ns=dec_ts + 6 * NS_PER_HOUR,
                prev_close_px_i64=px,
                open_px_i64=px,
                close_px_i64=px,
                adv_micro=np.full((2, 2), 2_000_000 * QTY_MICRO_SCALE, np.int64),
                sigma_q32=np.full((2, 2), Q32_ONE // 50, np.int64),
                target_weights=np.full((1, 2, 2), raw_w, dtype=np.float64),
                max_abs_weight=max_w,
                gross_leverage_cap=gross_c,
                omp_num_threads=1,
                compute_sha256=False,
            )

        res_uncapped = _run_caps(0.5, 0.0)
        res_huge_cap = _run_caps(0.5, 100.0)
        assert np.array_equal(res_uncapped.out_positions, res_huge_cap.out_positions)
        res_flat = _run_caps(0.0, 1.0)
        assert int(np.abs(res_flat.out_positions).max()) == 0
        res_tight = _run_caps(0.5, 0.20)
        assert int(np.abs(res_tight.out_positions).sum(axis=-1).max()) <= int(
            np.abs(res_uncapped.out_positions).sum(axis=-1).max()
        )
        assert bool(np.all(np.isfinite(res_uncapped.out_nav)))


# ===========================================================================
# PILLAR 5: Commit 3C Fast FE & Targets (triton_v15_fe_and_targets.py)
# ===========================================================================


class TestPillar5Commit3CFastFETargets:
    """Properties for FP64 scalar packing, RankGauss, RevIN-Welford, QIS, and 19Q."""

    @FAST_SETTINGS
    @given(
        val=st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, width=64),
            st.sampled_from([0.0, -0.0, 5e-324, -5e-324, 1.0 + 2.0**-52, 1e307, -1e307]),
        )
    )
    def test_prop_18_c3c_f64_to_i64_bits_exact_roundtrip_no_fp32_trunc(self, val: float) -> None:
        """_f64_to_i64_bits preserves all 64 IEEE-754 binary64 bits (zero FP32 truncation)."""
        bits = tfe._f64_to_i64_bits(val)
        assert isinstance(bits, int) and -(1 << 63) <= bits <= (1 << 63) - 1
        unpacked = struct.unpack("<d", struct.pack("<q", bits))[0]
        assert struct.pack("<d", unpacked) == struct.pack("<d", val)
        # Signed zero distinctness
        assert tfe._f64_to_i64_bits(0.0) != tfe._f64_to_i64_bits(-0.0)

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        shock=st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
    )
    def test_prop_19_c3c_rank_gauss_fm8_zero_bleed_and_ref_parity(
        self,
        seed: int,
        shock: float,
    ) -> None:
        """fm8_isolated_rank_gauss_fp32 gives 0.000e+00 cross-market bleed & matches FP64 oracle."""
        rng = np.random.Generator(np.random.PCG64(seed))
        x = torch.tensor(rng.normal(0.0, 2.0, size=(7, 4)), dtype=torch.float32)
        x[1, 0] = x[0, 0]  # exact tie inside US_EQ
        pids = torch.tensor(
            [
                FM8_US_STOCK,
                FM8_US_STOCK,
                FM8_US_STOCK,
                FM8_US_STOCK,
                FM8_CN_STOCK,
                FM8_CN_STOCK,
                FM8_CRYPTO_SPOT,
            ],
            dtype=torch.int64,
        )
        era = torch.tensor([1, 1, 1, -1, 1, 1, 1], dtype=torch.int8)  # slot 3 is ERA_ABSENT (-1)
        x[3, :] = 12345.0

        y_base = tfe.fm8_isolated_rank_gauss_fp32(x, pids, era_tag=era, backend="cpu")
        x_sh = x.clone()
        x_sh[4:, :] = float(shock)
        x_sh[3, :] = float(shock) * -0.5  # mutate ERA_ABSENT row too
        y_sh = tfe.fm8_isolated_rank_gauss_fp32(x_sh, pids, era_tag=era, backend="cpu")

        # 0.000e+00 bleed on active US rows [0:3], 0.0 on ERA_ABSENT [3] & singleton [6]
        assert torch.equal(y_base[:3], y_sh[:3])
        assert float(y_base[3].abs().max().item()) == 0.0
        assert float(y_base[6].abs().max().item()) == 0.0
        assert float(y_base[:3, 1].abs().max().item()) > 0.1

        # Exact parity with FP64 reference
        y_ref = tfe.fm8_isolated_rank_gauss_fp64_reference(x, pids, era_tag=era)
        assert float((y_base.to(torch.float64) - y_ref).abs().max().item()) <= 1e-6

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        mean_shift=st.floats(
            min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False
        ),
        future_shock=st.floats(
            min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False
        ),
        window=st.integers(min_value=4, max_value=10),
    )
    def test_prop_20_c3c_revin_welford_scale_only_causal_and_zero_mu_leak(
        self,
        seed: int,
        mean_shift: float,
        future_shock: float,
        window: int,
    ) -> None:
        """RevIN-Welford is scale-only (zero +mu_w shift leak), causal (0.000e+00), & invertible."""
        rng = np.random.Generator(np.random.PCG64(seed))
        x = torch.tensor(rng.normal(mean_shift, 1.5, size=(2, 16, 3)), dtype=torch.float32)
        y_norm, scale = tfe.scale_only_causal_revin_fp32(
            x, window=window, scale_mode="welford", return_scale=True, backend="cpu"
        )
        assert y_norm.dtype == torch.float32 and scale.dtype == torch.float32
        assert bool((scale > 0.0).all().item())

        # Independent exact FP64 trailing Welford std (ddof=1) oracle (kills identity stub S12!)
        x64 = x.to(torch.float64)
        for t_idx in range(window - 1, x.shape[1]):
            win_slice = x64[:, t_idx - window + 1 : t_idx + 1, :]
            ref_std = torch.clamp(win_slice.std(dim=1, unbiased=True), min=1e-6)
            assert (
                float((scale[:, t_idx, :].to(torch.float64) - ref_std).abs().max().item()) <= 1e-4
            )
            ref_y = x64[:, t_idx, :] / ref_std
            y_tol = 2e-5 * max(float(ref_y.abs().max().item()), 1.0)
            assert (
                float((y_norm[:, t_idx, :].to(torch.float64) - ref_y).abs().max().item()) <= y_tol
            )
        # Non-trivial scale check (std ~ 1.5, not constant 1.0)
        assert float((scale[:, window - 1 :, :] - 1.0).abs().max().item()) > 0.05

        # Scale-only contract: y_norm == x / scale (NO mean subtraction or +mu_w re-addition!)
        recon = tfe.scale_only_revin_denorm_fp32(y_norm, scale, backend="cpu")
        assert float((recon - x).abs().max().item()) <= 2e-4 * max(abs(mean_shift), 1.0)
        # Adding constant mean_shift preserves Welford std scale while shifting y_norm!
        if abs(mean_shift) > 10.0:
            x0 = x - mean_shift
            y0, s0 = tfe.scale_only_causal_revin_fp32(
                x0, window=window, scale_mode="welford", return_scale=True, backend="cpu"
            )
            assert float((scale[:, 2:] - s0[:, 2:]).abs().max().item()) <= 2e-3
            # Because there is NO -mu_w subtraction, y_norm != y0 by mean_shift / scale
            assert float((y_norm[:, 2:] - y0[:, 2:]).abs().mean().item()) > 1.0

        # Exact 0.000e+00 causal prefix invariance under future shock
        t_cut = 10
        x_fut = x.clone()
        x_fut[:, t_cut:, :] = float(future_shock)
        y_fut, s_fut = tfe.scale_only_causal_revin_fp32(
            x_fut, window=window, scale_mode="welford", return_scale=True, backend="cpu"
        )
        assert torch.equal(y_norm[:, :t_cut, :], y_fut[:, :t_cut, :])
        assert torch.equal(scale[:, :t_cut, :], s_fut[:, :t_cut, :])

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        t_len=st.integers(min_value=8, max_value=18),
        n_us=st.integers(min_value=3, max_value=6),
        scale_mult=st.sampled_from([1e-6, 1.0, 1e6]),
        eig_floor=st.sampled_from([1e-6, 1e-4]),
    )
    def test_prop_21_c3c_qis_symmetry_psd_eigenvalue_bounds_and_fm8(
        self,
        seed: int,
        t_len: int,
        n_us: int,
        scale_mult: float,
        eig_floor: float,
    ) -> None:
        """QIS covariance is symmetric, PSD (>= eig_floor), unit-diag & 0.000e+00 FM-8 clean."""
        rng = np.random.Generator(np.random.PCG64(seed))
        n_cn = 2
        rets = torch.tensor(
            rng.normal(0.0, 0.02, size=(t_len, n_us + n_cn)) * scale_mult,
            dtype=torch.float64,
        )
        pids = torch.tensor([FM8_US_STOCK] * n_us + [FM8_CN_STOCK] * n_cn, dtype=torch.int64)
        cov = tfe.devolatilized_ledoit_wolf_qis_fp64(
            rets,
            fm8_partition_id=pids,
            preserve_unit_corr_diag=True,
            eig_floor=eig_floor,
            backend="cpu",
        )
        assert bool(torch.isfinite(cov).all().item())
        # Scale-invariant relative symmetry check (non-vacuous even at scale_mult=1e-6, cov~4e-16)
        cov_max = max(float(cov.abs().max().item()), 1e-300)
        assert float((cov - cov.T).abs().max().item()) <= 1e-14 * cov_max
        # Cross-partition block is literally 0.0
        assert float(cov[:n_us, n_us:].abs().max().item()) == 0.0
        assert float(cov[n_us:, :n_us].abs().max().item()) == 0.0
        # PSD on covariance block + normalized correlation matrix bounds & unit diagonal
        cov_us = cov[:n_us, :n_us]
        eigs_cov = torch.linalg.eigvalsh(cov_us)
        assert float(eigs_cov.min().item()) > 0.0
        vol_us = torch.sqrt(cov_us.diagonal())
        corr_us = cov_us / torch.outer(vol_us, vol_us)
        eigs_corr = torch.linalg.eigvalsh(corr_us)
        assert float(eigs_corr.min().item()) >= eig_floor * (1.0 - 1e-6)
        assert float(eigs_corr.max().item()) <= float(n_us) + 1e-9
        assert float((corr_us.diagonal() - 1.0).abs().max().item()) <= 1e-12
        # Exact quadratic scale equivariance against unscaled unit-scale input
        cov_unit = tfe.devolatilized_ledoit_wolf_qis_fp64(
            rets / scale_mult,
            fm8_partition_id=pids,
            preserve_unit_corr_diag=True,
            eig_floor=eig_floor,
            backend="cpu",
        )
        rel_eq = (cov_us / (scale_mult * scale_mult) - cov_unit[:n_us, :n_us]).abs().max().item()
        assert rel_eq <= 1e-12 * max(float(cov_unit[:n_us, :n_us].abs().max().item()), 1e-12)
        # Zero cross-market bleed under 1e9 shock to CN partition
        rets_sh = rets.clone()
        rets_sh[:, n_us:] *= 1e9
        cov_sh = tfe.devolatilized_ledoit_wolf_qis_fp64(
            rets_sh,
            fm8_partition_id=pids,
            preserve_unit_corr_diag=True,
            eig_floor=eig_floor,
            backend="cpu",
        )
        assert torch.equal(cov[:n_us, :n_us], cov_sh[:n_us, :n_us])

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        method=st.sampled_from(["exact_convolution", "variance_scale"]),
        mu_shift=st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False),
        f_var=st.floats(min_value=1e-4, max_value=0.04, allow_nan=False, allow_infinity=False),
    )
    def test_prop_22_c3c_19q_monotonicity_shift_equivariance_and_spread(
        self,
        seed: int,
        method: str,
        mu_shift: float,
        f_var: float,
    ) -> None:
        """19Q total reconstruction is monotone, shift-equivariant & identity at Sigma=0."""
        rng = np.random.Generator(np.random.PCG64(seed))
        inc = np.abs(rng.normal(0.005, 0.002, size=(3, 18))) + 1e-4
        q0 = rng.normal(0.0, 0.02, size=(3, 1))
        q_idio = torch.tensor(np.cumsum(np.hstack([q0, inc]), axis=-1), dtype=torch.float64)
        loadings = torch.tensor([[1.0, 0.0], [0.5, -0.5], [0.0, 1.2]], dtype=torch.float64)
        f_cov = torch.diag(torch.tensor([f_var, f_var * 0.5], dtype=torch.float64))
        f_mean_0 = torch.zeros(2, dtype=torch.float64)
        f_mean_s = torch.tensor([mu_shift, -0.5 * mu_shift], dtype=torch.float64)

        q_tot_0 = tfe.reconstruct_total_19q_from_idio_fp64(
            q_idio,
            loadings,
            f_cov,
            factor_mean=f_mean_0,
            method=method,
            backend="cpu",  # type: ignore[arg-type]
        )
        q_tot_s = tfe.reconstruct_total_19q_from_idio_fp64(
            q_idio,
            loadings,
            f_cov,
            factor_mean=f_mean_s,
            method=method,
            backend="cpu",  # type: ignore[arg-type]
        )
        assert bool(torch.isfinite(q_tot_0).all().item())
        assert bool((q_tot_0[:, 1:] >= q_tot_0[:, :-1]).all().item())
        assert bool((q_tot_s[:, 1:] >= q_tot_s[:, :-1]).all().item())

        # Exact location-shift equivariance under factor_mean: q_tot(mu) == q_tot(0) + B @ mu
        expected_shift = (loadings @ f_mean_s).unsqueeze(-1)
        assert float(((q_tot_s - q_tot_0) - expected_shift).abs().max().item()) <= 1e-11

        # Identity when factor_cov == 0 and factor_mean == 0
        q_id = tfe.reconstruct_total_19q_from_idio_fp64(
            q_idio,
            loadings,
            torch.zeros((2, 2), dtype=torch.float64),
            factor_mean=f_mean_0,
            method=method,  # type: ignore[arg-type]
            backend="cpu",
        )
        assert float((q_id - q_idio).abs().max().item()) <= 1e-12

        # Positive factor variance widens outer inter-quantile range (99% - 1%)
        span_idio = q_idio[:, -1] - q_idio[:, 0]
        span_tot = q_tot_0[:, -1] - q_tot_0[:, 0]
        assert bool((span_tot >= span_idio - 1e-11).all().item())


# ===========================================================================
# PILLAR 6: Denoised Candle Image & Visual Signal Bridge
# ===========================================================================


class TestPillar6CandleImageSignals:
    """Properties for flat-bar dust floor, 1000x/2^k scale invariance, causality & FiLM bridge."""

    @FAST_SETTINGS
    @given(
        dust=st.floats(min_value=0.0, max_value=1e-5, allow_nan=False, allow_infinity=False),
        tr_step=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
    )
    def test_prop_23_candle_flat_bar_dust_resistance_8x_med_tr(
        self,
        dust: float,
        tr_step: float,
    ) -> None:
        """span_core == max(raw_span, 8 * causal_med_tr, FLAT_BAR_LOG_SPAN_FLOOR) identically."""
        w_bars = 12
        half_r = max(dust, tr_step * 0.5)
        true_tr = 2.0 * half_r
        lp_c = torch.zeros((1, w_bars), dtype=torch.float64)
        lp_h = torch.full((1, w_bars), half_r, dtype=torch.float64)
        lp_l = torch.full((1, w_bars), -half_r, dtype=torch.float64)
        active = torch.ones((1, w_bars), dtype=torch.bool)
        has_any = torch.tensor([True], dtype=torch.bool)

        _, _, raw_span, med_tr, span_core, _, _ = cids._compute_causal_window_tr_and_span_fp64(
            lp_h, lp_l, lp_c, active, active, has_any
        )
        # Independent closed-form oracle from inputs only (kills circular med_tr=0 stub S4!)
        floor_v = float(cids.FLAT_BAR_LOG_SPAN_FLOOR)
        assert floor_v > 0.0
        assert math.isclose(float(raw_span.item()), true_tr, rel_tol=1e-14, abs_tol=1e-15)
        assert math.isclose(float(med_tr.item()), true_tr, rel_tol=1e-14, abs_tol=1e-15)
        expected = max(true_tr, 8.0 * true_tr, floor_v)
        assert math.isclose(float(span_core.item()), expected, rel_tol=1e-14, abs_tol=1e-15)
        assert float(span_core.item()) >= floor_v

        # Second branch: when raw_span > 8 * med_tr (single wide bar + 11 tight bars),
        # span_core MUST equal raw_span (not 8 * med_tr)!
        lp_h_sp = torch.full((1, w_bars), 0.001, dtype=torch.float64)
        lp_l_sp = torch.full((1, w_bars), -0.001, dtype=torch.float64)
        lp_h_sp[0, 0] = 0.025
        lp_l_sp[0, 0] = -0.025
        _, _, rs_sp, mt_sp, sc_sp, _, _ = cids._compute_causal_window_tr_and_span_fp64(
            lp_h_sp, lp_l_sp, lp_c, active, active, has_any
        )
        assert math.isclose(float(rs_sp.item()), 0.05, rel_tol=1e-14, abs_tol=1e-15)
        assert math.isclose(float(mt_sp.item()), 0.002, rel_tol=1e-14, abs_tol=1e-15)
        assert math.isclose(float(sc_sp.item()), 0.05, rel_tol=1e-14, abs_tol=1e-15)

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        pow2_k=st.integers(min_value=-8, max_value=10),
    )
    def test_prop_24_candle_multiplicative_scale_invariance_1000x_and_pow2(
        self,
        seed: int,
        pow2_k: int,
    ) -> None:
        """Candle rendering is 0.000e+00 invariant to 2^k scaling and <= 5e-4 invariant to 1000x."""
        ohlcv = _build_synthetic_ohlcv(seed=seed, batch=1, n_assets=2, t_len=16)
        ts = np.array([BASE_MODE_A_TS_NS + i * NS_PER_DAY for i in range(16)], dtype=np.int64)
        rend = cids.CausalCandlestickImageRenderer(cids.CandleImageRendererConfig())

        im_base, _ = rend.render_window(ohlcv, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024)
        # Positive controls: non-zero, non-constant & shape-sensitive (kills all-zero stub S8!)
        assert float(im_base.abs().max().item()) > 0.05
        assert float(im_base.std().item()) > 1e-3
        ohlcv_alt = ohlcv.clone()
        ohlcv_alt[:, :, -1, 1] *= 1.35  # high jump on final bar alters relative shape
        ohlcv_alt[:, :, -1, 3] *= 1.30
        im_alt, _ = rend.render_window(
            ohlcv_alt, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024
        )
        assert float((im_base - im_alt).abs().max().item()) > 0.01

        # Exact power-of-2 multiplicative invariance (zero mantissa rounding in FP32)
        ohlcv_p2 = ohlcv.clone()
        ohlcv_p2[..., :4] *= math.ldexp(1.0, pow2_k)
        im_p2, _ = rend.render_window(ohlcv_p2, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024)
        assert torch.equal(im_base, im_p2)

        # Decimal 1000x multiplicative invariance (up to FP32 input rounding before log)
        ohlcv_1k = ohlcv.clone()
        ohlcv_1k[..., :4] *= 1000.0
        im_1k, _ = rend.render_window(ohlcv_1k, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024)
        assert float((im_base - im_1k).abs().max().item()) <= 5e-4

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        gap_pct=st.floats(min_value=0.04, max_value=0.25, allow_nan=False, allow_infinity=False),
        pre_year_offset=st.integers(min_value=0, max_value=40),
    )
    def test_prop_25_candle_causal_zero_bleed_and_pre1970_gap_polarity(
        self,
        seed: int,
        gap_pct: float,
        pre_year_offset: int,
    ) -> None:
        """Denoising cascade has 0.000e+00 future bleed; pre-1970 close-only gap polarity holds."""
        t_len, t_cut = 20, 12
        ohlcv = _build_synthetic_ohlcv(seed=seed, batch=1, n_assets=2, t_len=t_len)
        ts_pre = np.array(
            [EARLIEST_VALID_TS_NS + (pre_year_offset * 365 + i) * NS_PER_DAY for i in range(t_len)],
            dtype=np.int64,
        )
        assert bool((ts_pre < 0).all())  # strictly pre-1970 negative signed UTC ns

        cas = cids.CausalDenoisingCascade(cids.CausalDenoisingConfig())
        d_base = cas.denoise(ohlcv, timestamps_ns=ts_pre, data_mode=DataMode.MODE_A_PRE2024)
        # Positive control: non-zero output & current-bar sensitivity (kills all-zero stub S7!)
        assert float(d_base.denoised_ohlcv_fp32[:, :, :t_cut, :4].abs().max().item()) > 1.0
        o_cur = ohlcv.clone()
        o_cur[:, :, t_cut - 1, :4] *= 1.5
        d_cur = cas.denoise(o_cur, timestamps_ns=ts_pre, data_mode=DataMode.MODE_A_PRE2024)
        cur_delta = float(
            (
                d_cur.denoised_ohlcv_fp32[:, :, t_cut - 1, :4]
                - d_base.denoised_ohlcv_fp32[:, :, t_cut - 1, :4]
            )
            .abs()
            .max()
            .item()
        )
        # Hampel spike filter attenuates sudden 1.5x jumps, so check strict > 0.05 (0.0 on stub S7)
        assert cur_delta > 0.05
        assert torch.equal(
            d_base.denoised_ohlcv_fp32[:, :, : t_cut - 1],
            d_cur.denoised_ohlcv_fp32[:, :, : t_cut - 1],
        )

        o_fut = ohlcv.clone()
        o_fut[:, :, t_cut:, :4] *= 250.0
        d_fut = cas.denoise(o_fut, timestamps_ns=ts_pre, data_mode=DataMode.MODE_A_PRE2024)
        assert torch.equal(
            d_base.denoised_ohlcv_fp32[:, :, :t_cut],
            d_fut.denoised_ohlcv_fp32[:, :, :t_cut],
        )

        # Pre-1970 close-only bars (ohlc_presence_i8 == -1 ERA_ABSENT): up-gap vs down-gap polarity
        oc = torch.full((1, 2, 10, 5), 100.0, dtype=torch.float32)
        oc[0, 0, 5:, :4] = 100.0 * (1.0 + gap_pct)  # asset 0: positive gap
        oc[0, 1, 5:, :4] = 100.0 * (1.0 - gap_pct)  # asset 1: negative gap
        pres = torch.ones((1, 2, 10), dtype=torch.int8)
        ohlc_abs = torch.full((1, 2, 10), -1, dtype=torch.int8)
        rend = cids.CausalCandlestickImageRenderer(cids.CandleImageRendererConfig())
        img_g, d_g = rend.render_window(
            oc,
            presence_i8=pres,
            ohlc_presence_i8=ohlc_abs,
            timestamps_ns=ts_pre[:10],
            data_mode=DataMode.MODE_A_PRE2024,
        )
        geom_g = cids.extract_denoised_candle_geometry_fp32(d_g)
        assert bool(torch.isfinite(img_g).all().item())
        assert bool(torch.isfinite(geom_g).all().item())
        # Distinct gap polarity produces distinct rendered close-only channels
        assert float((img_g[0, 0] - img_g[0, 1]).abs().max().item()) > 1e-3

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
    )
    def test_prop_26_candle_bridge_film_single_zero_and_martingale_sanity(
        self,
        seed: int,
    ) -> None:
        """Visual bridge: enabled=False=>0, Step-0 W_out=0 + live grad, FiLM vol sensitivity."""
        ohlcv_lo = _build_synthetic_ohlcv(seed=seed, batch=1, n_assets=2, t_len=16, vol=0.005)
        ohlcv_hi = _build_synthetic_ohlcv(seed=seed, batch=1, n_assets=2, t_len=16, vol=0.08)
        ts = np.array([BASE_MODE_A_TS_NS + i * NS_PER_DAY for i in range(16)], dtype=np.int64)
        cfg = cids.CandleVisualBridgeConfig(hidden_dim=8, init_seed=seed)
        br = cids.DenoisedCandleVisualSignalBridge(cfg)
        h = torch.ones((1, 2, 8), dtype=torch.float32) * 0.5

        # Step-0 Single-Zero identity & live Step-0 w_out gradient
        out0 = br(h, ohlcv_lo, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024)
        assert torch.equal(out0.hidden_out, h)
        (out0.hidden_out * torch.arange(1, 9, dtype=torch.float32)).sum().backward()
        w_grads = [
            float(p.grad.abs().max().item())
            for n, p in br.named_parameters()
            if "w_out" in n and p.grad is not None
        ]
        assert len(w_grads) >= 1 and max(w_grads) > 1e-6

        # Activate W_out: verify enabled=False => 0.000e+00 and FiLM reacts to 16x vol change!
        for n, p in br.named_parameters():
            if "w_out" in n:
                _activate_weight(p, seed=seed)
        out_off = br(
            h, ohlcv_lo, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024, enabled=False
        )
        assert torch.equal(out_off.hidden_out, h)
        out_lo = br(h, ohlcv_lo, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024)
        out_hi = br(h, ohlcv_hi, timestamps_ns=ts, data_mode=DataMode.MODE_A_PRE2024)
        assert float((out_lo.hidden_out - h).abs().max().item()) > 1e-5
        assert float((out_hi.hidden_out - out_lo.hidden_out).abs().max().item()) > 1e-5

        # Martingale zero-alpha sanity: mirrored +r / -r returns cancel in log-return
        cas = cids.CausalDenoisingCascade(cids.CausalDenoisingConfig())
        rng = np.random.Generator(np.random.PCG64(seed + 17))
        r = rng.normal(0.0, 0.01, size=(1, 1, 20))
        c_pos = 100.0 * np.exp(np.cumsum(r, axis=-1))
        c_neg = 100.0 * np.exp(np.cumsum(-r, axis=-1))

        def _mk_ohlcv(c_a: np.ndarray) -> torch.Tensor:
            vol_a = np.full_like(c_a, 1e5)
            return torch.from_numpy(
                np.stack([c_a, c_a, c_a, c_a, vol_a], axis=-1).astype(np.float32)
            )

        dp = cas.denoise(_mk_ohlcv(c_pos), data_mode=DataMode.MODE_A_PRE2024)
        dn = cas.denoise(_mk_ohlcv(c_neg), data_mode=DataMode.MODE_A_PRE2024)
        lp_diff = dp.denoised_log_close_fp32[0, 0, -1] - dp.denoised_log_close_fp32[0, 0, 0]
        ln_diff = dn.denoised_log_close_fp32[0, 0, -1] - dn.denoised_log_close_fp32[0, 0, 0]
        assert abs(float((lp_diff + ln_diff).item())) <= 1e-3


# ===========================================================================
# PILLAR 7: Tournament Rung 1–2–3 Runner (tournament_rung123_runner.py)
# ===========================================================================


class TestPillar7TournamentRung123:
    """Properties for pre-1970 clocks, strict Mode A seal, MCS outlier immunity & HMAC gate."""

    @FAST_SETTINGS
    @given(
        pre_day=st.integers(min_value=-16_071, max_value=-1),  # 1926-01-01 .. 1969-12-31
        post_offset=st.integers(min_value=0, max_value=1_000),
        u64_bad=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
    )
    def test_prop_27_rung123_pre1970_mode_a_strict_seal_and_uint64_reject(
        self,
        pre_day: int,
        post_offset: int,
        u64_bad: int,
    ) -> None:
        """Pre-1970 negative epoch days accepted; Mode A strict < 2024-01-01Z; uint64 rejected."""
        cutoff_day = (dt.date(2024, 1, 1) - dt.date(1970, 1, 1)).days
        # Pre-1970 negative day & 2023-12-31 pass Mode A
        trr._assert_mode_a_epoch_days(
            np.array([pre_day, cutoff_day - 1], dtype=np.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )
        # Strict < cutoff (2024-01-01 itself AND anything after MUST raise SealViolationError!)
        with pytest.raises(SealViolationError, match=r"MODE_A_PRE2024_SEAL_VIOLATION"):
            trr._assert_mode_a_epoch_days(
                np.array([cutoff_day + post_offset], dtype=np.int64),
                data_mode=DataMode.MODE_A_PRE2024,
            )
        # uint64 >= 2**63 wraparound fails closed
        with pytest.raises(ValueError, match=r"unsigned value.*exceeds signed int64"):
            trr._assert_mode_a_epoch_days(
                np.array([u64_bad], dtype=np.uint64),
                data_mode=DataMode.MODE_A_PRE2024,
            )

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        outlier_val=st.sampled_from([1e10, 1e11, 1e12]),
    )
    def test_prop_28_rung123_mcs_outlier_immunity_and_pairwise_tie_tol(
        self,
        seed: int,
        outlier_val: float,
    ) -> None:
        """_run_exact_mcs resists 1e12 outlier bridging & tie_tol poisoning (P2-3A closure)."""
        rng = np.random.Generator(np.random.PCG64(seed))
        x = rng.normal(0.0, 1e-4, size=60)
        x_dom = x + 0.002
        out_col = np.full(60, outlier_val, dtype=np.float64)

        inc, pvals = trr._run_exact_mcs(
            np.column_stack([x, x_dom, out_col]),
            alpha=0.05,
            block_length=4,
            replicates=60,
            seed=seed,
        )
        assert inc == {0}
        assert pvals[0] == 1.0 and pvals[1] == 0.0 and pvals[2] == 0.0

        # Independent good vs dominated series not bridged by outlier in col 0
        g_ind = rng.normal(0.0, 1e-4, size=60)
        b_ind = rng.normal(0.003, 1e-4, size=60)
        inc_i, pv_i = trr._run_exact_mcs(
            np.column_stack([out_col, g_ind, b_ind]),
            alpha=0.05,
            block_length=4,
            replicates=60,
            seed=seed,
        )
        assert 0 not in inc_i and 1 in inc_i and pv_i[2] < 0.10

        # Exact tie stays tied even with 1e12 outlier
        inc_t, pv_t = trr._run_exact_mcs(
            np.column_stack([x, x.copy(), out_col]),
            alpha=0.05,
            block_length=4,
            replicates=60,
            seed=seed,
        )
        assert inc_t == {0, 1} and pv_t[0] == 1.0 and pv_t[1] == 1.0 and pv_t[2] == 0.0

    @FAST_SETTINGS
    @given(
        bad_parallel=st.one_of(
            st.integers(min_value=3, max_value=32),
            st.integers(min_value=-4, max_value=0),
            st.booleans(),
        ),
        bad_slot=st.integers(min_value=2, max_value=16),
    )
    def test_prop_29_rung123_max_parallel_cap_2_and_immutable_snapshots(
        self,
        bad_parallel: Any,
        bad_slot: int,
    ) -> None:
        """Rung3SlotAssignment enforces slot_id in {0,1} & MappingProxyType immutability."""
        autosizer = m45.V15EffectiveInfoAutoSizer()
        eff = m45.EffectiveInfoBreakdown(
            market="US",
            raw_total_ds1_plus_ds2=100_000,
            shared_cross_dataset_duplicates=0,
            deduplicated_unique_observations=100_000,
            cross_sectional_nominal_n=500,
            cross_sectional_effective_rank=50.0,
            modality_richness_factor=1.0,
            per_horizon_n_eff={"H_O2O": 50_000.0},
            per_horizon_g_nw={"H_O2O": 2.0},
            per_horizon_overlap_len={"H_O2O": 1},
            n_eff_total=50_000.0,
            effective_info_ratio=0.5,
        )
        plan_f1 = autosizer.size_family("F1", eff, hardware="sm_121")
        caller_dict: dict[str, Any] = {"F1": plan_f1}

        slot = trr.Rung3SlotAssignment(
            slot_id=0,
            work_dir="/tmp/slot0",
            datasets=("DS1",),
            families_or_stages=("F1",),
            winning_arms=("F1_BASE",),
            seeds=(1,),
            allocated_sms=24,
            allocated_l2_mb=12,
            vram_cap_gib=42.0,
            est_peak_vram_gib=20.0,
            autosize_plans=caller_dict,
            mps_active_thread_pct=50,
            vram_fraction=0.40,
            session_store_mode="pinned_h2d",
            b9_enabled=False,
            data_mode="MODE_A_PRE2024",
        )
        # Mutating caller's dict post-init MUST NOT alter frozen snapshot (P2-3C)
        caller_dict["F1"] = None
        caller_dict["EVIL"] = "injected"
        assert "EVIL" not in slot.autosize_plans
        assert slot.autosize_plans["F1"] is plan_f1
        with pytest.raises(TypeError, match=r"mappingproxy.*does not support item assignment"):
            slot.autosize_plans["F1"] = plan_f1  # type: ignore[index]

        # Illegal slot_id >= 2 rejected fail-closed
        with pytest.raises(ValueError, match=r"slot_id must be <= 1"):
            trr.Rung3SlotAssignment(
                slot_id=bad_slot,
                work_dir="/tmp/slot_bad",
                datasets=("DS1",),
                families_or_stages=("F1",),
                winning_arms=("F1_BASE",),
                seeds=(1,),
                allocated_sms=24,
                allocated_l2_mb=12,
                vram_cap_gib=42.0,
                est_peak_vram_gib=20.0,
                autosize_plans={"F1": plan_f1},
                mps_active_thread_pct=50,
                vram_fraction=0.40,
                session_store_mode="pinned_h2d",
                b9_enabled=False,
                data_mode="MODE_A_PRE2024",
            )

        # UserApprovalGate enforces hard max_parallel_slots <= 2
        reg = _get_registry()
        verdict = _make_minimal_verdict(reg, seed=11)
        gate = trr.UserApprovalGate(signing_secret=b"v15-test-secret-key-32bytes-0001")
        with pytest.raises(
            (TypeError, trr.HardwareSchedulerViolationError),
            match=r"(HARD_MAX_PARALLEL_CAP_VIOLATION|max_parallel_slots)",
        ):
            gate.sign_approval(verdict, approved_by="ops", max_parallel_slots=bad_parallel)

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        flip_pos=st.integers(min_value=0, max_value=63),
    )
    def test_prop_30_rung123_user_approval_gate_forgery_replay_and_dsr_ledger(
        self,
        seed: int,
        flip_pos: int,
    ) -> None:
        """UserApprovalGate rejects 1-char forgery, foreign keys & replay; ledger K monotonic."""
        reg = _get_registry()
        verdict = _make_minimal_verdict(reg, seed=seed)
        gate = trr.UserApprovalGate(signing_secret=f"secret-key-{seed}-v15-strict".encode())
        rcpt = gate.sign_approval(verdict, approved_by="lead_researcher", max_parallel_slots=2)

        # Single-nibble forgery in HMAC signature MUST raise UserApprovalGateError
        sig = rcpt.approval_signature_sha256
        flipped_ch = "0" if sig[flip_pos] != "0" else "1"
        forged_sig = sig[:flip_pos] + flipped_ch + sig[flip_pos + 1 :]
        forged = replace(rcpt, approval_signature_sha256=forged_sig)
        with pytest.raises(
            trr.UserApprovalGateError, match=r"RUNG3_BLOCKED_FORGED_APPROVAL_SIGNATURE"
        ):
            gate.verify_or_raise(
                verdict, forged, expected_registry_digest=reg.registry_digest, consume_nonce=False
            )

        # Missing receipt & wrong signing key fail closed
        with pytest.raises(trr.UserApprovalGateError, match=r"RUNG3_BLOCKED_MISSING_USER_APPROVAL"):
            gate.verify_or_raise(verdict, None, expected_registry_digest=reg.registry_digest)
        other_gate = trr.UserApprovalGate(signing_secret=f"other-key-{seed}-v15".encode())
        with pytest.raises(
            trr.UserApprovalGateError, match=r"RUNG3_BLOCKED_FORGED_APPROVAL_SIGNATURE"
        ):
            other_gate.verify_or_raise(
                verdict, rcpt, expected_registry_digest=reg.registry_digest, consume_nonce=False
            )

        # Valid receipt passes ONCE, then replay raises UserApprovalGateError!
        gate.verify_or_raise(
            verdict, rcpt, expected_registry_digest=reg.registry_digest, consume_nonce=True
        )
        with pytest.raises(trr.UserApprovalGateError, match=r"RUNG3_BLOCKED_APPROVAL_NONCE_REPLAY"):
            gate.verify_or_raise(
                verdict, rcpt, expected_registry_digest=reg.registry_digest, consume_nonce=True
            )

        # TrialLedger strictly tracks non-decreasing K (DSR non-bypass)
        ledger = trr.TrialLedger(registry=reg)
        arm_ids = [spec.arm_id for spec in reg.arms[:3]]
        r_vec = np.linspace(-0.01, 0.015, 20, dtype=np.float64)
        prev_k = 0
        for aid in arm_ids:
            ledger.record_trial(
                arm_id=aid, seeds=(1,), net_returns_1x=r_vec, net_returns_2x=r_vec - 1e-4
            )
            assert ledger.logged_k == prev_k + 1
            prev_k = ledger.logged_k
        with pytest.raises(trr.TrialLedgerViolationError, match=r"DUPLICATE_TRIAL_ENTRY_FORBIDDEN"):
            ledger.record_trial(
                arm_id=arm_ids[0], seeds=(1,), net_returns_1x=r_vec, net_returns_2x=r_vec
            )
        with pytest.raises(trr.TrialLedgerViolationError, match=r"TRIAL_DELETION_FORBIDDEN"):
            ledger.remove_trial(arm_ids[0])


# ===========================================================================
# PILLAR 8: Frontier RL Self-Play & Verifiable PRM (frontier_rl_selfplay_prm.py)
# ===========================================================================


class TestPillar8FrontierRLSelfPlayPRM:
    """Properties for Ng99 telescoping, Shapley efficiency, PLR simplex & ReST^EM anti-hack."""

    @FAST_SETTINGS
    @given(
        raw_r=st.lists(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            min_size=1,
            max_size=16,
        ),
        phi_tail=st.lists(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=17,
        ),
        gamma=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_31_frontier_ng99_potential_shaping_exact_telescoping(
        self,
        raw_r: list[float],
        phi_tail: list[float],
        gamma: float,
    ) -> None:
        """Ng-Harada-Russell (1999) potential shaping telescopes within <= 1e-12 * scale."""
        h_len = len(raw_r)
        phi = [phi_tail[i % len(phi_tail)] for i in range(h_len + 1)]
        r_arr = np.array(raw_r, dtype=np.float64)
        p_arr = np.array(phi, dtype=np.float64)

        shaped, shaping, d_raw, d_shaped, resid = frl.compute_telescoping_shaping_fp64(
            r_arr, p_arr, gamma=gamma
        )
        assert shaped.shape == (h_len,) and shaping.shape == (h_len,)
        scale = max(float(np.sum(np.abs(r_arr))) + float(np.sum(np.abs(p_arr))), 1.0)
        assert resid <= 1e-12 * scale

        # Exact Fraction oracle verification on the mathematical identity
        gq = Fraction(gamma)
        rq = [Fraction(v) for v in raw_r]
        pq = [Fraction(v) for v in phi]
        disc_r_q = sum((gq**t) * rq[t] for t in range(h_len))
        disc_s_q = sum((gq**t) * (rq[t] + gq * pq[t + 1] - pq[t]) for t in range(h_len))
        assert disc_s_q - disc_r_q == (gq**h_len) * pq[h_len] - pq[0]
        assert abs(d_raw - float(disc_r_q)) <= 1e-12 * scale
        assert abs(d_shaped - float(disc_s_q)) <= 1e-12 * scale

        # Policy invariance when absorbing terminal Phi(s_H) == 0: shift depends ONLY on Phi(s_0)
        p_abs = p_arr.copy()
        p_abs[-1] = 0.0
        _, _, dr0, ds0, res0 = frl.compute_telescoping_shaping_fp64(r_arr, p_abs, gamma=gamma)
        assert res0 <= 1e-12 * scale
        assert abs((ds0 - dr0) - (-float(p_abs[0]))) <= 1e-12 * scale

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        cn_shock=st.floats(min_value=0.4, max_value=2.5, allow_nan=False, allow_infinity=False),
    )
    def test_prop_32_frontier_shapley_coalition_efficiency_and_fm8_zero_bleed(
        self,
        seed: int,
        cn_shock: float,
    ) -> None:
        """Antithetic Shapley satisfies coalition efficiency, dummy=0 & 0.000e+00 FM-8 bleed."""
        fm8_ids = (FM8_US_STOCK, FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK)
        tape = _make_frontier_tape(seed=seed, n_steps=3, fm8_ids=fm8_ids)
        w_fact = tape.w_dfl.astype(np.float64).copy()
        w_fact[:, 0] += 0.12
        w_fact[:, 1] -= 0.08
        # Leave asset 2 identical to baseline w_dfl (dummy player => exact 0.0 Shapley credit!)
        w_fact[:, 3] += 0.08

        assigner = frl.CounterfactualCreditAssigner(
            frl.CounterfactualCreditConfig(
                mode="shapley_antithetic", shapley_n_pairs=2, seed=seed, omp_num_threads=1
            )
        )
        res = assigner.assign(tape, w_fact)

        # Dummy player axiom
        assert res.marginal_net_utility[2] == 0.0
        # Exact coalition efficiency per FM-8 partition: sum(phi_i) == U(w) - U(w_dfl)
        for pid, sl in ((FM8_US_STOCK, slice(0, 3)), (FM8_CN_STOCK, slice(3, 5))):
            sum_phi = float(math.fsum(res.marginal_net_utility[sl].tolist()))
            diff_u = res.partition_factual_utility[pid] - res.partition_baseline_utility[pid]
            assert abs(sum_phi - diff_u) <= 1e-12 * max(abs(diff_u), 1.0)
            assert res.partition_efficiency_gap[pid] <= 1e-12 * max(abs(diff_u), 1.0)

        # Literal 0.000e+00 cross-market FM-8 bleed when CN weights & prices are shocked!
        close_sh = tape.close_px_i64.copy()
        close_sh[:, 3:] = np.maximum(1, np.rint(close_sh[:, 3:] * cn_shock)).astype(np.int64)
        tape_sh = replace(tape, close_px_i64=close_sh)
        w_fact_sh = w_fact.copy()
        w_fact_sh[:, 4] += 0.15
        res_sh = assigner.assign(tape_sh, w_fact_sh)
        assert np.array_equal(res.marginal_net_utility[:3], res_sh.marginal_net_utility[:3])
        assert (
            res.partition_factual_sha256[FM8_US_STOCK]
            == res_sh.partition_factual_sha256[FM8_US_STOCK]
        )

    @FAST_SETTINGS
    @given(
        regrets=st.lists(
            st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=6,
        ),
        mode=st.sampled_from(["rank", "proportional"]),
        rho=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        beta=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_33_frontier_plr_probability_simplex_and_rng_isolation(
        self,
        regrets: list[float],
        mode: str,
        rho: float,
        beta: float,
    ) -> None:
        """PLR curriculum yields exact simplex, excludes immature windows & isolates RNG."""
        m = len(regrets)
        wins = [
            frl.RegimeWindowSpec(
                f"w{i}",
                "crisis",
                BASE_MODE_A_TS_NS - (20 - i) * NS_PER_DAY,
                BASE_MODE_A_TS_NS - (15 - i) * NS_PER_DAY,
                BASE_MODE_A_TS_NS - (10 - i) * NS_PER_DAY,
            )
            for i in range(m)
        ]
        cfg = frl.PLRCurriculumConfig(
            prioritization=mode,  # type: ignore[arg-type]
            staleness_rho=rho,
            score_temperature_beta=beta,
            seed=777,
        )
        py_rng_before = random.getstate()
        np_rng_before = np.random.get_state()
        th_rng_before = torch.get_rng_state()

        plr = frl.PrioritizedRegretCurriculum(wins, config=cfg)
        for i, reg_v in enumerate(regrets):
            plr.update_score(f"w{i}", v_policy=0.0, v_ref_causal=reg_v)
            assert plr.get_regret(f"w{i}") >= 0.0

        probs = plr.sampling_probabilities()
        p_vals = list(probs.values())
        assert all(math.isfinite(p) and p >= 0.0 for p in p_vals)
        assert abs(math.fsum(p_vals) - 1.0) <= 1e-14

        # Strict PIT maturation cutoff (`label_matured_ts_ns < cutoff_ts_ns`):
        # exact equality excludes w0 (no same-ns leak); +1 ns admits strictly ["w0"]
        with pytest.raises(ValueError, match=r"No eligible matured Mode-A windows"):
            plr.sampling_probabilities(cutoff_ts_ns=wins[0].label_matured_ts_ns)
        cutoff = wins[0].label_matured_ts_ns + 1
        probs_cut = plr.sampling_probabilities(cutoff_ts_ns=cutoff)
        assert list(probs_cut.keys()) == ["w0"] and math.isclose(probs_cut["w0"], 1.0)

        # Mode A seal rejects >= 2024-01-01Z window registration
        with pytest.raises(SealViolationError, match=r"Mode A seal violation"):
            frl.RegimeWindowSpec(
                "leak", "crisis", BASE_MODE_A_TS_NS, SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS
            )

        _ = plr.sample(batch_size=2, replace=True)

        # Regression locks for closed CX-FRL-5a/5b/5c (INV-C3-38, kills S9 & S10!):
        # (5a) Extreme 1e308 - (-1e308) difference stays finite, warning-free & selects w0
        plr_ov = frl.PrioritizedRegretCurriculum(
            wins[:2],
            config=frl.PLRCurriculumConfig(
                prioritization="proportional",
                staleness_rho=0.0,
                score_temperature_beta=1.0,
                seed=777,
            ),
        )
        plr_ov.update_score("w0", v_policy=-1e308, v_ref_causal=1e308)
        plr_ov.update_score("w1", v_policy=0.0, v_ref_causal=1.0)
        assert math.isfinite(plr_ov.get_regret("w0")) and plr_ov.get_regret("w0") > 1e307
        p_ov = plr_ov.sampling_probabilities()
        assert math.isclose(p_ov["w0"], 1.0, abs_tol=1e-12) and p_ov["w1"] <= 1e-12

        # (5b) replace=False on sparse positive support (only 1 non-zero window out of >= 2)
        wins_3 = [
            frl.RegimeWindowSpec(
                f"s{i}",
                "crisis",
                BASE_MODE_A_TS_NS - (20 - i) * NS_PER_DAY,
                BASE_MODE_A_TS_NS - (15 - i) * NS_PER_DAY,
                BASE_MODE_A_TS_NS - (10 - i) * NS_PER_DAY,
            )
            for i in range(3)
        ]
        plr_sp = frl.PrioritizedRegretCurriculum(
            wins_3,
            config=frl.PLRCurriculumConfig(
                prioritization="proportional",
                staleness_rho=0.0,
                sample_unseen_first=False,
                seed=777,
            ),
        )
        plr_sp.update_score("s0", v_policy=0.0, v_ref_causal=1.0)
        plr_sp.update_score("s1", v_policy=0.0, v_ref_causal=0.0)
        plr_sp.update_score("s2", v_policy=0.0, v_ref_causal=0.0)
        sampled_sp = plr_sp.sample(batch_size=2, replace=False)
        sampled_ids = [w.window_id for w in sampled_sp]
        assert len(sampled_ids) == 2 and len(set(sampled_ids)) == 2 and "s0" in sampled_ids

        # (5c) Subnormal regrets [1e-315, 1e-305] (10^10x ratio) NOT flattened to 0.5/0.5
        plr_sub = frl.PrioritizedRegretCurriculum(
            wins[:2],
            config=frl.PLRCurriculumConfig(
                prioritization="proportional",
                staleness_rho=0.0,
                score_temperature_beta=1.0,
                sample_unseen_first=False,
                seed=777,
            ),
        )
        plr_sub.update_score("w0", v_policy=0.0, v_ref_causal=1e-315)
        plr_sub.update_score("w1", v_policy=0.0, v_ref_causal=1e-305)
        p_sub = plr_sub.sampling_probabilities()
        assert p_sub["w1"] > 0.999999 and p_sub["w0"] < 1e-8

        assert random.getstate() == py_rng_before
        assert np.array_equal(np.random.get_state()[1], np_rng_before[1])
        assert torch.equal(torch.get_rng_state(), th_rng_before)

    @HEAVY_SETTINGS
    @given(
        bad_fam=st.sampled_from(["F1", "F2", "F3", "F4", "F6", "GBDT", ""]),
        seed=st.integers(min_value=1, max_value=5000),
    )
    def test_prop_34_frontier_rest_em_anti_hack_and_f5_only_gate(
        self,
        bad_fam: str,
        seed: int,
    ) -> None:
        """Stage-4 RL is F5-only; ReST^EM e_step rejects injected gross/killswitch hacks."""
        with pytest.raises(ValueError, match=r"STAGE4_RL_F5_ONLY_VIOLATION"):
            frl.assert_stage4_rl_f5_only(bad_fam)
        frl.assert_stage4_rl_f5_only("F5")

        ks_caps = np.full(3, 0.25, dtype=np.float64)
        tape = _make_frontier_tape(
            seed=seed, n_steps=3, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), ks_caps=ks_caps
        )
        policy = frl.FrontierF5ExecutionPolicy(
            frl.FrontierF5PolicyConfig(context_dim=6, hidden_dim=16, init_seed=seed)
        )
        distiller = frl.ReSTEMVerifiableDistiller(
            policy,
            config=frl.ReSTEMConfig(
                n_candidates_k=2,
                include_policy_mean=True,
                include_smooth_pacing_candidates=False,
                seed=seed,
                omp_num_threads=1,
            ),
        )
        # Inject raw unprojected hack candidate breaching killswitch cap (gross = 1.6 >> 0.25)
        hack_cand = np.full((1, 3, 2), 0.80, dtype=np.float64)
        eres = distiller.e_step([tape], injected_candidates={0: hack_cand})
        assert eres.n_rejected_killswitch >= 1 or eres.n_rejected_hack >= 1
        for elite in eres.elites:
            gross_t = np.sum(np.abs(elite.target_weights), axis=-1)
            assert bool(np.all(gross_t <= 0.25 + 1e-6))


# ===========================================================================
# PILLAR 9: External SOTA Rivals Suite (external_sota_rivals_suite.py)
# ===========================================================================


class TestPillar9ExternalSotaRivals:
    """Properties for EXT-2..6 causality/FM-8 with NaN, Kronos quarantine & #1934 guards."""

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        decision_step=st.integers(min_value=2, max_value=4),
        shock_kind=st.sampled_from(["huge", "nan"]),
    )
    def test_prop_35_rivals_ext2_to_ext6_causality_and_fm8_zero_bleed_with_nan(
        self,
        seed: int,
        decision_step: int,
        shock_kind: str,
    ) -> None:
        """EXT-2..6 achieve literal 0.000e+00 fwd+bwd causality & FM-8 isolation under 1e6 & NaN."""
        rng = np.random.Generator(np.random.PCG64(seed))
        x = torch.tensor(rng.normal(0.0, 1.0, size=(1, 2, 6, 4)), dtype=torch.float32)
        fm8 = torch.tensor([FM8_US_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64)
        shock_val = 1e6 if shock_kind == "huge" else float("nan")

        rivals: list[tuple[str, nn.Module, dict[str, Any]]] = [
            (
                "EXT-2",
                esr.TabMRealMLPExternalRival(
                    esr.TabMRealMLPExternalConfig(
                        input_dim=4,
                        num_horizons=2,
                        d_model=8,
                        num_layers=1,
                        ensemble_size=2,
                        init_seed=seed,
                    )
                ),
                {"decision_step": decision_step},
            ),
            (
                "EXT-3",
                esr.MasterAAAI24ExternalRival(
                    esr.MasterAAAI24ExternalConfig(
                        input_dim=4,
                        num_horizons=2,
                        d_model=8,
                        t_nhead=2,
                        s_nhead=2,
                        num_layers=1,
                        init_seed=seed,
                    )
                ),
                {"fm8_partition_ids": fm8, "decision_step": decision_step},
            ),
            (
                "EXT-4",
                esr.PatchTSTExternalRival(
                    esr.PatchTSTExternalConfig(
                        input_dim=4,
                        num_horizons=2,
                        patch_len=2,
                        stride=1,
                        d_model=8,
                        n_heads=2,
                        num_layers=1,
                        init_seed=seed,
                    )
                ),
                {"decision_step": decision_step},
            ),
            (
                "EXT-5",
                esr.ITransformerExternalRival(
                    esr.ITransformerExternalConfig(
                        input_dim=4,
                        lookback=4,
                        num_horizons=2,
                        d_model=8,
                        n_heads=2,
                        num_layers=1,
                        init_seed=seed,
                    )
                ),
                {"decision_step": decision_step},
            ),
            (
                "EXT-6",
                esr.DLinearExternalRival(
                    esr.DLinearExternalConfig(
                        input_dim=4,
                        lookback=4,
                        kernel_size=3,
                        num_horizons=2,
                        d_hidden=8,
                        individual=True,
                        init_seed=seed,
                    )
                ),
                {"decision_step": decision_step},
            ),
        ]

        x_fut = x.clone()
        x_fut[:, :, decision_step + 1 :, :] = shock_val
        x_m1 = x.clone()
        x_m1[:, 1, :, :] = shock_val
        x_cur = x.clone()
        x_cur[:, 0, decision_step, :] += 2.0

        for name, mod, kw in rivals:
            mod.eval()
            ya = mod(x, **kw)
            yc = mod(x_cur, **kw)
            assert float((ya[:, 0] - yc[:, 0]).abs().max().item()) > 1e-5, f"{name} vacuous!"
            yf = mod(x_fut, **kw)
            assert torch.equal(ya[:, 0], yf[:, 0]), f"{name} future leak ({shock_kind})!"
            ym = mod(x_m1, **kw)
            assert torch.equal(ya[:, 0], ym[:, 0]), f"{name} FM-8 leak ({shock_kind})!"

            # Backward pass with BOTH future & sibling-market shocks
            xg = x.clone()
            xg[:, :, decision_step + 1 :, :] = shock_val
            xg[:, 1, :, :] = shock_val
            xg.requires_grad_(True)
            yg = mod(xg, **kw)
            yg[:, 0].sum().backward()
            assert xg.grad is not None
            assert bool(torch.isfinite(xg.grad).all().item()), f"{name} non-finite grad!"
            assert float(xg.grad[:, 0, decision_step + 1 :, :].abs().max().item()) == 0.0
            assert float(xg.grad[:, 1, :, :].abs().max().item()) == 0.0
            assert float(xg.grad[:, 0, : decision_step + 1, :].abs().max().item()) > 1e-6

        # EXT-3 MASTER MUST reject N > 1 when fm8_partition_ids is omitted
        with pytest.raises(ValueError, match=r"FM8_PARTITION_REQUIRED"):
            rivals[1][1](x, decision_step=decision_step)

    @FAST_SETTINGS
    @given(
        bad_delta=st.integers(min_value=1, max_value=365 * NS_PER_DAY),
        good_delta=st.integers(min_value=0, max_value=365 * NS_PER_DAY),
        u64_bad=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
    )
    def test_prop_36_rivals_kronos_strict_mode_b_2024_07_01_quarantine(
        self,
        bad_delta: int,
        good_delta: int,
        u64_bad: int,
    ) -> None:
        """KronosQuarantineGuard enforces strict >= 2024-07-01Z Mode-B-only quarantine."""
        guard = esr.KronosQuarantineGuard()
        clean_ts = esr.KRONOS_EARLIEST_CLEAN_TS_NS + good_delta
        dirty_ts = esr.KRONOS_EARLIEST_CLEAN_TS_NS - bad_delta

        # 1. Mode A unconditionally rejected (even with post-2024-07-01 timestamp!)
        with pytest.raises(esr.PretrainContaminationError, match=r"KRONOS_MODE_A_FORBIDDEN"):
            guard.check_timestamps(clean_ts, data_mode=DataMode.MODE_A_PRE2024)

        # 2. Any Mode B timestamp < 2024-07-01T00:00:00Z rejected (including trailing element!)
        with pytest.raises(esr.PretrainContaminationError, match=r"KRONOS_PRETRAIN_CONTAMINATION"):
            guard.check_timestamps(dirty_ts, data_mode=DataMode.MODE_B_LIVE_T0)
        with pytest.raises(esr.PretrainContaminationError, match=r"KRONOS_PRETRAIN_CONTAMINATION"):
            guard.check_timestamps(
                np.array([clean_ts, dirty_ts], dtype=np.int64), data_mode=DataMode.MODE_B_LIVE_T0
            )

        # 3. Cutoff relaxation rejected
        with pytest.raises(
            esr.PretrainContaminationError, match=r"KRONOS_CUTOFF_RELAXATION_FORBIDDEN"
        ):
            esr.KronosQuarantineGuard(earliest_clean_ts_ns=esr.KRONOS_EARLIEST_CLEAN_TS_NS - 1)

        # 4. uint64 wraparound, bool & float rejected
        for bad_obj in (
            np.array([u64_bad], dtype=np.uint64),
            torch.tensor([u64_bad], dtype=torch.uint64),
            True,
            float(clean_ts),
        ):
            with pytest.raises(TypeError, match=r"decision_ts_ns must be"):
                guard.check_timestamps(bad_obj, data_mode=DataMode.MODE_B_LIVE_T0)  # type: ignore[arg-type]

        # 5. Clean Mode B timestamp passes with deterministic SHA-256 receipt
        r1 = guard.check_timestamps(clean_ts, data_mode=DataMode.MODE_B_LIVE_T0)
        r2 = guard.check_timestamps(clean_ts, data_mode=DataMode.MODE_B_LIVE_T0)
        assert r1.sha256_digest == r2.sha256_digest and len(r1.sha256_digest) == 64

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        scale=st.sampled_from([1e-5, 1.0, 1e4, 1e20, 1e35]),
        bad_dtype=st.sampled_from([torch.float16, torch.bfloat16, torch.float64]),
    )
    def test_prop_37_rivals_monotone_19q_head_fp32_guard_and_canonical_5(
        self,
        seed: int,
        scale: float,
        bad_dtype: torch.dtype,
    ) -> None:
        """MonotoneQuantile19Head is monotone up to 1e35 & enforces strict FP32; only 5 families."""
        rng = np.random.Generator(np.random.PCG64(seed))
        head = esr.MonotoneQuantile19Head(
            d_model=4, num_horizons=2, use_spread_modulation=True, init_seed=seed
        )
        h = torch.tensor(rng.uniform(-1.0, 1.0, size=(3, 4)) * scale, dtype=torch.float32)
        ls = torch.tensor(rng.uniform(-10.0, 10.0, size=(3, 1)), dtype=torch.float32)
        q = head(h, log_scale=ls)
        assert q.dtype == torch.float32
        assert bool(torch.isfinite(q).all().item())
        assert bool((q[..., 1:] >= q[..., :-1]).all().item())

        # Strict #1934 rejection of non-FP32 input & autocast
        with pytest.raises(esr.PrecisionPolicyViolationError, match=r"#1934 precision violation"):
            head(h.to(dtype=bad_dtype))
        with pytest.raises(esr.PrecisionPolicyViolationError, match=r"active mixed-precision"):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                head(h)

        # Canonical family universe strictly F1..F5; external rivals NEVER canonical
        assert esr.CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
        reg = esr.ExternalSotaRivalRegistry()
        spec_items = reg.specs.values() if hasattr(reg.specs, "values") else reg.specs
        for meta in spec_items:
            assert meta.role == "EXTERNAL_SOTA_BENCHMARK"
            assert meta.is_canonical_family is False

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        kernel_size=st.integers(min_value=1, max_value=9),
    )
    def test_prop_38_rivals_ext6_causal_left_ma_and_scale_only_rms(
        self,
        seed: int,
        kernel_size: int,
    ) -> None:
        """CausalLeftMovingAverage matches trailing mean oracle; scale-only RMS preserves sign."""
        rng = np.random.Generator(np.random.PCG64(seed))
        t_len = 7
        # 4D (B, N, T, F) contract
        x = torch.tensor(rng.normal(2.0, 1.0, size=(1, 2, t_len, 3)), dtype=torch.float32)
        active = torch.ones((1, 2, t_len, 3), dtype=torch.bool)
        ma = esr.CausalLeftMovingAverage(kernel_size=kernel_size)
        trend, seasonal = ma(x, active)
        assert float(((trend + seasonal) - x).abs().max().item()) <= 1e-6

        # Exact left-aligned trailing mean oracle
        x64 = x.to(torch.float64)
        for t in range(t_len):
            s0 = max(0, t - kernel_size + 1)
            ref_t = x64[:, :, s0 : t + 1, :].mean(dim=2)
            assert float((trend[:, :, t, :].to(torch.float64) - ref_t).abs().max().item()) <= 1e-6

        # Future shock gives literal 0.000e+00 drift on prefix
        x_fut = x.clone()
        x_fut[:, :, 4:, :] = 1e6
        tr_fut, _ = ma(x_fut, active)
        assert torch.equal(trend[:, :, :4, :], tr_fut[:, :, :4, :])

        # causal_scale_only_rms_normalize: exact 0.000e+00 future isolation, sign & RMS oracle
        # (independent Bayesian-shrunk RMS formula kills identity stub S11!)
        rms_win = 4
        prior_v = 1e-4
        xn, sc = esr.causal_scale_only_rms_normalize(x, active, window=rms_win, prior_var=prior_v)
        xn_fut, sc_fut = esr.causal_scale_only_rms_normalize(
            x_fut, active, window=rms_win, prior_var=prior_v
        )
        assert torch.equal(xn[:, :, :4, :], xn_fut[:, :, :4, :])
        assert torch.equal(sc[:, :, :4, :], sc_fut[:, :, :4, :])
        assert bool((sc > 0.0).all().item())
        assert bool(((xn * x) >= 0.0).all().item())
        for t in range(t_len):
            s0 = max(0, t - rms_win + 1)
            win_x = x64[:, :, s0 : t + 1, :]
            cnt = float(t - s0 + 1)
            ref_s = torch.sqrt((win_x.square().sum(dim=2) + prior_v) / (cnt + 1.0))
            assert float((sc[:, :, t, :].to(torch.float64) - ref_s).abs().max().item()) <= 1e-5
            ref_xn = x64[:, :, t, :] / ref_s
            assert float((xn[:, :, t, :].to(torch.float64) - ref_xn).abs().max().item()) <= 1e-5
        assert float((sc - 1.0).abs().max().item()) > 0.1

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        outlier_val=st.sampled_from([1e10, 1e11, 1e12]),
    )
    def test_prop_46_rivals_mcs_outlier_immunity_and_pairwise_tie_tol(
        self,
        seed: int,
        outlier_val: float,
    ) -> None:
        """_run_scale_safe_mcs_fp64 resists 1e12 outlier bridging (CX-ESR-1 / INV-C3-44 lock)."""
        rng = np.random.Generator(np.random.PCG64(seed))
        g = rng.normal(0.0, 1e-4, size=80)
        b = rng.normal(0.002, 1e-4, size=80)
        out_col = np.full(80, outlier_val, dtype=np.float64)

        inc2, pv2 = esr._run_scale_safe_mcs_fp64(
            np.column_stack([g, b]), alpha=0.05, block_length=5, replicates=80, seed=seed
        )
        assert inc2 == {0} and pv2[0] == 1.0 and pv2[1] < 0.05

        # Adding strictly dominated 1e12 outlier in col 0 MUST NOT rescue col 2 (b) into MCS!
        inc3, pv3 = esr._run_scale_safe_mcs_fp64(
            np.column_stack([out_col, g, b]), alpha=0.05, block_length=5, replicates=80, seed=seed
        )
        assert inc3 == {1} and pv3[0] == 0.0 and pv3[1] == 1.0 and pv3[2] < 0.05

        # Exact identical ties stay tied even alongside extreme outlier
        inc_t, pv_t = esr._run_scale_safe_mcs_fp64(
            np.column_stack([out_col, g, g.copy()]),
            alpha=0.05,
            block_length=5,
            replicates=80,
            seed=seed,
        )
        assert inc_t == {1, 2} and pv_t[0] == 0.0 and pv_t[1] == 1.0 and pv_t[2] == 1.0


# ===========================================================================
# PILLAR 10: Posttrain SFT/RL, Triton CPU Kernels, Purifier & Observability
# ===========================================================================


class TestPillar10PosttrainTritonPurifierObservability:
    """Properties for DrGRPO/CAGrad/Cal-QL, Triton CPU kernels, FFD purifier & trace security."""

    @FAST_SETTINGS
    @given(
        g_size=st.sampled_from([3, 5, 6, 7]),
        seed=st.integers(min_value=1, max_value=5000),
        c_alpha=st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_39_posttrain_drgrpo_nonpow2_g_cagrad_and_calql_coercivity(
        self,
        g_size: int,
        seed: int,
        c_alpha: float,
    ) -> None:
        """Non-pow2 G DrGRPO is zero-sum at 1e16; CAGrad c=0 is mean; MSE Cal-QL is coercive."""
        rew = torch.tensor([[1e16 + 2.0 * i for i in range(g_size)]], dtype=torch.float64)
        adv, _, _ = pte.compute_drgrpo_group_advantages_fp64(rew)
        assert bool(torch.isfinite(adv).all().item())
        assert abs(float(adv.sum().item())) <= 1e-12

        # Exact symmetry: adv[k] == -adv[G-1-k]
        for k in range(g_size // 2):
            assert abs(float(adv[0, k].item()) + float(adv[0, g_size - 1 - k].item())) <= 1e-12

        # Analytical 2-task CAGrad: at c=0 in liu2021_mean mode returns exact average 0.5*(g1+g2)
        rng = np.random.Generator(np.random.PCG64(seed))
        g1 = torch.tensor(rng.normal(0.0, 1.0, size=8), dtype=torch.float64)
        g2 = torch.tensor(rng.normal(0.0, 1.0, size=8), dtype=torch.float64)
        cag0 = pte.solve_analytical_cagrad_2task_fp64(g1, g2, c=0.0, anchor_mode="liu2021_mean")
        g_avg = 0.5 * (g1 + g2)
        assert float((cag0.d_cagrad_fp64 - g_avg).abs().max().item()) <= 1e-12

        # Symbolic + LIVE OfflineIQLCalQLExecutionTrainer coercivity proof (kills S1 & Huber revert)
        q_sym = sp.Symbol("q", real=True)
        a_sym = sp.Float(c_alpha)
        l_q = (q_sym - sp.Integer(0)) ** 2 - sp.Rational(1, 2) * a_sym * q_sym
        assert sp.limit(l_q, q_sym, sp.oo) == sp.oo
        # Minimizer is finite q* = c_alpha / 4; at q = c_alpha + 10.0, L_Q(q) > L_Q(q*) strictly
        q_star = c_alpha / 4.0
        assert (q_star**2 - 0.5 * c_alpha * q_star) < (
            (c_alpha + 10.0) ** 2 - 0.5 * c_alpha * (c_alpha + 10.0)
        )

        # Exercise the REAL OfflineIQLCalQLExecutionTrainer critic loss across q in {1, 50, 500}
        n_tr, n_a, c_dim, n_ood = 2, 2, 4, 4
        pol = pte.F5ExecutionOverlayPolicy(
            pte.F5ExecutionOverlayConfig(context_dim=c_dim, hidden_dim=8)
        )
        trainer = pte.OfflineIQLCalQLExecutionTrainer(
            pol,
            config=pte.IQLCalQLConfig(
                cql_alpha=c_alpha,
                n_ood_samples=n_ood,
                critic_hidden_dim=8,
                lr_critic=1e-4,
                lr_value=1e-4,
                lr_policy=1e-4,
                weight_decay=0.0,
                seed=seed,
            ),
        )
        ds = pte.OfflineExecutionDataset(
            w_dfl=torch.zeros((n_tr, n_a), dtype=torch.float32),
            w_prev=torch.zeros((n_tr, n_a), dtype=torch.float32),
            context=torch.tensor(
                rng.normal(0.0, 0.25, size=(n_tr, n_a, c_dim)), dtype=torch.float32
            ),
            action_delta_w=torch.zeros((n_tr, n_a), dtype=torch.float32),
            action_latent_u=torch.zeros((n_tr, n_a), dtype=torch.float32),
            reward=torch.zeros(n_tr, dtype=torch.float32),
            next_w_dfl=torch.zeros((n_tr, n_a), dtype=torch.float32),
            next_w_prev=torch.zeros((n_tr, n_a), dtype=torch.float32),
            next_context=torch.zeros((n_tr, n_a, c_dim), dtype=torch.float32),
            done=torch.ones(n_tr, dtype=torch.float32),
            v_dfl_ref=torch.zeros(n_tr, dtype=torch.float32),
            fm8_partition_ids=torch.tensor([FM8_US_STOCK, FM8_US_STOCK], dtype=torch.int64),
            decision_ts_ns=np.array([BASE_MODE_A_TS_NS, BASE_MODE_A_TS_NS + NS_PER_DAY], np.int64),
            matured_ts_ns=np.array(
                [BASE_MODE_A_TS_NS + NS_PER_DAY, BASE_MODE_A_TS_NS + 2 * NS_PER_DAY], np.int64
            ),
            data_mode=DataMode.MODE_A_PRE2024,
            n_grid_trajectories=1,
        )
        calql_floor = -math.log(float(n_ood + 1)) - 1e-12
        td_by_bias: dict[float, float] = {}
        total_by_bias: dict[float, float] = {}
        for q_bias in (1.0, 50.0, 500.0):
            with torch.no_grad():
                for crit in (trainer.q1, trainer.q2):
                    crit.q_head.weight.zero_()
                    crit.q_head.bias.fill_(q_bias)
            rcpt = trainer.train_step(ds)
            assert math.isfinite(rcpt.critic_td_loss) and math.isfinite(rcpt.calql_penalty_loss)
            assert rcpt.calql_penalty_loss >= calql_floor
            assert rcpt.min_cal_q_minus_vdfl >= -1e-12
            td_by_bias[q_bias] = rcpt.critic_td_loss
            total_by_bias[q_bias] = rcpt.critic_td_loss + c_alpha * rcpt.calql_penalty_loss
        # Exact F.mse_loss scales 100x from q=50 to q=500 (Huber delta=0.1 would only scale ~10x!)
        assert td_by_bias[50.0] > 0.0 and td_by_bias[500.0] / td_by_bias[50.0] > 90.0
        assert total_by_bias[500.0] > 50.0 * total_by_bias[50.0] > total_by_bias[1.0]
        # Verify calibrated_q_value_fp64 enforces >= V^DFL lower bound even for negative Q
        with torch.no_grad():
            for crit in (trainer.q1, trainer.q2):
                crit.q_head.bias.fill_(-10.0)
        q_cal = trainer.calibrated_q_value_fp64(
            ds.w_dfl, ds.w_prev, ds.context, ds.action_delta_w, torch.full((n_tr,), 2.5)
        )
        assert float(q_cal.min().item()) >= 2.5 - 1e-12

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        scale=st.sampled_from([1.0, 1e6, 1e18]),
        gross_cap=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_40_triton_cpu_tssa_csssa_box_kkt_and_so2_invariants(
        self,
        seed: int,
        scale: float,
        gross_cap: float,
    ) -> None:
        """Blackwell Triton CPU kernels enforce causality, masked NaN, FM-8, KKT box & SO(2)."""
        rng = np.random.Generator(np.random.PCG64(seed))
        q = torch.tensor(rng.normal(0.0, 1.0, size=(1, 1, 5, 4)), dtype=torch.float32)
        k = torch.tensor(rng.normal(0.0, 1.0, size=(1, 1, 5, 4)), dtype=torch.float32)
        v = torch.tensor(rng.normal(0.0, 1.0, size=(1, 1, 5, 4)), dtype=torch.float32)
        vm = torch.tensor([[True, True, False, True, True]], dtype=torch.bool)
        k_nan = k.clone()
        k_nan[:, :, 2, :] = float("nan")
        v_nan = v.clone()
        v_nan[:, :, 2, :] = float("nan")
        k_nan[:, :, 4, :] = 1e4  # future shock at t=4
        v_nan[:, :, 4, :] = 1e4

        o_base = tsk.fused_causal_tssa_fp32(q, k, v, valid_mask=vm, backend="cpu")
        # K1-TSSA positive controls: non-zero output & current-bar sensitivity (kills zero stub S5a)
        assert float(o_base[:, :, [0, 1, 3], :].abs().max().item()) > 1e-4
        v_cur0 = v.clone()
        v_cur0[:, :, 0, :] += 5.0
        o_cur0 = tsk.fused_causal_tssa_fp32(q, k, v_cur0, valid_mask=vm, backend="cpu")
        assert float((o_cur0[:, :, 0, :] - o_base[:, :, 0, :]).abs().max().item()) > 1.0
        v_cur = v.clone()
        v_cur[:, :, 1, :] += 5.0
        o_cur = tsk.fused_causal_tssa_fp32(q, k, v_cur, valid_mask=vm, backend="cpu")
        assert float((o_cur[:, :, 1, :] - o_base[:, :, 1, :]).abs().max().item()) > 1e-5
        assert torch.equal(o_cur[:, :, :1, :], o_base[:, :, :1, :])

        qg = q.clone().requires_grad_(True)
        kn = k_nan.clone().requires_grad_(True)
        vn = v_nan.clone().requires_grad_(True)
        o_mut = tsk.fused_causal_tssa_fp32(
            qg, kn, vn, valid_mask=vm, backend="cpu", check_finite=False
        )
        assert torch.equal(o_base[:, :, :4, :], o_mut[:, :, :4, :])
        w_cot = torch.tensor(rng.normal(0.0, 1.0, size=(1, 1, 3, 4)), dtype=torch.float32)
        w_cot[0, 0, 1, 0] = 2.0
        (o_mut[:, :, [0, 1, 3], :] * w_cot).sum().backward()
        assert qg.grad is not None and bool(torch.isfinite(qg.grad).all().item())
        assert kn.grad is not None and bool(torch.isfinite(kn.grad).all().item())
        assert vn.grad is not None and bool(torch.isfinite(vn.grad).all().item())
        assert float(kn.grad[:, :, 2, :].abs().max().item()) == 0.0
        assert float(vn.grad[:, :, 2, :].abs().max().item()) == 0.0
        assert float(kn.grad[:, :, 4, :].abs().max().item()) == 0.0
        assert float(vn.grad[:, :, 4, :].abs().max().item()) == 0.0
        assert float(vn.grad[:, :, [0, 1, 3], :].abs().max().item()) > 1e-3

        # CSSSA literal 0.000e+00 FM-8 zero-bleed, positive control (kills S5b) & uint64 rejection
        fm8 = torch.tensor(
            [[FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT]],
            dtype=torch.int64,
        )
        oc1 = tsk.fused_fm8_csssa_fp32(q, k, v, fm8, backend="cpu")
        assert float(oc1[:, :, :2, :].abs().max().item()) > 1e-4
        v_in = v.clone()
        v_in[:, :, :2, :] += 5.0
        oc_in = tsk.fused_fm8_csssa_fp32(q, k, v_in, fm8, backend="cpu")
        assert float((oc_in[:, :, :2, :] - oc1[:, :, :2, :]).abs().max().item()) > 1.0

        k_m = k.clone()
        k_m[:, :, 2:, :] = 500.0
        v_m = v.clone()
        v_m[:, :, 2:, :] = -500.0
        oc2 = tsk.fused_fm8_csssa_fp32(q, k_m, v_m, fm8, backend="cpu")
        assert torch.equal(oc1[:, :, :2, :], oc2[:, :, :2, :])
        with pytest.raises(TypeError, match=r"fm8_id must have signed integer dtype"):
            tsk.fused_fm8_csssa_fp32(q, k, v, fm8.to(torch.uint64), backend="cpu")

        # Box-neutral KKT projection up to scale 1e18 and gross_cap in [0, 1] (kills zero stub S5c)
        z_base = rng.normal(0.0, 1.0, size=(2, 4))
        z_base[:, 0] = abs(z_base[:, 0]) + 1.0
        z_base[:, 1] = -(abs(z_base[:, 1]) + 1.0)
        z = torch.tensor(z_base * scale, dtype=torch.float32)
        lo = torch.full((2, 4), -0.5, dtype=torch.float32)
        hi = torch.full((2, 4), 0.5, dtype=torch.float32)
        w = tdk.fused_box_neutral_kkt_proj_fp32(
            z, lo, hi, market_neutral=True, gross_cap=gross_cap, backend="cpu"
        )
        assert bool(torch.isfinite(w).all().item())
        assert float(w.sum(dim=-1).abs().max().item()) <= 1e-5
        assert float(w.abs().sum(dim=-1).max().item()) <= gross_cap + 1e-5
        assert bool((w >= lo - 1e-6).all().item() and (w <= hi + 1e-6).all().item())
        if gross_cap > 1e-3:
            assert float(w.abs().sum(dim=-1).min().item()) >= gross_cap * 0.99 - 1e-5
            z_unit = torch.tensor(z_base, dtype=torch.float32)
            assert float((z_unit * w).sum(dim=-1).min().item()) > 0.5 * gross_cap
        else:
            assert float(w.abs().max().item()) <= gross_cap + 1e-6
        # Exact closed-form symmetric projection oracle on [s, -s, 0, 0] -> [g/2, -g/2, 0, 0]
        z_sym = torch.tensor([[scale, -scale, 0.0, 0.0]], dtype=torch.float32)
        w_sym = tdk.fused_box_neutral_kkt_proj_fp32(
            z_sym, lo[:1], hi[:1], market_neutral=True, gross_cap=gross_cap, backend="cpu"
        )
        expected_sym = torch.tensor(
            [[0.5 * gross_cap, -0.5 * gross_cap, 0.0, 0.0]], dtype=torch.float32
        )
        assert float((w_sym - expected_sym).abs().max().item()) <= 1e-5

        # F2 SO(2) retraction on NON-UNIT phasors with guaranteed transverse delta (kills S5d!)
        h_p = torch.tensor([[2.0, 0.0, 0.9, 1.2]], dtype=torch.float32)  # radii 2.0 and 1.5
        d_p = torch.tensor([[0.0, 0.8, -0.6, 0.45]], dtype=torch.float32)
        y_p = tgk.fused_f2_so2_retract_fp32(h_p, d_p, preserve_radius=False, backend="cpu")
        norms = torch.linalg.norm(y_p.reshape(1, 2, 2), dim=-1)
        assert float((norms - 1.0).abs().max().item()) <= 1e-6
        assert float((y_p - h_p).abs().max().item()) > 0.5
        u_in_p = h_p.reshape(1, 2, 2) / torch.tensor([[[2.0], [1.5]]], dtype=torch.float32)
        assert float((y_p.reshape(1, 2, 2) - u_in_p).abs().max().item()) > 0.2
        y_rad = tgk.fused_f2_so2_retract_fp32(h_p, d_p, preserve_radius=True, backend="cpu")
        norms_rad = torch.linalg.norm(y_rad.reshape(1, 2, 2), dim=-1)
        assert float((norms_rad - torch.tensor([[2.0, 1.5]])).abs().max().item()) <= 1e-5
        assert float((y_rad - h_p).abs().max().item()) > 0.4

    @FAST_SETTINGS
    @given(
        d_frac=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=1, max_value=5000),
        bad_code=st.sampled_from([-128, -2, 2, 3, 127]),
    )
    def test_prop_41_purifier_direct_ffd_exactness_tristate_and_fp32(
        self,
        d_frac: float,
        seed: int,
        bad_code: int,
    ) -> None:
        """Direct FFD matches Fraction binomial recurrence & has 0.000e+00 bleed under 1e300/NaN."""
        w = asp.compute_ffd_weights_exact_fp64(d_frac, thresh=1e-2, max_width=64)
        # Exact Fraction binomial recurrence: w_0 = 1, w_k = -w_{k-1} * (d - k + 1) / k
        dq = Fraction(d_frac)
        wq = Fraction(1)
        for k in range(len(w)):
            assert abs(float(w[k]) - float(wq)) <= 1e-14 * max(abs(float(wq)), 1.0)
            wq = -wq * (dq - k) / Fraction(k + 1)

        rng = np.random.Generator(np.random.PCG64(seed))
        x = rng.normal(1e-25, 1e-26, size=len(w) + 25)
        y0, vm0 = asp.causal_ffd_1d_fp64(x, w, backend="direct_exact")
        y_orc, _ = asp.causal_ffd_direct_sum_oracle_fp64(x, w)
        assert bool(vm0.any())
        assert float(np.max(np.abs(y0[vm0] - y_orc[vm0]))) <= 1e-14 * float(
            np.max(np.abs(y_orc[vm0])) + 1e-300
        )

        t_cut = len(w) + 10
        for shock in (1e300, float("nan")):
            xs = x.copy()
            xs[t_cut:] = shock
            ys, vms = asp.causal_ffd_1d_fp64(xs, w, backend="direct_exact")
            assert np.array_equal(vm0[:t_cut], vms[:t_cut])
            assert np.array_equal(y0[:t_cut][vm0[:t_cut]], ys[:t_cut][vm0[:t_cut]])

        # Lock closed CX-ASP-1a (fft_overlap_save strict_causal=True default) & CX-ASP-1b (conv1d)
        xs_big = x.copy()
        xs_big[t_cut:] = 1e300
        for bk in ("conv1d_causal", "fft_overlap_save"):
            yb0, vmb0 = asp.causal_ffd_1d_fp64(x, w, backend=bk)  # type: ignore[arg-type]
            ybs, vmbs = asp.causal_ffd_1d_fp64(xs_big, w, backend=bk)  # type: ignore[arg-type]
            assert np.array_equal(vmb0[:t_cut], vmbs[:t_cut])
            assert np.array_equal(yb0[:t_cut][vmb0[:t_cut]], ybs[:t_cut][vmb0[:t_cut]])

        # Tri-state EraTag accepts {-1, 0, +1} strictly, rejects bad_code; lock uint64 FM-8 reject
        ok_tri = asp._as_checked_tristate_i8(np.array([-1, 0, 1], dtype=np.int8), (3,), "era")
        assert ok_tri.tolist() == [-1, 0, 1]
        with pytest.raises(ValueError, match=r"illegal tri-state codes"):
            asp._as_checked_tristate_i8(np.array([bad_code], dtype=np.int8), (1,), "era")
        with pytest.raises(TypeError, match=r"#1934 pure IEEE FP32/FP64 policy"):
            asp._as_fp64_reject_reduced(np.array([1.0], dtype=np.float16), "x")
        with pytest.raises(TypeError, match=r"exact signed integer array"):
            asp.validate_fm8_buckets(np.array([FM8_US_STOCK], dtype=np.uint64), 1)

    @FAST_SETTINGS
    @given(
        bad_slot=st.one_of(
            st.integers(min_value=2, max_value=16),
            st.integers(min_value=-5, max_value=-1),
            st.booleans(),
        ),
        bad_max_p=st.one_of(
            st.integers(min_value=3, max_value=16),
            st.integers(min_value=-2, max_value=0),
            st.booleans(),
        ),
        pre_ts=st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=-NS_PER_DAY),
        post_delta=st.integers(min_value=0, max_value=365 * NS_PER_DAY),
        u64_bad=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
    )
    def test_prop_42_observability_dual_slot_seal_path_security_and_secrets(
        self,
        bad_slot: Any,
        bad_max_p: Any,
        pre_ts: int,
        post_delta: int,
        u64_bad: int,
    ) -> None:
        """Observability traces enforce max_parallel<=2, Mode A seal, paths & redaction."""
        assert vot.validate_slot_policy(0, 2) == (0, 2)
        assert vot.validate_slot_policy(1, 2) == (1, 2)
        with pytest.raises(vot.SlotPolicyError, match=r"slot_id"):
            vot.validate_slot_policy(bad_slot, 2)
        with pytest.raises(vot.SlotPolicyError, match=r"max_parallel"):
            vot.validate_slot_policy(0, bad_max_p)

        # Clock algebra: pre-1970 accepted, Mode A strict < 2024Z, uint64 & >= 2^62 rejected
        assert vot.validate_mode_timestamp_ns(pre_ts, DataMode.MODE_A_PRE2024) == pre_ts
        with pytest.raises(SealViolationError, match=r"MODE_B_LEAK"):
            vot.validate_mode_timestamp_ns(SEAL_CUTOFF_TS_NS + post_delta, DataMode.MODE_A_PRE2024)
        with pytest.raises(ValueError, match=r"out of valid signed int64 range"):
            vot.parse_utc_ts_ns(np.uint64(u64_bad))
        with pytest.raises(ValueError, match=r"outside V15 valid domain"):
            vot.validate_mode_timestamp_ns(MAX_VALID_TS_NS, DataMode.MODE_B_LIVE_T0)

        # Filesystem path traversal & null-byte security + live symlink refusal (P2-1)
        for bad_path in ("../etc/passwd", "a/../../b", "foo\x00bar"):
            with pytest.raises(
                vot.PathSecurityError, match=r"(Path traversal '\.\.'|Null byte).*rejected"
            ):
                vot.validate_safe_path(bad_path)
        with tempfile.TemporaryDirectory() as td:
            real_f = Path(td) / "trace.jsonl"
            real_f.write_text("", encoding="utf-8")
            sym_f = Path(td) / "trace_link.jsonl"
            sym_f.symlink_to(real_f)
            with pytest.raises(vot.PathSecurityError, match=r"Symlink component rejected"):
                vot.validate_safe_path(sym_f)

        # JSON float normalization: reject NaN/Inf, canonicalize -0.0 -> +0.0
        z_norm = vot._normalize_float_for_json(-0.0, nonfinite_mode="reject")
        assert z_norm == 0.0 and not math.copysign(1.0, z_norm) < 0.0
        for nf in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(
                vot.NonFiniteJsonError, match=r"Strict JSON rejected (NaN|infinite) float value"
            ):
                vot._normalize_float_for_json(nf, nonfinite_mode="reject")

        # Secret redaction scrubs sensitive values without mutating caller dict
        secret_tok = "sk-live-top-secret-999888777"
        payload = {"api_key": secret_tok, "metric_sharpe": 1.42}
        redacted = vot.redact_secrets(payload)
        assert secret_tok not in str(redacted["api_key"])
        assert redacted["metric_sharpe"] == 1.42
        assert payload["api_key"] == secret_tok

    @FAST_SETTINGS
    @given(
        u64_bad=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
        tau=st.sampled_from([1.0, 1e50, 1e200, 1e305, 5e307]),
        p_tail=st.sampled_from([0.05, 0.1, 0.25, 0.5]),
    )
    def test_prop_43_frontier_uint64_truncation_shaping_fp16_and_cvar_tau(
        self,
        u64_bad: int,
        tau: float,
        p_tail: float,
    ) -> None:
        """Frontier RL rejects uint64 wrap, int64->int32 truncation, fp16 seq & huge-tau NaN."""
        with pytest.raises(TypeError, match=r"strict signed-integer dtype"):
            frl.validate_mode_a_timestamps_i64(
                np.array([u64_bad], dtype=np.uint64), "ts", data_mode=DataMode.MODE_A_PRE2024
            )
        with pytest.raises(TypeError, match=r"strict signed-integer dtype"):
            frl.validate_mode_a_timestamps_i64(
                torch.tensor([u64_bad], dtype=torch.uint64), "ts", data_mode=DataMode.MODE_A_PRE2024
            )
        with pytest.raises(ValueError, match=r"ILLEGAL_FM8_PARTITION_ID"):
            frl.validate_fm8_partition_ids(np.array([(1 << 32) + FM8_US_STOCK], dtype=np.int64))
        with pytest.raises(TypeError, match=r"#1934 precision violation"):
            frl.compute_telescoping_shaping_fp64(
                [np.float16(1.0)], [np.float16(0.5), np.float16(0.0)]
            )
        with pytest.raises(TypeError, match=r"#1934 precision violation"):
            frl.compute_telescoping_shaping_fp64([True], [True, False])
        # Lock closed CX-FRL-1c (< 2^62 Mode B bound) & CX-FRL-3c (warning-free overflow ValueError)
        with pytest.raises(ValueError, match=r"TIMESTAMP_OUT_OF_RANGE"):
            frl.validate_mode_a_timestamps_i64(
                np.array([INT64_MAX], dtype=np.int64), "ts", data_mode=DataMode.MODE_B_LIVE_T0
            )
        with pytest.raises(ValueError, match=r"Overflow in telescoping shaping"):
            frl.compute_telescoping_shaping_fp64([1e308], [1e308, -1e308], gamma=0.99)

        # Exact closed-form smooth CVaR on constant vector: c + tau * H_b(p) / p
        hb_over_p = (-p_tail * math.log(p_tail) - (1.0 - p_tail) * math.log(1.0 - p_tail)) / p_tail
        if tau * hb_over_p < 1.5e308:
            exact = 1.0 + tau * hb_over_p
            got_np = frl.smooth_cvar_np_fp64(np.array([1.0, 1.0, 1.0]), p_tail=p_tail, tau=tau)
            got_t = float(
                frl.smooth_cvar_fp64(
                    torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64), p_tail=p_tail, tau=tau
                ).item()
            )
            assert math.isfinite(got_np) and math.isclose(got_np, exact, rel_tol=1e-12)
            assert math.isfinite(got_t) and math.isclose(got_t, exact, rel_tol=1e-12)

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        absent_val=st.floats(
            min_value=-1e20, max_value=1e20, allow_nan=False, allow_infinity=False
        ),
    )
    def test_prop_44_b6_gaussian_rank_tristate_era_absent_exclusion(
        self,
        seed: int,
        absent_val: float,
    ) -> None:
        """Gaussian rank excludes ERA_ABSENT(-1) & keeps STALE_PIT(0) LIVE (`C4-LEARN-P1-1`)."""
        from mars_titan.v15.kernels.triton_v15_fe_and_targets import fm8_isolated_rank_gauss_fp32

        rng = np.random.Generator(np.random.PCG64(seed))
        x = torch.tensor(rng.normal(0.0, 0.25, size=(5, 3)), dtype=torch.float32)
        x[0, :] = absent_val  # ERA_ABSENT (-1)
        x[1, :] = -absent_val  # STALE_PIT (0) — LIVE carried-forward state
        # Guarantee strictly distinct FRESH (+1) rows [2, 3, 4] for non-vacuous ranks (kills S6a)
        x[2, :] += 0.0
        x[3, :] += 2.0
        x[4, :] += 4.0
        pids = torch.full((5,), FM8_US_STOCK, dtype=torch.int64)
        era_mask = torch.tensor([[-1], [0], [1], [1], [1]], dtype=torch.int8).expand(5, 3)
        y = idc.fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=pids, mask=era_mask)
        # ERA_ABSENT (-1) row MUST map to exact 0.0
        assert float(y[0].abs().max().item()) == 0.0, "ERA_ABSENT (-1) row was not zeroed"
        # STALE_PIT (0) + FRESH (+1) rows [1:] are LIVE and match 3C Rank-Gauss <= 5e-6
        y_3c = fm8_isolated_rank_gauss_fp32(
            x, pids, era_tag=era_mask, plotting_alpha=0.5, clip_val=8.0, backend="cpu"
        )
        max_3c_diff = float((y - y_3c).abs().max().item())
        assert max_3c_diff <= 5e-6, (
            f"B6 vs 3C Rank-Gauss mismatch on STALE_PIT==0: max|diff|={max_3c_diff:.3e}"
        )
        assert float(y[1:].abs().max().item()) > 0.3, "Active rows produced vacuous near-zero ranks"
        y_act_only = idc.fm8_partitioned_gaussian_rank_features(x[1:], fm8_partition_ids=pids[1:])
        assert torch.equal(y[1:], y_act_only), "Active [STALE_PIT, FRESH] rows diverged from x[1:]"
        # Perturbing ERA_ABSENT (-1) row 0 gives literal 0.000e+00 bleed into live rows [1:]
        x_mut_abs = x.clone()
        x_mut_abs[0, :] = -absent_val + 999.0
        y_mut_abs = idc.fm8_partitioned_gaussian_rank_features(
            x_mut_abs, fm8_partition_ids=pids, mask=era_mask
        )
        assert torch.equal(y[1:], y_mut_abs[1:]), "ERA_ABSENT (-1) leaked into live rows"
        # Explicit include_stale_pit=False (event-only mode) excludes row 1 (STALE_PIT == 0)
        y_no_stale = idc.fm8_partitioned_gaussian_rank_features(
            x, fm8_partition_ids=pids, mask=era_mask, include_stale_pit=False
        )
        assert float(y_no_stale[1].abs().max().item()) == 0.0, (
            "include_stale_pit=False did not zero STALE_PIT (0) row"
        )
        y_fresh_only = idc.fm8_partitioned_gaussian_rank_features(x[2:], fm8_partition_ids=pids[2:])
        assert torch.equal(y_no_stale[2:], y_fresh_only), (
            "include_stale_pit=False diverged from fresh-only rows x[2:]"
        )

    @FAST_SETTINGS
    @given(
        u64_bad=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
        post_delta=st.integers(min_value=0, max_value=365 * NS_PER_DAY),
    )
    def test_prop_45_posttrain_uint64_and_mode_a_seal_rejection(
        self,
        u64_bad: int,
        post_delta: int,
    ) -> None:
        """Posttrain _validate_timestamps_i64 rejects uint64 wraparound & Mode A >= 2024Z."""
        with pytest.raises(TypeError, match=r"signed integer dtype"):
            pte._validate_timestamps_i64(
                np.array([u64_bad], dtype=np.uint64), data_mode=DataMode.MODE_A_PRE2024
            )
        with pytest.raises(TypeError, match=r"signed integer dtype"):
            pte._validate_timestamps_i64(
                torch.tensor([u64_bad], dtype=torch.uint64), data_mode=DataMode.MODE_A_PRE2024
            )
        with pytest.raises(SealViolationError, match=r"MODE_A_PRE2024 SEAL VIOLATION"):
            pte._validate_timestamps_i64(
                np.array([SEAL_CUTOFF_TS_NS + post_delta], dtype=np.int64),
                data_mode=DataMode.MODE_A_PRE2024,
            )
        # Lock closed CX-PTE-1 (np.diff int64 backwards-jump wraparound & < 2^62 upper clock bound)
        with pytest.raises(ValueError, match=r"(2\*\*62|strictly increasing|exceeds)"):
            pte._validate_timestamps_i64(
                np.array([(1 << 63) - 10, EARLIEST_VALID_TS_NS], dtype=np.int64),
                data_mode=DataMode.MODE_B_LIVE_T0,
                require_strictly_increasing=True,
            )

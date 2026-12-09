"""Deterministic Hypothesis Property Tests for W4 RL, Calibration & Selective-Conformal CEs.

Covers all assigned implicit-invariant counterexamples from `#3093` / `#3117`:
  - CE-01 (P0): Global portfolio & KillSwitch gross leverage cap across multi-market FM-8 panels
    in `_project_weights_fm8_feasible_fp64`, `DifferentiableKKTDecisionHead`, and
    `F5ExecutionOverlayPolicy` while preserving per-partition neutrality, CN_A long-only + T+1
    lock precedence, and 0.000e+00 cross-partition FM-8 isolation.
  - CE-04 (P0): Fail-closed finiteness and strict binary `{0, 1}` / `bool` validation in
    `evaluate_selective_regime`.
  - CE-08 (P1, RL half): Canonical `FM-8 = -1` PAD acceptance & `0.000e+00` NaN/Inf quarantine in
    `posttrain_sft_rl_engine` (`validate_fm8_partition_ids`, `_project_weights_fm8_feasible_fp64`,
    `DifferentiableKKTDecisionHead`, `F5ExecutionOverlayPolicy`).
  - CE-09 (P1): Live-policy CVaR dual ascent & full `[0.0, 20.0]` KKT complementary slackness in
    `DistributionalSafeIQL` and `DistributionalSafeSAC`.
  - CE-10 (P1) & CE-14 (P2):
      * `SessionLTTGate.fit`: block-level per-session indicator reliability (zero CLT inflation),
      * `brier_score` & `expected_calibration_error`: fail-closed on NaN/Inf & invalid `p`/`y`,
      * `_enforce_monotone_quantiles` & `NormalizedConformalPID.start`: exact `0.50` median
        preservation on asymmetric quantile grids via PAV + fail-closed `q_min > q_max`,
      * `ParetoConformalPostTrainingAligner`: horizon-aware `purge_sessions >= 1` CV fold purge.
  - CE-11 (P1, DFL half): Live autograd-connected `0.0` on `T=1` in
    `DecisionFocusedNetSharpeLoss.forward_window`.
  - INV-P22..INV-P25: Deterministic `@given` coverage for `VennAbersCalibrator`,
    `NormalizedConformalPID`, `SafePortfolioProjector`, and `DecisionFocusedNetSharpeLoss`.

Strict contract:
  - ZERO mocks (`unittest.mock`, `monkeypatch`), ZERO `# noqa`, ZERO `# type: ignore`.
  - `@settings(derandomize=True, database=None, deadline=None)` on every `@given`.
  - Tight literal `match=` on every `pytest.raises(...)`.
  - Strict CPU-only (`torch.cuda.is_initialized() == False`) and pure `#1934` IEEE `FP32`/`FP64`.
"""

from __future__ import annotations

import ast
import io
import pathlib
import tokenize
import warnings

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.calibration import adaptive_conformal_pid as acp
from mars_titan.calibration import pareto_conformal_alignment_v12 as pca
from mars_titan.calibration import venn_abers_ltt as val
from mars_titan.environments.cohorts import FINAL_TEST_START_US
from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss
from mars_titan.models.mmarrs.rl_frontier_sota import (
    DistributionalSafeIQL,
    DistributionalSafeSAC,
    RLParadigmConfig,
    SafePortfolioProjector,
    SafeProjectorConfig,
)
from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.v15.contracts.types import MarketId
from mars_titan.v15.rl_worlds.rollout_soa_bridge import SoARolloutResult
from mars_titan.v15.stats.selective_conformal import evaluate_selective_regime
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    LEGAL_FM8_CODES,
    DifferentiableKKTDecisionHead,
    F5ExecutionOverlayConfig,
    F5ExecutionOverlayPolicy,
    _project_weights_fm8_feasible_fp64,
    compute_verifiable_episodic_reward_fp64,
    validate_fm8_partition_ids,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST_FILE = pathlib.Path(__file__).resolve()

MODIFIED_PROD_FILES: tuple[pathlib.Path, ...] = (
    REPO_ROOT / "src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py",
    REPO_ROOT / "src/mars_titan/v15/stats/selective_conformal.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/rl_frontier_sota.py",
    REPO_ROOT / "src/mars_titan/calibration/venn_abers_ltt.py",
    REPO_ROOT / "src/mars_titan/calibration/adaptive_conformal_pid.py",
    REPO_ROOT / "src/mars_titan/calibration/pareto_conformal_alignment_v12.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/dfl_net_sharpe_loss_v12_7.py",
)

SORTED_LEGAL_FM8: tuple[int, ...] = tuple(sorted(LEGAL_FM8_CODES))
NON_CN_FM8: tuple[int, ...] = tuple(p for p in SORTED_LEGAL_FM8 if (p // 16) != int(MarketId.CN_A))
CN_FM8: tuple[int, ...] = tuple(p for p in SORTED_LEGAL_FM8 if (p // 16) == int(MarketId.CN_A))


def _enforce_ieee() -> None:
    enforce_strict_ieee_fp32_knobs()
    torch.set_default_dtype(torch.float32)


def _naive_weighted_pav(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N) weighted Pool-Adjacent-Violators oracle with tie pooling."""
    uniq, inv = np.unique(x, return_inverse=True)
    wy = np.bincount(inv, weights=w * y, minlength=len(uniq))
    ww = np.bincount(inv, weights=w, minlength=len(uniq))
    tot_y: list[float] = []
    tot_w: list[float] = []
    edges: list[float] = []
    for sy, sw, edge in zip(wy, ww, uniq, strict=True):
        tot_y.append(float(sy))
        tot_w.append(float(sw))
        edges.append(float(edge))
        while len(tot_y) > 1 and tot_y[-2] / tot_w[-2] >= tot_y[-1] / tot_w[-1]:
            tot_y[-2] += tot_y[-1]
            tot_w[-2] += tot_w[-1]
            edges[-2] = edges[-1]
            del tot_y[-1], tot_w[-1], edges[-1]
    return np.asarray(edges, dtype=np.float64), np.asarray(tot_y) / np.asarray(tot_w)


def _naive_venn_abers_oracle(
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    x_test: np.ndarray,
    w_cal: np.ndarray | None = None,
    w_test: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force O(N_test * N_cal) Inductive Venn-Abers reference oracle."""
    w = (
        np.ones(len(x_cal), dtype=np.float64)
        if w_cal is None
        else np.asarray(w_cal, dtype=np.float64)
    )
    p0 = np.empty(len(x_test), dtype=np.float64)
    p1 = np.empty(len(x_test), dtype=np.float64)
    for i, xt in enumerate(x_test):
        xx = np.append(x_cal, xt)
        ww = np.append(w, w_test)
        for label, out in ((0.0, p0), (1.0, p1)):
            yy = np.append(y_cal, label)
            edges, vals = _naive_weighted_pav(xx, yy, ww)
            pos = int(np.searchsorted(edges, xt, side="left"))
            out[i] = vals[min(pos, len(vals) - 1)]
    return p0, p1


# ---------------------------------------------------------------------------
# 1. CE-01 (P0): Global Gross Cap Across Multi-Market FM-8 Partitions
# ---------------------------------------------------------------------------


def test_ce01_exact_repro_9_partitions_emergency_killswitch_never_exceeds_cap() -> None:
    """Exact CE-01 repro: 9 FM-8 partitions under KillSwitch=0.20 satisfy ||w||_1 <= 0.20."""
    _enforce_ieee()
    fm8 = torch.tensor(
        [[17, 17, 18, 18, 22, 22, 23, 23, 35, 35, 38, 38, 39, 39, 52, 52, 53, 53]],
        dtype=torch.int64,
    )
    raw_mn = torch.tensor(
        [[1.0, -1.0] * 4 + [1.0, 1.0] * 3 + [1.0, -1.0] * 2],
        dtype=torch.float64,
    )
    for mn in (False, True):
        w, _ = _project_weights_fm8_feasible_fp64(
            raw_mn,
            fm8,
            max_abs_weight=0.50,
            eff_gross_cap=torch.tensor([0.20], dtype=torch.float64),
            market_neutral_non_cn=mn,
        )
        assert float(w.abs().sum().item()) <= 0.20 + 1e-12
        for pid in SORTED_LEGAL_FM8:
            pm = fm8 == pid
            if (pid // 16) == int(MarketId.CN_A):
                assert float(w[pm].min().item()) >= -1e-12
            elif mn:
                assert abs(float(w[pm].sum().item())) <= 1e-12


@given(
    n_parts=st.integers(min_value=1, max_value=9),
    part_perm_seed=st.integers(min_value=0, max_value=10_000),
    market_neutral_non_cn=st.booleans(),
    eff_gross_cap=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    cn_lock_scale=st.floats(min_value=0.0, max_value=0.30, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_ce01_prop_global_gross_cap_neutrality_cn_lock_idempotence_and_fm8_isolation(
    n_parts: int,
    part_perm_seed: int,
    market_neutral_non_cn: bool,
    eff_gross_cap: float,
    cn_lock_scale: float,
) -> None:
    """Global ||w||_1 <= eff_gross_cap across 1..9 FM-8 partitions with 0-bleed FM-8 isolation."""
    _enforce_ieee()
    rng = np.random.default_rng(part_perm_seed)
    chosen_pids = rng.choice(SORTED_LEGAL_FM8, size=n_parts, replace=False).tolist()
    fm8_list: list[int] = []
    for pid in chosen_pids:
        fm8_list.extend([int(pid), int(pid)])
    n_assets = len(fm8_list)
    fm8 = torch.tensor([fm8_list], dtype=torch.int64)
    raw = torch.from_numpy(rng.uniform(-2.0, 2.0, size=(1, n_assets))).to(dtype=torch.float64)
    cn_mask = (fm8 // 16) == int(MarketId.CN_A)
    locks = torch.where(
        cn_mask,
        torch.full((1, n_assets), cn_lock_scale, dtype=torch.float64),
        torch.zeros((1, n_assets), dtype=torch.float64),
    )
    max_w = 0.50
    cap_t = torch.tensor([eff_gross_cap], dtype=torch.float64)

    w_out, t1_clamped = _project_weights_fm8_feasible_fp64(
        raw,
        fm8,
        max_abs_weight=max_w,
        eff_gross_cap=cap_t,
        cn_t1_locked=locks,
        market_neutral_non_cn=market_neutral_non_cn,
    )
    # 1. Global gross cap NEVER breached (eliminates 9.0x KillSwitch bug!)
    assert torch.isfinite(w_out).all()
    assert float(w_out.abs().sum().item()) <= eff_gross_cap + 1e-12
    assert float(w_out.abs().max().item()) <= max_w + 1e-12

    # 2. Per-partition CN_A long-only & non-CN neutrality
    for pid in chosen_pids:
        pm = fm8 == int(pid)
        if (int(pid) // 16) == int(MarketId.CN_A):
            assert float(w_out[pm].min().item()) >= -1e-12
        elif market_neutral_non_cn:
            assert abs(float(w_out[pm].sum().item())) <= 1e-12

    # 3. CN_A T+1 lock priority when total_cn_lock <= eff_gross_cap, KillSwitch dominance otherwise
    total_cn_lock = float(locks[cn_mask].sum().item()) if bool(cn_mask.any()) else 0.0
    if bool(cn_mask.any()) and total_cn_lock <= eff_gross_cap - 1e-12:
        assert float((w_out[cn_mask] - locks[cn_mask]).min().item()) >= -1e-12
    if bool(cn_mask.any()) and total_cn_lock > eff_gross_cap + 1e-12:
        assert t1_clamped is True

    # 4. Exact projection idempotence P(P(w)) == P(w)
    w_out2, _ = _project_weights_fm8_feasible_fp64(
        w_out,
        fm8,
        max_abs_weight=max_w,
        eff_gross_cap=cap_t,
        cn_t1_locked=locks,
        market_neutral_non_cn=market_neutral_non_cn,
    )
    assert float((w_out2 - w_out).abs().max().item()) <= 1e-12

    # 5. Zero cross-partition signal bleed (0.000e+00 FM-8 isolation!)
    if n_parts >= 2:
        p0_mask = fm8 == int(chosen_pids[0])
        raw_shocked = raw.clone()
        raw_shocked[~p0_mask] = raw_shocked[~p0_mask] * -50.0 + 17.0
        w_shocked, _ = _project_weights_fm8_feasible_fp64(
            raw_shocked,
            fm8,
            max_abs_weight=max_w,
            eff_gross_cap=cap_t,
            cn_t1_locked=locks,
            market_neutral_non_cn=market_neutral_non_cn,
        )
        assert float((w_out[p0_mask] - w_shocked[p0_mask]).abs().max().item()) == 0.0


@given(
    eff_cap=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_ce01_decision_head_and_f5_overlay_respect_global_killswitch_cap(
    eff_cap: float, seed: int
) -> None:
    """DifferentiableKKTDecisionHead & F5ExecutionOverlayPolicy satisfy global ||w||_1 <= cap."""
    _enforce_ieee()
    gen = torch.Generator().manual_seed(seed)
    fm8 = torch.tensor(
        [17, 17, 18, 18, 35, 35, 52, 52, 53, 53],
        dtype=torch.int64,
    )
    n_assets = int(fm8.shape[0])
    head = DifferentiableKKTDecisionHead(max_abs_weight=0.40, gross_cap=1.0)
    mu = torch.randn((2, n_assets), generator=gen, dtype=torch.float32) * 3.0
    q05 = -torch.rand((2, n_assets), generator=gen, dtype=torch.float32)
    p_ruin = torch.rand((2, n_assets), generator=gen, dtype=torch.float32) * 0.1
    w_dfl = head(mu, q05, p_ruin, fm8, killswitch_gross_cap=eff_cap)
    assert float(w_dfl.abs().sum(dim=-1).max().item()) <= eff_cap + 1e-5

    overlay = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(
            family_id="F5",
            context_dim=4,
            hidden_dim=16,
            max_abs_weight=0.40,
            max_gross_leverage=1.0,
        )
    )
    with torch.no_grad():
        overlay.w_out.weight.fill_(0.5)
    ctx = torch.randn((2, n_assets, 4), generator=gen, dtype=torch.float32)
    out = overlay(w_dfl, ctx, fm8, killswitch_gross_cap=eff_cap, deterministic=True)
    assert float(out.w_exec_fp32.abs().sum(dim=-1).max().item()) <= eff_cap + 1e-5


# ---------------------------------------------------------------------------
# 2. CE-08 (P1, RL Half): Canonical FM-8 = -1 PAD Quarantine in Posttrain RL
# ---------------------------------------------------------------------------


@given(
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    soft_ste=st.sampled_from([0.0, 0.25]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=18)
def test_ce08_posttrain_accepts_canonical_fm8_pad_and_quarantines_nan_grad(
    bad_val: float, soft_ste: float, seed: int
) -> None:
    """FM-8 = -1 PAD accepted with 0.000e+00 forward/grad bleed while illegal codes still fail."""
    _enforce_ieee()
    fm8 = torch.tensor([17, 17, 35, 35, 52, 52, -1, -1], dtype=torch.int64)
    validated = validate_fm8_partition_ids(fm8, expected_n=8)
    assert torch.equal(validated, fm8)

    # All non-PAD illegal codes MUST remain strictly rejected!
    for illegal_code in (-2, 0, 16, 19, 34, 51, 200, (1 << 32) + 17):
        bad_fm8 = torch.tensor([17, illegal_code], dtype=torch.int64)
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            validate_fm8_partition_ids(bad_fm8)

    gen = torch.Generator().manual_seed(seed)
    mu_clean = torch.randn((2, 8), generator=gen, dtype=torch.float32)
    mu_clean[:, 6:] = 0.0
    mu_bad = mu_clean.clone()
    mu_bad[:, 6:] = bad_val
    mu_bad.requires_grad_(True)

    q05 = -torch.rand((2, 8), generator=gen, dtype=torch.float32) * 0.1
    q05[:, 6:] = bad_val
    p_ruin = torch.rand((2, 8), generator=gen, dtype=torch.float32) * 0.05
    p_ruin[:, 6:] = bad_val

    head = DifferentiableKKTDecisionHead(
        max_abs_weight=0.40, gross_cap=0.80, soft_box_ste_weight=soft_ste
    )
    w_bad = head(mu_bad, q05, p_ruin, fm8)
    assert torch.isfinite(w_bad).all()
    assert torch.equal(w_bad[:, 6:], torch.zeros_like(w_bad[:, 6:]))
    assert float(w_bad.abs().sum(dim=-1).max().item()) <= 0.80 + 1e-5
    w_bad.sum().backward()
    assert mu_bad.grad is not None and torch.isfinite(mu_bad.grad).all()
    assert torch.equal(mu_bad.grad[:, 6:], torch.zeros_like(mu_bad.grad[:, 6:]))

    # F5ExecutionOverlayPolicy with NaN/Inf on FM-8 == -1 PAD slots
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(
            family_id="F5",
            context_dim=4,
            hidden_dim=16,
            max_abs_weight=0.40,
            max_gross_leverage=0.80,
        )
    )
    with torch.no_grad():
        pol.w_out.weight.fill_(0.25)
    w_in = w_bad.detach().clone()
    w_in[:, 6:] = bad_val
    w_in.requires_grad_(True)
    ctx = torch.randn((2, 8, 4), generator=gen, dtype=torch.float32)
    ctx[:, 6:, :] = bad_val
    ctx.requires_grad_(True)
    out = pol(w_in, ctx, fm8, deterministic=True)
    assert torch.isfinite(out.w_exec_fp32).all()
    assert torch.equal(out.w_exec_fp32[:, 6:], torch.zeros_like(out.w_exec_fp32[:, 6:]))
    assert float(out.w_exec_fp32.abs().sum(dim=-1).max().item()) <= 0.80 + 1e-5
    out.w_exec_fp32.sum().backward()
    assert w_in.grad is not None and torch.isfinite(w_in.grad).all()
    assert ctx.grad is not None and torch.isfinite(ctx.grad).all()
    assert torch.equal(w_in.grad[:, 6:], torch.zeros_like(w_in.grad[:, 6:]))
    assert torch.equal(ctx.grad[:, 6:, :], torch.zeros_like(ctx.grad[:, 6:, :]))


# ---------------------------------------------------------------------------
# 3. CE-04 (P0): evaluate_selective_regime Fail-Closed Validation
# ---------------------------------------------------------------------------


@given(
    bad_score=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    bad_outcome=st.sampled_from([float("nan"), float("inf"), float("-inf"), -1.0, 0.5, 2.0, -0.01]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_ce04_evaluate_selective_regime_rejects_non_finite_and_non_binary(
    bad_score: float, bad_outcome: float
) -> None:
    """evaluate_selective_regime fails closed on NaN/Inf scores & non-binary/NaN outcomes."""
    with pytest.raises(ValueError, match="scores must contain only finite"):
        evaluate_selective_regime(
            np.array([bad_score, 0.8, 0.9], dtype=np.float64),
            np.array([1, 1, 0], dtype=np.int64),
            threshold=0.5,
        )

    with pytest.raises(ValueError, match="correct must contain only finite binary"):
        evaluate_selective_regime(
            np.array([0.2, 0.8, 0.9], dtype=np.float64),
            np.array([0.0, bad_outcome, 1.0], dtype=np.float64),
            threshold=0.5,
        )

    # Exact CE-04 repro payload must fail closed rather than certify 100% precision!
    with pytest.raises(ValueError, match="scores must contain only finite"):
        evaluate_selective_regime(
            np.array([np.nan, 0.8, 0.9], dtype=np.float64),
            np.array([np.nan, np.nan, -1.0], dtype=np.float64),
            threshold=0.5,
        )


@given(
    scores=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=40,
    ),
    thr=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
    as_bool=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_ce04_evaluate_selective_regime_valid_binary_contract(
    scores: list[float], thr: float, seed: int, as_bool: bool
) -> None:
    """Valid finite scores + binary {0, 1}/bool outcomes satisfy exact risk/precision laws."""
    rng = np.random.default_rng(seed)
    sc = np.asarray(scores, dtype=np.float64)
    raw_ok = rng.integers(0, 2, size=len(sc))
    ok_arg = raw_ok.astype(np.bool_) if as_bool else raw_ok.astype(np.float64)
    m = evaluate_selective_regime(sc, ok_arg, threshold=thr)
    assert 0.0 <= m.coverage <= 1.0
    assert 0.0 <= m.selective_precision <= 1.0
    assert 0.0 <= m.selective_risk <= 1.0
    assert abs((m.selective_precision + m.selective_risk) - 1.0) <= 1e-12


# ---------------------------------------------------------------------------
# 4. CE-09 (P1): Safe-RL CVaR Dual Ascent & KKT Complementary Slackness
# ---------------------------------------------------------------------------


@given(
    cost_limit=st.floats(min_value=0.05, max_value=0.25, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_ce09_safe_iql_live_policy_dual_ascent_and_kkt_complementary_slackness(
    cost_limit: float, seed: int
) -> None:
    """DistributionalSafeIQL updates lambda_safe from live pi(s), reaching exact 0.0 and 20.0."""
    _enforce_ieee()
    cfg = RLParadigmConfig(
        state_dim=4,
        action_dim=2,
        hidden_dim=8,
        n_quantiles=8,
        cvar_cost_limit=cost_limit,
        lagrangian_lr=5.0,
        lr=0.0,  # freeze critic/actor weights to isolate dual ascent under exact cost critic!
        seed=seed,
    )
    iql = DistributionalSafeIQL(cfg)
    gen = torch.Generator().manual_seed(seed)
    s = torch.randn((4, 4), generator=gen, dtype=torch.float32)
    ns = torch.randn((4, 4), generator=gen, dtype=torch.float32)
    a_data = torch.zeros((4, 2), dtype=torch.float32)
    batch = {
        "states": s,
        "actions": a_data,
        "rewards": torch.zeros(4, dtype=torch.float32),
        "costs": torch.zeros(4, dtype=torch.float32),
        "next_states": ns,
        "dones": torch.zeros(4, dtype=torch.float32),
    }

    # Case A: Offline dataset action a_data == 0 has CVaR(s, a_data) == 0.0 < cost_limit,
    # while live policy pi(s) outputs action == +1.0 with CVaR(s, pi(s)) > cost_limit!
    s_zero = torch.zeros((4, 4), dtype=torch.float32)
    batch["states"] = s_zero
    with torch.no_grad():
        for p in iql.actor.parameters():
            p.zero_()
        iql.actor.mu.bias.fill_(1.0)
        for p in iql.q_cost_tgt.parameters():
            p.zero_()
        # Configure real _QuantileCriticNet layers so q_cost(s=0, a=0)==0 and q_cost(s=0, a=+1)>1
        half_h = cfg.hidden_dim // 2
        ln0 = iql.q_cost_tgt.net[0]
        lin1 = iql.q_cost_tgt.net[1]
        ln2 = iql.q_cost_tgt.net[2]
        lin4 = iql.q_cost_tgt.net[4]
        ln5 = iql.q_cost_tgt.net[5]
        lin7 = iql.q_cost_tgt.net[7]
        assert isinstance(ln0, torch.nn.LayerNorm)
        assert isinstance(lin1, torch.nn.Linear)
        assert isinstance(ln2, torch.nn.LayerNorm)
        assert isinstance(lin4, torch.nn.Linear)
        assert isinstance(ln5, torch.nn.LayerNorm)
        assert isinstance(lin7, torch.nn.Linear)
        ln0.weight.fill_(1.0)
        ln2.weight.fill_(1.0)
        ln5.weight.fill_(1.0)
        lin1.weight[:half_h, cfg.state_dim :].fill_(2.0)
        lin1.weight[half_h:, cfg.state_dim :].fill_(-2.0)
        lin4.weight[:half_h, :half_h].fill_(1.0)
        lin4.weight[half_h:, :half_h].fill_(-1.0)
        lin7.weight[:, :half_h].fill_(1.0)
        # Keep q_cost equal to q_cost_tgt so soft target update preserves the cost oracle
        iql.q_cost.load_state_dict(iql.q_cost_tgt.state_dict())

        # Non-vacuous check: offline a_data is strictly safe (0.0), live pi(s) is unsafe (> limit)
        mu_live, _ = iql.actor.dist_params(iql.encoder(s_zero))
        assert float(iql._cvar_upper_tail(iql.q_cost_tgt(s_zero, a_data)).mean().item()) == 0.0
        assert (
            float(iql._cvar_upper_tail(iql.q_cost_tgt(s_zero, mu_live)).mean().item()) > cost_limit
        )

    lam0 = float(iql.current_lambda_safe().item())
    m1 = iql.update_step(batch)
    lam1 = float(m1["lambda_safe"].item())
    # Must STRICTLY INCREASE (old bug decreased lambda_safe because a_data had cost 0!)
    assert lam1 > lam0

    # Repeated infeasible steps MUST reach the declared 20.0 ceiling (never trapped at 3.04859!)
    lam_hi = lam1
    for _ in range(5):
        lam_hi = float(iql.update_step(batch)["lambda_safe"].item())
    assert abs(lam_hi - 20.0) <= 1e-5

    # Case B: Strictly feasible live policy (CVaR(s, pi(s)) == 0.0 < cost_limit) -> exact 0.0!
    with torch.no_grad():
        for p in iql.q_cost_tgt.parameters():
            p.zero_()
        iql.q_cost.load_state_dict(iql.q_cost_tgt.state_dict())
        iql.lagrange_safe.fill_(1.0)
    lam_lo = 1.0
    for _ in range(10):
        lam_lo = float(iql.update_step(batch)["lambda_safe"].item())
        if lam_lo == 0.0:
            break
    assert lam_lo == 0.0


@given(
    cost_limit=st.floats(min_value=0.05, max_value=0.25, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_ce09_safe_sac_full_lagrange_range_zero_to_twenty(cost_limit: float, seed: int) -> None:
    """DistributionalSafeSAC reaches exact 0.0 under strict feasibility and 20.0 under violation."""
    _enforce_ieee()
    cfg = RLParadigmConfig(
        state_dim=4,
        action_dim=2,
        hidden_dim=8,
        n_quantiles=8,
        cvar_cost_limit=cost_limit,
        lagrangian_lr=5.0,
        lr=0.0,
        seed=seed,
    )
    sac = DistributionalSafeSAC(cfg)
    gen = torch.Generator().manual_seed(seed)
    batch = {
        "states": torch.randn((4, 4), generator=gen, dtype=torch.float32),
        "actions": torch.zeros((4, 2), dtype=torch.float32),
        "rewards": torch.zeros(4, dtype=torch.float32),
        "costs": torch.zeros(4, dtype=torch.float32),
        "next_states": torch.randn((4, 4), generator=gen, dtype=torch.float32),
        "dones": torch.zeros(4, dtype=torch.float32),
    }

    # Infeasible constant high cost -> reaches exact 20.0 (never trapped at 3.04859!)
    with torch.no_grad():
        for p in sac.q_cost.parameters():
            p.zero_()
        out_lin = sac.q_cost.net[7]
        assert isinstance(out_lin, torch.nn.Linear)
        out_lin.bias.fill_(2.0)
        sac.q_cost_tgt.load_state_dict(sac.q_cost.state_dict())
    lam_hi = 0.0
    for _ in range(5):
        lam_hi = float(sac.update_step(batch)["lambda_safe"].item())
    assert abs(lam_hi - 20.0) <= 1e-5

    # Strictly feasible zero cost -> reaches exact 0.0 (exact KKT complementary slackness!)
    with torch.no_grad():
        for p in sac.q_cost.parameters():
            p.zero_()
        sac.q_cost_tgt.load_state_dict(sac.q_cost.state_dict())
        sac.lagrange_safe.fill_(1.0)
    lam_lo = 1.0
    for _ in range(10):
        lam_lo = float(sac.update_step(batch)["lambda_safe"].item())
        if lam_lo == 0.0:
            break
    assert lam_lo == 0.0


# ---------------------------------------------------------------------------
# 5. CE-10 & CE-14: Calibration (SessionLTTGate, ECE/Brier, PID, Pareto Purge)
# ---------------------------------------------------------------------------


@given(
    p_hit=st.floats(min_value=0.45, max_value=0.75, allow_nan=False, allow_infinity=False),
    block_size=st.sampled_from([1, 16, 256]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_ce10a_session_ltt_gate_never_inflates_subtarget_reliability_via_block_means(
    p_hit: float, block_size: int, seed: int
) -> None:
    """SessionLTTGate never certifies target=0.90 on a 45%-75% series even when E[M] > 0."""
    rng = np.random.default_rng(seed)
    n = 8000
    # Positive expected metric (+0.05 on hit, -0.03 on miss => E[M] > 0 for p_hit > 0.375!),
    # yet true per-session hit rate p_hit <= 0.75 << 0.90!
    m = np.where(rng.random(n) < p_hit, 0.05, -0.03)
    gate = val.SessionLTTGate.fit(
        np.ones(n, dtype=np.float64),
        m,
        thresholds=(0.5,),
        margin=0.0,
        target_reliability=0.90,
        delta=0.05,
        block_size=block_size,
    )
    assert gate.chosen_threshold is None


def test_ce10a_session_ltt_gate_certifies_genuinely_high_reliability_with_blocks() -> None:
    """When true per-session hit rate is genuinely 99% (> 0.85), block LTT certifies cleanly."""
    rng = np.random.default_rng(123)
    n = 600
    g = np.ones(n, dtype=np.float64)
    m = np.where(rng.random(n) < 0.99, 0.05, -0.02)
    gate = val.SessionLTTGate.fit(
        g,
        m,
        thresholds=(0.5,),
        margin=0.0,
        target_reliability=0.85,
        delta=0.05,
        block_size=5,
    )
    assert gate.chosen_threshold == 0.5


@given(
    bad_p=st.sampled_from([float("nan"), float("inf"), float("-inf"), -0.5, -1e-9, 1.0001, 1.8]),
    bad_y=st.sampled_from([float("nan"), float("inf"), float("-inf"), -1.0, 0.5, 2.0]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_ce14_ece_and_brier_fail_closed_with_zero_warnings(bad_p: float, bad_y: float) -> None:
    """brier_score and expected_calibration_error reject NaN/Inf/OOB p & non-binary y cleanly."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="probabilidades finitas en \\[0, 1\\]"):
            val.expected_calibration_error(
                np.array([bad_p, 0.5], dtype=np.float64),
                np.array([0.0, 1.0], dtype=np.float64),
            )
        with pytest.raises(ValueError, match="outcomes binarios finitos"):
            val.expected_calibration_error(
                np.array([0.2, 0.8], dtype=np.float64),
                np.array([bad_y, 1.0], dtype=np.float64),
            )
        with pytest.raises(ValueError, match="probabilidades finitas en \\[0, 1\\]"):
            val.brier_score(
                np.array([bad_p, 0.5], dtype=np.float64),
                np.array([0.0, 1.0], dtype=np.float64),
            )
        with pytest.raises(ValueError, match="outcomes binarios finitos"):
            val.brier_score(
                np.array([0.2, 0.8], dtype=np.float64),
                np.array([bad_y, 1.0], dtype=np.float64),
            )


@given(
    n=st.integers(min_value=1, max_value=50),
    n_bins=st.integers(min_value=1, max_value=20),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_ce14_valid_ece_and_brier_stay_in_unit_interval(n: int, n_bins: int, seed: int) -> None:
    """Valid probabilities in [0, 1] and binary outcomes produce ECE & Brier in [0, 1]."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.0, 1.0, size=n)
    p[0] = 0.0
    if n >= 2:
        p[-1] = 1.0
    y = rng.integers(0, 2, size=n).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ece = val.expected_calibration_error(p, y, n_bins=n_bins)
        bs = val.brier_score(p, y)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= bs <= 1.0


@given(
    asym_levels=st.sampled_from(
        [
            (0.025, 0.50, 0.80, 0.90, 0.975),
            (0.05, 0.10, 0.25, 0.50, 0.95),
            (0.025, 0.10, 0.50, 0.90, 0.975),
            (0.10, 0.50, 0.70, 0.90),
        ]
    ),
    med=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_ce10b_monotone_quantiles_preserves_true_median_on_asymmetric_grids(
    asym_levels: tuple[float, ...], med: float, seed: int
) -> None:
    """_enforce_monotone_quantiles & emit_cohort preserve the exact 0.50 median on any grid."""
    rng = np.random.default_rng(seed)
    med_idx = asym_levels.index(0.50)
    raw = rng.uniform(-3.0, 3.0, size=(3, len(asym_levels)))
    raw[:, med_idx] = med

    fixed = acp._enforce_monotone_quantiles(raw, levels=asym_levels)
    np.testing.assert_array_equal(fixed[:, med_idx], np.full(3, med, dtype=np.float64))
    assert np.all(np.diff(fixed, axis=1) >= 0.0)

    # Exact CE-10b counterexample vector on (0.025, 0.50, 0.80, 0.90, 0.975)
    ce_row = np.array([[-0.10, 0.00, -0.03, 0.05, 0.10]], dtype=np.float64)
    ce_out = acp._enforce_monotone_quantiles(ce_row, levels=(0.025, 0.50, 0.80, 0.90, 0.975))
    assert ce_out[0, 1] == 0.00
    assert np.all(np.diff(ce_out[0]) >= 0.0)

    # End-to-end emit_cohort on asymmetric 5-level grid preserves 0.50 median at index 1
    asym_5 = (0.025, 0.50, 0.80, 0.90, 0.975)
    q_cal = np.tile(np.array([-0.20, 0.00, 0.05, 0.10, 0.20], dtype=np.float64), (10, 1))
    ctrl = acp.NormalizedConformalPID.start(
        np.zeros(10, dtype=np.float64),
        q_cal,
        np.array(["US"] * 10),
        levels=asym_5,
        nominals=(0.95,),
    )
    q_emit, _ = ctrl.emit_cohort(ce_row, "US", 1_577_836_800_000_000)
    assert q_emit[0, 1] == 0.00
    assert np.all(np.diff(q_emit[0]) >= 0.0)


@given(
    q_min=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    gap=st.floats(min_value=1e-4, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_ce10b_normalized_conformal_pid_start_rejects_q_min_gt_q_max(
    q_min: float, gap: float
) -> None:
    """NormalizedConformalPID.start fails closed when q_min > q_max or non-finite."""
    q_max = q_min - gap
    q_cal = np.tile(np.array([-0.2, -0.1, 0.0, 0.1, 0.2], dtype=np.float64), (8, 1))
    with pytest.raises(ValueError, match="q_min"):
        acp.NormalizedConformalPID.start(
            np.zeros(8, dtype=np.float64),
            q_cal,
            np.array(["G"] * 8),
            levels=(0.05, 0.10, 0.50, 0.90, 0.95),
            nominals=(0.80, 0.90),
            q_min=q_min,
            q_max=q_max,
        )
    for bad_q in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="q_min"):
            acp.NormalizedConformalPID.start(
                np.zeros(8, dtype=np.float64),
                q_cal,
                np.array(["G"] * 8),
                levels=(0.05, 0.10, 0.50, 0.90, 0.95),
                nominals=(0.80, 0.90),
                q_min=bad_q,
                q_max=1.0,
            )


@given(
    t_cal=st.integers(min_value=1, max_value=120),
    purge_sessions=st.integers(min_value=1, max_value=25),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_ce10c_pareto_aligner_horizon_aware_purge_gap_invariant(
    t_cal: int, purge_sessions: int
) -> None:
    """Every chronological CV fold strictly enforces s_lo - tr_end_s >= purge_sessions."""
    folds = pca.ParetoConformalPostTrainingAligner._build_purged_cv_folds(
        t_cal, purge_sessions=purge_sessions
    )
    for tr_end_s, va_lo_s, va_hi_s in folds:
        assert tr_end_s >= 1
        assert va_hi_s > va_lo_s
        assert va_lo_s - tr_end_s >= purge_sessions
        assert va_hi_s <= t_cal

    for bad_purge in (0, -1, -10, True):
        with pytest.raises(ValueError, match="purge_sessions"):
            pca.ParetoConformalPostTrainingAligner(market="US", purge_sessions=bad_purge)


def test_ce10c_pareto_aligner_end_to_end_fit_honors_multi_session_purge() -> None:
    """End-to-end ParetoConformalPostTrainingAligner(purge_sessions=5) fits cleanly on cal panel."""
    rng = np.random.default_rng(707)
    n_sess, n_per = 40, 12
    n_rows = n_sess * n_per
    bounds = np.column_stack(
        [np.arange(0, n_rows, n_per, dtype=np.int64), np.arange(n_per, n_rows + 1, n_per)]
    )
    pred = rng.normal(0.0, 0.02, size=n_rows).astype(np.float64)
    vol = np.full(n_rows, 0.02, dtype=np.float64)
    y = 0.25 * pred + rng.normal(0.0, 0.02, size=n_rows)
    cal = {
        "pred": pred,
        "y": y,
        "vol": vol,
        "adv": np.full(n_rows, 1e7, dtype=np.float64),
        "bounds": bounds,
        "aid": np.tile(np.arange(n_per, dtype=np.int64), n_sess),
    }
    aligner = pca.ParetoConformalPostTrainingAligner(
        market="US", purge_sessions=5, enable_online_pid=False
    ).fit(cal)
    assert aligner.purge_sessions == 5
    assert aligner.params_ is not None


# ---------------------------------------------------------------------------
# 6. CE-11 (P1, DFL Half): Live Autograd-Connected Zero on T=1 in DFL Loss
# ---------------------------------------------------------------------------


@given(
    n_assets=st.integers(min_value=2, max_value=16),
    use_mask=st.booleans(),
    bad_pad=st.sampled_from([0.0, float("nan"), float("inf"), float("-inf")]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_ce11_dfl_net_sharpe_t1_single_session_live_autograd_zero(
    n_assets: int, use_mask: bool, bad_pad: float, seed: int
) -> None:
    """T=1 forward_window returns autograd-connected 0.0 so .backward() never crashes."""
    _enforce_ieee()
    gen = torch.Generator().manual_seed(seed)
    loss_fn = DecisionFocusedNetSharpeLoss()
    p0 = torch.randn(n_assets, generator=gen, dtype=torch.float32)
    y0 = torch.randn(n_assets, generator=gen, dtype=torch.float32) * 0.01
    aid0 = torch.arange(n_assets, dtype=torch.int64)
    exp0 = torch.randn((n_assets, 2), generator=gen, dtype=torch.float32)
    masks = None
    if use_mask:
        m0 = torch.ones(n_assets, dtype=torch.bool)
        m0[-1] = False
        p0[-1] = bad_pad
        y0[-1] = bad_pad
        exp0[-1] = bad_pad
        masks = [m0]
    p0.requires_grad_(True)

    res = loss_fn.forward_window([p0], [y0], [aid0], [exp0], masks=masks)
    assert res["loss"].requires_grad is True
    assert float(res["loss"].item()) == 0.0
    res["loss"].backward()
    assert p0.grad is not None
    assert torch.isfinite(p0.grad).all()
    assert torch.equal(p0.grad, torch.zeros_like(p0))


# ---------------------------------------------------------------------------
# 7. INV-P22: VennAbersCalibrator Exact O(N log^2 N) Hull Parity & Monotonicity
# ---------------------------------------------------------------------------


@given(
    n_cal=st.integers(min_value=4, max_value=35),
    with_ties=st.booleans(),
    weighted=st.booleans(),
    w_exp=st.sampled_from([-120, 0, 120]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_inv_p22_venn_abers_exact_oracle_parity_bounds_and_monotonicity(
    n_cal: int, with_ties: bool, weighted: bool, w_exp: int, seed: int
) -> None:
    """VennAbersCalibrator matches O(N^2) PAVA oracle < 1e-12, preserves 0<=p0<=p_mm<=p1<=1."""
    rng = np.random.default_rng(seed)
    x_cal = rng.normal(size=n_cal)
    if with_ties:
        x_cal = np.round(x_cal, 0)
    y_cal = rng.integers(0, 2, size=n_cal).astype(np.float64)
    base_w = rng.uniform(0.25, 4.0, size=n_cal) if weighted else np.ones(n_cal, dtype=np.float64)
    scale = 10.0**w_exp
    w_cal = base_w * scale
    w_test = 1.0 * scale

    x_q = np.sort(
        np.concatenate(
            [
                np.array([-10.0, 10.0], dtype=np.float64),
                x_cal[: min(5, n_cal)],
                rng.normal(size=10),
            ]
        )
    )
    cal = val.VennAbersCalibrator.fit(x_cal, y_cal, weights=w_cal, test_weight=w_test)
    pred = cal.predict(x_q)
    p0, p1, p_mm = pred["p0"], pred["p1"], pred["p_minimax"]

    assert np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)) and np.all(np.isfinite(p_mm))
    assert np.all((0.0 <= p0) & (p0 <= p_mm + 1e-15) & (p_mm <= p1 + 1e-15) & (p1 <= 1.0))
    # Monotone non-decreasing across sorted query scores
    assert np.all(np.diff(p0) >= -1e-14)
    assert np.all(np.diff(p1) >= -1e-14)

    # Exact parity against brute-force O(N^2) PAVA oracle (using unscaled equivalent weights)
    ref_p0, ref_p1 = _naive_venn_abers_oracle(x_cal, y_cal, x_q, w_cal=base_w, w_test=1.0)
    np.testing.assert_allclose(p0, ref_p0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(p1, ref_p1, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 8. INV-P23: NormalizedConformalPID Causality, Seal, Boundedness & Round-Trip
# ---------------------------------------------------------------------------


@given(
    delay_days=st.integers(min_value=1, max_value=5),
    split_step=st.integers(min_value=2, max_value=8),
    kp=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    ki=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_inv_p23_normalized_conformal_pid_causality_seal_bounds_and_roundtrip(
    delay_days: int, split_step: int, kp: float, ki: float, seed: int
) -> None:
    """NormalizedConformalPID enforces delayed causality, 2024 seal, bounds, & exact restore."""
    rng = np.random.default_rng(seed)
    day_us = 86_400_000_000
    t0 = 1_577_836_800_000_000  # 2020-01-01 UTC (< 2024 seal)
    n_cal = 24
    z = np.array([-1.96, -1.28, 0.0, 1.28, 1.96], dtype=np.float64)
    q_cal = 0.02 * z[None, :] + 0.001 * rng.standard_normal((n_cal, 1))
    y_cal = rng.normal(0.0, 0.03, size=n_cal)
    g_cal = np.array(["US"] * n_cal)

    q_min, q_max = -0.5, 4.0
    c_full = acp.NormalizedConformalPID.start(
        y_cal, q_cal, g_cal, kp=kp, ki=ki, kd=0.02, q_min=q_min, q_max=q_max
    )
    c_split = acp.NormalizedConformalPID.start(
        y_cal, q_cal, g_cal, kp=kp, ki=ki, kd=0.02, q_min=q_min, q_max=q_max
    )
    c_shock = acp.NormalizedConformalPID.start(
        y_cal, q_cal, g_cal, kp=kp, ki=ki, kd=0.02, q_min=q_min, q_max=q_max
    )

    n_steps = 12
    m_rows = 4
    times = np.repeat(t0 + np.arange(n_steps, dtype=np.int64) * day_us, m_rows)
    mats = times + delay_days * day_us
    q_ev = 0.02 * z[None, :] + 0.002 * rng.standard_normal((n_steps * m_rows, 1))
    y_ev = rng.normal(0.0, 0.08, size=n_steps * m_rows)
    g_ev = np.array(["US"] * (n_steps * m_rows))

    # 1. Bit-exact export/restore roundtrip mid-stream
    out_full, _, _ = acp.replay_normalized_pid(c_full, q_ev, g_ev, times, y_ev, mats)
    mid = split_step * m_rows
    p1, _, _ = acp.replay_normalized_pid(
        c_split, q_ev[:mid], g_ev[:mid], times[:mid], y_ev[:mid], mats[:mid]
    )
    state = c_split.export()
    restored = acp.NormalizedConformalPID.restore(state)
    assert restored.state_sha256() == c_split.state_sha256()
    p2, _, _ = acp.replay_normalized_pid(
        restored, q_ev[mid:], g_ev[mid:], times[mid:], y_ev[mid:], mats[mid:]
    )
    np.testing.assert_array_equal(out_full, np.vstack([p1, p2]))
    assert restored.state_sha256() == c_full.state_sha256()

    # 2. Bounded Q_t in [q_min, q_max] and non-crossing quantiles
    for j in range(len(restored.nominals)):
        qj = restored.current_q("US", j)
        assert q_min <= qj <= q_max
    assert np.all(np.diff(out_full, axis=1) >= 0.0)

    # 3. Strict delayed-maturity causality: shocking session s=3 must NOT alter sessions < 3 + delay
    shock_s = 3
    y_shocked = y_ev.copy()
    y_shocked[shock_s * m_rows :] = 1e4
    out_shock, _, _ = acp.replay_normalized_pid(c_shock, q_ev, g_ev, times, y_shocked, mats)
    safe_end = min(n_steps, shock_s + delay_days) * m_rows
    np.testing.assert_array_equal(out_full[:safe_end], out_shock[:safe_end])

    # 4. Hard 2024 Mode-B seal enforcement
    c_seal = acp.NormalizedConformalPID.start(y_cal, q_cal, g_cal, q_min=q_min, q_max=q_max)
    with pytest.raises(ValueError, match="Violación del sello de 2024"):
        c_seal.emit_cohort(q_ev[:m_rows], "US", FINAL_TEST_START_US)


# ---------------------------------------------------------------------------
# 9. INV-P24: SafePortfolioProjector Feasibility, OOD Monotonicity & PAD NaN
# ---------------------------------------------------------------------------


@given(
    bsz=st.integers(min_value=1, max_value=4),
    n_assets=st.integers(min_value=0, max_value=14),
    u1=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    du=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_inv_p24_safe_portfolio_projector_feasibility_ood_and_pad_quarantine(
    bsz: int, n_assets: int, u1: float, du: float, bad_val: float, seed: int
) -> None:
    """SafePortfolioProjector enforces neutrality, caps, OOD monotonicity, & 0 PAD grad."""
    _enforce_ieee()
    cfg = SafeProjectorConfig(
        pos_cap=0.20,
        gross_limit=1.0,
        enforce_dollar_neutral=True,
        ood_threshold=0.5,
        ood_beta=1.0,
        ood_min_scale=0.1,
    )
    proj = SafePortfolioProjector(cfg)
    gen = torch.Generator().manual_seed(seed)

    if n_assets == 0:
        empty = torch.empty((bsz, 0), dtype=torch.float32)
        out_empty = proj(empty)
        assert out_empty.shape == (bsz, 0)
        return

    raw = torch.randn((bsz, n_assets), generator=gen, dtype=torch.float32) * 2.0
    mask = (torch.rand((bsz, n_assets), generator=gen) > 0.25).to(dtype=torch.float32)
    if n_assets >= 2:
        mask[:, -1] = 0.0  # force an inactive slot to test NaN/Inf quarantine!
        raw[:, -1] = bad_val
    raw.requires_grad_(True)

    u_lo = torch.full((bsz,), u1, dtype=torch.float32)
    u_hi = torch.full((bsz,), u1 + du, dtype=torch.float32)
    w_lo = proj(raw, asset_mask=mask, epistemic_uncertainty=u_lo)
    w_hi = proj(raw.detach(), asset_mask=mask, epistemic_uncertainty=u_hi)

    assert torch.isfinite(w_lo).all() and torch.isfinite(w_hi).all()
    act = mask > 0.5
    # Inactive slots exact 0.0
    assert torch.equal(w_lo[~act], torch.zeros_like(w_lo[~act]))
    # Single-active-asset rows exact 0.0 under dollar neutrality
    n_act = act.sum(dim=-1)
    for b in range(bsz):
        if int(n_act[b].item()) < 2:
            assert torch.equal(w_lo[b], torch.zeros_like(w_lo[b]))

    # Box bounds, dollar neutrality, and gross leverage cap
    assert float(w_lo.abs().max().item()) <= cfg.pos_cap + 1e-6
    assert float(w_lo.sum(dim=-1).abs().max().item()) <= 1e-5
    g_eff_lo = cfg.gross_limit * proj.compute_ood_scale(u_lo)
    assert bool((w_lo.abs().sum(dim=-1) <= g_eff_lo + 1e-5).all().item())

    # Monotonic epistemic OOD deleveraging: u_hi >= u_lo => ||w(u_hi)||_1 <= ||w(u_lo)||_1
    assert bool((w_hi.abs().sum(dim=-1) <= w_lo.abs().sum(dim=-1) + 1e-5).all().item())

    # Zero backward gradient bleed on inactive NaN/Inf slots
    w_lo.sum().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert torch.equal(raw.grad[~act], torch.zeros_like(raw.grad[~act]))


# ---------------------------------------------------------------------------
# 10. INV-P25: DecisionFocusedNetSharpeLoss Scale Invariance & PAD Quarantine
# ---------------------------------------------------------------------------


@given(
    t_len=st.integers(min_value=2, max_value=5),
    n_assets=st.integers(min_value=9, max_value=14),
    scale_exp=st.sampled_from([-4, 0, 4, 15, 30]),
    bad_pad=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_inv_p25_dfl_net_sharpe_scale_invariance_flat_returns_and_pad_quarantine(
    t_len: int, n_assets: int, scale_exp: int, bad_pad: float, seed: int
) -> None:
    """DFL Net-Sharpe is scale-invariant (up to 1e30/2e38), flat-return safe, & PAD-NaN isolated."""
    _enforce_ieee()
    gen = torch.Generator().manual_seed(seed)
    dfl = DecisionFocusedNetSharpeLoss(neutralize_factors=True)
    kappa = float(10.0**scale_exp)

    preds_base, preds_scaled, targets, aids, exps, masks = [], [], [], [], [], []
    for _ in range(t_len):
        m = torch.ones(n_assets, dtype=torch.bool)
        m[-1] = False
        p = torch.randn(n_assets, generator=gen, dtype=torch.float32)
        # Ensure non-degenerate spread so unit-L1 norm is strictly active (>= 1e-6)
        p[0] = 2.0
        p[1] = -2.0
        p_s = (p * kappa).clone()
        p[-1] = bad_pad
        p_s[-1] = bad_pad
        p.requires_grad_(True)
        y = torch.randn(n_assets, generator=gen, dtype=torch.float32) * 0.01
        y[-1] = bad_pad
        exp = torch.randn((n_assets, 2), generator=gen, dtype=torch.float32)
        exp[-1] = bad_pad
        preds_base.append(p)
        preds_scaled.append(p_s)
        targets.append(y)
        aids.append(torch.arange(n_assets, dtype=torch.int64))
        exps.append(exp)
        masks.append(m)

    out_base = dfl.forward_window(preds_base, targets, aids, exps, masks=masks)
    out_scaled = dfl.forward_window(preds_scaled, targets, aids, exps, masks=masks)
    assert torch.isfinite(out_base["loss"]) and torch.isfinite(out_scaled["loss"])
    assert abs(float(out_base["loss"].item()) - float(out_scaled["loss"].item())) <= 1e-4

    # Zero PAD gradient bleed on NaN/Inf masked-out slots
    out_base["loss"].backward()
    for p in preds_base:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad[-1].item()) == 0.0

    # Sub-deadband scale (1e-12) smoothly damps without NaN/Inf noise amplification
    tiny_preds = [
        torch.where(m, p.detach() * 1e-12, torch.full_like(p, bad_pad))
        for p, m in zip(preds_base, masks, strict=True)
    ]
    out_tiny = dfl.forward_window(tiny_preds, targets, aids, exps, masks=masks)
    assert torch.isfinite(out_tiny["loss"])

    # Flat/identical return series + extreme +-2e38 predictions stay finite
    flat_preds = [
        torch.tensor([2e38, -2e38] + [0.0] * (n_assets - 2), dtype=torch.float32)
        for _ in range(t_len)
    ]
    flat_y = [torch.full((n_assets,), 0.005, dtype=torch.float32) for _ in range(t_len)]
    out_flat = dfl.forward_window(flat_preds, flat_y, aids, [None] * t_len, masks=None)
    assert torch.isfinite(out_flat["loss"])


# ---------------------------------------------------------------------------
# 11. Pass-2 Audit Closures (#3132/#3133/#3134: P1-1..P1-4 & P2-1..P2-4)
# ---------------------------------------------------------------------------


@given(
    bad_val=st.sampled_from([0.0, float("nan"), float("inf"), float("-inf")]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_p1_1_evaluate_actions_fm8_pad_matches_forward_logp_and_quarantines_nan(
    bad_val: float, seed: int
) -> None:
    """evaluate_actions with fm8_partition_ids matches forward log_prob (ratio == 1.0) on PAD."""
    _enforce_ieee()
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=4, hidden_dim=16)
    )
    with torch.no_grad():
        pol.w_out.weight.fill_(0.2)
    gen = torch.Generator().manual_seed(seed)
    fm8 = torch.tensor([17, 17, -1, -1], dtype=torch.int64)
    w_dfl = torch.randn((2, 4), generator=gen, dtype=torch.float32) * 0.1
    ctx = torch.randn((2, 4, 4), generator=gen, dtype=torch.float32)
    w_dfl[:, 2:] = bad_val
    ctx[:, 2:, :] = bad_val
    w_dfl.requires_grad_(True)
    ctx.requires_grad_(True)

    out = pol(w_dfl, ctx, fm8, deterministic=True)
    logp_new, kl_new, raw_delta_mean = pol.evaluate_actions(
        w_dfl, ctx, out.latent_u_fp32.detach(), fm8_partition_ids=fm8
    )
    torch.testing.assert_close(logp_new, out.log_prob_fp64, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(kl_new, out.kl_to_dfl_fp64, atol=1e-12, rtol=0.0)
    ratio = torch.exp((logp_new - out.log_prob_fp64.detach()).clamp(-20.0, 20.0))
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-12, rtol=0.0)
    assert torch.equal(raw_delta_mean[:, 2:], torch.zeros_like(raw_delta_mean[:, 2:]))

    (logp_new.sum() + kl_new.sum() + raw_delta_mean.sum()).backward()
    assert w_dfl.grad is not None and torch.isfinite(w_dfl.grad).all()
    assert ctx.grad is not None and torch.isfinite(ctx.grad).all()
    assert torch.equal(w_dfl.grad[:, 2:], torch.zeros_like(w_dfl.grad[:, 2:]))
    assert torch.equal(ctx.grad[:, 2:, :], torch.zeros_like(ctx.grad[:, 2:, :]))


@given(
    bad_val=st.sampled_from([0.0, float("nan"), float("inf"), float("-inf")]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_p1_1_all_pad_panel_stays_autograd_connected_with_zero_grad(
    bad_val: float, seed: int
) -> None:
    """All-PAD FM-8=-1 panel (N_active==0) preserves live autograd graph and exact 0.0 grad."""
    _enforce_ieee()
    fm8_all_pad = torch.tensor([-1, -1, -1, -1], dtype=torch.int64)
    gen = torch.Generator().manual_seed(seed)

    # 1. Direct _project_weights_fm8_feasible_fp64
    raw = torch.full((2, 4), bad_val, dtype=torch.float64, requires_grad=True)
    cap = torch.tensor([0.5, 0.5], dtype=torch.float64, requires_grad=True)
    w_p, _ = _project_weights_fm8_feasible_fp64(
        raw, fm8_all_pad, max_abs_weight=0.5, eff_gross_cap=cap, market_neutral_non_cn=True
    )
    assert w_p.requires_grad is True and torch.equal(w_p, torch.zeros_like(w_p))
    w_p.sum().backward()
    assert raw.grad is not None and torch.equal(raw.grad, torch.zeros_like(raw))
    assert cap.grad is not None and torch.equal(cap.grad, torch.zeros_like(cap))

    # 2. DifferentiableKKTDecisionHead (default soft_box_ste_weight=0.0)
    head = DifferentiableKKTDecisionHead(soft_box_ste_weight=0.0)
    mu = torch.full((2, 4), bad_val, dtype=torch.float32, requires_grad=True)
    q05 = torch.full((2, 4), bad_val, dtype=torch.float32)
    pr = torch.full((2, 4), bad_val, dtype=torch.float32)
    w_h = head(mu, q05, pr, fm8_all_pad)
    assert w_h.requires_grad is True and torch.equal(w_h, torch.zeros_like(w_h))
    w_h.sum().backward()
    assert mu.grad is not None and torch.equal(mu.grad, torch.zeros_like(mu))

    # 3. F5ExecutionOverlayPolicy
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=4, hidden_dim=16)
    )
    w_in = torch.full((2, 4), bad_val, dtype=torch.float32, requires_grad=True)
    ctx = torch.randn((2, 4, 4), generator=gen, dtype=torch.float32)
    ctx[:] = bad_val
    ctx.requires_grad_(True)
    out = pol(w_in, ctx, fm8_all_pad, deterministic=True)
    assert out.w_exec_fp32.requires_grad is True
    assert torch.equal(out.w_exec_fp32, torch.zeros_like(out.w_exec_fp32))
    out.w_exec_fp32.sum().backward()
    assert w_in.grad is not None and torch.equal(w_in.grad, torch.zeros_like(w_in))
    assert ctx.grad is not None and torch.equal(ctx.grad, torch.zeros_like(ctx))


def test_p1_2_and_p2_1_episodic_reward_global_ks_pad_dfl_loss_and_single_asset_ste() -> None:
    """Verify global KillSwitch audit, PAD NaN isolation in reward/DFL, & 0 single-asset STE."""
    _enforce_ieee()
    # 1. Global multi-partition KillSwitch breach (9 partitions x 0.19 = 1.71 vs ks_cap=0.20)
    n_p = len(SORTED_LEGAL_FM8)
    fm8_9 = np.array(SORTED_LEGAL_FM8, dtype=np.int64)
    t_steps = 3
    nav = np.full((1, t_steps), 100.0, dtype=np.float64)
    # price = 100.0 -> px_i64 = 100 * 1e9 (PRICE_TICK_SCALE); weight = 0.19 -> 190_000 micro shares
    px_i64 = np.full((t_steps, n_p), 100_000_000_000, dtype=np.int64)
    pos = np.full((1, t_steps, n_p), 190_000.0, dtype=np.float64)
    rollout = SoARolloutResult(
        status=0,
        n_worlds=1,
        n_steps=t_steps,
        n_assets=n_p,
        out_nav=nav,
        out_cash=np.zeros((1, t_steps), dtype=np.float64),
        out_positions=pos,
        out_step_costs=np.zeros((1, t_steps), dtype=np.float64),
        out_sha256_per_world=None,
        out_exec_qty_micro=None,
        out_exec_reason=None,
        world_statuses=np.zeros((1,), dtype=np.int32),
    )
    br = compute_verifiable_episodic_reward_fp64(
        rollout,
        initial_nav_f64=100.0,
        close_px_i64=px_i64,
        w_dfl=np.full((t_steps, n_p), 0.02, dtype=np.float64),
        fm8_partition_ids=fm8_9,
        killswitch_gross_caps=np.full((t_steps,), 0.20, dtype=np.float64),
    )
    assert br.antihack_audit.killswitch_compliant is False
    assert br.antihack_audit.max_killswitch_excess > 1.4
    assert float(br.antihack_penalty[0]) > 0.0

    # 2. PAD NaN quarantine in compute_verifiable_episodic_reward_fp64 (PAD NaN pos & 0 px)
    fm8_pad = np.array([17, 17, -1], dtype=np.int64)
    pos_pad = np.array([[[50_000.0, -50_000.0, float("nan")]] * t_steps], dtype=np.float64)
    px_pad = np.full((t_steps, 3), 100_000_000_000, dtype=np.int64)
    px_pad[:, 2] = 0  # Non-positive price on PAD slot must also be quarantined
    w_dfl_pad = np.full((t_steps, 3), 0.05, dtype=np.float64)
    w_dfl_pad[:, 2] = np.nan
    lock_pad = np.zeros((t_steps, 3), dtype=np.float64)
    lock_pad[:, 2] = np.nan
    rollout_pad = SoARolloutResult(
        status=0,
        n_worlds=1,
        n_steps=t_steps,
        n_assets=3,
        out_nav=nav,
        out_cash=np.zeros((1, t_steps), dtype=np.float64),
        out_positions=pos_pad,
        out_step_costs=np.zeros((1, t_steps), dtype=np.float64),
        out_sha256_per_world=None,
        out_exec_qty_micro=None,
        out_exec_reason=None,
        world_statuses=np.zeros((1,), dtype=np.int32),
    )
    br_pad = compute_verifiable_episodic_reward_fp64(
        rollout_pad,
        initial_nav_f64=100.0,
        close_px_i64=px_pad,
        w_dfl=w_dfl_pad,
        fm8_partition_ids=fm8_pad,
        killswitch_gross_caps=np.full((t_steps,), 0.20, dtype=np.float64),
        cn_t1_locked_weights=lock_pad,
    )
    assert br_pad.antihack_audit.killswitch_compliant is True
    assert float(br_pad.mean_gross_exposure[0]) <= 0.10 + 1e-9

    # 3. DifferentiableKKTDecisionHead.compute_dfl_loss_fp64 PAD NaN quarantine
    head = DifferentiableKKTDecisionHead(soft_box_ste_weight=0.25, market_neutral_non_cn=True)
    w_t = torch.tensor(
        [[0.10, -0.10, float("nan")], [0.05, -0.05, float("inf")]], requires_grad=True
    )
    r_t = torch.tensor([[0.01, -0.02, float("nan")], [-0.01, 0.03, float("-inf")]])
    res_dfl = head.compute_dfl_loss_fp64(
        w_t, r_t, fm8_partition_ids=torch.tensor([17, 17, -1], dtype=torch.int64)
    )
    assert torch.isfinite(res_dfl["dfl_loss"])
    res_dfl["dfl_loss"].backward()
    assert w_t.grad is not None and torch.isfinite(w_t.grad).all()
    assert torch.equal(w_t.grad[:, 2], torch.zeros_like(w_t.grad[:, 2]))

    # 4. #3132 [P2-1]: Single-asset non-CN partition with market_neutral_non_cn=True & STE > 0
    # must have 0.000e+00 primal weight AND 0.000e+00 phantom STE gradient!
    mu_single = torch.tensor([[0.5, -0.5, 0.8]], dtype=torch.float32, requires_grad=True)
    q05_s = torch.zeros_like(mu_single)
    pr_s = torch.zeros_like(mu_single)
    fm8_single = torch.tensor([17, 17, 52], dtype=torch.int64)  # partition 52 has cnt == 1
    w_single = head(mu_single, q05_s, pr_s, fm8_single)
    assert float(w_single[0, 2].item()) == 0.0
    w_single[0, 2].backward()
    assert mu_single.grad is not None
    assert float(mu_single.grad[0, 2].item()) == 0.0


@given(
    legacy_raw=st.floats(min_value=-10.0, max_value=30.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_p1_3_safe_iql_and_sac_legacy_log_lagrange_state_dict_migration(
    legacy_raw: float,
) -> None:
    """Legacy checkpoints with `log_lagrange` load cleanly under `strict=True` (top & nested)."""
    _enforce_ieee()
    cfg = RLParadigmConfig(state_dim=4, action_dim=2, hidden_dim=8, n_quantiles=8, seed=7)
    expected = float(
        torch.nn.functional.softplus(torch.tensor(legacy_raw, dtype=torch.float32))
        .clamp(0.0, 20.0)
        .item()
    )
    for cls in (DistributionalSafeIQL, DistributionalSafeSAC):
        agent = cls(cfg)
        sd = agent.state_dict()
        sd.pop("lagrange_safe")
        sd["log_lagrange"] = torch.tensor(legacy_raw, dtype=torch.float32)
        agent.load_state_dict(sd, strict=True)
        assert abs(float(agent.current_lambda_safe().item()) - expected) <= 1e-6

        # Nested wrapper check (non-empty prefix)
        wrapper = torch.nn.ModuleDict({"inner": cls(cfg)})
        wsd = wrapper.state_dict()
        wsd.pop("inner.lagrange_safe")
        wsd["inner.log_lagrange"] = torch.tensor(legacy_raw, dtype=torch.float32)
        wrapper.load_state_dict(wsd, strict=True)
        inner_mod = wrapper["inner"]
        assert isinstance(inner_mod, cls)
        assert abs(float(inner_mod.current_lambda_safe().item()) - expected) <= 1e-6


def test_p1_4_and_p2_1_adaptive_conformal_pid_unsorted_levels_nonfinite_q_and_restore() -> None:
    """Unsorted/duplicate/OOB levels, non-finite q, and invalid restore() state fail closed."""
    bad_q = np.array([[0.20, 0.00, -0.20]], dtype=np.float64)
    for bad_lv in ((0.90, 0.50, 0.10), (0.10, 0.50, 0.50), (0.0, 0.50, 0.90), (0.10, 0.50, 1.0)):
        with pytest.raises(ValueError, match="estrictamente crecientes"):
            acp._enforce_monotone_quantiles(bad_q, levels=bad_lv)

    with pytest.raises(ValueError, match="solo valores finitos"):
        acp._enforce_monotone_quantiles(
            np.array([[0.0, float("nan"), 1.0]], dtype=np.float64), levels=(0.10, 0.50, 0.90)
        )

    q_cal = np.tile(np.array([-0.20, 0.00, 0.20], dtype=np.float64), (8, 1))
    with pytest.raises(ValueError, match="estrictamente crecientes"):
        acp.NormalizedConformalPID.start(
            np.zeros(8, dtype=np.float64),
            q_cal,
            np.array(["US"] * 8),
            levels=(0.95, 0.50, 0.05),
            nominals=(0.90,),
        )

    valid = acp.NormalizedConformalPID.start(
        np.zeros(8, dtype=np.float64),
        q_cal,
        np.array(["US"] * 8),
        levels=(0.05, 0.50, 0.95),
        nominals=(0.90,),
    )
    base_state = valid.export()
    with pytest.raises(ValueError, match="scale_mode inválido"):
        acp.NormalizedConformalPID.restore({**base_state, "scale_mode": "bogus"})
    with pytest.raises(ValueError, match="Parámetros PID inválidos"):
        acp.NormalizedConformalPID.restore({**base_state, "kp": -1.0})
    with pytest.raises(ValueError, match="Parámetros PID inválidos"):
        acp.NormalizedConformalPID.restore({**base_state, "c_sat": -2.0})
    with pytest.raises(ValueError, match="Parámetros PID inválidos"):
        acp.NormalizedConformalPID.restore({**base_state, "err_decay": 0.0})
    with pytest.raises(ValueError, match="estrictamente crecientes"):
        acp.NormalizedConformalPID.restore({**base_state, "levels": [0.95, 0.50, 0.05]})


def test_p2_2_selective_conformal_rejects_object_and_bool_scores() -> None:
    """evaluate_selective_regime rejects object-string and bool score arrays with TypeError."""
    with pytest.raises(TypeError, match="real numeric dtype"):
        evaluate_selective_regime(
            np.array(["0.5", "0.8"], dtype=object),
            np.array([1, 1], dtype=np.int64),
            threshold=0.5,
        )
    with pytest.raises(TypeError, match="real numeric dtype"):
        evaluate_selective_regime(
            np.array([True, False], dtype=np.bool_),
            np.array([1, 0], dtype=np.int64),
            threshold=0.5,
        )


def test_p2_3_venn_abers_rejects_nan_thresholds_and_complex_inputs() -> None:
    """SessionLTTGate rejects NaN thresholds; brier_score & ECE reject complex with 0 warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="thresholds no puede contener NaN"):
            val.SessionLTTGate.fit(
                np.ones(50, dtype=np.float64),
                np.ones(50, dtype=np.float64),
                thresholds=(0.5, float("nan")),
            )
        c_arr = np.array([0.5 + 1j, 0.2 + 0j], dtype=np.complex128)
        y_ok = np.array([1.0, 0.0], dtype=np.float64)
        with pytest.raises(TypeError, match="complejo|numérico real"):
            val.brier_score(c_arr, y_ok)
        with pytest.raises(TypeError, match="complejo|numérico real"):
            val.expected_calibration_error(c_arr, y_ok)


def test_p2_4_pareto_inner_split_half_and_nested_platt_honor_purge_sessions() -> None:
    """Per-stratum inner split-half gates and nested Platt honor multi-session purge_sessions."""
    rng = np.random.default_rng(909)
    n_sess, n_per = 50, 12
    n_rows = n_sess * n_per
    bounds = np.column_stack(
        [np.arange(0, n_rows, n_per, dtype=np.int64), np.arange(n_per, n_rows + 1, n_per)]
    )
    pred = rng.normal(0.0, 0.02, size=n_rows).astype(np.float64)
    vol = np.full(n_rows, 0.02, dtype=np.float64)
    y = 0.25 * pred + rng.normal(0.0, 0.02, size=n_rows)
    q_z = np.array([-2.3, -1.6, -1.3, -0.7, 0.0, 0.7, 1.3, 1.6, 2.3], dtype=np.float64)
    q9 = pred[:, None] + vol[:, None] * q_z[None, :]
    cal = {
        "pred": pred,
        "y": y,
        "vol": vol,
        "adv": np.full(n_rows, 1e7, dtype=np.float64),
        "bounds": bounds,
        "aid": np.tile(np.arange(n_per, dtype=np.int64), n_sess),
        "q": q9,
    }
    al = pca.ParetoConformalPostTrainingAligner(
        market="US", purge_sessions=5, enable_online_pid=True
    ).fit(cal)
    assert al.purge_sessions == 5
    assert al.params_ is not None
    # Verify inner split-half helper enforces exact purge_sessions separation
    tr_s, va_s = pca.ParetoConformalPostTrainingAligner._resolve_purged_split_half(
        50, purge_sessions=5
    )
    assert tr_s == 25 and va_s == 30 and (va_s - tr_s) == 5
    tr_short, va_short = pca.ParetoConformalPostTrainingAligner._resolve_purged_split_half(
        10, purge_sessions=6
    )
    assert tr_short == 0 and va_short == 10


# ---------------------------------------------------------------------------
# 12. AST Hygiene & Strict CPU-Only Verification
# ---------------------------------------------------------------------------


def test_w4_ce_rl_cal_ast_hygiene_zero_bare_asserts_no_mocks_and_cpu_only() -> None:
    """Zero bare ast.Assert in all 7 modified src files, zero mocks/directives here, & CPU-only."""
    assert torch.cuda.is_initialized() is False

    for prod_path in MODIFIED_PROD_FILES:
        tree = ast.parse(prod_path.read_text(encoding="utf-8"))
        assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert assert_lines == [], f"Bare ast.Assert found in {prod_path}: lines {assert_lines}"

    src_text = TEST_FILE.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "mock" not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert "mock" not in node.module.lower()
        elif isinstance(node, ast.Name):
            assert node.id != "monkeypatch"
        elif isinstance(node, ast.arg):
            assert node.arg != "monkeypatch"

    for tok in tokenize.generate_tokens(io.StringIO(src_text).readline):
        if tok.type == tokenize.COMMENT:
            low = tok.string.lower()
            assert "noqa" not in low
            assert "type: ignore" not in low

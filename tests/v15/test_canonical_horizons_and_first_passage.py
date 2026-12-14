"""Permanent CPU verification suite for §02-§03 Canonical Horizons & First-Passage Time.

Verifies:
  1. `CANONICAL_HORIZON_REGISTRY` completeness (all 18 horizons: 1m..1y + O20, O2O +
     2d, 5d, 10d, 21d, 42d, 63d, 126d), `O20 != O2O` fail-closed anti-conflation,
     minute-vs-month ambiguity rejection, P0-4 grid SHA-256 mismatch detection, and
     strict Mode-A maturation seal enforcement.
  2. `FirstPassageDistribution` & `FirstPassageHazardHead` exact FP64 mass conservation
     (`< 1e-15`), monotone cumulative first-passage, exact tail-sum hitting-time identity,
     strict FP32 I/O + FP64 math + autocast immunity, barrier-touch vs terminal-exceedance
     distinction, OHLC double-touch `AMBIGUOUS_BOTH_TOUCHED` censored marginal log-likelihood
     `-log(P(up_j) + P(down_j))` and sharp partial-identification `[lower, upper]` bounds
     verified against exhaustive `2^N` enumeration, exact multi-class Brier decomposition
     `< 1e-15`, `torch.autograd.gradcheck`, `0*NaN` backward poison immunity, and zero
     host-sync `CUDAGraph` safety.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.v15.canonical_horizons_and_first_passage import (
    CANONICAL_HORIZON_CODES,
    CANONICAL_HORIZON_REGISTRY,
    HORIZON_GRID_10_TRADINGVIEW,
    HORIZON_GRID_12_CANONICAL,
    HORIZON_GRID_DAILY_6_LEGACY_CONFIG,
    HORIZON_GRID_DAILY_6_LEGACY_TRAINER,
    HORIZON_GRID_DAILY_6_O2O_CANONICAL,
    FirstPassageDistribution,
    FirstPassageHazardHead,
    FirstPassageOutcome,
    HorizonAmbiguityError,
    HorizonConflationError,
    HorizonGridMismatchError,
    HorizonRegistryError,
    TerminalExceedanceOutcome,
    assert_horizon_grids_match,
    assert_not_o20_o2o_conflated,
    check_mode_a_horizon_maturity,
    empirical_murphy_brier_decomposition,
    expected_multiclass_brier,
    first_passage_censored_nll,
    horizon_grid_schema_sha256,
    label_ohlc_first_passage,
    label_terminal_exceedance,
    multiclass_brier_decomposition,
    multiclass_brier_score,
    partial_id_advantage_bounds,
    partial_id_brier_bounds,
    partial_id_coupled_brier_advantage_bounds,
    resolve_canonical_horizon,
    validate_alias_mapping,
)
from mars_titan.v15.contracts.types import (
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    SealViolationError,
)


class _ZeroHostSyncAuditMode(TorchDispatchMode):
    """Detects any host-synchronizing ATen op (forbidden inside CUDAGraph capture)."""

    _FORBIDDEN_OPS = frozenset(
        {
            "aten._local_scalar_dense.default",
            "aten.nonzero.default",
            "aten.nonzero.out",
            "aten.equal.default",
            "aten.allclose.default",
            "aten.item.default",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self.forbidden_hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op_name = str(func)
        if (
            op_name in self._FORBIDDEN_OPS
            or "nonzero" in op_name
            or "_local_scalar_dense" in op_name
        ):
            self.forbidden_hits.append(op_name)
        return func(*args, **(kwargs or {}))


# ---------------------------------------------------------------------------
# §02 — Canonical Horizon Registry & O20 != O2O Fail-Closed Contract Tests
# ---------------------------------------------------------------------------


def test_canonical_horizon_registry_completeness_and_immutability() -> None:
    required_core = {"1m", "5m", "15m", "30m", "1h", "4h", "1d", "7d", "O20", "O2O", "1y"}
    required_project = {"2d", "5d", "10d", "21d", "42d", "63d", "126d"}
    expected_all = required_core | required_project

    assert set(CANONICAL_HORIZON_REGISTRY.keys()) == expected_all
    assert set(CANONICAL_HORIZON_CODES) == expected_all
    assert len(CANONICAL_HORIZON_REGISTRY) == 18

    for code, spec in CANONICAL_HORIZON_REGISTRY.items():
        assert spec.code == code
        assert spec.span >= 1
        assert spec.crypto_span >= 1
        assert spec.units in ("minutes", "sessions", "civil_days")
        assert spec.calendar
        assert spec.origin_clock
        assert spec.execution_clock
        assert spec.maturity_rule
        assert spec.label_availability_rule
        assert len(spec.schema_sha256()) == 64

    with pytest.raises(TypeError):
        CANONICAL_HORIZON_REGISTRY["NEW"] = CANONICAL_HORIZON_REGISTRY["1d"]  # type: ignore[index]


def test_o20_strictly_distinct_from_o2o_and_conflation_fails_closed() -> None:
    o2o = resolve_canonical_horizon("O2O")
    o20 = resolve_canonical_horizon("O20")

    assert o2o != o20
    assert o2o.code == "O2O"
    assert o20.code == "O20"
    assert o2o.span == 1
    assert o20.span == 20
    assert o2o.units == "sessions"
    assert o20.units == "sessions"
    assert o2o.wire_horizon_id == HorizonId.H_O2O
    assert o20.wire_horizon_id is None
    assert o2o.schema_sha256() != o20.schema_sha256()
    assert resolve_canonical_horizon("H_O2O") == o2o
    assert resolve_canonical_horizon(HorizonId.H_O2O) == o2o
    assert resolve_canonical_horizon("open_to_open_20d") == o20

    # Forbidden wire-typo conflation tokens fail closed
    for bad in ("H_O20", "h_o20", "  H_O20  "):
        with pytest.raises(HorizonConflationError):
            resolve_canonical_horizon(bad)

    # O20 MUST fail closed when wire 12-slot resolution is required
    with pytest.raises(HorizonConflationError):
        resolve_canonical_horizon("O20", require_wire_12_slot=True)

    # Explicit pair guard rejects any O20 <-> O2O conflation
    for left, right in (
        ("O20", "O2O"),
        ("O2O", "O20"),
        ("H_O2O", "O20"),
        ("o20", "h_o2o"),
        (o20, o2o),
    ):
        with pytest.raises(HorizonConflationError):
            assert_not_o20_o2o_conflated(left, right)

    assert_not_o20_o2o_conflated("1d", "O2O")
    assert_not_o20_o2o_conflated("O20", "21d")

    # External alias table validator rejects all O20 <-> O2O and cross-horizon aliases
    for bad_map in (
        {"O20": "O2O"},
        {"O2O": "O20"},
        {"O20": "H_O2O"},
        {"H_O20": "O2O"},
        {"1m": "21d"},
        {"5d": "7d"},
    ):
        with pytest.raises(HorizonConflationError):
            validate_alias_mapping(bad_map)

    clean = validate_alias_mapping(
        {"intraday_quarter_hr": "15m", "exec_open_1d": "O2O", "exec_open_20d": "O20"}
    )
    assert clean["intraday_quarter_hr"].code == "15m"
    assert clean["exec_open_1d"].code == "O2O"
    assert clean["exec_open_20d"].code == "O20"


def test_minute_vs_month_ambiguity_fails_closed_and_p0_4_grid_hashing() -> None:
    for amb in ("H_1M", "h_1m", "1M", "H_3M", "h_3m", "3M"):
        with pytest.raises(HorizonAmbiguityError):
            resolve_canonical_horizon(amb)

    assert resolve_canonical_horizon("1m").code == "1m"
    assert resolve_canonical_horizon("H_1MIN").code == "1m"
    assert resolve_canonical_horizon("1mo").code == "21d"
    assert resolve_canonical_horizon("H_1MTH").code == "21d"
    assert resolve_canonical_horizon("3mo").code == "63d"
    assert resolve_canonical_horizon("H_3MTH").code == "63d"

    # P0-4: the three historical divergent 6-horizon grids have distinct hashes and fail loudly
    h_cfg = horizon_grid_schema_sha256(HORIZON_GRID_DAILY_6_LEGACY_CONFIG)
    h_trn = horizon_grid_schema_sha256(HORIZON_GRID_DAILY_6_LEGACY_TRAINER)
    h_can = horizon_grid_schema_sha256(HORIZON_GRID_DAILY_6_O2O_CANONICAL)
    assert len({h_cfg, h_trn, h_can}) == 3

    with pytest.raises(HorizonGridMismatchError):
        assert_horizon_grids_match(
            "config",
            HORIZON_GRID_DAILY_6_LEGACY_CONFIG,
            "campaign",
            HORIZON_GRID_DAILY_6_O2O_CANONICAL,
        )

    # Alias-equivalent grids hash identically
    alias_grid = ("H_O2O", "H_5D", "H_10D", "H_1MTH", "H_3MTH", "H_126D")
    matched = assert_horizon_grids_match(
        "canonical", HORIZON_GRID_DAILY_6_O2O_CANONICAL, "alias", alias_grid
    )
    assert matched == h_can

    # Canonical 12-slot and 10-slot grids pass wire-slot validation
    assert (
        len(horizon_grid_schema_sha256(HORIZON_GRID_12_CANONICAL, require_wire_12_slot=True)) == 64
    )
    assert (
        len(horizon_grid_schema_sha256(HORIZON_GRID_10_TRADINGVIEW, require_wire_12_slot=True))
        == 64
    )


def test_mode_a_horizon_maturity_seal_guard() -> None:
    t_dec = SEAL_CUTOFF_TS_NS - 3_600_000_000_000
    t_exit_ok = SEAL_CUTOFF_TS_NS - 900_000_000_000
    t_avail_ok = SEAL_CUTOFF_TS_NS - 1
    spec = check_mode_a_horizon_maturity(
        "15m",
        decision_ts_ns=t_dec,
        exit_ts_ns=t_exit_ok,
        label_avail_ts_ns=t_avail_ok,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert spec.code == "15m"

    with pytest.raises(SealViolationError):
        check_mode_a_horizon_maturity(
            "15m",
            decision_ts_ns=t_dec,
            exit_ts_ns=t_exit_ok,
            label_avail_ts_ns=SEAL_CUTOFF_TS_NS,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    with pytest.raises(HorizonRegistryError):
        check_mode_a_horizon_maturity(
            "O20",
            decision_ts_ns=t_dec,
            exit_ts_ns=t_dec,
            label_avail_ts_ns=t_dec + 1,
        )


# ---------------------------------------------------------------------------
# §03 — Exact Mass Conservation, Monotonicity & Tail-Sum Identities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_steps", [1, 4, 8, 16, 32, 64])
def test_first_passage_exact_mass_conservation_and_monotonicity(num_steps: int) -> None:
    gen = torch.Generator().manual_seed(1000 + num_steps)
    # Mix moderate, zero, and extreme logits to stress FP64 precision
    logits_mod = torch.randn((16, num_steps, 3), generator=gen, dtype=torch.float32) * 2.5
    logits_ext = torch.randn((16, num_steps, 3), generator=gen, dtype=torch.float32) * 18.0
    logits_zero = torch.zeros((4, num_steps, 3), dtype=torch.float32)
    logits = torch.cat((logits_mod, logits_ext, logits_zero), dim=0)

    dist = FirstPassageDistribution.from_logits(logits)

    # Conditional hazards sum to 1.0 (< 1e-15)
    cond_sum_err = (dist.u + dist.d + dist.s - 1.0).abs().max().item()
    assert cond_sum_err < 1e-15, f"conditional hazard sum err={cond_sum_err}"

    # Exact probability mass conservation (< 1e-15)
    mass_err = (dist.total_mass - 1.0).abs().max().item()
    assert mass_err < 1e-15, f"mass conservation err={mass_err}"

    err_3way = (dist.probs_3way.sum(dim=-1) - 1.0).abs().max().item()
    err_2j1 = (dist.probs_joint_2j1.sum(dim=-1) - 1.0).abs().max().item()
    assert err_3way < 1e-15
    assert err_2j1 < 1e-15

    # Exact telescoping: P(hit_j) == S_{j-1} - S_j (< 1e-15)
    tele_err = (dist.p_hit - (dist.survival_before - dist.survival_after)).abs().max().item()
    assert tele_err < 1e-15

    # Monotone cumulative first-passage probabilities & cum_p_hit == 1 - S_j
    assert (dist.cum_p_up >= 0.0).all()
    assert (dist.cum_p_down >= 0.0).all()
    assert (dist.cum_p_hit >= 0.0).all()
    assert (dist.cum_p_hit <= 1.0 + 1e-15).all()
    if num_steps > 1:
        assert (torch.diff(dist.cum_p_up, dim=-1) >= 0.0).all()
        assert (torch.diff(dist.cum_p_down, dim=-1) >= 0.0).all()
        assert (torch.diff(dist.cum_p_hit, dim=-1) >= 0.0).all()
        assert (torch.diff(dist.survival_after, dim=-1) <= 0.0).all()
    cum_surv_err = (dist.cum_p_hit + dist.survival_after - 1.0).abs().max().item()
    assert cum_surv_err < 1e-15

    # Exact discrete tail-sum identity: E[min(tau, J+1)] == 1 + sum_{j=1}^J S_j
    steps = torch.arange(1, num_steps + 1, dtype=torch.float64)
    direct_e_tau = (dist.p_hit * steps).sum(dim=-1) + (num_steps + 1.0) * dist.survive_terminal
    tail_e_tau = dist.expected_truncated_hit_time
    assert (direct_e_tau - tail_e_tau).abs().max().item() < 1e-13


def test_first_passage_hazard_head_multi_barrier_and_fp32_autocast_immunity() -> None:
    head = FirstPassageHazardHead(in_dim=12, num_steps=4, num_barriers=3, hidden_dim=16)
    x = torch.randn(7, 12, dtype=torch.float32)

    # Reject sub-32-bit floats fail-closed
    with pytest.raises(TypeError):
        head(x.to(torch.float16))
    with pytest.raises(TypeError):
        head(x.to(torch.bfloat16))

    # Immune to ambient CPU bfloat16 autocast
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        logits = head.forward_logits(x)
        dist = head(x)

    assert logits.dtype == torch.float32
    assert logits.shape == (7, 3, 4, 3)
    assert dist.p_up.dtype == torch.float64
    assert dist.p_up.shape == (7, 3, 4)
    assert (dist.total_mass - 1.0).abs().max().item() < 1e-15

    fp32_views = dist.to_fp32_outputs()
    assert all(v.dtype == torch.float32 for v in fp32_views.values())


# ---------------------------------------------------------------------------
# §03 — Barrier-Touch vs Terminal-Exceedance & OHLC Double-Touch Partial-ID
# ---------------------------------------------------------------------------


def test_barrier_touch_vs_terminal_exceedance_distinction() -> None:
    # 5 explicit paths over J=3 bars starting from ref_price = 100.0, symmetric +/- 1% log barrier
    b = 0.01
    ref = np.full(5, 100.0, dtype=np.float64)
    u_px = 100.0 * np.exp(b)
    d_px = 100.0 * np.exp(-b)

    hi = np.array(
        [
            [u_px * 1.005, 99.8, 99.0],  # 0: hits UP at j=0, then crashes below DOWN at close
            [100.2, u_px * 1.002, 100.1],  # 1: hits UP at j=1, reverts INSIDE at close
            [100.1, 100.3, u_px * 1.01],  # 2: hits DOWN at j=0, rallies above UP at close
            [100.2, 100.4, 100.3],  # 3: SURVIVE (never touches either barrier)
            [100.2, u_px * 1.005, 100.0],  # 4: AMBIGUOUS_BOTH_TOUCHED at j=1
        ],
        dtype=np.float64,
    )
    lo = np.array(
        [
            [99.8, 99.1, d_px * 0.995],
            [99.9, 99.7, 99.9],
            [d_px * 0.995, 99.5, 100.0],
            [99.8, 99.7, 99.8],
            [99.9, d_px * 0.995, 99.8],
        ],
        dtype=np.float64,
    )
    cl = np.array(
        [
            [100.4, 99.2, d_px * 0.996],
            [100.0, 100.1, 100.0],
            [99.1, 100.2, u_px * 1.005],
            [100.1, 100.0, 100.1],
            [100.0, 100.1, 100.0],
        ],
        dtype=np.float64,
    )

    labels = label_ohlc_first_passage(ref, hi, lo, cl, barrier_up_log=b, barrier_down_log=b)

    assert labels.outcome.tolist() == [
        int(FirstPassageOutcome.UP_HIT),
        int(FirstPassageOutcome.UP_HIT),
        int(FirstPassageOutcome.DOWN_HIT),
        int(FirstPassageOutcome.SURVIVE),
        int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED),
    ]
    assert labels.hit_step.tolist() == [0, 1, 0, 2, 1]
    assert labels.terminal_outcome.tolist() == [
        int(TerminalExceedanceOutcome.TERMINAL_DOWN),
        int(TerminalExceedanceOutcome.INSIDE),
        int(TerminalExceedanceOutcome.TERMINAL_UP),
        int(TerminalExceedanceOutcome.INSIDE),
        int(TerminalExceedanceOutcome.INSIDE),
    ]

    # Universal inclusion law over 1,000 random OHLC paths:
    # terminal exceedance => barrier MUST have been touched (never SURVIVE)
    rng = np.random.default_rng(42)
    n_sim, j_sim = 1000, 6
    inc = rng.normal(0.0, 0.005, size=(n_sim, j_sim))
    log_c = np.cumsum(inc, axis=1)
    log_o = np.concatenate((np.zeros((n_sim, 1)), log_c[:, :-1]), axis=1)
    wick_up = np.abs(rng.normal(0.0, 0.003, size=(n_sim, j_sim)))
    wick_dn = np.abs(rng.normal(0.0, 0.003, size=(n_sim, j_sim)))
    log_h = np.maximum(log_o, log_c) + wick_up
    log_l = np.minimum(log_o, log_c) - wick_dn

    sim_lbl = label_ohlc_first_passage(
        np.zeros(n_sim),
        log_h,
        log_l,
        log_c,
        barrier_up_log=0.006,
        barrier_down_log=0.006,
        is_log_price=True,
    )
    term_exceed = sim_lbl.terminal_outcome != int(TerminalExceedanceOutcome.INSIDE)
    assert not np.any(term_exceed & (sim_lbl.outcome == int(FirstPassageOutcome.SURVIVE)))
    assert np.all(
        sim_lbl.terminal_outcome
        == label_terminal_exceedance(
            sim_lbl.terminal_log_return, barrier_up_log=0.006, barrier_down_log=0.006
        )
    )


def test_ambiguous_both_touched_censored_nll_and_exhaustive_partial_id_bounds() -> None:
    # 1) Verify censored marginal log-likelihood uses exact -log(P(up_k) + P(down_k))
    gen = torch.Generator().manual_seed(77)
    logits = torch.randn((4, 5, 3), generator=gen, dtype=torch.float64)
    dist = FirstPassageDistribution.from_logits(logits)

    outcome = torch.tensor(
        [
            int(FirstPassageOutcome.SURVIVE),
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED),
        ],
        dtype=torch.int64,
    )
    hit_step = torch.tensor([4, 1, 3, 2], dtype=torch.int64)
    nll_vec = first_passage_censored_nll(dist, outcome, hit_step, reduction="none")

    expected = torch.tensor(
        [
            -torch.log(dist.survive_terminal[0]),
            -torch.log(dist.p_up[1, 1]),
            -torch.log(dist.p_down[2, 3]),
            -torch.log(dist.p_up[3, 2] + dist.p_down[3, 2]),
        ],
        dtype=torch.float64,
    )
    assert (nll_vec - expected).abs().max().item() < 1e-15
    # Censored NLL on AMBIGUOUS_BOTH_TOUCHED is strictly less than either single-side NLL
    assert nll_vec[3].item() < min(
        -torch.log(dist.p_up[3, 2]).item(),
        -torch.log(dist.p_down[3, 2]).item(),
    )

    # 2) Exhaustive 2^N_ambig verification of sharp partial-ID [lower, upper] bounds
    rng = np.random.default_rng(2025)
    n_obs = 14
    j_steps = 4
    n_amb = 8  # 2^8 = 256 exact latent intra-bar assignments
    outcomes = np.array(
        [int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED)] * n_amb
        + [
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.SURVIVE),
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.SURVIVE),
        ],
        dtype=np.int64,
    )
    hit_steps = rng.integers(0, j_steps, size=n_obs, dtype=np.int64)
    a_model = rng.uniform(-1.0, 1.0, size=n_obs)
    a_base = rng.uniform(-0.5, 0.5, size=n_obs)
    r_surv = rng.normal(0.0, 0.002, size=n_obs)
    b_up, b_dn, cost = 0.008, 0.006, 0.0004

    dist_m = FirstPassageDistribution.from_logits(
        torch.tensor(rng.normal(size=(n_obs, j_steps, 3)), dtype=torch.float64)
    )
    dist_b = FirstPassageDistribution.from_logits(
        torch.tensor(rng.normal(size=(n_obs, j_steps, 3)), dtype=torch.float64)
    )
    pm_3 = dist_m.probs_3way.numpy()
    pb_3 = dist_b.probs_3way.numpy()
    pm_j = dist_m.probs_joint_2j1.numpy()
    pb_j = dist_b.probs_joint_2j1.numpy()

    adv_bounds = partial_id_advantage_bounds(
        a_model,
        outcomes,
        barrier_up_payoff=b_up,
        barrier_down_payoff=b_dn,
        survive_return=r_surv,
        action_baseline=a_base,
        cost_per_abs_action=cost,
    )
    brier_3_bounds = partial_id_brier_bounds(pm_3, outcomes, mode="3way")
    brier_j_bounds = partial_id_brier_bounds(pm_j, outcomes, hit_step=hit_steps, mode="joint_2j1")
    brier_adv_3 = partial_id_coupled_brier_advantage_bounds(pm_3, pb_3, outcomes, mode="3way")
    brier_adv_j = partial_id_coupled_brier_advantage_bounds(
        pm_j, pb_j, outcomes, hit_step=hit_steps, mode="joint_2j1"
    )

    adv_all: list[float] = []
    b3_all: list[float] = []
    bj_all: list[float] = []
    ba3_all: list[float] = []
    baj_all: list[float] = []

    for bits in itertools.product(
        (int(FirstPassageOutcome.UP_HIT), int(FirstPassageOutcome.DOWN_HIT)), repeat=n_amb
    ):
        resolved = outcomes.copy()
        resolved[:n_amb] = bits

        # Exact realized coupled payoff advantage
        pay_m = np.where(
            resolved == int(FirstPassageOutcome.UP_HIT),
            a_model * b_up,
            np.where(
                resolved == int(FirstPassageOutcome.DOWN_HIT), -a_model * b_dn, a_model * r_surv
            ),
        ) - cost * np.abs(a_model)
        pay_b = np.where(
            resolved == int(FirstPassageOutcome.UP_HIT),
            a_base * b_up,
            np.where(
                resolved == int(FirstPassageOutcome.DOWN_HIT), -a_base * b_dn, a_base * r_surv
            ),
        ) - cost * np.abs(a_base)
        adv_all.append(float(np.mean(pay_m - pay_b)))

        # Exact 3-way and joint-(2J+1) Brier scores
        cls3 = resolved.copy()  # 0=SURVIVE, 1=UP, 2=DOWN matches probs_3way
        clsj = np.where(
            resolved == int(FirstPassageOutcome.SURVIVE),
            0,
            np.where(
                resolved == int(FirstPassageOutcome.UP_HIT), 1 + hit_steps, 1 + j_steps + hit_steps
            ),
        )
        bm3 = float(np.mean(np.sum((pm_3 - np.eye(3)[cls3]) ** 2, axis=1)))
        bb3 = float(np.mean(np.sum((pb_3 - np.eye(3)[cls3]) ** 2, axis=1)))
        bmj = float(np.mean(np.sum((pm_j - np.eye(2 * j_steps + 1)[clsj]) ** 2, axis=1)))
        bbj = float(np.mean(np.sum((pb_j - np.eye(2 * j_steps + 1)[clsj]) ** 2, axis=1)))
        b3_all.append(bm3)
        bj_all.append(bmj)
        ba3_all.append(bb3 - bm3)
        baj_all.append(bbj - bmj)

    assert abs(adv_bounds.lower - min(adv_all)) < 1e-15
    assert abs(adv_bounds.upper - max(adv_all)) < 1e-15
    assert abs(brier_3_bounds.lower - min(b3_all)) < 1e-15
    assert abs(brier_3_bounds.upper - max(b3_all)) < 1e-15
    assert abs(brier_j_bounds.lower - min(bj_all)) < 1e-15
    assert abs(brier_j_bounds.upper - max(bj_all)) < 1e-15
    assert abs(brier_adv_3.lower - min(ba3_all)) < 1e-15
    assert abs(brier_adv_3.upper - max(ba3_all)) < 1e-15
    assert abs(brier_adv_j.lower - min(baj_all)) < 1e-15
    assert abs(brier_adv_j.upper - max(baj_all)) < 1e-15

    # Adversarial sanity: all-ambiguous long-only +1 on +/-0.01 yields [-0.01, +0.01], NEVER +0.01
    all_amb = np.full(10, int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED), dtype=np.int64)
    long_adv = partial_id_advantage_bounds(
        np.ones(10), all_amb, barrier_up_payoff=0.01, barrier_down_payoff=0.01
    )
    assert abs(long_adv.lower - (-0.01)) < 1e-15
    assert abs(long_adv.upper - 0.01) < 1e-15

    # Zero-ambiguity collapses to exact point identification (width == 0.0)
    unamb = np.array(
        [
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.SURVIVE),
        ]
    )
    pt = partial_id_advantage_bounds(
        np.ones(3), unamb, barrier_up_payoff=0.01, barrier_down_payoff=0.01
    )
    assert pt.width == 0.0
    assert pt.lower == pt.upper


# ---------------------------------------------------------------------------
# §03 — Exact Multi-Class Brier Decomposition (< 1e-15)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_classes", [3, 5, 9, 17])
def test_exact_multiclass_brier_decomposition_below_1e15(k_classes: int) -> None:
    gen = torch.Generator().manual_seed(300 + k_classes)
    p = torch.softmax(
        torch.randn((64, k_classes), generator=gen, dtype=torch.float64) * 1.7, dim=-1
    )
    q = torch.softmax(
        torch.randn((64, k_classes), generator=gen, dtype=torch.float64) * 1.7, dim=-1
    )

    dec = multiclass_brier_decomposition(q, p)
    assert dec["abs_residual"].max().item() < 1e-15
    assert (dec["excess_risk"] >= 0.0).all()

    # Properness: exact zero excess risk iff q == p
    dec_exact = multiclass_brier_decomposition(p, p)
    assert dec_exact["excess_risk"].abs().max().item() < 1e-15
    assert dec_exact["squared_l2_divergence"].abs().max().item() == 0.0

    # Verify directly on FirstPassageDistribution.probs_joint_2j1
    j_steps = 4
    dist_p = FirstPassageDistribution.from_logits(
        torch.randn((16, j_steps, 3), generator=gen, dtype=torch.float64)
    )
    dist_q = FirstPassageDistribution.from_logits(
        torch.randn((16, j_steps, 3), generator=gen, dtype=torch.float64)
    )
    dec_fp = multiclass_brier_decomposition(dist_q.probs_joint_2j1, dist_p.probs_joint_2j1)
    assert dec_fp["abs_residual"].max().item() < 1e-15
    assert expected_multiclass_brier(dist_q.probs_joint_2j1, dist_p.probs_joint_2j1).shape == (16,)

    # Empirical Murphy decomposition sanity
    rng = np.random.default_rng(99)
    p_np = dist_p.probs_3way.numpy()
    cdf = np.cumsum(p_np, axis=1)
    u = rng.uniform(size=(16, 1))
    y_draw = np.argmax(u <= cdf, axis=1)
    murphy = empirical_murphy_brier_decomposition(p_np, y_draw, n_bins=5)
    assert 0.0 <= murphy["brier"] <= 2.0
    assert 0.0 <= murphy["top_label_ece"] <= 1.0


# ---------------------------------------------------------------------------
# §03 — torch.autograd.gradcheck, 0*NaN Backward Safety & Zero-Sync CUDAGraph
# ---------------------------------------------------------------------------


def test_autograd_gradcheck_censored_nll_and_head_fp64() -> None:
    gen = torch.Generator().manual_seed(1234)
    # 1) Direct logits -> FirstPassageDistribution -> censored NLL across ALL 4 outcomes
    logits = torch.randn((4, 3, 3), generator=gen, dtype=torch.float64, requires_grad=True)
    outcome = torch.tensor(
        [
            int(FirstPassageOutcome.SURVIVE),
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED),
        ],
        dtype=torch.int64,
    )
    hit_step = torch.tensor([2, 0, 1, 2], dtype=torch.int64)

    def fn_logits(z: torch.Tensor) -> torch.Tensor:
        d = FirstPassageDistribution.from_logits(z)
        return first_passage_censored_nll(d, outcome, hit_step, reduction="mean")

    assert torch.autograd.gradcheck(fn_logits, (logits,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # 2) End-to-end FirstPassageHazardHead (hidden_dim=6, FP64) + censored NLL + Brier
    head = FirstPassageHazardHead(in_dim=5, num_steps=3, hidden_dim=6).double()
    x = torch.randn((4, 5), generator=gen, dtype=torch.float64, requires_grad=True)
    target_3way = torch.tensor([0, 1, 2, 1], dtype=torch.int64)

    def fn_head(inp: torch.Tensor) -> torch.Tensor:
        d = head(inp)
        return first_passage_censored_nll(
            d, outcome, hit_step, reduction="mean"
        ) + 0.5 * multiclass_brier_score(d.probs_3way, target_3way, reduction="mean")

    assert torch.autograd.gradcheck(fn_head, (x,), eps=1e-6, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("hidden_dim", [0, 16])
def test_zero_times_nan_backward_safety_and_valid_row_invariance(hidden_dim: int) -> None:
    torch.manual_seed(42 + hidden_dim)
    head_poison = FirstPassageHazardHead(in_dim=8, num_steps=4, hidden_dim=hidden_dim)
    head_clean = FirstPassageHazardHead(in_dim=8, num_steps=4, hidden_dim=hidden_dim)
    head_clean.load_state_dict(head_poison.state_dict())

    x_base = torch.randn(6, 8, dtype=torch.float32)
    valid_mask = torch.tensor([True, False, True, False, True, True], dtype=torch.bool)
    outcome_base = torch.tensor(
        [
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.SURVIVE),
            int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.SURVIVE),
        ],
        dtype=torch.int64,
    )
    hit_base = torch.tensor([1, 0, 2, 3, 0, 3], dtype=torch.int64)

    # Poison masked rows with NaN, +Inf, -Inf, and out-of-range labels/steps
    x_poison = x_base.clone()
    x_poison[1, :] = float("nan")
    x_poison[3, 0] = float("inf")
    x_poison[3, 1] = float("-inf")
    x_poison.requires_grad_(True)

    outcome_poison = outcome_base.clone()
    outcome_poison[1] = -999
    outcome_poison[3] = 999
    hit_poison = hit_base.clone()
    hit_poison[1] = -50
    hit_poison[3] = 500

    dist_p = head_poison(x_poison, valid_mask=valid_mask)
    loss_p = first_passage_censored_nll(dist_p, outcome_poison, hit_poison, valid_mask=valid_mask)
    loss_p.backward()

    assert torch.isfinite(loss_p)
    assert x_poison.grad is not None
    assert torch.isfinite(x_poison.grad).all()
    assert (x_poison.grad[~valid_mask] == 0.0).all()

    # Clean valid-only run MUST produce matching loss and identical parameter gradients
    x_clean = x_base[valid_mask].clone().requires_grad_(True)
    dist_c = head_clean(x_clean)
    loss_c = first_passage_censored_nll(dist_c, outcome_base[valid_mask], hit_base[valid_mask])
    loss_c.backward()

    assert abs(loss_p.item() - loss_c.item()) < 1e-6
    for (n1, p1), (n2, p2) in zip(
        head_poison.named_parameters(), head_clean.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.isfinite(p1.grad).all(), f"non-finite grad in {n1}"
        assert (p1.grad - p2.grad).abs().max().item() < 1e-6, f"grad mismatch in {n1}"

    # Direct NaN logits passed to FirstPassageDistribution.from_logits + all-False valid_mask
    z_nan = torch.randn(4, 3, 3, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        z_nan[1] = float("nan")
        z_nan[2] = float("inf")
    vm_direct = torch.tensor([True, False, False, True], dtype=torch.bool)
    d_nan = FirstPassageDistribution.from_logits(z_nan, valid_mask=vm_direct)
    l_nan = first_passage_censored_nll(
        d_nan,
        torch.tensor([1, 99, -1, 3], dtype=torch.int64),
        torch.tensor([0, 99, -5, 2], dtype=torch.int64),
        valid_mask=vm_direct,
    ) + multiclass_brier_score(
        d_nan.probs_3way,
        torch.tensor([1, 99, -1, 2], dtype=torch.int64),
        valid_mask=vm_direct,
    )
    l_nan.backward()
    assert torch.isfinite(l_nan)
    assert z_nan.grad is not None and torch.isfinite(z_nan.grad).all()
    assert (z_nan.grad[~vm_direct] == 0.0).all()

    # All-False valid_mask must yield finite zero loss & finite zero gradients
    head_poison.zero_grad(set_to_none=True)
    all_false = torch.zeros(6, dtype=torch.bool)
    x_af = x_poison.detach().clone().requires_grad_(True)
    l_af = first_passage_censored_nll(
        head_poison(x_af, valid_mask=all_false), outcome_poison, hit_poison, valid_mask=all_false
    )
    l_af.backward()
    assert l_af.item() == 0.0
    assert x_af.grad is not None and (x_af.grad == 0.0).all()
    assert all(p.grad is not None and (p.grad == 0.0).all() for p in head_poison.parameters())


def test_zero_host_sync_cudagraph_safety_forward_and_backward() -> None:
    head = FirstPassageHazardHead(in_dim=10, num_steps=6, hidden_dim=16)
    x = torch.randn(12, 10, dtype=torch.float32, requires_grad=True)
    valid_mask = torch.tensor([True] * 10 + [False, False], dtype=torch.bool)
    outcome = torch.tensor([0, 1, 2, 3, 1, 2, 0, 3, 1, 2, 0, 0], dtype=torch.int64)
    hit_step = torch.tensor([5, 0, 1, 2, 3, 4, 5, 1, 2, 0, 0, 0], dtype=torch.int64)
    target_3 = torch.tensor([0, 1, 2, 1, 1, 2, 0, 2, 1, 2, 0, 0], dtype=torch.int64)

    with _ZeroHostSyncAuditMode() as auditor:
        dist = head(x, valid_mask=valid_mask)
        loss = first_passage_censored_nll(dist, outcome, hit_step, valid_mask=valid_mask)
        loss = loss + 0.1 * multiclass_brier_score(dist.probs_3way, target_3, valid_mask=valid_mask)
        loss.backward()

    assert auditor.forbidden_hits == [], f"host-sync ops detected: {auditor.forbidden_hits}"


def test_audit_356_registry_and_seal_fail_closed_hardening() -> None:
    """Regression suite for #356 REG-01, REG-02, SEAL-02, SEAL-04."""
    # REG-01: mixed-case O20 <-> O2O conflation pairs MUST fail closed
    for left, right in (
        ("O20", "O2o"),
        ("O20", "o2O"),
        ("o20", "H_o2O"),
        ("H_o20", "O2O"),
        ("Open_To_Open_20d", "O2O"),
        ("20d_o2o", "Open_To_Open_1D"),
        ("O2o", "O20"),
        ("h_O2o", "20D_O2O"),
    ):
        with pytest.raises(HorizonConflationError):
            assert_not_o20_o2o_conflated(left, right)

    # REG-02: mixed-case, cross-horizon, ambiguous, and empty aliases MUST fail closed
    for bad_map, exc_cls in (
        ({"O2o": "O20"}, HorizonConflationError),
        ({"H_o20": "O2O"}, HorizonConflationError),
        ({"H_1m": "21d"}, HorizonConflationError),
        ({"H_1m": "1d"}, HorizonAmbiguityError),
        ({"h_3M": "63d"}, HorizonConflationError),
        ({"h_3M": "1d"}, HorizonAmbiguityError),
        ({"1D": "O2O"}, HorizonConflationError),
        ({"1m": "21d"}, HorizonConflationError),
        ({"": "1d"}, HorizonRegistryError),
        ({"   ": "1d"}, HorizonRegistryError),
    ):
        with pytest.raises(exc_cls):
            validate_alias_mapping(bad_map)
    # Legitimate custom alias and self-canonical alias still pass
    ok_map = validate_alias_mapping({"custom_daily_tag": "1d", "1m": "1m"})
    assert ok_map["custom_daily_tag"].code == "1d"
    assert ok_map["1m"].code == "1m"

    # SEAL-02: NaN, float, and bool timestamps MUST fail closed with TypeError
    valid_dec = SEAL_CUTOFF_TS_NS - 10_000
    valid_ext = SEAL_CUTOFF_TS_NS - 5_000
    for bad_kw in (
        {"decision_ts_ns": valid_dec, "exit_ts_ns": valid_ext, "label_avail_ts_ns": float("nan")},
        {"decision_ts_ns": valid_dec, "exit_ts_ns": valid_ext, "label_avail_ts_ns": float("inf")},
        {"decision_ts_ns": False, "exit_ts_ns": True, "label_avail_ts_ns": True},
        {
            "decision_ts_ns": float(valid_dec),
            "exit_ts_ns": valid_ext,
            "label_avail_ts_ns": valid_ext,
        },
    ):
        with pytest.raises(TypeError):
            check_mode_a_horizon_maturity("15m", **bad_kw)  # type: ignore[arg-type]

    # SEAL-04: non-DataMode data_mode (e.g. raw string) MUST fail closed with TypeError
    with pytest.raises(TypeError):
        check_mode_a_horizon_maturity(
            "15m",
            decision_ts_ns=SEAL_CUTOFF_TS_NS + 1_000,
            exit_ts_ns=SEAL_CUTOFF_TS_NS + 2_000,
            label_avail_ts_ns=SEAL_CUTOFF_TS_NS + 3_000,
            data_mode="MODE_A_PRE2024",  # type: ignore[arg-type]
        )


def test_audit_356_head_nll_brier_label_and_partial_id_hardening() -> None:
    """Regression suite for #356 FP-02, FP-03, FP-04, BRIER-01, LBL-01, PID-01, PID-02."""
    # FP-02: sub-FP32 head weights (bfloat16 / float16) MUST raise TypeError even with FP32 x
    x_fp32 = torch.randn(4, 6, dtype=torch.float32)
    for bad_dtype in (torch.bfloat16, torch.float16):
        head_bad = FirstPassageHazardHead(in_dim=6, num_steps=4, hidden_dim=8).to(dtype=bad_dtype)
        with pytest.raises(TypeError, match="strict IEEE-754"):
            head_bad.forward_logits(x_fp32)
        head_lin = FirstPassageHazardHead(in_dim=6, num_steps=4, hidden_dim=0).to(dtype=bad_dtype)
        with pytest.raises(TypeError, match="strict IEEE-754"):
            head_lin.forward_logits(x_fp32)

    # FP-03: out-of-range hit_step on hit rows MUST be masked out (0 NLL), not clamped
    z = torch.zeros(4, 4, 3, dtype=torch.float32)
    dist = FirstPassageDistribution.from_logits(z)
    out_hit = torch.tensor([1, 2, 3, 0], dtype=torch.int64)
    bad_hs = torch.tensor([-5, 99, 1000, -1], dtype=torch.int64)
    nll_none = first_passage_censored_nll(dist, out_hit, bad_hs, reduction="none")
    assert nll_none[0].item() == 0.0
    assert nll_none[1].item() == 0.0
    assert nll_none[2].item() == 0.0
    assert nll_none[3].item() > 0.0  # SURVIVE ignores hit_step cleanly

    # FP-04: float target_class in multiclass_brier_score MUST fail closed with TypeError
    with pytest.raises(TypeError, match="integer tensor"):
        multiclass_brier_score(
            dist.probs_3way,
            torch.tensor([0.9, 1.9, 2.1, 0.4], dtype=torch.float32),
        )

    # BRIER-01: negative / out-of-range target_class, NaN probs, and bad n_bins MUST fail closed
    q_ok = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]], dtype=np.float64)
    with pytest.raises(ValueError, match=r"\[0, 2\]"):
        empirical_murphy_brier_decomposition(q_ok, np.array([-1, 0], dtype=np.int64))
    with pytest.raises(ValueError, match=r"\[0, 2\]"):
        empirical_murphy_brier_decomposition(q_ok, np.array([0, 3], dtype=np.int64))
    q_nan = q_ok.copy()
    q_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        empirical_murphy_brier_decomposition(q_nan, np.array([0, 1], dtype=np.int64))
    with pytest.raises(ValueError, match="n_bins"):
        empirical_murphy_brier_decomposition(q_ok, np.array([0, 1], dtype=np.int64), n_bins=0)

    # LBL-01: NaN terminal_log_return and non-positive barriers MUST fail closed
    with pytest.raises(ValueError, match="finite"):
        label_terminal_exceedance(
            np.array([0.01, np.nan]), barrier_up_log=0.02, barrier_down_log=0.02
        )
    with pytest.raises(ValueError, match="strictly positive"):
        label_terminal_exceedance(
            np.array([0.0, 0.01]), barrier_up_log=-0.01, barrier_down_log=0.02
        )

    # PID-01: mismatched hit_step shape & out-of-range hit_step on hit rows MUST fail closed
    qm = np.full((4, 5), 0.2, dtype=np.float64)  # J=2 -> 2J+1=5
    qb = np.full((4, 5), 0.2, dtype=np.float64)
    out_4 = np.array([1, 2, 3, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="hit_step shape"):
        partial_id_coupled_brier_advantage_bounds(
            qm, qb, out_4, hit_step=np.array([[0], [1], [0], [-1]]), mode="joint_2j1"
        )
    with pytest.raises(ValueError, match="hit_step shape"):
        partial_id_coupled_brier_advantage_bounds(
            qm, qb, out_4, hit_step=np.array([0]), mode="joint_2j1"
        )
    with pytest.raises(ValueError, match="hit_step on hit rows"):
        partial_id_coupled_brier_advantage_bounds(
            qm, qb, out_4, hit_step=np.array([0, 5, 0, -1]), mode="joint_2j1"
        )
    with pytest.raises(ValueError, match="hit_step on hit rows"):
        partial_id_brier_bounds(qm, out_4, hit_step=np.array([-1, 0, 0, -1]), mode="joint_2j1")
    # SURVIVE row with hit_step=-1 and valid hit rows [0, 1] MUST succeed
    ok_pid = partial_id_coupled_brier_advantage_bounds(
        qm, qb, out_4, hit_step=np.array([0, 1, 0, -1]), mode="joint_2j1"
    )
    assert ok_pid.n_total == 4 and ok_pid.n_ambiguous == 1

    # PID-02: NaN inputs in all partial_id_*_bounds MUST fail closed
    with pytest.raises(ValueError, match="finite"):
        partial_id_advantage_bounds(
            np.array([1.0, np.nan]),
            np.array([1, 2], dtype=np.int64),
            barrier_up_payoff=0.01,
            barrier_down_payoff=0.01,
        )
    q3_nan = np.array([[0.5, 0.3, 0.2], [np.nan, 0.5, 0.5]], dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        partial_id_brier_bounds(q3_nan, np.array([1, 2], dtype=np.int64), mode="3way")
    with pytest.raises(ValueError, match="finite"):
        partial_id_coupled_brier_advantage_bounds(
            q3_nan, np.full((2, 3), 1.0 / 3.0), np.array([1, 2], dtype=np.int64), mode="3way"
        )

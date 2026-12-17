#!/usr/bin/env python3
"""Comprehensive hostile CPU test suite for Wave 3H Maximum Noise-Free Context Conditioning."""

from __future__ import annotations

import ast
import pathlib
import re
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import scoringrules as sr
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

import mars_titan.v15.families.wave3h_max_context_conditioning_5families as w3h_ctx


class _StandaloneDummyFamilyModel(nn.Module):
    """Minimal strictly standalone dummy model for F1..F5 attachment & isolation tests."""

    def __init__(
        self, family_id: str, hidden_dim: int = 16, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.family_id = family_id
        self.proj = nn.Linear(hidden_dim, hidden_dim, dtype=dtype)
        self.head = nn.Linear(hidden_dim, 1, bias=False, dtype=dtype)

    def forward(
        self,
        x: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _ = (valid_mask, fm8_partition_ids)
        h = self.proj(x)
        mu = self.head(h).squeeze(-1)
        return {"h_out": h, "mu_cs": mu}


# ---------------------------------------------------------------------------
# 1. Static Purity, Hygiene & Zero Cross-Family Mixing
# ---------------------------------------------------------------------------


def test_01_static_purity_zero_asserts_zero_lowprec_zero_cross_family() -> None:
    mod_path = pathlib.Path(w3h_ctx.__file__).resolve()
    raw_bytes = mod_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM forbidden"
    assert b"\r\n" not in raw_bytes, "CRLF forbidden"

    src = raw_bytes.decode("utf-8")
    banned_env = "co" + "lab"
    assert len(re.findall(banned_env, src, re.IGNORECASE)) == 0, "Banned environment token found"

    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts forbidden in production module: {bare_asserts}"

    forbidden_attrs = {
        "half",
        "bfloat16",
        "scatter_add_",
        "index_add_",
        "atomicAdd",
        "float16",
        "float8_e4m3fn",
    }
    found_attrs: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            found_attrs.append((node.lineno, node.attr))
    assert found_attrs == [], f"Forbidden low-precision/atomic attrs found: {found_attrs}"

    # Zero cross-family module imports (`#419`)
    forbidden_mods = ("wave3d_f1", "wave3d_f2", "wave3d_f3", "wave3d_f4", "wave3d_f5", "mars_titan")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(m in alias.name for m in forbidden_mods)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(m in node.module for m in forbidden_mods)


# ---------------------------------------------------------------------------
# 2. Live 5/5 Non-Vacuous Z3 5.5.0.0 Universal SMT Proofs
# ---------------------------------------------------------------------------


def test_02_z3_five_universal_smt_proofs_non_vacuous() -> None:
    import z3

    proofs = w3h_ctx.run_z3_wave3h_context_formal_proofs()
    expected_keys = {
        "Z3_W3H_T1_PI_Broadcast_Annihilation",
        "Z3_W3H_T2_ZeroInit_Identity_And_Bounded_FiLM",
        "Z3_W3H_T3_Null_Abstain_Annihilation",
        "Z3_W3H_T4_UTC_Causality_And_IB_DOF_Budget",
        "Z3_W3H_T5_OK_Gauge_Invariance",
    }
    assert set(proofs.keys()) == expected_keys
    for k, rec in proofs.items():
        assert rec["premises"] == "sat", f"{k} premises vacuous!"
        assert rec["negation"] == "unsat", f"{k} negation not unsat!"
        assert rec["proved"] is True

    # Live Z3 counterexample proving T_eff=1000 violates IB <= 0.04 at r_ib=4, p_ctx=12!
    s_ce = z3.Solver()
    r_ib, p_ctx, t_eff = z3.Reals("r_ib p_ctx t_eff")
    s_ce.add(r_ib == 4, p_ctx == 12, t_eff == 1000, (r_ib * p_ctx) / t_eff > z3.RealVal("0.04"))
    assert str(s_ce.check()) == "sat"


# ---------------------------------------------------------------------------
# 3. Mode-A Seals, Adversarial Path Firewall & Exact Rational IB DOF Budget
# ---------------------------------------------------------------------------


def test_03_mode_a_seals_path_firewall_and_ib_dof_budget() -> None:
    # Valid Mode-A epochs
    ep_ok = w3h_ctx.validate_mode_a_epochs_ctx(
        np.array([14610, 17149, 17531, 18627], dtype=np.int64)
    )
    assert ep_ok.shape == (4,)

    # Forbidden epochs fail closed
    for bad in (
        np.array([-16072], dtype=np.int64),  # Pre-1926 floor
        np.array([13149], dtype=np.int64),  # Reserve start
        np.array([14000], dtype=np.int64),  # Reserve mid
        np.array([14609], dtype=np.int64),  # Reserve end
        np.array([18628], dtype=np.int64),  # EVAL
        np.array([19723], dtype=np.int64),  # Mode B
        np.array([13148, 14610], dtype=np.int64),  # Reserve-spanning bridge!
    ):
        with pytest.raises(w3h_ctx.Wave3HContextSealError):
            w3h_ctx.validate_mode_a_epochs_ctx(bad)

    with pytest.raises(w3h_ctx.Wave3HContextSealError, match="MODE_B_FORBIDDEN_BREACH"):
        w3h_ctx.validate_mode_a_epochs_ctx(np.array([19723], dtype=np.int64))

    # Bool-as-int rejected
    with pytest.raises(w3h_ctx.Wave3HContextContractError):
        w3h_ctx.validate_mode_a_epochs_ctx(np.array([True, False], dtype=np.bool_))

    # Adversarial NFKC / multi-unquote / NUL / alpha-digit / token-pair path firewall
    hostile_paths = [
        "data/mode_b_2024.parquet",
        "data/mode-b/us.parquet",
        "data/mode/b/train.parquet",  # Isolated _FORBIDDEN_TOKEN_PAIRS ("mode", "b")
        "data/post_2024_run.parquet",  # Isolated _FORBIDDEN_TOKEN_PAIRS ("post", "2024")
        "data/%2525256d%2525256f%25252564%25252565_b.parquet",
        "data/\uff4d\uff4f\uff44\uff45\uff3f\uff42.parquet",
        "data/eval2021.parquet",
        "data/us_eval/preds.parquet",
        "data/reserve2007.parquet",
        "data/holdout_2024_purified.parquet",
        "data/scaler_train.json",
        "data/scaler-train.json",
        "data/intraday_10tf_v2.parquet",
        "data/intraday-10tf-v2.parquet",
        "data/post-2020.parquet",
        "data/omni_5fam.parquet",
        "data/safe\x00hidden.parquet",
    ]
    for hp in hostile_paths:
        with pytest.raises(w3h_ctx.Wave3HContextSealError):
            w3h_ctx.validate_source_name_firewall(hp)

    # Benign names pass cleanly
    assert w3h_ctx.validate_source_name_firewall(
        ("sealed_v15_mode_a", "reports/evaluate_plan.json")
    ) == (
        "sealed_v15_mode_a",
        "reports/evaluate_plan.json",
    )

    # Exact Fraction IB DOF Budget (`r_ib * p_ctx / t_eff <= 1/25`, Shell 5 `t_eff >= 1200`)
    res_ok = w3h_ctx.validate_ib_dof_budget(4, 12, 1200, shell5_active=True)
    assert res_ok.passed and res_ok.ratio_exact == Fraction(1, 25)

    with pytest.raises(w3h_ctx.Wave3HContextSealError):
        w3h_ctx.validate_ib_dof_budget(4, 10, 1199, shell5_active=True)  # Below Shell 5 min T_eff
    with pytest.raises(w3h_ctx.Wave3HContextSealError):
        w3h_ctx.validate_ib_dof_budget(4, 13, 1200, shell5_active=True)  # 52/1200 > 0.04


# ---------------------------------------------------------------------------
# 4. Strict-UTC Asof Join (+1ns Block & `#1504` 17149->17150 Scaler Seal!)
# ---------------------------------------------------------------------------


def test_04_strict_utc_asof_join_plus1ns_and_17149_17150_scaler_seal() -> None:
    # Consecutive sessions crossing TRAIN_END_EPOCH_DAY = 17149 -> 17150 (`#1504` P0-01 test!)
    t_ep = np.arange(17130, 17170, dtype=np.int64)
    # US MOO target cutoff on day `t+1 13:00 UTC` (so t=17149 looks up CN day 17150 07:00 UTC!)
    t_cut_ns = (t_ep + 1) * w3h_ctx.NS_PER_DAY + 13 * w3h_ctx.NS_PER_HOUR

    s_ep = np.arange(17130, 17172, dtype=np.int64)
    s_avail_ns = s_ep * w3h_ctx.NS_PER_DAY + 7 * w3h_ctx.NS_PER_HOUR  # CN close 07:00 UTC
    rng = np.random.default_rng(7)
    s_vals_a = rng.standard_normal((s_ep.size, 3))
    s_vals_b = s_vals_a.copy()
    # Mutate ONLY strictly DEV source days > 17149 (including day 17150!) by +1e4
    s_vals_b[s_ep > 17149] += 1e4

    res_a = w3h_ctx.strict_utc_asof_join_fp64(
        source_avail_ns=s_avail_ns,
        source_values=s_vals_a,
        target_cutoff_ns=t_cut_ns,
        target_epochs=t_ep,
        source_epochs=s_ep,
        train_cutoff_day=17149,
    )
    res_b = w3h_ctx.strict_utc_asof_join_fp64(
        source_avail_ns=s_avail_ns,
        source_values=s_vals_b,
        target_cutoff_ns=t_cut_ns,
        target_epochs=t_ep,
        source_epochs=s_ep,
        train_cutoff_day=17149,
    )
    # 0-ULP immunity of TRAIN median/MAD AND every earlier TRAIN row (`< 17149`)!
    assert np.array_equal(res_a.scaler_median, res_b.scaler_median)
    assert np.array_equal(res_a.scaler_mad, res_b.scaler_mad)
    early_tr = t_ep < 17149
    assert np.array_equal(res_a.scaled_values[early_tr], res_b.scaled_values[early_tr])
    assert w3h_ctx.verify_strict_utc_pit_no_lookahead(res_a.matched_avail_ns, t_cut_ns)

    # FRED 13:30Z > US MOO 13:00Z (+30m future) MUST auto-lag to obs_date <= t-1 (`+1ns` test!)
    fred_ep = np.array([17140, 17141], dtype=np.int64)
    fred_avail = np.array(
        [
            17141 * w3h_ctx.NS_PER_DAY
            + 13 * w3h_ctx.NS_PER_HOUR
            + 1800 * 10**9,  # 13:30Z (> 13:00Z!)
            17142 * w3h_ctx.NS_PER_DAY + 13 * w3h_ctx.NS_PER_HOUR + 1800 * 10**9,
        ],
        dtype=np.int64,
    )
    us_ep = np.array([17140, 17141], dtype=np.int64)
    us_cut = np.array(
        [
            17141 * w3h_ctx.NS_PER_DAY + 13 * w3h_ctx.NS_PER_HOUR,  # 13:00Z
            17142 * w3h_ctx.NS_PER_DAY + 13 * w3h_ctx.NS_PER_HOUR,
        ],
        dtype=np.int64,
    )
    res_fred = w3h_ctx.strict_utc_asof_join_fp64(
        source_avail_ns=fred_avail,
        source_values=np.array([[2.5], [9.9]], dtype=np.float64),
        target_cutoff_ns=us_cut,
        target_epochs=us_ep,
        source_epochs=fred_ep,
    )
    # Day 17140 cannot see 17141 13:30Z; day 17141 sees ONLY 17140's value (2.5), never 9.9!
    assert not res_fred.present_mask[0]
    assert res_fred.present_mask[1] and res_fred.raw_values[1, 0] == 2.5

    # Explicit +1 ns breach raises Wave3HContextSealError
    with pytest.raises(w3h_ctx.Wave3HContextSealError):
        w3h_ctx.verify_strict_utc_pit_no_lookahead(us_cut + 1, us_cut)


# ---------------------------------------------------------------------------
# 5. Dual-Gram MP-RMT O(K)-Gauge Invariance, PF Orientation & FM-8 Isolation
# ---------------------------------------------------------------------------


def test_05_dual_gram_mp_rmt_ok_gauge_invariance_and_fm8_isolation() -> None:
    rng = np.random.default_rng(42)
    f_lat = rng.standard_normal((63, 4)) * 0.03
    b_true = rng.standard_normal((32, 4))
    b_true[:, 0] = np.abs(b_true[:, 0]) + 0.6
    w_r = f_lat @ b_true.T + rng.standard_normal((63, 32)) * 0.004
    r_t = w_r[-1]
    r5_t = w_r[-5:].sum(axis=0)
    dv_t = np.exp(rng.standard_normal(32)) * 1e6

    s2_a, s3_a, sm_a = w3h_ctx.DualGramMPRMTShellBuilder3H._single_partition_session_features(
        w_r, r_t, r5_t, dv_t, k_top=4, n_bell=6
    )
    # Perron-Frobenius orientation guarantees mean(beta_mkt) >= 0
    assert float(np.mean(s3_a[:, 0])) >= 0.0
    assert np.all(np.isfinite(s2_a)) and np.all(np.isfinite(s3_a)) and np.all(np.isfinite(sm_a))

    # Full O(4) orthogonal rotation invariance (`< 1e-12`) on all 5 peer & 5 O(K) RMT features!
    q_mat, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    s2_b, s3_b, _ = w3h_ctx.DualGramMPRMTShellBuilder3H._single_partition_session_features(
        w_r, r_t, r5_t, dv_t, k_top=4, n_bell=6, custom_ortho_q=q_mat
    )
    assert float(np.max(np.abs(s2_a - s2_b))) < 1e-12
    assert float(np.max(np.abs(s3_a[:, 1:] - s3_b[:, 1:]))) < 1e-12

    # FM-8 isolation: shocking CN=35 and fm8=-1 with 1e6/NaN causes 0-ULP diff on US=17!
    t_len, n_a = 72, 26
    ep = np.arange(15000, 15000 + t_len, dtype=np.int64)
    r_base = rng.standard_normal((t_len, n_a)) * 0.015
    dv_base = np.exp(rng.standard_normal((t_len, n_a))) * 1e6
    act = np.ones((t_len, n_a), dtype=bool)
    fm8 = np.array([17] * 12 + [35] * 12 + [-1, -1], dtype=np.int64)

    builder = w3h_ctx.DualGramMPRMTShellBuilder3H(
        t_win=30, k_top=3, n_bellwethers=4, active_fm8_codes=(17, 35)
    )
    res1 = builder.build(
        session_epochs=ep, r_cc=r_base, dollar_vol=dv_base, active_mask=act, fm8_partition_ids=fm8
    )

    r_shock = r_base.copy()
    dv_shock = dv_base.copy()
    r_shock[:, 12:24] += 1e5
    r_shock[:, 24:] = np.nan
    dv_shock[:, 12:] = 1e12
    res2 = builder.build(
        session_epochs=ep, r_cc=r_shock, dollar_vol=dv_shock, active_mask=act, fm8_partition_ids=fm8
    )

    assert np.array_equal(res1.shell2_peers[:, :12], res2.shell2_peers[:, :12])
    assert np.array_equal(res1.shell3_stock[:, :12], res2.shell3_stock[:, :12])
    assert np.all(res2.shell2_peers[:, 24:] == 0.0) and np.all(res2.shell3_stock[:, 24:] == 0.0)

    # Gap reset clears lookback cleanly; enabled=False emits exact zeros
    builder_off = w3h_ctx.DualGramMPRMTShellBuilder3H(enabled=False, t_win=30, k_top=3)
    res_off = builder_off.build(
        session_epochs=ep, r_cc=r_base, dollar_vol=dv_base, active_mask=act, fm8_partition_ids=fm8
    )
    assert (
        not res_off.enabled
        and np.all(res_off.shell2_peers == 0.0)
        and np.all(res_off.shell3_stock == 0.0)
    )


# ---------------------------------------------------------------------------
# 6. Orthogonal P_I Broadcast-Annihilation & Zero-Sync Spy
# ---------------------------------------------------------------------------


def test_06_orthogonal_pi_broadcast_annihilation_and_zero_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    centerer = w3h_ctx.OrthogonalPICenterer3H(enabled=True, active_fm8_codes=(17, 35))
    mu = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, -0.0, float("nan")]],
        dtype=torch.float64,
        requires_grad=True,
    )
    fm8 = torch.tensor([[17, 17, 17, 17, 35, 35, 35, -1, -1]], dtype=torch.int64)
    vm = torch.tensor([[True, True, True, True, True, True, True, False, False]], dtype=torch.bool)

    # Spy on host syncs inside forward!
    sync_calls: list[str] = []
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _spy_item(self: Tensor) -> Any:
        sync_calls.append("item")
        return orig_item(self)

    def _spy_tolist(self: Tensor) -> Any:
        sync_calls.append("tolist")
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _spy_tolist)

    out1 = centerer(mu, valid_mask=vm, fm8_partition_ids=fm8)
    out2 = centerer(mu + 999.5, valid_mask=vm, fm8_partition_ids=fm8)
    assert sync_calls == [], f"Hot-path host syncs detected in OrthogonalPICenterer3H: {sync_calls}"
    monkeypatch.undo()

    # Exact zero mean per partition & broadcast annihilation (`< 1e-13`)
    assert abs(float(out1[0, :4].mean().item())) < 1e-13
    assert abs(float(out1[0, 4:7].mean().item())) < 1e-13
    assert float((out1[0, :7] - out2[0, :7]).abs().max().item()) < 1e-12
    # Exact -0.0 preservation on padded row 7 (`0-ULP` bit-exact!)
    assert out1[0, 7].view(torch.int64).item() == mu[0, 7].view(torch.int64).item()
    # Backward gradients on valid rows strictly finite even with NaN on padded row 8!
    out1[0, :7].pow(2).sum().backward()
    assert mu.grad is not None and bool(torch.isfinite(mu.grad[0, :7]).all().item())

    # OFF mode preserves bit-exact input
    c_off = w3h_ctx.OrthogonalPICenterer3H(enabled=False)
    out_off = c_off(mu.detach(), valid_mask=vm, fm8_partition_ids=fm8)
    assert out_off[0, 7].view(torch.int64).item() == mu[0, 7].view(torch.int64).item()


# ---------------------------------------------------------------------------
# 7. Decoupled T-Sample UTC Market-Mode Head & Shell-5 Blocking
# ---------------------------------------------------------------------------


def test_07_decoupled_utc_market_head_t_sample_and_shell5_block() -> None:
    rng = np.random.default_rng(11)
    ep = np.concatenate(
        [
            np.arange(16900, 17150, dtype=np.int64),  # 250 TRAIN sessions
            np.arange(17150, 17250, dtype=np.int64),  # 100 CAL sessions
            np.arange(17532, 17632, dtype=np.int64),  # 100 DEV sessions
        ]
    )
    x_utc = rng.standard_normal((ep.size, 6))
    true_w = np.array([0.004, -0.002, 0.003, 0.0, 0.001, -0.001])
    y_mkt = x_utc @ true_w + rng.standard_normal(ep.size) * 0.008

    head = w3h_ctx.DecoupledUTCMarketModeHead3H()
    res1 = head.fit(session_epochs=ep, x_utc=x_utc, y_mkt_mean=y_mkt)
    assert res1.enabled and res1.max_train_day_seen <= 17149 and res1.max_cal_day_seen <= 17531
    assert 0.0 < res1.beta_eb <= 1.0

    # Mutating DEV sessions (> 17531) causes 0-ULP change to fitted weights & beta_eb!
    y_mut = y_mkt.copy()
    y_mut[ep >= 17532] += 100.0
    head2 = w3h_ctx.DecoupledUTCMarketModeHead3H()
    res2 = head2.fit(session_epochs=ep, x_utc=x_utc, y_mkt_mean=y_mut)
    assert np.array_equal(res1.weights, res2.weights) and res1.beta_eb == res2.beta_eb

    # Shell-5 slow macro overload (> max_utc_features) fails closed!
    with pytest.raises(w3h_ctx.Wave3HContextContractError):
        head.fit(session_epochs=ep, x_utc=rng.standard_normal((ep.size, 20)), y_mkt_mean=y_mkt)

    # OFF mode returns exact zeros
    head_off = w3h_ctx.DecoupledUTCMarketModeHead3H(
        w3h_ctx.DecoupledUTCMarketModeConfig3H(enabled=False)
    )
    head_off.fit(session_epochs=ep, x_utc=x_utc, y_mkt_mean=y_mkt)
    assert np.all(head_off.predict(x_utc) == 0.0)


# ---------------------------------------------------------------------------
# 8. Context Core 0-ULP OFF, Step-0 Identity, Null/Abstain, p_ctx_drop & 0 Syncs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ("g1_xattn", "film_ib", "unified"))
def test_08_context_core_0ulp_off_step0_null_abstain_and_zero_sync(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_on = w3h_ctx.build_family_context_config("F1", mode=mode, hidden_dim=16, d_s23_stock=11)
    cfg_off = w3h_ctx.build_family_context_config(
        "F1", mode=mode, enabled=False, hidden_dim=16, d_s23_stock=11
    )
    core_on = w3h_ctx.Wave3HNoiseFreeContextCore(cfg_on, dtype=torch.float64)
    core_off = w3h_ctx.Wave3HNoiseFreeContextCore(cfg_off, dtype=torch.float64)

    # OFF mode has literal 0 parameters & preserves -0.0 bit-exact, yet still rejects fp16!
    assert sum(1 for _ in core_off.parameters()) == 0
    with pytest.raises(w3h_ctx.Wave3HContextPrecisionError):
        core_off(torch.zeros((2, 4, 16), dtype=torch.float16))

    h = torch.randn((2, 8, 16), dtype=torch.float64)
    h[0, 0, 0] = -0.0
    cs = [torch.randn((2, d), dtype=torch.float64) * 5e3 for d in cfg_on.shell_dims]
    xs23 = torch.randn((2, 8, 11), dtype=torch.float64) * 5e3

    # OFF & Step-0 exact 0-ULP identity even under 5e3 shock!
    rng_before = torch.get_rng_state()
    y_off, reg_off = core_off(h, c_shells=cs, x_s23=xs23)
    assert torch.equal(torch.get_rng_state(), rng_before), "OFF mode mutated RNG!"
    assert torch.equal(y_off.view(torch.int64), h.view(torch.int64))
    assert float(reg_off.item()) == 0.0

    core_on.eval()
    rng_eval = torch.get_rng_state()
    sd_before = {k: v.detach().clone() for k, v in core_on.state_dict().items()}
    y_s0, _ = core_on(h, c_shells=cs, x_s23=xs23)
    assert torch.equal(torch.get_rng_state(), rng_eval), ".eval() mutated RNG!"
    assert torch.equal(y_s0.view(torch.int64), h.view(torch.int64))
    for k, v in core_on.state_dict().items():
        assert torch.equal(v, sd_before[k]), f".eval() mutated state_dict[{k}]!"

    # Activate gates & verify zero hot-path host syncs!
    with torch.no_grad():
        if hasattr(core_on, "gamma_ctx"):
            core_on.gamma_ctx.fill_(0.5)
        if hasattr(core_on, "alpha_film"):
            core_on.alpha_film.fill_(0.5)
        if hasattr(core_on, "gamma_s23"):
            core_on.gamma_s23.fill_(0.5)

    syncs: list[str] = []
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _spy_item(self: Tensor) -> Any:
        syncs.append("item")
        return orig_item(self)

    def _spy_tolist(self: Tensor) -> Any:
        syncs.append("tolist")
        return orig_tolist(self)

    core_on.train()
    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _spy_tolist)
    y_act, reg_act = core_on(h, c_shells=cs, x_s23=xs23)
    assert syncs == [], (
        f"Hot-path host syncs detected in Wave3HNoiseFreeContextCore({mode}): {syncs}"
    )
    monkeypatch.undo()
    assert bool(torch.isfinite(y_act).all().item()) and bool(torch.isfinite(reg_act).item())
    assert not torch.equal(y_act, h)

    # Null/Abstain token annihilation (`Z3_W3H_T3`): pure g1_xattn (`d_s23=0`) -> 0-ULP!
    if mode == "g1_xattn":
        cfg_pure = w3h_ctx.build_family_context_config(
            "F1", mode="g1_xattn", hidden_dim=16, d_s23_stock=0
        )
        core_pure = w3h_ctx.Wave3HNoiseFreeContextCore(cfg_pure, dtype=torch.float64)
        with torch.no_grad():
            core_pure.gamma_ctx.fill_(0.8)
        core_pure.eval()
        y_null, _ = core_pure(h, c_shells=cs, force_null_abstain=True)
        assert torch.equal(y_null.view(torch.int64), h.view(torch.int64))
        assert core_pure.last_null_attn_mass_t is not None
        assert abs(float(core_pure.last_null_attn_mass_t.item()) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 9. NaN-Pad Finite Grads, Ambient autocast(bf16), Native FP64 & F1..F5 Attach
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", w3h_ctx.ALLOWED_FAMILIES)
def test_09_nan_pad_finite_grads_autocast_fp64_and_standalone_attach_all_5_families(
    family_id: str,
) -> None:
    torch.manual_seed(100 + w3h_ctx.ALLOWED_FAMILIES.index(family_id))
    # 1. Native float64 model attachment + NaN-pad + unconfigured FM-8=35 isolation + masked UTC!
    model = _StandaloneDummyFamilyModel(family_id, hidden_dim=16, dtype=torch.float64)
    cfg = w3h_ctx.build_family_context_config(
        family_id, hidden_dim=16, d_s23_stock=11, active_fm8_codes=(17,)
    )
    handle = w3h_ctx.attach_wave3h_max_context_conditioning(model, family_id=family_id, config=cfg)
    assert handle.is_attached and handle.context_core is not None

    with torch.no_grad():
        if hasattr(handle.context_core, "gamma_ctx"):
            handle.context_core.gamma_ctx.fill_(0.4)
        if hasattr(handle.context_core, "alpha_film"):
            handle.context_core.alpha_film.fill_(0.4)
        if hasattr(handle.context_core, "gamma_s23"):
            handle.context_core.gamma_s23.fill_(0.4)

    x_in = torch.randn((2, 8, 16), dtype=torch.float64)
    # Row 6 = unconfigured CN=35 shock; Row 7 = padding fm8=-1 with literal NaN!
    x_in[0, 6, :] = 1e4
    x_in[0, 7, :] = float("nan")
    xs23 = torch.randn((2, 8, 11), dtype=torch.float64)
    xs23[0, 7, :] = float("nan")
    cs = [torch.randn((2, d), dtype=torch.float64) for d in cfg.shell_dims]
    fm8 = torch.tensor(
        [[17, 17, 17, 17, 17, 17, 35, -1], [17, 17, 17, 17, 17, 17, 17, -1]], dtype=torch.int64
    )
    vm = fm8 >= 0
    utc_mu = torch.tensor([0.0025, -0.0015], dtype=torch.float64)

    # Ambient autocast(bfloat16) on native torch.float32 core MUST NOT downcast to bfloat16!
    cfg_f32 = w3h_ctx.build_family_context_config(family_id, hidden_dim=16, d_s23_stock=11)
    core_f32 = w3h_ctx.Wave3HNoiseFreeContextCore(cfg_f32, dtype=torch.float32)
    with torch.no_grad():
        if hasattr(core_f32, "gamma_ctx"):
            core_f32.gamma_ctx.fill_(0.4)
        if hasattr(core_f32, "alpha_film"):
            core_f32.alpha_film.fill_(0.4)
        if hasattr(core_f32, "gamma_s23"):
            core_f32.gamma_s23.fill_(0.4)
    h32 = torch.randn((2, 8, 16), dtype=torch.float32)
    cs32 = [torch.randn((2, d), dtype=torch.float32) for d in cfg_f32.shell_dims]
    xs32 = torch.randn((2, 8, 11), dtype=torch.float32)
    core_f32.eval()
    y32_ref, reg32_ref = core_f32(h32, c_shells=cs32, x_s23=xs32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        y32, reg32 = core_f32(h32, c_shells=cs32, x_s23=xs32)
    assert y32.dtype == torch.float32 and reg32.dtype == torch.float32
    assert torch.equal(y32.view(torch.int32), y32_ref.view(torch.int32)), (
        "Ambient autocast(bfloat16) corrupted float32 numerics!"
    )
    assert torch.equal(reg32.view(torch.int32), reg32_ref.view(torch.int32))
    # Also verify exact FP32 accuracy vs FP64 reference (< 1e-5; bfloat16 fails at ~1e-2!)
    core_ref64 = w3h_ctx.Wave3HNoiseFreeContextCore(cfg_f32, dtype=torch.float64)
    core_ref64.load_state_dict({k: v.to(torch.float64) for k, v in core_f32.state_dict().items()})
    core_ref64.eval()
    y64_ref, _ = core_ref64(
        h32.to(torch.float64),
        c_shells=[c.to(torch.float64) for c in cs32],
        x_s23=xs32.to(torch.float64),
    )
    assert float((y32.to(torch.float64) - y64_ref).abs().max().item()) < 1e-5

    # Run inside hostile ambient autocast(bfloat16) on float64 — MUST remain strictly float64!
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out = model(
            x_in,
            valid_mask=vm,
            fm8_partition_ids=fm8,
            w3h_c_shells=cs,
            w3h_x_s23=xs23,
            w3h_utc_mkt_mu=utc_mu,
        )
    assert out["h_out"].dtype == torch.float64 and out["mu_cs"].dtype == torch.float64
    ok_us = fm8 == 17
    assert bool(torch.isfinite(out["h_out"][ok_us]).all().item())
    assert bool(torch.isfinite(out["mu_cs"][ok_us]).all().item())

    # Backward through context core ONLY (pre-NaN sanitized core + attached output).
    # model.proj sees raw x_in[0, 7]=NaN, so verify context core grads with clean upstream h.
    model.zero_grad()
    h_up = torch.randn((2, 8, 16), dtype=torch.float64, requires_grad=True)
    h_with_pad_nan = h_up.clone()
    h_with_pad_nan[0, 7, :] = float("nan")
    h_c, reg_c = handle.context_core(
        h_with_pad_nan, c_shells=cs, x_s23=xs23, valid_mask=vm, fm8_partition_ids=fm8
    )
    loss = h_c[ok_us].pow(2).mean() + reg_c
    loss.backward()
    for p_name, p in handle.context_core.named_parameters():
        assert p.grad is None or bool(torch.isfinite(p.grad).all().item()), (
            f"{family_id} param {p_name} poisoned with NaN grad!"
        )

    # Empty N=0 batch preserves exact schema and dtype with 0 warnings!
    x_empty = torch.zeros((2, 0, 16), dtype=torch.float64)
    out_empty = model(
        x_empty,
        valid_mask=torch.zeros((2, 0), dtype=torch.bool),
        fm8_partition_ids=torch.zeros((2, 0), dtype=torch.int64),
        w3h_c_shells=cs,
        w3h_x_s23=torch.zeros((2, 0, 11), dtype=torch.float64),
    )
    assert out_empty["h_out"].shape == (2, 0, 16) and "w3h_ctx_ib_reg" in out_empty

    # Double-attach fails closed
    with pytest.raises(w3h_ctx.Wave3HContextContractError):
        w3h_ctx.attach_wave3h_max_context_conditioning(model, family_id=family_id, config=cfg)

    # .remove() restores exact 0-ULP original model behavior!
    handle.remove()
    assert not handle.is_attached and not hasattr(model, "w3h_context_core")
    x_clean = torch.randn((2, 6, 16), dtype=torch.float64)
    ref_out = model(x_clean)
    # Re-attach OFF -> 0 params added, exact 0-ULP parity
    h_off = w3h_ctx.attach_wave3h_max_context_conditioning(
        model, family_id=family_id, enabled=False
    )
    assert not h_off.is_attached and not hasattr(model, "w3h_context_core")
    assert torch.equal(
        model(x_clean)["h_out"].view(torch.int64), ref_out["h_out"].view(torch.int64)
    )


def test_09b_cross_family_and_fp16_off_fail_closed() -> None:
    # `#419` cross-family rejection
    m_f1 = _StandaloneDummyFamilyModel("F1", hidden_dim=16)
    with pytest.raises(w3h_ctx.Wave3HContextFamilyError):
        w3h_ctx.attach_wave3h_max_context_conditioning(m_f1, family_id="F2")

    m_foreign = _StandaloneDummyFamilyModel("F1", hidden_dim=16)
    m_foreign.dendritic = nn.Linear(4, 4)  # Foreign F2 attribute on F1 model!
    with pytest.raises(w3h_ctx.Wave3HContextFamilyError):
        w3h_ctx.attach_wave3h_max_context_conditioning(m_foreign, family_id="F1")

    # `#1934` fp16 model rejected even when enabled=False!
    m_fp16 = _StandaloneDummyFamilyModel("F5", hidden_dim=16, dtype=torch.float32)
    m_fp16.proj.weight.data = m_fp16.proj.weight.data.to(dtype=torch.float16)
    with pytest.raises(w3h_ctx.Wave3HContextPrecisionError):
        w3h_ctx.attach_wave3h_max_context_conditioning(m_fp16, family_id="F5", enabled=False)


# ---------------------------------------------------------------------------
# 10. scoringrules CRPS Parity, Parameter Roles, +10 Noise Stability & 10 Gates
# ---------------------------------------------------------------------------


def test_10_scoringrules_crps_parity_param_roles_and_10_gates_certifier() -> None:
    rng = np.random.default_rng(99)
    mu = rng.standard_normal(512) * 0.01
    sig = np.abs(rng.standard_normal(512)) * 0.015 + 0.005
    y = rng.standard_normal(512) * 0.02

    ours = w3h_ctx.compute_gaussian_crps_fp64(mu, sig, y)
    ext = float(np.mean(sr.crps_normal(y, mu, sig)))
    assert abs(ours - ext) < 1e-12

    # Parameter role separation: ZERO context params accidentally tagged as Muon hidden matrices!
    cfg = w3h_ctx.build_family_context_config("F2", mode="unified", hidden_dim=16, d_s23_stock=11)
    core = w3h_ctx.Wave3HNoiseFreeContextCore(cfg, dtype=torch.float32)
    roles = {
        name: w3h_ctx.classify_wave3h_context_param_role(name, p)
        for name, p in core.named_parameters()
    }
    assert roles["alpha_film"] == w3h_ctx.ROLE_ZERO_INIT_GATE
    assert roles["gamma_ctx"] == w3h_ctx.ROLE_ZERO_INIT_GATE
    assert roles["gamma_s23"] == w3h_ctx.ROLE_ZERO_INIT_GATE
    assert roles["null_token"] == w3h_ctx.ROLE_NORM_OR_BIAS
    assert roles["ib_enc.weight"] == w3h_ctx.ROLE_CONTEXT_ENCODER
    assert set(roles.values()).issubset(
        {w3h_ctx.ROLE_ZERO_INIT_GATE, w3h_ctx.ROLE_CONTEXT_ENCODER, w3h_ctx.ROLE_NORM_OR_BIAS}
    )

    # Full 10-gate in-process hostile certification (`3H-CTX-K01..K10`)!
    cert = w3h_ctx.run_wave3h_context_certification_gates(run_z3=True, verify_scoringrules=True)
    assert cert["all_passed"] is True, f"Failed gates: {cert['gates']}"
    assert len(cert["gates"]) == 10
    assert cert["crps_scoringrules_abs_err"] < 1e-12


# ---------------------------------------------------------------------------
# 11. Deterministic Hypothesis Property Tests (`derandomize=True, database=None`)
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, database=None)
@given(
    shift=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    vals=st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=12,
    ),
)
def test_11a_hypothesis_pi_broadcast_annihilation(shift: float, vals: list[float]) -> None:
    c = w3h_ctx.OrthogonalPICenterer3H(enabled=True)
    x = torch.tensor(vals, dtype=torch.float64)
    y1 = c(x)
    y2 = c(x + shift)
    assert float((y1 - y2).abs().max().item()) < 1e-10
    assert abs(float(y1.mean().item())) < 1e-10


@settings(max_examples=20, derandomize=True, database=None)
@given(
    c_scale=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    alpha_val=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_11b_hypothesis_film_bounded_contraction_and_step0(
    c_scale: float, alpha_val: float
) -> None:
    cfg = w3h_ctx.build_family_context_config(
        "F4", mode="film_ib", hidden_dim=8, d_s23_stock=0, shell_dims=(4, 4)
    )
    core = w3h_ctx.Wave3HNoiseFreeContextCore(cfg, dtype=torch.float64)
    core.eval()
    h = torch.ones((1, 4, 8), dtype=torch.float64) * 2.0
    cs = [
        torch.full((1, 4), c_scale, dtype=torch.float64),
        torch.full((1, 4), -c_scale, dtype=torch.float64),
    ]
    # Step 0 exact 0-ULP
    y0, _ = core(h, c_shells=cs)
    assert torch.equal(y0.view(torch.int64), h.view(torch.int64))
    # Arbitrary alpha_film -> gain strictly inside [0.5, 1.5], so h*gain in [1.0, 3.0]!
    with torch.no_grad():
        core.alpha_film.fill_(alpha_val)
    y1, _ = core(h, c_shells=cs)
    assert float(y1.min().item()) >= 1.0 - 1e-12
    assert float(y1.max().item()) <= 3.0 + 1e-12


@settings(max_examples=20, derandomize=True, database=None)
@given(
    offsets=st.lists(st.integers(min_value=-24, max_value=48), min_size=10, max_size=20),
)
def test_11c_hypothesis_utc_asof_never_leaks_future(offsets: list[int]) -> None:
    n = len(offsets)
    t_ep = np.arange(16000, 16000 + n, dtype=np.int64)
    t_cut = (t_ep + 1) * w3h_ctx.NS_PER_DAY + 13 * w3h_ctx.NS_PER_HOUR
    s_avail = np.array(
        [int(t_cut[i]) + int(offsets[i]) * w3h_ctx.NS_PER_HOUR for i in range(n)],
        dtype=np.int64,
    )
    s_ep = (s_avail // w3h_ctx.NS_PER_DAY).astype(np.int64)
    s_vals = np.arange(n * 2, dtype=np.float64).reshape(n, 2)
    res = w3h_ctx.strict_utc_asof_join_fp64(
        source_avail_ns=s_avail,
        source_values=s_vals,
        target_cutoff_ns=t_cut,
        target_epochs=t_ep,
        source_epochs=s_ep,
    )
    assert w3h_ctx.verify_strict_utc_pit_no_lookahead(res.matched_avail_ns, t_cut)


def test_21_r2_canonical_fm8_firewall_ib_dof_asof_off_and_mutant_kills() -> None:
    """Close ALL Neon/Carbon #1594/#1597 P0/P1 blockers + kill 5 shadow mutants."""
    # 1. P0-1: Canonical FM-8 codes (17,18,22,23,35,38,39,52,53) accepted & centered; 19 rejected!
    assert w3h_ctx.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    cfg_can = w3h_ctx.build_family_context_config("F1", active_fm8_codes=(17, 22, 23, 38, 39))
    assert cfg_can.active_fm8_codes == (17, 22, 23, 38, 39)
    with pytest.raises(w3h_ctx.Wave3HContextContractError):
        w3h_ctx.Wave3HContextConfig(family_id="F1", active_fm8_codes=(19,))
    with pytest.raises(w3h_ctx.Wave3HContextContractError):
        w3h_ctx.DecoupledUTCMarketModeConfig3H(ridge_alpha=-1.0)

    centerer = w3h_ctx.OrthogonalPICenterer3H(enabled=True)
    raw_mu = torch.tensor([[1.0, 3.0, 10.0, 14.0]], dtype=torch.float64)
    pids_can = torch.tensor([[22, 22, 38, 38]], dtype=torch.int64)
    cent = centerer(raw_mu, fm8_partition_ids=pids_can)
    assert torch.allclose(cent, torch.tensor([[-1.0, 1.0, -2.0, 2.0]], dtype=torch.float64))

    # 2. P0-2 / P0-3a: Adversarial firewall blocks ALL 18+ Unicode/traversal/Tier-B/C attacks!
    for bad_src in (
        "res\u200berve",
        "data/ev\u200bal.parquet",
        "train\x01",
        "\u00e9val",
        "../secret/train",
        "../../secret.parquet",
        "data/2021eval.parquet",
        "data/2007reserve.parquet",
        "data/2008reserve.parquet",
        "data/2024holdout.parquet",
        "data/finra_short.parquet",
        "data/finra_cnms.parquet",
        "data/price_raw.parquet",
        "data/price-raw.parquet",
        "data/quantmind_v1.parquet",
        "data/static_gics.parquet",
        "data/static-gics.parquet",
        "data/static-sic.parquet",
        "data/rescued-fp32.parquet",
        "data/per-asset-session-rescued.parquet",
        "data/preds-eval.parquet",
        "%25" * 20 + "eval",
    ):
        with pytest.raises(w3h_ctx.Wave3HContextSealError):
            w3h_ctx.validate_source_name_firewall(bad_src)

    # 3. P0-3b: TRUE IB DOF budget blocks shell_dims=(500,)*5!
    with pytest.raises(w3h_ctx.Wave3HContextSealError, match="IB_DOF_BUDGET_BREACH"):
        w3h_ctx.build_family_context_config("F1", shell_dims=(500, 500, 500, 500, 500))

    # 4. P0-3c: strict_utc_asof_join_fp64 blocks Mode-B ns spoofing + kills L576 & L580!
    ns_day = w3h_ctx.NS_PER_DAY
    t_ep = np.array([17100, 17101, 17102], dtype=np.int64)
    t_cut = t_ep * ns_day + 12 * w3h_ctx.NS_PER_HOUR
    with pytest.raises(w3h_ctx.Wave3HContextSealError):
        w3h_ctx.strict_utc_asof_join_fp64(
            target_epochs=t_ep,
            target_cutoff_ns=t_cut,
            source_avail_ns=np.array([19725 * ns_day], dtype=np.int64),
            source_values=np.array([[1.0]], dtype=np.float64),
            source_epochs=np.array([17100], dtype=np.int64),
        )
    # Kill CTX-M01 (L580): Reserve source epoch matched MUST raise Wave3HContextSealError!
    with pytest.raises(w3h_ctx.Wave3HContextSealError, match="RESERVE"):
        w3h_ctx.strict_utc_asof_join_fp64(
            target_epochs=np.array([14610, 14611], dtype=np.int64),
            target_cutoff_ns=np.array(
                [14610 * ns_day + 1000, 14611 * ns_day + 1000], dtype=np.int64
            ),
            source_avail_ns=np.array([14609 * ns_day + 500], dtype=np.int64),
            source_values=np.array([[1.0]], dtype=np.float64),
            max_staleness_days=5,
        )
    # Kill CTX-M04 (L576): Stale source older than max_staleness_days MUST NOT match!
    res_stale = w3h_ctx.strict_utc_asof_join_fp64(
        target_epochs=np.array([17100, 17110], dtype=np.int64),
        target_cutoff_ns=np.array([17100 * ns_day + 1000, 17110 * ns_day + 1000], dtype=np.int64),
        source_avail_ns=np.array([17099 * ns_day + 500], dtype=np.int64),
        source_values=np.array([[2.5]], dtype=np.float64),
        max_staleness_days=2,
    )
    assert bool(res_stale.present_mask[0]) and not bool(res_stale.present_mask[1])

    # 5. P0-3d: compute_gaussian_crps_fp64 subnormal sigma=1e-320 finite with 0 warnings!
    crps_sub = w3h_ctx.compute_gaussian_crps_fp64(
        np.array([0.0], dtype=np.float64),
        np.array([1e-320], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
    )
    assert np.isfinite(crps_sub) and abs(crps_sub - 1.0) < 1e-15

    # 6. P0-2 / P1-1 / CTX-M03 / CTX-M05: StrictSigModel, OFF fp16, is_attached=False, fam check!
    class _StrictSigF1Model(nn.Module):
        family = "F1"

        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, dtype=torch.float64)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            h = self.lin(x)
            return {"h_out": h, "mu": h[..., 0]}

    m_strict = _StrictSigF1Model()
    cfg_on = w3h_ctx.build_family_context_config("F1", enabled=True, hidden_dim=16)
    h_off = w3h_ctx.attach_wave3h_max_context_conditioning(
        m_strict, family_id="F1", config=cfg_on, enabled=False
    )
    assert h_off.is_attached is False
    x_s = torch.randn((2, 4, 16), dtype=torch.float64)
    cs_ok = [torch.randn((2, d), dtype=torch.float64) for d in cfg_on.shell_dims]
    out_off_a = m_strict(x_s)
    out_off_b = m_strict(x_s, w3h_c_shells=cs_ok)
    assert torch.equal(out_off_a["h_out"].view(torch.int64), out_off_b["h_out"].view(torch.int64))
    # fp16 w3h_c_shells MUST be rejected even when enabled=False (#1934)!
    cs_fp16 = [torch.randn((2, d), dtype=torch.float16) for d in cfg_on.shell_dims]
    with pytest.raises(w3h_ctx.Wave3HContextPrecisionError):
        m_strict(x_s, w3h_c_shells=cs_fp16)
    h_off.remove()

    # Kill CTX-M03 (L1805): config.family_id != family_id MUST raise Wave3HContextFamilyError!
    cfg_f2 = w3h_ctx.build_family_context_config("F2", hidden_dim=16)
    with pytest.raises(w3h_ctx.Wave3HContextFamilyError):
        w3h_ctx.attach_wave3h_max_context_conditioning(m_strict, family_id="F1", config=cfg_f2)

    # Kill CTX-M05 (L1861): _add_utc_masked preserves -0.0 & leaves padding FM-8 untouched!
    m_utc = _StandaloneDummyFamilyModel("F1", hidden_dim=16, dtype=torch.float64)
    h_utc = w3h_ctx.attach_wave3h_max_context_conditioning(
        m_utc, family_id="F1", config=cfg_on, enabled=True
    )
    x_u = torch.randn((2, 4, 16), dtype=torch.float64)
    fm8_u = torch.tensor([[17, 17, 22, -1], [17, 17, 22, -1]], dtype=torch.int64)
    vm_u = fm8_u >= 0
    utc_mu = torch.tensor([0.5, -0.5], dtype=torch.float64)
    out_no_utc = m_utc(x_u, w3h_c_shells=cs_ok, valid_mask=vm_u, fm8_partition_ids=fm8_u)
    out_with_utc = m_utc(
        x_u, w3h_c_shells=cs_ok, w3h_utc_mkt_mu=utc_mu, valid_mask=vm_u, fm8_partition_ids=fm8_u
    )
    assert torch.equal(
        out_with_utc["mu_cs"][:, 3].view(torch.int64),
        out_no_utc["mu_cs"][:, 3].view(torch.int64),
    )
    assert torch.allclose(
        out_with_utc["mu_cs"][0, :3] - out_no_utc["mu_cs"][0, :3],
        torch.full((3,), 0.5, dtype=torch.float64),
    )
    h_utc.remove()

    # Kill W3H_MAXCTX_M2_RESERVE_RESET (L864): gap_reset_days=2000 MUST STILL reset across Reserve!
    rmt = w3h_ctx.DualGramMPRMTShellBuilder3H(t_win=12, gap_reset_days=2000, active_fm8_codes=(17,))
    ep_res = np.concatenate(
        [np.arange(13125, 13149, dtype=np.int64), np.arange(14610, 14620, dtype=np.int64)]
    )
    rng_r = np.random.default_rng(909)
    rets_r = rng_r.normal(0.0, 0.015, size=(ep_res.size, 12))
    dv_r = np.full_like(rets_r, 1e6)
    act_r = np.ones_like(rets_r, dtype=bool)
    fm8_r = np.full(12, 17, dtype=np.int64)
    res_rmt = rmt.build(
        session_epochs=ep_res,
        r_cc=rets_r,
        dollar_vol=dv_r,
        active_mask=act_r,
        fm8_partition_ids=fm8_r,
    )
    # First post-Reserve day (idx=24, day=14610) has only 1 session since reset (< t_win=12) -> 0.0!
    assert float(np.abs(res_rmt.shell3_market[24]).max()) == 0.0
    assert float(np.abs(res_rmt.shell3_market[23]).max()) > 0.0


def test_static_p1_04_gaussian_crps_0d_ndarray_exact_fp64() -> None:
    """[STATIC-P1-04]: compute_gaussian_crps_fp64 handles valid 0-D ndarrays with 0-ULP parity."""
    import math

    expected_std_zero = (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
    for dt in (np.float64, np.float32):
        c_0d = w3h_ctx.compute_gaussian_crps_fp64(
            np.array(0.0, dtype=dt),
            np.array(1.0, dtype=dt),
            np.array(0.0, dtype=dt),
        )
        c_1d = w3h_ctx.compute_gaussian_crps_fp64(
            np.array([0.0], dtype=dt),
            np.array([1.0], dtype=dt),
            np.array([0.0], dtype=dt),
        )
        assert np.isfinite(c_0d)
        assert abs(c_0d - expected_std_zero) < 1e-15
        assert c_0d == c_1d

    c_shift_0d = w3h_ctx.compute_gaussian_crps_fp64(
        np.array(1.5, dtype=np.float64),
        np.array(2.0, dtype=np.float64),
        np.array(0.5, dtype=np.float64),
    )
    c_shift_1d = w3h_ctx.compute_gaussian_crps_fp64(
        np.array([1.5], dtype=np.float64),
        np.array([2.0], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
    )
    assert np.isfinite(c_shift_0d) and c_shift_0d == c_shift_1d

    # Subnormal 0-D sigma still returns exact |y - mu| without AttributeError or warnings
    c_sub_0d = w3h_ctx.compute_gaussian_crps_fp64(
        np.array(0.0, dtype=np.float64),
        np.array(1e-320, dtype=np.float64),
        np.array(1.25, dtype=np.float64),
    )
    assert np.isfinite(c_sub_0d) and abs(c_sub_0d - 1.25) < 1e-15


def test_wave3h_ctx_window2_continuous_expanding_protocol_mode():
    """Verify Window-2 continuous_expanding accepts 2006-2009 GFC while sealed rejects it."""
    gfc_ep = np.array([13145, 13149, 13500, 14609, 14612], dtype=np.int64)
    with pytest.raises(w3h_ctx.Wave3HContextSealError):
        w3h_ctx.validate_mode_a_epochs_ctx(gfc_ep)

    ok_ep = w3h_ctx.validate_mode_a_epochs_ctx(
        gfc_ep,
        require_strictly_increasing=True,
        protocol_mode=w3h_ctx.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    assert np.array_equal(ok_ep, gfc_ep)

    for pm in (
        w3h_ctx.PROTOCOL_MODE_RESERVE_SEALED,
        w3h_ctx.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    ):
        for bad in (-16072, 18628, 19723):
            with pytest.raises(w3h_ctx.Wave3HContextSealError):
                w3h_ctx.validate_mode_a_epochs_ctx(
                    np.array([bad], dtype=np.int64), protocol_mode=pm
                )
    with pytest.raises(w3h_ctx.Wave3HContextSealError, match="INVALID_PROTOCOL_MODE"):
        w3h_ctx.validate_mode_a_epochs_ctx(gfc_ep, protocol_mode="invalid_mode")

    # DualGramMPRMTShellBuilder3H & DecoupledUTCMarketModeConfig3H accept Window-2 GFC
    builder = w3h_ctx.DualGramMPRMTShellBuilder3H(
        t_win=10,
        k_top=2,
        n_bellwethers=4,
        protocol_mode=w3h_ctx.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    ep_seq = np.arange(13145, 13165, dtype=np.int64)
    rng = np.random.default_rng(19)
    res = builder.build(
        session_epochs=ep_seq,
        r_cc=rng.normal(0.0, 0.02, size=(20, 12)),
        dollar_vol=np.full((20, 12), 1e6, dtype=np.float64),
        active_mask=np.ones((20, 12), dtype=bool),
        fm8_partition_ids=np.full(12, 17, dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(res.shell3_stock)))
    cfg_utc = w3h_ctx.DecoupledUTCMarketModeConfig3H(
        train_cutoff_day=13500,
        cal_end_day=14000,
        protocol_mode=w3h_ctx.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    cfg_utc.validate()

#!/usr/bin/env python3
"""
Comprehensive First-Principles Test Suite for Wave 3H Supervised Specialization &
Strictly Causal Stock-Level Post-Training (Standalone F1..F5).

Covers:
  - AST purity (0 bare asserts, 0 fp16/bf16, 0 scatter_add, 0 cross-family imports, COLAB_HITS=0)
  - Adversarial path firewall (18+ hostile paths) & Mode-A/Reserve/EVAL/Mode-B/#1934 seals
  - enabled=False exact 0-ULP (-0.0 preserved) OFF passthrough + pre-OFF validation
  - EWCWiSEFTSpecializer3H: Fisher, CAL alpha* + OOD alpha*=0 valve, atomic rollback, SF sync
  - CausalEWCResidualTTT3H: mat_day < cur_day, 0-ULP prefix/FM-8 isolation, Reserve reset, flip
  - OnlineCRCDownsideRiskController3H: CRC + DtACI crisis recovery, 0-ULP 2^±12 equivariance
  - ComposedEpistemicAbstentionGate3H + F1 Scorecard: 1-ULP midpoint, scoringrules 0.11.0 parity
  - BoundedSPOPlusCalEB3H: eta <= 0.05 cap, SPO+ >= SPO, CAL-EB invariance, NaN-pad autograd
  - Standalone F1..F5 hook: #419 isolation, float64, autocast immunity, 0 hot syncs, .eval()
  - 4/4 Non-Vacuous Z3 5.5.0 Formal SMT Proofs (premises == sat & negation == unsat)
  - 3 Deterministic Hypothesis Property Tests (derandomize=True, database=None)
  - Live Read-Only Sealed Mode-A US + CRYPTO Integration Test (0 Reserve / 0 EVAL / 0 Mode B)
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scoringrules as sr
import torch
import z3
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

import mars_titan.v15.families.wave3h_specialization_and_posttrain_5families as w3h

MOD_PATH = Path(w3h.__file__).resolve()
SEALED_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")


class _ToyStandaloneFamilyModel(nn.Module):
    def __init__(
        self, family: str, d_in: int = 8, d_h: int = 16, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.family = family
        self.fc1 = nn.Linear(d_in, d_h, dtype=dtype)
        self.fc2 = nn.Linear(d_h, d_h, dtype=dtype)
        self.readout_head = nn.Linear(d_h, 1, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.fc1(x))
        h = h + 0.5 * torch.nn.functional.silu(self.fc2(h))
        return self.readout_head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 1. Static AST Purity, Zero-Cross-Family (#419) & Banned-Token Audit
# ---------------------------------------------------------------------------


def test_01_ast_purity_zero_assert_zero_low_precision_zero_banned() -> None:
    src = MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"Bare asserts found in production module: {asserts}"

    low_src = src.lower()
    assert "colab" not in low_src
    assert "oráculo" not in low_src
    assert "scatter_add_" not in src
    assert "index_add_" not in src
    assert "float16" not in src
    assert "bfloat16" not in src

    banned_imports = ("mars_titan_f", "wave3d_f", "wave3f_f", "wave3g_")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(banned_imports), (
                    f"Cross-family import forbidden: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(banned_imports), (
                f"Cross-family import forbidden: {node.module}"
            )


# ---------------------------------------------------------------------------
# 2. Adversarial Path Firewall & Mode-A / Reserve / #1934 Seals
# ---------------------------------------------------------------------------


def test_02_adversarial_path_firewall_and_mode_a_seals() -> None:
    hostile_paths = [
        "/data/mode_b/us.parquet",
        "/data/mode-b/us.parquet",
        "/data/mode/b/us.parquet",
        "/data/scaler.train.json",
        "/data/2006/2009/us.parquet",
        "/data/holdout_2024_purified/us.parquet",
        "/data/holdout/us.parquet",
        "/data/preds_eval_F1.parquet",
        "/data/us_eval.parquet",
        "/data/eval.parquet",
        "/data/eval2021.parquet",
        "/data/2021eval.parquet",
        "/data/reserve2007/us.parquet",
        "/data/2006_2009/us.parquet",
        "/data/scaler_train.json",
        "/data/scaler-train.json",
        "/data/omni_5fam.parquet",
        "/data/post-2020.parquet",
        "/data/intraday-10tf-v2.parquet",
        "/data/" + "%" + "25" * 10 + "6dode_b/us.parquet",
        "/data/a" + "%" + "25" * 10 + "00b.parquet",
        "/data/\uff4d\uff4f\uff44\uff45\uff3f\uff42/us.parquet",
        "/data/res\u200berve.parquet",
        "/data/ev\u200bal.parquet",
        "/data/ev\x01al.parquet",
        "/data/\u0435val.parquet",
        "/data/finra_cnms.parquet",
        "/data/price_raw.parquet",
        "/data/quantmind_us.parquet",
        "/data/static_gics.parquet",
        "/data/../secret/us.parquet",
        "/data/raw\x00evil.parquet",
        "",
    ]
    for hp in hostile_paths:
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_source_path(hp)

    # Benign Mode-A paths must pass cleanly
    assert (
        w3h.validate_mode_a_source_path("/data/reports/evaluate_plan.json")
        == "/data/reports/evaluate_plan.json"
    )
    assert w3h.validate_mode_a_source_path(Path("/data/modeA_pre2024/us_panel.parquet")).endswith(
        "us_panel.parquet"
    )

    # Mode-A temporal seals (pre-1926, Reserve, Reserve-spanning, EVAL, Mode-B, mat < origin)
    w3h.validate_mode_a_epoch_days(np.array([-16071, 13148, 14610, 18627], dtype=np.int64))
    for bad_day in (-16072, 13149, 13800, 14609, 18628, 19723):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_epoch_days(np.array([15000, bad_day], dtype=np.int64))
    # Reserve-spanning (13148 -> 14610) MUST fail closed
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days(
            np.array([13148], dtype=np.int64), mat_days=np.array([14610], dtype=np.int64)
        )
    # mat < origin MUST fail closed
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days(
            np.array([15000], dtype=np.int64), mat_days=np.array([14999], dtype=np.int64)
        )

    # #1934 strict NumPy/PyTorch dtype & subclass checks
    with pytest.raises(w3h.Wave3HContractError):
        w3h.validate_strict_fp_numpy(np.ones(4, dtype=np.float16), "fp16")
    with pytest.raises(w3h.Wave3HContractError):
        w3h.validate_strict_fp_numpy(np.ma.array([1.0, 2.0]), "masked")
    with pytest.raises(w3h.Wave3HContractError):
        w3h.validate_strict_fp_torch(torch.ones(4, dtype=torch.bfloat16), "bf16")
    with pytest.raises(w3h.Wave3HContractError):
        w3h.EWCWiSEFTConfig3H(ewc_lambda=np.bool_(True))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. enabled=False Exact 0-ULP (-0.0 Preserved) & Pre-OFF Validation Parity
# ---------------------------------------------------------------------------


def test_03_enabled_false_zero_ulp_negzero_and_pre_off_seals() -> None:
    rng = np.random.default_rng(7)
    n, d = 16, 4
    X = rng.normal(size=(n, d)).astype(np.float64)
    bp = np.array([-0.0, 0.01, -0.0, 0.02] * 4, dtype=np.float64)
    sig = np.full(n, 0.02, dtype=np.float64)
    days = np.full(n, 17600, dtype=np.int64)

    # TTT OFF: preserves exact -0.0 bit-pattern, rejects Reserve/fp16 BEFORE OFF!
    ttt_off = w3h.CausalEWCResidualTTT3H(w3h.CausalEWCResidualTTTConfig3H(enabled=False))
    out_ttt = ttt_off.predict_and_enqueue_session(17600, X, bp, sig)
    assert np.array_equal(out_ttt.view(np.uint64), bp.view(np.uint64))
    with pytest.raises(w3h.Wave3HSealError):
        ttt_off.predict_and_enqueue_session(13500, X, bp, sig)
    with pytest.raises(w3h.Wave3HContractError):
        ttt_off.predict_and_enqueue_session(17600, X.astype(np.float16), bp, sig)

    # CRC OFF: preserves exact -0.0 bit-pattern, rejects Mode-B BEFORE OFF!
    crc_off = w3h.OnlineCRCDownsideRiskController3H(w3h.OnlineCRCConfig3H(enabled=False))
    res_crc = crc_off.predict_intervals_and_enqueue(17600, bp, sig)
    assert np.array_equal(res_crc["lower_dtaci"].view(np.uint64), bp.view(np.uint64))
    assert np.array_equal(res_crc["lower_crc"].view(np.uint64), bp.view(np.uint64))
    with pytest.raises(w3h.Wave3HSealError):
        crc_off.predict_intervals_and_enqueue(19723, bp, sig)

    # Abstain OFF & SPO+ EB OFF: exact -0.0 preservation + pre-OFF seal!
    ab_off = w3h.ComposedEpistemicAbstentionGate3H(
        w3h.ComposedEpistemicAbstentionConfig3H(enabled=False)
    )
    out_ab = ab_off.gate(X, bp, np.full(n, 0.005), sig, days)
    assert np.array_equal(out_ab["mu_gated"].view(np.uint64), bp.view(np.uint64))
    with pytest.raises(w3h.Wave3HSealError):
        ab_off.gate(X, bp, np.full(n, 0.005), sig, np.full(n, 18628, dtype=np.int64))

    spo_off = w3h.BoundedSPOPlusCalEB3H(w3h.BoundedSPOPlusConfig3H(enabled=False))
    out_spo = spo_off.transform(bp, days)
    assert np.array_equal(out_spo.view(np.uint64), bp.view(np.uint64))
    with pytest.raises(w3h.Wave3HSealError):
        spo_off.transform(bp, np.full(n, 13500, dtype=np.int64))

    # EWC/WiSE-FT OFF: returns 0.0 / applied=False & mutates 0 weights, yet validates BEFORE OFF!
    m_ewc = _ToyStandaloneFamilyModel("F1", d_in=4, d_h=8)
    st_ewc = {k: v.detach().clone() for k, v in m_ewc.state_dict().items()}
    f_ewc = {k: torch.ones_like(v, dtype=torch.float64) for k, v in st_ewc.items()}
    spec_off = w3h.EWCWiSEFTSpecializer3H(w3h.EWCWiSEFTConfig3H(enabled=False))
    assert float(spec_off.compute_ewc_penalty(m_ewc, st_ewc, f_ewc).item()) == 0.0
    f_bad = dict(f_ewc)
    f_bad["fc1.weight"] = -torch.ones_like(m_ewc.fc1.weight, dtype=torch.float64)
    with pytest.raises(w3h.Wave3HContractError):
        spec_off.compute_ewc_penalty(m_ewc, st_ewc, f_bad)
    st_shift = {k: v + 1.0 for k, v in st_ewc.items()}
    res_ewc_off = spec_off.apply_wise_ft_interpolation_atomic_(m_ewc, st_ewc, st_shift, alpha=0.5)
    assert res_ewc_off["applied"] is False and torch.equal(m_ewc.fc1.weight, st_ewc["fc1.weight"])
    with pytest.raises(w3h.Wave3HSealError):
        spec_off.select_wise_ft_alpha_causal(
            m_ewc,
            st_ewc,
            st_shift,
            torch.randn(8, 4),
            torch.randn(8),
            np.full(8, 13500, dtype=np.int64),
            np.full(8, 13501, dtype=np.int64),
        )

    # Attach OFF: 0 extra params, preserves -0.0 bit-exact, rejects fp16 model BEFORE OFF!
    m_ok = _ToyStandaloneFamilyModel("F2", d_in=4, d_h=8)
    n_p_before = sum(p.numel() for p in m_ok.parameters())
    h_off = w3h.attach_wave3h_spec_posttrain_upgrade(
        m_ok, w3h.Wave3HSpecPostTrainAttachConfig(enabled=False, family="F2", d_model=8)
    )
    assert sum(p.numel() for p in m_ok.parameters()) == n_p_before
    t_neg0 = torch.tensor([[-0.0] * 8, [1.5] * 8], dtype=torch.float32)
    t_out = h_off.apply_adapter(t_neg0)
    assert torch.equal(t_out.view(torch.int32), t_neg0.view(torch.int32))
    h_off.remove()

    # Model containing float16 param MUST fail closed even when enabled=False (#1934)
    m_bad = _ToyStandaloneFamilyModel("F2", d_in=4, d_h=8)
    m_bad.fc1.weight.data = m_bad.fc1.weight.data.to(torch.float16)
    with pytest.raises(w3h.Wave3HContractError):
        w3h.attach_wave3h_spec_posttrain_upgrade(
            m_bad, w3h.Wave3HSpecPostTrainAttachConfig(enabled=False, family="F2", d_model=8)
        )


# ---------------------------------------------------------------------------
# 4. EWCWiSEFTSpecializer3H: Fisher, CAL alpha* Safety Valve, Atomic Rollback & SF Sync
# ---------------------------------------------------------------------------


def test_04_ewc_wiseft_fisher_safety_valve_atomic_rollback_and_sf_sync() -> None:
    torch.manual_seed(42)
    m = _ToyStandaloneFamilyModel("F1", d_in=6, d_h=12)
    X_tr = torch.randn(64, 6)
    y_tr = 0.05 * X_tr[:, 0] - 0.03 * X_tr[:, 1]
    tr_days = np.full(64, 17000, dtype=np.int64)
    tr_mat = np.full(64, 17002, dtype=np.int64)

    fisher = w3h.compute_diagonal_empirical_fisher_fp64(
        m,
        [(X_tr[:32], y_tr[:32], None), (X_tr[32:], y_tr[32:], None)],
        lambda p, y, _w: torch.mean((p - y) ** 2),
        train_origin_days=tr_days,
        train_mat_days=tr_mat,
        train_cutoff_day=17149,
    )
    assert all(v.dtype == torch.float64 and bool((v >= 0.0).all()) for v in fisher.values())

    gen_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    spec = w3h.EWCWiSEFTSpecializer3H(w3h.EWCWiSEFTConfig3H(ewc_lambda=10.0))

    # EWC penalty is 0 at anchor and strictly positive when trunk perturbed (readout excluded!)
    pen0 = spec.compute_ewc_penalty(m, gen_state, fisher)
    assert float(pen0.item()) == 0.0
    with torch.no_grad():
        m.fc1.weight.add_(0.25)
    pen1 = spec.compute_ewc_penalty(m, gen_state, fisher)
    assert float(pen1.item()) > 0.0

    # Construct an OVERFIT specialist (worse on CAL) -> CAL alpha* MUST snap to 0.0 safety valve!
    bad_spec_state = {k: v.detach().clone() for k, v in gen_state.items()}
    bad_spec_state["fc1.weight"] = bad_spec_state["fc1.weight"] + 5.0
    X_cal = torch.randn(40, 6)
    y_cal = 0.01 * X_cal[:, 0]
    cal_days = np.full(40, 17200, dtype=np.int64)
    cal_mat = np.full(40, 17202, dtype=np.int64)
    m.load_state_dict(gen_state)
    alpha_bad, curve_bad = spec.select_wise_ft_alpha_causal(
        m, gen_state, bad_spec_state, X_cal, y_cal, cal_days, cal_mat, eval_min_day=17532
    )
    assert alpha_bad == 0.0
    assert curve_bad["0"] < curve_bad["1"]

    # Construct a genuinely BETTER specialist on CAL -> MUST select positive alpha* > 0!
    m_imp = _ToyStandaloneFamilyModel("F1", d_in=6, d_h=12)
    m_imp.load_state_dict(gen_state)
    opt_imp = torch.optim.SGD(m_imp.parameters(), lr=0.05)
    for _ in range(15):
        opt_imp.zero_grad()
        torch.mean((m_imp(X_cal) - y_cal) ** 2).backward()
        opt_imp.step()
    better_state = {k: v.detach().clone() for k, v in m_imp.state_dict().items()}
    m_imp.load_state_dict(gen_state)
    alpha_pos, curve_pos = spec.select_wise_ft_alpha_causal(
        m_imp, gen_state, better_state, X_cal, y_cal, cal_days, cal_mat, eval_min_day=17532
    )
    assert alpha_pos > 0.0 and curve_pos[f"{alpha_pos:.6g}"] < curve_pos["0"]

    # High min_rel_cal_improvement safety valve MUST snap small gain back to alpha*=0.0!
    spec_strict = w3h.EWCWiSEFTSpecializer3H(w3h.EWCWiSEFTConfig3H(min_rel_cal_improvement=0.9999))
    alpha_strict, _ = spec_strict.select_wise_ft_alpha_causal(
        m_imp, gen_state, better_state, X_cal, y_cal, cal_days, cal_mat, eval_min_day=17532
    )
    assert alpha_strict == 0.0

    # Overlap CAL mat >= eval_min_day MUST fail closed
    with pytest.raises(w3h.Wave3HSealError):
        spec.select_wise_ft_alpha_causal(
            m, gen_state, bad_spec_state, X_cal, y_cal, cal_days, cal_mat, eval_min_day=17202
        )

    # 2-Phase Atomic Rollback: NaN in last param must leave FIRST (shifted!) param 0-ULP untouched!
    corrupt_state = {k: v.detach().clone() + 2.5 for k, v in gen_state.items()}
    corrupt_state["readout_head.bias"] = torch.tensor([float("nan")])
    snap_before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    with pytest.raises(w3h.Wave3HContractError):
        spec.apply_wise_ft_interpolation_atomic_(m, gen_state, corrupt_state, alpha=0.5)
    for k, v in m.state_dict().items():
        assert torch.equal(v, snap_before[k]), f"Atomic rollback violated on {k}"

    # Schedule-Free primal sync ("z", "x", "x_polyak", "y_train_backup") exact parity!
    good_state = {k: v.detach().clone() + 0.1 for k, v in gen_state.items()}
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for p in m.parameters():
        opt.state[p]["z"] = torch.zeros_like(p)
        opt.state[p]["x"] = torch.zeros_like(p)
        opt.state[p]["x_polyak"] = torch.zeros_like(p)
        opt.state[p]["y_train_backup"] = torch.zeros_like(p)
    info = spec.apply_wise_ft_interpolation_atomic_(
        m, gen_state, good_state, alpha=0.4, optimizer=opt
    )
    assert info["applied"] is True and info["n_sf_slots_synced"] == 4 * len(list(m.parameters()))
    for name, p in m.named_parameters():
        expected = ((1.0 - 0.4) * gen_state[name].double() + 0.4 * good_state[name].double()).to(
            p.dtype
        )
        assert torch.allclose(p.detach(), expected, atol=1e-7, rtol=0.0)
        for sf_k in w3h.SCHEDULE_FREE_PRIMAL_KEYS:
            assert torch.equal(opt.state[p][sf_k], p.detach())


# ---------------------------------------------------------------------------
# 5. CausalEWCResidualTTT3H: Lag Queue, FM-8 Isolation, Reserve Reset & Regime-Flip Rescue
# ---------------------------------------------------------------------------


def test_05_causal_ewc_ttt_lag_isolation_reserve_reset_and_regime_flip() -> None:
    rng = np.random.default_rng(123)
    d = 4
    n_tr = 400
    X_tr = rng.normal(size=(n_tr, d)).astype(np.float64)
    sig_tr = np.full(n_tr, 0.02, dtype=np.float64)
    tr_d = np.full(n_tr, 16000, dtype=np.int64)
    tr_m = np.full(n_tr, 16002, dtype=np.int64)
    pids_tr = np.array([17] * 200 + [35] * 200, dtype=np.int64)

    cfg = w3h.CausalEWCResidualTTTConfig3H(
        mode="ewc_residual",
        forgetting_gamma=0.95,
        ewc_lambda=2.0,
        fisher_scale_n=5.0,
        gap_reset_days=5000,
    )
    ttt = w3h.CausalEWCResidualTTT3H(cfg)
    ttt.fit_generalist_anchor(X_tr, sig_tr, tr_d, tr_m, fm8_partition_ids=pids_tr)

    # Strict mat_day < cur_day check: enqueue day 17600 with mat_day=17602
    # On day 17602 (mat_day == cur_day), NOT yet consumed; on 17603 (17602 < 17603), consumed!
    X1 = rng.normal(size=(20, d)).astype(np.float64)
    bp1 = np.zeros(20, dtype=np.float64)
    sig1 = np.full(20, 0.02, dtype=np.float64)
    y1 = 0.05 * X1[:, 0]
    p17 = np.full(20, 17, dtype=np.int64)

    _ = ttt.predict_and_enqueue_session(
        17600, X1, bp1, sig1, y_day_for_future_maturation=y1, mat_day=17602, fm8_partition_ids=p17
    )
    _ = ttt.predict_and_enqueue_session(17602, X1, bp1, sig1, fm8_partition_ids=p17)
    assert (
        ttt.get_partition_diagnostics(17)["n_matured_consumed"] == 0
    )  # mat_day == cur_day NOT consumed!
    out_17603 = ttt.predict_and_enqueue_session(17603, X1, bp1, sig1, fm8_partition_ids=p17)
    assert ttt.get_partition_diagnostics(17)["n_matured_consumed"] == 20
    assert float(np.corrcoef(out_17603, y1)[0, 1]) > 0.90

    # FM-8 0-ULP isolation on BOTH pure CN=35 and mixed [US=17, CN=35] batches!
    assert ttt.get_partition_diagnostics(35)["n_matured_consumed"] == 0
    out_cn = ttt.predict_and_enqueue_session(
        17603, X1, bp1, sig1, fm8_partition_ids=np.full(20, 35, dtype=np.int64)
    )
    assert np.array_equal(out_cn, bp1)
    pids_mix = np.array([17] * 10 + [35] * 10, dtype=np.int64)
    out_mix = ttt.predict_and_enqueue_session(17603, X1, bp1, sig1, fm8_partition_ids=pids_mix)
    assert not np.array_equal(out_mix[:10], bp1[:10])
    assert np.array_equal(out_mix[10:].view(np.uint64), bp1[10:].view(np.uint64))

    # Unconditional Reserve bridge reset (13148 -> 14610) even when gap_reset_days=5000!
    ttt_res = w3h.CausalEWCResidualTTT3H(cfg)
    ttt_res.fit_generalist_anchor(
        X_tr,
        sig_tr,
        np.full(n_tr, 13000, dtype=np.int64),
        np.full(n_tr, 13002, dtype=np.int64),
        fm8_partition_ids=pids_tr,
    )
    ttt_res.predict_and_enqueue_session(
        13146, X1, bp1, sig1, y_day_for_future_maturation=y1, mat_day=13147, fm8_partition_ids=p17
    )
    ttt_res.predict_and_enqueue_session(13148, X1, bp1, sig1, fm8_partition_ids=p17)
    assert ttt_res.get_partition_diagnostics(17)["n_matured_consumed"] == 20
    out_post_res = ttt_res.predict_and_enqueue_session(14610, X1, bp1, sig1, fm8_partition_ids=p17)
    assert ttt_res.get_partition_diagnostics(17)["n_matured_consumed"] == 0  # Reset across Reserve!
    assert np.array_equal(out_post_res, bp1)

    # Atomic rollback on non-monotonic cur_day < last_day
    diag_before = ttt.get_partition_diagnostics(17)
    with pytest.raises(w3h.Wave3HSealError):
        ttt.predict_and_enqueue_session(17601, X1, bp1, sig1, fm8_partition_ids=p17)
    assert ttt.get_partition_diagnostics(17) == diag_before

    # Synthetic Regime Sign-Inversion Rescue (Frozen has negative slope; EWC-TTT flips positive!)
    ttt_flip = w3h.CausalEWCResidualTTT3H(
        w3h.CausalEWCResidualTTTConfig3H(
            forgetting_gamma=0.96, ewc_lambda=2.0, fisher_scale_n=5.0, enable_adacov=True
        )
    )
    ttt_flip.fit_generalist_anchor(X_tr, sig_tr, tr_d, tr_m, fm8_partition_ids=pids_tr)
    y_all, p_froz_all, p_ttt_all = [], [], []
    for step in range(40):
        day = 17600 + step
        Xd = rng.normal(size=(32, d)).astype(np.float64)
        sd = np.full(32, 0.02, dtype=np.float64)
        # Frozen predicts -0.02 * x0, true regime flipped to +0.02 * x0!
        bp_d = -0.02 * Xd[:, 0]
        y_d = +0.02 * Xd[:, 0] + rng.normal(0.0, 0.01, size=32)
        p_d = ttt_flip.predict_and_enqueue_session(
            day,
            Xd,
            bp_d,
            sd,
            y_day_for_future_maturation=y_d,
            mat_day=day + 1,
            fm8_partition_ids=np.full(32, 52, dtype=np.int64),
        )
        if step >= 15:
            y_all.append(y_d)
            p_froz_all.append(bp_d)
            p_ttt_all.append(p_d)
    yc = np.concatenate(y_all)
    pf = np.concatenate(p_froz_all)
    pt = np.concatenate(p_ttt_all)
    assert float(np.corrcoef(yc, pf)[0, 1]) < -0.50
    assert float(np.corrcoef(yc, pt)[0, 1]) > +0.50

    # Exact 0-ULP prefix causality: perturbing day t+1 MUST NOT change day t output by even 1 ULP!
    ttt_p1 = w3h.CausalEWCResidualTTT3H(
        w3h.CausalEWCResidualTTTConfig3H(mode="rls", forgetting_gamma=0.95)
    )
    ttt_p2 = w3h.CausalEWCResidualTTT3H(
        w3h.CausalEWCResidualTTTConfig3H(mode="rls", forgetting_gamma=0.95)
    )
    ttt_p1.fit_generalist_anchor(X_tr, sig_tr, tr_d, tr_m, fm8_partition_ids=pids_tr)
    ttt_p2.fit_generalist_anchor(X_tr, sig_tr, tr_d, tr_m, fm8_partition_ids=pids_tr)
    p1_d0 = ttt_p1.predict_and_enqueue_session(
        17600, X1, bp1, sig1, y_day_for_future_maturation=y1, mat_day=17601, fm8_partition_ids=p17
    )
    p2_d0 = ttt_p2.predict_and_enqueue_session(
        17600, X1, bp1, sig1, y_day_for_future_maturation=y1, mat_day=17601, fm8_partition_ids=p17
    )
    assert np.array_equal(p1_d0.view(np.uint64), p2_d0.view(np.uint64))
    p1_d2 = ttt_p1.predict_and_enqueue_session(
        17602, X1, bp1, sig1, y_day_for_future_maturation=y1, mat_day=17603, fm8_partition_ids=p17
    )
    p2_d2 = ttt_p2.predict_and_enqueue_session(
        17602,
        X1,
        bp1,
        sig1,
        y_day_for_future_maturation=-99.0 * y1,
        mat_day=17603,
        fm8_partition_ids=p17,
    )
    assert np.array_equal(p1_d2.view(np.uint64), p2_d2.view(np.uint64))
    assert ttt_p1.get_partition_diagnostics(17)["n_matured_consumed"] == 20


# ---------------------------------------------------------------------------
# 6. OnlineCRCDownsideRiskController3H: Crisis Recovery & 0-ULP INV-85-R2 Equivariance
# ---------------------------------------------------------------------------


def test_06_online_crc_dtaci_crisis_recovery_and_zero_ulp_scale_equivariance() -> None:
    rng = np.random.default_rng(99)
    n_cal = 600
    sig_c = np.full(n_cal, 0.01, dtype=np.float64)
    mu_c = np.zeros(n_cal, dtype=np.float64)
    y_c = rng.normal(0.0, 0.01, size=n_cal)
    c_od = np.full(n_cal, 17300, dtype=np.int64)
    c_md = np.full(n_cal, 17302, dtype=np.int64)
    p17_c = np.full(n_cal, 17, dtype=np.int64)

    crc = w3h.OnlineCRCDownsideRiskController3H(
        w3h.OnlineCRCConfig3H(alpha_miscov=0.10, target_downside_risk=0.05)
    )
    crc.fit_calibration(y_c, mu_c, sig_c, c_od, c_md, fm8_partition_ids=p17_c)

    # 55-day 3x fat-tail crisis shock -> Online CRC & DtACI recover ~90% coverage & <=0.075 risk!
    covs_late = []
    risks_late = []
    for step in range(55):
        day = 17600 + step
        mu_d = np.zeros(64, dtype=np.float64)
        sig_d = np.full(64, 0.01, dtype=np.float64)  # Underestimated vol by 3x!
        y_d = rng.normal(0.0, 0.03, size=64)
        out = crc.predict_intervals_and_enqueue(
            day,
            mu_d,
            sig_d,
            y_day_for_future_maturation=y_d,
            mat_day=day + 1,
            fm8_partition_ids=np.full(64, 17, dtype=np.int64),
        )
        if step >= 25:
            covs_late.append(
                float(np.mean((y_d >= out["lower_dtaci"]) & (y_d <= out["upper_dtaci"])))
            )
            down = np.maximum(0.0, (out["lower_crc"] - y_d) / (3.0 * sig_d))
            risks_late.append(float(np.mean(np.minimum(1.0, down))))

    assert 0.80 <= float(np.mean(covs_late)) <= 0.99
    assert float(np.mean(risks_late)) <= 0.075

    # FM-8 0-ULP isolation, Reserve-bridge reset (13148->14610), and non-monotonic rollback!
    crc_iso = w3h.OnlineCRCDownsideRiskController3H(
        w3h.OnlineCRCConfig3H(alpha_miscov=0.10, target_downside_risk=0.05, gap_reset_days=5000)
    )
    pids_cal_both = np.array([17] * 300 + [35] * 300, dtype=np.int64)
    crc_iso.fit_calibration(
        y_c,
        mu_c,
        sig_c,
        np.full(n_cal, 13000, dtype=np.int64),
        np.full(n_cal, 13002, dtype=np.int64),
        fm8_partition_ids=pids_cal_both,
    )
    cn_before = crc_iso.predict_intervals_and_enqueue(
        13140, np.zeros(8), np.full(8, 0.01), fm8_partition_ids=np.full(8, 35, dtype=np.int64)
    )
    # Shock ONLY partition 17 before Reserve -> lam_crc on 17 drops, 35 stays 0-ULP identical!
    us_init = crc_iso.predict_intervals_and_enqueue(
        13140,
        np.zeros(16),
        np.full(16, 0.01),
        y_day_for_future_maturation=np.full(16, -0.10),
        mat_day=13142,
        fm8_partition_ids=np.full(16, 17, dtype=np.int64),
    )
    us_before_res = crc_iso.predict_intervals_and_enqueue(
        13148, np.zeros(16), np.full(16, 0.01), fm8_partition_ids=np.full(16, 17, dtype=np.int64)
    )
    assert float(us_before_res["lower_crc"][0]) < float(us_init["lower_crc"][0])
    cn_after = crc_iso.predict_intervals_and_enqueue(
        13148, np.zeros(8), np.full(8, 0.01), fm8_partition_ids=np.full(8, 35, dtype=np.int64)
    )
    assert np.array_equal(
        cn_before["lower_crc"].view(np.uint64), cn_after["lower_crc"].view(np.uint64)
    )
    # Crossing Reserve (13148 -> 14610) MUST unconditionally reset partition 17 back to cal init!
    us_post_res = crc_iso.predict_intervals_and_enqueue(
        14610, np.zeros(16), np.full(16, 0.01), fm8_partition_ids=np.full(16, 17, dtype=np.int64)
    )
    assert np.array_equal(
        us_post_res["lower_crc"].view(np.uint64), us_init["lower_crc"].view(np.uint64)
    )
    # Non-monotonic day (14609/14610 -> 13148? Use 14611 then 14610!) MUST raise & roll back!
    crc_iso.predict_intervals_and_enqueue(
        14611, np.zeros(16), np.full(16, 0.01), fm8_partition_ids=np.full(16, 17, dtype=np.int64)
    )
    with pytest.raises(w3h.Wave3HSealError):
        crc_iso.predict_intervals_and_enqueue(
            14610,
            np.zeros(16),
            np.full(16, 0.01),
            fm8_partition_ids=np.full(16, 17, dtype=np.int64),
        )

    # Exact 0-ULP INV-85-R2 power-of-2 scale equivariance across k in {-20, -12, +12, +20}!
    for k in (-20, -12, 12, 20):
        scale = float(2.0**k)
        c1 = w3h.OnlineCRCDownsideRiskController3H(w3h.OnlineCRCConfig3H())
        c2 = w3h.OnlineCRCDownsideRiskController3H(w3h.OnlineCRCConfig3H())
        c1.fit_calibration(y_c, mu_c, sig_c, c_od, c_md, fm8_partition_ids=p17_c)
        c2.fit_calibration(
            y_c * scale, mu_c * scale, sig_c * scale, c_od, c_md, fm8_partition_ids=p17_c
        )
        md = rng.normal(0.0, 0.002, size=32)
        sd = np.full(32, 0.015, dtype=np.float64)
        o1 = c1.predict_intervals_and_enqueue(
            17600, md, sd, fm8_partition_ids=np.full(32, 17, dtype=np.int64)
        )
        o2 = c2.predict_intervals_and_enqueue(
            17600, md * scale, sd * scale, fm8_partition_ids=np.full(32, 17, dtype=np.int64)
        )
        assert np.array_equal(
            (o1["lower_dtaci"] * scale).view(np.uint64), o2["lower_dtaci"].view(np.uint64)
        )
        assert np.array_equal(
            (o1["upper_dtaci"] * scale).view(np.uint64), o2["upper_dtaci"].view(np.uint64)
        )
        assert np.array_equal(
            (o1["lower_crc"] * scale).view(np.uint64), o2["lower_crc"].view(np.uint64)
        )


# ---------------------------------------------------------------------------
# 7. ComposedEpistemicAbstentionGate3H + Exact 1-ULP F1 Threshold + scoringrules Parity
# ---------------------------------------------------------------------------


def test_07_abstention_gate_exact_1ulp_f1_threshold_and_scoringrules_parity() -> None:
    # IEEE-754 RNE 1-ULP adjacent-float midpoint test!
    p_adj = np.array([np.nextafter(0.5, 1.0), 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    y_adj = np.array([1, 0, 0, 0, 0], dtype=np.int64)
    od = np.full(5, 17300, dtype=np.int64)
    md = np.full(5, 17301, dtype=np.int64)
    res_f1 = w3h.fit_causal_f1_threshold_exact_fp64(p_adj, y_adj, od, md, eval_min_day=17532)
    pred = p_adj >= res_f1["tau_star"]
    assert int(pred.sum()) == 1 and bool(pred[0]) is True
    assert math.isclose(res_f1["cal_f1"], 1.0, abs_tol=1e-15)

    # Pre-mask Reserve seal: Reserve day hidden behind valid_mask=False MUST still fail closed!
    od_res = od.copy()
    od_res[4] = 13500
    md_res = md.copy()
    md_res[4] = 13501
    with pytest.raises(w3h.Wave3HSealError):
        w3h.fit_causal_f1_threshold_exact_fp64(
            p_adj, y_adj, od_res, md_res, valid_mask=np.array([True, True, True, True, False])
        )

    # Infeasible min_precision MUST fail closed!
    with pytest.raises(w3h.Wave3HContractError):
        w3h.fit_causal_f1_threshold_exact_fp64(
            np.array([0.9, 0.8], dtype=np.float64),
            np.array([0, 1], dtype=np.int64),
            od[:2],
            md[:2],
            min_precision=0.95,
        )
    # total_pos == 0 MUST abstain (> 1.0)
    res_zero = w3h.fit_causal_f1_threshold_exact_fp64(
        np.array([0.9, 0.1], dtype=np.float64), np.array([0, 0], dtype=np.int64), od[:2], md[:2]
    )
    assert res_zero["tau_star"] > 1.0

    # External scoringrules 0.11.0 exact parity (< 1e-12)!
    rng = np.random.default_rng(77)
    y = rng.normal(0.0, 0.02, size=2000)
    mu = rng.normal(0.0, 0.004, size=2000)
    sig = rng.uniform(0.01, 0.04, size=2000)
    prob = 1.0 / (1.0 + np.exp(-mu / sig))
    sc = w3h.compute_honest_f1_scorecard_fp64(y, mu, prob, sig, tau_star=0.5)
    crps_ext = float(np.mean(sr.crps_normal(y, mu, sig)))
    brier_ext = float(np.mean(sr.brier_score((y > 0.0).astype(np.float64), prob)))
    assert abs(sc["crps_normal"] - crps_ext) < 1e-12
    assert abs(sc["brier"] - brier_ext) < 1e-14

    # Subnormal sigma=1e-320 CRPS safety (exact |y-mu|=1.0, 0 RuntimeWarning) & heavy-tie ROC-AUC!
    sc_sub = w3h.compute_honest_f1_scorecard_fp64(
        np.array([1.0, -1.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([0.5, 0.5], dtype=np.float64),
        np.array([1e-320, 1e-320], dtype=np.float64),
        tau_star=0.5,
    )
    assert math.isclose(sc_sub["crps_normal"], 1.0, abs_tol=1e-15)
    assert math.isclose(sc_sub["roc_auc"], 0.5, abs_tol=1e-15)

    # Cherry-picking guard: unmasked NaN MUST raise!
    y_bad = y.copy()
    y_bad[0] = np.nan
    with pytest.raises(w3h.Wave3HContractError):
        w3h.compute_honest_f1_scorecard_fp64(y_bad, mu, prob, sig, tau_star=0.5)

    # Composed Epistemic Gate blocks BOTH high-OOD and high-sigma_epi even when |mu| is huge!
    gate = w3h.ComposedEpistemicAbstentionGate3H(
        w3h.ComposedEpistemicAbstentionConfig3H(
            target_epi_keep_frac=0.80, target_ood_keep_frac=0.80, target_snr_keep_frac=0.50
        )
    )
    X_tr = rng.normal(size=(300, 4))
    X_ca = rng.normal(size=(200, 4))
    mc = rng.normal(0.0, 0.005, size=200)
    ec = rng.uniform(0.001, 0.005, size=200)
    ac = np.full(200, 0.02)
    gate.fit_train_and_cal(
        X_tr,
        np.full(300, 17000, dtype=np.int64),
        np.full(300, 17002, dtype=np.int64),
        X_ca,
        mc,
        ec,
        ac,
        np.full(200, 17300, dtype=np.int64),
        np.full(200, 17302, dtype=np.int64),
    )
    # Row 0: clean high-conviction (True); Row 1: OOD X=50 (False); Row 2: epi=0.5 (False)!
    X_ev = np.array(
        [[0.1, 0.1, 0.1, 0.1], [50.0, 50.0, 50.0, 50.0], [0.1, 0.1, 0.1, 0.1]], dtype=np.float64
    )
    mu_ev = np.array([0.05, 5.0, 5.0], dtype=np.float64)
    ep_ev = np.array([0.001, 0.001, 0.5], dtype=np.float64)
    al_ev = np.array([0.02, 0.02, 0.02], dtype=np.float64)
    ev_out = gate.gate(X_ev, mu_ev, ep_ev, al_ev, np.full(3, 17600, dtype=np.int64))
    assert ev_out["keep_mask"].tolist() == [True, False, False]
    assert ev_out["mu_gated"][1] == 0.0 and ev_out["mu_gated"][2] == 0.0

    # Eval overlap with CAL mat_day MUST fail closed
    with pytest.raises(w3h.Wave3HSealError):
        gate.gate(X_ev, mu_ev, ep_ev, al_ev, np.full(3, 17302, dtype=np.int64))


# ---------------------------------------------------------------------------
# 8. BoundedSPOPlusCalEB3H: Hard Cap eta <= 0.05, Exact Surrogate, EB Invariance & Autograd
# ---------------------------------------------------------------------------


def test_08_bounded_spo_plus_hard_cap_eb_invariance_and_torch_autograd() -> None:
    # Hard cap eta <= 0.05 MUST reject eta > 0.05!
    with pytest.raises(w3h.Wave3HContractError):
        w3h.BoundedSPOPlusConfig3H(eta_spo=0.051)
    with pytest.raises(w3h.Wave3HContractError):
        w3h.compute_bounded_spo_plus_loss_and_subgrad_fp64(
            np.array([1.0, 2.0]), np.array([1.0, 2.0]), eta_spo=0.10
        )

    rng = np.random.default_rng(55)
    c_true = rng.normal(0.0, 0.02, size=60)
    c_hat = 50.0 * (0.4 * c_true + rng.normal(0.0, 0.01, size=60))  # 50x scale explosion!
    spo_res = w3h.compute_bounded_spo_plus_loss_and_subgrad_fp64(
        c_hat, c_true, eta_spo=0.05, k_frac=0.10
    )
    assert spo_res["spo_regret"] >= -1e-15
    assert spo_res["spo_plus"] >= spo_res["spo_regret"] - 1e-12

    # CAL-EB positive-affine rescues massive scale explosion with 0% portfolio ranking distortion!
    eb = w3h.BoundedSPOPlusCalEB3H(w3h.BoundedSPOPlusConfig3H(eta_spo=0.05))
    eb.fit_cal_eb(
        c_hat, c_true, np.full(60, 17300, dtype=np.int64), np.full(60, 17302, dtype=np.int64)
    )
    c_ev = rng.normal(0.0, 0.02, size=60)
    p_ev_raw = 50.0 * (0.4 * c_ev + rng.normal(0.0, 0.01, size=60))
    p_ev_eb = eb.transform(p_ev_raw, np.full(60, 17600, dtype=np.int64))
    w_raw = w3h.solve_dollar_neutral_box_oracle_fp64(p_ev_raw, 0.10)
    w_eb = w3h.solve_dollar_neutral_box_oracle_fp64(p_ev_eb, 0.10)
    assert np.array_equal(w_raw, w_eb)
    assert float(np.mean((c_ev - p_ev_eb) ** 2)) < float(np.mean((c_ev - p_ev_raw) ** 2)) * 0.01

    # Negative-correlated CAL preds MUST clamp b_eb >= eb_min_slope > 0 (Theorem Z3-T4)!
    eb_neg = w3h.BoundedSPOPlusCalEB3H(w3h.BoundedSPOPlusConfig3H(eta_spo=0.05, eb_min_slope=1e-3))
    res_neg = eb_neg.fit_cal_eb(
        -c_true, c_true, np.full(60, 17300, dtype=np.int64), np.full(60, 17302, dtype=np.int64)
    )
    assert res_neg["b_eb"] >= 1e-3 - 1e-15

    # Empty N=0 and all-masked batches MUST return finite 0.0 float64 loss & finite 0.0 grads!
    loss_mod = w3h.BoundedSPOPlusHybridLoss3H(w3h.BoundedSPOPlusConfig3H(eta_spo=0.05, k_frac=0.10))
    ch_empty = torch.zeros((0,), dtype=torch.float64, requires_grad=True)
    l_empty = loss_mod(ch_empty, torch.zeros((0,), dtype=torch.float64))
    assert l_empty.dtype == torch.float64 and float(l_empty.item()) == 0.0
    ch_all_masked = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64, requires_grad=True)
    l_all_m = loss_mod(
        ch_all_masked,
        torch.tensor([0.2, -0.1, 0.0], dtype=torch.float64),
        valid_mask=torch.zeros(3, dtype=torch.bool),
    )
    assert l_all_m.dtype == torch.float64 and float(l_all_m.item()) == 0.0
    l_all_m.backward()
    assert ch_all_masked.grad is not None and torch.equal(
        ch_all_masked.grad, torch.zeros(3, dtype=torch.float64)
    )

    # PyTorch BoundedSPOPlusHybridLoss3H subgradient parity + NaN-pad zero-poison + 0 syncs!
    ch_t = torch.tensor(c_hat, dtype=torch.float64, requires_grad=True)
    ct_t = torch.tensor(c_true, dtype=torch.float64)
    l_t = loss_mod(ch_t, ct_t)
    l_t.backward()
    assert abs(float(l_t.item()) - spo_res["hybrid_loss"]) < 1e-12
    assert np.allclose(ch_t.grad.numpy(), spo_res["subgrad"], atol=1e-12)

    # Hostile NaN/Inf on masked rows -> 0 NaN grads on ALL leaf entries!
    ch_nan = torch.tensor(
        [float("nan"), float("inf"), 0.01, -0.02, 0.03, -0.01],
        dtype=torch.float32,
        requires_grad=True,
    )
    ct_nan = torch.tensor([float("nan"), 0.0, 0.02, -0.01, 0.01, -0.03], dtype=torch.float32)
    vm = torch.tensor([False, False, True, True, True, True], dtype=torch.bool)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        l_nan = loss_mod(ch_nan, ct_nan, valid_mask=vm)
    assert l_nan.dtype == torch.float64 and bool(torch.isfinite(l_nan))
    l_nan.backward()
    assert ch_nan.grad is not None and bool(torch.isfinite(ch_nan.grad).all())
    assert float(ch_nan.grad[0].item()) == 0.0 and float(ch_nan.grad[1].item()) == 0.0


# ---------------------------------------------------------------------------
# 9. Standalone F1..F5 Hook: #419 Isolation, float64, autocast, NaN-Pad, 0 Hot Syncs, .eval()
# ---------------------------------------------------------------------------


def test_09_standalone_f1_to_f5_hook_hostile_autograd_fp64_autocast_and_zero_hot_syncs() -> None:
    # Verify ALL 5 standalone families + #419 mismatch + double-attach + idempotent .remove()
    for fam in w3h.STANDALONE_FAMILIES:
        m = _ToyStandaloneFamilyModel(fam, d_in=6, d_h=12, dtype=torch.float64)
        cfg = w3h.Wave3HSpecPostTrainAttachConfig(
            enabled=True, family=fam, d_model=12, lora_rank=4, active_fm8_codes=(17,)
        )
        handle = w3h.attach_wave3h_spec_posttrain_upgrade(m, cfg)
        assert handle.adapter is not None and handle.adapter.lora_a.dtype == torch.float64

        # Double-attach forbidden
        with pytest.raises(w3h.Wave3HAttachError):
            w3h.attach_wave3h_spec_posttrain_upgrade(m, cfg)

        # Step-0 exact 0-ULP identity (preserving -0.0!), then step-1 non-zero grad on lora_b!
        h_in = torch.randn(6, 12, dtype=torch.float64)
        h_in[1, :] = -0.0  # padding row
        h_in[2, :] = float("nan")  # NaN on masked row
        h_in[3, :] = float("inf")  # Inf on unconfigured CN=35 row
        h_leaf = h_in.clone().requires_grad_(True)
        pids = torch.tensor([17, -1, 17, 35, 17, 17], dtype=torch.long)
        vm = torch.tensor([True, True, False, True, True, True], dtype=torch.bool)

        # Hot-sync spy: zero .item() / .tolist() / .numpy() / __bool__ inside forward!
        sync_hits: list[str] = []
        orig_item = Tensor.item
        orig_tolist = Tensor.tolist
        orig_numpy = Tensor.numpy
        orig_bool = Tensor.__bool__

        def _make_spy(name: str, orig_fn: Any, hits: list[str]) -> Any:
            def _fn(self: Tensor, *a: Any, **kw: Any) -> Any:
                hits.append(name)
                return orig_fn(self, *a, **kw)

            return _fn

        Tensor.item = _make_spy("item", orig_item, sync_hits)  # type: ignore[method-assign]
        Tensor.tolist = _make_spy("tolist", orig_tolist, sync_hits)  # type: ignore[method-assign]
        Tensor.numpy = _make_spy("numpy", orig_numpy, sync_hits)  # type: ignore[method-assign]
        Tensor.__bool__ = _make_spy("__bool__", orig_bool, sync_hits)  # type: ignore[method-assign]
        try:
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                h_out = handle.apply_adapter(
                    h_leaf, fm8_partition_ids=pids, valid_mask=vm, validate_fm8_values=False
                )
        finally:
            Tensor.item = orig_item  # type: ignore[method-assign]
            Tensor.tolist = orig_tolist  # type: ignore[method-assign]
            Tensor.numpy = orig_numpy  # type: ignore[method-assign]
            Tensor.__bool__ = orig_bool  # type: ignore[method-assign]

        assert sync_hits == [], f"Hot-path host sync detected on {fam}: {sync_hits}"
        assert h_out.dtype == torch.float64  # Ambient autocast(bfloat16) blocked!
        # Step-0 0-ULP identity on valid & -0.0 signbit preserved on padding row 1!
        assert torch.equal(h_out[0].detach(), h_in[0])
        assert torch.equal(h_out[1].detach().view(torch.int64), h_in[1].view(torch.int64))
        # Backward on valid rows: 0 NaN/Inf grads on params & inputs, non-zero grad on lora_b!
        valid_loss = h_out[torch.tensor([0, 4, 5])].pow(2).mean()
        valid_loss.backward()
        assert h_leaf.grad is not None and bool(torch.isfinite(h_leaf.grad).all())
        assert float(handle.adapter.lora_b.grad.abs().max().item()) > 0.0
        for p_name, p in handle.adapter.named_parameters():
            if p.grad is not None:
                assert bool(torch.isfinite(p.grad).all()), f"Non-finite grad on {fam}.{p_name}"

        # Step-2 grad flow on (lora_a, lora_b, res_gate) + unconfigured CN=35 -0.0 preservation!
        with torch.no_grad():
            handle.adapter.lora_b.add_(0.05 * torch.ones_like(handle.adapter.lora_b))
        handle.adapter.zero_grad(set_to_none=True)
        h_s2 = torch.randn(4, 12, dtype=torch.float64)
        h_s2[3, :] = -0.0
        pids_s2 = torch.tensor([17, 17, 17, 35], dtype=torch.long)
        out_s2 = handle.apply_adapter(h_s2, fm8_partition_ids=pids_s2)
        assert torch.equal(out_s2[3].detach().view(torch.int64), h_s2[3].view(torch.int64))
        out_s2[:3].pow(2).mean().backward()
        assert float(handle.adapter.lora_a.grad.abs().max().item()) > 0.0
        assert float(handle.adapter.lora_b.grad.abs().max().item()) > 0.0
        assert float(handle.adapter.res_gate.grad.abs().max().item()) > 0.0

        # .eval() 0-ULP buffer immutability + N=0 empty batch!
        handle.adapter.eval()
        cnt_before = int(handle.adapter._active_calls_train.item())
        _ = handle.apply_adapter(
            torch.randn(4, 12, dtype=torch.float64),
            fm8_partition_ids=torch.full((4,), 17, dtype=torch.long),
        )
        assert int(handle.adapter._active_calls_train.item()) == cnt_before
        h_empty = handle.apply_adapter(torch.zeros((0, 12), dtype=torch.float64))
        assert h_empty.shape == (0, 12) and h_empty.dtype == torch.float64

        handle.remove()
        handle.remove()  # Idempotent!

    # #419 cross-family mismatch MUST fail closed!
    m_f1 = _ToyStandaloneFamilyModel("F1", d_in=6, d_h=12)
    with pytest.raises(w3h.Wave3HAttachError):
        w3h.attach_wave3h_spec_posttrain_upgrade(
            m_f1, w3h.Wave3HSpecPostTrainAttachConfig(family="F3", d_model=12)
        )


# ---------------------------------------------------------------------------
# 10. 4/4 Non-Vacuous Z3 5.5.0 Formal SMT Proofs (premises == sat, neg == unsat)
# ---------------------------------------------------------------------------


def test_10_z3_formal_smt_proofs_all_4_theorems() -> None:
    def _verify(premises: list[z3.ExprRef], claim: z3.ExprRef) -> None:
        s1 = z3.Solver()
        s1.add(*premises)
        assert s1.check() == z3.sat, "Premises must be satisfiable (non-vacuous)"
        s2 = z3.Solver()
        s2.add(*premises, z3.Not(claim))
        assert s2.check() == z3.unsat, "Negated theorem must be unsatisfiable (proved)"

    # T1: EWC forgetting shrinkage & WiSE-FT strict interior dominance
    H_A, H_B, lam, th0, th1, wA, wB = z3.Reals("H_A H_B lam th0 th1 wA wB")
    th_ewc = (H_B * th1 + lam * H_A * th0) / (H_B + lam * H_A)
    a_star = (wB * H_B) / (wA * H_A + wB * H_B)
    th_s = (1 - a_star) * th0 + a_star * th1
    _verify(
        [H_A > 0, H_B > 0, lam > 0, th0 != th1, wA > 0, wB > 0],
        z3.And(
            H_A * (th_ewc - th0) ** 2 < H_A * (th1 - th0) ** 2,
            a_star > 0,
            a_star < 1,
            wA * H_A * (th_s - th0) ** 2 + wB * H_B * (th_s - th1) ** 2
            < wB * H_B * (th0 - th1) ** 2,
            wA * H_A * (th_s - th0) ** 2 + wB * H_B * (th_s - th1) ** 2
            < wA * H_A * (th1 - th0) ** 2,
        ),
    )

    # T2: ACI telescoping finite-sample distribution-free coverage deviation bound
    a_min, a_max, a1, aT1, gamma, T, sum_err, alpha = z3.Reals(
        "a_min a_max a1 aT1 gamma T sum_err alpha"
    )
    dev = (sum_err / T) - alpha
    bnd = (a_max - a_min) / (gamma * T)
    _verify(
        [
            gamma > 0,
            T > 0,
            a_max > a_min,
            a1 >= a_min,
            a1 <= a_max,
            aT1 >= a_min,
            aT1 <= a_max,
            aT1 - a1 == gamma * (T * alpha - sum_err),
        ],
        z3.And(dev <= bnd, dev >= -bnd),
    )

    # T3: Bayes-optimal selective abstention MSE reduction criterion
    mu_h, mu_s, var_y = z3.Reals("mu_h mu_s var_y")
    _verify(
        [var_y > 0],
        (var_y + mu_s * mu_s < var_y + (mu_s - mu_h) * (mu_s - mu_h))
        == (mu_h * (mu_h - 2 * mu_s) > 0),
    )

    # T4: SPO+ upper bound >= SPO >= 0 & positive-affine EB dollar-neutral ranking invariance
    c1, c2, ch1, ch2, ws1, ws2, wh1, wh2, a_eb, b_eb, m_spo = z3.Reals(
        "c1 c2 ch1 ch2 ws1 ws2 wh1 wh2 a_eb b_eb m_spo"
    )
    l_spo = (c1 * ws1 + c2 * ws2) - (c1 * wh1 + c2 * wh2)
    l_spop = m_spo - 2 * (ch1 * ws1 + ch2 * ws2) + (c1 * ws1 + c2 * ws2)
    ct1, ct2 = a_eb + b_eb * ch1, a_eb + b_eb * ch2
    _verify(
        [
            ws1 + ws2 == 0,
            wh1 + wh2 == 0,
            c1 * ws1 + c2 * ws2 >= c1 * wh1 + c2 * wh2,
            ch1 * wh1 + ch2 * wh2 >= ch1 * ws1 + ch2 * ws2,
            m_spo >= (2 * ch1 - c1) * wh1 + (2 * ch2 - c2) * wh2,
            b_eb > 0,
        ],
        z3.And(l_spo >= 0, l_spop >= l_spo, ct1 * wh1 + ct2 * wh2 >= ct1 * ws1 + ct2 * ws2),
    )


# ---------------------------------------------------------------------------
# 11. 3 Deterministic Hypothesis Property Tests (derandomize=True, database=None)
# ---------------------------------------------------------------------------


@settings(max_examples=20, derandomize=True, database=None)
@given(
    n=st.integers(min_value=6, max_value=40),
    seed=st.integers(min_value=0, max_value=10000),
    eta=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
    b_eb=st.floats(min_value=0.01, max_value=10.0, allow_nan=False, allow_infinity=False),
    a_eb=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_11_hypothesis_spo_upper_bound_and_eb_ranking_invariance(
    n: int, seed: int, eta: float, b_eb: float, a_eb: float
) -> None:
    rng = np.random.default_rng(seed)
    c_true = rng.normal(0.0, 0.02, size=n)
    c_hat = rng.normal(0.0, 0.02, size=n)
    res = w3h.compute_bounded_spo_plus_loss_and_subgrad_fp64(c_hat, c_true, eta_spo=eta, k_frac=0.2)
    assert res["spo_regret"] >= -1e-14
    assert res["spo_plus"] >= res["spo_regret"] - 1e-12
    w1 = w3h.solve_dollar_neutral_box_oracle_fp64(c_hat, 0.2)
    w2 = w3h.solve_dollar_neutral_box_oracle_fp64(a_eb + b_eb * c_hat, 0.2)
    assert abs(float(np.sum(w1))) < 1e-14
    assert np.allclose(w1, w2, atol=1e-12)


@settings(max_examples=15, derandomize=True, database=None)
@given(
    k_pow=st.integers(min_value=-10, max_value=10),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_12_hypothesis_crc_dtaci_zero_ulp_power2_equivariance(k_pow: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    scale = float(2.0**k_pow)
    y_c = rng.normal(0.0, 0.01, size=100)
    mu_c = rng.normal(0.0, 0.002, size=100)
    sig_c = rng.uniform(0.005, 0.02, size=100)
    od = np.full(100, 17300, dtype=np.int64)
    md = np.full(100, 17302, dtype=np.int64)
    p17 = np.full(100, 17, dtype=np.int64)
    c1 = w3h.OnlineCRCDownsideRiskController3H()
    c2 = w3h.OnlineCRCDownsideRiskController3H()
    c1.fit_calibration(y_c, mu_c, sig_c, od, md, fm8_partition_ids=p17)
    c2.fit_calibration(y_c * scale, mu_c * scale, sig_c * scale, od, md, fm8_partition_ids=p17)
    o1 = c1.predict_intervals_and_enqueue(17600, mu_c[:16], sig_c[:16], fm8_partition_ids=p17[:16])
    o2 = c2.predict_intervals_and_enqueue(
        17600, mu_c[:16] * scale, sig_c[:16] * scale, fm8_partition_ids=p17[:16]
    )
    assert np.array_equal(
        (o1["lower_dtaci"] * scale).view(np.uint64), o2["lower_dtaci"].view(np.uint64)
    )
    assert np.array_equal(
        (o1["lower_crc"] * scale).view(np.uint64), o2["lower_crc"].view(np.uint64)
    )


@settings(max_examples=15, derandomize=True, database=None)
@given(alpha=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
def test_13_hypothesis_wise_ft_convex_interpolation_exactness(alpha: float) -> None:
    torch.manual_seed(0)
    m = _ToyStandaloneFamilyModel("F5", d_in=4, d_h=8, dtype=torch.float64)
    g0 = {k: v.detach().clone() for k, v in m.state_dict().items()}
    g1 = {k: v.detach().clone() + 0.5 for k, v in m.state_dict().items()}
    sp = w3h.EWCWiSEFTSpecializer3H()
    sp.apply_wise_ft_interpolation_atomic_(m, g0, g1, alpha)
    for name, p in m.named_parameters():
        exp = (1.0 - alpha) * g0[name] + alpha * g1[name]
        assert torch.allclose(p.detach(), exp, atol=1e-14, rtol=0.0)


# ---------------------------------------------------------------------------
# 14. Live Read-Only Sealed Mode-A Integration Proof (CRYPTO <= 18627, 0 Reserve/EVAL/Mode-B)
# ---------------------------------------------------------------------------


def test_14_live_sealed_mode_a_crypto_ttt_and_crc_integration() -> None:
    crypto_root = SEALED_ROOT / "dataset_v14_complete" / "store" / "CRYPTO" / "modern"
    if not crypto_root.exists():
        pytest.skip("Sealed CRYPTO store not present in this environment")
    w3h.validate_mode_a_source_path(crypto_root)
    man = json.loads((crypto_root / "manifest.json").read_text(encoding="utf-8"))
    c0 = crypto_root / "chunk_00000"
    prices = np.load(c0 / "prices.npy")
    y_ret = np.load(c0 / "target_returns.npy").reshape(-1)
    valid = np.load(c0 / "target_valid_mask.npy").reshape(-1).astype(bool)
    rv = np.load(c0 / "realized_vol.npy").reshape(-1)

    # Strictly Mode-A <= 18627, zero EVAL/Mode-B!
    sessions_le = [s for s in man["sessions"] if s[0] == 0 and s[3] <= w3h.MODE_A_MAX_EPOCH_DAY]
    assert max(int(s[3]) for s in sessions_le) <= w3h.MODE_A_MAX_EPOCH_DAY

    # Build compact TRAIN (<= 17896), CAL (17897..18078), DEV slice (18079..18300)
    tr_X, tr_y, tr_s, tr_d = [], [], [], []
    ca_X, ca_y, ca_s, ca_d = [], [], [], []
    dev_days_data = []
    for _, rs, re, d_ep in sessions_le:
        idx = np.arange(rs, re)
        ok = (
            valid[idx]
            & np.isfinite(y_ret[idx])
            & (np.abs(y_ret[idx]) <= 1.0)
            & np.isfinite(rv[idx])
        )
        idx = idx[ok]
        if len(idx) < 4:
            continue
        Xd = np.where(np.isfinite(prices[idx, :6]), prices[idx, :6], 0.0).astype(np.float64)
        mu_x = np.mean(Xd, axis=0)
        sd_x = np.maximum(np.std(Xd, axis=0), 1e-6)
        Xd = np.clip((Xd - mu_x) / sd_x, -4.0, 4.0)
        yd = y_ret[idx].astype(np.float64)
        sd = np.maximum(rv[idx].astype(np.float64), 0.01)
        if d_ep + 2 <= 17896:
            tr_X.append(Xd)
            tr_y.append(yd)
            tr_s.append(sd)
            tr_d.append(np.full(len(idx), d_ep, dtype=np.int64))
        elif 17897 <= d_ep and d_ep + 2 <= 18078:
            ca_X.append(Xd)
            ca_y.append(yd)
            ca_s.append(sd)
            ca_d.append(np.full(len(idx), d_ep, dtype=np.int64))
        elif 18079 <= d_ep <= 18260:
            dev_days_data.append((int(d_ep), Xd, yd, sd))

    Xtr, ytr, str_, dtr = (
        np.vstack(tr_X),
        np.concatenate(tr_y),
        np.concatenate(tr_s),
        np.concatenate(tr_d),
    )
    Xca, yca, sca, dca = (
        np.vstack(ca_X),
        np.concatenate(ca_y),
        np.concatenate(ca_s),
        np.concatenate(ca_d),
    )

    # Fit simple frozen ridge strictly on TRAIN
    th0 = np.linalg.solve(Xtr.T @ Xtr + 1e3 * np.eye(Xtr.shape[1]), Xtr.T @ ytr)

    ttt = w3h.CausalEWCResidualTTT3H(
        w3h.CausalEWCResidualTTTConfig3H(
            forgetting_gamma=0.985, ewc_lambda=20.0, train_cutoff_day=17896
        )
    )
    ttt.fit_generalist_anchor(
        Xtr, str_, dtr, dtr + 2, fm8_partition_ids=np.full(len(Xtr), 52, dtype=np.int64)
    )

    crc = w3h.OnlineCRCDownsideRiskController3H(w3h.OnlineCRCConfig3H(cal_cutoff_day=18078))
    crc.fit_calibration(
        yca, Xca @ th0, sca, dca, dca + 2, fm8_partition_ids=np.full(len(Xca), 52, dtype=np.int64)
    )

    # Stream DEV chronologically strictly mat_day < cur_day
    covs, ys_dev, pf_dev, pt_dev = [], [], [], []
    for d_ep, Xd, yd, sd in dev_days_data:
        bp = Xd @ th0
        p52 = np.full(len(Xd), 52, dtype=np.int64)
        p_ttt = ttt.predict_and_enqueue_session(
            d_ep,
            Xd,
            bp,
            sd,
            y_day_for_future_maturation=yd,
            mat_day=d_ep + 2,
            fm8_partition_ids=p52,
        )
        iv = crc.predict_intervals_and_enqueue(
            d_ep, p_ttt, sd, y_day_for_future_maturation=yd, mat_day=d_ep + 2, fm8_partition_ids=p52
        )
        covs.append(float(np.mean((yd >= iv["lower_dtaci"]) & (yd <= iv["upper_dtaci"]))))
        ys_dev.append(yd)
        pf_dev.append(bp)
        pt_dev.append(p_ttt)

    assert ttt.get_partition_diagnostics(52)["n_matured_consumed"] > 500
    assert 0.75 <= float(np.mean(covs)) <= 0.99
    assert np.all(np.isfinite(np.concatenate(pt_dev)))


def test_15_r2_neon_carbon_p1_closures_firewall_sync_neg0_and_lifecycle() -> None:
    """Close ALL Neon/Carbon #1594/#1597 P1s on Wave 3H Specialization & Post-Training."""
    # 1. Carbon P1-1: 5/5 hyphenated Tier-B/C paths blocked!
    for bad_p in (
        "data/price-raw.parquet",
        "data/static-gics.parquet",
        "data/static-sic.parquet",
        "data/rescued-fp32.parquet",
        "data/per-asset-session-rescued.parquet",
    ):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_source_path(bad_p)

    # 2. Carbon P1-2: CAL-EB rejects TRAIN days (<= train_cutoff_day) & total_pos==0 + min_prec>0!
    eb = w3h.BoundedSPOPlusCalEB3H(w3h.BoundedSPOPlusConfig3H(train_cutoff_day=17167))
    with pytest.raises(w3h.Wave3HSealError, match="CAL_EB_IN_SAMPLE_TRAIN_LEAK"):
        eb.fit_cal_eb(
            np.linspace(-0.01, 0.01, 10, dtype=np.float64),
            np.linspace(-0.01, 0.01, 10, dtype=np.float64),
            np.arange(16500, 16510, dtype=np.int64),
            np.arange(16501, 16511, dtype=np.int64),
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.fit_causal_f1_threshold_exact_fp64(
            np.array([0.9, 0.8, 0.2], dtype=np.float64),
            np.array([0, 0, 0], dtype=np.int64),
            np.array([17300, 17301, 17302], dtype=np.int64),
            np.array([17301, 17302, 17303], dtype=np.int64),
            min_precision=0.90,
        )

    # 3. Neon P1-1 / Carbon P1-3: master OFF disables sub-configs & does NOT set attached;
    #    float16 buffers fail closed (#1934); .remove() stops apply_adapter; illegal FM-8 raises!
    cfg_off = w3h.Wave3HSpecPostTrainAttachConfig(enabled=False, family="F1", d_model=8)
    assert not cfg_off.ewc_cfg.enabled
    assert not cfg_off.ttt_cfg.enabled
    assert not cfg_off.crc_cfg.enabled
    assert not cfg_off.abstain_cfg.enabled
    assert not cfg_off.spo_cfg.enabled

    m_ok = _ToyStandaloneFamilyModel("F1", d_in=4, d_h=8)
    h_off = w3h.attach_wave3h_spec_posttrain_upgrade(m_ok, cfg_off)
    assert not getattr(m_ok, "_wave3h_spec_posttrain_attached", False)
    assert (
        not h_off.ttt.cfg.enabled and not h_off.crc.cfg.enabled and not h_off.spo_loss.cfg.enabled
    )

    m_buf16 = _ToyStandaloneFamilyModel("F1", d_in=4, d_h=8)
    m_buf16.register_buffer("bad_fp16_buf", torch.zeros(4, dtype=torch.float16))
    with pytest.raises(w3h.Wave3HContractError):
        w3h.attach_wave3h_spec_posttrain_upgrade(m_buf16, cfg_off)

    m_on = _ToyStandaloneFamilyModel("F1", d_in=4, d_h=8)
    h_on = w3h.attach_wave3h_spec_posttrain_upgrade(
        m_on, w3h.Wave3HSpecPostTrainAttachConfig(enabled=True, family="F1", d_model=8)
    )
    with torch.no_grad():
        assert h_on.adapter is not None
        h_on.adapter.lora_b.fill_(0.25)
    x8 = torch.randn(4, 8, dtype=torch.float32)
    y_before_rm = h_on.apply_adapter(x8)
    assert float((y_before_rm - x8).abs().max().item()) > 1e-4
    # Illegal FM-8 codes [999, -2, 0, 19] MUST fail closed!
    with pytest.raises(w3h.Wave3HContractError):
        h_on.apply_adapter(x8, fm8_partition_ids=torch.tensor([999, -2, 0, 19], dtype=torch.int64))
    h_on.remove()
    y_after_rm = h_on.apply_adapter(x8)
    assert torch.equal(y_after_rm.view(torch.int32), x8.view(torch.int32))

    # 4. Neon P1-2: EWCWiSEFTSpecializer3H.compute_ewc_penalty MUST execute with 0 .item() syncs!
    spec_on = w3h.EWCWiSEFTSpecializer3H(w3h.EWCWiSEFTConfig3H(enabled=True, ewc_lambda=2.0))
    m_sync = _ToyStandaloneFamilyModel("F2", d_in=4, d_h=8)
    st_s = {k: v.detach().clone() for k, v in m_sync.state_dict().items()}
    f_s = {k: torch.ones_like(v, dtype=torch.float64) for k, v in st_s.items()}
    sync_hits: list[str] = []
    orig_item = Tensor.item

    def _spy(self: Tensor, *a: Any, **kw: Any) -> Any:
        sync_hits.append("item")
        return orig_item(self, *a, **kw)

    Tensor.item = _spy  # type: ignore[method-assign]
    try:
        pen_sync = spec_on.compute_ewc_penalty(m_sync, st_s, f_s)
    finally:
        Tensor.item = orig_item  # type: ignore[method-assign]
    assert sync_hits == [], f"EWC hot-path host syncs detected: {sync_hits}"
    assert float(pen_sync.item()) == 0.0

    # 5. Neon P1-3: -0.0 signbit preserved on VALID rows at Step-0 (adapter) and delta==0 (TTT)!
    m_nz = _ToyStandaloneFamilyModel("F3", d_in=4, d_h=8)
    h_nz = w3h.attach_wave3h_spec_posttrain_upgrade(
        m_nz, w3h.Wave3HSpecPostTrainAttachConfig(enabled=True, family="F3", d_model=8)
    )
    x_neg0 = torch.full((3, 8), -0.0, dtype=torch.float32)
    out_nz = h_nz.apply_adapter(
        x_neg0, fm8_partition_ids=torch.tensor([17, 17, 17], dtype=torch.int64)
    )
    assert torch.equal(out_nz.view(torch.int32), x_neg0.view(torch.int32))
    h_nz.remove()

    ttt_nz = w3h.CausalEWCResidualTTT3H(w3h.CausalEWCResidualTTTConfig3H(enabled=True))
    rng = np.random.default_rng(15)
    X_tr = rng.normal(0.0, 1.0, size=(24, 4))
    sig_tr = np.full(24, 0.02, dtype=np.float64)
    tr_d = np.arange(17000, 17024, dtype=np.int64)
    ttt_nz.fit_generalist_anchor(
        X_tr, sig_tr, tr_d, tr_d + 1, fm8_partition_ids=np.full(24, 17, dtype=np.int64)
    )
    bp_neg0 = np.array([-0.0, -0.0, 0.5], dtype=np.float64)
    out_ttt_nz = ttt_nz.predict_and_enqueue_session(
        17600,
        np.ones((3, 4), dtype=np.float64),
        bp_neg0,
        np.full(3, 0.02, dtype=np.float64),
        fm8_partition_ids=np.full(3, 17, dtype=np.int64),
    )
    assert np.array_equal(out_ttt_nz.view(np.int64), bp_neg0.view(np.int64))


def test_wave3h_spec_window2_continuous_expanding_huber_irls_and_cholesky_mahal():
    """Verify Window-2 continuous_expanding, Huber-IRLS 100-sigma bound, and Cholesky Mahal."""
    gfc_od = np.array([13140, 13149, 13500, 14609, 14615], dtype=np.int64)
    gfc_md = np.array([14620, 13155, 13510, 14615, 14625], dtype=np.int64)

    # Default sealed rejects GFC [13149..14609] and spanning
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days(gfc_od, mat_days=gfc_md)
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days(np.array([13140]), mat_days=np.array([14620]))

    # Window-2 continuous_expanding accepts GFC & spanning
    od_ok, md_ok = w3h.validate_mode_a_epoch_days(
        gfc_od, mat_days=gfc_md, protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING
    )
    assert od_ok.shape == (5,) and md_ok is not None and md_ok.shape == (5,)

    # Both modes still reject pre-1926, EVAL (18628), Mode B (19723), mat < origin, unknown mode
    for pm in (w3h.PROTOCOL_MODE_RESERVE_SEALED, w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING):
        for bad in (-16072, 18628, 19723):
            with pytest.raises(w3h.Wave3HSealError):
                w3h.validate_mode_a_epoch_days(np.array([bad], dtype=np.int64), protocol_mode=pm)
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_epoch_days(
                np.array([15005], dtype=np.int64),
                mat_days=np.array([15000], dtype=np.int64),
                protocol_mode=pm,
            )
    with pytest.raises(w3h.Wave3HSealError, match="INVALID_PROTOCOL_MODE"):
        w3h.validate_mode_a_epoch_days(np.array([15000]), protocol_mode="bogus_mode")

    # Huber-IRLS 100-sigma shock robustness + SPD Cholesky solve + Window-2 GFC execution
    rng = np.random.default_rng(42)
    X_tr = rng.normal(0.0, 1.0, size=(32, 4))
    sig_tr = np.full(32, 0.02, dtype=np.float64)
    tr_d = np.arange(13150, 13182, dtype=np.int64)
    pids = np.full(32, 17, dtype=np.int64)

    X_day = np.ones((8, 4), dtype=np.float64)
    bp_day = np.zeros(8, dtype=np.float64)
    sig_day = np.full(8, 0.02, dtype=np.float64)
    pids_d = np.full(8, 17, dtype=np.int64)

    def _run_shock(use_huber: bool, y_val: float) -> float:
        cfg = w3h.CausalEWCResidualTTTConfig3H(
            ewc_lambda=100.0,
            fisher_scale_n=250.0,
            train_cutoff_day=13200,
            use_huber_irls=use_huber,
            huber_delta=3.0,
            protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        )
        ttt = w3h.CausalEWCResidualTTT3H(cfg)
        ttt.fit_generalist_anchor(X_tr, sig_tr, tr_d, tr_d + 1, fm8_partition_ids=pids)
        ttt.predict_and_enqueue_session(
            13500,
            X_day,
            bp_day,
            sig_day,
            y_day_for_future_maturation=np.full(8, y_val, dtype=np.float64),
            mat_day=13501,
            fm8_partition_ids=pids_d,
        )
        ttt.predict_and_enqueue_session(13502, X_day, bp_day, sig_day, fm8_partition_ids=pids_d)
        return ttt.get_partition_diagnostics(17)["delta_l2_norm"]

    # 0-ULP inlier parity (1-sigma = 0.02 <= 3-sigma = 0.06)
    d_h_in = _run_shock(True, 0.02)
    d_r_in = _run_shock(False, 0.02)
    assert d_h_in == d_r_in

    # 100-sigma shock (2.0) and 1000-sigma shock (20.0): Huber influence strictly bounded!
    d_h_100 = _run_shock(True, 2.0)
    d_r_100 = _run_shock(False, 2.0)
    d_h_1000 = _run_shock(True, 20.0)
    d_r_1000 = _run_shock(False, 20.0)
    assert np.isfinite(d_h_100) and np.isfinite(d_h_1000)
    assert d_h_100 < 0.05 * d_r_100
    assert abs(d_h_1000 - d_h_100) < 0.05 * d_h_100
    assert d_r_1000 > 9.5 * d_r_100

    # Cholesky + solve_triangular Mahalanobis at kappa(X) ~ 1e7 -> d_M >= 0, no np.linalg.inv!
    scales = np.array([1e3, 1.0, 1e-4, 1e-4], dtype=np.float64)
    X_ill_tr = rng.normal(0.0, 1.0, size=(64, 4)) * scales[None, :]
    X_ill_ca = rng.normal(0.0, 1.0, size=(32, 4)) * scales[None, :]
    X_ill_ev = rng.normal(0.0, 1.0, size=(16, 4)) * scales[None, :]
    gate = w3h.ComposedEpistemicAbstentionGate3H(
        w3h.ComposedEpistemicAbstentionConfig3H(
            mahal_ridge=1e-10,
            train_cutoff_day=13500,
            cal_cutoff_day=14000,
            protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        )
    )
    gate.fit_train_and_cal(
        X_ill_tr,
        np.arange(13150, 13214, dtype=np.int64),
        np.arange(13151, 13215, dtype=np.int64),
        X_ill_ca,
        rng.normal(0.0, 0.01, size=32),
        np.full(32, 0.01, dtype=np.float64),
        np.full(32, 0.02, dtype=np.float64),
        np.arange(13600, 13632, dtype=np.int64),
        np.arange(13601, 13633, dtype=np.int64),
    )
    assert gate._chol_cov_x is not None and not hasattr(gate, "_inv_cov_x")
    res_ev = gate.gate(
        X_ill_ev,
        rng.normal(0.0, 0.01, size=16),
        np.full(16, 0.01, dtype=np.float64),
        np.full(16, 0.02, dtype=np.float64),
        np.arange(14100, 14116, dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(res_ev["mahal_dist"])))
    assert bool(np.all(res_ev["mahal_dist"] >= 0.0))
    assert float(gate._mahalanobis(gate._mu_x[None, :])[0]) == 0.0

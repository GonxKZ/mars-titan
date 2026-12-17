#!/usr/bin/env python3
"""Hostile CPU test suite for Wave 3K — Zero-Gap 2025-2026 Frontier Engine (F1..F5)."""

from __future__ import annotations

import ast
import math
import pathlib
import re
from typing import Any
from urllib.parse import quote

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.v15.families import wave3k_zero_gap_frontier_5families as w3k

_MOD_PATH = pathlib.Path(w3k.__file__).resolve()

_HOT_METHODS = {
    "forward",
    "passive_predict",
    "_masked_causal_attn",
    "_pass_step",
    "route_weights",
    "_compute_tensor",
    "step",
    "read",
    "_ttt_step_tensor",
    "ttt_update",
    "rotate_so2",
    "decay_factor",
    "_retrieve_tensor",
    "_ttc_weights",
}


class _Dummy(nn.Module):
    def __init__(self, family_id: str, *, use_family_attr: bool = False) -> None:
        super().__init__()
        if use_family_attr:
            self.family = family_id
        else:
            self.family_id = family_id
        self.proj = nn.Linear(16, 16)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def _bits(t: Tensor) -> Tensor:
    return t.view(torch.int64) if t.dtype == torch.float64 else t.view(torch.int32)


class _SyncSpy:
    def __init__(
        self,
        mp: pytest.MonkeyPatch,
        methods: tuple[str, ...] = ("item", "tolist", "numpy", "__bool__", "cpu"),
    ) -> None:
        self.calls: list[str] = []
        for name in methods:
            orig = getattr(torch.Tensor, name)

            def _wrap(self_t: Tensor, *a: Any, _o: Any = orig, _n: str = name, **k: Any) -> Any:
                self.calls.append(_n)
                return _o(self_t, *a, **k)

            mp.setattr(torch.Tensor, name, _wrap)


# ---------------------------------------------------------------------------
# 1. Static purity & zero hot-path host syncs
# ---------------------------------------------------------------------------


def test_01_static_purity_zero_asserts_zero_cloud_and_zero_hot_syncs() -> None:
    raw = _MOD_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in raw
    src = raw.decode("utf-8")
    banned_cloud = "|".join(
        ["co" + "lab", "kag" + "gle", "run" + "pod", "vast" + r"\.ai", "modal" + r"\.com"]
    )
    assert re.search(banned_cloud, src, re.IGNORECASE) is None
    tree = ast.parse(src)
    assert [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    banned = {"half", "bfloat16", "float16", "scatter_add_", "index_add_", "float8_e4m3fn"}
    assert [
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in banned
    ] == []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(("wave3" in nm) or nm.startswith("mars_titan") for nm in names)
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _HOT_METHODS:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in (
                    "item",
                    "tolist",
                    "numpy",
                    "cpu",
                ):
                    offenders.append(f"{node.name}:{sub.attr}")
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "bool"
                ):
                    offenders.append(f"{node.name}:bool()")
    assert offenders == [], offenders


# ---------------------------------------------------------------------------
# 2. Seven non-vacuous Z3 SMT proofs
# ---------------------------------------------------------------------------


def test_02_z3_eight_non_vacuous_universal_proofs() -> None:
    proofs = w3k.run_z3_wave3k_formal_proofs()
    assert len(proofs) == 8
    for name, rec in proofs.items():
        assert rec == {"premises": "sat", "negation": "unsat", "proved": True}, name


# ---------------------------------------------------------------------------
# 3. Mode-A seals, 31/31 firewall attacks, & Wave3KConfig.__post_init__
# ---------------------------------------------------------------------------


def test_03_mode_a_seals_31_attack_firewall_and_config_post_init() -> None:
    assert w3k.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    w3k.validate_mode_a_epochs_3k(np.array([-16071, 0, 13148], dtype=np.int64))
    w3k.validate_mode_a_epochs_3k(np.array([14610, 17149, 18627], dtype=np.int64))
    for bad in (
        [-16072],
        [13149],
        [14000],
        [14609],
        [18628],
        [19722],
        [19723],
        [13148, 14610],
        [14610, 13148],
    ):
        with pytest.raises(w3k.Wave3KSealError):
            w3k.validate_mode_a_epochs_3k(np.array(bad, dtype=np.int64))
    with pytest.raises(w3k.Wave3KSealError, match="MODE_B"):
        w3k.validate_mode_a_epochs_3k(np.array([19723], dtype=np.int64))
    with pytest.raises(w3k.Wave3KFamilyError):
        w3k.Wave3KConfig(family_id="F99_ILLEGAL")
    with pytest.raises(w3k.Wave3KContractError):
        w3k.Wave3KConfig(active_fm8_codes=(19,))
    with pytest.raises(w3k.Wave3KContractError):
        w3k.Wave3KConfig(latent_dim=-4)

    enc20 = "mode_b"
    for _ in range(20):
        enc20 = quote(enc20, safe="")
    nested = "%" + "25" * 19 + "2e%2e/eval.parquet"
    attacks = [
        "data/price-raw/us.parquet",
        "static-gics.parquet",
        "static-sic.parquet",
        "x_rescued-fp32.parquet",
        "per-asset-session-rescued.parquet",
        "preds-eval_F1.parquet",
        "data/\u200bmode_a.parquet",
        "../secrets/mode_a.parquet",
        "data/" + enc20 + ".parquet",
        nested,
        "data/2021eval.parquet",
        "data/2007reserve.parquet",
        "scaler_train.json",
        "scaler-train.json",
        "intraday_10tf.parquet",
        "intraday_10tf_v2.parquet",
        "mode-b/us.parquet",
        "eval2021.parquet",
        "reserve2007.parquet",
        "holdout_2024.parquet",
        "omni_5fam.parquet",
        "\uff4d\uff4f\uff44\uff45\uff3f\uff42.parquet",
        "data/\x07bell.parquet",
        "data/a\x00b.parquet",
        "C:\\..\\x.parquet",
        "data/finra_cnms.parquet",
        "data/finra_short.parquet",
        "ext/quantmind_v1.parquet",
        "data/eval1.parquet",
        "data/reserve2.parquet",
        "data/post_2023.parquet",
        "data/post_2024.parquet",
    ]
    assert len(attacks) >= 31
    for a in attacks:
        with pytest.raises(w3k.Wave3KSealError):
            w3k.validate_source_firewall_3k(a)
    clean = (
        "sealed_v15_mode_a_wave3k",
        "market_session_1m_rescued_fp64.parquet",
        "reports/evaluate_plan.json",
        "us_10yr_daily.parquet",
        "top10_equities_daily.parquet",
    )
    assert w3k.validate_source_firewall_3k(clean) == clean


# ---------------------------------------------------------------------------
# 4. Pillar 1: SIGReg Epps-Pulley (LeJEPA FP64)
# ---------------------------------------------------------------------------


def test_04_sigreg_epps_pulley_gaussian_vs_collapse_and_zero_nan_grads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    rng_before = torch.get_rng_state()
    sr = w3k.SIGRegEppsPulleyFP64(32, n_slices=32, seed=7)
    assert torch.equal(torch.get_rng_state(), rng_before)
    # Standard isotropic Gaussian N(0, I) -> tiny Epps-Pulley loss
    z_gauss = torch.randn(4096, 32, dtype=torch.float64)
    l_gauss = float(sr(z_gauss).detach())
    # Collapsed (constant / zero-variance) -> much larger loss AND finite non-NaN gradients!
    z_zero = torch.zeros(128, 32, dtype=torch.float64, requires_grad=True)
    l_zero = sr(z_zero)
    l_zero.backward()
    assert bool(torch.isfinite(l_zero)) and bool(torch.isfinite(z_zero.grad).all())
    assert float(l_zero.detach()) > 10.0 * l_gauss and l_gauss < 5e-3
    # Rank-1 correlated collapse also strongly penalized
    v = torch.randn(1024, 1, dtype=torch.float64)
    l_rank1 = float(sr(v.expand(1024, 32)).detach())
    assert l_rank1 > 10.0 * l_gauss
    # NaN-masked rows + zero host syncs + ambient autocast 0-ULP
    z_nan = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        z_nan[0] = float("nan")
    mask = torch.ones(64, dtype=torch.bool)
    mask[0] = False
    ref = sr(z_nan, mask=mask)
    spy = _SyncSpy(monkeypatch)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        amb = sr(z_nan, mask=mask)
    assert spy.calls == []
    monkeypatch.undo()
    assert torch.equal(_bits(ref), _bits(amb))
    amb.backward()
    assert bool(torch.isfinite(z_nan.grad).all())
    # FM-8 z_idio-only vol-standardized SIGReg: macro crash invariant AND no 250x US/CRYPTO spike
    z_bn = torch.randn(2, 128, 32, dtype=torch.float64)
    z_bn[:, :64] *= 0.5  # US sigma=0.5
    z_bn[:, 64:] *= 3.0  # CRYPTO sigma=3.0
    pid_bn = torch.tensor([[17] * 64 + [52] * 64] * 2, dtype=torch.int64)
    z_crash = z_bn.clone()
    z_crash[:, :64] += 50.0  # pure macro shift in partition 17
    l_base = sr(z_bn, fm8_partition_ids=pid_bn)
    l_crash = sr(z_crash, fm8_partition_ids=pid_bn)
    assert abs(float(l_base.detach()) - float(l_crash.detach())) < 1e-12
    assert float(l_base.detach()) < 0.02  # per-partition vol-std avoids 250x mixture spike
    # enabled=False -> exact 0.0; #1934 rejects fp16/bf16
    sr_off = w3k.SIGRegEppsPulleyFP64(32, enabled=False)
    assert float(sr_off(z_gauss).detach()) == 0.0
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(w3k.Wave3KPrecisionError):
            sr(torch.zeros(8, 32, dtype=bad_dt))


# ---------------------------------------------------------------------------
# 5. Pillar 2: Manifold Hyper-Connection (mHC Birkhoff Polytope FP64)
# ---------------------------------------------------------------------------


def test_05_mhc_birkhoff_doubly_stochastic_spectral_norm_and_off_neg_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(1)
    logits = torch.randn(4, 4, dtype=torch.float64) * 8.0
    hm = w3k.sinkhorn_birkhoff_fp64(logits, n_iters=24)
    assert bool((hm > 0).all())
    assert float((hm.sum(dim=-1) - 1.0).abs().max()) < 1e-12
    assert float((hm.sum(dim=-2) - 1.0).abs().max()) < 1e-12
    assert float(torch.linalg.svdvals(hm).max()) <= 1.0 + 1e-12
    # Near-identity logits=4*I stays sharply diagonal (> 0.94, exact clamp(-20,20) alignment)
    hm_id = w3k.sinkhorn_birkhoff_fp64(torch.eye(4, dtype=torch.float64) * 4.0)
    assert float(torch.diagonal(hm_id).min()) > 0.94
    # Lane orthogonality loss: 0 on orthogonal lanes, 1 on collapsed identical lanes
    orth_lanes = torch.eye(4, 16, dtype=torch.float64).unsqueeze(0)
    col_lanes = torch.ones(1, 4, 16, dtype=torch.float64)
    assert float(w3k.ManifoldHyperConnection3K.lane_orthogonality_loss(orth_lanes)) < 1e-14
    assert (
        abs(float(w3k.ManifoldHyperConnection3K.lane_orthogonality_loss(col_lanes)) - 1.0) < 1e-12
    )
    # Deep composition of 64 random Birkhoff matrices never explodes norm
    x = torch.randn(3, 4, 16, dtype=torch.float64)
    norm0 = float(x.pow(2).sum())
    cur = x
    for _ in range(64):
        mhc = w3k.ManifoldHyperConnection3K(16, dtype=torch.float64)
        with torch.no_grad():
            mhc.h_logits.copy_(torch.randn(4, 4, dtype=torch.float64) * 3.0)
        cur = mhc(cur)
    assert float(cur.pow(2).sum().detach()) <= norm0 + 1e-11
    # enabled=False -> 0-ULP bit-exact preserving -0.0; ambient autocast 0-ULP; 0 host syncs
    mhc_off = w3k.ManifoldHyperConnection3K(16, enabled=False, dtype=torch.float64)
    x_nz = torch.randn(2, 4, 16, dtype=torch.float64)
    x_nz[0, 0, 0] = -0.0
    assert torch.equal(_bits(mhc_off(x_nz)), _bits(x_nz))
    mhc32 = w3k.ManifoldHyperConnection3K(16, dtype=torch.float32)
    x32 = torch.randn(2, 4, 16, dtype=torch.float32)
    ref = mhc32(x32)
    spy = _SyncSpy(monkeypatch)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        amb = mhc32(x32)
    assert spy.calls == []
    monkeypatch.undo()
    assert torch.equal(_bits(ref), _bits(amb))
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(w3k.Wave3KPrecisionError):
            w3k.sinkhorn_birkhoff_fp64(torch.zeros(4, 4, dtype=bad_dt))


# ---------------------------------------------------------------------------
# 6. Pillar 3: Action-Conditioned World Predictor (V-JEPA 2-AC)
# ---------------------------------------------------------------------------


def test_06_action_conditioned_predictor_passive_zero_ulp_and_counterfactual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(2)
    pred = w3k.ActionConditionedWorldPredictor3K(16, dtype=torch.float64)
    z = torch.randn(2, 5, 16, dtype=torch.float64)
    z[0, 0, 0] = -0.0
    dt = torch.full((2, 5), 5.0, dtype=torch.float64)
    dtau = torch.full((2, 5), 3.0, dtype=torch.float64)
    p_ref = pred.passive_predict(z, dt, dtau)
    # action=None AND zero action both give 0-ULP bit-exact passive prediction
    spy = _SyncSpy(monkeypatch)
    p_none, imp_none = pred(z, dt, dtau, action=None)
    p_zero, imp_zero = pred(z, dt, dtau, action=torch.zeros(2, 5, 3, dtype=torch.float64))
    assert spy.calls == []
    monkeypatch.undo()
    assert torch.equal(_bits(p_ref), _bits(p_none)) and torch.equal(_bits(p_ref), _bits(p_zero))
    assert bool((imp_none == 0).all()) and bool((imp_zero == 0).all())
    # Non-zero action shifts counterfactual future & produces positive impact proxy
    act = torch.tensor([[[0.05, 0.10, 0.002]] * 5] * 2, dtype=torch.float64)
    p_cf, imp_cf = pred(z, dt, dtau, action=act)
    assert not torch.equal(p_cf, p_ref) and bool((imp_cf > 0).all())
    # [W3K-F01] Smooth continuity at a=0: nonzero RL gradient at a=0 & zero cliff at a=1e-300
    a_zero_g = torch.zeros(2, 5, 3, dtype=torch.float64, requires_grad=True)
    p_z, _ = pred(z, dt, dtau, action=a_zero_g)
    p_z.pow(2).sum().backward()
    assert a_zero_g.grad is not None and bool(torch.isfinite(a_zero_g.grad).all())
    assert float(a_zero_g.grad.abs().max()) > 1e-6
    a_tiny = torch.zeros(2, 5, 3, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        a_tiny[..., 0] = 1e-300
    p_tiny, imp_tiny = pred(z, dt, dtau, action=a_tiny)
    assert float((p_tiny - p_ref).detach().abs().max()) < 1e-100
    assert bool((imp_tiny > 0).all()) and float(imp_tiny.detach().abs().max()) < 1e-100
    imp_tiny.sum().backward()
    assert a_tiny.grad is not None and bool(torch.isfinite(a_tiny.grad).all())
    assert float(a_tiny.grad[..., 0].abs().min()) > 1e-6
    # [W3K-P1-01] FP32 subnormal-squared (1e-25) & huge FP64 (1e200): exact finite norm + grads
    for dt_t, mag in ((torch.float64, 1e-300), (torch.float32, 1e-25), (torch.float64, 1e200)):
        v_ex = torch.tensor([mag, 0.0], dtype=dt_t, requires_grad=True)
        n_ex = w3k._safe_norm(v_ex, dim=-1)
        assert bool(torch.isfinite(n_ex)) and abs(float(n_ex.detach()) - mag) <= 1e-6 * mag
        n_ex.backward()
        assert v_ex.grad is not None and bool(torch.isfinite(v_ex.grad).all())
        assert abs(float(v_ex.grad[0]) - 1.0) < 1e-6
    a_huge = torch.zeros(2, 5, 3, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        a_huge[..., 0] = 1e200
    p_huge, imp_huge = pred(z, dt, dtau, action=a_huge)
    assert bool(torch.isfinite(p_huge).all()) and bool(torch.isfinite(imp_huge).all())
    (p_huge.sum() + imp_huge.sum()).backward()
    assert a_huge.grad is not None and bool(torch.isfinite(a_huge.grad).all())
    # dt == 0 -> exact -0.0-preserving identity
    z_id, _ = pred(z, torch.zeros_like(dt), torch.zeros_like(dtau), action=act)
    assert torch.equal(_bits(z_id), _bits(z))


# ---------------------------------------------------------------------------
# 7. Pillar 4: MLA + NSA Causal Attention & Elastic LOTUS Loop
# ---------------------------------------------------------------------------


def test_07_mla_nsa_strict_causality_elastic_lotus_shared_ptrs_and_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(3)
    nsa = w3k.MLANSACausalAttention3K(
        16,
        n_heads=2,
        kv_rank=8,
        rope_dim=4,
        block_size=3,
        topk=3,
        local_window=3,
        dtype=torch.float64,
    )
    x = torch.randn(2, 12, 16, dtype=torch.float64)
    sc = torch.rand(2, 12, dtype=torch.float64)
    spy = _SyncSpy(monkeypatch)
    y1 = nsa(x, sc)
    assert spy.calls == []
    monkeypatch.undo()
    # Strict causality: mutating future tokens & future shock scores never alters earlier outputs
    for cut in (1, 4, 7, 11):
        xm, scm = x.clone(), sc.clone()
        xm[:, cut:] += 1e5
        scm[:, cut:] += 1e6
        ym = nsa(xm, scm)
        assert torch.equal(_bits(y1[:, :cut]), _bits(ym[:, :cut]))
    # [W3K-F06] Extreme negative past shock score (-1e35) never evicted by future tokens (-inf)
    sc_neg = torch.full((2, 12), -1e35, dtype=torch.float64)
    y_neg1 = nsa(x, sc_neg)
    x_fut, sc_fut = x.clone(), sc_neg.clone()
    x_fut[:, 4:] += 1e5
    sc_fut[:, 4:] = 1e35
    assert torch.equal(_bits(y_neg1[:, :4]), _bits(nsa(x_fut, sc_fut)[:, :4]))
    # Elastic LOTUS loop: single shared block (verified data_ptr), surprise increases depth
    loop = w3k.ElasticLOTUSLoop3K(16, n_heads=2, max_passes=3, dtype=torch.float64)
    assert len([m for m in loop.modules() if isinstance(m, w3k.MLANSACausalAttention3K)]) == 1
    ptrs = {p.data_ptr() for p in loop.attn.parameters()}
    assert len(ptrs) == len(list(loop.attn.parameters()))
    r_low = loop(x, surprise=torch.full((2, 12), 0.1, dtype=torch.float64))
    r_mid = loop(x, surprise=torch.full((2, 12), 1.8, dtype=torch.float64))
    r_hi = loop(x, surprise=torch.full((2, 12), 5.0, dtype=torch.float64))
    assert float(r_low["expected_depth"].mean()) < float(r_mid["expected_depth"].mean())
    assert float(r_mid["expected_depth"].mean()) < float(r_hi["expected_depth"].mean())
    assert len(r_hi["per_pass"]) == 3 and not torch.equal(r_hi["per_pass"][0], r_hi["per_pass"][2])
    loss_lotus = w3k.ElasticLOTUSLoop3K.lotus_supervision_loss(
        r_hi["per_pass"], torch.randn_like(x)
    )
    assert bool(torch.isfinite(loss_lotus))
    # enabled=False -> 0-ULP -0.0 preserved
    x_nz = x.clone()
    x_nz[0, 0, 0] = -0.0
    assert torch.equal(
        _bits(w3k.MLANSACausalAttention3K(16, enabled=False, dtype=torch.float64)(x_nz)),
        _bits(x_nz),
    )
    assert torch.equal(
        _bits(w3k.ElasticLOTUSLoop3K(16, enabled=False, dtype=torch.float64)(x_nz)["out"]),
        _bits(x_nz),
    )


# ---------------------------------------------------------------------------
# 8. Pillar 5: Causal Haar Wavelet Denoising & FM-8 Dirichlet Energy Reg
# ---------------------------------------------------------------------------


def test_08_causal_haar_roundtrip_causality_and_fm8_dirichlet_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(4)
    x = torch.randn(2, 16, 12, dtype=torch.float64)
    approx, details = w3k.causal_haar_decompose(x, levels=3)
    rec = w3k.causal_haar_reconstruct(approx, details)
    assert float((rec - x).abs().max()) < 1e-13
    # Non-overlapping dyadic pairs satisfy exact Parseval energy conservation
    a1, d1 = w3k.causal_haar_decompose(x, levels=1)
    e_in = float(x.pow(2).sum())
    e_out = float(a1[:, 1::2].pow(2).sum() + d1[0][:, 1::2].pow(2).sum())
    assert abs(e_in - e_out) < 1e-12
    # Strict causality of denoiser + [W3K-F09] zero DC edge bias on constant signal
    den = w3k.CausalHaarWaveletDenoise3K(12, levels=3, dtype=torch.float64)
    y1 = den(x)
    x2 = x.clone()
    x2[:, 8:] += 1e5
    assert torch.equal(_bits(y1[:, :8]), _bits(den(x2)[:, :8]))
    c10 = torch.full((2, 16, 12), 10.0, dtype=torch.float64)
    assert float((den(c10) - c10).detach().abs().max()) < 1e-12
    # FM-8 Dirichlet energy: zero cross-market bleed, penalizes collapsed partition, rejects bad IDs
    dreg = w3k.FM8DirichletEnergyReg3K(energy_floor=0.5)
    pid = torch.tensor([[17, 17, 17, 35, 35, 35, -1]], dtype=torch.int64)
    z = torch.randn(1, 7, 16, dtype=torch.float64)
    spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
    _, e1 = dreg(z, pid)
    assert spy.calls == []
    monkeypatch.undo()
    z_shock = z.clone()
    z_shock[:, 3:6] += 1e4
    _, e2 = dreg(z_shock, pid)
    assert torch.equal(_bits(e1[:, 0]), _bits(e2[:, 0]))  # partition 17 bit-exact invariant
    # Collapsed partition -> positive loss & nonzero finite gradients
    z_col = torch.ones(1, 7, 16, dtype=torch.float64, requires_grad=True)
    lc, _ = dreg(z_col, pid)
    assert float(lc.detach()) > 0.0
    lc.backward()
    assert bool(torch.isfinite(z_col.grad).all())
    # Corrupt FM-8 partition IDs rejected fail-closed
    with pytest.raises(w3k.Wave3KContractError):
        dreg(z, torch.tensor([[999, -2, 19, 17, 35, 52, -1]], dtype=torch.int64))


# ---------------------------------------------------------------------------
# 9. Pillar 6: NorMuon Spectral Optimizer
# ---------------------------------------------------------------------------


def test_09_normuon_polar_express_spectral_decay_adamw_routing_and_zero_syncs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(5)
    # Ill-conditioned 2D matrix -> Polar-Express NS-5 compresses spectrum toward 1, zero-safe
    u, _, vt = torch.linalg.svd(torch.randn(8, 12, dtype=torch.float64), full_matrices=False)
    ill = (
        u
        @ torch.diag(torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05], dtype=torch.float64))
        @ vt
    )
    orth = w3k.newton_schulz_polar_express_fp64(ill, steps=5)
    sv = torch.linalg.svdvals(orth)
    # [W3K-F02] Exact monotone quintic: zero overshoot above 1.0 & strong spectrum compression
    assert float(sv.max()) <= 1.0 + 1e-12 and float(sv.max() / sv.min()) < 20.0
    # Tikhonov spectral damping suppresses tiny noise singular values vs undamped NS-5
    ill_noise = (
        u
        @ torch.diag(
            torch.tensor([10.0, 5.0, 2.0, 1.0, 1e-3, 1e-3, 1e-3, 1e-3], dtype=torch.float64)
        )
        @ vt
    )
    sv_raw = torch.linalg.svdvals(
        w3k.newton_schulz_polar_express_fp64(ill_noise, steps=5, damping=0.0)
    )
    sv_dmp = torch.linalg.svdvals(
        w3k.newton_schulz_polar_express_fp64(ill_noise, steps=5, damping=0.05)
    )
    assert float(sv_dmp.min()) < 0.05 * float(sv_raw.min()) and float(sv_dmp.max()) > 0.8
    # [W3K-F02] Column-centered matrix (W^T 1 == 0) STILL receives nonzero spectral WD
    w_ctr = torch.randn(8, 12, dtype=torch.float64) * 3.0
    w_ctr = w_ctr - w_ctr.mean(dim=0, keepdim=True)
    p_ctr = nn.Parameter(w_ctr.clone())
    s0_ctr = float(torch.linalg.svdvals(p_ctr.detach()).max())
    opt_wd = w3k.NorMuonSpectralOptimizer3K([p_ctr], lr=0.1, weight_decay=0.5)
    p_ctr.grad = torch.zeros_like(p_ctr)
    opt_wd.step()
    s1_ctr = float(torch.linalg.svdvals(p_ctr.detach()).max())
    assert s1_ctr < s0_ctr * 0.98
    assert torch.equal(
        w3k.newton_schulz_polar_express_fp64(torch.zeros(6, 6, dtype=torch.float64)),
        torch.zeros(6, 6, dtype=torch.float64),
    )
    # Joint 2D (NorMuon) + 1D (AdamW) optimization decreases quadratic objective with 0 host syncs
    w2d = nn.Parameter(torch.randn(8, 12, dtype=torch.float64))
    b1d = nn.Parameter(torch.randn(8, dtype=torch.float64))
    target = torch.randn(8, 12, dtype=torch.float64)
    opt = w3k.NorMuonSpectralOptimizer3K(
        [w2d, b1d], lr=2e-1, adam_lr=2e-1, weight_decay=1e-2, spectral_damping=1e-2
    )
    loss0 = float((((w2d - target) ** 2).mean() + (b1d**2).mean()).detach())
    spy = _SyncSpy(monkeypatch)
    for _ in range(25):
        opt.zero_grad()
        loss = ((w2d - target) ** 2).mean() + (b1d**2).mean()
        loss.backward()
        opt.step()
    assert spy.calls == []
    monkeypatch.undo()
    loss1 = float((((w2d - target) ** 2).mean() + (b1d**2).mean()).detach())
    assert loss1 < 0.25 * loss0
    # enabled=False -> 0-ULP untouched parameters; #1934 rejects fp16
    w_snap = w2d.detach().clone()
    opt_off = w3k.NorMuonSpectralOptimizer3K([w2d], enabled=False)
    ((w2d - target) ** 2).mean().backward()
    opt_off.step()
    assert torch.equal(_bits(w2d.detach()), _bits(w_snap))
    with pytest.raises(w3k.Wave3KPrecisionError):
        w3k.NorMuonSpectralOptimizer3K([nn.Parameter(torch.zeros(4, 4, dtype=torch.float16))])


# ---------------------------------------------------------------------------
# 10. Pillar 7: Standalone F1..F5 Native Upgrades + Seals + #419 Attach
# ---------------------------------------------------------------------------


def test_10_f1_miras_ttt_causality_mode_a_snapshot_rollback_and_noise_immunity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(6)
    f1 = w3k.TitansMIRASTTTMemory3K(16, dtype=torch.float64)
    st0 = f1.init_state(2, dtype=torch.float64)
    st0.w1[0, 0, 0] = -0.0
    snap = st0.snapshot()
    k = torch.randn(2, 6, 16, dtype=torch.float64)
    v = torch.randn(2, 6, 16, dtype=torch.float64)
    # In-spread noise (s <= tau=1.0) -> 0-ULP untouched state
    spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
    st_noise, g_n = f1.ttt_update(
        st0,
        k,
        v,
        torch.full((2, 6), 0.5, dtype=torch.float64),
        torch.full((2, 6), 17000, dtype=torch.int64),
        17001,
    )
    assert spy.calls == []
    monkeypatch.undo()
    assert torch.equal(_bits(st_noise.w1), _bits(st0.w1)) and bool((g_n == 0).all())
    # Matured high surprise -> TTT updates memory & strictly lowers associative recall error
    pred0, _, _ = f1._mlp_recall(k, st0.w1, st0.w2)
    err0 = float((pred0 - v).pow(2).mean())
    st1, g1 = f1.ttt_update(
        st0,
        k,
        v,
        torch.full((2, 6), 5.0, dtype=torch.float64),
        torch.full((2, 6), 17000, dtype=torch.int64),
        17001,
    )
    pred1, _, _ = f1._mlp_recall(k, st1.w1, st1.w2)
    err1 = float((pred1 - v).pow(2).mean())
    assert err1 < err0 and bool((g1 == 1.0).all())
    # Snapshot rollback restores bit-exact state (incl. -0.0)
    assert torch.equal(_bits(snap.w1), _bits(st0.w1)) and not torch.equal(st1.w1, snap.w1)
    # [W3K-F08] YAAD-Huber outlier resistance: 1e6 outlier asset cannot blow up memory update
    v_out = v.clone()
    v_out[0, 0] = 1e6
    st_out, _ = f1.ttt_update(
        st0,
        k,
        v_out,
        torch.full((2, 6), 5.0, dtype=torch.float64),
        torch.full((2, 6), 17000, dtype=torch.int64),
        17001,
    )
    assert bool(torch.isfinite(st_out.w1).all()) and float((st_out.w1 - st0.w1).abs().max()) < 0.5
    # Mode-A / Reserve / Reserve-bridging fail-closed
    for bad_cur in (13500, 18628, 19723, -16072):
        with pytest.raises(w3k.Wave3KSealError):
            f1.ttt_update(
                st0,
                k,
                v,
                torch.full((2, 6), 5.0, dtype=torch.float64),
                torch.full((2, 6), 100, dtype=torch.int64),
                bad_cur,
            )
    for bad_mat in (14000, 13100):
        with pytest.raises(w3k.Wave3KSealError):
            f1.ttt_update(
                st0,
                k,
                v,
                torch.full((2, 6), 5.0, dtype=torch.float64),
                torch.full((2, 6), bad_mat, dtype=torch.int64),
                17001,
            )


def test_11_f2_f3_f4_f5_standalone_invariants_and_zero_syncs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(7)
    # F2: exact SO(2) norm preservation, causality, and full d//2 omega0 gradients
    f2 = w3k.Mamba3TrapezoidalMIMOSO2_3K(16, mimo_rank=4, unitary_mode=True, dtype=torch.float64)
    x2 = torch.randn(2, 8, 16, dtype=torch.float64)
    spy = _SyncSpy(monkeypatch)
    y2 = f2(x2)
    assert spy.calls == []
    monkeypatch.undo()
    x2m = x2.clone()
    x2m[:, 5:] += 1e4
    assert torch.equal(_bits(y2[:, :5]), _bits(f2(x2m)[:, :5]))
    y2.pow(2).mean().backward()
    assert f2.omega0.grad is not None and bool((f2.omega0.grad.abs() > 0).all())
    # [W3K-F10] F2 dt==0 step guards prev_bu: perturbing x at dt==0 step never leaks to t > 2
    dt_z = torch.ones(2, 8, dtype=torch.float64)
    dt_z[:, 2] = 0.0
    x2_p = x2.clone()
    x2_p[:, 2] += 1e4
    assert torch.equal(_bits(f2(x2, dt_z)[:, 3:]), _bits(f2(x2_p, dt_z)[:, 3:]))
    # [W3K-F04] Panel [B, N, T, D] asset-permutation equivariance & FM-8 isolation (F2 & F3)
    xp = torch.randn(1, 3, 6, 16, dtype=torch.float64)
    pid_p = torch.tensor([[17, 35, -1]], dtype=torch.int64)
    perm = torch.tensor([1, 0, 2])
    y2_p = f2(xp, fm8_partition_ids=pid_p)
    y2_perm = f2(xp[:, perm], fm8_partition_ids=pid_p[:, perm])
    assert torch.equal(_bits(y2_p[:, perm]), _bits(y2_perm))
    assert torch.equal(_bits(y2_p[:, 2]), _bits(xp[:, 2]))  # -1 pad untouched
    # F3: mHC Birkhoff + shared L//2 LOTUS MoE loop + panel FM-8 isolation
    f3 = w3k.LOTUSElasticLoopMoE3K(
        16, n_heads=2, n_experts=4, n_lanes=4, max_passes=3, dtype=torch.float64
    )
    r3 = f3(x2, surprise=torch.full((2, 8), 3.5, dtype=torch.float64))
    assert len(r3["per_pass"]) == 3 and bool(torch.isfinite(r3["out"]).all())
    assert abs(float(r3["router_probs"].sum(dim=-1).mean().detach()) - 1.0) < 1e-12
    r3_p = f3(xp, fm8_partition_ids=pid_p)["out"]
    xp_cn = xp.clone()
    xp_cn[:, 1] += 1e4  # shock CN=35 only
    assert torch.equal(_bits(r3_p[:, 0]), _bits(f3(xp_cn, fm8_partition_ids=pid_p)["out"][:, 0]))
    assert torch.equal(_bits(r3_p[:, 2]), _bits(xp[:, 2]))  # -1 pad untouched
    # [W3K-P1-02] Malformed 4D panel dt / surprise shapes rejected fail-closed before reshape
    xp4 = torch.randn(2, 3, 4, 16, dtype=torch.float64)
    with pytest.raises(w3k.Wave3KContractError):
        f2(xp4, dt=torch.ones(24, 1, dtype=torch.float64))
    with pytest.raises(w3k.Wave3KContractError):
        f3(xp4, surprise=torch.ones(24, 1, dtype=torch.float64))
    # F4: Irregular CfC exact semigroup, contraction, & dt=0 bit-exact -0.0 identity
    f4 = w3k.IrregularCfCArsenal3K(16, dtype=torch.float64)
    h4 = torch.randn(2, 5, 16, dtype=torch.float64)
    h4[0, 0, 0] = -0.0
    xt = torch.randn_like(h4)
    u4 = torch.tanh(torch.randn_like(h4))
    dt1, dt2 = (
        torch.full((2, 5), 5.0, dtype=torch.float64),
        torch.full((2, 5), 16.0, dtype=torch.float64),
    )
    dv1, dv2 = (
        torch.full((2, 5), 2.0, dtype=torch.float64),
        torch.full((2, 5), 7.0, dtype=torch.float64),
    )
    direct = f4(h4, xt, dt1 + dt2, dv1 + dv2, forcing=u4)
    comp = f4(f4(h4, xt, dt1, dv1, forcing=u4), xt, dt2, dv2, forcing=u4)
    assert float((direct - comp).detach().abs().max()) < 1e-12
    z0 = torch.zeros(2, 5, dtype=torch.float64)
    assert torch.equal(_bits(f4(h4, xt, z0, z0)), _bits(h4))
    # F5: Causal FM-8 isolated retrieval + monotone adaptive TTC budget + Mode-A seals
    f5 = w3k.CausalInContextTabRetrieval3K(16, top_k=4, max_ttc_steps=3, dtype=torch.float64)
    q5 = torch.randn(1, 3, 16, dtype=torch.float64)
    qp5 = torch.tensor([[17, 35, 52]], dtype=torch.int64)
    bk = torch.randn(8, 16, dtype=torch.float64)
    bv = torch.randn(8, 16, dtype=torch.float64)
    bd = torch.tensor([17000, 17001, 17002, 17003, 17004, 17050, 17060, 17070], dtype=torch.int64)
    bp = torch.tensor([17, 17, 35, 35, 52, 17, 35, 52], dtype=torch.int64)
    o_low, b_low = f5(
        q5,
        qp5,
        bk,
        bv,
        bd,
        bp,
        17050,
        bifurcation_spread=torch.full((1, 3), 0.1, dtype=torch.float64),
    )
    _, b_hi = f5(
        q5,
        qp5,
        bk,
        bv,
        bd,
        bp,
        17050,
        bifurcation_spread=torch.full((1, 3), 4.0, dtype=torch.float64),
    )
    assert bool((b_hi > b_low).all()) and bool(torch.isfinite(o_low).all())
    # Foreign partition mutation leaves partition-17 query bit-exact identical
    bk_for, bv_for = bk.clone(), bv.clone()
    bk_for[[2, 3, 4]] += 1e5
    bv_for[[2, 3, 4]] -= 1e5
    o_for, _ = f5(
        q5,
        qp5,
        bk_for,
        bv_for,
        bd,
        bp,
        17050,
        bifurcation_spread=torch.full((1, 3), 0.1, dtype=torch.float64),
    )
    assert torch.equal(_bits(o_low[:, 0]), _bits(o_for[:, 0]))
    # mat_day >= cur_day AND purge_gap_days >= h each independently block analogs 0-ULP
    bmd = torch.tensor([17055, 17020, 17020, 17020, 17020, 17060, 17070, 17080], dtype=torch.int64)
    o_p1, _ = f5(q5, qp5, bk, bv, bd, bp, 17050, bank_mat_days=bmd, purge_gap_days=49)
    bk_m, bv_m = bk.clone(), bv.clone()
    bk_m[0] += 1e5  # blocked solely by mat_day=17055 >= 17050 (bd[0]=17000 < 17001)
    bv_m[0] -= 1e5
    bk_m[1] += 1e5  # blocked solely by purge_gap=49 (bd[1]=17001 >= 17001, mat=17020 < 17050)
    bv_m[1] -= 1e5
    o_p2, _ = f5(q5, qp5, bk_m, bv_m, bd, bp, 17050, bank_mat_days=bmd, purge_gap_days=49)
    assert torch.equal(_bits(o_p1), _bits(o_p2))
    # [W3K-F11] query_valid_mask keeps invalid queries 0-ULP untouched with ttc_budget=1.0
    qvm = torch.tensor([[True, False, True]], dtype=torch.bool)
    q5_nz = q5.clone()
    q5_nz[0, 1, 0] = -0.0
    o_qvm, b_qvm = f5(
        q5_nz,
        qp5,
        bk,
        bv,
        bd,
        bp,
        17050,
        bifurcation_spread=torch.full((1, 3), 4.0, dtype=torch.float64),
        query_valid_mask=qvm,
    )
    assert torch.equal(_bits(o_qvm[:, 1]), _bits(q5_nz[:, 1])) and float(b_qvm[0, 1]) == 1.0
    # Mode-B / Reserve / illegal FM-8 rejected fail-closed
    with pytest.raises(w3k.Wave3KSealError):
        f5(q5, qp5, bk, bv, bd, bp, 19723)
    with pytest.raises(w3k.Wave3KSealError):
        f5(q5, qp5, bk, bv, torch.tensor([14000] * 8, dtype=torch.int64), bp, 17050)
    with pytest.raises(w3k.Wave3KContractError):
        f5(q5, torch.tensor([[999, 17, 35]], dtype=torch.int64), bk, bv, bd, bp, 17050)


def test_12_attach_419_family_and_family_id_1934_firewall_off_and_remove() -> None:
    x = torch.randn(3, 16)
    for fid in w3k.ALLOWED_FAMILIES:
        m = _Dummy(fid)
        y0 = m(x)
        n0 = len(list(m.parameters()))
        h_off = w3k.attach_wave3k_frontier_engine(m, family_id=fid, enabled=False)
        assert not h_off.is_attached and len(list(m.parameters())) == n0
        assert torch.equal(_bits(m(x)), _bits(y0))
        h_on = w3k.attach_wave3k_frontier_engine(
            m, family_id=fid, config=w3k.Wave3KConfig(family_id=fid, latent_dim=16)
        )
        assert h_on.is_attached and len(list(m.parameters())) > n0
        assert torch.equal(_bits(m(x)), _bits(y0))
        with pytest.raises(w3k.Wave3KContractError):
            w3k.attach_wave3k_frontier_engine(m, family_id=fid)
        h_on.remove()
        h_on.remove()
        assert len(list(m.parameters())) == n0 and not hasattr(m, "w3k_frontier")
    # Fail-closed #419 on BOTH .family_id AND .family even when enabled=False
    for use_fam in (False, True):
        for en in (False, True):
            with pytest.raises(w3k.Wave3KFamilyError):
                w3k.attach_wave3k_frontier_engine(
                    _Dummy("F1", use_family_attr=use_fam), family_id="F2", enabled=en
                )
    m_for = _Dummy("F1")
    m_for.dendritic = nn.Linear(2, 2)
    with pytest.raises(w3k.Wave3KFamilyError):
        w3k.attach_wave3k_frontier_engine(m_for, family_id="F1", enabled=False)
    m16 = _Dummy("F3")
    m16.proj.weight.data = m16.proj.weight.data.to(torch.float16)
    with pytest.raises(w3k.Wave3KPrecisionError):
        w3k.attach_wave3k_frontier_engine(m16, family_id="F3", enabled=False)
    with pytest.raises(w3k.Wave3KSealError):
        w3k.attach_wave3k_frontier_engine(
            _Dummy("F4"), family_id="F4", enabled=False, source_names=("data/finra_cnms.parquet",)
        )
    # Arbitrary non-power-of-2 D (e.g. D=5128 = 8*641, D=24 = 4*6) supported with zero restriction
    for fid in w3k.ALLOWED_FAMILIES:
        cfg_5128 = w3k.Wave3KConfig(family_id=fid, latent_dim=5128, n_heads=8)
        assert cfg_5128.latent_dim == 5128
        mod_24 = w3k.build_family_frontier_module_3k(
            w3k.Wave3KConfig(family_id=fid, latent_dim=24, n_heads=4), dtype=torch.float32
        )
        assert mod_24.d == 24


# ---------------------------------------------------------------------------
# 13. Deterministic Hypothesis properties + 10/10 certification gates
# ---------------------------------------------------------------------------


@settings(max_examples=30, derandomize=True, database=None)
@given(vals=st.lists(st.floats(-20.0, 20.0, allow_nan=False), min_size=16, max_size=16))
def test_13a_hypothesis_birkhoff_sinkhorn_doubly_stochastic(vals: list[float]) -> None:
    mat = torch.tensor(vals, dtype=torch.float64).view(4, 4)
    hm = w3k.sinkhorn_birkhoff_fp64(mat, n_iters=24)
    assert float((hm.sum(dim=-1) - 1.0).abs().max()) < 1e-12
    assert float((hm.sum(dim=-2) - 1.0).abs().max()) < 1e-12
    assert float(torch.linalg.svdvals(hm).max()) <= 1.0 + 1e-12


@settings(max_examples=30, derandomize=True, database=None)
@given(
    base=st.floats(allow_nan=False, width=64),
    neg_zero=st.booleans(),
)
def test_13b_hypothesis_sign_preserving_add_zero_delta(base: float, neg_zero: bool) -> None:
    b = torch.tensor([-0.0, base], dtype=torch.float64)
    d = torch.tensor([0.0, -0.0 if neg_zero else 0.0], dtype=torch.float64)
    assert torch.equal(_bits(w3k.sign_preserving_add(b, d)), _bits(b))


def test_13c_certification_gates_all_pass() -> None:
    res = w3k.run_wave3k_certification_gates(run_z3=True)
    assert res["all_passed"] is True, res["gates"]
    assert len(res["gates"]) == 10 and len(res["z3_proofs"]) == 8


def test_14_spectral_mup_param_groups_exact_aspect_and_high_hd_qknorm_softcap() -> None:
    """Regression for MUP-P0-02, MUP-P0-03, and MUP-P0-06 in Wave 3K."""
    torch.manual_seed(14)
    # 1. MUP-P0-03: standard PyTorch per-role param_groups dicts with explicit use_muon + #1934
    w_hid = nn.Parameter(torch.randn(16, 16, dtype=torch.float64))
    w_ro = nn.Parameter(torch.randn(4, 64, dtype=torch.float64))
    b_1d = nn.Parameter(torch.randn(16, dtype=torch.float64))
    opt = w3k.NorMuonSpectralOptimizer3K(
        [
            {"params": [w_hid], "lr": 3e-3, "weight_decay": 1e-2, "use_muon": True},
            {"params": [w_ro], "lr": 1e-4, "weight_decay": 1e-2, "use_muon": False},
            {"params": [b_1d], "lr": 1e-3, "weight_decay": 0.0, "use_muon": False},
        ],
        lr=3e-3,
        adam_lr=1e-3,
    )
    w_hid.grad = torch.randn_like(w_hid)
    w_ro.grad = torch.randn_like(w_ro)
    b_1d.grad = torch.randn_like(b_1d)
    opt.step()
    assert "buf" in opt.state[w_hid]
    assert "buf" not in opt.state[w_ro] and "m" in opt.state[w_ro]
    assert "buf" not in opt.state[b_1d] and "m" in opt.state[b_1d]
    # #1934 strictly enforced inside param_groups dicts
    with pytest.raises(w3k.Wave3KPrecisionError):
        w3k.NorMuonSpectralOptimizer3K(
            [{"params": [nn.Parameter(torch.zeros(4, 4, dtype=torch.float16))], "use_muon": False}]
        )

    # 2. MUP-P0-02: exact Spectral muP sqrt(rows/cols) without max(1.0, ...) clamp!
    #    For wide [4, 64], sqrt(4/64) = 0.25 -> 4x smaller step than old clamped 1.0!
    rms_deltas: list[float] = []
    for width in (64, 256, 1024):
        w_wide = nn.Parameter(torch.zeros(4, width, dtype=torch.float64))
        g_u = torch.ones(4, 1, dtype=torch.float64) / 2.0
        g_v = torch.ones(1, width, dtype=torch.float64) / math.sqrt(float(width))
        w_wide.grad = g_u @ g_v
        opt_m = w3k.NorMuonSpectralOptimizer3K(
            [w_wide], lr=1e-2, momentum=0.0, weight_decay=0.0, spectral_damping=0.0
        )
        opt_m.step()
        x_in = torch.ones(width, dtype=torch.float64)
        dy = w_wide.detach() @ x_in
        rms_deltas.append(float(torch.sqrt((dy * dy).mean()).item()))
    # Width-invariant ||Delta y||_RMS across D=64..1024 (flat to < 5%, not 4x blowing up!)
    assert max(rms_deltas) / min(rms_deltas) < 1.05
    assert rms_deltas[-1] < 0.015

    # 3. MUP-P0-06: eff_hd > 128 activates QKNorm + 8.0/eff_hd + softcap(30) with 0-ULP causality
    nsa_hi = w3k.MLANSACausalAttention3K(
        latent_dim=192,
        n_heads=1,
        rope_dim=16,
        block_size=2,
        topk=2,
        local_window=3,
        dtype=torch.float64,
    )
    x_hi = torch.randn(1, 8, 192, dtype=torch.float64, requires_grad=True)
    x_big = (x_hi * 25.0).detach().requires_grad_(True)
    y_hi = nsa_hi(x_big)
    assert bool(torch.isfinite(y_hi).all())
    y_hi.sum().backward()
    assert x_big.grad is not None and bool(torch.isfinite(x_big.grad).all())
    x_fut = x_big.detach().clone()
    x_fut[:, 5:] += 1e4
    y_fut = nsa_hi(x_fut)
    assert torch.equal(_bits(y_hi.detach()[:, :5]), _bits(y_fut[:, :5]))


def test_15_w0b_k2_zero_cusolver_sinkhorn_fp64_parity_and_mhc_sigreg_d256_to_16384(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify #1999/#2000 0-cuSOLVER <1e-13 parity, K2 mHC VJP, & K2 SIGReg (D=256..16384)."""
    torch.manual_seed(2000)
    orig_solve = torch.linalg.solve

    def _ref_sinkhorn_with_linalg_solve(logits: Tensor, *, n_iters: int = 24) -> Tensor:
        u = torch.where(
            torch.isfinite(logits),
            logits.to(torch.float64),
            torch.zeros_like(logits, dtype=torch.float64),
        ).clamp(-20.0, 20.0)
        c = u.shape[-1]
        for _ in range(min(n_iters, 12)):
            u = u - torch.logsumexp(u, dim=-1, keepdim=True)
            u = u - torch.logsumexp(u, dim=-2, keepdim=True)
        eye = torch.eye(c, dtype=torch.float64)
        reg = torch.full((c, c), 1.0 / float(c), dtype=torch.float64) + 1e-15 * eye
        for _ in range(min(n_iters, 24)):
            h = torch.exp(u)
            rs = h.sum(dim=-1).clamp_min(1e-30)
            cs = h.sum(dim=-2).clamp_min(1e-30)
            ht_inv_r = h.transpose(-1, -2) / rs.unsqueeze(-2)
            gram = torch.matmul(ht_inv_r, h)
            s_off = -gram + torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
            schur = s_off + torch.diag_embed(-s_off.sum(dim=-1)) + reg
            rhs = -(cs - 1.0) + torch.matmul(ht_inv_r, (rs - 1.0).unsqueeze(-1)).squeeze(-1)
            dg = orig_solve(schur, rhs.unsqueeze(-1)).squeeze(-1).clamp(-4.0, 4.0)
            df = ((-(rs - 1.0) - torch.matmul(h, dg.unsqueeze(-1)).squeeze(-1)) / rs).clamp(
                -4.0, 4.0
            )
            u = u + df.unsqueeze(-1) + dg.unsqueeze(-2)
        for _ in range(6):
            u = u - torch.logsumexp(u, dim=-1, keepdim=True)
            u = u - torch.logsumexp(u, dim=-2, keepdim=True)
        return torch.exp(u)

    # 1. Compute reference outputs with torch.linalg.solve BEFORE banning cuSOLVER
    test_logits = [
        torch.randn(2, 2, dtype=torch.float64) * 8.0,
        torch.randn(4, 4, dtype=torch.float64) * 10.0,
        torch.eye(4, dtype=torch.float64) * 15.0 - 7.5,
        torch.randn(3, 4, 4, dtype=torch.float64) * 6.0,
        torch.randn(8, 8, dtype=torch.float64) * 4.0,
    ]
    ref_outs = [_ref_sinkhorn_with_linalg_solve(lg) for lg in test_logits]

    # 2. Ban torch.linalg.solve & torch.linalg.cholesky -> prove 0 cuSOLVER in default AND K2!
    def _ban_cusolver(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("CUSOLVER_FORBIDDEN_SM120_CUDAGRAPH")

    monkeypatch.setattr(torch.linalg, "solve", _ban_cusolver)
    monkeypatch.setattr(torch.linalg, "cholesky", _ban_cusolver)

    for lg, ref_h in zip(test_logits, ref_outs, strict=True):
        got_h = w3k.sinkhorn_birkhoff_fp64(lg)
        max_diff = float((got_h - ref_h).abs().max().item())
        assert max_diff < 1.0e-13, f"FP64 Cholesky vs linalg.solve diff={max_diff:.3e}"
        assert float((got_h.sum(dim=-1) - 1.0).abs().max().item()) < 1.0e-12
        assert float((got_h.sum(dim=-2) - 1.0).abs().max().item()) < 1.0e-12

    # 3. ManifoldHyperConnection3K K2 mode: Interior Birkhoff + grounded 3x3 VJP + D=256..16384
    mhc_k2 = w3k.ManifoldHyperConnection3K(
        256, use_interior_birkhoff=True, eps_birkhoff=0.35, logit_softcap=4.0, dtype=torch.float32
    )
    with torch.no_grad():
        mhc_k2.h_logits.zero_()
    h_bary = mhc_k2.mixing_matrix_fp64()
    sv_bary = torch.linalg.svdvals(h_bary)
    assert float(sv_bary[1].item()) >= 0.65 - 1.0e-6

    # 0-ULP OFF toggle preserves -0.0
    mhc_off = w3k.ManifoldHyperConnection3K(256, enabled=False, use_interior_birkhoff=True)
    x_nz = torch.randn(2, 4, 256, dtype=torch.float32)
    x_nz[0, 0, 0] = -0.0
    assert torch.equal(_bits(mhc_off(x_nz)), _bits(x_nz))

    # Multi-scale D = 256, 1024, 5128, 8192, 16384 with 0 host syncs & 0 cuSOLVER
    for d_scale in (256, 1024, 5128, 8192, 16384):
        mhc_d = w3k.ManifoldHyperConnection3K(
            d_scale,
            use_interior_birkhoff=True,
            eps_birkhoff=0.35,
            logit_softcap=4.0,
            use_fused_fp32_implicit_bwd=True,
            dtype=torch.float32,
        )
        x_d = torch.randn(2, 4, d_scale, dtype=torch.float32, requires_grad=True)
        dl_d = torch.randn(2, 4, d_scale, dtype=torch.float32, requires_grad=True)
        spy = _SyncSpy(monkeypatch)
        y_d = mhc_d(x_d, dl_d)
        y_d.mean().backward()
        assert spy.calls == []
        monkeypatch.undo()
        monkeypatch.setattr(torch.linalg, "solve", _ban_cusolver)
        monkeypatch.setattr(torch.linalg, "cholesky", _ban_cusolver)
        assert tuple(y_d.shape) == (2, 4, d_scale) and bool(torch.isfinite(y_d).all())
        assert x_d.grad is not None and bool(torch.isfinite(x_d.grad).all())
        assert mhc_d.h_logits.grad is not None and bool(torch.isfinite(mhc_d.h_logits.grad).all())

    # 4. SIGRegEppsPulleyFP64 K2 mode: CyclicBlockStiefelRing3K, <=4 MiB @ D=16384, 0 runtime QR
    sr_16k = w3k.SIGRegEppsPulleyFP64(
        16384,
        n_slices=32,
        seed=7,
        use_cyclic_block_stiefel=True,
        stiefel_block_size=64,
        use_fused_l2_fp32=True,
    )
    sr_256 = w3k.SIGRegEppsPulleyFP64(
        256, n_slices=32, seed=9, use_cyclic_block_stiefel=True, use_fused_l2_fp32=True
    )
    assert sr_16k.stiefel_ring is not None
    assert sr_16k.stiefel_ring.q_blocks_nbytes <= 4 * 1024 * 1024

    def _ban_qr(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("RUNTIME_QR_FORBIDDEN_SM120")

    monkeypatch.setattr(torch.linalg, "qr", _ban_qr)
    monkeypatch.setattr(np.linalg, "qr", _ban_qr)

    # .training advances step_buf; .eval() freezes step_buf for 0-ULP eval determinism!
    z_16k = torch.randn(6, 16384, dtype=torch.float32, requires_grad=True)
    l_tr = sr_16k(z_16k)
    l_tr.backward()
    assert bool(torch.isfinite(l_tr)) and bool(torch.isfinite(z_16k.grad).all())
    assert int(sr_16k.stiefel_ring.step_buf.item()) == 1

    sr_16k.eval()
    l_ev1 = sr_16k(z_16k.detach())
    l_ev2 = sr_16k(z_16k.detach())
    assert int(sr_16k.stiefel_ring.step_buf.item()) == 1
    assert torch.equal(_bits(l_ev1), _bits(l_ev2))

    # Macro-crash invariance in per-FM-8 partition K2 mode (0 runtime QR!)
    sr_256.eval()
    z_bn = torch.randn(2, 64, 256, dtype=torch.float32)
    z_bn[:, :32] *= 0.5
    z_bn[:, 32:] *= 3.0
    pid_bn = torch.tensor([[17] * 32 + [52] * 32] * 2, dtype=torch.int64)
    z_crash = z_bn.clone()
    z_crash[:, :32] += 50.0
    assert (
        abs(
            float(sr_256(z_bn, fm8_partition_ids=pid_bn))
            - float(sr_256(z_crash, fm8_partition_ids=pid_bn))
        )
        < 1e-5
    )

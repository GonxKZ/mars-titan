#!/usr/bin/env python3
"""Hostile CPU test suite for Wave 3J Pre-Training JEPA V2 (strictly standalone F1..F5)."""

from __future__ import annotations

import ast
import pathlib
import re
from typing import Any
from urllib.parse import quote

import numpy as np
import pytest
import scoringrules as sr
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.v15.families import wave3j_pretrain_jepa_v2_5families as w3j

_MOD_PATH = pathlib.Path(w3j.__file__).resolve()

_HOT_METHODS = {
    "forward",
    "pretrain_loss",
    "_family_loss",
    "_common_losses",
    "_flow",
    "_rollout",
    "_ck_loss",
    "write",
    "_write_tensor_step",
    "read",
    "scenarios",
    "flow",
    "encode",
    "weighted_loss",
}


class _Dummy(nn.Module):
    def __init__(self, family_id: str, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.family_id = family_id
        self.proj = nn.Linear(16, 16, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def _bits(t: Tensor) -> Tensor:
    return t.view(torch.int64) if t.dtype == torch.float64 else t.view(torch.int32)


def _batch(fid: str, *, dtype: torch.dtype = torch.float64, seed: int = 0, n: int = 8) -> Any:
    return w3j._make_synthetic_batch(fid, d=16, dtype=dtype, seed=seed, n=n)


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
# 1. Static purity
# ---------------------------------------------------------------------------


def test_01_static_purity_and_zero_hot_path_syncs_in_source() -> None:
    raw = _MOD_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in raw
    src = raw.decode("utf-8")
    assert re.search("co" + "lab", src, re.IGNORECASE) is None
    tree = ast.parse(src)
    assert [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    banned_attr = {"half", "bfloat16", "float16", "scatter_add_", "index_add_", "float8_e4m3fn"}
    assert [
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in banned_attr
    ] == []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(("wave3d_f" in nm) or nm.startswith("mars_titan") for nm in names)
    # zero host-sync calls inside hot-path methods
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
    assert offenders == []


# ---------------------------------------------------------------------------
# 2. Z3 proofs
# ---------------------------------------------------------------------------


def test_02_z3_six_non_vacuous_universal_proofs() -> None:
    import z3

    proofs = w3j.run_z3_wave3j_formal_proofs()
    assert len(proofs) == 6
    for name, rec in proofs.items():
        assert rec == {"premises": "sat", "negation": "unsat", "proved": True}, name
    # Counter-example: the naive add flips the -0.0 signbit (why the transform is required)
    fs = z3.Float64()
    x = z3.FPVal(-0.0, fs)
    naive = z3.fpAdd(z3.RNE(), x, z3.FPVal(0.0, fs))
    s = z3.Solver()
    s.add(z3.Not(z3.fpIsNegative(naive)))
    assert str(s.check()) == "sat"


# ---------------------------------------------------------------------------
# 3. Seals & firewall
# ---------------------------------------------------------------------------


def test_03_mode_a_seals_fm8_codes_and_23_attack_firewall() -> None:
    assert w3j.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    ok = w3j.validate_mode_a_epochs_3j(np.array([-16071, 0, 13148], dtype=np.int64))
    assert ok.shape == (3,)
    w3j.validate_mode_a_epochs_3j(np.array([14610, 17149, 18627], dtype=np.int64))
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
        with pytest.raises(w3j.Wave3JSealError):
            w3j.validate_mode_a_epochs_3j(np.array(bad, dtype=np.int64))
    with pytest.raises(w3j.Wave3JSealError, match="MODE_B"):
        w3j.validate_mode_a_epochs_3j(np.array([19723], dtype=np.int64))
    with pytest.raises(w3j.Wave3JContractError):
        w3j.validate_mode_a_epochs_3j(np.ma.MaskedArray(np.array([15000], dtype=np.int64)))
    with pytest.raises(w3j.Wave3JContractError):
        w3j.validate_mode_a_epochs_3j(np.array([True]))
    with pytest.raises(w3j.Wave3JContractError):
        w3j.Wave3JJEPAConfig(active_fm8_codes=(19,))
    with pytest.raises(w3j.Wave3JFamilyError):
        w3j.Wave3JJEPAConfig(family_id="F99_ILLEGAL", latent_dim=-5, active_fm8_codes=(19,))

    enc = "mode_b"
    for _ in range(20):
        enc = quote(enc, safe="")
    attacks = [
        "data/price-raw/us.parquet",
        "static-gics.parquet",
        "static-sic.parquet",
        "x_rescued-fp32.parquet",
        "per-asset-session-rescued.parquet",
        "preds-eval_F1.parquet",
        "data/\u200bmode_a.parquet",
        "../secrets/mode_a.parquet",
        "data/" + enc + ".parquet",
        "data/2021eval.parquet",
        "data/2007reserve.parquet",
        "scaler_train.json",
        "scaler-train.json",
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
    ]
    assert len(attacks) == 28
    for a in attacks:
        with pytest.raises(w3j.Wave3JSealError):
            w3j.validate_source_firewall_3j(a)
    benign = (
        "sealed_v15_mode_a",
        "market_session_1m_rescued_fp64.parquet",
        "reports/evaluate_plan.json",
    )
    assert w3j.validate_source_firewall_3j(benign) == benign


# ---------------------------------------------------------------------------
# 4. Sign-preserving add
# ---------------------------------------------------------------------------


def test_04_sign_preserving_add_bit_exact_and_unit_gradient() -> None:
    base = torch.tensor([-0.0, 0.0, 1.0, -3.5, float("inf"), -float("inf")], dtype=torch.float64)
    for dz in (0.0, -0.0):
        out = w3j.sign_preserving_add(base, torch.full_like(base, dz))
        assert torch.equal(_bits(out), _bits(base))
    naive = base + torch.zeros_like(base)
    assert not torch.equal(_bits(naive), _bits(base))  # naive add flips -0.0 -> +0.0
    d = torch.tensor([1e-300, -2.5, 7.0, 3.0, 1.0, -1.0], dtype=torch.float64)
    assert torch.equal(w3j.sign_preserving_add(base[:4], d[:4]), base[:4] + d[:4])
    b = torch.randn(5, dtype=torch.float32, requires_grad=True)
    dd = torch.randn(5, dtype=torch.float32, requires_grad=True)
    w3j.sign_preserving_add(b, dd).sum().backward()
    assert torch.equal(b.grad, torch.ones(5)) and torch.equal(dd.grad, torch.ones(5))


# ---------------------------------------------------------------------------
# 5. Energy score vs scoringrules
# ---------------------------------------------------------------------------


def test_05_energy_score_parity_scoringrules_and_zero_norm_grads() -> None:
    rng = np.random.default_rng(11)
    sc = rng.standard_normal((32, 4, 7))
    y = rng.standard_normal((32, 7))
    for est in ("nrg", "fair"):
        ours = w3j.energy_score_fp64(
            torch.from_numpy(sc), torch.from_numpy(y), estimator=est
        ).numpy()
        ext = sr.es_ensemble(y, sc, estimator=est)
        assert float(np.max(np.abs(ours - ext))) < 1e-12
        assert (
            float(np.max(np.abs(ours - w3j.energy_score_numpy_fp64(sc, y, estimator=est)))) < 1e-12
        )
    # degenerate identical scenarios == target -> finite zero-norm gradients (no NaN)
    s = torch.zeros(3, 4, 5, dtype=torch.float64, requires_grad=True)
    w3j.energy_score_fp64(s, torch.zeros(3, 5, dtype=torch.float64)).sum().backward()
    assert bool(torch.isfinite(s.grad).all())
    with pytest.raises(w3j.Wave3JContractError):
        w3j.energy_score_fp64(torch.zeros(2, 4, 3), torch.zeros(2, 3), estimator="bad")


# ---------------------------------------------------------------------------
# 6. CRPS + FZ0
# ---------------------------------------------------------------------------


def test_06_crps_fz0_parity_and_quantile_identity() -> None:
    rng = np.random.default_rng(5)
    mu = rng.standard_normal(256)
    sig = np.abs(rng.standard_normal(256)) + 0.05
    y = rng.standard_normal(256)
    ours = w3j.gaussian_crps_fp64(
        torch.from_numpy(mu), torch.from_numpy(sig), torch.from_numpy(y)
    ).numpy()
    assert float(np.max(np.abs(ours - sr.crps_normal(y, mu, sig)))) < 1e-12
    alpha = 0.05
    es = -np.abs(rng.standard_normal(256)) - 0.05
    var = es + np.abs(rng.standard_normal(256))
    fz_t = w3j.fz0_loss_fp64(
        torch.from_numpy(var), torch.from_numpy(es), torch.from_numpy(y), alpha
    ).numpy()
    fz_n = w3j.fz0_loss_numpy_fp64(var, es, y, alpha)
    qs = sr.quantile_score(y, var, alpha)
    alt = -qs / (alpha * es) + y / es + np.log(-es) - 1.0
    assert float(np.max(np.abs(fz_t - fz_n))) < 1e-12
    assert float(np.max(np.abs(fz_n - alt))) < 1e-9
    # head parameterization: ES < 0 and ES <= VaR always
    head = w3j.StrictlyProperCRPSFZ0PhysicsHeads3J(16, dtype=torch.float64)
    _, s_out, v_out, e_out = head(torch.randn(64, 16, dtype=torch.float64) * 50)
    assert bool((e_out < 0).all()) and bool((e_out <= v_out).all()) and bool((s_out > 0).all())
    # subnormal sigma=1e-320 -> exact finite |y - mu| with zero NaN gradients
    mu_sub = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    sig_sub = torch.tensor([1e-320, 1e-320], dtype=torch.float64, requires_grad=True)
    y_sub = torch.tensor([1.0, 0.0], dtype=torch.float64)
    c_sub = w3j.gaussian_crps_fp64(mu_sub, sig_sub, y_sub)
    assert bool(torch.isfinite(c_sub).all())
    assert abs(float(c_sub[0].detach()) - 1.0) < 1e-15 and abs(float(c_sub[1].detach())) < 1e-15
    c_sub.sum().backward()
    assert bool(torch.isfinite(mu_sub.grad).all()) and bool(torch.isfinite(sig_sub.grad).all())
    assert abs(float(mu_sub.grad[0]) + 1.0) < 1e-15 and float(sig_sub.grad[0]) == 0.0
    # #1934: all public scoring & numerical helpers reject float16 and bfloat16
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(w3j.Wave3JPrecisionError):
            w3j.energy_score_fp64(
                torch.zeros(2, 4, 3, dtype=bad_dt), torch.zeros(2, 3, dtype=bad_dt)
            )
        with pytest.raises(w3j.Wave3JPrecisionError):
            w3j.gaussian_crps_fp64(
                torch.zeros(2, dtype=bad_dt),
                torch.ones(2, dtype=bad_dt),
                torch.zeros(2, dtype=bad_dt),
            )
        with pytest.raises(w3j.Wave3JPrecisionError):
            w3j.fz0_loss_fp64(
                torch.full((2,), -0.5, dtype=bad_dt),
                torch.full((2,), -1.0, dtype=bad_dt),
                torch.zeros(2, dtype=bad_dt),
                0.05,
            )
        with pytest.raises(w3j.Wave3JPrecisionError):
            w3j.vicreg_srank_fp64(torch.randn(6, 4).to(bad_dt), torch.ones(6, dtype=torch.bool))
        with pytest.raises(w3j.Wave3JPrecisionError):
            w3j.sign_preserving_add(torch.zeros(2, dtype=bad_dt), torch.zeros(2, dtype=bad_dt))
        with pytest.raises(w3j.Wave3JPrecisionError):
            w3j.vol_normalize(torch.ones(2, 3, dtype=bad_dt), torch.ones(2, dtype=bad_dt))


# ---------------------------------------------------------------------------
# 7. Titans three-memory coupler
# ---------------------------------------------------------------------------


def test_07_titans_coupler_white_noise_immunity_regime_cascade_and_causality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cp = w3j.TitansThreeMemJEPACoupler3J(16, dtype=torch.float64)
    b, n = 2, 6
    mems = tuple(torch.randn(b, n, 16, dtype=torch.float64) for _ in range(3))
    mems[1][0, 0, 0] = -0.0
    mems[2][0, 0, 0] = -0.0
    v = torch.randn(b, n, 16, dtype=torch.float64)
    ok = torch.ones(b, n, dtype=torch.bool)
    mat = torch.full((b, n), 100, dtype=torch.int64)
    spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
    # in-spread white noise: s = 1.0 < tau_med = 1.5 -> Medium & Slow bit-exact, Fast writes
    new, g = cp.write(mems, v, torch.ones(b, n, dtype=torch.float64), mat, 101, ok)
    assert spy.calls == []
    monkeypatch.undo()
    spy_hot = _SyncSpy(monkeypatch)
    cp._write_tensor_step(mems, v, torch.ones(b, n, dtype=torch.float64), mat, 101, ok)
    assert spy_hot.calls == []
    monkeypatch.undo()
    assert torch.equal(_bits(new[1]), _bits(mems[1])) and torch.equal(_bits(new[2]), _bits(mems[2]))
    assert not torch.equal(new[0], mems[0])
    assert bool((g[..., 1] == 0).all()) and bool((g[..., 2] == 0).all())
    # regime break s = 10 > tau_slow + width -> all three memories write, ordered rates
    new2, g2 = cp.write(mems, v, torch.full((b, n), 10.0, dtype=torch.float64), mat, 101, ok)
    assert all(not torch.equal(new2[k], mems[k]) for k in range(3))
    assert bool((g2 == 1).all())
    r = cp.write_rates()
    assert bool(r[0] >= r[1]) and bool(r[1] >= r[2]) and bool(r[2] > 0)
    # non-matured surprise (mat_day >= cur_day) -> exactly zero write on every memory
    new3, _ = cp.write(mems, v, torch.full((b, n), 10.0, dtype=torch.float64), mat, 100, ok)
    assert all(torch.equal(_bits(new3[k]), _bits(mems[k])) for k in range(3))
    # gate monotone ordering for all s
    s_grid = torch.linspace(0, 6, 61, dtype=torch.float64)
    gg = cp.gates(s_grid)
    assert bool((gg[:, 2] <= gg[:, 1]).all()) and bool((gg[:, 1] <= gg[:, 0]).all())
    # zero-init read is a bit-exact identity
    h = torch.randn(b, n, 16, dtype=torch.float64)
    h[0, 0, 0] = -0.0
    assert torch.equal(_bits(cp.read(h, mems)), _bits(h))
    assert bool(torch.isfinite(cp.orthogonality_penalty()))
    with pytest.raises(w3j.Wave3JContractError):
        w3j.TitansThreeMemJEPACoupler3J(16, taus=(1.0, 1.0, 2.0))


# ---------------------------------------------------------------------------
# 8. Semigroup predictor
# ---------------------------------------------------------------------------


def test_08_semigroup_shared_passes_identity_causality_and_exact_f4_ck() -> None:
    p2 = w3j.SemigroupLatentPredictor3J(16, 2, 2, dtype=torch.float64)
    p3 = w3j.SemigroupLatentPredictor3J(16, 2, 3, dtype=torch.float64)
    assert len([m for m in p2.modules() if isinstance(m, w3j.DifferentialCausalTimeBlock3J)]) == 1
    p3.load_state_dict(p2.state_dict())
    ptrs = {p.data_ptr() for p in p2.block.parameters()}
    assert len(ptrs) == len(list(p2.block.parameters()))
    x = torch.randn(4, 6, 16, dtype=torch.float64)
    e2, e3 = p2.encode(x), p3.encode(x)
    assert not torch.equal(e2, e3)  # 3 passes of the same weights != 2 passes
    # causal mask: perturbing the last token never changes earlier positions
    y1 = p2.block(x)
    x2 = x.clone()
    x2[:, -1] += 100.0
    y2 = p2.block(x2)
    assert torch.equal(_bits(y1[:, :-1]), _bits(y2[:, :-1]))
    # Phi_0 identity bit-exact (incl. -0.0)
    z = torch.randn(5, 16, dtype=torch.float64)
    z[0, 0] = -0.0
    zero = torch.zeros(5, dtype=torch.float64)
    assert torch.equal(_bits(p2.flow(z, zero, zero)), _bits(z))
    with pytest.raises(w3j.Wave3JContractError):
        w3j.SemigroupLatentPredictor3J(16, 2, 4)
    # F4 liquid flow: exact semigroup & contraction
    h4 = w3j.build_family_jepa_head(
        w3j.Wave3JJEPAConfig(family_id="F4", latent_dim=16), dtype=torch.float64
    )
    u = torch.tanh(torch.randn(5, 16, dtype=torch.float64))
    one = torch.ones(5, dtype=torch.float64)
    d = h4._flow(z, 21 * one, 21 * one, u)
    c = h4._flow(h4._flow(z, 5 * one, 5 * one, u), 16 * one, 16 * one, u)
    assert float((d - c).detach().abs().max()) < 1e-12
    za, zb = torch.randn(5, 16, dtype=torch.float64), torch.randn(5, 16, dtype=torch.float64)
    fa, fb = h4._flow(za, one, 3 * one, u), h4._flow(zb, one, 3 * one, u)
    assert bool(((fa - fb).detach().abs() <= (za - zb).abs() + 1e-15).all())


# ---------------------------------------------------------------------------
# 9. Masked contagion
# ---------------------------------------------------------------------------


def test_09_contagion_partition_isolation_no_self_leak_and_empty_partition() -> None:
    torch.manual_seed(0)
    mod = w3j.MaskedCrossSectionalContagionJEPA3J(16, 4, dtype=torch.float64)
    codes = torch.tensor(w3j.FM8_LEGAL_CODES)
    pid = torch.tensor([[17, 17, 17, 17, 35, 35, 35, 52]])
    ok = torch.ones(1, 8, dtype=torch.bool)
    memb = w3j._fm8_membership(pid, codes, ok)
    tmask = torch.tensor([[True, False, False, False, True, False, False, True]])
    h = torch.randn(1, 8, 16, dtype=torch.float64)
    p1 = mod(h, tmask, memb)
    # masked row's own latent never enters its own prediction
    h2 = h.clone()
    h2[0, 0] += 1e3
    h2[0, 4] -= 1e3
    p2 = mod(h2, tmask, memb)
    assert torch.equal(_bits(p1[0, [0, 4]]), _bits(p2[0, [0, 4]]))
    # foreign partition shock -> partition-17 predictions unchanged bit-exact
    h3 = h.clone()
    h3[0, 5:7] += 1e4
    p3 = mod(h3, tmask, memb)
    assert torch.equal(_bits(p1[0, :4]), _bits(p3[0, :4]))
    # partition 52 has its only member masked -> null key keeps prediction finite
    assert bool(torch.isfinite(p1[0, 7]).all())
    # O(N) scaling smoke
    n = 4096
    pid_big = torch.tensor([[17, 35, 52, 22] * (n // 4)])
    mb = w3j._fm8_membership(pid_big, codes, torch.ones(1, n, dtype=torch.bool))
    tm = torch.from_numpy(
        w3j.build_partition_contagion_mask(pid_big.numpy(), np.ones((1, n), dtype=bool), seed=3)
    )
    out = mod(torch.randn(1, n, 16, dtype=torch.float64), tm, mb)
    assert out.shape == (1, n, 16) and bool(torch.isfinite(out).all())
    assert int(tm.sum()) > 0 and int((~tm).sum()) > 0


# ---------------------------------------------------------------------------
# 10. Vol clock, subspace, VICReg
# ---------------------------------------------------------------------------


def test_10_vol_clock_2k_equivariance_orthogonal_subspace_precision_and_vicreg() -> None:
    codes = torch.tensor(w3j.FM8_LEGAL_CODES)
    pid = torch.tensor([[17, 17, 35, 35, 52, 52, -1]])
    ok = pid >= 0
    memb = w3j._fm8_membership(pid, codes, ok)
    sig = torch.rand(1, 7, dtype=torch.float64) * 0.03 + 0.005
    x = torch.randn(1, 7, 3, dtype=torch.float64)
    dt = torch.full((1, 7), 5.0, dtype=torch.float64)
    for k in (-10, -3, 4, 17):
        s = float(2.0**k)
        assert torch.equal(
            w3j.compute_vol_clock(dt, sig * s, memb), w3j.compute_vol_clock(dt, sig, memb)
        )
        assert torch.equal(w3j.vol_normalize(x * s, sig * s), w3j.vol_normalize(x, sig))
    z = torch.randn(1, 7, 6, dtype=torch.float64)
    mac, idi = w3j.fm8_partition_center(z, memb)
    for code in (17, 35, 52):
        rows = (pid[0] == code).nonzero().flatten()
        assert float((mac[0, rows] * idi[0, rows]).sum(dim=0).abs().max()) < 1e-12
        assert float((mac[0, rows] + idi[0, rows] - z[0, rows]).abs().max()) < 1e-12
    assert bool((mac[0, 6] == 0).all()) and bool((idi[0, 6] == 0).all())
    sub = w3j.OrthogonalPredictiveSubspaceJEPA3J(6)
    before = sub.err_ema.clone()
    sub.eval()
    sub.update_precision_(torch.rand(1, 7, 6, dtype=torch.float64), ok)
    assert torch.equal(sub.err_ema, before)  # eval never mutates the buffer
    sub.train()
    sub.update_precision_(torch.full((1, 7, 6), 4.0, dtype=torch.float64), torch.zeros_like(ok))
    assert torch.equal(sub.err_ema, before)  # no matured rows -> no update
    sub.update_precision_(torch.full((1, 7, 6), 4.0, dtype=torch.float64), ok)
    assert not torch.equal(sub.err_ema, before)
    assert abs(float(sub.precision_weights().mean()) - 1.0) < 1e-12
    zz = torch.randn(40, 5, dtype=torch.float64)
    mm = torch.ones(40, dtype=torch.bool)
    mm[-5:] = False
    var_l, cov_l, srank = w3j.vicreg_srank_fp64(zz, mm)
    zn = zz[:35].numpy()
    cov = np.cov(zn, rowvar=False)
    ref_var = np.maximum(0.0, 1.0 - np.sqrt(np.diag(cov) + 1e-4)).mean()
    off = cov - np.diag(np.diag(cov))
    assert abs(float(var_l) - ref_var) < 1e-12
    assert abs(float(cov_l) - (off**2).sum() / 5.0) < 1e-12
    assert 1.0 <= float(srank) <= 5.0 + 1e-9


# ---------------------------------------------------------------------------
# 11. Hidden-physics targets
# ---------------------------------------------------------------------------


def _panel(t_len: int, n: int, start: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ret = rng.standard_normal((t_len, n)) * 0.02
    close = 50.0 * np.exp(np.cumsum(ret, axis=0))
    opn = close * np.exp(rng.standard_normal((t_len, n)) * 0.005)
    return {
        "session_epochs": np.arange(start, start + t_len, dtype=np.int64),
        "open_px": opn,
        "close_px": close,
        "dollar_vol": np.exp(rng.standard_normal((t_len, n))) * 1e6,
        "active_mask": np.ones((t_len, n), dtype=bool),
        "fm8_partition_ids": np.array([17] * (n // 2) + [35] * (n - n // 2), dtype=np.int64),
    }


def test_11_hidden_physics_causal_era_absent_and_alignment() -> None:
    p = _panel(70, 8, 15000, 1)
    tg = w3j.build_hidden_physics_targets_fp64(**p)
    assert tg.state.shape == (70, 8, 4) and tg.flags.dtype == np.int8
    assert set(np.unique(tg.flags).tolist()) <= {-1, 0, 1}
    assert int((tg.flags[:, :, :3] == 1).sum()) > 0 and int((tg.flags[:, :, 3] == 1).sum()) > 0
    # strict causality: mutating the future leaves the past bit-exact
    q = {k: v.copy() for k, v in p.items()}
    q["close_px"][50:] *= 3.0
    q["open_px"][50:] *= 0.3
    q["dollar_vol"][50:] *= 100.0
    tq = w3j.build_hidden_physics_targets_fp64(**q)
    assert np.array_equal(tg.state[:50], tq.state[:50]) and np.array_equal(
        tg.flags[:50], tq.flags[:50]
    )
    assert np.array_equal(tg.fz_state[:50], tq.fz_state[:50])
    # honest ERA_ABSENT for overnight/intraday transmission before 1992
    old = _panel(40, 6, 7000, 2)
    to = w3j.build_hidden_physics_targets_fp64(**old)
    assert (
        bool((to.flags[:, :, 3] == w3j.ERA_ABSENT).all())
        and float(np.abs(to.state[:, :, 3]).max()) == 0.0
    )
    # FM-8 isolation of channel 0 (partition-level top-eigen velocity)
    r = {k: v.copy() for k, v in p.items()}
    r["close_px"][:, 4:] *= np.exp(np.random.default_rng(9).standard_normal((70, 4)) * 0.2)
    tr = w3j.build_hidden_physics_targets_fp64(**r)
    assert np.array_equal(tg.state[:, :4, 0], tr.state[:, :4, 0])
    tgt, flg, fz, fzf, mat = w3j.align_future_physics_targets(tg, p["session_epochs"], 5)
    assert np.array_equal(tgt[:65], tg.state[5:]) and bool((flg[65:] == w3j.STALE_PIT).all())
    assert np.array_equal(mat[:65], p["session_epochs"][5:]) and fz.shape == fzf.shape
    with pytest.raises(w3j.Wave3JSealError):
        w3j.build_hidden_physics_targets_fp64(**_panel(30, 4, 13140, 3))
    bad = dict(p)
    bad["close_px"] = p["close_px"].astype(np.int64)
    with pytest.raises(w3j.Wave3JPrecisionError):
        w3j.build_hidden_physics_targets_fp64(**bad)


# ---------------------------------------------------------------------------
# 12. Family heads: NaN pads, autocast, fp64, attach/remove, zero syncs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fid", ["F1", "F2", "F3", "F4", "F5"])
def test_12_family_heads_nan_pad_autocast_fp64_attach_and_zero_syncs(
    fid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = w3j.Wave3JJEPAConfig(family_id=fid, latent_dim=16)
    rng_state = torch.get_rng_state()
    head = w3j.build_family_jepa_head(cfg, dtype=torch.float64)
    assert torch.equal(torch.get_rng_state(), rng_state)  # init never mutates global RNG
    bt = _batch(fid)
    bt.h_seq[0, 1] = float("nan")
    bt.z_target[0, 2, 1] = float("inf")
    bt.valid_mask[0, 1] = False
    bt.fm8_partition_ids[0, 3] = w3j.FM8_PADDING_CODE
    bt.contagion_mask = torch.zeros(2, 8, dtype=torch.bool)
    bt.contagion_mask[:, 0] = True
    bt.h_seq.requires_grad_(True)
    spy = _SyncSpy(monkeypatch, methods=("item", "tolist", "__bool__", "cpu"))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out = head.pretrain_loss(bt)
    assert spy.calls == [], spy.calls
    monkeypatch.undo()
    spy_hot = _SyncSpy(monkeypatch)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        head._family_loss(bt)
    assert spy_hot.calls == [], spy_hot.calls
    monkeypatch.undo()
    assert out["total"].dtype == torch.float64 and bool(torch.isfinite(out["total"]))
    out["total"].backward()
    for name, p in head.named_parameters():
        assert p.grad is None or bool(torch.isfinite(p.grad).all()), name
    assert bool(torch.isfinite(bt.h_seq.grad).all())
    # ambient autocast is a bit-exact no-op on the loss (fp32 head too)
    head32 = w3j.build_family_jepa_head(cfg, dtype=torch.float32)
    b32 = _batch(fid, dtype=torch.float32, seed=4)
    ref = head32.pretrain_loss(b32)["total"]
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        amb = head32.pretrain_loss(b32)["total"]
    assert torch.equal(_bits(ref), _bits(amb))
    # mixed float dtypes rejected
    b_mix = _batch(fid)
    b_mix.sigma = b_mix.sigma.to(torch.float32)
    with pytest.raises(w3j.Wave3JPrecisionError):
        head.pretrain_loss(b_mix)
    # non-matured targets contribute nothing (all-immature -> zero JEPA & energy)
    b_imm = _batch(fid, seed=7)
    b_imm.target_mat_day = torch.full_like(b_imm.target_mat_day, 99999)
    o_imm = head.pretrain_loss(b_imm)
    assert float(o_imm["jepa"].detach()) == 0.0 and float(o_imm["energy"].detach()) == 0.0
    # attach: enabled=False -> zero params, forward 0-ULP; enabled=True never touches forward
    model = _Dummy(fid)
    n0 = len(list(model.parameters()))
    x = torch.randn(3, 16)
    y0 = model(x)
    h_off = w3j.attach_wave3j_pretrain_jepa_v2(model, family_id=fid, enabled=False)
    assert not h_off.is_attached and len(list(model.parameters())) == n0
    assert torch.equal(_bits(model(x)), _bits(y0))
    h_on = w3j.attach_wave3j_pretrain_jepa_v2(model, family_id=fid, config=cfg)
    assert h_on.is_attached and len(list(model.parameters())) > n0
    assert torch.equal(_bits(model(x)), _bits(y0))
    with pytest.raises(w3j.Wave3JContractError):
        w3j.attach_wave3j_pretrain_jepa_v2(model, family_id=fid, config=cfg)
    h_on.remove()
    h_on.remove()  # idempotent
    assert len(list(model.parameters())) == n0 and not hasattr(model, "w3j_jepa_head")


def test_12b_attach_fail_closed_family_dtype_and_firewall_even_when_disabled() -> None:
    with pytest.raises(w3j.Wave3JFamilyError):
        w3j.attach_wave3j_pretrain_jepa_v2(_Dummy("F1"), family_id="F2", enabled=False)
    m = _Dummy("F1")
    m.dendritic = nn.Linear(2, 2)
    with pytest.raises(w3j.Wave3JFamilyError):
        w3j.attach_wave3j_pretrain_jepa_v2(m, family_id="F1", enabled=False)
    m16 = _Dummy("F3")
    m16.proj.weight.data = m16.proj.weight.data.to(torch.float16)
    with pytest.raises(w3j.Wave3JPrecisionError):
        w3j.attach_wave3j_pretrain_jepa_v2(m16, family_id="F3", enabled=False)
    with pytest.raises(w3j.Wave3JSealError):
        w3j.attach_wave3j_pretrain_jepa_v2(
            _Dummy("F4"), family_id="F4", enabled=False, source_names=("mode_b.parquet",)
        )
    with pytest.raises(w3j.Wave3JFamilyError):
        w3j.attach_wave3j_pretrain_jepa_v2(_Dummy("F5"), family_id="F6", enabled=False)


def test_13_f1_memory_roundtrip_and_f2_full_pair_gradients() -> None:
    cfg = w3j.Wave3JJEPAConfig(family_id="F1", latent_dim=16)
    head = w3j.build_family_jepa_head(cfg, dtype=torch.float64)
    bt = _batch("F1")
    bt.prev_surprise = torch.full((2, 8), 0.2, dtype=torch.float64)  # in-spread noise
    out = head.pretrain_loss(bt)
    mem0 = head.init_memories(2, 8, dtype=torch.float64)
    assert torch.equal(_bits(out["mem_med"]), _bits(mem0[1])) and torch.equal(
        _bits(out["mem_slow"]), _bits(mem0[2])
    )
    bt.prev_surprise = torch.full((2, 8), 9.0, dtype=torch.float64)  # regime break
    out2 = head.pretrain_loss(bt)
    assert not torch.equal(out2["mem_slow"], mem0[2]) and not out2["mem_slow"].requires_grad
    bt.memories = (out2["mem_fast"], out2["mem_med"], out2["mem_slow"])
    assert bool(torch.isfinite(head.pretrain_loss(bt)["total"]))
    bt.memories = (out2["mem_fast"],)
    with pytest.raises(w3j.Wave3JContractError):
        head.pretrain_loss(bt)
    # F2: every one of the d//2 phase pairs receives a nonzero gradient on omega0
    h2 = w3j.build_family_jepa_head(
        w3j.Wave3JJEPAConfig(family_id="F2", latent_dim=16), dtype=torch.float64
    )
    h2.pretrain_loss(_batch("F2", seed=3))["total"].backward()
    assert h2.omega0.grad is not None and bool((h2.omega0.grad.abs() > 0).all())


# ---------------------------------------------------------------------------
# 14. Hypothesis properties + certification gates
# ---------------------------------------------------------------------------


@settings(max_examples=40, derandomize=True, database=None)
@given(
    base=st.floats(allow_nan=False, width=64),
    neg_zero=st.booleans(),
)
def test_14a_hypothesis_sign_preserving_add_zero_delta(base: float, neg_zero: bool) -> None:
    b = torch.tensor([base], dtype=torch.float64)
    d = torch.tensor([-0.0 if neg_zero else 0.0], dtype=torch.float64)
    assert torch.equal(_bits(w3j.sign_preserving_add(b, d)), _bits(b))


@settings(max_examples=25, derandomize=True, database=None)
@given(vals=st.lists(st.floats(-50, 50, allow_nan=False), min_size=6, max_size=6))
def test_14b_hypothesis_energy_score_nrg_nonnegative(vals: list[float]) -> None:
    sc = torch.tensor(vals, dtype=torch.float64).view(1, 3, 2)
    y = torch.tensor([[0.3, -0.7]], dtype=torch.float64)
    assert (
        float(w3j.energy_score_fp64(torch.cat([sc, sc[:, :1]], dim=1), y, estimator="nrg"))
        >= -1e-12
    )


def test_14c_certification_gates_all_pass() -> None:
    res = w3j.run_wave3j_certification_gates(run_z3=True, verify_scoringrules=True)
    assert res["all_passed"] is True, res["gates"]
    assert len(res["gates"]) == 10
    assert abs(w3j.cosine_ema_momentum(0, 100) - 0.996) < 1e-15
    assert w3j.cosine_ema_momentum(100, 100) == 1.0
    on, tg = nn.Linear(3, 3), nn.Linear(3, 3)
    w0 = tg.weight.detach().clone()
    w3j.ema_update_target_(on, tg, 0.9)
    assert torch.allclose(tg.weight, 0.9 * w0 + 0.1 * on.weight.detach())


# ---------------------------------------------------------------------------
# 15. R2 hostile audit regression witnesses (Mode-A seals, FM-8, disabled head, .family)
# ---------------------------------------------------------------------------


def test_15_r2_audit_witnesses_mode_a_seals_disabled_head_fm8_and_family_attr() -> None:
    f1 = w3j.build_family_jepa_head(
        w3j.Wave3JJEPAConfig(family_id="F1", latent_dim=16), dtype=torch.float64
    )
    # [W3J-P0-01] Mode-B / Reserve / EVAL / pre-1926 cutoff_day & cur_day rejected fail-closed
    for bad_cut in (-16072, 13149, 13500, 14005, 14609, 18628, 19723, 19730):
        bt = _batch("F1")
        bt.cutoff_day = bad_cut
        with pytest.raises(w3j.Wave3JSealError):
            f1.pretrain_loss(bt)
    for bad_cur in (-16072, 13500, 14005, 19000, 19723, 19730):
        bt = _batch("F1")
        bt.cur_day = bad_cur
        with pytest.raises(w3j.Wave3JSealError):
            f1.pretrain_loss(bt)
    # Carbon exact witnesses: bt_mode_b & bt_res
    bt_mb = _batch("F1")
    bt_mb.target_mat_day = torch.full_like(bt_mb.target_mat_day, 19725)
    bt_mb.cutoff_day = 19730
    bt_mb.cur_day = 19730
    with pytest.raises(w3j.Wave3JSealError):
        f1.pretrain_loss(bt_mb)
    bt_res = _batch("F1")
    bt_res.target_mat_day = torch.full_like(bt_res.target_mat_day, 14000)
    bt_res.cutoff_day = 14005
    bt_res.cur_day = 14005
    with pytest.raises(w3j.Wave3JSealError):
        f1.pretrain_loss(bt_res)
    # Valid cutoff_day=17150 with active Reserve or Reserve-bridging target/physics/surprise days
    for bad_day in (14000, 13100, -20000):
        bt_t = _batch("F1")
        bt_t.target_mat_day[0, 0, 0] = bad_day
        with pytest.raises(w3j.Wave3JSealError):
            f1.pretrain_loss(bt_t)
        bt_p = _batch("F1")
        bt_p.physics_mat_day[0, 0] = bad_day
        with pytest.raises(w3j.Wave3JSealError):
            f1.pretrain_loss(bt_p)
        bt_s = _batch("F1")
        bt_s.prev_surprise_mat_day[0, 0] = bad_day
        with pytest.raises(w3j.Wave3JSealError):
            f1.pretrain_loss(bt_s)
    # Reserve-bridging cur_day (pre-2006) vs cutoff_day (post-2009)
    bt_br = _batch("F1")
    bt_br.cur_day = 13100
    bt_br.prev_surprise_mat_day = torch.full_like(bt_br.prev_surprise_mat_day, 13099)
    with pytest.raises(w3j.Wave3JSealError):
        f1.pretrain_loss(bt_br)
    # Coupler.write rejects Mode-B / Reserve cur_day and Reserve/bridging matured surprise_mat_day
    mems = f1.init_memories(2, 8, dtype=torch.float64)
    v = torch.randn(2, 8, 16, dtype=torch.float64)
    sur = torch.full((2, 8), 5.0, dtype=torch.float64)
    ok = torch.ones(2, 8, dtype=torch.bool)
    for bad_cur in (13500, 19723, -16072):
        with pytest.raises(w3j.Wave3JSealError):
            f1.coupler.write(mems, v, sur, torch.full((2, 8), 100, dtype=torch.int64), bad_cur, ok)
    for bad_mat in (14000, 13100):
        with pytest.raises(w3j.Wave3JSealError):
            f1.coupler.write(
                mems, v, sur, torch.full((2, 8), bad_mat, dtype=torch.int64), 17101, ok
            )
    # [W3J-P1-02(c)] Corrupt FM-8 partition IDs rejected in both pretrain_loss and contagion mask
    bt_pid = _batch("F1")
    bt_pid.fm8_partition_ids[0, :3] = torch.tensor([999, -2, 19], dtype=torch.int64)
    with pytest.raises(w3j.Wave3JContractError):
        f1.pretrain_loss(bt_pid)
    with pytest.raises(w3j.Wave3JContractError):
        w3j.build_partition_contagion_mask(
            np.array([[999, -2, 19, 17]], dtype=np.int64), np.ones((1, 4), dtype=bool)
        )

    # [W3J-P1-02(b)] Canonical V15 `.family` attribute mismatch blocked by #419 even when disabled
    class _FamilyAttrModel(nn.Module):
        def __init__(self, fam: str) -> None:
            super().__init__()
            self.family = fam
            self.proj = nn.Linear(16, 16)

    for en in (True, False):
        with pytest.raises(w3j.Wave3JFamilyError):
            w3j.attach_wave3j_pretrain_jepa_v2(_FamilyAttrModel("F1"), family_id="F2", enabled=en)
    # [W3J-P1-01] Direct head construction with enabled=False -> zero loss, 0-ULP untouched memory
    for fid, cls in (
        ("F1", w3j.F1TitansJEPAHead3J),
        ("F2", w3j.F2SO2PhaseVelocityJEPAHead3J),
        ("F3", w3j.F3SemigroupMoEJEPAHead3J),
        ("F4", w3j.F4LiquidVolClockJEPAHead3J),
        ("F5", w3j.F5TabMEnsembleEnergyJEPAHead3J),
    ):
        head_off = cls(
            w3j.Wave3JJEPAConfig(family_id=fid, latent_dim=16, enabled=False), dtype=torch.float64
        )
        bt_off = _batch(fid)
        if fid == "F1":
            m0 = tuple(torch.randn(2, 8, 16, dtype=torch.float64) for _ in range(3))
            m0[0][0, 0, 0] = -0.0
            m0[1][0, 0, 0] = -0.0
            m0[2][0, 0, 0] = -0.0
            bt_off.memories = m0
            bt_off.prev_surprise = torch.full((2, 8), 10.0, dtype=torch.float64)
        res_off = head_off.pretrain_loss(bt_off)
        assert float(res_off["total"].detach()) == 0.0
        assert float(res_off["jepa"].detach()) == 0.0 and float(res_off["energy"].detach()) == 0.0
        if fid == "F1":
            assert torch.equal(_bits(res_off["mem_fast"]), _bits(bt_off.memories[0]))
            assert torch.equal(_bits(res_off["mem_med"]), _bits(bt_off.memories[1]))
            assert torch.equal(_bits(res_off["mem_slow"]), _bits(bt_off.memories[2]))
            assert bool((res_off["write_gates"] == 0).all())
        # Still fail-closed on Mode-B seal even when enabled=False
        bt_off.cutoff_day = 19723
        with pytest.raises(w3j.Wave3JSealError):
            head_off.pretrain_loss(bt_off)


# ---------------------------------------------------------------------------
# W0-A (`#1995`) Permanent Test: Pre-Scaled `_safe_norm` Across FP32/FP64 Extremes & D=256..8192
# ---------------------------------------------------------------------------


def test_w0a_prescaled_safe_norm_fp32_fp64_extremes_and_d256_to_d8192() -> None:
    """Prove wave3j._safe_norm never underflows/overflows across [1e-300..1e200] with exact grad."""
    import math

    # 1. FP32 small (1e-25, 1e-35) & large (1e30), plus FP64 extreme (1e-300, 1e200)
    for dt_t, mag in (
        (torch.float32, 1e-25),
        (torch.float32, 1e-35),
        (torch.float32, 1e30),
        (torch.float64, 1e-300),
        (torch.float64, 1e200),
    ):
        v = torch.tensor([mag, mag], dtype=dt_t, requires_grad=True)
        nrm = w3j._safe_norm(v, dim=-1)
        expected = math.sqrt(2.0) * mag
        assert bool(torch.isfinite(nrm).all())
        assert abs(float(nrm.detach().item()) - expected) <= 1e-5 * expected
        nrm.backward()
        assert v.grad is not None and bool(torch.isfinite(v.grad).all())
        assert abs(float(v.grad[0].item()) - (1.0 / math.sqrt(2.0))) < 1e-5

    # 2. Exact origin 0.0 -> 0.0 norm and 0.0 finite gradient (never NaN!)
    v0 = torch.zeros(4, dtype=torch.float32, requires_grad=True)
    n0 = w3j._safe_norm(v0, dim=-1)
    assert float(n0.detach().item()) == 0.0
    n0.backward()
    assert (
        v0.grad is not None and bool((v0.grad == 0.0).all()) and bool(torch.isfinite(v0.grad).all())
    )

    # 3. FP64 gradcheck + explicit D = 256, 1024, 5128, 8192 scaling
    vg = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: w3j._safe_norm(t, dim=-1), (vg,))
    gen = torch.Generator(device="cpu").manual_seed(202631)
    for d_wide in (256, 1024, 5128, 8192):
        vw = torch.randn(4, d_wide, generator=gen, dtype=torch.float32) * 1e-25
        nw = w3j._safe_norm(vw, dim=-1)
        assert nw.shape == (4,) and bool(torch.isfinite(nw).all()) and bool((nw > 0.0).all())

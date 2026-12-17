#!/usr/bin/env python3
"""Hostile First-Principles verification suite for Wave 3M (`F1..F5` standalone).

Verifies all 4 pillars of `wave3m_logsig_engram_prior_jepa_5families.py`:
  1. Pillar 1 — `PriorAnchoredHeavyTailJEPA3M` (`0-ULP` zero revision, Student-`t_nu` CF,
     radial-orthogonal `RDMReg`, FM-8 unbiased U-stat `SIGReg`, causal cluster masking).
  2. Pillar 2 — `CausalRegimeBucketEngram3M` (`O(1)` causal microstructure lookup, `0` ticker IDs
     ON/OFF, disjoint FM-8 banks, strict `0-ULP` `.eval()` buffer immutability).
  3. Pillar 3 — Depth-2/3 FP64 Causal Log-Signatures (`14`-scalar Lyndon basis, exact Chen
     associativity, `0-ULP` causality & `2^k` equivariance) + Dual-Gram `O(N_p * T_w^2)` BBP-RIE
     & `O(N_p * K^3)` Opacity Spillover (exact brute-force parity + live `N = 15,300` scale).
  4. Pillar 4 — Standalone `F1..F5` attach/remove (`#419`), Priority-Zero seals (38 firewall
     attacks, Mode-A/Reserve-bridge, matured causality, `#1934` FP32/FP64 + `autocast(bfloat16)`
     `0-ULP`, subnormal `1e-300`/extreme `1e200` `0`-NaN backward, `0` hot-path host syncs),
     `6/6` non-vacuous `Z3` SMT proofs, and `4` deterministic `Hypothesis` property suites.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.v15.families import wave3m_logsig_engram_prior_jepa_5families as w3m

_MOD_PATH = Path(w3m.__file__).resolve()


class _StandaloneDummyBackbone(nn.Module):
    """Minimal standalone family backbone for `#419` & reversible-attach testing."""

    def __init__(
        self, family: str, hidden_dim: int = 16, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.family = family
        self.hidden_dim = hidden_dim
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=dtype)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden_dim, dtype=dtype))

    def forward_session(self, batch: dict[str, Any]) -> dict[str, Any]:
        x = batch["x"]
        h = x if bool(batch.get("identity_passthrough", False)) else self.proj(x)
        return {"final_hidden": h, "hidden": h}


def _bit_equal(a: Tensor, b: Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.float32:
        return bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))
    if a.dtype == torch.float64:
        return bool(torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)))
    return bool(torch.equal(a, b))


# ---------------------------------------------------------------------------
# Test 01 — AST Hygiene & Public API Purity
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_and_public_api() -> None:
    src = _MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts forbidden in module: {bare_asserts}"

    for bad in ("scatter_add_", "index_add_", "float16", "bfloat16"):
        assert bad not in src, f"Forbidden token {bad!r} found in module source"

    banned_cloud = (
        "co" + "lab",
        "kag" + "gle",
        "sage" + "maker",
        "vertex" + "_ai",
        "run" + "pod",
    )
    low = src.lower()
    for tok in banned_cloud:
        assert tok not in low, f"Banned cloud token {tok!r} found in module"

    for sym in w3m.__all__:
        assert hasattr(w3m, sym), f"Missing __all__ symbol: {sym}"
    assert w3m.LOGSIG_3CH_DIM == 14
    assert w3m.ALLOWED_FAMILIES == ("F1", "F2", "F3", "F4", "F5")


# ---------------------------------------------------------------------------
# Test 02 — Priority-Zero Seals (38 Firewall Vectors, Mode-A, Causality, Config)
# ---------------------------------------------------------------------------


def test_02_priority_zero_seals_firewall_mode_a_causality_and_config() -> None:
    hostile_vectors = [
        "ds2_eval.parquet",
        "eval_2021.parquet",
        "2021eval.parquet",
        "eval2022/data.parquet",
        "reserve_2008.parquet",
        "2008reserve.parquet",
        "reserve2007/us.parquet",
        "mode_b_2024.parquet",
        "mode-b/daily.parquet",
        "mode2024b.parquet",
        "modeb_features.pt",
        "holdout_split.parquet",
        "2023holdout.parquet",
        "scaler_train.json",
        "scaler-train.json",
        "intraday_10tf_v2.parquet",
        "intraday10tf/us.parquet",
        "intraday/10tf/us.parquet",
        "2021evalv2/panel.parquet",
        "./train.parquet",
        "ev\u200bal.parquet",
        "%e2%80%8beval.parquet",
        "res\u200berve.parquet",
        "fin\x7fra.parquet",
        "%c3%a9val.parquet",
        "price_raw.parquet",
        "static_gics.parquet",
        "static_sic.parquet",
        "rescued_fp32.parquet",
        "rescuedfp32.parquet",
        "per_asset_session_rescued.parquet",
        "preds_eval_f3.parquet",
        "omni_v15_weights.pt",
        "post_2020_returns.parquet",
        "post_2021_panel.parquet",
        "post_2022_panel.parquet",
        "post_2023_panel.parquet",
        "post_2024_live.parquet",
        "post_2025_live.parquet",
        "post_2026_live.parquet",
        "data/test_2021.parquet",
        "data/test_2024.parquet",
        "data/test_2026.parquet",
        "data/optionmetrics_us.parquet",
        "data/polygon_quotes.parquet",
        "data/taq_trades.parquet",
        "~/secret/train.parquet",
        "~root/secret/train.parquet",
        "finra_short_vol.parquet",
        "quantmind_signal.parquet",
        "tier_b_universe.parquet",
        "tier_c_microcap.parquet",
        "tier-b/daily.parquet",
        "tierc_panel.parquet",
        "../mode_a/train.parquet",
        "data/./train.parquet",
        "%2e%2e/train.parquet",
        ("%25" * 35) + "eval.parquet",
        "train\x00.parquet",
        "train\x7f.parquet",
        "train\u200beval.parquet",
        "\uff45\uff56\uff41\uff4c.parquet",
        "\u00e9val.parquet",
        "train%00.parquet",
        "train%ef%bd%85.parquet",
        "",
        "   ",
    ]
    # Note: 35-level nested percent encoding "%25%25...%2565val" never converges in 32 rounds!
    nested_35 = "%" + ("25" * 35) + "65val.parquet"
    hostile_vectors.append(nested_35)
    assert len(hostile_vectors) >= 38
    for vec in hostile_vectors:
        with pytest.raises(w3m.Wave3MSealError, match="FIREWALL_"):
            w3m.validate_source_firewall_3m(vec)

    clean_sources = [
        "ds1_us_daily_1926_2005.parquet",
        "ds2_cn_daily_2010_2020_train.parquet",
        "ds2_cal_val_2017.parquet",
        "ds2_dev_2018_2020.parquet",
        "fm8_crypto_daily_mode_a.parquet",
        "retrieval_cache.parquet",
        "test_2017_cal.parquet",
        "backtest_2019_dev.parquet",
    ]
    assert w3m.validate_source_firewall_3m(clean_sources) == tuple(clean_sources)

    # Mode-A exact boundary seals + Reserve-bridging rejection
    ds1 = np.array([w3m.MODE_A_MIN_EPOCH_DAY, 13148], dtype=np.int64)
    ds2 = np.array([14610, w3m.DEV_END_EPOCH_DAY], dtype=np.int64)
    assert np.array_equal(w3m.validate_mode_a_epochs_3m(ds1, require_strictly_increasing=True), ds1)
    assert np.array_equal(w3m.validate_mode_a_epochs_3m(ds2, require_strictly_increasing=True), ds2)

    for bad_ep in (
        np.array([-16072], dtype=np.int64),
        np.array([13149], dtype=np.int64),
        np.array([14609], dtype=np.int64),
        np.array([18628], dtype=np.int64),
        np.array([19723], dtype=np.int64),
        np.array([13148, 14610], dtype=np.int64),  # Reserve-bridging sequence!
        np.array([], dtype=np.int64),
    ):
        with pytest.raises(w3m.Wave3MSealError):
            w3m.validate_mode_a_epochs_3m(bad_ep)

    with pytest.raises(w3m.Wave3MSealError):
        w3m.validate_mode_a_epochs_3m(
            np.array([15000, 15000], dtype=np.int64), require_strictly_increasing=True
        )
    with pytest.raises(w3m.Wave3MContractError):
        w3m.validate_mode_a_epochs_3m(np.array([15000.0], dtype=np.float64))

    # Matured causality (`mat_day < cur_day`)
    w3m.validate_matured_causality_3m(
        np.array([15000, 15001], dtype=np.int64), np.array([15002, 15003], dtype=np.int64)
    )
    with pytest.raises(w3m.Wave3MSealError):
        w3m.validate_matured_causality_3m(
            np.array([15002], dtype=np.int64), np.array([15002], dtype=np.int64)
        )
    with pytest.raises(w3m.Wave3MSealError):
        w3m.validate_matured_causality_3m(
            np.array([15005], dtype=np.int64), np.array([15002], dtype=np.int64)
        )
    # Cross-array Reserve-bridging (`mat_days < 13149` paired with `cur_days > 14609`) MUST fail!
    with pytest.raises(w3m.Wave3MSealError):
        w3m.validate_matured_causality_3m(
            np.array([13148], dtype=np.int64), np.array([14610], dtype=np.int64)
        )
    with pytest.raises(w3m.Wave3MSealError):
        w3m.validate_matured_causality_3m(
            np.array([13140, 13145], dtype=np.int64), np.array([14610, 14615], dtype=np.int64)
        )

    # Config __post_init__ -> validate() fail-closed rejections
    with pytest.raises(w3m.Wave3MFamilyError):
        w3m.Wave3MConfig(family_id="F6")
    with pytest.raises(w3m.Wave3MContractError):
        w3m.Wave3MConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(w3m.Wave3MContractError):
        w3m.Wave3MConfig(hidden_dim=3)
    with pytest.raises(w3m.Wave3MContractError):
        w3m.Wave3MConfig(student_t_nu=4)
    with pytest.raises(w3m.Wave3MContractError):
        w3m.Wave3MConfig(macro_frac=1.0)
    with pytest.raises(w3m.Wave3MContractError):
        w3m.Wave3MConfig(rie_eig_floor=0.6)
    with pytest.raises(w3m.Wave3MContractError):
        w3m.Wave3MConfig(active_fm8_codes=(17, 17))
    with pytest.raises(w3m.Wave3MContractError):
        w3m.Wave3MConfig(active_fm8_codes=(99,))


# ---------------------------------------------------------------------------
# Test 03 — Pillar 1: Prior-Anchored Heavy-Tail JEPA + Causal Cluster Masking
# ---------------------------------------------------------------------------


def test_03_pillar1_prior_anchored_heavy_tail_jepa() -> None:
    # 1. Exact unit-variance Student-t_nu characteristic functions (nu = 3, 5, 7)
    eps = 1e-4
    t_zero = torch.tensor([0.0], dtype=torch.float64)
    t_fd = torch.tensor([-eps, 0.0, eps], dtype=torch.float64)
    t_pos = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64)
    phi_gauss = torch.exp(-0.5 * t_pos.square())
    for nu in w3m.ALLOWED_STUDENT_T_NU:
        assert abs(float(w3m.student_t_unit_var_cf_fp64(t_zero, nu=nu).item()) - 1.0) < 1e-15
        vals = w3m.student_t_unit_var_cf_fp64(t_fd, nu=nu)
        d1 = float((vals[2] - vals[0]).item()) / (2.0 * eps)
        d2 = float((vals[2] - 2.0 * vals[1] + vals[0]).item()) / (eps * eps)
        assert abs(d1) < 1e-12
        # For nu=3, phi(t) = 1 - t^2/2 + |t|^3/3 + O(t^4) -> central FD = -1 + (2/3)*eps!
        expected_d2 = -1.0 + (2.0 / 3.0) * eps if nu == 3 else -1.0
        assert abs(d2 - expected_d2) < 1e-7, f"nu={nu} FD mismatch: {d2} vs {expected_d2}"
        phi_t = w3m.student_t_unit_var_cf_fp64(t_pos, nu=nu)
        assert bool((phi_t > phi_gauss).all()), (
            f"nu={nu} must be strictly heavier-tailed than N(0,1)"
        )

    # 2. Exact radial-orthogonality of directional RDMReg gradient: <grad_dir, z_macro> == 0!
    gen = torch.Generator().manual_seed(101)
    z_m = (torch.randn((24, 8), generator=gen, dtype=torch.float64) * 5.0).requires_grad_(True)
    sl_m = torch.randn((8, 16), generator=gen, dtype=torch.float64)
    _, dir_loss = w3m.compute_heavy_tail_macro_rdmreg_fp64(
        z_m, slice_dirs=sl_m, nu=3, dir_weight=1.0
    )
    dir_loss.backward()
    assert z_m.grad is not None
    rad_dot = (z_m.grad * z_m.detach()).sum(dim=-1).abs()
    denom = (z_m.grad.norm(dim=-1) * z_m.detach().norm(dim=-1)).clamp_min(1e-12)
    assert float((rad_dot / denom).max().item()) < 1e-13

    # 3. Unbiased U-stat SIGReg: near-zero on N(0, I), large on collapsed latents
    z_norm = torch.randn((512, 12), generator=gen, dtype=torch.float64)
    sl_i = torch.randn((12, 32), generator=gen, dtype=torch.float64)
    sig_norm = w3m.compute_fm8_unbiased_sigreg_fp64(z_norm, slice_dirs=sl_i)
    z_coll = torch.zeros((64, 12), dtype=torch.float64)
    sig_coll = w3m.compute_fm8_unbiased_sigreg_fp64(z_coll, slice_dirs=sl_i)
    assert float(sig_norm.item()) < 0.01
    # Exact analytic Dirac-collapse value under normalized N(0,1) weight:
    # 1 - sqrt(2) + 1/sqrt(3) ~= 0.1631 (~0.1607 on [-3, 3] quadrature grid!)
    assert 0.15 < float(sig_coll.item()) < 0.17
    assert float(sig_coll.item()) > 15.0 * max(float(sig_norm.item()), 1e-6)

    # 4. PriorAnchoredHeavyTailJEPA3M: exact 0-ULP zero revision & -0.0 preservation
    cfg = w3m.Wave3MConfig(hidden_dim=24, jepa_num_slices=16, jepa_num_clusters=4, seed=7)
    jepa = w3m.PriorAnchoredHeavyTailJEPA3M(cfg)
    z_prior = torch.randn((16, 24), generator=gen, dtype=torch.float32)
    z_prior[0, 0] = -0.0
    z_prior[3, 5] = -0.0
    pids = torch.tensor([17] * 8 + [35] * 8, dtype=torch.int64)
    out_eq = jepa(z_prior.clone(), z_prior, fm8_partition_ids=pids, step_seed=1)
    assert bool((out_eq["delta_z_pred"] == 0.0).all())
    assert _bit_equal(out_eq["z_pred"], z_prior)

    # 5. Live step-1 gradients when z_ctx != z_prior + 0-ULP FM-8 isolation across US/CN
    z_ctx_a = (
        z_prior + 0.5 * torch.randn((16, 24), generator=gen, dtype=torch.float32)
    ).requires_grad_(True)
    z_tgt = z_prior + 0.3 * torch.randn((16, 24), generator=gen, dtype=torch.float32)
    out_a = jepa(z_ctx_a, z_prior, z_target=z_tgt, fm8_partition_ids=pids, step_seed=2)
    assert float(out_a["delta_z_pred"].abs().max().item()) > 1e-4
    out_a["total_loss"].backward()
    assert z_ctx_a.grad is not None and bool(torch.isfinite(z_ctx_a.grad).all())
    assert float(jepa.rev_out.weight.grad.abs().max().item()) > 1e-6  # type: ignore[union-attr]
    jepa.zero_grad()

    z_ctx_b = z_ctx_a.detach().clone()
    z_ctx_b[8:, :] = 1e6  # Hostile shock in CN=35 only!
    z_ctx_b[9, 0] = float("nan")
    out_b = jepa(z_ctx_b, z_prior, z_target=z_tgt, fm8_partition_ids=pids, step_seed=2)
    assert _bit_equal(out_a["z_pred"][:8], out_b["z_pred"][:8])
    assert _bit_equal(out_a["delta_z_pred"][:8], out_b["delta_z_pred"][:8])

    # 6. Causal cluster masking: twin stocks share cluster & mask, permutation-equivariant
    z_twins = torch.randn((12, 24), generator=gen, dtype=torch.float64)
    z_twins[1] = z_twins[0]  # Twin pair in US=17
    pids_12 = torch.tensor([17] * 6 + [35] * 6, dtype=torch.int64)
    cm1, cid1 = w3m.build_causal_cluster_mask_3m(
        z_twins, cluster_dirs=jepa.cluster_dirs, fm8_partition_ids=pids_12, step_seed=5
    )
    assert int(cid1[0].item()) == int(cid1[1].item())
    assert bool(cm1[0].item()) == bool(cm1[1].item())
    assert bool((~cm1[:6]).any().item()) and bool((~cm1[6:]).any().item())
    perm = torch.randperm(12, generator=gen)
    cm2, cid2 = w3m.build_causal_cluster_mask_3m(
        z_twins[perm], cluster_dirs=jepa.cluster_dirs, fm8_partition_ids=pids_12[perm], step_seed=5
    )
    assert torch.equal(cm2, cm1[perm]) and torch.equal(cid2, cid1[perm])


# ---------------------------------------------------------------------------
# Test 04 — Pillar 2: Causal Regime-Bucket Engram (ZERO Ticker IDs, .eval() Immutable)
# ---------------------------------------------------------------------------


def test_04_pillar2_causal_regime_bucket_engram() -> None:
    cfg_on = w3m.Wave3MConfig(hidden_dim=20, engram_num_heads=4, engram_table_size=64, seed=11)
    cfg_off = w3m.Wave3MConfig(enabled=False, hidden_dim=20)
    eng_on = w3m.CausalRegimeBucketEngram3M(cfg_on)
    eng_off = w3m.CausalRegimeBucketEngram3M(cfg_off)

    gen = torch.Generator().manual_seed(202)
    x = torch.randn((12, 20), generator=gen, dtype=torch.float32)
    x[0, 0] = -0.0
    vol = torch.randn((12,), generator=gen, dtype=torch.float32)
    liq = torch.randn((12,), generator=gen, dtype=torch.float32)
    disp = torch.randn((12,), generator=gen, dtype=torch.float32)
    trd = torch.randn((12,), generator=gen, dtype=torch.float32)
    pids = torch.tensor([17] * 6 + [35] * 6, dtype=torch.int64)

    # 1. Fail-closed ticker ID rejection BOTH ON and OFF!
    for key in (
        "ticker_ids",
        "asset_ids",
        "symbol_ids",
        "permno",
        "gvkey",
        "cusip",
        "isin",
        "sedol",
        "figi",
        "Ticker-ID",
    ):
        for mod in (eng_on, eng_off):
            with pytest.raises(w3m.Wave3MSealError):
                mod(
                    x,
                    vol_regime=vol,
                    liquidity_regime=liq,
                    dispersion_regime=disp,
                    trend_regime=trd,
                    fm8_partition_ids=pids,
                    **{key: torch.arange(12)},
                )

    # 2. Step-0 exact -0.0 preservation + live step-1 gradient
    out0, d0 = eng_on(
        x,
        vol_regime=vol,
        liquidity_regime=liq,
        dispersion_regime=disp,
        trend_regime=trd,
        fm8_partition_ids=pids,
    )
    assert _bit_equal(out0, x)
    assert "bucket_indices" in d0
    out0.sum().backward()
    assert (
        eng_on.out_gate.grad is not None and float(eng_on.out_gate.grad.abs().max().item()) > 1e-6
    )
    eng_on.zero_grad()

    # Activate gate & verify live memory_table gradient + 0-ULP FM-8 disjoint bank isolation
    with torch.no_grad():
        eng_on.out_gate.fill_(0.25)
    out_a, _ = eng_on(
        x,
        vol_regime=vol,
        liquidity_regime=liq,
        dispersion_regime=disp,
        trend_regime=trd,
        fm8_partition_ids=pids,
    )
    assert not _bit_equal(out_a, x)
    # Loss ONLY on CN=35 rows -> US=17 slot of memory_table must receive ZERO gradient!
    out_a[6:].sum().backward()
    us_slot = cfg_on.active_fm8_codes.index(17)
    cn_slot = cfg_on.active_fm8_codes.index(35)
    assert eng_on.memory_table.grad is not None
    assert float(eng_on.memory_table.grad[us_slot].abs().max().item()) == 0.0
    assert float(eng_on.memory_table.grad[cn_slot].abs().max().item()) > 1e-6
    eng_on.zero_grad()

    # Hostile CN=35 perturbation -> 0-ULP unchanged US=17 output!
    x_shock = x.clone()
    x_shock[6:] = 1e6
    vol_shock = vol.clone()
    vol_shock[6:] = float("nan")
    out_b, _ = eng_on(
        x_shock,
        vol_regime=vol_shock,
        liquidity_regime=liq,
        dispersion_regime=disp,
        trend_regime=trd,
        fm8_partition_ids=pids,
    )
    assert _bit_equal(out_a[:6], out_b[:6])

    # 3. Strict 0-ULP .eval() immutability across 20 consecutive OOS batches
    eng_on.train()
    eng_on(
        x,
        vol_regime=vol,
        liquidity_regime=liq,
        dispersion_regime=disp,
        trend_regime=trd,
        fm8_partition_ids=pids,
    )
    maint_tr = eng_on.post_step_maintenance()
    assert maint_tr["active_buckets"] > 0

    eng_on.eval()
    buf_snaps = {k: v.clone() for k, v in eng_on.named_buffers()}
    param_snaps = {k: v.clone() for k, v in eng_on.named_parameters()}
    for step in range(20):
        eng_on(
            x + 0.1 * step,
            vol_regime=vol + 0.2 * step,
            liquidity_regime=liq,
            dispersion_regime=disp,
            trend_regime=trd,
            fm8_partition_ids=pids,
        )
        assert eng_on.post_step_maintenance()["active_buckets"] == 0
    for k, v in eng_on.named_buffers():
        assert _bit_equal(v, buf_snaps[k]), f"Buffer {k} mutated in .eval()!"
    for k, v in eng_on.named_parameters():
        assert _bit_equal(v, param_snaps[k]), f"Parameter {k} mutated in .eval()!"


# ---------------------------------------------------------------------------
# Test 05 — Pillar 3A: Depth-2/3 Causal Log-Signatures (Chen, 2^k, Causality, Lévy)
# ---------------------------------------------------------------------------


def test_05_pillar3a_depth23_causal_log_signatures() -> None:
    gen = torch.Generator().manual_seed(303)
    # 1. Exact Chen associativity & exact logsig <-> sig isomorphism roundtrip (< 1e-12)
    dx_a = torch.randn((5, 3), generator=gen, dtype=torch.float64) * 0.4
    dx_b = torch.randn((5, 3), generator=gen, dtype=torch.float64) * 0.4
    dx_c = torch.randn((5, 3), generator=gen, dtype=torch.float64) * 0.4
    sa = w3m.sig_from_increments_3ch_fp64(dx_a)
    sb = w3m.sig_from_increments_3ch_fp64(dx_b)
    sc = w3m.sig_from_increments_3ch_fp64(dx_c)

    sab_c = w3m.chen_concat_sig_3ch_fp64(w3m.chen_concat_sig_3ch_fp64(sa, sb), sc)
    sa_bc = w3m.chen_concat_sig_3ch_fp64(sa, w3m.chen_concat_sig_3ch_fp64(sb, sc))
    for t1, t2 in zip(sab_c, sa_bc, strict=True):
        assert float((t1 - t2).abs().max().item()) < 1e-13

    ls_abc = w3m.logsig_from_sig_3ch_fp64(sab_c)
    assert ls_abc.shape == (5, 14)
    rec = w3m.sig_from_logsig_3ch_fp64(ls_abc)
    for t_orig, t_rec in zip(sab_c, rec, strict=True):
        assert float((t_orig - t_rec).abs().max().item()) < 1e-13

    # 2. Exact 0-ULP future-mutation causality on [N, T, 3]
    path = torch.randn((6, 16, 3), generator=gen, dtype=torch.float64)
    ls_clean = w3m.compute_causal_logsig_3ch_fp64(path, window=6)
    assert ls_clean.shape == (6, 16, 14)
    path_mut = path.clone()
    path_mut[:, 9:, :] = 1e9
    path_mut[0, 10, 1] = float("nan")
    ls_mut = w3m.compute_causal_logsig_3ch_fp64(path_mut, window=6)
    assert _bit_equal(ls_clean[:, :9, :], ls_mut[:, :9, :])

    # 3. Exact 0-ULP multi-channel 2^k scale equivariance across all 14 coordinates
    scales = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float64)
    s0, s1, s2 = 2.0, 4.0, 8.0
    exp_mult = torch.tensor(
        [
            s0,
            s1,
            s2,
            s0 * s1,
            s0 * s2,
            s1 * s2,
            s0 * s0 * s1,
            s0 * s0 * s2,
            s0 * s1 * s1,
            s0 * s1 * s2,
            s0 * s1 * s2,
            s0 * s2 * s2,
            s1 * s1 * s2,
            s1 * s2 * s2,
        ],
        dtype=torch.float64,
    )
    ls_scaled = w3m.compute_causal_logsig_3ch_fp64(path * scales.view(1, 1, 3), window=6)
    assert _bit_equal(ls_scaled, ls_clean * exp_mult.view(1, 1, 14))

    # 4. Signed Lévy area: price-then-volume vs volume-then-price -> exact opposite sign!
    p_pv = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=torch.float64)
    p_vp = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]], dtype=torch.float64)
    ls_pv = w3m.compute_causal_logsig_3ch_fp64(p_pv, window=4)[0, -1]
    ls_vp = w3m.compute_causal_logsig_3ch_fp64(p_vp, window=4)[0, -1]
    assert torch.allclose(ls_pv[:3], ls_vp[:3])  # Identical endpoint increments!
    assert abs(float(ls_pv[3].item()) - 0.5) < 1e-15
    assert abs(float(ls_vp[3].item()) - (-0.5)) < 1e-15

    # 5. Missing-bar valid_mask=False acts as exact Chen identity (zero NaN bleed)
    p_miss = path.clone()
    vm = torch.ones((6, 16), dtype=torch.bool)
    p_miss[:, 5, :] = float("nan")
    vm[:, 5] = False
    ls_miss = w3m.compute_causal_logsig_3ch_fp64(p_miss, window=6, valid_mask=vm)
    assert bool(torch.isfinite(ls_miss).all())
    assert bool((ls_miss[:, 5, :] == 0.0).all())


# ---------------------------------------------------------------------------
# Test 06 — Pillar 3B: Dual-Gram BBP-RIE + Opacity Spillover + Live N = 15,300
# ---------------------------------------------------------------------------


def test_06_pillar3b_dual_gram_rie_and_opacity_spillover() -> None:
    gen = torch.Generator().manual_seed(404)

    # 1. Exact < 1e-12 parity between O(N * K^3) spillover and explicit brute-force [N, N] sum!
    n_s, t_w, k_top = 24, 16, 6
    f_fac = torch.randn((t_w, 2), generator=gen, dtype=torch.float64)
    load = torch.randn((2, n_s), generator=gen, dtype=torch.float64)
    ret = f_fac @ load + 0.3 * torch.randn((t_w, n_s), generator=gen, dtype=torch.float64)
    surp = torch.randn((n_s,), generator=gen, dtype=torch.float64)
    pids = torch.full((n_s,), 17, dtype=torch.int64)
    res = w3m.compute_dual_gram_rie_and_spillover_fp64(
        ret, surp, fm8_partition_ids=pids, top_k=k_top, eig_floor=1e-3
    )
    assert float(res["min_rie_eig"].item()) >= 1e-3 - 1e-12
    assert float(res["trace_rel_err"].item()) < 1e-12

    # Independent brute-force [N, N] reference check using the exact RIE eigen-decomposition
    r_c = ret - ret.mean(dim=0, keepdim=True)
    r_std = r_c / r_c.square().mean(dim=0, keepdim=True).sqrt()
    g_p = (r_std @ r_std.T) / float(t_w)
    g_p = 0.5 * (g_p + g_p.T)
    mu_a, u_a = torch.linalg.eigh(g_p)
    mu = torch.flip(mu_a.clamp_min(0.0), dims=[0])
    u_m = torch.flip(u_a, dims=[1])
    q_p = float(n_s) / float(t_w)
    eta = max(1.0 / math.sqrt(float(t_w)), 1e-3)
    diff = mu.unsqueeze(0) - mu.unsqueeze(1)
    den = diff.square() + eta * eta
    z2 = mu.square() + eta * eta
    m_re = ((diff / den).sum(dim=1) + (n_s - t_w) * (-mu / z2)) / n_s
    m_im = ((eta / den).sum(dim=1) + (n_s - t_w) * (eta / z2)) / n_s
    dre = 1.0 - q_p - q_p * mu * m_re
    dim = -q_p * mu * m_im
    pos_mu_r = mu > 1e-12
    lam_r = torch.where(
        pos_mu_r,
        (mu / (dre.square() + dim.square()).clamp_min(1e-12)).clamp_min(1e-3),
        torch.full_like(mu, 1e-3),
    )
    in_rank_r = pos_mu_r & (torch.arange(t_w, dtype=torch.int64) < n_s)
    r_cnt = int(in_rank_r.sum().item())
    n_null = n_s - r_cnt
    max_tr = n_s - n_null * 1e-3
    lam_in_r = torch.where(in_rank_r, lam_r, torch.zeros_like(lam_r))
    s_l = lam_in_r.sum()
    sc = (max_tr - r_cnt * 1e-3) / (s_l - r_cnt * 1e-3) if float(s_l) > max_tr else 1.0
    lam_f = torch.where(in_rank_r, 1e-3 + (lam_in_r - 1e-3) * sc, torch.zeros_like(lam_r))
    lam_null = (n_s - float(lam_f.sum())) / float(n_null)
    v_mat = (r_std.T @ u_m / math.sqrt(float(t_w))) * torch.where(
        pos_mu_r, torch.rsqrt(mu.clamp_min(1e-12)), torch.zeros_like(mu)
    ).unsqueeze(0)
    if float(v_mat[:, 0].sum()) < 0.0:
        v_mat[:, 0] = -v_mat[:, 0]
    v_k = v_mat[:, :k_top]
    lam_k = lam_f[:k_top]
    delta_k = torch.where(in_rank_r[:k_top], lam_k - lam_null, torch.zeros_like(lam_k))
    v_sc = v_k * lam_k.sqrt().unsqueeze(0)
    v_hat = v_sc / v_sc.norm(dim=-1, keepdim=True).clamp_min(1.0)
    w_mat = (v_k * delta_k.unsqueeze(0)) @ v_k.T
    corr_mat = v_hat @ v_hat.T
    assert float(corr_mat.abs().max().item()) <= 1.0 + 1e-12
    op_mat = (1.0 - corr_mat.square()).clamp_min(0.0)
    op_mat.fill_diagonal_(0.0)
    brute_spill = ((w_mat * op_mat) @ surp) / float(n_s)
    assert float((res["opacity_spillover"] - brute_spill).abs().max().item()) < 1e-12

    # 2. Exact reconstructed linear operator C_RIE trace == N_p & min_eig >= eig_floor across ALL
    #    rank regimes: centered full-rank (N>T_w and N<T_w), rank-1 factor, and all-zero windows!
    g_w = torch.Generator().manual_seed(20261216)
    witnesses = [
        ("full_rank_N16_Tw12", torch.randn((12, 16), generator=g_w, dtype=torch.float64)),
        (
            "rank1_N16_Tw12",
            torch.randn((12, 1), generator=g_w, dtype=torch.float64)
            @ torch.randn((1, 16), generator=g_w, dtype=torch.float64),
        ),
        ("full_rank_N10_Tw16", torch.randn((16, 10), generator=g_w, dtype=torch.float64)),
        ("zero_N10_Tw16", torch.zeros((16, 10), dtype=torch.float64)),
        ("zero_N20_Tw10", torch.zeros((10, 20), dtype=torch.float64)),
    ]
    for lbl, r_w in witnesses:
        n_w = int(r_w.shape[1])
        eye_w = torch.eye(n_w, dtype=torch.float64)
        cols = []
        last_out: dict[str, Tensor] = {}
        for j in range(n_w):
            last_out = w3m.compute_dual_gram_rie_and_spillover_fp64(r_w, eye_w[j], eig_floor=1e-3)
            cols.append(last_out["rie_denoised"])
        c_op = torch.stack(cols, dim=1)
        assert float((c_op - c_op.T).abs().max().item()) < 1e-12, f"{lbl} C_RIE not symmetric!"
        actual_tr = float(torch.trace(c_op).item())
        actual_min_eig = float(torch.linalg.eigvalsh(c_op).min().item())
        assert abs(actual_tr - float(n_w)) < 1e-12, f"{lbl}: Tr={actual_tr} != {n_w}"
        assert actual_min_eig >= 1e-3 - 1e-12, f"{lbl}: min_eig={actual_min_eig} < 1e-3"
        assert float(last_out["min_rie_eig"].item()) >= 1e-3 - 1e-12
        assert float(last_out["trace_rel_err"].item()) < 1e-12

    # 3. Exact 0-ULP FM-8 isolation across US=17 & CN=35 + INV-85-R2 permutation equivariance
    pids_2 = torch.tensor([17] * 12 + [35] * 12, dtype=torch.int64)
    out_2a = w3m.compute_dual_gram_rie_and_spillover_fp64(ret, surp, fm8_partition_ids=pids_2)
    ret_shock = ret.clone()
    ret_shock[:, 12:] = 1e6
    ret_shock[0, 15] = float("nan")
    surp_shock = surp.clone()
    surp_shock[12:] = -1e7
    out_2b = w3m.compute_dual_gram_rie_and_spillover_fp64(
        ret_shock, surp_shock, fm8_partition_ids=pids_2
    )
    assert _bit_equal(out_2a["rie_denoised"][:12], out_2b["rie_denoised"][:12])
    assert _bit_equal(out_2a["opacity_spillover"][:12], out_2b["opacity_spillover"][:12])

    perm = torch.randperm(n_s, generator=gen)
    out_perm = w3m.compute_dual_gram_rie_and_spillover_fp64(
        ret[:, perm], surp[perm], fm8_partition_ids=pids_2[perm]
    )
    assert (
        float((out_perm["rie_denoised"] - out_2a["rie_denoised"][perm]).abs().max().item()) < 1e-12
    )
    assert (
        float(
            (out_perm["opacity_spillover"] - out_2a["opacity_spillover"][perm]).abs().max().item()
        )
        < 1e-12
    )

    # 4. Live global-universe scale test: N = 15,300, T_w = 24 (ZERO [N, N] OOM!)
    n_big, tw_big = 15300, 24
    ret_big = torch.randn((tw_big, n_big), generator=gen, dtype=torch.float32)
    surp_big = torch.randn((n_big,), generator=gen, dtype=torch.float32)
    pids_big = torch.tensor([17] * 9000 + [35] * 5000 + [52] * 1300, dtype=torch.int64)
    out_big = w3m.compute_dual_gram_rie_and_spillover_fp64(
        ret_big, surp_big, fm8_partition_ids=pids_big, top_k=8, eig_floor=1e-3
    )
    assert out_big["rie_denoised"].shape == (n_big,)
    assert out_big["opacity_spillover"].shape == (n_big,)
    assert bool(torch.isfinite(out_big["rie_denoised"]).all())
    assert bool(torch.isfinite(out_big["opacity_spillover"]).all())
    assert float(out_big["min_rie_eig"].item()) >= 1e-3 - 1e-12
    assert float(out_big["trace_rel_err"].item()) < 1e-12


# ---------------------------------------------------------------------------
# Test 07 — Pillar 4: F1..F5 Attach, #1934 FP64/Autocast, Subnormals, 0 Host Syncs
# ---------------------------------------------------------------------------


def test_07_pillar4_standalone_attach_precision_autocast_subnormals_host_syncs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen = torch.Generator().manual_seed(505)

    # 1. Standalone F1..F5 attach/remove, #419 cross-family isolation, double-attach rejection
    for fam in w3m.ALLOWED_FAMILIES:
        model = _StandaloneDummyBackbone(fam, hidden_dim=16)
        x = torch.randn((8, 16), generator=gen, dtype=torch.float32)
        x[0, 0] = -0.0
        batch: dict[str, Any] = {
            "x": x,
            "identity_passthrough": True,
            "z_prior": x.clone(),
            "z_target": x + 0.1,
            "vol_regime": torch.randn((8,), generator=gen),
            "liquidity_regime": torch.randn((8,), generator=gen),
            "dispersion_regime": torch.randn((8,), generator=gen),
            "trend_regime": torch.randn((8,), generator=gen),
            "path_3ch": torch.randn((8, 10, 3), generator=gen),
            "returns_tw": torch.randn((12, 8), generator=gen),
            "surprise": torch.randn((8,), generator=gen),
            "fm8_partition_ids": torch.tensor([17] * 4 + [35] * 4, dtype=torch.int64),
            "epoch_days": np.array([17000, 17001], dtype=np.int64),
        }
        base_out = model.forward_session(batch)["final_hidden"].clone()

        # enabled=False -> 0 params/buffers/RNG, fail-closed seals + 0-ULP -0.0 identity!
        torch.manual_seed(999)
        rng_before = torch.get_rng_state()
        n_params_pre = sum(p.numel() for p in model.parameters())
        n_bufs_pre = sum(b.numel() for b in model.buffers())
        h_off = w3m.attach_wave3m_upgrade(model, fam, enabled=False)
        assert h_off.module is None and not h_off.enabled
        assert sum(p.numel() for p in model.parameters()) == n_params_pre
        assert sum(b.numel() for b in model.buffers()) == n_bufs_pre
        assert torch.equal(torch.get_rng_state(), rng_before)
        assert _bit_equal(model.forward_session(batch)["final_hidden"], base_out)
        with pytest.raises(w3m.Wave3MSealError):
            model.forward_session({**batch, "ticker_ids": torch.arange(8)})
        with pytest.raises(w3m.Wave3MSealError):
            model.forward_session({**batch, "epoch_days": np.array([19723], dtype=np.int64)})
        with pytest.raises(w3m.Wave3MContractError):
            w3m.attach_wave3m_upgrade(model, fam, enabled=True)
        h_off.remove()
        h_off.remove()  # idempotent!
        assert _bit_equal(model.forward_session(batch)["final_hidden"], base_out)

        # enabled=True -> step-0 -0.0 bit-exact + live step-1 gate grads + idempotent remove!
        h_on = w3m.attach_wave3m_upgrade(model, fam, enabled=True)
        out_on = model.forward_session(batch)
        assert _bit_equal(out_on["final_hidden"], base_out)
        assert "w3m_aux_reg_loss" in out_on
        if fam == "F3":
            # Verify step-0 zero-init gates all receive live non-zero step-1 gradients!
            assert h_on.module is not None
            b_live = dict(batch)
            b_live["z_prior"] = x + 0.4
            out_live = model.forward_session(b_live)
            (out_live["final_hidden"].sum() + out_live["w3m_aux_reg_loss"]).backward()
            for g_name, g_param in (
                ("engram.out_gate", h_on.module.regime_engram.out_gate),
                ("logsig_rie.out_gate", h_on.module.logsig_rie.out_gate),
                ("jepa_blend_gate", h_on.module.jepa_blend_gate),
            ):
                assert g_param.grad is not None and float(g_param.grad.abs().max().item()) > 1e-6, (
                    f"Dead step-0 gate: {g_name}"
                )
            model.zero_grad()
        with pytest.raises(w3m.Wave3MContractError):
            w3m.attach_wave3m_upgrade(model, fam, enabled=True)
        h_on.remove()
        h_on.remove()  # idempotent!
        assert _bit_equal(model.forward_session(batch)["final_hidden"], base_out)

    # Cross-family (#419) & FP16 model (#1934 even when enabled=False!) rejections
    m_f1 = _StandaloneDummyBackbone("F1", hidden_dim=16)
    with pytest.raises(w3m.Wave3MFamilyError):
        w3m.attach_wave3m_upgrade(m_f1, "F3", enabled=False)
    m_f1.titans_memory = nn.Identity()
    with pytest.raises(w3m.Wave3MFamilyError):
        w3m.attach_wave3m_upgrade(m_f1, "F2", enabled=False)
    m_fp16 = _StandaloneDummyBackbone("F3", hidden_dim=16, dtype=torch.float16)
    with pytest.raises(w3m.Wave3MPrecisionError):
        w3m.attach_wave3m_upgrade(m_fp16, "F3", enabled=False)

    # 2. fork_rng zero global RNG mutation during construction
    torch.manual_seed(12345)
    s0 = torch.get_rng_state()
    _ = w3m.Wave3MUpgradeModule(w3m.Wave3MConfig(family_id="F3", hidden_dim=16, seed=7))
    assert torch.equal(torch.get_rng_state(), s0)

    # 3. enabled=False validates malformed inputs & ticker IDs BEFORE returning -0.0 identity!
    mod_off = w3m.Wave3MUpgradeModule(
        w3m.Wave3MConfig(enabled=False, family_id="F3", hidden_dim=16)
    )
    assert sum(p.numel() for p in mod_off.parameters()) == 0
    assert sum(b.numel() for b in mod_off.buffers()) == 0
    x_neg0 = torch.tensor([[-0.0] * 16, [1.0] * 16], dtype=torch.float32)
    out_off, d_off = mod_off(x_neg0)
    assert _bit_equal(out_off, x_neg0)
    assert "w3m_logsig_14" in d_off and "w3m_trace_rel_err" in d_off
    with pytest.raises(w3m.Wave3MPrecisionError):
        mod_off(x_neg0, path_3ch=torch.zeros((2, 6, 3), dtype=torch.float16))
    with pytest.raises(w3m.Wave3MSealError):
        mod_off(x_neg0, ticker_ids=torch.tensor([1, 2]))
    with pytest.raises(w3m.Wave3MSealError):
        mod_off(x_neg0, epoch_days=np.array([19723], dtype=np.int64))

    # unknown_fm8_policy="raise" MUST fail closed EVEN WHEN enabled=False across all 4 modules!
    cfg_off_raise = w3m.Wave3MConfig(
        enabled=False, family_id="F3", hidden_dim=16, unknown_fm8_policy="raise"
    )
    bad_pid2 = torch.tensor([999, 17], dtype=torch.int64)
    z1_2 = torch.zeros((2,), dtype=torch.float32)
    with pytest.raises(w3m.Wave3MSealError):
        w3m.PriorAnchoredHeavyTailJEPA3M(cfg_off_raise)(x_neg0, x_neg0, fm8_partition_ids=bad_pid2)
    with pytest.raises(w3m.Wave3MSealError):
        w3m.CausalRegimeBucketEngram3M(cfg_off_raise)(
            x_neg0,
            vol_regime=z1_2,
            liquidity_regime=z1_2,
            dispersion_regime=z1_2,
            trend_regime=z1_2,
            fm8_partition_ids=bad_pid2,
        )
    with pytest.raises(w3m.Wave3MSealError):
        w3m.CausalLogSignatureAndRIE3M(cfg_off_raise)(x_neg0, fm8_partition_ids=bad_pid2)
    with pytest.raises(w3m.Wave3MSealError):
        w3m.Wave3MUpgradeModule(cfg_off_raise)(x_neg0, fm8_partition_ids=bad_pid2)

    # Stale _pending_visits from .train() MUST clear on .eval() post_step_maintenance()!
    up_tr = w3m.Wave3MUpgradeModule(w3m.Wave3MConfig(family_id="F3", hidden_dim=16))
    up_tr.train()
    up_tr(
        x_neg0,
        vol_regime=z1_2,
        liquidity_regime=z1_2,
        dispersion_regime=z1_2,
        trend_regime=z1_2,
    )
    assert up_tr.regime_engram._pending_visits is not None
    visits_before = up_tr.regime_engram._bucket_visits.clone()
    up_tr.eval()
    assert up_tr.post_step_maintenance() == {"active_buckets": 0}
    assert up_tr.regime_engram._pending_visits is None
    assert _bit_equal(up_tr.regime_engram._bucket_visits, visits_before)

    # 4. Arbitrary non-power-of-2 hidden widths (D = 65, 97, 5128!) & N = 0 empty batch
    for d_odd in (65, 97, 5128):
        m_odd = w3m.Wave3MUpgradeModule(
            w3m.Wave3MConfig(
                family_id="F4", hidden_dim=d_odd, jepa_num_slices=8, engram_table_size=16
            )
        )
        x_odd = torch.randn((4, d_odd), generator=gen, dtype=torch.float32)
        h_odd, d_odd_out = m_odd(x_odd)
        assert h_odd.shape == (4, d_odd) and bool(
            torch.isfinite(d_odd_out["w3m_jepa_total_loss"]).all()
        )
        x_empty = torch.zeros((0, d_odd), dtype=torch.float32)
        h_emp, d_emp = m_odd(x_empty)
        assert h_emp.shape == (0, d_odd) and "w3m_trace_rel_err" in d_emp

    # 5. Full #1934 FP64 model & input + ambient autocast(bfloat16) literal 0-ULP parity
    mod64 = w3m.Wave3MUpgradeModule(
        w3m.Wave3MConfig(family_id="F3", hidden_dim=16, seed=9)
    ).double()
    with torch.no_grad():
        mod64.regime_engram.out_gate.fill_(0.2)
        mod64.logsig_rie.out_gate.fill_(0.2)
        mod64.jepa_blend_gate.fill_(0.2)
    x64 = torch.randn((10, 16), generator=gen, dtype=torch.float64)
    zp64 = torch.randn((10, 16), generator=gen, dtype=torch.float64)
    zt64 = torch.randn((10, 16), generator=gen, dtype=torch.float64)
    kw64 = {
        "z_prior": zp64,
        "z_target": zt64,
        "vol_regime": torch.randn((10,), generator=gen, dtype=torch.float64),
        "liquidity_regime": torch.randn((10,), generator=gen, dtype=torch.float64),
        "dispersion_regime": torch.randn((10,), generator=gen, dtype=torch.float64),
        "trend_regime": torch.randn((10,), generator=gen, dtype=torch.float64),
        "path_3ch": torch.randn((10, 10, 3), generator=gen, dtype=torch.float64),
        "returns_tw": torch.randn((12, 10), generator=gen, dtype=torch.float64),
        "surprise": torch.randn((10,), generator=gen, dtype=torch.float64),
        "fm8_partition_ids": torch.tensor([17] * 5 + [35] * 5, dtype=torch.int64),
        "step_seed": 4,
    }
    h_ref, d_ref = mod64(x64, **kw64)
    assert h_ref.dtype == torch.float64
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_ac, d_ac = mod64(x64, **kw64)
    assert _bit_equal(h_ref, h_ac)
    assert _bit_equal(d_ref["w3m_jepa_total_loss"], d_ac["w3m_jepa_total_loss"])
    assert _bit_equal(d_ref["w3m_logsig_14"], d_ac["w3m_logsig_14"])
    assert _bit_equal(d_ref["w3m_opacity_spillover"], d_ac["w3m_opacity_spillover"])

    # FP16 half() cast on module fails closed under #1934!
    mod_half = w3m.Wave3MUpgradeModule(w3m.Wave3MConfig(family_id="F3", hidden_dim=16)).half()
    with pytest.raises(w3m.Wave3MPrecisionError):
        mod_half(torch.randn((4, 16), dtype=torch.float32))

    # 6. Subnormal 1e-300 & extreme 1e200 + NaN-masked forward & backward (0 NaN / 0 Inf grads!)
    for scale in (1e-300, 1e200):
        mod64.zero_grad()
        x_ext = (torch.randn((10, 16), generator=gen, dtype=torch.float64) * scale).clone()
        x_ext[9, 0] = float("nan")
        x_ext.requires_grad_(True)
        zp_ext = (torch.randn((10, 16), generator=gen, dtype=torch.float64) * scale).requires_grad_(
            True
        )
        p3_ext = (
            torch.randn((10, 10, 3), generator=gen, dtype=torch.float64) * scale
        ).requires_grad_(True)
        rt_ext = torch.randn((12, 10), generator=gen, dtype=torch.float64) * scale
        su_ext = (torch.randn((10,), generator=gen, dtype=torch.float64) * scale).requires_grad_(
            True
        )
        vm_ext = torch.tensor([True] * 9 + [False], dtype=torch.bool)
        h_ext, d_ext = mod64(
            x_ext,
            z_prior=zp_ext,
            z_target=zp_ext.detach() * 0.5,
            vol_regime=torch.full((10,), scale, dtype=torch.float64),
            liquidity_regime=torch.full((10,), -scale, dtype=torch.float64),
            dispersion_regime=torch.full((10,), scale, dtype=torch.float64),
            trend_regime=torch.full((10,), scale, dtype=torch.float64),
            path_3ch=p3_ext,
            returns_tw=rt_ext,
            surprise=su_ext,
            fm8_partition_ids=torch.tensor([17] * 5 + [35] * 5, dtype=torch.int64),
            valid_mask=vm_ext,
            step_seed=1,
        )
        loss_ext = h_ext[:9].mean() + d_ext["w3m_jepa_total_loss"]
        assert bool(torch.isfinite(loss_ext).all()), f"Non-finite loss at scale={scale}"
        loss_ext.backward()
        for t_name, t_var in (("x", x_ext), ("zp", zp_ext), ("p3", p3_ext), ("su", su_ext)):
            assert t_var.grad is not None and bool(torch.isfinite(t_var.grad).all()), (
                f"Non-finite input grad {t_name} at scale={scale}"
            )
        for p_name, p_var in mod64.named_parameters():
            if p_var.grad is not None:
                assert bool(torch.isfinite(p_var.grad).all()), (
                    f"Non-finite param grad {p_name} at scale={scale}"
                )

    # 7. Zero hot-path host syncs (.item() AND .tolist() spy!)
    sync_calls = {"item": 0, "tolist": 0}
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _spy_item(self: Tensor) -> Any:
        sync_calls["item"] += 1
        return orig_item(self)

    def _spy_tolist(self: Tensor) -> Any:
        sync_calls["tolist"] += 1
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _spy_tolist)

    for pol in ("mask", "auto"):
        m_pol = w3m.Wave3MUpgradeModule(
            w3m.Wave3MConfig(family_id="F3", hidden_dim=16, unknown_fm8_policy=pol)
        ).double()
        sync_calls["item"] = 0
        sync_calls["tolist"] = 0
        m_pol(x64, **kw64)
        assert sync_calls["item"] == 0, f"Hot-path .item() sync under policy={pol}!"
        assert sync_calls["tolist"] == 0, f"Hot-path .tolist() sync under policy={pol}!"

    m_raise = w3m.Wave3MUpgradeModule(
        w3m.Wave3MConfig(family_id="F3", hidden_dim=16, unknown_fm8_policy="raise")
    ).double()
    sync_calls["item"] = 0
    sync_calls["tolist"] = 0
    m_raise(x64, **kw64)
    assert sync_calls["item"] == 1 and sync_calls["tolist"] == 0
    kw_bad_pid = dict(kw64)
    kw_bad_pid["fm8_partition_ids"] = torch.tensor([999] * 10, dtype=torch.int64)
    with pytest.raises(w3m.Wave3MSealError):
        m_raise(x64, **kw_bad_pid)


# ---------------------------------------------------------------------------
# Test 08 — Six Non-Vacuous Z3 5.5.0 Formal SMT Proofs
# ---------------------------------------------------------------------------


def test_08_z3_six_non_vacuous_formal_proofs() -> None:
    proofs = w3m.run_z3_wave3m_formal_proofs()
    expected = {
        "Z3_3M_T1_MODE_A_RESERVE_BRIDGE_SEAL",
        "Z3_3M_T2_PRIOR_ZERO_REVISION_FIXED_POINT",
        "Z3_3M_T3_UNBIASED_EPPS_PULLEY_U_STAT",
        "Z3_3M_T4_CHEN_DEPTH2_LEVY_ANTISYMMETRY_AND_SCALE",
        "Z3_3M_T5_BBP_RIE_MP_IDENTITY",
        "Z3_3M_T6_OPACITY_WEIGHT_BOUNDS",
    }
    assert set(proofs.keys()) == expected
    for name, rec in proofs.items():
        assert rec["premises_sat"] is True, f"{name} vacuous premises!"
        assert rec["negation_unsat"] is True, f"{name} counterexample exists!"
        assert rec["proved"] is True, f"{name} not proved!"


# ---------------------------------------------------------------------------
# Tests 09-12 — Deterministic Hypothesis Property Suites (derandomize=True)
# ---------------------------------------------------------------------------


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    t_len=st.integers(min_value=4, max_value=12),
    win=st.integers(min_value=2, max_value=6),
    k0=st.integers(min_value=-2, max_value=3),
    k1=st.integers(min_value=-2, max_value=3),
    k2=st.integers(min_value=-2, max_value=3),
)
def test_09_hypothesis_logsig_chen_and_scale(
    seed: int, t_len: int, win: int, k0: int, k1: int, k2: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    path = torch.randn((3, t_len, 3), generator=gen, dtype=torch.float64) * 0.5
    ls = w3m.compute_causal_logsig_3ch_fp64(path, window=win)
    s0, s1, s2 = float(2.0**k0), float(2.0**k1), float(2.0**k2)
    scales = torch.tensor([s0, s1, s2], dtype=torch.float64)
    exp_m = torch.tensor(
        [
            s0,
            s1,
            s2,
            s0 * s1,
            s0 * s2,
            s1 * s2,
            s0 * s0 * s1,
            s0 * s0 * s2,
            s0 * s1 * s1,
            s0 * s1 * s2,
            s0 * s1 * s2,
            s0 * s2 * s2,
            s1 * s1 * s2,
            s1 * s2 * s2,
        ],
        dtype=torch.float64,
    )
    ls_s = w3m.compute_causal_logsig_3ch_fp64(path * scales.view(1, 1, 3), window=win)
    assert _bit_equal(ls_s, ls * exp_m.view(1, 1, 14))
    rec = w3m.sig_from_logsig_3ch_fp64(ls)
    ls_back = w3m.logsig_from_sig_3ch_fp64(rec)
    assert float((ls_back - ls).abs().max().item()) < 1e-11


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_rows=st.integers(min_value=4, max_value=24),
    t_w=st.integers(min_value=3, max_value=20),
    top_k=st.integers(min_value=1, max_value=6),
)
def test_10_hypothesis_rie_spd_trace_and_perm(seed: int, n_rows: int, t_w: int, top_k: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    ret = torch.randn((t_w, n_rows), generator=gen, dtype=torch.float64)
    surp = torch.randn((n_rows,), generator=gen, dtype=torch.float64)
    out = w3m.compute_dual_gram_rie_and_spillover_fp64(ret, surp, top_k=top_k, eig_floor=1e-3)
    assert float(out["min_rie_eig"].item()) >= 1e-3 - 1e-12
    assert float(out["trace_rel_err"].item()) < 1e-11
    perm = torch.randperm(n_rows, generator=gen)
    out_p = w3m.compute_dual_gram_rie_and_spillover_fp64(
        ret[:, perm], surp[perm], top_k=top_k, eig_floor=1e-3
    )
    assert float((out_p["rie_denoised"] - out["rie_denoised"][perm]).abs().max().item()) < 1e-11
    assert (
        float((out_p["opacity_spillover"] - out["opacity_spillover"][perm]).abs().max().item())
        < 1e-11
    )


@settings(max_examples=15, derandomize=True, database=None, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    d_h=st.integers(min_value=4, max_value=33),
    n_us=st.integers(min_value=2, max_value=8),
    n_cn=st.integers(min_value=2, max_value=8),
)
def test_11_hypothesis_jepa_zero_revision_and_fm8_isolation(
    seed: int, d_h: int, n_us: int, n_cn: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    cfg = w3m.Wave3MConfig(hidden_dim=d_h, jepa_num_slices=8, jepa_num_clusters=4, seed=seed)
    jepa = w3m.PriorAnchoredHeavyTailJEPA3M(cfg)
    n_tot = n_us + n_cn
    z_p = torch.randn((n_tot, d_h), generator=gen, dtype=torch.float32)
    z_p[0, 0] = -0.0
    pids = torch.tensor([17] * n_us + [35] * n_cn, dtype=torch.int64)
    out_eq = jepa(z_p.clone(), z_p, fm8_partition_ids=pids, step_seed=seed)
    assert _bit_equal(out_eq["z_pred"], z_p)
    z_c = z_p + 0.5 * torch.randn((n_tot, d_h), generator=gen, dtype=torch.float32)
    out_a = jepa(z_c, z_p, fm8_partition_ids=pids, step_seed=seed)
    z_c2 = z_c.clone()
    z_c2[n_us:] = -1e5
    out_b = jepa(z_c2, z_p, fm8_partition_ids=pids, step_seed=seed)
    assert _bit_equal(out_a["z_pred"][:n_us], out_b["z_pred"][:n_us])


@settings(max_examples=15, derandomize=True, database=None, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_us=st.integers(min_value=2, max_value=8),
    n_cn=st.integers(min_value=2, max_value=8),
    bad_key=st.sampled_from(sorted(w3m.FORBIDDEN_TICKER_KEYS)),
)
def test_12_hypothesis_engram_fm8_and_ticker_rejection(
    seed: int, n_us: int, n_cn: int, bad_key: str
) -> None:
    gen = torch.Generator().manual_seed(seed)
    cfg = w3m.Wave3MConfig(hidden_dim=12, engram_num_heads=2, engram_table_size=32, seed=seed)
    eng = w3m.CausalRegimeBucketEngram3M(cfg)
    with torch.no_grad():
        eng.out_gate.fill_(0.3)
    n_tot = n_us + n_cn
    x = torch.randn((n_tot, 12), generator=gen, dtype=torch.float32)
    vol = torch.randn((n_tot,), generator=gen, dtype=torch.float32)
    liq = torch.randn((n_tot,), generator=gen, dtype=torch.float32)
    disp = torch.randn((n_tot,), generator=gen, dtype=torch.float32)
    trd = torch.randn((n_tot,), generator=gen, dtype=torch.float32)
    pids = torch.tensor([17] * n_us + [35] * n_cn, dtype=torch.int64)
    out_a, _ = eng(
        x,
        vol_regime=vol,
        liquidity_regime=liq,
        dispersion_regime=disp,
        trend_regime=trd,
        fm8_partition_ids=pids,
    )
    vol_b = vol.clone()
    vol_b[n_us:] = 999.0
    out_b, _ = eng(
        x,
        vol_regime=vol_b,
        liquidity_regime=liq,
        dispersion_regime=disp,
        trend_regime=trd,
        fm8_partition_ids=pids,
    )
    assert _bit_equal(out_a[:n_us], out_b[:n_us])
    with pytest.raises(w3m.Wave3MSealError):
        eng(
            x,
            vol_regime=vol,
            liquidity_regime=liq,
            dispersion_regime=disp,
            trend_regime=trd,
            fm8_partition_ids=pids,
            **{bad_key: torch.arange(n_tot)},
        )

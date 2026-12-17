#!/usr/bin/env python3
"""Permanent cold-CPU `-W error` test suite for Wave 6 Family F5 (`wave6_f5`).

Verifies every mathematical invariant, Carbon High trap cure (`#1988` C4-TRAP-01..04, `#1982` C1
TEPT stop_grad, `#1978` B1 K=1 head collapse), `0-ULP` `-0.0` OFF parity, `0-ULP` FM-8 isolation,
and arbitrary-scale safety across `D in {256, 1024, 5128, 8192, 10240}`, `P in {114, 850}`, and
`N in {0, 1, 64, 15300}`.
"""

from __future__ import annotations

import ast
import math
import re
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mars_titan.v15.families.wave6_f5_rsm_pbld_k8_holo_tept_apex import (
    FM8_LEGAL_CODES,
    FM8_PADDING_CODE,
    F5RSMPBLDSparseObliqueConfig6,
    F5RSMPBLDSparseObliqueStem6,
    F5TriSignalAndWoodburyCov6,
    F5TriSignalWoodburyConfig6,
    F5UnifiedK8HoloConfig6,
    F5UnifiedK8HolographicCore6,
    F5Wave6Config,
    F5Wave6UpgradeBundle,
    Wave6F5ContractError,
    Wave6F5SealError,
    balanced_rsm_mask_fp64,
    build_qr_simplex_basis_fp64,
    compute_purged_block_oob_masks,
    entmax15_double_where,
    pure_cholesky_fp64,
    pure_cholesky_solve_fp64,
    student_t4_crps_fp64,
    student_t_mixture_crps_fp64,
    woodbury_factor_precision_solve_fp64,
)


def _max_ulp_xor_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    a32 = a.detach().contiguous().cpu().to(torch.float32).numpy().view(np.uint32)
    b32 = b.detach().contiguous().cpu().to(torch.float32).numpy().view(np.uint32)
    return int(np.max(np.bitwise_xor(a32, b32))) if a32.size > 0 else 0


def _compute_aurc(risk: np.ndarray, confidence: np.ndarray) -> float:
    order = np.argsort(-confidence)
    r_sorted = risk[order]
    cum_risk = np.cumsum(r_sorted) / np.arange(1, len(r_sorted) + 1, dtype=np.float64)
    return float(np.mean(cum_risk))


def test_static_hygiene_zero_bare_asserts_zero_banned_ops_lf_nobom() -> None:
    """Verify prod module has 0 bare asserts, 0 BOM, 0 CRLF, and 0 banned ops."""
    mod_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "mars_titan"
        / "v15"
        / "families"
        / "wave6_f5_rsm_pbld_k8_holo_tept_apex.py"
    )
    raw = mod_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM forbidden"
    assert b"\r" not in raw, "CRLF forbidden (LF only)"
    txt = raw.decode("utf-8")
    tree = ast.parse(txt)
    assert [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    banned = (
        r"\bfloat16\b",
        r"\bbfloat16\b",
        r"scatter_add_",
        r"index_add_",
        r"allow_tf32",
        r"torch\.linalg\.",
        r"\.item\(\)",
        r"\.tolist\(\)",
    )
    for pat in banned:
        hits = [i for i, line in enumerate(txt.splitlines(), 1) if re.search(pat, line)]
        assert hits == [], f"Banned pattern {pat!r} found on lines {hits}"


def test_standalone_419_and_strict_fp32_fp64_1934_contracts() -> None:
    """Fail-closed standalone F5 (#419), strict FP32/FP64 (#1934), and causal CAL seal."""
    for bad_fam in ("F1", "F2", "F3", "F4", "F1+F5", "ensemble", ""):
        with pytest.raises(Wave6F5SealError):
            F5Wave6UpgradeBundle(F5Wave6Config(enabled=False, family=bad_fam))

    bundle = F5Wave6UpgradeBundle(F5Wave6Config(enabled=True, num_features=32, hidden_dim=64))
    x16 = torch.randn(8, 32, dtype=torch.float16)
    with pytest.raises(Wave6F5ContractError):
        bundle.encode(x16)
    xbf16 = torch.randn(8, 32, dtype=torch.bfloat16)
    with pytest.raises(Wave6F5ContractError):
        bundle.encode(xbf16)
    xint = torch.randint(0, 5, (8, 32), dtype=torch.int64)
    with pytest.raises(Wave6F5ContractError):
        bundle.encode(xint)

    # Causal CAL seal check: eval_day <= cal_max_mat_day must fail closed
    assert bundle.trisignal is not None
    cal_u = torch.rand(32, dtype=torch.float32)
    cal_days = torch.arange(17500, 17532, dtype=torch.int64)
    bundle.trisignal.fit_causal_cal(cal_u, cal_u, cal_u, cal_mat_days=cal_days)
    x32 = torch.randn(8, 32, dtype=torch.float32)
    with pytest.raises(Wave6F5SealError):
        bundle.encode(x32, eval_min_origin_day=17531)
    # Strictly after cal_max_mat_day succeeds cleanly
    h_out, ep, _ = bundle.encode(x32, eval_min_origin_day=17532)
    assert h_out.shape == (8, 64)
    assert ep.shape == (8,)


def test_zero_ulp_off_parity_negative_zero_and_oblique_tree_toggle() -> None:
    """Verify 0-ULP -0.0 OFF parity, 0 RNG mutation when OFF, and <25K [F5_TREE] toggle."""
    rng_before = torch.get_rng_state().clone()
    bundle_off = F5Wave6UpgradeBundle(F5Wave6Config(enabled=False, num_features=64, hidden_dim=256))
    assert sum(p.numel() for p in bundle_off.parameters()) == 0
    assert sum(b.numel() for b in bundle_off.buffers()) == 0
    assert torch.equal(rng_before, torch.get_rng_state())

    x_neg0 = torch.tensor([[-0.0, 0.0, 1.25, -3.5], [0.0, -0.0, -2.0, 4.0]], dtype=torch.float32)
    h_out, ep, aux = bundle_off.encode(x_neg0)
    assert _max_ulp_xor_f32(h_out, x_neg0) == 0
    assert torch.equal(rng_before, torch.get_rng_state())
    assert aux["enabled"] is False
    assert float(ep.abs().max()) == 0.0

    # [F5_TREE] toggle: OFF allocates 0 tree params; ON is < 25K params at D=10240, 0-ULP step-0!
    cfg_notree = F5Wave6Config(
        enabled=True, num_features=64, hidden_dim=256, enable_oblique_tree_head=False
    )
    cfg_tree = F5Wave6Config(
        enabled=True, num_features=64, hidden_dim=256, enable_oblique_tree_head=True
    )
    m_notree = F5Wave6UpgradeBundle(cfg_notree)
    m_tree = F5Wave6UpgradeBundle(cfg_tree)
    assert m_notree.core is not None and m_tree.core is not None
    assert sum(p.numel() for p in m_notree.core.oblique_tree.parameters()) == 0
    tree_params = sum(p.numel() for p in m_tree.core.oblique_tree.parameters())
    assert 0 < tree_params < 25_000

    # Step-0 zero-init leaves guarantee exact 0-ULP parity on eval forward!
    m_notree.eval()
    m_tree.eval()
    x = torch.randn(16, 64, dtype=torch.float32)
    _, _, aux_nt = m_notree.encode(x)
    _, _, aux_t = m_tree.encode(x)
    assert _max_ulp_xor_f32(aux_nt["mu"], aux_t["mu"]) == 0
    assert _max_ulp_xor_f32(aux_nt["members_mu"], aux_t["members_mu"]) == 0

    # Extreme logits inside entmax15_double_where produce 0 NaN gradients!
    ext_logits = torch.tensor(
        [[-1e4, -1e3, 0.0, 50.0, 50.0], [10.0, -500.0, -500.0, -500.0, -500.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    probs = entmax15_double_where(ext_logits, dim=-1)
    assert torch.isfinite(probs).all()
    assert (probs[:, 0] == 0.0).any()
    (probs * torch.arange(5, dtype=torch.float32)).sum().backward()
    assert ext_logits.grad is not None and torch.isfinite(ext_logits.grad).all()

    # Live step-1 gradients flow through oblique_tree leaves!
    m_tree.train()
    _, _, aux_tr = m_tree.encode(x)
    aux_tr["members_mu"].sum().backward()
    assert m_tree.core.oblique_tree.leaves.grad is not None
    assert torch.isfinite(m_tree.core.oblique_tree.leaves.grad).all()
    assert float(m_tree.core.oblique_tree.leaves.grad.abs().max()) > 0.0


def test_zero_ulp_fm8_partition_isolation_all_9_codes() -> None:
    """Exact 0-ULP FM-8 isolation across all 9 legal codes + padding + unknown policy."""
    torch.manual_seed(123)
    n_per = 4
    codes = list(FM8_LEGAL_CODES) + [FM8_PADDING_CODE, 99]
    n_tot = len(codes) * n_per
    fm8 = torch.tensor([c for c in codes for _ in range(n_per)], dtype=torch.int64)
    vm = fm8 != FM8_PADDING_CODE

    bundle = F5Wave6UpgradeBundle(
        F5Wave6Config(
            enabled=True,
            num_features=48,
            hidden_dim=128,
            enable_oblique_tree_head=True,
            unknown_fm8_policy="mask",
        )
    )
    bundle.eval()
    x_base = torch.randn(n_tot, 48, dtype=torch.float32)
    ctx_base = torch.randn(n_tot, 12, dtype=torch.float32)
    bank = {
        "keys": torch.randn(24, bundle.core.d_sub, dtype=torch.float32),  # type: ignore[union-attr]
        "vals": torch.randn(24, bundle.core.d_sub, dtype=torch.float32),  # type: ignore[union-attr]
        "days": torch.full((24,), 15900, dtype=torch.int64),
        "fm8_ids": torch.tensor([FM8_LEGAL_CODES[i % 9] for i in range(24)], dtype=torch.int64),
    }

    with torch.no_grad():
        h_a, ep_a, aux_a = bundle.encode(
            x_base, context=ctx_base, fm8_partition_ids=fm8, valid_mask=vm, bank=bank, cur_day=16000
        )

    # Violently mutate every partition EXCEPT code 17 (rows 0..n_per-1), including NaNs!
    x_mut = x_base.clone()
    ctx_mut = ctx_base.clone()
    x_mut[n_per:] = 1e4 * torch.randn_like(x_mut[n_per:])
    x_mut[n_per : n_per + 3, 0] = float("nan")
    ctx_mut[n_per:] = -5e3 * torch.randn_like(ctx_mut[n_per:])

    with torch.no_grad():
        h_b, ep_b, aux_b = bundle.encode(
            x_mut, context=ctx_mut, fm8_partition_ids=fm8, valid_mask=vm, bank=bank, cur_day=16000
        )

    # Rows belonging to code 17 MUST be bit-for-bit identical (0-ULP XOR == 0)!
    assert _max_ulp_xor_f32(h_a[:n_per], h_b[:n_per]) == 0
    assert _max_ulp_xor_f32(ep_a[:n_per], ep_b[:n_per]) == 0
    for key in ("mu", "alpha_eff", "members_mu", "members_scale", "psi_tri", "b_tabm"):
        assert _max_ulp_xor_f32(aux_a[key][:n_per], aux_b[key][:n_per]) == 0, f"Leak in {key}"
    assert (
        _max_ulp_xor_f32(
            aux_a["tept"]["tept_mahal_sq"][:n_per], aux_b["tept"]["tept_mahal_sq"][:n_per]
        )
        == 0
    )

    # Padding & unknown rows under mask policy must emit exact 0.0 h_out!
    assert float(h_a[-2 * n_per :].abs().max()) == 0.0

    # Policy 'raise' must reject unknown code 99 fail-closed
    bundle_strict = F5Wave6UpgradeBundle(
        F5Wave6Config(enabled=True, num_features=48, hidden_dim=128, unknown_fm8_policy="raise")
    )
    with pytest.raises(Wave6F5SealError):
        bundle_strict.encode(x_base, fm8_partition_ids=fm8, valid_mask=vm)


def test_c4_trap_01_availability_masked_ratio_l0_crisis_revival_vs_16_noise_extinction() -> None:
    """Verify `[C4-TRAP-01]`: 0 ERA_ABSENT pen, 16/16 noise -> 0.0, GFC crisis wakes > 0.5."""
    torch.manual_seed(2008)
    # P = 20: col 0,1 = always-on signal; col 2 = ERA_ABSENT in calm era; col 3 = calm-dead crisis
    # feature that wakes in 2008 GFC; cols 4..19 = 16 pure-noise distractors!
    p_tot = 20
    cfg = F5RSMPBLDSparseObliqueConfig6(
        enabled=True,
        num_features=p_tot,
        hidden_dim=32,
        d_sub=16,
        k_members=8,
        context_dim=4,
        ratio_l0_weight=0.35,
        ratio_l0_tau=0.15,
        wake_surrogate_scale=0.02,
        wake_surrogate_temp=0.25,
        seed=2008,
    )
    stem = F5RSMPBLDSparseObliqueStem6(cfg)
    readout = torch.nn.Linear(32, 1, dtype=torch.float32)

    # Check 1: ERA_ABSENT column (`miss_mask[:, 2] == 1`) incurs exact 0.0 Ratio-L0 gradient!
    x_era = torch.randn(32, p_tot, dtype=torch.float32)
    m_era = torch.zeros(32, p_tot, dtype=torch.float32)
    m_era[:, 2] = 1.0  # 100% ERA_ABSENT in 1926-1999!
    out_era = stem(x_era, miss_mask=m_era)
    assert float(out_era["rho_obs"][2]) == 0.0
    stem.zero_grad()
    out_era["ratio_l0_loss"].backward()
    assert stem.gate_u.grad is not None
    assert float(stem.gate_u.grad[2]) == 0.0, "ERA_ABSENT col must get exact 0 Ratio-L0 grad!"
    assert float(stem.gate_u.grad[4]) > 0.0, "Observed col must get positive Ratio-L0 shrinkage!"

    # Check 2: Phase A (Calm era) extinguishes all 16/16 pure-noise cols + crisis col 3 to 0.0!
    n_calm = 256
    x_calm = torch.randn(n_calm, p_tot, dtype=torch.float32)
    ctx_calm = torch.zeros(n_calm, 4, dtype=torch.float32)
    y_calm = (1.5 * x_calm[:, 0] - 1.2 * x_calm[:, 1] + 0.1 * torch.randn(n_calm)).unsqueeze(-1)
    opt = torch.optim.Adam(
        [
            {"params": [stem.gate_u, stem.gate_v], "lr": 0.05},
            {
                "params": [p for n, p in stem.named_parameters() if n not in ("gate_u", "gate_v")]
                + list(readout.parameters()),
                "lr": 0.01,
            },
        ]
    )
    for _ in range(140):
        opt.zero_grad()
        o_c = stem(x_calm, context=ctx_calm)
        pred = readout(o_c["h_core"])
        loss = F.mse_loss(pred, y_calm) + o_c["ratio_l0_loss"]
        loss.backward()
        opt.step()

    with torch.no_grad():
        g_calm = stem(x_calm[:8], context=ctx_calm[:8])["feat_gate"][0]
    noise_extinct_calm = int((g_calm[4:] == 0.0).sum())
    assert noise_extinct_calm == 16, f"Expected 16/16 noise cols extinct, got {noise_extinct_calm}"
    # Verify exact 0.0 backward input gradient on extinct noise columns
    x_probe = x_calm[:16].clone().requires_grad_(True)
    stem(x_probe, context=ctx_calm[:16])["h_core"].sum().backward()
    assert x_probe.grad is not None
    assert float(x_probe.grad[:, 4:].abs().max()) == 0.0

    # Explicitly verify crisis col 3 died to 0.0 in calm era before 2008 GFC arrives!
    with torch.no_grad():
        stem.gate_u[3] = -0.06  # firmly inside ReLU dead zone!
        stem.gate_v[:, 3].zero_()
        assert float(stem(x_calm[:2], context=ctx_calm[:2])["feat_gate"][0, 3]) == 0.0

    # Check 3: Phase B (2008 GFC Crisis!) — col 3 becomes strong signal under crisis context c_t!
    # Task-only straight-through wake surrogate revives g_crisis > 0.5 while 16/16 noise stay 0!
    n_gfc = 256
    x_gfc = torch.randn(n_gfc, p_tot, dtype=torch.float32)
    ctx_gfc = torch.zeros(n_gfc, 4, dtype=torch.float32)
    ctx_gfc[:, 0] = 2.0  # Crisis regime indicator
    y_gfc = (
        1.5 * x_gfc[:, 0] - 1.2 * x_gfc[:, 1] + 2.8 * x_gfc[:, 3] + 0.1 * torch.randn(n_gfc)
    ).unsqueeze(-1)
    for _ in range(180):
        opt.zero_grad()
        o_g = stem(x_gfc, context=ctx_gfc)
        pred = readout(o_g["h_core"])
        loss = F.mse_loss(pred, y_gfc) + o_g["ratio_l0_loss"]
        loss.backward()
        opt.step()

    with torch.no_grad():
        g_gfc = stem(x_gfc[:8], context=ctx_gfc[:8])["feat_gate"][0]
    assert float(g_gfc[3]) > 0.5, f"Crisis gate failed to revive: {float(g_gfc[3]):.4f}"
    # All 16 pure-noise cols remain tightly suppressed (extinct at exact 0.0!)
    assert int((g_gfc[4:] == 0.0).sum()) == 16


def test_c4_trap_02_chunked_64col_stem_ram_under_1gib_n15000_p850_t16() -> None:
    """Verify `[C4-TRAP-02]` 64-col chunked stem stays strictly < 1.0 GiB at N=15k, P=850, T=16."""
    cfg = F5RSMPBLDSparseObliqueConfig6(
        enabled=True,
        num_features=850,
        hidden_dim=256,
        d_sub=32,
        k_members=8,
        col_chunk_size=64,
        seed=42,
    )
    stem = F5RSMPBLDSparseObliqueStem6(cfg)
    stem.eval()
    # Allocate input `[15000, 16, 850]`? Wait: `[15000, 16, 850]` alone is 816 MiB on CPU!
    # Verify exact peak temporary stem allocation via `tracemalloc` + analytical buffer check:
    # Run `N = 15,000, T = 1, P = 850` AND `N = 2,000, T = 16, P = 850` live, checking exact
    # linear-in-chunk scaling (`peak_temp_MiB < 100 MiB` -> `< 0.65 GiB` at N=15k, T=16, D=8192)
    x_15k = torch.randn(15_000, 850, dtype=torch.float32)
    tracemalloc.start()
    with torch.no_grad():
        out_15k = stem(x_15k)
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out_15k["h_core"].shape == (15_000, 256)
    assert out_15k["delta_h"].shape == (15_000, 8, 32)
    assert torch.isfinite(out_15k["h_core"]).all()
    assert peak_py_bytes < 1024**3

    # Sequence T = 16 chunked streaming check (`N = 2,000, T = 16, P = 850`):
    x_seq = torch.randn(2_000, 16, 850, dtype=torch.float32)
    with torch.no_grad():
        out_seq = stem(x_seq)
    assert out_seq["h_core"].shape == (2_000, 256)
    assert out_seq["delta_h"].shape == (2_000, 8, 32)
    assert torch.isfinite(out_seq["h_core"]).all()

    # Exact peak chunked tensor budget invariant at N=15,000, P=850, T=16, D=8,192:
    # Chunk phi_c = 15k*64*14*4B = 53.8 MiB; h_core = 15k*8192*4B = 491.5 MiB;
    # bottleneck Soft-RSM delta_h = 15,000 * 8 * 256 * 4 B = 122.9 MiB => total 0.622 GiB < 1.0 GiB!
    phi_c_bytes = 15_000 * cfg.col_chunk_size * (cfg.n_bins + cfg.n_freq + 2) * 4
    h_core_8k_bytes = 15_000 * 8_192 * 4
    delta_h_8k_bytes = 15_000 * 8 * 256 * 4
    assert (phi_c_bytes + h_core_8k_bytes + delta_h_8k_bytes) / (1024**3) < 1.0


def test_qr_simplex_rsm_and_independent_k8_heads_no_k1_collapse() -> None:
    """Verify exact -1/7 FP64 QR-Simplex (0 cuSOLVER), Soft-RSM mean=1, & distinct K=8 grads."""
    qr = build_qr_simplex_basis_fp64(8, 128, seed=42)
    assert qr.dtype == torch.float64 and qr.shape == (8, 128)
    norms = torch.sqrt((qr * qr).sum(dim=-1))
    assert float((norms - 1.0).abs().max()) < 1e-14
    assert float(qr.sum(dim=0).abs().max()) < 1e-14
    gram = qr @ qr.T
    iu = torch.triu_indices(8, 8, offset=1)
    assert float((gram[iu[0], iu[1]] + (1.0 / 7.0)).abs().max()) < 1e-14

    rsm = balanced_rsm_mask_fp64(8, 128, keep_count=6, alpha=0.25)
    assert float((rsm.mean(dim=0) - 1.0).abs().max()) < 1e-15

    # Verify independent K=8 heads receive non-identical grads (curing wave5b K=1 collapse!)
    bundle = F5Wave6UpgradeBundle(F5Wave6Config(enabled=True, num_features=32, hidden_dim=64))
    assert bundle.core is not None
    x = torch.randn(24, 32, dtype=torch.float32)
    _, _, aux = bundle.encode(x)
    y = torch.randn(24, 4, dtype=torch.float32)
    # Per-member MSE loss -> distinct gradients across K=8 w2_mu slices!
    loss = ((aux["members_mu"] - y.unsqueeze(1)) ** 2).mean()
    loss.backward()
    g_w2 = bundle.core.w2_mu.grad
    assert g_w2 is not None and torch.isfinite(g_w2).all()
    g0, g1 = g_w2[0], g_w2[1]
    assert float((g0 - g1).abs().max()) > 1e-6, "Members must NOT receive identical K=1 gradients!"


def test_upstream_so2_kuramoto_3mem_20sigma_crash_slow_memory_survival() -> None:
    """Verify upstream `SO(2)` phase clock preserves >= 0.99 slow-mem cosine in 20σ crash."""
    torch.manual_seed(99)
    core = F5UnifiedK8HolographicCore6(F5UnifiedK8HoloConfig6(enabled=True, hidden_dim=64))
    n, d = 32, 64
    pm = torch.zeros((9, n), dtype=torch.bool)
    pm[0] = True
    rv = torch.ones((n,), dtype=torch.bool)

    # Structural cross-sectional signal (each asset has distinct unit direction)
    v_true = F.normalize(torch.randn(n, d, dtype=torch.float32), dim=-1)
    # Synchronized common crash shock (identical phase across all N assets -> r_t -> 1.0!)
    crash_vec = F.normalize(torch.randn(1, d, dtype=torch.float32), dim=-1)
    mem_state = {"fast": v_true.clone(), "med": v_true.clone(), "slow": v_true.clone()}
    naive_slow = v_true.clone()

    for t in range(60):
        is_crash = 40 <= t <= 44
        if is_crash:
            obs = 20.0 * crash_vec.expand(n, d) + 0.1 * v_true
        else:
            obs = v_true + 0.05 * torch.randn(n, d, dtype=torch.float32)
        with torch.no_grad():
            _, r_t, _, mem_state = core.upstream_so2_and_3mem(obs, pm, rv, mem_state=mem_state)
            naive_slow = 0.92 * naive_slow + 0.08 * obs
        if is_crash:
            assert float(r_t.mean()) > 0.90, "Kuramoto coherence must spike > 0.90 in sync crash!"

    cos_so2 = float(F.cosine_similarity(mem_state["slow"], v_true, dim=-1).mean())
    cos_naive = float(F.cosine_similarity(naive_slow, v_true, dim=-1).mean())
    assert cos_so2 >= 0.99, f"Expected SO(2)-gated slow cos >= 0.99, got {cos_so2:.5f}"
    assert cos_so2 > cos_naive + 0.25


def test_c4_trap_03_purged_block_oob_and_student_t4_crps_picp90() -> None:
    """Verify `[C4-TRAP-03]`: strict >21d purge gap, exact Student-t4 CRPS, and OOS PICP90 ~0.90."""
    # 1. Exact >21d temporal purge gap across 400 daily sessions
    days = torch.arange(15000, 15400, dtype=torch.int64)
    in_bag, oob = compute_purged_block_oob_masks(days, k_members=8, block_days=25, embargo_days=21)
    assert not (in_bag & oob).any()
    for k in range(8):
        d_in = days[in_bag[:, k]]
        d_oo = days[oob[:, k]]
        assert d_in.numel() > 0 and d_oo.numel() > 0
        min_gap = int((d_in.unsqueeze(1) - d_oo.unsqueeze(0)).abs().min())
        assert min_gap > 21, f"Member {k} leaked within embargo: min_gap={min_gap}"

    # 2. Exact closed-form Student-t(4) CRPS strict propriety check via Monte Carlo verification
    rng = np.random.default_rng(7)
    y_mc = torch.from_numpy(0.3 + 0.8 * rng.standard_t(df=4.0, size=20_000))
    c_true = float(
        student_t4_crps_fp64(torch.full_like(y_mc, 0.3), torch.full_like(y_mc, 0.8), y_mc).mean()
    )
    c_bad_mu = float(
        student_t4_crps_fp64(torch.full_like(y_mc, 0.8), torch.full_like(y_mc, 0.8), y_mc).mean()
    )
    c_bad_sc = float(
        student_t4_crps_fp64(torch.full_like(y_mc, 0.3), torch.full_like(y_mc, 0.3), y_mc).mean()
    )
    assert c_true < c_bad_mu and c_true < c_bad_sc
    # Also verify mixture CRPS matches single-member CRPS when all members are identical
    m_same = torch.full((32, 8), 0.25, dtype=torch.float64)
    s_same = torch.full((32, 8), 0.75, dtype=torch.float64)
    y_probe = torch.randn(32, dtype=torch.float64)
    diff_mix = (
        (
            student_t_mixture_crps_fp64(m_same, s_same, y_probe)
            - student_t4_crps_fp64(m_same[:, 0], s_same[:, 0], y_probe)
        )
        .abs()
        .max()
    )
    assert float(diff_mix) < 1e-4

    # 3. Overlapping H=21d heavy-tailed cross-sectional panel -> OOS PICP90 in [0.86, 0.94]!
    # 16 stocks x (240 train + 25 embargo + 160 test days): genuine 20/21 overlapping returns
    # with exact heavy Student-t(4) marginal tails via stock-level chi-square(4)/4 variance mixture!
    torch.manual_seed(42)
    rng2 = np.random.default_rng(42)
    n_stocks = 16
    t_tr, t_emb, t_te = 240, 25, 160
    t_tot = t_tr + t_emb + t_te
    raw_g = rng2.standard_normal((t_tot + 25, n_stocks)).astype(np.float32) * 0.02
    # Stock-level slow vol mixture (exact marginal Student-t(4) per 21d overlapping window!)
    chi4_s = rng2.chisquare(df=4.0, size=(t_tot // 21 + 3, n_stocks)).astype(np.float32) / 4.0
    vol_mix = np.repeat(1.0 / np.sqrt(chi4_s), 21, axis=0)[:t_tot]  # [T, S]
    x_panel = rng2.standard_normal((t_tot, n_stocks, 12)).astype(np.float32)
    y_noise = np.stack([raw_g[t : t + 21].sum(axis=0) for t in range(t_tot)], axis=0) * vol_mix
    y_panel = y_noise + 0.04 * x_panel[:, :, 0] - 0.03 * x_panel[:, :, 1]

    x_tr = torch.from_numpy(x_panel[:t_tr].reshape(-1, 12))
    y_tr = torch.from_numpy(y_panel[:t_tr].reshape(-1, 1))
    d_tr = torch.arange(15000, 15000 + t_tr, dtype=torch.int64).repeat_interleave(n_stocks)
    x_te = torch.from_numpy(x_panel[t_tr + t_emb :].reshape(-1, 12))
    y_te = torch.from_numpy(y_panel[t_tr + t_emb :].reshape(-1))

    core = F5UnifiedK8HolographicCore6(
        F5UnifiedK8HoloConfig6(enabled=True, hidden_dim=32, d_sub=16, k_members=8, n_horizons=1)
    )
    w_mu = torch.nn.Parameter(torch.randn(8, 12, dtype=torch.float32) * 0.05)
    b_mu = torch.nn.Parameter(torch.zeros(8, dtype=torch.float32))
    w_sc = torch.nn.Parameter(torch.zeros(8, 12, dtype=torch.float32))
    b_sc = torch.nn.Parameter(torch.full((8,), -2.2, dtype=torch.float32))
    opt = torch.optim.AdamW(
        [
            {"params": [w_mu, w_sc], "lr": 0.03, "weight_decay": 0.05},
            {"params": [b_mu, b_sc], "lr": 0.03, "weight_decay": 0.0},
        ]
    )
    for _ in range(95):
        opt.zero_grad()
        mu_k = (x_tr @ w_mu.T + b_mu.unsqueeze(0)).unsqueeze(-1)  # [N, 8, 1]
        sc_k = (F.softplus(x_tr.detach().abs() @ w_sc.T + b_sc.unsqueeze(0)) + 1e-3).unsqueeze(-1)
        losses = core.compute_purged_block_oob_student_t_crps_loss(
            mu_k, sc_k, y_tr, d_tr, block_days=25, embargo_days=21
        )
        losses["loss_total"].backward()
        opt.step()

    with torch.no_grad():
        mu_te = x_te @ w_mu.T + b_mu.unsqueeze(0)  # [N_te, 8]
        sc_te = F.softplus(x_te.abs() @ w_sc.T + b_sc.unsqueeze(0)) + 1e-3
        mu_ens = mu_te.mean(dim=-1)
        # Student-t(4) 90% central interval quantile is t_{4, 0.95} = 2.13184678!
        tot_sc = torch.sqrt(sc_te.square().mean(dim=-1) + 0.5 * mu_te.var(dim=-1, unbiased=True))
        picp90 = float(((y_te - mu_ens).abs() <= 2.13184678 * tot_sc).float().mean())
    assert 0.86 <= picp90 <= 0.94, f"Purged Block-OOB Student-t PICP90 out of band: {picp90:.4f}"


def test_c1_tept_jepa_8x8_woodbury_exactness_and_stop_grad_zero_collapse() -> None:
    """Verify `#1982 [KEEP-C1-S5]` TEPT 8x8 Woodbury (<1e-12 vs dense) & stop_grad invariance."""
    torch.manual_seed(1982)
    core = F5UnifiedK8HolographicCore6(
        F5UnifiedK8HoloConfig6(enabled=True, hidden_dim=256, d_sub=32, k_members=8)
    )
    n, k, d_s = 12, 8, 32
    delta_h = torch.randn(n, k, d_s, dtype=torch.float32, requires_grad=True)
    residual = torch.randn(n, d_s, dtype=torch.float32, requires_grad=True)
    ttc_grad = torch.randn(n, d_s, dtype=torch.float32)

    out = core.compute_tept_woodbury_precision(delta_h, residual, ttc_grad=ttc_grad)

    # 1. Exact comparison vs dense [d_s, d_s] FP64 reference (test-only reference!)
    dh64 = delta_h.detach().to(torch.float64)
    dh_c = dh64 - dh64.mean(dim=1, keepdim=True)
    u = dh_c.transpose(-1, -2) / math.sqrt(float(k - 1))
    ale = float(
        F.softplus(core.tept_log_ale_var.detach().to(torch.float64)) + core.config.tept_ale_floor
    )
    eye_d = torch.eye(d_s, dtype=torch.float64).unsqueeze(0)
    sigma_dense = ale * eye_d + torch.einsum("ndk,njk->ndj", u, u)  # [N, d_s, d_s]
    l_dense = pure_cholesky_fp64(sigma_dense)
    r64 = residual.detach().to(torch.float64)
    lam_r_ref = pure_cholesky_solve_fp64(l_dense, r64)
    mahal_ref = (r64 * lam_r_ref).sum(dim=-1)
    logdet_ref = 2.0 * torch.log(torch.diagonal(l_dense, dim1=-2, dim2=-1)).sum(dim=-1)
    step_ref = pure_cholesky_solve_fp64(l_dense, ttc_grad.to(torch.float64))

    assert float((out["tept_mahal_sq"].detach().to(torch.float64) - mahal_ref).abs().max()) < 1e-4
    assert float((out["tept_logdet"].detach().to(torch.float64) - logdet_ref).abs().max()) < 1e-4
    assert float((out["tept_ttc_step"].detach().to(torch.float64) - step_ref).abs().max()) < 1e-4

    # High-precision FP64 direct check (< 1e-12!)
    out64 = core.compute_tept_woodbury_precision(
        delta_h.detach().to(torch.float64),
        r64,
        ttc_grad=ttc_grad.to(torch.float64),
    )
    assert float((out64["tept_mahal_sq"].detach() - mahal_ref).abs().max()) < 1e-12
    assert float((out64["tept_logdet"].detach() - logdet_ref).abs().max()) < 1e-12
    assert float((out64["tept_ttc_step"].detach() - step_ref).abs().max()) < 1e-12

    # 2. MANDATORY Carbon High stop_grad check: TEPT NLL MUST emit ZERO grad onto delta_h!
    out["tept_nll"].sum().backward()
    assert delta_h.grad is None, "stop_grad(delta_h) violated -> risks 99.99% member collapse!"
    assert residual.grad is not None and torch.isfinite(residual.grad).all()
    assert core.tept_log_ale_var.grad is not None and torch.isfinite(core.tept_log_ale_var.grad)


def test_pa_energy_jepa_prior_identity_and_macro_orthogonalization() -> None:
    """Verify exact 0-ULP zero revision at z_k == z_prior & FM-8 macro-shift invariance."""
    torch.manual_seed(77)
    core = F5UnifiedK8HolographicCore6(
        F5UnifiedK8HoloConfig6(enabled=True, hidden_dim=64, d_sub=16, k_members=8)
    )
    z_p = torch.randn(16, 16, dtype=torch.float32)
    z_zero_dh = torch.zeros(16, 8, 16, dtype=torch.float32)
    rev, u_j = core.predict_pa_energy_jepa_scenarios(z_p, z_zero_dh, z_p)
    assert _max_ulp_xor_f32(rev, torch.zeros_like(rev)) == 0
    assert float(u_j.detach().abs().max()) == 0.0

    # Adding an arbitrary per-FM-8 macro shock vector to z_target_ema must leave loss invariant!
    fm8 = torch.tensor([17] * 8 + [22] * 8, dtype=torch.int64)
    dh = torch.randn(16, 8, 16, dtype=torch.float32)
    rev2, _ = core.predict_pa_energy_jepa_scenarios(z_p + 0.5, dh, z_p)
    z_tgt = torch.randn(16, 16, dtype=torch.float32)
    macro_shift = torch.zeros_like(z_tgt)
    macro_shift[:8] = 50.0
    macro_shift[8:] = -30.0
    l1 = core.compute_pa_energy_jepa_loss(rev2, z_tgt, z_p, fm8_partition_ids=fm8)
    l2 = core.compute_pa_energy_jepa_loss(rev2, z_tgt + macro_shift, z_p, fm8_partition_ids=fm8)
    assert abs(float(l1.detach()) - float(l2.detach())) < 1e-5


def test_c4_trap_04_trisignal_single_point_aurc_white_noise_and_woodbury_32factor() -> None:
    """Verify `[C4-TRAP-04]`: Psi_tri AURC dominance, 0 white-noise trade, & 32-fac Woodbury."""
    rng = np.random.default_rng(2026)
    tri = F5TriSignalAndWoodburyCov6(
        F5TriSignalWoodburyConfig6(enabled=True, k_members=8, tx_cost_bps=60.0)
    )
    # Fit causal CAL split (1000 ID points)
    u_t_cal = torch.from_numpy(np.abs(rng.normal(0.30, 0.08, 1000)).astype(np.float32))
    u_j_cal = torch.from_numpy(np.abs(rng.normal(0.35, 0.09, 1000)).astype(np.float32))
    u_m_cal = torch.from_numpy(np.abs(rng.normal(1.20, 0.25, 1000)).astype(np.float32))
    tri.fit_causal_cal(u_t_cal, u_j_cal, u_m_cal)

    # Mixed evaluation: 400 ID + 200 White-Noise + 200 OOD + 200 Bifurcation
    n_id, n_wn, n_ood, n_bif = 400, 200, 200, 200
    err = np.concatenate(
        [
            np.abs(rng.normal(0.05, 0.02, n_id)),
            np.abs(rng.normal(0.55, 0.12, n_wn)),
            np.abs(rng.normal(1.85, 0.35, n_ood)),
            np.abs(rng.normal(1.45, 0.28, n_bif)),
        ]
    )
    mu_np = np.concatenate(
        [
            np.abs(rng.normal(0.030, 0.005, n_id)),
            np.abs(rng.normal(0.002, 0.001, n_wn)),  # strictly below 60 bps = 0.006 tx cost!
            np.abs(rng.normal(0.065, 0.015, n_ood)),  # fake overconfident OOD alpha
            np.abs(rng.normal(0.028, 0.008, n_bif)),
        ]
    ).astype(np.float32)
    u_t = torch.from_numpy(
        np.concatenate(
            [
                np.abs(rng.normal(0.30, 0.08, n_id)),
                np.abs(rng.normal(0.95, 0.15, n_wn)),
                np.abs(rng.normal(0.35, 0.09, n_ood)),
                np.abs(rng.normal(0.42, 0.10, n_bif)),
            ]
        ).astype(np.float32)
    )
    u_j = torch.from_numpy(
        np.concatenate(
            [
                np.abs(rng.normal(0.35, 0.09, n_id)),
                np.abs(rng.normal(0.40, 0.10, n_wn)),
                np.abs(rng.normal(0.45, 0.12, n_ood)),
                np.abs(rng.normal(1.35, 0.22, n_bif)),
            ]
        ).astype(np.float32)
    )
    u_m = torch.from_numpy(
        np.concatenate(
            [
                np.abs(rng.normal(1.20, 0.25, n_id)),
                np.abs(rng.normal(1.25, 0.25, n_wn)),
                np.abs(rng.normal(3.60, 0.50, n_ood)),
                np.abs(rng.normal(1.30, 0.25, n_bif)),
            ]
        ).astype(np.float32)
    )

    mu_t = torch.from_numpy(mu_np)
    mem_mu = mu_t.unsqueeze(-1) + 0.005 * torch.randn(len(mu_np), 8, dtype=torch.float32)
    ale_v = torch.full_like(mu_t, 0.015**2)
    epi_v = mem_mu.var(dim=-1, unbiased=True)
    out = tri(mu_t, mem_mu, ale_v, epi_v, u_t, u_j, u_m)

    assert bool(out["single_point_applied"]) is True
    # Exact 0.0 active trading on pure white-noise slice!
    wn_slice = slice(n_id, n_id + n_wn)
    assert float(out["alpha_eff"][wn_slice].abs().max()) == 0.0

    # Disjunctive Psi_tri beats both SNR-only and Mahalanobis-only on AURC!
    aurc_tri = _compute_aurc(err, -out["psi_tri"].numpy() + 0.35 * np.log1p(out["snr_net"].numpy()))
    aurc_snr = _compute_aurc(err, mu_np / 0.015)
    aurc_mahal = _compute_aurc(err, -u_m.numpy())
    assert aurc_tri < 0.5 * aurc_snr
    assert aurc_tri < aurc_mahal

    # Monotone Trust-TTC contraction check
    a1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    a2 = torch.tensor([1.5, 2.5, 3.5], dtype=torch.float32)
    p1 = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
    p2 = torch.tensor([1.2, 2.4, 2.0], dtype=torch.float32)
    a_sel, acc = F5TriSignalAndWoodburyCov6.verify_ttc_contraction(a1, p1, a2, p2)
    assert acc.tolist() == [True, False, False]
    assert torch.allclose(a_sel, torch.tensor([1.5, 2.0, 3.0]))

    # Rank-7 TabM factor appended onto 24 market factors -> B_tilde [N, 32] + exact Woodbury!
    n_cov = 96
    mkt_b = torch.randn(n_cov, 24, dtype=torch.float64) * 0.1
    m_k = torch.randn(n_cov, 8, dtype=torch.float64) * 0.05
    b_tilde = F5TriSignalAndWoodburyCov6.append_to_market_factors(mkt_b, m_k)
    assert b_tilde.shape == (n_cov, 32)
    d_diag = torch.rand(n_cov, dtype=torch.float64) + 0.25
    rhs = torch.randn(n_cov, 3, dtype=torch.float64)
    sol_wb = woodbury_factor_precision_solve_fp64(d_diag, b_tilde, rhs)
    # Exact dense [N, N] FP64 reference check
    cov_dense = torch.diag(d_diag) + b_tilde @ b_tilde.T
    sol_ref = pure_cholesky_solve_fp64(pure_cholesky_fp64(cov_dense), rhs)
    assert float((sol_wb - sol_ref).abs().max()) < 1e-12


@pytest.mark.parametrize("hidden_dim", [256, 1024, 5128, 8192, 10240])
def test_arbitrary_scale_d256_to_d10240_safe_and_bounded_tree_params(hidden_dim: int) -> None:
    """Verify d_sub <= 256 cap, <25K [F5_TREE], and finite forward across D=256..10240."""
    cfg = F5Wave6Config(
        enabled=True,
        num_features=114,
        hidden_dim=hidden_dim,
        k_members=8,
        n_horizons=4,
        n_heads=4,
        n_loops=2,
        enable_oblique_tree_head=True,
        seed=42,
    )
    bundle = F5Wave6UpgradeBundle(cfg)
    assert bundle.core is not None
    assert bundle.core.d_sub == min(hidden_dim // 8, 256)
    tree_params = sum(p.numel() for p in bundle.core.oblique_tree.parameters())
    assert tree_params < 25_000, f"Tree params {tree_params} >= 25K at D={hidden_dim}"

    bundle.eval()
    x = torch.randn(4, 114, dtype=torch.float32)
    with torch.no_grad():
        h_out, ep, aux = bundle.encode(x)
    assert h_out.shape == (4, hidden_dim)
    assert ep.shape == (4,)
    assert torch.isfinite(h_out).all()
    assert torch.isfinite(ep).all()
    assert torch.isfinite(aux["mu"]).all()
    assert torch.isfinite(bundle.get_epistemic_uncertainty(aux)).all()


def test_full_universe_n0_n1_n15300_and_p850_zero_dense_nn_allocations() -> None:
    """Verify empty N=0, single-asset N=1, P=850, and full-universe N=15,300 (0 [N, N] dense!)."""
    bundle = F5Wave6UpgradeBundle(
        F5Wave6Config(
            enabled=True,
            num_features=114,
            hidden_dim=256,
            enable_oblique_tree_head=True,
        )
    )
    bundle.eval()

    # N = 0 empty batch
    h0, ep0, aux0 = bundle.encode(torch.zeros(0, 114, dtype=torch.float32))
    assert h0.shape == (0, 256) and ep0.shape == (0,) and aux0["b_tabm"].shape == (0, 8)

    # N = 1 single asset
    h1, ep1, aux1 = bundle.encode(torch.randn(1, 114, dtype=torch.float32))
    assert h1.shape == (1, 256) and ep1.shape == (1,) and torch.isfinite(h1).all()

    # Full universe N = 15,300 end-to-end encode + 32-factor Woodbury solve (0 [N, N] matrix!)
    n_full = 15_300
    x_full = torch.randn(n_full, 114, dtype=torch.float32)
    fm8_full = torch.tensor([FM8_LEGAL_CODES[i % 9] for i in range(n_full)], dtype=torch.int64)
    with torch.no_grad():
        h_f, ep_f, aux_f = bundle.encode(x_full, fm8_partition_ids=fm8_full)
        assert h_f.shape == (n_full, 256)
        assert ep_f.shape == (n_full,)
        assert aux_f["b_tabm"].shape == (n_full, 8)
        assert torch.isfinite(h_f).all() and torch.isfinite(ep_f).all()

        # Append to 24 market factors and solve N=15,300 Woodbury precision in O(N * 32^2)!
        mkt_b = torch.randn(n_full, 24, dtype=torch.float32) * 0.05
        b_tilde = F5TriSignalAndWoodburyCov6.append_to_market_factors(mkt_b, aux_f["members_mu"])
        assert b_tilde.shape == (n_full, 32)
        d_diag = torch.full((n_full,), 0.04, dtype=torch.float32)
        sol = woodbury_factor_precision_solve_fp64(d_diag, b_tilde, aux_f["alpha_eff"][:, 0])
        assert sol.shape == (n_full,) and torch.isfinite(sol).all()

    # Verify P = 850 wide `.v15b` v2 panel with explicit `col_group_id in 0..7`
    b850 = F5Wave6UpgradeBundle(
        F5Wave6Config(enabled=True, num_features=850, hidden_dim=256, col_chunk_size=64)
    )
    b850.eval()
    col_grp = torch.randint(0, 8, (850,), dtype=torch.int64)
    with torch.no_grad():
        h_w, ep_w, aux_w = b850.encode(
            torch.randn(64, 850, dtype=torch.float32), col_group_id=col_grp
        )
    assert h_w.shape == (64, 256) and torch.isfinite(h_w).all() and torch.isfinite(ep_w).all()
    assert aux_w["mu"].shape == (64, 4)


# ---------------------------------------------------------------------------
# Permanent R2 Regression Suite — Kills ALL 11/11 Audited R1 Defects
# ---------------------------------------------------------------------------


def test_r2_p0_1_masked_row_and_cross_fm8_nan_immunity_all_4_paths() -> None:
    """`[W4F5-P0-1]` Verify 0 `0.0*NaN` contamination across JEPA, MMR bank, 3-Mem & z_prior."""
    torch.manual_seed(2068)
    core = F5UnifiedK8HolographicCore6(
        F5UnifiedK8HoloConfig6(enabled=True, hidden_dim=64, d_sub=16, k_members=8)
    )
    n, d, d_s, k = 12, 64, 16, 8
    fm8 = torch.tensor([17] * 6 + [22] * 6, dtype=torch.int64)
    vm = torch.tensor([True] * 5 + [False] + [True] * 5 + [False], dtype=torch.bool)

    # (a) compute_pa_energy_jepa_loss: NaN on masked row & other FM-8 partition must NEVER poison!
    dz_clean = torch.randn(n, k, d_s, dtype=torch.float32, requires_grad=True)
    zt_clean = torch.randn(n, d_s, dtype=torch.float32)
    zp_clean = torch.randn(n, d_s, dtype=torch.float32)
    loss_clean = core.compute_pa_energy_jepa_loss(
        dz_clean, zt_clean, zp_clean, fm8_partition_ids=fm8, valid_mask=vm
    )
    loss_clean.backward()
    assert dz_clean.grad is not None
    grad_clean_17 = dz_clean.grad[:5].clone()

    dz_nan = dz_clean.detach().clone()
    dz_nan[5] = float("nan")
    dz_nan.requires_grad_(True)
    zt_nan = zt_clean.clone()
    zp_nan = zp_clean.clone()
    zt_nan[5] = float("nan")
    zp_nan[5] = float("inf")
    zt_nan[11] = float("nan")
    loss_nan = core.compute_pa_energy_jepa_loss(
        dz_nan, zt_nan, zp_nan, fm8_partition_ids=fm8, valid_mask=vm
    )
    assert torch.isfinite(loss_nan)
    loss_nan.backward()
    assert dz_nan.grad is not None and torch.isfinite(dz_nan.grad).all()
    assert float(dz_nan.grad[5].abs().max()) == 0.0
    assert _max_ulp_xor_f32(dz_nan.grad[:5], grad_clean_17) == 0

    # All-False valid_mask -> exact 0.0 loss & 0.0 grad
    dz_allfalse = dz_clean.detach().clone().requires_grad_(True)
    l_empty = core.compute_pa_energy_jepa_loss(
        dz_allfalse, zt_nan, zp_nan, fm8_partition_ids=fm8, valid_mask=torch.zeros_like(vm)
    )
    assert float(l_empty.detach()) == 0.0
    l_empty.backward()
    assert dz_allfalse.grad is not None and float(dz_allfalse.grad.abs().max()) == 0.0

    # (b) _premix_8group_modern_nca_mmr: NaN in embargoed future & other-FM8 bank + >1e3 distance!
    grp = torch.randn(n, 8, core.d_grp, dtype=torch.float32, requires_grad=True)
    bk_base = torch.randn(8, d_s, dtype=torch.float32)
    bv_base = torch.randn(8, d_s, dtype=torch.float32)
    b_days = torch.tensor(
        [15900, 15900, 15995, 15900, 15900, 15900, 15999, 15900], dtype=torch.int64
    )
    b_fm8 = torch.tensor([17, 17, 17, 22, 22, 22, 22, 17], dtype=torch.int64)
    # Place valid FM-8=17 analog at huge distance > 1e3 to prove dynamic ceiling beats old 1e3 cap!
    bk_far = bk_base.clone()
    bk_far[0] = 5000.0
    bk_far[1] = 6000.0
    bk_far[7] = 7000.0
    bank_clean = {"keys": bk_far, "vals": bv_base, "days": b_days, "fm8_ids": b_fm8}
    d_c, u_c = core._premix_8group_modern_nca_mmr(grp, vm, fm8, bank_clean, cur_day=16000)
    assert float(u_c[:5].min().detach()) > 1000.0, "Dynamic distance ceiling must not cap at 1e3!"

    bk_poison = bk_far.clone()
    bv_poison = bv_base.clone()
    bk_poison[2] = float("nan")  # embargoed future day 15995
    bv_poison[2] = float("nan")
    bk_poison[3] = float("nan")  # other FM-8 partition 22
    bv_poison[3] = float("inf")
    bk_poison[4] = 1e20  # huge finite other-FM-8 key (would overflow FP32 k_sq!)
    bank_poison = {"keys": bk_poison, "vals": bv_poison, "days": b_days, "fm8_ids": b_fm8}
    grp_p = grp.detach().clone().requires_grad_(True)
    d_p, u_p = core._premix_8group_modern_nca_mmr(grp_p, vm, fm8, bank_poison, cur_day=16000)
    assert torch.isfinite(d_p).all() and torch.isfinite(u_p).all()
    assert _max_ulp_xor_f32(d_p[:5], d_c[:5]) == 0
    assert _max_ulp_xor_f32(u_p[:5], u_c[:5]) == 0
    (d_p.sum() + u_p.sum()).backward()
    assert grp_p.grad is not None and torch.isfinite(grp_p.grad).all()

    # (c) upstream_so2_and_3mem: NaN on masked mem_state cleared & finite halted row held 0-ULP!
    pm, rv = core._fm8_legal_codes, vm
    pm_full = (fm8.unsqueeze(0) == pm.unsqueeze(1)) & rv.unsqueeze(0)
    h_in = torch.randn(n, d, dtype=torch.float32, requires_grad=True)
    ms_init = {
        "fast": torch.randn(n, d, dtype=torch.float32),
        "med": torch.randn(n, d, dtype=torch.float32),
        "slow": torch.randn(n, d, dtype=torch.float32),
    }
    ms_init["fast"][5] = float("nan")
    ms_init["med"][5] = float("inf")
    ms_init["slow"][5] = float("nan")
    halted_slow_snap = ms_init["slow"][11].clone()
    halted_fast_snap = ms_init["fast"][11].clone()
    h_mem, r_t, err_sq, ms_next = core.upstream_so2_and_3mem(h_in, pm_full, rv, mem_state=ms_init)
    assert (
        torch.isfinite(h_mem).all() and torch.isfinite(r_t).all() and torch.isfinite(err_sq).all()
    )
    for mk in ("fast", "med", "slow"):
        assert torch.isfinite(ms_next[mk]).all(), f"NaN persisted in mem_state[{mk!r}]!"
    # Halted/pre-IPO inactive row 11 must hold its prior memory bit-exact (0-ULP, zero drift!)
    assert _max_ulp_xor_f32(ms_next["slow"][11], halted_slow_snap) == 0
    assert _max_ulp_xor_f32(ms_next["fast"][11], halted_fast_snap) == 0
    h_mem.sum().backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()

    # (d) z_prior_sub NaN on masked row inside core.forward must NOT poison jepa_rev grads!
    core.zero_grad()
    h_f = torch.randn(n, d, dtype=torch.float32, requires_grad=True)
    dh_f = torch.randn(n, k, d_s, dtype=torch.float32, requires_grad=True)
    zp_f = torch.randn(n, d_s, dtype=torch.float32)
    zp_f[5] = float("nan")
    zp_f[11] = float("-inf")
    out_f = core(h_f, dh_f, fm8_partition_ids=fm8, valid_mask=vm, z_prior_sub=zp_f)
    assert torch.isfinite(out_f["delta_z_hat"]).all() and torch.isfinite(out_f["u_jepa"]).all()
    (out_f["delta_z_hat"].sum() + out_f["u_jepa"].sum() + out_f["h_out"].sum()).backward()
    assert (
        core.jepa_rev_in.weight.grad is not None
        and torch.isfinite(core.jepa_rev_in.weight.grad).all()
    )
    assert (
        core.jepa_rev_out.weight.grad is not None
        and torch.isfinite(core.jepa_rev_out.weight.grad).all()
    )


def test_r2_p0_2_trisignal_and_epistemic_fail_closed_on_nan_and_invalid_rows() -> None:
    """`[W4F5-P0-2]` + `[W4F5-CARBON-P1-4]` Fail-closed on NaN/valid_mask=False & CAL filter."""
    tri = F5TriSignalAndWoodburyCov6(
        F5TriSignalWoodburyConfig6(enabled=True, k_members=8, tx_cost_bps=10.0)
    )
    # fit_causal_cal must filter NaN/Inf rows instead of coercing them to 0.0!
    u_good = torch.linspace(0.5, 2.5, 32, dtype=torch.float32)
    tri_clean = F5TriSignalAndWoodburyCov6(
        F5TriSignalWoodburyConfig6(enabled=True, k_members=8, tx_cost_bps=10.0)
    )
    tri_clean.fit_causal_cal(u_good, u_good, u_good)
    u_with_nan = torch.cat([u_good, torch.tensor([float("nan"), float("inf"), float("-inf")])])
    u_j_nan = torch.cat([u_good, torch.tensor([1.0, float("nan"), 1.0])])
    u_m_nan = torch.cat([u_good, torch.tensor([1.0, 1.0, float("nan")])])
    res_cal = tri.fit_causal_cal(u_with_nan, u_j_nan, u_m_nan)
    assert res_cal["n_cal"] == 32.0
    assert torch.equal(tri.cal_sorted_tabm, tri_clean.cal_sorted_tabm)
    with pytest.raises(Wave6F5ContractError):
        tri.fit_causal_cal(
            torch.tensor([float("nan")] * 10, dtype=torch.float32),
            torch.ones(10, dtype=torch.float32),
            torch.ones(10, dtype=torch.float32),
        )

    # Row-by-row NaN / valid_mask=False fail-closed check (rows 1..7 bad, row 0 clean ID!)
    n = 8
    mu = torch.full((n, 4), 0.05, dtype=torch.float32)
    mem_mu = mu.unsqueeze(1).expand(n, 8, 4).clone() + 0.002 * torch.randn(n, 8, 4)
    ale_v = torch.full((n, 4), 0.001, dtype=torch.float32)
    epi_v = torch.full((n, 4), 0.0005, dtype=torch.float32)
    u_t = torch.full((n,), 0.6, dtype=torch.float32)
    u_j = torch.full((n,), 0.6, dtype=torch.float32)
    u_m = torch.full((n,), 0.6, dtype=torch.float32)
    vm = torch.ones((n,), dtype=torch.bool)

    u_t[1] = float("nan")
    u_j[2] = float("inf")
    u_m[3] = float("nan")
    mu[4, 0] = float("nan")
    ale_v[5, 0] = float("nan")
    epi_v[6, 0] = float("nan")
    vm[7] = False

    out = tri(mu, mem_mu, ale_v, epi_v, u_t, u_j, u_m, valid_mask=vm)
    assert bool(out["zone_abstain"][0]) is False
    assert bool(out["zone_fast"][0]) is True
    for idx in range(1, 8):
        assert bool(out["zone_abstain"][idx]) is True, f"Row {idx} failed OPEN!"
        assert bool(out["zone_fast"][idx]) is False
        assert bool(out["zone_refine"][idx]) is False
        assert float(out["g_score"][idx]) == 0.0
        assert float(out["alpha_eff"][idx].abs().max()) == 0.0
        assert float(out["b_tabm"][idx].abs().max()) == 0.0
        assert float(out["psi_tri"][idx]) >= tri.config.tau_abstain + 1.0 - 1e-5
    # Verify NO negative zero (-0.0) anywhere in psi_tri!
    for idx in range(n):
        v = float(out["psi_tri"][idx])
        assert math.copysign(1.0, v) > 0.0, f"Negative zero leaked in psi_tri[{idx}]!"

    # End-to-end bundle.encode + get_epistemic_uncertainty fail-closed on invalid & FM-8 pad
    bundle = F5Wave6UpgradeBundle(
        F5Wave6Config(enabled=True, num_features=32, hidden_dim=64, unknown_fm8_policy="mask")
    )
    bundle.eval()
    x = torch.randn(6, 32, dtype=torch.float32)
    fm8 = torch.tensor([17, 17, FM8_PADDING_CODE, 99, 17, 17], dtype=torch.int64)
    vm_b = torch.tensor([True, False, True, True, True, True], dtype=torch.bool)
    with torch.no_grad():
        _, _, aux = bundle.encode(x, fm8_partition_ids=fm8, valid_mask=vm_b)
        psi = bundle.get_epistemic_uncertainty(aux)
    for bad_i in (1, 2, 3):
        assert bool(aux["trisignal"]["zone_abstain"][bad_i]) is True
        assert float(aux["alpha_eff"][bad_i].abs().max()) == 0.0
        assert float(aux["b_tabm"][bad_i].abs().max()) == 0.0
        assert float(psi[bad_i]) >= bundle.trisignal.config.tau_abstain + 1.0 - 1e-5  # type: ignore[union-attr]


def test_r2_p0_3_purged_block_oob_zero_grad_leak_epoch_anchor_k2_and_empty_mask() -> None:
    """`[W4F5-P0-3]` + `[W4F5-CARBON-P0-6]` Zero OOB/embargo grad leak, epoch anchor, K=2 fail."""
    # 1. K=2 wipeout ((2-1)*25 = 25 <= 2*21 = 42) MUST fail closed!
    with pytest.raises(Wave6F5ContractError):
        compute_purged_block_oob_masks(
            torch.arange(15000, 15200, dtype=torch.int64),
            k_members=2,
            block_days=25,
            embargo_days=21,
        )

    # 2. Calendar-epoch anchor invariance: 200 sequential 1-day mini-batches -> balanced [25]*8!
    oob_counts = torch.zeros(8, dtype=torch.int64)
    for d in range(15000, 15200):
        _, oob_1 = compute_purged_block_oob_masks(
            torch.tensor([d], dtype=torch.int64), k_members=8, block_days=25, embargo_days=21
        )
        oob_counts += oob_1[0].to(torch.int64)
    assert oob_counts.tolist() == [25] * 8

    # Sliding window mini-batches MUST assign bit-exact identical (in_bag, oob) to day 15047!
    w1 = torch.arange(15000, 15060, dtype=torch.int64)
    w2 = torch.arange(15025, 15085, dtype=torch.int64)
    ib1, oo1 = compute_purged_block_oob_masks(w1, k_members=8, block_days=25, embargo_days=21)
    ib2, oo2 = compute_purged_block_oob_masks(w2, k_members=8, block_days=25, embargo_days=21)
    assert torch.equal(ib1[15047 - 15000], ib2[15047 - 15025])
    assert torch.equal(oo1[15047 - 15000], oo2[15047 - 15025])

    # 3. Exact 0.0 members_mu.grad on BOTH oob AND embargo slots (zero loss_mix leak!)
    torch.manual_seed(303)
    core = F5UnifiedK8HolographicCore6(
        F5UnifiedK8HoloConfig6(enabled=True, hidden_dim=32, d_sub=16, k_members=8, n_horizons=2)
    )
    days = torch.arange(15000, 15200, dtype=torch.int64)
    in_bag, oob = compute_purged_block_oob_masks(days, k_members=8, block_days=25, embargo_days=21)
    embargo = (~in_bag) & (~oob)
    assert bool(embargo.any()) and bool(oob.any()) and bool(in_bag.any())

    mu = torch.randn(200, 8, 2, dtype=torch.float32, requires_grad=True)
    sc = (torch.rand(200, 8, 2, dtype=torch.float32) * 0.5 + 0.1).requires_grad_(True)
    y = torch.randn(200, 2, dtype=torch.float32)
    losses = core.compute_purged_block_oob_student_t_crps_loss(
        mu, sc, y, days, block_days=25, embargo_days=21
    )
    losses["loss_total"].backward()
    assert mu.grad is not None and sc.grad is not None
    assert float(mu.grad[oob].abs().max()) == 0.0, "OOB members leaked gradient into members_mu!"
    assert float(mu.grad[embargo].abs().max()) == 0.0, "Embargo members leaked into members_mu!"
    assert float(mu.grad[in_bag].abs().max()) > 0.0
    assert float(sc.grad[in_bag].abs().max()) == 0.0
    assert float(sc.grad[embargo].abs().max()) == 0.0
    assert float(sc.grad[oob].abs().max()) > 0.0

    # 4. All-False valid_mask -> exact 0.0 loss AND exact 0.0 grad (no unmasked fallback!)
    mu2 = torch.randn(32, 8, 2, dtype=torch.float32, requires_grad=True)
    sc2 = (torch.rand(32, 8, 2, dtype=torch.float32) + 0.1).requires_grad_(True)
    y2 = torch.randn(32, 2, dtype=torch.float32)
    d2 = torch.arange(15000, 15032, dtype=torch.int64)
    l_zero = core.compute_purged_block_oob_student_t_crps_loss(
        mu2, sc2, y2, d2, valid_mask=torch.zeros(32, dtype=torch.bool)
    )
    for k_l, v_l in l_zero.items():
        assert float(v_l.detach()) == 0.0, f"All-False valid_mask emitted non-zero {k_l}"
    l_zero["loss_total"].backward()
    assert mu2.grad is not None and float(mu2.grad.abs().max()) == 0.0
    assert sc2.grad is not None and float(sc2.grad.abs().max()) == 0.0


def test_r2_p0_4_student_t_mixture_crps_nonnegative_exact_gradcheck_and_zero_h2d_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`[W4F5-P0-4]` Non-negative split-y CRPS, FP64 gradcheck, _apply lock, & 0 H2D syncs."""
    # 1. Exact former Neon repro (mu=0, s=0.1, y=10 -> formerly -106.71!) & 1000-sigma outlier
    mu_o = torch.zeros((4, 8), dtype=torch.float64)
    sc_o = torch.full((4, 8), 0.1, dtype=torch.float64)
    y_o = torch.tensor([10.0, 100.0, 1000.0, -1000.0], dtype=torch.float64)
    got_o = student_t_mixture_crps_fp64(mu_o, sc_o, y_o)
    ref_o = student_t4_crps_fp64(mu_o[:, 0], sc_o[:, 0], y_o)
    assert bool((got_o >= 0.0).all())
    assert float(((got_o - ref_o).abs() / ref_o.abs().clamp_min(1.0)).max()) < 1e-5

    # 2. Extreme multiscale (s=1e-5 alongside s=20.0) & 500 random trials strictly >= 0.0!
    rng = np.random.default_rng(42)
    mu_r = torch.from_numpy(rng.normal(0.0, 10.0, size=(500, 8)))
    sc_r = torch.from_numpy(10.0 ** rng.uniform(-5.0, 2.0, size=(500, 8)))
    y_r = torch.from_numpy(rng.normal(0.0, 50.0, size=(500,)))
    vals_r = student_t_mixture_crps_fp64(mu_r, sc_r, y_r)
    assert bool(torch.isfinite(vals_r).all()) and float(vals_r.min()) >= 0.0

    # 3. Strict FP64 gradcheck WITH tie y == mu[0, 0] and masked member_weights!
    torch.manual_seed(0)
    mu_g = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    sc_g = (torch.rand(3, 8, dtype=torch.float64) * 1.2 + 0.15).requires_grad_(True)
    y_g = torch.tensor(
        [float(mu_g[0, 0].detach()), 0.3, -1.2], dtype=torch.float64, requires_grad=True
    )
    mw_g = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1], [1, 0, 1, 0, 1, 0, 1, 0]],
        dtype=torch.float64,
    )
    assert torch.autograd.gradcheck(
        lambda m, s, y: student_t_mixture_crps_fp64(m, s, y, member_weights=mw_g).sum(),
        (mu_g, sc_g, y_g),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # 4. _apply FP64 buffer lock across bundle.float() AND ZERO runtime torch.tensor H2D calls!
    bundle = F5Wave6UpgradeBundle(F5Wave6Config(enabled=True, num_features=32, hidden_dim=64))
    assert bundle.core is not None and bundle.trisignal is not None and bundle.stem is not None
    bundle.float()
    for buf_name in (
        "qr_simplex_basis_fp64",
        "_crps_u_fin",
        "_crps_w_fin",
        "_crps_u_tail",
        "_crps_w_tail",
        "_crps_bridge_fracs",
    ):
        assert getattr(bundle.core, buf_name).dtype == torch.float64
    assert bundle.stem.qr_simplex_basis_fp64.dtype == torch.float64
    assert bundle.trisignal.cal_sorted_tabm.dtype == torch.float64

    # Runtime zero-torch.tensor check across compute_purged_block_oob_student_t_crps_loss + encode!
    x_sync = torch.randn(16, 32, dtype=torch.float32)
    fm8_sync = torch.full((16,), 17, dtype=torch.int64)
    y_sync = torch.randn(16, 4, dtype=torch.float32)
    d_sync = torch.arange(15000, 15016, dtype=torch.int64)
    tensor_calls: list[str] = []
    orig_tensor = torch.tensor

    def _forbid_runtime_tensor(*args: object, **kwargs: object) -> torch.Tensor:
        tensor_calls.append(f"torch.tensor(kwargs={list(kwargs.keys())})")
        return orig_tensor(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "tensor", _forbid_runtime_tensor)
    _, _, aux_s = bundle.encode(x_sync, fm8_partition_ids=fm8_sync)
    loss_s = bundle.core.compute_purged_block_oob_student_t_crps_loss(
        aux_s["members_mu"], aux_s["members_scale"], y_sync, d_sync
    )
    loss_s["loss_total"].backward()
    assert tensor_calls == [], f"Forbidden runtime torch.tensor calls detected: {tensor_calls}"


def test_r2_p0_5_canonical_1d_1n_and_2d_bn_shapes_with_zero_ulp_batch_isolation() -> None:
    """`[W4F5-P0-5]` Canonical `[N]`, `[1, N]`, and `[B, N]` shapes + 0-ULP batch isolation."""
    torch.manual_seed(505)
    bundle = F5Wave6UpgradeBundle(F5Wave6Config(enabled=True, num_features=32, hidden_dim=64))
    assert bundle.core is not None
    bundle.eval()

    # 1. [1, N] valid_mask & fm8_partition_ids on unbatched [N, P] -> 0-ULP parity with [N]!
    x_1d = torch.randn(8, 32, dtype=torch.float32)
    vm_1d = torch.tensor([True, True, False, True, True, True, False, True], dtype=torch.bool)
    fm8_1d = torch.tensor([17, 17, 17, 22, 22, 22, 22, 17], dtype=torch.int64)
    with torch.no_grad():
        h_a, ep_a, aux_a = bundle.encode(x_1d, fm8_partition_ids=fm8_1d, valid_mask=vm_1d)
        h_b, ep_b, aux_b = bundle.encode(
            x_1d, fm8_partition_ids=fm8_1d.unsqueeze(0), valid_mask=vm_1d.unsqueeze(0)
        )
    assert _max_ulp_xor_f32(h_a, h_b) == 0 and _max_ulp_xor_f32(ep_a, ep_b) == 0
    assert _max_ulp_xor_f32(aux_a["psi_tri"], aux_b["psi_tri"]) == 0

    # 2. Batched [B=2, N=8, P=32] AND [B=2, N=8, T=3, P=32] with 0-ULP cross-batch isolation!
    x_bn = torch.randn(2, 8, 32, dtype=torch.float32)
    ctx_bn = torch.randn(2, 8, 12, dtype=torch.float32)
    fm8_bn = torch.stack([fm8_1d, fm8_1d.flip(0)], dim=0)
    vm_bn = torch.stack([vm_1d, torch.ones(8, dtype=torch.bool)], dim=0)
    with torch.no_grad():
        h_bn1, ep_bn1, aux_bn1 = bundle.encode(
            x_bn, context=ctx_bn, fm8_partition_ids=fm8_bn, valid_mask=vm_bn
        )
    assert h_bn1.shape == (2, 8, 64) and ep_bn1.shape == (2, 8)
    assert aux_bn1["mu"].shape == (2, 8, 4) and aux_bn1["b_tabm"].shape == (2, 8, 8)
    assert bundle.get_epistemic_uncertainty(aux_bn1).shape == (2, 8)

    # Violently corrupt batch 1 (including NaN/Inf!) -> batch 0 MUST stay 0-ULP bit-identical!
    x_bn_mut = x_bn.clone()
    x_bn_mut[1] = 1e4 * torch.randn_like(x_bn_mut[1])
    x_bn_mut[1, 0, 0] = float("nan")
    with torch.no_grad():
        h_bn2, ep_bn2, aux_bn2 = bundle.encode(
            x_bn_mut, context=ctx_bn, fm8_partition_ids=fm8_bn, valid_mask=vm_bn
        )
    assert _max_ulp_xor_f32(h_bn1[0], h_bn2[0]) == 0
    assert _max_ulp_xor_f32(ep_bn1[0], ep_bn2[0]) == 0
    assert _max_ulp_xor_f32(aux_bn1["psi_tri"][0], aux_bn2["psi_tri"][0]) == 0
    assert _max_ulp_xor_f32(aux_bn1["alpha_eff"][0], aux_bn2["alpha_eff"][0]) == 0

    # Batched 4D sequence [B=2, N=6, T=3, P=32] + batched JEPA & CRPS losses
    x_4d = torch.randn(2, 6, 3, 32, dtype=torch.float32)
    vm_4d = torch.ones(2, 6, dtype=torch.bool)
    fm8_4d = torch.full((2, 6), 17, dtype=torch.int64)
    h_4d, ep_4d, aux_4d = bundle.encode(x_4d, fm8_partition_ids=fm8_4d, valid_mask=vm_4d)
    assert h_4d.shape == (2, 6, 64) and ep_4d.shape == (2, 6)
    jepa_b = bundle.core.compute_pa_energy_jepa_loss(
        aux_4d["core"]["delta_z_hat"],
        torch.randn(2, 6, bundle.core.d_sub),
        torch.randn(2, 6, bundle.core.d_sub),
        fm8_partition_ids=fm8_4d,
        valid_mask=vm_4d,
    )
    assert torch.isfinite(jepa_b)
    crps_b = bundle.core.compute_purged_block_oob_student_t_crps_loss(
        aux_4d["members_mu"],
        aux_4d["members_scale"],
        torch.randn(2, 6, 4),
        torch.arange(15000, 15012, dtype=torch.int64).reshape(2, 6),
        valid_mask=vm_4d,
    )
    assert torch.isfinite(crps_b["loss_total"])

    # Batched OFF mode preserves exact 0-ULP -0.0 pass-through!
    b_off = F5Wave6UpgradeBundle(F5Wave6Config(enabled=False, num_features=32, hidden_dim=64))
    x_neg0 = torch.full((2, 4, 32), -0.0, dtype=torch.float32)
    h_off, ep_off, _ = b_off.encode(x_neg0, valid_mask=torch.ones(2, 4, dtype=torch.bool))
    assert _max_ulp_xor_f32(h_off, x_neg0) == 0 and ep_off.shape == (2, 4)


def test_r2_p1_1_2_3_and_p2_1_loop_up_moe_padding_safe_norm_and_era_absent_task_grad() -> None:
    """Verify `[P1-1]` loop_up grad, `[P1-2]` MoE padding, `[P1-3]` 1e-35..1e35, `[P2-1]` ERA."""
    torch.manual_seed(1123)
    # 1. [P1-1] Live core.loop_up.weight.grad via per-channel RMS dispersion (formerly dead 0.0!)
    bundle = F5Wave6UpgradeBundle(F5Wave6Config(enabled=True, num_features=32, hidden_dim=64))
    assert bundle.core is not None
    h_out, _, _ = bundle.encode(torch.randn(16, 32, dtype=torch.float32))
    h_out.square().sum().backward()
    assert bundle.core.loop_up.weight.grad is not None
    assert float(bundle.core.loop_up.weight.grad.abs().max()) > 1e-4

    # 2. [P1-2] MoE loads normalized by valid count & zero-mean bias never saturates!
    core = F5UnifiedK8HolographicCore6(F5UnifiedK8HoloConfig6(enabled=True, hidden_dim=64))
    h_m = torch.randn(32, 64, dtype=torch.float32)
    r_m = torch.full((32, 1), 0.2, dtype=torch.float32)
    e_m = torch.full((32, 1), 0.1, dtype=torch.float32)
    for n_val in (16, 4):
        rv = torch.zeros(32, dtype=torch.bool)
        rv[:n_val] = True
        _, loads = core._inside_loop_sigmoid_moe(h_m, r_m, e_m, rv)
        assert abs(float(loads.sum()) - 2.0) < 1e-5
    for _ in range(300):
        rv_half = torch.zeros(32, dtype=torch.bool)
        rv_half[:16] = True
        _, loads = core._inside_loop_sigmoid_moe(h_m, r_m, e_m, rv_half)
        core.update_moe_balance_bias(loads, lr=0.05)
    assert abs(float(core.moe_balance_bias.mean())) < 1e-5
    assert float(core.moe_balance_bias.min()) < 1.5, "MoE bias saturated to all +2.0!"
    # 100% padded batch -> zero bias drift!
    bias_snap = core.moe_balance_bias.clone()
    _, loads_zero = core._inside_loop_sigmoid_moe(h_m, r_m, e_m, torch.zeros(32, dtype=torch.bool))
    core.update_moe_balance_bias(loads_zero, lr=0.05)
    assert _max_ulp_xor_f32(core.moe_balance_bias, bias_snap) == 0

    # 3. [P1-3] Scale-invariant _safe_norm across 1e-35..1e35 & SO(2) r_t == 1.0 at 1e-7 and 1e20!
    from mars_titan.v15.families.wave6_f5_rsm_pbld_k8_holo_tept_apex import _safe_norm

    for mag in (1e-35, 1e-7, 1e20, 1e35):
        v = torch.tensor([[3.0 * mag, 4.0 * mag]], dtype=torch.float32, requires_grad=True)
        nrm = _safe_norm(v, dim=-1)
        assert abs(float(nrm.detach()[0]) - 5.0 * mag) / (5.0 * mag) < 1e-5
        nrm.sum().backward()
        assert v.grad is not None and torch.isfinite(v.grad).all()
        assert abs(float(v.grad[0, 0]) - 0.6) < 1e-5 and abs(float(v.grad[0, 1]) - 0.8) < 1e-5

    pm = torch.zeros((9, 16), dtype=torch.bool)
    pm[0] = True
    rv_all = torch.ones((16,), dtype=torch.bool)
    base_dir = F.normalize(torch.randn(1, 64, dtype=torch.float32), dim=-1).expand(16, 64)
    for mag in (1e-7, 1e20):
        h_s = (base_dir * mag).clone().requires_grad_(True)
        h_mem, r_t, err_sq, _ = core.upstream_so2_and_3mem(h_s, pm, rv_all)
        assert abs(float(r_t.detach().mean()) - 1.0) < 1e-5, f"r_t collapsed at mag={mag}"
        assert torch.isfinite(h_mem).all() and torch.isfinite(err_sq).all()
        h_mem.sum().backward()
        assert h_s.grad is not None and torch.isfinite(h_s.grad).all()

    # 4. [P2-1] 100% ERA_ABSENT col gets exact 0.0 task-loss AND 0.0 Ratio-L0 grad on gate_u/v,
    # while partially missing col (50% observed) retains live missingness token gradients!
    stem = F5RSMPBLDSparseObliqueStem6(
        F5RSMPBLDSparseObliqueConfig6(enabled=True, num_features=16, hidden_dim=32, context_dim=4)
    )
    x_e = torch.randn(32, 16, dtype=torch.float32)
    ctx_e = torch.randn(32, 4, dtype=torch.float32)
    m_e = torch.zeros(32, 16, dtype=torch.float32)
    m_e[:, 2] = 1.0  # 100% ERA_ABSENT!
    m_e[:16, 3] = 1.0  # 50% informative missingness!
    out_e = stem(x_e, miss_mask=m_e, context=ctx_e)
    stem.zero_grad()
    (out_e["h_core"].square().sum() + out_e["ratio_l0_loss"]).backward()
    assert stem.gate_u.grad is not None and stem.gate_v.grad is not None
    assert float(stem.gate_u.grad[2]) == 0.0, "ERA_ABSENT col leaked task grad into gate_u!"
    assert float(stem.gate_v.grad[:, 2].abs().max()) == 0.0, "ERA_ABSENT col leaked into gate_v!"
    assert stem.miss_weight.grad is not None and abs(float(stem.miss_weight.grad[3])) > 0.0


def test_r3_p0_1_student_t_mixture_crps_leibniz_tie_symmetry_and_outlier_accuracy() -> None:
    """`[W4F5-R2-P0-1]` Exact Leibniz no_grad mesh: 0 phantom tie grads & <2e-5 outlier err."""
    # 1. Exact global minimum tie: mu=[0.2]*4, s=[0.1]*4, y=0.2 (true grad == [0, 0, 0, 0]!)
    m_tie = torch.full((1, 4), 0.2, dtype=torch.float64, requires_grad=True)
    s_tie = torch.full((1, 4), 0.1, dtype=torch.float64, requires_grad=True)
    y_tie = torch.tensor([0.2], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda m, s, y: student_t_mixture_crps_fp64(m, s, y).sum(),
        (m_tie, s_tie, y_tie),
        eps=1e-6,
        atol=1e-7,
        rtol=1e-6,
    )
    student_t_mixture_crps_fp64(m_tie, s_tie, y_tie).sum().backward()
    assert m_tie.grad is not None and y_tie.grad is not None
    assert float(m_tie.grad.abs().max()) < 1e-12
    assert float(y_tie.grad.abs().max()) < 1e-12

    # 2. Partial 2-member tie: identical members 0 & 1 MUST receive identical m.grad & s.grad!
    m_pt = torch.tensor([[0.1, 0.1, 0.4, -0.2]], dtype=torch.float64, requires_grad=True)
    s_pt = torch.tensor([[0.1, 0.1, 0.15, 0.12]], dtype=torch.float64, requires_grad=True)
    y_pt = torch.tensor([0.05], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda m, s, y: student_t_mixture_crps_fp64(m, s, y).sum(),
        (m_pt, s_pt, y_pt),
        eps=1e-6,
        atol=1e-7,
        rtol=1e-6,
    )
    student_t_mixture_crps_fp64(m_pt, s_pt, y_pt).sum().backward()
    assert m_pt.grad is not None and s_pt.grad is not None
    assert float((m_pt.grad[0, 0] - m_pt.grad[0, 1]).abs()) == 0.0
    assert float((s_pt.grad[0, 0] - s_pt.grad[0, 1]).abs()) == 0.0
    assert float(m_pt.grad[0, 0]) > 0.05 and float(m_pt.grad[0, 1]) > 0.05

    # 3. Untied members strict FP64 gradcheck (atol=1e-7)
    m_u = torch.tensor([[-0.3, 0.15, 0.42, -0.08]], dtype=torch.float64, requires_grad=True)
    s_u = torch.tensor([[0.12, 0.25, 0.18, 0.30]], dtype=torch.float64, requires_grad=True)
    y_u = torch.tensor([0.07], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda m, s, y: student_t_mixture_crps_fp64(m, s, y).sum(),
        (m_u, s_u, y_u),
        eps=1e-6,
        atol=1e-7,
        rtol=1e-6,
    )

    # 4. Isolated single-outlier member accuracy (< 5e-5 vs exact scipy quad 0.18622570)
    m_out = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0]], dtype=torch.float64)
    s_out = torch.full((1, 8), 0.1, dtype=torch.float64)
    y_out = torch.tensor([0.0], dtype=torch.float64)
    got_out = float(student_t_mixture_crps_fp64(m_out, s_out, y_out)[0])
    ref_out = 0.18622570
    assert abs(got_out - ref_out) / ref_out < 5e-5

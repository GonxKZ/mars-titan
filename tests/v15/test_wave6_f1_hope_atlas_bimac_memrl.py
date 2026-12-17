"""Comprehensive Permanent Verification Suite for Wave 6 Standalone Family `F1` (`[W4-F1-R2]`).

Covers all 18 foundational mathematical/scale tests PLUS dedicated permanent R2 regressions
killing all 14/14 hostile audit defects from `#2072` (Neon XHigh) and `#2081` (Carbon High).
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import pytest
import torch
import torch.nn.functional as F

from mars_titan.v15.families import wave6_f1_hope_atlas_bimac_memrl as w6f1

_PROD_PATH = pathlib.Path(inspect.getfile(w6f1))


def _make_fm8_codes(n_rows: int, *, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(w6f1.FM8_LEGAL_CODES), (n_rows,), generator=g)
    table = torch.tensor(w6f1.FM8_LEGAL_CODES, dtype=torch.int64)
    return table[idx]


# ---------------------------------------------------------------------------
# 1. Static AST Hygiene, `#419` Standalone & `#1934` Strict FP32/FP64 Seals
# ---------------------------------------------------------------------------


def test_static_ast_zero_bare_asserts_syncs_atomics_cusolver_and_low_precision() -> None:
    src = _PROD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Bare assert found in prod module at lines {bare_asserts}"

    banned_tokens = (
        "torch.float16",
        "torch.bfloat16",
        "float8",
        ".half(",
        ".bfloat16(",
        "scatter_add_",
        "index_add_",
        "allow_tf32",
        "linalg.solve",
        "linalg.inv",
        "linalg.eigh",
        "linalg.svd",
        "solve_ex",
        ".item(",
        ".tolist(",
        "torch.tensor(",
    )
    for tok in banned_tokens:
        assert tok not in src, f"Banned token {tok!r} found in production module"


def test_standalone_f1_419_and_strict_fp32_1934_guards() -> None:
    for bad_fam in ("F2", "F3", "F4", "F5", "ALL", ""):
        with pytest.raises(w6f1.StandaloneF1ViolationError):
            w6f1.F1HopeAtlasConfig6(family=bad_fam)
        with pytest.raises(w6f1.StandaloneF1ViolationError):
            w6f1.F1CausalBiMACConfig6(family=bad_fam)
        with pytest.raises(w6f1.StandaloneF1ViolationError):
            w6f1.F1TitansMemRLConfig6(family=bad_fam)
        with pytest.raises(w6f1.StandaloneF1ViolationError):
            w6f1.F1Wave6BundleConfig(family=bad_fam)

    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(d_model=64, u_max=128, enabled=True)
    )
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(w6f1.StrictFP32ViolationError):
            bundle.encode(torch.randn(8, 64, dtype=bad_dt))
        with pytest.raises(w6f1.StrictFP32ViolationError):
            w6f1.F1Wave6UpgradeBundle(w6f1.F1Wave6BundleConfig(d_model=64), dtype=bad_dt)

    torch.manual_seed(11)
    x = torch.randn(12, 64, dtype=torch.float32)
    st = bundle.init_memory_state()
    fm8 = _make_fm8_codes(12)
    with torch.no_grad():
        h_ref, ep_ref, _ = bundle.encode(x, state=st, fm8_codes=fm8, cur_day=10)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            h_ac, ep_ac, _ = bundle.encode(x, state=st, fm8_codes=fm8, cur_day=10)
    assert h_ac.dtype == torch.float32
    assert ep_ac.dtype == torch.float32
    assert torch.equal(h_ref.view(torch.int32), h_ac.view(torch.int32))
    assert torch.equal(ep_ref.view(torch.int32), ep_ac.view(torch.int32))


# ---------------------------------------------------------------------------
# 2. Exact `0-ULP` `-0.0`-Preserving OFF-Toggle Parity
# ---------------------------------------------------------------------------


def test_zero_ulp_off_toggle_preserves_negative_zero_signbits() -> None:
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(d_model=64, u_max=128, enabled=False)
    )
    assert bundle.enabled is False

    x = torch.randn(10, 64, dtype=torch.float32)
    x[0, 0] = -0.0
    x[3, 17] = -0.0
    x[9, 63] = +0.0
    st = bundle.init_memory_state()

    h_out, ep_out, aux = bundle.encode(x, state=st)
    assert aux == {}
    assert torch.equal(h_out.view(torch.int32), x.view(torch.int32))
    assert torch.equal(ep_out, torch.zeros(10, dtype=torch.float32))

    ep_direct = bundle.get_epistemic_uncertainty(x, state=st)
    assert torch.equal(ep_direct, torch.zeros(10, dtype=torch.float32))

    st_next, stats = bundle.step_matured(x, x, st, mat_day=10, cur_day=11)
    assert st_next is st
    assert float(stats["max_contraction_norm"]) == 0.0

    z_tgt = torch.randn(10, 4, 64, dtype=torch.float32)
    j_out = bundle.compute_jepa_loss(x, z_tgt, {})
    assert float(j_out["loss_total"]) == 0.0

    obs_w = torch.randn(3, 8, 32, dtype=torch.float32)
    mem_w = torch.randn(3, 8, w6f1.MEMRL_HIPPOCAMPAL_FEATURE_DIM, dtype=torch.float32)
    rl_out = bundle.encode_rl_belief(obs_w, mem_w)
    assert torch.equal(rl_out["belief"], torch.tanh(obs_w[:, -1, :]))


# ---------------------------------------------------------------------------
# 3. `HOPE-ATLAS-Idio`: FM-8 Isolation, Student-t Redescending, Polar Express
# ---------------------------------------------------------------------------


def test_l2_sys_zero_ulp_fm8_isolation_and_lyapunov_contraction() -> None:
    torch.manual_seed(101)
    cfg = w6f1.F1HopeAtlasConfig6(d_model=64, sys_num_heads=4, sys_head_dim=16, u_max=128)
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)

    n = 24
    x_base = torch.randn(n, 64, dtype=torch.float32)
    v_base = torch.randn(n, 64, dtype=torch.float32)
    fm8 = torch.tensor([17] * 8 + [18] * 8 + [52] * 8, dtype=torch.int64)
    uids = torch.arange(n, dtype=torch.int64)

    x_pert = x_base.clone()
    v_pert = v_base.clone()
    x_pert[8:16] = x_pert[8:16] * 50.0 + 13.0
    v_pert[8:16] = -v_pert[8:16] * 100.0
    x_pert[16:20] = float("nan")
    v_pert[20:24] = float("inf")

    st_a = mem.init_state()
    st_b = mem.init_state()
    for step in range(6):
        st_a, stats_a = mem.step_matured(
            x_base,
            v_base,
            st_a,
            mat_day=100 + step,
            cur_day=101 + step,
            asset_uid=uids,
            fm8_codes=fm8,
        )
        st_b, _ = mem.step_matured(
            x_pert,
            v_pert,
            st_b,
            mat_day=100 + step,
            cur_day=101 + step,
            asset_uid=uids,
            fm8_codes=fm8,
        )
        assert float(stats_a["max_contraction_norm"]) < 1.0

    p17 = w6f1.FM8_LEGAL_CODES.index(17)
    assert torch.equal(st_a.l2_sys_m[p17], st_b.l2_sys_m[p17])
    assert torch.equal(st_a.omega_g_ring[:, p17], st_b.omega_g_ring[:, p17])
    assert torch.equal(st_a.omega_c_ring[:, p17], st_b.omega_c_ring[:, p17])
    assert torch.equal(st_a.omega_geff_ring[:, p17], st_b.omega_geff_ring[:, p17])
    assert torch.equal(st_a.omega_ptr[p17], st_b.omega_ptr[p17])

    with torch.no_grad():
        ro_a = mem.read(x_base[:8], st_a, asset_uid=uids[:8], fm8_codes=fm8[:8], cur_day=120)
        ro_b = mem.read(x_base[:8], st_b, asset_uid=uids[:8], fm8_codes=fm8[:8], cur_day=120)
    assert torch.equal(ro_a["m_sys"], ro_b["m_sys"])

    p53 = w6f1.FM8_LEGAL_CODES.index(53)
    assert float(st_a.l2_sys_m[p53].abs().max()) == 0.0
    assert int(st_a.omega_ptr[p53]) == 0


def test_l2_sys_redescending_student_t_cures_flash_crash_overwrite() -> None:
    torch.manual_seed(202)
    cfg = w6f1.F1HopeAtlasConfig6(d_model=64, sys_num_heads=4, sys_head_dim=16, u_max=64)
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)

    x = torch.randn(16, 64, dtype=torch.float32)
    fm8 = torch.full((16,), 17, dtype=torch.int64)
    uids = torch.arange(16, dtype=torch.int64)

    v_mod = torch.randn(16, 64, dtype=torch.float32) * 1.5
    v_crash = v_mod * 15000.0
    v_micro = v_mod * 1.0e-6

    st_init = mem.init_state()
    st_mod, stats_mod = mem.step_matured(
        x, v_mod, st_init, mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8
    )
    st_crash, stats_crash = mem.step_matured(
        x, v_crash, st_init, mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8
    )
    st_micro, _ = mem.step_matured(
        x, v_micro, st_init, mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8
    )

    p17 = w6f1.FM8_LEGAL_CODES.index(17)
    dm_mod = float(st_mod.l2_sys_m[p17].norm())
    dm_crash = float(st_crash.l2_sys_m[p17].norm())
    dm_micro = float(st_micro.l2_sys_m[p17].norm())
    assert dm_mod > 1e-2
    assert dm_crash < 1e-4 * dm_mod, f"Cold l2_sys_m crash {dm_crash} not < 1e-4 * {dm_mod}"
    assert dm_micro < 1e-4 * dm_mod, f"Cold l2_sys_m micro {dm_micro} not < 1e-4 * {dm_mod}"
    assert float(stats_crash["mean_snr_gate"]) < 1e-4
    assert float(stats_mod["mean_snr_gate"]) > 0.1


def test_polar_express_batched_strict_fp32_orthogonalization() -> None:
    from mars_titan.v15.families.wave3f_f4_f5_baremetal_speedups import (
        _polar_express_batched_strict_fp32 as ref_pe5,
    )

    torch.manual_seed(303)
    base_q = torch.linalg.qr(torch.randn(4, 16, 16, dtype=torch.float32))[0]
    scales = torch.linspace(0.5, 2.0, 16, dtype=torch.float32)
    g_well = base_q * scales[None, None, :]
    u_well = w6f1.polar_express_batched_strict_fp32(g_well, steps=5)
    assert u_well.dtype == torch.float32
    assert torch.isfinite(u_well).all()
    gram_w = torch.bmm(u_well, u_well.transpose(-2, -1))
    eye_w = torch.eye(16, dtype=torch.float32).unsqueeze(0).expand(4, -1, -1)
    assert float((gram_w - eye_w).abs().amax()) < 0.05

    g = torch.randn(6, 16, 16, dtype=torch.float32)
    g[5].zero_()
    u = w6f1.polar_express_batched_strict_fp32(g, steps=5)
    u_ref = ref_pe5(g, steps=5, use_polar_express=True)
    assert torch.equal(u, u_ref)
    assert float(u[5].abs().max()) == 0.0
    sv_in = torch.linalg.svdvals(g[:5])
    sv_out = torch.linalg.svdvals(u[:5])
    assert float(sv_out.max()) <= 1.05
    cond_in = float((sv_in.max(dim=-1).values / sv_in.min(dim=-1).values).mean())
    cond_out = float((sv_out.max(dim=-1).values / sv_out.min(dim=-1).values).mean())
    assert cond_out < 0.25 * cond_in


# ---------------------------------------------------------------------------
# 4. Canonical `asset_uid`-Keyed `L2-Idio`: >0.90 Recall & Permutation Invariance
# ---------------------------------------------------------------------------


def test_l2_idio_subspace_recall_above_090_and_zero_ci_scrambling() -> None:
    torch.manual_seed(404)
    d_m, d_s = 64, 32
    cfg = w6f1.F1HopeAtlasConfig6(
        d_model=d_m,
        sys_num_heads=4,
        sys_head_dim=16,
        u_max=256,
        idio_rank=4,
        idio_subspace_dim=d_s,
        idio_beta=8.0,
        idio_decay=0.0,
    )
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)
    with torch.no_grad():
        q_orth = torch.linalg.qr(torch.randn(d_m, d_s))[0]
        mem.idio_q_down.weight.copy_(q_orth.T)
        mem.idio_k_down.weight.copy_(q_orth.T)
        v_orth = torch.linalg.qr(torch.randn(d_m, d_s))[0]
        mem.idio_v_down.weight.copy_(v_orth.T)
        mem.idio_up.weight.copy_(v_orth)
        mem.idio_gamma.fill_(1.0)

    n_assets = 64
    uids = torch.arange(10, 10 + n_assets, dtype=torch.int64)
    fm8 = _make_fm8_codes(n_assets, seed=19)
    st = mem.init_state()

    stored_x = []
    stored_v_sub = []
    for slot_k in range(4):
        key_sub = torch.zeros(n_assets, d_s)
        key_sub[:, slot_k * 8 : (slot_k + 1) * 8] = torch.randn(n_assets, 8)
        key_sub = F.normalize(key_sub, dim=-1)
        x_k = key_sub @ q_orth.T
        val_sub = F.normalize(torch.randn(n_assets, d_s), dim=-1)
        v_k = val_sub @ v_orth.T
        stored_x.append(x_k)
        stored_v_sub.append(val_sub)
        st, _ = mem.step_matured(
            x_k, v_k, st, mat_day=50 + slot_k, cur_day=51 + slot_k, asset_uid=uids, fm8_codes=fm8
        )

    cos_vals = []
    for slot_k in range(4):
        with torch.no_grad():
            ro = mem.read(stored_x[slot_k], st, asset_uid=uids, fm8_codes=fm8, cur_day=70)
            rec_sub = ro["m_idio"] @ v_orth
            cos_k = F.cosine_similarity(rec_sub, stored_v_sub[slot_k], dim=-1)
            cos_vals.append(float(cos_k.mean()))
    mean_subspace_cos = sum(cos_vals) / len(cos_vals)
    assert mean_subspace_cos > 0.90, (
        f"L2-Idio subspace recall must exceed 0.90 (0 c_i), got {mean_subspace_cos:.4f}"
    )


def test_l2_idio_asset_uid_permutation_and_padded_sentinel_invariance() -> None:
    torch.manual_seed(505)
    cfg = w6f1.F1HopeAtlasConfig6(d_model=64, sys_num_heads=4, sys_head_dim=16, u_max=128)
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)

    n_valid = 20
    n_pad = 6
    n_tot = n_valid + n_pad
    x = torch.randn(n_tot, 64, dtype=torch.float32)
    v = torch.randn(n_tot, 64, dtype=torch.float32)
    uids = torch.cat(
        [
            torch.tensor(
                [0, 5, 11, 17, 23, 31, 42, 55, 63, 71, 77, 83, 89, 95, 101, 108, 112, 119, 121, 127]
            ),
            torch.tensor([0, 0, -1, 999, 5, 11]),
        ]
    )
    vm = torch.tensor([True] * n_valid + [False] * n_pad, dtype=torch.bool)
    fm8 = _make_fm8_codes(n_tot, seed=29)

    perm = torch.randperm(n_tot)
    inv_perm = torch.argsort(perm)

    st1 = mem.init_state()
    st2 = mem.init_state()
    st1, _ = mem.step_matured(
        x, v, st1, mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8, valid_mask=vm
    )
    st2, _ = mem.step_matured(
        x[perm],
        v[perm],
        st2,
        mat_day=10,
        cur_day=11,
        asset_uid=uids[perm],
        fm8_codes=fm8[perm],
        valid_mask=vm[perm],
    )

    # Exact `0-ULP` bit-for-bit equality across ALL canonical `asset_uid`s (incl. [63, 127])!
    assert torch.equal(st1.l2_idio_a, st2.l2_idio_a)
    assert torch.equal(st1.l2_idio_b, st2.l2_idio_b)
    assert torch.equal(st1.l2_idio_seen, st2.l2_idio_seen)
    assert torch.equal(st1.l2_sys_m, st2.l2_sys_m)
    assert bool(st1.l2_idio_seen[0]) is True
    assert bool(st1.l2_idio_seen[cfg.u_max]) is False

    with torch.no_grad():
        ro1 = mem.read(x, st1, asset_uid=uids, fm8_codes=fm8, valid_mask=vm, cur_day=11)
        ro2 = mem.read(
            x[perm],
            st2,
            asset_uid=uids[perm],
            fm8_codes=fm8[perm],
            valid_mask=vm[perm],
            cur_day=11,
        )
    assert torch.equal(ro1["m_idio"], ro2["m_idio"][inv_perm])


# ---------------------------------------------------------------------------
# 5. `L3-Crisis`: Immortal Top-16 Retention Across 25,000 Calm Bull Steps + Seal
# ---------------------------------------------------------------------------


def test_l3_crisis_25000_step_bull_retention_zero_crosstalk_and_temporal_seal() -> None:
    torch.manual_seed(606)
    d_m = 64
    cfg = w6f1.F1HopeAtlasConfig6(
        d_model=d_m,
        sys_num_heads=4,
        sys_head_dim=16,
        u_max=64,
        l3_slots=64,
        l3_protected_top_k=16,
        l3_beta=8.0,
        l3_surprise_threshold=1.5,
        l3_merge_cos=0.85,
    )
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)

    q_basis = torch.linalg.qr(torch.randn(d_m, 64, dtype=torch.float64))[0].T
    crisis_keys = q_basis[:16]
    crisis_vals = F.normalize(torch.randn(16, d_m, dtype=torch.float64), dim=-1)
    bull_keys = q_basis[16:]

    st = mem.init_state()
    fm8 = torch.tensor([17], dtype=torch.int64)
    uid = torch.tensor([0], dtype=torch.int64)

    for c_i in range(16):
        out_c = torch.tensor([-0.35 - 0.01 * c_i, -0.09, 3.2, 0.12], dtype=torch.float64)
        st, stats = mem.step_matured(
            crisis_keys[c_i : c_i + 1].to(torch.float32),
            crisis_vals[c_i : c_i + 1].to(torch.float32),
            st,
            mat_day=100 + c_i,
            cur_day=130 + c_i,
            asset_uid=uid,
            fm8_codes=fm8,
            l3_surprise_score=10.0 + float(c_i),
            l3_matured_outcome=out_c,
            l3_origin_day=70 + c_i,
        )
        assert bool(stats["l3_wrote"]) is True

    with pytest.raises(w6f1.Wave6F1TemporalSealError):
        mem.step_matured(
            crisis_keys[0:1].to(torch.float32),
            crisis_vals[0:1].to(torch.float32),
            st,
            mat_day=200,
            cur_day=200,
            asset_uid=uid,
            fm8_codes=fm8,
        )
    with pytest.raises(w6f1.Wave6F1TemporalSealError):
        mem.step_matured(
            crisis_keys[0:1].to(torch.float32),
            crisis_vals[0:1].to(torch.float32),
            st,
            mat_day=200,
            cur_day=210,
            asset_uid=uid,
            fm8_codes=fm8,
            l3_origin_day=195,
        )

    for step_b in range(120):
        bk = bull_keys[step_b % 48 : (step_b % 48) + 1].to(torch.float32)
        bv = torch.randn(1, d_m, dtype=torch.float32)
        st, _ = mem.step_matured(
            bk,
            bv,
            st,
            mat_day=500 + step_b,
            cur_day=501 + step_b,
            asset_uid=uid,
            fm8_codes=fm8,
            l3_surprise_score=2.0 + 0.01 * (step_b % 30),
        )

    l3_k_before_calm = st.l3_keys.clone()
    l3_v_before_calm = st.l3_vals.clone()
    bk_pool = bull_keys.to(torch.float32)
    low_t = torch.tensor(0.40, dtype=torch.float32)
    with torch.no_grad():
        for step_c in range(24880):
            bk_1d = bk_pool[step_c % 48]
            s_arg: float | torch.Tensor = low_t if step_c < 200 else 0.40
            st, wrote_c = mem.step_l3_crisis_only(
                bk_1d,
                bk_1d,
                st,
                mat_day=1000 + step_c,
                cur_day=1001 + step_c,
                surprise_score=s_arg,
            )
            assert bool(wrote_c) is False
        assert torch.equal(st.l3_keys, l3_k_before_calm)
        assert torch.equal(st.l3_vals, l3_v_before_calm)

        for c_i in range(16):
            q_c = (0.95 * crisis_keys[c_i] + 0.05 * bull_keys[0]).unsqueeze(0).to(torch.float32)
            ro = mem.read(q_c, st, asset_uid=uid, fm8_codes=fm8, cur_day=26000)
            cos_rec = float(
                F.cosine_similarity(
                    ro["r_l3"].to(torch.float64), crisis_vals[c_i : c_i + 1], dim=-1
                )
            )
            assert cos_rec >= 0.999, f"Crisis {c_i} retention failed: cos={cos_rec:.6f}"
            bull_mass = float(ro["l3_weights"][0, 16:].sum())
            assert bull_mass == 0.0, f"Expected 0.0 bull crosstalk, got {bull_mass}"
            if c_i == 0:
                assert abs(float(ro["l3_outcomes"][0, 0]) - (-0.35)) < 1e-5

        ro_early = mem.read(
            crisis_keys[0:1].to(torch.float32), st, asset_uid=uid, fm8_codes=fm8, cur_day=50
        )
        assert float(ro_early["r_l3"].abs().max()) == 0.0
        assert float(ro_early["l3_outcomes"].abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 6. `Causal-BiMAC`: `0.000000e+00` Future Jacobian Bleed, Sign-Safe Gate, JEPA
# ---------------------------------------------------------------------------


def test_causal_bimac_exact_zero_future_jacobian_bleed_and_sign_safe_fusion() -> None:
    torch.manual_seed(707)
    d_m = 32
    b_sz, l_seg = 2, 8
    cfg = w6f1.F1CausalBiMACConfig6(d_model=d_m, attn_heads=2, attn_head_dim=16, n_prefix_tokens=4)
    block = w6f1.F1CausalBiMACBlock6(cfg, dtype=torch.float64)

    seg = torch.randn(b_sz, l_seg, d_m, dtype=torch.float64, requires_grad=True)
    w_m = torch.randn(d_m, d_m, dtype=torch.float64) / (d_m**0.5)
    ret = torch.matmul(seg, w_m)
    dt_cal = torch.tensor([[1.0, 3.0, 1.0, 1.0, 4.0, 1.0, 2.0, 1.0]] * b_sz, dtype=torch.float64)
    dtau_vol = torch.tensor([[0.5, 2.0, 1.0, 0.8, 3.5, 1.2, 0.9, 1.0]] * b_sz, dtype=torch.float64)

    y = block(seg, ret, dt_cal=dt_cal, dtau_vol=dtau_vol)
    for tau in range(l_seg - 1):
        grad_s = torch.autograd.grad(y[:, tau, :].sum(), seg, retain_graph=True)[0]
        future_bleed = float(grad_s[:, tau + 1 :, :].abs().max())
        present_grad = float(grad_s[:, tau, :].abs().max())
        assert future_bleed == 0.0, f"Future Jacobian bleed at tau={tau}: {future_bleed}"
        assert present_grad > 0.0

    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=d_m,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=32,
            enabled=True,
        ),
        dtype=torch.float64,
    )
    st = bundle.init_memory_state()
    x3 = torch.randn(b_sz, l_seg, d_m, dtype=torch.float64, requires_grad=True)
    h3, _, _ = bundle.encode(x3, state=st, dt_cal=dt_cal, dtau_vol=dtau_vol, cur_day=10)
    grad_x3 = torch.autograd.grad(h3[:, 0, :].sum(), x3)[0]
    assert float(grad_x3[:, 1:, :].abs().max()) == 0.0

    with torch.no_grad():
        dt_cal_alt = torch.ones_like(dt_cal)
        y_alt = block(seg.detach(), ret.detach(), dt_cal=dt_cal_alt, dtau_vol=dtau_vol)
        assert float((y.detach() - y_alt).abs().max()) > 1e-4

        seg_shock = torch.randn(4, 6, d_m, dtype=torch.float64) * 50.0
        ret_neg = -seg_shock * 2.0
        y_shock = block(seg_shock, ret_neg)
        assert torch.isfinite(y_shock).all()
        max_delta = float((y_shock - seg_shock).abs().max())
        assert max_delta < 50.0, f"Expected bounded residual perturbation, got {max_delta}"
        large_mask = seg_shock.abs() > 25.0
        sign_preserved = float(
            (torch.sign(y_shock[large_mask]) == torch.sign(seg_shock[large_mask])).float().mean()
        )
        assert sign_preserved == 1.0, (
            f"Expected 100% sign preservation on shocks, got {sign_preserved}"
        )


def test_awakened_3mem_jepa_nonzero_gradients_and_delayed_maturation_queue() -> None:
    torch.manual_seed(808)
    d_m = 64
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=d_m,
            sys_num_heads=4,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=32,
            u_max=64,
            enabled=True,
        )
    )
    st = bundle.init_memory_state()
    queue = w6f1.F1DelayedMaturationQueue6(max_len=32)

    with pytest.raises(w6f1.Wave6F1TemporalSealError):
        queue.push(
            origin_day=10, mat_day=10, x_origin=torch.randn(4, d_m), z_pred=torch.randn(4, d_m)
        )

    n = 16
    uids = torch.arange(n, dtype=torch.int64)
    fm8 = _make_fm8_codes(n, seed=41)

    for day in range(1, 5):
        x_t = torch.randn(n, d_m, dtype=torch.float32)
        h_t, _, _ = bundle.encode(x_t, state=st, asset_uid=uids, fm8_codes=fm8, cur_day=day)
        queue.push(
            origin_day=day,
            mat_day=day + 1,
            x_origin=x_t,
            z_pred=h_t,
            asset_uid=uids,
            fm8_codes=fm8,
        )
        matured = queue.pop_matured(cur_day=day + 2)
        assert len(matured) >= 1
        for rec in matured:
            assert rec.mat_day < day + 2
            st, _ = bundle.step_matured(
                rec.x_origin,
                torch.randn(n, d_m, dtype=torch.float32),
                st,
                mat_day=rec.mat_day,
                cur_day=day + 2,
                asset_uid=rec.asset_uid,
                fm8_codes=rec.fm8_codes,
                l3_surprise_score=5.0,
            )

    bundle.zero_grad()
    x_now = torch.randn(n, d_m, dtype=torch.float32)
    h_now, ep_now, aux_now = bundle.encode(
        x_now, state=st, asset_uid=uids, fm8_codes=fm8, cur_day=10
    )
    assert float(ep_now.detach().mean()) > 0.0
    z_tgt = torch.randn(n, 4, d_m, dtype=torch.float32)
    j_out = bundle.compute_jepa_loss(h_now, z_tgt, aux_now, fm8_codes=fm8)
    assert torch.isfinite(j_out["loss_total"])
    assert float(j_out["loss_sigreg"].detach()) >= 0.0
    j_out["loss_total"].backward()

    assert bundle.jepa_coupler is not None
    assert bundle.memory is not None
    for pname, param in (
        ("ctx_down", bundle.jepa_coupler.ctx_down.weight),
        ("sys_down", bundle.jepa_coupler.sys_down.weight),
        ("idio_down", bundle.jepa_coupler.idio_down.weight),
        ("l3_down", bundle.jepa_coupler.l3_down.weight),
        ("sys_q_proj", bundle.memory.sys_q_proj.weight),
        ("idio_q_down", bundle.memory.idio_q_down.weight),
        ("l3_gamma", bundle.memory.l3_gamma),
    ):
        assert param.grad is not None, f"Missing gradient on {pname}"
        gnorm = float(param.grad.norm())
        assert gnorm > 1e-6, f"Dead/zero gradient on {pname}: norm={gnorm}"


# ---------------------------------------------------------------------------
# 7. `Titans-MemRL`: Frozen-Predictor SHA-256 Seal & `GTrXL` Causal Window
# ---------------------------------------------------------------------------


def test_titans_memrl_frozen_predictor_sha256_seal_and_gtrxl_window() -> None:
    torch.manual_seed(909)
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=64,
            sys_num_heads=4,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=32,
            u_max=64,
            rl_obs_dim=32,
            rl_belief_dim=64,
            rl_window_len=16,
            enabled=True,
        )
    )
    assert bundle.memory is not None
    assert bundle.bimac is not None
    assert bundle.memrl_encoder is not None
    mem_sha_before = w6f1.compute_module_param_sha256(bundle.memory)
    bimac_sha_before = w6f1.compute_module_param_sha256(bundle.bimac)

    st = bundle.init_memory_state()
    obs_seq = []
    mem_seq = []
    for t in range(16):
        x_t = torch.randn(10, 64, dtype=torch.float32)
        _, _, aux_t = bundle.encode(x_t, state=st, cur_day=100 + t)
        obs_seq.append(torch.randn(32, dtype=torch.float32))
        mem_seq.append(aux_t["memrl_features"])

    obs_w = torch.stack(obs_seq, dim=0).unsqueeze(0).expand(2, -1, -1).clone()
    mem_w = torch.stack(mem_seq, dim=0).unsqueeze(0).expand(2, -1, -1).clone()

    opt = torch.optim.AdamW(bundle.memrl_encoder.parameters(), lr=1e-2)
    opt.zero_grad()
    rl_out = bundle.encode_rl_belief(obs_w, mem_w)
    assert tuple(rl_out["belief"].shape) == (2, 64)
    assert ((rl_out["conviction_scale"] > 0.0) & (rl_out["conviction_scale"] < 1.0)).all()
    assert ((rl_out["deadzone_band"] > 0.02) & (rl_out["deadzone_band"] < 0.25)).all()

    loss_rl = rl_out["belief"].pow(2).mean() + rl_out["conviction_scale"].mean()
    loss_rl.backward()
    opt.step()

    assert w6f1.compute_module_param_sha256(bundle.memory) == mem_sha_before
    assert w6f1.compute_module_param_sha256(bundle.bimac) == bimac_sha_before
    for p in bundle.memory.parameters():
        assert p.grad is None


# ---------------------------------------------------------------------------
# 8. Explicit Multi-Scale Safety (`D = 256, 1024, 5128, 8192, 10240`) & `N = 15,300`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_model", [256, 1024, 5128, 8192, 10240])
def test_multiscale_d256_to_d10240_state_ram_budget_and_forward_safety(d_model: int) -> None:
    cfg = w6f1.F1Wave6BundleConfig(
        d_model=d_model,
        sys_num_heads=8,
        sys_head_dim=64,
        u_max=16384,
        l3_slots=64,
        l3_protected_top_k=16,
        attn_heads=2,
        attn_head_dim=32,
        enabled=True,
    )
    bundle = w6f1.F1Wave6UpgradeBundle(cfg)
    st = bundle.init_memory_state()

    l2_sys_mib = st.l2_sys_nbytes() / (1024.0**2)
    l2_idio_mib = st.l2_idio_nbytes() / (1024.0**2)
    total_mib = st.total_nbytes() / (1024.0**2)

    assert l2_sys_mib <= 40.0, f"D={d_model}: L2-Sys state {l2_sys_mib:.2f} MiB > 40 MiB!"
    assert l2_idio_mib <= 20.0, f"D={d_model}: L2-Idio state {l2_idio_mib:.2f} MiB > 20 MiB!"
    assert total_mib < 80.0, f"D={d_model}: Total memory state {total_mib:.2f} MiB >= 80 MiB!"

    x = torch.randn(4, d_model, dtype=torch.float32)
    v = torch.randn(4, d_model, dtype=torch.float32)
    uids = torch.tensor([0, 5000, 12000, 15299], dtype=torch.int64)
    fm8 = torch.tensor([17, 17, 38, 38], dtype=torch.int64)

    with torch.no_grad():
        st_next, stats = bundle.step_matured(
            x, v, st, mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8, l3_surprise_score=4.0
        )
        h_out, ep_out, aux = bundle.encode(
            x, state=st_next, asset_uid=uids, fm8_codes=fm8, cur_day=11
        )
    assert tuple(h_out.shape) == (4, d_model)
    assert tuple(ep_out.shape) == (4,)
    assert torch.isfinite(h_out).all()
    assert torch.isfinite(ep_out).all() and (ep_out > 0.0).all()
    assert float(stats["max_contraction_norm"]) < 1.0
    assert tuple(aux["memrl_features"].shape) == (w6f1.MEMRL_HIPPOCAMPAL_FEATURE_DIM,)


def test_institutional_breadth_n15300_forward_and_matured_update() -> None:
    torch.manual_seed(15300)
    n_inst = 15300
    d_m = 64
    cfg = w6f1.F1Wave6BundleConfig(
        d_model=d_m,
        sys_num_heads=4,
        sys_head_dim=16,
        u_max=16384,
        attn_heads=2,
        attn_head_dim=32,
        enabled=True,
    )
    bundle = w6f1.F1Wave6UpgradeBundle(cfg)
    st = bundle.init_memory_state()

    x = torch.randn(n_inst, d_m, dtype=torch.float32)
    v = torch.randn(n_inst, d_m, dtype=torch.float32)
    uids = torch.arange(n_inst, dtype=torch.int64)
    fm8 = _make_fm8_codes(n_inst, seed=153)

    with torch.no_grad():
        st_next, stats = bundle.step_matured(
            x, v, st, mat_day=50, cur_day=51, asset_uid=uids, fm8_codes=fm8, l3_surprise_score=3.5
        )
        h_out, ep_out, aux = bundle.encode(
            x, state=st_next, asset_uid=uids, fm8_codes=fm8, cur_day=51
        )
    assert tuple(h_out.shape) == (n_inst, d_m)
    assert tuple(ep_out.shape) == (n_inst,)
    assert torch.isfinite(h_out).all()
    assert torch.isfinite(ep_out).all() and (ep_out > 0.0).all()
    assert bool(st_next.l2_idio_seen[15299]) is True
    assert float(stats["max_contraction_norm"]) < 1.0
    assert tuple(aux["memrl_features"].shape) == (w6f1.MEMRL_HIPPOCAMPAL_FEATURE_DIM,)


# ---------------------------------------------------------------------------
# 9. Permanent R2 Regressions Killing All 14/14 Hostile Defects (#2072 + #2081)
# ---------------------------------------------------------------------------


def test_r2_p0_1_post_polar_express_redescending_gate_on_warm_l2_sys_m() -> None:
    torch.manual_seed(207201)
    cfg = w6f1.F1HopeAtlasConfig6(d_model=64, sys_num_heads=4, sys_head_dim=16, u_max=64)
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)
    fm8 = torch.full((16,), 17, dtype=torch.int64)
    uids = torch.arange(16, dtype=torch.int64)
    p17 = w6f1.FM8_LEGAL_CODES.index(17)

    # Pre-populate warm memory + Omega-5 ring across 4 normal steps
    st_warm = mem.init_state()
    for s in range(4):
        xw = torch.randn(16, 64, dtype=torch.float32)
        vw = torch.randn(16, 64, dtype=torch.float32) * 1.5
        st_warm, _ = mem.step_matured(
            xw, vw, st_warm, mat_day=10 + s, cur_day=11 + s, asset_uid=uids, fm8_codes=fm8
        )
    m_before = st_warm.l2_sys_m[p17].clone()
    assert float(m_before.norm()) > 1e-2

    x_test = torch.randn(16, 64, dtype=torch.float32)
    v_mod = torch.randn(16, 64, dtype=torch.float32) * 1.5
    v_crash = v_mod * 15000.0

    st_after_mod, _ = mem.step_matured(
        x_test, v_mod, st_warm.clone(), mat_day=20, cur_day=21, asset_uid=uids, fm8_codes=fm8
    )
    st_after_crash, _ = mem.step_matured(
        x_test, v_crash, st_warm.clone(), mat_day=20, cur_day=21, asset_uid=uids, fm8_codes=fm8
    )
    delta_mod = float((st_after_mod.l2_sys_m[p17] - m_before).norm())
    delta_crash = float((st_after_crash.l2_sys_m[p17] - m_before).norm())
    assert delta_mod > 1e-2
    assert delta_crash < 1e-4 * delta_mod, (
        f"Warm l2_sys_m crash delta {delta_crash} must be < 1e-4 * {delta_mod}"
    )


def test_r2_p0_2_duplicate_asset_uid_deterministic_permutation_invariance() -> None:
    torch.manual_seed(207202)
    cfg = w6f1.F1HopeAtlasConfig6(d_model=64, sys_num_heads=4, sys_head_dim=16, u_max=64)
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)

    x = torch.randn(6, 64, dtype=torch.float32)
    v = torch.randn(6, 64, dtype=torch.float32)
    uids = torch.tensor([5, 5, 10, 10, 5, 22], dtype=torch.int64)
    fm8 = torch.full((6,), 17, dtype=torch.int64)
    perm = torch.tensor([4, 2, 0, 5, 3, 1], dtype=torch.int64)

    st_a, _ = mem.step_matured(
        x, v, mem.init_state(), mat_day=1, cur_day=2, asset_uid=uids, fm8_codes=fm8
    )
    st_b, _ = mem.step_matured(
        x[perm],
        v[perm],
        mem.init_state(),
        mat_day=1,
        cur_day=2,
        asset_uid=uids[perm],
        fm8_codes=fm8[perm],
    )
    assert torch.equal(st_a.l2_idio_a, st_b.l2_idio_a)
    assert torch.equal(st_a.l2_idio_b, st_b.l2_idio_b)
    assert torch.equal(st_a.l2_sys_m, st_b.l2_sys_m)


def test_r2_p0_3_and_p0_4_bundle_float_preserves_fp64_buffers_and_detach_state_false() -> None:
    torch.manual_seed(207203)
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=32,
            enabled=True,
        )
    )
    assert bundle.jepa_coupler is not None
    assert bundle.bimac is not None
    orig_dirs = bundle.jepa_coupler._sigreg_dirs.clone()
    orig_t = bundle.jepa_coupler._sigreg_t.clone()
    orig_cal = bundle.bimac.ct_rope.inv_freq_cal.clone()
    orig_vol = bundle.bimac.ct_rope.inv_freq_vol.clone()

    bundle.float()
    bundle.double()
    bundle.float()

    assert bundle.jepa_coupler._sigreg_dirs.dtype == torch.float64
    assert bundle.jepa_coupler._sigreg_t.dtype == torch.float64
    assert bundle.bimac.ct_rope.inv_freq_cal.dtype == torch.float64
    assert bundle.bimac.ct_rope.inv_freq_vol.dtype == torch.float64
    assert torch.equal(bundle.jepa_coupler._sigreg_dirs, orig_dirs)
    assert torch.equal(bundle.jepa_coupler._sigreg_t, orig_t)
    assert torch.equal(bundle.bimac.ct_rope.inv_freq_cal, orig_cal)
    assert torch.equal(bundle.bimac.ct_rope.inv_freq_vol, orig_vol)

    st = bundle.init_memory_state()
    x = torch.randn(6, 32, dtype=torch.float32)
    v = torch.randn(6, 32, dtype=torch.float32)
    fm8 = torch.full((6,), 17, dtype=torch.int64)

    # [W4F1-P0-4]: `detach_state=False` MUST preserve autograd graph on `l2_sys_m` & `l2_idio_a`!
    st_live, _ = bundle.step_matured(
        x, v, st, mat_day=1, cur_day=2, fm8_codes=fm8, detach_state=False
    )
    assert st_live.l2_sys_m.requires_grad is True
    assert st_live.l2_idio_a.requires_grad is True

    h_out, _, aux = bundle.encode(x, state=st_live, fm8_codes=fm8, cur_day=2)
    z_tgt = torch.randn(6, 4, 32, dtype=torch.float32)
    j_out = bundle.compute_jepa_loss(h_out, z_tgt, aux, fm8_codes=fm8)
    j_out["loss_total"].backward()
    assert bundle.memory is not None
    assert bundle.memory.sys_v_proj.weight.grad is not None
    assert torch.isfinite(bundle.memory.sys_v_proj.weight.grad).all()


def test_r2_p0_5_and_carbon_p0_8_masked_nan_epist_grad_3d_masks_and_uid_isolation() -> None:
    torch.manual_seed(207205)
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=16,
            enabled=True,
        )
    )
    assert bundle.epist_head is not None
    st = bundle.init_memory_state()
    # Populate distinct private L2-Idio memories for assets 0..3
    x_init = torch.randn(4, 32, dtype=torch.float32)
    v_init = torch.randn(4, 32, dtype=torch.float32) * 3.0
    st, _ = bundle.step_matured(
        x_init,
        v_init,
        st,
        mat_day=1,
        cur_day=2,
        asset_uid=torch.arange(4),
        fm8_codes=torch.full((4,), 17, dtype=torch.int64),
    )

    # 1) 2D masked NaN row + `[1, N]`/`[N, 1]` valid_mask + unsliced `h_out.sum().backward()`
    x2 = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
    x2_nan = x2.clone().detach()
    x2_nan[1] = float("nan")
    x2_nan[3] = 999.0
    x2_nan.requires_grad_(True)
    vm_1n = torch.tensor([[True, False, True, False]], dtype=torch.bool)

    bundle.zero_grad()
    h2, ep2, _ = bundle.encode(x2_nan, state=st, valid_mask=vm_1n, cur_day=5)
    assert float(h2[1].abs().max().detach()) == 0.0
    assert float(h2[3].abs().max().detach()) == 0.0
    assert float(ep2[1].detach()) == 0.0 and float(ep2[3].detach()) == 0.0
    (h2.sum() + ep2.sum()).backward()
    assert bundle.epist_head.weight.grad is not None
    assert torch.isfinite(bundle.epist_head.weight.grad).all()
    assert x2_nan.grad is not None and torch.isfinite(x2_nan.grad).all()
    assert float(x2_nan.grad[1].abs().max()) == 0.0
    assert float(x2_nan.grad[3].abs().max()) == 0.0

    # `[N, 1]` valid_mask must yield exact `0-ULP` identical output
    with torch.no_grad():
        h2_n1, _, _ = bundle.encode(x2_nan.detach(), state=st, valid_mask=vm_1n.T, cur_day=5)
    assert torch.equal(h2.detach(), h2_n1)

    # 2) 3D `[B=4, L=6, D=32]` with `u_max=16` (`B*L=24 > u_max=16`!):
    #    - `asset_uid=None` MUST match explicit `asset_uid=arange(4)` bit-for-bit!
    #    - 1D `valid_mask [B]` accepted!
    #    - 2D `valid_mask [B, L]` with `valid_mask[0, 1] = False` (`1000.0`/`NaN`) leaks `0.0`!
    x3_a = torch.randn(4, 6, 32, dtype=torch.float32)
    with torch.no_grad():
        h3_none, _, aux_none = bundle.encode(x3_a, state=st, asset_uid=None, cur_day=5)
        h3_exp, _, aux_exp = bundle.encode(
            x3_a, state=st, asset_uid=torch.arange(4, dtype=torch.int64), cur_day=5
        )
        assert torch.equal(h3_none, h3_exp)
        assert torch.equal(aux_none["m_idio"], aux_exp["m_idio"])

        vm_1d_b = torch.tensor([True, False, True, True], dtype=torch.bool)
        h3_1d, ep3_1d, _ = bundle.encode(x3_a, state=st, valid_mask=vm_1d_b, cur_day=5)
        assert float(h3_1d[1].abs().max()) == 0.0
        assert float(ep3_1d[1].abs().max()) == 0.0

        vm_bl = torch.ones((4, 6), dtype=torch.bool)
        vm_bl[0, 0] = False
        vm_bl[0, 2] = False
        x3_clean = x3_a.clone()
        x3_corrupt = x3_a.clone()
        x3_corrupt[0, 0] = float("nan")
        x3_corrupt[0, 2] = 1000.0
        h3_clean, _, _ = bundle.encode(x3_clean, state=st, valid_mask=vm_bl, cur_day=5)
        h3_corr, _, _ = bundle.encode(x3_corrupt, state=st, valid_mask=vm_bl, cur_day=5)
        assert torch.equal(h3_clean, h3_corr)
        assert float(h3_corr[0, 0].abs().max()) == 0.0
        assert float(h3_corr[0, 2].abs().max()) == 0.0


def test_r2_p0_6_jepa_masked_nan_inf_clocks_and_2d_dt_cal_gradients() -> None:
    torch.manual_seed(207206)
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=32,
            enabled=True,
        )
    )
    n = 8
    zc = torch.randn(n, 32, dtype=torch.float32)
    zc[0] = float("nan")
    zc.requires_grad_(True)
    zt = torch.randn(n, 4, 32, dtype=torch.float32)
    zt[1] = float("inf")
    vm = torch.tensor([False, False, True, True, True, True, True, True], dtype=torch.bool)
    dt_cal = torch.ones((n, 1), dtype=torch.float32)
    dt_cal[0, 0] = float("nan")
    dtau_vol = torch.ones((n, 1), dtype=torch.float32)
    dtau_vol[1, 0] = float("inf")
    era_abs = torch.zeros((n, 1), dtype=torch.float32)
    era_abs[0, 0] = float("-inf")
    ent = torch.full((n,), 0.3, dtype=torch.float32)
    ent[1] = float("nan")
    aux = {
        "m_sys": torch.randn(n, 32),
        "m_idio": torch.randn(n, 32),
        "r_l3": torch.randn(n, 32),
        "l3_entropy": ent,
    }
    aux["m_sys"][0] = float("nan")

    bundle.zero_grad()
    out = bundle.compute_jepa_loss(
        zc, zt, aux, valid_mask=vm, dt_cal=dt_cal, dtau_vol=dtau_vol, era_absent=era_abs
    )
    assert torch.isfinite(out["loss_total"])
    assert torch.isfinite(out["surprise_mult"])
    out["loss_total"].backward()

    assert zc.grad is not None and torch.isfinite(zc.grad).all()
    assert float(zc.grad[:2].abs().max()) == 0.0
    assert bundle.jepa_coupler is not None
    for pname, p in bundle.jepa_coupler.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN grad in JEPA param {pname}"


def test_r2_carbon_p0_9_extreme_fp32_1e38_zero_nan_state_latch() -> None:
    torch.manual_seed(208109)
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=32,
            enabled=True,
        )
    )
    st = bundle.init_memory_state()
    fm8 = torch.full((6,), 17, dtype=torch.int64)
    uids = torch.arange(6, dtype=torch.int64)

    x_ext = torch.sign(torch.randn(6, 32, dtype=torch.float32) + 0.1) * 1.7e38
    v_ext = torch.sign(torch.randn(6, 32, dtype=torch.float32) - 0.1) * 1.7e38
    assert torch.isfinite(x_ext).all() and torch.isfinite(v_ext).all()

    with torch.no_grad():
        st, _ = bundle.step_matured(
            x_ext, v_ext, st, mat_day=1, cur_day=2, asset_uid=uids, fm8_codes=fm8
        )
        assert torch.isfinite(st.l2_sys_m).all()
        assert torch.isfinite(st.l2_idio_a).all()
        assert torch.isfinite(st.l2_idio_b).all()
        assert torch.isfinite(st.l2_idio_energy).all()
        assert torch.isfinite(st.l3_keys).all()

        h_ext, ep_ext, aux_ext = bundle.encode(
            x_ext, state=st, asset_uid=uids, fm8_codes=fm8, cur_day=2
        )
        assert torch.isfinite(h_ext).all()
        assert torch.isfinite(ep_ext).all()
        assert torch.isfinite(aux_ext["m_sys"]).all()
        assert torch.isfinite(aux_ext["m_idio"]).all()


def test_r2_carbon_p0_10_cur_day_none_fail_closed_and_disabled_guard_enforcement() -> None:
    torch.manual_seed(208110)
    bundle_on = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=32,
            enabled=True,
        )
    )
    st = bundle_on.init_memory_state()
    x_c = F.normalize(torch.randn(4, 32, dtype=torch.float32), dim=-1)
    out_future = torch.tensor([-0.55, -0.20, 4.5, -0.30], dtype=torch.float64)
    st, _ = bundle_on.step_matured(
        x_c,
        x_c,
        st,
        mat_day=500,
        cur_day=600,
        fm8_codes=torch.full((4,), 17, dtype=torch.int64),
        l3_surprise_score=15.0,
        l3_matured_outcome=out_future,
        l3_origin_day=470,
    )

    with torch.no_grad():
        # Default `cur_day=None` MUST fail closed (`0.0` L3 leak!)
        _, _, aux_none = bundle_on.encode(x_c, state=st, cur_day=None)
        assert float(aux_none["r_l3"].abs().max()) == 0.0
        assert float(aux_none["l3_outcomes"].abs().max()) == 0.0
        assert float(aux_none["memrl_features"][2:6].abs().max()) == 0.0

        # Explicit `cur_day=600 > commit_day=500` unlocks matured L3 outcome!
        _, _, aux_ok = bundle_on.encode(x_c, state=st, cur_day=600)
        assert abs(float(aux_ok["l3_outcomes"][0, 0]) - (-0.55)) < 1e-4

    # Disabled bundle (`enabled=False`) MUST still fail closed on `#1934` & temporal seal!
    bundle_off = w6f1.F1Wave6UpgradeBundle(w6f1.F1Wave6BundleConfig(d_model=32, enabled=False))
    x_bf16 = torch.randn(4, 32, dtype=torch.bfloat16)
    x_f32 = torch.randn(4, 32, dtype=torch.float32)
    with pytest.raises(w6f1.StrictFP32ViolationError):
        bundle_off.step_matured(x_bf16, x_bf16, st, mat_day=10, cur_day=20)
    with pytest.raises(w6f1.Wave6F1TemporalSealError):
        bundle_off.step_matured(x_f32, x_f32, st, mat_day=99, cur_day=10)
    with pytest.raises(w6f1.StrictFP32ViolationError):
        bundle_off.compute_jepa_loss(
            torch.randn(4, 32, dtype=torch.float16), torch.randn(4, 4, 32, dtype=torch.float16), {}
        )
    with pytest.raises(w6f1.StrictFP32ViolationError):
        bundle_off.encode_rl_belief(
            torch.randn(2, 4, 32, dtype=torch.bfloat16),
            torch.randn(2, 4, 9, dtype=torch.bfloat16),
        )


def test_r2_p1_1_and_p1_2_disabled_zero_rng_params_zero_norm_l3_and_l0_w0_guards() -> None:
    torch.manual_seed(207211)
    rng_before = torch.get_rng_state()
    b_off = w6f1.F1Wave6UpgradeBundle(w6f1.F1Wave6BundleConfig(d_model=256, enabled=False))
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after)
    assert sum(p.numel() for p in b_off.parameters()) == 0
    assert len(list(b_off.buffers())) == 0

    b_on = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=16,
            enabled=True,
        )
    )
    assert b_on.memory is not None
    st = b_on.init_memory_state()
    st, wrote0 = b_on.memory.step_l3_crisis_only(
        torch.zeros(32), torch.randn(32), st, mat_day=1, cur_day=2, surprise_score=100.0
    )
    assert bool(wrote0) is False
    assert not bool(st.l3_occupied.any())

    st, stats0 = b_on.step_matured(
        torch.zeros(4, 32),
        torch.randn(4, 32),
        st,
        mat_day=1,
        cur_day=2,
        l3_surprise_score=100.0,
    )
    assert bool(stats0["l3_wrote"]) is False
    assert not bool(st.l3_occupied.any())

    with pytest.raises(w6f1.Wave6F1ContractError):
        b_on.encode(torch.empty(2, 0, 32))
    with pytest.raises(w6f1.Wave6F1ContractError):
        b_on.get_epistemic_uncertainty(torch.empty(2, 0, 32))
    with pytest.raises(w6f1.Wave6F1ContractError):
        b_on.encode_rl_belief(torch.empty(2, 0, 32), torch.empty(2, 0, 9))


def test_r2_carbon_p1_3_and_p1_4_monotone_ou_singleton_dof_and_active_snr() -> None:
    with pytest.raises(w6f1.Wave6F1ContractError):
        w6f1.F1HopeAtlasConfig6(d_model=32, beta_max=1.05)

    torch.manual_seed(208113)
    cfg = w6f1.F1HopeAtlasConfig6(
        d_model=32, sys_num_heads=2, sys_head_dim=16, beta_max=0.95, u_max=32
    )
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)
    with torch.no_grad():
        mem.beta_logit.fill_(10.0)  # Saturates beta_h near 0.95 <= 1.0 (zero sign flip!)

    st = mem.init_state()
    fm8_multi = torch.tensor([17, 17, 17, 17, 22], dtype=torch.int64)  # Code 22 is a singleton!
    uids = torch.arange(5, dtype=torch.int64)
    x = torch.randn(5, 32, dtype=torch.float32)
    v = torch.randn(5, 32, dtype=torch.float32) * 1.5

    p17 = w6f1.FM8_LEGAL_CODES.index(17)
    p22 = w6f1.FM8_LEGAL_CODES.index(22)
    st, _ = mem.step_matured(x, v, st, mat_day=1, cur_day=2, asset_uid=uids, fm8_codes=fm8_multi)

    # Singleton partition 22 (`N_p = 1`) MUST have 0 steps, 0 pointer advance, 0 SNR overwrite!
    assert int(st.l2_sys_steps[p22]) == 0
    assert int(st.omega_ptr[p22]) == 0
    assert float(st.l2_sys_m[p22].abs().max()) == 0.0
    assert int(st.l2_sys_steps[p17]) == 1

    # Active-partition `surprise_snr` in `extract_frozen_5features` equals `snr[p17]` (0 dilution)
    with torch.no_grad():
        ro = mem.read(x, st, asset_uid=uids, fm8_codes=fm8_multi, cur_day=2)
        feat5 = w6f1.F1TitansMemRLBeliefEncoder6.extract_frozen_5features(st, ro)
    assert abs(float(feat5[6]) - float(st.last_surprise_snr[p17])) < 1e-6

    # Monotone non-oscillatory decay check: pre-populate `l2_sys_m[p17]` and decay with `v -> 0`
    with torch.no_grad():
        # Keep moderate residual in same direction -> projection sign must NOT alternate (+,-,+,-)!
        ro0 = mem.read(x[:4], st, asset_uid=uids[:4], fm8_codes=fm8_multi[:4], cur_day=2)
        ref_dir = ro0["m_sys"].clone()
        st_d, _ = mem.step_matured(
            x[:4],
            torch.zeros_like(x[:4]),
            st,
            mat_day=2,
            cur_day=3,
            asset_uid=uids[:4],
            fm8_codes=fm8_multi[:4],
        )
        ro1 = mem.read(x[:4], st_d, asset_uid=uids[:4], fm8_codes=fm8_multi[:4], cur_day=3)
        dot01 = float((ref_dir * ro1["m_sys"]).sum())
        assert dot01 > 0.0, f"Sign-flip oscillation detected: dot={dot01}"

    # Bad `matured_outcome` shape `[1, 4]` in `step_l3_crisis_only` raises `Wave6F1ContractError`
    with pytest.raises(w6f1.Wave6F1ContractError):
        mem.step_l3_crisis_only(
            torch.randn(32),
            torch.randn(32),
            st,
            mat_day=5,
            cur_day=6,
            surprise_score=5.0,
            matured_outcome=torch.zeros(1, 4),
        )


def test_r2_zero_host_sync_bool_mask_and_autocast_immunity() -> None:
    from mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels import (
        RuntimeZeroHostSyncAuditor3K,
    )

    torch.manual_seed(207299)
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=32,
            enabled=True,
        )
    )
    st = bundle.init_memory_state()
    x2 = torch.randn(6, 32, dtype=torch.float32, requires_grad=True)
    v2 = torch.randn(6, 32, dtype=torch.float32)
    x3 = torch.randn(3, 5, 32, dtype=torch.float32, requires_grad=True)
    zt = torch.randn(6, 4, 32, dtype=torch.float32)
    uids2 = torch.tensor([0, 1, 1, 3, 4, 5], dtype=torch.int64)
    fm8_2 = torch.full((6,), 17, dtype=torch.int64)
    vm2 = torch.tensor([True, True, True, True, False, True], dtype=torch.bool)
    vm3 = torch.ones((3, 5), dtype=torch.bool)
    vm3[1, 2] = False
    rl_x = torch.randn(2, 6, 32, dtype=torch.float32)
    rl_m = torch.randn(2, 6, w6f1.MEMRL_HIPPOCAMPAL_FEATURE_DIM, dtype=torch.float32)

    orig_getitem = torch.Tensor.__getitem__
    bool_mask_hits: list[tuple[int, ...]] = []

    def _spy_getitem(self_t: torch.Tensor, idx: object) -> torch.Tensor:
        if isinstance(idx, torch.Tensor) and idx.dtype == torch.bool:
            bool_mask_hits.append(tuple(idx.shape))
        elif isinstance(idx, tuple) and any(
            isinstance(el, torch.Tensor) and el.dtype == torch.bool for el in idx
        ):
            bool_mask_hits.append((0,))
        return orig_getitem(self_t, idx)

    torch.Tensor.__getitem__ = _spy_getitem  # type: ignore[method-assign]
    try:
        with (
            RuntimeZeroHostSyncAuditor3K(fail_closed=True) as sync_aud,
            torch.autocast("cpu", dtype=torch.bfloat16),
        ):
            st, _ = bundle.step_matured(
                x2.detach(),
                v2,
                st,
                mat_day=10,
                cur_day=11,
                asset_uid=uids2,
                fm8_codes=fm8_2,
                valid_mask=vm2,
            )
            h2, ep2, aux2 = bundle.encode(
                x2, state=st, asset_uid=uids2, fm8_codes=fm8_2, valid_mask=vm2, cur_day=11
            )
            j_out = bundle.compute_jepa_loss(h2, zt, aux2, fm8_codes=fm8_2, valid_mask=vm2)
            h3, ep3, _ = bundle.encode(x3, state=st, valid_mask=vm3, cur_day=11)
            b_rl = bundle.encode_rl_belief(rl_x, rl_m)
            ep_only = bundle.get_epistemic_uncertainty(x2.detach(), state=st, cur_day=11)
            loss = j_out["loss_total"] + h3.sum() + ep2.sum() + ep3.sum() + b_rl["belief"].sum()
            loss.backward()
    finally:
        torch.Tensor.__getitem__ = orig_getitem  # type: ignore[method-assign]

    assert sync_aud.total_syncs == 0
    assert bool_mask_hits == []
    assert h2.dtype == torch.float32 and ep2.dtype == torch.float32
    assert h3.dtype == torch.float32 and ep3.dtype == torch.float32
    assert j_out["loss_total"].dtype in (torch.float32, torch.float64)
    assert b_rl["belief"].dtype == torch.float32
    assert ep_only.dtype == torch.float32


# ---------------------------------------------------------------------------
# 10. Permanent R3 Regressions Killing #2132 ([W4F1-R2-P0-01] & [W4F1-R2-P1-01])
# ---------------------------------------------------------------------------


def test_r3_p0_1_segmented_hillis_steele_zero_ulp_cross_fm8_l2_idio_isolation() -> None:
    torch.manual_seed(213201)
    cfg = w6f1.F1HopeAtlasConfig6(d_model=64, sys_num_heads=4, sys_head_dim=16, u_max=64)
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg)

    # Straddling CRYPTO (`uid=0, 20`, `fm8=52`) + unique & duplicate US (`uid=1..15`, `fm8=17`)
    uids = torch.tensor(
        [0, 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20], dtype=torch.int64
    )
    fm8 = torch.tensor(
        [52, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 52],
        dtype=torch.int64,
    )
    x_base = torch.randn(20, 64, dtype=torch.float32)
    v_base = torch.randn(20, 64, dtype=torch.float32) * 1.5

    p_us = w6f1.FM8_LEGAL_CODES.index(17)
    p_cr = w6f1.FM8_LEGAL_CODES.index(52)

    st0 = mem.init_state()
    st0.l2_sys_m[p_cr].fill_(1.0e18)

    with torch.no_grad():
        st_ref, _ = mem.step_matured(
            x_base, v_base, st0.clone(), mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8
        )
        assert float(st_ref.l2_idio_a[1:16].norm()) > 1.0
        assert float(st_ref.l2_idio_b[1:16].norm()) > 1.0

        for shock_mag in (1.0e9, 1.0e12, 1.0e18, 1.7e38):
            v_sh = v_base.clone()
            v_sh[0] = float(shock_mag)
            v_sh[-1] = -float(shock_mag)
            x_sh = x_base.clone()
            x_sh[0] = float(shock_mag)
            st_sh, _ = mem.step_matured(
                x_sh, v_sh, st0.clone(), mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8
            )
            assert torch.equal(st_ref.l2_idio_a[1:16], st_sh.l2_idio_a[1:16]), (
                f"Cross-FM-8 L2-Idio value bleed at shock={shock_mag}"
            )
            assert torch.equal(st_ref.l2_idio_b[1:16], st_sh.l2_idio_b[1:16]), (
                f"Cross-FM-8 L2-Idio key bleed at shock={shock_mag}"
            )
            assert torch.equal(st_ref.l2_idio_energy[1:16], st_sh.l2_idio_energy[1:16])
            assert torch.equal(st_ref.l2_sys_m[p_us], st_sh.l2_sys_m[p_us])

        # Also test legal FP64 `1.0e100` & `1.0e305` on CRYPTO `uid=0, 20` -> 0-ULP US isolation!
        for fp64_shock in (1.0e100, 1.0e305):
            x64_sh = x_base.to(dtype=torch.float64)
            v64_sh = v_base.to(dtype=torch.float64)
            v64_sh[0] = fp64_shock
            v64_sh[-1] = -fp64_shock
            st_ref64, _ = mem.step_matured(
                x_base.to(dtype=torch.float64),
                v_base.to(dtype=torch.float64),
                st0.clone(),
                mat_day=10,
                cur_day=11,
                asset_uid=uids,
                fm8_codes=fm8,
            )
            st_sh64, _ = mem.step_matured(
                x64_sh, v64_sh, st0.clone(), mat_day=10, cur_day=11, asset_uid=uids, fm8_codes=fm8
            )
            assert torch.equal(st_ref64.l2_idio_a[1:16], st_sh64.l2_idio_a[1:16])
            assert torch.equal(st_ref64.l2_idio_b[1:16], st_sh64.l2_idio_b[1:16])
            assert torch.equal(st_ref64.l2_sys_m[p_us], st_sh64.l2_sys_m[p_us])

    # Differentiable `detach_state=False` anomaly-free BPTT check through Hillis-Steele scan
    mem.zero_grad()
    with torch.autograd.set_detect_anomaly(True):
        st_grad, _ = mem.step_matured(
            x_base,
            v_base,
            mem.init_state(),
            mat_day=10,
            cur_day=11,
            asset_uid=uids,
            fm8_codes=fm8,
            detach_state=False,
        )
        ro = mem.read(x_base, st_grad, asset_uid=uids, fm8_codes=fm8, cur_day=11)
        (ro["m_idio"].sum() + ro["m_sys"].sum()).backward()
    assert mem.idio_k_down.weight.grad is not None
    assert mem.idio_v_down.weight.grad is not None
    assert torch.isfinite(mem.idio_k_down.weight.grad).all()
    assert torch.isfinite(mem.idio_v_down.weight.grad).all()


def test_r3_p1_1_step_l3_crisis_only_fp64_1e100_cap_and_encode_finiteness() -> None:
    torch.manual_seed(213202)
    bundle = w6f1.F1Wave6UpgradeBundle(
        w6f1.F1Wave6BundleConfig(
            d_model=32,
            sys_num_heads=2,
            sys_head_dim=16,
            attn_heads=2,
            attn_head_dim=16,
            u_max=32,
            enabled=True,
        )
    )
    assert bundle.memory is not None
    st = bundle.init_memory_state()
    k_c = F.normalize(torch.randn(32, dtype=torch.float64), dim=-1)
    v_huge = torch.full((32,), 1.0e100, dtype=torch.float64)
    out_huge = torch.full((4,), 1.0e100, dtype=torch.float64)

    with torch.no_grad():
        st, wrote = bundle.memory.step_l3_crisis_only(
            k_c,
            v_huge,
            st,
            mat_day=10,
            cur_day=11,
            surprise_score=12.0,
            matured_outcome=out_huge,
        )
        assert bool(wrote) is True
        assert float(st.l3_vals.abs().max()) <= 1.0e6 + 1e-6
        assert float(st.l3_outcomes.abs().max()) <= 1.0e6 + 1e-6

        x_q = k_c.to(dtype=torch.float32).unsqueeze(0).expand(4, -1).contiguous()
        ro = bundle.memory.read(x_q, st, cur_day=12)
        assert torch.isfinite(ro["r_l3"]).all()
        assert torch.isfinite(ro["m_total"]).all()
        assert torch.isfinite(ro["l3_outcomes"]).all()

        h_out, ep_out, _ = bundle.encode(x_q, state=st, cur_day=12)
        assert torch.isfinite(h_out).all()
        assert float(h_out.abs().max()) > 1.0e-3, "encode() must not silently zero valid assets!"
        assert torch.isfinite(ep_out).all() and (ep_out > 0.0).all()

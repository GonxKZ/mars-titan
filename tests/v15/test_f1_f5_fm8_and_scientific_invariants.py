"""Permanent Red-Green invariant suite for F1/F2/F3/F5 FM-8 isolation & scientific fixes.

Covers Gates T1..T7 from `#272` & `#281`:
  - T1: Exact 0-ULP toggle-OFF invariance + strict=True checkpoint compat (F1, F2, F3, F5)
  - T2: Hostile FM-8 multi-partition (+500.0 & NaN) + 48->64 CRYPTO padding + F2 t=0->t=1 carry
  - T3: F2 cancellation-free chord velocity & damped SO(2) stability + omega=0 rival + FM-8
  - T4: F1 bounded semigroup clock (0 NaN at A_t=0, bounded grad at A_t=0.25) + ball cap
  - T5: F5 TabM-mini (K=4, d_m=48) exact <8K param budget, FM-8 isolation, non-collapsed diversity
  - T6: F3 2-pass stress abstention (129 params), alpha/quantiles invariance, FM-8 isolation
  - T7: F3 eval() zero-sync (`mor_loom_pc.py:337` exact parity & 0 aten::nonzero / 0 .item() syncs)
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.config import variation_config
from mars_titan.models.mmarrs.hypergraph_hrr import RMTSpilloverHypergraph
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    CausalThreeMemoryBank,
    MarsTitan3MemConfig,
    MarsTitanThreeMemoryV3,
)
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    MarsTitanF5Config,
    _F5TabMMiniHead,
    build_mars_titan_f5_apex_agentic,
)
from mars_titan.models.mmarrs.model import MMARRSTitan
from mars_titan.models.mmarrs.mor_loom_pc import HighSNRMoELayer
from mars_titan.models.mmarrs.neuro_brain_sota import (
    DampedSO2ChordCell,
    NeuroBrainConfig,
    StandaloneHolographicBrainModel,
)


def _assert_zero_ulp(a: torch.Tensor, b: torch.Tensor, label: str = "") -> None:
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"{label}: dtype mismatch {a.dtype} vs {b.dtype}"
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"{label}: non-finite values"
    int_dt = torch.int64 if a.dtype == torch.float64 else torch.int32
    diff_bits = (a.contiguous().view(int_dt) - b.contiguous().view(int_dt)).abs().max().item()
    assert diff_bits == 0, (
        f"{label}: expected 0-ULP exact equality, got max_ulp={diff_bits}, "
        f"max_abs={(a - b).abs().max().item():.3e}"
    )


def _make_batch(
    n_assets: int,
    *,
    prices_dim: int = 16,
    fundamentals_dim: int = 8,
    macro_dim: int = 6,
    news_dim: int = 6,
    charts_dim: int = 8,
    physics_dim: int = 8,
    context_dim: int = 6,
    exposures_dim: int = 4,
    rmt_dim: int = 5,
    seed: int = 101,
    fm8_ids: torch.Tensor | None = None,
    dt_days: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    batch: dict[str, torch.Tensor] = {
        "prices": torch.randn((n_assets, prices_dim), generator=g, dtype=torch.float32) * 0.5,
        "fundamentals": torch.randn((n_assets, fundamentals_dim), generator=g, dtype=torch.float32)
        * 0.5,
        "macro": torch.randn((n_assets, macro_dim), generator=g, dtype=torch.float32) * 0.5,
        "news": torch.randn((n_assets, news_dim), generator=g, dtype=torch.float32) * 0.5,
        "charts": torch.randn((n_assets, charts_dim), generator=g, dtype=torch.float32) * 0.5,
        "physics_v4": torch.randn((n_assets, physics_dim), generator=g, dtype=torch.float32) * 0.5,
        "high_snr_context": torch.randn((n_assets, context_dim), generator=g, dtype=torch.float32)
        * 0.3,
        "exposures": torch.randn((n_assets, exposures_dim), generator=g, dtype=torch.float32) * 0.5,
        "rmt_loadings": torch.randn((n_assets, rmt_dim), generator=g, dtype=torch.float32) * 0.3,
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "asset_ids": torch.arange(100, 100 + n_assets, dtype=torch.long),
        "realized_vol": torch.full((n_assets,), 0.02, dtype=torch.float32),
    }
    if fm8_ids is not None:
        batch["fm8_partition_ids"] = fm8_ids.clone()
    if dt_days is not None:
        batch["session_dt_days"] = dt_days.clone()
    return batch


def _poison_partition(
    batch: dict[str, torch.Tensor], mask_rows: torch.Tensor, value: float
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        t = v.clone()
        if k in (
            "prices",
            "fundamentals",
            "macro",
            "news",
            "charts",
            "physics_v4",
            "high_snr_context",
            "exposures",
            "rmt_loadings",
            "realized_vol",
        ):
            t[mask_rows] = value
        out[k] = t
    return out


class _NoHostSyncDispatch(TorchDispatchMode):
    """Detects CUDAGraph-breaking host-sync ATen ops (nonzero, _local_scalar_dense, equal)."""

    FORBIDDEN = {"aten.nonzero.default", "aten._local_scalar_dense.default", "aten.equal.default"}

    def __init__(self) -> None:
        super().__init__()
        self.hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        name = str(func)
        if name in self.FORBIDDEN:
            self.hits.append(name)
        return func(*args, **(kwargs or {}))


# ---------------------------------------------------------------------------
# T1: Exact 0-ULP Toggle-OFF Invariance & strict=True Checkpoint Compatibility
# ---------------------------------------------------------------------------


def test_t1_zero_ulp_toggle_off_and_single_partition_parity() -> None:
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    batch = _make_batch(12, seed=11)

    # F1 toggle-OFF (0-ULP + non-persistent buffers keep state_dict clean)
    torch.manual_seed(7)
    f1_a = MarsTitanThreeMemoryV3(MarsTitan3MemConfig(**dims, use_f1_semigroup_clock=False))
    torch.manual_seed(7)
    f1_b = MarsTitanThreeMemoryV3(MarsTitan3MemConfig(**dims))
    assert "_lambda_lo" not in f1_a.memory_bank.state_dict()
    assert "_lambda_span" not in f1_a.memory_bank.state_dict()
    f1_b.load_state_dict(f1_a.state_dict(), strict=True)
    out_f1_a = f1_a.forward_session(batch)
    out_f1_b = f1_b.forward_session(batch)
    for k in ("alpha", "quantiles", "vol_pred", "final_hidden"):
        _assert_zero_ulp(out_f1_a[k], out_f1_b[k], f"F1 toggle-OFF {k}")  # type: ignore[arg-type]
    assert "last_clock_a_t" not in out_f1_a["state"]  # type: ignore[operator]

    # F2 toggle-OFF + single_p==True 0-ULP parity across t=0 AND t=1 carried homeo_rate_ema!
    torch.manual_seed(13)
    f2_cfg = NeuroBrainConfig(
        **dims,
        use_lgn_dual_input=True,
        use_unitary_fhrr=True,
        use_homeostatic_bcm=True,
        use_active_inference_pi=True,
        use_f2_damped_so2_chord=False,
    )
    f2_a = StandaloneHolographicBrainModel(f2_cfg)
    assert f2_a.damped_so2_chord is None
    assert "_fm8_lut10" not in f2_a.lateral_inhibition.state_dict()  # type: ignore[union-attr]
    assert "_fm8_lut10" not in f2_a.homeostatic_scaling.state_dict()  # type: ignore[union-attr]

    b_single_fm8 = dict(batch, fm8_partition_ids=torch.full((12,), 17, dtype=torch.long))
    f2_a.eval()
    o0_none = f2_a.forward_session(batch, state=None)
    o0_fm8 = f2_a.forward_session(b_single_fm8, state=None)
    for k in ("alpha", "quantiles", "vol_pred", "final_hidden"):
        _assert_zero_ulp(o0_none[k], o0_fm8[k], f"F2 single_p t=0 {k}")  # type: ignore[arg-type]
    batch_t1 = _make_batch(12, seed=19)
    b1_fm8 = dict(batch_t1, fm8_partition_ids=torch.full((12,), 17, dtype=torch.long))
    o1_none = f2_a.forward_session(batch_t1, state=o0_none["state"])  # type: ignore[arg-type]
    o1_fm8 = f2_a.forward_session(b1_fm8, state=o0_fm8["state"])  # type: ignore[arg-type]
    for k in ("alpha", "quantiles", "vol_pred", "final_hidden"):
        _assert_zero_ulp(o1_none[k], o1_fm8[k], f"F2 single_p t=1 {k}")  # type: ignore[arg-type]

    # F3 toggle-OFF (0-ULP + 0 extra params + single_p==True parity)
    f3_cfg = variation_config(
        "v14c_tied_xasset_cf",
        allow_short_synthetic=True,
        use_hypergraph=True,
        use_f3_stress_abstention=False,
        max_loops=2,
        **dims,
    )
    f3_cfg_def = variation_config(
        "v14c_tied_xasset_cf",
        allow_short_synthetic=True,
        use_hypergraph=True,
        max_loops=2,
        **dims,
    )
    torch.manual_seed(23)
    f3_a = MMARRSTitan(f3_cfg)
    torch.manual_seed(23)
    f3_b = MMARRSTitan(f3_cfg_def)
    assert f3_a.recursive_core.stress_abstain_head is None  # type: ignore[union-attr]
    f3_b.load_state_dict(f3_a.state_dict(), strict=True)
    f3_a.eval()
    f3_b.eval()
    o3_a = f3_a.forward_session(batch)
    o3_b = f3_b.forward_session(batch)
    assert "abstain_gate" not in o3_a
    for k in ("alpha", "quantiles", "vol_pred", "final_hidden"):
        _assert_zero_ulp(o3_a[k], o3_b[k], f"F3 toggle-OFF {k}")  # type: ignore[arg-type]
    o3_fm8 = f3_a.forward_session(b_single_fm8)
    for k in ("alpha", "quantiles", "vol_pred", "final_hidden"):
        assert (o3_a[k] - o3_fm8[k]).abs().max().item() < 1e-6  # type: ignore[operator]

    # F5 toggle-OFF (0-ULP + 0 extra params)
    torch.manual_seed(29)
    f5_a = build_mars_titan_f5_apex_agentic(
        MarsTitanF5Config(
            **dims,
            max_loops=2,
            num_experts=4,
            n_landmarks=8,
            tabm_k=4,
            use_f5_tabm_mini_head=False,
        )
    )
    torch.manual_seed(29)
    f5_b = build_mars_titan_f5_apex_agentic(
        MarsTitanF5Config(**dims, max_loops=2, num_experts=4, n_landmarks=8, tabm_k=4)
    )
    assert f5_a.f5_head.tabm_mini_head is None
    f5_a.eval()
    f5_b.eval()
    o5_a = f5_a.forward_session(batch)
    o5_b = f5_b.forward_session(batch)
    assert "tabm_mini_members" not in o5_a
    for k in ("alpha", "quantiles", "vol_pred", "final_hidden"):
        _assert_zero_ulp(o5_a[k], o5_b[k], f"F5 toggle-OFF {k}")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# T2: Hostile FM-8 Multi-Partition Isolation (+500.0, NaN, 48->64 CRYPTO pad)
# ---------------------------------------------------------------------------


def test_t2_hypergraph_double_where_kills_zero_times_nan_backward() -> None:
    torch.manual_seed(31)
    hg = RMTSpilloverHypergraph(hidden_dim=32, n_hyperedges=8, rmt_dim=5, n_rounds=2)
    fm8 = torch.tensor([17] * 6 + [18] * 6 + [22] * 4 + [23] * 4, dtype=torch.long)
    p0_mask = fm8 == 17
    p1_mask = fm8 == 18

    g = torch.Generator().manual_seed(37)
    x_clean = torch.randn((20, 32), generator=g, dtype=torch.float32)
    rmt_clean = torch.randn((20, 5), generator=g, dtype=torch.float32)

    def _run(x_in: torch.Tensor, rmt_in: torch.Tensor):
        hg.zero_grad(set_to_none=True)
        x_req = x_in.clone().detach().requires_grad_(True)
        y, _ = hg(x_req, rmt_loadings=rmt_in, fm8_partition_ids=fm8)
        loss0 = y[p0_mask].pow(2).mean()
        loss0.backward()
        p_grads = {
            n: p.grad.detach().clone() for n, p in hg.named_parameters() if p.grad is not None
        }
        return y[p0_mask].detach().clone(), x_req.grad[p0_mask].detach().clone(), p_grads

    y0_ref, gx0_ref, gp_ref = _run(x_clean, rmt_clean)

    for label, val in (("finite_+500", 500.0), ("hostile_NaN", float("nan"))):
        x_bad = x_clean.clone()
        rmt_bad = rmt_clean.clone()
        x_bad[p1_mask] = val
        rmt_bad[p1_mask] = val
        y0_bad, gx0_bad, gp_bad = _run(x_bad, rmt_bad)
        _assert_zero_ulp(y0_ref, y0_bad, f"HG {label} fwd p0")
        _assert_zero_ulp(gx0_ref, gx0_bad, f"HG {label} dL0/dx0")
        assert set(gp_bad.keys()) == set(gp_ref.keys())
        for name in gp_ref:
            assert torch.isfinite(gp_bad[name]).all(), f"HG {label} NaN param grad on {name}"
            _assert_zero_ulp(gp_ref[name], gp_bad[name], f"HG {label} param grad {name}")


def test_t2_f3_full_model_fm8_hostile_poison_zero_nan_grads() -> None:
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    cfg = variation_config(
        "v14c_tied_xasset_cf",
        allow_short_synthetic=True,
        use_hypergraph=True,
        max_loops=2,
        **dims,
    )
    torch.manual_seed(41)
    model = MMARRSTitan(cfg)
    model.train()

    fm8 = torch.tensor([17] * 6 + [18] * 6 + [22] * 4 + [23] * 4, dtype=torch.long)
    p0_mask = fm8 == 17
    p1_mask = fm8 == 18
    b_clean = _make_batch(20, seed=43, fm8_ids=fm8)

    def _run_f3(batch_in: dict[str, torch.Tensor]):
        model.zero_grad(set_to_none=True)
        b_loc = dict(batch_in)
        p_req = b_loc["prices"].clone().detach().requires_grad_(True)
        b_loc["prices"] = p_req
        out = model.forward_session(b_loc)
        loss0 = (
            out["alpha"][p0_mask].pow(2).mean()
            + out["quantiles"][p0_mask].pow(2).mean()
            + out["final_hidden"][p0_mask].pow(2).mean()
        )
        loss0.backward()
        p_grads = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }
        return (
            {k: out[k][p0_mask].detach().clone() for k in ("alpha", "quantiles", "final_hidden")},
            p_req.grad[p0_mask].detach().clone(),
            p_grads,
        )

    out_ref, gx_ref, gp_ref = _run_f3(b_clean)
    for label, val in (("finite_+500", 500.0), ("hostile_NaN", float("nan"))):
        b_bad = _poison_partition(b_clean, p1_mask, val)
        out_bad, gx_bad, gp_bad = _run_f3(b_bad)
        for k in out_ref:
            _assert_zero_ulp(out_ref[k], out_bad[k], f"F3 {label} fwd {k}")
        _assert_zero_ulp(gx_ref, gx_bad, f"F3 {label} dL0/dprices0")
        nan_params = [n for n, g in gp_bad.items() if not torch.isfinite(g).all()]
        assert not nan_params, f"F3 {label} produced NaN param grads: {nan_params[:8]}"
        for name in gp_ref:
            _assert_zero_ulp(gp_ref[name], gp_bad[name], f"F3 {label} grad {name}")


def test_t2_f2_full_model_fm8_hostile_poison_carry_and_crypto_padding() -> None:
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    cfg = NeuroBrainConfig(
        **dims,
        use_lgn_dual_input=True,
        use_unitary_fhrr=True,
        use_homeostatic_bcm=True,
        use_active_inference_pi=True,
        use_dendritic=True,
        use_lateral_inhibition=True,
        use_hrr_hopfield=True,
        max_cycles=2,
    )
    torch.manual_seed(47)
    model = StandaloneHolographicBrainModel(cfg)
    model.train()

    fm8 = torch.tensor([17] * 6 + [18] * 6 + [22] * 4 + [23] * 4, dtype=torch.long)
    p0_mask = fm8 == 17
    p1_mask = fm8 == 18
    b_t0 = _make_batch(20, seed=53, fm8_ids=fm8)
    b_t1 = _make_batch(20, seed=59, fm8_ids=fm8)

    def _run_2step(b0: dict[str, torch.Tensor], b1: dict[str, torch.Tensor]):
        model.zero_grad(set_to_none=True)
        o0 = model.forward_session(b0, state=None)
        b1_loc = dict(b1)
        p1_req = b1_loc["prices"].clone().detach().requires_grad_(True)
        b1_loc["prices"] = p1_req
        o1 = model.forward_session(b1_loc, state=o0["state"])  # type: ignore[arg-type]
        loss0 = (
            o1["alpha"][p0_mask].pow(2).mean()
            + o1["quantiles"][p0_mask].pow(2).mean()
            + o1["final_hidden"][p0_mask].pow(2).mean()
        )
        loss0.backward()
        p_grads = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }
        return (
            {k: o0[k][p0_mask].detach().clone() for k in ("alpha", "quantiles", "final_hidden")},
            {k: o1[k][p0_mask].detach().clone() for k in ("alpha", "quantiles", "final_hidden")},
            p1_req.grad[p0_mask].detach().clone(),
            p_grads,
        )

    o0_ref, o1_ref, gx_ref, gp_ref = _run_2step(b_t0, b_t1)
    for label, val in (("finite_+500", 500.0), ("hostile_NaN", float("nan"))):
        b0_bad = _poison_partition(b_t0, p1_mask, val)
        b1_bad = _poison_partition(b_t1, p1_mask, val)
        o0_bad, o1_bad, gx_bad, gp_bad = _run_2step(b0_bad, b1_bad)
        for k in o0_ref:
            _assert_zero_ulp(o0_ref[k], o0_bad[k], f"F2 {label} t=0 fwd {k}")
            _assert_zero_ulp(o1_ref[k], o1_bad[k], f"F2 {label} t=1 carry fwd {k}")
        _assert_zero_ulp(gx_ref, gx_bad, f"F2 {label} t=1 dL0/dprices0")
        nan_params = [n for n, g in gp_bad.items() if not torch.isfinite(g).all()]
        assert not nan_params, f"F2 {label} produced NaN param grads: {nan_params[:8]}"
        for name in gp_ref:
            _assert_zero_ulp(gp_ref[name], gp_bad[name], f"F2 {label} grad {name}")

    # CRYPTO 48 -> 64 padding isolation
    model.eval()
    b48 = _make_batch(48, seed=61, fm8_ids=torch.full((48,), 38, dtype=torch.long))
    fm8_64 = torch.cat(
        [torch.full((48,), 38, dtype=torch.long), torch.full((16,), -1, dtype=torch.long)]
    )
    b64_zero = _make_batch(64, seed=67, fm8_ids=fm8_64)
    for k, v in b48.items():
        if k != "fm8_partition_ids":
            b64_zero[k][:48] = v
            if b64_zero[k].is_floating_point():
                b64_zero[k][48:] = 0.0
    pad_mask = fm8_64 == -1
    b64_500 = _poison_partition(b64_zero, pad_mask, 500.0)
    b64_nan = _poison_partition(b64_zero, pad_mask, float("nan"))

    o48 = model.forward_session(b48)
    o64_z = model.forward_session(b64_zero)
    o64_500 = model.forward_session(b64_500)
    o64_nan = model.forward_session(b64_nan)
    for k in ("alpha", "quantiles", "vol_pred", "final_hidden"):
        # Pad with +500 or NaN vs pad with 0 -> exact 0-ULP on rows 0..47!
        _assert_zero_ulp(o64_z[k][:48], o64_500[k][:48], f"F2 CRYPTO pad 0 vs +500 {k}")  # type: ignore[index]
        _assert_zero_ulp(o64_z[k][:48], o64_nan[k][:48], f"F2 CRYPTO pad 0 vs NaN {k}")  # type: ignore[index]
        # 48 unpadded (single_p FP32) vs 64 padded (multi_p FP64) -> FP32 eps (<1e-5 vs 3.18e-2)
        max_diff = (o48[k] - o64_500[k][:48]).abs().max().item()  # type: ignore[operator, index]
        assert max_diff < 1e-5, f"F2 CRYPTO 48->64 pad drift too large on {k}: {max_diff:.3e}"


# ---------------------------------------------------------------------------
# T3: F2 Cancellation-Free Chord Velocity & Damped SO(2) Stability + Rival
# ---------------------------------------------------------------------------


def test_t3_f2_chord_velocity_damped_so2_stability_and_rival() -> None:
    torch.manual_seed(71)
    cell_rot = DampedSO2ChordCell(hidden_dim=16, gamma_min=1e-3, disable_rotation_rival=False)
    cell_ema = DampedSO2ChordCell(hidden_dim=16, gamma_min=1e-3, disable_rotation_rival=True)
    cell_ema.load_state_dict(cell_rot.state_dict(), strict=True)

    # 1) Unit norm (|c^2 + s^2 - 1| <= 8u) & cancellation-free chord accuracy at dtheta=1e-4
    dtheta = 1e-4
    n_pairs = 8
    theta0 = torch.linspace(0.2, 2.5, n_pairs, dtype=torch.float64)
    theta1 = theta0 + dtheta
    u0 = torch.stack([torch.cos(theta0), torch.sin(theta0)], dim=-1).reshape(1, 16).float()
    u1 = torch.stack([torch.cos(theta1), torch.sin(theta1)], dim=-1).reshape(1, 16).float()

    _, u_t0, h_t0, _ = cell_rot(u0, dt_days=1.0)
    unit_err = (u_t0.pow(2).sum(dim=-1) - 1.0).abs().max().item()
    assert unit_err <= 8.0 * float(torch.finfo(torch.float32).eps)

    for dt in (0.25, 1.0, 10.0):
        _, _, _, d_rot = cell_rot(u1, prev_u=u_t0, prev_h=h_t0, dt_days=dt)
        true_v_cos = (math.cos(dtheta) - 1.0) / dt
        true_v_sin = math.sin(dtheta) / dt
        rel_err_cos = abs(d_rot["v_cos"].mean().item() - true_v_cos) / abs(true_v_cos)
        rel_err_sin = abs(d_rot["v_sin"].mean().item() - true_v_sin) / abs(true_v_sin)
        assert rel_err_cos < 1e-3, f"Chord v_cos cancellation error at dt={dt}: {rel_err_cos:.3e}"
        assert rel_err_sin < 1e-3, f"Chord v_sin error at dt={dt}: {rel_err_sin:.3e}"

    # 2) Exact omega=0 EMA parity + clear distinction from omega!=0 rotation
    _, _, h_rot1, _ = cell_rot(u1, prev_u=u_t0, prev_h=h_t0, dt_days=2.0)
    _, _, h_ema1, _ = cell_ema(u1, prev_u=u_t0, prev_h=h_t0, dt_days=2.0)
    gamma = 1e-3 + torch.nn.functional.softplus(cell_ema.so2_gamma_raw.double())
    g_dt = (gamma * 2.0).clamp(1e-6, 40.0)
    h_ema_ref = (
        torch.exp(-g_dt).unsqueeze(-1) * h_t0.double()
        + (-torch.expm1(-g_dt)).unsqueeze(-1) * u_t0.double()
    )
    # Recompute with exact u1 unitary norm
    _, u_t1, _, _ = cell_ema(u1, dt_days=1.0)
    h_ema_ref = (
        torch.exp(-g_dt).unsqueeze(-1) * h_t0.double()
        + (-torch.expm1(-g_dt)).unsqueeze(-1) * u_t1.double()
    ).float()
    assert (h_ema1 - h_ema_ref).abs().max().item() < 1e-6
    assert (h_rot1 - h_ema1).abs().max().item() > 1e-3, (
        "Rotation omega!=0 must differ from omega=0 rival"
    )

    # 3) 4,096-step boundedness (provably ||h_t||_2 <= 1.0)
    g = torch.Generator().manual_seed(73)
    u_prev_loop, h_prev_loop = u_t0, h_t0
    max_norm = 0.0
    with torch.no_grad():
        for step in range(4096):
            x_step = torch.randn((2, 16), generator=g, dtype=torch.float32) * (1.0 + (step % 5))
            if u_prev_loop.shape[0] != 2:
                u_prev_loop = u_prev_loop.expand(2, -1, -1).contiguous()
                h_prev_loop = h_prev_loop.expand(2, -1, -1).contiguous()
            _, u_prev_loop, h_prev_loop, _ = cell_rot(
                x_step, prev_u=u_prev_loop, prev_h=h_prev_loop, dt_days=0.5 + (step % 3)
            )
            cur_norm = h_prev_loop.norm(dim=-1).max().item()
            assert math.isfinite(cur_norm), f"Non-finite h at step {step}"
            max_norm = max(max_norm, cur_norm)
    assert max_norm <= 1.0 + 1e-5, f"Unbounded damped SO(2) state norm after 4096 steps: {max_norm}"

    # 4) End-to-end StandaloneHolographicBrainModel with toggle ON keeps 0-ULP FM-8 isolation
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    torch.manual_seed(79)
    m_so2 = StandaloneHolographicBrainModel(
        NeuroBrainConfig(**dims, use_f2_damped_so2_chord=True, max_cycles=2)
    )
    m_so2.eval()
    fm8 = torch.tensor([17] * 6 + [18] * 6, dtype=torch.long)
    p0_m = fm8 == 17
    p1_m = fm8 == 18
    b0 = _make_batch(12, seed=83, fm8_ids=fm8, dt_days=torch.full((12,), 2.0))
    b1 = _make_batch(12, seed=89, fm8_ids=fm8, dt_days=torch.full((12,), 3.0))
    s0_c = m_so2.forward_session(b0, state=None)["state"]
    o1_c = m_so2.forward_session(b1, state=s0_c)  # type: ignore[arg-type]
    s0_b = m_so2.forward_session(_poison_partition(b0, p1_m, float("nan")), state=None)["state"]
    o1_b = m_so2.forward_session(_poison_partition(b1, p1_m, 500.0), state=s0_b)  # type: ignore[arg-type]
    _assert_zero_ulp(o1_c["alpha"][p0_m], o1_b["alpha"][p0_m], "F2 SO2 toggle-ON FM-8")  # type: ignore[index]


# ---------------------------------------------------------------------------
# T4: F1 Softplus/Bounded Semigroup Clock & Euclidean Ball Write Cap
# ---------------------------------------------------------------------------


def test_t4_f1_semigroup_clock_bounded_grad_and_ball_cap() -> None:
    torch.manual_seed(97)
    bank = CausalThreeMemoryBank(
        hidden_dim=32, n_heads=4, context_dim=6, use_f1_semigroup_clock=True
    )

    # 1) 0 NaN at A_t=0.0 AND |d(alpha)/d(lam)| <= A_t at A_t=0.25 across extreme a_raw in [-20, 20]
    a_raw_grid = torch.linspace(-20.0, 20.0, 41, dtype=torch.float64).unsqueeze(0).expand(3, -1)
    for a_t in (0.0, 0.25, 1.0, 10.0):
        ar = a_raw_grid.clone().detach().requires_grad_(True)
        alpha, lam = bank.compute_semigroup_alpha(ar, a_t)
        assert torch.isfinite(alpha).all(), f"Non-finite alpha at A_t={a_t}"
        if a_t == 0.0:
            assert (alpha == 0.0).all()
        # Check d(alpha)/d(lam) analytically bounded in [0, A_t] (kills #262's 7,828 grad blowup!)
        lam_req = lam.detach().clone().requires_grad_(True)
        alpha_l = -torch.expm1(-(lam_req * a_t))
        alpha_l.sum().backward()
        assert torch.isfinite(lam_req.grad).all(), f"NaN d(alpha)/d(lam) at A_t={a_t}"
        assert lam_req.grad.max().item() <= a_t + 1e-12
        assert lam_req.grad.min().item() >= -1e-12
        # Also verify gradient through sigmoid(a_raw) is 100% finite
        alpha.sum().backward()
        assert torch.isfinite(ar.grad).all(), f"NaN d(alpha)/d(a_raw) at A_t={a_t}"
        assert ar.grad.abs().max().item() <= max(a_t, 1e-12) * 1.0 + 1e-9

    # 2) Exact semigroup composition r(A1 + A2) == r(A1) * r(A2) to <= 2 ULP in FP64
    a1, a2 = 0.25, 1.75
    ar64 = torch.tensor(
        [[0.3, -1.2, 2.5, 0.0], [-0.5, 0.8, 0.1, -2.0], [1.1, 0.0, -0.7, 3.0]], dtype=torch.float64
    )
    al_1, _ = bank.compute_semigroup_alpha(ar64, a1)
    al_2, _ = bank.compute_semigroup_alpha(ar64, a2)
    al_12, _ = bank.compute_semigroup_alpha(ar64, a1 + a2)
    r_prod = (1.0 - al_1) * (1.0 - al_2)
    r_sum = 1.0 - al_12
    ulp_diff = (r_prod.view(torch.int64) - r_sum.view(torch.int64)).abs().max().item()
    assert ulp_diff <= 2, f"Semigroup identity violated: max ULP={ulp_diff}"

    # 3) End-to-end MarsTitanThreeMemoryV3 clock modes + Euclidean ball cap + 0 cross-split leak
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    cap_b = 2.5
    for mode in ("session", "calendar", "vol_bounded"):
        torch.manual_seed(103)
        m = MarsTitanThreeMemoryV3(
            MarsTitan3MemConfig(
                **dims,
                use_f1_semigroup_clock=True,
                f1_clock_mode=mode,  # type: ignore[arg-type]
                f1_write_ball_cap=cap_b,
            )
        )
        b = _make_batch(10, seed=107, dt_days=torch.full((10,), 3.0))
        out0 = m.forward_session(b, state=None)
        st1 = m.step_matured(
            out0["state"],  # type: ignore[arg-type]
            matured_batch=b,
            matured_targets=torch.full((10, 6), 5.0),
        )
        mem = st1["mem_3_state"]
        assert isinstance(mem, dict)
        for bk in ("B_fast", "B_med", "B_slow"):
            max_n = mem[bk].norm(dim=-1).max().item()
            assert max_n <= cap_b + 1e-4, f"F1 ({mode}) {bk} violated ball cap {cap_b}: {max_n}"
        # Zero cross-split carry leak: state=None reproduces out0 at 0-ULP!
        out0_reset = m.forward_session(b, state=None)
        _assert_zero_ulp(out0["alpha"], out0_reset["alpha"], f"F1 ({mode}) split reset")  # type: ignore[arg-type]

    # 4) Calendar mode: larger dt_days=5.0 decays strictly faster than dt_days=0.25 with zero writes
    torch.manual_seed(109)
    m_cal = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(**dims, use_f1_semigroup_clock=True, f1_clock_mode="calendar")
    )
    b_init = _make_batch(8, seed=113)
    o_init = m_cal.forward_session(b_init, state=None)
    st_warm = m_cal.step_matured(
        o_init["state"],  # type: ignore[arg-type]
        matured_batch=b_init,
        matured_targets=torch.ones((8, 6)),
        clock_a_t=1.0,
    )
    # Zero targets + zero write_mask -> pure decay comparison
    mem_warm = st_warm["mem_3_state"]
    assert isinstance(mem_warm, dict)
    x_dummy = torch.zeros((8, 32))
    wm_zero = torch.zeros((8,))
    aids = b_init["asset_ids"]
    mem_short, _ = m_cal.memory_bank.update(
        x_dummy, mem_warm, asset_ids=aids, write_mask=wm_zero, clock_a_t=0.25, detach_state=True
    )
    mem_long, _ = m_cal.memory_bank.update(
        x_dummy, mem_warm, asset_ids=aids, write_mask=wm_zero, clock_a_t=5.0, detach_state=True
    )
    assert mem_long["B_fast"].norm().item() < mem_short["B_fast"].norm().item()

    # 5) M7 ball-cap proof: tight cap_b=0.05 strictly clamps norms that exceed cap_b when uncapped
    tight_cap = 0.05
    torch.manual_seed(115)
    m_uncap = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
            **dims, use_f1_semigroup_clock=True, f1_clock_mode="calendar", f1_write_ball_cap=1e6
        )
    )
    torch.manual_seed(115)
    m_cap = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
            **dims,
            use_f1_semigroup_clock=True,
            f1_clock_mode="calendar",
            f1_write_ball_cap=tight_cap,
        )
    )
    m_cap.load_state_dict(m_uncap.state_dict(), strict=True)
    b_cap = _make_batch(10, seed=117, dt_days=torch.full((10,), 1.0))
    b_cap["prices"] = b_cap["prices"] * 4.0
    o_u = m_uncap.forward_session(b_cap, state=None)
    o_c = m_cap.forward_session(b_cap, state=None)
    st_u = m_uncap.step_matured(
        o_u["state"],
        matured_batch=b_cap,
        matured_targets=torch.full((10, 6), 5.0),  # type: ignore[arg-type]
    )
    st_c = m_cap.step_matured(
        o_c["state"],
        matured_batch=b_cap,
        matured_targets=torch.full((10, 6), 5.0),  # type: ignore[arg-type]
    )
    mem_u = st_u["mem_3_state"]
    mem_c = st_c["mem_3_state"]
    assert isinstance(mem_u, dict) and isinstance(mem_c, dict)
    for bk in ("B_fast", "B_med", "B_slow"):
        n_uncapped = mem_u[bk].norm(dim=-1).max().item()
        n_capped = mem_c[bk].norm(dim=-1).max().item()
        assert n_uncapped > tight_cap * 1.5, f"M7 test setup too weak on {bk}: {n_uncapped}"
        assert n_capped <= tight_cap + 1e-5, f"M7 ball cap violated on {bk}: {n_capped}"
        assert n_capped < n_uncapped


# ---------------------------------------------------------------------------
# T5: F5 TabM-mini (K=4, d_m=48) Budget (<8K), FM-8 Isolation & Diversity
# ---------------------------------------------------------------------------


def test_t5_f5_tabm_mini_budget_fm8_and_member_diversity() -> None:
    base_dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        max_loops=2,
        num_experts=4,
        n_landmarks=8,
        tabm_k=4,
    )
    # 1) Exact parameter budget proof: 5,904 at D=96 and 7,568 at D=128 (both < 8,000!)
    for d_hid, expected_extra in ((96, 5904), (128, 7568)):
        m_off = build_mars_titan_f5_apex_agentic(
            MarsTitanF5Config(**base_dims, hidden_dim=d_hid, use_f5_tabm_mini_head=False)
        )
        m_on = build_mars_titan_f5_apex_agentic(
            MarsTitanF5Config(
                **base_dims,
                hidden_dim=d_hid,
                use_f5_tabm_mini_head=True,
                f5_tabm_mini_k=4,
                f5_tabm_mini_bottleneck=48,
            )
        )
        n_off = sum(p.numel() for p in m_off.parameters())
        n_on = sum(p.numel() for p in m_on.parameters())
        extra = n_on - n_off
        assert extra == expected_extra, (
            f"D={d_hid}: expected {expected_extra} extra params, got {extra}"
        )
        assert extra < 8000

    # 2) FM-8 isolation under hostile +500 & NaN poison
    torch.manual_seed(127)
    m_f5 = build_mars_titan_f5_apex_agentic(
        MarsTitanF5Config(
            **base_dims,
            hidden_dim=32,
            use_f5_tabm_mini_head=True,
            f5_tabm_mini_k=4,
            f5_tabm_mini_bottleneck=16,
        )
    )
    m_f5.train()
    sd_f5_init = {k: v.clone() for k, v in m_f5.state_dict().items()}
    fm8 = torch.tensor([17] * 6 + [18] * 6, dtype=torch.long)
    p0_m = fm8 == 17
    p1_m = fm8 == 18
    b_clean = _make_batch(12, seed=131, fm8_ids=fm8)

    o_clean = m_f5.forward_session(b_clean)
    assert o_clean["tabm_mini_members"].shape == (12, 4, 6)  # type: ignore[union-attr]
    assert o_clean["tabm_epistemic_std"].shape == (12, 6)  # type: ignore[union-attr]

    for label, val in (("finite_+500", 500.0), ("hostile_NaN", float("nan"))):
        m_f5.load_state_dict(sd_f5_init, strict=True)
        m_f5.zero_grad(set_to_none=True)
        o_bad = m_f5.forward_session(_poison_partition(b_clean, p1_m, val))
        _assert_zero_ulp(
            o_clean["tabm_mini_members"][p0_m],  # type: ignore[index]
            o_bad["tabm_mini_members"][p0_m],  # type: ignore[index]
            f"F5 TabM-mini {label} members",
        )
        _assert_zero_ulp(
            o_clean["tabm_epistemic_std"][p0_m],  # type: ignore[index]
            o_bad["tabm_epistemic_std"][p0_m],  # type: ignore[index]
            f"F5 TabM-mini {label} std",
        )
        loss0 = o_bad["tabm_mini_members"][p0_m].pow(2).mean()  # type: ignore[index]
        loss0.backward()
        nan_p = [
            n
            for n, p in m_f5.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not nan_p, f"F5 TabM-mini {label} NaN param grads: {nan_p[:6]}"

    # 3) 10 SFT steps with independent member loss -> positive epistemic std & diverse members
    opt = torch.optim.AdamW(m_f5.f5_head.tabm_mini_head.parameters(), lr=2e-2)  # type: ignore[union-attr]
    g = torch.Generator().manual_seed(137)
    b_sft = _make_batch(16, seed=139)
    y_tgt = torch.randn((16, 6), generator=g, dtype=torch.float32) * 0.05
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        out_s = m_f5.forward_session(b_sft)
        mem = out_s["tabm_mini_members"]  # [N, K, n_h]
        # Independent per-member TabM loss (prevents member collapse!)
        loss_k = sum((mem[:, k, :] - y_tgt).pow(2).mean() for k in range(4)) / 4.0  # type: ignore[index]
        loss_k.backward()
        opt.step()

    with torch.no_grad():
        out_end = m_f5.forward_session(b_sft)
        mem_end = out_end["tabm_mini_members"]
        std_end = out_end["tabm_epistemic_std"]
        assert torch.isfinite(std_end).all() and (std_end > 0.0).all()  # type: ignore[operator]
        min_pair = min(
            (mem_end[:, i, :] - mem_end[:, j, :]).abs().max().item()  # type: ignore[index]
            for i in range(4)
            for j in range(i + 1, 4)
        )
        assert min_pair > 1e-4, f"TabM-mini members collapsed: min_pair_diff={min_pair:.3e}"


# ---------------------------------------------------------------------------
# T6: F3 2-Pass Stress Abstention Gate (129 params, alpha unchanged, FM-8)
# ---------------------------------------------------------------------------


def test_t6_f3_stress_abstention_gate_and_alpha_invariance() -> None:
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    cfg_off = variation_config(
        "v14c_tied_xasset_cf",
        allow_short_synthetic=True,
        use_hypergraph=True,
        use_f3_stress_abstention=False,
        max_loops=2,
        **dims,
    )
    cfg_on = variation_config(
        "v14c_tied_xasset_cf",
        allow_short_synthetic=True,
        use_hypergraph=True,
        use_f3_stress_abstention=True,
        max_loops=2,
        **dims,
    )
    torch.manual_seed(149)
    m_off = MMARRSTitan(cfg_off)
    torch.manual_seed(149)
    m_on = MMARRSTitan(cfg_on)

    # Exact extra parameter count = 129 (6*16+16 + 16*1+1)
    n_off = sum(p.numel() for p in m_off.parameters())
    n_on = sum(p.numel() for p in m_on.parameters())
    assert n_on - n_off == 129, f"Expected 129 stress abstention params, got {n_on - n_off}"

    # Load identical shared weights -> alpha & quantiles must be 0-ULP UNCHANGED!
    m_on.load_state_dict(m_off.state_dict(), strict=False)
    m_off.eval()
    m_on.eval()

    fm8 = torch.tensor([17] * 6 + [18] * 6, dtype=torch.long)
    p0_m = fm8 == 17
    p1_m = fm8 == 18
    b_clean = _make_batch(12, seed=151, fm8_ids=fm8)
    o_off = m_off.forward_session(b_clean)
    o_on = m_on.forward_session(b_clean)
    _assert_zero_ulp(o_off["alpha"], o_on["alpha"], "F3 stress abstention alpha untouched")  # type: ignore[arg-type]
    _assert_zero_ulp(
        o_off["quantiles"],
        o_on["quantiles"],
        "F3 stress abstention quantiles untouched",  # type: ignore[arg-type]
    )

    gate = o_on["abstain_gate"]
    sfeat = o_on["stress_features"]
    assert isinstance(gate, torch.Tensor) and gate.shape == (12,)
    assert isinstance(sfeat, torch.Tensor) and sfeat.shape == (12, 6)
    assert torch.isfinite(gate).all() and (gate > 0.0).all() and (gate < 1.0).all()
    assert 0.5 < gate.mean().item() < 0.99
    assert torch.isfinite(sfeat).all()

    # FM-8 isolation on abstain_gate under hostile +500 & NaN poison
    m_on.train()
    o_c_tr = m_on.forward_session(b_clean)
    for label, val in (("finite_+500", 500.0), ("hostile_NaN", float("nan"))):
        m_on.zero_grad(set_to_none=True)
        o_b = m_on.forward_session(_poison_partition(b_clean, p1_m, val))
        _assert_zero_ulp(
            o_c_tr["abstain_gate"][p0_m],  # type: ignore[index]
            o_b["abstain_gate"][p0_m],  # type: ignore[index]
            f"F3 stress abstention {label}",
        )
        o_b["abstain_gate"][p0_m].mean().backward()  # type: ignore[index]
        nan_p = [
            n
            for n, p in m_on.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not nan_p, f"F3 stress abstention {label} NaN param grads: {nan_p[:6]}"


# ---------------------------------------------------------------------------
# T7: F3 eval() Zero-Sync Fix (`mor_loom_pc.py:337`) + Zero Host-Sync Trace
# ---------------------------------------------------------------------------


def test_t7_mor_loom_eval_zero_sync_and_all_families_no_host_sync() -> None:
    # 1) Source check: mor_loom_pc.py must have ZERO boolean-mask indexing on torch.eye
    src_path = Path("src/mars_titan/models/mmarrs/mor_loom_pc.py")
    src_text = src_path.read_text(encoding="utf-8")
    assert "[~torch.eye" not in src_text, (
        "Boolean-mask indexing [~torch.eye still present in mor_loom_pc.py!"
    )

    # 2) Exact mathematical equivalence of expert_mean_corr in eval() for n_routed in {1, 2, 6, 8}
    g = torch.Generator().manual_seed(157)
    x = torch.randn((16, 32), generator=g, dtype=torch.float32)
    ctx = torch.randn((16, 6), generator=g, dtype=torch.float32)
    for n_r in (1, 2, 6, 8):
        torch.manual_seed(163 + n_r)
        moe = HighSNRMoELayer(
            hidden_dim=32, context_dim=6, n_shared_experts=2, n_routed_experts=n_r, mode="soft"
        )
        moe.eval()
        with _NoHostSyncDispatch() as guard:
            with torch.no_grad():
                _, diag = moe(x, ctx)
        assert not guard.hits, (
            f"HighSNRMoELayer.eval(n_routed={n_r}) triggered host syncs: {guard.hits}"
        )

        # Independent reference using explicit mask on CPU
        with torch.no_grad():
            x_n = moe.in_norm(x)
            r_hid = torch.nn.functional.silu(
                torch.einsum("nd,edf->nef", x_n, moe.routed_w1) + moe.routed_b1.unsqueeze(0)
            )
            r_all = torch.einsum("nef,efd->ned", r_hid, moe.routed_w2) + moe.routed_b2.unsqueeze(0)
            flat_e = r_all.permute(1, 0, 2).reshape(n_r, -1).float()
            flat_e = flat_e - flat_e.mean(dim=1, keepdim=True)
            norms = flat_e.norm(dim=1, keepdim=True).clamp_min(1e-8)
            corr_m = (flat_e / norms) @ (flat_e / norms).T
            if n_r > 1:
                ref = corr_m[~torch.eye(n_r, dtype=torch.bool)].mean()
            else:
                ref = torch.zeros(())
        assert abs(diag["expert_mean_corr"].item() - ref.item()) < 1e-6  # type: ignore[union-attr]

    # 3) Zero host-sync dispatch trace across F1, F2, F3, F5 in eval() WITH all toggles ON + FM-8!
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    fm8 = torch.tensor([17] * 6 + [18] * 6, dtype=torch.long)
    b_eval = _make_batch(12, seed=173, fm8_ids=fm8, dt_days=torch.full((12,), 2.0))

    models = [
        (
            "F1",
            MarsTitanThreeMemoryV3(
                MarsTitan3MemConfig(**dims, use_f1_semigroup_clock=True, f1_clock_mode="calendar")
            ),
        ),
        (
            "F2",
            StandaloneHolographicBrainModel(
                NeuroBrainConfig(
                    **dims,
                    use_lgn_dual_input=True,
                    use_unitary_fhrr=True,
                    use_homeostatic_bcm=True,
                    use_f2_damped_so2_chord=True,
                    max_cycles=2,
                )
            ),
        ),
        (
            "F3",
            MMARRSTitan(
                variation_config(
                    "v14c_tied_xasset_cf",
                    allow_short_synthetic=True,
                    use_hypergraph=True,
                    use_f3_stress_abstention=True,
                    max_loops=2,
                    **dims,
                )
            ),
        ),
        (
            "F5",
            build_mars_titan_f5_apex_agentic(
                MarsTitanF5Config(
                    **dims,
                    max_loops=2,
                    num_experts=4,
                    n_landmarks=8,
                    tabm_k=4,
                    use_f5_tabm_mini_head=True,
                    f5_tabm_mini_k=4,
                    f5_tabm_mini_bottleneck=16,
                )
            ),
        ),
    ]
    for fam, mod in models:
        mod.eval()
        with _NoHostSyncDispatch() as guard:
            with torch.no_grad():
                _ = mod.forward_session(b_eval)
        assert not guard.hits, f"{fam}.eval() triggered CUDAGraph-breaking host syncs: {guard.hits}"


# ---------------------------------------------------------------------------
# R1..R4: Hostile Audit Regressions (#313 Defects 1..5, M8, #307 P0-8)
# ---------------------------------------------------------------------------


def test_r1_f2_damped_so2_zero_times_nan_backward_and_1d_dt() -> None:
    torch.manual_seed(201)
    cell = DampedSO2ChordCell(hidden_dim=16, gamma_min=1e-3, disable_rotation_rival=False)
    cell.train()
    g = torch.Generator().manual_seed(203)
    x0 = torch.randn((4, 16), generator=g, dtype=torch.float32)
    vm = torch.tensor([True, False, True, True], dtype=torch.bool)
    pu_clean = torch.randn((4, 8, 2), generator=g, dtype=torch.float32)
    ph_clean = torch.randn((4, 8, 2), generator=g, dtype=torch.float32)
    pu_clean[1] = 0.0
    ph_clean[1] = 0.0

    pu_nan = pu_clean.clone()
    ph_nan = ph_clean.clone()
    pu_nan[1] = float("nan")
    ph_nan[1] = float("nan")

    # 1-element 1D dt_days must expand cleanly without shape crash
    dt_1d = torch.tensor([2.5], dtype=torch.float32)
    dt_0d = torch.tensor(2.5, dtype=torch.float32)

    def _run(pu: torch.Tensor, ph: torch.Tensor, dt: torch.Tensor):
        cell.zero_grad(set_to_none=True)
        x_req = x0.clone().detach().requires_grad_(True)
        out, _, h_n, _ = cell(x_req, prev_u=pu, prev_h=ph, dt_days=dt, valid_mask=vm)
        loss = out[vm].pow(2).mean() + h_n[vm].pow(2).mean()
        loss.backward()
        return (
            out[vm].detach().clone(),
            cell.so2_gamma_raw.grad.detach().clone(),
            cell.so2_omega.grad.detach().clone(),
            x_req.grad[vm].detach().clone(),
        )

    o_c, gg_c, go_c, gx_c = _run(pu_clean, ph_clean, dt_0d)
    o_n, gg_n, go_n, gx_n = _run(pu_nan, ph_nan, dt_1d)
    assert torch.isfinite(gg_n).all(), "DampedSO2ChordCell so2_gamma_raw.grad poisoned by 0*NaN"
    assert torch.isfinite(go_n).all(), "DampedSO2ChordCell so2_omega.grad poisoned by 0*NaN"
    assert torch.isfinite(gx_n).all(), "DampedSO2ChordCell input grad poisoned by 0*NaN"
    _assert_zero_ulp(o_c, o_n, "R1 DampedSO2 valid out")
    _assert_zero_ulp(gg_c, gg_n, "R1 DampedSO2 gamma grad")
    _assert_zero_ulp(go_c, go_n, "R1 DampedSO2 omega grad")
    _assert_zero_ulp(gx_c, gx_n, "R1 DampedSO2 input grad")


def test_r2_f2_fm8_t0_step_matured_t1_zero_cross_partition_leak() -> None:
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )
    cfg = NeuroBrainConfig(
        **dims,
        use_lgn_dual_input=True,
        use_unitary_fhrr=True,
        use_homeostatic_bcm=True,
        use_active_inference_pi=True,
        use_dendritic=True,
        use_lateral_inhibition=True,
        use_hrr_hopfield=True,
        use_three_factor=True,
        use_f2_damped_so2_chord=True,
        max_cycles=2,
    )
    torch.manual_seed(211)
    model = StandaloneHolographicBrainModel(cfg)
    model.train()
    sd_init = {k: v.clone() for k, v in model.state_dict().items()}

    fm8 = torch.tensor([17] * 6 + [18] * 6, dtype=torch.long)
    p0_m = fm8 == 17
    p1_m = fm8 == 18
    b0 = _make_batch(12, seed=213, fm8_ids=fm8)
    b1 = _make_batch(12, seed=217, fm8_ids=fm8)
    g = torch.Generator().manual_seed(219)
    y0_clean = torch.randn((12, 6), generator=g, dtype=torch.float32) * 0.05

    def _run_t0_mat_t1(b0_in, b1_in, y0_in):
        model.load_state_dict(sd_init, strict=True)
        model.zero_grad(set_to_none=True)
        pi_before = model.layer_precision.detach().clone()
        var_before = model.pc_err_var_ema.detach().clone()
        with _NoHostSyncDispatch() as guard:
            o0 = model.forward_session(b0_in, state=None)
            st_m = model.step_matured(
                o0["state"],  # type: ignore[arg-type]
                matured_targets=y0_in,
                matured_preds=o0["alpha"].detach(),  # type: ignore[union-attr]
                asset_ids=b0_in["asset_ids"],
            )
            o1 = model.forward_session(b1_in, state=st_m)
        assert not guard.hits, f"F2 FM-8 t0->step_matured->t1 host syncs: {guard.hits}"
        assert torch.equal(model.layer_precision, pi_before), "layer_precision mutated under FM-8!"
        assert torch.equal(model.pc_err_var_ema, var_before), "pc_err_var_ema mutated under FM-8!"
        assert "last_pc_sq_err" not in o0["state"], "mixed last_pc_sq_err stored under FM-8!"  # type: ignore[operator]
        return {k: o1[k][p0_m].detach().clone() for k in ("alpha", "quantiles", "final_hidden")}

    ref = _run_t0_mat_t1(b0, b1, y0_clean)
    for label, val in (("finite_+500", 500.0), ("hostile_NaN", float("nan"))):
        y0_bad = y0_clean.clone()
        y0_bad[p1_m] = val
        bad = _run_t0_mat_t1(
            _poison_partition(b0, p1_m, val),
            _poison_partition(b1, p1_m, val),
            y0_bad,
        )
        for k in ref:
            _assert_zero_ulp(ref[k], bad[k], f"R2 F2 step_matured {label} {k}")


def test_r3_f1_fm8_step_matured_clock_isolation_1d_dt_and_p0_8_ortho() -> None:
    dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
    )

    # 1) #313 Defect 3: FM-8 step_matured clock count isolation (6 US alone vs 6 US + 14 CN)
    torch.manual_seed(223)
    m_f1 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(**dims, use_f1_semigroup_clock=True, f1_clock_mode="calendar")
    )
    m_f1.eval()

    b20_t0 = _make_batch(
        20,
        seed=227,
        fm8_ids=torch.tensor([17] * 6 + [18] * 14, dtype=torch.long),
        dt_days=torch.tensor([3.0] * 6 + [1.0] * 14, dtype=torch.float32),
    )
    b20_t1 = _make_batch(
        20,
        seed=229,
        fm8_ids=torch.tensor([17] * 6 + [18] * 14, dtype=torch.long),
        dt_days=torch.tensor([3.0] * 6 + [1.0] * 14, dtype=torch.float32),
    )
    b6_t0 = {k: v[:6].clone() for k, v in b20_t0.items()}
    b6_t1 = {k: v[:6].clone() for k, v in b20_t1.items()}
    g = torch.Generator().manual_seed(233)
    y20 = torch.randn((20, 6), generator=g, dtype=torch.float32) * 0.1
    y6 = y20[:6].clone()

    with torch.no_grad():
        o6_0 = m_f1.forward_session(b6_t0, state=None)
        st6_1 = m_f1.step_matured(o6_0["state"], matured_batch=b6_t0, matured_targets=y6)  # type: ignore[arg-type]
        o6_1 = m_f1.forward_session(b6_t1, state=st6_1)

        o20_0 = m_f1.forward_session(b20_t0, state=None)
        st20_1 = m_f1.step_matured(o20_0["state"], matured_batch=b20_t0, matured_targets=y20)  # type: ignore[arg-type]
        o20_1 = m_f1.forward_session(b20_t1, state=st20_1)

    m_us_6 = st6_1["mem_3_fm8"][17]  # type: ignore[index]
    m_us_20 = st20_1["mem_3_fm8"][17]  # type: ignore[index]
    for mk in ("M_fast", "M_med", "M_slow"):
        diff_m = (m_us_6[mk] - m_us_20[mk]).abs().max().item()
        assert diff_m < 1e-6, f"R3 F1 FM-8 clock dilution on {mk}: {diff_m:.3e}"
    diff_a = (o6_1["alpha"] - o20_1["alpha"][:6]).abs().max().item()  # type: ignore[operator, index]
    assert diff_a < 1e-6, f"R3 F1 FM-8 clock dilution on t=1 alpha: {diff_a:.3e}"

    # Hostile NaN/+500 on CN partition dt_days must give 0-ULP parity on US partition
    b20_nan = dict(b20_t0)
    dt_nan = b20_t0["session_dt_days"].clone()
    dt_nan[6:] = float("nan")
    b20_nan["session_dt_days"] = dt_nan
    with torch.no_grad():
        o20n_0 = m_f1.forward_session(b20_nan, state=None)
        st20n_1 = m_f1.step_matured(o20n_0["state"], matured_batch=b20_nan, matured_targets=y20)  # type: ignore[arg-type]
        o20n_1 = m_f1.forward_session(b20_t1, state=st20n_1)
    _assert_zero_ulp(
        o20_1["alpha"][:6],  # type: ignore[index]
        o20n_1["alpha"][:6],  # type: ignore[index]
        "R3 F1 FM-8 CN NaN dt vs CN clean dt",
    )

    # 2) #313 Defect 4: 1-element 1D session_dt_days & realized_vol expand without shape crash
    b_1d = _make_batch(8, seed=239)
    b_1d["session_dt_days"] = torch.tensor([2.5], dtype=torch.float32)
    b_0d = dict(b_1d, session_dt_days=torch.tensor(2.5, dtype=torch.float32))
    with torch.no_grad():
        st_1d = m_f1.step_matured(
            m_f1.forward_session(b_1d, state=None)["state"],  # type: ignore[arg-type]
            matured_batch=b_1d,
            matured_targets=torch.ones((8, 6)),
        )
        st_0d = m_f1.step_matured(
            m_f1.forward_session(b_0d, state=None)["state"],  # type: ignore[arg-type]
            matured_batch=b_0d,
            matured_targets=torch.ones((8, 6)),
        )
    _assert_zero_ulp(
        st_1d["mem_3_state"]["B_fast"],  # type: ignore[index]
        st_0d["mem_3_state"]["B_fast"],  # type: ignore[index]
        "R3 F1 1-elem 1D session_dt_days vs 0D",
    )
    m_vol = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(**dims, use_f1_semigroup_clock=True, f1_clock_mode="vol_bounded")
    )
    b_v1 = dict(b_1d, realized_vol=torch.tensor([0.04], dtype=torch.float32))
    b_v0 = dict(b_1d, realized_vol=torch.tensor(0.04, dtype=torch.float32))
    clk_v1 = m_vol._resolve_f1_clock_at(
        b_v1, n_assets=8, device=torch.device("cpu"), dtype=torch.float32
    )
    clk_v0 = m_vol._resolve_f1_clock_at(
        b_v0, n_assets=8, device=torch.device("cpu"), dtype=torch.float32
    )
    _assert_zero_ulp(clk_v1, clk_v0, "R3 F1 1-elem 1D realized_vol vs 0D")
    # Direct CausalThreeMemoryBank.update with 1-elem 1D clock_a_t
    u_1d, _ = m_f1.memory_bank.update(
        torch.zeros((8, 32)),
        st_0d["mem_3_state"],  # type: ignore[arg-type]
        asset_ids=b_1d["asset_ids"],
        write_mask=torch.zeros((8,)),
        clock_a_t=torch.tensor([2.5]),
        detach_state=True,
    )
    u_0d, _ = m_f1.memory_bank.update(
        torch.zeros((8, 32)),
        st_0d["mem_3_state"],  # type: ignore[arg-type]
        asset_ids=b_1d["asset_ids"],
        write_mask=torch.zeros((8,)),
        clock_a_t=torch.tensor(2.5),
        detach_state=True,
    )
    _assert_zero_ulp(u_1d["B_fast"], u_0d["B_fast"], "R3 bank.update 1D clock_a_t vs 0D")

    # 3) #307 P0-8: per-asset squared cosine mem_ortho_loss catches +/-1 collinearity
    torch.manual_seed(241)
    bank = CausalThreeMemoryBank(
        hidden_dim=16, n_heads=2, context_dim=6, use_f1_semigroup_clock=True
    )
    bank.eval()
    g_o = torch.Generator().manual_seed(243)
    base_b = torch.randn((4, 16), generator=g_o, dtype=torch.float32) * 3.0
    s_m = torch.tensor([1.0, 1.0, -1.0, -1.0]).unsqueeze(-1)
    s_s = torch.tensor([1.0, -1.0, 1.0, -1.0]).unsqueeze(-1)
    z_m = torch.zeros((2, 8, 8), dtype=torch.float32)
    aids4 = torch.arange(4, dtype=torch.long)
    st_col = {
        "M_fast": z_m.clone(),
        "M_med": z_m.clone(),
        "M_slow": z_m.clone(),
        "B_fast": base_b.clone(),
        "B_med": base_b * s_m,
        "B_slow": base_b * s_s,
        "asset_ids": aids4,
        "write_count": torch.full((4,), 100.0, dtype=torch.float32),
        "last_shock_z": torch.zeros(()),
    }
    x4 = torch.ones((4, 16), dtype=torch.float32)
    with torch.no_grad():
        _, _, d_o = bank.read(x4, st_col, asset_ids=aids4)
    # Signed means cancel to ~0.0, while true per-asset squared collinearity mem_ortho_loss == 1.0!
    assert abs(d_o["cos_fm"].item()) < 1e-4
    assert abs(d_o["cos_fs"].item()) < 1e-4
    assert abs(d_o["cos_ms"].item()) < 1e-4
    ortho_val = d_o["mem_ortho_loss"].item()
    assert ortho_val > 0.99, (
        f"P0-8 regression: +/-1 collinear memories yielded mem_ortho_loss={ortho_val}"
    )


def test_r4_f5_tabm_mini_ddp_unused_params_and_direct_fm8_unit_m8() -> None:
    base_dims = dict(
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=6,
        news_dim=6,
        charts_dim=8,
        physics_dim=8,
        context_dim=6,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=32,
        max_loops=2,
        num_experts=4,
        n_landmarks=8,
        tabm_k=4,
    )
    torch.manual_seed(251)
    m_f5 = build_mars_titan_f5_apex_agentic(
        MarsTitanF5Config(
            **base_dims,
            use_f5_tabm_mini_head=True,
            f5_tabm_mini_k=4,
            f5_tabm_mini_bottleneck=16,
        )
    )
    m_f5.train()
    fm8 = torch.tensor([17] * 6 + [18] * 6, dtype=torch.long)
    p0_m = fm8 == 17
    p1_m = fm8 == 18
    b_clean = _make_batch(12, seed=257, fm8_ids=fm8)

    # 1) DDP(find_unused_parameters=False): whitened_head alpha params get finite 0 grad
    for loss_key in ("alpha", "pred_return", "tabm_mini_members"):
        m_f5.zero_grad(set_to_none=True)
        out = m_f5.forward_session(b_clean)
        loss = out[loss_key].pow(2).mean()  # type: ignore[union-attr]
        loss.backward()
        for pname in (
            "core.head.whitened_head.ortho_r",
            "core.head.whitened_head.ortho_s",
            "core.head.whitened_head.alpha_head.weight",
            "core.head.whitened_head.alpha_head.bias",
        ):
            param = dict(m_f5.named_parameters())[pname]
            assert param.grad is not None, (
                f"DDP unused-param hazard: {pname}.grad is None when backpropping {loss_key}"
            )
            assert torch.isfinite(param.grad).all(), f"Non-finite grad on {pname}"
            assert param.grad.abs().max().item() == 0.0, f"Non-zero drift grad on {pname}"

    # 2) Hostile NaN on p1_m still keeps 0 NaN grads across ALL model params (including anchor!)
    m_f5.zero_grad(set_to_none=True)
    o_bad = m_f5.forward_session(_poison_partition(b_clean, p1_m, float("nan")))
    o_bad["alpha"][p0_m].pow(2).mean().backward()  # type: ignore[index]
    nan_params = [
        n
        for n, p in m_f5.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not nan_params, f"F5 TabM-mini DDP anchor produced NaN grads: {nan_params[:6]}"

    # 3) M8 Direct multi-partition unit test on _F5TabMMiniHead (kills FM-8 demean drop)
    torch.manual_seed(263)
    head = _F5TabMMiniHead(hidden_dim=32, n_horizons=6, k=4, bottleneck=16)
    head.train()
    g = torch.Generator().manual_seed(269)
    h_clean = torch.randn((12, 32), generator=g, dtype=torch.float32)

    def _run_head(h_in: torch.Tensor):
        head.zero_grad(set_to_none=True)
        h_req = h_in.clone().detach().requires_grad_(True)
        a_m, mem, std = head(h_req, fm8_partition_ids=fm8)
        mem[p0_m].pow(2).mean().backward()
        p_grads = {
            n: p.grad.detach().clone() for n, p in head.named_parameters() if p.grad is not None
        }
        return (
            a_m[p0_m].detach().clone(),
            mem[p0_m].detach().clone(),
            std[p0_m].detach().clone(),
            h_req.grad[p0_m].detach().clone(),
            p_grads,
        )

    a_ref, m_ref, s_ref, gh_ref, gp_ref = _run_head(h_clean)
    for label, val in (("finite_+500", 500.0), ("hostile_NaN", float("nan"))):
        h_bad = h_clean.clone()
        h_bad[p1_m] = val
        a_b, m_b, s_b, gh_b, gp_b = _run_head(h_bad)
        _assert_zero_ulp(a_ref, a_b, f"M8 _F5TabMMiniHead {label} alpha")
        _assert_zero_ulp(m_ref, m_b, f"M8 _F5TabMMiniHead {label} members")
        _assert_zero_ulp(s_ref, s_b, f"M8 _F5TabMMiniHead {label} std")
        _assert_zero_ulp(gh_ref, gh_b, f"M8 _F5TabMMiniHead {label} dh0")
        for n in gp_ref:
            assert torch.isfinite(gp_b[n]).all(), f"M8 _F5TabMMiniHead {label} NaN grad on {n}"
            _assert_zero_ulp(gp_ref[n], gp_b[n], f"M8 _F5TabMMiniHead {label} grad {n}")

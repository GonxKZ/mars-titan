"""Hostile Unit, Invariant & Synthetic Calm+Crash Paired Learning Suite for Wave 3D F4 Pieces.

Covers every `#863` + `#794` + `#810` + `#824` + `#842` + `#859` gate:
- Static AST hygiene (`0` bare asserts, `0` hot syncs, `0` FP16/BF16, `0` in-forward mutations).
- Strict IEEE-754 FP32/FP64 fail-closed enforcement (`#1934`).
- `F4CleanCausal26ToolArsenalBank`: 26 clean active US tools, 6 fail-closed ERA_ABSENT, `T05`/`T10`/
  `T11`/`T12`/`T19`/`T27`/`T29`/`T32` defect cures, `0-ULP` causal cut-test, `0-ULP` FM-8 isolation.
- `F4Domain8PrecisionConsensus`: calm-to-crash reallocation `> 0.30` (vs `8.3e-17` scalar cancel!),
  simplex conservation, live zero-init gradient, `0-ULP` OFF.
- `F4FourSuperDomainSwiGLUToolMLP`: rank `> 16` proof, pure `forward()` (`0` buffer mutation),
  `∂L/∂theta != 0` on all 26 eligible tools & exact `0.0` on 6 ERA_ABSENT (`#824 §5.4.1`), chunk
  invariance, `m_eff = K` GRPO-LOTO, `FM-8` `0-ULP`, `0-ULP` OFF, `O(N)` scaling at `N = 4,096`.
- `F4PrunedInnerToolboxGate`: exact `0` calls and `0.0` weight on legacy `T3..T8`, `0-ULP` OFF.
- `F4ContractiveETD4RKCell`: `20-sigma` global contraction (`mu_2 < 0`), `100-sigma` norm bound,
  `dt = 0` exact right-derivative, `ETD4RK(1)` vs `ETD4RK(8)` accuracy, dispersion-preserving
  SmoothSoftCap, exact `2x2` Birkhoff `mHC-lite`, full gradient reachability, `0-ULP` OFF.
- Synthetic Calm + Crash multi-regime paired learning test proving lower OOS MSE and higher
  overall + crash-regime OOS RankIC vs Legacy-Defect F4 baseline.
"""

from __future__ import annotations

import ast
import math
import pathlib

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn
from torch.nn import functional as F

import mars_titan.v15.families.wave3d_f4_arch_learning_pieces as f4p  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_bitwise_equal(a: Tensor, b: Tensor, msg: str = "") -> None:
    """Bit-exact float32/float64 equality distinguishing `+0.0` vs `-0.0` and `0-ULP`."""
    assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape} ({msg})"
    assert a.dtype == b.dtype, f"dtype mismatch {a.dtype} vs {b.dtype} ({msg})"
    if a.dtype == torch.float32:
        assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)), (
            f"not 0-ULP bitwise equal (max diff={(a - b).abs().max().item():.3e}): {msg}"
        )
    elif a.dtype == torch.float64:
        assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)), (
            f"not 0-ULP bitwise equal (max diff={(a - b).abs().max().item():.3e}): {msg}"
        )
    else:
        assert torch.equal(a, b), f"not equal: {msg}"


def _make_realistic_prices(n: int, seed: int = 42, *, crash: bool = False) -> dict[str, Tensor]:
    """Generate realistic synthetic US Mode-A equity panel `[N, 16]` + auxiliary features."""
    g = torch.Generator().manual_seed(seed)
    vol_base = (0.045 if crash else 0.018) * torch.exp(0.35 * torch.randn(n, generator=g))
    vol = vol_base.clamp(0.005, 0.25)
    mkt_shock = (-0.06 if crash else 0.003) + 0.01 * torch.randn(1, generator=g)
    r1 = mkt_shock + vol * torch.randn(n, generator=g)
    r5 = r1 + vol * math.sqrt(4.0) * torch.randn(n, generator=g)
    r20 = r5 + vol * math.sqrt(15.0) * torch.randn(n, generator=g)
    gap = 0.4 * r1 + 0.3 * vol * torch.randn(n, generator=g)
    oc = r1 - gap
    hl = (oc.abs() + 0.9 * vol * torch.rand(n, generator=g) + 0.4 * vol).clamp_min(1e-3)

    # Realistic ADV USD from $10M to $10B (`log_adv in [16.1, 23.0]`)
    log_adv = 16.1 + 6.9 * torch.rand(n, generator=g)
    adv_usd = torch.exp(log_adv)
    log_vol = log_adv + 0.65 * torch.randn(n, generator=g)

    def _cs_z(v: Tensor) -> Tensor:
        return ((v - v.mean()) / v.std(unbiased=False).clamp_min(1e-6)).clamp(-5.0, 5.0)

    prices = torch.stack(
        (
            r1,
            r5,
            r20,
            oc,
            hl,
            gap,
            vol,
            _cs_z(r1),
            _cs_z(r5),
            _cs_z(r20),
            _cs_z(vol),
            _cs_z(log_adv),
            _cs_z(log_vol),
            (r1 / vol).clamp(-6.0, 6.0),
            (r5 / (vol * math.sqrt(5.0))).clamp(-6.0, 6.0),
            (r20 / (vol * math.sqrt(20.0))).clamp(-6.0, 6.0),
        ),
        dim=-1,
    ).to(torch.float32)

    upper_w = hl * (0.1 + 0.4 * torch.rand(n, generator=g))
    lower_w = hl * (0.1 + 0.4 * torch.rand(n, generator=g))
    body = oc.abs()
    clv = (2.0 * oc / hl.clamp_min(1e-3)).clamp(-1.0, 1.0)
    charts = torch.stack((upper_w, lower_w, body, clv), dim=-1).to(torch.float32)
    rmt = torch.randn(n, 4, generator=g, dtype=torch.float32)
    phys = torch.randn(n, 4, generator=g, dtype=torch.float32)
    macro_val = 2.5 if crash else -0.4
    macro = torch.full((n, 4), macro_val, dtype=torch.float32)
    cost_2x = torch.full((n,), 0.0015, dtype=torch.float32)
    ctx = torch.randn(n, 12, generator=g, dtype=torch.float32) * 0.4
    ctx[:, 0] = macro_val
    return {
        "prices": prices,
        "adv_usd": adv_usd.to(torch.float32),
        "cost_2x": cost_2x,
        "charts": charts,
        "rmt_loadings": rmt,
        "physics_v4": phys,
        "macro": macro,
        "ctx": ctx,
    }


def _spearman_rank_ic(pred: Tensor, target: Tensor) -> float:
    """Exact Spearman RankIC on 1D CPU FP64 tensors."""
    p = pred.detach().to(torch.float64).reshape(-1)
    y = target.detach().to(torch.float64).reshape(-1)
    rp = torch.argsort(torch.argsort(p)).to(torch.float64)
    ry = torch.argsort(torch.argsort(y)).to(torch.float64)
    rp = rp - rp.mean()
    ry = ry - ry.mean()
    den = (rp.norm() * ry.norm()).clamp_min(1e-12)
    return float((rp * ry).sum() / den)


# ---------------------------------------------------------------------------
# 1. Static AST Hygiene & Strict IEEE-754 Policy Gates
# ---------------------------------------------------------------------------


def test_ast_hygiene_zero_bare_asserts_zero_hot_syncs_zero_bf16() -> None:
    """Verify module has 0 bare asserts, 0 hot syncs, 0 forbidden dtypes, 0 forward muts."""
    src_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3d_f4_arch_learning_pieces.py"
    )
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts in production code at lines {bare_asserts}"

    forbidden_dtype_attrs = {"float16", "bfloat16", "half", "bfloat16_"}
    dtype_hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_dtype_attrs:
            dtype_hits.append((node.lineno, node.attr))
    assert dtype_hits == [], f"Forbidden low-precision dtype references: {dtype_hits}"

    hot_sync_methods = {"item", "cpu", "numpy", "tolist", "unique", "synchronize"}
    sync_hits: list[tuple[str, int, str]] = []
    in_forward_muts: list[tuple[str, int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "forward":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in hot_sync_methods:
                        sync_hits.append((node.name, sub.lineno, sub.func.attr))
                    if sub.func.attr == "copy_" and isinstance(sub.func.value, ast.Attribute):
                        if sub.func.value.attr in {"_balance_bias", "_domain_ema"}:
                            in_forward_muts.append((node.name, sub.lineno, sub.func.value.attr))
        if isinstance(node, ast.FunctionDef) and node.name == "_legal_fm8_row_mask":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "bool"
                ):
                    sync_hits.append((node.name, sub.lineno, "bool(tensor)"))
    assert sync_hits == [], f"Hot-path host syncs found inside forward()/helpers: {sync_hits}"
    assert in_forward_muts == [], f"In-forward state mutation detected: {in_forward_muts}"


@pytest.mark.parametrize("bad_dtype", [torch.bfloat16, torch.float16])
def test_strict_ieee_fp32_fp64_rejects_bf16_fp16(bad_dtype: torch.dtype) -> None:
    """Every piece must reject BF16 and FP16 fail-closed (`#1934`)."""
    n, d, c = 16, 32, 12
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        bank(torch.randn(n, 16, dtype=bad_dtype), torch.randn(n, d, dtype=torch.float32))

    cons = f4p.F4Domain8PrecisionConsensus(f4p.F4Domain8ConsensusConfig(hidden_dim=d, ctx_dim=c))
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        cons(
            torch.randn(n, 8, d, dtype=bad_dtype),
            torch.full((n, 8), 0.125),
            torch.arange(8).unsqueeze(0).expand(n, 8),
            torch.randn(n, c),
        )

    mlp = f4p.F4FourSuperDomainSwiGLUToolMLP(f4p.F4SuperDomainMLPConfig(hidden_dim=d, ctx_dim=c))
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        mlp(
            torch.randn(n, d, dtype=bad_dtype),
            torch.randn(n, 32),
            torch.ones(n, 32),
            torch.randn(n, c),
        )

    gate = f4p.F4PrunedInnerToolboxGate(f4p.F4PrunedToolboxConfig(hidden_dim=d, ctx_dim=c))
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        gate(torch.randn(n, d, dtype=bad_dtype), torch.randn(n, c), [lambda x, _c: x] * 10)

    cell = f4p.F4ContractiveETD4RKCell(f4p.F4ContractiveETD4RKConfig(hidden_dim=d, drive_dim=d))
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        cell(torch.randn(n, d, dtype=bad_dtype), torch.randn(n, d))


def test_strict_bool_mask_blocks_nan_to_true_and_2d_broadcast() -> None:
    """Proactive `T04-P0-01` hardening: reject float-NaN -> True mask casts and `(N, 1)` masks."""
    n, d = 16, 32
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))
    p = torch.randn(n, 16)
    h = torch.randn(n, d)
    bad_nan_mask = torch.ones(n, dtype=torch.float32)
    bad_nan_mask[0] = float("nan")
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_DTYPE_ERROR"):
        bank(p, h, valid_mask=bad_nan_mask)
    with pytest.raises(ValueError, match="STRICT_BOOL_MASK_SHAPE_ERROR"):
        bank(p, h, valid_mask=torch.ones(n, 1, dtype=torch.bool))
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_DTYPE_ERROR"):
        bank(p, h, fundamentals=torch.randn(n, 4), fundamentals_observed=bad_nan_mask)
    with pytest.raises(ValueError, match="fm8_partition_ids must have shape"):
        bank(p, h, fm8_partition_ids=torch.full((n, 1), 17, dtype=torch.long))


# ---------------------------------------------------------------------------
# 2. Piece 1: `F4CleanCausal26ToolArsenalBank` Hostile Tests
# ---------------------------------------------------------------------------


def test_clean_26tool_bank_all_26_active_non_degenerate_and_6_era_absent() -> None:
    """Verify exact 26 active clean US tools, 6 fail-closed ERA_ABSENT, and every defect cure."""
    n, d = 128, 64
    data = _make_realistic_prices(n, seed=101)
    h = torch.randn(n, d, generator=torch.Generator().manual_seed(102))
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))

    out = bank(
        data["prices"],
        h,
        adv_usd=data["adv_usd"],
        cost_2x=data["cost_2x"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        physics_v4=data["physics_v4"],
        macro=data["macro"],
    )
    sig = out["sig_32"]
    elig = out["eligible_mask"]
    active = out["active_mask_32"]

    assert torch.isfinite(sig).all()
    assert int(active.sum().item()) == f4p.US_MODE_A_ACTIVE_COUNT == 26
    # T21..T26 (indices 20..25) strictly fail-closed 0.0; T27 (index 26) ALIVE!
    assert torch.equal(active[20:26], torch.zeros(6))
    assert float(active[26].item()) == 1.0
    assert torch.equal(sig[:, 20:26], torch.zeros(n, 6))
    assert torch.equal(elig[:, 20:26], torch.zeros(n, 6))

    active_idx = [i for i in range(32) if i not in range(20, 26)]
    assert len(active_idx) == 26
    for idx in active_idx:
        col = sig[:, idx]
        assert float(col.std(unbiased=False).item()) > 0.15, (
            f"Tool T{idx + 1:02d} (idx {idx}) collapsed: std={col.std().item():.4e}"
        )

    # Specific LIVE `bank(...)["sig_32"]` defect kills (kills M02/M03/M04 shadow mutants!):
    # (a) M02 (`T05`): varying `z_adv` with fixed `r1` and `$100M..$10B` `adv_usd` MUST shift T05!
    p_adv_flip = data["prices"].clone()
    p_adv_flip[:, 11] = -p_adv_flip[:, 11]
    out_adv_flip = bank(
        p_adv_flip,
        h,
        adv_usd=data["adv_usd"].clamp_min(1e8),
        cost_2x=data["cost_2x"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        physics_v4=data["physics_v4"],
        macro=data["macro"],
    )
    out_adv_hi = bank(
        data["prices"],
        h,
        adv_usd=data["adv_usd"].clamp_min(1e8),
        cost_2x=data["cost_2x"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        physics_v4=data["physics_v4"],
        macro=data["macro"],
    )
    assert (
        float((out_adv_flip["sig_32"][:, 4] - out_adv_hi["sig_32"][:, 4]).abs().max().item()) > 0.50
    )

    # (b) T10 responds to daily log_vol surprise even when adv_usd is identical
    prices_vol_shock = data["prices"].clone()
    prices_vol_shock[:, 12] = prices_vol_shock[:, 12] + 2.0 * torch.sign(data["prices"][:, 0])
    out_vs = bank(
        prices_vol_shock,
        h,
        adv_usd=data["adv_usd"],
        cost_2x=data["cost_2x"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        physics_v4=data["physics_v4"],
        macro=data["macro"],
    )
    assert float((out_vs["sig_32"][:, 9] - sig[:, 9]).abs().max().item()) > 0.40

    # (c) M03 (`T11`): live `sig[:, 10]` must correlate strongly with signed directional edge
    #     AND respond when `cost_2x` rises (kills 50x `* 0.02` unsigned/all-negative bug!)
    r1 = data["prices"][:, 0]
    r5 = data["prices"][:, 1]
    vol = data["prices"][:, 6].abs().clamp_min(1e-3)
    edge_dir = (0.5 * r1 + 0.5 * (r5 / math.sqrt(5.0))) / (vol + 5e-3)
    assert _spearman_rank_ic(sig[:, 10], edge_dir) > 0.85
    out_hi_cost = bank(
        data["prices"],
        h,
        adv_usd=data["adv_usd"],
        cost_2x=torch.full_like(data["cost_2x"], 0.025),
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        physics_v4=data["physics_v4"],
        macro=data["macro"],
    )
    assert float((out_hi_cost["sig_32"][:, 10] - sig[:, 10]).abs().max().item()) > 0.25

    # (d) M04 (`T19`): live `sig[:, 18]` must match horizon-normalized bipower jump proxy (>0.95)
    #     rather than the unnormalized `r1^2 - |r5|*|r20|` 25x-mismatched formula!
    r20 = data["prices"][:, 2]
    bv = 0.5 * math.pi * (r5.abs() / math.sqrt(5.0)) * (r20.abs() / math.sqrt(20.0))
    t19_norm_oracle = (r1 * r1 - bv) / (vol * vol + 1e-5)
    assert _spearman_rank_ic(sig[:, 18], t19_norm_oracle) > 0.95

    # (e) T12, T27, T29 all strictly alive (std > 0.25) even under constant broadcast macro!
    for dead_cured_idx in (11, 26, 28):
        assert float(sig[:, dead_cured_idx].std().item()) > 0.25


def test_clean_26tool_bank_causal_cut_test_and_fm8_zero_ulp() -> None:
    """Verify 0-ULP causal cut-test, 0-ULP FM-8 isolation, unknown-pid fail-closed & 0-ULP OFF."""
    n, d = 60, 32
    data = _make_realistic_prices(n, seed=202)
    h = torch.randn(n, d, generator=torch.Generator().manual_seed(203))
    pid = torch.cat(
        (
            torch.full((20,), 17, dtype=torch.long),
            torch.full((20,), 18, dtype=torch.long),
            torch.full((20,), 52, dtype=torch.long),
        )
    )
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))

    base = bank(
        data["prices"],
        h,
        adv_usd=data["adv_usd"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        macro=data["macro"],
        fm8_partition_ids=pid,
    )

    # Perturb partitions 18 & 52 violently (+1e4 and NaN!) -> partition 17 MUST be 0-ULP identical!
    p_pert = data["prices"].clone()
    h_pert = h.clone()
    adv_pert = data["adv_usd"].clone()
    p_pert[20:40] = p_pert[20:40] + 1e4
    p_pert[40:60, 0] = float("nan")
    h_pert[20:40] = h_pert[20:40] - 5e3
    h_pert[40:60, 0] = float("inf")
    adv_pert[20:40] = adv_pert[20:40] * 1e3

    pert = bank(
        p_pert,
        h_pert,
        adv_usd=adv_pert,
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        macro=data["macro"],
        fm8_partition_ids=pid,
    )
    _assert_bitwise_equal(base["sig_32"][:20], pert["sig_32"][:20], "FM-8 partition 17 isolation")
    _assert_bitwise_equal(
        base["eligible_mask"][:20], pert["eligible_mask"][:20], "FM-8 partition 17 elig"
    )
    assert torch.isfinite(pert["sig_32"]).all()

    # Causal cut-test: corrupt inactive/masked rows with NaN/Inf -> active rows 0-ULP identical!
    vm = torch.ones(n, dtype=torch.bool)
    vm[50:] = False
    clean_cut = bank(data["prices"], h, fm8_partition_ids=pid, valid_mask=vm)
    p_future = data["prices"].clone()
    p_future[50:] = float("nan")
    h_future = h.clone()
    h_future[50:] = float("inf")
    corrupt_cut = bank(p_future, h_future, fm8_partition_ids=pid, valid_mask=vm)
    _assert_bitwise_equal(
        clean_cut["sig_32"][:50], corrupt_cut["sig_32"][:50], "Causal cut-test NaN/Inf isolation"
    )
    assert torch.equal(corrupt_cut["sig_32"][50:], torch.zeros(10, 32))

    # Unknown FM-8 pid=99/0 masks to 0.0 by default (zero-sync G2!) & raises under explicit "raise"
    pid_bad = pid.clone()
    pid_bad[55:] = 99
    with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_CODE"):
        f4p.validate_fm8_partition_ids_strict(pid_bad, n)
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_IDS"):
        bank(data["prices"], h, fm8_partition_ids=pid_bad, unknown_fm8_policy="raise")
    out_bad = bank(
        data["prices"],
        h,
        adv_usd=data["adv_usd"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        macro=data["macro"],
        fm8_partition_ids=pid_bad,
    )
    assert torch.equal(out_bad["sig_32"][55:], torch.zeros(5, 32))
    assert torch.equal(out_bad["eligible_mask"][55:], torch.zeros(5, 32))
    _assert_bitwise_equal(
        base["sig_32"][:20], out_bad["sig_32"][:20], "Unknown pid vs legal pid 17"
    )

    # 0-ULP OFF mode
    bank_off = f4p.F4CleanCausal26ToolArsenalBank(
        f4p.F4Clean26ToolConfig(enabled=False, hidden_dim=d)
    )
    out_off = bank_off(data["prices"], h)
    assert torch.equal(out_off["sig_32"], torch.zeros(n, 32))
    assert torch.equal(out_off["eligible_mask"], torch.zeros(n, 32))


# ---------------------------------------------------------------------------
# 3. Piece 2: `F4Domain8PrecisionConsensus` Hostile Tests
# ---------------------------------------------------------------------------


def test_domain8_precision_consensus_reallocation_vs_scalar_cancellation() -> None:
    """Prove calm->crash reallocation > 0.30 (vs scalar C->1 exact cancellation 8.3e-17!)."""
    n, k, d, c = 16, 8, 64, 12
    g = torch.Generator().manual_seed(303)
    h_routed = torch.randn(n, k, d, generator=g)
    prior_w = (
        torch.tensor([0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05]).unsqueeze(0).expand(n, k)
    )
    # One routed tool from each of the 8 Arsenal domains (0, 4, 8, 12, 16, 20, 24, 28)
    tool_idx = torch.arange(0, 32, 4, dtype=torch.long).unsqueeze(0).expand(n, k)

    # First demonstrate scalar C->1 cancellation is exact ~0
    ctx_calm = torch.zeros(n, c)
    ctx_calm[:, 0] = -1.5
    ctx_crash = torch.zeros(n, c)
    ctx_crash[:, 0] = +2.8
    lv_h_const = torch.randn(n, k, generator=g) * 0.5
    w_sc_calm = torch.softmax(
        torch.log(prior_w.to(torch.float64)) - (lv_h_const.to(torch.float64) - 1.5), dim=-1
    )
    w_sc_crash = torch.softmax(
        torch.log(prior_w.to(torch.float64)) - (lv_h_const.to(torch.float64) + 2.8), dim=-1
    )
    assert float((w_sc_calm - w_sc_crash).abs().max().item()) < 1e-14

    # Now test F4Domain8PrecisionConsensus with domain-differentiated regime weights
    cons = f4p.F4Domain8PrecisionConsensus(
        f4p.F4Domain8ConsensusConfig(hidden_dim=d, ctx_dim=c, zero_init_ctx=False)
    )
    with torch.no_grad():
        cons.var_ctx_proj.weight.zero_()
        # Domain 0 (Trend) gets high logvar in crash; Domain 4 (Risk) gets low logvar in crash
        cons.var_ctx_proj.weight[0, 0] = +0.85
        cons.var_ctx_proj.weight[4, 0] = -0.85

    out_calm = cons(h_routed, prior_w, tool_idx, ctx_calm)
    out_crash = cons(h_routed, prior_w, tool_idx, ctx_crash)
    max_shift = float((out_calm["w_prec"] - out_crash["w_prec"]).abs().max().item())
    assert max_shift > 0.30, f"Expected calm->crash shift > 0.30; got {max_shift:.4f}"
    # Trend weight drops, tail-risk weight rises in crash!
    assert float(out_crash["w_prec"][:, 0].mean().item()) < float(
        out_calm["w_prec"][:, 0].mean().item()
    )
    assert float(out_crash["w_prec"][:, 4].mean().item()) > float(
        out_calm["w_prec"][:, 4].mean().item()
    )
    assert torch.allclose(out_crash["w_prec"].sum(dim=-1), torch.ones(n), atol=1e-6)

    # Zero-init ctx STILL receives live gradient on step 1!
    cons_z = f4p.F4Domain8PrecisionConsensus(
        f4p.F4Domain8ConsensusConfig(hidden_dim=d, ctx_dim=c, zero_init_ctx=True)
    )
    out_z = cons_z(h_routed, prior_w, tool_idx, ctx_crash)
    loss_z = (out_z["h_consensus"] ** 2).mean()
    loss_z.backward()
    assert cons_z.var_ctx_proj.weight.grad is not None
    assert float(cons_z.var_ctx_proj.weight.grad.abs().sum().item()) > 1e-6

    # 0-ULP OFF mode
    cons_off = f4p.F4Domain8PrecisionConsensus(
        f4p.F4Domain8ConsensusConfig(enabled=False, hidden_dim=d, ctx_dim=c)
    )
    out_off = cons_off(h_routed, prior_w, tool_idx, ctx_crash)
    _assert_bitwise_equal(out_off["w_prec"], prior_w, "Consensus OFF weights")
    _assert_bitwise_equal(
        out_off["h_consensus"],
        (prior_w.unsqueeze(-1) * h_routed).sum(dim=1),
        "Consensus OFF h_consensus",
    )


# ---------------------------------------------------------------------------
# 4. Piece 3: `F4FourSuperDomainSwiGLUToolMLP` Hostile Tests
# ---------------------------------------------------------------------------


def test_four_super_domain_mlp_rank_above_16_pure_forward_and_gradients() -> None:
    """Prove rank > 16, pure forward(), 26/26 live grad & exact 0.0 grad on 6 ERA_ABSENT."""
    n, d, c = 256, 128, 12
    data = _make_realistic_prices(n, seed=404)
    h = torch.randn(n, d, generator=torch.Generator().manual_seed(405))
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))
    b_out = bank(
        data["prices"],
        h,
        adv_usd=data["adv_usd"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        macro=data["macro"],
    )

    mlp = f4p.F4FourSuperDomainSwiGLUToolMLP(
        f4p.F4SuperDomainMLPConfig(hidden_dim=d, ctx_dim=c, chunk_size=64)
    )
    mlp.train()
    bias_before = mlp._balance_bias.clone()
    ema_before = mlp._domain_ema.clone()

    out = mlp(h, b_out["sig_32"], b_out["eligible_mask"], data["ctx"])

    # (1) Zero in-forward buffer mutation!
    _assert_bitwise_equal(mlp._balance_bias, bias_before, "_balance_bias untouched in forward()")
    _assert_bitwise_equal(mlp._domain_ema, ema_before, "_domain_ema untouched in forward()")

    # (2) Rank > 16 proof (old single shared tool_up had exact mathematical ceiling <= 16!)
    svals = torch.linalg.svdvals(out["h_consensus"].detach().to(torch.float64))
    num_rank = int((svals > 1e-3 * svals[0]).sum().item())
    assert num_rank >= 32, f"Expected 4-super-domain rank >= 32 (>16 ceiling); got {num_rank}"

    # (3) Live gradient reachability (`#824 §5.4.1`): 26 eligible != 0; 6 ERA_ABSENT == 0!
    loss = (
        (out["h_eff"] ** 2).mean()
        + 0.05 * (out["spec_alphas_k"] ** 2).mean()
        + out["router_z_loss"]
        + 0.01 * out["domain_churn_reg"]
    )
    loss.backward()

    active_idx = [i for i in range(32) if i not in range(20, 26)]
    for param_name, tensor_p in (
        ("tool_basis_in", mlp.tool_basis_in),
        ("tool_bias_in", mlp.tool_bias_in),
        ("tool_sig_emb", mlp.tool_sig_emb),
        ("tool_sig_gate", mlp.tool_sig_gate),
        ("tool_out_gain", mlp.tool_out_gain),
        ("tool_probe", mlp.tool_probe),
    ):
        assert tensor_p.grad is not None, f"{param_name} has None grad"
        for idx in active_idx:
            gnorm = float(tensor_p.grad[idx].abs().sum().item())
            assert gnorm > 0.0, f"{param_name}[{idx}] (active US tool) has ZERO grad!"
        for idx in range(20, 26):
            gnorm = float(tensor_p.grad[idx].abs().sum().item())
            assert gnorm == 0.0, f"{param_name}[{idx}] (ERA_ABSENT) leaked non-zero grad {gnorm}!"

    for g in range(4):
        assert float(mlp.w_down.grad[g].abs().sum().item()) > 0.0
        assert float(mlp.w_up.grad[g].abs().sum().item()) > 0.0
    assert float(mlp.domain_router.weight.grad.abs().sum().item()) > 0.0
    assert float(mlp.tool_router.weight.grad.abs().sum().item()) > 0.0
    assert float(mlp.beta_logit.grad.abs().item()) > 0.0
    assert float(mlp.consensus.var_ctx_proj.weight.grad.abs().sum().item()) > 0.0

    # (4) post_step_maintenance updates buffers strictly in train(), NEVER in eval()!
    mlp.eval()
    mlp.post_step_maintenance(out)
    _assert_bitwise_equal(mlp._balance_bias, bias_before, "post_step_maintenance no-op in eval()")
    _assert_bitwise_equal(mlp._domain_ema, ema_before, "_domain_ema no-op in eval()")
    mlp.train()
    mlp.post_step_maintenance(out)
    assert not torch.equal(mlp._domain_ema, ema_before)

    # (5) Chunk invariance (`chunk=64` vs `chunk=256`) + m_eff=K GRPO-LOTO exactness
    mlp_c256 = f4p.F4FourSuperDomainSwiGLUToolMLP(
        f4p.F4SuperDomainMLPConfig(hidden_dim=d, ctx_dim=c, chunk_size=256)
    )
    mlp_c256.load_state_dict(mlp.state_dict())
    mlp.eval()
    mlp_c256.eval()
    with torch.no_grad():
        o64 = mlp(h, b_out["sig_32"], b_out["eligible_mask"], data["ctx"])
        o256 = mlp_c256(h, b_out["sig_32"], b_out["eligible_mask"], data["ctx"])
    assert float((o64["h_eff"] - o256["h_eff"]).abs().max().item()) < 1e-6
    assert o64["grpo_loto_delta_k"].shape == (n, 8)
    assert torch.isfinite(o64["grpo_loto_delta_k"]).all()

    # (6) FM-8 0-ULP isolation + 0-ULP OFF invariance
    pid = torch.cat(
        (torch.full((128,), 17, dtype=torch.long), torch.full((128,), 35, dtype=torch.long))
    )
    with torch.no_grad():
        b_fm8 = bank(data["prices"], h, fm8_partition_ids=pid)
        o_fm8_a = mlp(
            h, b_fm8["sig_32"], b_fm8["eligible_mask"], data["ctx"], fm8_partition_ids=pid
        )
        h_p = h.clone()
        h_p[128:] = h_p[128:] * 7.5 + 3.0
        sig_p = b_fm8["sig_32"].clone()
        sig_p[128:] = -sig_p[128:]
        o_fm8_b = mlp(h_p, sig_p, b_fm8["eligible_mask"], data["ctx"], fm8_partition_ids=pid)
    _assert_bitwise_equal(
        o_fm8_a["h_eff"][:128], o_fm8_b["h_eff"][:128], "MLP FM-8 0-ULP isolation"
    )

    mlp_off = f4p.F4FourSuperDomainSwiGLUToolMLP(
        f4p.F4SuperDomainMLPConfig(enabled=False, hidden_dim=d, ctx_dim=c)
    )
    _assert_bitwise_equal(
        mlp_off(h, b_out["sig_32"], b_out["eligible_mask"], data["ctx"])["h_eff"],
        h,
        "MLP OFF passthrough",
    )


def test_four_super_domain_mlp_scales_linearly_to_4096() -> None:
    """Smoke-verify chunked O(N) execution at N=4,096 without OOM or non-finite values."""
    n, d, c = 4096, 64, 12
    g = torch.Generator().manual_seed(4096)
    h = torch.randn(n, d, generator=g)
    sig = torch.randn(n, 32, generator=g).clamp(-4.0, 4.0)
    elig = torch.ones(n, 32)
    elig[:, 20:26] = 0.0
    sig[:, 20:26] = 0.0
    ctx = torch.randn(n, c, generator=g)
    mlp = f4p.F4FourSuperDomainSwiGLUToolMLP(
        f4p.F4SuperDomainMLPConfig(hidden_dim=d, ctx_dim=c, chunk_size=256)
    )
    with torch.no_grad():
        out = mlp(h, sig, elig, ctx)
    assert out["h_eff"].shape == (n, d)
    assert torch.isfinite(out["h_eff"]).all()


# ---------------------------------------------------------------------------
# 5. Piece 4: `F4PrunedInnerToolboxGate` Hostile Tests
# ---------------------------------------------------------------------------


def test_pruned_inner_toolbox_gate_zero_legacy_calls_and_zero_weight() -> None:
    """Verify T3..T8 callables are NEVER called (0 calls, exact 0.0 weight) and 0-ULP OFF."""
    n, d, c = 32, 64, 12
    h = torch.randn(n, d, generator=torch.Generator().manual_seed(505))
    ctx = torch.randn(n, c, generator=torch.Generator().manual_seed(506))
    calls = [0] * 10

    def _make_clean_fn(idx: int):
        def _fn(x: Tensor, _c: Tensor) -> Tensor:
            calls[idx] += 1
            return x * (0.1 * (idx + 1))

        return _fn

    def _make_forbidden_fn(idx: int):
        def _fn(_x: Tensor, _c: Tensor) -> Tensor:
            calls[idx] += 1
            raise RuntimeError(f"LEGACY_HEAD_TOOL_T{idx}_MUST_NEVER_BE_CALLED")

        return _fn

    fns = [
        _make_clean_fn(i) if i in f4p.CLEAN_INNER_TOOL_INDICES else _make_forbidden_fn(i)
        for i in range(10)
    ]

    gate = f4p.F4PrunedInnerToolboxGate(f4p.F4PrunedToolboxConfig(hidden_dim=d, ctx_dim=c))
    assert gate.bypass_legacy_head_monotonic_accept is True
    out = gate(h, ctx, fns)

    for idx in f4p.CLEAN_INNER_TOOL_INDICES:
        assert calls[idx] == 1
    for idx in f4p.PRUNED_INNER_TOOL_INDICES:
        assert calls[idx] == 0
        assert torch.equal(out["weights_10"][:, idx], torch.zeros(n))
    assert torch.allclose(out["weights_10"].sum(dim=-1), torch.ones(n), atol=1e-6)

    # Drop-in legacy 10-tool logit masking
    logits_10 = torch.randn(n, 10, generator=torch.Generator().manual_seed(507))
    masked_w = torch.softmax(gate.mask_legacy_10tool_logits(logits_10), dim=-1)
    for idx in f4p.PRUNED_INNER_TOOL_INDICES:
        assert torch.equal(masked_w[:, idx], torch.zeros(n))

    # Gradient reachability
    (out["h_out"].square().mean() + out["router_z_loss"]).backward()
    for name, p in gate.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Dead grad on {name}"

    # 0-ULP OFF mode
    gate_off = f4p.F4PrunedInnerToolboxGate(
        f4p.F4PrunedToolboxConfig(enabled=False, hidden_dim=d, ctx_dim=c)
    )
    assert gate_off.bypass_legacy_head_monotonic_accept is False
    _assert_bitwise_equal(
        gate_off.mask_legacy_10tool_logits(logits_10), logits_10, "Gate OFF logits"
    )
    _assert_bitwise_equal(gate_off(h, ctx, fns)["h_out"], h, "Gate OFF h_out")


# ---------------------------------------------------------------------------
# 6. Piece 5: `F4ContractiveETD4RKCell` Hostile Tests
# ---------------------------------------------------------------------------


def test_contractive_etd4rk_cell_20sigma_contraction_dispersion_and_mhc_lite() -> None:
    """Prove 20-sigma contraction, dt=0 grad, ETD4RK(1) accuracy, SmoothSoftCap & mHC-lite."""
    torch.manual_seed(606)
    n, d = 32, 64
    g = torch.Generator().manual_seed(606)
    cell = f4p.F4ContractiveETD4RKCell(
        f4p.F4ContractiveETD4RKConfig(hidden_dim=d, drive_dim=d, n_substeps=1, use_mhc_lite=True)
    )
    cell.eval()

    # (1) 20-sigma & 100-sigma crash shock uniform bound + STRICT global contraction!
    u_crash_20 = torch.randn(n, d, generator=g) * 20.0
    u_crash_100 = torch.randn(n, d, generator=g) * 100.0
    h1 = torch.randn(n, d, generator=g)
    h2 = h1 + 0.25 * torch.randn(n, d, generator=g)

    with torch.no_grad():
        phi_100 = cell.eval_phi(h1, u_crash_100)
        max_bound = cell.cfg.lipschitz_cap * cell.cfg.phi_softcap_c * math.sqrt(d)
        assert float(phi_100.norm(dim=-1).max().item()) < max_bound * 1.02

        for dt_val in (1.0 / 3.0, 1.0, 2.5):
            y1 = cell(h1, u_crash_20, dt=dt_val, highway_x0=None)["h_next"]
            y2 = cell(h2, u_crash_20, dt=dt_val, highway_x0=None)["h_next"]
            ratio = float(((y1 - y2).norm(dim=-1) / (h1 - h2).norm(dim=-1)).max().item())
            assert ratio < 1.0, (
                f"Contraction violated at 20-sigma shock dt={dt_val}: ratio={ratio:.5f} >= 1.0"
            )

    # (2) Exact dt=0 backward right-derivative (`#859 T6A-P0-06`): finite and matches ODE RHS!
    cell_no_cap = f4p.F4ContractiveETD4RKCell(
        f4p.F4ContractiveETD4RKConfig(
            hidden_dim=d, drive_dim=d, n_substeps=1, out_softcap_c=1e6, use_mhc_lite=False
        )
    )
    dt0 = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    u_small = torch.randn(4, d, generator=g) * 0.3
    h_small = torch.randn(4, d, generator=g) * 0.3
    out0 = cell_no_cap(h_small, u_small, dt=dt0, highway_x0=None)
    probe_v = torch.randn(4, d, generator=g)
    (out0["h_next"] * probe_v).sum().backward()
    assert dt0.grad is not None and torch.isfinite(dt0.grad)
    with torch.no_grad():
        u_norm = f4p.smooth_softcap_dispersion_fp32(
            cell_no_cap.drive_norm(u_small), cap_c=cell_no_cap.cfg.out_softcap_c
        )
        rhs = (
            -(h_small - cell_no_cap.eval_phi(h_small, cell_no_cap.drive_proj(u_norm))) / out0["tau"]
        )
        expected_ddt = float((rhs * probe_v).sum().item())
    assert abs(float(dt0.grad.item()) - expected_ddt) / max(abs(expected_ddt), 1e-6) < 1e-3

    # (3) ETD4RK(n_substeps=1) vs ETD4RK(n_substeps=8) discretization oracle at dt = 1/3
    cell_8 = f4p.F4ContractiveETD4RKCell(
        f4p.F4ContractiveETD4RKConfig(hidden_dim=d, drive_dim=d, n_substeps=8, use_mhc_lite=True)
    )
    cell_8.load_state_dict(cell.state_dict())
    with torch.no_grad():
        y_n1 = cell(h1, u_crash_20 * 0.05, dt=1.0 / 3.0)["h_next"]
        y_n8 = cell_8(h1, u_crash_20 * 0.05, dt=1.0 / 3.0)["h_next"]
    err_1_vs_8 = (y_n1 - y_n8).abs()
    # Smooth rows ~1e-6; piecewise-linear GroupSort-2 kink crossings bounded < 5e-4
    assert float(err_1_vs_8.max().item()) < 5e-4
    assert float(err_1_vs_8.median().item()) < 2e-5

    # (4) Dispersion-preserving SmoothSoftCap (`W3C-F4-GAP-01`) vs flat RMS-divide bug
    rms_grid = torch.tensor([0.2, 0.4, 0.7, 1.0, 1.4, 2.0])
    out_rms = []
    for r in rms_grid:
        v = torch.ones(1, d) * r
        y = f4p.smooth_softcap_dispersion_fp32(v, cap_c=3.0)
        out_rms.append(float(y.square().mean().sqrt().item()))
    out_rms_t = torch.tensor(out_rms)
    corr = _spearman_rank_ic(rms_grid, out_rms_t)
    assert corr > 0.99
    # 20-sigma capped smoothly < cap_c=3.0
    y20 = f4p.smooth_softcap_dispersion_fp32(torch.ones(1, d) * 20.0, cap_c=3.0)
    assert float(y20.square().mean().sqrt().item()) < 3.0

    # (5) Exact closed-form 2x2 Birkhoff mHC-lite (`0` Sinkhorn loops, ||H^8||_2 == 1.0!)
    h_mat = cell.mhc_lite_matrix().detach().to(torch.float64)
    assert torch.allclose(h_mat.sum(dim=0), torch.ones(2, dtype=torch.float64), atol=1e-7)
    assert torch.allclose(h_mat.sum(dim=1), torch.ones(2, dtype=torch.float64), atol=1e-7)
    h_pow8 = torch.linalg.matrix_power(h_mat, 8)
    spec_pow8 = float(torch.linalg.svdvals(h_pow8)[0].item())
    assert abs(spec_pow8 - 1.0) < 1e-7

    # (6) Full gradient reachability on ALL parameters + 0-ULP OFF invariance
    cell.train()
    out_tr = cell(h1, u_crash_20 * 0.05, dt=1.0 / 3.0, highway_x0=h2)
    (out_tr["h_next"].square().mean() + 0.1 * out_tr["anchor_next"].square().mean()).backward()
    for name, p in cell.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Dead grad on {name}"

    cell_off = f4p.F4ContractiveETD4RKCell(
        f4p.F4ContractiveETD4RKConfig(enabled=False, hidden_dim=d, drive_dim=d)
    )
    _assert_bitwise_equal(cell_off(h1, u_crash_20)["h_next"], h1, "ODE Cell OFF passthrough")


# ---------------------------------------------------------------------------
# 7. End-to-End Block Coverage & Synthetic Calm+Crash Paired Learning Gain Test
# ---------------------------------------------------------------------------


def test_end_to_end_f4_block_off_and_optimizer_param_groups_complete() -> None:
    """Verify 100% parameter coverage in optimizer groups, live grads, and 0-ULP OFF."""
    n, d, c = 48, 64, 12
    data = _make_realistic_prices(n, seed=707)
    h0 = torch.randn(n, d, generator=torch.Generator().manual_seed(708))

    block = f4p.F4Wave3DBreakthroughBlock(
        f4p.F4Wave3DBlockConfig(hidden_dim=d, ctx_dim=c, k_loops=2, chunk_size=32)
    )
    groups = block.get_optimizer_param_groups(base_lr=3e-4, weight_decay=1e-4, muon_lr_scale=5.0)
    grouped_ids = [id(p) for grp in groups for p in grp["params"]]
    all_ids = [id(p) for p in block.parameters()]
    assert len(grouped_ids) == len(set(grouped_ids)), "Duplicate parameter across optimizer groups!"
    assert set(grouped_ids) == set(all_ids), "Missing parameter in optimizer param groups!"
    by_name = {g["name"]: g for g in groups}
    # `#930 [F4-CARBON-P0-03]` AS6-08 verification: strictly 2D Muon, lr*wd == const, anchors off WD
    assert all(p.ndim == 2 for p in by_name["f4_muon_2d"]["params"])
    assert by_name["f4_muon_2d"]["use_muon"] is True
    assert by_name["f4_muon_2d"]["muon_lr_scale"] == 1.0
    assert (
        abs(by_name["f4_muon_2d"]["lr"] * by_name["f4_muon_2d"]["weight_decay"] - 3e-4 * 1e-4)
        < 1e-12
    )
    assert any(p is block.signal_bank.cluster_anchors for p in by_name["f4_no_decay"]["params"])

    # `#930 P0-04` + `#914 H7`: OFF allocates 0 params/buffers, 0 RNG drift, rejects BF16
    rng_state = torch.get_rng_state()
    block_off = f4p.F4Wave3DBreakthroughBlock(
        f4p.F4Wave3DBlockConfig(enabled=False, hidden_dim=d, ctx_dim=c)
    )
    assert torch.equal(torch.get_rng_state(), rng_state), "enabled=False mutated global RNG!"
    assert list(block_off.parameters()) == []
    assert list(block_off.buffers()) == []
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        block_off(h0, data["prices"].to(torch.bfloat16), data["ctx"])
    with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
        f4p.F4Wave3DBlockConfig(family="F2")

    out = block(
        h0,
        data["prices"],
        data["ctx"],
        adv_usd=data["adv_usd"],
        cost_2x=data["cost_2x"],
        charts=data["charts"],
        rmt_loadings=data["rmt_loadings"],
        physics_v4=data["physics_v4"],
        macro=data["macro"],
    )
    loss = (
        out["h_eff"].square().mean()
        + 0.05 * out["spec_alphas_k"].square().mean()
        + out["router_z_loss"]
        + 0.01 * out["domain_churn_reg"]
    )
    loss.backward()
    for name, p in block.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Dead grad: {name}"

    block_off = f4p.F4Wave3DBreakthroughBlock(
        f4p.F4Wave3DBlockConfig(enabled=False, hidden_dim=d, ctx_dim=c)
    )
    _assert_bitwise_equal(
        block_off(h0, data["prices"], data["ctx"])["h_eff"], h0, "End-to-end F4 block OFF"
    )


class _LegacyDefectF4Baseline(nn.Module):
    """Faithful reproduction of pre-Wave-3D F4 defects for controlled paired learning benchmark.

    Reproduces exact measured defects:
    - T05 saturating `sigmoid(log1p(adv_usd))` (~1.0), T11 `50x` bug, dead T27/T29.
    - 60% noisy untrained legacy-head inner-loop perturbation.
    - Global Rank-16 single shared `tool_up`.
    - Scalar `var_ctx_proj: C -> 1` (exact algebraic cancellation -> zero regime reallocation!).
    - Hard RMS-divide `_softcap_rms` (`c * tanh((x / rms) / c)` flattening conviction dispersion).
    """

    def __init__(self, hidden_dim: int = 64, ctx_dim: int = 12, tool_rank: int = 16) -> None:
        super().__init__()
        self.enc = nn.Linear(16, hidden_dim)
        self.legacy_untrained_head = nn.Linear(hidden_dim, hidden_dim)
        for p in self.legacy_untrained_head.parameters():
            p.requires_grad_(False)
        self.down = nn.Linear(hidden_dim, tool_rank, bias=False)
        self.tool_sig = nn.Linear(32, tool_rank)
        self.up = nn.Linear(tool_rank, hidden_dim, bias=False)
        self.var_ctx_scalar = nn.Linear(ctx_dim, 1)  # cancels identically across tools!
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, data: dict[str, Tensor]) -> Tensor:
        p = data["prices"]
        h0 = F.silu(self.enc(p))
        # Untrained legacy-head 60% inner noise injection (T3..T8 defect)
        h_noisy = 0.65 * h0 + 0.35 * torch.tanh(self.legacy_untrained_head(h0))

        # Broken legacy signal bank (T05 saturated, T11 50x, T27/T29 dead zero)
        n = int(p.shape[0])
        sig = torch.zeros(n, 32, device=p.device, dtype=torch.float32)
        r1, r5, r20, vol = p[:, 0], p[:, 1], p[:, 2], p[:, 6].abs().clamp_min(1e-3)
        sig[:, 0] = r1 + 0.5 * r5
        sig[:, 4] = -r1 * torch.sigmoid(torch.log1p(data["adv_usd"]))  # FP32 1.0 saturation!
        sig[:, 9] = torch.log1p(data["adv_usd"]) * 0.05  # static adv instead of daily vol surprise
        sig[:, 10] = (sig[:, 0].abs() * 0.02 - data["cost_2x"]) / vol  # 50x negative bug!
        sig[:, 18] = (r1 * r1 - r5.abs() * r20.abs()) / (100.0 * vol * vol + 0.1)  # 25x bug!
        # T27 (idx 26) and T29 (idx 28) remain literal 0.0!

        # Single Rank-16 shared projection + cancelled scalar ctx + flattening RMS-divide softcap
        z = F.silu(self.down(h_noisy) + self.tool_sig(sig.clamp(-5.0, 5.0)))
        h_ars = self.up(z)
        _ = self.var_ctx_scalar(data["ctx"])  # scalar cancels identically in precision softmax!
        rms = torch.sqrt(h_ars.square().mean(dim=-1, keepdim=True) + 1e-6)
        h_flat = 3.0 * torch.tanh((h_ars / rms) / 3.0)  # flattens all conviction dispersion!
        return self.readout(0.5 * h_noisy + 0.5 * h_flat).squeeze(-1)


class _Wave3DF4SupervisedModel(nn.Module):
    """Thin supervised wrapper around `F4Wave3DBreakthroughBlock` for paired synthetic benchmark."""

    def __init__(self, hidden_dim: int = 64, ctx_dim: int = 12) -> None:
        super().__init__()
        self.enc = nn.Linear(16, hidden_dim)
        self.block = f4p.F4Wave3DBreakthroughBlock(
            f4p.F4Wave3DBlockConfig(
                hidden_dim=hidden_dim,
                ctx_dim=ctx_dim,
                k_loops=2,
                n_substeps=1,
                tool_rank=16,
                k_routed=6,
                chunk_size=64,
            )
        )
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, data: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        h0 = F.silu(self.enc(data["prices"]))
        out = self.block(
            h0,
            data["prices"],
            data["ctx"],
            adv_usd=data["adv_usd"],
            cost_2x=data["cost_2x"],
            charts=data["charts"],
            rmt_loadings=data["rmt_loadings"],
            physics_v4=data["physics_v4"],
            macro=data["macro"],
        )
        pred = self.readout(out["h_eff"]).squeeze(-1)
        return pred, out


def _generate_multi_regime_sessions(
    n_sessions: int,
    n_assets: int,
    seed_offset: int,
) -> list[tuple[dict[str, Tensor], Tensor, bool]]:
    """Build contiguous calm & crash synthetic sessions matching 3B-2 F4 regime dynamics."""
    sessions: list[tuple[dict[str, Tensor], Tensor, bool]] = []
    block_len = 8  # Realistic contiguous 8-session calm / crash market regimes
    for t in range(n_sessions):
        is_crash = ((t // block_len) % 2) == 1
        d = _make_realistic_prices(n_assets, seed=seed_offset + t * 17, crash=is_crash)
        g_y = torch.Generator().manual_seed(seed_offset + 9000 + t * 31)
        p = d["prices"]
        r1, r5, r20, hl, vol = (
            p[:, 0],
            p[:, 1],
            p[:, 2],
            p[:, 4].abs().clamp_min(1e-3),
            p[:, 6].abs().clamp_min(1e-3),
        )
        z_adv, z_vol, z_rv = p[:, 11], p[:, 12], p[:, 10]
        # True causal alpha depends on repaired tools + calm->crash regime switch + dispersion!
        s_trend = (r20 - r5) / (math.sqrt(15.0) * vol + 1e-3)
        s_liq_rev = -r1 * torch.sigmoid(-z_adv.clamp(-4.0, 4.0))
        s_vol_surp = torch.tanh(r1 / (vol + 1e-3)) * (z_vol - z_adv)
        s_wick = (d["charts"][:, 1] - d["charts"][:, 0]) / (hl + 1e-3)
        s_macro_vol = (1.0 + 0.5 * torch.tanh(d["macro"][:, 0])) * z_rv
        s_jump = (
            r1 * r1 - 0.5 * math.pi * (r5.abs() / math.sqrt(5.0)) * (r20.abs() / math.sqrt(20.0))
        ) / (vol * vol + 1e-5)

        def _norm(x: Tensor) -> Tensor:
            return ((x - x.mean()) / x.std(unbiased=False).clamp_min(1e-6)).clamp(-4.0, 4.0)

        if not is_crash:
            true_mu = (
                0.35 * _norm(s_trend)
                + 0.30 * _norm(s_vol_surp)
                + 0.25 * _norm(s_wick)
                + 0.15 * _norm(s_liq_rev)
            )
            noise_sd = 0.80
        else:
            # Crash regime: trend inverts (matching 3B-2 F4!), tail/jump/macro/wick dominate!
            true_mu = (
                -0.35 * _norm(s_trend)
                - 0.35 * _norm(s_macro_vol)
                - 0.30 * _norm(s_jump)
                + 0.35 * _norm(s_liq_rev)
                + 0.25 * _norm(s_wick)
            ) * 1.35
            noise_sd = 0.95
        y = (true_mu + noise_sd * torch.randn(n_assets, generator=g_y)).to(torch.float32)
        sessions.append((d, y, is_crash))
    return sessions


def test_synthetic_calm_plus_crash_paired_learning_gain() -> None:
    """Paired calm+crash synthetic learning test: Wave 3D F4 beats Legacy F4 on OOS MSE & RankIC."""
    torch.manual_seed(2026)
    train_sess = _generate_multi_regime_sessions(n_sessions=48, n_assets=80, seed_offset=1000)
    oos_sess = _generate_multi_regime_sessions(n_sessions=32, n_assets=80, seed_offset=5000)

    base_model = _LegacyDefectF4Baseline(hidden_dim=64, ctx_dim=12)
    w3d_model = _Wave3DF4SupervisedModel(hidden_dim=64, ctx_dim=12)

    opt_base = torch.optim.AdamW(base_model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    w3d_groups = w3d_model.block.get_optimizer_param_groups(
        base_lr=1.5e-3, weight_decay=1e-2, router_lr_scale=0.50
    )
    w3d_groups.append(
        {
            "name": "enc_readout",
            "params": list(w3d_model.enc.parameters()) + list(w3d_model.readout.parameters()),
            "lr": 1.5e-3,
            "weight_decay": 1e-2,
        }
    )
    opt_w3d = torch.optim.AdamW(w3d_groups)

    # Train both models for identical 5 epochs on identical contiguous calm + crash sessions
    for _epoch in range(5):
        base_model.train()
        w3d_model.train()
        for data, y, _is_crash in train_sess:
            opt_base.zero_grad()
            pred_b = base_model(data)
            F.mse_loss(pred_b, y).backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 2.0)
            opt_base.step()

            opt_w3d.zero_grad()
            pred_w, aux_w = w3d_model(data)
            probe_pred = (aux_w["w_prec"] * aux_w["spec_alphas_k"]).sum(dim=-1)
            loss_w = (
                F.mse_loss(pred_w, y)
                + 0.05 * F.mse_loss(probe_pred, y)
                + aux_w["router_z_loss"]
                + 0.002 * aux_w["domain_churn_reg"]
            )
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(w3d_model.parameters(), 2.0)
            opt_w3d.step()
            w3d_model.block.post_step_maintenance(aux_w)

    # Strict OOS evaluation (overall + crash regime split)
    base_model.eval()
    w3d_model.eval()
    mse_b_all, mse_w_all = [], []
    mse_b_crash, mse_w_crash = [], []
    ic_b_all, ic_w_all = [], []
    ic_b_crash, ic_w_crash = [], []
    var_y_all, var_y_crash = [], []
    with torch.no_grad():
        for data, y, is_crash in oos_sess:
            pb = base_model(data)
            pw, _ = w3d_model(data)
            mb = float(F.mse_loss(pb, y).item())
            mw = float(F.mse_loss(pw, y).item())
            vy = float(y.var(unbiased=False).item())
            icb = _spearman_rank_ic(pb, y)
            icw = _spearman_rank_ic(pw, y)
            mse_b_all.append(mb)
            mse_w_all.append(mw)
            var_y_all.append(vy)
            ic_b_all.append(icb)
            ic_w_all.append(icw)
            if is_crash:
                mse_b_crash.append(mb)
                mse_w_crash.append(mw)
                var_y_crash.append(vy)
                ic_b_crash.append(icb)
                ic_w_crash.append(icw)

    mean_mse_b = sum(mse_b_all) / len(mse_b_all)
    mean_mse_w = sum(mse_w_all) / len(mse_w_all)
    mean_mse_b_cr = sum(mse_b_crash) / len(mse_b_crash)
    mean_mse_w_cr = sum(mse_w_crash) / len(mse_w_crash)
    mean_ic_b = sum(ic_b_all) / len(ic_b_all)
    mean_ic_w = sum(ic_w_all) / len(ic_w_all)
    mean_ic_b_cr = sum(ic_b_crash) / len(ic_b_crash)
    mean_ic_w_cr = sum(ic_w_crash) / len(ic_w_crash)
    r2_b = 1.0 - mean_mse_b / (sum(var_y_all) / len(var_y_all))
    r2_w = 1.0 - mean_mse_w / (sum(var_y_all) / len(var_y_all))
    r2_b_cr = 1.0 - mean_mse_b_cr / (sum(var_y_crash) / len(var_y_crash))
    r2_w_cr = 1.0 - mean_mse_w_cr / (sum(var_y_crash) / len(var_y_crash))

    print(
        f"\n[F4 SYNTHETIC PAIRED RECEIPT] "
        f"OOS_MSE: {mean_mse_b:.5f} -> {mean_mse_w:.5f} ({mean_mse_w - mean_mse_b:+.5f}) | "
        f"CRASH_MSE: {mean_mse_b_cr:.5f} -> {mean_mse_w_cr:.5f} "
        f"({mean_mse_w_cr - mean_mse_b_cr:+.5f}) | "
        f"OOS_R2: {r2_b:+.4f} -> {r2_w:+.4f} | CRASH_R2: {r2_b_cr:+.4f} -> {r2_w_cr:+.4f} | "
        f"OOS_IC: {mean_ic_b:.4f} -> {mean_ic_w:.4f} ({mean_ic_w - mean_ic_b:+.4f}) | "
        f"CRASH_IC: {mean_ic_b_cr:.4f} -> {mean_ic_w_cr:.4f} ({mean_ic_w_cr - mean_ic_b_cr:+.4f})"
    )

    assert mean_mse_w < mean_mse_b - 0.05, (
        f"Expected Wave 3D F4 OOS MSE < Baseline: {mean_mse_w:.5f} vs {mean_mse_b:.5f}"
    )
    assert mean_mse_w_cr < mean_mse_b_cr - 0.05, (
        f"Expected Wave 3D F4 Crash MSE < Baseline: {mean_mse_w_cr:.5f} vs {mean_mse_b_cr:.5f}"
    )
    assert mean_ic_w > mean_ic_b + 0.05, (
        f"Expected Wave 3D F4 OOS RankIC > Baseline: {mean_ic_w:.4f} vs {mean_ic_b:.4f}"
    )
    assert mean_ic_w_cr > mean_ic_b_cr + 0.05, (
        f"Expected Wave 3D F4 Crash RankIC > Baseline: {mean_ic_w_cr:.4f} vs {mean_ic_b_cr:.4f}"
    )


def test_round2_neon_and_carbon_p0_regressions() -> None:
    """Dedicated regression kill-tests for ALL `#914` Neon + `#930` Carbon Round-1 P0 catches."""
    n, d, c = 60, 32, 12
    data = _make_realistic_prices(n, seed=914)
    h0 = torch.randn(n, d, generator=torch.Generator().manual_seed(915))

    # 1. [F4-CARBON-P0-01]: Adversarial rank-2 matrix orthogonal to linspace(1, 2, d)
    lin = f4p._SpectralBoundedLinear(d, d, bias=False, max_sigma=1.0)
    u1 = torch.linspace(1.0, 2.0, steps=d, dtype=torch.float32)
    u1 = u1 / u1.norm()
    u2 = torch.zeros(d, dtype=torch.float32)
    u2[0], u2[1] = u1[1], -u1[0]
    u2 = u2 / u2.norm()
    v1 = torch.zeros(d, dtype=torch.float32)
    v1[0] = 1.0
    v2 = torch.zeros(d, dtype=torch.float32)
    v2[1] = 1.0
    with torch.no_grad():
        lin.weight.copy_(1.35 * torch.outer(u2, v1) + 0.95 * torch.outer(u1, v2))
    true_sigma = float(torch.linalg.svdvals(lin.bounded_weight().to(torch.float64))[0].item())
    assert true_sigma <= 1.0 + 1e-6, f"Spectral bound breached: true_sigma={true_sigma:.6f} > 1.0"

    # 2. [W3D-F4-NEON-P0-01]: Single halted NaN-price row -> finite z_loss < 10 & 0-ULP passthrough
    block = f4p.F4Wave3DBreakthroughBlock(
        f4p.F4Wave3DBlockConfig(hidden_dim=d, ctx_dim=c, k_loops=2, chunk_size=32)
    )
    p_halt = data["prices"].clone()
    p_halt[0, 0] = float("nan")
    out_halt = block(h0, p_halt, data["ctx"], adv_usd=data["adv_usd"])
    assert torch.isfinite(out_halt["router_z_loss"])
    assert float(out_halt["router_z_loss"].item()) < 10.0
    assert torch.equal(out_halt["spec_alphas_k"][0], torch.zeros(8))
    _assert_bitwise_equal(out_halt["h_eff"][0], h0[0], "Halted row 0-ULP passthrough")

    # 3. [W3D-F4-NEON-P0-02] + [F4-CARBON-P0-02]: Masked-out NaN/Inf + -0.0 + adjacent FM-8 NaN
    vm = torch.ones(n, dtype=torch.bool)
    vm[0] = False
    vm[40:] = False
    h_neg0 = h0.clone()
    h_neg0[0] = -0.0  # IEEE-754 negative zero must survive 0-ULP!
    h_neg0[40:] = float("nan")
    p_nan = data["prices"].clone()
    p_nan[40:] = float("nan")
    ctx_nan = data["ctx"].clone()
    ctx_nan[40:] = float("inf")
    pid = torch.cat(
        (
            torch.full((20,), 17, dtype=torch.long),
            torch.full((20,), 18, dtype=torch.long),
            torch.full((20,), 52, dtype=torch.long),
        )
    )
    block.zero_grad()
    out_m = block(h_neg0, p_nan, ctx_nan, fm8_partition_ids=pid, valid_mask=vm)
    _assert_bitwise_equal(out_m["h_eff"][0], h_neg0[0], "Inactive -0.0 0-ULP preservation")
    assert torch.isfinite(out_m["router_z_loss"])
    assert torch.isfinite(out_m["domain_churn_reg"])
    (
        out_m["h_eff"][1:20].square().mean() + out_m["router_z_loss"] + out_m["domain_churn_reg"]
    ).backward()
    for nm, prm in block.named_parameters():
        if prm.grad is not None:
            assert torch.isfinite(prm.grad).all(), f"NaN/Inf grad leaked into {nm}!"

    # 4. [W3D-F4-NEON-P0-03]: Sparse era (< k_routed=6) -> 0.0 grad & 0.0 load on ERA_ABSENT 20..25
    mlp = f4p.F4FourSuperDomainSwiGLUToolMLP(
        f4p.F4SuperDomainMLPConfig(hidden_dim=d, ctx_dim=c, k_routed=6)
    )
    elig_sparse = torch.zeros(n, 32)
    elig_sparse[:, [0, 1, 2, 6, 29]] = 1.0  # only 3 routable + 2 shared < k_routed=6!
    sig_sparse = torch.randn(n, 32, generator=torch.Generator().manual_seed(916)) * elig_sparse
    out_sp = mlp(h0, sig_sparse, elig_sparse, data["ctx"])
    (out_sp["h_eff"].square().mean() + out_sp["spec_alphas_k"].square().mean()).backward()
    assert torch.equal(out_sp["routed_load_32"][20:26], torch.zeros(6))
    for prm in (mlp.tool_basis_in, mlp.tool_bias_in, mlp.tool_probe, mlp.tool_out_gain):
        assert prm.grad is not None
        assert torch.equal(prm.grad[20:26], torch.zeros_like(prm.grad[20:26]))

    # 5. [W3D-F4-NEON-P0-04 H6/H7/H8]: Partial-observed fund isolation, sigma_dds=NaN, FP64 support
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))
    f_obs = torch.zeros(n, dtype=torch.bool)
    f_obs[:30] = True
    funds = torch.randn(n, 4, generator=torch.Generator().manual_seed(917))
    o_fa = bank(data["prices"], h0, fundamentals=funds, fundamentals_observed=f_obs)
    p_unobs_pert = data["prices"].clone()
    p_unobs_pert[30:, 0] = p_unobs_pert[30:, 0] + 5.0
    o_fb = bank(p_unobs_pert, h0, fundamentals=funds, fundamentals_observed=f_obs)
    _assert_bitwise_equal(o_fa["sig_32"][:30, 20:24], o_fb["sig_32"][:30, 20:24], "H6 fund isol")

    cell = f4p.F4ContractiveETD4RKCell(f4p.F4ContractiveETD4RKConfig(hidden_dim=d, drive_dim=d))
    sdds_nan = torch.full((n, 1), float("nan"))
    assert torch.isfinite(cell(h0, h0, sigma_dds=sdds_nan)["h_next"]).all()

    # FP64 inputs on FP32 block AND `.double()` block both work cleanly
    out_f64 = block(h0.double(), data["prices"].double(), data["ctx"].double())
    assert out_f64["h_eff"].dtype == torch.float64 and torch.isfinite(out_f64["h_eff"]).all()


# ---------------------------------------------------------------------------
# 8. Round-3 Astra Turn 02 Closures (`G2`, `G3`, `G4`, `P0-F4-01`, `P1-1..3`)
# ---------------------------------------------------------------------------


def test_round3_g2_zero_hidden_bool_tensor_syncs_hot_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`G2`: Zero hidden `bool(tensor)` / `.item()` host syncs in ALL hot forward paths."""
    n, d, c = 24, 16, 12
    data = _make_realistic_prices(n, seed=1008)
    h0 = torch.randn(n, d, generator=torch.Generator().manual_seed(1009))
    pid = torch.cat(
        (
            torch.full((10,), 17, dtype=torch.long),
            torch.full((10,), 22, dtype=torch.long),
            torch.full((2,), 99, dtype=torch.long),  # unmapped positive pid
            torch.full((2,), -1, dtype=torch.long),  # padding pid
        )
    )
    block = f4p.F4Wave3DBreakthroughBlock(
        f4p.F4Wave3DBlockConfig(hidden_dim=d, ctx_dim=c, k_loops=2, chunk_size=16)
    )
    block.train()

    def _forbid_tensor_bool(self: Tensor) -> bool:
        raise AssertionError(
            f"G2_HOST_SYNC_DETECTED: implicit bool(Tensor) on shape={tuple(self.shape)}"
        )

    monkeypatch.setattr(torch.Tensor, "__bool__", _forbid_tensor_bool)
    for policy in ("mask", "auto"):
        out = block(
            h0,
            data["prices"],
            data["ctx"],
            adv_usd=data["adv_usd"],
            fm8_partition_ids=pid,
            unknown_fm8_policy=policy,
        )
        block.post_step_maintenance(out)
        assert out["h_eff"].shape == (n, d)


def test_round3_g3_per_fm8_balance_bias_isolation_and_eval_freeze() -> None:
    """`G3`: Exact Astra repro — per-FM-8 `[P, 32]` balance bias (`0-ULP` PID-22 -> PID-17)."""
    n, d, c = 16, 16, 12
    gen = torch.Generator().manual_seed(1010)
    h_base = torch.randn(n, d, generator=gen)
    sig_base = torch.randn(n, 32, generator=gen)
    elig_base = torch.ones(n, 32, dtype=torch.float32)
    elig_base[:, 20:26] = 0.0
    ctx_base = torch.randn(n, c, generator=gen)
    pid = torch.cat((torch.tensor([17], dtype=torch.long), torch.full((15,), 22, dtype=torch.long)))

    h_pert = h_base.clone()
    sig_pert = sig_base.clone()
    ctx_pert = ctx_base.clone()
    h_pert[1:] = torch.randn(15, d, generator=torch.Generator().manual_seed(1011)) * 5.0
    sig_pert[1:] = torch.randn(15, 32, generator=torch.Generator().manual_seed(1012)) * 4.0
    ctx_pert[1:] = torch.randn(15, c, generator=torch.Generator().manual_seed(1013)) * 5.0

    mlp_a = f4p.F4FourSuperDomainSwiGLUToolMLP(
        f4p.F4SuperDomainMLPConfig(hidden_dim=d, ctx_dim=c, balance_lr=0.05, balance_deadzone=0.0)
    )
    mlp_b = f4p.F4FourSuperDomainSwiGLUToolMLP(
        f4p.F4SuperDomainMLPConfig(hidden_dim=d, ctx_dim=c, balance_lr=0.05, balance_deadzone=0.0)
    )
    mlp_b.load_state_dict(mlp_a.state_dict())
    assert mlp_a._balance_bias.shape == (len(f4p.FM8_LEGAL_CODES), 32)

    p17_idx = f4p.FM8_LEGAL_CODES.index(17)
    p22_idx = f4p.FM8_LEGAL_CODES.index(22)
    p35_idx = f4p.FM8_LEGAL_CODES.index(35)
    with torch.no_grad():
        mlp_a._balance_bias[p35_idx].fill_(0.1234)
        mlp_b._balance_bias[p35_idx].fill_(0.1234)

    mlp_a.train()
    mlp_b.train()
    for _step in range(3):
        out_a = mlp_a(h_base, sig_base, elig_base, ctx_base, fm8_partition_ids=pid)
        out_b = mlp_b(h_pert, sig_pert, elig_base, ctx_pert, fm8_partition_ids=pid)
        _assert_bitwise_equal(out_a["h_eff"][0], out_b["h_eff"][0], "G3 step h_eff[0] PID-17")
        mlp_a.post_step_maintenance(out_a)
        mlp_b.post_step_maintenance(out_b)
        _assert_bitwise_equal(
            mlp_a._balance_bias[p17_idx],
            mlp_b._balance_bias[p17_idx],
            "G3 PID-17 balance bias strictly isolated from PID-22",
        )
        # Empty partition 35 MUST remain untouched!
        assert torch.equal(mlp_a._balance_bias[p35_idx], torch.full((32,), 0.1234))

    # Sanity check: PID-22 DID actually update (non-vacuous test!)
    assert float(mlp_a._balance_bias[p22_idx].abs().max().item()) > 0.0

    # `eval()` + `post_step_maintenance(train_aux)` MUST be exact `0-ULP` no-op!
    bias_snap = mlp_a._balance_bias.clone()
    ema_snap = mlp_a._domain_ema.clone()
    mlp_a.eval()
    mlp_a.post_step_maintenance(out_a)
    _assert_bitwise_equal(mlp_a._balance_bias, bias_snap, "G3 eval() balance bias freeze")
    _assert_bitwise_equal(mlp_a._domain_ema, ema_snap, "G3 eval() domain EMA freeze")


def test_round3_g4_quadratic_broadcast_guards_etd4rk_and_fundamentals() -> None:
    """`G4`: Exact Astra repro — `dt[N,1] x sigma[N]` at `N=D=8` + 1D `fundamentals` rejection."""
    # 1. ETD4RK at N == D == 8 with mixed shapes `dt (8, 1)` and `sigma_dds (8,)`
    n = d = 8
    gen = torch.Generator().manual_seed(1020)
    h = torch.randn(n, d, generator=gen)
    u = torch.randn(n, d, generator=gen)
    cell = f4p.F4ContractiveETD4RKCell(f4p.F4ContractiveETD4RKConfig(hidden_dim=d, drive_dim=d))
    dt_col = torch.linspace(0.2, 0.9, n).unsqueeze(-1)  # (8, 1)
    sigma_a = torch.full((n,), 0.018)  # (8,)
    sigma_b = sigma_a.clone()
    sigma_b[7] = 0.090  # alter ONLY row 7!

    out_a = cell(h, u, dt=dt_col, sigma_dds=sigma_a)
    out_b = cell(h, u, dt=dt_col, sigma_dds=sigma_b)
    assert out_a["dt_eff"].shape == (n, 1), f"G4 quadratic dt_eff leak: {out_a['dt_eff'].shape}"
    _assert_bitwise_equal(out_a["h_next"][0], out_b["h_next"][0], "G4 row-0 clock isolation")
    assert not torch.equal(out_a["h_next"][7], out_b["h_next"][7])

    # Malformed shapes MUST raise fail-closed BEFORE any arithmetic!
    for bad_shape in ((n, 2), (n, n), (n, 1, 1), (n + 1,)):
        with pytest.raises(ValueError, match="INVALID_ROW_BROADCAST_SHAPE"):
            cell(h, u, dt=torch.ones(bad_shape))
        with pytest.raises(ValueError, match="INVALID_ROW_BROADCAST_SHAPE"):
            cell(h, u, sigma_dds=torch.ones(bad_shape))

    # 2. Signal bank rejects 1D `fundamentals` (preventing cross-row NaN wipe of PID 17!)
    n_b, d_b = 64, 16
    data_b = _make_realistic_prices(n_b, seed=1021)
    h_b = torch.randn(n_b, d_b, generator=torch.Generator().manual_seed(1022))
    pid_b = torch.cat(
        (torch.full((32,), 17, dtype=torch.long), torch.full((32,), 22, dtype=torch.long))
    )
    f_obs = torch.ones(n_b, dtype=torch.bool)
    fund_1d = torch.ones(n_b, dtype=torch.float32)
    fund_1d[40] = float("nan")
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d_b))
    with pytest.raises(ValueError, match="INVALID_2D_SHAPE"):
        bank(
            data_b["prices"],
            h_b,
            fundamentals=fund_1d,
            fundamentals_observed=f_obs,
            fm8_partition_ids=pid_b,
        )
    # Valid 2D `fundamentals` with NaN in PID 22 leaves ALL 32 rows of PID 17 eligible & 0-ULP!
    fund_2d = torch.randn(n_b, 4, generator=torch.Generator().manual_seed(1023))
    fund_2d_nan = fund_2d.clone()
    fund_2d_nan[40, 0] = float("nan")
    o_clean = bank(
        data_b["prices"],
        h_b,
        fundamentals=fund_2d,
        fundamentals_observed=f_obs,
        fm8_partition_ids=pid_b,
    )
    o_nan22 = bank(
        data_b["prices"],
        h_b,
        fundamentals=fund_2d_nan,
        fundamentals_observed=f_obs,
        fm8_partition_ids=pid_b,
    )
    assert float(o_nan22["eligible_mask"][:32, 20:24].sum().item()) == 128.0
    _assert_bitwise_equal(o_clean["sig_32"][:32], o_nan22["sig_32"][:32], "G4 2D fund PID-17 isol")

    # Other 2D optional inputs also reject 1D tensors fail-closed!
    with pytest.raises(ValueError, match="INVALID_2D_SHAPE"):
        bank(data_b["prices"], h_b, news=torch.ones(n_b), news_observed=f_obs)
    with pytest.raises(ValueError, match="INVALID_2D_SHAPE"):
        bank(data_b["prices"], h_b, charts=torch.ones(n_b))
    with pytest.raises(ValueError, match="INVALID_2D_SHAPE"):
        bank(data_b["prices"], h_b, macro=torch.ones(n_b))
    with pytest.raises(ValueError, match="INVALID_2D_SHAPE"):
        bank(data_b["prices"], h_b, physics_v4=torch.ones(n_b))
    with pytest.raises(ValueError, match="INVALID_2D_SHAPE"):
        bank(data_b["prices"], h_b, rmt_loadings=torch.ones(n_b))


def test_round3_p0_f4_01_t32_strict_post_mask_no_disabled_tool_leak() -> None:
    """`P0-F4-01`: Exact Astra repro — disabled `T31` (`prev_alpha`) has `0-ULP` effect on `T32`."""
    n, d = 32, 16
    data = _make_realistic_prices(n, seed=1030)
    h = torch.randn(n, d, generator=torch.Generator().manual_seed(1031))
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))

    mask_no_t31 = torch.ones(32, dtype=torch.float32)
    mask_no_t31[20:26] = 0.0
    mask_no_t31[30] = 0.0  # Disable T31!

    pa_a = torch.randn(n, generator=torch.Generator().manual_seed(1032))
    pa_b = torch.randn(n, generator=torch.Generator().manual_seed(1033)) * 50.0
    pa_nan = torch.full((n,), float("nan"))

    out_a = bank(data["prices"], h, prev_alpha=pa_a, era_tool_mask=mask_no_t31)
    out_b = bank(data["prices"], h, prev_alpha=pa_b, era_tool_mask=mask_no_t31)
    out_nan = bank(data["prices"], h, prev_alpha=pa_nan, era_tool_mask=mask_no_t31)

    assert float(out_a["eligible_mask"][:, 30].sum().item()) == 0.0
    assert torch.equal(out_a["sig_32"][:, 30], torch.zeros(n))
    _assert_bitwise_equal(out_a["sig_32"], out_b["sig_32"], "P0-F4-01 T31->T32 leak (perturbed)")
    _assert_bitwise_equal(out_a["sig_32"], out_nan["sig_32"], "P0-F4-01 T31->T32 leak (NaN)")
    _assert_bitwise_equal(out_a["eligible_mask"], out_b["eligible_mask"], "P0-F4-01 elig match")
    assert (
        float(out_a["sig_32"][:, 31].abs().max().item()) > 0.0
    )  # T32 remains active & non-trivial

    # When < 2 domains have active tools, T32 cleanly disables to 0.0 (no spurious dispersion!)
    mask_one_dom = torch.zeros(32, dtype=torch.float32)
    mask_one_dom[0:4] = 1.0
    mask_one_dom[31] = 1.0
    out_1d = bank(data["prices"], h, era_tool_mask=mask_one_dom)
    assert torch.equal(out_1d["eligible_mask"][:, 31], torch.zeros(n))
    assert torch.equal(out_1d["sig_32"][:, 31], torch.zeros(n))


def test_round3_p1_contractive_cap_frozen_params_and_empty_batch() -> None:
    """`P1-1..3`: Strict contraction cap, frozen LP-FT param exclusion, and empty batch `N=0`."""
    # P1-1: `lipschitz_cap=0.94` exceeds exact bound `2*sqrt(1*5)/(1+5)=0.745356` -> rejected!
    with pytest.raises(ValueError, match="lipschitz_cap"):
        f4p.F4ContractiveETD4RKConfig(hidden_dim=16, drive_dim=16, lipschitz_cap=0.94)
    # Default cap `0.90/sqrt(3) = 0.5196 < 0.7454` is strictly certified!
    cfg_ok = f4p.F4ContractiveETD4RKConfig(hidden_dim=16, drive_dim=16)
    assert cfg_ok.lipschitz_cap < 2.0 * math.sqrt(cfg_ok.tau_min * cfg_ok.tau_max) / (
        cfg_ok.tau_min + cfg_ok.tau_max
    )

    # P1-2: Frozen parameters MUST NOT be returned by `get_optimizer_param_groups()`!
    block = f4p.F4Wave3DBreakthroughBlock(
        f4p.F4Wave3DBlockConfig(hidden_dim=16, ctx_dim=12, k_loops=2)
    )
    assert sum(len(g["params"]) for g in block.get_optimizer_param_groups()) == 43
    for p in block.parameters():
        p.requires_grad_(False)
    assert block.get_optimizer_param_groups() == []

    # P1-3: Empty batch `N == 0` flows cleanly without `torch.cat([])` crash!
    for p in block.parameters():
        p.requires_grad_(True)
    out_empty = block(
        torch.zeros((0, 16), dtype=torch.float32),
        torch.zeros((0, 16), dtype=torch.float32),
        torch.zeros((0, 12), dtype=torch.float32),
    )
    assert out_empty["h_eff"].shape == (0, 16)
    assert out_empty["sig_32"].shape == (0, 32)
    assert torch.isfinite(out_empty["router_z_loss"])
    assert torch.isfinite(out_empty["domain_churn_reg"])


@settings(derandomize=True, database=None, max_examples=20)
@given(
    p_keep=st.sampled_from(f4p.FM8_LEGAL_CODES),
    p_pert=st.sampled_from(f4p.FM8_LEGAL_CODES),
    n_eq_d=st.sampled_from((4, 8, 12)),
    dt_is_col=st.booleans(),
    sigma_is_col=st.booleans(),
)
def test_round3_hypothesis_g3_g4_fm8_balance_and_clock_isolation(
    p_keep: int,
    p_pert: int,
    n_eq_d: int,
    dt_is_col: bool,
    sigma_is_col: bool,
) -> None:
    """Deterministic Hypothesis suite for `G3` per-FM-8 balance + `G4` `N=D` clock isolation."""
    # G4 clock isolation across all `(dt_shape, sigma_shape)` combinations at `N == D`
    gen = torch.Generator().manual_seed(1040 + n_eq_d)
    h = torch.randn(n_eq_d, n_eq_d, generator=gen)
    u = torch.randn(n_eq_d, n_eq_d, generator=gen)
    cell = f4p.F4ContractiveETD4RKCell(
        f4p.F4ContractiveETD4RKConfig(hidden_dim=n_eq_d, drive_dim=n_eq_d)
    )
    dt_t = torch.linspace(0.2, 0.8, n_eq_d)
    if dt_is_col:
        dt_t = dt_t.unsqueeze(-1)
    sig_a = torch.full((n_eq_d,), 0.018)
    sig_b = sig_a.clone()
    sig_b[-1] = 0.072
    if sigma_is_col:
        sig_a = sig_a.unsqueeze(-1)
        sig_b = sig_b.unsqueeze(-1)
    oa = cell(h, u, dt=dt_t, sigma_dds=sig_a)
    ob = cell(h, u, dt=dt_t, sigma_dds=sig_b)
    assert oa["dt_eff"].shape == (n_eq_d, 1)
    _assert_bitwise_equal(oa["h_next"][0], ob["h_next"][0], "Hypothesis G4 clock isolation")

    # G3 per-FM-8 balance bias isolation whenever `p_keep != p_pert`
    if p_keep != p_pert:
        n_m, d_m, c_m = 8, 8, 4
        pid = torch.cat(
            (torch.tensor([p_keep], dtype=torch.long), torch.full((7,), p_pert, dtype=torch.long))
        )
        hm = torch.randn(n_m, d_m, generator=torch.Generator().manual_seed(1050))
        sm = torch.randn(n_m, 32, generator=torch.Generator().manual_seed(1051))
        em = torch.ones(n_m, 32)
        em[:, 20:26] = 0.0
        cm = torch.randn(n_m, c_m, generator=torch.Generator().manual_seed(1052))
        hm2 = hm.clone()
        hm2[1:] = -hm2[1:] * 4.0
        ma = f4p.F4FourSuperDomainSwiGLUToolMLP(
            f4p.F4SuperDomainMLPConfig(
                hidden_dim=d_m, ctx_dim=c_m, tool_rank=4, balance_deadzone=0.0
            )
        )
        mb = f4p.F4FourSuperDomainSwiGLUToolMLP(
            f4p.F4SuperDomainMLPConfig(
                hidden_dim=d_m, ctx_dim=c_m, tool_rank=4, balance_deadzone=0.0
            )
        )
        mb.load_state_dict(ma.state_dict())
        ma.train()
        mb.train()
        for _ in range(2):
            ra = ma(hm, sm, em, cm, fm8_partition_ids=pid)
            rb = mb(hm2, sm, em, cm, fm8_partition_ids=pid)
            _assert_bitwise_equal(ra["h_eff"][0], rb["h_eff"][0], "Hypothesis G3 h_eff[0]")
            ma.post_step_maintenance(ra)
            mb.post_step_maintenance(rb)


@settings(derandomize=True, database=None, max_examples=20)
@given(
    disabled_extra=st.lists(st.integers(min_value=0, max_value=29), min_size=0, max_size=8),
    pa_scale=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_round3_hypothesis_p0_f4_01_t32_masked_tool_invariance(
    disabled_extra: list[int],
    pa_scale: float,
) -> None:
    """Deterministic Hypothesis suite: with T31 masked, `prev_alpha` has `0-ULP` effect on `T32`."""
    n, d = 16, 8
    data = _make_realistic_prices(n, seed=1060)
    h = torch.randn(n, d, generator=torch.Generator().manual_seed(1061))
    bank = f4p.F4CleanCausal26ToolArsenalBank(f4p.F4Clean26ToolConfig(hidden_dim=d))
    mask = torch.ones(32, dtype=torch.float32)
    mask[20:26] = 0.0
    mask[30] = 0.0  # T31 disabled
    for idx in disabled_extra:
        mask[idx] = 0.0
    pa1 = torch.linspace(-1.0, 1.0, n)
    pa2 = pa1 * float(pa_scale) + 3.5
    o1 = bank(data["prices"], h, prev_alpha=pa1, era_tool_mask=mask)
    o2 = bank(data["prices"], h, prev_alpha=pa2, era_tool_mask=mask)
    assert torch.isfinite(o1["sig_32"]).all()
    _assert_bitwise_equal(o1["sig_32"], o2["sig_32"], "Hypothesis P0-F4-01 T32 invariance")


def test_round4_new_p0_f4_a_block_entry_2d_shape_guard_zero_quadratic_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`NEW-P0-F4-A`: Reject 3D/mismatched `h0`/`prices`/`ctx` BEFORE `row_active` (`0` OOM)."""
    n_big, d, c = 15_000, 16, 12
    # Zero-copy strided broadcasts at N=15,000: old code allocated a 214.58 MiB (15k, 15k) mask!
    h_ok = torch.ones((1, d), dtype=torch.float32).expand(n_big, d)
    p_ok = torch.ones((1, 16), dtype=torch.float32).expand(n_big, 16)
    c_ok = torch.ones((1, c), dtype=torch.float32).expand(n_big, c)

    h_3d = torch.ones((1, 1, d), dtype=torch.float32).expand(n_big, 1, d)
    p_3d = torch.ones((1, 1, 16), dtype=torch.float32).expand(n_big, 1, 16)
    c_3d = torch.ones((1, 1, c), dtype=torch.float32).expand(n_big, 1, c)
    p_narrow = torch.ones((1, 8), dtype=torch.float32).expand(n_big, 8)
    p_row_mismatch = torch.ones((1, 16), dtype=torch.float32).expand(n_big + 1, 16)
    c_dim_mismatch = torch.ones((1, c + 1), dtype=torch.float32).expand(n_big, c + 1)
    h_dim_mismatch = torch.ones((1, d + 1), dtype=torch.float32).expand(n_big, d + 1)

    orig_isfinite = torch.isfinite
    isfinite_calls = 0

    def _spy_isfinite(t: torch.Tensor) -> torch.Tensor:
        nonlocal isfinite_calls
        isfinite_calls += 1
        return orig_isfinite(t)

    monkeypatch.setattr(torch, "isfinite", _spy_isfinite)

    for enabled in (True, False):
        block = f4p.F4Wave3DBreakthroughBlock(
            f4p.F4Wave3DBlockConfig(enabled=enabled, hidden_dim=d, ctx_dim=c, k_loops=2)
        )
        for bad_h, bad_p, bad_c in (
            (h_ok, p_3d, c_ok),
            (h_3d, p_ok, c_ok),
            (h_ok, p_ok, c_3d),
            (h_ok, p_narrow, c_ok),
            (h_ok, p_row_mismatch, c_ok),
            (h_ok, p_ok, c_dim_mismatch),
            (h_dim_mismatch, p_ok, c_ok),
        ):
            with pytest.raises(ValueError, match="INVALID_2D_SHAPE"):
                block(bad_h, bad_p, bad_c)
    # Zero `torch.isfinite` calls proves validation fires strictly BEFORE `row_active`!
    assert isfinite_calls == 0

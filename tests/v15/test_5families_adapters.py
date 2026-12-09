"""Exhaustive V15 Tier A tests for 5-Family Model Adapters (`F1`–`F5`) & `1926`/`2000` Bridges.

Verifies all `5 families x 2 datasets (dataset_1926 & dataset_2000) = 10` configurations:
- `enabled=False => 0.000e+00` bit-exact identity (outputs, RNG state, zero V15 gradients).
- Single-Zero `W_out=0` init => `0.000e+00` initial residual perturbation + step 0->1 wakeup.
- Strict 19-quantile monotonicity across all 10 canonical TradingView horizons, `p_ruin in [0, 1]`,
  `p_abstain in [0, 1]`, exact Jensen quadrature & `CRPS_mix` analytical witnesses, and finite
  gradients even under extreme 1929/2008/2020 tail stress inputs (`|x| ~ 1e4`, terminal ruin).
- Hard `MODE_A_PRE2024` rejection of ANY timestamp `>= 2024-01-01T00:00:00Z`.
- Structural `[ERA_ABSENT]=-1` honesty for `dataset_1926` pre-1992 intraday / pre-2000 streams.
- Hard `FM-8` cross-market & instrument-type isolation (`0.000e+00` drift with active non-zero
  `W_out` across US/CN/CRYPTO and `SINGLE_STOCK_US` vs `CRSP_PORTFOLIO_1926`).
- Live integration with `TemporalSSA` (`T-SSA`) and `CrossSectionalSSA` (`CS-SSA`) from
  `mars_titan.v15.kernels` (dense + sparse, future-mutation `0.000e+00` invariance, tied-score
  `0.000e+00` permutation equivariance, and `CausalLeadLagRingBuffer`).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.v15.contracts.horizon_labels import (
    HorizonSlot12 as ContractHorizonSlot12,
)
from mars_titan.v15.contracts.horizon_labels import (
    is_intraday_horizon,
    normalize_horizon_code_12,
    resolve_horizon_id,
)
from mars_titan.v15.families import (
    CANONICAL_12_HORIZONS,
    CANONICAL_FAMILY_IDS,
    CANONICAL_HORIZON_SLOTS,
    CANONICAL_QUADRATURE_WEIGHTS,
    CANONICAL_QUANTILE_LEVELS,
    CN_EXCHANGE_1990_START_TS_NS,
    CRYPTO_2017_START_TS_NS,
    CRYPTO_DAILY_2014_START_TS_NS,
    EARLIEST_VALID_TS_NS,
    EPS_RUIN_DEFAULT,
    ERA_ABSENT_FLAG,
    FRESH_FLAG,
    INT64_MIN,
    INTERSESSION_12_SUBBRANCH,
    INTRADAY_12_SUBBRANCH,
    INTRADAY_STREAM_IDX,
    MAX_VALID_ASSET_UID,
    NUM_CANONICAL_12_HORIZONS,
    NUM_CANONICAL_HORIZONS,
    NUM_CANONICAL_QUANTILES,
    PADDING_ASSET_UID,
    PRE2000_ALT_STREAM_INDICES,
    SEAL_CUTOFF_TS_NS,
    STALE_PIT_FLAG,
    STEP_MUTABLE_BUFFER_TOKENS,
    TELESCOPING_12_BRANCHES,
    TRADINGVIEW_10_HORIZONS,
    V15_FAMILIES_SCHEMA_VERSION,
    DataMode,
    DatasetEra,
    DatasetEraAdapter,
    DatasetEraAdapterConfig,
    DualSSABridge,
    DualSSABridgeConfig,
    HorizonId,
    HorizonSlot,
    HorizonSlot12,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    PanelAlignedKwarg,
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
    build_reference_backbone,
    compute_fm8_partition_ids,
    compute_unified_horizon_loss,
    create_v15_family_adapter,
    crps_mix_loss_fp64,
    derive_horizon_validity_mask_from_batch,
    extract_10_from_12_horizons,
    horizon_session_equivalents_for_market,
    invert_20atom_unconditional_simple_quantiles_fp64,
    list_family_dataset_matrix,
    map_unified_6stream_to_canonical_8stream,
    parse_data_mode,
    parse_dataset_era,
    pinball_loss_fp64,
    resolve_family_id,
    resolve_head_horizon_id,
    telescoping_consistency_loss_fp64,
    validate_asset_uid_range,
    validate_original_market_and_instrument,
)
from mars_titan.v15.kernels.ssa_cross_sectional import (
    CausalLeadLagRingBuffer,
    CrossSectionalSSA,
)
from mars_titan.v15.kernels.ssa_temporal import TemporalSSA

DAY_NS: int = 86_400_000_000_000
TS_1929_CRASH_NS: int = -1_267_833_600_000_000_000  # 1929-10-29T00:00:00Z
TS_1995_US_NS: int = 804_556_800_000_000_000  # 1995-07-01T00:00:00Z
TS_2008_GFC_NS: int = 1_221_436_800_000_000_000  # 2008-09-15T00:00:00Z
TS_2020_COVID_NS: int = 1_584_316_800_000_000_000  # 2020-03-16T00:00:00Z
TS_2023_LAST_DAY_NS: int = SEAL_CUTOFF_TS_NS - DAY_NS  # 2023-12-31T00:00:00Z
TS_2024_POST_SEAL_NS: int = SEAL_CUTOFF_TS_NS + 10 * DAY_NS  # 2024-01-11T00:00:00Z

MATRIX_10_CONFIGS: list[tuple[str, DatasetEra]] = list_family_dataset_matrix()


def _make_era_inputs(
    era: DatasetEra,
    *,
    b: int = 2,
    t: int = 4,
    n: int = 6,
    f_dim: int = 16,
    seed: int = 42,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Construct realistic deterministic typed inputs for ``dataset_1926`` or ``dataset_2000``."""
    gen = torch.Generator().manual_seed(seed)
    features = torch.randn((b, t, n, f_dim), generator=gen, dtype=torch.float32) * float(scale)

    if era == DatasetEra.DATASET_1926:
        # Mix of US single stocks and 1926 KF portfolios spanning 1929..1995 (< 2024 seal)
        asset_uid = torch.tensor([10_001 + i for i in range(n)], dtype=torch.int64)
        market_id = torch.full((n,), int(MarketId.US), dtype=torch.int64)
        n_stock = max(1, n // 2)
        inst_vals = [int(InstrumentType.SINGLE_STOCK_US)] * n_stock + [
            int(InstrumentType.CRSP_PORTFOLIO_1926)
        ] * (n - n_stock)
        instrument_type = torch.tensor(inst_vals, dtype=torch.int64)
        decision_ts_ns = torch.tensor(
            [TS_1929_CRASH_NS + i * DAY_NS for i in range(t)], dtype=torch.int64
        )
        label_avail_ts_ns = decision_ts_ns + 5 * DAY_NS
    else:
        # Modern multi-market panel: US + CN + CRYPTO in 2020 (< 2024 seal)
        asset_uid = torch.tensor([20_001 + i for i in range(n)], dtype=torch.int64)
        mkt_vals: list[int] = []
        inst_vals_2000: list[int] = []
        for idx in range(n):
            if idx % 3 == 0:
                mkt_vals.append(int(MarketId.US))
                inst_vals_2000.append(int(InstrumentType.SINGLE_STOCK_US))
            elif idx % 3 == 1:
                mkt_vals.append(int(MarketId.CN))
                inst_vals_2000.append(int(InstrumentType.SINGLE_STOCK_CN))
            else:
                mkt_vals.append(int(MarketId.CRYPTO))
                inst_vals_2000.append(int(InstrumentType.CRYPTO_PERP))
        market_id = torch.tensor(mkt_vals, dtype=torch.int64)
        instrument_type = torch.tensor(inst_vals_2000, dtype=torch.int64)
        decision_ts_ns = torch.tensor(
            [TS_2020_COVID_NS + i * DAY_NS for i in range(t)], dtype=torch.int64
        )
        label_avail_ts_ns = decision_ts_ns + 5 * DAY_NS

    return {
        "features": features,
        "asset_uid": asset_uid,
        "market_id": market_id,
        "instrument_type": instrument_type,
        "decision_ts_ns": decision_ts_ns,
        "label_avail_ts_ns": label_avail_ts_ns,
    }


def _activate_nonzero_w_out(wrapper: nn.Module, scale: float = 0.05) -> None:
    """Perturb Single-Zero W_out weights deterministically so residual paths are actively live."""
    with torch.no_grad():
        gen = torch.Generator().manual_seed(777)
        for mod in wrapper.ssa_bridge.w_out_modules():  # type: ignore[attr-defined]
            mod.weight.copy_(
                torch.randn(mod.weight.shape, generator=gen, dtype=mod.weight.dtype) * scale
            )
        era_w = wrapper.era_adapter.w_out.weight  # type: ignore[attr-defined]
        era_w.copy_(torch.randn(era_w.shape, generator=gen, dtype=era_w.dtype) * scale)


# ---------------------------------------------------------------------------
# 1. Full 5 Families x 2 Datasets = 10 Configurations Matrix Suite
# ---------------------------------------------------------------------------


def test_registry_matrix_has_exact_10_configs_and_v14_aliases() -> None:
    assert len(CANONICAL_FAMILY_IDS) == 5
    assert len(MATRIX_10_CONFIGS) == 10
    assert resolve_family_id("F1_apex_synthesis") == "F1"
    assert resolve_family_id("3MEM_M8_apex_synthesis") == "F1"
    assert resolve_family_id("F2_holonic_apex") == "F2"
    assert resolve_family_id("holographic_brain") == "F2"
    assert resolve_family_id("F3_apex_synthesis") == "F3"
    assert resolve_family_id("V12.5") == "F3"
    assert resolve_family_id("F4_arsenal32") == "F4"
    assert resolve_family_id("titans_cognitive_core") == "F4"
    assert resolve_family_id("F5_apex_synthesis") == "F5"
    assert resolve_family_id("OMNI_5FAM_APEX") == "F5"
    with pytest.raises(ValueError, match="Unknown family"):
        resolve_family_id("F6_nonexistent")


@pytest.mark.parametrize(("family_id", "dataset_era"), MATRIX_10_CONFIGS)
def test_10configs_off_switch_bit_exact_zero_drift(
    family_id: str,
    dataset_era: DatasetEra,
) -> None:
    """enabled=False MUST yield literal 0.000e+00 output diff, unchanged RNG, and zero V15 grads."""
    inputs = _make_era_inputs(dataset_era, b=2, t=4, n=6, f_dim=16, seed=11)
    backbone = build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=101)
    wrapper = create_v15_family_adapter(
        family_id,
        dataset_era,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=False,
    )
    # Even if W_out weights were non-zero, enabled=False MUST bypass with 0.000e+00 drift!
    _activate_nonzero_w_out(wrapper, scale=0.25)

    max_diff = wrapper.verify_off_switch_parity(inputs["features"])
    assert max_diff == 0.0

    # Verify zero gradients flow to any V15 adapter parameter when enabled=False
    wrapper.zero_grad(set_to_none=True)
    wrapper.set_enabled(False)
    out = wrapper(inputs["features"])
    out["final_hidden"].pow(2).mean().backward()
    for submod in wrapper.v15_submodules():
        for p in submod.parameters():
            assert p.grad is None

    # Verify forward_hidden off-switch returns exact input tensor object
    typed = wrapper.era_adapter.ingest(**inputs)
    h_probe = torch.randn(2, 4, 6, 32)
    h_out, h_hor, h_tr = wrapper.forward_hidden(h_probe, typed)
    assert h_out is h_probe
    assert float((h_out - h_probe).abs().max().item()) == 0.0
    assert h_hor is None and h_tr is None


@pytest.mark.parametrize(("family_id", "dataset_era"), MATRIX_10_CONFIGS)
def test_10configs_single_zero_init_and_step0_to_step1_gradient_wakeup(
    family_id: str,
    dataset_era: DatasetEra,
) -> None:
    """Single-Zero W_out=0 gives 0.000e+00 initial perturbation AND wakes up at step 0 -> step 1."""
    inputs = _make_era_inputs(dataset_era, b=2, t=4, n=6, f_dim=16, seed=22)
    backbone = build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=202)
    wrapper = create_v15_family_adapter(
        family_id,
        dataset_era,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=True,
    )

    # Confirm live T-SSA and CS-SSA kernel instances are attached
    assert isinstance(wrapper.ssa_bridge.temporal_ssa, TemporalSSA)
    assert isinstance(wrapper.ssa_bridge.cross_sectional_ssa, CrossSectionalSSA)

    typed = wrapper.era_adapter.ingest(**inputs)
    init_delta = wrapper.verify_single_zero_init(inputs["features"], typed_batch=typed)
    assert init_delta == 0.0

    # Step 0 backward: W_out MUST receive non-zero finite gradient (zero FM-5 deadlock!)
    wrapper.zero_grad(set_to_none=True)
    out0 = wrapper(inputs["features"], typed_batch=typed)
    assert float(out0["v15_residual_delta"].abs().max().item()) == 0.0
    y_target = torch.randn((2, 4, 6, NUM_CANONICAL_HORIZONS), dtype=torch.float32) * 0.05
    loss0 = compute_unified_horizon_loss(out0["v15_horizon"], target_simple=y_target)
    loss0.total_loss.backward()

    for w_out in wrapper.ssa_bridge.w_out_modules():
        assert w_out.weight.grad is not None
        assert bool(torch.isfinite(w_out.weight.grad).all().item())
        assert float(w_out.weight.grad.abs().max().item()) > 0.0
    assert wrapper.era_adapter.w_out.weight.grad is not None
    assert float(wrapper.era_adapter.w_out.weight.grad.abs().max().item()) > 0.0

    # Take 1 SGD step -> step 1 MUST awaken internal SSA Q/K/V weights with finite non-zero grads!
    with torch.no_grad():
        for p in wrapper.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.1)

    wrapper.zero_grad(set_to_none=True)
    out1 = wrapper(inputs["features"], typed_batch=typed)
    assert float(out1["v15_residual_delta"].abs().max().item()) > 0.0
    loss1 = compute_unified_horizon_loss(out1["v15_horizon"], target_simple=y_target)
    loss1.total_loss.backward()

    assert wrapper.ssa_bridge.temporal_ssa.w_q.weight.grad is not None
    assert float(wrapper.ssa_bridge.temporal_ssa.w_q.weight.grad.abs().max().item()) > 0.0
    assert wrapper.ssa_bridge.cross_sectional_ssa.w_q.weight.grad is not None
    assert float(wrapper.ssa_bridge.cross_sectional_ssa.w_q.weight.grad.abs().max().item()) > 0.0


@pytest.mark.parametrize(("family_id", "dataset_era"), MATRIX_10_CONFIGS)
def test_10configs_quantiles_ruin_abstain_and_extreme_tail_gradients(
    family_id: str,
    dataset_era: DatasetEra,
) -> None:
    """Verify strict 19Q monotonicity, bounds, and finite grads under 1929/2008/2020 tail stress."""
    # Extreme tail stress inputs: |x| ~ 1e4 + terminal ruin target (-1.0) + +500% squeeze
    inputs = _make_era_inputs(dataset_era, b=2, t=4, n=6, f_dim=16, seed=33, scale=1e4)
    backbone = build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=303)
    wrapper = create_v15_family_adapter(
        family_id,
        dataset_era,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=True,
    )
    _activate_nonzero_w_out(wrapper, scale=0.1)

    out = wrapper(
        inputs["features"],
        asset_uid=inputs["asset_uid"],
        market_id=inputs["market_id"],
        instrument_type=inputs["instrument_type"],
        decision_ts_ns=inputs["decision_ts_ns"],
        label_avail_ts_ns=inputs["label_avail_ts_ns"],
        return_trace=True,
    )
    hor = out["v15_horizon"]
    assert hor.horizon_names == CANONICAL_HORIZON_SLOTS
    assert hor.quantile_levels == CANONICAL_QUANTILE_LEVELS
    assert hor.quantiles_log.shape == (2, 4, 6, NUM_CANONICAL_HORIZONS, NUM_CANONICAL_QUANTILES)

    # Strict monotonicity across all 19 quantiles x 10 horizons (zero crossings!)
    q_diffs = hor.quantiles_log[..., 1:] - hor.quantiles_log[..., :-1]
    assert bool(torch.isfinite(hor.quantiles_log).all().item())
    assert bool((q_diffs > 0.0).all().item())

    # Valid probability bounds
    assert bool(((hor.p_ruin >= 0.0) & (hor.p_ruin <= 1.0)).all().item())
    assert bool(
        ((hor.ruin_recovery_factor >= 0.0) & (hor.ruin_recovery_factor <= EPS_RUIN_DEFAULT))
        .all()
        .item()
    )
    assert bool(((hor.p_abstain >= 0.0) & (hor.p_abstain <= 1.0)).all().item())
    assert bool(((hor.confidence >= 0.0) & (hor.confidence <= 1.0)).all().item())
    assert float(((hor.p_abstain + hor.confidence) - 1.0).abs().max().item()) <= 1e-6
    assert bool(torch.isfinite(hor.expected_simple_return).all().item())

    # Extreme target stress: 1929/2008 terminal ruin (-1.0), -99.995% near-ruin, +5.0 squeeze
    gen = torch.Generator().manual_seed(99)
    y_extreme = (
        torch.randn((2, 4, 6, NUM_CANONICAL_HORIZONS), generator=gen, dtype=torch.float32) * 0.25
    )
    y_extreme[0, 0, 0, :] = -1.0  # Total bankruptcy G == 0
    y_extreme[0, 1, 1, :] = -0.99995  # Near-ruin 0 < G <= eps_ruin
    y_extreme[1, 2, 2, :] = 5.0  # +500% extreme squeeze
    y_extreme[1, 3, 3, :] = float("nan")  # Masked immature cell MUST never pollute gradients!

    mask_valid = torch.ones((2, 4, 6, NUM_CANONICAL_HORIZONS), dtype=torch.bool)
    mask_valid[1, 3, 3, :] = False

    wrapper.zero_grad(set_to_none=True)
    loss_bd = compute_unified_horizon_loss(hor, target_simple=y_extreme, mask_valid=mask_valid)
    assert bool(torch.isfinite(loss_bd.total_loss).item())
    assert float(loss_bd.crps_mix_loss.item()) >= 0.0
    loss_bd.total_loss.backward()

    checked_grads = 0
    for name, param in wrapper.named_parameters():
        if param.grad is not None:
            assert bool(torch.isfinite(param.grad).all().item()), f"Non-finite grad in {name}"
            checked_grads += 1
    assert checked_grads > 20


@pytest.mark.parametrize(("family_id", "dataset_era"), MATRIX_10_CONFIGS)
def test_10configs_determinism_params_and_checkpoint_metadata(
    family_id: str,
    dataset_era: DatasetEra,
) -> None:
    """Verify determinism, parameter counts, and fail-closed Mode A checkpoint serialization."""
    inputs = _make_era_inputs(dataset_era, b=1, t=3, n=6, f_dim=16, seed=44)
    backbone = build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=404)
    wrapper = create_v15_family_adapter(
        family_id,
        dataset_era,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=True,
    )
    _activate_nonzero_w_out(wrapper, scale=0.05)

    # Parameter summary checks
    ps = wrapper.parameter_summary()
    assert ps["backbone_total"] > 0
    assert ps["v15_era_adapter"] > 0
    assert ps["v15_dual_ssa"] > 0
    assert ps["v15_horizon_head"] > 0
    assert ps["v15_total"] == ps["v15_era_adapter"] + ps["v15_dual_ssa"] + ps["v15_horizon_head"]
    assert ps["grand_total"] == ps["backbone_total"] + ps["v15_total"]

    # Exact bit-for-bit determinism across repeated runs
    typed = wrapper.era_adapter.ingest(**inputs)
    with torch.no_grad():
        out_a = wrapper(inputs["features"], typed_batch=typed)
        out_b = wrapper(inputs["features"], typed_batch=typed)
    assert float((out_a["v15_hidden"] - out_b["v15_hidden"]).abs().max().item()) == 0.0
    assert (
        float(
            (out_a["v15_horizon"].quantiles_log - out_b["v15_horizon"].quantiles_log)
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # Serialization metadata & fail-closed reload checks
    payload = wrapper.state_dict_with_metadata()
    meta = payload["v15_metadata"]
    assert meta["v15_schema_version"] == V15_FAMILIES_SCHEMA_VERSION
    assert meta["family_id"] == family_id
    assert meta["dataset_era"] == dataset_era.value
    assert meta["mode"] == DataMode.MODE_A_PRE2024.value
    assert len(meta["config_sha256"]) == 64

    # Valid round-trip reload into fresh instance
    bb2 = build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=999)
    w2 = create_v15_family_adapter(
        family_id, dataset_era, bb2, data_mode=DataMode.MODE_A_PRE2024, hidden_dim=32, enabled=True
    )
    w2.load_state_dict_with_metadata(payload)
    with torch.no_grad():
        out_reloaded = w2(inputs["features"], typed_batch=typed)
    assert float((out_a["v15_hidden"] - out_reloaded["v15_hidden"]).abs().max().item()) == 0.0

    # Fail-closed: Mode B checkpoint MUST NOT load into Mode A wrapper!
    bad_mode_payload = {
        "v15_metadata": {**meta, "mode": DataMode.MODE_B_LIVE_T0.value},
        "state_dict": payload["state_dict"],
    }
    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        w2.load_state_dict_with_metadata(bad_mode_payload)


# ---------------------------------------------------------------------------
# 2. Mode A Seal, Causality, Era Honesty, and Finite Invariants
# ---------------------------------------------------------------------------


def test_mode_a_hard_rejection_of_2024_timestamps() -> None:
    """MODE_A_PRE2024 rejects ANY timestamp >= 2024-01-01T00:00:00Z immediately."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=32,
        )
    )
    base = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=3, n=3, f_dim=8)

    # Exact cutoff boundary 2024-01-01T00:00:00Z in decision_ts_ns -> ValueError
    bad_dec = base["decision_ts_ns"].clone()
    bad_dec[-1] = SEAL_CUTOFF_TS_NS
    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        adapter.ingest(**{**base, "decision_ts_ns": bad_dec})

    # Post-cutoff 2024 timestamp in label_avail_ts_ns (2023 H_1Y maturing in 2024) -> ValueError
    dec_2023 = torch.tensor(
        [TS_2023_LAST_DAY_NS - 2 * DAY_NS, TS_2023_LAST_DAY_NS - DAY_NS, TS_2023_LAST_DAY_NS],
        dtype=torch.int64,
    )
    lbl_2024 = dec_2023 + 30 * DAY_NS  # crosses into 2024!
    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        adapter.ingest(**{**base, "decision_ts_ns": dec_2023, "label_avail_ts_ns": lbl_2024})

    # Post-cutoff timestamp in public_avail_ts_ns -> ValueError
    pub_2024 = torch.tensor(
        [TS_2020_COVID_NS, TS_2020_COVID_NS, SEAL_CUTOFF_TS_NS], dtype=torch.int64
    )
    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        adapter.ingest(**{**base, "public_avail_ts_ns": pub_2024})

    # Mode B allows >= 2024-01-01 timestamps cleanly
    adapter_b = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_B_LIVE_T0,
            hidden_dim=32,
        )
    )
    dec_2024 = torch.tensor(
        [SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS + DAY_NS, TS_2024_POST_SEAL_NS], dtype=torch.int64
    )
    batch_b = adapter_b.ingest(
        **{**base, "decision_ts_ns": dec_2024, "label_avail_ts_ns": dec_2024 + DAY_NS}
    )
    assert batch_b.data_mode == DataMode.MODE_B_LIVE_T0


def test_dataset_1926_era_absent_flags_and_honesty_guards() -> None:
    """Verify [ERA_ABSENT]=-1 flags pre-1992/pre-2000 and rejection of dishonest fresh flags."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=32,
        )
    )
    # 3 timesteps spanning 1929 (pre-1992), 1995 (1992-1999 intraday), and 2008 (modern US)
    feat = torch.randn((1, 3, 2, 8), dtype=torch.float32)
    uid = torch.tensor([101, 102], dtype=torch.int64)
    mkt = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.CRSP_PORTFOLIO_1926)],
        dtype=torch.int64,
    )
    dec = torch.tensor([TS_1929_CRASH_NS, TS_1995_US_NS, TS_2008_GFC_NS], dtype=torch.int64)

    batch = adapter.ingest(
        features=feat, asset_uid=uid, market_id=mkt, instrument_type=inst, decision_ts_ns=dec
    )

    # Asset 0 (SINGLE_STOCK_US):
    # - t=0 (1929): intraday_1m == -1 (ERA_ABSENT), alt streams 4..7 == -1 (ERA_ABSENT)
    assert int(batch.presence_flags[0, 0, 0, INTRADAY_STREAM_IDX].item()) == ERA_ABSENT_FLAG
    assert int(batch.absent_reason[0, 0, 0, INTRADAY_STREAM_IDX].item()) == int(
        LabelAbsentReason.ERA_ABSENT
    )
    for s_idx in PRE2000_ALT_STREAM_INDICES:
        assert int(batch.presence_flags[0, 0, 0, s_idx].item()) == ERA_ABSENT_FLAG
    # - t=1 (1995): intraday_1m == +1 (real 1992-1999 US 1m bars), alt streams 4..7 == -1
    assert int(batch.presence_flags[0, 1, 0, INTRADAY_STREAM_IDX].item()) == FRESH_FLAG
    for s_idx in PRE2000_ALT_STREAM_INDICES:
        assert int(batch.presence_flags[0, 1, 0, s_idx].item()) == ERA_ABSENT_FLAG
    # - t=2 (2008): US modern streams 0..6 == +1, crypto_derivs (7) == -1
    assert int(batch.presence_flags[0, 2, 0, 4].item()) == FRESH_FLAG
    assert int(batch.presence_flags[0, 2, 0, 7].item()) == ERA_ABSENT_FLAG

    # Asset 1 (CRSP_PORTFOLIO_1926): intraday & alt streams strictly -1 across all eras,
    # and FM-8 partition strictly disjoint from SINGLE_STOCK_US!
    assert int(batch.presence_flags[0, 1, 1, INTRADAY_STREAM_IDX].item()) == ERA_ABSENT_FLAG
    assert int(batch.fm8_partition_id[0, 0, 0].item()) != int(
        batch.fm8_partition_id[0, 0, 1].item()
    )

    # Dishonest pre-1992 intraday_1m = +1 MUST be rejected!
    dishonest = batch.presence_flags.clone()
    dishonest[0, 0, 0, INTRADAY_STREAM_IDX] = FRESH_FLAG
    with pytest.raises(ValueError, match="ERA HONESTY VIOLATION"):
        adapter.ingest(
            features=feat,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=dec,
            presence_flags=dishonest,
        )


def test_defense_in_depth_rejects_nan_inf_lookahead_duplicates_and_bad_pairs() -> None:
    """Validate all defense-in-depth guards in DatasetEraAdapter.ingest."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=32,
        )
    )
    base = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=3, n=3, f_dim=8)

    # 1. NaN feature -> immediate ValueError
    nan_feat = base["features"].clone()
    nan_feat[0, 1, 0, 2] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE"):
        adapter.ingest(**{**base, "features": nan_feat})

    # 2. Inf feature -> immediate ValueError
    inf_feat = base["features"].clone()
    inf_feat[0, 0, 2, 0] = float("inf")
    with pytest.raises(ValueError, match="NON-FINITE"):
        adapter.ingest(**{**base, "features": inf_feat})

    # 3. BF16/FP16 features rejected under U01
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        adapter.ingest(**{**base, "features": base["features"].to(dtype=torch.bfloat16)})

    # 4. Lookahead public_avail_ts_ns > decision_ts_ns rejected
    pub_lookahead = base["decision_ts_ns"] + 1
    with pytest.raises(ValueError, match="CAUSAL LOOKAHEAD"):
        adapter.ingest(**{**base, "public_avail_ts_ns": pub_lookahead})

    # 5. Duplicate asset_uid within a session rejected (331 US-1926 vs Crypto collision guard)
    dup_uid = torch.tensor([42, 42, 99], dtype=torch.int64)
    with pytest.raises(ValueError, match="DUPLICATE ASSET_UID"):
        adapter.ingest(**{**base, "asset_uid": dup_uid})

    # 6. Illegal (market_id, instrument_type) FM-8 pairing rejected
    bad_inst = torch.tensor(
        [
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.CRYPTO_PERP),
        ],
        dtype=torch.int64,
    )
    with pytest.raises(ValueError, match="FM-8 ILLEGAL PAIR"):
        adapter.ingest(**{**base, "instrument_type": bad_inst})

    # 7. Interoperability with sibling mars_titan.v15.contracts.types.DataMode enum
    from mars_titan.v15.contracts.types import DataMode as ContractDataMode

    cfg_interop = DatasetEraAdapterConfig(
        dataset_era=DatasetEra.DATASET_2000,
        data_mode=ContractDataMode.MODE_A_PRE2024,  # type: ignore[arg-type]
        hidden_dim=32,
    )
    assert cfg_interop.data_mode == DataMode.MODE_A_PRE2024


# ---------------------------------------------------------------------------
# 3. Hard FM-8 Cross-Market Isolation (0.000e+00 with Active Non-Zero W_out!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", CANONICAL_FAMILY_IDS)
def test_fm8_cross_market_isolation_exact_zero_drift_all_5_families(family_id: str) -> None:
    """Mutating CN or CRYPTO assets MUST change US outputs by literal 0.000e+00 (active W_out!)."""
    inputs = _make_era_inputs(DatasetEra.DATASET_2000, b=2, t=4, n=9, f_dim=16, seed=55)
    backbone = build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=505)
    wrapper = create_v15_family_adapter(
        family_id,
        DatasetEra.DATASET_2000,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=True,
    )
    _activate_nonzero_w_out(wrapper, scale=0.15)

    us_mask = inputs["market_id"] == int(MarketId.US)
    cn_mask = inputs["market_id"] == int(MarketId.CN)
    crypto_mask = inputs["market_id"] == int(MarketId.CRYPTO)
    assert int(us_mask.sum().item()) == 3
    assert int(cn_mask.sum().item()) == 3
    assert int(crypto_mask.sum().item()) == 3

    with torch.no_grad():
        out_base = wrapper(
            inputs["features"],
            asset_uid=inputs["asset_uid"],
            market_id=inputs["market_id"],
            instrument_type=inputs["instrument_type"],
            decision_ts_ns=inputs["decision_ts_ns"],
            label_avail_ts_ns=inputs["label_avail_ts_ns"],
        )

        # Mutate ONLY CN assets violently (+500.0)
        feat_mut_cn = inputs["features"].clone()
        feat_mut_cn[:, :, cn_mask, :] = feat_mut_cn[:, :, cn_mask, :] * -7.0 + 500.0
        out_mut_cn = wrapper(
            feat_mut_cn,
            asset_uid=inputs["asset_uid"],
            market_id=inputs["market_id"],
            instrument_type=inputs["instrument_type"],
            decision_ts_ns=inputs["decision_ts_ns"],
            label_avail_ts_ns=inputs["label_avail_ts_ns"],
        )

    # Confirm CN outputs ACTUALLY changed (positive control — not a dead zero path!)
    cn_hid_change = float(
        (out_base["v15_hidden"][:, :, cn_mask, :] - out_mut_cn["v15_hidden"][:, :, cn_mask, :])
        .abs()
        .max()
        .item()
    )
    assert cn_hid_change > 1e-2

    # US AND CRYPTO outputs MUST change by literal 0.000e+00!
    for m_label, keep_mask in (("US", us_mask), ("CRYPTO", crypto_mask)):
        h_diff = float(
            (
                out_base["v15_hidden"][:, :, keep_mask, :]
                - out_mut_cn["v15_hidden"][:, :, keep_mask, :]
            )
            .abs()
            .max()
            .item()
        )
        q_diff = float(
            (
                out_base["v15_horizon"].quantiles_log[:, :, keep_mask, :, :]
                - out_mut_cn["v15_horizon"].quantiles_log[:, :, keep_mask, :, :]
            )
            .abs()
            .max()
            .item()
        )
        r_diff = float(
            (
                out_base["v15_horizon"].p_ruin[:, :, keep_mask, :]
                - out_mut_cn["v15_horizon"].p_ruin[:, :, keep_mask, :]
            )
            .abs()
            .max()
            .item()
        )
        a_diff = float(
            (
                out_base["v15_horizon"].p_abstain[:, :, keep_mask, :]
                - out_mut_cn["v15_horizon"].p_abstain[:, :, keep_mask, :]
            )
            .abs()
            .max()
            .item()
        )
        assert h_diff == 0.0, f"{family_id} {m_label} hidden leaked {h_diff}"
        assert q_diff == 0.0, f"{family_id} {m_label} quantiles leaked {q_diff}"
        assert r_diff == 0.0, f"{family_id} {m_label} p_ruin leaked {r_diff}"
        assert a_diff == 0.0, f"{family_id} {m_label} p_abstain leaked {a_diff}"


def test_fm8_1926_isolates_crsp_portfolios_from_single_stocks() -> None:
    """In dataset_1926, mutating CRSP_PORTFOLIO_1926 states changes SINGLE_STOCK_US by 0.0."""
    inputs = _make_era_inputs(DatasetEra.DATASET_1926, b=1, t=4, n=6, f_dim=16, seed=66)
    backbone = build_reference_backbone("F3", feature_dim=16, hidden_dim=32, seed=606)
    wrapper = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_1926,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=True,
    )
    _activate_nonzero_w_out(wrapper, scale=0.15)

    stock_mask = inputs["instrument_type"] == int(InstrumentType.SINGLE_STOCK_US)
    port_mask = inputs["instrument_type"] == int(InstrumentType.CRSP_PORTFOLIO_1926)

    with torch.no_grad():
        out_base = wrapper(
            inputs["features"],
            asset_uid=inputs["asset_uid"],
            market_id=inputs["market_id"],
            instrument_type=inputs["instrument_type"],
            decision_ts_ns=inputs["decision_ts_ns"],
        )
        feat_mut = inputs["features"].clone()
        feat_mut[:, :, port_mask, :] += 250.0
        out_mut = wrapper(
            feat_mut,
            asset_uid=inputs["asset_uid"],
            market_id=inputs["market_id"],
            instrument_type=inputs["instrument_type"],
            decision_ts_ns=inputs["decision_ts_ns"],
        )

    assert (
        float(
            (
                out_base["v15_hidden"][:, :, stock_mask, :]
                - out_mut["v15_hidden"][:, :, stock_mask, :]
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )


# ---------------------------------------------------------------------------
# 4. Live T-SSA & CS-SSA Kernel Integration: Causality, Sparse, Ties, Ring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_sparse", [False, True])
def test_live_dual_ssa_future_mutation_invariance_zero_leak(force_sparse: bool) -> None:
    """Mutating future timesteps t' > t MUST yield literal 0.000e+00 change at steps <= t."""
    t_len = 16
    inputs = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=t_len, n=6, f_dim=16, seed=77)
    backbone = build_reference_backbone("F2", feature_dim=16, hidden_dim=32, seed=707)
    wrapper = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        t_block_size=4,
        t_top_k_blocks=2,
        t_window_size=4,
        enabled=True,
    )
    _activate_nonzero_w_out(wrapper, scale=0.15)

    cutoff_t = 9
    feat_mut = inputs["features"].clone()
    feat_mut[:, cutoff_t:, :, :] = feat_mut[:, cutoff_t:, :, :] * -5.0 + 1000.0

    with torch.no_grad():
        out_a = wrapper(
            inputs["features"],
            asset_uid=inputs["asset_uid"],
            market_id=inputs["market_id"],
            instrument_type=inputs["instrument_type"],
            decision_ts_ns=inputs["decision_ts_ns"],
            force_sparse=force_sparse,
            force_dense=not force_sparse,
            return_trace=True,
        )
        out_b = wrapper(
            feat_mut,
            asset_uid=inputs["asset_uid"],
            market_id=inputs["market_id"],
            instrument_type=inputs["instrument_type"],
            decision_ts_ns=inputs["decision_ts_ns"],
            force_sparse=force_sparse,
            force_dense=not force_sparse,
            return_trace=True,
        )

    assert out_a["v15_ssa_trace"].temporal_trace.mode == ("sparse" if force_sparse else "dense")
    # Positive control: future steps >= cutoff_t MUST differ
    fut_diff = float(
        (out_a["v15_hidden"][:, cutoff_t:, :, :] - out_b["v15_hidden"][:, cutoff_t:, :, :])
        .abs()
        .max()
        .item()
    )
    assert fut_diff > 1e-2

    # Past/present steps < cutoff_t MUST be 0.000e+00 bit-exact!
    past_diff = float(
        (out_a["v15_hidden"][:, :cutoff_t, :, :] - out_b["v15_hidden"][:, :cutoff_t, :, :])
        .abs()
        .max()
        .item()
    )
    assert past_diff == 0.0


def test_live_dual_ssa_tied_score_permutation_equivariance_and_lead_lag_ring() -> None:
    """Verify exact 0.000e+00 permutation equivariance under exact tied scores + live lead ring."""
    cfg = DualSSABridgeConfig(
        hidden_dim=32,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=8,
        cs_k_peer=3,
        cs_k_lead=3,
        cs_dense_threshold=4,
        enabled=True,
    )
    bridge = DualSSABridge(cfg)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(808)
        for mod in bridge.w_out_modules():
            mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen) * 0.1)

    # Create 8 US assets where pairs share IDENTICAL hidden states (exact tied scores!)
    n = 8
    base_vec = torch.randn((1, 2, 1, 32), generator=torch.Generator().manual_seed(81))
    h = base_vec.expand(1, 2, n, 32).clone()
    h[:, :, 0, :] *= 1.5
    h[:, :, 4, :] *= 1.5  # exact tie with asset 0!
    uids = torch.tensor([500, 100, 900, 200, 700, 300, 800, 400], dtype=torch.int64)
    mkts = torch.full((n,), int(MarketId.US), dtype=torch.int64)
    insts = torch.full((n,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec = torch.tensor([TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS], dtype=torch.int64)

    # Populate a live CausalLeadLagRingBuffer with session -1 lagged states
    ring = CausalLeadLagRingBuffer(lags=(1, 2, 5))
    ring.push_session(
        session_idx=0,
        states=h[0, 0].detach(),
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        avail_ts_ns=torch.full((n,), TS_2020_COVID_NS - DAY_NS, dtype=torch.int64),
    )

    perm = torch.tensor([3, 7, 1, 5, 0, 6, 2, 4], dtype=torch.long)
    inv_perm = torch.argsort(perm)

    with torch.no_grad():
        y_orig = bridge(
            h,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            lead_ring=ring,
            base_session_idx=1,
            force_sparse=True,
        )
        y_perm = bridge(
            h[:, :, perm, :],
            asset_uid=uids[perm],
            market_id=mkts[perm],
            instrument_type=insts[perm],
            decision_ts_ns=dec,
            lead_ring=ring,
            base_session_idx=1,
            force_sparse=True,
        )
        y_unperm = y_perm[:, :, inv_perm, :]

    assert float((y_orig - y_unperm).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Mathematical Witnesses: CRPS_mix, Jensen 19Q Quadrature, No sqrt(h)
# ---------------------------------------------------------------------------


def test_crps_mix_and_jensen_19q_analytical_fp64_witnesses() -> None:
    """Verify exact FP64 CRPS_mix ruin-mixture identity & §17.4 B lognormal 19Q witness."""
    # Witness A: Exact quadrature weights sum to 1.000000000000000
    assert abs(sum(CANONICAL_QUADRATURE_WEIGHTS) - 1.0) <= 1e-15

    # Witness B: §17.4 B lognormal mu_log=-0.02, sigma_log=0.40
    # Exact E[expm1(X)] = exp(-0.02 + 0.5 * 0.4^2) - 1 = exp(0.06) - 1 = +6.18365465%
    # 19Q quadrature = +6.048670% -> 13.50 bps residual (vs 816 bps naive expm1(mu_log))!
    taus = torch.tensor(CANONICAL_QUANTILE_LEVELS, dtype=torch.float64)
    z_norm = torch.distributions.Normal(0.0, 1.0).icdf(taus)
    q_log = -0.02 + 0.40 * z_norm
    omega = torch.tensor(CANONICAL_QUADRATURE_WEIGHTS, dtype=torch.float64)
    e_quad = float((omega * torch.expm1(q_log)).sum().item())
    e_exact = math.exp(-0.02 + 0.5 * 0.40 * 0.40) - 1.0
    err_bps = abs(e_quad - e_exact) * 1e4
    assert err_bps <= 15.0  # Spec §17.4 B exact budget: 13.50 bps <= 15 bps!

    # Witness C: Exact CRPS_mix witness: p_ruin=0.5 at -1.0, surviving 0.5 at 0.0, y=0.0
    # Analytical CRPS = integral_{-1}^0 (0.5)^2 dx = 0.25 exact!
    q_zero = torch.zeros((1, NUM_CANONICAL_HORIZONS, NUM_CANONICAL_QUANTILES), dtype=torch.float64)
    p_half = torch.full((1, NUM_CANONICAL_HORIZONS), 0.5, dtype=torch.float64)
    rec_zero = torch.zeros((1, NUM_CANONICAL_HORIZONS), dtype=torch.float64)
    y_zero = torch.zeros((1, NUM_CANONICAL_HORIZONS), dtype=torch.float64)
    crps_val = float(crps_mix_loss_fp64(q_zero, p_half, rec_zero, y_zero).item())
    assert abs(crps_val - 0.25) <= 1e-14

    # Witness D: Pinball & telescoping losses return exact 0.0 on all-masked batches without NaN
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16))
    h_in = torch.randn((2, 3, 16), dtype=torch.float32, requires_grad=True)
    hor_out = head(h_in)
    all_false = torch.zeros((2, 3, NUM_CANONICAL_HORIZONS), dtype=torch.bool)
    p_empty = pinball_loss_fp64(
        hor_out.quantiles_log,
        torch.full((2, 3, NUM_CANONICAL_HORIZONS), float("nan")),
        mask_log=all_false,
    )
    t_empty = telescoping_consistency_loss_fp64(hor_out, mask_log=all_false)
    assert float(p_empty.item()) == 0.0
    assert float(t_empty.item()) == 0.0
    (p_empty + t_empty).backward()
    assert h_in.grad is not None and bool(torch.isfinite(h_in.grad).all().item())

    # Witness E: Strictly independent 10-horizon parameters (NOT y1 * sqrt(h)!)
    assert HorizonSlot.H_1W == HorizonSlot.H_7D == 6
    q1d = hor_out.quantiles_log[..., int(HorizonSlot.H_1D), :]
    q1y = hor_out.quantiles_log[..., int(HorizonSlot.H_1Y), :]
    assert float((q1y - q1d * math.sqrt(252.0)).abs().max().item()) > 1e-3


def test_v14_dict_backbone_passthrough_preserves_existing_keys_and_padding() -> None:
    """Wrap a V14 dict-emitting backbone preserving all V14 keys intact + padding mask safety."""

    class _V14StyleDictBackbone(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.proj = nn.Linear(in_dim, hidden_dim)
            self.v14_head = nn.Linear(hidden_dim, 6)

        def forward(self, batch_or_x: torch.Tensor) -> dict[str, torch.Tensor]:
            h = torch.tanh(self.proj(batch_or_x))
            return {
                "final_hidden": h,
                "pred_return": self.v14_head(h),
                "v14_custom_tag": h.mean(dim=-1),
            }

    bb = _V14StyleDictBackbone(16, 32)
    wrapper = create_v15_family_adapter(
        "F1_apex_synthesis",
        DatasetEra.DATASET_1926,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        enabled=True,
    )
    inputs = _make_era_inputs(DatasetEra.DATASET_1926, b=1, t=3, n=4, f_dim=16, seed=123)
    # Mark asset index 3 as SoA padding sentinel (-1)
    uid_padded = inputs["asset_uid"].clone()
    uid_padded[-1] = PADDING_ASSET_UID
    _activate_nonzero_w_out(wrapper, scale=0.1)

    out = wrapper(
        inputs["features"],
        asset_uid=uid_padded,
        market_id=inputs["market_id"],
        instrument_type=inputs["instrument_type"],
        decision_ts_ns=inputs["decision_ts_ns"],
    )
    # All V14 keys preserved untouched
    assert "pred_return" in out and out["pred_return"].shape == (1, 3, 4, 6)
    assert "v14_custom_tag" in out
    # Padding slot MUST receive exact 0.0 residual delta!
    assert float(out["v15_residual_delta"][:, :, -1, :].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Canonical 12-Horizon Superset (`H_1M .. H_1Y` + `H_O2O`) Additive Upgrade
# ---------------------------------------------------------------------------


def test_12horizon_canonical_slots_and_telescoping_exact_chain() -> None:
    """Verify 12-slot contract, disjoint clock-consistent telescoping, and O2O isolation."""
    assert TRADINGVIEW_10_HORIZONS == CANONICAL_HORIZON_SLOTS
    assert CANONICAL_12_HORIZONS == (
        "H_1MIN",
        "H_5M",
        "H_15M",
        "H_30M",
        "H_1H",
        "H_4H",
        "H_1D",
        "H_O2O",
        "H_1W",
        "H_1MTH",
        "H_3MTH",
        "H_1Y",
    )
    assert len(CANONICAL_12_HORIZONS) == NUM_CANONICAL_12_HORIZONS == 12
    assert HorizonSlot12.H_1W == HorizonSlot12.H_7D == 8
    assert HorizonSlot12.H_1M == 0 and HorizonSlot12.H_30M == 3 and HorizonSlot12.H_1MTH == 9
    assert TELESCOPING_12_BRANCHES == (INTRADAY_12_SUBBRANCH, INTERSESSION_12_SUBBRANCH)

    head12 = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=32, n_horizons=NUM_CANONICAL_12_HORIZONS)
    )
    h = torch.randn((2, 3, 4, 32), dtype=torch.float64)
    out = head12(h)
    assert out.horizon_names == CANONICAL_12_HORIZONS
    assert out.quantiles_log.shape == (2, 3, 4, 12, NUM_CANONICAL_QUANTILES)

    # Disjoint clock-consistent telescoping:
    # Intraday: H_1MIN -> H_5M -> H_15M -> H_30M -> H_1H -> H_4H
    # Inter-session C2C: resets cleanly at H_1D -> H_1W -> H_1MTH -> H_3MTH -> H_1Y
    mu_t = out.mu_log_telescoped
    inc = out.branch_log_increments
    for branch in TELESCOPING_12_BRANCHES:
        assert float((mu_t[..., branch[0]] - inc[..., branch[0]]).abs().max().item()) <= 1e-15
        for idx_prev, idx_next in zip(branch[:-1], branch[1:], strict=True):
            tele_err = float(
                (mu_t[..., idx_next] - (mu_t[..., idx_prev] + inc[..., idx_next]))
                .abs()
                .max()
                .item()
            )
            assert tele_err <= 1e-14

    # Clock isolation: mutating H_4H changes H_1D..H_1Y by 0.000e+00!
    inc_4h_mut = inc.clone()
    inc_4h_mut[..., int(HorizonSlot12.H_4H)] += 1.0
    mu_4h_mut = head12._assemble_branch_telescoped_mu(inc_4h_mut)
    for slot_idx in INTERSESSION_12_SUBBRANCH:
        assert float((mu_4h_mut[..., slot_idx] - mu_t[..., slot_idx]).abs().max().item()) == 0.0
    assert (
        float(
            (mu_4h_mut[..., int(HorizonSlot12.H_O2O)] - mu_t[..., int(HorizonSlot12.H_O2O)])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # H_O2O (slot 7) is standalone: mutating its increment changes BOTH branches by 0.000e+00!
    assert float((mu_t[..., int(HorizonSlot12.H_O2O)] - inc[..., 7]).abs().max().item()) <= 1e-15
    inc_mut = inc.clone()
    inc_mut[..., int(HorizonSlot12.H_O2O)] += 1.25
    mu_mut = head12._assemble_branch_telescoped_mu(inc_mut)
    for branch in TELESCOPING_12_BRANCHES:
        for slot_idx in branch:
            assert float((mu_mut[..., slot_idx] - mu_t[..., slot_idx]).abs().max().item()) == 0.0

    # 12 -> 10 projection matches the 10 TradingView slots exactly
    q10_proj = extract_10_from_12_horizons(out.quantiles_log, horizon_dim=-2)
    assert q10_proj.shape == (2, 3, 4, 10, NUM_CANONICAL_QUANTILES)
    assert float((q10_proj[..., 0, :] - out.quantiles_log[..., 1, :]).abs().max().item()) == 0.0
    assert float((q10_proj[..., 9, :] - out.quantiles_log[..., 11, :]).abs().max().item()) == 0.0


@pytest.mark.parametrize(("family_id", "dataset_era"), MATRIX_10_CONFIGS)
def test_10configs_12horizon_superset_end_to_end_and_pre1992_mask(
    family_id: str,
    dataset_era: DatasetEra,
) -> None:
    """Verify all 5 families x 2 datasets in 12-horizon mode (off-switch, Single-Zero, grads)."""
    inputs = _make_era_inputs(dataset_era, b=2, t=4, n=6, f_dim=16, seed=91, scale=1e3)
    backbone = build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=901)
    wrapper = create_v15_family_adapter(
        family_id,
        dataset_era,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        n_horizons=NUM_CANONICAL_12_HORIZONS,
        enabled=True,
    )
    typed = wrapper.era_adapter.ingest(**inputs)

    # Single-Zero init & off-switch parity both exact 0.000e+00
    assert wrapper.verify_single_zero_init(inputs["features"], typed_batch=typed) == 0.0
    _activate_nonzero_w_out(wrapper, scale=0.1)
    assert wrapper.verify_off_switch_parity(inputs["features"]) == 0.0

    out = wrapper(inputs["features"], typed_batch=typed)
    hor = out["v15_horizon"]
    assert hor.horizon_names == CANONICAL_12_HORIZONS
    assert hor.quantiles_log.shape == (2, 4, 6, 12, NUM_CANONICAL_QUANTILES)
    assert bool(((hor.quantiles_log[..., 1:] - hor.quantiles_log[..., :-1]) > 0.0).all().item())
    assert bool(((hor.p_ruin >= 0.0) & (hor.p_ruin <= 1.0)).all().item())
    assert bool(((hor.p_abstain >= 0.0) & (hor.p_abstain <= 1.0)).all().item())

    # On dataset_1926 (1929), mask intraday slots H_1M..H_4H while keeping H_1D..H_1Y active!
    mask_valid = torch.ones((2, 4, 6, 12), dtype=torch.bool)
    if dataset_era == DatasetEra.DATASET_1926:
        for slot_i in INTRADAY_12_SUBBRANCH:
            mask_valid[..., slot_i] = False

    gen = torch.Generator().manual_seed(919)
    y_12 = torch.randn((2, 4, 6, 12), generator=gen, dtype=torch.float32) * 0.1
    y_12[0, 0, 0, int(HorizonSlot12.H_1D)] = -1.0  # terminal ruin
    if dataset_era == DatasetEra.DATASET_1926:
        y_12[..., 0] = float("nan")  # masked pre-1992 1m slot must never pollute grads

    wrapper.zero_grad(set_to_none=True)
    loss_bd = compute_unified_horizon_loss(hor, target_simple=y_12, mask_valid=mask_valid)
    assert bool(torch.isfinite(loss_bd.total_loss).item())
    loss_bd.total_loss.backward()
    for name, p in wrapper.named_parameters():
        if p.grad is not None:
            assert bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad in {name}"

    # Fail-closed checkpoint check: 12-horizon checkpoint MUST NOT load into 10-horizon wrapper!
    payload_12 = wrapper.state_dict_with_metadata()
    assert payload_12["v15_metadata"]["n_horizons"] == 12
    assert tuple(payload_12["v15_metadata"]["horizon_slots"]) == CANONICAL_12_HORIZONS
    w10 = create_v15_family_adapter(
        family_id,
        dataset_era,
        build_reference_backbone(family_id, feature_dim=16, hidden_dim=32, seed=902),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        n_horizons=NUM_CANONICAL_HORIZONS,
        enabled=True,
    )
    with pytest.raises(ValueError, match="Horizon count mismatch"):
        w10.load_state_dict_with_metadata(payload_12)


# ---------------------------------------------------------------------------
# 7. Astra Max Pass 1A/1B Audit Regression Suite (P0-13..14, P1-12..16, P2-4..5, P1-1)
# ---------------------------------------------------------------------------


def test_p0_13_prebuilt_mode_b_batch_blocked_on_all_mode_a_paths() -> None:
    """P0-13: Genuine Mode B (2024) TypedEraBatch MUST fail closed on Mode A wrapper & adapter."""
    inputs_2024 = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=3, n=6, f_dim=16, seed=1313)
    inputs_2024["decision_ts_ns"] = torch.tensor(
        [TS_2024_POST_SEAL_NS + k * DAY_NS for k in range(3)], dtype=torch.int64
    )
    inputs_2024["public_avail_ts_ns"] = inputs_2024["decision_ts_ns"].clone()
    inputs_2024["label_avail_ts_ns"] = inputs_2024["decision_ts_ns"] + DAY_NS

    # Build a legitimate Mode B batch via a Mode B adapter
    mode_b_adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_B_LIVE_T0,
            hidden_dim=32,
            enabled=True,
        )
    )
    mode_b_batch = mode_b_adapter.ingest(**inputs_2024)
    assert mode_b_batch.data_mode == DataMode.MODE_B_LIVE_T0

    # Supplying that Mode B batch to a Mode A wrapper/adapter MUST raise on ALL 3 entry points!
    mode_a_wrapper = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        build_reference_backbone("F1", feature_dim=16, hidden_dim=32, seed=13),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=True,
    )
    h_fake = torch.randn((1, 3, 6, 32), dtype=torch.float32)

    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        mode_a_wrapper.era_adapter.modulate_hidden(h_fake, mode_b_batch)

    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        mode_a_wrapper.forward_hidden(h_fake, mode_b_batch)

    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        mode_a_wrapper(inputs_2024["features"], typed_batch=mode_b_batch)

    # Also verify prebuilt typed_batch vs backbone_input mismatch fails closed!
    valid_a_inputs = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=3, n=6, f_dim=16, seed=1314)
    valid_a_batch = mode_a_wrapper.era_adapter.ingest(**valid_a_inputs)
    wrong_features = valid_a_inputs["features"] + 1.0
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        mode_a_wrapper(wrong_features, typed_batch=valid_a_batch)


def test_p0_14_temporal_track_alignment_column_swap_permutation_and_listing_epoch() -> None:
    """P0-14: Column swaps (US->CN), cross-date permutations, and relist epochs give 0.000e+00."""
    cfg_realign = DualSSABridgeConfig(
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        use_temporal_ssa=True,
        use_cross_sectional_ssa=False,
        temporal_identity_policy="realign",
        enabled=True,
    )
    bridge = DualSSABridge(cfg_realign)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(1401)
        for mod in bridge.w_out_modules():
            mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen) * 0.2)

    # 1) Column 0 holds US asset (uid=100) at t=0 and swaps to CN asset (uid=200) at t=1!
    h_swap = torch.randn((1, 2, 2, 16), generator=torch.Generator().manual_seed(1402))
    uid_swap = torch.tensor([[[100, 300], [200, 300]]], dtype=torch.int64)
    mkt_swap = torch.tensor(
        [
            [
                [int(MarketId.US), int(MarketId.US)],
                [int(MarketId.CN), int(MarketId.US)],
            ]
        ],
        dtype=torch.int64,
    )
    inst_swap = torch.tensor(
        [
            [
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            ]
        ],
        dtype=torch.int64,
    )
    dec_2 = torch.tensor([TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS], dtype=torch.int64)

    h_swap_mut = h_swap.clone()
    h_swap_mut[0, 0, 0] += 75.0  # mutate US asset in col 0 at t=0!

    with torch.no_grad():
        y_base = bridge(
            h_swap,
            asset_uid=uid_swap,
            market_id=mkt_swap,
            instrument_type=inst_swap,
            decision_ts_ns=dec_2,
        )
        y_mut = bridge(
            h_swap_mut,
            asset_uid=uid_swap,
            market_id=mkt_swap,
            instrument_type=inst_swap,
            decision_ts_ns=dec_2,
        )
    # CN asset at (b=0, t=1, col=0) MUST have literal 0.000e+00 dependence on US history at t=0!
    assert float((y_mut[0, 1, 0] - y_base[0, 1, 0]).abs().max().item()) == 0.0

    # Reject policy MUST fail closed on the exact same column swap!
    bridge_reject = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=16,
            n_heads=4,
            n_kv_heads=2,
            use_temporal_ssa=True,
            use_cross_sectional_ssa=False,
            temporal_identity_policy="reject",
            enabled=True,
        )
    )
    with pytest.raises(ValueError, match="TEMPORAL TRACK IDENTITY VIOLATION"):
        bridge_reject(
            h_swap,
            asset_uid=uid_swap,
            market_id=mkt_swap,
            instrument_type=inst_swap,
            decision_ts_ns=dec_2,
        )

    # 2) Cross-date column permutation across T=4 MUST produce 0.000e+00 drift vs aligned panel!
    h_aligned = torch.randn((1, 4, 4, 16), generator=torch.Generator().manual_seed(1403))
    uids_1d = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
    mkts_1d = torch.tensor(
        [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CRYPTO)],
        dtype=torch.int64,
    )
    insts_1d = torch.tensor(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.CRYPTO_SPOT),
        ],
        dtype=torch.int64,
    )
    dec_4 = torch.tensor([TS_2020_COVID_NS + k * DAY_NS for k in range(4)], dtype=torch.int64)

    perms = [
        torch.tensor([0, 1, 2, 3], dtype=torch.long),
        torch.tensor([2, 0, 3, 1], dtype=torch.long),
        torch.tensor([3, 2, 1, 0], dtype=torch.long),
        torch.tensor([1, 3, 0, 2], dtype=torch.long),
    ]
    h_perm = torch.stack([h_aligned[0, ti, perms[ti]] for ti in range(4)], dim=0).unsqueeze(0)
    uid_perm = torch.stack([uids_1d[perms[ti]] for ti in range(4)], dim=0).unsqueeze(0)
    mkt_perm = torch.stack([mkts_1d[perms[ti]] for ti in range(4)], dim=0).unsqueeze(0)
    inst_perm = torch.stack([insts_1d[perms[ti]] for ti in range(4)], dim=0).unsqueeze(0)

    with torch.no_grad():
        y_aligned = bridge(
            h_aligned,
            asset_uid=uids_1d,
            market_id=mkts_1d,
            instrument_type=insts_1d,
            decision_ts_ns=dec_4,
        )
        y_perm = bridge(
            h_perm,
            asset_uid=uid_perm,
            market_id=mkt_perm,
            instrument_type=inst_perm,
            decision_ts_ns=dec_4,
        )
    for ti in range(4):
        inv_p = torch.argsort(perms[ti])
        diff = float((y_perm[0, ti, inv_p] - y_aligned[0, ti]).abs().max().item())
        assert diff == 0.0, f"Cross-date permutation drift at t={ti}: {diff}"

    # 3) Delist -> Relist replacement (listing_epoch_id 1 -> 2 on same uid) => 0.000e+00 bleed!
    epoch_relist = torch.tensor(
        [[[1, 1], [1, 1], [2, 1], [2, 1]]],
        dtype=torch.int64,
    )
    h_ep = torch.randn((1, 4, 2, 16), generator=torch.Generator().manual_seed(1404))
    h_ep_mut = h_ep.clone()
    h_ep_mut[0, 0:2, 0] += 50.0  # mutate pre-delist epoch=1 history of asset 0
    uids_2 = torch.tensor([100, 200], dtype=torch.int64)
    mkts_2 = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    insts_2 = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
        dtype=torch.int64,
    )
    with torch.no_grad():
        y_ep_a = bridge(
            h_ep,
            asset_uid=uids_2,
            market_id=mkts_2,
            instrument_type=insts_2,
            listing_epoch_id=epoch_relist,
            decision_ts_ns=dec_4,
        )
        y_ep_b = bridge(
            h_ep_mut,
            asset_uid=uids_2,
            market_id=mkts_2,
            instrument_type=insts_2,
            listing_epoch_id=epoch_relist,
            decision_ts_ns=dec_4,
        )
    assert float((y_ep_b[0, 2:4, 0] - y_ep_a[0, 2:4, 0]).abs().max().item()) == 0.0


def test_p0_14_pre_backbone_fm8_partitioning_blocks_cross_asset_backbone_leak() -> None:
    """P0-14: Wrapper partitions multi-market panels BEFORE invoking a cross-asset backbone."""

    class _CrossAssetMixingBackbone(nn.Module):
        """Backbone that deliberately mixes all assets in its input via cross-sectional mean."""

        def __init__(self, f_dim: int, d_model: int) -> None:
            super().__init__()
            self.hidden_dim = d_model
            self.proj = nn.Linear(f_dim, d_model, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            cs_mean = x.mean(dim=-2, keepdim=True)
            return {"final_hidden": self.proj(x + 2.0 * cs_mean)}

    torch.manual_seed(1450)
    bb = _CrossAssetMixingBackbone(f_dim=16, d_model=32)
    wrapper = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        partition_backbone_by_fm8=True,
        enabled=True,
    )
    _activate_nonzero_w_out(wrapper, scale=0.1)

    inputs = _make_era_inputs(DatasetEra.DATASET_2000, b=2, t=3, n=6, f_dim=16, seed=1451)
    us_mask = inputs["market_id"] == int(MarketId.US)
    non_us_mask = ~us_mask
    mut_inputs = dict(inputs)
    mut_feat = inputs["features"].clone()
    mut_feat[:, :, non_us_mask, :] += 500.0  # violently mutate CN & CRYPTO only
    mut_inputs["features"] = mut_feat

    with torch.no_grad():
        out_base = wrapper(inputs["features"], **inputs)
        out_mut = wrapper(mut_inputs["features"], **mut_inputs)

    # US slots MUST change by literal 0.000e+00 across backbone, SSA, AND horizon head!
    assert (
        float(
            (
                out_mut["v15_base_hidden"][:, :, us_mask, :]
                - out_base["v15_base_hidden"][:, :, us_mask, :]
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (out_mut["v15_hidden"][:, :, us_mask, :] - out_base["v15_hidden"][:, :, us_mask, :])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (
                out_mut["v15_horizon"].quantiles_log[:, :, us_mask]
                - out_base["v15_horizon"].quantiles_log[:, :, us_mask]
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # Also verify autograd flows cleanly back through partitioned backbone parameters!
    wrapper.zero_grad(set_to_none=True)
    out_grad = wrapper(inputs["features"], **inputs)
    out_grad["v15_horizon"].mu_log_quadrature.square().mean().backward()
    assert bb.proj.weight.grad is not None
    assert bool(torch.isfinite(bb.proj.weight.grad).all().item())
    assert float(bb.proj.weight.grad.abs().max().item()) > 0.0


def test_p1_12_checkpoint_metadata_full_semantic_and_slot_order_verification() -> None:
    """P1-12: Loader verifies missing fields, slot order, t_window_size, and config_sha256."""
    w1 = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        build_reference_backbone("F1", feature_dim=16, hidden_dim=32, seed=1201),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        t_window_size=64,
        enabled=True,
    )
    payload = w1.state_dict_with_metadata()
    meta = payload["v15_metadata"]

    # Complete semantic_config must carry SSA window & all required fields
    assert meta["semantic_config"]["t_window_size"] == 64
    assert list(meta["horizon_slots"]) == list(CANONICAL_HORIZON_SLOTS)

    # 1) Missing required fields must fail closed
    for req_field in ("n_horizons", "horizon_slots", "semantic_config", "config_sha256"):
        bad_meta = {k: v for k, v in meta.items() if k != req_field}
        with pytest.raises(ValueError, match="missing required field"):
            w1.load_state_dict_with_metadata(
                {"v15_metadata": bad_meta, "state_dict": payload["state_dict"]}
            )

    # 2) Reordered horizon_slots must fail closed
    reordered = list(meta["horizon_slots"])
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(ValueError, match="Horizon slot order mismatch"):
        w1.load_state_dict_with_metadata(
            {
                "v15_metadata": {**meta, "horizon_slots": reordered},
                "state_dict": payload["state_dict"],
            }
        )

    # 3) Different t_window_size (shape-compatible!) must fail closed
    w_diff_win = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        build_reference_backbone("F1", feature_dim=16, hidden_dim=32, seed=1202),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        t_window_size=32,
        enabled=True,
    )
    with pytest.raises(ValueError, match="CHECKPOINT SEMANTIC CONFIG MISMATCH"):
        w_diff_win.load_state_dict_with_metadata(payload)

    # 4) Tampered config_sha256 must fail closed
    tampered_sha = ("0" if meta["config_sha256"][0] != "0" else "1") + meta["config_sha256"][1:]
    with pytest.raises(ValueError, match="CHECKPOINT METADATA INTEGRITY VIOLATION"):
        w1.load_state_dict_with_metadata(
            {
                "v15_metadata": {**meta, "config_sha256": tampered_sha},
                "state_dict": payload["state_dict"],
            }
        )

    # 5) Mode A -> Mode B promotion with identical semantic knobs is permitted
    w_mode_b = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        build_reference_backbone("F1", feature_dim=16, hidden_dim=32, seed=1203),
        data_mode=DataMode.MODE_B_LIVE_T0,
        hidden_dim=32,
        t_window_size=64,
        enabled=True,
    )
    w_mode_b.load_state_dict_with_metadata(payload)


def _make_v14_dict_session_batch(
    n_assets: int, seed: int, asset_ids: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """Build minimal CPU session batch matching real V14 F2/F3/F5 dict-model contracts."""
    g = torch.Generator().manual_seed(seed)
    return {
        "prices": torch.randn((n_assets, 12), generator=g),
        "fundamentals": torch.randn((n_assets, 6), generator=g),
        "macro": torch.randn((n_assets, 4), generator=g),
        "news": torch.randn((n_assets, 6), generator=g),
        "charts": torch.randn((n_assets, 6), generator=g),
        "physics": torch.randn((n_assets, 8), generator=g),
        "context": torch.randn((n_assets, 8), generator=g),
        "high_snr_context": torch.randn((n_assets, 8), generator=g),
        "exposures": torch.randn((n_assets, 4), generator=g),
        "rmt_loadings": torch.randn((n_assets, 4), generator=g),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "modality_age": torch.rand((n_assets, 5), generator=g) * 5.0,
        "asset_ids": torch.arange(n_assets, dtype=torch.long) if asset_ids is None else asset_ids,
        "liquidity_weights": 0.5 + torch.rand(n_assets, generator=g),
    }


@pytest.mark.parametrize("dataset_era", [DatasetEra.DATASET_1926, DatasetEra.DATASET_2000])
def test_p1_13_real_repo_family_backbones_forward_backward_off_switch_and_checkpoint(
    dataset_era: DatasetEra,
) -> None:
    """P1-13: Real repo F1-F5 backbones (incl. tuple TitansMAC & TitansCognitiveCore) x 2 eras."""
    from mars_titan.models.mmarrs.cognitive_core import TitansCognitiveCore
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.models.mmarrs.model import build_family_model
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    n_assets = 6
    if dataset_era == DatasetEra.DATASET_1926:
        uids = torch.arange(1000, 1000 + n_assets, dtype=torch.int64)
        mkts = torch.full((n_assets,), int(MarketId.US), dtype=torch.int64)
        insts = torch.full((n_assets,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
        dec_ts = torch.tensor([TS_1929_CRASH_NS], dtype=torch.int64)
    else:
        uids = torch.tensor([101, 102, 201, 202, 301, 302], dtype=torch.int64)
        mkts = torch.tensor(
            [
                int(MarketId.US),
                int(MarketId.US),
                int(MarketId.CN),
                int(MarketId.CN),
                int(MarketId.CRYPTO),
                int(MarketId.CRYPTO),
            ],
            dtype=torch.int64,
        )
        insts = torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.CRYPTO_SPOT),
                int(InstrumentType.CRYPTO_SPOT),
            ],
            dtype=torch.int64,
        )
        dec_ts = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)

    common_v14_dims = dict(
        prices_dim=12,
        fundamentals_dim=6,
        macro_dim=4,
        news_dim=6,
        charts_dim=6,
        physics_dim=8,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=4,
        hidden_dim=16,
    )
    dict_batch = _make_v14_dict_session_batch(n_assets=n_assets, seed=1300, asset_ids=uids)

    def _run_family_roundtrip(
        *,
        family_id: str,
        backbone_a: nn.Module,
        backbone_b: nn.Module,
        bb_in: object,
        bb_args: tuple[object, ...],
        bb_kw: dict[str, object],
        feat_for_era: torch.Tensor,
        check_state_cls: type | None = None,
        expect_aux: bool = False,
    ) -> None:
        w1 = create_v15_family_adapter(
            family_id,
            dataset_era,
            backbone_a,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=16,
            n_heads=4,
            n_kv_heads=2,
            cs_n_landmarks=4,
            cs_k_peer=2,
            cs_k_lead=2,
            adapter_init_seed=42,
            enabled=True,
        )
        typed = w1.era_adapter.ingest(
            features=feat_for_era,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec_ts,
        )
        assert (
            w1.verify_single_zero_init(bb_in, *bb_args, typed_batch=typed, backbone_kwargs=bb_kw)
            == 0.0
        )
        _activate_nonzero_w_out(w1, scale=0.05)
        assert w1.verify_off_switch_parity(bb_in, *bb_args, backbone_kwargs=bb_kw) == 0.0

        # Live forward + backward with finite gradients
        w1.zero_grad(set_to_none=True)
        out = w1(bb_in, *bb_args, typed_batch=typed, backbone_kwargs=bb_kw)
        assert out["v15_hidden"].shape == (n_assets, 16)
        assert out["v15_horizon"].quantiles_log.shape == (
            n_assets,
            NUM_CANONICAL_HORIZONS,
            NUM_CANONICAL_QUANTILES,
        )
        if check_state_cls is not None:
            assert isinstance(out["backbone_state"], check_state_cls)
        if expect_aux:
            assert "backbone_aux" in out and len(out["backbone_aux"]) >= 1

        y_tgt = (
            torch.randn(
                (n_assets, NUM_CANONICAL_HORIZONS),
                generator=torch.Generator().manual_seed(77),
                dtype=torch.float32,
            )
            * 0.05
        )
        loss_bd = compute_unified_horizon_loss(out["v15_horizon"], target_simple=y_tgt)
        assert bool(torch.isfinite(loss_bd.total_loss).item())
        loss_bd.total_loss.backward()
        grad_count = 0
        for name, p in w1.named_parameters():
            if p.grad is not None:
                assert bool(torch.isfinite(p.grad).all().item()), (
                    f"Non-finite grad {family_id}.{name}"
                )
                grad_count += 1
        assert grad_count > 0

        # Checkpoint round-trip bit-exact parity
        w1.eval()
        payload = w1.state_dict_with_metadata()
        w2 = create_v15_family_adapter(
            family_id,
            dataset_era,
            backbone_b,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=16,
            n_heads=4,
            n_kv_heads=2,
            cs_n_landmarks=4,
            cs_k_peer=2,
            cs_k_lead=2,
            adapter_init_seed=99,
            enabled=True,
        )
        w2.load_state_dict_with_metadata(payload)
        w2.eval()
        with torch.no_grad():
            o1 = w1(bb_in, *bb_args, typed_batch=typed, backbone_kwargs=bb_kw)
            o2 = w2(bb_in, *bb_args, typed_batch=typed, backbone_kwargs=bb_kw)
        assert float((o1["v15_hidden"] - o2["v15_hidden"]).abs().max().item()) == 0.0

    # F1: Real TitansMAC (returns 2-tuple (output [N, 16], MACState))
    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=n_assets, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=101,
    )
    mac_a = TitansMAC(mac_cfg, dtype=torch.float32)
    mac_b = TitansMAC(mac_cfg, dtype=torch.float32)
    mac_seg = torch.randn((n_assets, 2, 16), generator=torch.Generator().manual_seed(1301))
    mac_state = mac_a.initial_state(n_assets, differentiable=True)
    _run_family_roundtrip(
        family_id="F1",
        backbone_a=mac_a,
        backbone_b=mac_b,
        bb_in=mac_seg,
        bb_args=(mac_state,),
        bb_kw={"differentiable": True},
        feat_for_era=mac_seg[:, -1, :],
        check_state_cls=MACState,
        expect_aux=True,
    )

    # F2: Real StandaloneHolographicBrainModel (dict output)
    torch.manual_seed(1302)
    f2_a = build_family_model(
        "bare_holographic_3l", market="US", family="holographic_brain", **common_v14_dims
    )
    torch.manual_seed(1303)
    f2_b = build_family_model(
        "bare_holographic_3l", market="US", family="holographic_brain", **common_v14_dims
    )
    _run_family_roundtrip(
        family_id="F2",
        backbone_a=f2_a,
        backbone_b=f2_b,
        bb_in=dict_batch,
        bb_args=(),
        bb_kw={},
        feat_for_era=dict_batch["prices"],
    )

    # F3: Real MMARRSTitan (dict output)
    torch.manual_seed(1304)
    f3_a = build_family_model(
        "v06_double_loop_pc_trm_only",
        market="US",
        family="mmarrs_titan",
        use_fused_blackwell_kernels=False,
        **common_v14_dims,
    )
    torch.manual_seed(1305)
    f3_b = build_family_model(
        "v06_double_loop_pc_trm_only",
        market="US",
        family="mmarrs_titan",
        use_fused_blackwell_kernels=False,
        **common_v14_dims,
    )
    _run_family_roundtrip(
        family_id="F3",
        backbone_a=f3_a,
        backbone_b=f3_b,
        bb_in=dict_batch,
        bb_args=(),
        bb_kw={},
        feat_for_era=dict_batch["prices"],
    )

    # F4: Real TitansCognitiveCore (returns 3-tuple (final_hidden, step_hiddens, diag))
    torch.manual_seed(1306)
    f4_a = TitansCognitiveCore(hidden_dim=16, context_dim=8, thinking_steps=2)
    torch.manual_seed(1307)
    f4_b = TitansCognitiveCore(hidden_dim=16, context_dim=8, thinking_steps=2)
    f4_x0 = torch.randn((n_assets, 16), generator=torch.Generator().manual_seed(1308))
    f4_ctx = torch.randn((n_assets, 8), generator=torch.Generator().manual_seed(1309))
    _run_family_roundtrip(
        family_id="F4",
        backbone_a=f4_a,
        backbone_b=f4_b,
        bb_in=f4_x0,
        bb_args=(f4_ctx,),
        bb_kw={},
        feat_for_era=f4_x0,
        expect_aux=True,
    )

    # F5: Real MarsTitanF5ApexAgentic (dict output)
    torch.manual_seed(1310)
    f5_a = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    )
    torch.manual_seed(1311)
    f5_b = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    )
    f5_cfg = f5_a.config
    g_f5 = torch.Generator().manual_seed(1312)
    f5_batch = {
        "prices": torch.randn((n_assets, f5_cfg.prices_dim), generator=g_f5),
        "fundamentals": torch.randn((n_assets, f5_cfg.fundamentals_dim), generator=g_f5),
        "macro": torch.randn((n_assets, f5_cfg.macro_dim), generator=g_f5),
        "news": torch.randn((n_assets, f5_cfg.news_dim), generator=g_f5),
        "charts": torch.randn((n_assets, f5_cfg.charts_dim), generator=g_f5),
        "physics": torch.randn((n_assets, f5_cfg.physics_dim), generator=g_f5),
        "context": torch.randn((n_assets, f5_cfg.context_dim), generator=g_f5),
        "high_snr_context": torch.randn((n_assets, f5_cfg.context_dim), generator=g_f5),
        "exposures": torch.randn((n_assets, f5_cfg.exposures_dim), generator=g_f5),
        "rmt_loadings": torch.randn((n_assets, f5_cfg.rmt_dim), generator=g_f5),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "modality_age": torch.rand((n_assets, 5), generator=g_f5) * 5.0,
        "asset_ids": uids,
        "liquidity_weights": 0.5 + torch.rand(n_assets, generator=g_f5),
    }
    _run_family_roundtrip(
        family_id="F5",
        backbone_a=f5_a,
        backbone_b=f5_b,
        bb_in=f5_batch,
        bb_args=(),
        bb_kw={},
        feat_for_era=f5_batch["prices"],
    )


def test_p1_14_disabled_wrapper_construction_preserves_global_rng_before_wrapper_init() -> None:
    """P1-14: Constructing an enabled=False wrapper MUST NOT consume global PyTorch RNG."""

    class _StochasticBackbone(nn.Module):
        def __init__(self, f_dim: int, d_model: int) -> None:
            super().__init__()
            self.hidden_dim = d_model
            self.proj = nn.Linear(f_dim, d_model)
            self.drop = nn.Dropout(p=0.5)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            h = self.drop(self.proj(x)) + 0.1 * torch.randn_like(self.proj(x))
            return {"final_hidden": h}

    torch.manual_seed(14000)
    bb_direct = _StochasticBackbone(16, 32)
    bb_wrapped = _StochasticBackbone(16, 32)
    bb_wrapped.load_state_dict(bb_direct.state_dict())
    bb_direct.train()
    bb_wrapped.train()
    x = torch.randn((2, 3, 4, 16), generator=torch.Generator().manual_seed(14001))

    # Run 1: seed BEFORE direct call (no wrapper constructed)
    torch.manual_seed(20260417)
    rng_start = torch.get_rng_state()
    out_direct = bb_direct(x)["final_hidden"]
    rng_after_direct = torch.get_rng_state()

    # Run 2: SAME seed BEFORE constructing enabled=False wrapper, then calling wrapper!
    torch.manual_seed(20260417)
    wrapper = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_wrapped,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=32,
        enabled=False,
    )
    rng_after_construct = torch.get_rng_state()
    assert bool(torch.equal(rng_start, rng_after_construct)), "Wrapper __init__ mutated global RNG!"

    out_wrapped = wrapper(x)["final_hidden"]
    rng_after_wrapped = torch.get_rng_state()
    assert bool(torch.equal(rng_after_direct, rng_after_wrapped))
    assert float((out_wrapped - out_direct).abs().max().item()) == 0.0


def test_p1_15_12slot_disjoint_clocks_zero_grad_on_pre1992_masked_intraday_heads() -> None:
    """P1-15: Pre-1992 dataset_1926 12-slot loss gives literal 0.000e+00 grad on intraday rows."""
    inputs_1929 = _make_era_inputs(DatasetEra.DATASET_1926, b=2, t=3, n=4, f_dim=16, seed=1501)
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=32,
            enabled=True,
        )
    )
    typed_1929 = adapter.ingest(**inputs_1929)

    derived_mask = derive_horizon_validity_mask_from_batch(
        typed_1929, n_horizons=NUM_CANONICAL_12_HORIZONS
    )
    assert derived_mask.shape == (2, 3, 4, 12)
    # Intraday slots 0..5 MUST be False for 1929; daily-to-annual C2C slots (6, 8..11) True;
    # H_O2O (slot 7) is True for SINGLE_STOCK_US (cols 0,1) and False for CRSP_PORTFOLIO (2,3)!
    assert not bool(derived_mask[..., :6].any().item())
    assert bool(derived_mask[..., (6, 8, 9, 10, 11)].all().item())
    assert bool(derived_mask[:, :, :2, int(HorizonSlot12.H_O2O)].all().item())
    assert not bool(derived_mask[:, :, 2:, int(HorizonSlot12.H_O2O)].any().item())

    head12 = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=32, n_horizons=NUM_CANONICAL_12_HORIZONS)
    )
    h = torch.randn(
        (2, 3, 4, 32), generator=torch.Generator().manual_seed(1502), dtype=torch.float32
    )
    out12 = head12(h)

    y_12 = torch.randn((2, 3, 4, 12), generator=torch.Generator().manual_seed(1503)) * 0.08
    # Inject NaNs on masked pre-1992 intraday targets to prove zero leakage
    y_12[..., :6] = float("nan")
    y_12[0, 0, 0, int(HorizonSlot12.H_1D)] = -1.0  # ruin event on active daily slot

    head12.zero_grad(set_to_none=True)
    loss_bd = compute_unified_horizon_loss(out12, target_simple=y_12, typed_batch=typed_1929)
    assert bool(torch.isfinite(loss_bd.total_loss).item())
    loss_bd.total_loss.backward()

    # EVERY per-horizon head linear layer MUST have literal 0.000e+00 grad on intraday slots 0..5
    # and strictly non-zero finite grad on active daily-to-annual slots 6..11!
    single_slot_layers = (
        head12.q_median_head,
        head12.log_inc_head,
        head12.ruin_head,
        head12.recovery_head,
        head12.abstain_head,
    )
    for layer in single_slot_layers:
        assert layer.weight.grad is not None
        assert float(layer.weight.grad[:6].abs().max().item()) == 0.0
        assert float(layer.weight.grad[6:].abs().max().item()) > 0.0
        if layer.bias is not None and layer.bias.grad is not None:
            assert float(layer.bias.grad[:6].abs().max().item()) == 0.0

    for delta_layer in (head12.q_delta_lo_head, head12.q_delta_hi_head):
        assert delta_layer.weight.grad is not None
        g_view = delta_layer.weight.grad.view(12, 9, -1)
        assert float(g_view[:6].abs().max().item()) == 0.0
        assert float(g_view[6:].abs().max().item()) > 0.0


def test_p1_16_head_config_validation_and_exact_zero_ruin_recovery_supervision() -> None:
    """P1-16: Reject delta_scale<=0 / bad grids; exact 0.0 ruin recovery + Huber supervision."""
    with pytest.raises(ValueError, match="delta_scale"):
        UnifiedHorizonHeadConfig(hidden_dim=32, delta_scale=-1.0)
    with pytest.raises(ValueError, match="delta_scale"):
        UnifiedHorizonHeadConfig(hidden_dim=32, delta_scale=0.0)
    with pytest.raises(ValueError, match="delta_scale"):
        UnifiedHorizonHeadConfig(hidden_dim=32, delta_scale=float("nan"))
    with pytest.raises(ValueError, match="min_quantile_step"):
        UnifiedHorizonHeadConfig(hidden_dim=32, min_quantile_step=0.0)
    with pytest.raises(ValueError, match="canonical 19-quantile grid"):
        UnifiedHorizonHeadConfig(hidden_dim=32, quantile_levels=(0.1, 0.5, 0.9))

    # Endpoint-capable ruin_recovery_factor MUST reach exact 0.0 AND exact eps_ruin!
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16))
    with torch.no_grad():
        head.recovery_head.weight.zero_()
        head.recovery_head.bias.fill_(-4.0)
    h = torch.randn((2, 4, 16), generator=torch.Generator().manual_seed(1601))
    out_zero = head(h)
    assert float(out_zero.ruin_recovery_factor.max().item()) == 0.0
    assert float(out_zero.ruin_recovery_factor.min().item()) == 0.0

    with torch.no_grad():
        head.recovery_head.bias.fill_(4.0)
    out_eps = head(h)
    assert math.isclose(
        float(out_eps.ruin_recovery_factor.min().item()), EPS_RUIN_DEFAULT, rel_tol=1e-6
    )

    # Recovery supervision: bankruptcy (y = -1.0 -> G = 0.0) drives recovery all the way to 0.0!
    head_sup = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16))
    with torch.no_grad():
        head_sup.recovery_head.weight.zero_()
        head_sup.recovery_head.bias.fill_(0.5)  # interior (~0.64 * eps_ruin)
    init_rec = float(head_sup(h).ruin_recovery_factor.mean().item())
    assert init_rec > 0.3 * EPS_RUIN_DEFAULT

    opt = torch.optim.Adam([head_sup.recovery_head.bias], lr=0.5)
    y_bankrupt = torch.full((2, 4, NUM_CANONICAL_HORIZONS), -1.0, dtype=torch.float32)
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        out_s = head_sup(h)
        loss_s = compute_unified_horizon_loss(out_s, target_simple=y_bankrupt)
        assert float(loss_s.ruin_recovery_loss.item()) >= 0.0
        loss_s.ruin_recovery_loss.backward()
        opt.step()
    final_rec = float(head_sup(h).ruin_recovery_factor.mean().item())
    assert final_rec == 0.0

    # Partial recovery (G = 0.5 * eps_ruin) converges accurately to 0.5 * eps_ruin!
    head_part = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16))
    with torch.no_grad():
        head_part.recovery_head.weight.zero_()
        head_part.recovery_head.bias.fill_(-1.5)
    opt_p = torch.optim.Adam([head_part.recovery_head.bias], lr=0.3)
    y_partial = torch.full(
        (2, 4, NUM_CANONICAL_HORIZONS),
        -1.0 + 0.5 * EPS_RUIN_DEFAULT,
        dtype=torch.float64,
    )
    for _ in range(40):
        opt_p.zero_grad(set_to_none=True)
        out_p = head_part(h.to(torch.float64))
        loss_p = compute_unified_horizon_loss(out_p, target_simple=y_partial)
        loss_p.ruin_recovery_loss.backward()
        opt_p.step()
    part_rec = float(head_part(h.to(torch.float64)).ruin_recovery_factor.mean().item())
    assert abs(part_rec - 0.5 * EPS_RUIN_DEFAULT) <= 0.05 * EPS_RUIN_DEFAULT


def test_p2_4_exact_sphere_renormalization_for_f2_phase_norm() -> None:
    """P2-4: Exact sphere retraction preserves ||h_out||_2 == ||h_base||_2 (incl. (1,0)+(0,1))."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )

    # Canonical Astra witness: h=(1, 0), delta=(0, 1) -> norm must be 1.0 (NOT sqrt(2)!)
    h64 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    d64 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    out64 = bridge._apply_phase_norm_preservation(h64, d64)
    expected = torch.tensor([[math.sqrt(0.5), math.sqrt(0.5)]], dtype=torch.float64)
    assert float((out64 - expected).abs().max().item()) <= 1e-14
    assert abs(float(torch.linalg.vector_norm(out64, dim=-1).item()) - 1.0) <= 1e-14

    # Arbitrary and extreme magnitudes in FP32
    h32 = torch.tensor([[3.0, 4.0, 0.0, 0.0], [1e4, -2e4, 3e4, -4e4]], dtype=torch.float32)
    d32 = torch.tensor([[-5.0, 12.0, 7.0, -3.0], [5e3, 8e3, -1e4, 2e4]], dtype=torch.float32)
    out32 = bridge._apply_phase_norm_preservation(h32, d32)
    r_before = torch.linalg.vector_norm(h32.to(torch.float64), dim=-1)
    r_after = torch.linalg.vector_norm(out32.to(torch.float64), dim=-1)
    rel_err = float(((r_after - r_before).abs() / r_before).max().item())
    assert rel_err <= 1e-6

    # Zero delta: literal 0.000e+00 forward diff AND non-zero live analytical tangent gradient!
    d_zero = torch.zeros_like(h64, requires_grad=True)
    out_zero = bridge._apply_phase_norm_preservation(h64, d_zero)
    assert float((out_zero - h64).abs().max().item()) == 0.0
    (out_zero[0, 1]).backward()
    assert d_zero.grad is not None
    assert bool(torch.isfinite(d_zero.grad).all().item())
    assert abs(float(d_zero.grad[0, 1].item()) - 1.0) <= 1e-14
    assert abs(float(d_zero.grad[0, 0].item())) <= 1e-14


def test_p2_5_validate_original_fm8_enums_and_62bit_uid_before_packing() -> None:
    """P2-5: Reject out-of-range (market_id=0, instrument_type=17) & out-of-range asset_uid."""
    # (0, 17) packs to 0*16 + 17 = 17 == (US=1, SINGLE_STOCK_US=1), MUST be rejected!
    bad_mkt = torch.tensor([0], dtype=torch.int64)
    bad_inst = torch.tensor([17], dtype=torch.int64)
    with pytest.raises(ValueError, match="FM-8 INVALID MARKET_ID"):
        validate_original_market_and_instrument(bad_mkt, bad_inst)
    with pytest.raises(ValueError, match="FM-8 INVALID MARKET_ID"):
        compute_fm8_partition_ids(bad_mkt, bad_inst)

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=16,
            enabled=True,
        )
    )
    feat = torch.randn((1, 1, 1, 8), dtype=torch.float32)
    dec = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)
    with pytest.raises(ValueError, match="FM-8 INVALID MARKET_ID"):
        adapter.ingest(
            features=feat,
            asset_uid=torch.tensor([100], dtype=torch.int64),
            market_id=bad_mkt,
            instrument_type=bad_inst,
            decision_ts_ns=dec,
        )

    # Out-of-range asset_uid (-2 and 2^62) MUST fail closed!
    with pytest.raises(ValueError, match="ASSET_UID RANGE VIOLATION"):
        validate_asset_uid_range(torch.tensor([-2], dtype=torch.int64))
    with pytest.raises(ValueError, match="ASSET_UID RANGE VIOLATION"):
        validate_asset_uid_range(torch.tensor([MAX_VALID_ASSET_UID + 1], dtype=torch.int64))
    with pytest.raises(ValueError, match="ASSET_UID RANGE VIOLATION"):
        adapter.ingest(
            features=feat,
            asset_uid=torch.tensor([MAX_VALID_ASSET_UID + 1], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
            decision_ts_ns=dec,
        )


def test_p1_1_pass1a_shared_horizon_slot12_and_unambiguous_contract_roundtrip() -> None:
    """Pass 1A P1-1 Addendum: Shared HorizonSlot12 & unambiguous head -> contract round-trip."""
    # Exact same enum class shared with mars_titan.v15.contracts.horizon_labels!
    assert HorizonSlot12 is ContractHorizonSlot12

    h = torch.randn((1, 2, 16), generator=torch.Generator().manual_seed(111))
    head10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    head12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))
    out10 = head10(h)
    out12 = head12(h)

    # Zero ambiguous "H_1M" emitted by either head!
    assert "H_1M" not in out10.horizon_names
    assert "H_1M" not in out12.horizon_names

    # Every identifier from BOTH 10-slot and 12-slot heads resolves cleanly under strict vocabulary
    for name, hid, slot12 in zip(
        out10.horizon_names, out10.horizon_ids, out10.horizon_slots_12, strict=True
    ):
        assert resolve_horizon_id(name, vocabulary="strict") == hid
        assert resolve_horizon_id(slot12) == hid
        assert resolve_horizon_id(hid) == hid
        assert resolve_head_horizon_id(name) == hid
        code12 = normalize_horizon_code_12(name, vocabulary="strict")
        assert isinstance(code12, str) and len(code12) >= 4

    for name, hid, slot12 in zip(
        out12.horizon_names, out12.horizon_ids, out12.horizon_slots_12, strict=True
    ):
        assert resolve_horizon_id(name, vocabulary="strict") == hid
        assert resolve_horizon_id(slot12) == hid
        assert resolve_horizon_id(hid) == hid
        assert resolve_head_horizon_id(name) == hid
        expected_intraday = int(slot12) < 6
        assert is_intraday_horizon(name, vocabulary="strict") is expected_intraday

    # Bare ambiguous "H_1M" without explicit vocabulary MUST fail closed;
    # explicit n_horizons disambiguates 10-slot (1-month) vs 12-slot (1-minute)!
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_head_horizon_id("H_1M")
    assert resolve_head_horizon_id("H_1M", n_horizons=10) == HorizonId.H_1MTH
    assert resolve_head_horizon_id("H_1M", n_horizons=12) == HorizonId.H_1MIN


# ---------------------------------------------------------------------------
# 8. Astra Max Pass 2B Final Surgical Closures (P0-13, P0-14/2B-P0-2, P1-12..16, P2-4)
# ---------------------------------------------------------------------------


def test_pass2b_p0_13_f5_mapping_mismatched_prices_and_nonfinite_modality_rejected() -> None:
    """P0-13 (Pass 2B): Mapping input validates ALL keys and rejects mismatched F5 prices."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    n_assets = 4
    torch.manual_seed(2013)
    f5_model = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    )
    wrapper = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5_model,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    cfg = f5_model.config
    g = torch.Generator().manual_seed(2014)
    f5_batch = {
        "prices": torch.randn((n_assets, cfg.prices_dim), generator=g),
        "fundamentals": torch.randn((n_assets, cfg.fundamentals_dim), generator=g),
        "macro": torch.randn((n_assets, cfg.macro_dim), generator=g),
        "news": torch.randn((n_assets, cfg.news_dim), generator=g),
        "charts": torch.randn((n_assets, cfg.charts_dim), generator=g),
        "physics": torch.randn((n_assets, cfg.physics_dim), generator=g),
        "context": torch.randn((n_assets, cfg.context_dim), generator=g),
        "high_snr_context": torch.randn((n_assets, cfg.context_dim), generator=g),
        "exposures": torch.randn((n_assets, cfg.exposures_dim), generator=g),
        "rmt_loadings": torch.randn((n_assets, cfg.rmt_dim), generator=g),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "modality_age": torch.rand((n_assets, 5), generator=g) * 5.0,
        "asset_ids": torch.arange(100, 100 + n_assets, dtype=torch.int64),
        "liquidity_weights": 0.5 + torch.rand(n_assets, generator=g),
    }
    typed = wrapper.era_adapter.ingest(
        features=f5_batch["prices"],
        asset_uid=torch.arange(100, 100 + n_assets, dtype=torch.int64),
        market_id=torch.full((n_assets,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full(
            (n_assets,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )

    # Matching F5 dict passes cleanly
    out_ok = wrapper(f5_batch, typed_batch=typed)
    assert out_ok["v15_hidden"].shape == (n_assets, 16)

    # Mismatched same-shaped `prices` MUST fail closed!
    bad_prices_batch = {**f5_batch, "prices": f5_batch["prices"] + 1.0}
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        wrapper(bad_prices_batch, typed_batch=typed)

    # Non-finite value in ANY secondary modality key (`fundamentals`) MUST fail closed!
    bad_fund = f5_batch["fundamentals"].clone()
    bad_fund[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE"):
        wrapper({**f5_batch, "fundamentals": bad_fund}, typed_batch=typed)

    # Shape-mismatched secondary modality key (`macro`) MUST fail closed!
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        wrapper(
            {**f5_batch, "macro": torch.randn((n_assets + 1, cfg.macro_dim))},
            typed_batch=typed,
        )


def test_pass2b_p0_14_and_2b_p0_2_fm8_optout_kwargs_unequal_clocks_and_future_listing() -> None:
    """P0-14 + 2B-P0-2: Hard FM-8 opt-out rejection, kwarg slicing, causal clocks, zero dilution."""

    class _CausalMixingWithKwargBackbone(nn.Module):
        def __init__(self, f_dim: int, d_model: int) -> None:
            super().__init__()
            self.hidden_dim = d_model
            self.proj = nn.Linear(f_dim, d_model, bias=False, dtype=torch.float32)

        def forward(
            self, x: torch.Tensor, *, peer_bias: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            z = x if peer_bias is None else (x + peer_bias)
            cs_mean = z.mean(dim=-2, keepdim=True)
            return {"final_hidden": self.proj(z + 2.0 * cs_mean)}

    torch.manual_seed(20140)
    bb = _CausalMixingWithKwargBackbone(f_dim=8, d_model=16)

    # 1) partition_backbone_by_fm8=False MUST fail closed on a multi-partition batch!
    w_no_part = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        partition_backbone_by_fm8=False,
        enabled=True,
    )
    mixed_inputs = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=2, n=6, f_dim=8, seed=20141)
    with pytest.raises(ValueError, match="FM-8 ISOLATION VIOLATION"):
        w_no_part(mixed_inputs["features"], **mixed_inputs)

    # 2) Asset-indexed backbone_kwargs MUST be sliced per partition (0.000e+00 CN->US bleed!)
    w_part = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        partition_backbone_by_fm8=True,
        enabled=True,
    )
    _activate_nonzero_w_out(w_part, scale=0.1)
    us_mask = mixed_inputs["market_id"] == int(MarketId.US)
    non_us_mask = ~us_mask
    kw_bias = torch.randn((1, 2, 6, 8), generator=torch.Generator().manual_seed(20142))
    kw_bias_mut = kw_bias.clone()
    kw_bias_mut[:, :, non_us_mask, :] += 250.0
    with torch.no_grad():
        o_kw_a = w_part(
            mixed_inputs["features"],
            **mixed_inputs,
            backbone_kwargs={"peer_bias": kw_bias},
        )
        o_kw_b = w_part(
            mixed_inputs["features"],
            **mixed_inputs,
            backbone_kwargs={"peer_bias": kw_bias_mut},
        )
    assert (
        float(
            (o_kw_b["v15_base_hidden"][:, :, us_mask] - o_kw_a["v15_base_hidden"][:, :, us_mask])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (o_kw_b["v15_hidden"][:, :, us_mask] - o_kw_a["v15_hidden"][:, :, us_mask])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # 3) Astra 2B-P0-2 Counterexample 1: same-market unequal clocks (t=10 vs t=20)!
    # Row 0: (avail=10, dec=10), Row 1: (avail=20, dec=20). Mutating row 1 from 0 -> 2 MUST
    # change row 0's v15_base_hidden, v15_hidden, and v15_horizon by literal 0.000e+00!
    t10 = TS_2020_COVID_NS + 10
    t20 = TS_2020_COVID_NS + 20
    x_clk_a = torch.zeros((1, 1, 2, 8), dtype=torch.float32)
    x_clk_a[0, 0, 0, :] = 1.0  # row 0 = 1.0, row 1 = 0.0
    x_clk_b = x_clk_a.clone()
    x_clk_b[0, 0, 1, :] = 2.0  # mutate future row 1 from 0.0 -> 2.0!
    clk_meta = dict(
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([[[t10, t20]]], dtype=torch.int64),
        public_avail_ts_ns=torch.tensor([[[t10, t20]]], dtype=torch.int64),
    )
    with torch.no_grad():
        out_clk_a = w_part(x_clk_a, **clk_meta)
        out_clk_b = w_part(x_clk_b, **clk_meta)
    assert (
        float(
            (out_clk_b["v15_base_hidden"][0, 0, 0] - out_clk_a["v15_base_hidden"][0, 0, 0])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (out_clk_b["v15_hidden"][0, 0, 0] - out_clk_a["v15_hidden"][0, 0, 0]).abs().max().item()
        )
        == 0.0
    )
    assert (
        float(
            (
                out_clk_b["v15_horizon"].quantiles_log[0, 0, 0]
                - out_clk_a["v15_horizon"].quantiles_log[0, 0, 0]
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    # Row 1 at t=20 DOES change when its own feature mutates from 0 -> 2!
    assert (
        float(
            (out_clk_b["v15_base_hidden"][0, 0, 1] - out_clk_a["v15_base_hidden"][0, 0, 1])
            .abs()
            .max()
            .item()
        )
        > 0.0
    )

    # 4) Astra 2B-P0-2 Counterexample 2: Future-listing at t=1 MUST NOT zero-pad dilute t=0 mean!
    dec_2d = torch.tensor([TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS], dtype=torch.int64)
    x_solo = torch.randn((1, 2, 1, 8), generator=torch.Generator().manual_seed(20143))
    # Universe 1: ONLY Asset A across t=0, t=1
    with torch.no_grad():
        out_solo = w_part(
            x_solo,
            asset_uid=torch.tensor([[[101], [101]]], dtype=torch.int64),
            market_id=torch.tensor([[[int(MarketId.US)], [int(MarketId.US)]]], dtype=torch.int64),
            instrument_type=torch.tensor(
                [[[int(InstrumentType.SINGLE_STOCK_US)], [int(InstrumentType.SINGLE_STOCK_US)]]],
                dtype=torch.int64,
            ),
            decision_ts_ns=dec_2d,
        )
    # Universe 2: Asset A at t=0,1 + Asset B IPOs at t=1 (padded at t=0!)
    x_with_ipo = torch.zeros((1, 2, 2, 8), dtype=torch.float32)
    x_with_ipo[:, :, 0:1, :] = x_solo
    x_with_ipo[:, 1, 1, :] = 10.0
    with torch.no_grad():
        out_ipo = w_part(
            x_with_ipo,
            asset_uid=torch.tensor([[[101, PADDING_ASSET_UID], [101, 202]]], dtype=torch.int64),
            market_id=torch.tensor(
                [[[int(MarketId.US), int(MarketId.US)], [int(MarketId.US), int(MarketId.US)]]],
                dtype=torch.int64,
            ),
            instrument_type=torch.tensor(
                [
                    [
                        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                    ]
                ],
                dtype=torch.int64,
            ),
            decision_ts_ns=dec_2d,
        )
    # At t=0, Asset A's output MUST match solo universe by literal 0.000e+00 (ZERO IPO dilution!)
    assert (
        float(
            (out_ipo["v15_base_hidden"][0, 0, 0] - out_solo["v15_base_hidden"][0, 0, 0])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float((out_ipo["v15_hidden"][0, 0, 0] - out_solo["v15_hidden"][0, 0, 0]).abs().max().item())
        == 0.0
    )


def test_pass2b_p1_12_backbone_semantic_config_ponder_weight_and_horizon_ids_contradiction() -> (
    None
):
    """P1-12 (Pass 2B): Backbone scalar hyperparameters & top-level horizon_ids are verified."""
    from mars_titan.models.mmarrs.cognitive_core import TitansCognitiveCore

    torch.manual_seed(20121)
    core_a = TitansCognitiveCore(hidden_dim=16, context_dim=8, thinking_steps=2, ponder_weight=0.05)
    torch.manual_seed(20122)
    core_b = TitansCognitiveCore(hidden_dim=16, context_dim=8, thinking_steps=2, ponder_weight=0.50)

    w_a = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        core_a,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        enabled=True,
    )
    w_b = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        core_b,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        enabled=True,
    )
    payload_a = w_a.state_dict_with_metadata()
    meta_a = payload_a["v15_metadata"]
    root_mod_cfg = next(
        m
        for m in meta_a["semantic_config"]["backbone_semantic_config"]["modules"]
        if m["name"] == "<root>"
    )
    assert root_mod_cfg["attrs"]["ponder_weight"] == 0.05
    assert meta_a["config_sha256"] != w_b.checkpoint_metadata()["config_sha256"]

    # Shape-compatible F4 backbone with different ponder_weight MUST fail closed!
    with pytest.raises(ValueError, match="CHECKPOINT SEMANTIC CONFIG MISMATCH"):
        w_b.load_state_dict_with_metadata(payload_a)

    # Missing top-level horizon_ids MUST fail closed!
    no_hids_meta = {k: v for k, v in meta_a.items() if k != "horizon_ids"}
    with pytest.raises(ValueError, match="missing required field 'horizon_ids'"):
        w_a.load_state_dict_with_metadata(
            {"v15_metadata": no_hids_meta, "state_dict": payload_a["state_dict"]}
        )

    # Contradictory top-level horizon_ids MUST fail closed!
    bad_hids = list(meta_a["horizon_ids"])
    bad_hids[0], bad_hids[1] = bad_hids[1], bad_hids[0]
    with pytest.raises(ValueError, match="Horizon wire IDs mismatch"):
        w_a.load_state_dict_with_metadata(
            {
                "v15_metadata": {**meta_a, "horizon_ids": bad_hids},
                "state_dict": payload_a["state_dict"],
            }
        )


@pytest.mark.parametrize("dataset_era", [DatasetEra.DATASET_1926, DatasetEra.DATASET_2000])
def test_pass2b_p1_13_mac_equal_n_and_s_segment_layout_2x2(dataset_era: DatasetEra) -> None:
    """P1-13 (Pass 2B): Legal TitansMAC (N=2, S=2, D) single-decision batch passes cleanly."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=213,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        dataset_era,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    seg_2x2 = torch.randn((2, 2, 16), generator=torch.Generator().manual_seed(2130))
    state_2 = mac.initial_state(2, differentiable=True)
    mkts = (
        torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
        if dataset_era == DatasetEra.DATASET_1926
        else torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    )
    insts = (
        torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        )
        if dataset_era == DatasetEra.DATASET_1926
        else torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            dtype=torch.int64,
        )
    )
    dec = torch.tensor(
        [TS_1929_CRASH_NS if dataset_era == DatasetEra.DATASET_1926 else TS_2020_COVID_NS],
        dtype=torch.int64,
    )
    typed = w.era_adapter.ingest(
        features=seg_2x2[:, -1, :],
        asset_uid=torch.tensor([501, 502], dtype=torch.int64),
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
    )
    assert (
        w.verify_single_zero_init(
            seg_2x2, state_2, typed_batch=typed, backbone_kwargs={"differentiable": True}
        )
        == 0.0
    )
    _activate_nonzero_w_out(w, scale=0.05)
    assert (
        w.verify_off_switch_parity(seg_2x2, state_2, backbone_kwargs={"differentiable": True})
        == 0.0
    )
    out = w(seg_2x2, state_2, typed_batch=typed, backbone_kwargs={"differentiable": True})
    assert out["v15_hidden"].shape == (2, 16)
    assert isinstance(out["backbone_state"], MACState)
    # Also verify direct ingest path without prebuilt typed_batch on (2, 2, 16)!
    out_direct_ingest = w(
        seg_2x2,
        state_2,
        asset_uid=torch.tensor([501, 502], dtype=torch.int64),
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
        backbone_kwargs={"differentiable": True},
    )
    assert float((out_direct_ingest["v15_hidden"] - out["v15_hidden"]).abs().max().item()) == 0.0


def test_pass2b_p1_14_seeded_wrapper_init_preserves_cpu_and_never_calls_global_manual_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-14 (Pass 2B): adapter_init_seed=12345 never mutates global CPU or accelerator RNG."""

    class _StochasticBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 16
            self.lin = nn.Linear(8, 16)
            self.drop = nn.Dropout(p=0.5)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            h = self.lin(x)
            return {"final_hidden": self.drop(h) + 0.1 * torch.randn_like(h)}

    torch.manual_seed(20144)
    bb_a = _StochasticBB()
    bb_b = _StochasticBB()
    bb_b.load_state_dict(bb_a.state_dict())
    bb_a.train()
    bb_b.train()
    x = torch.randn((1, 2, 4, 8), generator=torch.Generator().manual_seed(20145))

    torch.manual_seed(987654)
    rng_before = torch.get_rng_state()
    y_direct = bb_a(x)["final_hidden"]
    rng_after_direct = torch.get_rng_state()

    # Forbid calling global torch.manual_seed or torch.cuda.manual_seed_all during wrapper __init__!
    def _forbidden_seed(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Global manual_seed / cuda.manual_seed_all MUST NOT be called!")

    torch.manual_seed(987654)
    monkeypatch.setattr(torch, "manual_seed", _forbidden_seed)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", _forbidden_seed)
    w_seeded = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        bb_b,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=12345,
        enabled=False,
    )
    rng_after_init = torch.get_rng_state()
    assert bool(torch.equal(rng_before, rng_after_init))

    y_wrapped = w_seeded(x)["final_hidden"]
    assert bool(torch.equal(rng_after_direct, torch.get_rng_state()))
    assert float((y_wrapped - y_direct).abs().max().item()) == 0.0

    # Reproducibility check: same adapter_init_seed => exact same V15 weights; different => distinct
    w_same = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        _StochasticBB(),
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=12345,
        enabled=False,
    )
    w_diff = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        _StochasticBB(),
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=54321,
        enabled=False,
    )
    assert torch.equal(
        w_seeded.horizon_head.q_median_head.weight, w_same.horizon_head.q_median_head.weight
    )
    assert not torch.equal(
        w_seeded.horizon_head.q_median_head.weight, w_diff.horizon_head.q_median_head.weight
    )


def test_pass2b_p1_15_mismatched_rank4_maturity_clock_fails_closed() -> None:
    """P1-15 (Pass 2B): Rank-4 maturity clock with mismatched horizon count MUST fail closed."""
    inputs = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=2, n=4, f_dim=8, seed=20151)
    # Attach 12-slot maturity clock tensor
    inputs["label_avail_ts_ns"] = (
        inputs["decision_ts_ns"].view(1, 2, 1, 1).expand(1, 2, 4, 12) + DAY_NS
    )
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=16,
            enabled=True,
        )
    )
    typed_12clk = adapter.ingest(**inputs)

    # 12-slot clock on 10-slot head MUST raise (never silently skip maturity masking!)
    with pytest.raises(ValueError, match="MATURITY CLOCK HORIZON MISMATCH"):
        derive_horizon_validity_mask_from_batch(typed_12clk, n_horizons=NUM_CANONICAL_HORIZONS)

    head10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    out10 = head10(torch.randn((1, 2, 4, 16)))
    with pytest.raises(ValueError, match="MATURITY CLOCK HORIZON MISMATCH"):
        compute_unified_horizon_loss(
            out10,
            target_simple=torch.zeros((1, 2, 4, 10)),
            typed_batch=typed_12clk,
        )

    # Matching 12-slot clock on 12-slot head works cleanly!
    mask12 = derive_horizon_validity_mask_from_batch(typed_12clk, n_horizons=12)
    assert mask12.shape == (1, 2, 4, 12)


def test_pass2b_p1_16_head_custom_eps_ruin_propagates_to_loss_and_rejects_conflict() -> None:
    """P1-16 (Pass 2B): Head eps_ruin=0.01 propagates automatically into loss for wealth=0.005."""
    custom_eps = 0.01
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, eps_ruin=custom_eps))
    with torch.no_grad():
        head.recovery_head.weight.zero_()
        head.recovery_head.bias.fill_(-1.8)  # starts low (~0.07 * eps_ruin)
    h = torch.randn((2, 3, 16), generator=torch.Generator().manual_seed(20161), dtype=torch.float64)

    out0 = head(h)
    assert out0.eps_ruin == custom_eps

    # Target wealth = 0.005 (y = -0.995): near-ruin under eps_ruin=0.01 (NOT under default 1e-4!)
    y_near = torch.full((2, 3, NUM_CANONICAL_HORIZONS), -0.995, dtype=torch.float64)

    # Passing conflicting eps_ruin=1e-4 MUST raise!
    with pytest.raises(ValueError, match="CONFLICTING EPS_RUIN"):
        compute_unified_horizon_loss(out0, target_simple=y_near, eps_ruin=EPS_RUIN_DEFAULT)

    # Ordinary loss call (without explicit eps_ruin) MUST supervise recovery toward 0.005!
    loss0 = compute_unified_horizon_loss(out0, target_simple=y_near)
    assert float(loss0.ruin_recovery_loss.item()) > 0.0
    opt = torch.optim.Adam([head.recovery_head.bias], lr=0.3)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss_step = compute_unified_horizon_loss(head(h), target_simple=y_near)
        loss_step.ruin_recovery_loss.backward()
        opt.step()
    learned_rec = float(head(h).ruin_recovery_factor.mean().item())
    assert abs(learned_rec - 0.005) <= 0.0005


def test_pass2b_p2_4_tiny_nonzero_base_norm_and_exact_zero_norm_preservation() -> None:
    """P2-4 (Pass 2B): Exact sphere retraction down to ||h||=1e-8 / 1e-30; only h==0 stays 0."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # Astra exact counterexample: h=(1e-8, 0), delta=(0, 1) MUST preserve norm 1e-8 (NOT ~1.0!)
    h_tiny = torch.tensor([[1e-8, 0.0]], dtype=torch.float64)
    d_unit = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    out_tiny = bridge._apply_phase_norm_preservation(h_tiny, d_unit)
    norm_tiny = float(torch.linalg.vector_norm(out_tiny, dim=-1).item())
    assert abs(norm_tiny - 1e-8) / 1e-8 <= 1e-14

    # Even smaller sub-1e-30 non-zero base vector preserves exact norm!
    h_ultra = torch.tensor([[1e-30, 0.0]], dtype=torch.float64)
    out_ultra = bridge._apply_phase_norm_preservation(h_ultra, d_unit)
    norm_ultra = float(torch.linalg.vector_norm(out_ultra, dim=-1).item())
    assert abs(norm_ultra - 1e-30) / 1e-30 <= 1e-14

    # Literal h == 0 stays exact 0.0 (preserving norm 0.0)
    h_zero = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    out_zero = bridge._apply_phase_norm_preservation(h_zero, d_unit)
    assert float(out_zero.abs().max().item()) == 0.0


# ===========================================================================
# 9. Astra Max Pass 3B Surgical Regression Suite (ALL 7 Final Findings)
# ===========================================================================


def test_pass3b_p0_13_dual_key_features_clean_and_prices_tampered_rejected() -> None:
    """P0-13 (Pass 3B): Mapping with clean 'features' AND tampered 'prices' MUST fail closed."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(30130)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    cfg = f5.config
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )

    g = torch.Generator().manual_seed(30131)
    n_assets = 4
    prices = torch.randn((n_assets, cfg.prices_dim), generator=g)
    f5_base: dict[str, torch.Tensor] = {
        "prices": prices,
        "fundamentals": torch.randn((n_assets, cfg.fundamentals_dim), generator=g),
        "macro": torch.randn((n_assets, cfg.macro_dim), generator=g),
        "news": torch.randn((n_assets, cfg.news_dim), generator=g),
        "charts": torch.randn((n_assets, cfg.charts_dim), generator=g),
        "physics": torch.randn((n_assets, cfg.physics_dim), generator=g),
        "context": torch.randn((n_assets, cfg.context_dim), generator=g),
        "high_snr_context": torch.randn((n_assets, cfg.context_dim), generator=g),
        "exposures": torch.randn((n_assets, cfg.exposures_dim), generator=g),
        "rmt_loadings": torch.randn((n_assets, cfg.rmt_dim), generator=g),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "modality_age": torch.rand((n_assets, 5), generator=g) * 5.0,
        "asset_ids": torch.tensor([901, 902, 903, 904], dtype=torch.int64),
        "liquidity_weights": 0.5 + torch.rand(n_assets, generator=g),
    }
    typed = w.era_adapter.ingest(
        features=prices,
        asset_uid=torch.tensor([901, 902, 903, 904], dtype=torch.int64),
        market_id=torch.tensor(
            [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )

    # Exact Pass 3B counterexample: clean 'features' + tampered 'prices + 1.0' MUST raise!
    dual_tampered_prices = {
        **f5_base,
        "features": prices.clone(),
        "prices": prices + 1.0,
    }
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*prices"):
        w(dual_tampered_prices, typed_batch=typed)

    # Reverse: tampered 'features' + clean 'prices' MUST also raise!
    dual_tampered_features = {
        **f5_base,
        "features": prices - 0.5,
        "prices": prices.clone(),
    }
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*features"):
        w(dual_tampered_features, typed_batch=typed)

    # Both clean: succeeds cleanly!
    dual_clean = {**f5_base, "features": prices.clone()}
    out_ok = w(dual_clean, typed_batch=typed)
    assert out_ok["v15_hidden"].shape == (n_assets, 16)


def test_pass3b_p0_14_real_f5_cross_market_mutable_buffer_isolation() -> None:
    """P0-14 (Pass 3B): Real F5 mutable buffers (_ema_missing/_vol_hist) NEVER leak across FM-8."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(30140)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    cfg = f5.config
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    _activate_nonzero_w_out(w, scale=0.05)

    g = torch.Generator().manual_seed(30141)
    n_assets = 4  # 0..1 = Market 1 (US), 2..3 = Market 2 (CN)
    prices_obs = torch.randn((n_assets, cfg.prices_dim), generator=g)
    ctx_obs = torch.randn((n_assets, cfg.context_dim), generator=g)
    base_extra = {
        "fundamentals": torch.randn((n_assets, cfg.fundamentals_dim), generator=g),
        "macro": torch.randn((n_assets, cfg.macro_dim), generator=g),
        "news": torch.randn((n_assets, cfg.news_dim), generator=g),
        "charts": torch.randn((n_assets, cfg.charts_dim), generator=g),
        "physics": torch.randn((n_assets, cfg.physics_dim), generator=g),
        "context": ctx_obs.clone(),
        "exposures": torch.randn((n_assets, cfg.exposures_dim), generator=g),
        "rmt_loadings": torch.randn((n_assets, cfg.rmt_dim), generator=g),
        "liquidity_weights": 0.5 + torch.rand(n_assets, generator=g),
    }
    asset_ids = torch.tensor([1101, 1102, 2201, 2202], dtype=torch.int64)
    mkts = torch.tensor(
        [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
        dtype=torch.int64,
    )
    insts = torch.tensor(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.SINGLE_STOCK_CN),
        ],
        dtype=torch.int64,
    )
    dec = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)

    # Case A: Market 1 has 100% observed modalities; Market 2 has 100% observed
    mm_a = torch.ones((n_assets, 5), dtype=torch.float32)
    age_a = torch.zeros((n_assets, 5), dtype=torch.float32)
    batch_a = {
        **base_extra,
        "prices": prices_obs.clone(),
        "high_snr_context": ctx_obs.clone(),
        "modality_mask": mm_a,
        "modality_age": age_a,
        "asset_ids": asset_ids,
    }
    typed_a = w.era_adapter.ingest(
        features=batch_a["prices"],
        asset_uid=asset_ids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
    )

    # Case B (exact Pass 3B witness): Market 1 has 100% missing modalities + huge price shock;
    # Market 2 is BIT-IDENTICAL to Case A!
    prices_b = prices_obs.clone()
    prices_b[:2] = prices_b[:2] * 50.0 + 25.0
    ctx_b = ctx_obs.clone()
    ctx_b[:2] = ctx_b[:2] - 15.0
    mm_b = torch.ones((n_assets, 5), dtype=torch.float32)
    mm_b[:2] = 0.0
    age_b = torch.zeros((n_assets, 5), dtype=torch.float32)
    age_b[:2] = 100.0
    batch_b = {
        **base_extra,
        "prices": prices_b,
        "high_snr_context": ctx_b,
        "modality_mask": mm_b,
        "modality_age": age_b,
        "asset_ids": asset_ids,
    }
    typed_b = w.era_adapter.ingest(
        features=batch_b["prices"],
        asset_uid=asset_ids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
    )

    pre_bufs = {name: buf.detach().clone() for name, buf in f5.named_buffers()}

    # Run Case B FIRST (100% missing Market 1 -> would mutate _ema_missing 0 -> 0.1 without fix!),
    # then Case A on the EXACT same F5 instance!
    with torch.no_grad():
        out_b = w(batch_b, typed_batch=typed_b)
        out_a = w(batch_a, typed_batch=typed_a)

    # Verify literal 0.000e+00 Market 2 drift across base hidden, V15 hidden, and horizon quantiles!
    assert (
        float((out_b["v15_base_hidden"][2:] - out_a["v15_base_hidden"][2:]).abs().max().item())
        == 0.0
    )
    assert float((out_b["v15_hidden"][2:] - out_a["v15_hidden"][2:]).abs().max().item()) == 0.0
    assert (
        float(
            (out_b["v15_horizon"].quantiles_log[2:] - out_a["v15_horizon"].quantiles_log[2:])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    # Verify pre-call backbone buffers were cleanly restored in finally:
    for name, buf in f5.named_buffers():
        assert torch.equal(buf, pre_bufs[name]), f"Buffer {name} leaked across multi-FM8 forward!"

    # Verify autograd backward succeeds with ZERO inplace buffer version conflicts!
    w.train()
    w.zero_grad(set_to_none=True)
    out_grad = w(batch_b, typed_batch=typed_b)
    loss_grad = (
        out_grad["v15_hidden"].square().mean() + out_grad["v15_horizon"].quantiles_log.mean()
    )
    loss_grad.backward()
    assert torch.isfinite(loss_grad)
    assert any(
        p.grad is not None and bool(torch.isfinite(p.grad).all().item()) for p in f5.parameters()
    )


def test_pass3b_2b_p0_2_broadcast_peer_bias_causal_slicing_and_ambiguous_layout_reject() -> None:
    """2B-P0-2 (Pass 3B): Broadcast [1, 1, N, D] peer_bias slices causally; ambiguous rejected."""

    class _BroadcastPeerBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8
            self.proj = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                nn.init.eye_(self.proj.weight)

        def forward(
            self,
            x: torch.Tensor,
            *,
            peer_bias: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            # Broadcast add of cross-asset mean peer_bias across all assets in the call!
            # For 3D (T, N, D) inputs, squeeze leading batch dim of [1, 1, k_el, D].
            pb = peer_bias.squeeze(0) if x.ndim == 3 and peer_bias.ndim == 4 else peer_bias
            peer_mean = pb.mean(dim=-2, keepdim=True)
            return {"final_hidden": self.proj(x) + peer_mean}

    bb = _BroadcastPeerBiasBB()
    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    _activate_nonzero_w_out(w, scale=0.05)

    # Exact Pass 3B counterexample: T=N=2, unequal clocks (asset 0 at t0, asset 1 at t1 > t0),
    # peer_bias shape [1, 1, 2, 8] mutating future asset 1 from 0.0 -> 2.0!
    x_4d = torch.full((1, 2, 2, 8), 3.0, dtype=torch.float32)
    uids = torch.tensor([3101, 3102], dtype=torch.int64)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
        dtype=torch.int64,
    )
    dec_uneq = torch.tensor(
        [
            [
                [TS_2020_COVID_NS, TS_2020_COVID_NS + 10],
                [TS_2020_COVID_NS + DAY_NS, TS_2020_COVID_NS + DAY_NS + 10],
            ]
        ],
        dtype=torch.int64,
    )
    typed_4d = w.era_adapter.ingest(
        features=x_4d,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec_uneq,
        public_avail_ts_ns=dec_uneq,
    )

    pb_a = torch.zeros((1, 1, 2, 8), dtype=torch.float32)
    pb_b = pb_a.clone()
    pb_b[:, :, 1, :] = 2.0  # future peer bias mutated 0 -> 2

    with torch.no_grad():
        out_4d_a = w(x_4d, typed_batch=typed_4d, backbone_kwargs={"peer_bias": pb_a})
        out_4d_b = w(x_4d, typed_batch=typed_4d, backbone_kwargs={"peer_bias": pb_b})
        # Earlier asset 0 MUST see 0.000e+00 drift on BOTH base hidden & V15 hidden!
        assert (
            float(
                (out_4d_a["v15_base_hidden"][:, :, 0] - out_4d_b["v15_base_hidden"][:, :, 0])
                .abs()
                .max()
                .item()
            )
            == 0.0
        )
        assert (
            float(
                (out_4d_a["v15_hidden"][:, :, 0] - out_4d_b["v15_hidden"][:, :, 0])
                .abs()
                .max()
                .item()
            )
            == 0.0
        )
        # Meanwhile later asset 1 DOES receive its own +2.0 bias (confirming bias is active!)
        assert (
            float(
                (out_4d_a["v15_base_hidden"][:, :, 1] - out_4d_b["v15_base_hidden"][:, :, 1])
                .abs()
                .max()
                .item()
            )
            > 0.5
        )

        # Also verify 3D input (T=2, N=2, 8) with 4D broadcast peer_bias [1, 1, 2, 8]!
        x_3d = x_4d.squeeze(0)
        out_3d_a = w(x_3d, typed_batch=typed_4d, backbone_kwargs={"peer_bias": pb_a})
        out_3d_b = w(x_3d, typed_batch=typed_4d, backbone_kwargs={"peer_bias": pb_b})
        assert (
            float((out_3d_a["v15_hidden"][:, 0] - out_3d_b["v15_hidden"][:, 0]).abs().max().item())
            == 0.0
        )

        # Explicit spatial-broadcast (1, 1, 1, 2) (all leading dims == 1) is NOT rejected
        global_bcast = torch.ones((1, 1, 1, 2), dtype=torch.float32)

        class _AcceptGlobalBB(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.hidden_dim = 8

            def forward(
                self, x: torch.Tensor, *, global_scale: torch.Tensor
            ) -> dict[str, torch.Tensor]:
                return {"final_hidden": x * global_scale.mean()}

        w_gb = create_v15_family_adapter(
            "F4",
            DatasetEra.DATASET_2000,
            _AcceptGlobalBB(),
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            n_heads=2,
            n_kv_heads=2,
            enabled=True,
        )
        out_gb = w_gb(x_4d, typed_batch=typed_4d, backbone_kwargs={"global_scale": global_bcast})
        assert out_gb["v15_hidden"].shape == (1, 2, 2, 8)

    # Ambiguous kwarg layouts carrying N=2 on an unsupported axis MUST fail closed!
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(
            x_4d,
            typed_batch=typed_4d,
            backbone_kwargs={"peer_bias": torch.zeros((3, 2), dtype=torch.float32)},
        )
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(
            x_4d,
            typed_batch=typed_4d,
            backbone_kwargs={"peer_bias": torch.zeros((1, 3, 2, 8), dtype=torch.float32)},
        )


def test_pass3b_p1_12_nested_silu_vs_relu_submodule_class_mismatch_rejected() -> None:
    """P1-12 (Pass 3B): Nested nn.SiLU(inplace=False) vs nn.ReLU(inplace=False) changes digest."""

    class _ConfigurableActBB(nn.Module):
        def __init__(self, act: nn.Module) -> None:
            super().__init__()
            self.hidden_dim = 16
            self.fc1 = nn.Linear(8, 16)
            self.act = act
            self.fc2 = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": self.fc2(self.act(self.fc1(x)))}

    bb_silu = _ConfigurableActBB(nn.SiLU(inplace=False))
    bb_relu = _ConfigurableActBB(nn.ReLU(inplace=False))
    bb_relu.load_state_dict(bb_silu.state_dict())

    w_silu = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_silu,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=30120,
        enabled=True,
    )
    w_relu = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_relu,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=30120,
        enabled=True,
    )

    meta_silu = w_silu.checkpoint_metadata()
    meta_relu = w_relu.checkpoint_metadata()
    assert meta_silu["config_sha256"] != meta_relu["config_sha256"]

    ckpt_silu = w_silu.state_dict_with_metadata()
    with pytest.raises(ValueError, match="CHECKPOINT SEMANTIC CONFIG MISMATCH"):
        w_relu.load_state_dict_with_metadata(ckpt_silu)

    # Matching SiLU instance loads cleanly!
    w_silu_2 = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _ConfigurableActBB(nn.SiLU(inplace=False)),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=99999,
        enabled=True,
    )
    w_silu_2.load_state_dict_with_metadata(ckpt_silu)
    assert w_silu_2.checkpoint_metadata()["config_sha256"] == meta_silu["config_sha256"]


def test_pass3b_p1_13_direct_mac_2x2_with_1x1x2_per_asset_clock() -> None:
    """P1-13 (Pass 3B): Direct ingest of (2, 2, D) MAC segment with [1, 1, 2] per-asset clock."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=30135,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    _activate_nonzero_w_out(w, scale=0.05)

    seg_2x2 = torch.randn((2, 2, 16), generator=torch.Generator().manual_seed(30136))
    state_2 = mac.initial_state(2, differentiable=True)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    # Exact Pass 3B counterexample: per-asset clock of shape [1, 1, 2] (numel() == 2 != 1!)
    dec_1x1x2 = torch.tensor([[[TS_2020_COVID_NS, TS_2020_COVID_NS + 60]]], dtype=torch.int64)
    uids_1d = torch.tensor([601, 602], dtype=torch.int64)
    uids_3d = uids_1d.view(1, 1, 2)

    typed_ref = w.era_adapter.ingest(
        features=seg_2x2[:, -1, :],
        asset_uid=uids_1d,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec_1x1x2,
    )
    with torch.no_grad():
        out_ref = w(
            seg_2x2, state_2, typed_batch=typed_ref, backbone_kwargs={"differentiable": True}
        )
        out_direct_1d = w(
            seg_2x2,
            state_2,
            asset_uid=uids_1d,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec_1x1x2,
            backbone_kwargs={"differentiable": True},
        )
        out_direct_3d = w(
            seg_2x2,
            state_2,
            asset_uid=uids_3d,
            market_id=mkts.view(1, 1, 2),
            instrument_type=insts.view(1, 1, 2),
            decision_ts_ns=dec_1x1x2,
            backbone_kwargs={"differentiable": True},
        )

    assert out_direct_1d["v15_hidden"].shape == (2, 16)
    assert isinstance(out_direct_1d["backbone_state"], MACState)
    assert float((out_direct_1d["v15_hidden"] - out_ref["v15_hidden"]).abs().max().item()) == 0.0
    assert float((out_direct_3d["v15_hidden"] - out_ref["v15_hidden"]).abs().max().item()) == 0.0

    # Ensure standard 3D temporal panel (T=2, N=2, 16) with [1, 2, 2] clock is NOT misclassified!
    bb_panel = build_reference_backbone("F2", feature_dim=16, hidden_dim=16, seed=30137)
    w_panel = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_panel,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        enabled=True,
    )
    dec_panel = torch.tensor(
        [
            [
                [TS_2020_COVID_NS, TS_2020_COVID_NS],
                [TS_2020_COVID_NS + DAY_NS, TS_2020_COVID_NS + DAY_NS],
            ]
        ],
        dtype=torch.int64,
    )
    out_panel = w_panel(
        seg_2x2,
        asset_uid=uids_1d,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec_panel,
    )
    assert out_panel["v15_hidden"].shape == (2, 2, 16)


def test_pass3b_p1_15_int64_min_label_maturity_excluded_from_loss_mask() -> None:
    """P1-15 (Pass 3B): INT64_MIN unknown-maturity sentinel is excluded from loss & gradients."""
    for mode in (DataMode.MODE_A_PRE2024, DataMode.MODE_B_LIVE_T0):
        adapter = DatasetEraAdapter(
            DatasetEraAdapterConfig(
                dataset_era=DatasetEra.DATASET_2000,
                data_mode=mode,
                hidden_dim=16,
                enabled=True,
            )
        )
        inputs = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=2, n=4, f_dim=8, seed=30150)
        # Rank-4 maturity clocks: mark (0, 1, 2, 4) and all horizons of (0, 0, 3, :) as INT64_MIN
        lbl_4d = inputs["decision_ts_ns"].view(1, 2, 1, 1).expand(1, 2, 4, 10).clone() + DAY_NS
        lbl_4d[0, 1, 2, 4] = INT64_MIN
        lbl_4d[0, 0, 3, :] = INT64_MIN
        typed_4d = adapter.ingest(**{**inputs, "label_avail_ts_ns": lbl_4d})

        mask_4d = derive_horizon_validity_mask_from_batch(
            typed_4d, n_horizons=NUM_CANONICAL_HORIZONS, cutoff_ts_ns=None
        )
        assert not bool(mask_4d[0, 1, 2, 4].item())
        assert not bool(mask_4d[0, 0, 3, :].any().item())
        assert bool(mask_4d[0, 0, 0, 0].item())

        # Rank-3 maturity clocks: mark (0, 1, 1) as INT64_MIN
        lbl_3d = inputs["decision_ts_ns"].view(1, 2, 1).expand(1, 2, 4).clone() + DAY_NS
        lbl_3d[0, 1, 1] = INT64_MIN
        typed_3d = adapter.ingest(**{**inputs, "label_avail_ts_ns": lbl_3d})
        mask_3d = derive_horizon_validity_mask_from_batch(
            typed_3d, n_horizons=NUM_CANONICAL_HORIZONS, cutoff_ts_ns=None
        )
        assert not bool(mask_3d[0, 1, 1, :].any().item())
        assert bool(mask_3d[0, 0, 0, 0].item())

        # Poisoning targets at INT64_MIN cells with +1e6 or NaN MUST produce 0.000e+00 grad diff!
        head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
        h_a = torch.randn(
            (1, 2, 4, 16), generator=torch.Generator().manual_seed(30151), requires_grad=True
        )
        h_b = h_a.detach().clone().requires_grad_(True)
        y_clean = torch.zeros((1, 2, 4, 10), dtype=torch.float32)
        y_poison = y_clean.clone()
        y_poison[0, 1, 2, 4] = float("nan")
        y_poison[0, 0, 3, :] = 1e6

        loss_a = compute_unified_horizon_loss(
            head(h_a), target_simple=y_clean, typed_batch=typed_4d
        )
        loss_a.total_loss.backward()
        loss_b = compute_unified_horizon_loss(
            head(h_b), target_simple=y_poison, typed_batch=typed_4d
        )
        loss_b.total_loss.backward()
        assert torch.isfinite(loss_b.total_loss)
        assert h_a.grad is not None and h_b.grad is not None
        assert float((h_a.grad - h_b.grad).abs().max().item()) == 0.0

    # Illegal non-INT64_MIN pre-1926 label_avail_ts_ns MUST be rejected fail-closed!
    adapter_a = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=16,
            enabled=True,
        )
    )
    inputs_bad = _make_era_inputs(DatasetEra.DATASET_2000, b=1, t=2, n=4, f_dim=8, seed=30152)
    bad_lbl = inputs_bad["decision_ts_ns"].view(1, 2, 1).expand(1, 2, 4).clone() + DAY_NS
    bad_lbl[0, 0, 0] = EARLIEST_VALID_TS_NS - 1
    with pytest.raises(ValueError, match="INVALID LABEL MATURITY TIMESTAMP"):
        adapter_a.ingest(**{**inputs_bad, "label_avail_ts_ns": bad_lbl})


def test_pass3b_p2_4_fp64_extreme_radius_ratio_underflow_preserved() -> None:
    """P2-4 (Pass 3B): FP64 (1e-300, 0) + (0, 1e30) preserves exact ||out||_2 == 1e-300."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # Exact Pass 3B counterexample: r_h / r_cand = 1e-300 / 1e30 would underflow to 0.0!
    h_tiny = torch.tensor([[1e-300, 0.0]], dtype=torch.float64)
    d_huge = torch.tensor([[0.0, 1e30]], dtype=torch.float64)
    out_tiny = bridge._apply_phase_norm_preservation(h_tiny, d_huge)
    assert bool(torch.isfinite(out_tiny).all().item())
    # Use math.hypot (overflow/underflow-safe) since torch.linalg.vector_norm squares 1e-300 -> 0!
    norm_tiny = math.hypot(float(out_tiny[0, 0].item()), float(out_tiny[0, 1].item()))
    assert abs(norm_tiny - 1e-300) / 1e-300 <= 1e-14
    assert abs(float(out_tiny[0, 1].item()) - 1e-300) / 1e-300 <= 1e-14

    # Reverse extreme: huge h (1e300) + tiny orthogonal delta (1e-30) preserves norm 1e300!
    h_huge = torch.tensor([[1e300, 0.0]], dtype=torch.float64)
    d_tiny = torch.tensor([[0.0, 1e-30]], dtype=torch.float64)
    out_huge = bridge._apply_phase_norm_preservation(h_huge, d_tiny)
    assert bool(torch.isfinite(out_huge).all().item())
    norm_huge = math.hypot(float(out_huge[0, 0].item()), float(out_huge[0, 1].item()))
    assert abs(norm_huge - 1e300) / 1e300 <= 1e-14

    # Near DBL_MAX equal norms (1e308, 0) + (0, 1e308): zero overflow!
    h_max = torch.tensor([[1e308, 0.0]], dtype=torch.float64)
    d_max = torch.tensor([[0.0, 1e308]], dtype=torch.float64)
    out_max = bridge._apply_phase_norm_preservation(h_max, d_max)
    assert bool(torch.isfinite(out_max).all().item())
    norm_max = math.hypot(float(out_max[0, 0].item()), float(out_max[0, 1].item()))
    assert abs(norm_max - 1e308) / 1e308 <= 1e-14

    # Single-Zero init (delta == 0) preserves literal 0.000e+00 diff & live analytical grad [0, 1]!
    h_unit = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    d_zero = torch.tensor([[0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    out_zero = bridge._apply_phase_norm_preservation(h_unit, d_zero)
    assert float((out_zero - h_unit).abs().max().item()) == 0.0
    out_zero[0, 1].backward()
    assert d_zero.grad is not None
    assert abs(float(d_zero.grad[0, 0].item())) == 0.0
    assert abs(float(d_zero.grad[0, 1].item()) - 1.0) <= 1e-14


# ===========================================================================
# 10. Astra Max Pass 4B Final Surgical Regression Suite (ALL 6 Findings)
# ===========================================================================


def test_pass4b_p0_13_no_fp64_narrowing_and_rank_mismatch_primary_key_rejected() -> None:
    """P0-13 (Pass 4B): Promoted-precision comparison (no FP64->FP32 narrowing) & rank check."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(40130)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    cfg = f5.config
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )

    n_assets = 4
    g = torch.Generator().manual_seed(40131)
    # Exact Pass 4B witness (a): authoritative FP64 has 1.0 + 2**-25 while FP32 prices has 1.0!
    prices_fp64 = torch.full((n_assets, cfg.prices_dim), 1.0 + (2.0**-25), dtype=torch.float64)
    prices_fp32 = torch.ones((n_assets, cfg.prices_dim), dtype=torch.float32)
    typed_fp64 = w.era_adapter.ingest(
        features=prices_fp64,
        asset_uid=torch.tensor([911, 912, 913, 914], dtype=torch.int64),
        market_id=torch.tensor(
            [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    f5_dict_fp32 = {
        "prices": prices_fp32,
        "fundamentals": torch.randn((n_assets, cfg.fundamentals_dim), generator=g),
        "macro": torch.randn((n_assets, cfg.macro_dim), generator=g),
        "news": torch.randn((n_assets, cfg.news_dim), generator=g),
        "charts": torch.randn((n_assets, cfg.charts_dim), generator=g),
        "physics": torch.randn((n_assets, cfg.physics_dim), generator=g),
        "context": torch.randn((n_assets, cfg.context_dim), generator=g),
        "high_snr_context": torch.randn((n_assets, cfg.context_dim), generator=g),
        "exposures": torch.randn((n_assets, cfg.exposures_dim), generator=g),
        "rmt_loadings": torch.randn((n_assets, cfg.rmt_dim), generator=g),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "modality_age": torch.zeros((n_assets, 5), dtype=torch.float32),
        "asset_ids": torch.tensor([911, 912, 913, 914], dtype=torch.int64),
        "liquidity_weights": torch.ones(n_assets, dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*prices"):
        w(f5_dict_fp32, typed_batch=typed_fp64)

    # Same narrowing check on Tensor backbone_input!
    bb_t = build_reference_backbone("F2", feature_dim=cfg.prices_dim, hidden_dim=16, seed=40132)
    w_t = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_t,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        enabled=True,
    )
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w_t(prices_fp32, typed_batch=typed_fp64)

    # Exact Pass 4B witness (b): rank-1 'features' [N] alongside clean 'prices' MUST NOT be skipped!
    typed_fp32 = w.era_adapter.ingest(
        features=prices_fp32,
        asset_uid=torch.tensor([911, 912, 913, 914], dtype=torch.int64),
        market_id=torch.tensor(
            [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    bad_rank_dict = {**f5_dict_fp32, "features": torch.zeros(n_assets, dtype=torch.float32)}
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*features"):
        w(bad_rank_dict, typed_batch=typed_fp32)

    bad_type_dict = {**f5_dict_fp32, "features": [1.0, 2.0, 3.0, 4.0]}
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*features"):
        w(bad_type_dict, typed_batch=typed_fp32)


def test_pass4b_p0_14_consecutive_single_market_f5_buffer_isolation() -> None:
    """P0-14 (Pass 4B): Consecutive US-only -> CN-only calls on shared F5 yield 0.000e+00 drift."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(40140)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    cfg = f5.config
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    _activate_nonzero_w_out(w, scale=0.05)

    def _make_single_mkt_batch(
        seed: int,
        mkt: MarketId,
        inst: InstrumentType,
        uids: list[int],
        *,
        missing: bool,
    ) -> tuple[dict[str, torch.Tensor], object]:
        g = torch.Generator().manual_seed(seed)
        n_a = len(uids)
        prices = torch.randn((n_a, cfg.prices_dim), generator=g)
        ctx = torch.randn((n_a, cfg.context_dim), generator=g)
        mm = (
            torch.zeros((n_a, 5), dtype=torch.float32)
            if missing
            else torch.ones((n_a, 5), dtype=torch.float32)
        )
        age = (
            torch.full((n_a, 5), 100.0, dtype=torch.float32)
            if missing
            else torch.zeros((n_a, 5), dtype=torch.float32)
        )
        uid_t = torch.tensor(uids, dtype=torch.int64)
        batch = {
            "prices": prices,
            "fundamentals": torch.randn((n_a, cfg.fundamentals_dim), generator=g),
            "macro": torch.randn((n_a, cfg.macro_dim), generator=g),
            "news": torch.randn((n_a, cfg.news_dim), generator=g),
            "charts": torch.randn((n_a, cfg.charts_dim), generator=g),
            "physics": torch.randn((n_a, cfg.physics_dim), generator=g),
            "context": ctx,
            "high_snr_context": ctx.clone(),
            "exposures": torch.randn((n_a, cfg.exposures_dim), generator=g),
            "rmt_loadings": torch.randn((n_a, cfg.rmt_dim), generator=g),
            "modality_mask": mm,
            "modality_age": age,
            "asset_ids": uid_t,
            "liquidity_weights": 0.5 + torch.rand(n_a, generator=g),
        }
        typed = w.era_adapter.ingest(
            features=prices,
            asset_uid=uid_t,
            market_id=torch.full((n_a,), int(mkt), dtype=torch.int64),
            instrument_type=torch.full((n_a,), int(inst), dtype=torch.int64),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        )
        return batch, typed

    us_miss, typed_us_miss = _make_single_mkt_batch(
        40141, MarketId.US, InstrumentType.SINGLE_STOCK_US, [101, 102], missing=True
    )
    us_obs, typed_us_obs = _make_single_mkt_batch(
        40141, MarketId.US, InstrumentType.SINGLE_STOCK_US, [101, 102], missing=False
    )
    cn_only, typed_cn = _make_single_mkt_batch(
        40142, MarketId.CN, InstrumentType.SINGLE_STOCK_CN, [201, 202], missing=False
    )
    pre_bufs = {name: buf.detach().clone() for name, buf in f5.named_buffers()}

    # Sequence 1: US-only (100% missing -> would mutate _ema_missing 0 -> 0.1!) followed by CN-only
    with torch.no_grad():
        _ = w(us_miss, typed_batch=typed_us_miss)
        cn_after_miss = w(cn_only, typed_batch=typed_cn)
        # Sequence 2: US-only (100% observed) followed by CN-only
        _ = w(us_obs, typed_batch=typed_us_obs)
        cn_after_obs = w(cn_only, typed_batch=typed_cn)

    assert (
        float((cn_after_miss["v15_base_hidden"] - cn_after_obs["v15_base_hidden"]).abs().max())
        == 0.0
    )
    assert float((cn_after_miss["v15_hidden"] - cn_after_obs["v15_hidden"]).abs().max()) == 0.0
    assert (
        float(
            (cn_after_miss["v15_horizon"].quantiles_log - cn_after_obs["v15_horizon"].quantiles_log)
            .abs()
            .max()
        )
        == 0.0
    )
    for name, buf in f5.named_buffers():
        assert torch.equal(buf, pre_bufs[name]), f"Single-market call mutated buffer {name}!"

    # Combined autograd backward across consecutive single-market calls has zero inplace conflicts!
    w.train()
    w.zero_grad(set_to_none=True)
    out_u = w(us_miss, typed_batch=typed_us_miss)
    out_c = w(cn_only, typed_batch=typed_cn)
    loss_both = out_u["v15_hidden"].square().mean() + out_c["v15_hidden"].square().mean()
    loss_both.backward()
    assert torch.isfinite(loss_both)
    assert any(
        p.grad is not None and bool(torch.isfinite(p.grad).all().item()) for p in f5.parameters()
    )


def test_pass4b_2b_p0_2_pairwise_nxn_matrix_and_mapping_proxy_type_kwargs() -> None:
    """2B-P0-2 (Pass 4B): Reject pairwise [..., N, N] kwargs & slice MappingProxyType."""

    class _ProxyPeerBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8
            self.saw_proxy = False

        def forward(
            self,
            x: torch.Tensor,
            *,
            meta: MappingProxyType | dict[str, torch.Tensor] | None = None,
            adj: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            if meta is not None:
                assert isinstance(meta, MappingProxyType)
                pb = meta["peer_bias"]
                return {"final_hidden": x + pb.mean(dim=-2, keepdim=True)}
            assert adj is not None
            return {"final_hidden": x + adj.mean()}

    bb = _ProxyPeerBB()
    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    _activate_nonzero_w_out(w, scale=0.05)

    # Exact Pass 4B witness (a): At T=3, N=2 (and T=2, N=2), pairwise [[0, 2], [0, 0]] MUST reject!
    for t_len in (3, 2):
        x_t = torch.full((1, t_len, 2, 8), 2.0, dtype=torch.float32)
        uids = torch.tensor([4101, 4102], dtype=torch.int64)
        mkts = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
        insts = torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        )
        dec = torch.stack(
            [
                torch.tensor(
                    [TS_2020_COVID_NS + tau * DAY_NS, TS_2020_COVID_NS + tau * DAY_NS + 10],
                    dtype=torch.int64,
                )
                for tau in range(t_len)
            ],
            dim=0,
        ).unsqueeze(0)
        typed_t = w.era_adapter.ingest(
            features=x_t,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            public_avail_ts_ns=dec,
        )

        # Pairwise [N, N], [T, N, N], [1, 1, N, N], and [N, N, 4] MUST ALL fail closed!
        adj_2x2 = torch.tensor([[0.0, 2.0], [0.0, 0.0]], dtype=torch.float32)
        with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
            w(x_t, typed_batch=typed_t, backbone_kwargs={"adj": adj_2x2})
        with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
            w(
                x_t,
                typed_batch=typed_t,
                backbone_kwargs={"adj": adj_2x2.unsqueeze(0).expand(t_len, 2, 2).clone()},
            )
        with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
            w(
                x_t,
                typed_batch=typed_t,
                backbone_kwargs={"adj": adj_2x2.view(1, 1, 2, 2).clone()},
            )
        if t_len != 2:
            with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
                w(
                    x_t,
                    typed_batch=typed_t,
                    backbone_kwargs={"adj": torch.zeros((2, 2, 4), dtype=torch.float32)},
                )

    # Exact Pass 4B witness (b): MappingProxyType({"peer_bias": ...}) MUST be sliced recursively!
    x_2 = torch.full((1, 2, 2, 8), 2.0, dtype=torch.float32)
    dec_2 = torch.tensor(
        [
            [
                [TS_2020_COVID_NS, TS_2020_COVID_NS + 10],
                [TS_2020_COVID_NS + DAY_NS, TS_2020_COVID_NS + DAY_NS + 10],
            ]
        ],
        dtype=torch.int64,
    )
    typed_2 = w.era_adapter.ingest(
        features=x_2,
        asset_uid=torch.tensor([4101, 4102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=dec_2,
        public_avail_ts_ns=dec_2,
    )
    pb_a = torch.zeros((1, 1, 2, 8), dtype=torch.float32)
    pb_b = pb_a.clone()
    pb_b[:, :, 1, :] = 5.0
    with torch.no_grad():
        out_a = w(
            x_2,
            typed_batch=typed_2,
            backbone_kwargs={"meta": MappingProxyType({"peer_bias": pb_a})},
        )
        out_b = w(
            x_2,
            typed_batch=typed_2,
            backbone_kwargs={"meta": MappingProxyType({"peer_bias": pb_b})},
        )
    assert (
        float((out_a["v15_base_hidden"][:, :, 0] - out_b["v15_base_hidden"][:, :, 0]).abs().max())
        == 0.0
    )
    assert float((out_a["v15_hidden"][:, :, 0] - out_b["v15_hidden"][:, :, 0]).abs().max()) == 0.0
    assert (
        float((out_a["v15_base_hidden"][:, :, 1] - out_b["v15_base_hidden"][:, :, 1]).abs().max())
        > 1.0
    )


def test_pass4b_p1_12_sequential_ordereddict_swapped_children_digest_mismatch() -> None:
    """P1-12 (Pass 4B): Swapped OrderedDict children in nn.Sequential MUST change config_sha256."""

    class _OrderedSeqBB(nn.Module):
        def __init__(self, reversed_order: bool) -> None:
            super().__init__()
            self.hidden_dim = 16
            self.fc = nn.Linear(8, 16)
            pairs = (
                [("b", nn.Sigmoid()), ("a", nn.ReLU())]
                if reversed_order
                else [("a", nn.ReLU()), ("b", nn.Sigmoid())]
            )
            self.seq = nn.Sequential(OrderedDict(pairs))

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": self.seq(self.fc(x))}

    bb_ab = _OrderedSeqBB(reversed_order=False)
    bb_ba = _OrderedSeqBB(reversed_order=True)
    bb_ba.load_state_dict(bb_ab.state_dict())

    w_ab = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_ab,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=40120,
        enabled=True,
    )
    w_ba = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_ba,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        adapter_init_seed=40120,
        enabled=True,
    )
    assert (
        w_ab.checkpoint_metadata()["config_sha256"] != w_ba.checkpoint_metadata()["config_sha256"]
    )
    with pytest.raises(ValueError, match="CHECKPOINT SEMANTIC CONFIG MISMATCH"):
        w_ba.load_state_dict_with_metadata(w_ab.state_dict_with_metadata())


def test_pass4b_4b_p1_4_2d_bt_clock_preserves_time_axis_and_mac_1x1x2_still_works() -> None:
    """4B-P1-4 (Pass 4B): (T=2, N=2, D) with [B, T]=[1, 2] clock keeps T=2; MAC [1, 1, 2] works."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    # 1) Standard (T=2, N=2, 16) temporal panel + 2D [B=1, T=2] clock MUST preserve T=2!
    bb_panel = build_reference_backbone("F2", feature_dim=16, hidden_dim=16, seed=40145)
    w_panel = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_panel,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        enabled=True,
    )
    x_2x2 = torch.randn((2, 2, 16), generator=torch.Generator().manual_seed(40146))
    uids = torch.tensor([701, 702], dtype=torch.int64)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    dec_bt_1x2 = torch.tensor([[TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS]], dtype=torch.int64)
    out_panel = w_panel(
        x_2x2,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec_bt_1x2,
    )
    assert out_panel["v15_hidden"].shape == (2, 2, 16)
    assert out_panel["v15_horizon"].quantiles_log.shape == (2, 2, NUM_CANONICAL_HORIZONS, 19)

    # 2) Real TitansMAC (N=2, S=2, 16) + 3D [1, 1, 2] per-asset clock still returns MACState!
    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=40147,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w_mac = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    state_2 = mac.initial_state(2, differentiable=True)
    dec_1x1x2 = torch.tensor([[[TS_2020_COVID_NS, TS_2020_COVID_NS + 30]]], dtype=torch.int64)
    out_mac = w_mac(
        x_2x2,
        state_2,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec_1x1x2,
        backbone_kwargs={"differentiable": True},
    )
    assert out_mac["v15_hidden"].shape == (2, 16)
    assert isinstance(out_mac["backbone_state"], MACState)


def test_pass4b_p2_4_parallel_1e308_sphere_retraction_exact_no_overflow() -> None:
    """P2-4 (Pass 4B): Parallel h=(1, 1), delta=(1e308, 1e308) gives exact (1, 1) with 0 NaN/Inf."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # Exact Pass 4B witness: h=(1, 1), delta=(1e308, 1e308) MUST give exact (1, 1)!
    h_par = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    d_par = torch.tensor([[1e308, 1e308]], dtype=torch.float64)
    out_par = bridge._apply_phase_norm_preservation(h_par, d_par)
    assert bool(torch.isfinite(out_par).all().item())
    assert float((out_par - h_par).abs().max().item()) == 0.0

    # Non-parallel near-DBL_MAX where tangent_s * scale_d would overflow 1.797e308!
    h_3 = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)
    d_3 = torch.tensor([[1.5e308, 1.5e308, -1.5e308]], dtype=torch.float64, requires_grad=True)
    out_3 = bridge._apply_phase_norm_preservation(h_3, d_3)
    assert bool(torch.isfinite(out_3).all().item())
    norm_3 = float(torch.linalg.vector_norm(out_3, dim=-1).item())
    assert abs(norm_3 - math.sqrt(3.0)) / math.sqrt(3.0) <= 1e-14
    out_3.sum().backward()
    assert d_3.grad is not None and bool(torch.isfinite(d_3.grad).all().item())


# ===========================================================================
# 11. Permanent Bug-to-Property Hypothesis Suites (#1694 + #1696 fast shapes)
# ===========================================================================


def _safe_l2_norm_fp64(vec: torch.Tensor) -> float:
    """Overflow/underflow-safe scalar FP64 L2 norm across full [-308, +308] exponent range."""
    scale = float(vec.abs().max().item())
    if scale == 0.0:
        return 0.0
    v_s = vec / scale
    return math.sqrt(float(v_s.pow(2).sum().item())) * scale


@settings(derandomize=True, max_examples=60, deadline=None, database=None)
@given(
    dim=st.integers(min_value=2, max_value=5),
    h_exp=st.integers(min_value=-295, max_value=295),
    d_exp=st.integers(min_value=-295, max_value=307),
    seed=st.integers(min_value=0, max_value=10_000),
    parallel_mode=st.booleans(),
)
def test_prop_p2_4_sphere_retraction_universal_norm_and_parallel_invariance(
    dim: int,
    h_exp: int,
    d_exp: int,
    seed: int,
    parallel_mode: bool,
) -> None:
    """Property (P2-4): FP64 norm conservation & parallel invariance over 1e-295..1e307."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    g = torch.Generator().manual_seed(seed + 1)
    h_dir = torch.randn((1, dim), generator=g, dtype=torch.float64)
    h_dir = h_dir / h_dir.abs().max().clamp_min(1e-3)
    h = h_dir * (10.0**h_exp)
    r_h = _safe_l2_norm_fp64(h[0])
    if parallel_mode:
        # Exact IEEE-754 collinear vector via power-of-2 ldexp scaling (zero mantissa rounding!)
        h_max_exp = int(math.frexp(float(h.abs().max().item()))[1])
        target_bin_exp = int(round(d_exp * math.log2(10.0)))
        shift = max(-980 - h_max_exp, min(1020 - h_max_exp, target_bin_exp - h_max_exp))
        d = torch.ldexp(h, torch.tensor(shift, dtype=torch.int32))
    else:
        d_dir = torch.randn((1, dim), generator=g, dtype=torch.float64)
        d_dir = d_dir / d_dir.abs().max().clamp_min(1e-3)
        d = d_dir * (10.0**d_exp)

    out = bridge._apply_phase_norm_preservation(h, d)
    assert bool(torch.isfinite(out).all().item())
    r_out = _safe_l2_norm_fp64(out[0])
    assert abs(r_out - r_h) / r_h <= 1e-14
    if parallel_mode:
        assert _safe_l2_norm_fp64(out[0] - h[0]) / r_h <= 1e-14


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    delta_exp=st.integers(min_value=-50, max_value=-1),
    sign=st.sampled_from([-1.0, 1.0]),
)
def test_prop_p0_13_promoted_precision_never_narrows_fp64_to_fp32(
    delta_exp: int,
    sign: float,
) -> None:
    """Property (P0-13): Any FP64 delta representable at 1.0 + sign*2^k fails closed vs FP32 1.0."""
    bb = build_reference_backbone("F2", feature_dim=4, hidden_dim=8, seed=41013)
    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    pert = 1.0 + sign * (2.0**delta_exp)
    assert pert != 1.0  # guaranteed distinct in IEEE FP64 for -50 <= delta_exp <= -1
    feat_64 = torch.full((2, 4), pert, dtype=torch.float64)
    feat_32 = torch.ones((2, 4), dtype=torch.float32)
    typed_64 = w.era_adapter.ingest(
        features=feat_64,
        asset_uid=torch.tensor([11, 12], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w(feat_32, typed_batch=typed_64)


@settings(derandomize=True, max_examples=50, deadline=None, database=None)
@given(
    ts_offset_days=st.integers(min_value=-10, max_value=36_500),
    mode=st.sampled_from([DataMode.MODE_A_PRE2024, DataMode.MODE_B_LIVE_T0]),
    use_int64_min=st.booleans(),
    bad_pre_era_lbl=st.booleans(),
)
def test_prop_p1_15_clock_seal_and_int64_min_maturity_algebra(
    ts_offset_days: int,
    mode: DataMode,
    use_int64_min: bool,
    bad_pre_era_lbl: bool,
) -> None:
    """Property (P1-15 + Mode A): Exact 1926..2024 seal & INT64_MIN maturity exclusion algebra."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=mode,
            hidden_dim=8,
            enabled=True,
        )
    )
    dec_val = EARLIEST_VALID_TS_NS + ts_offset_days * DAY_NS
    if bad_pre_era_lbl:
        lbl_val = EARLIEST_VALID_TS_NS - 1
    elif use_int64_min:
        lbl_val = INT64_MIN
    else:
        lbl_val = dec_val + DAY_NS

    feat = torch.zeros((2, 4), dtype=torch.float32)
    uid = torch.tensor([101, 102], dtype=torch.int64)
    mkt = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
        dtype=torch.int64,
    )
    dec_t = torch.tensor([dec_val], dtype=torch.int64)
    lbl_t = torch.tensor([[[lbl_val, dec_val + DAY_NS]]], dtype=torch.int64)

    must_fail_pre_era_dec = dec_val < EARLIEST_VALID_TS_NS
    must_fail_mode_a = mode == DataMode.MODE_A_PRE2024 and (
        dec_val >= SEAL_CUTOFF_TS_NS
        or (lbl_val >= SEAL_CUTOFF_TS_NS)
        or (dec_val + DAY_NS >= SEAL_CUTOFF_TS_NS)
    )
    must_fail_bad_lbl = bad_pre_era_lbl

    if must_fail_pre_era_dec or must_fail_mode_a or must_fail_bad_lbl:
        with pytest.raises(ValueError):
            adapter.ingest(
                features=feat,
                asset_uid=uid,
                market_id=mkt,
                instrument_type=inst,
                decision_ts_ns=dec_t,
                label_avail_ts_ns=lbl_t,
            )
    else:
        batch = adapter.ingest(
            features=feat,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=dec_t,
            label_avail_ts_ns=lbl_t,
        )
        mask = derive_horizon_validity_mask_from_batch(batch, n_horizons=NUM_CANONICAL_HORIZONS)
        if use_int64_min:
            assert not bool(mask[0, 0, 0, :].any().item())
        else:
            assert bool(mask[0, 0, 0, int(HorizonSlot.H_1D)].item())


@settings(derandomize=True, max_examples=24, deadline=None, database=None)
@given(perm=st.permutations([0, 1, 2]))
def test_prop_p1_12_sequential_order_permutation_injectivity(perm: list[int]) -> None:
    """Property (P1-12): Every non-identity child order in nn.Sequential yields distinct SHA-256."""
    factories = [
        ("act_a", nn.ReLU),
        ("act_b", nn.Sigmoid),
        ("act_c", nn.SiLU),
    ]

    class _PermSeqBB(nn.Module):
        def __init__(self, order: list[int]) -> None:
            super().__init__()
            self.hidden_dim = 8
            self.fc = nn.Linear(4, 8)
            self.seq = nn.Sequential(
                OrderedDict([(factories[i][0], factories[i][1]()) for i in order])
            )

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": self.seq(self.fc(x))}

    w_ref = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _PermSeqBB([0, 1, 2]),
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        adapter_init_seed=41120,
        enabled=True,
    )
    w_perm = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _PermSeqBB(perm),
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        adapter_init_seed=41120,
        enabled=True,
    )
    ref_sha = w_ref.checkpoint_metadata()["config_sha256"]
    perm_sha = w_perm.checkpoint_metadata()["config_sha256"]
    if perm == [0, 1, 2]:
        assert perm_sha == ref_sha
    else:
        assert perm_sha != ref_sha


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    shock=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    wrap_proxy=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_2b_p0_2_unequal_clocks_and_proxy_broadcast_zero_future_bleed(
    shock: float,
    wrap_proxy: bool,
    seed: int,
) -> None:
    """Property (2B-P0-2): Future peer_bias shocks (dict/MappingProxy) yield 0.000e+00 bleed."""

    class _CausalBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self,
            x: torch.Tensor,
            *,
            cfg: MappingProxyType | dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + cfg["peer_bias"].mean(dim=-2, keepdim=True)}

    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        _CausalBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        adapter_init_seed=42002,
        enabled=True,
    )
    _activate_nonzero_w_out(w, scale=0.05)

    g = torch.Generator().manual_seed(seed + 7)
    x = torch.randn((1, 2, 3, 4), generator=g, dtype=torch.float32)
    dec = torch.tensor(
        [
            [
                [TS_2020_COVID_NS, TS_2020_COVID_NS + 10, TS_2020_COVID_NS + 20],
                [
                    TS_2020_COVID_NS + DAY_NS,
                    TS_2020_COVID_NS + DAY_NS + 10,
                    TS_2020_COVID_NS + DAY_NS + 20,
                ],
            ]
        ],
        dtype=torch.int64,
    )
    typed = w.era_adapter.ingest(
        features=x,
        asset_uid=torch.tensor([1, 2, 3], dtype=torch.int64),
        market_id=torch.full((3,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=dec,
        public_avail_ts_ns=dec,
    )
    pb_a = torch.zeros((1, 1, 3, 4), dtype=torch.float32)
    pb_b = pb_a.clone()
    pb_b[:, :, 2, :] = float(shock)
    cfg_a: MappingProxyType | dict[str, torch.Tensor] = (
        MappingProxyType({"peer_bias": pb_a}) if wrap_proxy else {"peer_bias": pb_a}
    )
    cfg_b: MappingProxyType | dict[str, torch.Tensor] = (
        MappingProxyType({"peer_bias": pb_b}) if wrap_proxy else {"peer_bias": pb_b}
    )
    with torch.no_grad():
        out_a = w(x, typed_batch=typed, backbone_kwargs={"cfg": cfg_a})
        out_b = w(x, typed_batch=typed, backbone_kwargs={"cfg": cfg_b})
    # Assets 0 & 1 decide BEFORE asset 2 publishes -> literal 0.000e+00 bleed!
    assert (
        float((out_a["v15_hidden"][:, :, :2] - out_b["v15_hidden"][:, :, :2]).abs().max().item())
        == 0.0
    )


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    scale_exp=st.integers(min_value=-4, max_value=4),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_unified_horizon_strict_monotonicity_and_poison_mask_zero_grad(
    scale_exp: int,
    seed: int,
) -> None:
    """Property: Strict 19Q monotonicity, valid [0,1] probs, & 0.000e+00 grad on masked NaN/1e6."""
    torch.manual_seed(43001)
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    g = torch.Generator().manual_seed(seed + 13)
    h_a = (torch.randn((1, 2, 2, 8), generator=g) * (10.0**scale_exp)).requires_grad_(True)
    h_b = h_a.detach().clone().requires_grad_(True)

    out_a = head(h_a)
    q = out_a.quantiles_log
    assert bool(torch.isfinite(q).all().item())
    assert bool((q[..., 1:] > q[..., :-1]).all().item())
    assert bool(((out_a.p_ruin >= 0.0) & (out_a.p_ruin <= 1.0)).all().item())
    assert bool(((out_a.p_abstain >= 0.0) & (out_a.p_abstain <= 1.0)).all().item())

    mask = torch.ones((1, 2, 2, 10), dtype=torch.bool)
    mask[0, 1, 1, :5] = False
    y_clean = torch.zeros((1, 2, 2, 10), dtype=torch.float32)
    y_poison = y_clean.clone()
    y_poison[0, 1, 1, :3] = float("nan")
    y_poison[0, 1, 1, 3:5] = 1e6

    loss_a = compute_unified_horizon_loss(out_a, target_simple=y_clean, mask_valid=mask)
    loss_a.total_loss.backward()
    loss_b = compute_unified_horizon_loss(head(h_b), target_simple=y_poison, mask_valid=mask)
    loss_b.total_loss.backward()
    assert torch.isfinite(loss_b.total_loss)
    assert h_a.grad is not None and h_b.grad is not None
    assert bool(torch.isfinite(h_b.grad).all().item())
    assert float((h_a.grad - h_b.grad).abs().max().item()) == 0.0


# ===========================================================================
# 12. Astra Max Pass 5B-1 Final Surgical Regression Suite (ALL 5 Findings)
# ===========================================================================


def test_pass5b_p0_13_explicit_features_segment_none_and_int64_float_exact_equality() -> None:
    """P0-13 (Pass 5B-1): Explicit features, segment check, features=None, & int64-vs-float."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.v15.families.adapter_registry import _tensors_equal_exact

    # Witness (c): _tensors_equal_exact NEVER rounds int64 down to float32 or float64!
    assert not _tensors_equal_exact(
        torch.tensor([2**24 + 1], dtype=torch.int64),
        torch.tensor([float(2**24)], dtype=torch.float32),
    )
    assert not _tensors_equal_exact(
        torch.tensor([2**53 + 1], dtype=torch.int64),
        torch.tensor([float(2**53)], dtype=torch.float64),
    )
    assert _tensors_equal_exact(
        torch.tensor([2**53], dtype=torch.int64),
        torch.tensor([float(2**53)], dtype=torch.float64),
    )

    # Witness (a1): explicit features= kwarg MUST use exact promoted comparison (no FP64->FP32!)
    bb = build_reference_backbone("F2", feature_dim=4, hidden_dim=8, seed=50131)
    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    feat_64 = torch.full((2, 4), 1.0 + (2.0**-25), dtype=torch.float64)
    feat_32 = torch.ones((2, 4), dtype=torch.float32)
    typed_64 = w.era_adapter.ingest(
        features=feat_64,
        asset_uid=torch.tensor([11, 12], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w(feat_64.float(), features=feat_32, typed_batch=typed_64)

    # Witness (a2): supplying explicit features= MUST NOT skip segment backbone_input[:, -1, :]!
    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=50132,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w_mac = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    seg = torch.randn((2, 2, 16), generator=torch.Generator().manual_seed(50133))
    typed_seg = w_mac.era_adapter.ingest(
        features=seg[:, -1, :],
        asset_uid=torch.tensor([21, 22], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    tampered_seg = seg.clone()
    tampered_seg[:, -1, :] += 1.0
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w_mac(
            tampered_seg,
            mac.initial_state(2, differentiable=True),
            features=seg[:, -1, :],
            typed_batch=typed_seg,
            backbone_kwargs={"differentiable": True},
        )

    # Witness (b): Mapping with features=None alongside clean prices MUST fail closed!
    torch.manual_seed(50134)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    cfg = f5.config
    w_f5 = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    g = torch.Generator().manual_seed(50135)
    prices = torch.randn((2, cfg.prices_dim), generator=g)
    typed_f5 = w_f5.era_adapter.ingest(
        features=prices,
        asset_uid=torch.tensor([31, 32], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*features"):
        w_f5({"features": None, "prices": prices}, typed_batch=typed_f5)


def test_pass5b_2b_p0_2_rank3_1x2x2_pairwise_on_rank4_panel_rejected() -> None:
    """2B-P0-2 (Pass 5B-1): Rank-3 adj=[[[0,0],[2,0]]] on B=1,T=N=2 rank-4 panel fails closed."""

    class _AdjBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: torch.Tensor, *, adj: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + adj.mean()}

    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        _AdjBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    x_4d = torch.ones((1, 2, 2, 8), dtype=torch.float32)
    dec = torch.tensor(
        [
            [
                [TS_2020_COVID_NS, TS_2020_COVID_NS + 10],
                [TS_2020_COVID_NS + DAY_NS, TS_2020_COVID_NS + DAY_NS + 10],
            ]
        ],
        dtype=torch.int64,
    )
    typed = w.era_adapter.ingest(
        features=x_4d,
        asset_uid=torch.tensor([501, 502], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=dec,
        public_avail_ts_ns=dec,
    )
    # Exact Pass 5B-1 witness: rank-3 shape (1, 2, 2) MUST fail closed (NOT match (B, T, N)!)
    adj_1x2x2 = torch.tensor([[[0.0, 0.0], [2.0, 0.0]]], dtype=torch.float32)
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(x_4d, typed_batch=typed, backbone_kwargs={"adj": adj_1x2x2})


def test_pass5b_p1_12_shared_submodule_order_stst_vs_stts_digest_mismatch() -> None:
    """P1-12 (Pass 5B-1): Shared modules (S,T,S,T) vs (S,T,T,S) produce distinct SHA-256."""

    class _SharedSeqBB(nn.Module):
        def __init__(self, swap_tail: bool) -> None:
            super().__init__()
            self.hidden_dim = 8
            self.fc = nn.Linear(4, 8)
            s = nn.Sigmoid()
            t = nn.Tanh()
            self.seq = nn.Sequential(s, t, t, s) if swap_tail else nn.Sequential(s, t, s, t)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": self.seq(self.fc(x))}

    bb_stst = _SharedSeqBB(swap_tail=False)
    bb_stts = _SharedSeqBB(swap_tail=True)
    bb_stts.load_state_dict(bb_stst.state_dict())

    w_stst = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_stst,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        adapter_init_seed=50120,
        enabled=True,
    )
    w_stts = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb_stts,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        adapter_init_seed=50120,
        enabled=True,
    )
    assert (
        w_stst.checkpoint_metadata()["config_sha256"]
        != w_stts.checkpoint_metadata()["config_sha256"]
    )
    with pytest.raises(ValueError, match="CHECKPOINT SEMANTIC CONFIG MISMATCH"):
        w_stts.load_state_dict_with_metadata(w_stst.state_dict_with_metadata())


def test_pass5b_4b_p1_4_scalar_dec_with_1x2x2_pub_preserves_temporal_panel() -> None:
    """4B-P1-4 (Pass 5B-1): (2, 2, D) + scalar dec + (1, 2, 2) pub keeps T=2 temporal panel."""
    bb = build_reference_backbone("F2", feature_dim=8, hidden_dim=8, seed=50140)
    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    x_2x2 = torch.randn((2, 2, 8), generator=torch.Generator().manual_seed(50141))
    dec_scalar = torch.tensor(TS_2020_COVID_NS + 2 * DAY_NS, dtype=torch.int64)
    pub_1x2x2 = torch.tensor(
        [
            [
                [TS_2020_COVID_NS, TS_2020_COVID_NS],
                [TS_2020_COVID_NS + DAY_NS, TS_2020_COVID_NS + DAY_NS],
            ]
        ],
        dtype=torch.int64,
    )
    out = w(
        x_2x2,
        asset_uid=torch.tensor([801, 802], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            dtype=torch.int64,
        ),
        decision_ts_ns=dec_scalar,
        public_avail_ts_ns=pub_1x2x2,
    )
    assert out["v15_hidden"].shape == (2, 2, 8)
    assert out["v15_horizon"].quantiles_log.shape == (2, 2, NUM_CANONICAL_HORIZONS, 19)


def test_pass5b_p2_4_huge_parallel_tiny_ortho_and_super_dbl_max_norm_sphere_retraction() -> None:
    """P2-4 (Pass 5B-1): Exact (1e-300,0)+(1e308,1e-300) AND (1.5e308,1.5e308,0,0) retraction."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # Witness (a): h=(1e-300, 0), delta=(1e308, 1e-300) -> exact (1e-300/sqrt(2), 1e-300/sqrt(2))!
    h_a = torch.tensor([[1e-300, 0.0]], dtype=torch.float64)
    d_a = torch.tensor([[1e308, 1e-300]], dtype=torch.float64)
    out_a = bridge._apply_phase_norm_preservation(h_a, d_a)
    assert bool(torch.isfinite(out_a).all().item())
    exp_a = 1e-300 / math.sqrt(2.0)
    assert abs(float(out_a[0, 0].item()) - exp_a) / exp_a <= 1e-14
    assert abs(float(out_a[0, 1].item()) - exp_a) / exp_a <= 1e-14

    # Witness (b): h=(1.5e308, 1.5e308, 0, 0), delta=(0, 0, 1.6e308, 1.6e308) -> finite & exact!
    h_b = torch.tensor([[1.5e308, 1.5e308, 0.0, 0.0]], dtype=torch.float64)
    d_b = torch.tensor([[0.0, 0.0, 1.6e308, 1.6e308]], dtype=torch.float64)
    out_b = bridge._apply_phase_norm_preservation(h_b, d_b)
    assert bool(torch.isfinite(out_b).all().item())
    c_cos = 1.5 / math.hypot(1.5, 1.6)
    c_sin = 1.6 / math.hypot(1.5, 1.6)
    exp_0 = c_cos * 1.5e308
    exp_2 = c_sin * 1.5e308
    assert abs(float(out_b[0, 0].item()) - exp_0) / exp_0 <= 1e-14
    assert abs(float(out_b[0, 1].item()) - exp_0) / exp_0 <= 1e-14
    assert abs(float(out_b[0, 2].item()) - exp_2) / exp_2 <= 1e-14
    assert abs(float(out_b[0, 3].item()) - exp_2) / exp_2 <= 1e-14


# ===========================================================================
# 13. Astra Max Pass 6B-1 Final Surgical Regressions + Hypothesis Properties
# ===========================================================================


def test_pass6b_p0_13_unequal_feature_widths_fail_closed() -> None:
    """P0-13 (Pass 6B-1): 15-ch typed/explicit features vs 16-ch MAC/panel tensor fails closed."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=60130,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w_mac = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    seg_16 = torch.randn((2, 2, 16), generator=torch.Generator().manual_seed(60131))
    feat_15 = seg_16[:, -1, :15].clone()
    typed_15 = w_mac.era_adapter.ingest(
        features=feat_15,
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w_mac(
            seg_16,
            mac.initial_state(2, differentiable=True),
            features=feat_15,
            typed_batch=typed_15,
            backbone_kwargs={"differentiable": True},
        )

    # Also verify non-segment standard Tensor input width mismatch (15-ch batch vs 16-ch input)!
    bb = build_reference_backbone("F2", feature_dim=16, hidden_dim=16, seed=60132)
    w_t = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        enabled=True,
    )
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w_t(seg_16[:, -1, :], typed_batch=typed_15)


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(edge_ch=st.integers(min_value=1, max_value=6))
def test_prop_pass6b_2b_p0_2_pairwise_with_trailing_edge_channel_rejected(edge_ch: int) -> None:
    """2B-P0-2 (Pass 6B-1): [1, 2, 2, E] (incl. [1, 2, 2, 1]) on B=1,T=N=2 fails closed."""

    class _EdgeAdjBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: torch.Tensor, *, adj: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + adj.mean()}

    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        _EdgeAdjBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    x_4d = torch.ones((1, 2, 2, 8), dtype=torch.float32)
    dec = torch.tensor(
        [
            [
                [TS_2020_COVID_NS, TS_2020_COVID_NS + 10],
                [TS_2020_COVID_NS + DAY_NS, TS_2020_COVID_NS + DAY_NS + 10],
            ]
        ],
        dtype=torch.int64,
    )
    typed = w.era_adapter.ingest(
        features=x_4d,
        asset_uid=torch.tensor([601, 602], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=dec,
        public_avail_ts_ns=dec,
    )
    adj_edge = torch.zeros((1, 2, 2, edge_ch), dtype=torch.float32)
    adj_edge[0, 1, 0, 0] = 2.0
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(x_4d, typed_batch=typed, backbone_kwargs={"adj": adj_edge})


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(
    unsigned_dtype=st.sampled_from([torch.uint8, torch.uint16, torch.uint32, torch.uint64]),
    field_name=st.sampled_from(["decision_ts_ns", "public_avail_ts_ns", "label_avail_ts_ns"]),
)
def test_prop_pass6b_unsigned_timestamp_dtypes_strictly_rejected(
    unsigned_dtype: torch.dtype,
    field_name: str,
) -> None:
    """OPEN P0 (Pass 6B-1): uint64(2^64-1) & all unsigned dtypes rejected before int64 wrap."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    max_val = int(torch.iinfo(unsigned_dtype).max)
    bad_ts = torch.tensor([max_val], dtype=unsigned_dtype)
    kwargs: dict[str, object] = {
        "features": torch.zeros((2, 4), dtype=torch.float32),
        "asset_uid": torch.tensor([1, 2], dtype=torch.int64),
        "market_id": torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        "instrument_type": torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        "decision_ts_ns": torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        "public_avail_ts_ns": torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        "label_avail_ts_ns": torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
    }
    kwargs[field_name] = bad_ts
    with pytest.raises(TypeError, match="signed integer dtype"):
        adapter.ingest(**kwargs)  # type: ignore[arg-type]


def test_pass6b_4b_p1_4_mac_2x1_segment_with_1x1x2_dec_and_1x2_pub_succeeds() -> None:
    """4B-P1-4 (Pass 6B-1): Segment (2, 1, D) + 2 UIDs + (1, 1, 2) dec + (1, 2) pub succeeds."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=60140,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    seg_2x1 = torch.randn((2, 1, 16), generator=torch.Generator().manual_seed(60141))
    uids = torch.tensor([901, 902], dtype=torch.int64)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    dec_1x1x2 = torch.tensor([[[TS_2020_COVID_NS, TS_2020_COVID_NS + 10]]], dtype=torch.int64)
    pub_1x2 = torch.tensor([[TS_2020_COVID_NS - 5, TS_2020_COVID_NS]], dtype=torch.int64)

    out = w(
        seg_2x1,
        mac.initial_state(2, differentiable=True),
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec_1x1x2,
        public_avail_ts_ns=pub_1x2,
        backbone_kwargs={"differentiable": True},
    )
    assert out["v15_hidden"].shape == (2, 16)
    assert isinstance(out["backbone_state"], MACState)


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    a=st.integers(min_value=1, max_value=100),
    b=st.integers(min_value=1, max_value=100),
    pow2_shift=st.integers(min_value=-900, max_value=950),
)
def test_prop_pass6b_p2_4_collinear_non_pow2_vectors_exact_zero_rotation(
    a: int,
    b: int,
    pow2_shift: int,
) -> None:
    """P2-4 (Pass 6B-1): Exact collinear h=(a, b), delta=2^k * h (incl. (1,49), 2^900) stays h."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # Explicit exact Pass 6B-1 witness check
    h_w = torch.tensor([[1.0, 49.0]], dtype=torch.float64)
    d_w = torch.ldexp(h_w, torch.tensor(900, dtype=torch.int32))
    out_w = bridge._apply_phase_norm_preservation(h_w, d_w)
    assert bool(torch.isfinite(out_w).all().item())
    assert float((out_w - h_w).abs().max().item()) == 0.0

    # Universal collinearity property across arbitrary integer ratios (a, b) & 2^[-900..950]!
    h = torch.tensor([[float(a), float(b)]], dtype=torch.float64)
    d = torch.ldexp(h, torch.tensor(pow2_shift, dtype=torch.int32))
    out = bridge._apply_phase_norm_preservation(h, d)
    assert bool(torch.isfinite(out).all().item())
    assert float((out - h).abs().max().item()) == 0.0


# ===========================================================================
# 14. Astra Max Pass 7B-5FAM Surgical Regressions + Hypothesis Properties
# ===========================================================================


@settings(derandomize=True, max_examples=15, deadline=None, database=None)
@given(
    mid_len=st.integers(min_value=1, max_value=3),
    tail_len=st.integers(min_value=1, max_value=3),
)
def test_prop_pass7b_2b_p0_2_non_adjacent_multi_asset_axes_rejected(
    mid_len: int,
    tail_len: int,
) -> None:
    """2B-P0-2 (Pass 7B): Non-adjacent multi-N axes [2, M, 2, K] on B=N=2, T=1 fail closed."""

    class _SepAxisBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: torch.Tensor, *, edge_t: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + edge_t.mean()}

    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        _SepAxisBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    # B=2, T=1, N=2 panel with unequal clocks so general prefix path AND panel-slice path fire
    x_4d = torch.ones((2, 1, 2, 8), dtype=torch.float32)
    dec = torch.tensor(
        [[[TS_2020_COVID_NS, TS_2020_COVID_NS + 10]], [[TS_2020_COVID_NS, TS_2020_COVID_NS + 10]]],
        dtype=torch.int64,
    )
    typed = w.era_adapter.ingest(
        features=x_4d,
        asset_uid=torch.tensor([701, 702], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=dec,
        public_avail_ts_ns=dec,
    )
    # Exact Pass 7B witness: [2, 1, 2, 1] + arbitrary separated [2, mid_len, 2, tail_len]
    edge_sep = torch.zeros((2, mid_len, 2, tail_len), dtype=torch.float32)
    edge_sep[0, 0, 1, 0] = 3.0
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(x_4d, typed_batch=typed, backbone_kwargs={"edge_t": edge_sep})

    # Also verify same_layout_bt multi-market panel path rejects [2, 1, 2, 1]
    typed_mm = w.era_adapter.ingest(
        features=x_4d,
        asset_uid=torch.tensor([701, 702], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(x_4d, typed_batch=typed_mm, backbone_kwargs={"edge_t": edge_sep})


def test_pass7b_p0_13_rank5_tensor_and_complex_equality_rejected() -> None:
    """P0-13 (Pass 7B): Rank-5 backbone_input & complex _tensors_equal_exact fail closed."""
    from mars_titan.v15.families.adapter_registry import _tensors_equal_exact

    # Complex vs real/int MUST return False (never drop imaginary part or truncate!)
    c64 = torch.tensor([1.75 + 2.0j], dtype=torch.complex64)
    assert not _tensors_equal_exact(c64, torch.tensor([1], dtype=torch.int64))
    assert not _tensors_equal_exact(c64, torch.tensor([1.75], dtype=torch.float32))
    assert not _tensors_equal_exact(
        torch.tensor([1.0 + 0.0j], dtype=torch.complex64),
        torch.tensor([1.0], dtype=torch.float32),
    )
    assert _tensors_equal_exact(
        torch.tensor([1.5 + 2.5j], dtype=torch.complex64),
        torch.tensor([1.5 + 2.5j], dtype=torch.complex128),
    )

    class _Rank5BB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x.reshape(x.shape[0], self.hidden_dim)}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _Rank5BB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    zeros_2d = torch.zeros((2, 8), dtype=torch.float32)
    typed = w.era_adapter.ingest(
        features=zeros_2d,
        asset_uid=torch.tensor([711, 712], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    ones_5d = torch.ones((2, 1, 1, 1, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*unsupported rank 5"):
        w(ones_5d, typed_batch=typed)


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(unsigned_dtype=st.sampled_from([torch.uint8, torch.uint16, torch.uint32, torch.uint64]))
def test_prop_pass7b_new_p0_3_loss_rejects_uint64_mode_a_pre1926_and_retrograde_label(
    unsigned_dtype: torch.dtype,
) -> None:
    """New P0-3 (Pass 7B): Loss/masking rejects unsigned, Mode A >=2024, pre-1926, & retrograde."""
    from dataclasses import replace as dc_replace

    from mars_titan.v15.families.dataset_era_adapter import EARLIEST_VALID_TS_NS

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    x = torch.zeros((1, 1, 2, 8), dtype=torch.float32)
    base_batch = adapter.ingest(
        features=x,
        asset_uid=torch.tensor([721, 722], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        label_avail_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
    )
    out = head(x)
    y = torch.zeros((1, 1, 2, 10), dtype=torch.float32)

    # 1. Unsigned uint* label_avail_ts_ns (incl. uint64(2^64-1)) fails closed BEFORE int64 cast!
    max_u = int(torch.iinfo(unsigned_dtype).max)
    bad_u_batch = dc_replace(
        base_batch,
        label_avail_ts_ns=torch.full((1, 1, 2, 10), max_u, dtype=unsigned_dtype),
    )
    with pytest.raises(TypeError, match="signed integer dtype"):
        compute_unified_horizon_loss(out, target_simple=y, typed_batch=bad_u_batch)

    # 2. Post-2024 label_avail_ts_ns in MODE_A_PRE2024 fails closed!
    bad_2024_batch = dc_replace(
        base_batch,
        label_avail_ts_ns=torch.full((1, 1, 2, 10), SEAL_CUTOFF_TS_NS, dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        compute_unified_horizon_loss(out, target_simple=y, typed_batch=bad_2024_batch)

    # 3. Illegal non-INT64_MIN pre-1926 label_avail_ts_ns fails closed!
    bad_pre_batch = dc_replace(
        base_batch,
        label_avail_ts_ns=torch.full((1, 1, 2, 10), EARLIEST_VALID_TS_NS - 1, dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="INVALID LABEL MATURITY TIMESTAMP"):
        compute_unified_horizon_loss(out, target_simple=y, typed_batch=bad_pre_batch)

    # 4. Retrograde label_avail_ts_ns < decision_ts_ns fails closed!
    bad_retro_batch = dc_replace(
        base_batch,
        label_avail_ts_ns=torch.full((1, 1, 2, 10), TS_2020_COVID_NS - 1, dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="LABEL CAUSALITY VIOLATION"):
        compute_unified_horizon_loss(out, target_simple=y, typed_batch=bad_retro_batch)


def test_pass7b_new_p0_4_active_int64_min_public_avail_rejected() -> None:
    """New P0-4 (Pass 7B): Active public_avail_ts_ns == INT64_MIN or pre-1926 fails closed."""
    from dataclasses import replace as dc_replace

    from mars_titan.v15.families.dataset_era_adapter import EARLIEST_VALID_TS_NS, INT64_MIN

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    feat = torch.zeros((2, 4), dtype=torch.float32)
    uids = torch.tensor([731, 732], dtype=torch.int64)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
        dtype=torch.int64,
    )
    dec = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)

    for bad_pub_val in (INT64_MIN, EARLIEST_VALID_TS_NS - 1):
        with pytest.raises(ValueError, match="INVALID PUBLIC AVAILABILITY TIMESTAMP"):
            adapter.ingest(
                features=feat,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                decision_ts_ns=dec,
                public_avail_ts_ns=torch.tensor(
                    [[TS_2020_COVID_NS, bad_pub_val]], dtype=torch.int64
                ),
            )

    # Also verify prebuilt TypedEraBatch fails closed inside validate_batch!
    clean_batch = adapter.ingest(
        features=feat,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
        public_avail_ts_ns=dec,
    )
    poisoned = dc_replace(
        clean_batch,
        public_avail_ts_ns=torch.tensor([[[TS_2020_COVID_NS, INT64_MIN]]], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="INVALID PUBLIC AVAILABILITY TIMESTAMP"):
        adapter.validate_batch(poisoned)


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(
    c_shock=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass7b_new_p0_5_effective_hidden_avail_blocks_transitive_cs_ssa_leak(
    c_shock: float,
) -> None:
    """New P0-5 (Pass 7B): A(dec=0,pub=0) NEVER sees C(dec=10,pub=10) via B(dec=10,pub=0) CS-SSA."""

    class _MeanMixBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            # Mixes all eligible peers passed into this causal slice!
            return {"final_hidden": x + 0.5 * x.mean(dim=-2, keepdim=True)}

    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        _MeanMixBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=3,
        cs_k_lead=1,
        adapter_init_seed=75005,
        enabled=True,
    )
    _activate_nonzero_w_out(w, scale=0.25)

    t0 = TS_2020_COVID_NS
    dec = torch.tensor([[[t0, t0 + 10, t0 + 10]]], dtype=torch.int64)
    pub = torch.tensor([[[t0, t0, t0 + 10]]], dtype=torch.int64)
    uids = torch.tensor([741, 742, 743], dtype=torch.int64)
    mkts = torch.full((3,), int(MarketId.US), dtype=torch.int64)
    insts = torch.full((3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)

    x_a = torch.tensor(
        [
            [
                [
                    [1.0, 0.5, -0.3, 0.2, 0.1, -0.4, 0.8, -0.2],
                    [0.2, -0.7, 0.4, 0.9, -0.5, 0.3, -0.1, 0.6],
                    [0.3, 0.1, 0.2, -0.3, 0.4, -0.2, 0.5, 0.1],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    x_b = x_a.clone()
    x_b[0, 0, 2, :] += float(c_shock)

    with torch.no_grad():
        out_a = w(
            x_a,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            public_avail_ts_ns=pub,
        )
        out_b = w(
            x_b,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            public_avail_ts_ns=pub,
        )

    # Asset A (dec=0, pub=0) MUST have literal 0.000e+00 drift in BOTH base AND CS-SSA hidden!
    assert (
        float((out_a["v15_base_hidden"][0, 0, 0] - out_b["v15_base_hidden"][0, 0, 0]).abs().max())
        == 0.0
    )
    assert float((out_a["v15_hidden"][0, 0, 0] - out_b["v15_hidden"][0, 0, 0]).abs().max()) == 0.0
    # Non-vacuity: for nonzero shocks, B (dec=10) DOES legitimately see C (pub=10)!
    if abs(c_shock) > 1.0:
        assert (
            float(
                (out_a["v15_base_hidden"][0, 0, 1] - out_b["v15_base_hidden"][0, 0, 1]).abs().max()
            )
            > 0.0
        )


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(delta_ns=st.integers(min_value=1, max_value=30 * DAY_NS))
def test_prop_pass7b_new_p0_6_reversed_temporal_panel_rejected(delta_ns: int) -> None:
    """New P0-6 (Pass 7B): Non-monotonic reversed decision_ts_ns along T fails closed."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    feat = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
    uids = torch.tensor([751, 752], dtype=torch.int64)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
        dtype=torch.int64,
    )
    dec_rev = torch.tensor([TS_2020_COVID_NS + delta_ns, TS_2020_COVID_NS], dtype=torch.int64)
    with pytest.raises(ValueError, match="TEMPORAL ORDER VIOLATION"):
        adapter.ingest(
            features=feat,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec_rev,
        )


def test_pass7b_4b_p1_4_and_new_p1_2_mac_2d_1xN_clock_and_all_padding_shape() -> None:
    """4B-P1-4 & New P1-2 (Pass 7B): MAC (2,1,16)+(1,2) dec clock & all-padding MAC -> (2,16)."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=71412,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    # 4B-P1-4: unambiguous (2, 1, 16) MAC segment with 2D (1, 2) decision_ts_ns
    seg_2x1 = torch.randn((2, 1, 16), generator=torch.Generator().manual_seed(71413))
    dec_1x2 = torch.tensor([[TS_2020_COVID_NS, TS_2020_COVID_NS + 10]], dtype=torch.int64)
    out = w(
        seg_2x1,
        mac.initial_state(2, differentiable=True),
        asset_uid=torch.tensor([761, 762], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            dtype=torch.int64,
        ),
        decision_ts_ns=dec_1x2,
        backbone_kwargs={"differentiable": True},
    )
    assert out["v15_hidden"].shape == (2, 16)
    assert isinstance(out["backbone_state"], MACState)

    # New P1-2: all-padding MAC (2, 2, 16) returns (2, 16), NEVER (1, 2, 16)!
    seg_2x2 = torch.zeros((2, 2, 16), dtype=torch.float32)
    out_pad = w(
        seg_2x2,
        mac.initial_state(2, differentiable=True),
        asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    assert out_pad["v15_base_hidden"].shape == (2, 16)
    assert out_pad["v15_hidden"].shape == (2, 16)
    assert float(out_pad["v15_hidden"].abs().max().item()) == 0.0


def test_pass7b_new_p1_3_p1_4_p2_2_era_honesty_bool_mask_and_reason_range() -> None:
    """New P1-3/P1-4/P2-2 (Pass 7B): CRSP intraday honesty, bool mask, absent_reason 65536."""
    from dataclasses import replace as dc_replace

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    feat = torch.zeros((1, 1, 2, 4), dtype=torch.float32)
    uids = torch.tensor([771, 772], dtype=torch.int64)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.CRSP_PORTFOLIO_1926)],
        dtype=torch.int64,
    )
    dec = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)
    clean_batch = adapter.ingest(
        features=feat,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
    )

    # New P1-3: CRSP_PORTFOLIO_1926 CANNOT claim FRESH intraday even in modern 2020!
    dishonest_kf = clean_batch.presence_flags.clone()
    dishonest_kf[0, 0, 1, INTRADAY_STREAM_IDX] = FRESH_FLAG
    with pytest.raises(ValueError, match="ERA HONESTY VIOLATION"):
        adapter.ingest(
            features=feat,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            presence_flags=dishonest_kf,
        )
    with pytest.raises(ValueError, match="ERA HONESTY VIOLATION"):
        adapter.validate_batch(dc_replace(clean_batch, presence_flags=dishonest_kf))

    # New P1-4: Non-bool valid_mask (e.g. float 2.0) fails validate_batch & modulate_hidden!
    bad_mask_batch = dc_replace(clean_batch, valid_mask=torch.full((1, 1, 2), 2.0))
    with pytest.raises(TypeError, match="torch.bool"):
        adapter.validate_batch(bad_mask_batch)
    with torch.no_grad():
        adapter.w_out.weight.fill_(0.05)
        h_in = torch.zeros((1, 1, 2, 8), dtype=torch.float32)
        h_bool = adapter.modulate_hidden(h_in, clean_batch)
        assert bool(torch.isfinite(h_bool).all().item())
        with pytest.raises(TypeError, match="torch.bool"):
            adapter.modulate_hidden(h_in, bad_mask_batch)

    # New P2-2: absent_reason=65536 MUST be rejected BEFORE int16 cast wraps it to 0 (OK)!
    bad_reason = clean_batch.absent_reason.to(dtype=torch.int64).clone()
    bad_reason[0, 0, 0, 0] = 65536
    with pytest.raises(ValueError, match="INVALID ABSENT_REASON CODE"):
        adapter.ingest(
            features=feat,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            presence_flags=clean_batch.presence_flags,
            absent_reason=bad_reason,
        )
    with pytest.raises(ValueError, match="INVALID ABSENT_REASON CODE"):
        adapter.validate_batch(dc_replace(clean_batch, absent_reason=bad_reason))


def test_pass7b_new_p1_5_p1_6_bce_zero_logit_grad_and_config_threading() -> None:
    """New P1-5 & P1-6 (Pass 7B): Exact BCE grad at logit==0 AND expm1_log_clamp/vr_min/vr_max."""
    from mars_titan.v15.families.unified_horizon_head import fp64_safe_softplus

    # Verify fp64_safe_softplus has exact smooth derivative 0.5 at x == 0
    x0 = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    fp64_safe_softplus(x0).backward()
    assert x0.grad is not None and abs(float(x0.grad.item()) - 0.5) <= 1e-14

    # New P1-5: Exact analytical BCE derivative (0.5 - y) at ruin_logits == 0 & abstain_logits == 0
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    h = torch.zeros((1, 1, 1, 8), dtype=torch.float64)
    out = head(h)
    z_ruin = torch.zeros_like(out.ruin_logits, dtype=torch.float64, requires_grad=True)
    z_abst = torch.zeros_like(out.abstain_logits, dtype=torch.float64, requires_grad=True)
    from dataclasses import replace as dc_replace

    out_z = dc_replace(out, ruin_logits=z_ruin, abstain_logits=z_abst)
    y_surv = torch.zeros((1, 1, 1, 10), dtype=torch.float64)
    bd = compute_unified_horizon_loss(
        out_z,
        target_simple=y_surv,
        w_crps=0.0,
        w_pinball=0.0,
        w_telescoping=0.0,
        w_ruin_bce=1.0,
        w_ruin_recovery=0.0,
        w_abstain_cal=1.0,
    )
    bd.ruin_bce_loss.backward(retain_graph=True)
    assert z_ruin.grad is not None
    # Mean over 10 horizons with y_ruin == 0 -> exact d/d(logit) = (0.5 - 0) / 10 = +0.05!
    assert torch.allclose(z_ruin.grad, torch.full_like(z_ruin, 0.05), rtol=1e-14, atol=1e-14)
    bd.abstain_calibration_loss.backward()
    assert z_abst.grad is not None
    expected_abst_tgt = (
        (out_z.expected_simple_return.detach().to(torch.float64) - y_surv).abs() > 0.05
    ).to(torch.float64)
    expected_abst_grad = (0.5 - expected_abst_tgt) / 10.0
    assert torch.allclose(z_abst.grad, expected_abst_grad, rtol=1e-14, atol=1e-14)

    # New P1-6: Custom expm1_log_clamp, vr_min, vr_max thread cleanly into loss!
    cfg_tight = UnifiedHorizonHeadConfig(
        hidden_dim=8,
        n_horizons=10,
        expm1_log_clamp=0.25,
        vr_min=0.95,
        vr_max=1.05,
        log_return_bound=4.0,
        delta_scale=0.5,
    )
    cfg_wide = UnifiedHorizonHeadConfig(
        hidden_dim=8,
        n_horizons=10,
        expm1_log_clamp=10.0,
        vr_min=0.01,
        vr_max=100.0,
        log_return_bound=4.0,
        delta_scale=0.5,
    )
    h_tight = UnifiedHorizonHead(cfg_tight)
    h_wide = UnifiedHorizonHead(cfg_wide)
    h_wide.load_state_dict(h_tight.state_dict())
    x_hi = torch.randn((1, 1, 2, 8), generator=torch.Generator().manual_seed(71601)) * 5.0
    out_t = h_tight(x_hi)
    out_w = h_wide(x_hi)
    assert out_t.expm1_log_clamp == 0.25 and out_t.vr_min == 0.95 and out_t.vr_max == 1.05
    assert out_w.expm1_log_clamp == 10.0 and out_w.vr_min == 0.01 and out_w.vr_max == 100.0
    y_t = torch.full((1, 1, 2, 10), 0.1, dtype=torch.float32)
    loss_t = compute_unified_horizon_loss(out_t, target_simple=y_t)
    loss_w = compute_unified_horizon_loss(out_w, target_simple=y_t)
    assert float((loss_t.crps_mix_loss - loss_w.crps_mix_loss).abs().item()) > 1e-4
    assert float((loss_t.telescoping_loss - loss_w.telescoping_loss).abs().item()) > 1e-6


@settings(derandomize=True, max_examples=20, deadline=None, database=None)
@given(sub_exp=st.integers(min_value=-322, max_value=-308))
def test_prop_pass7b_p2_4_double_double_tangent_grad_and_subnormal_backward(
    sub_exp: int,
) -> None:
    """P2-4 (Pass 7B): 106-bit DD tangent (2^52±1), smooth grad at h==delta, & subnormal d/dh."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # 1. Exact 2^-52 relative tangent preserved: h=(1,1), delta=(2**52+1, 2**52-1) -> (sqrt(2), 0)
    h1 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    d1 = torch.tensor([[float(2**52 + 1), float(2**52 - 1)]], dtype=torch.float64)
    o1 = bridge._apply_phase_norm_preservation(h1, d1)
    assert torch.allclose(
        o1, torch.tensor([[math.sqrt(2.0), 0.0]], dtype=torch.float64), rtol=1e-14, atol=1e-14
    )

    # 2. Exact analytical tangent grad at h == delta == (1, 1): d(out[0])/d(delta) == (0.5, -0.5)
    d2 = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    o2 = bridge._apply_phase_norm_preservation(h1, d2)
    o2[0, 0].backward()
    assert torch.equal(o2.detach(), h1)
    assert d2.grad is not None
    assert torch.allclose(
        d2.grad, torch.tensor([[0.5, -0.5]], dtype=torch.float64), rtol=1e-14, atol=1e-14
    )

    # 3. Exact collinear invariance across non-dyadic & dyadic ratios (1,49) & (3,9) * 2^900
    h3 = torch.tensor([[3.0, 9.0]], dtype=torch.float64)
    d3 = torch.ldexp(torch.tensor([[1.0, 3.0]], dtype=torch.float64), torch.tensor(900))
    o3 = bridge._apply_phase_norm_preservation(h3, d3)
    assert torch.equal(o3, h3)

    # 4. Subnormal backward: h=(10^sub_exp, 0), delta=(0, 0) -> finite d(out[0])/dh == (1.0, 0.0)!
    h_sub = torch.tensor([[10.0**sub_exp, 0.0]], dtype=torch.float64, requires_grad=True)
    d_zero = torch.zeros_like(h_sub)
    o_sub = bridge._apply_phase_norm_preservation(h_sub, d_zero)
    o_sub[0, 0].backward()
    assert torch.equal(o_sub.detach(), h_sub.detach())
    assert h_sub.grad is not None
    assert bool(torch.isfinite(h_sub.grad).all().item())
    assert torch.allclose(
        h_sub.grad, torch.tensor([[1.0, 0.0]], dtype=torch.float64), rtol=1e-14, atol=1e-14
    )


# ===========================================================================
# 15. Astra Max Pass 8B-5FAM Complete 18-Finding Regression + Property Suite
# ===========================================================================


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(
    future_bias=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
)
def test_prop_pass8b_p0_1_temporal_bias_without_n_axis_prefix_sliced(future_bias: float) -> None:
    """P0-1 (Pass 8B): (1, 2, 1, 1) temporal bias on B=1,T=2,N=3 slices step 0 (0.000e+00 leak)."""

    class _TemporalBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: torch.Tensor, *, t_bias: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + t_bias}

    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        _TemporalBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    x = torch.zeros((1, 2, 3, 4), dtype=torch.float32)
    uids = torch.tensor([[[801, 802, PADDING_ASSET_UID], [801, 802, 803]]], dtype=torch.int64)
    mkts = torch.full((1, 2, 3), int(MarketId.US), dtype=torch.int64)
    insts = torch.full((1, 2, 3), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec = torch.tensor([TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS], dtype=torch.int64)
    bias_0 = torch.tensor([[[[0.0]], [[0.0]]]], dtype=torch.float32)
    bias_f = torch.tensor([[[[0.0]], [[float(future_bias)]]]], dtype=torch.float32)

    with torch.no_grad():
        out_0 = w(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            backbone_kwargs={"t_bias": bias_0},
        )
        out_f = w(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            backbone_kwargs={"t_bias": bias_f},
        )
    # Step-0 early assets MUST be literal 0.0 (zero future bias bleed!)
    assert float(out_f["v15_base_hidden"][0, 0, :2].abs().max().item()) == 0.0
    assert (
        float((out_0["v15_hidden"][0, 0, :2] - out_f["v15_hidden"][0, 0, :2]).abs().max().item())
        == 0.0
    )
    # Step-1 active assets legitimately receive step-1 bias!
    assert torch.allclose(
        out_f["v15_base_hidden"][0, 1],
        torch.full((3, 4), float(future_bias), dtype=torch.float32),
        atol=1e-5,
    )


def test_pass8b_p0_2_fractional_fm8_ids_rejected_fail_closed() -> None:
    """P0-2 (Pass 8B): Fractional float fm8_partition_id [17.25, 17.75] fails closed."""
    from dataclasses import replace as dc_replace

    bb = build_reference_backbone("F2", feature_dim=4, hidden_dim=8, seed=80021)
    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    x = torch.zeros((1, 1, 2, 4), dtype=torch.float32)
    dec = torch.tensor([[[TS_2020_COVID_NS, TS_2020_COVID_NS + 10]]], dtype=torch.int64)
    clean = w.era_adapter.ingest(
        features=x,
        asset_uid=torch.tensor([811, 812], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=dec,
        public_avail_ts_ns=dec,
    )
    poisoned = dc_replace(
        clean,
        fm8_partition_id=torch.tensor([[[17.25, 17.75]]], dtype=torch.float32),
    )
    with pytest.raises(TypeError, match="signed integer dtype"):
        w.era_adapter.validate_batch(poisoned)
    with pytest.raises(TypeError, match="signed integer dtype"):
        w(x, typed_batch=poisoned)


def test_pass8b_p0_3_loss_mode_a_seal_checks_public_avail_with_and_without_labels() -> None:
    """P0-3 (Pass 8B): Public loss Mode A seal rejects >=2024 public_avail with & without labels."""
    from dataclasses import replace as dc_replace

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    x = torch.zeros((1, 1, 2, 8), dtype=torch.float32)
    out = head(x)
    y = torch.zeros((1, 1, 2, 10), dtype=torch.float32)

    for with_lbl in (True, False):
        base = adapter.ingest(
            features=x,
            asset_uid=torch.tensor([821, 822], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            label_avail_ts_ns=(
                torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64) if with_lbl else None
            ),
        )
        poisoned_pub = dc_replace(
            base,
            public_avail_ts_ns=torch.full((1, 1, 2), SEAL_CUTOFF_TS_NS, dtype=torch.int64),
        )
        with pytest.raises(ValueError, match="CAUSAL LOOKAHEAD VIOLATION|MODE_A_PRE2024 SEAL"):
            compute_unified_horizon_loss(out, target_simple=y, typed_batch=poisoned_pub)


def test_pass8b_p0_4_standalone_dual_ssa_rejects_active_int64_min_public_avail() -> None:
    """P0-4 (Pass 8B): Standalone DualSSABridge rejects active INT64_MIN public_avail_ts_ns."""
    from mars_titan.v15.families.dataset_era_adapter import INT64_MIN

    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            n_heads=2,
            n_kv_heads=2,
            cs_n_landmarks=4,
            cs_k_peer=2,
            cs_k_lead=1,
            enabled=True,
        )
    )
    h = torch.randn((1, 1, 2, 8), generator=torch.Generator().manual_seed(80041))
    with pytest.raises(ValueError, match="INVALID PUBLIC AVAILABILITY TIMESTAMP"):
        bridge(
            h,
            asset_uid=torch.tensor([831, 832], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor(
                [[[TS_2020_COVID_NS, TS_2020_COVID_NS]]], dtype=torch.int64
            ),
            public_avail_ts_ns=torch.tensor([[[TS_2020_COVID_NS, INT64_MIN]]], dtype=torch.int64),
        )


def test_pass8b_p0_5_tuple_list_backbone_input_with_prebuilt_batch_rejected() -> None:
    """P0-5 (Pass 8B): Tuple/list backbone_input alongside prebuilt typed_batch fails closed."""

    class _TupleBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
            return {"final_hidden": x[0]}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _TupleBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    zeros = torch.zeros((2, 8), dtype=torch.float32)
    ones = torch.ones((2, 8), dtype=torch.float32)
    typed = w.era_adapter.ingest(
        features=zeros,
        asset_uid=torch.tensor([841, 842], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    for bad_in in ((ones,), [ones]):
        with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH.*unsupported backbone_input"):
            w(bad_in, typed_batch=typed)


def test_pass8b_p1_1_singleton_mac_scalar_uid_loss_rank_matches() -> None:
    """P1-1 (Pass 8B): Singleton (1,1,16) MAC + scalar UID + (1,1) dec keeps (1,D)/(1,H) rank."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=16, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=81010,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=2,
        enabled=True,
    )
    seg = torch.randn((1, 1, 16), generator=torch.Generator().manual_seed(81011))
    out = w(
        seg,
        mac.initial_state(1, differentiable=True),
        asset_uid=torch.tensor(851, dtype=torch.int64),
        market_id=torch.tensor(int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.tensor(int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([[TS_2020_COVID_NS]], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    assert out["v15_hidden"].shape == (1, 16)
    assert out["v15_batch"].original_ndim == 2
    y = torch.zeros((1, NUM_CANONICAL_HORIZONS), dtype=torch.float32)
    bd = compute_unified_horizon_loss(
        out["v15_horizon"], target_simple=y, typed_batch=out["v15_batch"]
    )
    assert torch.isfinite(bd.total_loss)


def test_pass8b_p1_2_short_stream_count_disables_intraday_targets() -> None:
    """P1-2 (Pass 8B): num_modality_streams=2 disables ALL intraday targets on 10 & 12 slots."""
    from mars_titan.v15.families.unified_horizon_head import (
        INTRADAY_12_SUBBRANCH,
        INTRADAY_TELESCOPING_BRANCH,
        NUM_CANONICAL_12_HORIZONS,
        derive_horizon_validity_mask_from_batch,
    )

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            num_modality_streams=2,
            enabled=True,
        )
    )
    batch = adapter.ingest(
        features=torch.zeros((1, 1, 2, 4), dtype=torch.float32),
        asset_uid=torch.tensor([861, 862], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.CRSP_PORTFOLIO_1926)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    mask10 = derive_horizon_validity_mask_from_batch(batch, n_horizons=NUM_CANONICAL_HORIZONS)
    mask12 = derive_horizon_validity_mask_from_batch(batch, n_horizons=NUM_CANONICAL_12_HORIZONS)
    for idx in INTRADAY_TELESCOPING_BRANCH:
        assert not bool(mask10[..., idx].any().item())
    for idx in INTRADAY_12_SUBBRANCH:
        assert not bool(mask12[..., idx].any().item())


def test_pass8b_p1_3_factory_forwards_expm1_vr_limits() -> None:
    """P1-3 (Pass 8B): create_v15_family_adapter forwards expm1_log_clamp, vr_min, vr_max."""
    bb = build_reference_backbone("F2", feature_dim=4, hidden_dim=8, seed=81030)
    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        expm1_log_clamp=0.5,
        vr_min=0.9,
        vr_max=1.1,
        enabled=True,
    )
    assert w.horizon_head.config.expm1_log_clamp == 0.5
    assert w.horizon_head.config.vr_min == 0.9
    assert w.horizon_head.config.vr_max == 1.1
    sem = w.semantic_config_dict()
    assert sem["expm1_log_clamp"] == 0.5 and sem["vr_min"] == 0.9 and sem["vr_max"] == 1.1
    x = torch.randn((2, 4), generator=torch.Generator().manual_seed(81031))
    out = w(
        x,
        asset_uid=torch.tensor([871, 872], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    h_out = out["v15_horizon"]
    assert h_out.expm1_log_clamp == 0.5 and h_out.vr_min == 0.9 and h_out.vr_max == 1.1


def test_pass8b_p1_4_p1_5_partitioned_mac_n_eq_d_and_sequential_state_reuse() -> None:
    """P1-4 & P1-5 (Pass 8B): Multi-market MAC N=D=4 slices (4,4,4) state & reuses config_id."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=4, depth=1, max_batch=4, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=81045,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(81046)
    seg1 = torch.randn((4, 2, 4), generator=g)
    seg2 = torch.randn((4, 2, 4), generator=g)
    uids = torch.tensor([881, 882, 883, 884], dtype=torch.int64)
    mkts = torch.tensor(
        [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
        dtype=torch.int64,
    )
    insts = torch.tensor(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.SINGLE_STOCK_CN),
        ],
        dtype=torch.int64,
    )
    dec1 = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)
    dec2 = torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64)

    st0 = mac.initial_state(4, differentiable=True)
    out1 = w(
        seg1,
        st0,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec1,
        backbone_kwargs={"differentiable": True},
    )
    st1 = out1["backbone_state"]
    assert isinstance(st1, MACState)
    assert isinstance(st1.config_id, str)
    assert out1["v15_hidden"].shape == (4, 4)

    # 2nd sequential call reusing st1 MUST succeed cleanly!
    out2 = w(
        seg2,
        st1,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec2,
        backbone_kwargs={"differentiable": True},
    )
    assert isinstance(out2["backbone_state"], MACState)
    assert isinstance(out2["backbone_state"].config_id, str)
    assert out2["v15_hidden"].shape == (4, 4)


def test_pass8b_p1_6_cross_market_column_swap_accepted_under_realign() -> None:
    """P1-6 (Pass 8B): Swapping US (10->15) and CN (0->5) columns at t=1 passes under realign."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enforce_invariant_columns=False,
            enabled=True,
        )
    )
    t0 = TS_2020_COVID_NS
    feat = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
    # t=0: col0=US(10), col1=CN(0); t=1: col0=CN(5), col1=US(15) — both tracks & partitions advance!
    uids = torch.tensor([[[901, 902], [902, 901]]], dtype=torch.int64)
    mkts = torch.tensor(
        [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.CN), int(MarketId.US)]]],
        dtype=torch.int64,
    )
    insts = torch.tensor(
        [
            [
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            ]
        ],
        dtype=torch.int64,
    )
    dec = torch.tensor([[[t0 + 10, t0], [t0 + 5, t0 + 15]]], dtype=torch.int64)
    batch = adapter.ingest(
        features=feat,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
    )
    assert batch.shape_btn == (1, 2, 2)


def test_pass8b_p1_7_p1_8_direct_loss_padding_uid_and_near_ruin_mask_log() -> None:
    """P1-7 & P1-8 (Pass 8B): Padding asset_uid=-1 fails & near-ruin excluded from log loss."""
    from dataclasses import replace as dc_replace

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10, eps_ruin=1e-4))
    x = torch.zeros((1, 1, 1, 8), dtype=torch.float32)
    out = head(x)

    # P1-7: Prebuilt row with asset_uid=-1 and valid_mask=True MUST fail closed!
    pad_batch = adapter.ingest(
        features=x,
        asset_uid=torch.tensor([PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    poisoned_pad = dc_replace(pad_batch, valid_mask=torch.ones((1, 1, 1), dtype=torch.bool))
    with pytest.raises(ValueError, match="valid_mask inconsistent with asset_uid"):
        compute_unified_horizon_loss(
            out, target_simple=torch.zeros((1, 1, 1, 10)), typed_batch=poisoned_pad
        )

    # P1-8: target_simple=-0.99995, eps_ruin=1e-4, is_ruin_terminal=False, mask_log=True ->
    # wealth 5e-5 <= 1e-4 MUST be excluded from pinball/telescoping and supervised as ruin!
    y_near_ruin = torch.full((1, 1, 1, 10), -0.99995, dtype=torch.float64)
    bd = compute_unified_horizon_loss(
        out,
        target_simple=y_near_ruin,
        is_ruin_terminal=torch.zeros((1, 1, 1, 10), dtype=torch.bool),
        mask_log=torch.ones((1, 1, 1, 10), dtype=torch.bool),
    )
    assert float(bd.pinball_loss.item()) == 0.0
    assert float(bd.telescoping_loss.item()) == 0.0
    assert float(bd.ruin_bce_loss.item()) > 0.0


def test_pass8b_p1_9_p1_10_padded_nans_nonfinite_false_and_mode_b_nan_label_clock() -> None:
    """P1-9/P1-10 (Pass 8B): Padded NaNs pass (nonfinite=False); Mode B NaN clock rejected."""
    from dataclasses import replace as dc_replace

    bb = build_reference_backbone("F2", feature_dim=4, hidden_dim=8, seed=81090)
    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_B_LIVE_T0,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        reject_any_nonfinite=False,
        enabled=True,
    )
    # P1-9: NaN confined to padded column MUST pass forward cleanly (0 NaN in output)!
    x_pad_nan = torch.tensor([[1.0, 2.0, 3.0, 4.0], [float("nan")] * 4], dtype=torch.float32)
    out = w(
        x_pad_nan,
        asset_uid=torch.tensor([911, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    assert bool(torch.isfinite(out["v15_hidden"]).all().item())
    assert float(out["v15_hidden"][1].abs().max().item()) == 0.0

    # Active NaN STILL fails closed even when reject_any_nonfinite=False!
    x_act_nan = torch.tensor([[float("nan")] * 4, [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    with pytest.raises(ValueError, match="NON-FINITE ACTIVE FEATURE"):
        w(
            x_act_nan,
            asset_uid=torch.tensor([911, 912], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        )

    # P1-10: Mode B validate_batch() MUST reject float NaN label_avail_ts_ns & public_avail_ts_ns!
    clean_b = out["v15_batch"]
    bad_lbl_b = dc_replace(
        clean_b, label_avail_ts_ns=torch.full((1, 1, 2), float("nan"), dtype=torch.float64)
    )
    with pytest.raises(TypeError, match="signed integer dtype"):
        w.era_adapter.validate_batch(bad_lbl_b)
    bad_pub_b = dc_replace(
        clean_b, public_avail_ts_ns=torch.full((1, 1, 2), float("nan"), dtype=torch.float64)
    )
    with pytest.raises(TypeError, match="signed integer dtype"):
        w.era_adapter.validate_batch(bad_pub_b)


@settings(derandomize=True, max_examples=15, deadline=None, database=None)
@given(a_coeff=st.floats(min_value=1.0, max_value=1.5, allow_nan=False, allow_infinity=False))
def test_prop_pass8b_p2_1_dbl_max_tiny_ortho_and_large_residual_subtraction(
    a_coeff: float,
) -> None:
    """P2-1 (Pass 8B / P2-4): DBL_MAX tiny-ortho AND a<=1.5e308 residual subtraction stay finite."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    dbl_max = float(torch.finfo(torch.float64).max)

    # Witness A: h=(1e-300, 0), delta=(DBL_MAX, 1e-300) -> (7.07107e-301, 7.07107e-301)
    h_a = torch.tensor([[1e-300, 0.0]], dtype=torch.float64)
    d_a = torch.tensor([[dbl_max, 1e-300]], dtype=torch.float64)
    out_a = bridge._apply_phase_norm_preservation(h_a, d_a)
    exp_a = 1e-300 / math.sqrt(2.0)
    assert bool(torch.isfinite(out_a).all().item())
    assert abs(float(out_a[0, 0].item()) - exp_a) / exp_a <= 1e-14
    assert abs(float(out_a[0, 1].item()) - exp_a) / exp_a <= 1e-14

    # Witness B: a in [1.0..1.6]*1e308, h=a*(1,1,1,1), delta=a*(-1,1,1,1) -> exact finite coords!
    a = a_coeff * 1e308
    h_b = torch.tensor([[a, a, a, a]], dtype=torch.float64)
    d_b = torch.tensor([[-a, a, a, a]], dtype=torch.float64)
    out_b = bridge._apply_phase_norm_preservation(h_b, d_b)
    assert bool(torch.isfinite(out_b).all().item())
    # Exact analytical sphere retraction: (rh/rc)*(h + T) = (2/sqrt(7)) * a * (-0.5, 1.5, 1.5, 1.5)
    exp_b0 = (-1.0 / math.sqrt(7.0)) * a
    exp_b1 = (3.0 / math.sqrt(7.0)) * a
    assert abs(float(out_b[0, 0].item()) - exp_b0) / abs(exp_b0) <= 1e-14
    for j in (1, 2, 3):
        assert abs(float(out_b[0, j].item()) - exp_b1) / abs(exp_b1) <= 1e-14


def test_pass8b_p2_2_p2_3_inferred_flags_absent_reason_and_fp32_expm1_bound() -> None:
    """P2-2 & P2-3 (Pass 8B): absent_reason checked when flags inferred; expm1_log_clamp<=80."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    feat = torch.zeros((1, 1, 2, 4), dtype=torch.float32)
    uids = torch.tensor([921, 922], dtype=torch.int64)
    mkts = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    insts = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
        dtype=torch.int64,
    )
    dec = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)

    # P2-2: presence_flags=None + invalid absent_reason=65536 MUST fail closed!
    bad_r = torch.zeros((1, 1, 2, 8), dtype=torch.int64)
    bad_r[0, 0, 0, 0] = 65536
    with pytest.raises(ValueError, match="INVALID ABSENT_REASON CODE"):
        adapter.ingest(
            features=feat,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            decision_ts_ns=dec,
            presence_flags=None,
            absent_reason=bad_r,
        )
    # Valid caller-supplied DATA_MISSING with presence_flags=None is preserved while structural
    # ERA_ABSENT (stream 7 crypto_derivs on US stock) remains strictly enforced!
    base_clean = adapter.ingest(
        features=feat,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
    )
    valid_r = base_clean.absent_reason.to(dtype=torch.int64).clone()
    valid_r[0, 0, 0, 0] = int(LabelAbsentReason.DATA_MISSING)
    batch_r = adapter.ingest(
        features=feat,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        decision_ts_ns=dec,
        presence_flags=None,
        absent_reason=valid_r,
    )
    assert int(batch_r.absent_reason[0, 0, 0, 0].item()) == int(LabelAbsentReason.DATA_MISSING)

    # P2-3: expm1_log_clamp=100 overflows FP32 at init -> rejected fail-closed in config!
    with pytest.raises(ValueError, match="expm1_log_clamp.*exceeds FP32-safe bound"):
        UnifiedHorizonHeadConfig(hidden_dim=8, min_quantile_step=100.0, expm1_log_clamp=100.0)
    # Even at the upper safe bound (80.0), FP32 forecast remains strictly finite!
    head_max = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=8, min_quantile_step=10.0, expm1_log_clamp=80.0)
    )
    out_max = head_max(torch.zeros((1, 1, 2, 8), dtype=torch.float32))
    assert bool(torch.isfinite(out_max.expected_simple_return).all().item())


# ===========================================================================
# 16. Astra Max Pass 9B-5FAM Complete 18-Finding Regression + Property Suite
# ===========================================================================


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(
    future_bias=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass9b_p0_1_and_p0_2_3d_temporal_and_batch_only_bias_isolation(
    future_bias: float,
) -> None:
    """P0-1 & P0-2 (Pass 9B): 3D (2,1,1) T=N=2 bias & B=2 (2,1,1,1) US/CN batch bias isolated."""

    class _AddBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: torch.Tensor, *, bias: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + bias}

    w = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        _AddBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    # P0-1: B=1, T=N=2, only col 1 active at t=0, 3D bias (2,1,1) = [0, future_bias]
    x_1 = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
    uids_1 = torch.tensor([[[PADDING_ASSET_UID, 951], [952, 951]]], dtype=torch.int64)
    mkts_1 = torch.full((1, 2, 2), int(MarketId.US), dtype=torch.int64)
    insts_1 = torch.full((1, 2, 2), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec_1 = torch.tensor([TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS], dtype=torch.int64)
    b_3d = torch.tensor([[[0.0]], [[float(future_bias)]]], dtype=torch.float32)
    with torch.no_grad():
        out_1 = w(
            x_1,
            asset_uid=uids_1,
            market_id=mkts_1,
            instrument_type=insts_1,
            decision_ts_ns=dec_1,
            backbone_kwargs={"bias": b_3d},
        )
    assert float(out_1["v15_base_hidden"][0, 0, 1].abs().max().item()) == 0.0

    # P0-2: B=2, T=1, N=3 (batch 0 US, batch 1 CN), batch-only bias (2,1,1,1) = [future_bias, 0]
    x_2 = torch.zeros((2, 1, 3, 4), dtype=torch.float32)
    uids_2 = torch.tensor([[[961, 962, 963]], [[964, 965, 966]]], dtype=torch.int64)
    mkts_2 = torch.tensor([[[int(MarketId.US)] * 3], [[int(MarketId.CN)] * 3]], dtype=torch.int64)
    insts_2 = torch.tensor(
        [[[int(InstrumentType.SINGLE_STOCK_US)] * 3], [[int(InstrumentType.SINGLE_STOCK_CN)] * 3]],
        dtype=torch.int64,
    )
    dec_2 = torch.full((2, 1, 3), TS_2020_COVID_NS, dtype=torch.int64)
    b_batch = torch.tensor([[[[float(future_bias)]]], [[[0.0]]]], dtype=torch.float32)
    with torch.no_grad():
        out_2 = w(
            x_2,
            asset_uid=uids_2,
            market_id=mkts_2,
            instrument_type=insts_2,
            decision_ts_ns=dec_2,
            backbone_kwargs={"bias": b_batch},
        )
    # CN batch 1 MUST remain exact 0.0 (zero US batch 0 bleed!)
    assert float(out_2["v15_base_hidden"][1].abs().max().item()) == 0.0


def test_pass9b_p0_3_p0_4_p0_5_mapping_bypass_loss_window_and_unavail_ssa_residual() -> None:
    """P0-3/4/5 (Pass 9B): Unverified mapping rejected, direct loss dec floor/cutoff, CS-SSA 0."""
    from dataclasses import replace as dc_replace

    from mars_titan.v15.families.dataset_era_adapter import INT64_MIN
    from mars_titan.v15.families.unified_horizon_head import (
        derive_horizon_validity_mask_from_batch,
    )

    # P0-3: backbone_input={"signal": ones} + features=zeros + typed_batch=zeros MUST fail closed!
    class _SigBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {"final_hidden": x["signal"]}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _SigBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    zeros = torch.zeros((2, 8), dtype=torch.float32)
    ones = torch.ones((2, 8), dtype=torch.float32)
    typed = w.era_adapter.ingest(
        features=zeros,
        asset_uid=torch.tensor([971, 972], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w({"signal": ones}, features=zeros, typed_batch=typed)

    # P0-4: Direct loss enforces decision_ts_ns <= cutoff_ts_ns & decision_ts_ns >= 1926 (no labels)
    mask_pre_cut = derive_horizon_validity_mask_from_batch(
        typed, n_horizons=NUM_CANONICAL_HORIZONS, cutoff_ts_ns=TS_2020_COVID_NS - DAY_NS
    )
    assert not bool(mask_pre_cut.any().item())
    bad_dec_min = dc_replace(
        typed, decision_ts_ns=torch.full((1, 1, 2), INT64_MIN, dtype=torch.int64)
    )
    with pytest.raises(ValueError, match="precedes earliest valid era"):
        derive_horizon_validity_mask_from_batch(bad_dec_min, n_horizons=NUM_CANONICAL_HORIZONS)

    # P0-5: Standalone CS-only DualSSABridge with pub = dec + 1 ns MUST emit exact 0.0!
    cs_bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            n_heads=2,
            n_kv_heads=2,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=True,
            cs_n_landmarks=2,
            cs_k_peer=1,
            cs_k_lead=1,
            enabled=True,
        )
    )
    h_unavail = torch.full((1, 1, 1, 4), 2.0, dtype=torch.float32)
    out_u = cs_bridge(
        h_unavail,
        asset_uid=torch.tensor([973], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([[[TS_2020_COVID_NS]]], dtype=torch.int64),
        public_avail_ts_ns=torch.tensor([[[TS_2020_COVID_NS + 1]]], dtype=torch.int64),
    )
    assert float(out_u.abs().max().item()) == 0.0


def test_pass9b_p0_6_p1_1_p1_3_p2_5_mac_state_column_move_explicit_feat_all_pad_and_surprise() -> (
    None
):
    """P0-6/P1-1/P1-3/P2-5 (Pass 9B): MAC column move, explicit feat, all-pad state, surprise."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import MACState

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=8, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=90060,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(90061)
    seg1 = torch.randn((2, 1, 8), generator=g)
    seg2 = torch.randn((2, 1, 8), generator=g)

    # P0-6: Call 1 [US-A (101), pad (-1)] -> steps=[1,0]; Call 2 [CN-B (202), US-A (101)] -> [1,2]!
    surp_list: list[torch.Tensor] = []
    out1 = w(
        seg1,
        mac.initial_state(2, differentiable=True),
        asset_uid=torch.tensor([101, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True, "surprise": surp_list},
    )
    st1 = out1["backbone_state"]
    assert isinstance(st1, MACState)
    assert st1.memory.steps.tolist() == [1, 0]
    # P2-5: caller surprise list populated during partitioned MAC call!
    assert len(surp_list) == 1 and surp_list[0].shape == (2,)

    out2 = w(
        seg2,
        st1,
        asset_uid=torch.tensor([202, 101], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CN), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    st2 = out2["backbone_state"]
    assert isinstance(st2, MACState)
    # CN-B starts fresh (steps=1), US-A continues from its own memory (steps=2)!
    assert st2.memory.steps.tolist() == [1, 2]

    # P1-3: All-padding MAC call preserves continuation MACState!
    out_pad = w(
        torch.zeros((2, 1, 8)),
        st2,
        asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    assert out_pad["backbone_state"] is st2

    # P1-1a: Explicit features=seg on singleton (1, 1, 8) MAC w/ scalar UID preserves rank-2 loss!
    seg_s = torch.randn((1, 1, 8), generator=g)
    out_s = w(
        seg_s,
        mac.initial_state(1, differentiable=True),
        features=seg_s,
        asset_uid=torch.tensor(303, dtype=torch.int64),
        market_id=torch.tensor(int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.tensor(int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([[TS_2020_COVID_NS]], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    assert out_s["v15_batch"].original_ndim == 2
    bd_s = compute_unified_horizon_loss(
        out_s["v15_horizon"],
        target_simple=torch.zeros((1, NUM_CANONICAL_HORIZONS)),
        typed_batch=out_s["v15_batch"],
    )
    assert torch.isfinite(bd_s.total_loss)

    # P1-1b: Square N=S=2 native MAC with 2D (1, 2) decision clock succeeds cleanly!
    seg_sq = torch.randn((2, 2, 8), generator=g)
    out_sq = w(
        seg_sq,
        mac.initial_state(2, differentiable=True),
        asset_uid=torch.tensor([401, 402], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([[TS_2020_COVID_NS, TS_2020_COVID_NS + 5]], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    assert out_sq["v15_hidden"].shape == (2, 8)


def test_pass9b_p1_2_p1_3_p1_4_p1_5_p1_6_nonfinite_rank4_pad_f5_loss_and_direct_loss_guards() -> (
    None
):
    """P1-2/3/4/5/6 (Pass 9B): Both-sides padded NaN, rank-4 all-pad, F5 loss, label/pres guards."""
    from dataclasses import replace as dc_replace

    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.v15.families.unified_horizon_head import (
        derive_horizon_validity_mask_from_batch,
    )

    # P1-2 & P1-3: Prebuilt padded NaN passes raw equality; active secondary NaN fails; rank-4 pad
    class _MapBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {"final_hidden": d["features"]}

    w_nf = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _MapBB(),
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        reject_any_nonfinite=False,
        enabled=True,
    )
    x_raw = torch.tensor([[1.0] * 8, [float("nan")] * 8], dtype=torch.float32)
    b_clean = w_nf.era_adapter.ingest(
        features=x_raw,
        asset_uid=torch.tensor([981, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    # Prebuilt batch keeping padded NaN MUST pass equality against its own raw tensor!
    b_raw_nan = dc_replace(b_clean, features=x_raw.view(1, 1, 2, 8))
    out_ok = w_nf({"features": x_raw}, typed_batch=b_raw_nan)
    assert bool(torch.isfinite(out_ok["v15_hidden"]).all().item())
    # Secondary mapping tensor with active NaN MUST fail even when reject_any_nonfinite=False!
    bad_fund = torch.tensor([[float("nan")] * 4, [0.0] * 4], dtype=torch.float32)
    with pytest.raises(ValueError, match="NON-FINITE active values in backbone_input"):
        w_nf({"features": x_raw, "fundamentals": bad_fund}, typed_batch=b_clean)
    # P1-3: All-padding rank-4 Mapping preserves rank-4 hidden matching loss mask!
    x_4d_pad = torch.zeros((1, 2, 2, 8), dtype=torch.float32)
    out_4d_pad = w_nf(
        {"features": x_4d_pad},
        asset_uid=torch.full((1, 2, 2), PADDING_ASSET_UID, dtype=torch.int64),
        market_id=torch.full((1, 2, 2), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full(
            (1, 2, 2), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.tensor(
            [TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS], dtype=torch.int64
        ),
    )
    assert out_4d_pad["v15_hidden"].shape == (1, 2, 2, 8)
    bd_pad = compute_unified_horizon_loss(
        out_4d_pad["v15_horizon"],
        target_simple=torch.zeros((1, 2, 2, NUM_CANONICAL_HORIZONS)),
        typed_batch=out_4d_pad["v15_batch"],
    )
    assert torch.isfinite(bd_pad.total_loss)

    # P1-4: Partitioned real F5 output feeds compute_f5_composite_loss cleanly (no KeyError)!
    torch.manual_seed(91400)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    cfg = f5.config
    w_f5 = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        hidden_dim=16,
        n_heads=4,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(91401)
    prices = torch.randn((4, cfg.prices_dim), generator=g)
    out_f5 = w_f5(
        {"prices": prices},
        asset_uid=torch.tensor([991, 992, 993, 994], dtype=torch.int64),
        market_id=torch.tensor(
            [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    from mars_titan.v15.families import compute_fm8_isolated_f5_composite_loss

    assert "loop_outputs" not in out_f5  # multi-market omits cross-market pooled loop_outputs!
    assert "fm8_partition_outputs" in out_f5 and len(out_f5["fm8_partition_outputs"]) == 2
    assert "state" in out_f5 and isinstance(out_f5["state"], dict)
    n_h_f5 = int(out_f5["alpha"].shape[-1])
    f5_targets = {
        "returns": torch.randn((4, n_h_f5), generator=g) * 0.01,
        "vol": torch.full((4, n_h_f5), 0.02),
    }
    f5_loss = compute_fm8_isolated_f5_composite_loss(out_f5, f5_targets)
    assert torch.isfinite(f5_loss["total"])
    assert len(f5_loss["per_partition"]) == 2

    # P1-5 & P1-6: Direct loss rejects (1,1,1) broadcast label clock AND float NaN presence_flags!
    b2 = w_nf.era_adapter.ingest(
        features=torch.zeros((1, 1, 2, 8)),
        asset_uid=torch.tensor([982, 983], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="label_avail_ts_ns shape"):
        derive_horizon_validity_mask_from_batch(
            dc_replace(
                b2,
                label_avail_ts_ns=torch.full(
                    (1, 1, 1), TS_2020_COVID_NS + DAY_NS, dtype=torch.int64
                ),
            )
        )
    bad_pres = b2.presence_flags.to(dtype=torch.float32)
    bad_pres[0, 0, 0, INTRADAY_STREAM_IDX] = float("nan")
    with pytest.raises(TypeError, match="signed integer dtype"):
        derive_horizon_validity_mask_from_batch(dc_replace(b2, presence_flags=bad_pres))


def test_pass9b_p2_1_p2_2_p2_3_fp32_retraction_delta0_underflow_era_reason_and_softplus_bound() -> (
    None
):
    """P2-1/2/3 (Pass 9B): FP32 2.8e38 retraction, (1.4e308,1e-300) d=0, 1929 reason, softplus."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # P2-1a: a=float32(2.8e38), h=a(1,1,1,1), delta=a(-1,1,1,1) -> exact finite -1.05830e38!
    a32 = torch.tensor(2.8e38, dtype=torch.float32)
    h32 = torch.stack([a32, a32, a32, a32]).unsqueeze(0)
    d32 = torch.stack([-a32, a32, a32, a32]).unsqueeze(0)
    out32 = bridge._apply_phase_norm_preservation(h32, d32)
    assert out32.dtype == torch.float32 and bool(torch.isfinite(out32).all().item())
    exp0 = (-1.0 / math.sqrt(7.0)) * float(a32.item())
    assert abs(float(out32[0, 0].item()) - exp0) / abs(exp0) <= 1e-6

    # P2-1b: Single-Zero FP64 h=(1.4e308, 1e-300, 0, 0), delta=0 preserves 1e-300 bit-exact!
    h_mix = torch.tensor([[1.4e308, 1e-300, 0.0, 0.0]], dtype=torch.float64)
    out_mix = bridge._apply_phase_norm_preservation(h_mix, torch.zeros_like(h_mix))
    assert torch.equal(out_mix, h_mix)

    # P2-2: 1929 US row with inferred flags & caller-supplied all-OK absent_reason fails closed!
    adapter_1926 = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    with pytest.raises(ValueError, match="ERA HONESTY VIOLATION.*ERA_ABSENT"):
        adapter_1926.ingest(
            features=torch.zeros((1, 1, 1, 4)),
            asset_uid=torch.tensor([995], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
            decision_ts_ns=torch.tensor([TS_1929_CRASH_NS], dtype=torch.int64),
            presence_flags=None,
            absent_reason=torch.zeros((1, 1, 1, 8), dtype=torch.int64),
        )

    # P2-3: delta_scale=1e40, delta_softcap=1e-40 rejected by true softplus(cap) bound!
    with pytest.raises(ValueError, match="exceeds safe finite bound"):
        UnifiedHorizonHeadConfig(hidden_dim=8, delta_scale=1e40, delta_softcap=1e-40)


# =============================================================================
# 17. Pass 10B-5FAM Closure Tests (ALL 18 Findings + #1694 Hypothesis Properties)
# =============================================================================


def test_pass10b_p0_1_p0_2_fixed_layout_temporal_and_batch_bias_broadcast() -> None:
    """Pass 10B #1 & #2: Fixed-layout slicer handles (T,1,1) T==N and (B,1,1,1) B==N cleanly."""

    class _AddBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, x: torch.Tensor, bias: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            return {"final_hidden": x if bias is None else x + bias}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _AddBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )

    # #1: B=1, T=N=2, fixed [US, CN] columns, (2,1,1) bias [0, 7] -> step 0 MUST be [0, 0]!
    x_tn = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
    step_bias = torch.tensor([[[0.0]], [[7.0]]], dtype=torch.float32)
    out1 = w(
        x_tn,
        asset_uid=torch.tensor([[[101, 201], [101, 201]]], dtype=torch.int64),
        market_id=torch.tensor(
            [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.US), int(MarketId.CN)]]],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                [
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                ]
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor(
            [[[TS_2020_COVID_NS, TS_2020_COVID_NS], [TS_2020_COVID_NS + DAY_NS] * 2]],
            dtype=torch.int64,
        ),
        backbone_kwargs={"bias": step_bias},
    )
    h1 = out1["v15_base_hidden"]
    assert float(h1[0, 0].abs().max().item()) == 0.0
    assert float((h1[0, 1] - 7.0).abs().max().item()) == 0.0

    # #2: B=N=2, T=1, fixed [CN, US] in both batches, (2,1,1,1) bias [7, 0] -> [7,7] and [0,0]!
    x_bn = torch.zeros((2, 1, 2, 4), dtype=torch.float32)
    batch_bias = torch.tensor([[[[7.0]]], [[[0.0]]]], dtype=torch.float32)
    out2 = w(
        x_bn,
        asset_uid=torch.tensor([[[201, 101]], [[202, 102]]], dtype=torch.int64),
        market_id=torch.tensor(
            [[[int(MarketId.CN), int(MarketId.US)]], [[int(MarketId.CN), int(MarketId.US)]]],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                [[int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)]],
                [[int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)]],
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.full((2, 1, 2), TS_2020_COVID_NS, dtype=torch.int64),
        backbone_kwargs={"bias": batch_bias},
    )
    h2 = out2["v15_base_hidden"]
    assert float((h2[0] - 7.0).abs().max().item()) == 0.0
    assert float(h2[1].abs().max().item()) == 0.0


def test_pass10b_p0_3_p1_2_unauthorized_mapping_key_asset_ids_and_nested_nan() -> None:
    """Pass 10B #3 & #8: Unauthorized mapping keys, mismatched asset_ids, and nested active NaN."""

    class _SigBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: dict[str, object]) -> dict[str, torch.Tensor]:
            return {"final_hidden": x["features"]}  # type: ignore[return-value]

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _SigBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        reject_any_nonfinite=False,
        enabled=True,
    )
    zeros = torch.zeros((2, 8), dtype=torch.float32)
    ones = torch.ones((2, 8), dtype=torch.float32)
    typed = w.era_adapter.ingest(
        features=zeros,
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )

    # #3a: Unused matching `features` MUST NOT vouch for unauthorized `signal` key!
    with pytest.raises(ValueError, match="unauthorized Mapping key 'signal'"):
        w({"features": zeros, "signal": ones}, typed_batch=typed)

    # #3b: Mapping `asset_ids` disagreeing with authoritative `typed_batch.asset_uid` fails closed!
    with pytest.raises(ValueError, match="asset_ids.*disagrees"):
        w(
            {"features": zeros, "asset_ids": torch.tensor([999, 102], dtype=torch.int64)},
            typed_batch=typed,
        )

    # #8: Active NaN inside nested mapping `aux["fundamentals"]` raises NON-FINITE active values!
    bad_nested = torch.zeros((2, 4), dtype=torch.float32)
    bad_nested[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE active values.*aux.*fundamentals"):
        w({"features": zeros, "aux": {"fundamentals": bad_nested}}, typed_batch=typed)


def test_pass10b_p0_4_p0_6_mac_export_restore_and_backward_time_rejected() -> None:
    """Pass 10B #6 & Open P0-6: Exported/restored untracked MACState & backward clock rejected."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=8, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=10040,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(10041)
    seg = torch.randn((2, 1, 8), generator=g)

    out1 = w(
        seg,
        mac.initial_state(2, differentiable=True),
        asset_uid=torch.tensor([101, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    st1 = out1["backbone_state"]

    # #6 (upgraded Pass 12B P0-2 / P1-2): SHA-256 content-digest tracking recognizes exact
    # round-tripped export/restore from THIS wrapper and remaps entities safely (CN=202 gets fresh
    # initial_state, US=101 keeps its own state), while an UNTRACKED raw mac state OR tampered
    # restored state MUST FAIL CLOSED!
    restored = mac.restore_state(mac.export_state(st1))
    out_remapped = w(
        seg,
        restored,
        asset_uid=torch.tensor([202, 101], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CN), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    out_cn_fresh = w(
        seg[0:1],
        mac.initial_state(1, differentiable=True),
        asset_uid=torch.tensor([202], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CN)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_CN)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    assert (
        float(
            (out_remapped["v15_base_hidden"][0] - out_cn_fresh["v15_base_hidden"][0])
            .detach()
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    _, raw_untracked_st = mac(seg, mac.initial_state(2, differentiable=False))[:2]
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
        w(
            seg,
            raw_untracked_st,
            asset_uid=torch.tensor([202, 101], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.CN), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
            backbone_kwargs={"differentiable": False},
        )

    # Open P0-6: Reusing tracked US-A state from D+1 at earlier D MUST FAIL CLOSED!
    with pytest.raises(ValueError, match="MAC_STATE TEMPORAL CAUSALITY VIOLATION"):
        w(
            seg,
            st1,
            asset_uid=torch.tensor([101, PADDING_ASSET_UID], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            backbone_kwargs={"differentiable": True},
        )


def test_pass10b_p0_5_p1_5_p1_6_p1_7_p1_8_p2_2_causality_era_mode_crypto_ruin_bound() -> None:
    """Pass 10B P0-5, P1-5..8, P2-2: Strict causality, era/pair, mode, 2005 crypto, ruin, bound."""
    from dataclasses import replace as dc_replace

    adapter_a = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    adapter_b = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_B_LIVE_T0,
            hidden_dim=8,
            enabled=True,
        )
    )
    b_us = adapter_a.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )

    # Open P0-5: cutoff == decision_ts_ns masks ALL 10 slots; label_avail == decision raises!
    m_eq = derive_horizon_validity_mask_from_batch(
        b_us, n_horizons=NUM_CANONICAL_HORIZONS, cutoff_ts_ns=TS_2020_COVID_NS
    )
    assert not bool(m_eq.any().item())
    with pytest.raises(ValueError, match="LABEL CAUSALITY VIOLATION"):
        adapter_a.ingest(
            features=torch.zeros((1, 1, 1, 4)),
            asset_uid=torch.tensor([101], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            label_avail_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="LABEL CAUSALITY VIOLATION"):
        derive_horizon_validity_mask_from_batch(
            dc_replace(
                b_us, label_avail_ts_ns=torch.full((1, 1, 2), TS_2020_COVID_NS, dtype=torch.int64)
            )
        )

    # Open P1-5: Direct loss rejects dataset_2000 1999 US row AND illegal (US, SINGLE_STOCK_CN)!
    ts_1999 = 915_148_800_000_000_000  # 1999-01-01T00:00:00Z
    with pytest.raises(ValueError, match="dataset_2000 rejects pre-2000"):
        derive_horizon_validity_mask_from_batch(
            dc_replace(b_us, decision_ts_ns=torch.full((1, 1, 2), ts_1999, dtype=torch.int64))
        )
    with pytest.raises(ValueError, match="FM-8 ILLEGAL PAIR"):
        derive_horizon_validity_mask_from_batch(
            dc_replace(
                b_us,
                instrument_type=torch.full(
                    (1, 1, 2), int(InstrumentType.SINGLE_STOCK_CN), dtype=torch.int64
                ),
            )
        )

    # Open P1-6: Mode A-tagged post-2024 batch passed into MODE_B_LIVE_T0 adapter fails closed!
    ts_2025 = SEAL_CUTOFF_TS_NS + 365 * DAY_NS
    b_live = adapter_b.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([101], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([ts_2025], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="DATA MODE MISMATCH"):
        adapter_b.validate_batch(dc_replace(b_live, data_mode=DataMode.MODE_A_PRE2024))

    # Open P1-7: 2005 CRYPTO_SPOT marks stream 0 ERA_ABSENT & yields 0 supervised horizons!
    ts_2005 = 1_104_537_600_000_000_000  # 2005-01-01T00:00:00Z
    b_crypto_2005 = adapter_a.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([301], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CRYPTO)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.CRYPTO_SPOT)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([ts_2005], dtype=torch.int64),
    )
    assert int(b_crypto_2005.presence_flags[0, 0, 0, 0].item()) == ERA_ABSENT_FLAG
    m_c05 = derive_horizon_validity_mask_from_batch(b_crypto_2005)
    assert int(m_c05.sum().item()) == 0

    # Open P1-8: Float NaN is_ruin_terminal -> TypeError; (1, H) broadcast -> ValueError!
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8))
    out_h = head(torch.zeros((2, 8), dtype=torch.float32))
    y_zero = torch.zeros((2, NUM_CANONICAL_HORIZONS), dtype=torch.float32)
    with pytest.raises(TypeError, match="is_ruin_terminal must be a torch.bool Tensor"):
        compute_unified_horizon_loss(
            out_h,
            target_simple=y_zero,
            is_ruin_terminal=torch.full((2, NUM_CANONICAL_HORIZONS), float("nan")),
        )
    with pytest.raises(ValueError, match="is_ruin_terminal shape"):
        compute_unified_horizon_loss(
            out_h,
            target_simple=y_zero,
            is_ruin_terminal=torch.ones((1, NUM_CANONICAL_HORIZONS), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="mask_log shape"):
        compute_unified_horizon_loss(
            out_h,
            target_simple=y_zero,
            mask_log=torch.ones((1, NUM_CANONICAL_HORIZONS), dtype=torch.bool),
        )

    # Open P2-2: Subnormal log_return_bound=2^-1074 rejected at config construction!
    with pytest.raises(ValueError, match="log_return_bound.*too small"):
        UnifiedHorizonHeadConfig(hidden_dim=8, log_return_bound=2.0**-1074)


def test_pass10b_p0_7_p0_8_p1_1_p1_3_p1_4_f5_state_none_buf_singleton_allpad_unequal_f5() -> None:
    """Pass 10B P0-7/8 & P1-1/3/4: F5 state binding, None buf, singleton, all-pad, unequal F5."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
        compute_f5_composite_loss,
    )
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC

    # Open P0-8: Lazily initialized None buffer on US partition MUST NOT leak into CN partition!
    class _LazyNoneBufBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4
            self.register_buffer("running_mean", None)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            if self.running_mean is None:
                self.running_mean = x.detach().mean()
            return {"final_hidden": x + self.running_mean}

    w_lazy = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _LazyNoneBufBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    x_lazy = torch.zeros((1, 1, 2, 4), dtype=torch.float32)
    x_lazy[0, 0, 0] = 7.0  # US = 7, CN = 0
    out_lazy = w_lazy(
        x_lazy,
        asset_uid=torch.tensor([101, 201], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    assert float(out_lazy["v15_base_hidden"][0, 0, 1].abs().max().item()) == 0.0
    assert w_lazy.backbone.running_mean is None

    # #7: Prebuilt (1, 1, F) scalar-UID singleton MAC batch emits compatible loss mask rank!
    mac = TitansMAC(
        MACConfig(
            memory=MemoryConfig(dim=8, depth=1, max_batch=2, max_tokens=2),
            heads=2,
            persistent_tokens=1,
            max_segment=2,
            parameter_seed=10070,
        ),
        dtype=torch.float32,
    )
    w_mac = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    seg1 = torch.randn((1, 1, 8), generator=torch.Generator().manual_seed(10071))
    tb_sing = w_mac.era_adapter.ingest(
        features=seg1,
        asset_uid=torch.tensor([101], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    assert tb_sing.original_ndim == 3
    out_sing = w_mac(
        seg1,
        mac.initial_state(1, differentiable=True),
        features=seg1,
        typed_batch=tb_sing,
        backbone_kwargs={"differentiable": True},
    )
    assert out_sing["v15_batch"].original_ndim == 2
    loss_sing = compute_unified_horizon_loss(
        out_sing["v15_horizon"],
        target_simple=torch.zeros((1, NUM_CANONICAL_HORIZONS)),
        typed_batch=out_sing["v15_batch"],
    )
    assert torch.isfinite(loss_sing.total_loss)

    # #9: Rank-4 all-padding prebuilt batch + rank-2 raw tensor view keeps rank-4 output & loss!
    tb_pad4 = w_lazy.era_adapter.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    out_pad4 = w_lazy(torch.zeros((2, 4)), typed_batch=tb_pad4)
    assert out_pad4["v15_base_hidden"].shape == (1, 1, 2, 4)
    loss_pad4 = compute_unified_horizon_loss(
        out_pad4["v15_horizon"],
        target_simple=torch.zeros((1, 1, 2, NUM_CANONICAL_HORIZONS)),
        typed_batch=tb_pad4,
    )
    assert torch.isfinite(loss_pad4.total_loss)

    # Open P0-7 & #10: Real F5 state cross-market/temporal binding + unequal clocks composite loss!
    torch.manual_seed(10074)
    f5_bb = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    f5_pdim = f5_bb.config.prices_dim
    w_f5 = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5_bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(10075)
    us_p = {"prices": torch.randn((2, f5_pdim), generator=g)}
    cn_p = {"prices": torch.randn((2, f5_pdim), generator=g)}
    out_us1 = w_f5(
        us_p,
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
    )
    st_us = out_us1["state"]
    assert isinstance(st_us, dict)
    # Cross-market US -> CN state reuse MUST fail closed!
    with pytest.raises(ValueError, match="FM-8 CROSS-MARKET STATE REUSE VIOLATION"):
        w_f5(
            cn_p,
            asset_uid=torch.tensor([201, 202], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.CN), int(MarketId.CN)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_CN)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
            backbone_kwargs={"state": st_us},
        )
    # Backward-time US state reuse MUST fail closed!
    with pytest.raises(ValueError, match="STATE TEMPORAL CAUSALITY VIOLATION"):
        w_f5(
            us_p,
            asset_uid=torch.tensor([101, 102], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            backbone_kwargs={"state": st_us},
        )
    # Tampered / forged untracked non-empty dict MUST fail closed!
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL STATE DICT VIOLATION"):
        w_f5(
            us_p,
            asset_uid=torch.tensor([101, 102], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
            backbone_kwargs={"state": {**st_us, "forged_w": torch.ones((2,))}},
        )
    # Valid forward-time same-entity US continuation succeeds!
    out_us2 = w_f5(
        us_p,
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_us},
    )
    assert out_us2["v15_hidden"].shape == (2, 16)

    # #10: F5 unequal clocks (2 early, 2 late, pub == dec) retains loop_outputs["pred_return"]!
    f5_un = {"prices": torch.randn((4, f5_pdim), generator=g)}
    t_early = TS_2020_COVID_NS
    t_late = TS_2020_COVID_NS + 3600 * 1_000_000_000
    clocks = torch.tensor([[t_early, t_early, t_late, t_late]], dtype=torch.int64)
    out_un = w_f5(
        f5_un,
        asset_uid=torch.tensor([111, 112, 113, 114], dtype=torch.int64),
        market_id=torch.full((4,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=clocks,
        public_avail_ts_ns=clocks,
    )
    assert all("pred_return" in lo for lo in out_un["loop_outputs"])
    n_h_f5 = int(out_un["alpha"].shape[-1])
    loss_un = compute_f5_composite_loss(
        out_un,
        {
            "returns": torch.randn((4, n_h_f5), generator=g) * 0.01,
            "vol": torch.full((4, n_h_f5), 0.02),
        },
    )
    assert torch.isfinite(loss_un["total"])


def test_pass10b_p2_1_fp64_orthogonal_update_preserves_tiny_coordinate() -> None:
    """Pass 10B Open P2-1: h=(1.4e308,1e-300,0,0), delta=(0,0,1.4e308,0) keeps exact coord 1."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    h = torch.tensor([[1.4e308, 1e-300, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d = torch.tensor([[0.0, 0.0, 1.4e308, 0.0]], dtype=torch.float64)
    out = bridge._apply_phase_norm_preservation(h, d)
    assert bool(torch.isfinite(out).all().item())
    expected_1 = 1e-300 / math.sqrt(2.0)
    assert abs(float(out[0, 1].item()) - expected_1) / expected_1 <= 1e-12
    # Autograd gradient on tiny coord 1 must stay finite and match 1/sqrt(2)!
    out[0, 1].backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all().item())
    assert abs(float(h.grad[0, 1].item()) - (1.0 / math.sqrt(2.0))) <= 1e-12


@given(
    a_coeff=st.floats(min_value=1.0, max_value=1.4, allow_nan=False, allow_infinity=False),
    tiny_exp=st.integers(min_value=-304, max_value=-290),
    future_shock=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None, derandomize=True, database=None)
def test_pass10b_hypothesis_derandomized_retraction_and_fixed_layout_invariants(
    a_coeff: float,
    tiny_exp: int,
    future_shock: float,
) -> None:
    """#1694 derandomized Hypothesis property: mixed-scale FP64 retraction & T==N broadcast."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    a = a_coeff * 1e308
    tiny = 10.0**tiny_exp
    h = torch.tensor([[a, tiny, 0.0, 0.0]], dtype=torch.float64)
    d = torch.tensor([[0.0, 0.0, a, 0.0]], dtype=torch.float64)
    out = bridge._apply_phase_norm_preservation(h, d)
    assert bool(torch.isfinite(out).all().item())
    exp_1 = tiny / math.sqrt(2.0)
    assert abs(float(out[0, 1].item()) - exp_1) / exp_1 <= 1e-12

    class _AddBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: torch.Tensor, b_t: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + b_t}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _AddBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    res = w(
        torch.zeros((1, 2, 2, 4), dtype=torch.float32),
        asset_uid=torch.tensor([[[101, 201], [101, 201]]], dtype=torch.int64),
        market_id=torch.tensor(
            [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.US), int(MarketId.CN)]]],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                [
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                ]
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor(
            [[[TS_2020_COVID_NS, TS_2020_COVID_NS], [TS_2020_COVID_NS + DAY_NS] * 2]],
            dtype=torch.int64,
        ),
        backbone_kwargs={"b_t": torch.tensor([[[0.0]], [[future_shock]]], dtype=torch.float32)},
    )
    assert float(res["v15_base_hidden"][0, 0].abs().max().item()) == 0.0


# =============================================================================
# 18. Pass 11B-5FAM Closure Tests (ALL 23 Findings + #1694 Hypothesis Properties)
# =============================================================================


def test_pass11b_p0_1_p0_2_p0_7_reducing_backbone_temporal_batch_and_121_ambiguity() -> None:
    """Pass 11B P0-1/2/7: Reducing backbone B/T isolation, B=T=2 3D bias, & (1,2,1) ambiguity."""

    class _ReducingBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, x: torch.Tensor, bias: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            return {"final_hidden": x if bias is None else x + bias.mean()}

    class _PointwiseBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, x: torch.Tensor, bias: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            return {"final_hidden": x if bias is None else x + bias}

    w_red = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _ReducingBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    # P0-1a: Fixed B=1, T=N=2 [US, CN], reducing x + bias.mean(), (2,1,1) bias [0,7] -> step0 = 0!
    out1 = w_red(
        torch.zeros((1, 2, 2, 4), dtype=torch.float32),
        asset_uid=torch.tensor([[[101, 201], [101, 201]]], dtype=torch.int64),
        market_id=torch.tensor(
            [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.US), int(MarketId.CN)]]],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                [
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                ]
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor(
            [[[TS_2020_COVID_NS, TS_2020_COVID_NS], [TS_2020_COVID_NS + DAY_NS] * 2]],
            dtype=torch.int64,
        ),
        backbone_kwargs={"bias": torch.tensor([[[0.0]], [[7.0]]], dtype=torch.float32)},
    )
    assert float(out1["v15_base_hidden"][0, 0].abs().max().item()) == 0.0

    # P0-1b: Changing-universe B=T=2, N=3, pointwise x + bias, 3D (2,1,1) [0,7] -> b=1,t=0 is 0!
    w_pt = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _PointwiseBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    out1b = w_pt(
        torch.zeros((2, 2, 3, 4), dtype=torch.float32),
        asset_uid=torch.tensor(
            [
                [[101, 201, PADDING_ASSET_UID], [101, 201, 102]],
                [[103, 202, PADDING_ASSET_UID], [103, 202, 104]],
            ],
            dtype=torch.int64,
        ),
        market_id=torch.tensor(
            [
                [
                    [int(MarketId.US), int(MarketId.CN), int(MarketId.US)],
                    [int(MarketId.US), int(MarketId.CN), int(MarketId.US)],
                ],
                [
                    [int(MarketId.US), int(MarketId.CN), int(MarketId.US)],
                    [int(MarketId.US), int(MarketId.CN), int(MarketId.US)],
                ],
            ],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                [
                    [
                        int(InstrumentType.SINGLE_STOCK_US),
                        int(InstrumentType.SINGLE_STOCK_CN),
                        int(InstrumentType.SINGLE_STOCK_US),
                    ],
                    [
                        int(InstrumentType.SINGLE_STOCK_US),
                        int(InstrumentType.SINGLE_STOCK_CN),
                        int(InstrumentType.SINGLE_STOCK_US),
                    ],
                ],
                [
                    [
                        int(InstrumentType.SINGLE_STOCK_US),
                        int(InstrumentType.SINGLE_STOCK_CN),
                        int(InstrumentType.SINGLE_STOCK_US),
                    ],
                    [
                        int(InstrumentType.SINGLE_STOCK_US),
                        int(InstrumentType.SINGLE_STOCK_CN),
                        int(InstrumentType.SINGLE_STOCK_US),
                    ],
                ],
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor(
            [
                [[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3],
                [[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3],
            ],
            dtype=torch.int64,
        ),
        backbone_kwargs={"bias": torch.tensor([[[0.0]], [[7.0]]], dtype=torch.float32)},
    )
    assert float(out1b["v15_base_hidden"][1, 0].abs().max().item()) == 0.0
    assert float((out1b["v15_base_hidden"][1, 1] - 7.0).abs().max().item()) == 0.0

    # P0-2: Fixed B=N=2, T=1 [CN, US], reducing x + bias.mean(), (2,1,1,1) [7,0] -> batch 1 == 0!
    out2 = w_red(
        torch.zeros((2, 1, 2, 4), dtype=torch.float32),
        asset_uid=torch.tensor([[[201, 101]], [[202, 102]]], dtype=torch.int64),
        market_id=torch.tensor(
            [[[int(MarketId.CN), int(MarketId.US)]], [[int(MarketId.CN), int(MarketId.US)]]],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                [[int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)]],
                [[int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)]],
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.full((2, 1, 2), TS_2020_COVID_NS, dtype=torch.int64),
        backbone_kwargs={"bias": torch.tensor([[[[7.0]]], [[[0.0]]]], dtype=torch.float32)},
    )
    assert float((out2["v15_base_hidden"][0] - 7.0).abs().max().item()) == 0.0
    assert float(out2["v15_base_hidden"][1].abs().max().item()) == 0.0

    # P0-7: Ambiguous (1, 2, 1) on B=1, T=N=2 [US, CN] fails closed (no US->CN leak)!
    with pytest.raises(ValueError, match="AMBIGUOUS TEMPORAL/ASSET KWARG LAYOUT"):
        w_red(
            torch.zeros((1, 2, 2, 4), dtype=torch.float32),
            asset_uid=torch.tensor([[[101, 201], [101, 201]]], dtype=torch.int64),
            market_id=torch.tensor(
                [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.US), int(MarketId.CN)]]],
                dtype=torch.int64,
            ),
            instrument_type=torch.tensor(
                [
                    [
                        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                    ]
                ],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor(
                [[[TS_2020_COVID_NS, TS_2020_COVID_NS], [TS_2020_COVID_NS + DAY_NS] * 2]],
                dtype=torch.int64,
            ),
            backbone_kwargs={"bias": torch.tensor([[[7.0], [0.0]]], dtype=torch.float32)},
        )


def test_pass11b_p0_3_p1_3_nested_allowed_key_pad_asset_ids_and_real_f5_keys() -> None:
    """Pass 11B P0-3 & P1-3: Nested allowed key, padded asset_ids, & real F5 physics_v4/masks."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    class _MapBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: dict[str, object]) -> dict[str, torch.Tensor]:
            return {"final_hidden": x["features"]}  # type: ignore[return-value]

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _MapBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    zeros = torch.zeros((2, 8), dtype=torch.float32)
    ones = torch.ones((2, 8), dtype=torch.float32)
    tb = w.era_adapter.ingest(
        features=zeros,
        asset_uid=torch.tensor([101, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )

    # P0-3a: Allowed outer key `context` hiding nested {"signal": ones} MUST fail closed!
    with pytest.raises(ValueError, match="must map directly to a Tensor"):
        w({"features": zeros, "context": {"signal": ones}}, typed_batch=tb)

    # P0-3b: Whole-tensor asset_ids equality rejects [101, 999] against asset_uid=[101, -1]!
    with pytest.raises(ValueError, match="asset_ids.*disagrees"):
        w(
            {"features": zeros, "asset_ids": torch.tensor([101, 999], dtype=torch.int64)},
            typed_batch=tb,
        )

    # P1-3: Real F5 batch with physics_v4, fundamentals_obs_mask, horizon_mask, regime_vec passes!
    torch.manual_seed(11030)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    cfg = f5.config
    w_f5 = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(11031)
    uids = torch.tensor([101, 102, 201, 202], dtype=torch.int64)
    f5_rich = {
        "prices": torch.randn((4, cfg.prices_dim), generator=g),
        "fundamentals": torch.randn((4, cfg.fundamentals_dim), generator=g),
        "fundamentals_obs_mask": torch.ones((4, cfg.fundamentals_dim), dtype=torch.float32),
        "macro": torch.randn((4, cfg.macro_dim), generator=g),
        "macro_obs_mask": torch.ones((4, cfg.macro_dim), dtype=torch.float32),
        "physics_v4": torch.randn((4, cfg.physics_dim), generator=g),
        "physics_rank_cols": torch.arange(min(4, cfg.physics_dim), dtype=torch.long),
        "high_snr_context": torch.randn((4, cfg.context_dim), generator=g),
        "regime_vec": torch.randn((cfg.context_dim,), generator=g),
        "horizon_mask": torch.ones((4, len(cfg.horizons)), dtype=torch.float32),
        "asset_ids": uids,
    }
    out_rich = w_f5(
        f5_rich,
        asset_uid=uids,
        market_id=torch.tensor(
            [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    assert out_rich["v15_hidden"].shape == (4, 16)
    assert torch.isfinite(out_rich["v15_hidden"]).all()


def test_pass11b_p0_4_p1_5_mac_foreign_weights_rejected_and_multiscale_initial_accepted() -> None:
    """Pass 11B P0-4 & P1-5: Foreign zero-step weights rejected; genuine multiscale init passes."""
    from dataclasses import replace as dc_replace

    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC

    mac = TitansMAC(
        MACConfig(
            memory=MemoryConfig(dim=8, depth=1, max_batch=2, max_tokens=2),
            heads=2,
            persistent_tokens=1,
            max_segment=2,
            parameter_seed=11040,
        ),
        dtype=torch.float32,
    )
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    init_st = mac.initial_state(2, differentiable=False)
    forged_weights = tuple(w_t + 1.0 for w_t in init_st.memory.weights)
    forged_st = dc_replace(init_st, memory=dc_replace(init_st.memory, weights=forged_weights))
    seg = torch.zeros((2, 1, 8), dtype=torch.float32)

    # P0-4a: Active call rejects zero-step state with foreign fast weights!
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
        w(
            seg,
            forged_st,
            asset_uid=torch.tensor([101, 102], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        )

    # P0-4b: All-padding call ALSO rejects zero-step state with foreign fast weights!
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
        w(
            seg,
            forged_st,
            asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        )

    # P1-5: Genuine multiscale MAC (`MemoryMultiscale()`) initial state succeeds cleanly!
    from mars_titan.models.titans.config import MemoryMultiscale

    mac_ms = TitansMAC(
        MACConfig(
            memory=MemoryConfig(
                dim=8, depth=1, multiscale=MemoryMultiscale(), max_batch=2, max_tokens=2
            ),
            heads=2,
            persistent_tokens=1,
            max_segment=2,
            parameter_seed=11041,
        ),
        dtype=torch.float32,
    )
    w_ms = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac_ms,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    st_ms = mac_ms.initial_state(2, differentiable=True)
    assert len(st_ms.memory.levels) == 2 and float(st_ms.memory.levels[0].abs().max().item()) > 0.0
    out_ms = w_ms(
        seg,
        st_ms,
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        backbone_kwargs={"differentiable": True},
    )
    assert out_ms["v15_hidden"].shape == (2, 8)
    assert torch.isfinite(out_ms["v15_hidden"]).all()


def test_pass11b_p0_5_p0_11_p1_2_p1_4_f5_tamper_lifecycle_eviction_regime_and_future_peer() -> None:
    """Pass 11B P0-5/11 & P1-2/4: Tamper detection, detach/step_matured, >128, regime, peer clk."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(11050)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    pdim = f5.config.prices_dim
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(11051)
    us_p = {"prices": torch.randn((2, pdim), generator=g)}
    cn_p = {"prices": torch.randn((2, pdim), generator=g)}
    us_uid = torch.tensor([101, 102], dtype=torch.int64)
    cn_uid = torch.tensor([201, 202], dtype=torch.int64)
    us_mkt = torch.full((2,), int(MarketId.US), dtype=torch.int64)
    cn_mkt = torch.full((2,), int(MarketId.CN), dtype=torch.int64)
    us_inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    cn_inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_CN), dtype=torch.int64)

    out_us = w(
        us_p,
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    out_cn = w(
        cn_p,
        asset_uid=cn_uid,
        market_id=cn_mkt,
        instrument_type=cn_inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    st_us = out_us["state"]
    st_cn = out_cn["state"]

    # P1-4a: Native detach_state() returns a new dict and MUST remain authorized!
    st_us_det = f5.detach_state(st_us)
    assert st_us_det is not st_us
    out_det = w(
        us_p,
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_us_det},
    )
    assert out_det["v15_hidden"].shape == (2, 16)

    # P1-4b (upgraded Pass 12B P0-1 / P1-1): Wrapper-owned step_matured() matures per FM-8
    # partition with exact SHA-256 provenance, while raw unauthenticated external f5.step_matured()
    # MUST fail closed so externally matured CN mem_3_state can NEVER be forged into US!
    st_us_mat = w.step_matured(st_us_det, matured_targets=torch.zeros((2, len(f5.config.horizons))))
    assert st_us_mat is not st_us_det
    out_mat = w(
        us_p,
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_us_mat},
    )
    assert out_mat["v15_hidden"].shape == (2, 16)
    st_raw_untracked_mat = f5.step_matured(
        st_us_det, matured_targets=torch.ones((2, len(f5.config.horizons))) * 0.5
    )
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL STATE DICT VIOLATION"):
        w(
            us_p,
            asset_uid=us_uid,
            market_id=us_mkt,
            instrument_type=us_inst,
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 2 * DAY_NS], dtype=torch.int64),
            backbone_kwargs={"state": st_raw_untracked_mat},
        )

    # P1-4c: Recording >128 distinct states does NOT evict st_us_det!
    for k_i in range(135):
        w._record_dict_state(
            {"synthetic_step": k_i},
            ((1, 1, 9000 + k_i, 1),),
            (TS_2020_COVID_NS,),
            frozenset({int(MarketId.US) * 16 + int(InstrumentType.SINGLE_STOCK_US)}),
        )
    out_after_135 = w(
        us_p,
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 3 * DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_us_det},
    )
    assert out_after_135["v15_hidden"].shape == (2, 16)

    # P0-5a: In-place replacement of tracked US dict with CN contents MUST fail closed!
    st_us_tampered = st_us  # same dict object identity!
    st_us_tampered.clear()
    st_us_tampered.update(st_cn)
    with pytest.raises(ValueError, match="FM-8 CROSS-MARKET STATE REUSE VIOLATION"):
        w(
            us_p,
            asset_uid=us_uid,
            market_id=us_mkt,
            instrument_type=us_inst,
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 4 * DAY_NS], dtype=torch.int64),
            backbone_kwargs={"state": st_us_tampered},
        )

    # P0-5b: All-padding call MUST reject an untracked non-empty dict state!
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL STATE DICT VIOLATION"):
        w(
            us_p,
            asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
            market_id=us_mkt,
            instrument_type=us_inst,
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + 4 * DAY_NS], dtype=torch.int64),
            backbone_kwargs={"state": {"forged": torch.ones((2,))}},
        )

    # P1-2 & P0-11: Unequal-clock F5 retains top-level `last_regime_vec` AND blocks future peer!
    t10 = TS_2020_COVID_NS + 10 * 3600 * 1_000_000_000
    t11 = TS_2020_COVID_NS + 11 * 3600 * 1_000_000_000
    t20 = TS_2020_COVID_NS + 20 * 3600 * 1_000_000_000
    t21 = TS_2020_COVID_NS + 21 * 3600 * 1_000_000_000
    f5_4 = {"prices": torch.randn((4, pdim), generator=g)}
    uid_4 = torch.tensor([111, 112, 113, 114], dtype=torch.int64)
    mkt_4 = torch.full((4,), int(MarketId.US), dtype=torch.int64)
    inst_4 = torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    out_prev = w(
        f5_4,
        asset_uid=uid_4,
        market_id=mkt_4,
        instrument_type=inst_4,
        decision_ts_ns=torch.tensor([[t10, t10, t20, t20]], dtype=torch.int64),
        public_avail_ts_ns=torch.tensor([[t10, t10, t10, t20]], dtype=torch.int64),
    )
    # P1-2: `last_regime_vec` MUST survive top-level stitching under unequal clocks!
    assert "last_regime_vec" in out_prev["state"]
    assert tuple(out_prev["state"]["last_regime_vec"].shape) == (f5.config.context_dim,)
    # P0-11: At cutoff t11, col 2 (pub=t11<=t11) has prev_dec=t20 > t11 -> MUST FAIL CLOSED!
    with pytest.raises(ValueError, match="STATE TEMPORAL CAUSALITY VIOLATION.*query cutoff"):
        w(
            f5_4,
            asset_uid=uid_4,
            market_id=mkt_4,
            instrument_type=inst_4,
            decision_ts_ns=torch.tensor([[t11, t11, t21, t21]], dtype=torch.int64),
            public_avail_ts_ns=torch.tensor([[t11, t11, t11, t21]], dtype=torch.int64),
            backbone_kwargs={"state": out_prev["state"]},
        )


def test_pass11b_p0_6_nested_dict_cache_isolated_across_fm8() -> None:
    """Pass 11B P0-6: Cache inside an existing self.cache['mean'] dict NEVER crosses FM-8."""

    class _DictCacheBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4
            self.cache: dict[str, torch.Tensor | None] = {"mean": None}

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            if self.cache["mean"] is None:
                self.cache["mean"] = x.detach().mean()
            return {"final_hidden": x + self.cache["mean"]}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _DictCacheBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    x = torch.zeros((1, 1, 2, 4), dtype=torch.float32)
    x[0, 0, 0] = 7.0
    out = w(
        x,
        asset_uid=torch.tensor([101, 201], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64),
        instrument_type=torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    assert float(out["v15_base_hidden"][0, 0, 1].abs().max().item()) == 0.0
    assert w.backbone.cache["mean"] is None


def test_pass11b_p0_8_p1_6_p1_7_p1_8_p2_2_p2_3_durations_masks_dup_uids_reasons_eps_macro() -> None:
    """Pass 11B P0-8, P1-6..8, P2-2..3: Horizon durations, NaN masks, dup UIDs, reasons, eps."""
    from dataclasses import replace as dc_replace

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    b_us = adapter.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([101], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )

    # P0-8a: cutoff = D + 1 ns enables 0/10 slots (not 10/10!)
    m_1ns = derive_horizon_validity_mask_from_batch(b_us, cutoff_ts_ns=TS_2020_COVID_NS + 1)
    assert int(m_1ns.sum().item()) == 0

    # P0-8b: Late-Dec 2023 under Mode A seal MUST disable H_1MTH, H_3MTH, H_1Y!
    b_dec23 = adapter.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([101], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2023_LAST_DAY_NS - 10 * DAY_NS], dtype=torch.int64),
    )
    m_dec23 = derive_horizon_validity_mask_from_batch(b_dec23)
    assert not bool(m_dec23[0, 0, 0, int(HorizonSlot.H_1MTH)].item())
    assert not bool(m_dec23[0, 0, 0, int(HorizonSlot.H_3MTH)].item())
    assert not bool(m_dec23[0, 0, 0, int(HorizonSlot.H_1Y)].item())
    assert bool(m_dec23[0, 0, 0, int(HorizonSlot.H_5M)].item())

    # P1-6: Float NaN rejected across ALL 4 public loss functions!
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8))
    out_h = head(torch.zeros((2, 8), dtype=torch.float32))
    y_z = torch.zeros((2, NUM_CANONICAL_HORIZONS), dtype=torch.float32)
    nan_m = torch.full((2, NUM_CANONICAL_HORIZONS), float("nan"))
    with pytest.raises(TypeError, match="mask_valid must be a torch.bool Tensor"):
        compute_unified_horizon_loss(out_h, target_simple=y_z, mask_valid=nan_m)
    with pytest.raises(TypeError, match="mask_log must be a torch.bool Tensor"):
        pinball_loss_fp64(out_h.quantiles_log, y_z, mask_log=nan_m)
    with pytest.raises(TypeError, match="mask_valid must be a torch.bool Tensor"):
        crps_mix_loss_fp64(
            out_h.quantiles_log, out_h.p_ruin, out_h.ruin_recovery_factor, y_z, mask_valid=nan_m
        )
    with pytest.raises(TypeError, match="mask_log must be a torch.bool Tensor"):
        telescoping_consistency_loss_fp64(out_h, mask_log=nan_m)

    # P1-7: Duplicate active UIDs [101, 101, 103] rejected in direct loss helper!
    b3 = adapter.ingest(
        features=torch.zeros((1, 1, 3, 4)),
        asset_uid=torch.tensor([101, 102, 103], dtype=torch.int64),
        market_id=torch.full((3,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    b3_dup = dc_replace(b3, asset_uid=torch.tensor([[[101, 101, 103]]], dtype=torch.int64))
    with pytest.raises(ValueError, match="DUPLICATE ASSET_UID VIOLATION"):
        derive_horizon_validity_mask_from_batch(b3_dup)

    # P1-8: Distinct missingness reasons (DATA_MISSING vs PROVIDER_UNCOVERED) produce distinct ctx!
    with torch.no_grad():
        adapter.w_out.weight.copy_(torch.eye(8))
    pres_m1 = b_us.presence_flags.clone()
    pres_m1[0, 0, 0, 5] = ERA_ABSENT_FLAG
    r_dm = b_us.absent_reason.clone()
    r_dm[0, 0, 0, 5] = int(LabelAbsentReason.DATA_MISSING)
    r_pu = b_us.absent_reason.clone()
    r_pu[0, 0, 0, 5] = int(LabelAbsentReason.PROVIDER_UNCOVERED)
    h_in = torch.zeros((1, 1, 1, 8))
    h_dm = adapter.modulate_hidden(
        h_in, dc_replace(b_us, presence_flags=pres_m1, absent_reason=r_dm)
    )
    h_pu = adapter.modulate_hidden(
        h_in, dc_replace(b_us, presence_flags=pres_m1, absent_reason=r_pu)
    )
    assert float((h_dm - h_pu).abs().max().item()) > 1e-5

    # P2-2: eps_ruin=1e-42 rejected (prevents FP32 0.25/eps_ruin gradient overflow)!
    with pytest.raises(ValueError, match="eps_ruin must be finite in \\[1e-12, 0.1\\)"):
        UnifiedHorizonHeadConfig(hidden_dim=8, eps_ruin=1e-42)

    # P2-3: Pre-2017 (2005) crypto marks stream 0 ERA_ABSENT while keeping stream 3 macro_pit FRESH!
    ts_2005 = 1_104_537_600_000_000_000
    b_c05 = adapter.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([301], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CRYPTO)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.CRYPTO_SPOT)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([ts_2005], dtype=torch.int64),
    )
    assert int(b_c05.presence_flags[0, 0, 0, 0].item()) == ERA_ABSENT_FLAG
    assert int(b_c05.presence_flags[0, 0, 0, 3].item()) == FRESH_FLAG
    assert int(derive_horizon_validity_mask_from_batch(b_c05).sum().item()) == 0


def test_pass11b_p0_9_p0_10_p1_1_p1_9_era_absent_zeroing_isolated_f5_cn_cost_and_ranks() -> None:
    """Pass 11B P0-9/10 & P1-1/9: 1980 absent zeroing, FM-8 F5 loss, CN 15bps cost, view ranks."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.v15.families import compute_fm8_isolated_f5_composite_loss

    # P0-9: 1980 US stock with fundamentals=0 vs fundamentals=1 gives 0.000e+00 diff!
    class _FundEchoBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 8

        def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {"final_hidden": x["prices"] + x["fundamentals"]}

    w_1980 = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_1926,
        _FundEchoBB(),
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    ts_1980 = 315_532_800_000_000_000  # 1980-01-01T00:00:00Z
    p80 = torch.zeros((2, 8), dtype=torch.float32)
    o80_0 = w_1980(
        {"prices": p80, "fundamentals": torch.zeros((2, 8))},
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([ts_1980], dtype=torch.int64),
    )
    o80_1 = w_1980(
        {"prices": p80, "fundamentals": torch.ones((2, 8))},
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([ts_1980], dtype=torch.int64),
    )
    assert float((o80_0["v15_base_hidden"] - o80_1["v15_base_hidden"]).abs().max().item()) == 0.0

    # P0-10 & P1-9: Mixed US+CN F5 (market="US", extreme noise ON) -> CN gets "CN" & 0.0 US drift!
    torch.manual_seed(11090)
    f5_nz = build_mars_titan_f5_apex_agentic(
        "F5_apex_noise_disentangled",
        market="US",
        hidden_dim=16,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    w_f5 = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5_nz,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(11091)
    f5_in = {"prices": torch.randn((4, f5_nz.config.prices_dim), generator=g)}
    out_mix = w_f5(
        f5_in,
        asset_uid=torch.tensor([101, 102, 201, 202], dtype=torch.int64),
        market_id=torch.tensor(
            [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    us_p = int(MarketId.US) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    cn_p = int(MarketId.CN) * 16 + int(InstrumentType.SINGLE_STOCK_CN)
    assert out_mix["fm8_partition_outputs"][us_p]["extreme_noise_market"] == "US"
    assert out_mix["fm8_partition_outputs"][cn_p]["extreme_noise_market"] == "CN"
    nh = int(out_mix["alpha"].shape[-1])
    ret_a = (
        torch.tensor([-0.02, 0.02, -0.02, 0.02], dtype=torch.float32).unsqueeze(-1).expand(4, nh)
    )
    ret_b = torch.tensor([-0.02, 0.02, 0.08, 0.08], dtype=torch.float32).unsqueeze(-1).expand(4, nh)
    vol_t = torch.full((4, nh), 0.02)
    loss_a = compute_fm8_isolated_f5_composite_loss(out_mix, {"returns": ret_a, "vol": vol_t})
    loss_b = compute_fm8_isolated_f5_composite_loss(out_mix, {"returns": ret_b, "vol": vol_t})
    assert (
        float(
            (loss_a["per_partition"][us_p]["total"] - loss_b["per_partition"][us_p]["total"])
            .abs()
            .item()
        )
        == 0.0
    )

    # P1-1: Rank-4 all-pad F2 with (2,1,F) view stays rank-4; active rank-2 view aligns loss rank!
    class _IdBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x}

    w_id = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _IdBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    tb_pad4 = w_id.era_adapter.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    # Non-MAC F2 backbone with raw (2, 1, 4) view MUST NOT override rank-4 all-pad batch!
    with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
        w_id(torch.zeros((2, 1, 4)), typed_batch=tb_pad4)
    # Active rank-2 view paired with rank-4 prebuilt batch aligns v15_batch rank to 2 -> finite loss
    tb_act4 = w_id.era_adapter.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    out_act2 = w_id(torch.zeros((2, 4)), typed_batch=tb_act4)
    assert out_act2["v15_base_hidden"].shape == (2, 4)
    assert out_act2["v15_batch"].original_ndim == 2
    l_act2 = compute_unified_horizon_loss(
        out_act2["v15_horizon"],
        target_simple=torch.zeros((2, NUM_CANONICAL_HORIZONS)),
        typed_batch=out_act2["v15_batch"],
    )
    assert torch.isfinite(l_act2.total_loss)


def test_pass11b_p2_1_tiny_orthogonal_update_coordinate_and_grad() -> None:
    """Pass 11B Open P2-1: h=(1.4e308,0,0,0), delta=(0,1e-300,1.4e308,0) keeps exact coord 1."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    h = torch.tensor([[1.4e308, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d = torch.tensor([[0.0, 1e-300, 1.4e308, 0.0]], dtype=torch.float64, requires_grad=True)
    out = bridge._apply_phase_norm_preservation(h, d)
    assert bool(torch.isfinite(out).all().item())
    exp_1 = 1e-300 / math.sqrt(2.0)
    assert abs(float(out[0, 1].item()) - exp_1) / exp_1 <= 1e-12
    out[0, 1].backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all().item())
    assert d.grad is not None and bool(torch.isfinite(d.grad).all().item())
    assert abs(float(d.grad[0, 1].item()) - (1.0 / math.sqrt(2.0))) <= 1e-12


@given(
    a_coeff=st.floats(min_value=1.0, max_value=1.4, allow_nan=False, allow_infinity=False),
    tiny_exp=st.integers(min_value=-304, max_value=-290),
    shock=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None, derandomize=True, database=None)
def test_pass11b_hypothesis_derandomized_tiny_update_and_reducing_temporal_isolation(
    a_coeff: float,
    tiny_exp: int,
    shock: float,
) -> None:
    """#1694 derandomized Hypothesis property: tiny orthogonal delta & reducing B=1,T=N=2."""
    bridge = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    a = a_coeff * 1e308
    tiny = 10.0**tiny_exp
    h = torch.tensor([[a, 0.0, 0.0, 0.0]], dtype=torch.float64)
    d = torch.tensor([[0.0, tiny, a, 0.0]], dtype=torch.float64)
    out = bridge._apply_phase_norm_preservation(h, d)
    assert bool(torch.isfinite(out).all().item())
    exp_1 = tiny / math.sqrt(2.0)
    assert abs(float(out[0, 1].item()) - exp_1) / exp_1 <= 1e-12

    class _MeanBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: torch.Tensor, b_t: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + b_t.mean()}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _MeanBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    res = w(
        torch.zeros((1, 2, 2, 4), dtype=torch.float32),
        asset_uid=torch.tensor([[[101, 201], [101, 201]]], dtype=torch.int64),
        market_id=torch.tensor(
            [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.US), int(MarketId.CN)]]],
            dtype=torch.int64,
        ),
        instrument_type=torch.tensor(
            [
                [
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                ]
            ],
            dtype=torch.int64,
        ),
        decision_ts_ns=torch.tensor(
            [[[TS_2020_COVID_NS, TS_2020_COVID_NS], [TS_2020_COVID_NS + DAY_NS] * 2]],
            dtype=torch.int64,
        ),
        backbone_kwargs={"b_t": torch.tensor([[[0.0]], [[shock]]], dtype=torch.float32)},
    )
    assert float(res["v15_base_hidden"][0, 0].abs().max().item()) == 0.0


# ===========================================================================
# 19. Pass 12B-5FAM General Invariant Closure & #1694 Hypothesis Properties
# ===========================================================================


def test_pass12b_p0_1_p1_1_fm8_step_matured_and_state_forgery_blocked() -> None:
    """Pass 12B P0-1/P1-1: Block fm8_partition_states swap & CN forgery; wrapper.step_matured."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(12010)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    pdim = f5.config.prices_dim
    h_len = len(f5.config.horizons)
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(12011)
    p_mixed = torch.randn((4, pdim), generator=g)
    uid_m = torch.tensor([101, 102, 201, 202], dtype=torch.int64)
    mkt_m = torch.tensor(
        [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
        dtype=torch.int64,
    )
    inst_m = torch.tensor(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.SINGLE_STOCK_CN),
        ],
        dtype=torch.int64,
    )
    us_p = int(MarketId.US) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    cn_p = int(MarketId.CN) * 16 + int(InstrumentType.SINGLE_STOCK_CN)

    out_m = w(
        {"prices": p_mixed},
        asset_uid=uid_m,
        market_id=mkt_m,
        instrument_type=inst_m,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    st_m = out_m["state"]

    # Probe 1A (P0-1): Swapping US<->CN fm8_partition_states with matured_steps=1 MUST fail closed!
    forged_swap = dict(st_m)
    forged_swap["fm8_partition_states"] = {
        us_p: st_m["fm8_partition_states"][cn_p],
        cn_p: st_m["fm8_partition_states"][us_p],
    }
    forged_swap["matured_steps"] = 1
    forged_swap["last_mem_update_diag"] = {}
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL STATE DICT VIOLATION"):
        w(
            {"prices": p_mixed},
            asset_uid=uid_m,
            market_id=mkt_m,
            instrument_type=inst_m,
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
            backbone_kwargs={"state": forged_swap},
        )

    # Probe 1B (P0-1): Forging externally matured CN mem_3_state w/ spoofed US asset_ids fails!
    out_us = w(
        {"prices": p_mixed[:2]},
        asset_uid=uid_m[:2],
        market_id=mkt_m[:2],
        instrument_type=inst_m[:2],
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    out_cn = w(
        {"prices": p_mixed[2:]},
        asset_uid=uid_m[2:],
        market_id=mkt_m[2:],
        instrument_type=inst_m[2:],
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    cn_mat_raw = f5.step_matured(
        out_cn["state"],
        matured_targets=torch.full((2, h_len), 5.0),
        asset_ids=uid_m[2:],
    )
    spoof_m3 = dict(cn_mat_raw["mem_3_state"])
    spoof_m3["asset_ids"] = uid_m[:2].clone()
    forged_us = dict(out_us["state"])
    forged_us["mem_3_state"] = spoof_m3
    forged_us["matured_steps"] = 1
    forged_us["last_mem_update_diag"] = {}
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL STATE DICT VIOLATION"):
        w(
            {"prices": p_mixed[:2]},
            asset_uid=uid_m[:2],
            market_id=mkt_m[:2],
            instrument_type=inst_m[:2],
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
            backbone_kwargs={"state": forged_us},
        )

    # Multi-market wrapper.step_matured: exact 0.000e+00 US drift when CN targets are shocked!
    y_clean = torch.full((4, h_len), 0.25)
    y_shock = y_clean.clone()
    y_shock[2:] = 100.0
    st_mat_clean = w.step_matured(st_m, matured_targets=y_clean)
    st_mat_shock = w.step_matured(st_m, matured_targets=y_shock)
    # detach_state remains bit-exact authorized via SHA-256!
    st_mat_clean_det = f5.detach_state(st_mat_clean)
    out_s2_clean = w(
        {"prices": p_mixed},
        asset_uid=uid_m,
        market_id=mkt_m,
        instrument_type=inst_m,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_mat_clean_det},
    )
    out_s2_shock = w(
        {"prices": p_mixed},
        asset_uid=uid_m,
        market_id=mkt_m,
        instrument_type=inst_m,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_mat_shock},
    )
    assert (
        float(
            (out_s2_clean["v15_base_hidden"][:2] - out_s2_shock["v15_base_hidden"][:2])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # Probe 9B (P1-1): Unequal-clock F5 wrapper.step_matured ACTUALLY propagates to Step 2
    # AND shocking t20 targets causes 0.000e+00 drift on earlier t11 query rows!
    t10 = TS_2020_COVID_NS
    t20 = TS_2020_COVID_NS + 10 * DAY_NS
    t11 = TS_2020_COVID_NS + DAY_NS
    t21 = TS_2020_COVID_NS + 11 * DAY_NS
    uid_u = torch.tensor([301, 302, 303, 304], dtype=torch.int64)
    mkt_u = torch.full((4,), int(MarketId.US), dtype=torch.int64)
    inst_u = torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec_1 = torch.tensor([t10, t10, t20, t20], dtype=torch.int64).view(1, 1, 4)
    dec_2 = torch.tensor([t11, t11, t21, t21], dtype=torch.int64).view(1, 1, 4)
    out_u1 = w(
        {"prices": p_mixed},
        asset_uid=uid_u,
        market_id=mkt_u,
        instrument_type=inst_u,
        decision_ts_ns=dec_1,
        public_avail_ts_ns=dec_1,
    )
    st_u1 = out_u1["state"]
    st_u_mat_a = w.step_matured(st_u1, matured_targets=torch.full((4, h_len), 2.5))
    y_u_shock = torch.full((4, h_len), 2.5)
    y_u_shock[2:] = -99.0
    st_u_mat_b = w.step_matured(st_u1, matured_targets=y_u_shock)

    out_u2_unmat = w(
        {"prices": p_mixed},
        asset_uid=uid_u,
        market_id=mkt_u,
        instrument_type=inst_u,
        decision_ts_ns=dec_2,
        public_avail_ts_ns=dec_2,
        backbone_kwargs={"state": st_u1},
    )
    out_u2_mat_a = w(
        {"prices": p_mixed},
        asset_uid=uid_u,
        market_id=mkt_u,
        instrument_type=inst_u,
        decision_ts_ns=dec_2,
        public_avail_ts_ns=dec_2,
        backbone_kwargs={"state": st_u_mat_a},
    )
    out_u2_mat_b = w(
        {"prices": p_mixed},
        asset_uid=uid_u,
        market_id=mkt_u,
        instrument_type=inst_u,
        decision_ts_ns=dec_2,
        public_avail_ts_ns=dec_2,
        backbone_kwargs={"state": st_u_mat_b},
    )
    mat_effect = float(
        (out_u2_mat_a["v15_base_hidden"] - out_u2_unmat["v15_base_hidden"]).abs().max().item()
    )
    assert mat_effect > 1e-4, f"Expected non-zero unequal-clock matured effect, got {mat_effect}"
    t11_drift = float(
        (out_u2_mat_a["v15_base_hidden"][:2] - out_u2_mat_b["v15_base_hidden"][:2])
        .abs()
        .max()
        .item()
    )
    assert t11_drift == 0.0, f"t20 matured targets leaked into t11: drift={t11_drift}"


def test_pass12b_p0_2_p1_2_mac_state_sha256_inplace_tamper_and_copy_state() -> None:
    """Pass 12B P0-2 & P1-2: In-place MACState CN copy blocked; copy_state() continuation works."""
    from dataclasses import replace as dc_replace

    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.state import copy_state

    mac_cfg = MACConfig(
        memory=MemoryConfig(dim=8, depth=1, max_batch=2, max_tokens=2),
        heads=2,
        persistent_tokens=1,
        max_segment=2,
        parameter_seed=12020,
    )
    mac = TitansMAC(mac_cfg, dtype=torch.float32)
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    g = torch.Generator().manual_seed(12021)
    seg_us = torch.randn((2, 1, 8), generator=g)
    seg_cn = torch.randn((2, 1, 8), generator=g) * 5.0
    us_uid = torch.tensor([101, 102], dtype=torch.int64)
    cn_uid = torch.tensor([201, 202], dtype=torch.int64)
    us_mkt = torch.full((2,), int(MarketId.US), dtype=torch.int64)
    cn_mkt = torch.full((2,), int(MarketId.CN), dtype=torch.int64)
    us_inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    cn_inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_CN), dtype=torch.int64)
    t0 = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)
    t1 = torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64)

    st_us = w(
        seg_us,
        mac.initial_state(2, differentiable=False),
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=t0,
    )["backbone_state"]
    st_cn = w(
        seg_cn,
        mac.initial_state(2, differentiable=False),
        asset_uid=cn_uid,
        market_id=cn_mkt,
        instrument_type=cn_inst,
        decision_ts_ns=t0,
    )["backbone_state"]

    # Probe 10A (P1-2): Canonical copy_state() continuation MUST succeed bit-identically!
    st_us_copy = dc_replace(st_us, memory=copy_state(st_us.memory, differentiable=False))
    out_orig = w(
        seg_us,
        st_us,
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=t1,
    )
    out_copy = w(
        seg_us,
        st_us_copy,
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=t1,
    )
    assert (
        float((out_orig["v15_base_hidden"] - out_copy["v15_base_hidden"]).abs().max().item()) == 0.0
    )

    # Probe 3 (P0-2): In-place overwriting US MACState weights with CN weights MUST fail closed!
    with torch.no_grad():
        for wu, wc in zip(st_us.memory.weights, st_cn.memory.weights, strict=True):
            wu.copy_(wc)
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
        w(
            seg_us,
            st_us,
            asset_uid=us_uid,
            market_id=us_mkt,
            instrument_type=us_inst,
            decision_ts_ns=t1,
        )

    # Nested forged MACState in container kwarg MUST also fail closed!
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
        w(
            seg_us,
            mac.initial_state(2, differentiable=False),
            asset_uid=us_uid,
            market_id=us_mkt,
            instrument_type=us_inst,
            decision_ts_ns=t1,
            backbone_kwargs={"hidden_carry": [st_us]},
        )


def test_pass12b_p0_3_unconditional_state_validation_multi_bt() -> None:
    """Pass 12B P0-3: Forged dict & zero-step MACState fail closed unconditionally for B>1 / T>1."""
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC

    class _StateEchoBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: Any, state: dict[str, Any] | None = None) -> dict[str, torch.Tensor]:
            base = x["prices"] if isinstance(x, Mapping) else x
            if state and "poison" in state:
                return {"final_hidden": base + state["poison"]}
            return {"final_hidden": base}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _StateEchoBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    uid = torch.tensor([[[101, 102], [101, 102]]], dtype=torch.int64)
    mkt = torch.full((1, 2, 2), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((1, 2, 2), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec = torch.tensor(
        [[[TS_2020_COVID_NS] * 2, [TS_2020_COVID_NS + DAY_NS] * 2]], dtype=torch.int64
    )
    x_t2 = torch.zeros((1, 2, 2, 4))

    # Probe 2c (T=2 Mapping forged dict state)
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL STATE DICT VIOLATION"):
        w(
            {"prices": x_t2},
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=dec,
            backbone_kwargs={"state": {"poison": torch.tensor(9.0)}},
        )
    # Probe 4i (T=2 Tensor forged dict state)
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL STATE DICT VIOLATION"):
        w(
            x_t2,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=dec,
            backbone_kwargs={"state": {"poison": torch.tensor(9.0)}},
        )
    # Empty dict state {} on T=2 is cleanly accepted!
    out_empty = w(
        x_t2,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec,
        backbone_kwargs={"state": {}},
    )
    assert out_empty["v15_hidden"].shape == (1, 2, 2, 4)

    # Probe 12C (B=1, T=2, N=3 forged zero-step MACState with corrupted fast weights)
    mac = TitansMAC(
        MACConfig(
            memory=MemoryConfig(dim=8, depth=1, max_batch=3, max_tokens=2),
            heads=2,
            persistent_tokens=1,
            max_segment=2,
            parameter_seed=12030,
        ),
        dtype=torch.float32,
    )
    w_mac = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        mac,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        enabled=True,
    )
    forged_mac = mac.initial_state(3, differentiable=False)
    with torch.no_grad():
        forged_mac.memory.weights[0].fill_(5.0)
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
        w_mac(
            torch.zeros((1, 2, 3, 8)),
            forged_mac,
            asset_uid=torch.tensor([[[101, 102, 103], [101, 102, 103]]], dtype=torch.int64),
            market_id=torch.full((1, 2, 3), int(MarketId.US), dtype=torch.int64),
            instrument_type=torch.full(
                (1, 2, 3), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
            ),
            decision_ts_ns=torch.tensor(
                [[[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3]], dtype=torch.int64
            ),
        )


def test_pass12b_p0_4_multi_bt_mapping_causal_and_batch_isolation() -> None:
    """Pass 12B P0-4: Single- & multi-market Mapping backbones isolate B and T causally (0.0)."""

    class _ReducingMappingBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self,
            batch: Mapping[str, torch.Tensor],
            edge_t: torch.Tensor | None = None,
            bias: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            h = batch["prices"]
            if edge_t is not None:
                h = h + edge_t.mean()
            if bias is not None:
                h = h + bias.mean()
            return {"final_hidden": h}

    w = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_2000,
        _ReducingMappingBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    # Probe 2b: T=2 single-market Mapping with edge_t=[0, 7] -> step 0 output MUST be 0.0!
    out_t2 = w(
        {"prices": torch.zeros((1, 2, 3, 4))},
        asset_uid=torch.tensor([[[101, 102, 103], [101, 102, 103]]], dtype=torch.int64),
        market_id=torch.full((1, 2, 3), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full(
            (1, 2, 3), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.tensor(
            [[[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3]], dtype=torch.int64
        ),
        backbone_kwargs={"edge_t": torch.tensor([0.0, 7.0])},
    )
    assert float(out_t2["v15_base_hidden"][0, 0].abs().max().item()) == 0.0

    # Probe 12B: B=2, T=1 single-market Mapping with bias=[7, 0] -> batch 1 output MUST be 0.0!
    out_b2 = w(
        {"prices": torch.zeros((2, 1, 3, 4))},
        asset_uid=torch.tensor([[[101, 102, 103]], [[104, 105, 106]]], dtype=torch.int64),
        market_id=torch.full((2, 1, 3), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full(
            (2, 1, 3), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.full((2, 1, 3), TS_2020_COVID_NS, dtype=torch.int64),
        backbone_kwargs={"bias": torch.tensor([7.0, 0.0])},
    )
    assert float(out_b2["v15_base_hidden"][1, 0].abs().max().item()) == 0.0


def test_pass12b_p0_5_p1_5_general_axis_collision_and_swapped_column_timeless_kwargs() -> None:
    """Pass 12B P0-5/P1-5: All 1D/2D/3D axis collisions & swapped-col static kwargs fail closed."""

    class _AddBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, x: torch.Tensor, bias: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            return {"final_hidden": x if bias is None else x + bias.mean()}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _AddBiasBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    # Probes 4a, 4b, 4c + generalization (1, 2, 4) on B=1, T=N=2
    uid_122 = torch.tensor([[[101, 201], [101, 201]]], dtype=torch.int64)
    mkt_122 = torch.tensor(
        [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.US), int(MarketId.CN)]]],
        dtype=torch.int64,
    )
    inst_122 = torch.tensor(
        [
            [
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
            ]
        ],
        dtype=torch.int64,
    )
    dec_122 = torch.tensor(
        [[[TS_2020_COVID_NS] * 2, [TS_2020_COVID_NS + DAY_NS] * 2]], dtype=torch.int64
    )
    for amb_shape in ((2, 4), (1, 2), (2,), (1, 2, 4)):
        with pytest.raises(ValueError, match="AMBIGUOUS"):
            w(
                torch.zeros((1, 2, 2, 4)),
                asset_uid=uid_122,
                market_id=mkt_122,
                instrument_type=inst_122,
                decision_ts_ns=dec_122,
                backbone_kwargs={"bias": torch.zeros(amb_shape)},
            )

    # Probe 4d: B=2, T=1, N=2 with 1D (2,)
    with pytest.raises(ValueError, match="AMBIGUOUS"):
        w(
            torch.zeros((2, 1, 2, 4)),
            asset_uid=torch.tensor([[[101, 201]], [[102, 202]]], dtype=torch.int64),
            market_id=torch.tensor(
                [[[int(MarketId.US), int(MarketId.CN)]], [[int(MarketId.US), int(MarketId.CN)]]],
                dtype=torch.int64,
            ),
            instrument_type=torch.tensor(
                [
                    [[int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)]],
                    [[int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)]],
                ],
                dtype=torch.int64,
            ),
            decision_ts_ns=torch.full((2, 1, 2), TS_2020_COVID_NS, dtype=torch.int64),
            backbone_kwargs={"bias": torch.tensor([7.0, 0.0])},
        )

    # Probe 4e + (2, 3) generalization: B=2, T=2, N=3 with 1D (2,) and 2D (2, 3)
    uid_223 = torch.tensor(
        [[[101, 102, 201], [101, 102, 201]], [[103, 104, 202], [103, 104, 202]]], dtype=torch.int64
    )
    mkt_223 = torch.tensor(
        [
            [[int(MarketId.US), int(MarketId.US), int(MarketId.CN)]] * 2,
            [[int(MarketId.US), int(MarketId.US), int(MarketId.CN)]] * 2,
        ],
        dtype=torch.int64,
    )
    inst_223 = torch.tensor(
        [
            [
                [
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_CN),
                ]
            ]
            * 2,
            [
                [
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_CN),
                ]
            ]
            * 2,
        ],
        dtype=torch.int64,
    )
    dec_223 = torch.tensor(
        [
            [[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3],
            [[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3],
        ],
        dtype=torch.int64,
    )
    for amb_223 in ((2,), (2, 3)):
        with pytest.raises(ValueError, match="AMBIGUOUS"):
            w(
                torch.zeros((2, 2, 3, 4)),
                asset_uid=uid_223,
                market_id=mkt_223,
                instrument_type=inst_223,
                decision_ts_ns=dec_223,
                backbone_kwargs={"bias": torch.zeros(amb_223)},
            )

    # Probe 11C (P1-5): Swapped columns t=0:[US, CN] -> t=1:[CN, US] reject ALL static asset kwargs!
    uid_sw = torch.tensor([[[101, 201], [201, 101]]], dtype=torch.int64)
    mkt_sw = torch.tensor(
        [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.CN), int(MarketId.US)]]],
        dtype=torch.int64,
    )
    inst_sw = torch.tensor(
        [
            [
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            ]
        ],
        dtype=torch.int64,
    )
    for bad_static in (
        torch.zeros((1, 1, 2, 4)),
        torch.zeros((1, 1, 3, 4))[:, :, :2, :],
    ):
        with pytest.raises(ValueError, match="SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION"):
            w(
                torch.zeros((1, 2, 2, 4)),
                asset_uid=uid_sw,
                market_id=mkt_sw,
                instrument_type=inst_sw,
                decision_ts_ns=dec_122,
                backbone_kwargs={"bias": bad_static},
            )
    # Also test (1, N, F) and (N, F) on swapped 3-asset panel (where T=2 != N=3)
    uid_sw3 = torch.tensor([[[101, 102, 201], [201, 101, 102]]], dtype=torch.int64)
    mkt_sw3 = torch.tensor(
        [
            [
                [int(MarketId.US), int(MarketId.US), int(MarketId.CN)],
                [int(MarketId.CN), int(MarketId.US), int(MarketId.US)],
            ]
        ],
        dtype=torch.int64,
    )
    inst_sw3 = torch.tensor(
        [
            [
                [
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_CN),
                ],
                [
                    int(InstrumentType.SINGLE_STOCK_CN),
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_US),
                ],
            ]
        ],
        dtype=torch.int64,
    )
    dec_sw3 = torch.tensor(
        [[[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3]], dtype=torch.int64
    )
    for bad_static3 in (torch.zeros((1, 1, 3, 4)), torch.zeros((1, 3, 4)), torch.zeros((3, 4))):
        with pytest.raises(ValueError, match="SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION"):
            w(
                torch.zeros((1, 2, 3, 4)),
                asset_uid=uid_sw3,
                market_id=mkt_sw3,
                instrument_type=inst_sw3,
                decision_ts_ns=dec_sw3,
                backbone_kwargs={"bias": bad_static3},
            )


def test_pass12b_p0_6_mapping_era_sanitization_all_bt_shapes_streams_and_mod_meta() -> None:
    """Pass 12B P0-6: [ERA_ABSENT]=-1 zeroing across T=2, (1,N,F), streams<5, & mod_present/age."""

    class _FundModEchoBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            h = batch["prices"].clone()
            if "fundamentals" in batch:
                h = h + batch["fundamentals"]
            if "modality_present" in batch:
                h = h + batch["modality_present"][..., 1:2]
            if "modality_age" in batch:
                h = h + batch["modality_age"][..., 1:2]
            return {"final_hidden": h}

    # 1980 US: fundamentals (stream 4) is structurally ERA_ABSENT!
    ts_1980 = 315_532_800_000_000_000  # 1980-01-01T00:00:00Z
    for num_m in (3, 8):
        w = create_v15_family_adapter(
            "F3",
            DatasetEra.DATASET_1926,
            _FundModEchoBB(),
            hidden_dim=4,
            num_modality_streams=num_m,
            n_heads=2,
            n_kv_heads=2,
            enabled=True,
        )
        # Probe 8a3 + Probe 2d: (N,F), (1,N,F), and (1,1,N,F) layouts on B=1, T=1
        for shape in ((2, 4), (1, 2, 4), (1, 1, 2, 4)):
            p0 = torch.zeros(shape)
            f0 = torch.zeros(shape)
            f1 = torch.ones(shape)
            mm0 = torch.zeros((*shape[:-1], 5))
            mm1 = torch.ones((*shape[:-1], 5))
            mm1[..., 0] = 0.0
            mm1[..., 2] = 0.0
            mm1[..., 3] = 0.0
            mm1[..., 4] = 0.0
            o0 = w(
                {"prices": p0, "fundamentals": f0, "modality_present": mm0, "modality_age": mm0},
                asset_uid=torch.tensor([101, 102], dtype=torch.int64),
                market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
                instrument_type=torch.full(
                    (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor([ts_1980], dtype=torch.int64),
            )
            o1 = w(
                {"prices": p0, "fundamentals": f1, "modality_present": mm1, "modality_age": mm1},
                asset_uid=torch.tensor([101, 102], dtype=torch.int64),
                market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
                instrument_type=torch.full(
                    (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor([ts_1980], dtype=torch.int64),
            )
            assert float((o0["v15_base_hidden"] - o1["v15_base_hidden"]).abs().max().item()) == 0.0

        # Probe 2a: T=2 1980 Mapping fundamentals 0 vs 1 -> exact 0.000e+00!
        p_t2 = torch.zeros((1, 2, 2, 4))
        dec_t2 = torch.tensor([[[ts_1980, ts_1980], [ts_1980 + DAY_NS, ts_1980 + DAY_NS]]])
        o_t2_0 = w(
            {"prices": p_t2, "fundamentals": torch.zeros_like(p_t2)},
            asset_uid=torch.tensor([[[101, 102], [101, 102]]], dtype=torch.int64),
            market_id=torch.full((1, 2, 2), int(MarketId.US), dtype=torch.int64),
            instrument_type=torch.full(
                (1, 2, 2), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
            ),
            decision_ts_ns=dec_t2,
        )
        o_t2_1 = w(
            {"prices": p_t2, "fundamentals": torch.ones_like(p_t2)},
            asset_uid=torch.tensor([[[101, 102], [101, 102]]], dtype=torch.int64),
            market_id=torch.full((1, 2, 2), int(MarketId.US), dtype=torch.int64),
            instrument_type=torch.full(
                (1, 2, 2), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
            ),
            decision_ts_ns=dec_t2,
        )
        assert (
            float((o_t2_0["v15_base_hidden"] - o_t2_1["v15_base_hidden"]).abs().max().item()) == 0.0
        )


def test_pass12b_p0_7_unequal_cutoff_session_state_zero_backward_leakage() -> None:
    """Pass 12B P0-7: Unequal-cutoff session state (t20) NEVER leaks backward into early t11."""

    class _SessionRegimeBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self,
            batch: Mapping[str, torch.Tensor],
            state: Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            x = batch["prices"]
            prev = (
                state["last_regime_vec"]
                if (isinstance(state, Mapping) and "last_regime_vec" in state)
                else torch.zeros(4, dtype=x.dtype, device=x.device)
            )
            h = x + prev.unsqueeze(0)
            return {
                "final_hidden": h,
                "state": {"last_regime_vec": x.mean(dim=0).detach()},
            }

    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        _SessionRegimeBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t10 = TS_2020_COVID_NS
    t11 = TS_2020_COVID_NS + DAY_NS
    t20 = TS_2020_COVID_NS + 10 * DAY_NS
    t21 = TS_2020_COVID_NS + 11 * DAY_NS
    uid = torch.tensor([101, 102, 103, 104], dtype=torch.int64)
    mkt = torch.full((4,), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec1 = torch.tensor([t10, t10, t20, t20], dtype=torch.int64).view(1, 1, 4)
    dec2 = torch.tensor([t11, t11, t21, t21], dtype=torch.int64).view(1, 1, 4)

    x_clean = torch.zeros((4, 4))
    x_shock = x_clean.clone()
    x_shock[2:] = 100.0
    st_clean = w(
        {"prices": x_clean},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec1,
        public_avail_ts_ns=dec1,
    )["state"]
    st_shock = w(
        {"prices": x_shock},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec1,
        public_avail_ts_ns=dec1,
    )["state"]

    out2_clean = w(
        {"prices": x_clean},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec2,
        public_avail_ts_ns=dec2,
        backbone_kwargs={"state": st_clean},
    )
    out2_shock = w(
        {"prices": x_clean},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec2,
        public_avail_ts_ns=dec2,
        backbone_kwargs={"state": st_shock},
    )
    assert float(out2_clean["v15_base_hidden"][:2].abs().max().item()) == 0.0
    assert float(out2_shock["v15_base_hidden"][:2].abs().max().item()) == 0.0
    assert float(out2_shock["v15_base_hidden"][2:].abs().max().item()) == 50.0


def test_pass12b_p0_8_p2_2_mutable_backbone_state_opaque_namespace_dag_cycle_and_lazy_buffer() -> (
    None
):
    """Pass 12B P0-8/P2-2: Snapshot opaque/Namespace/DAG/slotted/callable/cyclic & lazy buf."""
    from types import SimpleNamespace

    class _SlottedCache:
        __slots__ = ("mean",)

        def __init__(self) -> None:
            self.mean: torch.Tensor | None = None

    class _CallableCache:
        def __init__(self) -> None:
            self.mean: torch.Tensor | None = None

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            if self.mean is None:
                self.mean = x.mean().detach()
                return x
            return x + self.mean

    class _CacheBB(nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.hidden_dim = 4
            self.mode = mode
            if mode == "opaque":
                self.cache: Any = {"act": torch.relu, "mean": None}
            elif mode == "namespace":
                self.cache = SimpleNamespace(mean=None)
            elif mode == "dag":
                shared = [1.0]
                self.cache = {"a": shared, "b": shared, "mean": None}
            elif mode == "slotted":
                self.cache = _SlottedCache()
            elif mode == "callable":
                self.cache = _CallableCache()
            elif mode == "cyclic":
                cyc: dict[str, Any] = {"mean": None}
                cyc["self"] = cyc
                self.cache = cyc
            else:
                self.register_buffer("lazy_b", None)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            if self.mode == "lazy":
                if self.lazy_b is None:
                    self.lazy_b = x.mean().detach().clone()
                return {"final_hidden": x + self.lazy_b}
            if self.mode == "callable":
                return {"final_hidden": self.cache(x)}
            if self.mode in ("namespace", "slotted"):
                if self.cache.mean is None:
                    self.cache.mean = x.mean().detach()
                    return {"final_hidden": x}
                return {"final_hidden": x + self.cache.mean}
            if self.mode == "dag":
                assert self.cache["a"] is self.cache["b"]
                self.cache["a"].append(float(x.mean().item()))
            if self.cache["mean"] is None:
                self.cache["mean"] = x.mean().detach()
                return {"final_hidden": x}
            return {"final_hidden": x + self.cache["mean"]}

    uid = torch.tensor([101, 201], dtype=torch.int64)
    mkt = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    dec = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)
    x = torch.tensor([[7.0] * 4, [0.0] * 4], dtype=torch.float32)

    for mode in ("opaque", "namespace", "dag", "slotted", "callable", "cyclic"):
        bb = _CacheBB(mode)
        w = create_v15_family_adapter(
            "F2", DatasetEra.DATASET_2000, bb, hidden_dim=4, n_heads=2, n_kv_heads=2, enabled=True
        )
        out = w(x, asset_uid=uid, market_id=mkt, instrument_type=inst, decision_ts_ns=dec)
        assert float(out["v15_base_hidden"][1].abs().max().item()) == 0.0, (
            f"Mode {mode!r} leaked US=7.0 into CN!"
        )
        if mode == "dag":
            assert bb.cache["a"] is bb.cache["b"]
            assert bb.cache["a"] == [1.0]

    # Probe 11A (P2-2): verify_off_switch_parity MUST work on lazy None buffer and restore None!
    bb_lazy = _CacheBB("lazy")
    w_lazy = create_v15_family_adapter(
        "F2", DatasetEra.DATASET_2000, bb_lazy, hidden_dim=4, n_heads=2, n_kv_heads=2, enabled=True
    )
    assert w_lazy.verify_off_switch_parity(x) == 0.0
    assert bb_lazy.lazy_b is None


def test_pass12b_p0_9_p2_5_positive_schema_allowlist_containers_and_f3_signals() -> None:
    """Pass 12B P0-9/P2-5: Block set/deque/Namespace smuggling & active NaN; allow F3 signals."""
    from collections import deque as _deque
    from types import SimpleNamespace

    class _MapPassthroughBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
            return {"final_hidden": batch["prices"]}

    w = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_2000,
        _MapPassthroughBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    p = torch.zeros((2, 4))
    uid = torch.tensor([101, 102], dtype=torch.int64)
    mkt = torch.full((2,), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec = torch.tensor([TS_2020_COVID_NS], dtype=torch.int64)

    class _CallableSmuggler:
        def __init__(self, t: torch.Tensor) -> None:
            self.sig = t

        def __call__(self) -> None:
            return None

    # Probe 12A: set, frozenset, deque, SimpleNamespace, callable object, and unknown scalar key
    for bad_in in (
        {"prices": p, "context": {torch.ones((2, 4))}},
        {"prices": p, "context": frozenset({torch.ones((2, 4))})},
        {"prices": p, "context": _deque([torch.ones((2, 4))])},
        {"prices": p, "smuggled": SimpleNamespace(sig=torch.ones((2, 4)))},
        {"prices": p, "smuggled": _CallableSmuggler(torch.ones((2, 4)))},
        {"prices": p, "smuggled": "arbitrary_scalar"},
    ):
        with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH"):
            w(bad_in, asset_uid=uid, market_id=mkt, instrument_type=inst, decision_ts_ns=dec)

    # Nested active NaN inside set/deque/SimpleNamespace MUST raise NON-FINITE BEFORE allowlist!
    nan_t = torch.full((2, 4), float("nan"))
    for bad_nan_in in (
        {"prices": p, "context": {nan_t}},
        {"prices": p, "context": _deque([nan_t])},
        {"prices": p, "smuggled": SimpleNamespace(sig=nan_t)},
        {"prices": p, "smuggled": _CallableSmuggler(nan_t)},
    ):
        with pytest.raises(ValueError, match="NON-FINITE"):
            w(bad_nan_in, asset_uid=uid, market_id=mkt, instrument_type=inst, decision_ts_ns=dec)

    # P2-5: F3 optional keys ne_signal / ach_signal / conflict_score are cleanly allowlisted!
    out_f3 = w(
        {
            "prices": p,
            "ne_signal": torch.ones((2, 1)),
            "ach_signal": torch.ones((2, 1)),
            "conflict_score": torch.zeros((2, 1)),
        },
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec,
    )
    assert out_f3["v15_hidden"].shape == (2, 4)


def test_pass12b_p0_10_p1_3_p1_4_p2_3_p2_4_p2_5_seal_bool_mask_2d_sector_lru_and_4d_duration() -> (
    None
):
    """Pass 12B P0-10/P1-3/P1-4/P2-3/P2-4/P2-5: Seal cutoff, bool mask, 2D sector, LRU, 4D dur."""
    from dataclasses import replace as dc_replace

    from mars_titan.v15.families.dataset_era_adapter import (
        build_fm8_isolation_mask,
        columns_have_invariant_identity,
        compute_fm8_partition_ids,
        infer_era_presence_and_reason,
        validate_asset_uid_range,
        validate_original_market_and_instrument,
    )

    adapter_a = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    # Probe 6a (P0-10): Explicit cutoff_ts_ns >= SEAL_CUTOFF_TS_NS on MODE_A_PRE2024 MUST fail!
    dec_late_2023 = SEAL_CUTOFF_TS_NS - 5 * DAY_NS
    b_late = adapter_a.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([dec_late_2023], dtype=torch.int64),
    )
    for bad_cut in (SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS + 365 * DAY_NS):
        with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
            derive_horizon_validity_mask_from_batch(
                b_late, n_horizons=NUM_CANONICAL_HORIZONS, cutoff_ts_ns=bad_cut
            )

    # Probe 6b (P2-5): Explicit 4D label_avail_ts_ns enforces per-horizon minimum physical duration!
    lbl_4d_1d = torch.full(
        (1, 1, 2, NUM_CANONICAL_HORIZONS), TS_2020_COVID_NS + DAY_NS, dtype=torch.int64
    )
    b_4d = adapter_a.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        label_avail_ts_ns=lbl_4d_1d,
    )
    m_4d = derive_horizon_validity_mask_from_batch(b_4d, n_horizons=NUM_CANONICAL_HORIZONS)
    assert bool(m_4d[0, 0, 0, int(HorizonSlot.H_5M)].item())
    assert bool(m_4d[0, 0, 0, int(HorizonSlot.H_1D)].item())
    assert not bool(m_4d[0, 0, 0, int(HorizonSlot.H_1W)].item())
    assert not bool(m_4d[0, 0, 0, int(HorizonSlot.H_1Y)].item())

    # Probe 7c (P1-3): Float NaN valid_mask rejected w/ TypeError in DualSSABridge & all 6 helpers!
    nan_vm_1d = torch.tensor([float("nan"), 0.0])
    nan_vm_3d = torch.full((1, 1, 2), float("nan"))
    with pytest.raises(TypeError, match="torch.bool"):
        validate_asset_uid_range(torch.tensor([101, 102]), valid_mask=nan_vm_1d)
    with pytest.raises(TypeError, match="torch.bool"):
        validate_original_market_and_instrument(
            torch.tensor([1, 1]), torch.tensor([1, 1]), valid_mask=nan_vm_1d
        )
    with pytest.raises(TypeError, match="torch.bool"):
        columns_have_invariant_identity(
            torch.tensor([[[101, 102], [101, 102]]]),
            torch.ones((1, 2, 2), dtype=torch.int64),
            torch.ones((1, 2, 2), dtype=torch.int64),
            valid_mask=torch.full((1, 2, 2), float("nan")),
        )
    with pytest.raises(TypeError, match="torch.bool"):
        compute_fm8_partition_ids(torch.tensor([1, 1]), torch.tensor([1, 1]), valid_mask=nan_vm_1d)
    with pytest.raises(TypeError, match="torch.bool"):
        build_fm8_isolation_mask(torch.tensor([17, 17]), valid_mask=nan_vm_1d)
    with pytest.raises(TypeError, match="torch.bool"):
        infer_era_presence_and_reason(
            dataset_era=DatasetEra.DATASET_2000,
            decision_ts_ns=torch.full((1, 1, 2), TS_2020_COVID_NS, dtype=torch.int64),
            market_id=torch.ones((1, 1, 2), dtype=torch.int64),
            instrument_type=torch.ones((1, 1, 2), dtype=torch.int64),
            valid_mask=nan_vm_3d,
        )
    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=8,
            n_heads=2,
            n_kv_heads=2,
            cs_n_landmarks=4,
            cs_k_peer=2,
            cs_k_lead=1,
            enabled=True,
        )
    )
    with pytest.raises(TypeError, match="torch.bool"):
        br(
            torch.ones((1, 1, 2, 8)),
            asset_uid=torch.tensor([101, 102]),
            market_id=torch.tensor([1, 1]),
            instrument_type=torch.tensor([1, 1]),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS]),
            valid_mask=nan_vm_3d,
        )

    # Probe 9D (P1-4): 2D (B, N) sector_id & liquidity_weight broadcast cleanly in DualSSABridge!
    out_2d = br(
        torch.randn((2, 2, 3, 8), generator=torch.Generator().manual_seed(12090)),
        asset_uid=torch.tensor(
            [[[101, 102, 103], [101, 102, 103]], [[104, 105, 106], [104, 105, 106]]],
            dtype=torch.int64,
        ),
        market_id=torch.full((2, 2, 3), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full(
            (2, 2, 3), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.tensor(
            [
                [[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3],
                [[TS_2020_COVID_NS] * 3, [TS_2020_COVID_NS + DAY_NS] * 3],
            ],
            dtype=torch.int64,
        ),
        sector_id=torch.tensor([[1, 1, 2], [2, 2, 1]], dtype=torch.int64),
        liquidity_weight=torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], dtype=torch.float32),
    )
    assert out_2d.shape == (2, 2, 3, 8)
    assert bool(torch.isfinite(out_2d).all().item())
    with pytest.raises(ValueError, match="sector_id shape"):
        br(
            torch.ones((2, 2, 3, 8)),
            asset_uid=torch.tensor([101, 102, 103]),
            market_id=torch.tensor([1, 1, 1]),
            instrument_type=torch.tensor([1, 1, 1]),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS, TS_2020_COVID_NS + DAY_NS]),
            sector_id=torch.ones((5, 5), dtype=torch.int64),
        )

    # Probe 11D (P2-4): Explicit FRESH (+1) + DATA_MISSING (8) rejected in ingest & validate_batch!
    p_fresh = b_late.presence_flags.clone()
    r_bad = b_late.absent_reason.clone()
    r_bad[0, 0, 0, 0] = int(LabelAbsentReason.DATA_MISSING)
    with pytest.raises(ValueError, match="PRESENCE/REASON CONTRADICTION"):
        adapter_a.ingest(
            features=torch.zeros((1, 1, 2, 4)),
            asset_uid=torch.tensor([101, 102], dtype=torch.int64),
            market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
            instrument_type=torch.full(
                (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            presence_flags=p_fresh,
            absent_reason=r_bad,
        )
    with pytest.raises(ValueError, match="PRESENCE/REASON CONTRADICTION"):
        adapter_a.validate_batch(dc_replace(b_late, absent_reason=r_bad))

    # P2-3: Bounded LRU max_tracked_states + reset_state_provenance()
    w_lru = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        build_reference_backbone("F2", feature_dim=4, hidden_dim=8),
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        max_tracked_states=3,
        enabled=True,
    )
    for k_i in range(6):
        w_lru._record_dict_state(
            {"step": k_i},
            ((1, 1, 100 + k_i, 1),),
            (TS_2020_COVID_NS,),
            frozenset({17}),
        )
    assert len(w_lru._tracked_dict_by_full_digest) == 3
    w_lru.reset_state_provenance()
    assert len(w_lru._tracked_dict_by_full_digest) == 0
    assert len(w_lru._mac_state_by_digest) == 0


def test_pass12b_p2_1_sphere_retraction_is_extreme_tiny_orthogonal_coords_and_grads() -> None:
    """Pass 12B P2-1: Sphere retraction preserves tiny orthogonal coords & grads (||t|| > ||h||)."""
    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    cases = (
        (1.4e308, 1.5e308, 1e-300, 1.4 / math.hypot(1.4, 1.5)),  # Probe 7a1 (large branch)
        (1e100, 2e100, 1e-250, 1.0 / math.sqrt(5.0)),  # Probe 7a2 (direct branch)
        (1e-200, 1e200, 1e150, 1e-250 / 1e150),  # Super-extreme exponent shift -1329
    )
    for h0, d2, tiny, ratio in cases:
        h = torch.tensor([[h0, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        d = torch.tensor([[0.0, tiny, d2, 0.0]], dtype=torch.float64, requires_grad=True)
        out = br._apply_phase_norm_preservation(h, d)
        assert bool(torch.isfinite(out).all().item())
        exp_val = (1e-250) if h0 == 1e-200 else (ratio * tiny)
        assert abs(float(out[0, 1].item()) - exp_val) / exp_val <= 1e-12
        out[0, 1].backward()
        assert h.grad is not None and d.grad is not None
        assert bool(torch.isfinite(h.grad).all().item())
        assert bool(torch.isfinite(d.grad).all().item())
        if h0 != 1e-200:
            assert abs(float(d.grad[0, 1].item()) - ratio) / ratio <= 1e-12


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    exp_h=st.sampled_from([-200, 0, 100, 307]),
    ratio_t=st.floats(min_value=1.05, max_value=4.0, allow_nan=False, allow_infinity=False),
    tiny_offset=st.integers(min_value=-280, max_value=-180),
)
def test_pass12b_hypothesis_sphere_retraction_extreme_ratio_and_grad(
    exp_h: int,
    ratio_t: float,
    tiny_offset: int,
) -> None:
    """#1694 Bug-to-Property: Sphere retraction exact tiny-coord value & grad for ||t|| > ||h||."""
    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    h0 = (1.4 * 10.0**307) if exp_h == 307 else (1.0 * 10.0**exp_h)
    d2 = min(1.5e308, h0 * ratio_t)
    tiny = 10.0 ** max(-300, min(exp_h - 80, tiny_offset))
    h = torch.tensor([[h0, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d = torch.tensor([[0.0, tiny, d2, 0.0]], dtype=torch.float64, requires_grad=True)
    out = br._apply_phase_norm_preservation(h, d)
    assert bool(torch.isfinite(out).all().item())
    # Exact analytical ratio r_h / hypot(r_h, r_t) computed in scale-free coordinates
    r_ratio = 1.0 / math.hypot(1.0, math.hypot(d2 / h0, tiny / h0))
    exp_val = r_ratio * tiny
    assert abs(float(out[0, 1].item()) - exp_val) / exp_val <= 1e-11
    out[0, 1].backward()
    assert h.grad is not None and d.grad is not None
    assert bool(torch.isfinite(h.grad).all().item())
    assert bool(torch.isfinite(d.grad).all().item())
    assert abs(float(d.grad[0, 1].item()) - r_ratio) / r_ratio <= 1e-11


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    k=st.integers(min_value=2, max_value=4),
    collision_kind=st.sampled_from(["t_eq_n_1d", "b_eq_n_1d", "b_eq_t_1d", "t_eq_n_2d"]),
    extra_ns=st.integers(min_value=0, max_value=365 * DAY_NS),
)
def test_pass12b_hypothesis_axis_collision_and_mode_a_cutoff_properties(
    k: int,
    collision_kind: str,
    extra_ns: int,
) -> None:
    """#1694 Bug-to-Property: All 1D/2D axis collisions & Mode A post-2024 cutoffs fail closed."""

    class _BiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: torch.Tensor, bias: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + bias.mean()}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _BiasBB(),
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    if collision_kind == "t_eq_n_1d":
        b, t, n, kw_shape = 1, k, k, (k,)
    elif collision_kind == "b_eq_n_1d":
        b, t, n, kw_shape = k, 1, k, (k,)
    elif collision_kind == "b_eq_t_1d":
        b, t, n, kw_shape = k, k, k + 1, (k,)
    else:
        b, t, n, kw_shape = 1, k, k, (1, k)

    uid = torch.arange(1, n + 1, dtype=torch.int64).view(1, 1, n).expand(b, t, n).contiguous()
    mkt = torch.full((b, t, n), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((b, t, n), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec = (
        (torch.arange(t, dtype=torch.int64).view(1, t, 1) * DAY_NS + TS_2020_COVID_NS)
        .expand(b, t, n)
        .contiguous()
    )
    with pytest.raises(ValueError, match="AMBIGUOUS"):
        w(
            torch.zeros((b, t, n, 4)),
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=dec,
            backbone_kwargs={"bias": torch.zeros(kw_shape)},
        )

    adapter_a = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=4,
            enabled=True,
        )
    )
    tb = adapter_a.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        derive_horizon_validity_mask_from_batch(
            tb, n_horizons=NUM_CANONICAL_HORIZONS, cutoff_ts_ns=SEAL_CUTOFF_TS_NS + extra_ns
        )


# ===========================================================================
# 20. Astra Max Pass 13B-5FAM Surgical Closures & #1694 Bug-to-Property Suites
# ===========================================================================


def test_pass13b_p0_1_live_f5_step_matured_pub_lt_dec_zero_backward_target_leak() -> None:
    """P0-1 (Pass 13B): Live F5 step_matured never leaks dec=T20 targets into T11 when pub<dec."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(13001)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t10 = TS_2020_COVID_NS
    t11 = t10 + DAY_NS
    t20 = t10 + 10 * DAY_NS
    t21 = t20 + DAY_NS
    p4 = torch.randn((4, f5.config.prices_dim), generator=torch.Generator().manual_seed(13002))
    uid4 = torch.tensor([101, 102, 103, 104], dtype=torch.int64)
    mkt4 = torch.full((4,), int(MarketId.US), dtype=torch.int64)
    inst4 = torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec1 = torch.tensor([[[t10, t10, t20, t20]]], dtype=torch.int64)
    pub1 = torch.tensor([[[t10, t10, t10, t20]]], dtype=torch.int64)
    dec2 = torch.tensor([[[t11, t11, t21, t21]]], dtype=torch.int64)
    pub2 = torch.tensor([[[t11, t11, t21, t21]]], dtype=torch.int64)

    o1 = w(
        {"prices": p4},
        asset_uid=uid4,
        market_id=mkt4,
        instrument_type=inst4,
        decision_ts_ns=dec1,
        public_avail_ts_ns=pub1,
    )
    h_len = len(f5.config.horizons)
    y_clean = torch.full((4, h_len), 0.25)
    y_shock_future = y_clean.clone()
    y_shock_future[2] = 500.0
    y_shock_early = y_clean.clone()
    y_shock_early[0] = 50.0

    st_a = w.step_matured(o1["state"], matured_targets=y_clean)
    st_b = w.step_matured(o1["state"], matured_targets=y_shock_future)
    st_c = w.step_matured(o1["state"], matured_targets=y_shock_early)

    o2_a = w(
        {"prices": p4},
        asset_uid=uid4,
        market_id=mkt4,
        instrument_type=inst4,
        decision_ts_ns=dec2,
        public_avail_ts_ns=pub2,
        backbone_kwargs={"state": st_a},
    )
    o2_b = w(
        {"prices": p4},
        asset_uid=uid4,
        market_id=mkt4,
        instrument_type=inst4,
        decision_ts_ns=dec2,
        public_avail_ts_ns=pub2,
        backbone_kwargs={"state": st_b},
    )
    o2_c = w(
        {"prices": p4},
        asset_uid=uid4,
        market_id=mkt4,
        instrument_type=inst4,
        decision_ts_ns=dec2,
        public_avail_ts_ns=pub2,
        backbone_kwargs={"state": st_c},
    )
    assert float((o2_a["v15_hidden"][:2] - o2_b["v15_hidden"][:2]).abs().max().item()) == 0.0
    assert float((o2_a["v15_hidden"][:2] - o2_c["v15_hidden"][:2]).abs().max().item()) > 0.0
    assert float((o2_a["v15_hidden"][2:] - o2_b["v15_hidden"][2:]).abs().max().item()) > 0.0


def test_pass13b_p0_2_step_matured_extra_kwargs_fm8_sliced_and_containers_rejected() -> None:
    """P0-2 (Pass 13B): step_matured slices extra_kwargs/matured_preds & rejects containers."""
    from collections import deque
    from types import SimpleNamespace

    class _StepExtraBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, batch: dict[str, Any], *, state: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            x = batch["prices"]
            bias = state["m_bias"] if (state is not None and "m_bias" in state) else torch.zeros(1)
            return {"final_hidden": x + bias, "state": {"m_bias": bias.detach().clone()}}

        def step_matured(
            self,
            state: dict[str, Any],
            *,
            matured_targets: torch.Tensor,
            matured_preds: torch.Tensor | None = None,
            extra_bias: torch.Tensor | None = None,
            keep_grad: bool = False,
            **_: Any,
        ) -> dict[str, Any]:
            val = matured_targets.mean().view(1)
            if matured_preds is not None:
                val = val + matured_preds.mean().view(1)
            if extra_bias is not None:
                val = val + extra_bias.mean().view(1)
            return {"m_bias": val if keep_grad else val.detach()}

    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        _StepExtraBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    uid = torch.tensor([101, 201], dtype=torch.int64)
    mkt = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    o1 = w(
        {"prices": torch.zeros((2, 4))},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    st_mat = w.step_matured(
        o1["state"],
        matured_targets=torch.zeros((2, 1)),
        matured_preds=torch.tensor([[[5.0], [0.0]]]),
        extra_bias=torch.tensor([100.0, 0.0]),
    )
    o2 = w(
        {"prices": torch.zeros((2, 4))},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_mat},
    )
    h2 = o2["final_hidden"]
    assert float(h2[1].abs().max().item()) == 0.0
    assert abs(float(h2[0, 0].item()) - 105.0) < 1e-5

    # N == H square matured_preds (2, 2) must slice cleanly as known unary asset tensor
    st_sq = w.step_matured(
        o1["state"],
        matured_targets=torch.zeros((2, 2)),
        matured_preds=torch.tensor([[10.0, 10.0], [0.0, 0.0]]),
    )
    o2_sq = w(
        {"prices": torch.zeros((2, 4))},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS + DAY_NS], dtype=torch.int64),
        backbone_kwargs={"state": st_sq},
    )
    assert float(o2_sq["final_hidden"][1].abs().max().item()) == 0.0

    # Unsupported tensor-bearing containers in extra_kwargs MUST fail closed
    for bad_container in (
        SimpleNamespace(bias=torch.tensor([100.0, 0.0])),
        {torch.tensor([100.0, 0.0])},
        deque([torch.tensor([100.0, 0.0])]),
    ):
        with pytest.raises(ValueError, match="UNSUPPORTED TENSOR-BEARING KWARG CONTAINER"):
            w.step_matured(
                o1["state"],
                matured_targets=torch.zeros((2, 1)),
                extra_bias=bad_container,
            )


def test_pass13b_p0_3_p2_2_nested_tracked_and_forged_mac_states_blocked_everywhere() -> None:
    """P0-3 + P2-2 (Pass 13B): Nested tracked/forged MACState blocked across B=1,T=1/T=2/padding."""
    from dataclasses import dataclass
    from types import SimpleNamespace

    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.mac import TitansMAC

    @dataclass
    class _DCBox:
        st: Any

    class _SlottedBox:
        __slots__ = ("st",)

        def __init__(self, st: Any) -> None:
            self.st = st

    class _MacBoxBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mac = TitansMAC(
                MACConfig(
                    memory=MemoryConfig(dim=8, depth=1, max_batch=2, max_tokens=2),
                    heads=2,
                    persistent_tokens=1,
                    max_segment=2,
                    parameter_seed=13003,
                ),
                dtype=torch.float32,
            )
            self.hidden_dim = 8

        def initial_state(self, batch_size: int, differentiable: bool = False) -> Any:
            return self.mac.initial_state(batch_size, differentiable=differentiable)

        def forward(
            self,
            x: torch.Tensor,
            state: Any = None,
            *,
            box: Any = None,
            differentiable: bool = False,
        ) -> tuple[torch.Tensor, Any]:
            if x.ndim == 4:
                return x, state
            if isinstance(state, list):
                state = state[0]
            elif box is not None:
                if isinstance(box, list):
                    state = box[0]
                elif isinstance(box, dict):
                    state = box["m"]
                else:
                    state = box.st
            return self.mac(x, state, differentiable=differentiable)

    bb = _MacBoxBB()
    w = create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        bb,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=8,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t10 = TS_2020_COVID_NS
    t20 = t10 + 10 * DAY_NS
    seg = torch.randn((1, 1, 8), generator=torch.Generator().manual_seed(13004))
    st0 = bb.initial_state(1)
    us_uid = torch.tensor([101], dtype=torch.int64)
    us_mkt = torch.tensor([int(MarketId.US)], dtype=torch.int64)
    us_inst = torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64)
    cn_uid = torch.tensor([201], dtype=torch.int64)
    cn_mkt = torch.tensor([int(MarketId.CN)], dtype=torch.int64)
    cn_inst = torch.tensor([int(InstrumentType.SINGLE_STOCK_CN)], dtype=torch.int64)

    out_cn = w(
        seg,
        st0,
        asset_uid=cn_uid,
        market_id=cn_mkt,
        instrument_type=cn_inst,
        decision_ts_ns=torch.tensor([t20], dtype=torch.int64),
    )
    st_cn_t20 = out_cn["backbone_state"]

    out_us = w(
        seg,
        st0,
        asset_uid=us_uid,
        market_id=us_mkt,
        instrument_type=us_inst,
        decision_ts_ns=torch.tensor([t20], dtype=torch.int64),
    )
    st_us_t20 = out_us["backbone_state"]

    # (a) Nested tracked CN@T20 MACState in list/dict into US@T10 MUST fail closed
    for nested_cn in ([st_cn_t20], {"m": st_cn_t20}):
        with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
            w(
                seg,
                st0,
                asset_uid=us_uid,
                market_id=us_mkt,
                instrument_type=us_inst,
                decision_ts_ns=torch.tensor([t10], dtype=torch.int64),
                backbone_kwargs={"box": nested_cn},
            )

    # (b) Nested tracked US@T20 MACState in positional arg into US@T10 MUST fail closed
    with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
        w(
            seg,
            [st_us_t20],
            asset_uid=us_uid,
            market_id=us_mkt,
            instrument_type=us_inst,
            decision_ts_ns=torch.tensor([t10], dtype=torch.int64),
        )

    # (c) Forged zero-step MACState wrapped in SimpleNamespace / @dataclass / slotted class
    forged = bb.initial_state(1)
    with torch.no_grad():
        forged.memory.weights[0].fill_(5.0)

    for box_obj in (SimpleNamespace(st=forged), _DCBox(st=forged), _SlottedBox(st=forged)):
        with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
            w(
                seg,
                st0,
                asset_uid=us_uid,
                market_id=us_mkt,
                instrument_type=us_inst,
                decision_ts_ns=torch.tensor([t10], dtype=torch.int64),
                backbone_kwargs={"box": box_obj},
            )
        with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
            w(
                torch.zeros((1, 2, 2, 8)),
                asset_uid=torch.tensor([101, 102], dtype=torch.int64),
                market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
                instrument_type=torch.full(
                    (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor([[[t10, t10], [t20, t20]]], dtype=torch.int64),
                backbone_kwargs={"box": box_obj},
            )
        # P2-2: All-padding call MUST ALSO reject nested forged MACState!
        with pytest.raises(ValueError, match="UNTRACKED NON-INITIAL MAC_STATE VIOLATION"):
            w(
                torch.zeros((2, 8)),
                asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
                market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
                instrument_type=torch.full(
                    (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor([t10], dtype=torch.int64),
                backbone_kwargs={"box": box_obj},
            )


def test_pass13b_p0_4_path2b_3d_1tn_and_2d_bn_mapping_isolation_and_fail_closed() -> None:
    """P0-4 (Pass 13B): Path 2B (1,T,N) w_prev/asset_ids slices causally; (B,N) fails closed."""
    seen_asset_ids: list[list[int]] = []

    class _WPrevMapBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
            p = batch["prices"]
            wp = batch["w_prev"]
            if "asset_ids" in batch:
                seen_asset_ids.append(
                    sorted({int(v) for v in batch["asset_ids"].reshape(-1).tolist()})
                )
            return {"final_hidden": p + wp.mean()}

    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        _WPrevMapBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t0 = TS_2020_COVID_NS
    t1 = t0 + DAY_NS
    # (a) B=1, T=2, N=2 with 3D prices (2,2,4) (orig_ndim=3) and 3D (1,2,2) w_prev & asset_ids
    uid_122 = torch.tensor([101, 201], dtype=torch.int64)
    mkt_122 = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    inst_122 = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    dec_122 = torch.tensor([[[t0, t0], [t1, t1]]], dtype=torch.int64)
    w_prev_122 = torch.tensor([[[0.0, 0.0], [7.0, 13.0]]], dtype=torch.float32)
    aids_122 = torch.tensor([[[101, 201], [101, 201]]], dtype=torch.int64)

    out = w(
        {"prices": torch.zeros((2, 2, 4)), "w_prev": w_prev_122, "asset_ids": aids_122},
        asset_uid=uid_122,
        market_id=mkt_122,
        instrument_type=inst_122,
        decision_ts_ns=dec_122,
    )
    h = out["final_hidden"]
    assert float(h[0, 0].abs().max().item()) == 0.0
    assert float(h[0, 1].abs().max().item()) == 0.0
    assert abs(float(h[1, 0, 0].item()) - 3.5) < 1e-6
    assert abs(float(h[1, 1, 0].item()) - 6.5) < 1e-6
    assert all(ids in ([101], [201]) for ids in seen_asset_ids)

    # (b) B=2, T=1, N=2 and B=2, T=2, N=2 with ambiguous 2D (B=2, N=2) w_prev MUST fail closed!
    w_prev_22 = torch.tensor([[100.0, 100.0], [0.0, 0.0]], dtype=torch.float32)
    for t_len, dec_bt in (
        (1, torch.full((2, 1, 2), t0, dtype=torch.int64)),
        (2, torch.tensor([[[t0, t0], [t1, t1]], [[t0, t0], [t1, t1]]], dtype=torch.int64)),
    ):
        with pytest.raises(ValueError, match="PREBUILT BATCH MISMATCH|AMBIGUOUS"):
            w(
                {"prices": torch.zeros((2, t_len, 2, 4)), "w_prev": w_prev_22},
                asset_uid=uid_122.view(1, 1, 2).expand(2, t_len, 2).contiguous(),
                market_id=mkt_122.view(1, 1, 2).expand(2, t_len, 2).contiguous(),
                instrument_type=inst_122.view(1, 1, 2).expand(2, t_len, 2).contiguous(),
                decision_ts_ns=dec_bt,
            )


def test_pass13b_p0_5_kwarg_container_smuggling_and_3d_b_eq_t_rejected() -> None:
    """P0-5 (Pass 13B): SimpleNamespace/set/frozenset/deque kwargs & 3D (B==T,N,F) fail closed."""
    from collections import deque
    from types import SimpleNamespace

    class _BoxKwargBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, x: torch.Tensor, *, box: Any = None, bias: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            if bias is not None:
                return {"final_hidden": x + bias.mean()}
            if isinstance(box, SimpleNamespace):
                return {"final_hidden": x + box.bias.mean()}
            return {"final_hidden": x + next(iter(box)).mean()}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _BoxKwargBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t0 = TS_2020_COVID_NS
    t1 = t0 + DAY_NS
    smuggle_t = torch.tensor([7.0, 0.0], dtype=torch.float32)
    containers = (
        SimpleNamespace(bias=smuggle_t),
        {smuggle_t},
        frozenset({smuggle_t}),
        deque([smuggle_t]),
    )
    # 1. FM-8 multi-market B=1, T=1
    for c_obj in containers:
        with pytest.raises(ValueError, match="UNSUPPORTED TENSOR-BEARING KWARG CONTAINER"):
            w(
                torch.zeros((2, 4)),
                asset_uid=torch.tensor([1, 2], dtype=torch.int64),
                market_id=torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64),
                instrument_type=torch.tensor(
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                    dtype=torch.int64,
                ),
                decision_ts_ns=torch.tensor([t0], dtype=torch.int64),
                backbone_kwargs={"box": c_obj},
            )
    # 2. Temporal T=2, N=3
    for c_obj in containers:
        with pytest.raises(ValueError, match="UNSUPPORTED TENSOR-BEARING KWARG CONTAINER"):
            w(
                torch.zeros((1, 2, 3, 4)),
                asset_uid=torch.tensor([1, 2, 3], dtype=torch.int64),
                market_id=torch.full((3,), int(MarketId.US), dtype=torch.int64),
                instrument_type=torch.full(
                    (3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor([[[t0, t0, t0], [t1, t1, t1]]], dtype=torch.int64),
                backbone_kwargs={"box": c_obj},
            )
    # 3. Batch B=2, N=3
    for c_obj in containers:
        with pytest.raises(ValueError, match="UNSUPPORTED TENSOR-BEARING KWARG CONTAINER"):
            w(
                torch.zeros((2, 1, 3, 4)),
                asset_uid=torch.tensor([1, 2, 3], dtype=torch.int64),
                market_id=torch.full((3,), int(MarketId.US), dtype=torch.int64),
                instrument_type=torch.full(
                    (3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.full((2, 1, 3), t0, dtype=torch.int64),
                backbone_kwargs={"box": c_obj},
            )
    # 4. 3D (B==T=2, N=3, F=4) ambiguity MUST fail closed!
    bias_234 = torch.zeros((2, 3, 4), dtype=torch.float32)
    bias_234[0] = 7.0
    with pytest.raises(ValueError, match="AMBIGUOUS BATCH/TEMPORAL KWARG LAYOUT"):
        w(
            torch.zeros((2, 2, 3, 4)),
            asset_uid=torch.tensor([1, 2, 3], dtype=torch.int64),
            market_id=torch.full((3,), int(MarketId.US), dtype=torch.int64),
            instrument_type=torch.full(
                (3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
            ),
            decision_ts_ns=torch.tensor(
                [[[t0, t0, t0], [t1, t1, t1]], [[t0, t0, t0], [t1, t1, t1]]],
                dtype=torch.int64,
            ),
            backbone_kwargs={"bias": bias_234},
        )


def test_pass13b_p0_6_set_and_frozenset_inplace_tensor_cache_zero_bleed() -> None:
    """P0-6 (Pass 13B): set/frozenset (direct, tuple, frozen dataclass) tensor caches stay 0.0."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FrozenTensorBox:
        t: torch.Tensor

    class _HashedCacheBB(nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.hidden_dim = 4
            self.mode = mode
            t0 = torch.zeros(1)
            if mode == "set":
                self.cache: Any = {t0}
            elif mode == "frozenset":
                self.cache = frozenset({t0})
            elif mode == "set_tuple":
                self.cache = {(t0,)}
            elif mode == "frozenset_tuple":
                self.cache = frozenset({(t0,)})
            else:
                self.cache = {_FrozenTensorBox(t=t0)}

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            elem = next(iter(self.cache))
            if isinstance(elem, tuple):
                t = elem[0]
            elif isinstance(elem, _FrozenTensorBox):
                t = elem.t
            else:
                t = elem
            out = x + t
            t.copy_(x.mean().detach().view(1))
            return {"final_hidden": out}

    x_mm = torch.tensor([[7.0] * 4, [0.0] * 4], dtype=torch.float32)
    uid = torch.tensor([1, 2], dtype=torch.int64)
    mkt = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    for mode in ("set", "frozenset", "set_tuple", "frozenset_tuple", "set_frozen_dc"):
        w = create_v15_family_adapter(
            "F2",
            DatasetEra.DATASET_2000,
            _HashedCacheBB(mode),
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=4,
            n_heads=2,
            n_kv_heads=2,
            enabled=True,
        )
        out = w(
            x_mm,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        )
        assert float(out["final_hidden"][1].abs().max().item()) == 0.0


def test_pass13b_p1_1_live_f5_n12_and_n4_session_keys_preserved_across_unequal_clocks() -> None:
    """P1-1 (Pass 13B): _SESSION_LEVEL_STATE_KEYS never truncated/dropped when N == 12 or N == 4."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(13011)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    w_f5 = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t10 = TS_2020_COVID_NS
    t11 = t10 + DAY_NS
    t21 = t10 + 11 * DAY_NS

    # N=12 (last_regime_vec dim=12): equal Step 1 -> unequal Step 2 ([6, 6]) & unequal Step 1
    p12 = torch.randn((12, f5.config.prices_dim), generator=torch.Generator().manual_seed(13012))
    uid12 = torch.arange(1, 13, dtype=torch.int64)
    mkt12 = torch.full((12,), int(MarketId.US), dtype=torch.int64)
    inst12 = torch.full((12,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec12_u = torch.tensor([[[t11] * 6 + [t21] * 6]], dtype=torch.int64)

    o12_1 = w_f5(
        {"prices": p12},
        asset_uid=uid12,
        market_id=mkt12,
        instrument_type=inst12,
        decision_ts_ns=torch.tensor([t10], dtype=torch.int64),
    )
    o12_2 = w_f5(
        {"prices": p12},
        asset_uid=uid12,
        market_id=mkt12,
        instrument_type=inst12,
        decision_ts_ns=dec12_u,
        public_avail_ts_ns=dec12_u,
        backbone_kwargs={"state": o12_1["state"]},
    )
    assert tuple(o12_2["state"]["last_regime_vec"].shape) == (12,)
    assert tuple(o12_2["state"]["last_tool_loads"].shape) == (4,)

    o12_u1 = w_f5(
        {"prices": p12},
        asset_uid=uid12,
        market_id=mkt12,
        instrument_type=inst12,
        decision_ts_ns=dec12_u,
        public_avail_ts_ns=dec12_u,
    )
    assert tuple(o12_u1["state"]["last_regime_vec"].shape) == (12,)
    assert tuple(o12_u1["state"]["last_tool_loads"].shape) == (4,)

    # N=4 (matches last_tool_loads dim=4): custom _SessionDim4BB equal -> unequal succeeds!
    class _SessionDim4BB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, batch: dict[str, Any], *, state: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            x = batch["prices"]
            loads = (
                state["last_tool_loads"]
                if (state is not None and "last_tool_loads" in state)
                else torch.ones(4)
            )
            assert tuple(loads.shape) == (4,)
            return {
                "final_hidden": x + loads.mean(),
                "state": {"last_tool_loads": loads + 0.1},
            }

    w4 = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        _SessionDim4BB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    uid4 = torch.arange(1, 5, dtype=torch.int64)
    mkt4 = torch.full((4,), int(MarketId.US), dtype=torch.int64)
    inst4 = torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec4_u = torch.tensor([[[t11, t11, t21, t21]]], dtype=torch.int64)
    s4_1 = w4(
        {"prices": torch.zeros((4, 4))},
        asset_uid=uid4,
        market_id=mkt4,
        instrument_type=inst4,
        decision_ts_ns=torch.tensor([t10], dtype=torch.int64),
    )
    s4_2 = w4(
        {"prices": torch.zeros((4, 4))},
        asset_uid=uid4,
        market_id=mkt4,
        instrument_type=inst4,
        decision_ts_ns=dec4_u,
        public_avail_ts_ns=dec4_u,
        backbone_kwargs={"state": s4_1["state"]},
    )
    assert tuple(s4_2["state"]["last_tool_loads"].shape) == (4,)


def test_pass13b_p1_2_panel_aligned_kwarg_normal_swapped_and_raw_pairwise_fail_closed() -> None:
    """P1-2 (Pass 13B/#2051): PanelAlignedKwarg unlocks T==N/B==N; raw pairwise fails closed."""
    from types import SimpleNamespace

    seen_types: list[type] = []

    class _AddBiasBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, x: torch.Tensor, *, bias: torch.Tensor) -> dict[str, torch.Tensor]:
            seen_types.append(type(bias))
            assert isinstance(bias, torch.Tensor)
            return {"final_hidden": x + bias}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _AddBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t0 = TS_2020_COVID_NS
    t1 = t0 + DAY_NS
    dec_122 = torch.tensor([[[t0, t0], [t1, t1]]], dtype=torch.int64)
    # 1. Swapped-column (1, 2, 2, 4) panel (T == N == 2): US=101, CN=201 swap columns at t=1!
    uid_sw = torch.tensor([[[101, 201], [201, 101]]], dtype=torch.int64)
    mkt_sw = torch.tensor(
        [[[int(MarketId.US), int(MarketId.CN)], [int(MarketId.CN), int(MarketId.US)]]],
        dtype=torch.int64,
    )
    inst_sw = torch.tensor(
        [
            [
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
                [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            ]
        ],
        dtype=torch.int64,
    )
    bias_1224 = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
    bias_1224[0, 0, 0] = 1.0  # t0 US
    bias_1224[0, 0, 1] = 2.0  # t0 CN
    bias_1224[0, 1, 0] = 30.0  # t1 CN
    bias_1224[0, 1, 1] = 40.0  # t1 US

    # Raw untyped (1, 2, 2, 4) STILL fails closed (preserving Pass 6B pairwise security)
    # and explicitly instructs PanelAlignedKwarg!
    with pytest.raises(ValueError, match="PanelAlignedKwarg"):
        w(
            torch.zeros((1, 2, 2, 4)),
            asset_uid=uid_sw,
            market_id=mkt_sw,
            instrument_type=inst_sw,
            decision_ts_ns=dec_122,
            backbone_kwargs={"bias": bias_1224},
        )

    # Wrapped PanelAlignedKwarg succeeds on swapped-column (1, 2, 2, 4) with 0.000e+00 leak!
    out_sw = w(
        torch.zeros((1, 2, 2, 4)),
        asset_uid=uid_sw,
        market_id=mkt_sw,
        instrument_type=inst_sw,
        decision_ts_ns=dec_122,
        backbone_kwargs={"bias": PanelAlignedKwarg(bias_1224)},
    )
    h_sw = out_sw["final_hidden"]
    assert abs(float(h_sw[0, 0, 0, 0].item()) - 1.0) < 1e-6
    assert abs(float(h_sw[0, 0, 1, 0].item()) - 2.0) < 1e-6
    assert abs(float(h_sw[0, 1, 0, 0].item()) - 30.0) < 1e-6
    assert abs(float(h_sw[0, 1, 1, 0].item()) - 40.0) < 1e-6
    assert all(tp is torch.Tensor for tp in seen_types)

    # 2. Invariant (1, 2, 2, 4), (2, 1, 2, 4) (B == N), and fast single-market (1, 1, 2, 4)
    uid_inv = torch.tensor([101, 201], dtype=torch.int64)
    mkt_inv = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    inst_inv = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    out_inv = w(
        torch.zeros((1, 2, 2, 4)),
        asset_uid=uid_inv,
        market_id=mkt_inv,
        instrument_type=inst_inv,
        decision_ts_ns=dec_122,
        backbone_kwargs={"bias": PanelAlignedKwarg(bias_1224)},
    )
    assert abs(float(out_inv["final_hidden"][0, 1, 0, 0].item()) - 30.0) < 1e-6

    bias_2124 = torch.zeros((2, 1, 2, 4), dtype=torch.float32)
    bias_2124[0, 0, 0] = 11.0
    bias_2124[1, 0, 1] = 22.0
    out_bn = w(
        torch.zeros((2, 1, 2, 4)),
        asset_uid=uid_inv,
        market_id=mkt_inv,
        instrument_type=inst_inv,
        decision_ts_ns=torch.full((2, 1, 2), t0, dtype=torch.int64),
        backbone_kwargs={"bias": PanelAlignedKwarg(bias_2124)},
    )
    h_bn = out_bn["final_hidden"]
    assert abs(float(h_bn[0, 0, 0, 0].item()) - 11.0) < 1e-6
    assert float(h_bn[1, 0, 0, 0].item()) == 0.0
    assert abs(float(h_bn[1, 0, 1, 0].item()) - 22.0) < 1e-6

    # Fast single-market B=1, T=1 & enabled=False passthrough both unwrap cleanly to Tensor!
    out_fast = w(
        torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([t0], dtype=torch.int64),
        backbone_kwargs={"bias": PanelAlignedKwarg(torch.full((1, 1, 2, 4), 3.0))},
    )
    assert abs(float(out_fast["final_hidden"][0, 0, 0, 0].item()) - 3.0) < 1e-6

    w_off = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _AddBiasBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=False,
    )
    out_off = w_off(
        torch.zeros((1, 2, 2, 4)),
        backbone_kwargs={"bias": PanelAlignedKwarg(bias_1224)},
    )
    assert torch.equal(out_off["final_hidden"], bias_1224)

    # 3. Fail-closed validation on malformed PanelAlignedKwarg payloads
    with pytest.raises(TypeError):
        PanelAlignedKwarg([1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="MALFORMED PanelAlignedKwarg"):
        PanelAlignedKwarg(torch.zeros((2, 2)))
    with pytest.raises(TypeError, match="IEEE FP32/FP64|float32 or float64"):
        PanelAlignedKwarg(torch.zeros((1, 2, 2, 4), dtype=torch.float16))
    with pytest.raises(TypeError, match="IEEE FP32/FP64|float32 or float64"):
        PanelAlignedKwarg(torch.zeros((1, 2, 2, 4), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="NON-FINITE PanelAlignedKwarg"):
        PanelAlignedKwarg(torch.full((1, 2, 2, 4), float("nan")))

    # Tail-axis 3: == N (1, 2, 2, 2) MUST STILL fail closed!
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(
            torch.zeros((1, 2, 2, 4)),
            asset_uid=uid_sw,
            market_id=mkt_sw,
            instrument_type=inst_sw,
            decision_ts_ns=dec_122,
            backbone_kwargs={"bias": PanelAlignedKwarg(torch.zeros((1, 2, 2, 2)))},
        )
    # Timeless (1, 1, 2, 4) on swapped-column panel MUST fail closed!
    with pytest.raises(ValueError, match="SWAPPED-COLUMN TIMELESS ASSET KWARG VIOLATION"):
        w(
            torch.zeros((1, 2, 2, 4)),
            asset_uid=uid_sw,
            market_id=mkt_sw,
            instrument_type=inst_sw,
            decision_ts_ns=dec_122,
            backbone_kwargs={"bias": PanelAlignedKwarg(torch.zeros((1, 1, 2, 4)))},
        )
    # Wrong leading dims (1, 3, 2, 4) & post-init in-place NaN mutation & smuggled SimpleNamespace
    with pytest.raises(ValueError, match="MALFORMED PanelAlignedKwarg"):
        w(
            torch.zeros((1, 2, 2, 4)),
            asset_uid=uid_inv,
            market_id=mkt_inv,
            instrument_type=inst_inv,
            decision_ts_ns=dec_122,
            backbone_kwargs={"bias": PanelAlignedKwarg(torch.zeros((1, 3, 2, 4)))},
        )
    mut_t = torch.zeros((1, 2, 2, 4))
    wrapped_mut = PanelAlignedKwarg(mut_t)
    mut_t[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE PanelAlignedKwarg"):
        w(
            torch.zeros((1, 2, 2, 4)),
            asset_uid=uid_inv,
            market_id=mkt_inv,
            instrument_type=inst_inv,
            decision_ts_ns=dec_122,
            backbone_kwargs={"bias": wrapped_mut},
        )
    with pytest.raises(ValueError, match="UNSUPPORTED TENSOR-BEARING KWARG CONTAINER"):
        w(
            torch.zeros((1, 2, 2, 4)),
            asset_uid=uid_inv,
            market_id=mkt_inv,
            instrument_type=inst_inv,
            decision_ts_ns=dec_122,
            backbone_kwargs={"bias": SimpleNamespace(b=PanelAlignedKwarg(bias_1224))},
        )


def test_pass13b_p1_3_step_matured_strict_ieee_dtype_and_matured_batch_validation() -> None:
    """P1-3 (Pass 13B): step_matured enforces #1934 IEEE FP32/FP64 & matured_batch checks."""

    class _MatBatchBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, batch: dict[str, Any], *, state: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            x = batch["prices"]
            v = state["v"] if (state is not None and "v" in state) else torch.zeros(1)
            return {"final_hidden": x + v, "state": {"v": v.detach().clone()}}

        def step_matured(
            self,
            state: dict[str, Any],
            *,
            matured_batch: dict[str, Any] | None = None,
            matured_targets: torch.Tensor,
            **_: Any,
        ) -> dict[str, Any]:
            v = matured_targets.mean().view(1)
            if matured_batch is not None and "prices" in matured_batch:
                v = v + matured_batch["prices"].mean().view(1)
            return {"v": v.detach()}

    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        _MatBatchBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        reject_any_nonfinite=True,
        enabled=True,
    )
    uid = torch.tensor([101, PADDING_ASSET_UID], dtype=torch.int64)
    mkt = torch.tensor([int(MarketId.US), int(MarketId.US)], dtype=torch.int64)
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
        dtype=torch.int64,
    )
    o1 = w(
        {"prices": torch.zeros((2, 4))},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    y_ok = torch.zeros((2, 1), dtype=torch.float32)

    # 1. float16, bfloat16, bool matured_targets rejected (#1934!)
    for bad_y in (y_ok.half(), y_ok.to(torch.bfloat16), torch.ones((2, 1), dtype=torch.bool)):
        with pytest.raises(TypeError, match="IEEE FP32/FP64|float32 or float64"):
            w.step_matured(o1["state"], matured_targets=bad_y)

    # 2. Padding-row NaN rejected when reject_any_nonfinite=True
    y_pad_nan = torch.tensor([[0.0], [float("nan")]], dtype=torch.float32)
    with pytest.raises(ValueError, match="NON-FINITE MATURED INPUT"):
        w.step_matured(o1["state"], matured_targets=y_pad_nan)

    # 3. matured_batch NaN, float16, unauthorized key, spoofed asset_ids rejected!
    with pytest.raises(ValueError, match="NON-FINITE MATURED INPUT"):
        w.step_matured(
            o1["state"],
            matured_batch={"prices": torch.full((2, 4), float("nan"))},
            matured_targets=y_ok,
        )
    with pytest.raises(TypeError, match="IEEE FP32/FP64|float32 or float64"):
        w.step_matured(
            o1["state"],
            matured_batch={"prices": torch.zeros((2, 4), dtype=torch.float16)},
            matured_targets=y_ok,
        )
    with pytest.raises(ValueError, match="unauthorized matured_batch key"):
        w.step_matured(
            o1["state"],
            matured_batch={"secret_future_leak": torch.ones((2, 4))},
            matured_targets=y_ok,
        )
    with pytest.raises(ValueError, match="STATE ENTITY MISMATCH"):
        w.step_matured(
            o1["state"],
            matured_batch={"prices": torch.zeros((2, 4)), "asset_ids": torch.tensor([999, -1])},
            matured_targets=y_ok,
        )
    with pytest.raises(ValueError, match="STATE ENTITY MISMATCH"):
        w.step_matured(
            o1["state"],
            matured_targets=y_ok,
            asset_ids=torch.tensor([101, 202], dtype=torch.int64),
        )


def test_pass13b_p1_4_live_f5_train_keep_grad_and_wrapper_detach_state_bptt() -> None:
    """P1-4 (Pass 13B): Live F5 .train() keep_grad=True + wrapper.detach_state Step 2 backward."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(13014)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).train()
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t10 = TS_2020_COVID_NS
    t11 = t10 + DAY_NS
    p_base = torch.randn((4, f5.config.prices_dim), generator=torch.Generator().manual_seed(13015))
    uid = torch.tensor([101, 102, 201, 202], dtype=torch.int64)
    mkt = torch.tensor(
        [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
        dtype=torch.int64,
    )
    inst = torch.tensor(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.SINGLE_STOCK_CN),
        ],
        dtype=torch.int64,
    )
    y_mat = torch.full((4, len(f5.config.horizons)), 0.25)

    p1 = p_base.clone().requires_grad_(True)
    o1 = w(
        {"prices": p1},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=torch.tensor([t10], dtype=torch.int64),
    )
    st_mat = w.step_matured(o1["state"], matured_targets=y_mat, keep_grad=True)
    o1["v15_hidden"].sum().backward()
    assert p1.grad is not None and bool(torch.isfinite(p1.grad).all().item())

    st_det = w.detach_state(st_mat)
    p2 = p_base.clone().requires_grad_(True)
    o2 = w(
        {"prices": p2},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=torch.tensor([t11], dtype=torch.int64),
        backbone_kwargs={"state": st_det},
    )
    o2["v15_hidden"].sum().backward()
    assert p2.grad is not None and bool(torch.isfinite(p2.grad).all().item())


def test_pass13b_p1_5_python_float_and_complex_nonfinite_scalars_rejected() -> None:
    """P1-5 (Pass 13B): Python float('nan')/float('inf')/complex NaN Mapping scalars fail closed."""

    class _AuxScalarBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
            return {"final_hidden": batch["prices"] + float(batch.get("ne_signal", 0.0))}

    w = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_2000,
        _AuxScalarBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    uid = torch.tensor([101, 102], dtype=torch.int64)
    mkt = torch.full((2,), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    for bad_scalar in (float("nan"), float("inf"), float("-inf"), complex(float("nan"), 0.0)):
        with pytest.raises(ValueError, match="NON-FINITE"):
            w(
                {"prices": torch.zeros((2, 4)), "ne_signal": bad_scalar},
                asset_uid=uid,
                market_id=mkt,
                instrument_type=inst,
                decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            )


def test_pass13b_p2_1_sphere_retraction_multi_coord_near_dbl_max_backward_and_gradcheck() -> None:
    """P2-1 (Pass 13B): Closed-form scale-free sphere retraction VJP finite at near-DBL_MAX."""
    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    # 1. Exact torch.autograd.gradcheck on generic FP64 inputs
    h_gc = torch.tensor([[1.3, -0.7, 0.5, 2.1]], dtype=torch.float64, requires_grad=True)
    d_gc = torch.tensor([[-0.4, 1.2, -0.8, 0.6]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        br._apply_phase_norm_preservation, (h_gc, d_gc), eps=1e-6, atol=1e-9, rtol=1e-8
    )

    # 2. Exact Probe D1a: h=(1.5e308, 1.5e308, 0, 0), d=(0, 0, 1.6e308, 1.6e308), out.backward(ones)
    h1 = torch.tensor([[1.5e308, 1.5e308, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d1 = torch.tensor([[0.0, 0.0, 1.6e308, 1.6e308]], dtype=torch.float64, requires_grad=True)
    out1 = br._apply_phase_norm_preservation(h1, d1)
    assert bool(torch.isfinite(out1).all().item())
    out1.backward(torch.ones_like(out1))
    assert h1.grad is not None and d1.grad is not None
    assert bool(torch.isfinite(h1.grad).all().item())
    assert bool(torch.isfinite(d1.grad).all().item())

    # Compare against exact O(1) scale-invariant reference
    h_ref = torch.tensor([[1.5, 1.5, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d_ref = torch.tensor([[0.0, 0.0, 1.6, 1.6]], dtype=torch.float64, requires_grad=True)
    out_ref = br._apply_phase_norm_preservation(h_ref, d_ref)
    out_ref.backward(torch.ones_like(out_ref))
    assert h_ref.grad is not None and d_ref.grad is not None
    assert float((h1.grad - h_ref.grad).abs().max().item()) <= 1e-13
    assert float((d1.grad - d_ref.grad).abs().max().item()) <= 1e-13

    # 3. Exact Probe D1b: h=(1.4e308, 0, 0, 0), d=(0, 1e-300, 1.0e308, 0), out.backward(ones)
    h2 = torch.tensor([[1.4e308, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d2 = torch.tensor([[0.0, 1e-300, 1.0e308, 0.0]], dtype=torch.float64, requires_grad=True)
    out2 = br._apply_phase_norm_preservation(h2, d2)
    assert bool(torch.isfinite(out2).all().item())
    out2.backward(torch.ones_like(out2))
    assert h2.grad is not None and d2.grad is not None
    assert bool(torch.isfinite(h2.grad).all().item())
    assert bool(torch.isfinite(d2.grad).all().item())

    # 4. Exponent-separated alpha_cos + grad_out: h=(1e-200,0), d=(1e200,1e-200), g=(0,1e-200)
    h3 = torch.tensor([[1e-200, 0.0]], dtype=torch.float64, requires_grad=True)
    d3 = torch.tensor([[1e200, 1e-200]], dtype=torch.float64, requires_grad=True)
    out3 = br._apply_phase_norm_preservation(h3, d3)
    out3.backward(torch.tensor([[0.0, 1e-200]], dtype=torch.float64))
    assert h3.grad is not None and d3.grad is not None
    assert bool(torch.isfinite(h3.grad).all().item())
    assert bool(torch.isfinite(d3.grad).all().item())


def test_pass13b_p2_3_stale_pit_with_era_absent_reason_rejected() -> None:
    """P2-3 (Pass 13B): STALE_PIT (0) paired with LabelAbsentReason.ERA_ABSENT (6) fails closed."""
    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=4,
            enabled=True,
        )
    )
    valid_tb = adapter.ingest(
        features=torch.zeros((1, 1, 2, 4)),
        asset_uid=torch.tensor([101, 102], dtype=torch.int64),
        market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    pres = valid_tb.presence_flags.clone()
    reas = valid_tb.absent_reason.clone()
    pres[0, 0, 0, 0] = STALE_PIT_FLAG
    reas[0, 0, 0, 0] = int(LabelAbsentReason.ERA_ABSENT)

    with pytest.raises(ValueError, match="PRESENCE/REASON CONTRADICTION"):
        adapter.ingest(
            features=torch.zeros((1, 1, 2, 4)),
            asset_uid=torch.tensor([101, 102], dtype=torch.int64),
            market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
            instrument_type=torch.full(
                (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            presence_flags=pres,
            absent_reason=reas,
        )

    # Also verify validate_batch() catches post-ingest tampering to STALE_PIT + ERA_ABSENT!
    valid_tb.presence_flags[0, 0, 0, 0] = STALE_PIT_FLAG
    valid_tb.absent_reason[0, 0, 0, 0] = int(LabelAbsentReason.ERA_ABSENT)
    with pytest.raises(ValueError, match="PRESENCE/REASON CONTRADICTION"):
        adapter.validate_batch(valid_tb)


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    exp_h=st.sampled_from([-200, 0, 100, 307]),
    h_ang=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    d_scale_ratio=st.floats(min_value=0.1, max_value=3.0, allow_nan=False, allow_infinity=False),
    g0=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    g1=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    g2=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_pass13b_hypothesis_sphere_retraction_multicoord_scale_invariant_vjp(
    exp_h: int,
    h_ang: float,
    d_scale_ratio: float,
    g0: float,
    g1: float,
    g2: float,
) -> None:
    """#1694 Bug-to-Property: Multi-coord sphere VJP is scale-invariant & finite up to 1e307."""
    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    h_unit_vec = torch.tensor([[math.cos(h_ang), math.sin(h_ang), 0.3, -0.2]], dtype=torch.float64)
    d_unit_vec = (
        torch.tensor([[-math.sin(h_ang), math.cos(h_ang), 0.7, 0.5]], dtype=torch.float64)
        * d_scale_ratio
    )
    scale = 10.0**exp_h
    h_sc = (h_unit_vec * scale).detach().requires_grad_(True)
    d_sc = (d_unit_vec * scale).detach().requires_grad_(True)
    g_out = torch.tensor([[g0, g1, g2, 1.0]], dtype=torch.float64)

    out_sc = br._apply_phase_norm_preservation(h_sc, d_sc)
    assert bool(torch.isfinite(out_sc).all().item())
    out_sc.backward(g_out)
    assert h_sc.grad is not None and d_sc.grad is not None
    assert bool(torch.isfinite(h_sc.grad).all().item())
    assert bool(torch.isfinite(d_sc.grad).all().item())

    h_o1 = h_unit_vec.clone().detach().requires_grad_(True)
    d_o1 = d_unit_vec.clone().detach().requires_grad_(True)
    out_o1 = br._apply_phase_norm_preservation(h_o1, d_o1)
    out_o1.backward(g_out)
    assert h_o1.grad is not None and d_o1.grad is not None
    assert float((h_sc.grad - h_o1.grad).abs().max().item()) <= 1e-11
    assert float((d_sc.grad - d_o1.grad).abs().max().item()) <= 1e-11


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    k=st.integers(min_value=2, max_value=4),
    future_shock=st.floats(min_value=10.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
)
def test_pass13b_hypothesis_panel_aligned_kwarg_and_pub_lt_dec_causal_properties(
    k: int,
    future_shock: float,
) -> None:
    """#1694 Bug-to-Property: T==N PanelAlignedKwarg & pub<dec step_matured yield 0.000e+00 leak."""

    class _BiasMeanBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 6

        def forward(self, x: torch.Tensor, *, bias: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"final_hidden": x + bias.mean()}

    w = create_v15_family_adapter(
        "F2",
        DatasetEra.DATASET_2000,
        _BiasMeanBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=6,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    # Build T==N==k swapped-column panel with US at col 0 at t=0 and swapped at t>=1
    uid_rows = []
    mkt_rows = []
    inst_rows = []
    for t_i in range(k):
        shift = t_i % k
        uids_t = [100 + ((i + shift) % k) for i in range(k)]
        mkts_t = [int(MarketId.US) if u == 100 else int(MarketId.CN) for u in uids_t]
        insts_t = [
            int(InstrumentType.SINGLE_STOCK_US)
            if m == int(MarketId.US)
            else int(InstrumentType.SINGLE_STOCK_CN)
            for m in mkts_t
        ]
        uid_rows.append(uids_t)
        mkt_rows.append(mkts_t)
        inst_rows.append(insts_t)
    uid_t = torch.tensor([uid_rows], dtype=torch.int64)
    mkt_t = torch.tensor([mkt_rows], dtype=torch.int64)
    inst_t = torch.tensor([inst_rows], dtype=torch.int64)
    dec_t = (
        (torch.arange(k, dtype=torch.int64).view(1, k, 1) * DAY_NS + TS_2020_COVID_NS)
        .expand(1, k, k)
        .contiguous()
    )
    bias_clean = torch.zeros((1, k, k, 6), dtype=torch.float32)
    bias_shocked = bias_clean.clone()
    bias_shocked[0, 1:, :, :] = float(future_shock)  # future shock at t >= 1
    bias_shocked[0, 0, 1:, :] = float(future_shock)  # CN shock at t = 0

    # Unwrapped raw (1, k, k, 6) AND tail-colliding PanelAlignedKwarg((1, k, k, k)) fail closed!
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(
            torch.zeros((1, k, k, 6)),
            asset_uid=uid_t,
            market_id=mkt_t,
            instrument_type=inst_t,
            decision_ts_ns=dec_t,
            backbone_kwargs={"bias": bias_shocked},
        )
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        w(
            torch.zeros((1, k, k, 6)),
            asset_uid=uid_t,
            market_id=mkt_t,
            instrument_type=inst_t,
            decision_ts_ns=dec_t,
            backbone_kwargs={"bias": PanelAlignedKwarg(torch.zeros((1, k, k, k)))},
        )

    # Wrapped PanelAlignedKwarg gives exact 0.000e+00 drift at t=0 US (col 0)!
    o_a = w(
        torch.zeros((1, k, k, 6)),
        asset_uid=uid_t,
        market_id=mkt_t,
        instrument_type=inst_t,
        decision_ts_ns=dec_t,
        backbone_kwargs={"bias": PanelAlignedKwarg(bias_clean)},
    )
    o_b = w(
        torch.zeros((1, k, k, 6)),
        asset_uid=uid_t,
        market_id=mkt_t,
        instrument_type=inst_t,
        decision_ts_ns=dec_t,
        backbone_kwargs={"bias": PanelAlignedKwarg(bias_shocked)},
    )
    assert (
        float((o_a["final_hidden"][0, 0, 0] - o_b["final_hidden"][0, 0, 0]).abs().max().item())
        == 0.0
    )

    # pub < dec step_matured causal target isolation property across k assets
    class _MatTargetMeanBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(
            self, batch: dict[str, Any], *, state: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            v = state["v"] if (state is not None and "v" in state) else torch.zeros(1)
            return {"final_hidden": batch["prices"] + v, "state": {"v": v.detach().clone()}}

        def step_matured(
            self, state: dict[str, Any], *, matured_targets: torch.Tensor, **_: Any
        ) -> dict[str, Any]:
            return {"v": matured_targets.mean().view(1).detach()}

    wm = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        _MatTargetMeanBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    t10 = TS_2020_COVID_NS
    t11 = t10 + DAY_NS
    t20 = t10 + 10 * DAY_NS
    t21 = t20 + DAY_NS
    uid_m = torch.arange(1, k + 1, dtype=torch.int64)
    mkt_m = torch.full((k,), int(MarketId.US), dtype=torch.int64)
    inst_m = torch.full((k,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec1_m = torch.tensor([[[t10] + [t20] * (k - 1)]], dtype=torch.int64)
    pub1_m = torch.full((1, 1, k), t10, dtype=torch.int64)  # ALL public at t10, cols 1..k-1 dec=t20
    dec2_m = torch.tensor([[[t11] + [t21] * (k - 1)]], dtype=torch.int64)
    pub2_m = dec2_m.clone()

    om1 = wm(
        {"prices": torch.zeros((k, 4))},
        asset_uid=uid_m,
        market_id=mkt_m,
        instrument_type=inst_m,
        decision_ts_ns=dec1_m,
        public_avail_ts_ns=pub1_m,
    )
    y_m0 = torch.zeros((k, 1))
    y_m1 = y_m0.clone()
    y_m1[1:] = float(future_shock)
    sm0 = wm.step_matured(om1["state"], matured_targets=y_m0)
    sm1 = wm.step_matured(om1["state"], matured_targets=y_m1)
    om2_0 = wm(
        {"prices": torch.zeros((k, 4))},
        asset_uid=uid_m,
        market_id=mkt_m,
        instrument_type=inst_m,
        decision_ts_ns=dec2_m,
        public_avail_ts_ns=pub2_m,
        backbone_kwargs={"state": sm0},
    )
    om2_1 = wm(
        {"prices": torch.zeros((k, 4))},
        asset_uid=uid_m,
        market_id=mkt_m,
        instrument_type=inst_m,
        decision_ts_ns=dec2_m,
        public_avail_ts_ns=pub2_m,
        backbone_kwargs={"state": sm1},
    )
    assert float((om2_0["final_hidden"][0] - om2_1["final_hidden"][0]).abs().max().item()) == 0.0


def test_pass13b_ce_carbon_1_2_3_7_cross_seam_and_autocast_enforcement() -> None:
    """#2066 CE-CARBON-1/2/3/7 + #1934: Canonical enums, 1990 CN, 2014 Crypto, 6->8, autocast."""
    from mars_titan.v15.contracts.types import DataMode as ContractDataMode
    from mars_titan.v15.contracts.types import InstrumentType as ContractInstrumentType
    from mars_titan.v15.contracts.types import LabelAbsentReason as ContractLabelAbsentReason
    from mars_titan.v15.contracts.types import MarketId as ContractMarketId

    # 1. CE-CARBON-1a: Canonical class identity (zero foreign enum crashes in Tier B coerce_*!)
    assert DataMode is ContractDataMode
    assert MarketId is ContractMarketId
    assert InstrumentType is ContractInstrumentType
    assert LabelAbsentReason is ContractLabelAbsentReason
    assert parse_data_mode(0) is ContractDataMode.MODE_A_PRE2024
    assert parse_data_mode(1) is ContractDataMode.MODE_B_LIVE_T0
    assert parse_data_mode("MODE_A_PRE2024") is ContractDataMode.MODE_A_PRE2024
    with pytest.raises(TypeError):
        parse_data_mode(True)  # type: ignore[arg-type]

    # 2. CE-CARBON-1b: Unified era aliases + 1990-1999 CN_A routing on DATASET_1926
    assert parse_dataset_era("dataset_1926_unified") is DatasetEra.DATASET_1926
    assert parse_dataset_era("dataset_2000_unified") is DatasetEra.DATASET_2000
    adapter_1926 = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era="dataset_1926_unified",  # type: ignore[arg-type]
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    ts_cn_1995 = 801_990_000_000_000_000  # 1995-06-01 (CN_A >= 1990-12-19, intraday < 2006)
    tb_cn95 = adapter_1926.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([201], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CN_A)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_CN)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([ts_cn_1995], dtype=torch.int64),
    )
    assert type(tb_cn95.data_mode) is ContractDataMode
    assert int(tb_cn95.presence_flags[0, 0, 0, 0].item()) == FRESH_FLAG
    assert int(tb_cn95.presence_flags[0, 0, 0, 1].item()) == ERA_ABSENT_FLAG
    assert int(tb_cn95.presence_flags[0, 0, 0, 2].item()) == ERA_ABSENT_FLAG
    m_cn95 = derive_horizon_validity_mask_from_batch(tb_cn95, n_horizons=NUM_CANONICAL_12_HORIZONS)
    assert int(m_cn95.sum().item()) == 6  # 6 daily/intersession valid, 6 intraday ERA_ABSENT

    # Pre-1990-12-19 CN_A is structurally pre-inception (stream 0 ERA_ABSENT -> 0/12 horizons)
    tb_cn89 = adapter_1926.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([202], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CN_A)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_CN)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([CN_EXCHANGE_1990_START_TS_NS - DAY_NS], dtype=torch.int64),
    )
    assert int(tb_cn89.presence_flags[0, 0, 0, 0].item()) == ERA_ABSENT_FLAG
    assert int(derive_horizon_validity_mask_from_batch(tb_cn89, n_horizons=12).sum().item()) == 0

    # 3. CE-CARBON-1c: Crypto daily inception (2014) separated from 1m intraday (2017)!
    adapter_2000 = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era="dataset_2000_unified",  # type: ignore[arg-type]
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    ts_crypto_2015 = CRYPTO_DAILY_2014_START_TS_NS + 400 * DAY_NS
    assert ts_crypto_2015 < CRYPTO_2017_START_TS_NS
    tb_cr15 = adapter_2000.ingest(
        features=torch.zeros((1, 1, 1, 4)),
        asset_uid=torch.tensor([301], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CRYPTO_24X7)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.CRYPTO_SPOT)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([ts_crypto_2015], dtype=torch.int64),
    )
    assert int(tb_cr15.presence_flags[0, 0, 0, 0].item()) == FRESH_FLAG
    assert int(tb_cr15.presence_flags[0, 0, 0, 2].item()) == ERA_ABSENT_FLAG
    assert int(tb_cr15.presence_flags[0, 0, 0, 7].item()) == ERA_ABSENT_FLAG
    m_cr15 = derive_horizon_validity_mask_from_batch(tb_cr15, n_horizons=NUM_CANONICAL_12_HORIZONS)
    assert int(m_cr15.sum().item()) == 6
    assert not bool(m_cr15[0, 0, 0, :6].any().item())
    assert bool(m_cr15[0, 0, 0, 6:].all().item())

    # 4. CE-CARBON-1d: 6-stream Unified2DatasetTape -> 8-stream canonical bridge (zero CN shift!)
    u_pres_cn = torch.tensor([[1, 1, 1, 1, 1, 1]], dtype=torch.int8)
    tb_cn20 = adapter_2000.ingest(
        features=torch.zeros((1, 4)),
        asset_uid=torch.tensor([205], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CN_A)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_CN)], dtype=torch.int64),
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        presence_flags=u_pres_cn,
        presence_layout="unified_6",
    )
    assert tb_cn20.presence_flags.shape == (1, 1, 1, 8)
    assert int(tb_cn20.presence_flags[0, 0, 0, 0].item()) == FRESH_FLAG  # prices_daily
    assert int(tb_cn20.presence_flags[0, 0, 0, 1].item()) == ERA_ABSENT_FLAG  # US-only century
    assert int(tb_cn20.presence_flags[0, 0, 0, 2].item()) == FRESH_FLAG  # intraday_1m
    p8_direct, _ = map_unified_6stream_to_canonical_8stream(
        u_pres_cn,
        dataset_era=DatasetEra.DATASET_2000,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.CN_A)], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_CN)], dtype=torch.int64),
    )
    assert torch.equal(p8_direct, tb_cn20.presence_flags[0, 0])

    # 5. CE-CARBON-2: UnifiedHorizonOutput slot_index & contract codes + market session scaling
    head12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=12))
    out12 = head12(torch.zeros((1, 8), dtype=torch.float32))
    assert out12.horizon_names[0] == "H_1MIN"
    assert out12.horizon_codes_contract[0] == "H_1M"
    assert out12.slot_index("H_1MIN") == 0
    assert out12.slot_index("H_1M") == 0
    assert out12.slot_index("H_O2O") == 7
    head10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    out10 = head10(torch.zeros((1, 8), dtype=torch.float32))
    assert out10.slot_index("H_O2O") == 5
    assert out10.slot_index("H_1M") == 7
    eq_us = horizon_session_equivalents_for_market(MarketId.US, 12)
    eq_cn = horizon_session_equivalents_for_market(MarketId.CN, 12)
    eq_cr = horizon_session_equivalents_for_market(MarketId.CRYPTO, 12)
    assert math.isclose(eq_us[0], 1.0 / 390.0) and math.isclose(eq_us[-1], 252.0)
    assert math.isclose(eq_cn[0], 1.0 / 240.0) and math.isclose(eq_cn[-1], 243.0)
    assert math.isclose(eq_cr[0], 1.0 / 1440.0) and math.isclose(eq_cr[-1], 365.0)

    # 6. CE-CARBON-3: 20-atom unconditional simple-return mixture quantile inversion
    q_log = torch.linspace(-0.5, 0.5, NUM_CANONICAL_QUANTILES, dtype=torch.float64).view(1, -1)
    q_no_ruin = invert_20atom_unconditional_simple_quantiles_fp64(
        q_log, torch.tensor([0.0], dtype=torch.float64)
    )
    assert float((q_no_ruin - torch.expm1(q_log)).abs().max().item()) <= 1e-14
    q_with_ruin = invert_20atom_unconditional_simple_quantiles_fp64(
        q_log, torch.tensor([0.06], dtype=torch.float64), ruin_recovery_factor=0.0
    )
    assert float(q_with_ruin[0, 0].item()) == -1.0  # tau=0.05 <= p_ruin=0.06 => exact ruin atom!
    assert bool((q_with_ruin[0, 1:] >= q_with_ruin[0, :-1]).all().item())
    assert float(q_with_ruin[0, -1].item()) < float(q_no_ruin[0, -1].item())

    # 7. CE-CARBON-7: balance_bias in STEP_MUTABLE_BUFFER_TOKENS + live buffer snapshot isolation
    assert "balance_bias" in STEP_MUTABLE_BUFFER_TOKENS

    # 8. #1934 Runtime enforcement: active torch.amp.autocast("cpu", dtype=bfloat16) REJECTED!
    bb = build_reference_backbone("F2", feature_dim=4, hidden_dim=8)
    w_ac = create_v15_family_adapter(
        "F2", DatasetEra.DATASET_2000, bb, hidden_dim=8, n_heads=2, n_kv_heads=2, enabled=True
    )
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            w_ac(
                torch.zeros((2, 4)),
                asset_uid=torch.tensor([1, 2], dtype=torch.int64),
                market_id=torch.full((2,), int(MarketId.US), dtype=torch.int64),
                instrument_type=torch.full(
                    (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            )
        with pytest.raises(RuntimeError, match="#1934"):
            head12(torch.zeros((1, 8), dtype=torch.float32))
        with pytest.raises(RuntimeError, match="#1934"):
            w_ac.ssa_bridge(torch.zeros((1, 1, 2, 8), dtype=torch.float32), enabled=False)


# ===========================================================================
# 21. Astra Max Pass 14B-5FAM Final 7 Surgical Closures & #1694 Properties
# ===========================================================================


def test_pass14b_p0_1_mutable_tensor_dict_keys_zero_fm8_bleed() -> None:
    """P0-1 (Pass 14B): Hashable mutable Tensor dict keys ({t: tag}, {(t,): tag}) yield 0.0 CN."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FrozenKey:
        t: torch.Tensor

    class _DictKeyCacheBB(nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.hidden_dim = 4
            t0 = torch.zeros(1)
            if mode == "direct":
                self.cache: dict[Any, str] = {t0: "tag"}
            elif mode == "tuple":
                self.cache = {(t0,): "tag"}
            else:
                self.cache = {_FrozenKey(t=t0): "tag"}

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            k = next(iter(self.cache.keys()))
            t = k[0] if isinstance(k, tuple) else (k.t if isinstance(k, _FrozenKey) else k)
            out = x + t
            t.copy_(x.mean().detach().view(1))
            return {"final_hidden": out}

    x_mm = torch.tensor([[7.0] * 4, [0.0] * 4], dtype=torch.float32)
    uid = torch.tensor([1, 2], dtype=torch.int64)
    mkt = torch.tensor([int(MarketId.US), int(MarketId.CN)], dtype=torch.int64)
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=torch.int64,
    )
    for mode in ("direct", "tuple", "frozen_dc"):
        w = create_v15_family_adapter(
            "F2",
            DatasetEra.DATASET_2000,
            _DictKeyCacheBB(mode),
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=4,
            n_heads=2,
            n_kv_heads=2,
            enabled=True,
        )
        out = w(
            x_mm,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        )
        assert float(out["final_hidden"][1].abs().max().item()) == 0.0


def test_pass14b_p1_1_p2_2_unified6_shape_era_bounds_and_honesty_rejected() -> None:
    """P1-1 + P2-2 (Pass 14B): unified_6 enforces exact (B,T,N) shape, era bounds & honesty."""
    adapter_2000 = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=8,
            enabled=True,
        )
    )
    # P1-1: mismatched (2, 5, 3, 6) on (1, 1, 3, 4) features MUST fail closed!
    with pytest.raises(ValueError, match="incompatible with"):
        adapter_2000.ingest(
            features=torch.zeros((1, 1, 3, 4)),
            asset_uid=torch.tensor([1, 2, 3], dtype=torch.int64),
            market_id=torch.full((3,), int(MarketId.US), dtype=torch.int64),
            instrument_type=torch.full(
                (3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
            ),
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            presence_flags=torch.ones((2, 5, 3, 6), dtype=torch.int8),
            presence_layout="unified_6",
        )
    # P2-2: direct map_unified_6stream_to_canonical_8stream rejects pre-1992 intraday +1 & pre-2000
    with pytest.raises(ValueError, match="ERA HONESTY VIOLATION"):
        map_unified_6stream_to_canonical_8stream(
            torch.tensor([[1, 1, 1, -1, -1, -1]], dtype=torch.int8),
            dataset_era=DatasetEra.DATASET_1926,
            decision_ts_ns=torch.tensor([TS_1929_CRASH_NS], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="pre-2000"):
        map_unified_6stream_to_canonical_8stream(
            torch.tensor([[1, -1, 1, -1, -1, -1]], dtype=torch.int8),
            dataset_era=DatasetEra.DATASET_2000,
            decision_ts_ns=torch.tensor([TS_1929_CRASH_NS], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        )


def test_pass14b_p1_2_invert_20atom_strict_monotonic_levels_and_clamp_validation() -> None:
    """P1-2 (Pass 14B): invert_20atom rejects crossed quantiles, bad levels, and invalid clamp."""
    q_ok = torch.linspace(-0.5, 0.5, NUM_CANONICAL_QUANTILES, dtype=torch.float64).view(1, -1)
    p_ok = torch.tensor([0.05], dtype=torch.float64)

    # 1. Crossed quantiles_log rejected
    q_cross = q_ok.clone()
    q_cross[0, 5] = q_cross[0, 4] - 0.1
    with pytest.raises(ValueError, match="NON-MONOTONIC"):
        invert_20atom_unconditional_simple_quantiles_fp64(q_cross, p_ok)

    # 2. Duplicate, unsorted, or out-of-(0,1) quantile_levels rejected
    for bad_lvls in (
        (0.1, 0.1, 0.9),
        (0.5, 0.2, 0.9),
        (0.0, 0.5, 0.9),
        (0.1, 0.5, 1.0),
        (0.1, float("nan"), 0.9),
    ):
        q3 = torch.tensor([[-0.2, 0.0, 0.2]], dtype=torch.float64)
        with pytest.raises(ValueError, match="quantile_levels"):
            invert_20atom_unconditional_simple_quantiles_fp64(q3, p_ok, quantile_levels=bad_lvls)

    # 3. NaN, negative, zero, > 700, and bool expm1_log_clamp rejected
    for bad_clamp in (float("nan"), float("inf"), -1.0, 0.0, 1000.0):
        with pytest.raises(ValueError, match="expm1_log_clamp"):
            invert_20atom_unconditional_simple_quantiles_fp64(q_ok, p_ok, expm1_log_clamp=bad_clamp)
    with pytest.raises(TypeError, match="expm1_log_clamp"):
        invert_20atom_unconditional_simple_quantiles_fp64(
            q_ok,
            p_ok,
            expm1_log_clamp=True,  # type: ignore[arg-type]
        )


def test_pass14b_p1_3_p1_4_p2_1_nan_cotangent_loss_autocast_and_step_matured_unwrap() -> None:
    """P1-3, P1-4, P2-1 (Pass 14B): NaN cotangent propagation, 4 loss autocast guards, unwrap."""
    from mars_titan.v15.families import (
        compute_fm8_isolated_f5_composite_loss,
        telescoping_consistency_loss_fp64,
    )

    # P1-3: Active NaN/Inf cotangent propagates NaN on affected row without corrupting sibling
    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    h = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    d = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    out = br._apply_phase_norm_preservation(h, d)
    g_mixed = torch.tensor(
        [[float("nan"), 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64
    )
    out.backward(g_mixed)
    assert h.grad is not None and d.grad is not None
    assert bool(torch.isnan(h.grad[0]).all().item())
    assert bool(torch.isnan(d.grad[0]).all().item())
    assert bool(torch.isfinite(h.grad[1]).all().item())
    assert bool(torch.isfinite(d.grad[1]).all().item())

    # P1-4: All 4 remaining public loss functions reject active torch.amp.autocast (#1934!)
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    hout = head(torch.zeros((2, 8), dtype=torch.float32))
    y_zero = torch.zeros((2, NUM_CANONICAL_HORIZONS), dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            pinball_loss_fp64(hout.quantiles_log, y_zero)
        with pytest.raises(RuntimeError, match="#1934"):
            crps_mix_loss_fp64(hout.quantiles_log, hout.p_ruin, hout.ruin_recovery_factor, y_zero)
        with pytest.raises(RuntimeError, match="#1934"):
            telescoping_consistency_loss_fp64(hout)
        with pytest.raises(RuntimeError, match="#1934"):
            compute_fm8_isolated_f5_composite_loss({}, {})

    # P2-1: step_matured(enabled=False) unwraps PanelAlignedKwarg in extra_kwargs cleanly
    class _OffStepBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 4

        def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
            return {"final_hidden": batch["prices"], "state": {}}

        def step_matured(
            self,
            state: dict[str, Any] | None,
            *,
            matured_targets: torch.Tensor,
            extra_bias: torch.Tensor,
            **_: Any,
        ) -> dict[str, Any]:
            assert isinstance(extra_bias, torch.Tensor)
            return {"seen_sum": extra_bias.sum() + matured_targets.sum()}

    w_off = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        _OffStepBB(),
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=4,
        n_heads=2,
        n_kv_heads=2,
        enabled=False,
    )
    res_off = w_off.step_matured(
        {},
        matured_targets=torch.zeros((2, 1)),
        extra_bias=PanelAlignedKwarg(torch.ones((1, 1, 2, 4))),
    )
    assert abs(float(res_off["seen_sum"].item()) - 8.0) < 1e-6


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    p_ruin_val=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    g_rec_val=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
def test_pass14b_hypothesis_invert_20atom_monotonicity_and_nan_cotangent_propagation(
    p_ruin_val: float,
    g_rec_val: float,
    bad_val: float,
) -> None:
    """#1694 Bug-to-Property: 20-atom inversion stays monotone; non-finite cotangents propagate."""
    q_log = torch.linspace(-1.0, 1.0, NUM_CANONICAL_QUANTILES, dtype=torch.float64).view(1, -1)
    q_simp = invert_20atom_unconditional_simple_quantiles_fp64(
        q_log,
        torch.tensor([p_ruin_val], dtype=torch.float64),
        ruin_recovery_factor=g_rec_val,
    )
    assert bool(torch.isfinite(q_simp).all().item())
    assert bool((q_simp[0, 1:] >= q_simp[0, :-1]).all().item())
    assert float(q_simp[0, 0].item()) >= g_rec_val - 1.0 - 1e-12

    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=4,
            use_temporal_ssa=False,
            use_cross_sectional_ssa=False,
            preserve_phase_norm=True,
            enabled=True,
        )
    )
    h = torch.tensor([[1.0, 0.5]], dtype=torch.float64, requires_grad=True)
    d = torch.tensor([[0.2, 1.5]], dtype=torch.float64, requires_grad=True)
    out = br._apply_phase_norm_preservation(h, d)
    out.backward(torch.tensor([[bad_val, 1.0]], dtype=torch.float64))
    assert h.grad is not None and d.grad is not None
    assert bool(torch.isnan(h.grad).all().item()) and bool(torch.isnan(d.grad).all().item())


# ===========================================================================
# 22. Astra Max Pass 15B-5FAM Final 2 Surgical Closures (#1934 + FM-8 Pair)
# ===========================================================================


def test_pass15b_p1_1_p2_1_loss_bf16_fp16_rejection_and_unified6_illegal_pair() -> None:
    """P1-1 + P2-1 (Pass 15B): bf16/fp16 rejected in F5/telescoping loss; illegal pair blocked."""
    from dataclasses import replace as dc_replace

    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.v15.families import compute_fm8_isolated_f5_composite_loss

    # 1. P1-1b: telescoping_consistency_loss_fp64, compute_unified_horizon_loss & FP64 primitives
    # reject bf16/fp16!
    from mars_titan.v15.families.unified_horizon_head import fp64_safe_rmsnorm, fp64_safe_softplus

    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    hout = head(torch.zeros((2, 8), dtype=torch.float32))
    y_zero = torch.zeros((2, NUM_CANONICAL_HORIZONS), dtype=torch.float32)
    for bad_dt in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            fp64_safe_softplus(torch.zeros((2, 4), dtype=bad_dt))
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            fp64_safe_rmsnorm(
                torch.zeros((2, 4), dtype=bad_dt), torch.ones((4,), dtype=torch.float32)
            )
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            fp64_safe_rmsnorm(
                torch.zeros((2, 4), dtype=torch.float32), torch.ones((4,), dtype=bad_dt)
            )
        for field_nm in ("mu_log_quadrature", "mu_log_telescoped", "quantiles_log"):
            bad_out = dc_replace(hout, **{field_nm: getattr(hout, field_nm).to(dtype=bad_dt)})
            with pytest.raises(TypeError, match="IEEE FP32/FP64"):
                telescoping_consistency_loss_fp64(bad_out)
            with pytest.raises(TypeError, match="IEEE FP32/FP64"):
                compute_unified_horizon_loss(bad_out, target_simple=y_zero)

    # 2. P1-1a: compute_fm8_isolated_f5_composite_loss rejects bf16/fp16 in targets/prev/exp/out!
    torch.manual_seed(15001)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=1,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    w = create_v15_family_adapter(
        "F5",
        DatasetEra.DATASET_2000,
        f5,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        enabled=True,
    )
    p4 = torch.randn((4, f5.config.prices_dim), generator=torch.Generator().manual_seed(15002))
    uid = torch.tensor([101, 102, 201, 202], dtype=torch.int64)
    mkt = torch.tensor(
        [int(MarketId.US), int(MarketId.US), int(MarketId.CN), int(MarketId.CN)],
        dtype=torch.int64,
    )
    inst = torch.tensor(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.SINGLE_STOCK_CN),
        ],
        dtype=torch.int64,
    )
    out_mm = w(
        {"prices": p4},
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    n_h = int(out_mm["alpha"].shape[-1])
    clean_targets = {
        "returns": torch.zeros((4, n_h), dtype=torch.float32),
        "vol": torch.full((4, n_h), 0.2, dtype=torch.float32),
    }
    clean_prev = torch.zeros((4, n_h), dtype=torch.float32)
    clean_exp = torch.zeros((4,), dtype=torch.float32)
    hmask = torch.ones((4, n_h), dtype=torch.bool)
    ok_loss = compute_fm8_isolated_f5_composite_loss(
        out_mm, clean_targets, prev_pred=clean_prev, exposures=clean_exp, horizon_mask=hmask
    )
    assert bool(torch.isfinite(ok_loss["total"]).item())

    # Single-market output as well (verifies single-partition path rejects bf16/fp16 too)
    out_us = w(
        {"prices": p4[:2]},
        asset_uid=uid[:2],
        market_id=mkt[:2],
        instrument_type=inst[:2],
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
    )
    clean_targets_us = {
        "returns": torch.zeros((2, n_h), dtype=torch.float32),
        "vol": torch.full((2, n_h), 0.2, dtype=torch.float32),
    }
    ok_us = compute_fm8_isolated_f5_composite_loss(out_us, clean_targets_us)
    assert bool(torch.isfinite(ok_us["total"]).item())

    for bad_dt in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            compute_fm8_isolated_f5_composite_loss(
                out_mm,
                {**clean_targets, "returns": clean_targets["returns"].to(dtype=bad_dt)},
            )
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            compute_fm8_isolated_f5_composite_loss(
                out_mm,
                {**clean_targets, "vol": clean_targets["vol"].to(dtype=bad_dt)},
            )
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            compute_fm8_isolated_f5_composite_loss(
                out_mm, clean_targets, prev_pred=clean_prev.to(dtype=bad_dt)
            )
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            compute_fm8_isolated_f5_composite_loss(
                out_mm, clean_targets, exposures=clean_exp.to(dtype=bad_dt)
            )
        bad_part_outs = {}
        for p_id, p_out in out_mm["fm8_partition_outputs"].items():
            assert "alpha" in p_out and isinstance(p_out["alpha"], torch.Tensor)
            bad_part_outs[p_id] = {**p_out, "alpha": p_out["alpha"].to(dtype=bad_dt)}
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            compute_fm8_isolated_f5_composite_loss(
                {**out_mm, "fm8_partition_outputs": bad_part_outs}, clean_targets
            )
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            compute_fm8_isolated_f5_composite_loss(
                {**out_us, "alpha": out_us["alpha"].to(dtype=bad_dt)}, clean_targets_us
            )

    # 3. P2-1: Standalone map_unified_6stream_to_canonical_8stream rejects illegal FM-8 pairs!
    for bad_mkt, bad_inst in (
        (MarketId.US, InstrumentType.SINGLE_STOCK_CN),
        (MarketId.CRYPTO, InstrumentType.SINGLE_STOCK_US),
        (MarketId.CN, InstrumentType.CRYPTO_SPOT),
    ):
        with pytest.raises(ValueError, match="FM-8 ILLEGAL PAIR"):
            map_unified_6stream_to_canonical_8stream(
                torch.ones((1, 6), dtype=torch.int8),
                dataset_era=DatasetEra.DATASET_2000,
                decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
                market_id=torch.tensor([int(bad_mkt)], dtype=torch.int64),
                instrument_type=torch.tensor([int(bad_inst)], dtype=torch.int64),
            )
    with pytest.raises(ValueError, match="FM-8 INSTRUMENT VIOLATION"):
        map_unified_6stream_to_canonical_8stream(
            torch.tensor([[1, -1, 1, -1, -1, -1]], dtype=torch.int8),
            dataset_era=DatasetEra.DATASET_2000,
            decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.CRSP_PORTFOLIO_1926)], dtype=torch.int64
            ),
        )
    with pytest.raises(ValueError, match="dataset_2000 rejects pre-2000"):
        map_unified_6stream_to_canonical_8stream(
            torch.tensor([[1, -1, 1, -1, -1, -1]], dtype=torch.int8),
            dataset_era=DatasetEra.DATASET_2000,
            decision_ts_ns=torch.tensor([TS_1929_CRASH_NS], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US)], dtype=torch.int64),
            instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64),
        )
    # Inactive padding (valid_mask=False) with (0, 0) stays cleanly allowed
    p8_pad, r8_pad = map_unified_6stream_to_canonical_8stream(
        torch.tensor([[1, 1, 1, 1, 1, 1], [-1, -1, -1, -1, -1, -1]], dtype=torch.int8),
        dataset_era=DatasetEra.DATASET_2000,
        decision_ts_ns=torch.tensor([TS_2020_COVID_NS], dtype=torch.int64),
        market_id=torch.tensor([int(MarketId.US), 0], dtype=torch.int64),
        instrument_type=torch.tensor([int(InstrumentType.SINGLE_STOCK_US), 0], dtype=torch.int64),
        valid_mask=torch.tensor([True, False], dtype=torch.bool),
    )
    assert p8_pad.shape == (2, 8) and r8_pad.shape == (2, 8)
    assert bool((p8_pad[1] == ERA_ABSENT_FLAG).all().item())

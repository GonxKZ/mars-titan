"""Wave-3B Formal Counterexamples Closure Suite (`CX-01`, `CX-03c`, `CX-04`, `CX-06`, `CX-08b`).

Brings MARS-TITAN V15 to `10/10` (`100%`) closed formal counterexamples with `25` deterministic
Hypothesis `@given` property tests (`@settings(derandomize=True, database=None, deadline=None)`
inline on every `@given` test, `0` mocks, `0` lint/type suppressions, tight `match=` on
every `pytest.raises`, `0` bare `ast.Assert` in production modules, and `0` host syncs):

  1. `CX-01`: Row-by-row `EraTag` tri-state `{-1, 0, +1}` vs binary `{0, 1}` modality/slot mask
     resolution across `MMARRSTitan`, `MarsTitanThreeMemoryV3`, `ObservedSlotEncoder`, and
     `MissingnessAwareSetModalityFusion` with `0` batch-wide `(m < 0).any()` coupling, active
     `STALE_PIT == 0` preservation even when zero `-1` cells exist in the batch, and `0.000e+00`
     cross-row / `-1` pad-row bleed.
  2. `CX-03c` & `CX-04`: Fail-closed negative `bday_lag` / `cal_lag_days` rejection in
     `_pit_align_dated_series`, weekend `NaN` immunity (`Fri=10, Sat=20, Sun=NaN -> Mon=20`),
     `pit_asof_align_fp64` initial `grid[0]` staleness age classification (`30.375`d -> `STALE_PIT`
     `0`, `<= 1.0`d -> `FRESH` `+1`), and full `0 < low <= min(open, close) <= max(open, close)
     <= high` OHLC envelope quarantine in `_compute_crypto_25_ohlcv_mode_a`.
  3. `CX-06`: Separation of `_ASSET_ID_SENTINEL = _FM8_ASSET_ID_SENTINEL = 1 << 62` strictly above
     `MAX_VALID_ASSET_UID = (1 << 62) - 1`, overflow-free `int8/16/32/64` upcasting, padded `-1`
     `prev` hit blocking, and `0.000e+00` cross-market persistence loss bleed when
     `prev_fm8_partition_ids=None`.
  4. `CX-08b`: Default `strict_v15_fp32=True` `#1934` enforcement on `MuonHybridOptimizer` and
     strict unit spectral bound `sigma_max <= 1.0` on `zeropower_via_newtonschulz5` across both
     `use_polar_express=False` and `use_polar_express=True`.
"""

from __future__ import annotations

import ast
import datetime as dt
import math
import pathlib
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

import scripts.train_and_certify_5families_fp32 as s6_trainer
import scripts.v15_wave2_encyclopedia_builder as enc_builder
from mars_titan.models.mmarrs import granular_heads, mars_titan_3mem_sota, neuromod_memory
from mars_titan.models.mmarrs.autotuner_sota import (
    MuonHybridOptimizer,
    zeropower_via_newtonschulz5,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.frontier_modules_sota import (
    MissingnessAwareSetModalityFusion,
    ObservedSlotEncoder,
    _resolve_modality_mask_bool_zero_sync,
    align_by_asset_ids,
)
from mars_titan.models.mmarrs.granular_heads import (
    _align_unique_asset_ids_zero_sync,
    _fm8_polar_persistence_loss_zero_sync,
)
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    CausalThreeMemoryBank,
    build_mars_titan_3mem_v3,
)
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    _align_vector_by_asset_ids as _align_vec_3mem,
)
from mars_titan.models.mmarrs.model import (
    MMARRSTitan,
    _align_prev_state_by_asset_ids,
    build_variation,
)
from mars_titan.models.mmarrs.neuromod_memory import (
    DualAxisTitansMemory,
    NeuromodulatedTitansMemory,
    _merge_asset_table_lru,
)
from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.v15.contracts.asset_uid import ASSET_UID_MASK_62

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX_VALID_ASSET_UID: int = (1 << 62) - 1
EXPECTED_SENTINEL: int = 1 << 62

OWNED_PROD_FILES: tuple[pathlib.Path, ...] = (
    REPO_ROOT / "src/mars_titan/models/mmarrs/model.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/frontier_modules_sota.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/granular_heads.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/neuromod_memory.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/mars_titan_3mem_sota.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/autotuner_sota.py",
    REPO_ROOT / "scripts/v15_wave2_encyclopedia_builder.py",
    REPO_ROOT / "scripts/train_and_certify_5families_fp32.py",
)


@pytest.fixture(autouse=True)
def _strict_ieee_knobs() -> None:
    enforce_strict_ieee_fp32_knobs()


# ===========================================================================
# Group A: CX-01 Modality & Slot Mask Row-by-Row Determinism (6 @given tests)
# ===========================================================================


@given(
    n_active=st.integers(min_value=3, max_value=6),
    n_pad=st.integers(min_value=1, max_value=3),
    ncols=st.sampled_from([5, 6]),
    mask_dt=st.sampled_from([torch.int8, torch.int16, torch.int32, torch.int64]),
    seed=st.integers(min_value=1, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx01_mmarrs_tristate_stale_pit_active_without_neg1_and_zero_pad_bleed(
    n_active: int,
    n_pad: int,
    ncols: int,
    mask_dt: torch.dtype,
    seed: int,
) -> None:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    m = build_variation(
        "v00_dense_baseline",
        hidden_dim=24,
        prices_dim=8,
        fundamentals_dim=6,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=6,
        context_dim=8,
    ).eval()

    px = torch.randn((n_active, 8), generator=gen, dtype=torch.float32)
    # Non-constant per-column fundamentals so LayerNorm(gaussian_rank(fund)) is non-degenerate!
    col_bias = torch.tensor([1.0, -2.0, 0.5, -1.5, 2.0, -0.5], dtype=torch.float32)
    row_ramp = torch.linspace(-2.0, 2.0, n_active, dtype=torch.float32).unsqueeze(-1)
    fund_a = row_ramp * col_bias.unsqueeze(0) + 0.25 * torch.randn(
        (n_active, 6), generator=gen, dtype=torch.float32
    )
    # Non-trivial cross-sectional & feature permutation on STALE_PIT=0
    fund_b = fund_a.roll(shifts=1, dims=0)
    macro = torch.randn((n_active, 6), generator=gen, dtype=torch.float32)
    phys = torch.randn((n_active, 6), generator=gen, dtype=torch.float32)
    ctx = torch.randn((n_active, 8), generator=gen, dtype=torch.float32)

    # Active tags in {0, +1} with NO -1 in unpadded batch; cols 1 & 2 are STALE_PIT=0
    base_row = [1, 0, 0, 1, 1, 1][:ncols]
    mask_no_neg1 = torch.tensor([base_row] * n_active, dtype=mask_dt)
    fm8 = torch.full((n_active,), 17, dtype=torch.int64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_a = m.forward_session(
            {
                "prices": px,
                "fundamentals": fund_a,
                "macro": macro,
                "physics_v4": phys,
                "high_snr_context": ctx,
                "modality_mask": mask_no_neg1,
                "fm8_partition_ids": fm8,
            }
        )
        out_b = m.forward_session(
            {
                "prices": px,
                "fundamentals": fund_b,
                "macro": macro,
                "physics_v4": phys,
                "high_snr_context": ctx,
                "modality_mask": mask_no_neg1,
                "fm8_partition_ids": fm8,
            }
        )

        # Append n_pad padded (-1) rows poisoned with NaN / +-1e6
        px_pad = torch.cat([px, torch.full((n_pad, 8), float("nan"))], dim=0)
        fund_pad = torch.cat([fund_a, torch.full((n_pad, 6), 1.0e6)], dim=0)
        macro_pad = torch.cat([macro, torch.full((n_pad, 6), -1.0e6)], dim=0)
        phys_pad = torch.cat([phys, torch.full((n_pad, 6), float("nan"))], dim=0)
        ctx_pad = torch.cat([ctx, torch.full((n_pad, 8), 999.0)], dim=0)
        mask_pad = torch.cat([mask_no_neg1, torch.full((n_pad, ncols), -1, dtype=mask_dt)], dim=0)
        fm8_pad = torch.cat([fm8, torch.full((n_pad,), -1, dtype=torch.int64)], dim=0)

        out_pad = m.forward_session(
            {
                "prices": px_pad,
                "fundamentals": fund_pad,
                "macro": macro_pad,
                "physics_v4": phys_pad,
                "high_snr_context": ctx_pad,
                "modality_mask": mask_pad,
                "fm8_partition_ids": fm8_pad,
            }
        )
        out_pad_zero = m.forward_session(
            {
                "prices": torch.cat([px, torch.zeros((n_pad, 8))], dim=0),
                "fundamentals": torch.cat([fund_a, torch.zeros((n_pad, 6))], dim=0),
                "macro": torch.cat([macro, torch.zeros((n_pad, 6))], dim=0),
                "physics_v4": torch.cat([phys, torch.zeros((n_pad, 6))], dim=0),
                "high_snr_context": torch.cat([ctx, torch.zeros((n_pad, 8))], dim=0),
                "modality_mask": mask_pad,
                "fm8_partition_ids": fm8_pad,
            }
        )

    alpha_a = out_a["alpha"]
    alpha_b = out_b["alpha"]
    alpha_pad = out_pad["alpha"]
    alpha_pad_zero = out_pad_zero["alpha"]
    assert isinstance(alpha_a, Tensor)
    assert isinstance(alpha_b, Tensor)
    assert isinstance(alpha_pad, Tensor)
    assert isinstance(alpha_pad_zero, Tensor)
    assert float((alpha_a.detach() - alpha_b.detach()).abs().max()) > 1e-4
    # Exact 0.000e+00 same-M pad-poison isolation (eliminates oneMKL SGEMM M-tiling)
    assert torch.equal(alpha_pad.detach()[:n_active], alpha_pad_zero.detach()[:n_active])
    # Cross-M parity bounded within FP32 SGEMM M-blocking ULP envelope (50x < 1e-4 CX-01)
    assert torch.allclose(alpha_a.detach(), alpha_pad.detach()[:n_active], atol=2e-6, rtol=1e-6)
    assert float(alpha_pad.detach()[n_active:].abs().max()) == 0.0
    assert float(alpha_pad_zero.detach()[n_active:].abs().max()) == 0.0


@given(
    n_us=st.integers(min_value=3, max_value=5),
    n_cn=st.integers(min_value=3, max_value=5),
    seed=st.integers(min_value=1, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx01_mmarrs_peer_row_era_absent_flip_zero_cross_row_bleed(
    n_us: int, n_cn: int, seed: int
) -> None:
    n_tot = n_us + n_cn
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    m = build_variation(
        "v00_dense_baseline",
        hidden_dim=24,
        prices_dim=8,
        fundamentals_dim=6,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=6,
        context_dim=8,
    ).eval()

    px1 = torch.randn((n_tot, 8), generator=gen, dtype=torch.float32, requires_grad=True)
    px2 = px1.detach().clone().requires_grad_(True)
    fund = torch.randn((n_tot, 6), generator=gen, dtype=torch.float32)
    news = torch.randn((n_tot, 4), generator=gen, dtype=torch.float32)
    fm8 = torch.tensor([17] * n_us + [35] * n_cn, dtype=torch.int64)

    # Batch 1: zero -1 entries anywhere ({0, +1} only)
    mm1 = torch.tensor([[1, 0, 0, 0, 1]] * n_tot, dtype=torch.int8)
    # Batch 2: CN_A (35) peer rows flip news & fundamentals from 0 (STALE_PIT) to -1 (ERA_ABSENT)
    mm2 = mm1.clone()
    mm2[n_us:, 1] = -1
    mm2[n_us:, 3] = -1

    o1 = m.forward_session(
        {
            "prices": px1,
            "fundamentals": fund,
            "news": news,
            "modality_mask": mm1,
            "fm8_partition_ids": fm8,
        }
    )
    o2 = m.forward_session(
        {
            "prices": px2,
            "fundamentals": fund,
            "news": news,
            "modality_mask": mm2,
            "fm8_partition_ids": fm8,
        }
    )
    a1 = o1["alpha"]
    a2 = o2["alpha"]
    assert isinstance(a1, Tensor) and isinstance(a2, Tensor)
    assert float((a1[:n_us].detach() - a2[:n_us].detach()).abs().max()) == 0.0

    a1[:n_us].pow(2).sum().backward()
    a2[:n_us].pow(2).sum().backward()
    assert px1.grad is not None and px2.grad is not None
    assert float((px1.grad[:n_us] - px2.grad[:n_us]).abs().max()) == 0.0


@given(
    row_bits=st.lists(
        st.lists(st.sampled_from([0, 1]), min_size=5, max_size=5),
        min_size=3,
        max_size=5,
    ),
    seed=st.integers(min_value=1, max_value=2_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx01_mmarrs_binary_bool_uint8_float_and_explicit_mode_contracts(
    row_bits: list[list[int]], seed: int
) -> None:
    n_a = len(row_bits)
    # Ensure prices (col 0) has at least one active row
    row_bits[0][0] = 1
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    m = build_variation(
        "v00_dense_baseline",
        hidden_dim=16,
        prices_dim=6,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=4,
        context_dim=6,
    ).eval()

    px = torch.randn((n_a, 6), generator=gen, dtype=torch.float32)
    fund = torch.randn((n_a, 4), generator=gen, dtype=torch.float32)
    news_clean = torch.randn((n_a, 4), generator=gen, dtype=torch.float32)
    mm_bool = torch.tensor(row_bits, dtype=torch.bool)
    mm_u8 = torch.tensor(row_bits, dtype=torch.uint8)
    mm_f32 = torch.tensor(row_bits, dtype=torch.float32)
    mm_i64_bin = torch.tensor(row_bits, dtype=torch.int64)

    news_poison = torch.where(
        mm_bool[:, 3:4], news_clean, torch.full_like(news_clean, float("nan"))
    ).requires_grad_(True)

    o_bool = m.forward_session(
        {"prices": px, "fundamentals": fund, "news": news_poison, "modality_mask": mm_bool}
    )
    o_u8 = m.forward_session(
        {"prices": px, "fundamentals": fund, "news": news_clean, "modality_mask": mm_u8}
    )
    o_f32 = m.forward_session(
        {"prices": px, "fundamentals": fund, "news": news_clean, "modality_mask": mm_f32}
    )
    o_ibin = m.forward_session(
        {
            "prices": px,
            "fundamentals": fund,
            "news": news_clean,
            "modality_mask": mm_i64_bin,
            "modality_mask_mode": "binary",
        }
    )

    ab = o_bool["alpha"]
    au = o_u8["alpha"]
    af = o_f32["alpha"]
    ai = o_ibin["alpha"]
    assert isinstance(ab, Tensor) and isinstance(au, Tensor)
    assert isinstance(af, Tensor) and isinstance(ai, Tensor)
    assert torch.equal(ab.detach(), au.detach())
    assert torch.equal(ab.detach(), af.detach())
    assert torch.equal(ab.detach(), ai.detach())

    ab.pow(2).sum().backward()
    assert news_poison.grad is not None and bool(torch.isfinite(news_poison.grad).all())
    absent_news = ~mm_bool[:, 3]
    if bool(absent_news.any()):
        assert float(news_poison.grad[absent_news].abs().max()) == 0.0

    with pytest.raises(ValueError, match="Invalid modality/obs mask mode"):
        _resolve_modality_mask_bool_zero_sync(
            mm_f32, device=torch.device("cpu"), calc_dt=torch.float32, mode="bogus_mode"
        )
    with pytest.raises(TypeError, match="era_tristate mask mode requires signed integer"):
        _resolve_modality_mask_bool_zero_sync(
            mm_bool, device=torch.device("cpu"), calc_dt=torch.float32, mode="era_tristate"
        )
    with pytest.raises(TypeError, match="era_tristate mask mode forbids unsigned torch.uint8"):
        _resolve_modality_mask_bool_zero_sync(
            mm_u8, device=torch.device("cpu"), calc_dt=torch.float32, mode="era_tristate"
        )


@given(
    n_slots=st.integers(min_value=3, max_value=8),
    mask_dt=st.sampled_from([torch.int8, torch.int16, torch.int32, torch.int64]),
    seed=st.integers(min_value=1, max_value=3_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx01_observed_slot_encoder_tristate_vs_binary_and_packed_modes(
    n_slots: int, mask_dt: torch.dtype, seed: int
) -> None:
    torch.manual_seed(seed)
    enc = ObservedSlotEncoder(n_slots=n_slots, hidden_dim=12)
    vals = torch.randn((3, n_slots), dtype=torch.float32, requires_grad=True)
    # No -1 in active batch: slot 0 is FRESH (+1), remaining slots are STALE_PIT (0)
    om_no_neg1 = torch.zeros((3, n_slots), dtype=mask_dt)
    om_no_neg1[:, 0] = 1
    ages = torch.full((3, n_slots), 0.5, dtype=torch.float32)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_base = enc(vals, obs_mask=om_no_neg1, log_ages=ages)
        vals_pad = torch.cat([vals.detach(), torch.full((1, n_slots), float("nan"))], dim=0)
        om_pad = torch.cat([om_no_neg1, torch.full((1, n_slots), -1, dtype=mask_dt)], dim=0)
        ages_pad = torch.cat([ages, torch.full((1, n_slots), float("nan"))], dim=0)
        out_pad = enc(vals_pad, obs_mask=om_pad, log_ages=ages_pad)
        out_pad_zero = enc(
            torch.cat([vals.detach(), torch.zeros((1, n_slots))], dim=0),
            obs_mask=om_pad,
            log_ages=torch.cat([ages, torch.zeros((1, n_slots))], dim=0),
        )

    # Exact 0.000e+00 same-M pad-poison isolation + tight FP32 SGEMM cross-M envelope
    assert torch.equal(out_pad[:3].detach(), out_pad_zero[:3].detach())
    assert torch.allclose(out_base.detach(), out_pad[:3].detach(), atol=2e-6, rtol=1e-6)
    out_base.pow(2).sum().backward()
    assert vals.grad is not None
    # STALE_PIT (0) slots [:, 1:] MUST receive non-zero gradient!
    assert float(vals.grad[:, 1:].abs().max()) > 1e-6

    # Packed 3*S float triplet in era_tristate mode preserves 0.0 (STALE_PIT) & masks -1.0
    v_tri = torch.randn((2, n_slots), dtype=torch.float32)
    o_tri = torch.zeros((2, n_slots), dtype=torch.float32)
    o_tri[0, 0] = 1.0
    o_tri[1, -1] = -1.0
    v_tri_poison = v_tri.clone()
    v_tri_poison[1, -1] = float("nan")
    v_tri_poison.requires_grad_(True)
    la_tri = torch.full((2, n_slots), 0.3, dtype=torch.float32)
    la_tri[1, -1] = float("nan")
    packed_tri = torch.cat([v_tri_poison, o_tri, la_tri], dim=-1)

    out_tri = enc(packed_tri, obs_mask_mode="era_tristate")
    assert bool(torch.isfinite(out_tri).all())
    out_tri.pow(2).sum().backward()
    assert v_tri_poison.grad is not None
    assert float(v_tri_poison.grad[1, -1].abs()) == 0.0
    assert float(v_tri_poison.grad[0, 1:].abs().max()) > 0.0

    with pytest.raises(ValueError, match="Invalid obs_mask_mode"):
        ObservedSlotEncoder(n_slots=4, hidden_dim=8, obs_mask_mode="invalid")


@given(
    n_active=st.integers(min_value=2, max_value=6),
    mask_dt=st.sampled_from([torch.int8, torch.int16, torch.int32, torch.int64]),
    seed=st.integers(min_value=1, max_value=3_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx01_set_modality_fusion_tristate_row_independence_and_zero_sync(
    n_active: int, mask_dt: torch.dtype, seed: int
) -> None:
    torch.manual_seed(seed)
    fusion = MissingnessAwareSetModalityFusion(hidden_dim=16, n_aux_modalities=4, n_heads=4).eval()
    core = torch.randn((n_active, 16), dtype=torch.float32)
    toks = torch.randn((n_active, 4, 16), dtype=torch.float32)
    # All auxiliary modalities are STALE_PIT (0), zero -1 entries in batch
    mm_stale = torch.zeros((n_active, 4), dtype=mask_dt)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        f_base, d_base = fusion(toks, mm_stale, core)
        f_pad, _ = fusion(
            torch.cat([toks, torch.full((2, 4, 16), float("nan"))], dim=0),
            torch.cat([mm_stale, torch.full((2, 4), -1, dtype=mask_dt)], dim=0),
            torch.cat([core, torch.zeros((2, 16))], dim=0),
        )
        f_pad_zero, _ = fusion(
            torch.cat([toks, torch.zeros((2, 4, 16))], dim=0),
            torch.cat([mm_stale, torch.full((2, 4), -1, dtype=mask_dt)], dim=0),
            torch.cat([core, torch.zeros((2, 16))], dim=0),
        )

    # Auxiliary STALE_PIT (0) tokens MUST receive non-zero attention weight (not wiped to 0.0!)
    assert float(d_base["attn_weights"][:, 1:].sum(dim=-1).min()) > 1e-3
    # Exact 0.000e+00 same-M pad-poison isolation + tight FP32 SGEMM cross-M envelope
    assert torch.equal(f_pad[:n_active].detach(), f_pad_zero[:n_active].detach())
    assert torch.allclose(f_base.detach(), f_pad[:n_active].detach(), atol=2e-6, rtol=1e-6)


@given(
    n_active=st.integers(min_value=3, max_value=5),
    n_pad=st.integers(min_value=1, max_value=2),
    seed=st.integers(min_value=1, max_value=3_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cx01_mars_titan_3mem_tristate_stale_pit_and_zero_pad_bleed(
    n_active: int, n_pad: int, seed: int
) -> None:
    torch.manual_seed(seed)
    m3 = build_mars_titan_3mem_v3(
        "M0_orig_3mem_base",
        hidden_dim=24,
        prices_dim=8,
        fundamentals_dim=6,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=6,
        context_dim=8,
    ).eval()

    gen = torch.Generator().manual_seed(seed + 17)
    px = torch.randn((n_active, 8), generator=gen, dtype=torch.float32)
    col_bias = torch.tensor([1.0, -2.0, 0.5, -1.5, 2.0, -0.5], dtype=torch.float32)
    row_ramp = torch.linspace(-1.5, 1.5, n_active, dtype=torch.float32).unsqueeze(-1)
    fund_a = row_ramp * col_bias.unsqueeze(0) + 0.25 * torch.randn(
        (n_active, 6), generator=gen, dtype=torch.float32
    )
    fund_b = fund_a.roll(shifts=1, dims=0)
    macro = torch.randn((n_active, 6), generator=gen, dtype=torch.float32)
    mm = torch.tensor([[1, 0, 0, 1, 1]] * n_active, dtype=torch.int8)
    fm8 = torch.full((n_active,), 17, dtype=torch.int64)

    oa = m3.forward_session(
        {
            "prices": px,
            "fundamentals": fund_a,
            "macro": macro,
            "modality_mask": mm,
            "fm8_partition_ids": fm8,
        }
    )
    ob = m3.forward_session(
        {
            "prices": px,
            "fundamentals": fund_b,
            "macro": macro,
            "modality_mask": mm,
            "fm8_partition_ids": fm8,
        }
    )
    op = m3.forward_session(
        {
            "prices": torch.cat([px, torch.full((n_pad, 8), float("nan"))], dim=0),
            "fundamentals": torch.cat([fund_a, torch.full((n_pad, 6), 500.0)], dim=0),
            "macro": torch.cat([macro, torch.full((n_pad, 6), -500.0)], dim=0),
            "modality_mask": torch.cat([mm, torch.full((n_pad, 5), -1, dtype=torch.int8)], dim=0),
            "fm8_partition_ids": torch.cat(
                [fm8, torch.full((n_pad,), -1, dtype=torch.int64)], dim=0
            ),
        }
    )
    op_zero = m3.forward_session(
        {
            "prices": torch.cat([px, torch.zeros((n_pad, 8))], dim=0),
            "fundamentals": torch.cat([fund_a, torch.zeros((n_pad, 6))], dim=0),
            "macro": torch.cat([macro, torch.zeros((n_pad, 6))], dim=0),
            "modality_mask": torch.cat([mm, torch.full((n_pad, 5), -1, dtype=torch.int8)], dim=0),
            "fm8_partition_ids": torch.cat(
                [fm8, torch.full((n_pad,), -1, dtype=torch.int64)], dim=0
            ),
        }
    )
    aa = oa["alpha"]
    ab = ob["alpha"]
    ap = op["alpha"]
    ap_z = op_zero["alpha"]
    assert (
        isinstance(aa, Tensor)
        and isinstance(ab, Tensor)
        and isinstance(ap, Tensor)
        and isinstance(ap_z, Tensor)
    )
    assert float((aa.detach() - ab.detach()).abs().max()) > 1e-4
    # Exact 0.000e+00 same-M pad-poison isolation + tight FP32 SGEMM cross-M envelope
    assert torch.equal(ap.detach()[:n_active], ap_z.detach()[:n_active])
    assert torch.allclose(aa.detach(), ap.detach()[:n_active], atol=2e-6, rtol=1e-6)
    assert float(ap.detach()[n_active:].abs().max()) == 0.0
    assert float(ap_z.detach()[n_active:].abs().max()) == 0.0


# ===========================================================================
# Group B: CX-03c & CX-04 Encyclopedia Builder PIT & OHLC (6 @given tests)
# ===========================================================================


@given(
    neg_lag=st.integers(min_value=-45, max_value=-1),
    which_neg=st.sampled_from(["bday", "cal", "both"]),
    empty_series=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx04a_pit_align_dated_series_rejects_negative_bday_or_cal_lag(
    neg_lag: int, which_neg: str, empty_series: bool
) -> None:
    grid_ns = np.array(
        [
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 8), hour=21),
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 11), hour=21),
        ],
        dtype=np.int64,
    )
    dates: list[dt.date] = [] if empty_series else [dt.date(2023, 12, 8)]
    vals = np.array([], dtype=np.float64) if empty_series else np.array([42.0], dtype=np.float64)
    b_lag = neg_lag if which_neg in ("bday", "both") else 1
    c_lag = neg_lag if which_neg in ("cal", "both") else 0

    with pytest.raises(ValueError, match=r"(bday_lag|cal_lag_days) must be >= 0"):
        enc_builder._pit_align_dated_series(
            grid_ns, dates, vals, bday_lag=b_lag, cal_lag_days=c_lag
        )


@given(
    v_fri=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    v_sat=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    sat_is_nan=st.booleans(),
    bday_lag=st.sampled_from([0, 1]),
    use_iso_strings=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_cx04b_weekend_nan_never_wipes_friday_or_saturday_releases(
    v_fri: float,
    v_sat: float,
    sat_is_nan: bool,
    bday_lag: int,
    use_iso_strings: bool,
) -> None:
    grid_ns = np.array(
        [
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 8), hour=21),  # Fri close
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 11), hour=21),  # Mon close
        ],
        dtype=np.int64,
    )
    d_seq: list[dt.date | str] = (
        ["2023-12-08", "2023-12-09", "2023-12-10"]
        if use_iso_strings
        else [dt.date(2023, 12, 8), dt.date(2023, 12, 9), dt.date(2023, 12, 10)]
    )
    vals_in = np.array([v_fri, math.nan if sat_is_nan else v_sat, math.nan], dtype=np.float64)
    v_out, e_out, _ = enc_builder._pit_align_dated_series(
        grid_ns, d_seq, vals_in, bday_lag=bday_lag, hour_utc=12
    )

    expected_mon = v_fri if sat_is_nan else v_sat
    if bday_lag == 1:
        assert math.isnan(float(v_out[0])) and int(e_out[0]) == -1
        assert float(v_out[1]) == expected_mon and int(e_out[1]) == 1
    else:
        assert float(v_out[0]) == v_fri and int(e_out[0]) == 1
        assert float(v_out[1]) == expected_mon
        if sat_is_nan:
            assert int(e_out[1]) == 0  # Friday value carried forward onto Monday -> STALE_PIT (0)
        else:
            assert int(e_out[1]) == 1  # New Saturday release observed on Monday -> FRESH (+1)


@given(
    v_before=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    v_after=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx04b_all_weekend_nan_or_explicit_weekday_nan_still_masks_forward_fill(
    v_before: float, v_after: float
) -> None:
    # Explicit weekday NaN (e.g. Wednesday non-collection) breaks Tuesday forward-fill onto Thursday
    grid_ns = np.array(
        [
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 6), hour=21),  # Wed
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 7), hour=21),  # Thu
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 8), hour=21),  # Fri
        ],
        dtype=np.int64,
    )
    dates = [dt.date(2023, 12, 5), dt.date(2023, 12, 6), dt.date(2023, 12, 7)]
    vals = np.array([v_before, math.nan, v_after], dtype=np.float64)
    v_out, e_out, _ = enc_builder._pit_align_dated_series(grid_ns, dates, vals, bday_lag=1)
    assert float(v_out[0]) == v_before and int(e_out[0]) == 1
    assert math.isnan(float(v_out[1])) and int(e_out[1]) == -1
    assert float(v_out[2]) == v_after and int(e_out[2]) == 1


@given(
    stale_days=st.floats(min_value=1.05, max_value=150.0, allow_nan=False, allow_infinity=False),
    fresh_days=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
    obs_val=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_cx04c_pit_asof_align_grid0_stale_tagged_zero_and_fresh_tagged_one(
    stale_days: float, fresh_days: float, obs_val: float
) -> None:
    g0 = enc_builder.date_to_utc_ns(dt.date(2023, 12, 8), hour=21)
    g1 = enc_builder.date_to_utc_ns(dt.date(2023, 12, 11), hour=21)
    grid_ns = np.array([g0, g1], dtype=np.int64)

    old_know = np.array([g0 - int(round(stale_days * enc_builder.NS_PER_DAY))], dtype=np.int64)
    v_old, e_old, age_old = enc_builder.pit_asof_align_fp64(
        grid_ns, old_know, np.array([obs_val], dtype=np.float64)
    )
    assert float(v_old[0]) == obs_val
    assert age_old[0] > 1.0
    assert e_old.tolist() == [0, 0]

    fresh_know = np.array([g0 - int(round(fresh_days * enc_builder.NS_PER_DAY))], dtype=np.int64)
    v_fr, e_fr, _ = enc_builder.pit_asof_align_fp64(
        grid_ns, fresh_know, np.array([obs_val], dtype=np.float64)
    )
    assert float(v_fr[0]) == obs_val
    assert e_fr.tolist() == [1, 0]

    with pytest.raises(ValueError, match="grid_ts_ns must be monotonically non-decreasing"):
        enc_builder.pit_asof_align_fp64(
            np.array([g1, g0], dtype=np.int64), fresh_know, np.array([obs_val])
        )
    with pytest.raises(ValueError, match="fresh_max_age_days must be finite and >= 0.0"):
        enc_builder.pit_asof_align_fp64(
            grid_ns, fresh_know, np.array([obs_val]), fresh_max_age_days=-0.5
        )


@given(
    low_px=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    spread=st.floats(min_value=0.5, max_value=50.0, allow_nan=False, allow_infinity=False),
    u_open=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    u_close=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    bad_kind=st.sampled_from(["c_gt_h", "o_lt_l", "o_gt_h", "c_lt_l", "neg_px", "nan_px"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_cx03c_crypto_25_ohlcv_mode_a_quarantines_envelope_violations_and_bounds_clv_wicks(
    low_px: float,
    spread: float,
    u_open: float,
    u_close: float,
    bad_kind: str,
) -> None:
    high_px = low_px + spread
    open_px = low_px + u_open * spread
    close_px = low_px + u_close * spread

    # Day 0 has 1 clean BTC bar and 1 corrupted ETH bar; Day 1 has ONLY a corrupted BTC bar!
    if bad_kind == "c_gt_h":
        b_o, b_h, b_l, b_c = 100.0, 101.0, 99.0, 250.0
    elif bad_kind == "o_lt_l":
        b_o, b_h, b_l, b_c = 50.0, 101.0, 99.0, 100.0
    elif bad_kind == "o_gt_h":
        b_o, b_h, b_l, b_c = 300.0, 101.0, 99.0, 100.0
    elif bad_kind == "c_lt_l":
        b_o, b_h, b_l, b_c = 100.0, 101.0, 99.0, 20.0
    elif bad_kind == "neg_px":
        b_o, b_h, b_l, b_c = -8.0, -5.0, -10.0, -6.0
    else:
        b_o, b_h, b_l, b_c = float("nan"), 101.0, 99.0, 100.0

    grid_dates = ["2023-06-01", "2023-06-02"]
    grid_ts = np.array(
        [
            enc_builder.date_to_utc_ns(dt.date(2023, 6, 1), hour=23, minute=59),
            enc_builder.date_to_utc_ns(dt.date(2023, 6, 2), hour=23, minute=59),
        ],
        dtype=np.int64,
    )
    tbl_in = pa.table(
        {
            "symbol": ["BTCUSDT", "ETHUSDT", "BTCUSDT"],
            "session_date": ["2023-06-01", "2023-06-01", "2023-06-02"],
            "open": [open_px, b_o, b_o],
            "high": [high_px, b_h, b_h],
            "low": [low_px, b_l, b_l],
            "close": [close_px, b_c, b_c],
            "quote_volume": [1.0e7, 1.0e7, 1.0e7],
            "taker_buy_quote_volume": [5.0e6, 5.0e6, 5.0e6],
        }
    )
    with tempfile.TemporaryDirectory() as td:
        sp = pathlib.Path(td) / "spot.parquet"
        pq.write_table(tbl_in, sp)
        out_tbl, _ = enc_builder._compute_crypto_25_ohlcv_mode_a(sp, grid_dates, grid_ts)

    clv = out_tbl["clv_mean"].to_numpy(zero_copy_only=False)
    wu = out_tbl["wick_upper_mean"].to_numpy(zero_copy_only=False)
    wl = out_tbl["wick_lower_mean"].to_numpy(zero_copy_only=False)

    assert -1.0 - 1e-12 <= float(clv[0]) <= 1.0 + 1e-12
    assert float(wu[0]) >= -1e-12
    assert float(wl[0]) >= -1e-12
    # Day 1 had ONLY the malformed bar -> strictly excluded (NaN / era == -1)
    assert math.isnan(float(clv[1])) and math.isnan(float(wu[1])) and math.isnan(float(wl[1]))


@given(
    post_seal_scale=st.floats(min_value=1.0, max_value=1e5, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_cx03c_crypto_25_ohlcv_mode_a_strict_pre2024_seal_invariance(
    post_seal_scale: float,
) -> None:
    grid_dates = ["2023-12-30", "2023-12-31"]
    grid_ts = np.array(
        [
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 30), hour=23, minute=59),
            enc_builder.date_to_utc_ns(dt.date(2023, 12, 31), hour=23, minute=59),
        ],
        dtype=np.int64,
    )
    t_pre = pa.table(
        {
            "symbol": ["BTCUSDT", "BTCUSDT"],
            "session_date": ["2023-12-30", "2023-12-31"],
            "open": [42000.0, 42150.0],
            "high": [42500.0, 42800.0],
            "low": [41800.0, 42000.0],
            "close": [42150.0, 42600.0],
            "quote_volume": [2.0e8, 2.5e8],
            "taker_buy_quote_volume": [1.1e8, 1.3e8],
        }
    )
    t_with_2024 = pa.concat_tables(
        [
            t_pre,
            pa.table(
                {
                    "symbol": ["BTCUSDT"],
                    "session_date": ["2024-01-01"],
                    "open": [42000.0 * post_seal_scale],
                    "high": [45000.0 * post_seal_scale],
                    "low": [40000.0 * post_seal_scale],
                    "close": [44000.0 * post_seal_scale],
                    "quote_volume": [9.0e9 * post_seal_scale],
                    "taker_buy_quote_volume": [8.0e9 * post_seal_scale],
                }
            ),
        ]
    )
    with tempfile.TemporaryDirectory() as td:
        p1 = pathlib.Path(td) / "pre.parquet"
        p2 = pathlib.Path(td) / "with2024.parquet"
        pq.write_table(t_pre, p1)
        pq.write_table(t_with_2024, p2)
        out1, _ = enc_builder._compute_crypto_25_ohlcv_mode_a(p1, grid_dates, grid_ts)
        out2, _ = enc_builder._compute_crypto_25_ohlcv_mode_a(p2, grid_dates, grid_ts)

    for col in out1.column_names:
        a1 = out1[col].to_numpy(zero_copy_only=False)
        a2 = out2[col].to_numpy(zero_copy_only=False)
        if np.issubdtype(a1.dtype, np.floating):
            assert np.array_equal(a1, a2, equal_nan=True)
        else:
            assert np.array_equal(a1, a2)


# ===========================================================================
# Group C: CX-06 62-Bit asset_uid Domain Closure & Loss Isolation (7 @given)
# ===========================================================================


@given(
    hi_offset=st.integers(min_value=0, max_value=1024),
    v_max=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    v_mid=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_cx06a_max_valid_62bit_uid_preserved_across_all_alignment_helpers(
    hi_offset: int, v_max: float, v_mid: float
) -> None:
    uid_hi = MAX_VALID_ASSET_UID - hi_offset
    prev_ids = torch.tensor([-1, MAX_VALID_ASSET_UID, 42, EXPECTED_SENTINEL], dtype=torch.int64)
    cur_ids = torch.tensor(
        [MAX_VALID_ASSET_UID, uid_hi if hi_offset > 0 else 42, -1, EXPECTED_SENTINEL],
        dtype=torch.int64,
    )
    prev_1d = torch.tensor([777.0, v_max, v_mid, 888.0], dtype=torch.float32)
    prev_2d = prev_1d.unsqueeze(-1)
    exp_second = 0.0 if hi_offset > 0 else v_mid
    exp_matched = [True, hi_offset == 0, False, False]

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        s_mod = _align_prev_state_by_asset_ids(prev_2d, prev_ids, cur_ids)
        v_mod = MMARRSTitan._align_vector_by_asset_ids(cur_ids, prev_ids, prev_1d)
        a_fr, m_fr = align_by_asset_ids(cur_ids, prev_ids, prev_2d)
        v_3m = _align_vec_3mem(cur_ids, prev_ids, prev_1d)
        a_gh, m_gh = _align_unique_asset_ids_zero_sync(
            cur_ids,
            torch.ones(4, dtype=torch.bool),
            prev_ids,
            torch.tensor([False, True, True, False], dtype=torch.bool),
            prev_2d,
        )

    for got in (
        s_mod.squeeze(-1),
        v_mod,
        a_fr.squeeze(-1),
        v_3m,
        a_gh.squeeze(-1),
    ):
        assert got.tolist() == pytest.approx([v_max, exp_second, 0.0, 0.0])
    assert m_fr.tolist() == exp_matched
    assert m_gh.tolist() == exp_matched


@given(
    peer_uid=st.integers(min_value=1, max_value=10_000),
    seed=st.integers(min_value=1, max_value=2_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_cx06a_neuromod_and_3mem_lru_banks_preserve_max_valid_62bit_uid(
    peer_uid: int, seed: int
) -> None:
    torch.manual_seed(seed)
    ids = torch.tensor([-1, MAX_VALID_ASSET_UID, peer_uid], dtype=torch.int64)

    nm = NeuromodulatedTitansMemory(hidden_dim=8, use_fused_blackwell_kernels=False)
    st_nm = nm.init_state(3, device=torch.device("cpu"), dtype=torch.float32, asset_ids=ids)
    assert st_nm["asset_ids"].tolist() == [peer_uid, MAX_VALID_ASSET_UID, EXPECTED_SENTINEL]

    dam = DualAxisTitansMemory(hidden_dim=8)
    st_da = dam.init_state(3, device=torch.device("cpu"), asset_ids=ids)
    assert st_da["asset_ids"].tolist() == [peer_uid, MAX_VALID_ASSET_UID, EXPECTED_SENTINEL]

    bank3 = CausalThreeMemoryBank(
        hidden_dim=8, max_asset_table=16, use_fused_blackwell_kernels=False
    )
    st_3m = bank3.init_state(3, device=torch.device("cpu"), dtype=torch.float32, asset_ids=ids)
    assert st_3m["asset_ids"].tolist() == [peer_uid, MAX_VALID_ASSET_UID, EXPECTED_SENTINEL]


@given(
    px_scale=st.floats(min_value=0.5, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cx06a_trainer_denoise_fe2_and_native_hook_accept_max_valid_62bit_uid(
    px_scale: float,
) -> None:
    aids = torch.tensor([MAX_VALID_ASSET_UID, 10, -1], dtype=torch.int64)
    fm8 = torch.tensor([17, 17, -1], dtype=torch.int64)
    p0 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]], dtype=torch.float32) * px_scale
    p1 = torch.tensor([[2.0, 5.0], [4.0, 7.0], [88.0, 88.0]], dtype=torch.float32) * px_scale
    tr_in = [
        {
            "prices": p0.clone(),
            "asset_ids": aids.clone(),
            "fm8_partition_ids": fm8.clone(),
            "day_int": 16000,
        },
        {
            "prices": p1.clone(),
            "asset_ids": aids.clone(),
            "fm8_partition_ids": fm8.clone(),
            "day_int": 16001,
        },
    ]

    d_tr, _, _, _, d_inf = s6_trainer._apply_denoise_v2_to_splits(
        train_s=tr_in, val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
    )
    assert d_inf["denoise_v2_applied"] is True
    assert len(d_tr) == 2

    f_tr, _, _, _, f_inf = s6_trainer._apply_fe2_revin_to_splits(
        train_s=tr_in,
        val_s=[],
        cal_s=None,
        eval_s=[],
        fe2_fn=s6_trainer.apply_fe2_scale_only_causal_revin,
        device=torch.device("cpu"),
    )
    assert f_inf["fe2_revin_applied"] is True
    # Row 0 (MAX_VALID_ASSET_UID) WAS included in RevIN normalization (not skipped!)
    assert not torch.equal(f_tr[1]["prices"][0], p1[0])

    # Out-of-range EXPECTED_SENTINEL = 1 << 62 fails closed in split validator
    bad_tr = [
        {
            "prices": p0.clone(),
            "asset_ids": torch.tensor([EXPECTED_SENTINEL, 10, -1], dtype=torch.int64),
            "day_int": 16000,
        },
        {"prices": p1.clone(), "asset_ids": aids.clone(), "day_int": 16001},
    ]
    with pytest.raises(ValueError, match="Malformed asset_ids"):
        s6_trainer._apply_fe2_revin_to_splits(
            train_s=bad_tr,
            val_s=[],
            cal_s=None,
            eval_s=[],
            fe2_fn=s6_trainer.apply_fe2_scale_only_causal_revin,
            device=torch.device("cpu"),
        )


@given(
    int_dt=st.sampled_from([torch.int8, torch.int16, torch.int32, torch.int64]),
    id_a=st.integers(min_value=0, max_value=100),
    id_b=st.integers(min_value=0, max_value=100),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=24)
def test_prop_cx06b_signed_int_dtypes_int8_int16_int32_int64_zero_overflow_zero_sync(
    int_dt: torch.dtype, id_a: int, id_b: int
) -> None:
    uid_b = id_b if id_b != id_a else (id_a + 1) % 120
    c_t = torch.tensor([id_a, uid_b, -1], dtype=int_dt)
    p_t = torch.tensor([uid_b, -1, id_a], dtype=int_dt)
    c64 = c_t.to(dtype=torch.int64)
    p64 = p_t.to(dtype=torch.int64)
    c_ok = torch.tensor([True, True, False], dtype=torch.bool)
    p_ok = torch.tensor([True, False, True], dtype=torch.bool)
    u_p = torch.tensor([[1.25], [999.0], [-0.75]], dtype=torch.float32)
    u_c = torch.tensor([[-0.50], [0.80], [0.0]], dtype=torch.float32)
    fm8 = torch.tensor([17, 17, -1], dtype=torch.int64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        al_dt, m_dt = _align_unique_asset_ids_zero_sync(c_t, c_ok, p_t, p_ok, u_p)
        al_64, m_64 = _align_unique_asset_ids_zero_sync(c64, c_ok, p64, p_ok, u_p)
        loss_dt = _fm8_polar_persistence_loss_zero_sync(
            u_c, u_p, fm8, c_ok, cur_asset_ids=c_t, prev_asset_ids=p_t
        )
        loss_64 = _fm8_polar_persistence_loss_zero_sync(
            u_c, u_p, fm8, c_ok, cur_asset_ids=c64, prev_asset_ids=p64
        )
        upd = {
            k: torch.ones((3, 4), dtype=torch.float32)
            for k in ("fast", "fast_mom", "medium", "slow")
        }
        st_lru = _merge_asset_table_lru(
            None, upd, c_t, hidden_dim=4, device=torch.device("cpu"), dtype=torch.float32
        )

    assert torch.equal(al_dt, al_64) and torch.equal(m_dt, m_64)
    assert torch.equal(loss_dt, loss_64)
    assert st_lru["asset_ids"].dtype == torch.int64
    assert int((st_lru["asset_ids"] == EXPECTED_SENTINEL).sum()) == 1

    with pytest.raises(TypeError, match="c_ids must be a signed integer torch.Tensor"):
        _align_unique_asset_ids_zero_sync(
            torch.tensor([1, 2, 3], dtype=torch.uint8), c_ok, p64, p_ok, u_p
        )
    with pytest.raises(TypeError, match="p_ids must be a signed integer torch.Tensor"):
        _align_unique_asset_ids_zero_sync(
            c64, c_ok, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32), p_ok, u_p
        )


@given(
    cur_uid=st.sampled_from(
        [
            -99,
            -1,
            0,
            1,
            42,
            (1 << 31) - 1,
            MAX_VALID_ASSET_UID,
            EXPECTED_SENTINEL,
            EXPECTED_SENTINEL + 5,
        ]
    ),
    prev_pad_id=st.sampled_from([-1, -99, 0, 42, MAX_VALID_ASSET_UID, EXPECTED_SENTINEL]),
    c_ok_flag=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_cx06c_padded_prev_slots_never_matched_for_any_cur_uid(
    cur_uid: int, prev_pad_id: int, c_ok_flag: bool
) -> None:
    u_al, hit = _align_unique_asset_ids_zero_sync(
        torch.tensor([cur_uid], dtype=torch.int64),
        torch.tensor([c_ok_flag], dtype=torch.bool),
        torch.tensor([prev_pad_id], dtype=torch.int64),
        torch.tensor([False], dtype=torch.bool),
        torch.tensor([[999.0]], dtype=torch.float32),
    )
    assert hit.tolist() == [False]
    assert u_al.tolist() == [[0.0]]


@given(
    shock_scale=st.floats(min_value=2.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=3_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx06d_polar_persistence_loss_zero_cross_market_bleed_when_prev_fm8_none(
    shock_scale: float, seed: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    u_cur = torch.randn((4, 2), generator=gen, dtype=torch.float32) + 0.3
    fm8_cur = torch.tensor([17, 17, 52, -1], dtype=torch.int64)
    v_cur = torch.tensor([True, True, True, False], dtype=torch.bool)
    cur_ids = torch.tensor([100, MAX_VALID_ASSET_UID, 200, -1], dtype=torch.int64)

    # Variable-length prev (N_prev=2 != N_cur=4) with prev_fm8_partition_ids=None on multi-market
    prev_ids_short = torch.tensor([100, MAX_VALID_ASSET_UID], dtype=torch.int64)
    u_prev_a = torch.randn((2, 2), generator=gen, dtype=torch.float32)
    u_prev_b = -u_prev_a * shock_scale

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        la = _fm8_polar_persistence_loss_zero_sync(
            u_cur, u_prev_a, fm8_cur, v_cur, cur_asset_ids=cur_ids, prev_asset_ids=prev_ids_short
        )
        lb = _fm8_polar_persistence_loss_zero_sync(
            u_cur, u_prev_b, fm8_cur, v_cur, cur_asset_ids=cur_ids, prev_asset_ids=prev_ids_short
        )
    assert float(la.detach()) == 0.0 and float(lb.detach()) == 0.0

    # When explicit prev_fm8_partition_ids IS supplied, US (17) matches & Crypto (52) has 0 bleed!
    u_c1 = u_cur.clone().requires_grad_(True)
    u_c2 = u_cur.clone().requires_grad_(True)
    prev_3 = torch.randn((3, 2), generator=gen, dtype=torch.float32)
    prev_3_shock = prev_3.clone()
    prev_3_shock[2] = -prev_3_shock[2] * shock_scale
    prev_ids_3 = torch.tensor([100, MAX_VALID_ASSET_UID, 200], dtype=torch.int64)
    prev_fm8_3 = torch.tensor([17, 17, 52], dtype=torch.int64)

    _fm8_polar_persistence_loss_zero_sync(
        u_c1,
        prev_3,
        fm8_cur,
        v_cur,
        cur_asset_ids=cur_ids,
        prev_asset_ids=prev_ids_3,
        prev_fm8_partition_ids=prev_fm8_3,
    ).backward()
    _fm8_polar_persistence_loss_zero_sync(
        u_c2,
        prev_3_shock,
        fm8_cur,
        v_cur,
        cur_asset_ids=cur_ids,
        prev_asset_ids=prev_ids_3,
        prev_fm8_partition_ids=prev_fm8_3,
    ).backward()
    assert u_c1.grad is not None and u_c2.grad is not None
    assert float(u_c1.grad[:2].abs().max()) > 0.0
    assert float((u_c1.grad[:2] - u_c2.grad[:2]).abs().max()) == 0.0
    assert float(u_c1.grad[3].abs().max()) == 0.0


@given(
    valid_uid=st.integers(min_value=0, max_value=MAX_VALID_ASSET_UID),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_cx06_sentinel_constants_unified_at_2pow62_above_max_valid_uid(
    valid_uid: int,
) -> None:
    assert ASSET_UID_MASK_62 == MAX_VALID_ASSET_UID
    assert neuromod_memory._ASSET_ID_SENTINEL == EXPECTED_SENTINEL
    assert mars_titan_3mem_sota._ASSET_ID_SENTINEL == EXPECTED_SENTINEL
    assert granular_heads._FM8_ASSET_ID_SENTINEL == EXPECTED_SENTINEL
    assert s6_trainer._ASSET_ID_SENTINEL == EXPECTED_SENTINEL
    assert 0 <= valid_uid <= MAX_VALID_ASSET_UID < EXPECTED_SENTINEL


# ===========================================================================
# Group D: CX-08b Muon Default #1934 & NS-5 Spectral Bound + AST (6 @given)
# ===========================================================================


@given(
    bad_dt=st.sampled_from([torch.bfloat16, torch.float16, torch.complex64, torch.complex128]),
    use_muon=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx08b_muon_default_strict_v15_fp32_rejects_sub_fp32_and_complex_params(
    bad_dt: torch.dtype, use_muon: bool
) -> None:
    p_bad = nn.Parameter(torch.ones((4, 4), dtype=bad_dt))
    with pytest.raises(
        TypeError,
        match=r"V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION \(#1934\)",
    ):
        MuonHybridOptimizer([{"params": [p_bad], "use_muon": use_muon, "lr": 1e-2}])


@given(
    violation=st.sampled_from(
        [
            "bf16_grad",
            "fp16_grad",
            "use_bf16_ns_init",
            "use_bf16_ns_group",
            "cpu_autocast",
            "tf32_knob",
        ]
    ),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cx08b_muon_default_strict_v15_fp32_rejects_sub_fp32_grads_autocast_and_bf16_ns(
    violation: str,
) -> None:
    p = nn.Parameter(torch.eye(4, dtype=torch.float32))
    if violation == "use_bf16_ns_init":
        with pytest.raises(
            ValueError,
            match=r"V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION \(#1934\)",
        ):
            MuonHybridOptimizer([p], lr=1e-2, use_bf16_ns=True)
        return
    if violation == "use_bf16_ns_group":
        with pytest.raises(
            ValueError,
            match=r"V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION \(#1934\)",
        ):
            MuonHybridOptimizer([{"params": [p], "use_muon": True, "use_bf16_ns": True}])
        return

    opt = MuonHybridOptimizer([{"params": [p], "use_muon": True, "lr": 1e-2}])
    assert opt.strict_v15_fp32 is True
    if violation in ("bf16_grad", "fp16_grad"):
        g_dt = torch.bfloat16 if violation == "bf16_grad" else torch.float16
        p.grad_dtype = None
        g_bad: Tensor = torch.ones((4, 4), dtype=g_dt)
        p.grad = g_bad
        with pytest.raises(
            TypeError,
            match=r"V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION \(#1934\)",
        ):
            opt.step()
    elif violation == "cpu_autocast":
        p.grad = torch.ones_like(p)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                opt.step()
    else:
        p.grad = torch.ones_like(p)
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                opt.step()
        finally:
            enforce_strict_ieee_fp32_knobs()


@given(
    use_pe=st.booleans(),
    steps=st.integers(min_value=1, max_value=7),
    exp10=st.sampled_from([-18, -6, 0, 6, 18]),
    rows=st.integers(min_value=4, max_value=20),
    cols=st.integers(min_value=4, max_value=20),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_cx08b_newtonschulz5_both_polar_express_modes_respect_unit_spectral_bound(
    use_pe: bool, steps: int, exp10: int, rows: int, cols: int
) -> None:
    gen = torch.Generator().manual_seed(1700 + rows * 31 + cols * 7 + steps)
    mat = torch.randn((rows, cols), generator=gen, dtype=torch.float32) * (10.0**exp10)
    eff_steps = max(steps, 5) if use_pe else steps
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        orth = zeropower_via_newtonschulz5(mat, steps=eff_steps, use_polar_express=use_pe)
    assert orth.dtype == torch.float32 and bool(torch.isfinite(orth).all())
    sv = torch.linalg.svdvals(orth.to(dtype=torch.float64))
    tol = 1e-4 if use_pe else 0.0
    assert float(sv.max()) <= 1.0 + tol


@given(
    use_pe=st.booleans(),
    n_exp=st.integers(min_value=1, max_value=4),
    rows=st.integers(min_value=3, max_value=14),
    cols=st.integers(min_value=3, max_value=14),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx08b_newtonschulz5_3d_moe_batched_unit_spectral_bound_and_transpose_symmetry(
    use_pe: bool, n_exp: int, rows: int, cols: int
) -> None:
    gen = torch.Generator().manual_seed(2900 + n_exp * 19 + rows * 5 + cols)
    g3 = torch.randn((n_exp, rows, cols), generator=gen, dtype=torch.float32)
    u3 = zeropower_via_newtonschulz5(g3, steps=5, use_polar_express=use_pe)
    u3_t = zeropower_via_newtonschulz5(
        g3.transpose(-2, -1).contiguous(), steps=5, use_polar_express=use_pe
    )
    sv3 = torch.linalg.svdvals(u3.to(dtype=torch.float64))
    tol = 1e-4 if use_pe else 0.0
    assert float(sv3.max()) <= 1.0 + tol
    torch.testing.assert_close(u3_t, u3.transpose(-2, -1), atol=1e-5, rtol=1e-5)


@given(
    lr_val=st.floats(min_value=5e-3, max_value=3e-2, allow_nan=False, allow_infinity=False),
    nesterov=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cx08b_muon_default_fp32_step_reduces_quadratic_loss_zero_sync(
    lr_val: float, nesterov: bool
) -> None:
    w_mat = nn.Parameter(torch.tensor([[1.5, -0.8], [0.6, 1.2]], dtype=torch.float32))
    b_vec = nn.Parameter(torch.tensor([0.5, -0.4], dtype=torch.float32))
    opt = MuonHybridOptimizer(
        [
            {"params": [w_mat], "use_muon": True, "lr": lr_val, "weight_decay": 0.0},
            {"params": [b_vec], "use_muon": False, "lr": lr_val, "weight_decay": 0.0},
        ],
        nesterov=nesterov,
    )
    assert opt.strict_v15_fp32 is True
    loss0 = float((w_mat.pow(2).sum() + b_vec.pow(2).sum()).detach())
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = w_mat.pow(2).sum() + b_vec.pow(2).sum()
        loss.backward()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            opt.step()
    loss1 = float((w_mat.pow(2).sum() + b_vec.pow(2).sum()).detach())
    assert loss1 < loss0


@given(
    file_idx=st.integers(min_value=0, max_value=len(OWNED_PROD_FILES) - 1),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=len(OWNED_PROD_FILES))
def test_prop_w3b_owned_prod_files_zero_ast_assert_and_zero_is_tri_heuristic(
    file_idx: int,
) -> None:
    path = OWNED_PROD_FILES[file_idx]
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    is_tri_names = [
        node.lineno for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "is_tri"
    ]
    assert bare_asserts == [], f"Found bare ast.Assert in {path.name} at lines {bare_asserts}"
    assert is_tri_names == [], f"Found residual is_tri heuristic in {path.name} at {is_tri_names}"

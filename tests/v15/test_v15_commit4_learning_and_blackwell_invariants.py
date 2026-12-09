"""Commit 4 Unit B (`#2507`): Learning-quality killers, zero-sync hot paths & Blackwell invariants.

Pure IEEE FP32/FP64 property-based verification suite (CPU-only safe) covering:
  - ``INV-C4-01`` / ``C4-LEARN-P0-1``: Two-layer AGC gradient crush (`W_out=0` & final readouts).
  - ``INV-C4-02`` / ``C4-LEARN-P1-4``: Rollback suffix-sentinel ``(1<<62)-1`` & memory `-1` guard.
  - ``INV-C4-03`` / ``C4-DATA-P1-2``: ``PurgedScalerV15`` coverage gating & Moody's spread.
  - ``INV-C4-04`` / ``C4-LEARN-P1-1``: ``EraTag.STALE_PIT == 0`` LIVE parity with 3C Rank-Gauss.
  - ``INV-C4-05`` / ``C4-LEARN-P1-3``: FM-8-isolated ``MultiHorizonGranularHead`` & multi-task loss.
  - ``INV-C4-06`` / ``C4-SYS-P1-5/6``: Blackwell ``sm_120`` allocator/VRAM & pinned store.
  - ``C4-LEARN-P2-1``: Causal ``fm8_causal_log_dispersion`` & single-pass Rank-Gauss guard.
  - ``OPEN-MINOR-P2-A``: Exhaustive ``HorizonId`` slot resolution on 10H & 12H (`H_1MTH -> 9`).
  - ``#2475`` Item #1: Hot-path host-sync elimination (`SIMBAL`, `MoE`, `decision_head`,
    `factor_bridge`, `yaad_clip`, `CrossAssetAttention`) & ``#1934`` strict FP32 checks.
"""

from __future__ import annotations

import ast
import contextlib
import enum
import importlib.util
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.models.mmarrs.config import MMARRSConfig
from mars_titan.models.mmarrs.dl_training_sota import (
    adaptive_gradient_clip_,
    apply_mup_init_and_param_groups,
    v15_adaptive_gradient_clip_,
)
from mars_titan.models.mmarrs.granular_heads import (
    MMARRSMultiTaskLoss,
    MultiHorizonGranularHead,
)
from mars_titan.models.mmarrs.model import MMARRSTitan, _FM8BoundHeadProxy
from mars_titan.models.mmarrs.neuromod_memory import (
    _ASSET_ID_SENTINEL,
    NeuromodulatedTitansMemory,
)
from mars_titan.models.titans.cross_asset_attention import (
    CrossAssetAttention,
    CrossAssetAttentionConfig,
)
from mars_titan.ops.blackwell_fp32_profile import (
    DEFAULT_CUDA_ALLOCATOR_CONF,
    SM120_CUDA_ALLOCATOR_CONF,
    SM120_SAFE_VRAM_FRACTION_MPS2,
    SM120_SAFE_VRAM_FRACTION_SINGLE,
    build_blackwell_profile,
    resolve_allocator_conf,
    resolve_sm120_safe_vram_fraction,
)
from mars_titan.v15.contracts import (
    CANONICAL_12_HORIZON_CODES,
    HORIZON_ID_TO_SLOT12,
    DataMode,
    HorizonId,
    InstrumentType,
    MarketId,
)
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
    fm8_isolated_rank_gauss_fp32,
)
from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
    MAX_DYNAMIC_SMEM_BYTES_SM12X,
)
from mars_titan.v15.stats.purged_scaler_v15 import PurgedScalerV15
from mars_titan.v15.tier_b import intra_family_deep_coupling as idc
from mars_titan.v15.tier_b.high_density_public_sources import (
    HIGH_DENSITY_FEATURE_NAMES,
    INT64_MIN,
    PACK1_FRED_SPECS,
    PACK1_LOW_COVERAGE_MODE_A_SERIES,
    build_cross_market_fx_stress_bridge,
    parse_fred_pack1_csv,
)
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import _resolve_horizon_slot
from mars_titan.v15.tier_b.tournament_rung123_runner import ZeroCopySessionStore
from mars_titan.v15.tier_b.unified_2dataset_tape import UnifiedDatasetId

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT_PATH = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
CANONICAL_FM8_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
LEGACY_10_HORIZON_CODES: tuple[str, ...] = (
    "H_5M",
    "H_15M",
    "H_1H",
    "H_4H",
    "H_1D",
    "H_O2O",
    "H_7D",
    "H_1M",
    "H_3M",
    "H_1Y",
)

_TRAIN_MOD_CACHE: ModuleType | None = None


def _load_train_script_module() -> ModuleType:
    """Import ``scripts/train_and_certify_5families_fp32.py`` once without side effects."""
    global _TRAIN_MOD_CACHE
    if _TRAIN_MOD_CACHE is None:
        spec = importlib.util.spec_from_file_location(
            "train_and_certify_5families_fp32_c4_test", TRAIN_SCRIPT_PATH
        )
        assert spec is not None and spec.loader is not None, (
            f"Could not create module spec for {TRAIN_SCRIPT_PATH}"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _TRAIN_MOD_CACHE = mod
    return _TRAIN_MOD_CACHE


@contextlib.contextmanager
def _count_host_syncs() -> Iterator[dict[str, int]]:
    """Wrap real ``Tensor.item`` / ``Tensor.tolist`` / ``torch.unique`` to count calls."""
    counts = {"item": 0, "tolist": 0, "unique": 0}
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_unique = torch.unique

    def _wrapped_item(self: torch.Tensor) -> int | float | bool:
        counts["item"] += 1
        return orig_item(self)

    def _wrapped_tolist(self: torch.Tensor) -> object:
        counts["tolist"] += 1
        return orig_tolist(self)

    def _wrapped_unique(*args: object, **kwargs: object) -> object:
        counts["unique"] += 1
        return orig_unique(*args, **kwargs)

    torch.Tensor.item = _wrapped_item  # type: ignore[method-assign]
    torch.Tensor.tolist = _wrapped_tolist  # type: ignore[method-assign]
    torch.unique = _wrapped_unique  # type: ignore[assignment]
    try:
        yield counts
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        torch.unique = orig_unique  # type: ignore[assignment]


class _ForeignHorizonIntEnum(enum.IntEnum):
    H_1MTH = 7


# ---------------------------------------------------------------------------
# 1. INV-C4-01 / C4-LEARN-P0-1: Two-Layer AGC Gradient Crush Fix
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    hidden_dim=st.sampled_from([16, 32, 48]),
    grad_scale=st.floats(min_value=5.0, max_value=80.0, allow_nan=False, allow_infinity=False),
)
def test_inv_c4_01_agc_preserves_w_out_zero_and_readouts_while_clipping_hidden(
    seed: int, hidden_dim: int, grad_scale: float
) -> None:
    """``v15_adaptive_gradient_clip_`` protects Step-0 ``W_out=0`` rows & final readouts."""
    gen = torch.Generator().manual_seed(seed)

    class _ToyModel(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.hidden = nn.Linear(d, d, bias=True)
            with torch.no_grad():
                self.hidden.bias.zero_()
            self.out_proj = nn.Linear(d, d, bias=False)
            with torch.no_grad():
                self.out_proj.weight.zero_()
            self.granular = MultiHorizonGranularHead(hidden_dim=d)
            self.unified_12 = UnifiedHorizonHead(
                UnifiedHorizonHeadConfig(hidden_dim=d, n_horizons=12)
            )
            self.mup_readout = nn.Linear(d, 4, bias=False)
            self.mup_readout.weight._mup_role = "readout"  # type: ignore[attr-defined]

    model = _ToyModel(hidden_dim)
    for param in model.parameters():
        param.grad = torch.randn(param.shape, generator=gen, dtype=torch.float32) * grad_scale

    hidden_w_before = model.hidden.weight.grad.clone()
    hidden_b_before = model.hidden.bias.grad.clone()
    out_proj_before = model.out_proj.weight.grad.clone()
    alpha_before = model.granular.alpha_head.weight.grad.clone()
    q_med_before = model.granular.q_median.weight.grad.clone()
    tb_before = model.granular.tb_head.weight.grad.clone()
    u12_before = {
        name: p.grad.clone()
        for name, p in model.unified_12.named_parameters()
        if p.grad is not None
    }
    mup_before = model.mup_readout.weight.grad.clone()

    # Confirm legacy adaptive_gradient_clip_ WOULD crush out_proj.weight by ~100,000x
    legacy_probe = nn.Parameter(torch.zeros_like(model.out_proj.weight))
    legacy_probe.grad = torch.ones_like(legacy_probe) / math.sqrt(hidden_dim)
    adaptive_gradient_clip_([legacy_probe], clip_factor=0.01, eps=1e-3)
    legacy_row_norm = float(legacy_probe.grad.norm(dim=1).max().item())
    assert legacy_row_norm <= 1.1e-5, (
        f"Expected legacy AGC to crush zero row to <=1e-5, got {legacy_row_norm:.3e}"
    )

    v15_adaptive_gradient_clip_(
        model,
        agc_mode="all",
        clip_factor=0.01,
        eps=1e-3,
        exempt_single_zero_rows=True,
        exempt_final_readouts=True,
    )

    # Protected Step-0 W_out=0 rows & final linear readouts: exact 0.000e+00 change
    assert torch.equal(model.out_proj.weight.grad, out_proj_before), (
        "Step-0 W_out=0 out_proj.weight.grad was crushed by v15_adaptive_gradient_clip_"
    )
    assert torch.equal(model.granular.alpha_head.weight.grad, alpha_before), (
        "MultiHorizonGranularHead.alpha_head.weight.grad was clipped despite readout exemption"
    )
    assert torch.equal(model.granular.q_median.weight.grad, q_med_before), (
        "MultiHorizonGranularHead.q_median.weight.grad was clipped despite readout exemption"
    )
    assert torch.equal(model.granular.tb_head.weight.grad, tb_before), (
        "MultiHorizonGranularHead.tb_head.weight.grad was clipped despite readout exemption"
    )
    assert torch.equal(model.mup_readout.weight.grad, mup_before), (
        "muP-tagged readout weight.grad was clipped despite _mup_role == 'readout'"
    )
    readout_ids = idc.collect_v15_readout_param_ids(model.unified_12)
    assert len(readout_ids) > 0, "UnifiedHorizonHead produced zero readout param IDs"
    for name, p in model.unified_12.named_parameters():
        if id(p) in readout_ids:
            assert torch.equal(p.grad, u12_before[name]), (
                f"UnifiedHorizonHead readout param {name} was unexpectedly clipped"
            )

    # Ordinary hidden weights & 1D zero-init biases MUST STILL be clipped
    assert float(model.hidden.weight.grad.norm().item()) < float(hidden_w_before.norm().item()), (
        "Ordinary hidden.weight.grad was NOT clipped under v15_adaptive_gradient_clip_"
    )
    assert float(model.hidden.bias.grad.norm().item()) < float(hidden_b_before.norm().item()), (
        "Ordinary 1D zero-init hidden.bias.grad was NOT clipped (Landmine G regression)"
    )


def test_c4_learn_p0_1_exempt_final_readouts_flag_mup_tagging_and_train_script_ast() -> None:
    """Verify ``exempt_final_readouts=False``, non-bool rejection, muP tags & script AST."""
    head = MultiHorizonGranularHead(hidden_dim=16)
    with pytest.raises(TypeError, match="exempt_final_readouts must be bool"):
        v15_adaptive_gradient_clip_(head, exempt_final_readouts=1)  # type: ignore[arg-type]

    # exempt_final_readouts=False restores legacy clipping on alpha_head
    head.alpha_head.weight.grad = torch.full_like(head.alpha_head.weight, 5.0)
    before_norm = float(head.alpha_head.weight.grad.norm().item())
    v15_adaptive_gradient_clip_(head, agc_mode="all", clip_factor=0.01, exempt_final_readouts=False)
    after_norm = float(head.alpha_head.weight.grad.norm().item())
    assert after_norm < before_norm * 0.05, (
        f"Expected exempt_final_readouts=False to clip alpha_head ({before_norm} -> {after_norm})"
    )

    # muP tagging sets param._mup_role
    class _MupNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(8, 16)
            self.alpha_head = nn.Linear(16, 2)

    mup_net = _MupNet()
    apply_mup_init_and_param_groups(mup_net, base_lr=1e-3, width=16, base_width=16)
    assert getattr(mup_net.alpha_head.weight, "_mup_role", None) == "readout", (
        "apply_mup_init_and_param_groups did not tag alpha_head.weight with _mup_role='readout'"
    )

    # Train script AST must NOT call bare legacy adaptive_gradient_clip_
    tree = ast.parse(TRAIN_SCRIPT_PATH.read_text(encoding="utf-8"))
    legacy_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "adaptive_gradient_clip_"
    ]
    assert legacy_calls == [], (
        f"Found forbidden legacy adaptive_gradient_clip_ calls at lines {legacy_calls}"
    )

    train_mod = _load_train_script_module()
    probe_head = MultiHorizonGranularHead(hidden_dim=16)
    probe_head.alpha_head.weight.grad = torch.full_like(probe_head.alpha_head.weight, 10.0)
    saved = probe_head.alpha_head.weight.grad.clone()
    train_mod._apply_train_loop_agc_(probe_head, agc_mode="all", clip_factor=0.01)
    assert torch.equal(probe_head.alpha_head.weight.grad, saved), (
        "_apply_train_loop_agc_ clipped alpha_head readout gradient"
    )
    assert train_mod._apply_train_loop_agc_(probe_head, agc_mode="off") is None, (
        "_apply_train_loop_agc_ with agc_mode='off' must return None"
    )


# ---------------------------------------------------------------------------
# 2. INV-C4-02 / C4-LEARN-P1-4: Rollback Sentinel & Neuromod Memory `-1` Guard
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    n_old=st.integers(min_value=1, max_value=12),
    n_new=st.integers(min_value=1, max_value=18),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_inv_c4_02_where_tree_rollback_suffix_sentinel_no_phantom_minus_one(
    n_old: int, n_new: int, seed: int
) -> None:
    """Rollback on ``NeuromodulatedTitansMemory`` uses suffix sentinel ``(1<<62)-1`` only."""
    train_mod = _load_train_script_module()
    torch.manual_seed(seed)
    mem = NeuromodulatedTitansMemory(hidden_dim=8)
    ids_old = torch.arange(10, 10 + n_old * 10, 10, dtype=torch.long)
    ids_new = torch.arange(10, 10 + n_new * 10, 10, dtype=torch.long)
    x_old = torch.randn(n_old, 8, dtype=torch.float32)
    x_new = torch.randn(n_new, 8, dtype=torch.float32)

    st_old = mem.init_state(n_old, device=x_old.device, asset_ids=ids_old)
    st_old, _ = mem.update(x_old, st_old, asset_ids=ids_old)
    st_new, _ = mem.update(x_new, st_old, asset_ids=ids_new)

    rolled = train_mod._where_tree_step_gated(torch.tensor(False), st_new, st_old)
    r_ids = rolled["asset_ids"]
    assert bool((r_ids >= 0).all().item()), (
        f"Rollback introduced negative sentinel IDs: {r_ids.tolist()}"
    )
    real_ids = r_ids[r_ids < _ASSET_ID_SENTINEL]
    assert torch.equal(real_ids, ids_old), (
        f"Rollback real IDs {real_ids.tolist()} != expected {ids_old.tolist()}"
    )
    if real_ids.numel() > 1:
        assert bool((real_ids[1:] > real_ids[:-1]).all().item()), (
            f"Rollback real IDs are not strictly ascending: {real_ids.tolist()}"
        )

    # Bit-exact read parity against pre-step state st_old
    q = torch.randn(n_old, 8, dtype=torch.float32)
    read_old, _ = mem.read(q, st_old, asset_ids=ids_old)
    read_rolled, _ = mem.read(q, rolled, asset_ids=ids_old)
    assert torch.equal(read_rolled, read_old), (
        "Read after rejected-step rollback diverged from pre-step state st_old"
    )

    # Subsequent update must NOT accumulate phantom -1 rows
    st_after, _ = mem.update(x_old, rolled, asset_ids=ids_old)
    after_ids = st_after["asset_ids"]
    assert int((after_ids < 0).sum().item()) == 0, (
        f"Post-rollback update retained negative IDs: {after_ids.tolist()}"
    )
    real_after = after_ids[after_ids < _ASSET_ID_SENTINEL]
    assert torch.equal(real_after, ids_old), (
        f"Post-rollback update corrupted bank IDs: {real_after.tolist()} vs {ids_old.tolist()}"
    )


def test_c4_learn_p1_4_padding_uid_guard_and_legacy_3mem_compat() -> None:
    """``PADDING_ASSET_UID=-1`` never leaks into read/write; legacy ``B_fast`` compat intact."""
    train_mod = _load_train_script_module()
    torch.manual_seed(11)
    mem = NeuromodulatedTitansMemory(hidden_dim=8)

    # init_state & update with mixed negative / valid IDs
    raw_ids = torch.tensor([-1, 20, -5, 10], dtype=torch.long)
    x = torch.randn(4, 8, dtype=torch.float32)
    st0 = mem.init_state(4, device=x.device, asset_ids=raw_ids)
    assert int((st0["asset_ids"] < 0).sum().item()) == 0, (
        f"init_state leaked negative IDs: {st0['asset_ids'].tolist()}"
    )
    st1, _ = mem.update(x, st0, asset_ids=raw_ids)
    assert int((st1["asset_ids"] < 0).sum().item()) == 0, (
        f"update leaked negative IDs: {st1['asset_ids'].tolist()}"
    )
    # Reading with -1 returns strictly default zero-memory output (no cross-asset match)
    pad_q = torch.randn(2, 8, dtype=torch.float32)
    pad_ids = torch.tensor([-1, -1], dtype=torch.long)
    out_from_dirty, _ = mem.read(pad_q, st1, asset_ids=pad_ids)
    st_clean = mem.init_state(
        2, device=x.device, asset_ids=torch.tensor([999, 1000], dtype=torch.long)
    )
    out_from_clean, _ = mem.read(pad_q, st_clean, asset_ids=pad_ids)
    assert torch.equal(out_from_dirty, out_from_clean), (
        "Reading PADDING_ASSET_UID=-1 matched a stored memory slot"
    )

    # Legacy injected -1 inside prev_ids gets scrubbed on merge
    corrupted = dict(st1)
    corrupted["asset_ids"] = torch.tensor([-1, -1, 10, 20], dtype=torch.long)
    repaired, _ = mem.update(x[:2], corrupted, asset_ids=torch.tensor([10, 20], dtype=torch.long))
    assert int((repaired["asset_ids"] < 0).sum().item()) == 0, (
        f"Legacy negative prev_ids were not scrubbed: {repaired['asset_ids'].tolist()}"
    )

    # Legacy 3MEM dict with B_fast keeps [-1, -1, 10, 20] prefix behavior (Landmine E)
    old_3mem = {
        "asset_ids": torch.tensor([10, 20], dtype=torch.long),
        "B_fast": torch.ones(2, 4, dtype=torch.float32),
    }
    new_3mem = {
        "asset_ids": torch.tensor([5, 10, 20, 30], dtype=torch.long),
        "B_fast": torch.full((4, 4), 2.0, dtype=torch.float32),
    }
    rolled_3mem = train_mod._where_tree_step_gated(torch.tensor(False), new_3mem, old_3mem)
    assert rolled_3mem["asset_ids"].tolist() == [-1, -1, 10, 20], (
        f"Legacy 3MEM rollback compatibility broken: {rolled_3mem['asset_ids'].tolist()}"
    )


# ---------------------------------------------------------------------------
# 3. INV-C4-03 / C4-DATA-P1-2: PurgedScalerV15 Gating & Moody's BAA-AAA Spread
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    x_oos_val=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    train_obs_untrained=st.integers(min_value=0, max_value=7),
)
def test_inv_c4_03_purged_scaler_gates_zero_and_subthreshold_train_coverage(
    x_oos_val: float, train_obs_untrained: int
) -> None:
    """Columns with ``active_counts_ < min_active_samples`` output ``0.0`` + ``ERA_ABSENT (-1)``."""
    rng = np.random.default_rng(123)
    n_train = 40
    min_active = 8
    x_tr = np.zeros((n_train, 2), dtype=np.float64)
    x_tr[:, 0] = rng.normal(0.0, 1.0, size=n_train)
    p_tr = np.full((n_train, 2), -1, dtype=np.int8)
    p_tr[:, 0] = 1
    if train_obs_untrained > 0:
        x_tr[:train_obs_untrained, 1] = np.linspace(1.0, 2.0, train_obs_untrained)
        p_tr[:train_obs_untrained, 1] = 1

    sess_tr = np.arange(n_train, dtype=np.int64)
    mkt_tr = np.ones(n_train, dtype=np.int64)

    scaler = PurgedScalerV15(
        min_active_samples=min_active,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
        max_horizon_sessions=1,
    )
    scaler.fit(
        x_tr,
        sess_tr,
        val_start_session=n_train,
        market_ids=mkt_tr,
        presence_i8=p_tr,
    )
    assert bool(scaler.untrained_channel_mask_[0]) is False, (
        "Well-covered column 0 falsely flagged as untrained"
    )
    assert bool(scaler.untrained_channel_mask_[1]) is True, (
        f"Sub-threshold column 1 ({train_obs_untrained} < {min_active}) not flagged as untrained"
    )

    x_oos = np.array([[0.5, x_oos_val]], dtype=np.float64)
    p_oos = np.array([[1, 1]], dtype=np.int8)
    z_gated = scaler.transform(x_oos, presence_i8=p_oos)
    z_wp, p_wp = scaler.transform_with_presence(x_oos, presence_i8=p_oos)
    assert float(z_gated[0, 1]) == 0.0, (
        f"Untrained column emitted non-zero OOS shock {z_gated[0, 1]!r} for x={x_oos_val}"
    )
    assert float(z_wp[0, 1]) == 0.0 and int(p_wp[0, 1]) == -1, (
        f"transform_with_presence failed to gate untrained col: z={z_wp[0, 1]}, p={p_wp[0, 1]}"
    )
    assert int(p_wp[0, 0]) == 1, f"Trained column presence altered unexpectedly: {p_wp[0, 0]}"


def test_c4_data_p1_2_baml_legacy_identity_policy_validation_and_moodys_spread() -> None:
    """Verify ``BAMLH0A3HYC=12.64`` legacy vs gated, invalid policy errors & Moody's spread."""
    with pytest.raises(ValueError, match="zero_train_coverage_policy"):
        PurgedScalerV15(zero_train_coverage_policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zero_train_coverage_policy"):
        PurgedScalerV15(zero_train_coverage_policy=123)  # type: ignore[arg-type]

    rng = np.random.default_rng(7)
    x_tr = np.column_stack([rng.normal(0.0, 1.0, 24), np.zeros(24)])
    p_tr = np.column_stack([np.ones(24, dtype=np.int8), np.full(24, -1, dtype=np.int8)])
    sess = np.arange(24, dtype=np.int64)
    mkt = np.ones(24, dtype=np.int64)
    sc_leg = PurgedScalerV15(
        min_active_samples=8,
        zero_train_coverage_policy="legacy_identity",
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
        max_horizon_sessions=1,
    ).fit(x_tr, sess, val_start_session=24, market_ids=mkt, presence_i8=p_tr)
    z_leg = sc_leg.transform(
        np.array([[0.0, 12.64]]), presence_i8=np.array([[1, 1]], dtype=np.int8)
    )
    assert math.isclose(float(z_leg[0, 1]), math.asinh(12.64), rel_tol=1e-6, abs_tol=1e-6), (
        f"legacy_identity mismatch: got {z_leg[0, 1]:.6f}, expected {math.asinh(12.64):.6f}"
    )
    state = sc_leg.to_dict()
    assert state["zero_train_coverage_policy"] == "legacy_identity", (
        f"Missing/wrong policy in to_dict(): {state.get('zero_train_coverage_policy')!r}"
    )
    assert list(state["untrained_channel_mask"]) == [False, True], (
        f"Wrong untrained_channel_mask in to_dict(): {state.get('untrained_channel_mask')!r}"
    )

    # Moody's BAA - AAA spread registration & strict causal timestamps
    assert "p1_moodys_baa_aaa_spread_pct" in HIGH_DENSITY_FEATURE_NAMES, (
        "p1_moodys_baa_aaa_spread_pct missing from HIGH_DENSITY_FEATURE_NAMES"
    )
    spec_ids = PACK1_FRED_SPECS
    assert "DBAA" in spec_ids and "DAAA" in spec_ids, "DBAA/DAAA missing from PACK1_FRED_SPECS"
    assert spec_ids["BAMLH0A3HYC"].coverage_status == "LOW_COVERAGE_MODE_A", (
        f"BAMLH0A3HYC coverage_status={spec_ids['BAMLH0A3HYC'].coverage_status!r}"
    )
    for sid in ("BAMLC0A0CM", "BAMLH0A0HYM2", "BAMLH0A3HYC"):
        assert sid in PACK1_LOW_COVERAGE_MODE_A_SERIES, (
            f"{sid} missing from PACK1_LOW_COVERAGE_MODE_A_SERIES"
        )
        assert (
            PACK1_LOW_COVERAGE_MODE_A_SERIES[sid]["causal_full_history_proxy"]
            == "p1_moodys_baa_aaa_spread_pct"
        ), f"Unexpected proxy for {sid}: {PACK1_LOW_COVERAGE_MODE_A_SERIES[sid]!r}"

    dbaa_csv = b"observation_date,DBAA\n2020-01-02,3.90\n2020-01-06,4.15\n"
    daaa_csv = b"observation_date,DAAA\n2020-01-02,3.00\n2020-01-03,3.05\n"
    dbaa_df = parse_fred_pack1_csv(dbaa_csv, "DBAA")
    daaa_df = parse_fred_pack1_csv(daaa_csv, "DAAA")
    bridge = build_cross_market_fx_stress_bridge({"DBAA": dbaa_df, "DAAA": daaa_df})
    vals = bridge["p1_moodys_baa_aaa_spread_pct"].to_numpy(dtype=np.float64)
    av = bridge["p1_moodys_baa_aaa_spread_pct__avail_ts_ns"].to_numpy(dtype=np.int64)
    old_av = bridge["p1_moodys_baa_aaa_spread_pct__oldest_avail_ts_ns"].to_numpy(dtype=np.int64)
    grid = bridge["avail_ts_ns"].to_numpy(dtype=np.int64)

    expected = np.array([0.90, 0.85, 1.10], dtype=np.float64)
    np.testing.assert_allclose(vals, expected, rtol=0.0, atol=1e-12)
    assert bool((av <= grid).all()), "Causal violation: avail_ts_ns exceeded bridge grid timestamp"
    assert bool((old_av <= av).all()), "oldest_avail_ts_ns exceeded avail_ts_ns"
    assert int(av[1]) == int(daaa_df["avail_ts_ns"].iloc[1]), (
        "Row 1 avail_ts_ns must equal max(av_dbaa[0], av_daaa[1])"
    )
    assert int(old_av[1]) == int(dbaa_df["avail_ts_ns"].iloc[0]), (
        "Row 1 oldest_avail_ts_ns must equal min(av_dbaa[0], av_daaa[1])"
    )

    # Zero future peek: mutating an appended 2020-01-08 observation leaves earlier rows bit-exact
    dbaa_future = parse_fred_pack1_csv(dbaa_csv + b"2020-01-08,9.99\n", "DBAA")
    bridge_fut = build_cross_market_fx_stress_bridge({"DBAA": dbaa_future, "DAAA": daaa_df})
    np.testing.assert_array_equal(
        bridge_fut["p1_moodys_baa_aaa_spread_pct"].to_numpy()[: len(bridge)],
        vals,
    )
    assert int(av[0]) != INT64_MIN, "Valid Moody's spread row had INT64_MIN avail_ts_ns"


# ---------------------------------------------------------------------------
# 4. INV-C4-04 / C4-LEARN-P1-1: EraTag.STALE_PIT == 0 LIVE Parity with 3C
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    t_len=st.integers(min_value=1, max_value=4),
    n_assets=st.integers(min_value=4, max_value=14),
    n_feat=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_inv_c4_04_stale_pit_zero_matches_3c_rank_gauss(
    t_len: int, n_assets: int, n_feat: int, seed: int
) -> None:
    """B6 ``fm8_partitioned_gaussian_rank_features`` matches 3C with ``EraTag.STALE_PIT == 0``."""
    rng = np.random.default_rng(seed)
    # Include deliberate ties via rounding to 1 decimal place
    x_np = np.round(rng.normal(0.0, 3.0, size=(t_len, n_assets, n_feat)), 1).astype(np.float32)
    era_np = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(t_len, n_assets, n_feat))
    # Guarantee at least one STALE_PIT == 0 entry when n_assets >= 4
    era_np[0, :3, 0] = 0
    pids_np = rng.choice(np.array([17, 35, 52], dtype=np.int64), size=(n_assets,))
    pids_np[:3] = 17

    x_t = torch.from_numpy(x_np)
    era_t = torch.from_numpy(era_np)
    pids_t = torch.from_numpy(pids_np)

    y_b6 = idc.fm8_partitioned_gaussian_rank_features(
        x_t, fm8_partition_ids=pids_t, mask=era_t, clip_val=8.0
    )
    y_3c = fm8_isolated_rank_gauss_fp32(
        x_t,
        pids_t,
        era_tag=era_t,
        plotting_alpha=0.5,
        clip_val=8.0,
        backend="cpu",
    )
    assert y_b6.dtype == torch.float32, f"Expected float32 output, got {y_b6.dtype}"
    max_diff = float((y_b6 - y_3c).abs().max().item())
    assert max_diff <= 5e-6, (
        f"B6 vs 3C Rank-Gauss mismatch with STALE_PIT==0: max|diff|={max_diff:.3e}"
    )

    # Absent (-1) entries must be literal 0.0
    absent = era_t == -1
    if bool(absent.any().item()):
        assert float(y_b6[absent].abs().max().item()) == 0.0, (
            "ERA_ABSENT (-1) entries were not zeroed"
        )


def test_c4_learn_p1_1_tristate_mask_validation_and_event_col_mask() -> None:
    """Reject illegal signed/uint8 mask codes & support ``include_stale_pit=False``/event mask."""
    x = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]], dtype=torch.float32)
    pids = torch.tensor([17, 17, 17, 17], dtype=torch.long)

    # All STALE_PIT == 0 MUST be live (non-zero!) under default include_stale_pit=True
    stale_all = torch.zeros((4, 2), dtype=torch.int8)
    y_live = idc.fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=pids, mask=stale_all)
    assert float(y_live.abs().max().item()) > 0.5, (
        f"All-STALE_PIT==0 cross-section was wiped out: max|y|={y_live.abs().max().item()}"
    )

    # include_stale_pit=False zeroes STALE_PIT == 0 explicitly
    y_no_stale = idc.fm8_partitioned_gaussian_rank_features(
        x, fm8_partition_ids=pids, mask=stale_all, include_stale_pit=False
    )
    assert float(y_no_stale.abs().max().item()) == 0.0, (
        "include_stale_pit=False failed to zero STALE_PIT==0 entries"
    )

    # event_col_mask marks col 1 as event-only (0 excluded) while col 0 stays live (0 included)
    ev_mask = torch.tensor([False, True], dtype=torch.bool)
    y_ev = idc.fm8_partitioned_gaussian_rank_features(
        x, fm8_partition_ids=pids, mask=stale_all, event_col_mask=ev_mask
    )
    assert float(y_ev[:, 0].abs().max().item()) > 0.5, "Non-event STALE_PIT col 0 was zeroed"
    assert float(y_ev[:, 1].abs().max().item()) == 0.0, "Event-only STALE_PIT col 1 was not zeroed"

    # Illegal signed codes including int16 wrap-around attacks (256, 257)
    for bad_dtype, bad_val in [
        (torch.int8, -2),
        (torch.int8, 2),
        (torch.int8, 127),
        (torch.int8, -128),
        (torch.int16, 256),
        (torch.int16, 257),
        (torch.int32, -99),
        (torch.uint8, 2),
        (torch.uint8, 255),
    ]:
        bad_mask = torch.ones((4, 2), dtype=bad_dtype)
        bad_mask[0, 0] = bad_val
        with pytest.raises(ValueError, match="INVALID_ERA_TAG_MASK"):
            idc.fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=pids, mask=bad_mask)


# ---------------------------------------------------------------------------
# 5. INV-C4-05 / C4-LEARN-P1-3: FM-8-Isolated Granular Heads & Multi-Task Loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tabm_k", [1, 4])
def test_inv_c4_05_us500_crypto100_zero_session_bleed_and_unit_grad_cosine(tabm_k: int) -> None:
    """Mixed ``US(500)[17] + Crypto(100)[52]`` has literal ``0.000e+00`` bleed & ``1.0`` cosine."""
    torch.manual_seed(7)
    n_us, n_cr, d = 500, 100, 32
    head = MultiHorizonGranularHead(hidden_dim=d, tabm_k=tabm_k)
    n_h = len(head.horizons)
    loss_fn = MMARRSMultiTaskLoss(
        horizons=head.horizons,
        use_gaussian_rank_targets=True,
    )

    h_us_iso = torch.randn(n_us, d, dtype=torch.float32, requires_grad=True)
    h_us_mix = h_us_iso.detach().clone().requires_grad_(True)
    h_cr_a = torch.randn(n_cr, d, dtype=torch.float32) * 2.5 + 3.0
    h_cr_b = torch.randn(n_cr, d, dtype=torch.float32) * 15.0 - 12.0

    y_us = torch.randn(n_us, n_h, dtype=torch.float32) * 0.015
    y_cr_a = torch.randn(n_cr, n_h, dtype=torch.float32) * 0.08 + 0.04
    y_cr_b = torch.randn(n_cr, n_h, dtype=torch.float32) * 0.50 - 0.30
    exp_us = torch.randn(n_us, 3, dtype=torch.float32)
    exp_cr_a = torch.randn(n_cr, 3, dtype=torch.float32) * 4.0 + 2.0
    exp_cr_b = torch.randn(n_cr, 3, dtype=torch.float32) * 9.0 - 5.0

    pids_us = torch.full((n_us,), 17, dtype=torch.long)
    pids_mix = torch.cat(
        [torch.full((n_us,), 17, dtype=torch.long), torch.full((n_cr,), 52, dtype=torch.long)]
    )

    out_iso = head(h_us_iso, fm8_partition_ids=pids_us)
    out_mix_a = head(torch.cat([h_us_mix, h_cr_a], dim=0), fm8_partition_ids=pids_mix)

    alpha_bleed = float((out_mix_a["alpha"][:n_us] - out_iso["alpha"]).abs().max().item())
    pred_bleed = float(
        (out_mix_a["pred_return"][:n_us] - out_iso["pred_return"]).abs().max().item()
    )
    assert alpha_bleed == 0.0, f"US alpha bled from Crypto: {alpha_bleed:.3e}"
    assert pred_bleed == 0.0, f"US pred_return bled from Crypto: {pred_bleed:.3e}"

    # Multi-task loss gradient cosine vs isolated US(500) + 0 host syncs
    with _count_host_syncs() as loss_syncs:
        l_iso = loss_fn(
            step_outputs=[out_iso],
            targets={"returns": y_us},
            exposures=exp_us,
            fm8_partition_ids=pids_us,
        )["total"]
    assert sum(loss_syncs.values()) == 0, f"MMARRSMultiTaskLoss synced host: {loss_syncs}"
    l_iso.backward()
    g_iso = h_us_iso.grad.detach().clone()

    head.zero_grad(set_to_none=True)
    l_mix_a = loss_fn(
        step_outputs=[out_mix_a],
        targets={"returns": torch.cat([y_us, y_cr_a], dim=0)},
        exposures=torch.cat([exp_us, exp_cr_a], dim=0),
        fm8_partition_ids=pids_mix,
    )["total"]
    l_mix_a.backward()
    g_mix_a = h_us_mix.grad.detach().clone()

    # Exact invariance against arbitrary Crypto perturbation (A vs B)
    h_us_mix_b = h_us_iso.detach().clone().requires_grad_(True)
    out_mix_b = head(torch.cat([h_us_mix_b, h_cr_b], dim=0), fm8_partition_ids=pids_mix)
    l_mix_b = loss_fn(
        step_outputs=[out_mix_b],
        targets={"returns": torch.cat([y_us, y_cr_b], dim=0)},
        exposures=torch.cat([exp_us, exp_cr_b], dim=0),
        fm8_partition_ids=pids_mix,
    )["total"]
    l_mix_b.backward()
    g_mix_b = h_us_mix_b.grad.detach().clone()

    grad_delta_ab = float((g_mix_a - g_mix_b).abs().max().item())
    grad_cos = float(
        torch.nn.functional.cosine_similarity(
            g_iso.reshape(-1).double(), g_mix_a.reshape(-1).double(), dim=0
        ).item()
    )
    assert grad_delta_ab == 0.0, (
        f"US gradients changed when Crypto inputs perturbed (tabm_k={tabm_k}): {grad_delta_ab:.3e}"
    )
    assert grad_cos == pytest.approx(1.0, abs=1e-7), (
        f"US gradient cosine vs isolated US(500) was {grad_cos:.10f} (expected 1.0)"
    )


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_inv_c4_05_all_9_canonical_fm8_codes_zero_bleed_and_legacy_none(seed: int) -> None:
    """All 9 canonical FM-8 codes ``{17,18,22,23,35,38,39,52,53}`` isolate cleanly (incl. >31)."""
    torch.manual_seed(seed)
    head = MultiHorizonGranularHead(hidden_dim=16)
    per_part = 3
    pids = torch.tensor([c for c in CANONICAL_FM8_CODES for _ in range(per_part)], dtype=torch.long)
    h_base = torch.randn(len(pids), 16, dtype=torch.float32)
    h_pert = h_base.clone()
    # Perturb every non-53 partition violently (53 > 31 tests >32 bucket coverage!)
    h_pert[:-per_part] = h_pert[:-per_part] * 20.0 + 100.0

    with _count_host_syncs() as syncs:
        out_base = head(h_base, fm8_partition_ids=pids)
        out_pert = head(h_pert, fm8_partition_ids=pids)
    assert syncs["item"] == 0 and syncs["tolist"] == 0 and syncs["unique"] == 0, (
        f"MultiHorizonGranularHead.forward performed host syncs: {syncs}"
    )
    assert torch.equal(out_base["alpha"][-per_part:], out_pert["alpha"][-per_part:]), (
        "Partition 53 (>31) leaked signal from other partitions"
    )

    # fm8_partition_ids=None matches raw alpha_head(norm(h)) - mean(0) bit-identically
    out_none = head(h_base, fm8_partition_ids=None)
    raw_alpha = head.alpha_head(head.norm(h_base))
    expected_alpha = raw_alpha - raw_alpha.mean(dim=0, keepdim=True)
    assert torch.equal(out_none["alpha"], expected_alpha), (
        "fm8_partition_ids=None drifted from exact legacy alpha - alpha.mean(0)"
    )

    # Zero-sync aux loss isolation (listnet_tail + latent_cov + supcon)
    aux_loss_fn = MMARRSMultiTaskLoss(
        horizons=head.horizons,
        w_listnet_tail=0.1,
        w_latent_cov=0.1,
        w_supcon=0.1,
    )
    y_aux = torch.randn(len(pids), len(head.horizons), dtype=torch.float32) * 0.02
    y_aux_p = y_aux.clone()
    y_aux_p[:-per_part] = y_aux_p[:-per_part] * 50.0 + 3.0
    h_a = h_base.clone().requires_grad_(True)
    h_b = h_pert.clone().requires_grad_(True)
    with _count_host_syncs() as aux_syncs:
        la = aux_loss_fn(
            step_outputs=[head(h_a, fm8_partition_ids=pids)],
            targets={"returns": y_aux},
            final_hidden=h_a,
            fm8_partition_ids=pids,
        )["total"]
    assert sum(aux_syncs.values()) == 0, f"Aux FM-8 losses synced host: {aux_syncs}"
    la.backward()
    lb = aux_loss_fn(
        step_outputs=[head(h_b, fm8_partition_ids=pids)],
        targets={"returns": y_aux_p},
        final_hidden=h_b,
        fm8_partition_ids=pids,
    )["total"]
    lb.backward()
    assert torch.equal(h_a.grad[-per_part:], h_b.grad[-per_part:]), (
        "Aux FM-8 losses leaked gradients into partition 53"
    )


def test_c4_learn_p1_3_invalid_fm8_ids_and_model_proxy() -> None:
    """Invalid ``fm8_partition_ids`` fail closed; ``_FM8BoundHeadProxy`` enforces zero bleed."""
    head = MultiHorizonGranularHead(hidden_dim=16)
    h = torch.randn(4, 16, dtype=torch.float32)
    with pytest.raises(TypeError, match="fm8_partition_ids"):
        head(h, fm8_partition_ids=torch.tensor([True, False, True, False]))
    with pytest.raises(TypeError, match="fm8_partition_ids"):
        head(h, fm8_partition_ids=torch.tensor([17.0, 17.0, 52.0, 52.0]))
    with pytest.raises(ValueError, match="fm8_partition_ids"):
        head(h, fm8_partition_ids=torch.tensor([17, 17], dtype=torch.long))

    pids = torch.tensor([17, 17, 52, 52], dtype=torch.long)
    proxy = _FM8BoundHeadProxy(head, pids)
    h2 = h.clone()
    h2[2:] += 50.0
    assert torch.equal(proxy(h)["alpha"][:2], proxy(h2)["alpha"][:2]), (
        "_FM8BoundHeadProxy failed to forward fm8_partition_ids"
    )
    assert proxy.horizons == head.horizons, "_FM8BoundHeadProxy __getattr__ delegation failed"

    # Smoke-check MMARRSTitan instantiates cleanly with updated model.py
    cfg = MMARRSConfig(
        hidden_dim=16,
        prices_dim=8,
        fundamentals_dim=4,
        macro_dim=4,
        use_fused_blackwell_kernels=False,
    )
    m = MMARRSTitan(cfg)
    assert isinstance(m.head, MultiHorizonGranularHead), "MMARRSTitan.head type mismatch"


# ---------------------------------------------------------------------------
# 6. INV-C4-06 / C4-SYS-P1-5 & P1-6: Blackwell Allocator, VRAM & Pinning
# ---------------------------------------------------------------------------


def test_inv_c4_06_blackwell_allocator_vram_and_zero_copy_pinning() -> None:
    """Verify ``sm_120`` allocator/VRAM helpers, ``ZeroCopySessionStore`` & SMEM ceiling."""
    assert resolve_allocator_conf("sm_120") == SM120_CUDA_ALLOCATOR_CONF, (
        f"Expected SM120 split-cap allocator conf, got {resolve_allocator_conf('sm_120')!r}"
    )
    assert "max_split_size_mb:256" in SM120_CUDA_ALLOCATOR_CONF, (
        f"SM120_CUDA_ALLOCATOR_CONF missing max_split_size_mb:256: {SM120_CUDA_ALLOCATOR_CONF!r}"
    )
    # Default preserved for legacy test exact-string compatibility; opt-in wires split cap
    assert build_blackwell_profile("sm_120").allocator_conf == DEFAULT_CUDA_ALLOCATOR_CONF, (
        "Default build_blackwell_profile('sm_120').allocator_conf broke legacy compat"
    )
    prof_split = build_blackwell_profile("sm_120", use_sm120_split_cap=True)
    assert prof_split.allocator_conf == SM120_CUDA_ALLOCATOR_CONF, (
        f"use_sm120_split_cap=True did not apply split cap: {prof_split.allocator_conf!r}"
    )
    assert resolve_allocator_conf("sm_121") == DEFAULT_CUDA_ALLOCATOR_CONF, (
        "sm_121 unexpectedly received sm_120 split-cap allocator conf"
    )

    assert (
        resolve_sm120_safe_vram_fraction(max_parallel=1, env={}) == SM120_SAFE_VRAM_FRACTION_SINGLE
    ), "max_parallel=1 must yield single-worker VRAM fraction 0.875"
    assert (
        resolve_sm120_safe_vram_fraction(max_parallel=2, env={}) == SM120_SAFE_VRAM_FRACTION_MPS2
    ), "max_parallel=2 must yield MPS2 VRAM fraction 0.4375"
    assert (
        resolve_sm120_safe_vram_fraction(
            max_parallel=1, env={"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50"}
        )
        == SM120_SAFE_VRAM_FRACTION_MPS2
    ), "MPS env variable did not cap sm_120 VRAM fraction to 0.4375"
    for bad_mp in (0, 3, -1):
        with pytest.raises(ValueError, match="max_parallel"):
            resolve_sm120_safe_vram_fraction(max_parallel=bad_mp)
    for bad_type in (True, 1.5, "2"):
        with pytest.raises(TypeError, match="max_parallel"):
            resolve_sm120_safe_vram_fraction(max_parallel=bad_type)  # type: ignore[arg-type]

    train_mod = _load_train_script_module()
    assert (
        train_mod.resolve_cuda_memory_fraction(0.0, hardware_target="sm_120", market="US", env={})
        is None
    ), "Legacy bare resolve_cuda_memory_fraction(0.0, sm_120, US) must remain None"
    assert (
        train_mod.resolve_cuda_memory_fraction(
            0.0, hardware_target="sm_120", market="US", max_parallel=2, env={}
        )
        == SM120_SAFE_VRAM_FRACTION_MPS2
    ), "resolve_cuda_memory_fraction did not return 0.4375 for max_parallel=2 on sm_120"

    # ZeroCopySessionStore: NEVER pin unified RAM on sm_121 GB10!
    assert (
        ZeroCopySessionStore._should_pin_host_memory(
            True, cuda_available=True, device_capability=(12, 1)
        )
        is False
    ), "sm_121 unified LPDDR5X RAM must NOT be pinned by default"
    assert (
        ZeroCopySessionStore._should_pin_host_memory(
            True, cuda_available=True, device_capability=(12, 0)
        )
        is True
    ), "sm_120 discrete GDDR7 host memory SHOULD be pinned when requested"
    assert (
        ZeroCopySessionStore._should_pin_host_memory(
            False, cuda_available=True, device_capability=(12, 0)
        )
        is False
    ), "pin_requested=False must never pin host memory"

    # Truthful pinned_actual across copy_out in {True, False} on CPU
    store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    n_rows = 6
    store.append_session_arrays(
        features=np.ones((n_rows, 4), dtype=np.float32),
        asset_uid=np.arange(1, n_rows + 1, dtype=np.int64),
        market_id=np.full(n_rows, int(MarketId.US_EQ), dtype=np.int64),
        instrument_type=np.full(n_rows, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        session_id=np.array([1, 1, 2, 2, 3, 3], dtype=np.int64),
        decision_ts_ns=1_577_923_200_000_000_000
        + np.array([1, 1, 2, 2, 3, 3], dtype=np.int64) * 86_400_000_000_000,
        feature_presence_i8=np.ones((n_rows, 4), dtype=np.int8),
        targets=np.zeros(n_rows, dtype=np.float32),
    )
    for copy_out in (True, False):
        chunks = list(
            store.iter_double_buffered_chunks(chunk_sessions=2, pin_memory=True, copy_out=copy_out)
        )
        assert len(chunks) == 2, f"Expected 2 chunks, got {len(chunks)}"
        for ch in chunks:
            assert ch.pinned_actual is bool(ch.features_fp32.is_pinned()), (
                f"pinned_actual={ch.pinned_actual} != is_pinned()={ch.features_fp32.is_pinned()}"
            )

    # Read-only Blackwell sm_12x opt-in dynamic SMEM ceiling invariant (INV-C4-06)
    assert 0 < MAX_DYNAMIC_SMEM_BYTES_SM12X <= 101_376, (
        f"MAX_DYNAMIC_SMEM_BYTES_SM12X={MAX_DYNAMIC_SMEM_BYTES_SM12X} exceeds 99 KiB sm_12x limit"
    )


# ---------------------------------------------------------------------------
# 7. C4-LEARN-P2-1: Causal fm8_causal_log_dispersion & Single-Pass Rank-Gauss
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    t_len=st.integers(min_value=3, max_value=8),
    n_us=st.integers(min_value=4, max_value=10),
    n_cr=st.integers(min_value=4, max_value=10),
    n_feat=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_c4_learn_p2_1_causal_log_dispersion_future_and_fm8_isolation(
    t_len: int, n_us: int, n_cr: int, n_feat: int, seed: int
) -> None:
    """``fm8_causal_log_dispersion`` has ``0.0`` warmup, future peek & cross-market bleed."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(t_len, n_us + n_cr, n_feat, generator=gen, dtype=torch.float32)
    pids = torch.cat(
        [torch.full((n_us,), 17, dtype=torch.long), torch.full((n_cr,), 52, dtype=torch.long)]
    )

    disp = idc.fm8_causal_log_dispersion(x, fm8_partition_ids=pids)
    assert disp.shape == x.shape and disp.dtype == torch.float32, (
        f"Unexpected shape/dtype: {disp.shape}, {disp.dtype}"
    )
    assert float(disp[0].abs().max().item()) == 0.0, (
        f"Warmup step t=0 must be literal 0.0, got {disp[0].abs().max().item()}"
    )

    # Zero future peek: mutating t >= split leaves t < split bit-exact
    split = t_len // 2
    x_fut = x.clone()
    x_fut[split:] = x_fut[split:] * 50.0 + 123.0
    disp_fut = idc.fm8_causal_log_dispersion(x_fut, fm8_partition_ids=pids)
    assert torch.equal(disp[:split], disp_fut[:split]), (
        "Future values leaked into earlier causal log-dispersion steps"
    )

    # Zero cross-market FM-8 bleed: mutating Crypto leaves US bit-exact
    x_cr = x.clone()
    x_cr[:, n_us:, :] = x_cr[:, n_us:, :] * 100.0 - 77.0
    disp_cr = idc.fm8_causal_log_dispersion(x_cr, fm8_partition_ids=pids)
    assert torch.equal(disp[:, :n_us, :], disp_cr[:, :n_us, :]), (
        "Crypto volatility leaked into US causal log-dispersion"
    )

    # Streaming state equivalence (step-by-step == full 3D call)
    state = None
    step_outs = []
    for t in range(t_len):
        s_t, state = idc.fm8_causal_log_dispersion(
            x[t], fm8_partition_ids=pids, prev_ema_state=state, return_state=True
        )
        step_outs.append(s_t)
    stacked = torch.stack(step_outs, dim=0)
    assert float((stacked - disp).abs().max().item()) <= 1e-6, (
        f"Streaming dispersion diverged from 3D batch: max={(stacked - disp).abs().max().item()}"
    )


def test_c4_learn_p2_1_crash_8x_ln8_and_single_pass_rank_gauss_guard() -> None:
    """8x crash produces ``+ln(8) ≈ +2.07944``; ``already_rank_gauss=True`` skips re-ranking."""
    base = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32).unsqueeze(-1)
    x = torch.stack([base, base, base * 8.0], dim=0)  # [3, 5, 1]
    pids = torch.full((5,), 17, dtype=torch.long)
    disp = idc.fm8_causal_log_dispersion(x, fm8_partition_ids=pids, eps=1e-8)
    assert float(disp[0].abs().max().item()) == 0.0, "Warmup t=0 must be 0.0"
    assert float(disp[1].abs().max().item()) == 0.0, "Calm repeat t=1 must be 0.0"
    assert math.isclose(float(disp[2, 0, 0].item()), math.log(8.0), rel_tol=1e-5, abs_tol=1e-5), (
        f"8x crash expected +ln(8)={math.log(8.0):.6f}, got {disp[2, 0, 0].item():.6f}"
    )

    # Single-pass guard: already_rank_gauss=True preserves non-Gaussian scale (no re-ranking!)
    pre_ranked = torch.tensor([[0.1], [0.2], [0.3], [2.5]], dtype=torch.float32)
    mask = torch.tensor([[1], [0], [-1], [1]], dtype=torch.int8)
    p4 = torch.full((4,), 17, dtype=torch.long)
    out_guard = idc.fm8_partitioned_gaussian_rank_features(
        pre_ranked, fm8_partition_ids=p4, mask=mask, already_rank_gauss=True
    )
    expected = torch.tensor([[0.1], [0.2], [0.0], [2.5]], dtype=torch.float32)
    assert torch.equal(out_guard, expected), (
        f"already_rank_gauss=True altered pre-ranked active values: {out_guard.tolist()}"
    )


# ---------------------------------------------------------------------------
# 8. OPEN-MINOR-P2-A: Exhaustive HorizonId Slot Resolution (10H & 12H)
# ---------------------------------------------------------------------------


def test_open_minor_p2_a_all_horizon_id_members_10h_and_12h() -> None:
    """Every ``HorizonId`` member maps unambiguously (``H_1MTH -> 9``, NEVER ``0``!)."""
    # Explicit critical regression check
    assert (
        _resolve_horizon_slot(HorizonId.H_1MTH, CANONICAL_12_HORIZON_CODES, n_horizons=12) == 9
    ), "OPEN-MINOR-P2-A regression: HorizonId.H_1MTH did not map to slot 9 ('H_1MTH')"
    assert _resolve_horizon_slot(HorizonId.H_1M, CANONICAL_12_HORIZON_CODES, n_horizons=12) == 9, (
        "HorizonId.H_1M (1-month) did not map to slot 9 ('H_1MTH')"
    )
    assert (
        _resolve_horizon_slot(HorizonId.H_1MIN, CANONICAL_12_HORIZON_CODES, n_horizons=12) == 0
    ), "HorizonId.H_1MIN (1-min) did not map to slot 0 ('H_1M')"

    # Build real UnifiedHorizonOutput objects for 12H and 10H
    h_in = torch.zeros(2, 16, dtype=torch.float32)
    out_12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))(h_in)
    out_10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))(h_in)

    for member_name, h_enum in HorizonId.__members__.items():
        expected_12 = int(HORIZON_ID_TO_SLOT12[h_enum])
        got_sft_12 = _resolve_horizon_slot(h_enum, CANONICAL_12_HORIZON_CODES, n_horizons=12)
        got_idc_12 = idc.V15IntraFamilyCoupling._resolve_horizon_output_index(out_12, h_enum)
        assert got_sft_12 == expected_12, (
            f"12H SFT slot mismatch for HorizonId.{member_name}: {got_sft_12} != {expected_12}"
        )
        assert got_idc_12 == expected_12, (
            f"12H IDC slot mismatch for HorizonId.{member_name}: {got_idc_12} != {expected_12}"
        )

        if h_enum in (HorizonId.H_1MIN, HorizonId.H_30M):
            with pytest.raises(ValueError, match="not present|horizon|H_1MIN|H_30M"):
                _resolve_horizon_slot(h_enum, LEGACY_10_HORIZON_CODES, n_horizons=10)
            with pytest.raises(ValueError, match="not present|horizon|H_1MIN|H_30M"):
                idc.V15IntraFamilyCoupling._resolve_horizon_output_index(out_10, h_enum)
        else:
            expected_10 = int(h_enum.value)
            got_sft_10 = _resolve_horizon_slot(h_enum, LEGACY_10_HORIZON_CODES, n_horizons=10)
            got_u10 = _resolve_horizon_slot(h_enum, out_10.horizon_names, n_horizons=10)
            got_idc_10 = idc.V15IntraFamilyCoupling._resolve_horizon_output_index(out_10, h_enum)
            assert got_sft_10 == expected_10, (
                f"Legacy 10H SFT mismatch for {member_name}: {got_sft_10} != {expected_10}"
            )
            assert got_u10 == expected_10, (
                f"Unified 10H SFT mismatch for {member_name}: {got_u10} != {expected_10}"
            )
            assert got_idc_10 == expected_10, (
                f"Unified 10H IDC mismatch for {member_name}: {got_idc_10} != {expected_10}"
            )

    # Reject bool and foreign IntEnum fail-closed
    with pytest.raises(TypeError, match="bool|horizon"):
        _resolve_horizon_slot(True, CANONICAL_12_HORIZON_CODES, n_horizons=12)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="IntEnum|HorizonId|horizon"):
        _resolve_horizon_slot(
            _ForeignHorizonIntEnum.H_1MTH, CANONICAL_12_HORIZON_CODES, n_horizons=12
        )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(perm=st.permutations(list(CANONICAL_12_HORIZON_CODES)))
def test_open_minor_p2_a_permuted_12h_names(perm: list[str]) -> None:
    """Under arbitrary 12H head permutations, ``H_1MTH`` maps to ``'H_1MTH'``, not ``'H_1M'``."""
    names = tuple(perm)
    slot_mth = _resolve_horizon_slot(HorizonId.H_1MTH, names, n_horizons=12)
    slot_min = _resolve_horizon_slot(HorizonId.H_1MIN, names, n_horizons=12)
    assert names[slot_mth] == "H_1MTH", f"Permuted H_1MTH resolved to {names[slot_mth]!r}"
    assert names[slot_min] == "H_1M", f"Permuted H_1MIN resolved to {names[slot_min]!r}"


# ---------------------------------------------------------------------------
# 9. Item #9: Hot-Path Host-Sync Removal & #1934 Strict FP32 Checks
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    n_rows=st.integers(min_value=3, max_value=8),
    n_cols=st.integers(min_value=3, max_value=8),
    exp10=st.sampled_from([0.0, 20.0, 120.0]),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_hot_path_simbal_zero_sync_and_overflow_safe(
    n_rows: int, n_cols: int, exp10: float, seed: int
) -> None:
    """``_ScaleSafeSimbalLossFn`` runs with 0 host syncs even at ``1e120`` scale."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(n_rows, n_cols, generator=gen, dtype=torch.float64)
    w = (base * (10.0**exp10)).requires_grad_(True)
    with _count_host_syncs() as syncs:
        loss = idc._ScaleSafeSimbalLossFn.apply(w, 1e-12)
        loss.backward()
    assert syncs["item"] == 0 and syncs["tolist"] == 0 and syncs["unique"] == 0, (
        f"_ScaleSafeSimbalLossFn executed host syncs: {syncs}"
    )
    assert bool(torch.isfinite(loss).item()) and bool(torch.isfinite(w.grad).all().item()), (
        f"Non-finite SIMBAL output/grad at scale 1e{exp10}"
    )
    # Reference: sum(sqrt((W W^T - I)^2 + eps^2) - eps) / n_rows (avoid 1e240 overflow)
    scale = 10.0**exp10
    if exp10 <= 20.0:
        gram_ref = (base * scale) @ (base * scale).T
        diff_ref = gram_ref - torch.eye(n_rows, dtype=torch.float64)
        hyp = torch.hypot(diff_ref, torch.full_like(diff_ref, 1e-12)) - 1e-12
        ref_val = float((hyp.sum() / n_rows).item())
    else:
        gram_unit = base @ base.T
        ref_val = float((gram_unit.abs().sum() / n_rows).item()) * (scale**2)
    assert math.isclose(float(loss.item()), ref_val, rel_tol=1e-9, abs_tol=1e-12), (
        f"SIMBAL value mismatch at 1e{exp10}: got {loss.item():.6e} vs ref {ref_val:.6e}"
    )


def test_hot_path_moe_decision_head_bridge_yaad_zero_sync_and_parity() -> None:
    """Verify zero-sync fast paths & exact parity on MoE, decision head, bridge & YAAD."""
    torch.manual_seed(42)
    cfg = idc.V15DeepCouplingConfig(
        family_id="F3",
        hidden_dim=16,
        enabled=True,
    )
    coupling = idc.V15IntraFamilyCoupling(cfg)

    # 1) MoE regime coupling (B=64, N=12, 3 mkts {17, 35, 52})
    h_moe = torch.randn(64, 12, 16, dtype=torch.float32, requires_grad=True)
    logits = torch.randn(64, 12, cfg.n_moe_experts, dtype=torch.float32, requires_grad=True)
    pids_12 = torch.tensor([17] * 4 + [35] * 4 + [52] * 4, dtype=torch.long)

    with _count_host_syncs() as sync_moe_fast:
        out_moe_fast = coupling.apply_moe_regime_coupling(
            h_moe, logits, fm8_partition_id=pids_12, require_finite=False
        )
    assert out_moe_fast.router_diagnostics_available is True, (
        "Expected F3 MoE coupling to produce active router diagnostics"
    )
    assert sum(sync_moe_fast.values()) == 0, (
        f"MoE require_finite=False performed host syncs: {sync_moe_fast}"
    )

    with _count_host_syncs() as sync_moe_safe:
        out_moe_safe = coupling.apply_moe_regime_coupling(
            h_moe, logits, fm8_partition_id=pids_12, require_finite=True
        )
    assert sync_moe_safe["tolist"] == 0 and sync_moe_safe["unique"] == 0, (
        f"MoE require_finite=True still called tolist/unique: {sync_moe_safe}"
    )
    assert torch.equal(out_moe_fast.load_balance_loss, out_moe_safe.load_balance_loss), (
        "MoE fast vs safe load_balance_loss differed"
    )
    # 3 active FM-8 partitions with uniform causal prior sum(mean_p)=3.0 exactly
    assert math.isclose(
        float(out_moe_safe.load_balance_loss.item()), 3.0, rel_tol=1e-12, abs_tol=1e-12
    ), f"Unexpected 3-partition MoE load_balance_loss: {out_moe_safe.load_balance_loss.item()}"

    # 2) Decision head (B=64, N=12, 3 mkts) with perturbed W_out & live alpha spread
    with torch.no_grad():
        coupling.decision_q19_w_out.weight.fill_(0.4)
        coupling.decision_score_w_out.weight.normal_(0.0, 0.2)
    h_dec = torch.randn(64, 12, 16, dtype=torch.float32, requires_grad=True)
    alpha_shift = torch.tensor([-0.06, -0.02, 0.02, 0.06] * 3, dtype=torch.float32).view(1, 12, 1)
    raw_q = torch.randn(64, 12, 19, dtype=torch.float32) * 0.015 + alpha_shift
    q19 = torch.sort(raw_q, dim=-1).values.requires_grad_(True)
    budgets = {17: 0.4, 35: 0.3, 52: 0.3}

    with _count_host_syncs() as sync_dec_fast:
        dec_fast = coupling.compute_end_to_end_decision_head(
            h_dec,
            quantiles_19=q19,
            fm8_partition_id=pids_12,
            partition_gross_budgets=budgets,
            fast_train_mode=True,
            require_finite=False,
        )
    assert sum(sync_dec_fast.values()) == 0, (
        f"decision_head fast_train_mode=True performed host syncs: {sync_dec_fast}"
    )
    assert float(dec_fast.weights.abs().max().item()) > 0.01, (
        "Expected non-trivial portfolio weights with active decision W_out"
    )
    for code, b_share in budgets.items():
        w_part = dec_fast.weights[:, pids_12 == code]
        assert float(w_part.sum(dim=-1).abs().max().item()) <= 1e-5, (
            f"Partition {code} violated neutrality in fast_train_mode"
        )
        assert float(w_part.abs().sum(dim=-1).max().item()) <= b_share + 1e-5, (
            f"Partition {code} exceeded gross budget {b_share} in fast_train_mode"
        )
    dec_fast.weights.pow(2).sum().backward()
    assert q19.grad is not None and bool(torch.isfinite(q19.grad).all().item()), (
        "decision_head fast_train_mode=True produced missing or non-finite gradients"
    )
    assert float(q19.grad.abs().max().item()) > 0.0, (
        "decision_head fast_train_mode=True produced dead all-zero gradients"
    )

    q19_exact = q19.detach().clone().requires_grad_(True)
    with _count_host_syncs() as sync_dec_exact:
        dec_exact = coupling.compute_end_to_end_decision_head(
            h_dec.detach(),
            quantiles_19=q19_exact,
            fm8_partition_id=pids_12,
            partition_gross_budgets=budgets,
            fast_train_mode=False,
        )
    assert sync_dec_exact["unique"] == 0, (
        f"Exact decision_head still called torch.unique (baseline 129): {sync_dec_exact}"
    )
    max_w_diff = float((dec_fast.weights.detach() - dec_exact.weights.detach()).abs().max().item())
    assert max_w_diff <= 1e-4, (
        f"decision_head fast_train_mode parity drifted vs exact: max|dw|={max_w_diff:.3e}"
    )
    dec_exact.weights.pow(2).sum().backward()
    assert q19_exact.grad is not None, "Exact decision_head missing q19 gradient"
    max_g_diff = float((q19.grad - q19_exact.grad).abs().max().item())
    assert max_g_diff <= 1e-4, (
        f"decision_head fast_train_mode grad drifted vs exact: max|dg|={max_g_diff:.3e}"
    )

    # Zero cross-market bleed in fast_train_mode=True
    q19_pert = q19.detach().clone()
    q19_pert[:, 8:, :] += 0.25
    dec_pert = coupling.compute_end_to_end_decision_head(
        h_dec.detach(),
        quantiles_19=q19_pert,
        fm8_partition_id=pids_12,
        partition_gross_budgets=budgets,
        fast_train_mode=True,
    )
    assert torch.equal(dec_fast.weights.detach()[:, :8], dec_pert.weights.detach()[:, :8]), (
        "decision_head fast_train_mode=True leaked weights across FM-8 partitions"
    )

    # 3) Factor bridge & YAAD clip zero-sync + default fail-closed
    y_in = torch.randn(16, 8, dtype=torch.float32)
    with _count_host_syncs() as sync_yaad:
        y_clipped = idc.miras_yaad_clip_tensor_fp64(y_in, delta=0.5, require_finite=False)
    assert sum(sync_yaad.values()) == 0, f"YAAD require_finite=False synced: {sync_yaad}"
    assert bool(torch.isfinite(y_clipped).all().item()), "YAAD clipped output non-finite"

    y_nan = y_in.clone()
    y_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE values"):
        idc.miras_yaad_clip_tensor_fp64(y_nan, delta=0.5, require_finite=True)

    class _AddBridge(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 16, bias=False)

        def forward(self, h: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            return h + self.proj(f)

    fb_in = torch.randn(4, 16, dtype=torch.float32)
    fac = torch.randn(4, 6, dtype=torch.float32)
    bridge_mod = _AddBridge()
    with _count_host_syncs() as sync_fb:
        fb_out = idc.apply_v15_optional_factor_bridge(fb_in, bridge_mod, fac, require_finite=False)
    assert sum(sync_fb.values()) == 0, f"factor_bridge require_finite=False synced: {sync_fb}"
    assert fb_out.shape == fb_in.shape, f"factor_bridge shape mismatch: {fb_out.shape}"


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_hot_path_cross_asset_attention_coalesced_index_bit_exact(seed: int) -> None:
    """``CrossAssetAttention`` matches per-group reference bit-exactly with 1 coalesced alloc."""
    gen = torch.Generator().manual_seed(seed)
    layer = CrossAssetAttention(16, CrossAssetAttentionConfig(), seed=seed, dtype=torch.float32)
    with torch.no_grad():
        layer.out.weight.copy_(torch.randn(16, 16, generator=gen, dtype=torch.float32) * 0.25)

    markets = ("US", "CN", "CRYPTO", "US", "CN", "US", "CRYPTO", "CN")
    at = (1, 1, 1, 1, 1, 2, 1, 2)
    x = torch.randn(len(markets), 16, generator=gen, dtype=torch.float32)

    orig_tensor = torch.tensor
    int64_allocs = 0

    def _counting_tensor(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal int64_allocs
        if kwargs.get("dtype") is torch.int64:
            int64_allocs += 1
        return orig_tensor(*args, **kwargs)

    torch.tensor = _counting_tensor  # type: ignore[assignment]
    try:
        out = layer(x, markets, at)
    finally:
        torch.tensor = orig_tensor  # type: ignore[assignment]

    assert int64_allocs == 1, (
        f"Expected 1 coalesced int64 index allocation across multi-group batch, got {int64_allocs}"
    )

    # Manual exact per-group reference
    q, k, v = layer.qkv(layer.norm(x)).chunk(3, dim=-1)
    heads, width = layer.config.heads, layer.head_dim
    ref_rows = torch.zeros_like(x)
    groups: dict[tuple[str, int], list[int]] = {}
    for idx, key in enumerate(zip(markets, at, strict=True)):
        groups.setdefault(key, []).append(idx)
    for members in groups.values():
        m_idx = torch.tensor(members, dtype=torch.int64)
        qg = q.index_select(0, m_idx).view(len(members), heads, width).transpose(0, 1)
        kg = k.index_select(0, m_idx).view(len(members), heads, width).transpose(0, 1)
        vg = v.index_select(0, m_idx).view(len(members), heads, width).transpose(0, 1)
        scores = torch.matmul(qg, kg.transpose(-1, -2)) / math.sqrt(width)
        ctx = (
            torch.matmul(torch.softmax(scores, dim=-1), vg)
            .transpose(0, 1)
            .reshape(len(members), -1)
        )
        ref_rows.index_copy_(0, m_idx, ctx)
    ref_out = x + layer.out(ref_rows)
    assert torch.equal(out, ref_out), (
        f"Coalesced CrossAssetAttention drifted: max={(out - ref_out).abs().max().item():.3e}"
    )


def test_strict_ieee_fp32_runtime_enforced_1934() -> None:
    """Hoisted ``assert_v15_strict_fp32_runtime`` accepts pure FP32 & rejects autocast/bf16."""
    ok_tensor = torch.zeros(4, dtype=torch.float32)
    idc.assert_v15_strict_fp32_runtime(ok_tensor)

    bf16_tensor = torch.zeros(4, dtype=torch.bfloat16)
    with pytest.raises((TypeError, ValueError, RuntimeError), match="bfloat16|FP32|strict"):
        idc.assert_v15_strict_fp32_runtime(bf16_tensor)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        with pytest.raises(RuntimeError, match="autocast|FP32"):
            idc.assert_v15_strict_fp32_runtime(ok_tensor)


# ---------------------------------------------------------------------------
# 10. Commit 4 Follow-Up (#2515): +10 High-Signal Hypothesis Edge-Case Tests
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    batch_size=st.integers(min_value=2, max_value=8),
    n_per_mkt=st.integers(min_value=3, max_value=6),
    w_scale=st.floats(min_value=0.15, max_value=0.8, allow_nan=False, allow_infinity=False),
    market_neutral=st.booleans(),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_c4_decision_head_fast_vs_exact_no_2x_ste_double_grad(
    batch_size: int,
    n_per_mkt: int,
    w_scale: float,
    market_neutral: bool,
    seed: int,
) -> None:
    """Kills ``2.0x`` STE double-grad: ``fast_train_mode=True`` matches exact value & grad."""
    torch.manual_seed(seed)
    cfg = idc.V15DeepCouplingConfig(
        family_id="F3",
        hidden_dim=12,
        enabled=True,
        dfl_market_neutral=market_neutral,
    )
    coupling = idc.V15IntraFamilyCoupling(cfg)
    with torch.no_grad():
        coupling.decision_q19_w_out.weight.fill_(w_scale)
        coupling.decision_score_w_out.weight.normal_(0.0, w_scale * 0.5)

    n_assets = n_per_mkt * 3
    pids = torch.tensor([17] * n_per_mkt + [35] * n_per_mkt + [52] * n_per_mkt, dtype=torch.long)
    budgets = {17: 0.4, 35: 0.3, 52: 0.3}
    spread = torch.linspace(-0.07, 0.07, n_per_mkt, dtype=torch.float32).repeat(3)
    h_base = torch.randn(batch_size, n_assets, 12, dtype=torch.float32)
    q_base = torch.sort(
        torch.randn(batch_size, n_assets, 19, dtype=torch.float32) * 0.015
        + spread.view(1, n_assets, 1),
        dim=-1,
    ).values

    hf = h_base.clone().requires_grad_(True)
    qf = q_base.clone().requires_grad_(True)
    with _count_host_syncs() as syncs:
        df = coupling.compute_end_to_end_decision_head(
            hf,
            quantiles_19=qf,
            fm8_partition_id=pids,
            partition_gross_budgets=budgets,
            fast_train_mode=True,
            require_finite=False,
        )
    assert sum(syncs.values()) == 0, f"fast_train_mode=True performed host syncs: {syncs}"

    he = h_base.clone().requires_grad_(True)
    qe = q_base.clone().requires_grad_(True)
    de = coupling.compute_end_to_end_decision_head(
        he,
        quantiles_19=qe,
        fm8_partition_id=pids,
        partition_gross_budgets=budgets,
        fast_train_mode=False,
    )
    max_dw = float((df.weights.detach() - de.weights.detach()).abs().max().item())
    assert max_dw <= 1e-4, f"fast vs exact weight drift: max|dw|={max_dw:.3e}"

    target_w = torch.randn_like(df.weights)
    (df.weights * target_w).sum().backward()
    (de.weights * target_w).sum().backward()
    assert qf.grad is not None and qe.grad is not None, "Missing q19 gradients"
    assert hf.grad is not None and he.grad is not None, "Missing hidden h gradients"
    max_dg_q = float((qf.grad - qe.grad).abs().max().item())
    max_dg_h = float((hf.grad - he.grad).abs().max().item())
    assert max_dg_q <= 1e-4, f"q19 grad drift (possible 2x STE bug): max|dg|={max_dg_q:.3e}"
    assert max_dg_h <= 1e-4, f"h grad drift (possible 2x STE bug): max|dg|={max_dg_h:.3e}"
    qe_norm = float(qe.grad.norm().item())
    if qe_norm > 1e-5:
        ratio = float(qf.grad.norm().item()) / qe_norm
        assert 0.999 <= ratio <= 1.001, (
            f"Grad norm ratio {ratio:.6f} outside [0.999, 1.001] (STE double-grad check)"
        )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    lock_idx_us=st.integers(min_value=0, max_value=3),
    lock_val_us=st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_c4_decision_head_fast_locked_rows_and_fm8_isolation(
    lock_idx_us: int, lock_val_us: float, seed: int
) -> None:
    """Locked non-tradable rows preserve ``w_prev`` exactly with 0 syncs & 0 FM-8 bleed."""
    torch.manual_seed(seed)
    cfg = idc.V15DeepCouplingConfig(family_id="F3", hidden_dim=12, enabled=True)
    coupling = idc.V15IntraFamilyCoupling(cfg)
    with torch.no_grad():
        coupling.decision_q19_w_out.weight.fill_(0.35)
        coupling.decision_score_w_out.weight.normal_(0.0, 0.15)

    pids = torch.tensor([17] * 4 + [35] * 4 + [52] * 4, dtype=torch.long)
    budgets = {17: 0.4, 35: 0.3, 52: 0.3}
    h = torch.randn(3, 12, 12, dtype=torch.float32)
    q19 = torch.sort(torch.randn(3, 12, 19, dtype=torch.float32) * 0.03, dim=-1).values
    tradable = torch.ones(3, 12, dtype=torch.bool)
    tradable[:, lock_idx_us] = False
    w_prev = torch.zeros(3, 12, dtype=torch.float32)
    w_prev[:, lock_idx_us] = float(lock_val_us)

    with _count_host_syncs() as syncs:
        out_a = coupling.compute_end_to_end_decision_head(
            h,
            quantiles_19=q19,
            w_prev=w_prev,
            tradable_mask=tradable,
            fm8_partition_id=pids,
            partition_gross_budgets=budgets,
            fast_train_mode=True,
            require_finite=False,
        )
    assert sum(syncs.values()) == 0, f"Locked fast_train_mode synced host: {syncs}"
    locked_err = float((out_a.weights[:, lock_idx_us] - w_prev[:, lock_idx_us]).abs().max().item())
    assert locked_err == 0.0, f"Locked row moved away from w_prev: err={locked_err:.3e}"

    # Violently perturb CN (35) and CRYPTO (52); US (17) must stay bit-exact
    q_pert = q19.clone()
    q_pert[:, 4:, :] = q_pert[:, 4:, :] * 15.0 + 0.4
    wp_pert = w_prev.clone()
    wp_pert[:, 4:] = 0.02
    out_b = coupling.compute_end_to_end_decision_head(
        h,
        quantiles_19=q_pert,
        w_prev=wp_pert,
        tradable_mask=tradable,
        fm8_partition_id=pids,
        partition_gross_budgets=budgets,
        fast_train_mode=True,
    )
    assert torch.equal(out_a.weights[:, :4], out_b.weights[:, :4]), (
        "Locked fast_train_mode leaked non-US perturbations into US weights"
    )


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(
    n_us=st.integers(min_value=8, max_value=16),
    n_cr=st.integers(min_value=6, max_value=14),
    use_polar=st.booleans(),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_c4_multitask_loss_all_9_components_zero_fm8_bleed_and_zero_sync(
    n_us: int, n_cr: int, use_polar: bool, seed: int
) -> None:
    """All 9 ``MMARRSMultiTaskLoss`` terms run with 0 host syncs & ``0.000e+00`` FM-8 bleed."""
    torch.manual_seed(seed)
    d = 16
    head = MultiHorizonGranularHead(hidden_dim=d)
    n_h = len(head.horizons)
    gamma_h = nn.Parameter(torch.full((1, n_h), 0.02, dtype=torch.float32))
    loss_fn = MMARRSMultiTaskLoss(
        horizons=head.horizons,
        use_gaussian_rank_targets=True,
        w_sharpe=0.2,
        w_decor=0.2,
        w_listnet_tail=0.15,
        w_latent_cov=0.15,
        w_supcon=0.15,
        w_polar_cal=0.5,
    )
    pids = torch.cat(
        [torch.full((n_us,), 17, dtype=torch.long), torch.full((n_cr,), 52, dtype=torch.long)]
    )
    h_us = torch.randn(n_us, d, dtype=torch.float32)
    y_us = torch.randn(n_us, n_h, dtype=torch.float32) * 0.02
    exp_us = torch.randn(n_us, 3, dtype=torch.float32)
    lw_us = torch.rand(n_us, dtype=torch.float32) + 0.5
    comp_us = torch.randn(n_us, dtype=torch.float32) * 0.01

    def _run_case(scale_cr: float, shift_cr: float) -> tuple[torch.Tensor, dict[str, int]]:
        h_in = torch.cat(
            [h_us, torch.randn(n_cr, d, dtype=torch.float32) * scale_cr + shift_cr], dim=0
        ).requires_grad_(True)
        y_in = torch.cat(
            [y_us, torch.randn(n_cr, n_h, dtype=torch.float32) * scale_cr * 0.1 + shift_cr * 0.01],
            dim=0,
        )
        exp_in = torch.cat(
            [exp_us, torch.randn(n_cr, 3, dtype=torch.float32) * scale_cr + shift_cr], dim=0
        )
        lw_in = torch.cat([lw_us, torch.rand(n_cr, dtype=torch.float32) * scale_cr + 0.2], dim=0)
        comp_in = torch.cat([comp_us, torch.randn(n_cr, dtype=torch.float32) * scale_cr], dim=0)
        with _count_host_syncs() as syncs:
            pred = head(h_in, fm8_partition_ids=pids)
            if use_polar:
                u_norm = pred["alpha"] / pred["alpha"].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                pred["alpha_u"] = u_norm
                pred["alpha_cal_for_cal"] = u_norm.detach() * gamma_h
                pred["alpha_cal_for_pplus"] = u_norm * gamma_h.detach()
            res = loss_fn(
                step_outputs=[pred],
                targets={"returns": y_in},
                exposures=exp_in,
                companion_pred=comp_in,
                liquidity_weights=lw_in,
                final_hidden=h_in,
                fm8_partition_ids=pids,
            )
        expected_keys = (
            "total",
            "ic",
            "crps",
            "tb",
            "sharpe_turnover",
            "decor",
            "listnet_tail",
            "polar_cal",
            "latent_cov",
            "supcon",
        )
        for k in expected_keys:
            assert k in res and bool(torch.isfinite(res[k]).item()), (
                f"Loss component {k!r} missing or non-finite"
            )
        res["total"].backward()
        assert h_in.grad is not None, "Missing h_in.grad after multi-task backward"
        return h_in.grad[:n_us].detach().clone(), syncs

    g_us_a, syncs_a = _run_case(1.0, 0.0)
    g_us_b, syncs_b = _run_case(25.0, -17.0)
    assert sum(syncs_a.values()) == 0 and sum(syncs_b.values()) == 0, (
        f"Full 9-term MMARRSMultiTaskLoss synced host: a={syncs_a}, b={syncs_b}"
    )
    bleed = float((g_us_a - g_us_b).abs().max().item())
    assert bleed == 0.0, (
        f"9-term loss leaked Crypto perturbation into US grads (polar={use_polar}): {bleed:.3e}"
    )


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    bad_signed=st.one_of(
        st.integers(min_value=-32_768, max_value=-2),
        st.integers(min_value=2, max_value=32_767),
        st.sampled_from([-2, 2, -128, 127, 256, -256, 257]),
    ),
    bad_u8=st.integers(min_value=2, max_value=255),
    row_i=st.integers(min_value=0, max_value=3),
    col_j=st.integers(min_value=0, max_value=1),
)
def test_prop_c4_tristate_era_tag_illegal_codes_and_wraparound_rejected(
    bad_signed: int, bad_u8: int, row_i: int, col_j: int
) -> None:
    """Both Rank-Gauss & causal log-dispersion reject illegal signed/``uint8`` ``EraTag`` codes."""
    x = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    pids = torch.full((4,), 17, dtype=torch.long)

    m_i16 = torch.ones((4, 2), dtype=torch.int16)
    m_i16[row_i, col_j] = bad_signed
    with pytest.raises(ValueError, match="INVALID_ERA_TAG_MASK"):
        idc.fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=pids, mask=m_i16)
    with pytest.raises(ValueError, match="INVALID_ERA_TAG_MASK"):
        idc.fm8_causal_log_dispersion(x, fm8_partition_ids=pids, mask=m_i16)

    m_i64 = torch.ones((4, 2), dtype=torch.int64)
    m_i64[row_i, col_j] = bad_signed
    with pytest.raises(ValueError, match="INVALID_ERA_TAG_MASK"):
        idc.fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=pids, mask=m_i64)

    m_u8 = torch.ones((4, 2), dtype=torch.uint8)
    m_u8[row_i, col_j] = bad_u8
    with pytest.raises(ValueError, match="INVALID_ERA_TAG_MASK"):
        idc.fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=pids, mask=m_u8)


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    t_len=st.integers(min_value=1, max_value=3),
    n_assets=st.integers(min_value=5, max_value=12),
    n_feat=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_c4_tristate_partial_stale_and_event_col_mask_parity(
    t_len: int, n_assets: int, n_feat: int, seed: int
) -> None:
    """``event_col_mask`` zeroes ``STALE_PIT==0`` only on event cols; state cols match 3C."""
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.normal(0.0, 2.0, size=(t_len, n_assets, n_feat)).astype(np.float32))
    era = torch.from_numpy(
        rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(t_len, n_assets, n_feat))
    )
    era[0, :3, :] = 0  # Guarantee STALE_PIT == 0 present in every column
    pids = torch.from_numpy(rng.choice(np.array([17, 52], dtype=np.int64), size=(n_assets,)))
    pids[:3] = 17
    ev_flags = rng.choice(np.array([False, True]), size=(n_feat,))
    ev_flags[0] = False
    ev_flags[1] = True
    ev_mask = torch.from_numpy(ev_flags)

    y = idc.fm8_partitioned_gaussian_rank_features(
        x, fm8_partition_ids=pids, mask=era, event_col_mask=ev_mask, clip_val=8.0
    )
    # Build effective era_tag matching event_col_mask semantics (-1 on event cols where tag == 0)
    eff_era = era.clone()
    eff_era[:, :, ev_mask] = torch.where(
        era[:, :, ev_mask] == 0, torch.tensor(-1, dtype=torch.int8), era[:, :, ev_mask]
    )
    y_3c = fm8_isolated_rank_gauss_fp32(
        x, pids, era_tag=eff_era, plotting_alpha=0.5, clip_val=8.0, backend="cpu"
    )
    diff = float((y - y_3c).abs().max().item())
    assert diff <= 5e-6, f"event_col_mask parity vs 3C failed: max|diff|={diff:.3e}"
    ev_stale = (era == 0) & ev_mask.view(1, 1, n_feat)
    assert float(y[ev_stale].abs().max().item()) == 0.0, (
        "Event column STALE_PIT==0 entries were not zeroed"
    )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    counts_cfg=st.lists(st.integers(min_value=0, max_value=24), min_size=3, max_size=6),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_c4_purged_scaler_transform_with_presence_mixed_coverage(
    counts_cfg: list[int], seed: int
) -> None:
    """``transform_with_presence`` gates zero/sub-threshold cols & preserves trained presence."""
    rng = np.random.default_rng(seed)
    n_train, min_active = 28, 8
    n_feat = len(counts_cfg)
    x_tr = np.zeros((n_train, n_feat), dtype=np.float64)
    p_tr = np.full((n_train, n_feat), -1, dtype=np.int8)
    for col, cnt in enumerate(counts_cfg):
        if cnt > 0:
            x_tr[:cnt, col] = rng.normal(col * 2.0, 1.5, size=cnt)
            p_tr[:cnt, col] = rng.choice(np.array([0, 1], dtype=np.int8), size=cnt)

    sc = PurgedScalerV15(
        min_active_samples=min_active,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
        max_horizon_sessions=1,
    ).fit(
        x_tr,
        np.arange(n_train, dtype=np.int64),
        val_start_session=n_train,
        market_ids=np.ones(n_train, dtype=np.int64),
        presence_i8=p_tr,
    )
    x_oos = rng.normal(0.0, 50.0, size=(5, n_feat))
    p_oos = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(5, n_feat))
    z_out, p_out = sc.transform_with_presence(x_oos, presence_i8=p_oos)

    for col, cnt in enumerate(counts_cfg):
        if cnt < min_active:
            assert bool(sc.untrained_channel_mask_[col]) is True, (
                f"Col {col} (cnt={cnt}<{min_active}) not marked untrained"
            )
            assert float(np.abs(z_out[:, col]).max()) == 0.0, (
                f"Untrained col {col} leaked non-zero z={z_out[:, col]!r}"
            )
            assert bool((p_out[:, col] == -1).all()), (
                f"Untrained col {col} did not force ERA_ABSENT (-1): {p_out[:, col]!r}"
            )
        else:
            assert bool(sc.untrained_channel_mask_[col]) is False, (
                f"Trained col {col} (cnt={cnt}>={min_active}) falsely marked untrained"
            )
            assert np.array_equal(p_out[:, col], p_oos[:, col]), (
                f"Trained col {col} mutated presence_i8: {p_out[:, col]!r} vs {p_oos[:, col]!r}"
            )
            abs_rows = p_oos[:, col] == -1
            if bool(abs_rows.any()):
                assert float(np.abs(z_out[abs_rows, col]).max()) == 0.0, (
                    f"Trained col {col} emitted non-zero z on ERA_ABSENT row"
                )


@settings(derandomize=True, database=None, max_examples=16, deadline=None)
@given(
    raw_old_pos=st.lists(
        st.integers(min_value=0, max_value=40), min_size=1, max_size=6, unique=True
    ),
    n_old_pad=st.integers(min_value=0, max_value=3),
    raw_new=st.lists(st.integers(min_value=-3, max_value=40), min_size=1, max_size=12),
    accepted=st.booleans(),
    old_is_none=st.booleans(),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_c4_neuromod_rollback_padding_duplicates_and_gate_semantics(
    raw_old_pos: list[int],
    n_old_pad: int,
    raw_new: list[int],
    accepted: bool,
    old_is_none: bool,
    seed: int,
) -> None:
    """Unsorted/duplicate-``cur``/``-1`` IDs never produce negative or duplicate rollback slots."""
    train_mod = _load_train_script_module()
    torch.manual_seed(seed)
    mem = NeuromodulatedTitansMemory(hidden_dim=8)
    raw_old = [-1] * n_old_pad + raw_old_pos
    ids_old = torch.tensor(raw_old, dtype=torch.long)
    ids_new = torch.tensor(raw_new, dtype=torch.long)
    x_old = torch.randn(len(raw_old), 8, dtype=torch.float32)
    x_new = torch.randn(len(raw_new), 8, dtype=torch.float32)

    st_old = (
        None
        if old_is_none
        else mem.update(
            x_old,
            mem.init_state(len(raw_old), device=x_old.device, asset_ids=ids_old),
            asset_ids=ids_old,
        )[0]
    )
    st_new, _ = mem.update(x_new, st_old, asset_ids=ids_new)
    res = train_mod._where_tree_step_gated(torch.tensor(accepted), st_new, st_old)
    if old_is_none and not accepted:
        assert res is None or int((res["asset_ids"] < 0).sum().item()) == 0, (
            "Rollback with st_old=None emitted negative asset IDs"
        )
        return
    r_ids = res["asset_ids"]
    assert int((r_ids < 0).sum().item()) == 0, f"Negative IDs leaked: {r_ids.tolist()}"
    real = r_ids[r_ids < _ASSET_ID_SENTINEL]
    if real.numel() > 1:
        assert bool((real[1:] > real[:-1]).all().item()), (
            f"Real IDs not strictly ascending unique: {real.tolist()}"
        )
    ref = st_new if accepted else st_old
    assert ref is not None, "Expected non-None reference memory state"
    q_ids = torch.tensor(sorted({i for i in raw_old + raw_new if i >= 0} | {99}), dtype=torch.long)
    q = torch.randn(len(q_ids), 8, dtype=torch.float32)
    out_res, _ = mem.read(q, res, asset_ids=q_ids)
    out_ref, _ = mem.read(q, ref, asset_ids=q_ids)
    assert torch.equal(out_res, out_ref), (
        f"Memory read mismatch after gated step (accepted={accepted}, old_is_none={old_is_none})"
    )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    perm_12=st.permutations(list(range(12))),
    perm_10=st.permutations(list(range(10))),
)
def test_prop_c4_all_15_horizon_id_members_both_resolvers_permuted(
    perm_12: list[int], perm_10: list[int]
) -> None:
    """All 15 ``HorizonId`` members match exact semantic labels under 10H & 12H permutations."""
    from dataclasses import replace

    h_zero = torch.zeros(2, 16, dtype=torch.float32)
    base_12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))(h_zero)
    base_10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))(h_zero)
    names_12_canon = tuple(CANONICAL_12_HORIZON_CODES[i] for i in perm_12)
    names_12_uh = tuple(base_12.horizon_names[i] for i in perm_12)
    names_10_leg = tuple(LEGACY_10_HORIZON_CODES[i] for i in perm_10)
    names_10_uh = tuple(base_10.horizon_names[i] for i in perm_10)

    out_12_c = replace(base_12, horizon_names=names_12_canon)
    out_12_u = replace(base_12, horizon_names=names_12_uh)
    out_10_l = replace(base_10, horizon_names=names_10_leg)
    out_10_u = replace(base_10, horizon_names=names_10_uh)

    expected_12_label = {
        HorizonId.H_1MIN: {"H_1M", "H_1MIN"},
        HorizonId.H_1W: {"H_1W"},
        HorizonId.H_1MTH: {"H_1MTH"},
        HorizonId.H_3MTH: {"H_3MTH"},
    }
    expected_10_label = {
        HorizonId.H_1W: {"H_1W", "H_7D"},
        HorizonId.H_1MTH: {"H_1MTH", "H_1M"},
        HorizonId.H_3MTH: {"H_3MTH", "H_3M"},
    }
    for m_name, h_enum in HorizonId.__members__.items():
        ok_12 = expected_12_label.get(h_enum, {h_enum.name})
        for nm_tup, ho in ((names_12_canon, out_12_c), (names_12_uh, out_12_u)):
            s_sft = _resolve_horizon_slot(h_enum, nm_tup, n_horizons=12)
            s_idc = idc.V15IntraFamilyCoupling._resolve_horizon_output_index(ho, h_enum)
            assert s_sft == s_idc and nm_tup[s_sft] in ok_12, (
                f"12H mismatch for {m_name}: sft={nm_tup[s_sft]!r}, idc={nm_tup[s_idc]!r}"
            )
        if h_enum in (HorizonId.H_1MIN, HorizonId.H_30M):
            for nm_tup, ho in ((names_10_leg, out_10_l), (names_10_uh, out_10_u)):
                with pytest.raises(ValueError, match="not found"):
                    _resolve_horizon_slot(h_enum, nm_tup, n_horizons=10)
                with pytest.raises(ValueError, match="not present"):
                    idc.V15IntraFamilyCoupling._resolve_horizon_output_index(ho, h_enum)
        else:
            ok_10 = expected_10_label.get(h_enum, {h_enum.name})
            for nm_tup, ho in ((names_10_leg, out_10_l), (names_10_uh, out_10_u)):
                s_sft = _resolve_horizon_slot(h_enum, nm_tup, n_horizons=10)
                s_idc = idc.V15IntraFamilyCoupling._resolve_horizon_output_index(ho, h_enum)
                assert s_sft == s_idc and nm_tup[s_sft] in ok_10, (
                    f"10H mismatch for {m_name}: sft={nm_tup[s_sft]!r}, idc={nm_tup[s_idc]!r}"
                )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    d=st.sampled_from([16, 24]),
    clip_factor=st.floats(min_value=0.005, max_value=0.05, allow_nan=False, allow_infinity=False),
    agc_mode=st.sampled_from(["all", "exclude_f4"]),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_c4_agc_partial_zero_rows_and_unified_10h_readout_exemption(
    d: int, clip_factor: float, agc_mode: str, seed: int
) -> None:
    """Zero rows of ``out_proj``/``gate_proj`` stay ``1.0x`` while non-zero rows clip."""
    gen = torch.Generator().manual_seed(seed)

    class _MixedNet(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(width, width, bias=False)
            with torch.no_grad():
                self.gate_proj.weight.zero_()
                # Populate second half of rows non-zero so ONLY zero rows stay exempt
                self.gate_proj.weight[width // 2 :].normal_(0.0, 0.2, generator=gen)
            self.u10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=width, n_horizons=10))

    net = _MixedNet(d)
    for p in net.parameters():
        p.grad = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 25.0
    g_zero_before = net.gate_proj.weight.grad[: d // 2].clone()
    g_live_before = net.gate_proj.weight.grad[d // 2 :].clone()
    u10_rids = idc.collect_v15_readout_param_ids(net.u10)
    u10_before = {id(p): p.grad.clone() for p in net.u10.parameters() if id(p) in u10_rids}

    v15_adaptive_gradient_clip_(
        net,
        agc_mode=agc_mode,
        clip_factor=clip_factor,
        eps=1e-3,
        exempt_single_zero_rows=True,
        exempt_final_readouts=True,
    )
    assert torch.equal(net.gate_proj.weight.grad[: d // 2], g_zero_before), (
        "Step-0 zero rows of gate_proj.weight were clipped"
    )
    assert float(net.gate_proj.weight.grad[d // 2 :].norm().item()) < float(
        g_live_before.norm().item()
    ), "Non-zero trained rows of gate_proj.weight were NOT clipped"
    for p in net.u10.parameters():
        if id(p) in u10_rids:
            assert torch.equal(p.grad, u10_before[id(p)]), (
                "UnifiedHorizonHead(10) readout param was clipped despite exempt_final_readouts"
            )


@settings(derandomize=True, database=None, max_examples=14, deadline=None)
@given(
    k_mult=st.floats(min_value=0.05, max_value=200.0, allow_nan=False, allow_infinity=False),
    clip_val=st.floats(min_value=1.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_prop_c4_causal_log_dispersion_exact_shock_shift_invariance_and_bounds(
    k_mult: float, clip_val: float, shift: float
) -> None:
    """Uniform ``k_mult`` shock equals ``clip(ln(k_mult), ±clip_val)``, shift-invariant."""
    base = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0], dtype=torch.float32).unsqueeze(-1)
    # Include an ERA_ABSENT (-1) outlier row + STALE_PIT (0) live rows
    row_abs = torch.tensor([[1e5]], dtype=torch.float32)
    step0 = torch.cat([row_abs, base], dim=0)
    step1 = torch.cat([row_abs * -2.0, base + shift], dim=0)
    step2 = torch.cat([row_abs * 3.0, base * float(k_mult) - shift], dim=0)
    x = torch.stack([step0, step1, step2], dim=0)
    mask = torch.tensor([-1, 0, 0, 1, 1, 0], dtype=torch.int8).view(1, 6, 1).expand_as(x)
    pids = torch.full((6,), 17, dtype=torch.long)

    disp = idc.fm8_causal_log_dispersion(
        x, fm8_partition_ids=pids, mask=mask, eps=1e-8, clip_val=clip_val
    )
    assert float(disp.abs().max().item()) <= clip_val + 1e-6, (
        f"Dispersion exceeded clip_val={clip_val}: max={disp.abs().max().item()}"
    )
    assert float(disp[:, 0, :].abs().max().item()) == 0.0, (
        "ERA_ABSENT (-1) row emitted non-zero dispersion"
    )
    assert abs(float(disp[1, 1, 0].item())) <= 1e-4, (
        f"Additive shift broke calm dispersion invariance: got {disp[1, 1, 0].item():.6f}"
    )
    expected = max(-clip_val, min(clip_val, math.log(float(k_mult))))
    got = float(disp[2, 1, 0].item())
    assert math.isclose(got, expected, rel_tol=2e-4, abs_tol=2e-4), (
        f"Shock k={k_mult} expected clip(ln(k))={expected:.6f}, got {got:.6f}"
    )


# ---------------------------------------------------------------------------
# 11. Pass-2 Audit Closures (#2533): Carbon #2526 + Neon #2530 (16 Findings)
# ---------------------------------------------------------------------------


def test_pass2_carbon_p0_1_and_neon_p1_4_fast_mode_gross_cap_budgets_and_flags() -> None:
    """``CARBON-C4B-P0-1`` / ``C4-AUDIT-P1-4``: budgets, ``<= gross_cap``, & ULP-safe FP32."""
    torch.manual_seed(0)
    eng = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(
            family_id="F1", hidden_dim=16, dfl_gross_cap=1.0, dfl_max_weight=0.5, enabled=True
        )
    ).eval()
    with torch.no_grad():
        eng.decision_score_w_out.weight.copy_(
            torch.randn_like(eng.decision_score_w_out.weight) * 5.0
        )

    p9 = torch.tensor([p for p in CANONICAL_FM8_CODES for _ in range(4)], dtype=torch.long)
    h9 = torch.randn(2, 36, 16, dtype=torch.float32) * 3.0

    # Strict-bool validation on fast_train_mode and require_finite
    for bad_bool in (1, 0, "true"):
        with pytest.raises(TypeError, match="fast_train_mode must be bool"):
            eng.compute_end_to_end_decision_head(
                h9,
                fm8_partition_id=p9,
                fast_train_mode=bad_bool,  # type: ignore[arg-type]
            )
    for bad_rf in (1, "false"):
        with pytest.raises(TypeError, match="require_finite must be bool or None"):
            eng.compute_end_to_end_decision_head(
                h9,
                fm8_partition_id=p9,
                fast_train_mode=True,
                require_finite=bad_rf,  # type: ignore[arg-type]
            )

    # Multi-partition without partition_gross_budgets fails closed by default
    with pytest.raises(ValueError, match="PARTITION_GROSS_BUDGETS_REQUIRED"):
        eng.compute_end_to_end_decision_head(h9, fm8_partition_id=p9, fast_train_mode=True)

    # Under explicit require_finite=False (zero-sync / capture), gross stays <= 1.0 (never 9.0!)
    with _count_host_syncs() as syncs_9:
        o9_zs = eng.compute_end_to_end_decision_head(
            h9, fm8_partition_id=p9, fast_train_mode=True, require_finite=False
        )
    assert sum(syncs_9.values()) == 0, f"9-mkt zero-sync path synced host: {syncs_9}"
    gross_9 = o9_zs.weights.double().abs().sum(dim=-1)
    assert bool((gross_9 <= 1.0).all().item()), (
        f"9-mkt fast_train_mode breached dfl_gross_cap=1.0: {gross_9.tolist()}"
    )
    assert math.isnan(o9_zs.max_gross_residual), (
        f"Uncertified zero-sync residual must be NaN, got {o9_zs.max_gross_residual}"
    )

    # Omitted active partition raises ValueError by default (never silent zeroing!)
    p3 = torch.tensor([17] * 4 + [35] * 4 + [52] * 4, dtype=torch.long)
    h3 = torch.randn(2, 12, 16, dtype=torch.float32) * 3.0
    with pytest.raises(ValueError, match="missing active FM-8 partition"):
        eng.compute_end_to_end_decision_head(
            h3,
            fm8_partition_id=p3,
            partition_gross_budgets={17: 0.5, 35: 0.5},
            fast_train_mode=True,
        )

    # 50 saturated FP32 batches at gross_cap=0.3 and 1.0: 0/50 ULP overshoots!
    for cap in (0.3, 1.0):
        ec = idc.V15IntraFamilyCoupling(
            idc.V15DeepCouplingConfig(
                family_id="F1", hidden_dim=8, dfl_gross_cap=cap, dfl_max_weight=cap, enabled=True
            )
        ).eval()
        with torch.no_grad():
            ec.decision_score_w_out.weight.fill_(4.0)
        p_sat = torch.tensor([17] * 4 + [52] * 4, dtype=torch.long)
        for sd in range(25):
            gen = torch.Generator().manual_seed(1000 + sd)
            hs = torch.randn(2, 8, 8, generator=gen, dtype=torch.float32) * 5.0
            osat = ec.compute_end_to_end_decision_head(
                hs,
                fm8_partition_id=p_sat,
                partition_gross_budgets={17: 0.5, 52: 0.5},
                fast_train_mode=True,
            )
            g_row = float(osat.weights.double().abs().sum(dim=-1).max().item())
            assert g_row <= cap, f"FP32 gross overshoot cap={cap} seed={sd}: {g_row!r}"
            assert osat.max_gross_residual == 0.0, (
                f"Expected exact 0.0 max_gross_residual, got {osat.max_gross_residual}"
            )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    locked_w=st.floats(min_value=0.51, max_value=1.2, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_pass2_prop_neon_p1_4_infeasible_locked_w_prev_holds_tradable_flat(
    locked_w: float, seed: int
) -> None:
    """``C4-AUDIT-P1-4``: when locked ``|w_prev| > cap_p``, tradable rows stay flat ``0.0``."""
    torch.manual_seed(seed)
    cap_p = 0.5
    eng = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(
            family_id="F1", hidden_dim=8, dfl_gross_cap=cap_p, dfl_max_weight=0.5, enabled=True
        )
    ).eval()
    with torch.no_grad():
        eng.decision_score_w_out.weight.normal_(0.0, 2.0)
    h = torch.randn(2, 4, 8, dtype=torch.float32) * 3.0
    pids = torch.full((4,), 17, dtype=torch.long)
    trad = torch.tensor([[False, True, True, True]] * 2, dtype=torch.bool)
    w_prev = torch.tensor([[locked_w, 0.0, 0.0, 0.0]] * 2, dtype=torch.float32)

    out = eng.compute_end_to_end_decision_head(
        h,
        w_prev=w_prev,
        tradable_mask=trad,
        fm8_partition_id=pids,
        partition_gross_budgets={17: 1.0},
        fast_train_mode=True,
    )
    trad_gross = float(out.weights[:, 1:].abs().sum(dim=-1).max().item())
    assert trad_gross == 0.0, (
        f"Infeasible locked w_prev={locked_w} amplified tradable gross to {trad_gross}"
    )
    expected_res = float(w_prev[0, 0].double().item()) - cap_p
    assert math.isclose(out.max_gross_residual, expected_res, rel_tol=1e-5, abs_tol=1e-6), (
        f"Reported residual {out.max_gross_residual} != true {expected_res}"
    )


def test_pass2_carbon_p0_1_and_neon_p2_1_p2_2_1d_2d_3d_realized_zero_sync_and_no_dilution() -> None:
    """``CARBON-C4B-P0-1`` / ``P2-1`` / ``P2-2``: 1D no ``0.5x`` dilution + 0 dispatch syncs."""
    from torch.utils._python_dispatch import TorchDispatchMode

    sync_ops_seen: list[str] = []

    class _SyncWatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            name = str(func)
            if (
                any(tok in name for tok in ("_local_scalar_dense", "nonzero", "unique", "_to_copy"))
                and "_to_copy" not in name
            ):
                sync_ops_seen.append(name)
            return func(*args, **(kwargs or {}))

    torch.manual_seed(17)
    eng = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(family_id="F1", hidden_dim=8, enabled=True)
    ).eval()
    with torch.no_grad():
        eng.decision_score_w_out.weight.normal_(0.0, 1.5)

    # 1D [N, D]: unused declared budget key 35 must NOT halve net_sharpe/smooth_cvar!
    h1 = torch.randn(6, 8, dtype=torch.float32)
    r1 = torch.randn(6, dtype=torch.float32) * 0.02
    p1 = torch.full((6,), 17, dtype=torch.long)
    slow_1 = eng.compute_end_to_end_decision_head(
        h1,
        realized_returns=r1,
        fm8_partition_id=p1,
        partition_gross_budgets={17: 0.5, 35: 0.5},
        fast_train_mode=False,
    )
    fast_1 = eng.compute_end_to_end_decision_head(
        h1,
        realized_returns=r1,
        fm8_partition_id=p1,
        partition_gross_budgets={17: 0.5, 35: 0.5},
        fast_train_mode=True,
    )
    assert list(fast_1.per_partition_losses.keys()) == [17], (
        f"Unexpected inactive partition keys: {list(fast_1.per_partition_losses.keys())}"
    )
    assert slow_1.net_sharpe is not None and fast_1.net_sharpe is not None, "Missing net_sharpe"
    assert math.isclose(
        float(fast_1.net_sharpe.item()), float(slow_1.net_sharpe.item()), rel_tol=1e-4, abs_tol=1e-4
    ), f"1D net_sharpe diluted: fast={fast_1.net_sharpe.item()} vs slow={slow_1.net_sharpe.item()}"
    assert slow_1.smooth_cvar is not None and fast_1.smooth_cvar is not None, "Missing smooth_cvar"
    assert math.isclose(
        float(fast_1.smooth_cvar.item()),
        float(slow_1.smooth_cvar.item()),
        rel_tol=1e-4,
        abs_tol=1e-4,
    ), f"1D cvar diluted: fast={fast_1.smooth_cvar.item()} vs slow={slow_1.smooth_cvar.item()}"

    # 2D [B, N, D] and 3D [B=4, T=5, N=6, D=8]: ZERO aten sync/nonzero with require_finite=False
    for shape in ((5, 6, 8), (4, 5, 6, 8)):
        hb = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
        rb = torch.randn(*shape[:-1], dtype=torch.float32) * 0.02
        pb = torch.tensor([17, 17, 17, 52, 52, 52], dtype=torch.long)
        sync_ops_seen.clear()
        with _SyncWatch(), _count_host_syncs() as py_syncs:
            of = eng.compute_end_to_end_decision_head(
                hb,
                realized_returns=rb,
                fm8_partition_id=pb,
                partition_gross_budgets={17: 0.5, 52: 0.5},
                fast_train_mode=True,
                require_finite=False,
            )
            of.total_loss.backward()
        assert sum(py_syncs.values()) == 0 and sync_ops_seen == [], (
            f"shape={shape} performed sync/nonzero ops: py={py_syncs}, aten={sync_ops_seen}"
        )
        hb_s = hb.detach().clone().requires_grad_(True)
        os_ = eng.compute_end_to_end_decision_head(
            hb_s,
            realized_returns=rb,
            fm8_partition_id=pb,
            partition_gross_budgets={17: 0.5, 52: 0.5},
            fast_train_mode=False,
        )
        os_.total_loss.backward()
        assert math.isclose(
            float(of.total_loss.item()), float(os_.total_loss.item()), rel_tol=1e-4, abs_tol=1e-4
        ), f"shape={shape} loss drift: fast={of.total_loss.item()} vs slow={os_.total_loss.item()}"
        assert hb.grad is not None and hb_s.grad is not None, "Missing backward gradients"
        g_diff = float((hb.grad - hb_s.grad).abs().max().item())
        assert g_diff <= 1e-3, f"shape={shape} grad drift fast vs slow: {g_diff:.3e}"

    # envelope_smooth_cvar_fp64(..., zero_sync=True, require_finite=False) has 0 syncs
    lv = torch.randn(4, 10, dtype=torch.float64, requires_grad=True)
    with _count_host_syncs() as cv_syncs:
        cv_zs = idc.envelope_smooth_cvar_fp64(
            lv, p_tail=0.2, tau=1e-3, require_finite=False, zero_sync=True
        )
    assert sum(cv_syncs.values()) == 0, f"envelope_smooth_cvar_fp64 synced: {cv_syncs}"
    cv_ref = idc.envelope_smooth_cvar_fp64(lv.detach(), p_tail=0.2, tau=1e-3)
    assert float((cv_zs.detach() - cv_ref).abs().max().item()) == 0.0, (
        "zero_sync=True smooth CVaR differed from reference"
    )


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(
    n_pad=st.integers(min_value=1, max_value=4),
    tabm_k=st.sampled_from([1, 4]),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_pass2_prop_carbon_p0_2_padded_minus_one_nan_features_zero_param_grad_nans(
    n_pad: int, tabm_k: int, seed: int
) -> None:
    """``CARBON-C4B-P0-2``: ``-1`` padded rows with ``NaN``/``Inf`` poison ``0/19`` param grads."""
    torch.manual_seed(seed)
    head = MultiHorizonGranularHead(hidden_dim=16, exposures_dim=3, tabm_k=tabm_k)
    loss_fn = MMARRSMultiTaskLoss(horizons=head.horizons, quantile_levels=head.quantile_levels)
    n_real = 5
    h_real = torch.randn(n_real, 16, dtype=torch.float32)
    e_real = torch.randn(n_real, 3, dtype=torch.float32)
    y_real = torch.randn(n_real, len(head.horizons), dtype=torch.float32) * 0.02

    h_pad = torch.full((n_pad, 16), float("nan"), dtype=torch.float32)
    h_pad[0, 0] = float("inf")
    e_pad = torch.full((n_pad, 3), float("nan"), dtype=torch.float32)
    y_pad = torch.full((n_pad, len(head.horizons)), float("nan"), dtype=torch.float32)

    pids = torch.cat(
        [torch.full((n_pad,), -1, dtype=torch.long), torch.full((n_real,), 17, dtype=torch.long)]
    )
    h_mix = torch.cat([h_pad, h_real], dim=0).requires_grad_(True)
    e_mix = torch.cat([e_pad, e_real], dim=0).requires_grad_(True)
    out = head(h_mix, exposures=e_mix, fm8_partition_ids=pids)
    for k, v in out.items():
        assert bool(torch.isfinite(v).all().item()), f"Head output {k!r} contains NaN/Inf"
        assert float(v[:n_pad].abs().max().item()) == 0.0, f"Padded row output {k!r} non-zero"
    tot = loss_fn(
        step_outputs=[out],
        targets={"returns": torch.cat([y_pad, y_real], dim=0)},
        exposures=e_mix,
        fm8_partition_ids=pids,
    )["total"]
    assert bool(torch.isfinite(tot).item()), f"total_loss non-finite: {tot.item()}"
    tot.backward()
    bad_params = [
        n
        for n, p in head.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert bad_params == [], f"NaN/Inf param gradients leaked from -1 pad rows: {bad_params}"
    assert h_mix.grad is not None and bool(torch.isfinite(h_mix.grad).all().item()), (
        "h_mix.grad contains NaN/Inf"
    )
    assert float(h_mix.grad[:n_pad].abs().max().item()) == 0.0, (
        "Non-zero gradient flowed into -1 padded rows"
    )


def test_pass2_carbon_p1_1_neon_p1_3_and_p2_3_head_proxy_single_pass_deepcopy_pickle_f4() -> None:
    """``CARBON-C4B-P1-1`` / ``P1-3`` / ``P2-3``: single call, ``nn.Module``, deepcopy & pickle."""
    import copy
    import pickle

    torch.manual_seed(5)
    head = MultiHorizonGranularHead(hidden_dim=16)
    pids = torch.tensor([17, 17, 52, 52], dtype=torch.long)
    proxy = _FM8BoundHeadProxy(head, pids)
    assert isinstance(proxy, nn.Module), "_FM8BoundHeadProxy must subclass nn.Module"
    assert list(proxy.state_dict().keys()) == list(head.state_dict().keys()), (
        "proxy.state_dict() keys diverged from underlying head"
    )

    # Count actual head.forward calls per 1 proxy call (must be EXACTLY 1, NOT 2!)
    call_count = 0

    def _hook(_mod: nn.Module, _inp: object, _out: object) -> None:
        nonlocal call_count
        call_count += 1

    handle = head.register_forward_hook(_hook)
    try:
        h = torch.randn(4, 16, dtype=torch.float32)
        out_p = proxy(h)
    finally:
        handle.remove()
    assert call_count == 1, f"Expected 1 head forward call per proxy call, got {call_count}"

    # copy.deepcopy and pickle round-trip without RecursionError
    p_copy = copy.deepcopy(proxy)
    p_unpickled = pickle.loads(pickle.dumps(proxy))
    assert torch.equal(p_copy(h)["alpha"], out_p["alpha"]), "deepcopy proxy output diverged"
    assert torch.equal(p_unpickled(h)["alpha"], out_p["alpha"]), "unpickled proxy output diverged"

    # Single-partition 0-ULP parity on single forward pass
    p_single = torch.full((4,), 17, dtype=torch.long)
    out_s = _FM8BoundHeadProxy(head, p_single)(h)
    out_leg = head(h, fm8_partition_ids=None)
    assert torch.equal(out_s["alpha"], out_leg["alpha"]), (
        "Single-partition proxy drifted from legacy alpha (expected 0-ULP torch.equal)"
    )

    # Verify unknown dunder raises AttributeError without recursion
    with pytest.raises(AttributeError, match="__nonexistent_dunder__"):
        _ = proxy.__nonexistent_dunder__

    # C4-AUDIT-P2-3: model.py calls head_eff (not raw self.head) when recursive_core is None
    model_src = (REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "model.py").read_text(
        encoding="utf-8"
    )
    assert "self.head(h_final" not in model_src and "self.head(hk," not in model_src, (
        "model.py still bypasses head_eff when recursive_core is None"
    )


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    bad_val=st.one_of(
        st.integers(min_value=-32_768, max_value=-2),
        st.integers(min_value=2, max_value=32_767),
        st.sampled_from([-2, 2, 5, 255, 256, -256]),
    )
)
def test_pass2_prop_carbon_p1_2_purged_scaler_presence_i8_strict_validation(bad_val: int) -> None:
    """``CARBON-C4B-P1-2``: reject out-of-range, wraparound, ``uint*``, ``timedelta64``, etc."""
    rng = np.random.default_rng(19)
    x_tr = rng.normal(0.0, 1.0, size=(20, 2))
    p_ok = np.ones((20, 2), dtype=np.int8)
    sess = np.arange(20, dtype=np.int64)
    mkt = np.ones(20, dtype=np.int64)
    sc = PurgedScalerV15(
        min_active_samples=4,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
        max_horizon_sessions=1,
    ).fit(x_tr, sess, val_start_session=20, market_ids=mkt, presence_i8=p_ok)

    x_ev = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)
    p_bad_i16 = np.array([[1, bad_val], [1, 1]], dtype=np.int16)
    with pytest.raises(ValueError, match="INVALID_ERA_TAG_MASK"):
        sc.transform(x_ev, presence_i8=p_bad_i16)
    with pytest.raises(ValueError, match="INVALID_ERA_TAG_MASK"):
        sc.transform_with_presence(x_ev, presence_i8=p_bad_i16)

    for hostile, pat in [
        (np.array([[1, 255], [1, 1]], dtype=np.uint8), "signed integer"),
        (np.array([[1.0, 0.9], [1.0, 1.0]], dtype=np.float32), "signed integer"),
        (np.array([[True, False], [True, True]], dtype=np.bool_), "signed integer"),
        (np.array([[1, 0], [1, 1]], dtype="timedelta64[D]"), "signed integer"),
        (np.ma.array(np.ones((2, 2), dtype=np.int8), mask=[[0, 1], [0, 0]]), "MaskedArray"),
        ([[True, 1], [1, 1]], "not bool"),
    ]:
        with pytest.raises(TypeError, match=pat):
            sc.transform_with_presence(x_ev, presence_i8=hostile)  # type: ignore[arg-type]

    cyc: list[object] = []
    cyc.append(cyc)
    with pytest.raises(ValueError, match="CYCLIC_CONTAINER_FORBIDDEN"):
        sc.transform_with_presence(x_ev, presence_i8=cyc)  # type: ignore[arg-type]


def test_pass2_carbon_p2_1_and_neon_p2_7b_chimera_uint8_and_nan_ema_state() -> None:
    """``CARBON-C4B-P2-1`` / ``C4-AUDIT-P2-7b``: reject ``uint8``, Chimera, OOR & NaN EMA."""
    from mars_titan.models.mmarrs.granular_heads import _fm8_demean_zero_sync

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32, requires_grad=True)
    with pytest.raises(TypeError, match="signed integer"):
        _fm8_demean_zero_sync(x, torch.tensor([17, 17, 17], dtype=torch.uint8))

    # Chimera code 16 and OOR code 200 are strictly zeroed via canonical 128-entry LUT (0 syncs!)
    pids_bad = torch.tensor([16, 16, 200], dtype=torch.int64)
    with _count_host_syncs() as dm_syncs:
        out_dm = _fm8_demean_zero_sync(x, pids_bad)
    assert sum(dm_syncs.values()) == 0, f"_fm8_demean_zero_sync synced: {dm_syncs}"
    assert float(out_dm.abs().max().item()) == 0.0, (
        f"Chimera(16)/OOR(200) leaked non-zero demeaned values: {out_dm.tolist()}"
    )
    out_dm.sum().backward()
    assert x.grad is not None and float(x.grad.abs().max().item()) == 0.0, (
        "Chimera/OOR rows received non-zero gradient"
    )

    # fm8_causal_log_dispersion: reject uint8, Chimera, OOR, non-bool flags, NaN/neg EMA
    xd = torch.randn(2, 3, 2, dtype=torch.float32)
    p_ok = torch.tensor([17, 17, 52], dtype=torch.long)
    with pytest.raises(TypeError, match="signed integer"):
        idc.fm8_causal_log_dispersion(
            xd, fm8_partition_ids=torch.tensor([17, 17, 52], dtype=torch.uint8)
        )
    for bad_p in ([16, 17, 52], [17, 17, 200], [0, 17, 52], [-2, 17, 52]):
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            idc.fm8_causal_log_dispersion(xd, fm8_partition_ids=torch.tensor(bad_p))
    # With validate_mask=False, Chimera/OOR silently mask to 0.0 cleanly (zero syncs)
    d_unval = idc.fm8_causal_log_dispersion(
        xd, fm8_partition_ids=torch.tensor([16, 16, 200]), validate_mask=False
    )
    assert float(d_unval.abs().max().item()) == 0.0, "Unvalidated Chimera/OOR leaked non-zero"
    for kw in ({"include_stale_pit": 1}, {"validate_mask": 1}, {"return_state": 1}):
        with pytest.raises(TypeError, match="must be bool"):
            idc.fm8_causal_log_dispersion(xd, fm8_partition_ids=p_ok, **kw)  # type: ignore[arg-type]

    bad_ema = {
        "ema": torch.full((128, 2), float("nan"), dtype=torch.float64),
        "initialized": torch.ones((128, 2), dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="INVALID_EMA_STATE"):
        idc.fm8_causal_log_dispersion(xd, fm8_partition_ids=p_ok, prev_ema_state=bad_ema)
    neg_ema = {
        "ema": torch.full((128, 2), -0.5, dtype=torch.float64),
        "initialized": torch.ones((128, 2), dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="INVALID_EMA_STATE"):
        idc.fm8_causal_log_dispersion(xd, fm8_partition_ids=p_ok, prev_ema_state=neg_ema)
    bf16_ema = {
        "ema": torch.ones((128, 2), dtype=torch.bfloat16),
        "initialized": torch.ones((128, 2), dtype=torch.bool),
    }
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        idc.fm8_causal_log_dispersion(xd, fm8_partition_ids=p_ok, prev_ema_state=bf16_ema)


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    n_us=st.integers(min_value=1, max_value=6),
    constant_mode=st.booleans(),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_pass2_prop_neon_p1_1_loss_decor_singleton_and_constant_zero_nan_grads(
    n_us: int, constant_mode: bool, seed: int
) -> None:
    """``C4-AUDIT-P1-1``: ``loss_decor`` backward has 0 NaNs on singleton or constant partitions."""
    torch.manual_seed(seed)
    head = MultiHorizonGranularHead(hidden_dim=8, tabm_k=2)
    loss_fn = MMARRSMultiTaskLoss(horizons=head.horizons, w_decor=1.0)
    # Include singleton partitions 52 (1 row) and 35 (1 row) alongside US (17)
    pids = torch.tensor([17] * n_us + [52, 35], dtype=torch.long)
    n_tot = len(pids)
    if constant_mode:
        h = torch.zeros(n_tot, 8, dtype=torch.float32, requires_grad=True)
        y = torch.zeros(n_tot, len(head.horizons), dtype=torch.float32)
        comp = torch.zeros(n_tot, dtype=torch.float32)
    else:
        h = torch.randn(n_tot, 8, dtype=torch.float32, requires_grad=True)
        y = torch.randn(n_tot, len(head.horizons), dtype=torch.float32) * 0.02
        comp = torch.randn(n_tot, dtype=torch.float32) * 0.02
    res = loss_fn(
        step_outputs=[head(h, fm8_partition_ids=pids)],
        targets={"returns": y},
        companion_pred=comp,
        fm8_partition_ids=pids,
    )
    assert bool(torch.isfinite(res["decor"]).item()), f"decor non-finite: {res['decor']}"
    res["decor"].backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all().item()), (
        f"loss_decor leaked NaN into h.grad (n_us={n_us}, const={constant_mode})"
    )
    bad = [
        n
        for n, p in head.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert bad == [], f"loss_decor poisoned head params with NaN: {bad}"


def test_pass2_neon_p1_2_stab_downside_and_churn_zero_fm8_bleed_and_zero_sync() -> None:
    """``C4-AUDIT-P1-2``: 128-bucket ``_ema_ic_fm8`` & cosine ``loss_churn`` have ``0.0`` bleed."""
    torch.manual_seed(29)
    n_us, n_cr, d = 60, 20, 16
    head = MultiHorizonGranularHead(hidden_dim=d)
    n_h = len(head.horizons)
    # Interleave US(17) and Crypto(52)
    pids_list = []
    us_mask_list = []
    u_i, c_i = 0, 0
    while u_i < n_us or c_i < n_cr:
        for _ in range(3):
            if u_i < n_us:
                pids_list.append(17)
                us_mask_list.append(True)
                u_i += 1
        if c_i < n_cr:
            pids_list.append(52)
            us_mask_list.append(False)
            c_i += 1
    pids = torch.tensor(pids_list, dtype=torch.long)
    us_mask = torch.tensor(us_mask_list, dtype=torch.bool)
    n_tot = n_us + n_cr

    h_base = torch.randn(n_tot, d, dtype=torch.float32)
    y_base = torch.randn(n_tot, n_h, dtype=torch.float32) * 0.02
    prev_u_base = torch.randn(n_tot, n_h, dtype=torch.float32) * 0.05
    cur_ids = torch.arange(100, 100 + n_tot, dtype=torch.long)
    prev_ids = cur_ids.flip(0)
    prev_u_base_rev = prev_u_base.flip(0)

    def _run_stab_churn(cr_scale: float) -> tuple[torch.Tensor, float]:
        lfn = MMARRSMultiTaskLoss(horizons=head.horizons, w_stab_downside=1.0, w_churn=1.0).train()
        h_in = h_base.clone()
        h_in[~us_mask] = h_in[~us_mask] * cr_scale + (cr_scale - 1.0)
        h_in.requires_grad_(True)
        y_in = y_base.clone()
        y_in[~us_mask] = y_in[~us_mask] * cr_scale
        pu = prev_u_base_rev.clone()
        pu[~us_mask.flip(0)] = pu[~us_mask.flip(0)] * (cr_scale * 10.0)
        with _count_host_syncs() as syncs:
            # Step 1 initializes _ema_ic_fm8 per bucket
            out1 = head(h_in.detach(), fm8_partition_ids=pids)
            _ = lfn(step_outputs=[out1], targets={"returns": y_in}, fm8_partition_ids=pids)
            # Step 2 evaluates hinge against stateful _ema_ic_fm8 + ragged churn
            out2 = head(h_in, fm8_partition_ids=pids)
            res = lfn(
                step_outputs=[out2],
                targets={"returns": y_in},
                prev_alpha_u=pu,
                cur_asset_ids=cur_ids,
                prev_asset_ids=prev_ids,
                ema_ic_ref=torch.tensor(0.9),
                fm8_partition_ids=pids,
            )
        assert sum(syncs.values()) == 0, f"stab_downside/churn synced host: {syncs}"
        res["total"].backward()
        assert h_in.grad is not None, "Missing h_in.grad"
        return h_in.grad[us_mask].detach().clone(), float(lfn._ema_ic_fm8[17].item())

    g_a, ema17_a = _run_stab_churn(1.0)
    g_b, ema17_b = _run_stab_churn(10.0)
    assert float((g_a - g_b).abs().max().item()) == 0.0, (
        f"stab_downside/churn bled Crypto into US grads: {(g_a - g_b).abs().max().item():.3e}"
    )
    assert ema17_a == ema17_b, (
        f"_ema_ic_fm8[17] drifted across Crypto shock: {ema17_a} vs {ema17_b}"
    )


def test_pass2_neon_p2_4_p2_5_p2_6_p2_7_surgical_hardening() -> None:
    """``C4-AUDIT-P2-4``, ``P2-5``, ``P2-6``, ``P2-7a/c/d`` + cyclic rollback guard."""
    from dataclasses import replace

    from mars_titan.models.mmarrs.granular_heads import _fm8_portfolio_and_sharpe_zero_sync
    from mars_titan.models.mmarrs.neuromod_memory import DualAxisTitansMemory

    # P2-4a: _fm8_portfolio_and_sharpe_zero_sync with Crypto vol=NaN, mu=NaN, y1=NaN
    head = MultiHorizonGranularHead(hidden_dim=8)
    loss_fn = MMARRSMultiTaskLoss(horizons=head.horizons)
    pids = torch.tensor([17, 17, 17, 52, 52], dtype=torch.long)
    mu = torch.tensor([0.02, -0.01, 0.01, float("nan"), 0.03], requires_grad=True)
    vol = torch.tensor([0.02, 0.02, 0.02, float("nan"), float("nan")], requires_grad=True)
    y1 = torch.tensor([0.01, -0.02, 0.03, float("nan"), float("nan")])
    _, l_sp = _fm8_portfolio_and_sharpe_zero_sync(
        loss_fn.portfolio_layer,
        mu,
        vol,
        y1,
        pids,
        torch.ones(5, dtype=torch.bool),
        exposures=None,
        w_prev=None,
        l1_cost=0.001,
        out_dtype=torch.float32,
    )
    l_sp.backward()
    assert bool(torch.isfinite(l_sp).item()), f"Non-finite Sharpe loss: {l_sp}"
    assert mu.grad is not None and bool(torch.isfinite(mu.grad).all().item()), "NaN in mu.grad"
    assert vol.grad is not None and bool(torch.isfinite(vol.grad).all().item()), "NaN in vol.grad"

    # P2-4b: loss_tb masks tb_logits before F.cross_entropy when y=NaN
    h_tb = torch.randn(5, 8, dtype=torch.float32)
    pred = head(h_tb, fm8_partition_ids=pids)
    tb_raw = pred["tb_logits"].detach().clone()
    tb_raw[3:] = float("nan")
    tb_raw.requires_grad_(True)
    pred["tb_logits"] = tb_raw
    y_tb = torch.randn(5, len(head.horizons), dtype=torch.float32) * 0.02
    y_tb[3:] = float("nan")
    l_tb = loss_fn(step_outputs=[pred], targets={"returns": y_tb}, fm8_partition_ids=pids)["tb"]
    l_tb.backward()
    assert tb_raw.grad is not None and bool(torch.isfinite(tb_raw.grad).all().item()), (
        "NaN leaked into tb_logits.grad on masked rows"
    )

    # P2-5: DualAxisTitansMemory.init_state scrubs -1 to _ASSET_ID_SENTINEL
    dam = DualAxisTitansMemory(hidden_dim=8)
    dst = dam.init_state(
        3, device=torch.device("cpu"), asset_ids=torch.tensor([-1, 5, -1], dtype=torch.long)
    )
    assert dst["asset_ids"].tolist() == [5, _ASSET_ID_SENTINEL, _ASSET_ID_SENTINEL], (
        f"DualAxisTitansMemory.init_state leaked negative IDs: {dst['asset_ids'].tolist()}"
    )

    # P2-6: explicit mps_enabled=False overrides CUDA_MPS_ACTIVE_THREAD_PERCENTAGE env var
    train_mod = _load_train_script_module()
    assert (
        train_mod.resolve_cuda_memory_fraction(
            0.0,
            hardware_target="sm_120",
            market="US",
            mps_enabled=False,
            env={"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50"},
        )
        == SM120_SAFE_VRAM_FRACTION_SINGLE
    ), "Explicit mps_enabled=False failed to override MPS env var (expected 0.875)"
    with pytest.raises(TypeError, match="mps_enabled must be bool or None"):
        train_mod.resolve_cuda_memory_fraction(
            0.0,
            hardware_target="sm_120",
            market="US",
            mps_enabled=1,  # type: ignore[arg-type]
        )

    # Cyclic container guard on _where_tree_step_gated
    cyc_d: dict[str, object] = {}
    cyc_d["self"] = cyc_d
    with pytest.raises(ValueError, match="CYCLIC_CONTAINER_FORBIDDEN"):
        train_mod._where_tree_step_gated(torch.tensor(False), cyc_d, {})

    # P2-7a: float mask rejects bfloat16/float16 (#1934)
    xm = torch.randn(4, 2, dtype=torch.float32)
    pm = torch.full((4,), 17, dtype=torch.long)
    for bad_dt in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            idc.fm8_partitioned_gaussian_rank_features(
                xm, fm8_partition_ids=pm, mask=torch.ones(4, 2, dtype=bad_dt)
            )

    # P2-7c: v15_adaptive_gradient_clip_ rejects non-bool exempt_single_zero_rows
    for bad_sz in (1, 0, "true"):
        with pytest.raises(TypeError, match="exempt_single_zero_rows must be bool"):
            v15_adaptive_gradient_clip_(head, exempt_single_zero_rows=bad_sz)  # type: ignore[arg-type]

    # P2-7d: ambiguous custom 10H vocab mixing H_30M + legacy H_1M without H_1MTH raises
    ambig_10 = tuple("H_30M" if nm == "H_O2O" else nm for nm in LEGACY_10_HORIZON_CODES)
    base_10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))(
        torch.zeros(2, 16, dtype=torch.float32)
    )
    ho_ambig = replace(base_10, horizon_names=ambig_10)
    for h_check in (HorizonId.H_1MIN, HorizonId.H_1MTH):
        with pytest.raises(ValueError, match="AMBIGUOUS_HORIZON_VOCAB"):
            _resolve_horizon_slot(h_check, ambig_10, n_horizons=10)
        with pytest.raises(ValueError, match="AMBIGUOUS_HORIZON_VOCAB"):
            idc.V15IntraFamilyCoupling._resolve_horizon_output_index(ho_ambig, h_check)


# ---------------------------------------------------------------------------
# PASS 3 CONSOLIDATED AUDIT CLOSURE TESTS (#2561: Neon #2551 + Carbon #2559)
# ---------------------------------------------------------------------------


def test_pass3_p1_1_reset_stab_ema_nan_ref_and_holiday_masking() -> None:
    """Close ``C4-P2-AUDIT-P1-1`` & ``CARBON-C4B-R2-P1-1`` (reset, NaN isolation, holiday y)."""
    torch.manual_seed(301)
    head = MultiHorizonGranularHead(hidden_dim=16, horizons=(1, 5))
    loss_fn = MMARRSMultiTaskLoss(horizons=(1, 5), w_stab_downside=1.0)
    fm8_4 = torch.tensor([17, 17, 17, 17], dtype=torch.int64)
    p1 = head(torch.randn(4, 16, requires_grad=True), fm8_partition_ids=fm8_4)
    p1["pred_return"] = torch.tensor(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], requires_grad=True
    )
    targets = {
        "returns": torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]),
        "tb_label": torch.zeros(4, 2, dtype=torch.long),
    }
    _ = loss_fn(step_outputs=[p1], targets=targets, fm8_partition_ids=fm8_4)
    assert float(loss_fn._ema_ic_fm8_initialized[17].detach()) == 1.0, (
        "Expected bucket 17 EMA initialized before reset_stab_ema()"
    )
    loss_fn.reset_stab_ema()
    assert float(loss_fn._ema_ic.detach()) == 0.0, "Legacy _ema_ic not reset"
    assert float(loss_fn._ema_ic_initialized.detach()) == 0.0, (
        "Legacy _ema_ic_initialized not reset"
    )
    assert float(loss_fn._ema_ic_fm8.detach().abs().max()) == 0.0, (
        "reset_stab_ema() failed to zero _ema_ic_fm8"
    )
    assert float(loss_fn._ema_ic_fm8_initialized.detach().abs().max()) == 0.0, (
        "reset_stab_ema() failed to zero _ema_ic_fm8_initialized"
    )

    p2 = head(torch.randn(4, 16, requires_grad=True), fm8_partition_ids=fm8_4)
    p2["pred_return"] = torch.tensor(
        [[4.0, 4.0], [3.0, 3.0], [2.0, 2.0], [1.0, 1.0]], requires_grad=True
    )
    res_dirty = loss_fn(step_outputs=[p2], targets=targets, fm8_partition_ids=fm8_4)
    res_fresh = MMARRSMultiTaskLoss(horizons=(1, 5), w_stab_downside=1.0)(
        step_outputs=[p2], targets=targets, fm8_partition_ids=fm8_4
    )
    assert float(res_dirty["stab_downside"].detach()) == 0.0, (
        f"Expected 0.0 warmup stab_downside after reset, got {res_dirty['stab_downside'].detach()}"
    )
    assert float(res_fresh["stab_downside"].detach()) == 0.0, (
        f"Expected 0.0 fresh stab_downside, got {res_fresh['stab_downside'].detach()}"
    )

    # NaN in _ema_ic_fm8[52] (stateful) and ema_ic_ref[52] must NOT poison US or total loss
    pids = torch.tensor([17, 17, 17, 17, 52, 52, 52, 52], dtype=torch.int64)
    y_mix = torch.randn(8, 2) * 0.05
    h_a = torch.randn(8, 16, requires_grad=True)
    lf_nan = MMARRSMultiTaskLoss(horizons=(1, 5), w_stab_downside=1.0)
    lf_nan._ema_ic_fm8[17] = 0.8
    lf_nan._ema_ic_fm8_initialized[17] = 1.0
    lf_nan._ema_ic_fm8[52] = float("nan")
    lf_nan._ema_ic_fm8_initialized[52] = 1.0
    out_nan = lf_nan(
        step_outputs=[head(h_a, fm8_partition_ids=pids)],
        targets={"returns": y_mix},
        fm8_partition_ids=pids,
    )
    assert torch.isfinite(out_nan["stab_downside"].detach()), (
        f"NaN _ema_ic_fm8[52] poisoned stab_downside: {out_nan['stab_downside'].detach()}"
    )
    assert torch.isfinite(out_nan["total"].detach()), "NaN _ema_ic_fm8[52] poisoned total loss"
    out_nan["total"].backward()
    assert h_a.grad is not None and torch.isfinite(h_a.grad).all(), (
        "NaN _ema_ic_fm8[52] poisoned h.grad"
    )
    assert torch.isfinite(lf_nan._ema_ic_fm8[52].detach()), (
        "Active finite Crypto step should self-heal corrupted _ema_ic_fm8[52]"
    )

    h_b = h_a.detach().clone().requires_grad_(True)
    ref_vec = torch.full((128,), 0.8, dtype=torch.float32)
    ref_vec[52] = float("nan")
    out_ref = MMARRSMultiTaskLoss(horizons=(1, 5), w_stab_downside=1.0)(
        step_outputs=[head(h_b, fm8_partition_ids=pids)],
        targets={"returns": y_mix},
        ema_ic_ref=ref_vec,
        fm8_partition_ids=pids,
    )
    assert torch.isfinite(out_ref["stab_downside"].detach()), "NaN ema_ic_ref[52] poisoned stab"
    assert torch.isfinite(out_ref["total"].detach()), "NaN ema_ic_ref[52] poisoned total"
    out_ref["total"].backward()
    assert h_b.grad is not None and torch.isfinite(h_b.grad).all(), (
        "NaN ema_ic_ref[52] poisoned h.grad"
    )

    # Crypto holiday (all y[52]=NaN) AND singleton (1 valid y[52]) must NOT update EMA or penalize
    for n_valid_cr in (0, 1):
        lf_hol = MMARRSMultiTaskLoss(
            horizons=(1, 5),
            w_stab_downside=1.0,
            w_ic=0.0,
            w_crps=0.0,
            w_tb=0.0,
            w_turn=0.0,
            w_vol=0.0,
            w_epist=0.0,
            w_sharpe=0.0,
            w_polar_cal=0.0,
            w_listnet_tail=0.0,
        )
        lf_hol._ema_ic_fm8[52] = 1.0
        lf_hol._ema_ic_fm8_initialized[52] = 1.0
        y_hol = y_mix.clone()
        y_hol[4:] = float("nan")
        if n_valid_cr == 1:
            y_hol[4] = 0.02
        res_hol = lf_hol(
            step_outputs=[head(torch.randn(8, 16), fm8_partition_ids=pids)],
            targets={"returns": y_hol},
            fm8_partition_ids=pids,
        )
        assert float(lf_hol._ema_ic_fm8[52].detach()) == 1.0, (
            f"Holiday/singleton (n_valid={n_valid_cr}) mutated _ema_ic_fm8[52]"
        )
        assert float(res_hol["stab_downside"].detach()) == 0.0, (
            f"Holiday/singleton (n_valid={n_valid_cr}) injected fake stab penalty"
        )

    # Informational loss_decor check: NaN in Crypto pred_return[:, 0] stays isolated
    h_dec = torch.randn(8, 16, requires_grad=True)
    pred_dec = head(h_dec, fm8_partition_ids=pids)
    pr_bad = pred_dec["pred_return"].clone()
    pr_bad[5, 0] = float("nan")
    pred_dec["pred_return"] = pr_bad
    lf_dec = MMARRSMultiTaskLoss(horizons=(1, 5), w_decor=1.0)
    out_dec = lf_dec(
        step_outputs=[pred_dec],
        targets={"returns": y_mix},
        companion_pred=torch.randn(8) * 0.02,
        fm8_partition_ids=pids,
    )
    assert torch.isfinite(out_dec["decor"].detach()), "NaN Crypto pred_return poisoned loss_decor"
    out_dec["decor"].backward()
    assert h_dec.grad is not None and torch.isfinite(h_dec.grad[:4]).all(), (
        "NaN Crypto pred_return poisoned US h.grad in loss_decor"
    )


@given(
    seed=st.integers(min_value=0, max_value=999),
    cr_scale=st.floats(min_value=2.0, max_value=250.0, allow_nan=False, allow_infinity=False),
    bad_id=st.sampled_from([-1, -99, -(1 << 62), _ASSET_ID_SENTINEL, _ASSET_ID_SENTINEL + 1]),
)
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
def test_pass3_prop_p1_2_churn_sentinel_partition_scope_and_validation(
    seed: int, cr_scale: float, bad_id: int
) -> None:
    """Close ``C4-P2-AUDIT-P1-2`` & ``CARBON-C4B-R2-P1-4`` (sentinels, scoping, zero syncs)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from mars_titan.models.mmarrs.granular_heads import _fm8_polar_persistence_loss_zero_sync

    class _SyncCatcher(TorchDispatchMode):
        def __init__(self) -> None:
            self.ops: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            nm = str(func)
            if any(tok in nm for tok in ("_local_scalar_dense", "nonzero", "_unique")):
                self.ops.append(nm)
            return func(*args, **(kwargs or {}))

    g = torch.Generator().manual_seed(seed)
    p_safe = torch.tensor([17, 17, 17, 52, 52, 52], dtype=torch.int64)
    valid_p = torch.ones((6,), dtype=torch.bool)
    u_base = torch.randn((6, 2), generator=g, dtype=torch.float32) + 0.25
    u_prev_a = torch.randn((6, 2), generator=g, dtype=torch.float32) + 0.25
    u_prev_b = u_prev_a.clone()
    u_prev_b[3:] = -u_prev_b[3:] * float(cr_scale)

    # 1) Sentinel / negative asset_ids NEVER match across US <-> Crypto
    aid_cur = torch.tensor([101, 102, bad_id, 201, 202, bad_id], dtype=torch.int64)
    aid_prev = torch.tensor([101, 102, 999, 201, 202, bad_id], dtype=torch.int64)
    u1 = u_base.clone().requires_grad_(True)
    u2 = u_base.clone().requires_grad_(True)
    with _SyncCatcher() as sc:
        _fm8_polar_persistence_loss_zero_sync(
            u1, u_prev_a, p_safe, valid_p, cur_asset_ids=aid_cur, prev_asset_ids=aid_prev
        ).backward()
    _fm8_polar_persistence_loss_zero_sync(
        u2, u_prev_b, p_safe, valid_p, cur_asset_ids=aid_cur, prev_asset_ids=aid_prev
    ).backward()
    assert not sc.ops, f"Expected 0 host syncs in _fm8_polar_persistence_loss_zero_sync: {sc.ops}"
    assert u1.grad is not None and u2.grad is not None, "Expected non-None grads"
    bleed = float((u1.grad[:3] - u2.grad[:3]).abs().max().detach())
    assert bleed == 0.0, f"Sentinel id={bad_id} caused US grad bleed {bleed:.3e}"
    assert float(u1.grad[2].abs().max().detach()) == 0.0, (
        f"Sentinel US row with id={bad_id} must receive exact 0.0 grad"
    )

    # 2) Explicit prev_fm8_partition_ids isolates identical local IDs across US vs Crypto
    local_ids = torch.tensor([1, 2, 3, 1, 2, 3], dtype=torch.int64)
    u3 = u_base.clone().requires_grad_(True)
    u4 = u_base.clone().requires_grad_(True)
    _fm8_polar_persistence_loss_zero_sync(
        u3,
        u_prev_a,
        p_safe,
        valid_p,
        cur_asset_ids=local_ids,
        prev_asset_ids=local_ids,
        prev_fm8_partition_ids=p_safe,
    ).backward()
    _fm8_polar_persistence_loss_zero_sync(
        u4,
        u_prev_b,
        p_safe,
        valid_p,
        cur_asset_ids=local_ids,
        prev_asset_ids=local_ids,
        prev_fm8_partition_ids=p_safe,
    ).backward()
    assert u3.grad is not None and u4.grad is not None, "Expected scoped grads"
    assert float((u3.grad[:3] - u4.grad[:3]).abs().max().detach()) == 0.0, (
        "Cross-market bleed with shared local IDs under prev_fm8_partition_ids"
    )

    # Cross-market-only prev match blocked when prev_fm8_partition_ids differs
    loss_x = _fm8_polar_persistence_loss_zero_sync(
        u_base[:3],
        u_prev_a[:3],
        torch.tensor([17, 17, 17], dtype=torch.int64),
        torch.ones((3,), dtype=torch.bool),
        cur_asset_ids=torch.tensor([10, 20, 30], dtype=torch.int64),
        prev_asset_ids=torch.tensor([10, 20, 30], dtype=torch.int64),
        prev_fm8_partition_ids=torch.tensor([52, 52, 52], dtype=torch.int64),
    )
    assert float(loss_x.detach()) == 0.0, "Cross-market prev IDs must not match"

    # 3) Duplicate IDs without prev_fm8_partition_ids are invalidated (zero cross-market bleed)
    dup_prev = torch.tensor([101, 102, 77, 201, 202, 77], dtype=torch.int64)
    dup_cur = torch.tensor([101, 102, 77, 201, 202, 88], dtype=torch.int64)
    u5 = u_base.clone().requires_grad_(True)
    u6 = u_base.clone().requires_grad_(True)
    _fm8_polar_persistence_loss_zero_sync(
        u5, u_prev_a, p_safe, valid_p, cur_asset_ids=dup_cur, prev_asset_ids=dup_prev
    ).backward()
    _fm8_polar_persistence_loss_zero_sync(
        u6, u_prev_b, p_safe, valid_p, cur_asset_ids=dup_cur, prev_asset_ids=dup_prev
    ).backward()
    assert u5.grad is not None and u6.grad is not None, "Expected dup grads"
    assert float((u5.grad[:3] - u6.grad[:3]).abs().max().detach()) == 0.0, (
        "Duplicate prev_asset_ids leaked across markets"
    )

    # 4) Reject single-sided IDs, len==1 broadcast, and non-signed-int dtypes
    with pytest.raises(ValueError, match="BOTH_ASSET_IDS_REQUIRED"):
        _fm8_polar_persistence_loss_zero_sync(
            u_base, u_prev_a, p_safe, valid_p, cur_asset_ids=aid_cur, prev_asset_ids=None
        )
    with pytest.raises(ValueError, match="BOTH_ASSET_IDS_REQUIRED"):
        _fm8_polar_persistence_loss_zero_sync(
            u_base, u_prev_a, p_safe, valid_p, cur_asset_ids=None, prev_asset_ids=aid_prev
        )
    with pytest.raises(ValueError, match="cur_asset_ids must have shape"):
        _fm8_polar_persistence_loss_zero_sync(
            u_base,
            u_prev_a,
            p_safe,
            valid_p,
            cur_asset_ids=torch.tensor([101], dtype=torch.int64),
            prev_asset_ids=aid_prev,
        )
    with pytest.raises(ValueError, match="prev_asset_ids must have shape"):
        _fm8_polar_persistence_loss_zero_sync(
            u_base,
            u_prev_a,
            p_safe,
            valid_p,
            cur_asset_ids=aid_cur,
            prev_asset_ids=torch.tensor([101], dtype=torch.int64),
        )
    for bad_dt in (torch.uint8, torch.bool, torch.float32):
        with pytest.raises(TypeError, match="cur_asset_ids must be a signed integer"):
            _fm8_polar_persistence_loss_zero_sync(
                u_base,
                u_prev_a,
                p_safe,
                valid_p,
                cur_asset_ids=torch.ones((6,), dtype=bad_dt),
                prev_asset_ids=aid_prev,
            )


@given(
    vals=st.sampled_from(
        [
            ([float(2**60), float(2**60 - 128)], 1e-8),
            ([float(2**60), float(2**60 - 128)], 1e-4),
            ([1e-200, 1e-200], 1e-200),
            ([1.0, 1.0, 1.0], 1e-200),
            ([1e-200, -1.5e-200, 0.5e-200], 1e-200),
            ([1e160, 2e160], 1e-8),
            ([1e160, 2e160, 3e160], 1e-4),
            ([1e308, 1e308], 1.0),
            ([-1e308, 1e308], 1.0),
        ]
    )
)
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
def test_pass3_prop_p1_3_masked_scale_safe_sharpe_exact_parity(
    vals: tuple[list[float], float],
) -> None:
    """Close ``C4-P2-AUDIT-P1-3`` & ``CARBON-C4B-R2-P1-3`` (scale-safe masked Sharpe parity)."""
    arr, eps = vals
    # Embed valid values alongside masked extreme/NaN sentinel slots
    padded = [float("nan"), *arr, 1e308]
    mask = torch.tensor([False, *([True] * len(arr)), False], dtype=torch.bool)
    r_m = torch.tensor(padded, dtype=torch.float64, requires_grad=True)
    r_ref = torch.tensor(arr, dtype=torch.float64, requires_grad=True)

    s_m = idc._masked_scale_safe_sharpe_fp64(r_m, mask, eps)
    s_ref = idc._ScaleSafeSharpeFn.apply(r_ref, eps)
    assert torch.isfinite(s_m.detach()), f"Non-finite masked Sharpe for {vals}: {s_m.detach()}"
    torch.testing.assert_close(s_m.detach(), s_ref.detach(), rtol=1e-12, atol=1e-12)

    s_m.backward()
    s_ref.backward()
    assert r_m.grad is not None and r_ref.grad is not None, "Expected non-None Sharpe grads"
    assert torch.isfinite(r_m.grad).all(), f"Non-finite masked Sharpe grad for {vals}: {r_m.grad}"
    assert float(r_m.grad[0]) == 0.0 and float(r_m.grad[-1]) == 0.0, (
        "Masked inactive slots must receive exact 0.0 grad"
    )
    torch.testing.assert_close(r_m.grad[1:-1], r_ref.grad, rtol=1e-12, atol=1e-12)

    # Empty T=0 & all-False mask return 0.0 with finite zero grads
    r_emp = torch.empty((2, 0), dtype=torch.float64, requires_grad=True)
    s_emp = idc._masked_scale_safe_sharpe_fp64(r_emp, torch.empty((2, 0), dtype=torch.bool), 1e-4)
    assert s_emp.shape == (2,) and float(s_emp.detach().abs().max()) == 0.0, "Empty Sharpe failed"
    s_emp.sum().backward()
    assert r_emp.grad is not None and r_emp.grad.shape == (2, 0), "Empty Sharpe bwd shape failed"

    r_off = torch.tensor([1e160, float("nan")], dtype=torch.float64, requires_grad=True)
    s_off = idc._masked_scale_safe_sharpe_fp64(r_off, torch.tensor([False, False]), 1e-200)
    assert float(s_off.detach()) == 0.0, "All-masked Sharpe must be 0.0"
    s_off.backward()
    assert r_off.grad is not None and float(r_off.grad.abs().max()) == 0.0, (
        "All-masked Sharpe grad must be 0.0"
    )

    # End-to-end public compute_end_to_end_decision_head under subnormal eps=1e-200
    eng = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(
            family_id="F1", hidden_dim=8, dfl_sharpe_eps=1e-200, dfl_gross_cap=1.0
        )
    ).double()
    torch.manual_seed(303)
    h_in = torch.randn(3, 4, 8, dtype=torch.float64, requires_grad=True)
    ret_in = torch.full((3, 4), 1e-200, dtype=torch.float64)
    p4 = torch.full((4,), 17, dtype=torch.int64)
    out_fast = eng.compute_end_to_end_decision_head(
        h_in, realized_returns=ret_in, fm8_partition_id=p4, fast_train_mode=True
    )
    assert out_fast.net_sharpe is not None and torch.isfinite(out_fast.net_sharpe.detach()), (
        f"Non-finite fast decision head Sharpe at eps=1e-200: {out_fast.net_sharpe}"
    )
    out_fast.total_loss.backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all(), (
        "Non-finite fast decision head grad at eps=1e-200"
    )


def test_pass3_carbon_r2_p1_2_proxy_nn_module_lifecycle() -> None:
    """Close ``CARBON-C4B-R2-P1-2`` & ``C4-P2-AUDIT-P2-1`` (``_FM8BoundHeadProxy`` lifecycle)."""
    import copy
    import pickle

    for tabm_k in (1, 4):
        head = MultiHorizonGranularHead(hidden_dim=16, horizons=(1, 5), tabm_k=tabm_k)
        pids = torch.tensor([17, 17, 52, 52], dtype=torch.int64)
        proxy = _FM8BoundHeadProxy(head, pids)
        assert isinstance(proxy, nn.Module), "Proxy must be an nn.Module"

        # train() / eval() syncs _head and rejects non-bool
        proxy.eval()
        assert proxy.training is False and head.training is False, (
            "proxy.eval() did not sync head.training"
        )
        proxy.train(True)
        assert proxy.training is True and head.training is True, (
            "proxy.train(True) did not sync head.training"
        )
        with pytest.raises(ValueError, match="training mode is expected to be boolean"):
            proxy.train(1)  # type: ignore[arg-type]

        # .to(dtype=torch.float64) casts head params while preserving int64 _fm8_ids
        proxy.to(dtype=torch.float64)
        assert all(p.dtype == torch.float64 for p in head.parameters()), (
            "proxy.to(float64) did not cast head parameters"
        )
        assert proxy._fm8_ids.dtype == torch.int64, (
            f"proxy.to(float64) corrupted _fm8_ids dtype to {proxy._fm8_ids.dtype}"
        )
        proxy.to(dtype=torch.float32)

        # load_state_dict round-trip
        sd = proxy.state_dict()
        incompat = proxy.load_state_dict(sd, strict=True)
        assert not incompat.missing_keys and not incompat.unexpected_keys, (
            f"proxy.load_state_dict mismatch: {incompat}"
        )

        # Standalone attachment to parent: parameters() and state_dict() match 1-to-1
        parent = nn.Module()
        parent.bound_head = proxy
        p_cnt = len(list(parent.parameters()))
        sd_parent = parent.state_dict()
        assert p_cnt == len(list(head.parameters())) and p_cnt == len(sd_parent), (
            f"parent params ({p_cnt}) != head params / state_dict ({len(sd_parent)})"
        )
        assert len(list(proxy.buffers())) == len(list(head.buffers())), "buffers() mismatch"
        assert len(list(proxy.named_buffers())) == len(list(head.named_buffers())), (
            "named_buffers() mismatch"
        )
        parent.load_state_dict(sd_parent, strict=True)

        # Shared attachment: deduplicated parameters match head count exactly
        parent_shared = nn.Module()
        parent_shared.head = head
        parent_shared.bound_head = proxy
        assert len(list(parent_shared.parameters())) == len(list(head.parameters())), (
            "Shared head + proxy duplicated parent.parameters()"
        )

        # deepcopy & pickle still clean
        p_dc = copy.deepcopy(proxy)
        p_pk = pickle.loads(pickle.dumps(proxy))
        assert isinstance(p_dc, _FM8BoundHeadProxy) and isinstance(p_pk, _FM8BoundHeadProxy), (
            "deepcopy/pickle failed on _FM8BoundHeadProxy"
        )


def test_pass3_carbon_r2_p1_5_zero_copy_store_consumer_stream_and_no_asserts() -> None:
    """Close ``CARBON-C4B-R2-P1-5`` (``consumer_stream`` param + 0 bare production asserts)."""
    import inspect
    import textwrap

    sig = inspect.signature(ZeroCopySessionStore.iter_double_buffered_chunks)
    assert "consumer_stream" in sig.parameters, (
        "iter_double_buffered_chunks missing consumer_stream parameter"
    )
    assert sig.parameters["consumer_stream"].default is None, "consumer_stream default must be None"
    src = textwrap.dedent(inspect.getsource(ZeroCopySessionStore.iter_double_buffered_chunks))
    assert "ev.record()" not in src, "Bare ev.record() without explicit stream still present"
    n_asserts = sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(src)))
    assert n_asserts == 0, f"Found {n_asserts} bare production assert(s) in iter_double_buffered"

    store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    for bad_stream in ("stream0", 123, True, object()):
        with pytest.raises(TypeError, match="consumer_stream must be a torch.cuda.Stream or None"):
            next(
                store.iter_double_buffered_chunks(
                    chunk_sessions=2,
                    copy_out=False,
                    consumer_stream=bad_stream,  # type: ignore[arg-type]
                )
            )


def test_pass3_p2_2_masked_cvar_box_neutral_autocast_and_graph_cache() -> None:
    """Close ``C4-P2-AUDIT-P2-2`` & ``CARBON-C4B-R2-P2-1`` (CVaR, QP, #1934, H2D cache)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _SyncCatcher(TorchDispatchMode):
        def __init__(self) -> None:
            self.ops: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            nm = str(func)
            if any(tok in nm for tok in ("_local_scalar_dense", "nonzero", "_unique")):
                self.ops.append(nm)
            return func(*args, **(kwargs or {}))

    # 1) _MaskedEnvelopeSmoothCVaRFn: T=0 empty, 1e160, [-1e308, 1e308], t_underflow, p=1e-310
    e_in = torch.empty((2, 0), dtype=torch.float64, requires_grad=True)
    e_out = idc._MaskedEnvelopeSmoothCVaRFn.apply(
        e_in, torch.empty((2, 0), dtype=torch.bool), 0.05, 1e-3, 80
    )
    assert e_out.shape == (2,) and float(e_out.detach().abs().max()) == 0.0, "T=0 CVaR failed"
    e_out.sum().backward()
    assert e_in.grad is not None and e_in.grad.shape == (2, 0), "T=0 CVaR bwd failed"

    cases = [
        ([1e160, 2e160, 3e160], 0.5, 1e-3),
        ([-1e308, 1e308], 0.5, 1e-3),
        ([1e308, 2e307, -1e308], 0.5, 2.0**-1074),
        ([0.0, 1.0, 2.0], 1e-310, 1e-3),
    ]
    for arr, p_tail, tau in cases:
        lm = torch.tensor([float("nan"), *arr, 1e308], dtype=torch.float64, requires_grad=True)
        vm = torch.tensor([False, *([True] * len(arr)), False], dtype=torch.bool)
        lr = torch.tensor(arr, dtype=torch.float64, requires_grad=True)
        with _SyncCatcher() as sc:
            cm = idc._MaskedEnvelopeSmoothCVaRFn.apply(lm, vm, p_tail, tau, 80)
        cr = idc.envelope_smooth_cvar_fp64(lr, p_tail=p_tail, tau=tau, n_bisect=80, zero_sync=True)
        assert not sc.ops, f"Unexpected sync in _MaskedEnvelopeSmoothCVaRFn: {sc.ops}"
        assert torch.isfinite(cm.detach()), f"Non-finite CVaR for {(arr, p_tail, tau)}"
        torch.testing.assert_close(cm.detach(), cr.detach(), rtol=1e-11, atol=1e-11)
        cm.backward()
        cr.backward()
        assert lm.grad is not None and lr.grad is not None, "Missing CVaR grads"
        assert float(lm.grad[0]) == 0.0 and float(lm.grad[-1]) == 0.0, "Masked CVaR grad != 0"
        torch.testing.assert_close(lm.grad[1:-1], lr.grad, rtol=1e-9, atol=1e-9)

    # 2) _BatchedBoxNeutralZeroSyncFn extreme dynamic range z=[1e20, -1e20, 0.0] & offset
    lo = torch.full((1, 3), -0.5, dtype=torch.float64)
    hi = torch.full((1, 3), 0.5, dtype=torch.float64)
    lk = torch.zeros((1, 3), dtype=torch.bool)
    lv = torch.zeros((1, 3), dtype=torch.float64)
    for z_mid in (0.0, 0.12345, -0.25):
        z = torch.tensor([[1e20, -1e20, z_mid]], dtype=torch.float64, requires_grad=True)
        w = idc._BatchedBoxNeutralZeroSyncFn.apply(z, lo, hi, lk, lv)
        assert abs(float(w.detach().sum())) <= 1e-12, (
            f"Neutrality breach for z_mid={z_mid}: w={w.detach().tolist()}"
        )
        assert abs(float(w.detach()[0, 2])) <= 1e-12, (
            f"Expected middle asset ~0.0, got {float(w.detach()[0, 2])}"
        )
        w.pow(2).sum().backward()
        assert z.grad is not None and torch.isfinite(z.grad).all(), "Non-finite QP grad"

    # Empty n_a=0 guard
    ze = torch.empty((1, 0), dtype=torch.float64)
    we = idc._BatchedBoxNeutralZeroSyncFn.apply(
        ze, ze, ze, torch.empty((1, 0), dtype=torch.bool), ze
    )
    assert we.shape == (1, 0), "Empty QP shape mismatch"

    # 3) #1934 autocast(bfloat16) forward AND backward rejection on decision head & helpers
    coup = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(family_id="F1", hidden_dim=8, enabled=True)
    )
    h = torch.randn(4, 4, 8, dtype=torch.float32, requires_grad=True)
    ret = torch.randn(4, 4, dtype=torch.float32)
    p4 = torch.full((4,), 17, dtype=torch.int64)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            coup.compute_end_to_end_decision_head(
                h, realized_returns=ret, fm8_partition_id=p4, fast_train_mode=True
            )
    out = coup.compute_end_to_end_decision_head(
        h, realized_returns=ret, fm8_partition_id=p4, fast_train_mode=True
    )
    for attr in ("total_loss", "weights", "scores", "trades"):
        t_out = getattr(out, attr)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                t_out.sum().backward(retain_graph=True)

    # 4) CUDA-graph static buffer cache reuses exact tensor instance
    t_pid_1 = idc._get_cached_fm8_pid_tensor((17, 35, 52), torch.device("cpu"))
    t_pid_2 = idc._get_cached_fm8_pid_tensor((17, 35, 52), torch.device("cpu"))
    assert t_pid_1 is t_pid_2, "Expected cached pid_t tensor reuse"
    t_sh_1 = idc._get_cached_fm8_shares_tensor((0.4, 0.3, 0.3), torch.device("cpu"))
    t_sh_2 = idc._get_cached_fm8_shares_tensor((0.4, 0.3, 0.3), torch.device("cpu"))
    assert t_sh_1 is t_sh_2, "Expected cached shares_t tensor reuse"


@given(
    cap=st.sampled_from([0.1, 0.3, 0.7, 1.0, 1.3]),
    n_parts=st.sampled_from([1, 3, 5, 9]),
    use_fp64=st.booleans(),
    seed=st.integers(min_value=0, max_value=50),
)
@settings(derandomize=True, database=None, max_examples=20, deadline=None)
def test_pass3_prop_p2_3_exact_fraction_gross_cap_fp32_and_fp64(
    cap: float, n_parts: int, use_fp64: bool, seed: int
) -> None:
    """Close ``C4-P2-AUDIT-P2-3`` (0 exact rational ``Fraction(cap)`` breaches FP32 & FP64)."""
    from fractions import Fraction

    torch.manual_seed(seed)
    all_pids = sorted(idc.LEGAL_FM8_PARTITION_IDS)[:n_parts]
    pids = torch.tensor([p for p in all_pids for _ in range(4)], dtype=torch.int64)
    n_a = int(pids.numel())
    dt = torch.float64 if use_fp64 else torch.float32
    eng = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(
            family_id="F1",
            hidden_dim=8,
            dfl_gross_cap=cap,
            dfl_max_weight=max(cap, 0.5),
        )
    ).to(dtype=dt)
    with torch.no_grad():
        eng.decision_score_w_out.weight.copy_(
            torch.randn_like(eng.decision_score_w_out.weight) * 8.0
        )
    h = torch.randn((3, n_a, 8), dtype=dt) * 10.0
    out = eng.compute_end_to_end_decision_head(
        h, fm8_partition_id=pids, fast_train_mode=True, require_finite=False
    )
    cap_frac = Fraction(float(cap))
    w_rows = out.weights.detach().tolist()
    for r_i, row in enumerate(w_rows):
        row_frac = sum(Fraction(abs(float(v))) for v in row)
        assert row_frac <= cap_frac, (
            f"Exact Fraction breach dtype={dt} cap={cap} n_parts={n_parts} row={r_i}: "
            f"excess={float(row_frac - cap_frac):.3e}"
        )


@given(
    bad_val=st.sampled_from([float("nan"), float("inf"), -1e-6, -5.0]),
)
@settings(derandomize=True, database=None, max_examples=8, deadline=None)
def test_pass3_prop_p2_4_p2_5_p2_6_strict_subclasses_depth_ema_and_bools(bad_val: float) -> None:
    """Close ``C4-P2-AUDIT-P2-4/5/6`` & ``CARBON-C4B-R2-P2-2``."""
    import tempfile

    from mars_titan.models.mmarrs.granular_heads import _fm8_demean_zero_sync
    from mars_titan.v15.stats.purged_scaler_v15 import _validate_presence_i8

    # P2-4: reject list/tuple/ndarray/memmap subclasses & deep (>2D) nesting without RecursionError
    class _SubList(list):  # type: ignore[type-arg]
        def __array__(self, dtype=None):  # type: ignore[no-untyped-def]
            return np.array([[1, -1], [1, 1]], dtype=np.int8)

    class _SubTuple(tuple):  # type: ignore[type-arg]
        pass

    class _SubMemmap(np.memmap):
        pass

    with pytest.raises(TypeError, match="exact list/tuple"):
        _validate_presence_i8(_SubList([[1, 1], [1, 1]]), 2, 2)
    with pytest.raises(TypeError, match="exact list/tuple"):
        _validate_presence_i8([_SubList([1, 1]), [1, 1]], 2, 2)
    with pytest.raises(TypeError, match="exact list/tuple"):
        _validate_presence_i8(_SubTuple(([1, 1], [1, 1])), 2, 2)
    with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
        mm_plain = np.memmap(tf.name, dtype=np.int8, mode="w+", shape=(2, 2))
        mm_plain[:] = 1
        out_mm = _validate_presence_i8(mm_plain, 2, 2)
        assert out_mm.shape == (2, 2) and out_mm.dtype == np.int8, "Plain memmap must succeed"
        mm_sub = mm_plain.view(_SubMemmap)
        with pytest.raises(TypeError, match="plain ndarray/memmap"):
            _validate_presence_i8(mm_sub, 2, 2)
        with pytest.raises(TypeError, match="plain ndarray/memmap"):
            _validate_presence_i8([mm_sub[0], mm_sub[1]], 2, 2)

    # Shared non-cyclic DAG passes; depth=1500 raises clean ValueError (never RecursionError)
    shared_row = [1, 0]
    out_dag = _validate_presence_i8([shared_row, shared_row], 2, 2)
    assert out_dag.shape == (2, 2), "Shared non-cyclic row list must pass"
    deep: object = 1
    for _ in range(1500):
        deep = [deep]
    with pytest.raises(ValueError, match="nesting exceeds 2D"):
        _validate_presence_i8(deep, 1, 1)

    # P2-5: non-Mapping prev_ema_state raises TypeError; validate_mask=False clears init_buf
    x_disp = torch.tensor([[[0.0], [1.0], [2.0], [3.0]]], dtype=torch.float32)
    p_disp = torch.tensor([[17, 17, 17, 17]], dtype=torch.int64)
    with pytest.raises(TypeError, match="prev_ema_state must be a Mapping"):
        idc.fm8_causal_log_dispersion(
            x_disp,
            fm8_partition_ids=p_disp,
            prev_ema_state=[1, 2],  # type: ignore[arg-type]
        )
    ema_bad = torch.zeros((128, 1), dtype=torch.float64)
    ema_bad[17, 0] = bad_val
    init_bad = torch.zeros((128, 1), dtype=torch.bool)
    init_bad[17, 0] = True
    out_d, st_d = idc.fm8_causal_log_dispersion(
        x_disp,
        fm8_partition_ids=p_disp,
        prev_ema_state={"ema": ema_bad, "initialized": init_bad},
        validate_mask=False,
        return_state=True,
    )
    assert float(out_d.detach().abs().max()) == 0.0, (
        f"Corrupt EMA ({bad_val}) emitted fake crisis spike {out_d.detach().tolist()}"
    )
    assert bool(torch.isfinite(st_d["ema"]).all()), "Returned EMA state not finite"

    # P2-6 & CARBON-C4B-R2-P2-2: strict bool/str checks + bool tensor & list/tuple suffix_sentinel
    for bad_flag in ("false", "true", 0, 1, None):
        with pytest.raises(TypeError, match="use_sm120_split_cap must be bool"):
            resolve_allocator_conf("sm_120", use_sm120_split_cap=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="use_sm120_split_cap must be bool"):
            build_blackwell_profile("sm_120", use_sm120_split_cap=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="single_part_legacy_parity must be bool"):
            _fm8_demean_zero_sync(
                torch.randn(4, 2),
                torch.tensor([17, 17, 17, 17]),
                single_part_legacy_parity=bad_flag,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="single_part_legacy_parity must be bool"):
            _fm8_demean_zero_sync(
                torch.randn(4, 2),
                None,
                single_part_legacy_parity=bad_flag,  # type: ignore[arg-type]
            )
    with pytest.raises(TypeError, match="target must be str"):
        resolve_allocator_conf(120)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="target must be str"):
        build_blackwell_profile(120)  # type: ignore[arg-type]

    train_mod = _load_train_script_module()
    for frac_v, hw_v in ((0.5, "sm_120"), (0.0, "sm_121"), (0.0, "cpu")):
        with pytest.raises(TypeError, match="mps_enabled must be bool or None"):
            train_mod.resolve_cuda_memory_fraction(
                frac_v,
                hardware_target=hw_v,
                market="US",
                mps_enabled=1,  # type: ignore[arg-type]
            )

    old_st = {
        "asset_ids": torch.tensor([10, 20], dtype=torch.int64),
        "has_asset_ids": torch.tensor([True, True], dtype=torch.bool),
        "banks_list": [torch.tensor([1.0, 2.0], dtype=torch.float32)],
        "banks_tuple": (torch.tensor([3.0, 4.0], dtype=torch.float32),),
    }
    new_st = {
        "asset_ids": torch.tensor([10, 20, 30], dtype=torch.int64),
        "has_asset_ids": torch.tensor([True, True, True], dtype=torch.bool),
        "banks_list": [torch.tensor([9.0, 8.0, 7.0], dtype=torch.float32)],
        "banks_tuple": (torch.tensor([6.0, 5.0, 4.0], dtype=torch.float32),),
    }
    rb = train_mod._where_tree_step_gated(torch.tensor(False), new_st, old_st)
    assert rb["asset_ids"].tolist() == [10, 20, _ASSET_ID_SENTINEL], (
        f"Unexpected rollback asset_ids: {rb['asset_ids'].tolist()}"
    )
    assert rb["has_asset_ids"].dtype == torch.bool and rb["has_asset_ids"].tolist() == [
        True,
        True,
        False,
    ], f"Bool has_asset_ids rollback corrupted: {rb['has_asset_ids'].tolist()}"
    assert rb["banks_list"][0].tolist() == [1.0, 2.0, 0.0], (
        f"list branch dropped suffix_sentinel: {rb['banks_list'][0].tolist()}"
    )
    assert rb["banks_tuple"][0].tolist() == [3.0, 4.0, 0.0], (
        f"tuple branch dropped suffix_sentinel: {rb['banks_tuple'][0].tolist()}"
    )


# ---------------------------------------------------------------------------
# PASS 4 FINAL POLISH REGRESSION TESTS (#2588: Neon #2587 4/4 P2)
# ---------------------------------------------------------------------------


@given(
    scale=st.sampled_from([1e16, 1e18, 1e20, -1e16, -1e20, 1e30, 1e308]),
    n_tied=st.sampled_from([2, 3, 4]),
)
@settings(derandomize=True, database=None, max_examples=14, deadline=None)
def test_pass4_prop_p2_1_box_neutral_tied_large_scores(scale: float, n_tied: int) -> None:
    """Close ``C4-P3-AUDIT-P2-1``: anchor-translated zero-sync QP matches slow on large ties."""
    vals = [float(scale)] * n_tied + [0.0]
    n_a = len(vals)
    z = torch.tensor([vals], dtype=torch.float64, requires_grad=True)
    lo = torch.full((1, n_a), -0.5, dtype=torch.float64)
    hi = torch.full((1, n_a), 0.5, dtype=torch.float64)
    lk = torch.zeros((1, n_a), dtype=torch.bool)
    lv = torch.zeros((1, n_a), dtype=torch.float64)

    w = idc._BatchedBoxNeutralZeroSyncFn.apply(z, lo, hi, lk, lv)
    expected_tail = -0.5 if scale > 0.0 else 0.5
    expected_tied = -expected_tail / float(n_tied)
    assert abs(float(w.detach().sum())) <= 1e-14, (
        f"Neutrality breach for scale={scale}, n_tied={n_tied}: w={w.detach().tolist()}"
    )
    assert abs(float(w.detach()[0, -1]) - expected_tail) <= 1e-14, (
        f"Unexpected tail weight {float(w.detach()[0, -1])} vs {expected_tail}"
    )
    for idx in range(n_tied):
        assert abs(float(w.detach()[0, idx]) - expected_tied) <= 1e-14, (
            f"Unexpected tied weight[{idx}] {float(w.detach()[0, idx])} vs {expected_tied}"
        )
    w.pow(2).sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all(), "Non-finite grad on tied scores"

    # End-to-end public compute_end_to_end_decision_head in FP32 & FP64 (within FP32 range)
    if abs(scale) <= 1e30:
        for dt in (torch.float32, torch.float64):
            eng = idc.V15IntraFamilyCoupling(
                idc.V15DeepCouplingConfig(
                    family_id="F1",
                    hidden_dim=8,
                    dfl_gross_cap=2.0,
                    dfl_max_weight=0.5,
                    dfl_market_neutral=True,
                )
            ).to(dtype=dt)
            base_s = torch.tensor([vals], dtype=dt)
            h0 = torch.zeros((1, n_a, 8), dtype=dt)
            pids = torch.full((n_a,), 17, dtype=torch.int64)
            o_fast = eng.compute_end_to_end_decision_head(
                h0, base_scores=base_s, fm8_partition_id=pids, fast_train_mode=True
            )
            o_slow = eng.compute_end_to_end_decision_head(
                h0, base_scores=base_s, fm8_partition_id=pids, fast_train_mode=False
            )
            tol = 1e-6 if dt == torch.float32 else 1e-12
            assert abs(float(o_fast.weights.detach().sum())) <= tol, (
                f"Public fast sum breach dt={dt} scale={scale}: {o_fast.weights.detach().tolist()}"
            )
            torch.testing.assert_close(
                o_fast.weights.detach(), o_slow.weights.detach(), atol=tol, rtol=tol
            )


def test_pass4_p2_2_locked_near_cap_blind_window_zero_breaches() -> None:
    """Close ``C4-P3-AUDIT-P2-2``: 0 FP64-sum & exact-``Fraction(cap)`` locked near-cap breaches."""
    from fractions import Fraction

    eps64 = float(torch.finfo(torch.float64).eps)
    # 1) Exact Neon #2587 repros + sweep across caps, n_trad, mults, neut in {False, True}
    for neut in (False, True):
        for cap in (0.1, 0.3, 0.7, 1.0):
            cap_f = Fraction(float(cap))
            for n_trad in (3, 5, 7):
                n_a = 1 + n_trad
                eng = idc.V15IntraFamilyCoupling(
                    idc.V15DeepCouplingConfig(
                        family_id="F1",
                        hidden_dim=8,
                        dfl_gross_cap=cap,
                        dfl_max_weight=max(cap, 0.5),
                        dfl_market_neutral=neut,
                    )
                ).double()
                torch.manual_seed(401 + n_trad)
                with torch.no_grad():
                    eng.decision_score_w_out.weight.normal_(0.0, 5.0)
                    h = torch.randn((1, n_a, 8), dtype=torch.float64) * 8.0
                    pids = torch.full((n_a,), 17, dtype=torch.int64)
                    tm = torch.tensor([[False] + [True] * n_trad], dtype=torch.bool)
                    for mult in (0, 1, 3, 5, 15, 40):
                        w_lk = cap * (1.0 - float(mult) * eps64)
                        wp = torch.zeros((1, n_a), dtype=torch.float64)
                        wp[0, 0] = w_lk
                        out = eng.compute_end_to_end_decision_head(
                            h,
                            fm8_partition_id=pids,
                            w_prev=wp,
                            tradable_mask=tm,
                            fast_train_mode=True,
                        )
                        row = out.weights[0].tolist()
                        assert float(out.weights[0].abs().sum()) <= cap, (
                            f"FP64 sum breach neut={neut} cap={cap} n_trad={n_trad} mult={mult}"
                        )
                        row_f = sum(Fraction(abs(float(v))) for v in row)
                        assert row_f <= cap_f, (
                            f"Fraction breach neut={neut} cap={cap} n_trad={n_trad} mult={mult}: "
                            f"ex={float(row_f - cap_f):.3e}"
                        )

    # 2) 5-partition cap=0.1 locked near-cap FP64 partition-17 check
    p5 = sorted(idc.LEGAL_FM8_PARTITION_IDS)[:5]
    pids5 = torch.tensor([p for p in p5 for _ in range(4)], dtype=torch.int64)
    eng5 = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(
            family_id="F1",
            hidden_dim=8,
            dfl_gross_cap=0.1,
            dfl_max_weight=0.1,
            dfl_market_neutral=False,
        )
    ).double()
    wp5 = torch.zeros((1, 20), dtype=torch.float64)
    cap_p17 = 0.1 * (1.0 / 5.0)
    wp5[0, 0] = cap_p17 * (1.0 - 3.0 * eps64)
    tm5 = torch.ones((1, 20), dtype=torch.bool)
    tm5[0, 0] = False
    with torch.no_grad():
        eng5.decision_score_w_out.weight.normal_(0.0, 5.0)
        o5 = eng5.compute_end_to_end_decision_head(
            torch.randn((1, 20, 8), dtype=torch.float64) * 10.0,
            fm8_partition_id=pids5,
            w_prev=wp5,
            tradable_mask=tm5,
            fast_train_mode=True,
            require_finite=False,
        )
    p17_f = sum(Fraction(abs(float(v))) for v in o5.weights[0, :4].tolist())
    assert p17_f <= Fraction(cap_p17), f"5-part p17 breach: {float(p17_f - Fraction(cap_p17)):.3e}"
    row5_f = sum(Fraction(abs(float(v))) for v in o5.weights[0].tolist())
    assert row5_f <= Fraction(0.1), f"5-part row breach: {float(row5_f - Fraction(0.1)):.3e}"


def test_pass4_p2_3_effective_gross_cap_and_empty_batch_backward_guards() -> None:
    """Close ``C4-P3-AUDIT-P2-3``: ``autocast(bf16)`` bwd fails closed on cap & empty outputs."""
    coup = idc.V15IntraFamilyCoupling(
        idc.V15DeepCouplingConfig(family_id="F1", hidden_dim=8, enabled=True)
    )
    ts_ns = 1_600_000_000_000_000_000
    cap_t = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
    ks = {"gross_exposure_cap": cap_t, "decision_ts_ns": ts_ns}

    # Non-empty differentiable effective_gross_cap
    h = torch.randn((2, 4, 8), dtype=torch.float32, requires_grad=True)
    p4 = torch.full((4,), 17, dtype=torch.int64)
    out = coup.compute_end_to_end_decision_head(
        h,
        fm8_partition_id=p4,
        killswitch_signal=ks,
        as_of_ts_ns=ts_ns,
        fast_train_mode=True,
    )
    assert out.effective_gross_cap.requires_grad, "Expected differentiable effective_gross_cap"
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            out.effective_gross_cap.sum().backward()

    # Empty-batch differentiable effective_gross_cap AND total_loss (zero_diff)
    cap_e = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
    h_e = torch.empty((0, 4, 8), dtype=torch.float32, requires_grad=True)
    out_e = coup.compute_end_to_end_decision_head(
        h_e,
        fm8_partition_id=p4,
        killswitch_signal={"gross_exposure_cap": cap_e, "decision_ts_ns": ts_ns},
        as_of_ts_ns=ts_ns,
        fast_train_mode=True,
    )
    assert out_e.effective_gross_cap.requires_grad, "Expected differentiable empty cap"
    assert out_e.total_loss.requires_grad, "Expected differentiable empty total_loss"
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            out_e.effective_gross_cap.sum().backward(retain_graph=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            out_e.total_loss.sum().backward()


def test_pass4_p2_4_proxy_assign_meta_load_named_modules_and_apply() -> None:
    """Close ``C4-P3-AUDIT-P2-4``: ``assign=True``, ``meta`` load, unique names, ``apply()``."""
    head_src = MultiHorizonGranularHead(hidden_dim=16, horizons=(1, 5))
    pids = torch.tensor([17, 17, 52, 52], dtype=torch.int64)
    par_src = nn.Module()
    par_src.bound_head = _FM8BoundHeadProxy(head_src, pids)
    cpu_sd = {k: v.detach().clone() + 0.25 for k, v in par_src.state_dict().items()}

    # 1) parent.load_state_dict(..., assign=True) swaps parameter tensors (not in-place copy)
    head_dst = MultiHorizonGranularHead(hidden_dim=16, horizons=(1, 5))
    orig_w = head_dst.norm.weight
    par_dst = nn.Module()
    par_dst.bound_head = _FM8BoundHeadProxy(head_dst, pids)
    par_dst.load_state_dict(cpu_sd, strict=True, assign=True)
    assert head_dst.norm.weight is not orig_w, "parent assign=True failed to swap norm.weight"
    torch.testing.assert_close(head_dst.norm.weight.detach(), cpu_sd["bound_head.norm.weight"])

    # 2) meta-device parent load_state_dict(..., assign=True) succeeds with 0 warnings (-W error)
    head_meta = MultiHorizonGranularHead(hidden_dim=16, horizons=(1, 5)).to("meta")
    par_meta = nn.Module()
    par_meta.bound_head = _FM8BoundHeadProxy(head_meta, pids.to("meta"))
    par_meta.load_state_dict(cpu_sd, strict=True, assign=True)
    assert all(p.device.type == "cpu" for p in head_meta.parameters()), (
        "meta parent load_state_dict(assign=True) left parameters on meta device"
    )

    # 3) named_modules() has zero duplicate prefix names (standalone, parent, shared, reversed)
    px = _FM8BoundHeadProxy(head_src, pids)
    names_px = [nm for nm, _ in px.named_modules()]
    assert len(names_px) == len(set(names_px)), f"Duplicate proxy.named_modules(): {names_px}"
    names_par = [nm for nm, _ in par_src.named_modules()]
    assert len(names_par) == len(set(names_par)), f"Duplicate parent.named_modules(): {names_par}"

    par_sh = nn.Module()
    par_sh.head = head_src
    par_sh.bound_head = px
    names_sh = [nm for nm, _ in par_sh.named_modules()]
    assert len(names_sh) == len(set(names_sh)), f"Duplicate shared named_modules(): {names_sh}"
    assert len(list(par_sh.parameters())) == len(list(head_src.parameters())), (
        "Shared head + proxy duplicated parameters"
    )

    # 4) proxy.apply(fn) visits every underlying head submodule exactly once + proxy
    visited_head: list[nn.Module] = []
    head_src.apply(visited_head.append)
    visited_px: list[nn.Module] = []
    px.apply(visited_px.append)
    assert len(visited_px) == len(visited_head) + 1, (
        f"proxy.apply visited {len(visited_px)}, expected {len(visited_head) + 1}"
    )
    assert all(m in visited_px for m in visited_head) and px in visited_px, (
        "proxy.apply missed underlying head submodules or proxy"
    )
    assert len(list(px.children())) == len(list(head_src.children())), "children() mismatch"

    # 5) _apply(fn) transforms each head parameter EXACTLY ONCE (not 2x via children())
    w_before = head_src.norm.weight.detach().clone()
    with torch.no_grad():
        px._apply(lambda t: t * 2.0)
    torch.testing.assert_close(head_src.norm.weight.detach(), w_before * 2.0)

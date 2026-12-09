"""Deterministic Hypothesis property-based suite for Wave-4 Core V15 Counterexamples (#3093/#3118).

Covers all assigned core counterexamples under strict CPU-only `#1934` IEEE `FP32`/`FP64`:
  - `CE-03` (`fda` half): `scripts/full_dataset_autosize_hpo_fp32.py` forward-return maturity
    bleed (`day_int + label_horizon >= 19723`) and `NaT` / `INT64_MIN` / `PADDING_TS_NS` seal.
  - `CE-05`: 64-bit `int64` / `tl.int64` linear-index overflow immunity in
    `tournament_rung123_runner.py`, `blackwell_fp32_kernels_v2.py`, and `fused_opt_triton_fp32.py`.
  - `CE-06`: `torch.inference_mode()` global cache-poisoning immunity across
    `_SG_CONV_KERNEL_CACHE`, `_SIGREG_FIXED_SLICE_CACHE` / `_FM8_LUT_CACHE`, `_CRPS_OMEGA_CACHE`.
  - `CE-07`: `state_dict()` / `load_state_dict()` exact trajectory continuation via
    `persistent=True` step counters (`_sparse_schedule_step`, `_dropout_step`, `_sigreg_step_i64`)
    plus legacy checkpoint backward compatibility.
  - `CE-08` (core half): `FM-8 = -1` PAD `NaN`/`Inf` quarantine parity across CPU & zero-sync paths
    in `sigreg_epps_pulley_loss_v2`, `DualSSABridge`, and `causal_denoising_innovations_v2`.
  - `CE-11` (core half): `B = 0` empty-batch autograd-connected safety in `DualSSABridge` and
    `V15Wave3ArchitectureSuite`.
  - `CE-12`: Zero `-W error` zero-element `nn.Linear(1, 0)` warning in
    `build_reference_backbone("F2", hidden_dim=1)` across `F1..F5` and `D >= 1`.
  - `CE-13`: Arbitrary positive width `D >= 1` (including `D in {1, 2, 3}` & prime `D in {17, 127}`)
    across `V15IntraFamilyCoupling`, `DualSSABridge`, and `V15FamilyAdapterWrapper`.
  - `CE-15` (`fda` & core files): `0` bare `ast.Assert` statements across all modified modules.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.data.external_multimodal_harvester_sota import SealedHoldoutViolationError
from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_knobs,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.v15.contracts.types import (
    INT64_MIN,
    PADDING_TS_NS,
    PRE_2024_EPOCH_DAY,
    SEAL_CUTOFF_TS_NS,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import (
    V15CausalDenoisingConfig,
    V15CausalDenoisingPipeline,
    _validate_fm8_partitions_1d,
    causal_cross_modal_consensus_denoise_fp64,
    causal_inverse_noise_weights_fp64,
    causal_james_stein_shrinkage_fp64,
    causal_rmt_rie_cross_sectional_denoise_fp64,
)
from mars_titan.v15.families.adapter_registry import (
    V15AdapterWrapperConfig,
    V15FamilyAdapterWrapper,
    build_reference_backbone,
)
from mars_titan.v15.families.dataset_era_adapter import (
    DatasetEra,
    ObservedSlotEncoder,
    compute_fm8_partition_ids,
)
from mars_titan.v15.families.dual_ssa_bridge import DualSSABridge, DualSSABridgeConfig
from mars_titan.v15.kernels.triton_v15_decision_kernels import (
    _CRPS_OMEGA_CACHE,
    _DUMMY_F32_CACHE,
    _DUMMY_I8_CACHE,
    _DUMMY_I32_CACHE,
    CANONICAL_QUANTILE_LEVELS,
    _get_crps_omega_tables,
    _get_dummy_f32,
    _get_dummy_i8,
    _get_dummy_i32,
)
from mars_titan.v15.tier_b.candle_image_denoised_signals import (
    _SG_CONV_KERNEL_CACHE,
    _apply_causal_sg_bank_fp64,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    _FM8_PID_TENSOR_CACHE,
    _FM8_SHARES_TENSOR_CACHE,
    V15DeepCouplingConfig,
    V15IntraFamilyCoupling,
    _get_cached_fm8_pid_tensor,
    _get_cached_fm8_shares_tensor,
)
from mars_titan.v15.tier_b.pretrain_world_model_curriculum import (
    _FM8_LUT_CACHE,
    _SIGREG_FIXED_SLICE_CACHE,
    PretrainWorldModelBatch,
    PretrainWorldModelConfig,
    PretrainWorldModelEngine,
    _stateless_unit_gaussian_slices_f32,
    sigreg_epps_pulley_loss_v2,
)
from mars_titan.v15.tier_b.tournament_rung123_runner import ZeroCopySessionStore
from mars_titan.v15.tier_b.unified_2dataset_tape import UnifiedDatasetId
from mars_titan.v15.tier_b.wave3_mathematical_innovations import V15Wave3ArchitectureSuite

REPO_ROOT = Path(__file__).resolve().parents[2]
FDA_SCRIPT_PATH = REPO_ROOT / "scripts" / "full_dataset_autosize_hpo_fp32.py"

ASSIGNED_PRODUCTION_FILES: tuple[str, ...] = (
    "scripts/full_dataset_autosize_hpo_fp32.py",
    "src/mars_titan/v15/tier_b/tournament_rung123_runner.py",
    "src/mars_titan/models/mmarrs/blackwell_fp32_kernels_v2.py",
    "src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py",
    "src/mars_titan/v15/tier_b/candle_image_denoised_signals.py",
    "src/mars_titan/v15/tier_b/pretrain_world_model_curriculum.py",
    "src/mars_titan/v15/kernels/triton_v15_decision_kernels.py",
    "src/mars_titan/v15/families/dual_ssa_bridge.py",
    "src/mars_titan/v15/families/dataset_era_adapter.py",
    "src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py",
    "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py",
    "src/mars_titan/v15/families/adapter_registry.py",
    "src/mars_titan/v15/tier_b/intra_family_deep_coupling.py",
)

_FDA_MODULE_CACHE: Any | None = None


def _get_fda_module() -> Any:
    global _FDA_MODULE_CACHE
    if _FDA_MODULE_CACHE is not None:
        return _FDA_MODULE_CACHE
    spec = importlib.util.spec_from_file_location("_w4_ce_fda_fp32", FDA_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {FDA_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _FDA_MODULE_CACHE = mod
    return mod


# ---------------------------------------------------------------------------
# CE-03 (fda half): Mode-B >= 2024-01-01T00:00:00Z Maturity & NaT Hard Seal
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=35)
@given(
    day_int=st.integers(min_value=19660, max_value=19740),
    label_horizon=st.sampled_from([1, 5, 21, 63, 252]),
)
def test_ce03_fda_forward_return_maturity_seal_property(day_int: int, label_horizon: int) -> None:
    """`compute_shared_dataset_fingerprint` fails closed when `day_int + label_horizon >= 19723`."""
    enforce_strict_ieee_fp32_knobs()
    fda = _get_fda_module()
    splits = {
        "train": [
            {
                "day_int": day_int,
                "prices": np.ones((4, 4), dtype=np.float32),
                "ret_1d": np.zeros(4, dtype=np.float32),
            }
        ]
    }
    if day_int >= PRE_2024_EPOCH_DAY:
        with pytest.raises(RuntimeError, match="HOLD-OUT SEAL VIOLATION"):
            fda.compute_shared_dataset_fingerprint(
                splits,
                market="US",
                regime="dataset_2000",
                label_horizon=label_horizon,
                purge_days=label_horizon,
            )
    elif day_int + label_horizon >= PRE_2024_EPOCH_DAY:
        with pytest.raises(SealViolationError, match="HOLD-OUT SEAL MATURITY BLEED VIOLATION"):
            fda.compute_shared_dataset_fingerprint(
                splits,
                market="US",
                regime="dataset_2000",
                label_horizon=label_horizon,
                purge_days=label_horizon,
            )
    else:
        fp = fda.compute_shared_dataset_fingerprint(
            splits,
            market="US",
            regime="dataset_2000",
            label_horizon=label_horizon,
            purge_days=label_horizon,
        )
        assert fp.pre_2024_sealed is True
        assert fp.max_epoch_day + fp.label_horizon < PRE_2024_EPOCH_DAY
    assert torch.cuda.is_initialized() is False


@settings(derandomize=True, database=None, deadline=None, max_examples=25)
@given(
    valid_ts_ns=st.integers(
        min_value=1_500_000_000_000_000_000,
        max_value=SEAL_CUTOFF_TS_NS - 86_400_000_000_000 * 30,
    ),
    bad_kind=st.sampled_from(["nat_dt64", "int64_min", "padding_ts", "uint64", "post_2024"]),
)
def test_ce03_fda_validate_mode_a_bitemporal_seal_rejects_nat_and_sentinels(
    valid_ts_ns: int, bad_kind: str
) -> None:
    """`validate_mode_a_bitemporal_seal_ns` rejects `NaT`, sentinels, and `uint64`."""
    enforce_strict_ieee_fp32_knobs()
    fda = _get_fda_module()
    if bad_kind == "nat_dt64":
        bad_dec: Any = np.array(["NaT", "2023-06-01T00:00:00"], dtype="datetime64[ns]")
        with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
            fda.validate_mode_a_bitemporal_seal_ns(bad_dec)
        with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
            fda.validate_mode_a_bitemporal_seal_ns(
                np.array([valid_ts_ns, valid_ts_ns], dtype=np.int64),
                bad_dec,
            )
    elif bad_kind == "int64_min":
        bad_i64 = np.array([INT64_MIN, valid_ts_ns], dtype=np.int64)
        with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
            fda.validate_mode_a_bitemporal_seal_ns(bad_i64)
    elif bad_kind == "padding_ts":
        bad_pad = np.array([PADDING_TS_NS, valid_ts_ns], dtype=np.int64)
        with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
            fda.validate_mode_a_bitemporal_seal_ns(bad_pad)
    elif bad_kind == "uint64":
        bad_u64 = np.array([valid_ts_ns], dtype=np.uint64)
        with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
            fda.validate_mode_a_bitemporal_seal_ns(bad_u64)
    else:
        bad_post = np.array([valid_ts_ns, SEAL_CUTOFF_TS_NS], dtype=np.int64)
        with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
            fda.validate_mode_a_bitemporal_seal_ns(bad_post)

    # Empty, post-2262 coarse datetime64[D], and matured < day_int spoofing MUST fail closed
    with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
        fda.validate_mode_a_bitemporal_seal_ns(np.array([], dtype=np.int64))
    with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
        fda.validate_mode_a_bitemporal_seal_ns(np.array(["2300-01-01"], dtype="datetime64[D]"))
    with pytest.raises(SealViolationError, match="BITEMPORAL CAUSALITY VIOLATION"):
        fda.compute_shared_dataset_fingerprint(
            {
                "train": [
                    {
                        "day_int": 19720,
                        "prices": np.ones((2, 2), dtype=np.float32),
                        "matured_at_ts_ns": np.array([19000 * 86_400_000_000_000], dtype=np.int64),
                    }
                ]
            },
            market="US",
            regime="dataset_2000",
            label_horizon=21,
        )

    # Valid datetime64[ns] & int64 strictly before 2024 pass cleanly
    ok_dt = np.array(["2023-06-01T00:00:00"], dtype="datetime64[ns]")
    fda.validate_mode_a_bitemporal_seal_ns(ok_dt, ok_dt)
    fda.validate_mode_a_bitemporal_seal_ns(
        np.array([valid_ts_ns], dtype=np.int64),
        np.array([valid_ts_ns + 1_000], dtype=np.int64),
    )


class _StrictZeroRSSLazySeq:
    """Zero-RSS `LazyMemmapSessionSequence` stand-in that fails if any session is materialized."""

    def __init__(self, epoch_days: list[int], n_first: int = 4, n_last: int = 4) -> None:
        self.epoch_days = list(epoch_days)
        self._counts = (n_first, n_last)

    def first_last_asset_counts(self) -> tuple[int, int]:
        return self._counts

    def __len__(self) -> int:
        return len(self.epoch_days)

    def __getitem__(self, idx: int) -> Any:
        raise RuntimeError(f"ZERO_RSS_VIOLATION: materialized lazy session index {idx}")

    def __iter__(self) -> Any:
        raise RuntimeError("ZERO_RSS_VIOLATION: iterated over LazyMemmapSessionSequence")


@settings(derandomize=True, database=None, deadline=None, max_examples=25)
@given(
    spoof_day=st.integers(min_value=18500, max_value=19650),
    lazy_max_day=st.integers(min_value=19695, max_value=19722),
)
def test_ce03_fda_bitemporal_session_binding_and_lazy_zero_rss_property(
    spoof_day: int, lazy_max_day: int
) -> None:
    """`compute_shared_dataset_fingerprint` binds `(d_ns, m_ns)` to `day_int` & keeps lazy O(1)."""
    enforce_strict_ieee_fp32_knobs()
    fda = _get_fda_module()
    day_ns = 86_400_000_000_000

    # 1) Spoofing BOTH decision_ts_ns & matured_at_ts_ns < day_int MUST fail closed (#3136 P0-1a)
    with pytest.raises(SealViolationError, match="BITEMPORAL CAUSALITY VIOLATION"):
        fda.compute_shared_dataset_fingerprint(
            {
                "train": [
                    {
                        "day_int": 19720,
                        "prices": np.ones((2, 2), dtype=np.float32),
                        "decision_ts_ns": np.array([spoof_day * day_ns], dtype=np.int64),
                        "matured_at_ts_ns": np.array([(spoof_day + 1) * day_ns], dtype=np.int64),
                    }
                ]
            },
            market="US",
            regime="dataset_2000",
            label_horizon=21,
        )

    # 2a) #3136 P0-1b exact repro: day_int=19701, decision_ts_ns=19720d, label_horizon=21
    with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A MATURITY BLEED VIOLATION"):
        fda.compute_shared_dataset_fingerprint(
            {
                "train": [
                    {
                        "day_int": 19701,
                        "prices": np.ones((2, 2), dtype=np.float32),
                        "decision_ts_ns": np.array([19720 * day_ns], dtype=np.int64),
                    }
                ]
            },
            market="US",
            regime="dataset_2000",
            label_horizon=21,
        )

    # 2b) decision_ts_ns outside [day_int * 86400e9, (day_int + 1) * 86400e9) MUST fail closed
    for out_of_day_ns in (19700 * day_ns, 19702 * day_ns):
        with pytest.raises(SealViolationError, match="BITEMPORAL CAUSALITY VIOLATION"):
            fda.compute_shared_dataset_fingerprint(
                {
                    "train": [
                        {
                            "day_int": 19701,
                            "prices": np.ones((2, 2), dtype=np.float32),
                            "decision_ts_ns": np.array([out_of_day_ns], dtype=np.int64),
                        }
                    ]
                },
                market="US",
                regime="dataset_2000",
                label_horizon=5,
            )

    # 3) Forwarding label_horizon_days: in-day decision_ts_ns + 21d >= 2024-01-01Z MUST fail closed
    with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A MATURITY BLEED VIOLATION"):
        fda.compute_shared_dataset_fingerprint(
            {
                "train": [
                    {
                        "day_int": 19720,
                        "prices": np.ones((2, 2), dtype=np.float32),
                        "decision_ts_ns": np.array(
                            [19720 * day_ns + 3_600_000_000_000], dtype=np.int64
                        ),
                    }
                ]
            },
            market="US",
            regime="dataset_2000",
            label_horizon=21,
        )

    # 4) LazyMemmapSessionSequence O(1) zero-RSS fast-path (#3135 P1-3 / #3136 P1-3)
    lazy_splits = {"train": _StrictZeroRSSLazySeq([lazy_max_day - 2, lazy_max_day])}
    if lazy_max_day + 21 >= PRE_2024_EPOCH_DAY:
        with pytest.raises(SealViolationError, match="HOLD-OUT SEAL MATURITY BLEED VIOLATION"):
            fda.compute_shared_dataset_fingerprint(
                lazy_splits, market="US", regime="dataset_2000", label_horizon=21
            )
    else:
        fp_lazy = fda.compute_shared_dataset_fingerprint(
            lazy_splits, market="US", regime="dataset_2000", label_horizon=21
        )
        assert fp_lazy.pre_2024_sealed is True


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    coarse_case=st.sampled_from(
        [
            ("Y", 1 << 61),
            ("Y", 1 << 62),
            ("Y", (1 << 63) - 1),
            ("Y", -121),
            ("Y", 54),
            ("M", (1 << 63) - 1),
            ("M", -1441),
            ("M", 648),
            ("W", 1 << 58),
            ("D", 1 << 57),
            ("D", -(1 << 57)),
        ]
    )
)
def test_ce03_fda_coarse_datetime64_wrap_and_master_v8_signed_epochs_property(
    coarse_case: tuple[str, int],
) -> None:
    """Coarse `datetime64` wrap-around and unsigned/negative `universe_index` fail closed."""
    import json
    import tempfile

    enforce_strict_ieee_fp32_knobs()
    fda = _get_fda_module()
    unit, raw_tick = coarse_case
    poison_dt = np.array([raw_tick], dtype=np.int64).view(f"datetime64[{unit}]")
    with pytest.raises(SealViolationError, match="HOLD-OUT MODE-A BITEMPORAL VIOLATION"):
        fda.validate_mode_a_bitemporal_seal_ns(poison_dt)

    # Valid coarse calendar timestamps strictly inside [1850-01-01Z, 2024-01-01Z) pass cleanly
    fda.validate_mode_a_bitemporal_seal_ns(np.array(["2023"], dtype="datetime64[Y]"))
    fda.validate_mode_a_bitemporal_seal_ns(np.array(["2023-06"], dtype="datetime64[M]"))
    fda.validate_mode_a_bitemporal_seal_ns(np.array(["2023-06-01"], dtype="datetime64[D]"))

    # Master v8/v9 universe_index signed-integer [-25567, 19723) check (#3135 P2-2 / #3136 P2-1)
    with tempfile.TemporaryDirectory() as tmp_s:
        v8_dir = Path(tmp_s)
        man_payload = {
            "schema_version": "master_multimodal_v8_sota_v1",
            "market": "US",
            "max_epoch_day": 19700,
            "max_date": "2023-12-08",
            "gates_passed": True,
            "n_sessions": 2,
        }
        (v8_dir / "master_v8_manifest_US.json").write_text(
            json.dumps(man_payload), encoding="utf-8"
        )
        np.savez(
            v8_dir / "universe_index_US.npz",
            session_epochs=np.array([-25567, 19700], dtype=np.int32),
        )
        meta_ok = fda._load_and_verify_master_v8_meta(v8_dir, market="US")
        assert meta_ok is not None and meta_ok["max_epoch_day"] == 19700

        np.savez(
            v8_dir / "universe_index_US.npz",
            session_epochs=np.array([19699, 19700], dtype=np.uint64),
        )
        with pytest.raises(ValueError, match="signed integer dtype"):
            fda._load_and_verify_master_v8_meta(v8_dir, market="US")

        np.savez(
            v8_dir / "universe_index_US.npz",
            session_epochs=np.array([-25568, 19700], dtype=np.int32),
        )
        with pytest.raises(SealedHoldoutViolationError, match="HOLD-OUT SEAL VIOLATION"):
            fda._load_and_verify_master_v8_meta(v8_dir, market="US")

        np.savez(
            v8_dir / "universe_index_US.npz",
            session_epochs=np.array([np.iinfo(np.int32).min, 19700], dtype=np.int32),
        )
        with pytest.raises(SealedHoldoutViolationError, match="HOLD-OUT SEAL VIOLATION"):
            fda._load_and_verify_master_v8_meta(v8_dir, market="US")


# ---------------------------------------------------------------------------
# CE-05: 64-Bit Linear-Index Overflow Immunity (`int64` / `tl.int64`)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    n_rows=st.integers(min_value=2, max_value=12),
    filter_mode=st.sampled_from(["all", "partial", "empty"]),
)
def test_ce05_tournament_runner_sorted_row_index_uses_int64_and_no_i32_narrowing(
    n_rows: int, filter_mode: str
) -> None:
    """`ZeroCopySessionStore._build_sorted_row_index` preserves `np.int64` local row indices."""
    enforce_strict_ieee_fp32_knobs()
    store = ZeroCopySessionStore(dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED)
    mkt_arr = np.array([1 if (i % 2 == 0) else 2 for i in range(n_rows)], dtype=np.int64)
    inst_arr = np.array([1 if (i % 2 == 0) else 3 for i in range(n_rows)], dtype=np.int64)
    dec_ts = np.arange(
        1_600_000_000_000_000_000, 1_600_000_000_000_000_000 + n_rows, dtype=np.int64
    )
    store.append_session_arrays(
        features=np.zeros((n_rows, 4), dtype=np.float32),
        asset_uid=np.arange(100, 100 + n_rows, dtype=np.int64),
        market_id=mkt_arr,
        instrument_type=inst_arr,
        session_id=np.arange(1, 1 + n_rows, dtype=np.int64),
        decision_ts_ns=dec_ts,
        feature_presence_i8=np.ones((n_rows, 4), dtype=np.int8),
    )

    fm8_arg = None if filter_mode == "all" else (17 if filter_mode == "partial" else 52)
    _, local_rows, _, _ = store._build_sorted_row_index(fm8_code=fm8_arg)
    assert local_rows.dtype == np.int64

    runner_src = (
        REPO_ROOT / "src" / "mars_titan" / "v15" / "tier_b" / "tournament_rung123_runner.py"
    ).read_text(encoding="utf-8")
    assert "rows_nz.astype(np.int32" not in runner_src
    assert "np.arange(n_slab, dtype=np.int32)" not in runner_src


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    row=st.integers(min_value=1_048_576, max_value=4_000_000),
    dim=st.sampled_from([2048, 3072, 4096]),
)
def test_ce05_triton_kernels_promote_all_program_ids_to_tl_int64(row: int, dim: int) -> None:
    """Every `tl.program_id(...)` in both Triton kernel modules promotes to `tl.int64`."""
    # Symbolic 64-bit vs 32-bit overflow proof on generated `(row, dim)`
    base_i64 = int(np.int64(row) * np.int64(dim))
    assert base_i64 >= (1 << 31)

    for rel_path in (
        "src/mars_titan/models/mmarrs/blackwell_fp32_kernels_v2.py",
        "src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py",
    ):
        src_path = REPO_ROOT / rel_path
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        parent_map: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parent_map[child] = parent

        pid_calls = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "program_id"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "tl"
            ):
                pid_calls += 1
                parent = parent_map.get(node)
                call_parent = parent_map.get(parent) if parent is not None else None
                is_to_i64 = (
                    isinstance(parent, ast.Attribute)
                    and parent.attr == "to"
                    and isinstance(call_parent, ast.Call)
                    and len(call_parent.args) == 1
                    and isinstance(call_parent.args[0], ast.Attribute)
                    and call_parent.args[0].attr == "int64"
                )
                assert is_to_i64, f"Unpromoted tl.program_id at {rel_path}:{node.lineno}"
        assert pid_calls > 0


# ---------------------------------------------------------------------------
# CE-06: Process-Global `torch.inference_mode()` Cache-Poisoning Immunity
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    window=st.sampled_from([5, 7, 9]),
    num_slices=st.sampled_from([4, 8]),
    d_dim=st.sampled_from([4, 8]),
)
def test_ce06_inference_mode_never_poisons_global_v15_caches(
    window: int, num_slices: int, d_dim: int
) -> None:
    """Populating global V15 tensor caches under `inference_mode` never breaks `.backward()`."""
    enforce_strict_ieee_fp32_knobs()
    _SG_CONV_KERNEL_CACHE.clear()
    _SIGREG_FIXED_SLICE_CACHE.clear()
    _FM8_LUT_CACHE.clear()
    _CRPS_OMEGA_CACHE.clear()
    _FM8_PID_TENSOR_CACHE.clear()
    _FM8_SHARES_TENSOR_CACHE.clear()
    _DUMMY_I8_CACHE.clear()
    _DUMMY_I32_CACHE.clear()
    _DUMMY_F32_CACHE.clear()

    dev = torch.device("cpu")
    fm8 = torch.full((6,), 17, dtype=torch.int64)
    with torch.inference_mode():
        _ = _apply_causal_sg_bank_fp64(
            torch.randn(2, 16, dtype=torch.float64),
            torch.ones(2, 16, dtype=torch.bool),
            window=window,
            poly_order=2,
            exp_decay=0.95,
        )
        _ = sigreg_epps_pulley_loss_v2(
            torch.randn(6, d_dim, dtype=torch.float32),
            fm8_partition_ids=fm8,
            num_slices=num_slices,
            fresh_per_step=False,
        )
        omega_hit = _get_crps_omega_tables(dev, CANONICAL_QUANTILE_LEVELS)
        pid_hit = _get_cached_fm8_pid_tensor((17, 34), dev)
        shares_hit = _get_cached_fm8_shares_tensor((0.5, 0.5), dev)
        dum_i8 = _get_dummy_i8(dev)
        dum_i32 = _get_dummy_i32(dev)
        dum_f32 = _get_dummy_f32(dev)

    for tup in _SG_CONV_KERNEL_CACHE.values():
        assert all(not t.is_inference() for t in tup)
    for u_cached in _SIGREG_FIXED_SLICE_CACHE.values():
        assert not u_cached.is_inference()
    for lut_cached in _FM8_LUT_CACHE.values():
        assert not lut_cached.is_inference()
    assert all(not t.is_inference() for t in omega_hit if isinstance(t, torch.Tensor))
    assert not pid_hit.is_inference()
    assert not shares_hit.is_inference()
    assert not dum_i8.is_inference()
    assert not dum_i32.is_inference()
    assert not dum_f32.is_inference()

    class _DummySaveForBackwardProbe(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x_in: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(_get_dummy_i8(x_in.device), _get_dummy_f32(x_in.device))
            return x_in * 2.0

        @staticmethod
        def backward(ctx: Any, g_out: torch.Tensor) -> torch.Tensor:
            _m_i8, _d_f32 = ctx.saved_tensors
            return g_out * 2.0

    x_probe = torch.randn(3, dtype=torch.float32, requires_grad=True)
    _DummySaveForBackwardProbe.apply(x_probe).sum().backward()
    assert x_probe.grad is not None and bool(torch.isfinite(x_probe.grad).all().item())

    y_tr = torch.randn(2, 16, dtype=torch.float64, requires_grad=True)
    sg_out = _apply_causal_sg_bank_fp64(
        y_tr,
        torch.ones(2, 16, dtype=torch.bool),
        window=window,
        poly_order=2,
        exp_decay=0.95,
    )[0]
    sg_out.sum().backward()
    assert y_tr.grad is not None and bool(torch.isfinite(y_tr.grad).all().item())

    z_tr = torch.randn(6, d_dim, dtype=torch.float32, requires_grad=True)
    loss_sig = sigreg_epps_pulley_loss_v2(
        z_tr,
        fm8_partition_ids=fm8,
        num_slices=num_slices,
        fresh_per_step=False,
    )
    loss_sig.backward()
    assert z_tr.grad is not None and bool(torch.isfinite(z_tr.grad).all().item())


# ---------------------------------------------------------------------------
# CE-07: `state_dict()` / `load_state_dict()` Exact Trajectory Continuation
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    n_warmup_steps=st.integers(min_value=1, max_value=7),
    d_dim=st.sampled_from([4, 8]),
)
def test_ce07_checkpoint_roundtrip_preserves_mutable_step_buffers(
    n_warmup_steps: int, d_dim: int
) -> None:
    """`_sparse_schedule_step`, `_dropout_step`, and `_sigreg_step_i64` persist in `state_dict`."""
    enforce_strict_ieee_fp32_knobs()

    # 1) ObservedSlotEncoder._dropout_step
    enc_a = ObservedSlotEncoder(n_features=6, hidden_dim=d_dim, era_dropout_prob=0.5).train()
    enc_b = ObservedSlotEncoder(n_features=6, hidden_dim=d_dim, era_dropout_prob=0.5).train()
    vals = torch.randn(4, 6, dtype=torch.float32)
    tags = torch.ones((4, 6), dtype=torch.int8)
    for _ in range(n_warmup_steps):
        _ = enc_a(vals, tags)
    sd_enc = enc_a.state_dict()
    assert "_dropout_step" in sd_enc
    enc_b.load_state_dict(sd_enc, strict=True)
    assert torch.equal(enc_a(vals, tags), enc_b(vals, tags))
    # Legacy checkpoint missing `_dropout_step` loads cleanly under strict=True
    legacy_enc = {k: v for k, v in sd_enc.items() if k != "_dropout_step"}
    enc_b.load_state_dict(legacy_enc, strict=True)
    assert int(enc_b._dropout_step.item()) == 0

    # 2) DualSSABridge._sparse_schedule_step
    cfg_ssa = DualSSABridgeConfig(
        hidden_dim=d_dim,
        n_heads=2,
        n_kv_heads=1,
        t_block_size=2,
        t_top_k_blocks=1,
        t_window_size=2,
        t_dense_threshold=2,
        train_force_sparse_prob=0.4,
    )
    ssa_a = DualSSABridge(cfg_ssa).train()
    ssa_b = DualSSABridge(cfg_ssa).train()
    with torch.no_grad():
        for mod in ssa_a.w_out_modules():
            mod.weight.fill_(0.05)
    h_ssa = torch.randn(1, 6, 3, d_dim, dtype=torch.float32)
    uid = torch.tensor([[[10, 11, 12]] * 6], dtype=torch.int64)
    mkt = torch.ones((1, 6, 3), dtype=torch.int8)
    inst = torch.ones((1, 6, 3), dtype=torch.int8)
    for _ in range(n_warmup_steps):
        _ = ssa_a(h_ssa, asset_uid=uid, market_id=mkt, instrument_type=inst)
    sd_ssa = ssa_a.state_dict()
    assert "_sparse_schedule_step" in sd_ssa
    ssa_b.load_state_dict(sd_ssa, strict=True)
    out_a = ssa_a(h_ssa, asset_uid=uid, market_id=mkt, instrument_type=inst)
    out_b = ssa_b(h_ssa, asset_uid=uid, market_id=mkt, instrument_type=inst)
    assert torch.equal(out_a, out_b)
    legacy_ssa = {k: v for k, v in sd_ssa.items() if k != "_sparse_schedule_step"}
    ssa_b.load_state_dict(legacy_ssa, strict=True)
    assert int(ssa_b._sparse_schedule_step.item()) == 0

    # 3) PretrainWorldModelEngine._sigreg_step_i64 slice & live forward_zero_sync trajectory parity
    pwm_cfg = PretrainWorldModelConfig(
        family_id="F1",
        input_dim=6,
        hidden_dim=8,
        latent_dim=d_dim,
        mae_mask_ratio=0.0,
        use_sigreg_v2=True,
        sigreg_fresh_per_step=True,
        sigreg_num_slices=8,
    )
    pwm_a = PretrainWorldModelEngine(pwm_cfg).train()
    pwm_b = PretrainWorldModelEngine(pwm_cfg).train()
    pwm_batch = PretrainWorldModelBatch(
        context_features=torch.randn(4, 6, dtype=torch.float32),
        target_features=torch.randn(4, 6, dtype=torch.float32),
        fm8_partition_ids=torch.full((4,), 17, dtype=torch.int64),
        context_ts_ns=torch.full((4,), 1_650_000_000_000_000_000, dtype=torch.int64),
        target_ts_ns=torch.full((4,), 1_650_086_400_000_000_000, dtype=torch.int64),
        context_era_tags=torch.ones((4, 6), dtype=torch.int8),
        target_era_tags=torch.ones((4, 6), dtype=torch.int8),
    )
    for s_idx in range(n_warmup_steps):
        _ = pwm_a.forward_zero_sync(pwm_batch, step=s_idx, validate_knobs=False)
        with torch.no_grad():
            pwm_a._sigreg_step_i64.add_(1)
    assert int(pwm_a._sigreg_step_i64.item()) == n_warmup_steps
    slices_zero = _stateless_unit_gaussian_slices_f32(
        d_dim,
        8,
        seed_i64=pwm_cfg.seed,
        step_t=pwm_b._sigreg_step_i64,
        chunk_idx=0,
        device=torch.device("cpu"),
    )
    sd_pwm = pwm_a.state_dict()
    assert "_sigreg_step_i64" in sd_pwm
    pwm_b.load_state_dict(sd_pwm, strict=True)
    assert int(pwm_b._sigreg_step_i64.item()) == n_warmup_steps
    slices_a = _stateless_unit_gaussian_slices_f32(
        d_dim,
        8,
        seed_i64=pwm_cfg.seed,
        step_t=pwm_a._sigreg_step_i64,
        chunk_idx=0,
        device=torch.device("cpu"),
    )
    slices_b = _stateless_unit_gaussian_slices_f32(
        d_dim,
        8,
        seed_i64=pwm_cfg.seed,
        step_t=pwm_b._sigreg_step_i64,
        chunk_idx=0,
        device=torch.device("cpu"),
    )
    assert torch.equal(slices_a, slices_b)
    assert not torch.equal(slices_b, slices_zero)
    res_pwm_a = pwm_a.forward_zero_sync(pwm_batch, step=n_warmup_steps, validate_knobs=False)
    res_pwm_b = pwm_b.forward_zero_sync(pwm_batch, step=n_warmup_steps, validate_knobs=False)
    for ta, tb in zip(res_pwm_a, res_pwm_b, strict=True):
        assert torch.equal(ta, tb)
    legacy_pwm = {k: v for k, v in sd_pwm.items() if k != "_sigreg_step_i64"}
    pwm_b.load_state_dict(legacy_pwm, strict=True)
    assert int(pwm_b._sigreg_step_i64.item()) == 0


# ---------------------------------------------------------------------------
# CE-08 (core half): Cross-Seam `FM-8 = -1` PAD `NaN`/`Inf` Quarantine Parity
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    poison_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    d_dim=st.sampled_from([4, 8]),
)
def test_ce08_core_fm8_pad_nan_quarantine_parity(poison_val: float, d_dim: int) -> None:
    """`sigreg_epps_pulley_loss_v2`, `DualSSABridge`, and causal denoising quarantine PAD `NaN`s."""
    enforce_strict_ieee_fp32_knobs()

    # Canonical FM-8 partition vector from DatasetEraAdapter with PAD slot at index -1
    mkt_1d = torch.tensor([MarketId.US_EQ, MarketId.US_EQ, MarketId.US_EQ, 0], dtype=torch.int8)
    inst_1d = torch.tensor(
        [
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            0,
        ],
        dtype=torch.int8,
    )
    vm_1d = torch.tensor([True, True, True, False], dtype=torch.bool)
    fm8_1d = compute_fm8_partition_ids(mkt_1d, inst_1d, valid_mask=vm_1d)
    assert fm8_1d.tolist() == [17, 17, 17, -1]

    # 1) sigreg_epps_pulley_loss_v2: zero_sync=False matches zero_sync=True & zero-quarantines PAD
    z_clean = torch.randn(4, d_dim, dtype=torch.float32)
    z_clean[3] = 0.0
    z_clean_req = z_clean.clone().requires_grad_(True)
    loss_clean = sigreg_epps_pulley_loss_v2(
        z_clean_req, fm8_partition_ids=fm8_1d, num_slices=8, zero_sync=False
    )
    loss_clean.backward()

    z_poison = z_clean.clone()
    z_poison[3] = poison_val
    z_cpu = z_poison.clone().requires_grad_(True)
    z_gpu_mode = z_poison.clone().requires_grad_(True)
    loss_cpu = sigreg_epps_pulley_loss_v2(
        z_cpu, fm8_partition_ids=fm8_1d, num_slices=8, zero_sync=False
    )
    loss_zs = sigreg_epps_pulley_loss_v2(
        z_gpu_mode, fm8_partition_ids=fm8_1d, num_slices=8, zero_sync=True
    )
    assert torch.isfinite(loss_cpu) and torch.equal(loss_cpu, loss_zs)
    assert torch.equal(loss_cpu, loss_clean.detach())
    loss_cpu.backward()
    assert z_cpu.grad is not None and bool(torch.isfinite(z_cpu.grad).all().item())
    assert float(z_cpu.grad[3].abs().max().item()) == 0.0
    assert z_clean_req.grad is not None
    assert torch.equal(z_cpu.grad[:3], z_clean_req.grad[:3])

    # Active-row NaN still fails closed when zero_sync=False
    z_bad_active = z_clean.clone()
    z_bad_active[0, 0] = poison_val
    with pytest.raises(ValueError, match="Non-finite values"):
        sigreg_epps_pulley_loss_v2(
            z_bad_active, fm8_partition_ids=fm8_1d, num_slices=8, zero_sync=False
        )

    # 2) DualSSABridge: check_finite=True & check_finite=False both quarantine PAD NaN/Inf to 0.0
    ssa = DualSSABridge(DualSSABridgeConfig(hidden_dim=d_dim, n_heads=2, n_kv_heads=1))
    uid_ssa = torch.tensor([[[101, 102, 103, -1], [101, 102, 103, -1]]], dtype=torch.int64)
    mkt_ssa = mkt_1d.view(1, 1, 4).expand(1, 2, 4)
    inst_ssa = inst_1d.view(1, 1, 4).expand(1, 2, 4)
    vm_ssa = vm_1d.view(1, 1, 4).expand(1, 2, 4)

    h_clean_base = torch.randn(1, 2, 4, d_dim, dtype=torch.float32)
    h_clean_base[:, :, 3, :] = 0.0
    h_clean_req = h_clean_base.clone().requires_grad_(True)
    out_clean_ssa = ssa(
        h_clean_req,
        asset_uid=uid_ssa,
        market_id=mkt_ssa,
        instrument_type=inst_ssa,
        valid_mask=vm_ssa,
        check_finite=True,
    )
    out_clean_ssa.sum().backward()

    h_pad_poison = h_clean_base.clone()
    h_pad_poison[:, :, 3, :] = poison_val
    h_cf_true = h_pad_poison.clone().requires_grad_(True)
    out_cf_true = ssa(
        h_cf_true,
        asset_uid=uid_ssa,
        market_id=mkt_ssa,
        instrument_type=inst_ssa,
        valid_mask=vm_ssa,
        check_finite=True,
    )
    out_cf_true.sum().backward()
    assert bool(torch.isfinite(out_cf_true).all().item())
    assert float(out_cf_true[:, :, 3, :].abs().max().item()) == 0.0
    assert torch.equal(out_cf_true[:, :, :3, :], out_clean_ssa.detach()[:, :, :3, :])
    assert h_cf_true.grad is not None and bool(torch.isfinite(h_cf_true.grad).all().item())
    assert float(h_cf_true.grad[:, :, 3, :].abs().max().item()) == 0.0

    # Active-row NaN in DualSSABridge with check_finite=True still fails closed
    h_act_poison = h_clean_base.clone()
    h_act_poison[0, 0, 0, 0] = poison_val
    with pytest.raises(ValueError, match="NON-FINITE hidden tensor"):
        ssa(
            h_act_poison,
            asset_uid=uid_ssa,
            market_id=mkt_ssa,
            instrument_type=inst_ssa,
            valid_mask=vm_ssa,
            check_finite=True,
        )

    # 3) causal_denoising_innovations_v2: accepts FM-8 = -1 PAD & rejects illegal Chimera codes
    fm8_np = fm8_1d.numpy()
    validated_fm8 = _validate_fm8_partitions_1d(fm8_np, 4)
    assert validated_fm8.tolist() == [17, 17, 17, -1]
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        _validate_fm8_partitions_1d([17, 19, -1, 17], 4)

    rng = np.random.default_rng(17)
    sig_3 = rng.normal(0.0, 0.02, size=(12, 3)).astype(np.float64)
    sig_4 = np.concatenate([sig_3, np.full((12, 1), poison_val, dtype=np.float64)], axis=1)
    rmt_3 = causal_rmt_rie_cross_sectional_denoise_fp64(sig_3, [17, 17, 17], min_periods=4)
    rmt_4 = causal_rmt_rie_cross_sectional_denoise_fp64(sig_4, fm8_np, min_periods=4)
    assert np.array_equal(rmt_4.denoised_signal[:, :3], rmt_3.denoised_signal)
    assert np.all(rmt_4.denoised_signal[:, 3] == 0.0)
    assert -1 not in rmt_4.last_corr_denoised_by_partition

    close_4 = np.concatenate(
        [np.exp(np.cumsum(sig_3, axis=0)) * 100.0, np.full((12, 1), poison_val, dtype=np.float64)],
        axis=1,
    )
    inv_4 = causal_inverse_noise_weights_fp64(close_4, fm8_np, window=4)
    assert np.all(inv_4.weights[:, 3] == 0.0)

    js_3 = causal_james_stein_shrinkage_fp64(sig_3, np.full((12, 3), 1e-4), [17, 17, 17])
    js_4 = causal_james_stein_shrinkage_fp64(
        sig_4,
        np.concatenate([np.full((12, 3), 1e-4), np.full((12, 1), poison_val)], axis=1),
        fm8_np,
    )
    assert np.array_equal(js_4.shrunk_values[:, :3], js_3.shrunk_values)
    assert np.all(js_4.shrunk_values[:, 3] == 0.0)

    streams_4 = np.stack([sig_4, sig_4 * 1.01, sig_4 * 0.99], axis=-1)
    cons_4 = causal_cross_modal_consensus_denoise_fp64(streams_4, fm8_np, window=4)
    assert np.all(cons_4.consensus_signal[:, 3] == 0.0)

    pipe = V15CausalDenoisingPipeline(
        V15CausalDenoisingConfig(family_id="F1", bridge_mode="single_zero_residual")
    )
    sig_t = torch.from_numpy(sig_4.astype(np.float32)).requires_grad_(True)
    out_pipe = pipe(sig_t, fm8_1d)
    assert bool(torch.isfinite(out_pipe.denoised_fp32).all().item())
    assert float(out_pipe.denoised_fp32[:, 3].abs().max().item()) == 0.0
    out_pipe.denoised_fp32.sum().backward()
    assert sig_t.grad is not None and bool(torch.isfinite(sig_t.grad).all().item())
    assert float(sig_t.grad[:, 3].abs().max().item()) == 0.0

    # Public FP64 entry point denoise_numpy_fp64 MUST also zero-quarantine PAD (finite 9.0 & NaN)
    sig_fin_pad = np.concatenate([sig_3, np.full((12, 1), 9.0, dtype=np.float64)], axis=1)
    for arr_in in (sig_4, sig_fin_pad):
        np_on = pipe.denoise_numpy_fp64(arr_in, fm8_np)
        assert np.all(np.isfinite(np_on.denoised_fp64))
        assert np.all(np_on.denoised_fp64[:, 3] == 0.0)
        assert np.all(np_on.loss_weights_fp64[:, 3] == 0.0)
        assert np.all(np_on.residual_noise_fp64[:, 3] == 0.0)

    pipe_off = V15CausalDenoisingPipeline(V15CausalDenoisingConfig(family_id="F1", enabled=False))
    np_off = pipe_off.denoise_numpy_fp64(sig_fin_pad, fm8_np)
    assert np.array_equal(np_off.denoised_fp64[:, :3], sig_3)
    assert np.all(np_off.denoised_fp64[:, 3] == 0.0)
    assert np.all(np_off.loss_weights_fp64[:, 3] == 0.0)
    assert np.all(np_off.residual_noise_fp64[:, 3] == 0.0)


# ---------------------------------------------------------------------------
# CE-11 (core half): `B = 0` Empty-Batch Safety & Live Autograd Connectivity
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    family_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    d_dim=st.sampled_from([1, 2, 3, 8]),
)
def test_ce11_core_empty_batch_b0_preserves_shape_and_autograd(family_id: str, d_dim: int) -> None:
    """`DualSSABridge` and `V15Wave3ArchitectureSuite` handle `B = 0` with live autograd graphs."""
    enforce_strict_ieee_fp32_knobs()

    ssa = DualSSABridge(DualSSABridgeConfig(hidden_dim=d_dim, n_heads=2, n_kv_heads=1))
    h_empty_4d = torch.empty((0, 3, 2, d_dim), dtype=torch.float32, requires_grad=True)
    out_ssa = ssa(
        h_empty_4d,
        asset_uid=torch.empty((0, 3, 2), dtype=torch.int64),
        market_id=torch.empty((0, 3, 2), dtype=torch.int8),
        instrument_type=torch.empty((0, 3, 2), dtype=torch.int8),
    )
    assert out_ssa.shape == (0, 3, 2, d_dim)
    assert out_ssa.requires_grad
    out_ssa.sum().backward()
    assert h_empty_4d.grad is not None and h_empty_4d.grad.shape == (0, 3, 2, d_dim)

    w3 = V15Wave3ArchitectureSuite(
        family_id, d_model=d_dim, allow_odd_f2=True, use_triton_kernels=False
    )
    h_empty_2d = torch.empty((0, d_dim), dtype=torch.float32, requires_grad=True)
    out_w3 = w3(h_empty_2d, fm8_partition_ids=torch.empty((0,), dtype=torch.int64))
    assert out_w3.shape == (0, d_dim)
    assert out_w3.requires_grad
    out_w3.sum().backward()
    assert h_empty_2d.grad is not None and h_empty_2d.grad.shape == (0, d_dim)


# ---------------------------------------------------------------------------
# CE-12 & CE-13: Zero `-W error` Warnings & Arbitrary `D >= 1` (Prime & `1..3`)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=25)
@given(
    family_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    d_dim=st.sampled_from([1, 2, 3, 4, 17]),
    ndim=st.sampled_from([2, 3, 4]),
)
def test_ce12_ce13_arbitrary_width_and_zero_warnings_across_5_families(
    family_id: str, d_dim: int, ndim: int
) -> None:
    """`build_reference_backbone`, wrapper, SSA, and coupling support `D in {1, 2, 3, 4, 17}`."""
    enforce_strict_ieee_fp32_knobs()
    assert_strict_ieee_fp32_knobs()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bb = build_reference_backbone(family_id, feature_dim=6, hidden_dim=d_dim, seed=19)
        shape = (3, 6) if ndim == 2 else ((4, 3, 6) if ndim == 3 else (2, 4, 3, 6))
        x = torch.randn(shape, dtype=torch.float32, requires_grad=True)
        out_bb = bb(x)["final_hidden"]
        assert out_bb.shape == (*shape[:-1], d_dim)
        out_bb.sum().backward()
        assert x.grad is not None and bool(torch.isfinite(x.grad).all().item())

        # V15AdapterWrapperConfig + V15FamilyAdapterWrapper at D in {1, 2, 3, 4, 17}
        w_cfg = V15AdapterWrapperConfig(
            family_id=family_id,
            dataset_era=DatasetEra.DATASET_2000,
            hidden_dim=d_dim,
            adapter_init_seed=29,
        )
        wrapper = V15FamilyAdapterWrapper(bb, w_cfg)
        assert wrapper.hidden_dim == d_dim
        if ndim == 2:
            x_w = torch.randn((3, 6), dtype=torch.float32, requires_grad=True)
            out_w = wrapper(
                x_w,
                asset_uid=torch.tensor([10, 11, 12], dtype=torch.int64),
                market_id=torch.ones((3,), dtype=torch.int8),
                instrument_type=torch.ones((3,), dtype=torch.int8),
                decision_ts_ns=torch.full((1,), 1_650_000_000_000_000_000, dtype=torch.int64),
            )
            assert torch.equal(out_w["v15_hidden"], out_w["v15_base_hidden"])
            out_w["v15_horizon"].quantiles_log.sum().backward()
            assert x_w.grad is not None and bool(torch.isfinite(x_w.grad).all().item())

        # V15IntraFamilyCoupling without manual n_attn_heads override (prime D=17 & D=1..3)
        ifc_cfg = V15DeepCouplingConfig(family_id=family_id, hidden_dim=d_dim)
        assert d_dim % ifc_cfg.n_attn_heads == 0
        ifc = V15IntraFamilyCoupling(ifc_cfg)
        h_ifc = torch.randn(3, d_dim, dtype=torch.float32, requires_grad=True)
        pair_mask = torch.eye(3, dtype=torch.bool)
        g_msg = torch.randn(3, d_dim, dtype=torch.float32)
        h_gn = ifc.apply_graph_narrative_attention_coupling(
            h_ifc,
            graph_messages=g_msg,
            pair_attention_mask=pair_mask,
            fm8_partition_id=torch.full((3,), 17, dtype=torch.int64),
        )
        # Step-0 Single-Zero residual identity (`0.000e+00`)
        if "graph_narrative_attn" in ifc.family_spec.enabled_hooks:
            assert torch.equal(h_gn, h_ifc)
        h_gn.sum().backward()
        assert h_ifc.grad is not None and bool(torch.isfinite(h_ifc.grad).all().item())


# ---------------------------------------------------------------------------
# CE-15: `0` Bare `ast.Assert` Statements Across All Modified Production Files
# ---------------------------------------------------------------------------


def test_ce15_zero_bare_ast_asserts_across_assigned_production_files() -> None:
    """Every modified production module/script contains `0` bare `ast.Assert` nodes."""
    offenders: dict[str, list[int]] = {}
    for rel_path in ASSIGNED_PRODUCTION_FILES:
        full_path = REPO_ROOT / rel_path
        tree = ast.parse(full_path.read_text(encoding="utf-8"), filename=str(full_path))
        lines = sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert))
        if lines:
            offenders[rel_path] = lines
    assert not offenders, f"Bare ast.Assert statements found: {offenders}"

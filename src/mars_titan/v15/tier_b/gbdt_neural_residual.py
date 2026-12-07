"""V15 Tier B Mejora A — Purged Out-of-Fold Tabular GBDT + Differentiable Oblivious Tree Branch.

Clean-room standalone Tier B tabular residual primitives designed for opt-in intra-architecture
coupling inside the five canonical families (``F1``–``F5`` and their internal variations),
eliminating neural tabular noise hallucination in low-SNR financial panels (Grinsztajn, Oyallon,
& Varoquaux, NeurIPS 2022) while letting deep sequential/graph/memory backbones learn pure
residual alpha:

1. ``PurgedGBDTResidualTeacher``:
   - Strictly chronological prefix-invariant walk-forward out-of-fold tabular GBDT anchor per
     ``(market_id, instrument_type)`` partition (``0.000e+00`` FM-8 cross-market pooling and
     stable ``BLAKE2b`` partition-keyed deterministic seeds).
   - Fail-closed purging & embargo: rejects ``purge_gap_sessions <= 0``,
     ``purge_gap_sessions < max_horizon_sessions``, ``embargo_sessions < 5``, foreign enums,
     ``uint64`` wrap-around, lookahead publication clocks (``public_avail_ts_ns > decision_ts_ns``),
     immature training labels (``matured_at_ts_ns >= val_start_ts_ns``), and ``MODE_A_PRE2024``
     seal violations (``>= 2024-01-01T00:00:00Z``), while supporting certified negative pre-1970
     century timestamps (``1926-01-01Z .. HOY``).
   - Strictly causal inner calibration: splits raw training rows BEFORE scaling and fits an
     isolated inner ``PurgedScalerV15`` strictly on pre-calibration purged training rows so the
     inner calibration holdout NEVER leaks into inner feature statistics.
   - Persists per-model ``as_of_min_decision_ts_ns`` boundaries: ``predict()`` fails closed on any
     query earlier than the model's as-of boundary unless ``allow_historical_fold_routing=True``
     routes each historical query to an eligible strictly prior fold model.
   - Supports ``lightgbm`` (when installed), ``HistGradientBoostingRegressor`` (``hgb``),
     ``GradientBoostingRegressor`` (``gbr``), and ``Ridge`` fallback cleanly, emitting BOTH
     causally calibrated predictions AND deterministic signed-hash leaf-index structural
     embeddings (``0.000e+00`` future-mutation & prefix-extension invariance!).

2. ``DifferentiableObliviousTreeBranch`` & ``TabularNeuralResidualModel``:
   - Pure PyTorch strict IEEE FP32/FP64 differentiable Neural Oblivious Decision Ensembles
     (Popov, Morozov, & Babenko, ICLR 2020) with exact closed-form FP64-stabilized
     ``1.5-entmax`` sparse feature selection & soft splits (Peters, Niculae, & Martins,
     ACL 2019; cotangent-rescaled overflow-free analytical VJP verified via
     ``torch.autograd.gradcheck``!).
   - Branchless scale-safe ``fp64_safe_rmsnorm`` preserving exact analytical gradients at ``x=0``
     (``1 / sqrt(eps)``) and exact representable sub-scale outputs at ``|x| ~ 1e-200`` through
     ``1e308``.
   - Additive-first guarantees: ``enabled=False => 0.000e+00`` bit-exact identity, isolated
     init RNG via ``torch.random.fork_rng`` (never touching global CPU/CUDA RNG), Single-Zero
     ``w_out = 0`` residual projection, and parallel non-stacked scalar readouts in
     ``TabularNeuralResidualModel`` (exact ``0.000e+00`` step-0 anchor identity AND live step-0
     gate / step-1 internal tree task-loss gradients with zero FM-5 double-zero deadlock!).
"""

from __future__ import annotations

import array
import bisect
import hashlib
import math
import struct
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import Tensor, nn

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MIN,
    DataMode,
    InstrumentType,
    MarketId,
)
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64
from mars_titan.v15.stats.purged_scaler_v15 import (
    CERT_MIN_EMBARGO_SESSIONS,
    PurgedScalerV15,
    ScalerCertificationReceipt,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    EARLIEST_PRE_1926_TS_NS,
    MAX_VALID_TS_NS,
    PADDING_TS_NS,
    _downgrade_scaler_cert_ineligible,
    _exchange_session_open_close_ns,
    _is_valid_non_sentinel_ts_scalar,
    _resolve_partition_fold_calendar_map,
    _valid_non_sentinel_ts_mask,
    apply_consistent_robust_stats_to_prescaled_scaler,
    as_checked_int64_1d,
    as_checked_tristate_i8,
    build_fm8_cross_sectional_partitions,
    coerce_data_mode,
    coerce_instrument_type,
    coerce_market_id,
    enforce_mode_a_timestamps,
    resolve_exchange_session_ordinals,
    validate_partition_exchange_sessions,
    validate_partition_fold_boundaries,
)

__all__ = [
    "MIN_GBDT_EMBARGO_SESSIONS",
    "DifferentiableObliviousTreeBranch",
    "FoldPurgeReceipt",
    "ObliviousTreeAux",
    "ObliviousTreeBranchConfig",
    "PurgedGBDTOOFResult",
    "PurgedGBDTResidualTeacher",
    "PurgedGBDTTeacherConfig",
    "TabularNeuralResidualModel",
    "entmax15",
    "fp64_safe_rmsnorm",
    "grande_scaled_softsign",
    "hash_leaf_indices_to_embedding",
    "realmlp_smooth_clip",
    "traverse_hgb_leaf_indices",
]

MIN_GBDT_EMBARGO_SESSIONS: int = CERT_MIN_EMBARGO_SESSIONS  # 5 sessions minimum
_TEACHER_DYADIC_PRESCALE_TRIGGER: float = 1e120
_MIN_TEMP_OR_SCALE: float = 1e-6
_MAX_TEMP_OR_SCALE: float = 1e6


# ---------------------------------------------------------------------------
# Backend Resolution, Deterministic Seeding & Leaf-Index Structural Embedding
# ---------------------------------------------------------------------------


def _lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


def _resolve_backend(backend: str) -> Literal["lightgbm", "hgb", "gbr", "ridge"]:
    raw = str(backend).strip().lower()
    if raw == "auto":
        return "lightgbm" if _lightgbm_available() else "hgb"
    if raw == "lightgbm":
        if not _lightgbm_available():
            raise ImportError(
                "Requested backend='lightgbm' is not installed in this Python environment; "
                "use backend='auto', 'hgb', 'gbr', or 'ridge'"
            )
        return "lightgbm"
    if raw in ("hgb", "gbr", "ridge"):
        return raw  # type: ignore[return-value]
    raise ValueError(
        f"Unsupported GBDT backend {backend!r}; expected 'auto', 'lightgbm', 'hgb', 'gbr', 'ridge'"
    )


def _encode_signed_int(value: int) -> bytes:
    """Length-prefixed little-endian two's-complement encoding of an ARBITRARY Python int."""
    iv = int(value)
    nbytes = max(1, (iv.bit_length() + 8) // 8)
    return struct.pack("<I", nbytes) + iv.to_bytes(nbytes, "little", signed=True)


def _derive_deterministic_seed(
    base_seed: int,
    mkt: MarketId,
    inst: InstrumentType,
    role: str,
    fold_id: int,
) -> int:
    """Derive partition- and fold-stable uint31 seed via BLAKE2b (ZERO ``p_idx`` coupling!).

    New P2-B1-1 (Pass 2A): every integer component is length-prefix encoded so arbitrary
    Python ints (e.g. ``2**63``, ``-5``, ``2**200``) never fail a fixed-width ``struct.pack``.
    """
    payload = b"".join(
        _encode_signed_int(v) for v in (base_seed, int(mkt), int(inst), int(fold_id))
    ) + role.encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int(struct.unpack("<Q", digest)[0] & 0x7FFFFFFF)


def _compute_dyadic_prescale(
    x_retained: np.ndarray, active_cells: np.ndarray | None = None
) -> np.ndarray:
    """Exact power-of-2 channel prescales computed strictly on retained ACTIVE training cells."""
    n_feat = x_retained.shape[1]
    prescale = np.ones(n_feat, dtype=np.float64)
    if x_retained.shape[0] == 0:
        return prescale
    for c in range(n_feat):
        col = x_retained[:, c] if active_cells is None else x_retained[active_cells[:, c], c]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        max_abs = float(np.max(np.abs(col)))
        if max_abs > _TEACHER_DYADIC_PRESCALE_TRIGGER:
            exp_shift = int(math.floor(math.log2(max_abs))) - 100
            prescale[c] = math.ldexp(1.0, max(exp_shift, 0))
    return prescale


def traverse_hgb_leaf_indices(model: HistGradientBoostingRegressor, x: np.ndarray) -> np.ndarray:
    """Traverse fitted ``HistGradientBoostingRegressor`` trees returning ``[N, T]`` leaf IDs."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, F], got shape {arr.shape}")
    n_rows = arr.shape[0]
    predictors = model._predictors
    n_trees = len(predictors)
    if n_trees == 0:
        return np.zeros((n_rows, 1), dtype=np.int64)
    if n_rows == 0:
        return np.zeros((0, n_trees), dtype=np.int64)

    x_binned = model._bin_mapper.transform(arr)
    missing_bin_idx = int(model._bin_mapper.missing_values_bin_idx_)
    leaf_ids = np.zeros((n_rows, n_trees), dtype=np.int64)

    for t_idx, iter_preds in enumerate(predictors):
        nodes = iter_preds[0].nodes
        cur = np.zeros(n_rows, dtype=np.int64)
        while True:
            is_leaf = nodes["is_leaf"][cur].astype(np.bool_)
            if bool(np.all(is_leaf)):
                break
            active = np.flatnonzero(~is_leaf)
            act_nodes = cur[active]
            f_idx = nodes["feature_idx"][act_nodes]
            b_thresh = nodes["bin_threshold"][act_nodes]
            miss_left = nodes["missing_go_to_left"][act_nodes].astype(np.bool_)
            vals = x_binned[active, f_idx]
            is_missing = vals == missing_bin_idx
            go_left = np.where(is_missing, miss_left, vals <= b_thresh)
            cur[active] = np.where(go_left, nodes["left"][act_nodes], nodes["right"][act_nodes])
        leaf_ids[:, t_idx] = cur
    return leaf_ids


def _is_non_buffer_int_container_gbdt(obj: Any) -> bool:
    return isinstance(obj, (Sequence, deque)) and not isinstance(
        obj, (str, bytes, bytearray, memoryview, range, array.array)
    )


def _check_signed_int_seq_elems_gbdt(obj: Any, name: str, _seen: set[int] | None = None) -> None:
    """Recursively reject bool, timedelta/datetime, unsigned, float, and overflowing int elems."""
    if _is_non_buffer_int_container_gbdt(obj):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic self-referential sequence")
        seen.add(oid)
        try:
            for item in obj:
                if _is_non_buffer_int_container_gbdt(item):
                    _check_signed_int_seq_elems_gbdt(item, name, seen)
                elif isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64)):
                    raise TypeError(
                        f"{name} cannot contain {type(item).__name__} element ({item!r})"
                    )
                elif isinstance(item, np.unsignedinteger):
                    raise TypeError(
                        f"{name} must have signed integer dtype (unsigned {type(item).__name__} "
                        "rejected to prevent silent uint64 -> int64 wraparound)"
                    )
                elif isinstance(item, (int, np.signedinteger)):
                    iv = int(item)
                    if iv < -(1 << 63) or iv >= (1 << 63):
                        raise OverflowError(f"{name} element {iv} exceeds signed int64 bounds")
                else:
                    raise TypeError(
                        f"{name} must contain signed integers (not {type(item).__name__}), "
                        f"got {item!r}"
                    )
        finally:
            seen.remove(oid)


def hash_leaf_indices_to_embedding(
    leaf_ids: np.ndarray,
    embed_dim: int,
) -> np.ndarray:
    """Map integer ``[N, T]`` leaf/bin indices to deterministic signed-hash FP64 embeddings.

    Uses ``BLAKE2b(digest_size=8)`` over ``(tree_idx, leaf_id)`` (process-invariant, zero
    cross-row leakage, zero test vocabulary leakage) normalized by ``1 / sqrt(T)``.
    """
    if (
        isinstance(embed_dim, (bool, np.bool_, Enum))
        or not isinstance(embed_dim, int)
        or embed_dim < 4
    ):
        raise ValueError(f"embed_dim must be int >= 4, got {embed_dim!r}")
    if isinstance(leaf_ids, np.ma.MaskedArray):
        raise TypeError("leaf_ids cannot be a numpy MaskedArray (silent mask stripping forbidden)")
    if not isinstance(leaf_ids, np.ndarray):
        _check_signed_int_seq_elems_gbdt(leaf_ids, "leaf_ids")
    lids = np.asarray(leaf_ids)
    if lids.dtype == np.bool_ or lids.dtype.kind in ("m", "M"):
        raise TypeError(f"leaf_ids must have signed integer dtype, got {lids.dtype}")
    if np.issubdtype(lids.dtype, np.unsignedinteger):
        raise TypeError(
            f"leaf_ids must have signed integer dtype (unsigned {lids.dtype} rejected to "
            "prevent silent uint64 -> int64 wraparound)"
        )
    if lids.dtype.kind != "i":
        raise TypeError(f"leaf_ids must have integer dtype, got {lids.dtype}")
    lids = lids.astype(np.int64, copy=False)
    if lids.ndim != 2:
        raise ValueError(f"leaf_ids must be 2D [N, T], got shape {lids.shape}")
    n_rows, n_trees = lids.shape
    if n_rows == 0 or n_trees == 0:
        return np.zeros((n_rows, embed_dim), dtype=np.float64)

    scale = 1.0 / math.sqrt(float(n_trees))
    out = np.zeros((n_rows, embed_dim), dtype=np.float64)
    cache: dict[tuple[int, int], tuple[int, float]] = {}

    for t_idx in range(n_trees):
        col = lids[:, t_idx]
        uniq_leaves = np.unique(col)
        for lv in uniq_leaves.tolist():
            key = (t_idx, int(lv))
            if key not in cache:
                digest = hashlib.blake2b(
                    struct.pack("<qq", t_idx, int(lv)),
                    digest_size=8,
                ).digest()
                h_u64 = struct.unpack("<Q", digest)[0]
                slot = int(h_u64 % embed_dim)
                sign = 1.0 if ((h_u64 >> 63) == 0) else -1.0
                cache[key] = (slot, sign * scale)
        for lv in uniq_leaves.tolist():
            slot, signed_w = cache[(t_idx, int(lv))]
            out[col == lv, slot] += signed_w
    return out


@dataclass(frozen=True)
class _FittedPartitionModel:
    """Single-partition fitted tabular regressor + causal scaler + affine calibrator + as-of."""

    backend: Literal["lightgbm", "hgb", "gbr", "ridge"]
    scaler: PurgedScalerV15
    prescale: np.ndarray
    estimator: Any
    cal_slope: float
    cal_intercept: float
    ridge_bin_edges: list[np.ndarray] | None
    leaf_embedding_dim: int
    as_of_min_decision_ts_ns: int
    max_info_ts_ns: int
    fold_idx: int | None = None
    inner_cal_scaler: PurgedScalerV15 | None = None
    inner_cal_estimator: Any = None
    inner_cal_prescale: np.ndarray | None = None

    def predict_and_embed(
        self, x_raw: np.ndarray, cell_presence_i8: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        x_in = np.asarray(x_raw, dtype=np.float64)
        if cell_presence_i8 is not None:
            x_in = np.where(cell_presence_i8 >= 0, x_in, 0.0)
        x_sc = self.scaler.transform(x_in / self.prescale[None, :], presence_i8=cell_presence_i8)
        raw_pred = np.asarray(self.estimator.predict(x_sc), dtype=np.float64).reshape(-1)
        cal_pred = self.cal_slope * raw_pred + self.cal_intercept

        if self.backend == "lightgbm":
            lids = np.asarray(self.estimator.predict(x_sc, pred_leaf=True), dtype=np.int64)
            if lids.ndim == 1:
                lids = lids[:, None]
        elif self.backend == "hgb":
            lids = traverse_hgb_leaf_indices(self.estimator, x_sc)
        elif self.backend == "gbr":
            lids = np.asarray(self.estimator.apply(x_sc), dtype=np.int64)
            if lids.ndim == 3:
                lids = lids[:, :, 0]
        else:
            if self.ridge_bin_edges is None:
                raise RuntimeError("ridge_bin_edges unexpectedly None")
            n_rows, n_feat = x_sc.shape
            lids = np.zeros((n_rows, n_feat), dtype=np.int64)
            for c in range(n_feat):
                lids[:, c] = np.searchsorted(self.ridge_bin_edges[c], x_sc[:, c], side="right")

        leaf_emb = hash_leaf_indices_to_embedding(lids, self.leaf_embedding_dim)
        return cal_pred, leaf_emb


# ---------------------------------------------------------------------------
# Purged Out-of-Fold Tabular GBDT Residual Teacher (Mejora A — Part 1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PurgedGBDTTeacherConfig:
    """Configuration for ``PurgedGBDTResidualTeacher`` enforcing strict purging & FM-8."""

    backend: Literal["auto", "lightgbm", "hgb", "gbr", "ridge"] = "auto"
    max_horizon_sessions: int = 5
    purge_gap_sessions: int = 5
    embargo_sessions: int = 5
    val_block_sessions: int = 10
    val_fold_boundaries: tuple[int, ...] | None = None
    min_train_sessions: int = 20
    n_estimators: int = 40
    max_depth: int = 4
    learning_rate: float = 0.05
    l2_regularization: float = 1.0
    leaf_embedding_dim: int = 16
    calibrate_oof: bool = True
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    require_cert_clocks: bool = True
    scale_min: float = 0.05
    clip_limit: float = 8.0
    min_active_samples: int = 16
    seed: int = 42

    def __post_init__(self) -> None:
        for _bname in ("calibrate_oof", "require_cert_clocks"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"PurgedGBDTTeacherConfig.{_bname} must be strict bool, "
                    f"got {type(_bval).__name__}"
                )
        mode = coerce_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        _resolve_backend(self.backend)
        if (
            isinstance(self.max_horizon_sessions, (bool, Enum))
            or not isinstance(self.max_horizon_sessions, int)
            or self.max_horizon_sessions < 1
        ):
            raise ValueError(
                f"max_horizon_sessions must be int >= 1, got {self.max_horizon_sessions!r}"
            )
        if (
            isinstance(self.purge_gap_sessions, (bool, Enum))
            or not isinstance(self.purge_gap_sessions, int)
            or self.purge_gap_sessions <= 0
        ):
            raise ValueError(
                f"purge_gap_sessions must be > 0 (zero-purge forbidden), "
                f"got {self.purge_gap_sessions!r}"
            )
        if self.purge_gap_sessions < self.max_horizon_sessions:
            raise ValueError(
                f"purge_gap_sessions ({self.purge_gap_sessions}) < max_horizon_sessions "
                f"({self.max_horizon_sessions}): horizon overlap leakage rejected!"
            )
        if (
            isinstance(self.embargo_sessions, (bool, Enum))
            or not isinstance(self.embargo_sessions, int)
            or self.embargo_sessions < MIN_GBDT_EMBARGO_SESSIONS
        ):
            raise ValueError(
                f"embargo_sessions must be >= {MIN_GBDT_EMBARGO_SESSIONS}, "
                f"got {self.embargo_sessions!r}"
            )
        if (
            isinstance(self.val_block_sessions, (bool, Enum))
            or not isinstance(self.val_block_sessions, int)
            or self.val_block_sessions < 1
        ):
            raise ValueError(
                f"val_block_sessions must be int >= 1, got {self.val_block_sessions!r}"
            )
        if self.val_fold_boundaries is not None:
            if len(self.val_fold_boundaries) == 0:
                raise ValueError("val_fold_boundaries must be non-empty when provided")
            cleaned: list[int] = []
            for b in self.val_fold_boundaries:
                if isinstance(b, (bool, Enum)) or not isinstance(b, int):
                    raise TypeError(f"val_fold_boundaries must contain exact ints, got {b!r}")
                if cleaned and b <= cleaned[-1]:
                    raise ValueError("val_fold_boundaries must be strictly increasing session IDs")
                cleaned.append(int(b))
            object.__setattr__(self, "val_fold_boundaries", tuple(cleaned))
        if (
            isinstance(self.min_train_sessions, (bool, Enum))
            or not isinstance(self.min_train_sessions, int)
            or self.min_train_sessions < 4
        ):
            raise ValueError(
                f"min_train_sessions must be int >= 4, got {self.min_train_sessions!r}"
            )
        if (
            isinstance(self.n_estimators, (bool, Enum))
            or not isinstance(self.n_estimators, int)
            or self.n_estimators < 1
            or isinstance(self.max_depth, (bool, Enum))
            or not isinstance(self.max_depth, int)
            or self.max_depth < 1
        ):
            raise ValueError("n_estimators and max_depth must be int >= 1")
        if self.learning_rate <= 0.0 or not math.isfinite(self.learning_rate):
            raise ValueError(f"learning_rate must be positive finite, got {self.learning_rate}")
        if self.l2_regularization < 0.0 or not math.isfinite(self.l2_regularization):
            raise ValueError(
                f"l2_regularization must be non-negative finite, got {self.l2_regularization}"
            )
        if (
            isinstance(self.leaf_embedding_dim, (bool, Enum))
            or not isinstance(self.leaf_embedding_dim, int)
            or self.leaf_embedding_dim < 4
        ):
            raise ValueError(f"leaf_embedding_dim must be int >= 4, got {self.leaf_embedding_dim}")
        if isinstance(self.seed, (bool, Enum)) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be exact int, got {self.seed!r}")


@dataclass(frozen=True)
class FoldPurgeReceipt:
    """Auditable fold-level causal purging & certification receipt."""

    market_id: MarketId
    instrument_type: InstrumentType
    fold_idx: int
    n_train_rows: int
    n_val_rows: int
    max_train_session: int
    val_start_session: int
    val_end_session: int
    session_gap: int
    max_train_matured_ts_ns: int | None
    val_start_ts_ns: int
    max_train_public_avail_ts_ns: int | None
    train_cutoff_ts_ns: int
    cal_slope: float
    cal_intercept: float
    scaler_receipt: ScalerCertificationReceipt | None
    train_residual_var: float = 0.0
    val_residual_var: float = 0.0
    residual_var_ratio: float = 1.0


@dataclass(frozen=True)
class PurgedGBDTOOFResult:
    """Output of ``PurgedGBDTResidualTeacher.fit_predict_oof``."""

    oof_predictions: np.ndarray  # [N] FP64 (0.0 on warmup / ERA_ABSENT rows)
    leaf_embeddings: np.ndarray  # [N, E_leaf] FP64 (0.0 on warmup / ERA_ABSENT rows)
    oof_valid_mask: np.ndarray  # [N] bool (True iff predicted by strictly prior purged fold)
    backend_used: str
    fold_receipts: tuple[FoldPurgeReceipt, ...]
    partition_keys: tuple[tuple[MarketId, InstrumentType], ...]


class PurgedGBDTResidualTeacher:
    """Strictly purged & embargoed walk-forward OOF tabular GBDT anchor per FM-8 partition."""

    def __init__(self, config: PurgedGBDTTeacherConfig | None = None, **kwargs: Any) -> None:
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        self.config = config if config is not None else PurgedGBDTTeacherConfig(**kwargs)
        self.backend_used: Literal["lightgbm", "hgb", "gbr", "ridge"] = _resolve_backend(
            self.config.backend
        )
        self._final_models: dict[tuple[MarketId, InstrumentType], _FittedPartitionModel] = {}
        self._fold_models: dict[
            tuple[MarketId, InstrumentType], tuple[_FittedPartitionModel, ...]
        ] = {}
        self._n_features: int = 0
        self._fold_receipts: list[FoldPurgeReceipt] = []

    @property
    def is_fitted(self) -> bool:
        return len(self._final_models) > 0 or len(self._fold_models) > 0

    def get_as_of_min_decision_ts_ns(
        self, market_id: MarketId | int, instrument_type: InstrumentType | int
    ) -> int:
        """Return earliest permissible ``decision_ts_ns`` for the final model of a partition."""
        key = (coerce_market_id(market_id), coerce_instrument_type(instrument_type))
        if key not in self._final_models:
            raise KeyError(f"No final fitted model for FM-8 partition {key}")
        return int(self._final_models[key].as_of_min_decision_ts_ns)

    def _build_estimator(self, *, seed: int) -> Any:
        cfg = self.config
        eff_seed = int(seed) & 0x7FFFFFFF
        if self.backend_used == "lightgbm":
            import lightgbm as lgb

            return lgb.LGBMRegressor(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                reg_lambda=cfg.l2_regularization,
                random_state=eff_seed,
                n_jobs=1,
                verbose=-1,
            )
        if self.backend_used == "hgb":
            return HistGradientBoostingRegressor(
                max_iter=cfg.n_estimators,
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                l2_regularization=cfg.l2_regularization,
                min_samples_leaf=5,
                early_stopping=False,  # Strict determinism & zero internal shuffled val split!
                random_state=eff_seed,
            )
        if self.backend_used == "gbr":
            return GradientBoostingRegressor(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                random_state=eff_seed,
            )
        return Ridge(alpha=max(cfg.l2_regularization, 1e-4))

    def _fit_causal_calibrator(
        self,
        *,
        mkt: MarketId,
        inst: InstrumentType,
        x_train_raw: np.ndarray,
        y_train: np.ndarray,
        sess_train: np.ndarray,
        dec_train: np.ndarray,
        pub_train: np.ndarray | None,
        mat_train: np.ndarray | None,
        pres_train: np.ndarray,
        cal_seed: int,
        allow_pre_1926: bool = False,
    ) -> tuple[float, float, PurgedScalerV15 | None, Any, np.ndarray | None]:
        """Fit L2-shrunk affine calibration on raw rows using an isolated inner purged scaler.

        Closes P0-B1-2: splits raw training rows FIRST, fits a fresh inner ``PurgedScalerV15``
        strictly on pre-calibration purged & clock-eligible rows (calibration holdout rows NEVER
        enter ``inner_scaler.fit()``), and transforms both inner train & inner holdout exclusively
        with that inner scaler. New P0-B1-1 (Pass 2A): an omitted publication clock is NEVER
        fabricated from ``decision_ts_ns`` (the inner receipt stays publication-unverified).
        """
        cfg = self.config
        if not cfg.calibrate_oof:
            return 1.0, 0.0, None, None, None
        uniq_s = np.sort(np.unique(sess_train))
        gap = cfg.purge_gap_sessions + cfg.embargo_sessions
        if uniq_s.size < max(12, gap + 8):
            return 1.0, 0.0, None, None, None

        cal_start_pos = int(math.floor(uniq_s.size * 0.72))
        in_train_end_pos = cal_start_pos - gap
        if in_train_end_pos < 4 or cal_start_pos >= uniq_s.size:
            return 1.0, 0.0, None, None, None

        in_train_sess = uniq_s[:in_train_end_pos]
        in_cal_sess = uniq_s[cal_start_pos:]
        cal_start_sess = int(in_cal_sess[0])
        cal_mask = np.isin(sess_train, in_cal_sess)
        cal_start_ts = int(np.min(dec_train[cal_mask]))

        # Slice STRICTLY pre-calibration raw rows: holdout rows NEVER enter inner_scaler!
        pre_cal_mask = sess_train < cal_start_sess
        in_cand_mask = pre_cal_mask & np.isin(sess_train, in_train_sess)
        if not bool(np.any(in_cand_mask)):
            return 1.0, 0.0, None, None, None
        inner_train_cutoff_ts = min(int(np.max(dec_train[in_cand_mask])), cal_start_ts)
        if not _is_valid_non_sentinel_ts_scalar(cal_start_ts) or not (
            _is_valid_non_sentinel_ts_scalar(inner_train_cutoff_ts)
        ):
            if cfg.require_cert_clocks:
                raise ValueError(
                    f"INCOMPLETE CONTRIBUTING CLOCKS for ({mkt.name}, {inst.name}): "
                    "inner calibration boundary is a forbidden sentinel"
                )
            return 1.0, 0.0, None, None, None

        inner_tr_mask = in_cand_mask & (dec_train < cal_start_ts)
        if pub_train is not None:
            inner_tr_mask = inner_tr_mask & (pub_train <= inner_train_cutoff_ts)
        if mat_train is not None:
            inner_tr_mask = inner_tr_mask & (mat_train < cal_start_ts)
        if int(np.sum(inner_tr_mask)) < 8 or int(np.sum(cal_mask)) < 8:
            return 1.0, 0.0, None, None, None
        inner_incomp = not bool(np.all(_valid_non_sentinel_ts_mask(dec_train[inner_tr_mask])))
        if pub_train is not None and not bool(
            np.all(
                _valid_non_sentinel_ts_mask(pub_train[inner_tr_mask], allow_pre_1926=allow_pre_1926)
            )
        ):
            inner_incomp = True
        if mat_train is not None and not bool(
            np.all(_valid_non_sentinel_ts_mask(mat_train[inner_tr_mask]))
        ):
            inner_incomp = True
        if inner_incomp:
            if cfg.require_cert_clocks:
                raise ValueError(
                    f"INCOMPLETE CONTRIBUTING CLOCKS for ({mkt.name}, {inst.name}): "
                    "inner calibration retained rows contain sentinel clocks"
                )
            return 1.0, 0.0, None, None, None

        inner_prescale = _compute_dyadic_prescale(
            x_train_raw[inner_tr_mask], pres_train[inner_tr_mask] >= 0
        )
        # P1-B1-Add1 (Pass 3A): enforce decision cutoff dec_train < cal_start_ts on inner scaler
        # active cells while keeping the full pre_cal session sequence intact for embargo counting!
        pre_cal_dec_ok = dec_train[pre_cal_mask] < cal_start_ts
        inner_pres_pre = np.where(pre_cal_dec_ok[:, None], pres_train[pre_cal_mask], np.int8(-1))
        x_zeroed = np.where(pres_train >= 0, x_train_raw, 0.0)
        x_pre_cal_scaled = np.where(
            inner_pres_pre >= 0, x_zeroed[pre_cal_mask] / inner_prescale[None, :], 0.0
        )
        mat_pre_cal = None if mat_train is None else mat_train[pre_cal_mask]
        pub_pre_cal = None if pub_train is None else pub_train[pre_cal_mask]

        inner_scaler = PurgedScalerV15(
            market_id=int(mkt),
            max_horizon_sessions=cfg.max_horizon_sessions,
            purge_gap_sessions=cfg.purge_gap_sessions,
            embargo_sessions=cfg.embargo_sessions,
            require_cert_clocks=cfg.require_cert_clocks,
            strict_single_market=True,
            scale_min=cfg.scale_min,
            clip_limit=cfg.clip_limit,
            min_active_samples=cfg.min_active_samples,
        )
        inner_scaler.fit(
            x_pre_cal_scaled,
            sess_train[pre_cal_mask],
            val_start_session=cal_start_sess,
            market_ids=np.full(int(np.sum(pre_cal_mask)), int(mkt), dtype=np.int64),
            presence_i8=inner_pres_pre,
            matured_at_ts_ns=mat_pre_cal,
            val_start_ts_ns=cal_start_ts if mat_pre_cal is not None else None,
            public_available_ts_ns=pub_pre_cal,
            train_cutoff_ts_ns=inner_train_cutoff_ts if pub_pre_cal is not None else None,
            allow_pre_1926=allow_pre_1926,
        )
        if inner_scaler.retained_train_sessions_ is None:
            raise RuntimeError("inner_scaler.retained_train_sessions_ unexpectedly None")
        inner_keep = (
            np.isin(sess_train[pre_cal_mask], inner_scaler.retained_train_sessions_)
            & pre_cal_dec_ok
        )
        if mat_pre_cal is not None:
            inner_keep = inner_keep & (mat_pre_cal < cal_start_ts)
        if pub_pre_cal is not None:
            inner_keep = inner_keep & (pub_pre_cal <= inner_train_cutoff_ts)
        apply_consistent_robust_stats_to_prescaled_scaler(
            inner_scaler,
            x_pre_cal_scaled,
            inner_pres_pre,
            inner_keep,
            inner_prescale,
            min_active_samples=cfg.min_active_samples,
            scale_min=cfg.scale_min,
        )

        # Verify exact inner training mask matches inner_scaler's certified retained sessions.
        final_inner_tr = (
            pre_cal_mask
            & np.isin(sess_train, inner_scaler.retained_train_sessions_)
            & (dec_train < cal_start_ts)
        )
        if pub_train is not None:
            final_inner_tr = final_inner_tr & (pub_train <= inner_train_cutoff_ts)
        if mat_train is not None:
            final_inner_tr = final_inner_tr & (mat_train < cal_start_ts)
        if int(np.sum(final_inner_tr)) < 8:
            return 1.0, 0.0, None, None, None

        x_in_tr_sc = inner_scaler.transform(
            x_zeroed[final_inner_tr] / inner_prescale[None, :],
            presence_i8=pres_train[final_inner_tr],
        )
        x_in_cal_sc = inner_scaler.transform(
            x_zeroed[cal_mask] / inner_prescale[None, :], presence_i8=pres_train[cal_mask]
        )

        inner_est = self._build_estimator(seed=cal_seed)
        inner_est.fit(x_in_tr_sc, y_train[final_inner_tr])
        p_cal = np.asarray(inner_est.predict(x_in_cal_sc), dtype=np.float64).reshape(-1)
        y_cal = y_train[cal_mask].astype(np.float64, copy=False)

        n_c = float(p_cal.size)
        p_mean = float(neumaier_sum_fp64(p_cal)) / n_c
        y_mean = float(neumaier_sum_fp64(y_cal)) / n_c
        dp = p_cal - p_mean
        dy = y_cal - y_mean
        var_p = float(neumaier_sum_fp64(dp * dp))
        cov_py = float(neumaier_sum_fp64(dp * dy))
        prior_strength = 0.05 * max(var_p, 1e-6) + 1e-4
        slope = (cov_py + prior_strength * 1.0) / (var_p + prior_strength)
        slope = float(min(max(slope, 0.0), 2.0))
        intercept = float(y_mean - slope * p_mean)
        intercept *= float(n_c / (n_c + 10.0))
        if not (math.isfinite(slope) and math.isfinite(intercept)):
            return 1.0, 0.0, inner_scaler, inner_est, inner_prescale
        return slope, intercept, inner_scaler, inner_est, inner_prescale

    def _fit_single_partition_model(
        self,
        *,
        mkt: MarketId,
        inst: InstrumentType,
        x_pre: np.ndarray,
        y_pre: np.ndarray,
        sess_pre: np.ndarray,
        dec_pre: np.ndarray,
        sess_clock_pre: np.ndarray | None = None,
        pub_pre: np.ndarray | None,
        mat_pre: np.ndarray | None,
        pres_pre: np.ndarray,
        val_start_session: int,
        val_start_ts_ns: int,
        fold_idx: int | None,
        est_seed: int,
        cal_seed: int,
        cert_boundary_authenticated: bool = True,
        crypto_midnight_event: Literal["open", "close"] = "open",
        allow_pre_1926: bool = False,
    ) -> tuple[_FittedPartitionModel, np.ndarray, int, bool]:
        """Fit fold-local ``PurgedScalerV15`` + GBDT + causal calibrator strictly pre-boundary.

        ``pres_pre`` is the full 2D ``[N, F]`` cell presence (P0-B1-4, Pass 2A): absent cells are
        excluded from prescaling and robust statistics and emitted as exact ``0.0``. An omitted
        publication clock (``pub_pre=None``) is never fabricated (New P0-B1-1, Pass 2A).
        """
        cfg = self.config
        uniq_pre = np.sort(np.unique(sess_pre))
        total_gap = cfg.purge_gap_sessions + cfg.embargo_sessions
        if uniq_pre.size <= total_gap:
            raise ValueError(
                f"Insufficient pre-validation sessions ({uniq_pre.size}) for "
                f"purge={cfg.purge_gap_sessions} + embargo={cfg.embargo_sessions}"
            )
        cand_retained_sess = uniq_pre[: uniq_pre.size - total_gap]
        cand_mask = np.isin(sess_pre, cand_retained_sess)
        train_cutoff_ts = min(int(np.max(dec_pre[cand_mask])), int(val_start_ts_ns))

        # Compute dyadic prescale STRICTLY on retained clock-eligible ACTIVE training cells!
        # P1-B1-Add1 (Pass 3A): apply decision cutoff dec_pre < val_start_ts_ns to outer scaler
        # active cells while preserving sess_pre for exact purge/embargo session counting!
        pre_dec_ok = dec_pre < int(val_start_ts_ns)
        pre_train_mask = cand_mask & pre_dec_ok
        if pub_pre is not None:
            pre_train_mask = pre_train_mask & (pub_pre <= train_cutoff_ts)
        if mat_pre is not None:
            pre_train_mask = pre_train_mask & (mat_pre < int(val_start_ts_ns))
        prescale = _compute_dyadic_prescale(x_pre[pre_train_mask], pres_pre[pre_train_mask] >= 0)
        outer_pres_pre = np.where(pre_dec_ok[:, None], pres_pre, np.int8(-1))
        if mat_pre is not None and not cert_boundary_authenticated:
            outer_pres_pre = np.where(
                (mat_pre < int(val_start_ts_ns))[:, None], outer_pres_pre, np.int8(-1)
            )
        x_zeroed = np.where(pres_pre >= 0, x_pre, 0.0)
        x_pre_scaled = np.where(outer_pres_pre >= 0, x_zeroed / prescale[None, :], 0.0)

        scaler = PurgedScalerV15(
            market_id=int(mkt),
            max_horizon_sessions=cfg.max_horizon_sessions,
            purge_gap_sessions=cfg.purge_gap_sessions,
            embargo_sessions=cfg.embargo_sessions,
            require_cert_clocks=cfg.require_cert_clocks,
            strict_single_market=True,
            scale_min=cfg.scale_min,
            clip_limit=cfg.clip_limit,
            min_active_samples=cfg.min_active_samples,
        )
        cert_mat = mat_pre if (mat_pre is not None and cert_boundary_authenticated) else None
        cert_val_ts = (
            int(val_start_ts_ns) if (mat_pre is not None and cert_boundary_authenticated) else None
        )
        scaler.fit(
            x_pre_scaled,
            sess_pre,
            val_start_session=int(val_start_session),
            market_ids=np.full(x_pre.shape[0], int(mkt), dtype=np.int64),
            presence_i8=outer_pres_pre,
            matured_at_ts_ns=cert_mat,
            val_start_ts_ns=cert_val_ts,
            public_available_ts_ns=pub_pre,
            train_cutoff_ts_ns=train_cutoff_ts if pub_pre is not None else None,
            allow_pre_1926=allow_pre_1926,
        )
        if scaler.retained_train_sessions_ is None:
            raise RuntimeError("scaler.retained_train_sessions_ unexpectedly None")
        outer_keep = np.isin(sess_pre, scaler.retained_train_sessions_) & pre_dec_ok
        if mat_pre is not None:
            outer_keep = outer_keep & (mat_pre < int(val_start_ts_ns))
        if pub_pre is not None:
            outer_keep = outer_keep & (pub_pre <= train_cutoff_ts)
        apply_consistent_robust_stats_to_prescaled_scaler(
            scaler,
            x_pre_scaled,
            outer_pres_pre,
            outer_keep,
            prescale,
            min_active_samples=cfg.min_active_samples,
            scale_min=cfg.scale_min,
        )

        train_mask = np.isin(sess_pre, scaler.retained_train_sessions_) & (
            dec_pre < int(val_start_ts_ns)
        )
        if pub_pre is not None:
            train_mask = train_mask & (pub_pre <= train_cutoff_ts)
        if mat_pre is not None:
            train_mask = train_mask & (mat_pre < int(val_start_ts_ns))
        if int(np.sum(train_mask)) < 4:
            raise ValueError(
                f"Too few retained training rows ({int(np.sum(train_mask))}) after purge/maturity"
            )

        x_tr_raw = x_zeroed[train_mask]
        x_tr_sc = scaler.transform(x_tr_raw / prescale[None, :], presence_i8=pres_pre[train_mask])
        y_tr = y_pre[train_mask]
        est = self._build_estimator(seed=est_seed)
        est.fit(x_tr_sc, y_tr)

        cal_slope, cal_intercept, in_scaler, in_est, in_prescale = self._fit_causal_calibrator(
            mkt=mkt,
            inst=inst,
            x_train_raw=x_tr_raw,
            y_train=y_tr,
            sess_train=sess_pre[train_mask],
            dec_train=dec_pre[train_mask],
            pub_train=None if pub_pre is None else pub_pre[train_mask],
            mat_train=None if mat_pre is None else mat_pre[train_mask],
            pres_train=pres_pre[train_mask],
            cal_seed=cal_seed,
            allow_pre_1926=allow_pre_1926,
        )

        ridge_edges: list[np.ndarray] | None = None
        if self.backend_used == "ridge":
            q_grid = np.linspace(0.125, 0.875, 7)
            ridge_edges = [
                np.quantile(x_tr_sc[:, c], q_grid).astype(np.float64)
                for c in range(x_tr_sc.shape[1])
            ]

        # Track latest information clock AND first verified exchange session satisfying
        # purge_gap_sessions + embargo_sessions (P0-B1-New-3, P0-2, P0-4, P0-5, Pass 7A)!
        max_info_ts = int(np.max(dec_pre[train_mask]))
        if pub_pre is not None:
            max_info_ts = max(max_info_ts, int(np.max(pub_pre[train_mask])))
        if mat_pre is not None:
            max_info_ts = max(max_info_ts, int(np.max(mat_pre[train_mask])))
        as_of_min_ts = max(int(val_start_ts_ns), max_info_ts + 1)
        eff_sess_clk = dec_pre if sess_clock_pre is None else sess_clock_pre
        gap_floor_verified = True

        # P0-2 (Pass 7A): verify ALL contributing retained clocks & validation boundary!
        has_incomplete_clock = not _is_valid_non_sentinel_ts_scalar(int(val_start_ts_ns))
        has_incomplete_maturity = False
        for clk_name, clk_slice in (
            ("dec", dec_pre[train_mask]),
            ("sess", eff_sess_clk[train_mask]),
            ("pub", None if pub_pre is None else pub_pre[train_mask]),
            ("mat", None if mat_pre is None else mat_pre[train_mask]),
        ):
            if clk_slice is None:
                continue
            if not bool(
                np.all(
                    _valid_non_sentinel_ts_mask(
                        clk_slice, allow_pre_1926=(allow_pre_1926 and clk_name == "pub")
                    )
                )
            ):
                has_incomplete_clock = True
                if clk_name == "mat":
                    has_incomplete_maturity = True
        if has_incomplete_clock:
            if cfg.require_cert_clocks:
                raise ValueError(
                    f"INCOMPLETE CONTRIBUTING CLOCKS for ({mkt.name}, {inst.name}): "
                    "require_cert_clocks=True rejects sentinel/missing timestamps on any "
                    "contributing retained row or validation boundary"
                )
            for sc_obj in (scaler, in_scaler):
                if sc_obj is not None:
                    _downgrade_scaler_cert_ineligible(sc_obj, "INCOMPLETE_CONTRIBUTING_CLOCKS")
                    if has_incomplete_maturity and sc_obj.cert_receipt_ is not None:
                        sc_obj.cert_receipt_ = replace(
                            sc_obj.cert_receipt_, maturity_clock_verified=False
                        )
            gap_floor_verified = False
        else:
            try:
                tr_ex = resolve_exchange_session_ordinals(
                    mkt, eff_sess_clk[train_mask], crypto_midnight_event=crypto_midnight_event
                )
                min_infer_ex = int(np.max(tr_ex)) + total_gap + 1
                min_gap_open_ts = _exchange_session_open_close_ns(
                    mkt, min_infer_ex, crypto_midnight_event=crypto_midnight_event
                )[0]
                as_of_min_ts = max(as_of_min_ts, int(min_gap_open_ts))
            except ValueError as exc:
                if cfg.require_cert_clocks:
                    raise ValueError(
                        f"EXCHANGE CALENDAR COVERAGE EXHAUSTED for ({mkt.name}, {inst.name}): "
                        f"cannot verify required {total_gap}-session embargo opening ({exc})"
                    ) from exc
                _downgrade_scaler_cert_ineligible(scaler, "UNVERIFIED_EMBARGO_INFERENCE_FLOOR")
                if in_scaler is not None:
                    _downgrade_scaler_cert_ineligible(
                        in_scaler, "UNVERIFIED_EMBARGO_INFERENCE_FLOOR"
                    )
                gap_floor_verified = False

        fitted = _FittedPartitionModel(
            backend=self.backend_used,
            scaler=scaler,
            prescale=prescale,
            estimator=est,
            cal_slope=cal_slope,
            cal_intercept=cal_intercept,
            ridge_bin_edges=ridge_edges,
            leaf_embedding_dim=cfg.leaf_embedding_dim,
            as_of_min_decision_ts_ns=as_of_min_ts,
            max_info_ts_ns=max_info_ts,
            fold_idx=fold_idx,
            inner_cal_scaler=in_scaler,
            inner_cal_estimator=in_est,
            inner_cal_prescale=in_prescale,
        )
        return fitted, train_mask, train_cutoff_ts, gap_floor_verified

    def _validate_inputs(
        self,
        *,
        features: np.ndarray,
        targets: np.ndarray | None,
        session_ids: np.ndarray,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        decision_ts_ns: np.ndarray,
        origin_session_ts_ns: np.ndarray | None = None,
        public_avail_ts_ns: np.ndarray | None,
        matured_at_ts_ns: np.ndarray | None,
        presence_i8: np.ndarray | None,
        allow_pre_1926: bool = False,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray,
        np.ndarray,
    ]:
        """Validate inputs fail-closed.

        Returns ``(features, targets, sess, mkt, inst, dec, orig_or_None, pub_or_None,
        mat_or_None, active_row [N], cell_presence_i8 [N, F])``. The publication clock is returned
        as ``None`` when omitted (never fabricated from ``decision_ts_ns``; New P0-B1-1) and the
        full 2D cell presence is preserved (never collapsed to column 0; P0-B1-4).
        """
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"features must be non-empty 2D [N, F], got {arr.shape}")
        n_rows, n_feat = arr.shape

        y_arr: np.ndarray | None = None
        if targets is not None:
            y_arr = np.asarray(targets, dtype=np.float64).reshape(-1)
            if y_arr.shape != (n_rows,):
                raise ValueError(f"targets length {y_arr.shape[0]} != {n_rows}")

        # P0-B1-5: Pre-cast integer range check & strict enum checking (no uint64 wrap-around!).
        sess_i = as_checked_int64_1d(session_ids, "session_ids", expected_len=n_rows)
        mkt_i = as_checked_int64_1d(
            market_ids, "market_ids", expected_len=n_rows, expected_enum_cls=MarketId
        )
        inst_i = as_checked_int64_1d(
            instrument_types,
            "instrument_types",
            expected_len=n_rows,
            expected_enum_cls=InstrumentType,
        )
        dec_i = as_checked_int64_1d(
            decision_ts_ns,
            "decision_ts_ns",
            expected_len=n_rows,
            min_val=EARLIEST_VALID_TS_NS,
            max_val=MAX_VALID_TS_NS - 1,
        )

        orig_i: np.ndarray | None = None
        if origin_session_ts_ns is not None:
            orig_i = as_checked_int64_1d(
                origin_session_ts_ns,
                "origin_session_ts_ns",
                expected_len=n_rows,
                min_val=EARLIEST_VALID_TS_NS,
                max_val=MAX_VALID_TS_NS - 1,
            )

        if self.config.require_cert_clocks and targets is not None:
            if public_avail_ts_ns is None or matured_at_ts_ns is None:
                raise ValueError(
                    "require_cert_clocks=True requires explicit public_avail_ts_ns AND "
                    "matured_at_ts_ns to enforce V15 bitemporal fold boundaries"
                )

        if not isinstance(allow_pre_1926, bool):
            raise TypeError(
                f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}"
            )
        pub_min = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
        pub_i: np.ndarray | None = None
        if public_avail_ts_ns is not None:
            pub_i = as_checked_int64_1d(
                public_avail_ts_ns,
                "public_avail_ts_ns",
                expected_len=n_rows,
                min_val=pub_min,
                max_val=MAX_VALID_TS_NS - 1,
            )

        if matured_at_ts_ns is None:
            mat_i = None
        else:
            mat_i = as_checked_int64_1d(
                matured_at_ts_ns,
                "matured_at_ts_ns",
                expected_len=n_rows,
                min_val=EARLIEST_VALID_TS_NS,
                max_val=MAX_VALID_TS_NS - 1,
            )

        # Layer 1: Enforce strict causal ordering, canonical signed bounds, and Mode A cutoff.
        enforce_mode_a_timestamps(
            self.config.data_mode,
            decision_ts_ns=dec_i,
            public_avail_ts_ns=pub_i,
            label_avail_ts_ns=mat_i,
            earliest_ts_ns=EARLIEST_VALID_TS_NS,
            allow_pre_1926=allow_pre_1926,
        )
        if orig_i is not None:
            enforce_mode_a_timestamps(
                self.config.data_mode,
                decision_ts_ns=orig_i,
                earliest_ts_ns=EARLIEST_VALID_TS_NS,
            )

        if presence_i8 is not None:
            # P0-B1-4 (Pass 2A): validate BEFORE narrowing & keep full 2D [N, F] presence!
            pres = as_checked_tristate_i8(presence_i8, "presence_i8")
            if pres.ndim == 1:
                if pres.shape != (n_rows,):
                    raise ValueError(f"presence_i8 length {pres.shape[0]} != {n_rows}")
                cell = np.broadcast_to(pres[:, None], (n_rows, n_feat)).copy()
            elif pres.shape == (n_rows, n_feat):
                cell = pres.copy()
            else:
                raise ValueError(
                    f"presence_i8 shape {pres.shape} incompatible with [N={n_rows}] or "
                    f"[N={n_rows}, F={n_feat}]"
                )
        else:
            cell = np.ones((n_rows, n_feat), dtype=np.int8)
        active = np.any(cell >= 0, axis=1)
        active_cells = cell >= 0

        if (
            orig_i is not None
            and bool(np.any(active))
            and bool(np.any(orig_i[active] > dec_i[active]))
        ):
            raise ValueError(
                "ORIGIN SESSION CLOCK VIOLATION: origin_session_ts_ns > decision_ts_ns"
            )

        if bool(np.any(np.isinf(arr))):
            raise ValueError("NON-FINITE ±Inf features rejected by PurgedGBDTResidualTeacher")
        if bool(np.any(active_cells)) and bool(np.any(~np.isfinite(arr[active_cells]))):
            raise ValueError("NON-FINITE active features rejected by PurgedGBDTResidualTeacher")
        if y_arr is not None and bool(np.any(active)) and bool(np.any(~np.isfinite(y_arr[active]))):
            raise ValueError("NON-FINITE active targets rejected by PurgedGBDTResidualTeacher")

        return arr, y_arr, sess_i, mkt_i, inst_i, dec_i, orig_i, pub_i, mat_i, active, cell

    def _build_prefix_invariant_val_ranges(
        self, uniq_s: np.ndarray, first_val_pos: int, key: tuple[MarketId, InstrumentType]
    ) -> list[tuple[int, int, int | None]]:
        """Construct prefix-invariant validation fold ranges ``(v_start_pos, v_end_pos, cfg_b)``."""
        cfg = self.config
        n_sess = int(uniq_s.size)
        val_ranges: list[tuple[int, int, int | None]] = []
        if cfg.val_fold_boundaries is not None:
            bounds = cfg.val_fold_boundaries
            for idx, b_sess in enumerate(bounds):
                v_start = int(np.searchsorted(uniq_s, b_sess, side="left"))
                if v_start >= n_sess:
                    # Future boundary beyond current tape prefix: skip cleanly!
                    continue
                if v_start < first_val_pos:
                    raise ValueError(
                        f"Partition {key}: val_fold_boundary={b_sess} (pos={v_start}) violates "
                        f"min_train+purge+embargo (first_val_pos={first_val_pos})"
                    )
                if idx + 1 < len(bounds):
                    v_end = int(np.searchsorted(uniq_s, bounds[idx + 1], side="left"))
                else:
                    v_end = n_sess
                v_end = min(v_end, n_sess)
                if v_end > v_start:
                    val_ranges.append((v_start, v_end, int(b_sess)))
            if not val_ranges:
                raise ValueError(
                    f"Partition {key}: none of val_fold_boundaries={bounds} fall within "
                    f"available sessions [{int(uniq_s[0])}, {int(uniq_s[-1])}]"
                )
            return val_ranges

        # Default: fixed prefix-invariant session block width (val_block_sessions).
        step = int(cfg.val_block_sessions)
        pos = first_val_pos
        while pos < n_sess:
            val_ranges.append((pos, min(pos + step, n_sess), None))
            pos += step
        return val_ranges

    def fit_predict_oof(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        *,
        session_ids: np.ndarray,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        decision_ts_ns: np.ndarray,
        origin_session_ts_ns: np.ndarray | None = None,
        public_avail_ts_ns: np.ndarray | None = None,
        matured_at_ts_ns: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
        fold_calendar: Mapping[Any, Any] | None = None,
        fit_final_live_models: bool = True,
        crypto_midnight_event: Literal["open", "close"] = "open",
        allow_pre_1926: bool = False,
    ) -> PurgedGBDTOOFResult:
        """Compute strictly purged & embargoed walk-forward OOF predictions & leaf embeddings.

        Every ``(market_id, instrument_type)`` partition is processed 100% independently with
        partition-keyed BLAKE2b seeds (literal ``0.000e+00`` FM-8 cross-market pooling and
        partition-addition invariance), prefix-invariant validation fold blocks (literal
        ``0.000e+00`` prefix-extension invariance), immutable fold boundary authentication
        (P1-B1-New1, P1-1), causal per-row ``as_of_min_decision_ts_ns`` OOF gating (P1-2), and
        exchange-calendar session binding (P0-B1-New, P0-4, P0-5).
        """
        arr, y_arr, sess, mkt, inst, dec, orig, pub, mat, active, cell = self._validate_inputs(
            features=features,
            targets=targets,
            session_ids=session_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            decision_ts_ns=decision_ts_ns,
            origin_session_ts_ns=origin_session_ts_ns,
            public_avail_ts_ns=public_avail_ts_ns,
            matured_at_ts_ns=matured_at_ts_ns,
            presence_i8=presence_i8,
            allow_pre_1926=allow_pre_1926,
        )
        if y_arr is None:
            raise RuntimeError("y_arr unexpectedly None")
        n_rows, n_feat = arr.shape
        cfg = self.config

        partitions = build_fm8_cross_sectional_partitions(mkt, inst, valid_mask=active)
        if not partitions:
            raise ValueError("Zero active rows available for PurgedGBDTResidualTeacher")

        oof_pred = np.zeros(n_rows, dtype=np.float64)
        leaf_emb = np.zeros((n_rows, cfg.leaf_embedding_dim), dtype=np.float64)
        oof_valid = np.zeros(n_rows, dtype=np.bool_)
        receipts: list[FoldPurgeReceipt] = []
        final_models: dict[tuple[MarketId, InstrumentType], _FittedPartitionModel] = {}
        fold_models: dict[tuple[MarketId, InstrumentType], tuple[_FittedPartitionModel, ...]] = {}

        total_gap = cfg.purge_gap_sessions + cfg.embargo_sessions

        for key, idxs in sorted(partitions.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1]))):
            mkt_enum, inst_enum = key
            x_p = arr[idxs]
            y_p = y_arr[idxs]
            sess_p = sess[idxs]
            dec_p = dec[idxs]
            orig_p = None if orig is None else orig[idxs]
            pub_p = None if pub is None else pub[idxs]
            mat_p = None if mat is None else mat[idxs]
            pres_p = cell[idxs]
            part_cal = _resolve_partition_fold_calendar_map(fold_calendar, key)

            # P0-B1-New & P0-5: bind session IDs to distinct, strictly ordered exchange sessions!
            sess_clock_p = orig_p if orig_p is not None else dec_p
            ex_ok, sess_to_ex, ex_reason = validate_partition_exchange_sessions(
                mkt_enum,
                sess_p,
                sess_clock_p,
                require_strict=cfg.require_cert_clocks,
                crypto_midnight_event=crypto_midnight_event,
            )
            ex_ords_all: np.ndarray | None
            if ex_ok:
                ex_ords_all = None
            else:
                try:
                    ex_ords_all = resolve_exchange_session_ordinals(
                        mkt_enum, sess_clock_p, crypto_midnight_event=crypto_midnight_event
                    )
                except ValueError:
                    ex_ords_all = None

            uniq_s = np.sort(np.unique(sess_p))
            first_val_pos = cfg.min_train_sessions + total_gap
            if first_val_pos >= uniq_s.size:
                raise ValueError(
                    f"Partition {key} has only {uniq_s.size} unique sessions; need > "
                    f"min_train ({cfg.min_train_sessions}) + purge ({cfg.purge_gap_sessions})"
                    f" + embargo ({cfg.embargo_sessions}) = {first_val_pos}"
                )

            val_ranges = self._build_prefix_invariant_val_ranges(uniq_s, first_val_pos, key)
            part_folds: list[_FittedPartitionModel] = []

            for fold_i, (v_start_pos, v_end_pos, cfg_b_sess) in enumerate(val_ranges):
                val_sessions = uniq_s[v_start_pos:v_end_pos]
                val_end_sess = int(val_sessions[-1])
                val_mask_p = np.isin(sess_p, val_sessions)

                # P1-B1-New1 & P1-1 (Pass 6A):
                # 1) When an explicit immutable val_fold_boundary is absent (e.g. 45 missing while
                #    46 exists), authenticate via validate_partition_fold_boundaries.
                # 2) When val_start_sess IS observed, derive val_start_ts STRICTLY from rows of
                #    val_start_sess (NEVER min over later sessions such as 46 in val_mask_p!),
                #    preserving literal 0.000e+00 prefix-extension invariance even when row 46 has
                #    an earlier decision timestamp than a delayed row 45!
                boundary_auth = True
                val_start_ex_override: int | None = None
                if cfg_b_sess is not None and int(val_sessions[0]) != cfg_b_sess:
                    bnd = validate_partition_fold_boundaries(
                        key=key,
                        sess_p=sess_p,
                        dec_p=dec_p,
                        origin_p=orig_p,
                        v_sess=cfg_b_sess,
                        total_gap=total_gap,
                        caller_v=None,
                        caller_cut=None,
                        has_pub=pub_p is not None,
                        part_cal=part_cal,
                        require_cert_clocks=cfg.require_cert_clocks,
                        crypto_midnight_event=crypto_midnight_event,
                    )
                    if bnd.eff_val_ts is None:
                        raise RuntimeError("bnd.eff_val_ts unexpectedly None")
                    val_start_sess = cfg_b_sess
                    val_start_ts = int(bnd.eff_val_ts)
                    boundary_auth = bnd.boundary_authenticated
                    if boundary_auth and ex_ok:
                        val_start_ex_override = int(
                            resolve_exchange_session_ordinals(
                                mkt_enum,
                                np.array([val_start_ts], dtype=np.int64),
                                crypto_midnight_event=crypto_midnight_event,
                            )[0]
                        )
                else:
                    val_start_sess = int(val_sessions[0])
                    if part_cal is not None:
                        bnd = validate_partition_fold_boundaries(
                            key=key,
                            sess_p=sess_p,
                            dec_p=dec_p,
                            origin_p=orig_p,
                            v_sess=val_start_sess,
                            total_gap=total_gap,
                            caller_v=None,
                            caller_cut=None,
                            has_pub=pub_p is not None,
                            part_cal=part_cal,
                            require_cert_clocks=cfg.require_cert_clocks,
                            crypto_midnight_event=crypto_midnight_event,
                        )
                        if bnd.eff_val_ts is None:
                            raise RuntimeError("bnd.eff_val_ts unexpectedly None")
                        val_start_ts = int(bnd.eff_val_ts)
                        boundary_auth = bnd.boundary_authenticated
                    else:
                        val_start_ts = int(np.min(dec_p[sess_p == val_start_sess]))

                # Slice STRICTLY pre-validation rows so validation X/y never enter fit() at all!
                pre_mask_p = sess_p < val_start_sess
                est_seed = _derive_deterministic_seed(
                    cfg.seed, mkt_enum, inst_enum, "fold_est", fold_i
                )
                cal_seed = _derive_deterministic_seed(
                    cfg.seed, mkt_enum, inst_enum, "fold_cal", fold_i
                )
                (
                    fitted_fold,
                    train_mask_pre,
                    train_cutoff_ts,
                    gap_floor_verified,
                ) = self._fit_single_partition_model(
                    mkt=mkt_enum,
                    inst=inst_enum,
                    x_pre=x_p[pre_mask_p],
                    y_pre=y_p[pre_mask_p],
                    sess_pre=sess_p[pre_mask_p],
                    dec_pre=dec_p[pre_mask_p],
                    sess_clock_pre=sess_clock_p[pre_mask_p],
                    pub_pre=None if pub_p is None else pub_p[pre_mask_p],
                    mat_pre=None if mat_p is None else mat_p[pre_mask_p],
                    pres_pre=pres_p[pre_mask_p],
                    val_start_session=val_start_sess,
                    val_start_ts_ns=val_start_ts,
                    fold_idx=fold_i,
                    est_seed=est_seed,
                    cal_seed=cal_seed,
                    cert_boundary_authenticated=boundary_auth,
                    crypto_midnight_event=crypto_midnight_event,
                    allow_pre_1926=allow_pre_1926,
                )

                # P1-2, P0-4 (Pass 6A) & P1-1 (Pass 8A): ONLY emit OOF predictions on validation
                # rows carrying a valid non-sentinel decision clock >= as_of under verified floor!
                val_dec_ok = _valid_non_sentinel_ts_mask(dec_p)
                val_has_sentinel = bool(np.any(~val_dec_ok[val_mask_p]))
                if gap_floor_verified:
                    eligible_val_p = (
                        val_mask_p & val_dec_ok & (dec_p >= fitted_fold.as_of_min_decision_ts_ns)
                    )
                else:
                    eligible_val_p = np.zeros_like(val_mask_p, dtype=np.bool_)

                if bool(np.any(eligible_val_p)):
                    val_preds, val_emb = fitted_fold.predict_and_embed(
                        x_p[eligible_val_p], pres_p[eligible_val_p]
                    )
                    global_val_idxs = idxs[eligible_val_p]
                    oof_pred[global_val_idxs] = val_preds
                    leaf_emb[global_val_idxs] = val_emb
                    oof_valid[global_val_idxs] = True
                    va_res = y_p[eligible_val_p] - val_preds
                else:
                    va_res = np.empty(0, dtype=np.float64)

                # Residual-starvation diagnostic (dyadic scale-safe ratio; avoids 1e200 overflow!)
                tr_preds_diag, _ = fitted_fold.predict_and_embed(
                    x_p[pre_mask_p][train_mask_pre], pres_p[pre_mask_p][train_mask_pre]
                )
                tr_res = y_p[pre_mask_p][train_mask_pre] - tr_preds_diag
                va_mx = float(np.max(np.abs(va_res))) if va_res.size > 0 else 0.0
                tr_mx = float(np.max(np.abs(tr_res))) if tr_res.size > 0 else 0.0
                joint_mx = max(va_mx, tr_mx)
                if joint_mx == 0.0 or not math.isfinite(joint_mx):
                    tr_r_var = 0.0
                    va_r_var = 0.0
                    res_ratio = 0.0
                else:
                    _, j_exp = math.frexp(joint_mx)
                    va_sc = np.ldexp(va_res, -j_exp) if va_res.size > 0 else va_res
                    tr_sc = np.ldexp(tr_res, -j_exp) if tr_res.size > 0 else tr_res
                    if va_sc.size > 0:
                        vd = va_sc - float(va_sc[0])
                        vd = vd - math.fsum(vd.tolist()) / float(vd.size)
                        va_v_sc = math.fsum((vd * vd).tolist()) / float(vd.size)
                    else:
                        va_v_sc = 0.0
                    if tr_sc.size > 0:
                        td = tr_sc - float(tr_sc[0])
                        td = td - math.fsum(td.tolist()) / float(td.size)
                        tr_v_sc = math.fsum((td * td).tolist()) / float(td.size)
                    else:
                        tr_v_sc = 0.0
                    try:
                        va_r_var = math.ldexp(va_v_sc, 2 * j_exp) if va_v_sc > 0.0 else 0.0
                    except OverflowError:
                        va_r_var = float("inf")
                    try:
                        tr_r_var = math.ldexp(tr_v_sc, 2 * j_exp) if tr_v_sc > 0.0 else 0.0
                    except OverflowError:
                        tr_r_var = float("inf")
                    if tr_v_sc > 0.0:
                        res_ratio = float(va_v_sc / tr_v_sc)
                    else:
                        res_ratio = float(va_v_sc / 1e-24) if va_v_sc > 0.0 else 0.0

                sess_tr = sess_p[pre_mask_p][train_mask_pre]
                pub_tr = None if pub_p is None else pub_p[pre_mask_p][train_mask_pre]
                mat_tr = None if mat_p is None else mat_p[pre_mask_p][train_mask_pre]
                max_tr_sess = int(np.max(sess_tr))

                # P0-B1-New: Compute certified session_gap strictly from exchange-calendar ordinals!
                if ex_ok:
                    val_ex_eff = (
                        val_start_ex_override
                        if val_start_ex_override is not None
                        else (
                            sess_to_ex[val_start_sess]
                            if val_start_sess in sess_to_ex
                            else sess_to_ex[int(val_sessions[0])]
                        )
                    )
                    session_gap = int(val_ex_eff) - int(sess_to_ex[max_tr_sess]) - 1
                    fold_ex_ok = (
                        (session_gap >= total_gap)
                        and boundary_auth
                        and gap_floor_verified
                        and (not val_has_sentinel)
                    )
                    fold_ex_reason = (
                        None
                        if fold_ex_ok
                        else (
                            "SENTINEL_VALIDATION_CLOCK"
                            if val_has_sentinel
                            else (
                                "UNVERIFIED_EMBARGO_INFERENCE_FLOOR"
                                if not gap_floor_verified
                                else (
                                    "UNAUTHENTICATED_EXTERNAL_FOLD_BOUNDARY"
                                    if not boundary_auth
                                    else (
                                        f"EXCHANGE_SESSION_GAP_BELOW_REQUIRED"
                                        f"({session_gap}<{total_gap})"
                                    )
                                )
                            )
                        )
                    )
                    if not fold_ex_ok and cfg.require_cert_clocks:
                        raise ValueError(
                            f"EXCHANGE SESSION BINDING VIOLATION for {key} fold {fold_i}: "
                            f"{fold_ex_reason}"
                        )
                else:
                    if ex_ords_all is not None:
                        val_ex_min = int(np.min(ex_ords_all[val_mask_p]))
                        tr_ex_max = int(np.max(ex_ords_all[pre_mask_p][train_mask_pre]))
                        session_gap = val_ex_min - tr_ex_max - 1
                    else:
                        session_gap = -1
                    fold_ex_ok = False
                    fold_ex_reason = ex_reason or "EXCHANGE_SESSION_BINDING_FAILED"

                # P0-B1-New-2: Atomically downgrade BOTH top-level scaler flag AND cert_receipt_!
                if not fold_ex_ok:
                    tag = fold_ex_reason or "EXCHANGE_SESSION_BINDING_FAILED"
                    for sc_obj in (fitted_fold.scaler, fitted_fold.inner_cal_scaler):
                        if sc_obj is not None:
                            _downgrade_scaler_cert_ineligible(sc_obj, tag)

                if gap_floor_verified:
                    part_folds.append(fitted_fold)
                receipts.append(
                    FoldPurgeReceipt(
                        market_id=mkt_enum,
                        instrument_type=inst_enum,
                        fold_idx=fold_i,
                        n_train_rows=int(np.sum(train_mask_pre)),
                        n_val_rows=int(np.sum(eligible_val_p)),
                        max_train_session=max_tr_sess,
                        val_start_session=val_start_sess,
                        val_end_session=val_end_sess,
                        session_gap=session_gap,
                        max_train_matured_ts_ns=None if mat_tr is None else int(np.max(mat_tr)),
                        val_start_ts_ns=val_start_ts,
                        max_train_public_avail_ts_ns=None
                        if pub_tr is None
                        else int(np.max(pub_tr)),
                        train_cutoff_ts_ns=train_cutoff_ts,
                        cal_slope=fitted_fold.cal_slope,
                        cal_intercept=fitted_fold.cal_intercept,
                        scaler_receipt=fitted_fold.scaler.cert_receipt_,
                        train_residual_var=tr_r_var,
                        val_residual_var=va_r_var,
                        residual_var_ratio=res_ratio,
                    )
                )

            fold_models[key] = tuple(sorted(part_folds, key=lambda m: m.as_of_min_decision_ts_ns))

            if fit_final_live_models:
                # Fit a final live model for strictly future inference (as_of >= info & gap floor).
                next_sess = int(uniq_s[-1]) + 1
                next_ts = int(np.max(dec_p)) + 1
                if pub_p is not None:
                    next_ts = max(next_ts, int(np.max(pub_p)) + 1)
                if mat_p is not None:
                    next_ts = max(next_ts, int(np.max(mat_p)) + 1)
                if next_ts >= MAX_VALID_TS_NS:
                    raise ValueError(f"Final live model next_ts={next_ts} exceeds MAX_VALID_TS_NS")
                final_est_seed = _derive_deterministic_seed(
                    cfg.seed, mkt_enum, inst_enum, "final_est", -1
                )
                final_cal_seed = _derive_deterministic_seed(
                    cfg.seed, mkt_enum, inst_enum, "final_cal", -1
                )
                final_m, _, _, final_gap_verified = self._fit_single_partition_model(
                    mkt=mkt_enum,
                    inst=inst_enum,
                    x_pre=x_p,
                    y_pre=y_p,
                    sess_pre=sess_p,
                    dec_pre=dec_p,
                    sess_clock_pre=sess_clock_p,
                    pub_pre=pub_p,
                    mat_pre=mat_p,
                    pres_pre=pres_p,
                    val_start_session=next_sess,
                    val_start_ts_ns=next_ts,
                    fold_idx=None,
                    est_seed=final_est_seed,
                    cal_seed=final_cal_seed,
                    crypto_midnight_event=crypto_midnight_event,
                    allow_pre_1926=allow_pre_1926,
                )
                if not ex_ok:
                    tag = ex_reason or "EXCHANGE_SESSION_BINDING_FAILED"
                    for sc_obj in (final_m.scaler, final_m.inner_cal_scaler):
                        if sc_obj is not None:
                            _downgrade_scaler_cert_ineligible(sc_obj, tag)
                if final_gap_verified:
                    final_models[key] = final_m

        self._final_models = final_models
        self._fold_models = fold_models
        self._n_features = n_feat
        self._fold_receipts = receipts
        return PurgedGBDTOOFResult(
            oof_predictions=oof_pred,
            leaf_embeddings=leaf_emb,
            oof_valid_mask=oof_valid,
            backend_used=self.backend_used,
            fold_receipts=tuple(receipts),
            partition_keys=tuple(sorted(partitions.keys(), key=lambda k: (int(k[0]), int(k[1])))),
        )

    def predict(
        self,
        features: np.ndarray,
        *,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        decision_ts_ns: np.ndarray,
        public_avail_ts_ns: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
        allow_historical_fold_routing: bool = False,
        allow_pre_1926: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict strictly per FM-8 partition enforcing causal ``as_of_min_decision_ts_ns``.

        Closes P0-B1-3:
        - By default (``allow_historical_fold_routing=False``), scores with each partition's
          final live model and FAILS CLOSED (``ValueError``) if ANY active row has
          ``decision_ts_ns < final_model.as_of_min_decision_ts_ns``.
        - When ``allow_historical_fold_routing=True``, routes each active row to the latest
          eligible causal fold (or final) model satisfying
          ``model.as_of_min_decision_ts_ns <= decision_ts_ns``, failing closed if no eligible
          causal model exists (e.g. warmup rows prior to Fold 0).
        """
        if not isinstance(allow_historical_fold_routing, bool):
            raise TypeError(
                "allow_historical_fold_routing must be strict bool, got "
                f"{type(allow_historical_fold_routing).__name__}"
            )
        if not self.is_fitted:
            raise RuntimeError("PurgedGBDTResidualTeacher must be fitted before predict()")
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self._n_features:
            raise ValueError(f"Expected [N, {self._n_features}], got {arr.shape}")
        n_rows = arr.shape[0]
        predict_sess = np.arange(n_rows, dtype=np.int64)
        arr_v, _, _, mkt, inst, dec, _orig, _pub, _mat, active, cell = self._validate_inputs(
            features=arr,
            targets=None,
            session_ids=predict_sess,
            market_ids=market_ids,
            instrument_types=instrument_types,
            decision_ts_ns=decision_ts_ns,
            public_avail_ts_ns=public_avail_ts_ns,
            matured_at_ts_ns=None,
            presence_i8=presence_i8,
            allow_pre_1926=allow_pre_1926,
        )
        # CARBON-XSEAM-P0-5: reserve ONLY INT64_MIN / PADDING_TS_NS as forbidden sentinels;
        # 0 ns (1970-01-01T00:00:00Z) is a legitimate UTC timestamp!
        if bool(np.any((dec == INT64_MIN) | (dec == PADDING_TS_NS))):
            raise ValueError(
                "decision_ts_ns contains forbidden sentinel timestamp (INT64_MIN or PADDING_TS_NS)"
            )
        partitions = build_fm8_cross_sectional_partitions(mkt, inst, valid_mask=active)
        preds = np.zeros(n_rows, dtype=np.float64)
        embs = np.zeros((n_rows, self.config.leaf_embedding_dim), dtype=np.float64)

        for key, idxs in partitions.items():
            if not allow_historical_fold_routing:
                if key not in self._final_models:
                    raise KeyError(
                        f"No fitted final live model for FM-8 partition {key} "
                        "(pass allow_historical_fold_routing=True to query fold models)"
                    )
                final_m = self._final_models[key]
                dec_p = dec[idxs]
                too_early = dec_p < final_m.as_of_min_decision_ts_ns
                if bool(np.any(too_early)):
                    bad_ts = int(np.min(dec_p[too_early]))
                    raise ValueError(
                        f"CAUSAL AS-OF VIOLATION in predict() for {key}: query "
                        f"decision_ts_ns={bad_ts} < final model as_of_min_decision_ts_ns="
                        f"{final_m.as_of_min_decision_ts_ns} (pass "
                        "allow_historical_fold_routing=True to score historical dates with an "
                        "eligible strictly prior fold model)"
                    )
                p_out, e_out = final_m.predict_and_embed(arr_v[idxs], cell[idxs])
                preds[idxs] = p_out
                embs[idxs] = e_out
            else:
                candidates: list[_FittedPartitionModel] = list(self._fold_models.get(key, ()))
                if key in self._final_models:
                    candidates.append(self._final_models[key])
                if not candidates:
                    raise KeyError(f"No fitted models available for FM-8 partition {key}")
                candidates.sort(key=lambda m: m.as_of_min_decision_ts_ns)
                cutoffs = [m.as_of_min_decision_ts_ns for m in candidates]

                grouped: dict[int, list[int]] = {}
                for row_i in idxs.tolist():
                    t_ns = int(dec[row_i])
                    pos = bisect.bisect_right(cutoffs, t_ns) - 1
                    if pos < 0:
                        raise ValueError(
                            f"NO ELIGIBLE CAUSAL MODEL for historical query in {key} at "
                            f"decision_ts_ns={t_ns} < earliest fold as_of={cutoffs[0]}"
                        )
                    grouped.setdefault(pos, []).append(row_i)

                for m_idx, row_list in grouped.items():
                    row_arr = np.asarray(row_list, dtype=np.int64)
                    p_out, e_out = candidates[m_idx].predict_and_embed(
                        arr_v[row_arr], cell[row_arr]
                    )
                    preds[row_arr] = p_out
                    embs[row_arr] = e_out

        return preds, embs


# ---------------------------------------------------------------------------
# Numerically Stable FP64-Backed 1.5-Entmax & Safe RMSNorm (PyTorch)
# ---------------------------------------------------------------------------


_KULISCH_RADIX_BITS: int = 28
_KULISCH_BASE: int = 1 << _KULISCH_RADIX_BITS
_KULISCH_MASK: int = _KULISCH_BASE - 1
_KULISCH_E_BASE: int = -2268  # -81 * 28, below min(e_s + e_g - 106) = -2252 for ALL binary64 pairs
_KULISCH_N_SLOTS: int = 123  # covers [-2268, +1176) across ALL finite binary64 106-bit products
_TWOPROD_LO_BITS: int = 26
_TWOPROD_LO_MASK: int = (1 << _TWOPROD_LO_BITS) - 1


def _kulisch_normalize_limbs(acc: Tensor) -> None:
    """Propagate signed radix-2^28 carries in-place across all 123 int64 superaccumulator slots."""
    carry = torch.zeros(acc.shape[0], dtype=torch.int64, device=acc.device)
    for i in range(_KULISCH_N_SLOTS - 1):
        tot = acc[:, i] + carry
        rem_i = torch.remainder(tot, _KULISCH_BASE)
        carry = torch.div(tot - rem_i, _KULISCH_BASE, rounding_mode="trunc")
        acc[:, i] = rem_i
    acc[:, _KULISCH_N_SLOTS - 1] = acc[:, _KULISCH_N_SLOTS - 1] + carry


def _kulisch_scatter_54bit(
    acc: Tensor,
    mag: Tensor,
    sgn: Tensor,
    q: Tensor,
    mask: Tensor,
) -> None:
    """Scatter exact signed <=54-bit ``sgn * mag * 2^q`` into 3 adjacent radix-2^28 limbs."""
    max_off = (_KULISCH_N_SLOTS - 3) * _KULISCH_RADIX_BITS
    offset = torch.where(mask, q - _KULISCH_E_BASE, torch.zeros_like(q)).clamp(min=0, max=max_off)
    slot = torch.div(offset, _KULISCH_RADIX_BITS, rounding_mode="floor")
    rem = offset - slot * _KULISCH_RADIX_BITS

    k0 = _KULISCH_RADIX_BITS - rem
    low_mask = (torch.ones_like(k0) << k0) - 1
    c0 = (mag & low_mask) << rem
    r1 = mag >> k0
    c1 = r1 & _KULISCH_MASK
    c2 = r1 >> _KULISCH_RADIX_BITS

    zeros_i = torch.zeros_like(c0)
    v0 = torch.where(mask, sgn * c0, zeros_i)
    v1 = torch.where(mask, sgn * c1, zeros_i)
    v2 = torch.where(mask, sgn * c2, zeros_i)

    acc.scatter_add_(1, slot, v0)
    acc.scatter_add_(1, slot + 1, v1)
    acc.scatter_add_(1, slot + 2, v2)


def _twoprod_53x53(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact 106-bit binary64 product ``x * y == sgn * (hi54 * 2^q_hi + lo52 * 2^q_lo)``."""
    m_x, e_x = torch.frexp(x)
    m_y, e_y = torch.frexp(y)
    nz = (m_x != 0.0) & (m_y != 0.0) & torch.isfinite(m_x) & torch.isfinite(m_y)

    int53_x = torch.round(m_x * float(1 << 53)).to(torch.int64)
    int53_y = torch.round(m_y * float(1 << 53)).to(torch.int64)
    sgn = torch.sign(int53_x) * torch.sign(int53_y)
    a = int53_x.abs()
    b = int53_y.abs()

    # Exact 106-bit product a * b == (hi54 << 52) + lo52 via 27/26-bit split (max term < 2^55)!
    a_hi = a >> _TWOPROD_LO_BITS
    a_lo = a & _TWOPROD_LO_MASK
    b_hi = b >> _TWOPROD_LO_BITS
    b_lo = b & _TWOPROD_LO_MASK

    p0 = a_lo * b_lo
    p1 = a_hi * b_lo + a_lo * b_hi
    p2 = a_hi * b_hi

    mid = p1 + (p0 >> _TWOPROD_LO_BITS)
    lo52 = (p0 & _TWOPROD_LO_MASK) | ((mid & _TWOPROD_LO_MASK) << _TWOPROD_LO_BITS)
    hi54 = p2 + (mid >> _TWOPROD_LO_BITS)

    e_sum = e_x.to(torch.int64) + e_y.to(torch.int64)
    return hi54, lo52, sgn, e_sum - 54, e_sum - 106, nz


def _entmax15_centered_diff_and_jvp_fp64(
    s: Tensor, s_sum: Tensor, vec64: Tensor, dim: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact exponent-separated ``vec64 - g_bar`` AND Jacobian-vector product ``J @ vec64``.

    Closes P1-1, P1-2, P1-4, P2-B1-2, AND P2-B1-Add1 completely:
    - Constant-cotangent short-circuit returns exact ``(0, 0, 0)`` skipping 123-limb accumulation.
    - NO pre-accumulator ``g_shift`` subtraction and NO 53-bit ``s_sum`` multiplication!
    - Computes exact 123-limb ``sum_{j in S} TwoProd(s_j, g_k) - sum_{j in S} TwoProd(s_j, g_j)``
      so ``fl(sum_j s_j) != sum_j s_j`` NEVER leaks rounding error into exact-zero coordinates!
    - Returns exponent-separated ``(diff_mant, diff_exp, jvp)`` with ``diff_mant in (-1, 1)`` so
      2nd-order HVP NEVER overflows intermediate ``g_diff`` or ``w_diff``!
    """
    support = s > 0.0
    # P1-2 (Pass 8A): detect active-support NaN/±Inf BEFORE is_const or Kulisch so non-finite
    # loss gradients are NEVER silently zeroed (while inactive zero-prob coords remain isolated)!
    nonfinite_act = support & (~torch.isfinite(vec64))
    nonfinite_row = nonfinite_act.any(dim=dim, keepdim=True)
    has_nonfinite = bool(nonfinite_row.any().item())
    g_act = torch.where(support & (~nonfinite_row), vec64, torch.zeros_like(vec64))

    pos_inf = torch.full_like(g_act, float("inf"))
    neg_inf = torch.full_like(g_act, float("-inf"))
    g_min = torch.where(support & (~nonfinite_row), g_act, pos_inf).amin(dim=dim, keepdim=True)
    g_max = torch.where(support & (~nonfinite_row), g_act, neg_inf).amax(dim=dim, keepdim=True)
    is_const = (~nonfinite_row) & (g_min == g_max)
    skip_row = is_const | nonfinite_row
    if bool(skip_row.all().item()):
        zf = torch.zeros_like(vec64)
        zi = torch.zeros(vec64.shape, dtype=torch.int32, device=vec64.device)
        if has_nonfinite:
            nan_t = torch.full_like(vec64, float("nan"))
            nf_out = torch.where(support & nonfinite_row, nan_t, zf)
            return nf_out, zi, nf_out
        return zf, zi, zf

    last_dim = s.ndim - 1
    s_m = s if dim == last_dim else s.movedim(dim, last_dim)
    g_m = g_act if dim == last_dim else g_act.movedim(dim, last_dim)
    ss_m = s_sum if dim == last_dim else s_sum.movedim(dim, last_dim)
    sup_m = support if dim == last_dim else support.movedim(dim, last_dim)
    skip_m = skip_row if dim == last_dim else skip_row.movedim(dim, last_dim)

    lead_shape = s_m.shape[:-1]
    k_size = int(s_m.shape[-1])
    b_flat = int(s_m.numel() // max(k_size, 1))
    if b_flat == 0 or k_size == 0:
        zf = torch.zeros_like(vec64)
        zi = torch.zeros(vec64.shape, dtype=torch.int32, device=vec64.device)
        return zf, zi, zf

    s_2d = s_m.reshape(b_flat, k_size)
    g_2d = g_m.reshape(b_flat, k_size)
    ss_1d = ss_m.reshape(b_flat)
    sup_2d = sup_m.reshape(b_flat, k_size)
    skip_1d = skip_m.reshape(b_flat)

    active_row_idx = torch.nonzero(~skip_1d, as_tuple=False).squeeze(-1)
    if active_row_idx.numel() == 0:
        zf = torch.zeros_like(vec64)
        zi = torch.zeros(vec64.shape, dtype=torch.int32, device=vec64.device)
        if has_nonfinite:
            nan_t = torch.full_like(vec64, float("nan"))
            nf_out = torch.where(support & nonfinite_row, nan_t, zf)
            return nf_out, zi, nf_out
        return zf, zi, zf
    if active_row_idx.numel() < b_flat:
        s_work = s_2d.index_select(0, active_row_idx)
        g_work = g_2d.index_select(0, active_row_idx)
        ss_work = ss_1d.index_select(0, active_row_idx)
        sup_work = sup_2d.index_select(0, active_row_idx)
    else:
        active_row_idx = None
        s_work, g_work, ss_work, sup_work = s_2d, g_2d, ss_1d, sup_2d

    b_work = int(s_work.shape[0])
    hi54_s, lo52_s, sgn_s, q_hi_s, q_lo_s, nz_s = _twoprod_53x53(s_work, g_work)
    acc_sum = torch.zeros((b_work, _KULISCH_N_SLOTS), dtype=torch.int64, device=s_work.device)
    _kulisch_scatter_54bit(acc_sum, hi54_s, sgn_s, q_hi_s, nz_s & sup_work & (hi54_s != 0))
    _kulisch_scatter_54bit(acc_sum, lo52_s, sgn_s, q_lo_s, nz_s & sup_work & (lo52_s != 0))
    _kulisch_normalize_limbs(acc_sum)

    neg_acc_sum = -acc_sum
    slot_idx = torch.arange(_KULISCH_N_SLOTS, dtype=torch.int64, device=s_work.device)[None, :]
    dmant_work = torch.zeros((b_work, k_size), dtype=torch.float64, device=s_work.device)
    dexp_work = torch.zeros((b_work, k_size), dtype=torch.int32, device=s_work.device)
    jvp_work = torch.zeros((b_work, k_size), dtype=torch.float64, device=s_work.device)

    for k in range(k_size):
        sup_k = sup_work[:, k]
        if not bool(sup_k.any().item()):
            continue
        acc_k = neg_acc_sum.clone()
        # P1-1 (Pass 7A): exact sum_j TwoProd(s_j, g_k) - sum_j TwoProd(s_j, g_j) (zero fl(s_sum))!
        g_k_bcast = g_work[:, k : k + 1].expand_as(s_work)
        hi54_k, lo52_k, sgn_k, q_hi_k, q_lo_k, nz_k = _twoprod_53x53(s_work, g_k_bcast)
        act_k = nz_k & sup_work & sup_k[:, None]
        _kulisch_scatter_54bit(acc_k, hi54_k, sgn_k, q_hi_k, act_k & (hi54_k != 0))
        _kulisch_scatter_54bit(acc_k, lo52_k, sgn_k, q_lo_k, act_k & (lo52_k != 0))

        _kulisch_normalize_limbs(acc_k)
        is_neg = acc_k[:, _KULISCH_N_SLOTS - 1] < 0
        if bool(is_neg.any().item()):
            acc_k = torch.where(is_neg[:, None], -acc_k, acc_k)
            _kulisch_normalize_limbs(acc_k)

        top = torch.where(acc_k > 0, slot_idx, torch.full_like(slot_idx, -1)).amax(dim=1)
        has_val = (top >= 0) & sup_k

        t0 = top.clamp(min=0)
        t1 = (top - 1).clamp(min=0)
        t2 = (top - 2).clamp(min=0)
        l0 = acc_k.gather(1, t0[:, None]).squeeze(1).to(torch.float64)
        l1 = torch.where(top >= 1, acc_k.gather(1, t1[:, None]).squeeze(1), 0).to(torch.float64)
        l2 = torch.where(top >= 2, acc_k.gather(1, t2[:, None]).squeeze(1), 0).to(torch.float64)

        mant = l0 + l1 * float(2.0**-28) + l2 * float(2.0**-56)
        exp_out = (_KULISCH_E_BASE + _KULISCH_RADIX_BITS * t0).to(torch.int32)
        out_sign = torch.where(is_neg, -1.0, 1.0)

        # P1-2 (Pass 7A): keep diff in overflow-free exponent-separated (mant in (-1,1), exp_i32)!
        m_div, e_div = torch.frexp(out_sign * (mant / ss_work))
        zeros_f = torch.zeros_like(m_div)
        zeros_i = torch.zeros_like(exp_out)
        dmant_work[:, k] = torch.where(has_val, m_div, zeros_f)
        dexp_work[:, k] = torch.where(has_val, exp_out + e_div.to(torch.int32), zeros_i)

        jvp_abs = torch.ldexp((s_work[:, k] / ss_work) * mant, exp_out)
        jvp_work[:, k] = torch.where(has_val, out_sign * jvp_abs, zeros_f)

    if active_row_idx is not None:
        dmant_2d = torch.zeros((b_flat, k_size), dtype=torch.float64, device=s_work.device)
        dexp_2d = torch.zeros((b_flat, k_size), dtype=torch.int32, device=s_work.device)
        jvp_2d = torch.zeros((b_flat, k_size), dtype=torch.float64, device=s_work.device)
        dmant_2d.index_copy_(0, active_row_idx, dmant_work)
        dexp_2d.index_copy_(0, active_row_idx, dexp_work)
        jvp_2d.index_copy_(0, active_row_idx, jvp_work)
    else:
        dmant_2d, dexp_2d, jvp_2d = dmant_work, dexp_work, jvp_work

    dmant_m = dmant_2d.reshape(*lead_shape, k_size)
    dexp_m = dexp_2d.reshape(*lead_shape, k_size)
    jvp_m = jvp_2d.reshape(*lead_shape, k_size)
    if dim != last_dim:
        dmant_m = dmant_m.movedim(last_dim, dim)
        dexp_m = dexp_m.movedim(last_dim, dim)
        jvp_m = jvp_m.movedim(last_dim, dim)
    if has_nonfinite:
        nan_t = torch.full_like(jvp_m, float("nan"))
        nf_act_out = support & nonfinite_row
        dmant_m = torch.where(nf_act_out, nan_t, dmant_m)
        jvp_m = torch.where(nf_act_out, nan_t, jvp_m)
    return dmant_m, dexp_m, jvp_m


def _entmax15_exact_hvp_proj_fp64(
    s: Tensor, s_sum: Tensor, u_scaled: Tensor, e_out: Tensor, dim: int
) -> Tensor:
    """Exact 123-limb Kulisch ``0.5 * (u_k - (s_k / s_sum) * sum_j u_j) * 2^e_out`` (P2-2).

    Computes the antisymmetric exact numerator ``sum_j TwoProd(s_j, u_k) - sum_j TwoProd(s_k, u_j)``
    with ZERO 53-bit ``s_sum`` or ``u_sum`` rounding, guaranteeing literal ``0.0`` when ``u`` is
    constant on uniform support (even at ``K=10, exp=540``!) and exact simplex conservation.
    """
    support = s > 0.0
    last_dim = s.ndim - 1
    s_m = s if dim == last_dim else s.movedim(dim, last_dim)
    u_m = u_scaled if dim == last_dim else u_scaled.movedim(dim, last_dim)
    ss_m = s_sum if dim == last_dim else s_sum.movedim(dim, last_dim)
    eo_m = e_out if dim == last_dim else e_out.movedim(dim, last_dim)
    sup_m = support if dim == last_dim else support.movedim(dim, last_dim)

    lead_shape = s_m.shape[:-1]
    k_size = int(s_m.shape[-1])
    b_flat = int(s_m.numel() // max(k_size, 1))
    if b_flat == 0 or k_size == 0:
        return torch.zeros_like(u_scaled)

    s_2d = s_m.reshape(b_flat, k_size)
    u_2d = u_m.reshape(b_flat, k_size)
    ss_1d = ss_m.reshape(b_flat)
    eo_1d = eo_m.reshape(b_flat)
    sup_2d = sup_m.reshape(b_flat, k_size)

    slot_idx = torch.arange(_KULISCH_N_SLOTS, dtype=torch.int64, device=s_2d.device)[None, :]
    out_2d = torch.zeros((b_flat, k_size), dtype=torch.float64, device=s_2d.device)

    for k in range(k_size):
        sup_k = sup_2d[:, k]
        if not bool(sup_k.any().item()):
            continue
        acc_k = torch.zeros((b_flat, _KULISCH_N_SLOTS), dtype=torch.int64, device=s_2d.device)
        # Positive term: +sum_{j in S} TwoProd(s_j, u_k)
        u_k_b = u_2d[:, k : k + 1].expand_as(s_2d)
        hi_p, lo_p, sgn_p, qh_p, ql_p, nz_p = _twoprod_53x53(s_2d, u_k_b)
        act_p = nz_p & sup_2d & sup_k[:, None]
        _kulisch_scatter_54bit(acc_k, hi_p, sgn_p, qh_p, act_p & (hi_p != 0))
        _kulisch_scatter_54bit(acc_k, lo_p, sgn_p, ql_p, act_p & (lo_p != 0))
        # Negative term: -sum_{j in S} TwoProd(s_k, u_j)
        s_k_b = s_2d[:, k : k + 1].expand_as(u_2d)
        hi_n, lo_n, sgn_n, qh_n, ql_n, nz_n = _twoprod_53x53(s_k_b, u_2d)
        act_n = nz_n & sup_2d & sup_k[:, None]
        _kulisch_scatter_54bit(acc_k, hi_n, -sgn_n, qh_n, act_n & (hi_n != 0))
        _kulisch_scatter_54bit(acc_k, lo_n, -sgn_n, ql_n, act_n & (lo_n != 0))

        _kulisch_normalize_limbs(acc_k)
        is_neg = acc_k[:, _KULISCH_N_SLOTS - 1] < 0
        if bool(is_neg.any().item()):
            acc_k = torch.where(is_neg[:, None], -acc_k, acc_k)
            _kulisch_normalize_limbs(acc_k)

        top = torch.where(acc_k > 0, slot_idx, torch.full_like(slot_idx, -1)).amax(dim=1)
        has_val = (top >= 0) & sup_k
        t0 = top.clamp(min=0)
        t1 = (top - 1).clamp(min=0)
        t2 = (top - 2).clamp(min=0)
        l0 = acc_k.gather(1, t0[:, None]).squeeze(1).to(torch.float64)
        l1 = torch.where(top >= 1, acc_k.gather(1, t1[:, None]).squeeze(1), 0).to(torch.float64)
        l2 = torch.where(top >= 2, acc_k.gather(1, t2[:, None]).squeeze(1), 0).to(torch.float64)

        mant = l0 + l1 * float(2.0**-28) + l2 * float(2.0**-56)
        exp_k = _KULISCH_E_BASE + _KULISCH_RADIX_BITS * t0
        tot_exp = (exp_k + eo_1d.to(torch.int64)).clamp(min=-3000, max=3000).to(torch.int32)
        out_sign = torch.where(is_neg, -1.0, 1.0)
        val_k = out_sign * torch.ldexp(0.5 * (mant / ss_1d), tot_exp)
        out_2d[:, k] = torch.where(has_val, val_k, torch.zeros_like(val_k))

    out_m = out_2d.reshape(*lead_shape, k_size)
    return out_m if dim == last_dim else out_m.movedim(last_dim, dim)


class _Entmax15VJPFunction(torch.autograd.Function):
    """Exact differentiable 1.5-entmax VJP ``(logits, g64) -> J(logits) @ g64`` (P1-5 & P1-2).

    Supports BOTH:
    - Forward-mode ``torch.autograd.functional.jvp`` (differentiating w.r.t. ``g64`` via symmetric
      exact 106-bit TwoProd Kulisch ``J(s) @ w``), AND
    - Exact overflow-free second-order Hessian-vector products / ``torch.autograd.gradgradcheck``
      w.r.t. ``logits`` via exponent-separated ``(diff_mant, diff_exp)`` shifted by row-max
      exponent prior to ``0.5 * (u - (s / s_sum) * sum(u))`` and a single final ``ldexp``!
    """

    @staticmethod
    def forward(ctx: Any, logits: Tensor, g64: Tensor, p64: Tensor, dim: int) -> Tensor:
        s = torch.sqrt(torch.clamp(p64, min=0.0))
        s_sum = s.sum(dim=dim, keepdim=True)
        g_dmant, g_dexp, jvp = _entmax15_centered_diff_and_jvp_fp64(s, s_sum, g64, dim)
        ctx.dim = dim
        ctx.orig_dtype = logits.dtype
        ctx.save_for_backward(s, s_sum, g_dmant, g_dexp)
        return jvp

    @staticmethod
    def backward(ctx: Any, grad_v: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
        (s, s_sum, g_dmant, g_dexp) = ctx.saved_tensors
        dim = ctx.dim
        w64 = grad_v.to(dtype=torch.float64)
        w_dmant, w_dexp, grad_g = _entmax15_centered_diff_and_jvp_fp64(s, s_sum, w64, dim)

        grad_z: Tensor | None = None
        if ctx.needs_input_grad[0]:
            support = s > 0.0
            nf_row_2nd = (support & ((~torch.isfinite(w_dmant)) | (~torch.isfinite(g_dmant)))).any(
                dim=dim, keepdim=True
            )
            has_nf_2nd = bool(nf_row_2nd.any().item())
            safe_sup = support & (~nf_row_2nd)
            u_mant = torch.where(safe_sup, w_dmant * g_dmant, torch.zeros_like(w_dmant))
            u_nz = safe_sup & (u_mant != 0.0)
            neg_big = torch.full_like(w_dexp, -100_000, dtype=torch.int64)
            u_exp = torch.where(u_nz, w_dexp.to(torch.int64) + g_dexp.to(torch.int64), neg_big)
            has_any = u_nz.any(dim=dim, keepdim=True)
            e_max = u_exp.amax(dim=dim, keepdim=True)
            shift = (u_exp - e_max).clamp(min=-1100, max=0).to(torch.int32)
            u_scaled = torch.where(u_nz, torch.ldexp(u_mant, shift), torch.zeros_like(u_mant))
            e_out = torch.where(has_any, e_max, torch.zeros_like(e_max)).clamp(min=-3000, max=3000)
            grad_z64 = _entmax15_exact_hvp_proj_fp64(s, s_sum, u_scaled, e_out, dim)
            if has_nf_2nd:
                nan_z = torch.full_like(grad_z64, float("nan"))
                grad_z64 = torch.where(support & nf_row_2nd, nan_z, grad_z64)
            grad_z = grad_z64.to(dtype=ctx.orig_dtype)

        grad_g_out = grad_g if ctx.needs_input_grad[1] else None
        return grad_z, grad_g_out, None, None


class _Entmax15Function(torch.autograd.Function):
    """Exact closed-form 1.5-entmax (Peters, Niculae, & Martins, ACL 2019) with FP64 kernel.

    Forward:
      - Shift-by-max prevents overflow for arbitrary large logits (``|z| ~ 1e300``).
      - Vectorized Chan-Welford strictly non-negative prefix variance ``S_k`` eliminates
        catastrophic cancellation in ``tau_k = mu_k - sqrt((1 - S_k) / k)``.
    Backward:
      - Exact differentiable VJP ``_Entmax15VJPFunction`` when higher-order grads are active
        (preserving BOTH exact exponent-safe ``torch.autograd.functional.jvp`` AND exact
        second-order ``d(VJP)/dz`` / ``torch.autograd.gradgradcheck``, P1-5).
      - Exact unshifted 106-bit TwoProd 123-limb Kulisch centered-numerator reduction (P1-4,
        P2-B1-2, P2-B1-Add1) with constant-cotangent short-circuit.
    """

    @staticmethod
    def forward(ctx: Any, logits: Tensor, dim: int = -1) -> Tensor:
        if logits.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"entmax15 requires IEEE FP32/FP64, got {logits.dtype}")
        if not bool(torch.isfinite(logits).all().item()):
            raise ValueError("NON-FINITE logits passed to entmax15")

        orig_dtype = logits.dtype
        norm_dim = dim if dim >= 0 else logits.ndim + dim
        if norm_dim < 0 or norm_dim >= logits.ndim:
            raise ValueError(f"dim={dim} out of range for shape {tuple(logits.shape)}")

        z64 = logits.to(dtype=torch.float64)
        if norm_dim != z64.ndim - 1:
            z64 = z64.movedim(norm_dim, -1)

        k_size = z64.shape[-1]
        if k_size == 1:
            p64 = torch.ones_like(z64)
        else:
            u = 0.5 * z64
            u_max = u.amax(dim=-1, keepdim=True)
            u_shift = u - u_max
            u_sorted, _ = torch.sort(u_shift, dim=-1, descending=True)

            ks = torch.arange(1, k_size + 1, dtype=torch.float64, device=z64.device)
            csum = torch.cumsum(u_sorted, dim=-1)
            mu = csum / ks

            diff = u_sorted[..., 1:] - mu[..., :-1]
            w_step = (ks[:-1] / ks[1:]) * (diff * diff)
            s_k = torch.cat(
                [torch.zeros_like(u_sorted[..., :1]), torch.cumsum(w_step, dim=-1)],
                dim=-1,
            )

            disc = torch.clamp(1.0 - s_k, min=0.0)
            tau_all = mu - torch.sqrt(disc / ks)

            support_ok = (s_k < 1.0) & (u_sorted > tau_all)
            support_ok[..., 0] = True
            support_prefix = torch.cumprod(support_ok.to(dtype=torch.int64), dim=-1)
            k_star_idx = support_prefix.sum(dim=-1, keepdim=True) - 1
            tau = torch.gather(tau_all, dim=-1, index=k_star_idx)

            s = torch.clamp(u_shift - tau, min=0.0)
            p64 = s * s
            p_sum = p64.sum(dim=-1, keepdim=True)
            p64 = p64 / torch.clamp(p_sum, min=1e-30)

        if norm_dim != logits.ndim - 1:
            p64 = p64.movedim(-1, norm_dim)

        ctx.dim = norm_dim
        ctx.orig_dtype = orig_dtype
        ctx.save_for_backward(logits, p64)
        return p64.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        (logits, p64) = ctx.saved_tensors
        dim = ctx.dim
        g64 = grad_output.to(dtype=torch.float64)

        if torch.is_grad_enabled() and (grad_output.requires_grad or logits.requires_grad):
            grad_in: Tensor = _Entmax15VJPFunction.apply(logits, g64, p64, dim)
            return grad_in.to(dtype=ctx.orig_dtype), None

        s = torch.sqrt(torch.clamp(p64, min=0.0))
        s_sum = s.sum(dim=dim, keepdim=True)  # Guaranteed >= 1.0 since sum(p) == 1 and p in [0,1]!
        _, _, grad_in = _entmax15_centered_diff_and_jvp_fp64(s, s_sum, g64, dim)
        return grad_in.to(dtype=ctx.orig_dtype), None


def entmax15(logits: Tensor, dim: int = -1) -> Tensor:
    """Exact FP64-stabilized differentiable ``1.5-entmax`` sparse simplex projection."""
    out: Tensor = _Entmax15Function.apply(logits, dim)
    return out


class _RealMLPSmoothClipFunction(torch.autograd.Function):
    """Overflow/underflow-free ``x / sqrt(1 + (x/c)^2)`` with dimensionless-slope backward.

    Closes P2-B1-Add3, P2-B1-New2, AND P2-B1-1:
    - Forward: ``x / hypot(1, x/c)`` for ``|x| <= c`` and ``sign(x) * c / hypot(1, c/x)`` for
      ``|x| > c`` (exact ``1e-100`` at ``bound=1e308``, exact ``±0.5`` at ``±1e308, bound=0.5``).
    - Backward: dimensionless analytical slope ``1 / hypot(1, x/c)^3`` for ``|x| <= c`` and
      ``(|c/x| / hypot(1, c/x))^3`` for ``|x| > c``, exact to 53 bits even at subnormal
      ``x = bound = 2^-1074`` (giving exact ``1 / (2*sqrt(2))``)!
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, bound: float) -> Tensor:
        x64 = x.to(dtype=torch.float64)
        c_t = torch.full_like(x64, float(bound))
        ones = torch.ones_like(x64)
        large = x64.abs() > c_t

        x_small = torch.where(large, torch.zeros_like(x64), x64)
        out_small = x_small / torch.hypot(ones, x_small / c_t)

        x_large_safe = torch.where(large, x64, torch.where(x64 >= 0.0, c_t, -c_t))
        sign_large = torch.where(x_large_safe >= 0.0, 1.0, -1.0)
        out_large = sign_large * (c_t / torch.hypot(ones, c_t / x_large_safe))

        ctx.bound = float(bound)
        ctx.orig_dtype = x.dtype
        # P1-3 (Pass 8A): save original x (NOT detached x64 cast!) so 2nd-order autograd
        # remains live in default torch.float32!
        ctx.save_for_backward(x)
        return torch.where(large, out_large, out_small).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        (x,) = ctx.saved_tensors
        x64 = x.to(dtype=torch.float64)
        g64 = grad_output.to(dtype=torch.float64)
        c_t = torch.full_like(x64, ctx.bound)
        ones = torch.ones_like(x64)
        large = x64.abs() > c_t

        # P2-1 (Pass 6A): apply three sequential multiplications against g64 BEFORE cubing
        # ratio_large can underflow (e.g. x=2^400, bound=1, g=2^1000 -> exact 2^-200!).
        u_small = torch.where(large, torch.zeros_like(x64), x64 / c_t)
        inv_h_small = 1.0 / torch.hypot(ones, u_small)
        grad_small = ((g64 * inv_h_small) * inv_h_small) * inv_h_small

        x_large_safe = torch.where(large, x64, torch.where(x64 >= 0.0, c_t, -c_t))
        r_large = (c_t / x_large_safe).abs()
        ratio_large = r_large / torch.hypot(ones, r_large)
        grad_large = ((g64 * ratio_large) * ratio_large) * ratio_large

        grad_in = torch.where(large, grad_large, grad_small)
        return grad_in.to(dtype=ctx.orig_dtype), None


def realmlp_smooth_clip(x: Tensor, bound: float = 3.0) -> Tensor:
    """Smooth outlier clipping ``f(x) = x / sqrt(1 + (x/c)^2)`` (RealMLP, arXiv:2407.04491).

    Bounded in ``(-bound, +bound)`` with strictly positive C-infinity derivatives everywhere,
    computed via dimensionless ratios on both forward and backward branches (exact even at
    ``x = bound = 2^-1074``, ``x = 1e-100, bound = 1e308``, and ``x = ±1e308, bound = 0.5``).
    """
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"realmlp_smooth_clip requires IEEE FP32/FP64, got {x.dtype}")
    if bound <= 0.0 or not math.isfinite(bound):
        raise ValueError(f"bound must be positive finite, got {bound}")
    out: Tensor = _RealMLPSmoothClipFunction.apply(x, float(bound))
    return out


def grande_scaled_softsign(z: Tensor, eps: float = 1e-6) -> Tensor:
    """GRANDE smoothed scaled-softsign split ``0.5 * (z / (1 + sqrt(z^2 + eps^2)) + 1)``.

    C-infinity smooth at ``z = 0`` (exact FP64 gradcheck compatible) with polynomial derivative
    decay ``~ 1 / (2 (1 + |z|)^2) > 0`` avoiding dead gradients on 1929/2008/2020 tail outliers
    (Marton et al., GRANDE, ICLR 2024, arXiv:2309.17130 §3.2).
    """
    if z.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"grande_scaled_softsign requires IEEE FP32/FP64, got {z.dtype}")
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be positive finite, got {eps}")
    z64 = z.to(dtype=torch.float64)
    abs_smooth = torch.hypot(z64, torch.full_like(z64, float(eps)))
    p_right = 0.5 * (z64 / (1.0 + abs_smooth) + 1.0)
    return p_right.to(dtype=z.dtype)


def fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow/underflow-safe branchless per-token RMSNorm in FP64 (exact gradient at ``x=0``).

    Closes P2-B1-3: scales by detached ``s = max(amax(|x|), sqrt(eps))``. Because
    ``(x / s) / sqrt(mean((x / s)^2) + (sqrt(eps) / s)^2) == x / sqrt(mean(x^2) + eps)`` is an
    exact algebraic identity for every constant ``s > 0``:
    - At ``x = 0``, forward is ``0`` and exact analytical derivative is ``w / sqrt(eps)``
      (``1000.0 * w`` for ``eps=1e-6``).
    - At ``|x| = 1e-200``, ``s = sqrt(eps) = 1e-3``, yielding exact representable ``1e-197 * w``
      with zero underflow!
    - At ``|x| = 1e308``, ``s = 1e308``, yielding exact ``1.0 * w`` with zero overflow!
    """
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"fp64_safe_rmsnorm requires IEEE FP32/FP64, got {x.dtype}")
    if weight.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"fp64_safe_rmsnorm weight requires IEEE FP32/FP64, got {weight.dtype}")
    if isinstance(eps, bool) or not isinstance(eps, (int, float, np.floating)):
        raise TypeError(f"eps must be float, got {type(eps).__name__}")
    if isinstance(eps, np.floating) and eps.dtype not in (np.float32, np.float64):
        raise TypeError(f"eps must be IEEE FP32/FP64, got {eps.dtype}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 1e-30:
        raise ValueError(f"eps must be finite >= 1e-30, got {eps_f}")
    from mars_titan.v15.tier_b.narrative_surprise_fusion import (
        _fp64_safe_rmsnorm as _nsf_fp64_safe_rmsnorm,
    )

    return _nsf_fp64_safe_rmsnorm(x, weight, eps=eps_f).to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Differentiable Oblivious Decision Tree Residual Branch (Mejora A — Part 2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObliviousTreeBranchConfig:
    """Configuration for ``DifferentiableObliviousTreeBranch`` (NODE + Single-Zero W_out=0)."""

    hidden_dim: int = 128
    tabular_dim: int | None = None
    gbdt_pred_dim: int = 0
    gbdt_leaf_dim: int = 0
    n_trees: int = 8
    tree_depth: int = 4
    tree_out_dim: int = 64
    feature_temperature: float = 1.0
    split_mode: Literal["entmax15", "softsign", "sigmoid"] = "entmax15"
    min_split_scale: float = 0.25
    use_input_rmsnorm: bool = True
    use_realmlp_smooth_clip: bool = False
    smooth_clip_bound: float = 3.0
    tabm_k: int = 0
    enabled: bool = True
    init_seed: int = 1501

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_dim, (bool, Enum))
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim < 4
        ):
            raise ValueError(f"hidden_dim must be int >= 4, got {self.hidden_dim!r}")
        if self.tabular_dim is not None and (
            isinstance(self.tabular_dim, (bool, Enum))
            or not isinstance(self.tabular_dim, int)
            or self.tabular_dim < 1
        ):
            raise ValueError(f"tabular_dim must be int >= 1, got {self.tabular_dim!r}")
        if self.gbdt_pred_dim < 0 or self.gbdt_leaf_dim < 0:
            raise ValueError("gbdt_pred_dim and gbdt_leaf_dim must be >= 0")
        if self.n_trees < 1 or self.tree_depth < 1 or self.tree_depth > 8:
            raise ValueError(
                f"n_trees must be >= 1 and tree_depth in [1, 8], "
                f"got n_trees={self.n_trees}, tree_depth={self.tree_depth}"
            )
        if self.tree_out_dim < 4:
            raise ValueError(f"tree_out_dim must be >= 4, got {self.tree_out_dim}")
        if (
            not math.isfinite(self.feature_temperature)
            or self.feature_temperature < _MIN_TEMP_OR_SCALE
            or self.feature_temperature > _MAX_TEMP_OR_SCALE
        ):
            raise ValueError(
                f"feature_temperature must lie in [{_MIN_TEMP_OR_SCALE}, {_MAX_TEMP_OR_SCALE}], "
                f"got {self.feature_temperature!r}"
            )
        if self.split_mode not in ("entmax15", "softsign", "sigmoid"):
            raise ValueError(
                f"split_mode must be 'entmax15', 'softsign', or 'sigmoid', got {self.split_mode!r}"
            )
        if (
            not math.isfinite(self.min_split_scale)
            or self.min_split_scale < _MIN_TEMP_OR_SCALE
            or self.min_split_scale > _MAX_TEMP_OR_SCALE
        ):
            raise ValueError(
                f"min_split_scale must lie in [{_MIN_TEMP_OR_SCALE}, {_MAX_TEMP_OR_SCALE}], "
                f"got {self.min_split_scale!r}"
            )
        if self.smooth_clip_bound <= 0.0 or not math.isfinite(self.smooth_clip_bound):
            raise ValueError("smooth_clip_bound must be positive finite")
        if (
            isinstance(self.tabm_k, (bool, Enum))
            or not isinstance(self.tabm_k, int)
            or self.tabm_k < 0
        ):
            raise ValueError(f"tabm_k must be non-negative int, got {self.tabm_k!r}")
        for b_name, b_val in (
            ("use_input_rmsnorm", self.use_input_rmsnorm),
            ("use_realmlp_smooth_clip", self.use_realmlp_smooth_clip),
            ("enabled", self.enabled),
        ):
            if not isinstance(b_val, bool):
                raise TypeError(f"{b_name} must be strict bool, got {type(b_val).__name__}")


@dataclass(frozen=True)
class ObliviousTreeAux:
    """Auxiliary diagnostic tensors returned when ``return_aux=True``."""

    delta: Tensor
    leaf_probs: Tensor  # (..., n_trees, 2**tree_depth)
    feature_weights: Tensor  # (n_trees, tree_depth, total_tree_in_dim)


class DifferentiableObliviousTreeBranch(nn.Module):
    """FP32/FP64-safe Differentiable Oblivious Decision Tree residual branch (NODE + Single-Zero).

    Injects a clean axis-aligned, sparse-split tabular & purged-GBDT anchor into any hidden state
    ``(..., hidden_dim)`` inside ``F1``–``F5`` and their internal variations:
    - ``enabled=False``: exact ``0.000e+00`` identity bypass (returns ``hidden`` untouched).
    - Isolated init RNG: weight initialization uses ``torch.random.fork_rng`` +
      ``torch.default_generator.manual_seed(init_seed)``, preserving global RNG bit-for-bit.
    - Single-Zero ``w_out = 0``: step-0 residual perturbation is exact ``0.000e+00`` while
      internal tree & anchor weights are non-zero so step-0 ``dL/dw_out`` and step-1 internal
      tree gradients are 100% live and finite (zero FM-5 double-zero deadlock!).
    - Strictly point-wise per token: ``0.000e+00`` cross-market FM-8 or cross-time leakage!
    """

    def __init__(self, config: ObliviousTreeBranchConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        cfg = config if config is not None else ObliviousTreeBranchConfig(**kwargs)
        self.config = cfg
        self.hidden_dim = int(cfg.hidden_dim)
        self.tabular_dim = int(cfg.hidden_dim if cfg.tabular_dim is None else cfg.tabular_dim)
        self.gbdt_pred_dim = int(cfg.gbdt_pred_dim)
        self.gbdt_leaf_dim = int(cfg.gbdt_leaf_dim)
        self.gbdt_total_dim = self.gbdt_pred_dim + self.gbdt_leaf_dim
        self.total_tree_in_dim = self.tabular_dim + self.gbdt_total_dim
        self.n_trees = int(cfg.n_trees)
        self.tree_depth = int(cfg.tree_depth)
        self.n_leaves = 1 << self.tree_depth
        self.tree_out_dim = int(cfg.tree_out_dim)
        self.feature_temperature = float(cfg.feature_temperature)
        self.split_mode = cfg.split_mode
        self.min_split_scale = float(cfg.min_split_scale)
        self.use_input_rmsnorm = bool(cfg.use_input_rmsnorm)
        self.use_realmlp_smooth_clip = bool(cfg.use_realmlp_smooth_clip)
        self.smooth_clip_bound = float(cfg.smooth_clip_bound)
        self.tabm_k = int(cfg.tabm_k)
        self.enabled = bool(cfg.enabled)

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.default_generator.manual_seed(int(cfg.init_seed))

            self.input_norm_weight = nn.Parameter(
                torch.ones(self.total_tree_in_dim, dtype=torch.float32)
            )
            self.tabm_r1: nn.Parameter | None = (
                nn.Parameter(torch.empty(self.tabm_k, self.total_tree_in_dim, dtype=torch.float32))
                if self.tabm_k > 0
                else None
            )
            self.feature_selection_logits = nn.Parameter(
                torch.empty(
                    self.n_trees, self.tree_depth, self.total_tree_in_dim, dtype=torch.float32
                )
            )
            self.split_thresholds = nn.Parameter(
                torch.empty(self.n_trees, self.tree_depth, dtype=torch.float32)
            )
            self.split_log_scales = nn.Parameter(
                torch.full((self.n_trees, self.tree_depth), 0.75, dtype=torch.float32)
            )
            self.leaf_responses = nn.Parameter(
                torch.empty(self.n_trees, self.n_leaves, self.tree_out_dim, dtype=torch.float32)
            )
            self.gbdt_anchor_proj: nn.Linear | None = (
                nn.Linear(self.gbdt_total_dim, self.tree_out_dim, bias=False, dtype=torch.float32)
                if self.gbdt_total_dim > 0
                else None
            )
            self.pre_out_norm_weight = nn.Parameter(
                torch.ones(self.tree_out_dim, dtype=torch.float32)
            )
            self.w_out = nn.Linear(
                self.tree_out_dim, self.hidden_dim, bias=False, dtype=torch.float32
            )
            self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize non-zero internal oblivious trees & anchor and Single-Zero ``w_out=0``."""
        with torch.no_grad():
            nn.init.normal_(self.feature_selection_logits, mean=0.0, std=0.25)
            nn.init.normal_(self.split_thresholds, mean=0.0, std=0.15)
            self.split_log_scales.fill_(0.75)
            nn.init.normal_(
                self.leaf_responses,
                mean=0.0,
                std=0.25 / math.sqrt(float(self.tree_out_dim)),
            )
            if self.gbdt_anchor_proj is not None:
                nn.init.normal_(
                    self.gbdt_anchor_proj.weight,
                    mean=0.0,
                    std=0.25 / math.sqrt(float(self.gbdt_total_dim)),
                )
            self.input_norm_weight.fill_(1.0)
            if self.tabm_r1 is not None:
                nn.init.normal_(self.tabm_r1, mean=1.0, std=0.08)
            self.pre_out_norm_weight.fill_(1.0)
            nn.init.zeros_(self.w_out.weight)

    def set_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError(f"enabled must be strict bool, got {type(enabled).__name__}")
        self.enabled = enabled

    @staticmethod
    def _validate_ieee_finite(tensor: Tensor, name: str) -> None:
        if tensor.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"{name} violates strict IEEE FP32/FP64 policy, got {tensor.dtype}")
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(
                f"NON-FINITE tensor passed to DifferentiableObliviousTreeBranch: {name}"
            )

    def _assemble_tree_input(
        self,
        *,
        hidden: Tensor,
        tabular_features: Tensor | None,
        gbdt_oof_pred: Tensor | None,
        gbdt_leaf_embedding: Tensor | None,
        gbdt_valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        prefix_shape = hidden.shape[:-1]
        dtype = hidden.dtype
        device = hidden.device

        if tabular_features is None:
            if self.tabular_dim != self.hidden_dim:
                raise ValueError(
                    f"tabular_features is required when tabular_dim ({self.tabular_dim}) != "
                    f"hidden_dim ({self.hidden_dim})"
                )
            tab = hidden
        else:
            self._validate_ieee_finite(tabular_features, "tabular_features")
            if tuple(tabular_features.shape) != (*prefix_shape, self.tabular_dim):
                raise ValueError(
                    f"tabular_features shape {tuple(tabular_features.shape)} != "
                    f"expected {(*prefix_shape, self.tabular_dim)}"
                )
            tab = tabular_features.to(device=device, dtype=dtype)
            if not bool(torch.isfinite(tab).all().item()):
                raise ValueError("NON-FINITE tabular_features after narrowing to destination dtype")

        if self.gbdt_total_dim == 0:
            if gbdt_oof_pred is not None or gbdt_leaf_embedding is not None:
                raise ValueError(
                    "Received GBDT teacher tensors but branch configured with "
                    "gbdt_pred_dim=0 and gbdt_leaf_dim=0"
                )
            return tab, None

        # P1-B1-New4: build boolean mask FIRST so inactive entries (e.g. FP64 1e40) are zeroed in
        # their original dtype BEFORE narrowing to FP32, then verify active destination finiteness!
        vm_bool: Tensor | None = None
        if gbdt_valid_mask is not None:
            if tuple(gbdt_valid_mask.shape) != prefix_shape:
                raise ValueError(
                    f"gbdt_valid_mask shape {tuple(gbdt_valid_mask.shape)} != {prefix_shape}"
                )
            vm_bool = (gbdt_valid_mask.to(device=device) != 0).unsqueeze(-1)

        gbdt_parts: list[Tensor] = []
        if self.gbdt_pred_dim > 0:
            if gbdt_oof_pred is None:
                p_t = torch.zeros((*prefix_shape, self.gbdt_pred_dim), dtype=dtype, device=device)
            else:
                self._validate_ieee_finite(gbdt_oof_pred, "gbdt_oof_pred")
                p_in = (
                    gbdt_oof_pred.unsqueeze(-1)
                    if (self.gbdt_pred_dim == 1 and tuple(gbdt_oof_pred.shape) == prefix_shape)
                    else gbdt_oof_pred
                )
                if tuple(p_in.shape) != (*prefix_shape, self.gbdt_pred_dim):
                    raise ValueError(
                        f"gbdt_oof_pred shape {tuple(gbdt_oof_pred.shape)} != "
                        f"expected {(*prefix_shape, self.gbdt_pred_dim)}"
                    )
                p_dev = p_in.to(device=device)
                if vm_bool is not None:
                    p_dev = torch.where(vm_bool, p_dev, torch.zeros_like(p_dev))
                p_t = p_dev.to(dtype=dtype)
                if not bool(torch.isfinite(p_t).all().item()):
                    raise ValueError(
                        "NON-FINITE active gbdt_oof_pred after narrowing to destination dtype"
                    )
            gbdt_parts.append(p_t)

        if self.gbdt_leaf_dim > 0:
            if gbdt_leaf_embedding is None:
                e_t = torch.zeros((*prefix_shape, self.gbdt_leaf_dim), dtype=dtype, device=device)
            else:
                self._validate_ieee_finite(gbdt_leaf_embedding, "gbdt_leaf_embedding")
                if tuple(gbdt_leaf_embedding.shape) != (*prefix_shape, self.gbdt_leaf_dim):
                    raise ValueError(
                        f"gbdt_leaf_embedding shape {tuple(gbdt_leaf_embedding.shape)} != "
                        f"expected {(*prefix_shape, self.gbdt_leaf_dim)}"
                    )
                e_dev = gbdt_leaf_embedding.to(device=device)
                if vm_bool is not None:
                    e_dev = torch.where(vm_bool, e_dev, torch.zeros_like(e_dev))
                e_t = e_dev.to(dtype=dtype)
                if not bool(torch.isfinite(e_t).all().item()):
                    raise ValueError(
                        "NON-FINITE active gbdt_leaf_embedding after narrowing to destination dtype"
                    )
            gbdt_parts.append(e_t)

        gbdt_vec = torch.cat(gbdt_parts, dim=-1)
        return torch.cat([tab, gbdt_vec], dim=-1), gbdt_vec

    def forward(
        self,
        hidden: Tensor,
        *,
        tabular_features: Tensor | None = None,
        gbdt_oof_pred: Tensor | None = None,
        gbdt_leaf_embedding: Tensor | None = None,
        gbdt_valid_mask: Tensor | None = None,
        enabled: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, ObliviousTreeAux]:
        """Inject differentiable oblivious decision tree residual into ``hidden``."""
        assert_strict_ieee_fp32_runtime_policy(device=hidden.device)
        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        if type(return_aux) is not bool:
            raise TypeError(f"return_aux must be strict bool, got {type(return_aux).__name__}")
        is_enabled = self.enabled if enabled is None else enabled
        # P1-B1-New4 & P2-3 (Pass 8A): validate IEEE FP32/FP64 dtype, finiteness & shapes on ALL
        # supplied tensors BEFORE the enabled/disabled bypass!
        self._validate_ieee_finite(hidden, "hidden")
        if hidden.ndim < 2 or hidden.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"hidden must have shape (..., {self.hidden_dim}) with rank >= 2, "
                f"got {tuple(hidden.shape)}"
            )
        prefix_shape = tuple(hidden.shape[:-1])
        if tabular_features is not None:
            self._validate_ieee_finite(tabular_features, "tabular_features")
            if tuple(tabular_features.shape) != (*prefix_shape, self.tabular_dim):
                raise ValueError(
                    f"tabular_features shape {tuple(tabular_features.shape)} != "
                    f"expected {(*prefix_shape, self.tabular_dim)}"
                )
        if gbdt_valid_mask is not None:
            if tuple(gbdt_valid_mask.shape) != prefix_shape:
                raise ValueError(
                    f"gbdt_valid_mask shape {tuple(gbdt_valid_mask.shape)} != {prefix_shape}"
                )
            if gbdt_valid_mask.dtype != torch.bool and gbdt_valid_mask.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise TypeError(
                    "gbdt_valid_mask must have bool or integer dtype (float/NaN rejected), "
                    f"got {gbdt_valid_mask.dtype}"
                )
        if self.gbdt_total_dim == 0:
            if gbdt_oof_pred is not None or gbdt_leaf_embedding is not None:
                raise ValueError(
                    "Received GBDT teacher tensors but branch configured with "
                    "gbdt_pred_dim=0 and gbdt_leaf_dim=0"
                )
        else:
            if gbdt_oof_pred is not None:
                if self.gbdt_pred_dim == 0:
                    raise ValueError(
                        "Received gbdt_oof_pred but branch configured with gbdt_pred_dim=0"
                    )
                self._validate_ieee_finite(gbdt_oof_pred, "gbdt_oof_pred")
                p_shape = tuple(gbdt_oof_pred.shape)
                exp_p = (*prefix_shape, self.gbdt_pred_dim)
                if p_shape != exp_p and not (self.gbdt_pred_dim == 1 and p_shape == prefix_shape):
                    raise ValueError(f"gbdt_oof_pred shape {p_shape} != expected {exp_p}")
            if gbdt_leaf_embedding is not None:
                if self.gbdt_leaf_dim == 0:
                    raise ValueError(
                        "Received gbdt_leaf_embedding but branch configured with gbdt_leaf_dim=0"
                    )
                self._validate_ieee_finite(gbdt_leaf_embedding, "gbdt_leaf_embedding")
                if tuple(gbdt_leaf_embedding.shape) != (*prefix_shape, self.gbdt_leaf_dim):
                    raise ValueError(
                        f"gbdt_leaf_embedding shape {tuple(gbdt_leaf_embedding.shape)} != "
                        f"expected {(*prefix_shape, self.gbdt_leaf_dim)}"
                    )
        if not is_enabled:
            if return_aux:
                empty_probs = hidden.new_zeros((*prefix_shape, self.n_trees, self.n_leaves))
                empty_w = hidden.new_zeros((self.n_trees, self.tree_depth, self.total_tree_in_dim))
                return hidden, ObliviousTreeAux(
                    delta=torch.zeros_like(hidden),
                    leaf_probs=empty_probs,
                    feature_weights=empty_w,
                )
            return hidden

        orig_dtype = hidden.dtype

        z_raw, gbdt_vec = self._assemble_tree_input(
            hidden=hidden,
            tabular_features=tabular_features,
            gbdt_oof_pred=gbdt_oof_pred,
            gbdt_leaf_embedding=gbdt_leaf_embedding,
            gbdt_valid_mask=gbdt_valid_mask,
        )

        z_norm = (
            fp64_safe_rmsnorm(z_raw, self.input_norm_weight.to(device=z_raw.device))
            if self.use_input_rmsnorm
            else z_raw
        )
        if self.use_realmlp_smooth_clip:
            z_norm = realmlp_smooth_clip(z_norm, bound=self.smooth_clip_bound)

        z64 = z_norm.to(dtype=torch.float64)
        # P2-B1-2 & P2-4 (Pass 6A): Halve BEFORE subtracting amax so [-1e308, +1e308] never
        # overflows to -inf, then clamp strictly sub-support tails below -2*temp (exact zero
        # 1.5-entmax support & derivative when post-division gap <= -4.0) before temp scaling!
        raw_logits_64 = self.feature_selection_logits.to(dtype=torch.float64)
        half_diff = 0.5 * raw_logits_64 - 0.5 * raw_logits_64.amax(dim=-1, keepdim=True)
        half_clamped = torch.clamp(half_diff, min=-2.0 * self.feature_temperature)
        feat_logits_64 = (2.0 * half_clamped) / self.feature_temperature
        feat_weights_64 = entmax15(feat_logits_64, dim=-1)
        thresh_64 = self.split_thresholds.to(dtype=torch.float64)
        scale_64 = F.softplus(self.split_log_scales.to(dtype=torch.float64)) + self.min_split_scale
        leaf_resp_64 = self.leaf_responses.to(dtype=torch.float64)

        def _route_trees(z_in_64: Tensor) -> tuple[Tensor, Tensor]:
            proj_feat = torch.einsum("...f,mdf->...md", z_in_64, feat_weights_64)
            split_z = (proj_feat - thresh_64) / scale_64
            if self.split_mode == "entmax15":
                pair_logits = torch.stack([split_z, -split_z], dim=-1)
                choice_probs = entmax15(pair_logits, dim=-1)
            elif self.split_mode == "softsign":
                p_right = grande_scaled_softsign(split_z)
                choice_probs = torch.stack([p_right, 1.0 - p_right], dim=-1)
            else:
                p_right = torch.sigmoid(split_z)
                choice_probs = torch.stack([p_right, 1.0 - p_right], dim=-1)

            lp = choice_probs[..., 0, :]
            for d_idx in range(1, self.tree_depth):
                lp = (lp.unsqueeze(-1) * choice_probs[..., d_idx, :].unsqueeze(-2)).reshape(
                    *lp.shape[:-1], -1
                )
            t_out = torch.einsum("...ml,mlo->...o", lp, leaf_resp_64) / float(self.n_trees)
            return t_out, lp

        if self.tabm_r1 is not None:
            r1_64 = self.tabm_r1.to(device=z64.device, dtype=torch.float64)
            z_ens = z64.unsqueeze(-2) * r1_64
            t_out_k, lp_k = _route_trees(z_ens)
            tree_out_64 = t_out_k.mean(dim=-2)
            leaf_probs = lp_k.mean(dim=-3)
        else:
            tree_out_64, leaf_probs = _route_trees(z64)

        if self.gbdt_anchor_proj is not None and gbdt_vec is not None:
            anchor_w64 = self.gbdt_anchor_proj.weight.to(dtype=torch.float64)
            anchor_64 = F.linear(gbdt_vec.to(dtype=torch.float64), anchor_w64)
            branch_64 = tree_out_64 + anchor_64
        else:
            branch_64 = tree_out_64

        branch_norm = fp64_safe_rmsnorm(
            branch_64,
            self.pre_out_norm_weight.to(device=branch_64.device, dtype=torch.float64),
        )
        w_out_64 = self.w_out.weight.to(dtype=torch.float64)
        delta_64 = F.linear(branch_norm, w_out_64)
        delta = attach_strict_ieee_fp32_backward_guard(delta_64.to(dtype=orig_dtype))
        out = attach_strict_ieee_fp32_backward_guard(hidden + delta)

        if return_aux:
            return out, ObliviousTreeAux(
                delta=delta,
                leaf_probs=leaf_probs.to(dtype=orig_dtype),
                feature_weights=feat_weights_64.to(dtype=orig_dtype),
            )
        return out


# ---------------------------------------------------------------------------
# Tabular + Neural Residual Predictor (Parallel Single-Zero Paths, P1-B1-5)
# ---------------------------------------------------------------------------


class TabularNeuralResidualModel(nn.Module):
    """Combines a neural trunk, ``DifferentiableObliviousTreeBranch``, and GBDT OOF anchor.

    Closes P1-B1-5 via parallel scalar residual paths with AT MOST ONE zero gate per path:
    ``y_hat = anchor + trunk_readout(h) + tree_readout(tree_delta)`` where:
    - ``trunk_readout`` is Single-Zero (``weight=0, bias=0``) when ``use_gbdt_direct_skip=True``
      (exact ``0.000e+00`` step-0 trunk residual, live step-0 ``dL/d(trunk_readout)`` & step-1
      ``dL/d(trunk)``).
    - ``tree_readout`` is NON-ZERO initialized while ``tree_branch.w_out`` is Single-Zero (exact
      ``0.000e+00`` step-0 tree residual, live step-0 ``dL/d(tree_branch.w_out)`` AND live step-1
      internal tree gradients under pure task loss!).
    """

    def __init__(
        self,
        *,
        tabular_dim: int,
        hidden_dim: int = 64,
        gbdt_pred_dim: int = 1,
        gbdt_leaf_dim: int = 16,
        n_trees: int = 8,
        tree_depth: int = 4,
        tree_out_dim: int = 32,
        enable_tree_branch: bool = True,
        use_gbdt_direct_skip: bool = True,
        init_seed: int = 2025,
    ) -> None:
        super().__init__()
        if not isinstance(enable_tree_branch, bool):
            raise TypeError(
                f"enable_tree_branch must be strict bool, got {type(enable_tree_branch).__name__}"
            )
        if not isinstance(use_gbdt_direct_skip, bool):
            raise TypeError(
                "use_gbdt_direct_skip must be strict bool, got "
                f"{type(use_gbdt_direct_skip).__name__}"
            )
        self.tabular_dim = int(tabular_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_gbdt_direct_skip = use_gbdt_direct_skip
        if self.use_gbdt_direct_skip and int(gbdt_pred_dim) > 1:
            raise ValueError(
                "TabularNeuralResidualModel scalar direct skip requires gbdt_pred_dim <= 1, "
                f"got gbdt_pred_dim={gbdt_pred_dim} (pass use_gbdt_direct_skip=False for "
                "multichannel tree GBDT input)"
            )

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.default_generator.manual_seed(int(init_seed))
            self.trunk = nn.Sequential(
                nn.Linear(self.tabular_dim, self.hidden_dim, dtype=torch.float32),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32),
            )
            self.trunk_readout = nn.Linear(self.hidden_dim, 1, dtype=torch.float32)
            self.tree_readout = nn.Linear(self.hidden_dim, 1, bias=False, dtype=torch.float32)
            nn.init.normal_(
                self.tree_readout.weight,
                mean=0.0,
                std=1.0 / math.sqrt(float(self.hidden_dim)),
            )
            if self.use_gbdt_direct_skip:
                # Single-Zero on trunk path ONLY (tree path's single zero is tree_branch.w_out).
                nn.init.zeros_(self.trunk_readout.weight)
                nn.init.zeros_(self.trunk_readout.bias)

        self.tree_branch = DifferentiableObliviousTreeBranch(
            ObliviousTreeBranchConfig(
                hidden_dim=self.hidden_dim,
                tabular_dim=self.tabular_dim,
                gbdt_pred_dim=gbdt_pred_dim,
                gbdt_leaf_dim=gbdt_leaf_dim,
                n_trees=n_trees,
                tree_depth=tree_depth,
                tree_out_dim=tree_out_dim,
                enabled=enable_tree_branch,
                init_seed=init_seed + 17,
            )
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Migrate legacy single ``readout`` checkpoints to parallel scalar paths (New P1-B1-1).

        The pre-Pass-1A wrapper predicted ``anchor + readout(h + tree_delta)`` with
        ``readout = (W, b)``. Because ``W (h + delta) + b == (W h + b) + W delta`` exactly in
        real arithmetic, the legacy weight is copied to BOTH ``trunk_readout.weight`` and
        ``tree_readout.weight`` and the legacy bias to ``trunk_readout.bias`` (prediction parity
        up to floating-point re-association), so strict loading of legacy checkpoints succeeds
        without discarding the trained readout.
        """
        w_key = prefix + "readout.weight"
        b_key = prefix + "readout.bias"
        current_readout_keys = (
            prefix + "trunk_readout.weight",
            prefix + "trunk_readout.bias",
            prefix + "tree_readout.weight",
        )
        has_legacy = (w_key in state_dict) or (b_key in state_dict)
        has_current = any(k in state_dict for k in current_readout_keys)
        # P1-B1-New1: raise IMMEDIATELY on ANY overlap between legacy and current readout keys
        # BEFORE PyTorch recurses into child modules so live parameters remain 100% untouched!
        if has_legacy and has_current:
            raise RuntimeError(
                f"Ambiguous hybrid readout checkpoint at prefix {prefix!r}: cannot mix legacy "
                "readout.{weight,bias} with trunk_readout/tree_readout keys"
            )
        if w_key in state_dict and not has_current:
            w_legacy = state_dict.pop(w_key)
            if tuple(w_legacy.shape) != (1, self.hidden_dim):
                raise ValueError(
                    f"Legacy readout.weight shape {tuple(w_legacy.shape)} != (1, {self.hidden_dim})"
                )
            state_dict[prefix + "trunk_readout.weight"] = w_legacy.detach().clone()
            state_dict[prefix + "tree_readout.weight"] = w_legacy.detach().clone()
            if b_key in state_dict:
                state_dict[prefix + "trunk_readout.bias"] = state_dict.pop(b_key).detach().clone()
            else:
                state_dict[prefix + "trunk_readout.bias"] = torch.zeros(
                    1, dtype=w_legacy.dtype, device=w_legacy.device
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        tabular_features: Tensor,
        *,
        gbdt_oof_pred: Tensor | None = None,
        gbdt_leaf_embedding: Tensor | None = None,
        gbdt_valid_mask: Tensor | None = None,
    ) -> Tensor:
        assert_strict_ieee_fp32_runtime_policy(device=tabular_features.device)
        if tabular_features.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"Expected IEEE FP32/FP64 features, got {tabular_features.dtype}")
        if tabular_features.ndim < 2 or tabular_features.shape[-1] != self.tabular_dim:
            raise ValueError(
                f"tabular_features must have shape (..., {self.tabular_dim}) with rank >= 2, "
                f"got {tuple(tabular_features.shape)}"
            )
        if not bool(torch.isfinite(tabular_features).all().item()):
            raise ValueError("NON-FINITE tabular_features rejected by TabularNeuralResidualModel")
        prefix_shape = tuple(tabular_features.shape[:-1])
        # P1-B1-New4 & P2-3 (Pass 7A): validate exact sample dimensions & mask dtype BEFORE bypass!
        if gbdt_valid_mask is not None:
            if tuple(gbdt_valid_mask.shape) != prefix_shape:
                raise ValueError(
                    f"gbdt_valid_mask shape {tuple(gbdt_valid_mask.shape)} != expected "
                    f"{prefix_shape}"
                )
            if gbdt_valid_mask.dtype != torch.bool and gbdt_valid_mask.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise TypeError(
                    "gbdt_valid_mask must have bool or integer dtype (float/NaN rejected), "
                    f"got {gbdt_valid_mask.dtype}"
                )
        if self.use_gbdt_direct_skip and gbdt_oof_pred is not None:
            if tuple(gbdt_oof_pred.shape) not in (prefix_shape, (*prefix_shape, 1)):
                raise ValueError(
                    f"gbdt_oof_pred shape {tuple(gbdt_oof_pred.shape)} != expected scalar layout "
                    f"{prefix_shape} or {(*prefix_shape, 1)}"
                )
        dtype = tabular_features.dtype
        l1_w = self.trunk[0].weight.to(dtype=dtype)
        l1_b = self.trunk[0].bias.to(dtype=dtype)
        l2_w = self.trunk[2].weight.to(dtype=dtype)
        l2_b = self.trunk[2].bias.to(dtype=dtype)
        h = F.linear(F.silu(F.linear(tabular_features, l1_w, l1_b)), l2_w, l2_b)

        _h_fused, aux = self.tree_branch(
            h,
            tabular_features=tabular_features,
            gbdt_oof_pred=gbdt_oof_pred,
            gbdt_leaf_embedding=gbdt_leaf_embedding,
            gbdt_valid_mask=gbdt_valid_mask,
            return_aux=True,
        )
        trunk_resid = F.linear(
            h,
            self.trunk_readout.weight.to(dtype=dtype),
            self.trunk_readout.bias.to(dtype=dtype),
        ).squeeze(-1)
        tree_resid = F.linear(
            aux.delta,
            self.tree_readout.weight.to(dtype=dtype),
        ).squeeze(-1)
        resid = trunk_resid + tree_resid

        if self.use_gbdt_direct_skip and gbdt_oof_pred is not None:
            if gbdt_oof_pred.dtype not in (torch.float32, torch.float64):
                raise TypeError(f"gbdt_oof_pred requires IEEE FP32/FP64, got {gbdt_oof_pred.dtype}")
            p_raw = (
                gbdt_oof_pred.squeeze(-1)
                if gbdt_oof_pred.ndim == len(prefix_shape) + 1
                else gbdt_oof_pred
            ).to(device=resid.device)
            if not bool(torch.isfinite(p_raw).all().item()):
                raise ValueError("NON-FINITE gbdt_oof_pred rejected by TabularNeuralResidualModel")
            if gbdt_valid_mask is not None:
                vm_b = gbdt_valid_mask.to(device=resid.device) != 0
                p_raw = torch.where(vm_b, p_raw, torch.zeros_like(p_raw))
            anchor = p_raw.to(dtype=resid.dtype)
            if not bool(torch.isfinite(anchor).all().item()):
                raise ValueError(
                    "NON-FINITE active gbdt_oof_pred after narrowing to destination dtype"
                )
            return attach_strict_ieee_fp32_backward_guard(anchor + resid)
        return attach_strict_ieee_fp32_backward_guard(resid)

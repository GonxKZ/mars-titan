"""Clean-room V15 Tier A Cross-Sectional Selective Sparse Attention (``CS-SSA`` / ``v15_k11``).

Implements the dual-law cross-sectional sparse attention architecture (§18.3.2):
- Hard ``FM-8`` pre-summary partitioning by ``(market_id, instrument_type)`` BEFORE any
  centroid, landmark, or candidate selection (zero cross-market / portfolio-vs-stock leak!).
- Canonical ``asset_uid ASC`` ordering inside every partition + deterministic lexicographic
  ``(score DESC, asset_uid ASC)`` tie-break guaranteeing **exact ``0.000e+00`` permutation
  equivariance** even under identical tied scores and FP32 non-associativity.
- Branch A: Unconditional ``M = 64`` (configurable: ``M_struct + M_learn``) Macro/Liquidity/
  Sector + Orthogonal Learned Landmarks with ``g_land >= 0.10`` (eliminating systemic crash
  ``rho -> 1`` contagion blindness).
- Branch B: Subquadratic 2-stage block indexer (``N <= 16,384``) / radix-8 centroid tree
  (``N > 16,384``) with asymmetric bilinear scoring (``W_q_idx != W_k_idx``) + separate
  softmaxes for ``K_lead`` strictly lagged leaders (``tau in {1, 2, 5}``) and ``K_peer``
  contemporaneous peers, differentiable log-sigmoid route injection, and Aux-Loss-Free bias.
- Strict FP32 compute + FP64 softcap/online softmax + Knuth ``TwoSum`` accumulation
  (``max_abs_err <= 1e-6 * max(1, ||V||_inf)`` vs FP64 reference).
- Single-Zero ``W_out = 0`` initialization + ``enabled=False => 0.000e+00`` literal parity.
- Scales cleanly to ``N = 10,370`` (historical peak) on CPU FP32 without OOM.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from mars_titan.v15.kernels.ssa_temporal import (
    _assert_ieee_float_tensor,
    _assert_no_mixed_precision_context,
    _assert_strict_fp32_parameters,
    _attach_strict_fp32_backward_guard,
    _is_cuda_stream_capturing,
    dense_masked_attention_fp64_reference,
    gathered_attention_fp64_reference,
    tiled_fp32_fp64_softmax_twosum_attn,
    tiled_fp32_fp64_softmax_twosum_gathered_attn,
)

# P0-10: Sentinel bounds rejecting INT64_MIN / NumPy NaT (-2^63) and overflow sentinels (>= 2^62)
# while permitting ALL valid historical pre-1970 Unix timestamps (1926 = -1.39e18 > -2^62)
# as well as small integer clocks in unit tests.
MIN_VALID_CLOCK_TS_NS: int = -(1 << 62)
MAX_VALID_CLOCK_TS_NS: int = 1 << 62
_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _canonical_nonneg_fm8_pair_ids(mkts_i64: torch.Tensor, insts_i64: torch.Tensor) -> torch.Tensor:
    """Zero-host-sync collision-free non-negative ID mapping over full ``(int64, int64)`` pairs.

    Uses two-pass stable lexicographic ``argsort`` + ``cumsum`` so:
      - Zero upper-32-bit truncation collisions (handles arbitrary 64-bit IDs like ``(1<<32)+1``).
      - Always non-negative ``0..P-1`` (``market_id < 0`` rows stay valid and strictly isolated).
      - Zero host synchronization (safe inside CUDA Graph capture).
    """
    m_f = mkts_i64.reshape(-1)
    i_f = insts_i64.reshape(-1)
    n_el = int(m_f.numel())
    if n_el == 0:
        return torch.empty_like(mkts_i64, dtype=torch.int64)
    o1 = torch.argsort(i_f, stable=True)
    o2 = torch.argsort(m_f.index_select(0, o1), stable=True)
    perm = o1.index_select(0, o2)
    m_s = m_f.index_select(0, perm)
    i_s = i_f.index_select(0, perm)
    is_new = torch.zeros_like(m_s, dtype=torch.int64)
    if n_el > 1:
        is_new[1:] = ((m_s[1:] != m_s[:-1]) | (i_s[1:] != i_s[:-1])).to(torch.int64)
    sorted_ids = torch.cumsum(is_new, dim=0)
    inv = torch.empty_like(sorted_ids)
    inv.scatter_(0, perm, sorted_ids)
    return inv.reshape(mkts_i64.shape)


def _as_checked_signed_int64_tensor(
    t: torch.Tensor, name: str, device: torch.device
) -> torch.Tensor:
    """Validate strictly signed integer torch tensor before casting to ``int64`` (no uint wrap!)."""
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype not in _SIGNED_INT_TORCH_DTYPES:
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting uint*/bool/float), got {t.dtype}"
        )
    return t.to(device=device, dtype=torch.int64)


def _checked_scalar_clock_int(val: object, name: str) -> int:
    """Validate signed int64 clock strictly rejecting bool, float, unsigned, timedelta/datetime."""
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64, np.unsignedinteger)):
        raise TypeError(f"{name} cannot be {type(val).__name__}, got {val!r}")
    if isinstance(val, (int, np.signedinteger)):
        iv = int(val)
        if iv < -(1 << 63) or iv >= (1 << 63):
            raise OverflowError(f"{name} value {iv} exceeds signed int64 bounds")
        return iv
    raise TypeError(
        f"{name} must be a signed integer (int/np.signedinteger), got {type(val).__name__}"
    )


def _valid_clock_mask(ts: torch.Tensor) -> torch.Tensor:
    """Boolean mask strictly excluding INT64_MIN / NaT (<= -2^62) and overflow (>= 2^62)."""
    return (ts > MIN_VALID_CLOCK_TS_NS) & (ts < MAX_VALID_CLOCK_TS_NS)


@dataclass
class LeadLagSnapshot:
    """One strictly lagged historical session snapshot inside ``CausalLeadLagRingBuffer``."""

    session_idx: int
    avail_ts_ns: torch.Tensor  # [M_s] int64
    asset_uid: torch.Tensor  # [M_s] int64
    market_id: torch.Tensor  # [M_s] int64
    instrument_type: torch.Tensor  # [M_s] int64
    listing_epoch_id: torch.Tensor  # [M_s] int64
    states: torch.Tensor  # [M_s, D] float32


class CausalLeadLagRingBuffer:
    """Strictly causal ring buffer of lagged cross-sectional states for ``tau in (1, 2, 5)``.

    Tracks immutable ``asset_uid`` and ``listing_epoch_id`` so delisted assets are purged
    after exit and relisted assets with a new ``listing_epoch_id`` cold-start cleanly.
    """

    def __init__(self, lags: tuple[int, ...] = (1, 2, 5), max_history: int = 8) -> None:
        if not lags or any(lag <= 0 for lag in lags):
            raise ValueError(f"lags must be positive integers, got {lags}")
        self.lags = tuple(sorted(set(int(lag) for lag in lags)))
        self.max_history = max(int(max_history), max(self.lags) + 1)
        self._snapshots: list[LeadLagSnapshot] = []
        # P0-10 & Pass 10B P0-3: Partition-scoped FM-8 per-(market, inst, uid, epoch) delisting
        # timestamps & persistent availability bounds (ZERO cross-market leakage on recycled UIDs!).
        self._delisted_epoch_ts: dict[tuple[int, int, int, int], int] = {}
        self._global_delisted_epoch_ts: dict[tuple[int, int], int] = {}
        # Pass 8B #3 & 10B P0-3: Delivery-order-independent timestamped delistings resolved at
        # gather time strictly against the requesting partition's own per-epoch avail bounds!
        self._part_uid_timestamped_delists: dict[tuple[int, int, int], list[int]] = {}
        self._uid_timestamped_delists: dict[int, list[int]] = {}
        self._seen_epochs: dict[tuple[int, int, int], set[int]] = {}
        self._epoch_avail_bounds: dict[tuple[int, int, int, int], tuple[int, int]] = {}
        self._active_epoch: dict[tuple[int, int, int], int] = {}

    def mark_delisted(
        self,
        asset_uids: list[int] | torch.Tensor,
        *,
        delisted_ts_ns: int | None = None,
        listing_epoch_id: int | None = None,
        market_id: int | None = None,
        instrument_type: int | None = None,
    ) -> None:
        """Record immutable per-epoch / delivery-order-independent timestamped delisting (P0-10).

        A future relisting push (``avail_ts_ns > cutoff``) in a new ``listing_epoch_id`` NEVER
        clears historical delisting status for an earlier epoch, and a timestamped delisting
        without an explicit ``listing_epoch_id`` applies uniformly to EVERY epoch in the target
        FM-8 partition whose own earliest availability satisfies
        ``ep_min_avail <= delisted_ts_ns <= cutoff``, regardless of delivery order!
        """
        if delisted_ts_ns is not None:
            eff_ts = _checked_scalar_clock_int(delisted_ts_ns, "delisted_ts_ns")
            if eff_ts <= MIN_VALID_CLOCK_TS_NS or eff_ts >= MAX_VALID_CLOCK_TS_NS:
                raise ValueError(
                    f"delisted_ts_ns ({eff_ts}) lies outside valid signed clock domain "
                    f"({MIN_VALID_CLOCK_TS_NS}, {MAX_VALID_CLOCK_TS_NS})"
                )
        else:
            eff_ts = MIN_VALID_CLOCK_TS_NS

        if listing_epoch_id is not None:
            explicit_ep: int | None = _checked_scalar_clock_int(
                listing_epoch_id, "listing_epoch_id"
            )
        else:
            explicit_ep = None

        part_scope: tuple[int, int] | None = None
        if (market_id is None) != (instrument_type is None):
            raise ValueError("market_id and instrument_type must be specified together or omitted")
        if market_id is not None and instrument_type is not None:
            part_scope = (
                _checked_scalar_clock_int(market_id, "market_id"),
                _checked_scalar_clock_int(instrument_type, "instrument_type"),
            )

        if isinstance(asset_uids, torch.Tensor):
            if asset_uids.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(
                    f"asset_uids tensor must have signed integer dtype, got {asset_uids.dtype}"
                )
            uids_raw: list[object] = asset_uids.tolist()
        else:
            uids_raw = list(asset_uids)

        checked_uids = [_checked_scalar_clock_int(uid, "asset_uid") for uid in uids_raw]
        for u_i in checked_uids:
            if explicit_ep is not None:
                if part_scope is not None:
                    p_key = (part_scope[0], part_scope[1], u_i, int(explicit_ep))
                    prev_ts = self._delisted_epoch_ts.get(p_key)
                    if prev_ts is None or eff_ts < prev_ts:
                        self._delisted_epoch_ts[p_key] = eff_ts
                else:
                    g_key = (u_i, int(explicit_ep))
                    prev_ts = self._global_delisted_epoch_ts.get(g_key)
                    if prev_ts is None or eff_ts < prev_ts:
                        self._global_delisted_epoch_ts[g_key] = eff_ts
            elif delisted_ts_ns is not None:
                if part_scope is not None:
                    self._part_uid_timestamped_delists.setdefault(
                        (part_scope[0], part_scope[1], u_i), []
                    ).append(eff_ts)
                else:
                    self._uid_timestamped_delists.setdefault(u_i, []).append(eff_ts)
            else:
                if part_scope is not None:
                    seen = self._seen_epochs.get((part_scope[0], part_scope[1], u_i))
                    target_eps = sorted(seen) if seen else [1]
                    for ep_i in target_eps:
                        p_key = (part_scope[0], part_scope[1], u_i, int(ep_i))
                        prev_ts = self._delisted_epoch_ts.get(p_key)
                        if prev_ts is None or eff_ts < prev_ts:
                            self._delisted_epoch_ts[p_key] = eff_ts
                else:
                    matched_parts = [
                        (m_k, it_k, eps)
                        for (m_k, it_k, u_k), eps in self._seen_epochs.items()
                        if u_k == u_i
                    ]
                    for m_k, it_k, eps in matched_parts:
                        for ep_i in sorted(eps):
                            p_key = (m_k, it_k, u_i, int(ep_i))
                            prev_ts = self._delisted_epoch_ts.get(p_key)
                            if prev_ts is None or eff_ts < prev_ts:
                                self._delisted_epoch_ts[p_key] = eff_ts
                    # Pass 11B P0-1: ALWAYS record unscoped epoch-1 global delist tombstone even
                    # when another partition was already pushed, so later partitions pushing the
                    # same asset_uid still inherit the unscoped delist!
                    g_key = (u_i, 1)
                    prev_ts = self._global_delisted_epoch_ts.get(g_key)
                    if prev_ts is None or eff_ts < prev_ts:
                        self._global_delisted_epoch_ts[g_key] = eff_ts

    def push_session(
        self,
        *,
        session_idx: int,
        states: torch.Tensor,
        asset_uid: torch.Tensor,
        market_id: torch.Tensor,
        instrument_type: torch.Tensor,
        avail_ts_ns: torch.Tensor,
        listing_epoch_id: torch.Tensor | None = None,
    ) -> None:
        """Record a completed session snapshot (atomic shape validation before state mutation)."""
        _assert_ieee_float_tensor(states, "states")
        _assert_no_mixed_precision_context(states.device)
        if states.ndim != 2:
            raise ValueError(f"states must be 2-D [N, D], got shape {tuple(states.shape)}")
        n_rows = int(states.shape[0])
        for name, ten in (
            ("asset_uid", asset_uid),
            ("market_id", market_id),
            ("instrument_type", instrument_type),
            ("avail_ts_ns", avail_ts_ns),
        ):
            if ten.ndim != 1 or int(ten.shape[0]) != n_rows:
                raise ValueError(f"{name} must have shape ({n_rows},), got {tuple(ten.shape)}")
            if ten.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(f"{name} must have signed integer dtype, got {ten.dtype}")
        if listing_epoch_id is not None:
            if listing_epoch_id.ndim != 1 or int(listing_epoch_id.shape[0]) != n_rows:
                raise ValueError(
                    f"listing_epoch_id must have shape ({n_rows},), "
                    f"got {tuple(listing_epoch_id.shape)}"
                )
            if listing_epoch_id.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(
                    f"listing_epoch_id must have signed integer dtype, got {listing_epoch_id.dtype}"
                )

        sess_i = _checked_scalar_clock_int(session_idx, "session_idx")
        uids = asset_uid.detach().to(torch.int64).cpu()
        epochs = (
            torch.ones_like(uids)
            if listing_epoch_id is None
            else listing_epoch_id.detach().to(torch.int64).cpu().clone()
        )
        # ALWAYS .clone() every stored snapshot tensor (prevents caller CPU int64 aliasing!).
        snap = LeadLagSnapshot(
            session_idx=sess_i,
            avail_ts_ns=avail_ts_ns.detach().to(torch.int64).clone(),
            asset_uid=asset_uid.detach().to(torch.int64).clone(),
            market_id=market_id.detach().to(torch.int64).clone(),
            instrument_type=instrument_type.detach().to(torch.int64).clone(),
            listing_epoch_id=epochs.to(device=asset_uid.device).clone(),
            states=states.detach().to(torch.float32).clone(),
        )
        # All inputs validated cleanly before any mutation!
        # P0-10: NEVER clear historical _delisted_epoch_ts on relisting; record persistent
        # per-epoch (min_avail, max_avail) bounds so eviction never misroutes delayed delistings.
        ts_cpu = avail_ts_ns.detach().to(torch.int64).cpu()
        mkts_cpu = market_id.detach().to(torch.int64).cpu()
        insts_cpu = instrument_type.detach().to(torch.int64).cpu()
        clock_ok = _valid_clock_mask(ts_cpu).tolist()
        for m_val, it_val, u_val, ep_val, ts_val, ok in zip(
            mkts_cpu.tolist(),
            insts_cpu.tolist(),
            uids.tolist(),
            epochs.tolist(),
            ts_cpu.tolist(),
            clock_ok,
            strict=True,
        ):
            if u_val < 0 or not ok:
                continue
            p_u_key = (m_val, it_val, u_val)
            self._seen_epochs.setdefault(p_u_key, set()).add(ep_val)
            b_key = (m_val, it_val, u_val, ep_val)
            prev_b = self._epoch_avail_bounds.get(b_key)
            if prev_b is None:
                self._epoch_avail_bounds[b_key] = (ts_val, ts_val)
            else:
                self._epoch_avail_bounds[b_key] = (min(prev_b[0], ts_val), max(prev_b[1], ts_val))
            self._active_epoch[p_u_key] = ep_val

        self._snapshots.append(snap)
        if len(self._snapshots) > self.max_history:
            self._snapshots.pop(0)

    def gather_for_partition(
        self,
        *,
        market_id: int,
        instrument_type: int,
        current_session_idx: int,
        decision_ts_ns_max: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor] | None:
        """Collect eligible lagged candidates strictly as-of ``decision_ts_ns_max`` (P0-10)."""
        mkt_i = _checked_scalar_clock_int(market_id, "market_id")
        inst_i = _checked_scalar_clock_int(instrument_type, "instrument_type")
        cur_sess_i = _checked_scalar_clock_int(current_session_idx, "current_session_idx")
        cutoff = _checked_scalar_clock_int(decision_ts_ns_max, "decision_ts_ns_max")
        if cutoff <= MIN_VALID_CLOCK_TS_NS or cutoff >= MAX_VALID_CLOCK_TS_NS:
            raise ValueError(
                f"decision_ts_ns_max ({cutoff}) lies outside valid signed clock domain "
                f"({MIN_VALID_CLOCK_TS_NS}, {MAX_VALID_CLOCK_TS_NS})"
            )
        if not self._snapshots:
            return None
        by_sess = {s.session_idx: s for s in self._snapshots}
        # Pass 9B P0-5: Compute each UID's effective active listing_epoch_id STRICTLY INSIDE
        # the requested (market_id, instrument_type) partition so another market NEVER suppresses
        # an eligible lagged leader sharing the same recycled UID!
        asof_key: dict[int, tuple[int, int, int]] = {}
        asof_epoch: dict[int, int] = {}
        for snap_all in self._snapshots:
            ok_mask = (
                (snap_all.market_id == market_id)
                & (snap_all.instrument_type == instrument_type)
                & (snap_all.asset_uid >= 0)
                & _valid_clock_mask(snap_all.avail_ts_ns)
                & (snap_all.avail_ts_ns <= cutoff)
            )
            if not bool(ok_mask.any()):
                continue
            for u_v, ep_v, ts_v in zip(
                snap_all.asset_uid[ok_mask].tolist(),
                snap_all.listing_epoch_id[ok_mask].tolist(),
                snap_all.avail_ts_ns[ok_mask].tolist(),
                strict=True,
            ):
                rank_k = (ts_v, snap_all.session_idx, ep_v)
                prev_k = asof_key.get(u_v)
                if prev_k is None or rank_k > prev_k:
                    asof_key[u_v] = rank_k
                    asof_epoch[u_v] = ep_v

        states_list: list[torch.Tensor] = []
        uid_list: list[torch.Tensor] = []
        ts_list: list[torch.Tensor] = []
        lag_idx_list: list[torch.Tensor] = []

        for lag_slot, lag in enumerate(self.lags):
            target_sess = cur_sess_i - lag
            snap = by_sess.get(target_sess)
            if snap is None:
                continue
            m_mask = (
                (snap.market_id == market_id)
                & (snap.instrument_type == instrument_type)
                & (snap.asset_uid >= 0)
                & _valid_clock_mask(snap.avail_ts_ns)
                & (snap.avail_ts_ns <= cutoff)
            )
            if not bool(m_mask.any()):
                continue
            cand_uids = snap.asset_uid[m_mask].tolist()
            cand_eps = snap.listing_epoch_id[m_mask].tolist()
            keep_flags: list[bool] = []
            for u, ep in zip(cand_uids, cand_eps, strict=True):
                d_ts_part = self._delisted_epoch_ts.get((mkt_i, inst_i, u, ep))
                d_ts_glob = self._global_delisted_epoch_ts.get((u, ep))
                is_delisted_asof = ((d_ts_part is not None) and (d_ts_part <= cutoff)) or (
                    (d_ts_glob is not None) and (d_ts_glob <= cutoff)
                )
                if not is_delisted_asof:
                    part_d_list = self._part_uid_timestamped_delists.get((mkt_i, inst_i, u))
                    uid_d_list = self._uid_timestamped_delists.get(u)
                    if part_d_list or uid_d_list:
                        ep_b = self._epoch_avail_bounds.get((mkt_i, inst_i, u, ep))
                        ep_min = ep_b[0] if ep_b is not None else MIN_VALID_CLOCK_TS_NS
                        if (
                            part_d_list and any(ep_min <= ts_d <= cutoff for ts_d in part_d_list)
                        ) or (uid_d_list and any(ep_min <= ts_d <= cutoff for ts_d in uid_d_list)):
                            is_delisted_asof = True
                keep_flags.append((not is_delisted_asof) and (asof_epoch.get(u, ep) == ep))
            if not any(keep_flags):
                continue
            sub_idx = torch.nonzero(m_mask, as_tuple=False).squeeze(-1)
            keep_t = torch.tensor(keep_flags, dtype=torch.bool, device=sub_idx.device)
            sel = sub_idx[keep_t]

            states_list.append(snap.states[sel].to(device=device, dtype=torch.float32))
            uid_list.append(snap.asset_uid[sel].to(device=device, dtype=torch.int64))
            ts_list.append(snap.avail_ts_ns[sel].to(device=device, dtype=torch.int64))
            lag_idx_list.append(
                torch.full((sel.numel(),), lag_slot, dtype=torch.int64, device=device)
            )

        if not states_list:
            return None

        states_cat = torch.cat(states_list, dim=0)
        uids_cat = torch.cat(uid_list, dim=0)
        ts_cat = torch.cat(ts_list, dim=0)
        lag_cat = torch.cat(lag_idx_list, dim=0)

        # Canonicalize strictly by (asset_uid ASC, lag_slot ASC) for permutation invariance!
        order_lag = torch.argsort(lag_cat, stable=True)
        uids_l = uids_cat[order_lag]
        order_uid = torch.argsort(uids_l, stable=True)
        canon = order_lag[order_uid]
        return {
            "states": states_cat[canon],
            "asset_uid": uids_cat[canon],
            "avail_ts_ns": ts_cat[canon],
            "lag_slot": lag_cat[canon],
        }


@dataclass
class ClockGroupTrace:
    """Fixed sparse neighbor trace for one ``decision_ts_ns`` cutoff inside a partition."""

    decision_ts_ns: int
    query_orig_indices: torch.Tensor  # [N_q] int64 indices into input tensor
    source_orig_indices: torch.Tensor  # [N_src] int64 indices into input tensor (ts_avail <= cut)
    peer_indices: torch.Tensor  # [N_q, K_peer_eff] int64 indices into source_orig_indices
    lead_indices: torch.Tensor | None  # [N_q, K_lead_eff] int64 indices into gathered lead dict
    lead_bundle: dict[str, torch.Tensor] | None
    n_candidates_scored: int


@dataclass
class PartitionTrace:
    """Fixed sparse neighbor trace for one ``(market_id, instrument_type)`` partition."""

    partition_key: tuple[int, int]
    canon_orig_indices: torch.Tensor  # [N_p] int64 indices into input tensor
    peer_indices: (
        torch.Tensor
    )  # [N_p, K_peer_eff] int64 local indices in canonical order (-1 masked)
    lead_indices: torch.Tensor | None  # [N_p, K_lead_eff] int64 indices into gathered lead dict
    lead_bundle: dict[str, torch.Tensor] | None
    n_candidates_scored: int
    clock_groups: list[ClockGroupTrace] = field(default_factory=list)


@dataclass
class CrossSectionalSSATrace:
    """Full trace across all disjoint ``(market_id, instrument_type)`` partitions."""

    mode: str  # "disabled" or "active"
    partitions: dict[tuple[int, int], PartitionTrace] = field(default_factory=dict)
    branch_gates: torch.Tensor | None = None  # [N, 3] float32 (g_land, g_lead, g_peer)
    block_usage_counts: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)


def _deterministic_topk_uid_tiebreak(
    scores: torch.Tensor,
    cand_local_idx: torch.Tensor,
    cand_uids: torch.Tensor,
    k: int,
    secondary_tie: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact deterministic Top-K breaking ties by ``(score DESC, asset_uid ASC[, secondary ASC])``.

    Uses stable multi-key ``torch.argsort`` so identical FP32 scores ALWAYS pick the smallest
    64-bit ``asset_uid`` regardless of input ordering.
    """
    m = scores.shape[-1]
    k_eff = min(k, m)
    cur_scores = scores
    cur_local = cand_local_idx
    cur_uids = cand_uids

    if secondary_tie is not None:
        ord_sec = torch.argsort(secondary_tie, dim=-1, stable=True)
        cur_scores = torch.gather(cur_scores, -1, ord_sec)
        cur_local = torch.gather(cur_local, -1, ord_sec)
        cur_uids = torch.gather(cur_uids, -1, ord_sec)

    # Sort ascending by asset_uid (place negative/padding UIDs at the very end).
    safe_uid = torch.where(cur_uids >= 0, cur_uids, torch.full_like(cur_uids, (1 << 62) - 1))
    ord_uid = torch.argsort(safe_uid, dim=-1, stable=True)
    scores_by_uid = torch.gather(cur_scores, -1, ord_uid)
    local_by_uid = torch.gather(cur_local, -1, ord_uid)

    # Stable descending sort by score preserves ascending asset_uid on exact ties!
    ord_score = torch.argsort(scores_by_uid, dim=-1, descending=True, stable=True)
    top_pos = ord_score[..., :k_eff]
    top_scores = torch.gather(scores_by_uid, -1, top_pos)
    top_local = torch.gather(local_by_uid, -1, top_pos)
    top_local = torch.where(torch.isfinite(top_scores), top_local, torch.full_like(top_local, -1))
    return top_scores, top_local


class CrossSectionalSSA(nn.Module):
    """Clean-room PyTorch Cross-Sectional Selective Sparse Attention (``CS-SSA``).

    Args:
        d_model: Hidden dimension (must be divisible by ``n_heads``).
        n_heads: Number of attention heads (default ``4``).
        n_landmarks: Total unconditional landmarks ``M = M_struct + M_learn`` (default ``64``).
        n_struct_landmarks: Structural landmarks (default ``16`` when ``n_landmarks >= 20``,
            else scaled cleanly).
        k_peer: Contemporaneous sparse peers per asset (default ``32``).
        k_lead: Strictly lagged leader slots per asset (default ``32``).
        d_idx: Asymmetric indexer projection dimension (default ``16``).
        block_size: Indexer coarse block size (default ``64``).
        n_select_blocks: Stage-1 coarse blocks retained per query (default ``8`` -> ``512`` cands).
        dense_threshold: Exact all-peer scan threshold inside a partition (default ``512``).
        softcap: FP64 logit softcap (default ``30.0``).
        g_land_floor: Unconditional minimum gate on Branch A landmarks (default ``0.10``).
        alpha_route: Differentiable log-sigmoid route injection weight (default ``0.25``).
        tau_idx: Indexer sigmoid temperature in ``[0.5, 4.0]`` (default ``1.0``).
        n_lags: Number of supported lag slots for ``K_lead`` (default ``3`` for ``{1, 2, 5}``).
        enabled: Off-switch; ``False => literal 0.000e+00`` residual drift.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        *,
        n_landmarks: int = 64,
        n_struct_landmarks: int | None = None,
        k_peer: int = 32,
        k_lead: int = 32,
        d_idx: int = 16,
        block_size: int = 64,
        n_select_blocks: int = 8,
        dense_threshold: int = 512,
        softcap: float = 30.0,
        g_land_floor: float = 0.10,
        alpha_route: float = 0.25,
        tau_idx: float = 1.0,
        n_lags: int = 3,
        enabled: bool = True,
        max_balance_blocks: int = 2048,
        use_fused_triton_csssa: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be positive and divisible by n_heads={n_heads}"
            )
        if n_landmarks < 2:
            raise ValueError(f"n_landmarks must be >= 2, got {n_landmarks}")
        if k_peer < 1 or k_lead < 1:
            raise ValueError("k_peer and k_lead must be >= 1")
        if not (0.0 <= g_land_floor <= 1.0):
            raise ValueError(f"g_land_floor must be in [0, 1], got {g_land_floor}")
        if not (0.5 <= tau_idx <= 4.0):
            raise ValueError(f"tau_idx must be in [0.5, 4.0], got {tau_idx}")

        if n_struct_landmarks is None:
            n_struct = 16 if n_landmarks >= 20 else min(n_landmarks - 1, max(2, n_landmarks // 4))
        else:
            n_struct = int(n_struct_landmarks)
        if not (1 <= n_struct < n_landmarks):
            raise ValueError(
                f"n_struct_landmarks={n_struct} must satisfy "
                f"1 <= n_struct < n_landmarks={n_landmarks}"
            )

        if type(use_fused_triton_csssa) is not bool:
            raise TypeError(
                "use_fused_triton_csssa must be a strict bool, "
                f"got {type(use_fused_triton_csssa).__name__}"
            )
        self.d_model = int(d_model)
        self.use_fused_triton_csssa = use_fused_triton_csssa
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_landmarks = int(n_landmarks)
        self.n_struct_landmarks = n_struct
        self.n_learn_landmarks = self.n_landmarks - self.n_struct_landmarks
        self.k_peer = int(k_peer)
        self.k_lead = int(k_lead)
        self.d_idx = int(d_idx)
        self.block_size = int(block_size)
        self.n_select_blocks = int(n_select_blocks)
        self.dense_threshold = int(dense_threshold)
        self.softcap = float(softcap)
        self.g_land_floor = float(g_land_floor)
        self.alpha_route = float(alpha_route)
        self.tau_idx = float(tau_idx)
        self.n_lags = int(n_lags)
        self.enabled = bool(enabled)

        # Shared asset query + fine peer K, V projections.
        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_v = nn.Linear(self.d_model, self.d_model, bias=False)

        # Branch A: Learned landmark queries + landmark mix/broadcast projections.
        self.learn_landmark_queries = nn.Parameter(
            torch.empty(self.n_learn_landmarks, self.d_model, dtype=torch.float32)
        )
        self.w_q_land_gather = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_q_land_mix = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_k_land_mix = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_v_land_mix = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_k_land_bcast = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_v_land_bcast = nn.Linear(self.d_model, self.d_model, bias=False)

        # Branch B1: Asymmetric contemporaneous peer indexer (W_q_idx != W_k_idx).
        self.w_q_idx = nn.Linear(self.d_model, self.d_idx, bias=False)
        self.w_k_idx = nn.Linear(self.d_model, self.d_idx, bias=False)

        # Branch B2: Strictly lagged leader projections & asymmetric lead indexer.
        self.lag_embed = nn.Embedding(self.n_lags, self.d_model)
        self.w_k_lead = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_v_lead = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_q_lead_idx = nn.Linear(self.d_model, self.d_idx, bias=False)
        self.w_k_lead_idx = nn.Linear(self.d_model, self.d_idx, bias=False)

        # 3-branch gate MLP (g_land >= 0.10, g_lead, g_peer).
        gate_hidden = max(16, self.d_model // 4)
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.d_model, gate_hidden, bias=True),
            nn.SiLU(),
            nn.Linear(gate_hidden, 3, bias=True),
        )

        # Single-Zero additive residual projection (exact zero init!).
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False)

        # Non-differentiable Aux-Loss-Free load-balance bias for Stage-1 blocks.
        self.register_buffer(
            "aux_balance_bias",
            torch.zeros(max_balance_blocks, dtype=torch.float32),
            persistent=True,
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for lin in (
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_q_land_gather,
            self.w_q_land_mix,
            self.w_k_land_mix,
            self.w_v_land_mix,
            self.w_k_land_bcast,
            self.w_v_land_bcast,
            self.w_q_idx,
            self.w_k_idx,
            self.w_k_lead,
            self.w_v_lead,
            self.w_q_lead_idx,
            self.w_k_lead_idx,
        ):
            nn.init.xavier_uniform_(lin.weight)
        nn.init.orthogonal_(self.learn_landmark_queries)
        nn.init.normal_(self.lag_embed.weight, mean=0.0, std=0.02)
        for mod in self.gate_mlp:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.zeros_(self.w_out.weight)

    @torch.no_grad()
    def update_aux_balance_bias(
        self,
        block_usage: torch.Tensor,
        *,
        eta: float = 1e-3,
        b_max: float = 2.0,
    ) -> None:
        """Update non-differentiable Stage-1 block balance bias post-step."""
        n_b = min(int(block_usage.numel()), int(self.aux_balance_bias.numel()))
        if n_b <= 1:
            return
        u = block_usage[:n_b].to(device=self.aux_balance_bias.device, dtype=torch.float32)
        delta = float(eta) * torch.sign(torch.mean(u) - u)
        self.aux_balance_bias[:n_b] = torch.clamp(
            self.aux_balance_bias[:n_b] + delta, min=-float(b_max), max=float(b_max)
        )

    def _build_structural_landmarks(
        self,
        x_p: torch.Tensor,
        sector_p: torch.Tensor | None,
        liq_p: torch.Tensor | None,
        macro_tokens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ``M_struct`` deterministic FP64 structural landmarks inside one partition."""
        n_p, d_m = x_p.shape
        device = x_p.device
        m_s = self.n_struct_landmarks
        x64 = x_p.to(torch.float64)

        struct_vecs = torch.zeros((m_s, d_m), dtype=torch.float64, device=device)
        struct_valid = torch.zeros((m_s,), dtype=torch.bool, device=device)

        # L_0: equal-weight deterministic FP64 partition mean (canonical asset_uid order!).
        mean_eq = torch.sum(x64, dim=0) / float(n_p)
        struct_vecs[0] = mean_eq
        struct_valid[0] = True

        # L_1: liquidity-weighted mean (or dispersion-weighted summary if liq_p absent).
        if m_s >= 2:
            if liq_p is not None:
                w_l = torch.clamp(liq_p.to(torch.float64), min=0.0)
                w_sum = torch.sum(w_l)
                if float(w_sum.item()) > 0.0:
                    struct_vecs[1] = torch.sum(x64 * w_l.unsqueeze(-1), dim=0) / w_sum
                else:
                    struct_vecs[1] = mean_eq
            else:
                # Cross-sectional RMS dispersion token (sensitive to systemic shocks!).
                centered = x64 - mean_eq.unsqueeze(0)
                struct_vecs[1] = torch.sqrt(torch.mean(centered * centered, dim=0) + 1e-12)
            struct_valid[1] = True

        # L_2 .. L_{min(12, m_s-1)}: up to 11 sector means (empty sectors masked valid=False!).
        n_sector_slots = min(11, max(0, m_s - 2))
        if sector_p is not None and n_sector_slots > 0:
            for sec_id in range(n_sector_slots):
                slot = 2 + sec_id
                s_mask = sector_p == sec_id
                cnt = int(s_mask.sum().item())
                if cnt > 0:
                    struct_vecs[slot] = torch.sum(x64[s_mask], dim=0) / float(cnt)
                    struct_valid[slot] = True

        # Remaining slots (e.g. L_13..L_15): optional exogenous causal macro tokens.
        macro_start = 2 + n_sector_slots
        if macro_tokens is not None and macro_start < m_s:
            n_m = min(int(macro_tokens.shape[0]), m_s - macro_start)
            if n_m > 0:
                struct_vecs[macro_start : macro_start + n_m] = macro_tokens[:n_m].to(
                    device=device, dtype=torch.float64
                )
                struct_valid[macro_start : macro_start + n_m] = True

        return struct_vecs, struct_valid

    def _branch_a_landmarks(
        self,
        x_src: torch.Tensor,
        q_h_query: torch.Tensor,
        k_h_src: torch.Tensor,
        v_h_src: torch.Tensor,
        sector_src: torch.Tensor | None,
        liq_src: torch.Tensor | None,
        macro_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        """Branch A: Unconditional Landmarks Gather -> Mix -> Broadcast (``O(N * M * D)``).

        All structural & learned landmarks are computed **EXCLUSIVELY** from ``x_src / k_h_src /
        v_h_src`` (already filtered to ``ts_avail_ns <= query_decision_ts_ns``) and kept in FP64
        through Gather -> Mix -> Broadcast (Pass 11B P0-4 & P1-1) before fusion & ``w_out``.
        """
        n_src = x_src.shape[0]
        n_q = q_h_query.shape[1]
        device = x_src.device

        def _lin64(lin: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
            inp64 = inp if inp.dtype == torch.float64 else inp.to(torch.float64)
            return torch.nn.functional.linear(
                inp64,
                lin.weight.to(torch.float64),
                lin.bias.to(torch.float64) if lin.bias is not None else None,
            )

        # 1. Structural landmarks (FP64 canonical mean + liquidity/dispersion + sectors + macro).
        l_struct, struct_valid = self._build_structural_landmarks(
            x_src, sector_src, liq_src, macro_tokens
        )

        # 2. Learned landmarks Gather (N_src -> M_learn) in FP64 (zero premature FP32 saturation!).
        q_learn = (
            _lin64(self.w_q_land_gather, self.learn_landmark_queries)
            .view(self.n_learn_landmarks, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )  # [H, M_learn, D_h] FP64
        gather_mask = torch.ones(
            (self.n_heads, self.n_learn_landmarks, n_src), dtype=torch.bool, device=device
        )
        l_learn_h = tiled_fp32_fp64_softmax_twosum_attn(
            q_learn,
            k_h_src,
            v_h_src,
            gather_mask,
            softcap=self.softcap,
            block_n=64,
            return_fp64=True,
        )  # [H, M_learn, D_h] FP64
        l_learn = l_learn_h.transpose(0, 1).contiguous().view(self.n_learn_landmarks, self.d_model)
        learn_valid = torch.ones((self.n_learn_landmarks,), dtype=torch.bool, device=device)

        # 3. Mix (M_total <-> M_total) strictly over valid landmarks in FP64.
        l_all = torch.cat([l_struct, l_learn], dim=0)  # [M, D] FP64
        l_valid = torch.cat([struct_valid, learn_valid], dim=0)  # [M]
        l_clean = torch.where(l_valid.unsqueeze(-1), l_all, torch.zeros_like(l_all))

        q_m = (
            _lin64(self.w_q_land_mix, l_clean)
            .view(self.n_landmarks, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )
        k_m = (
            _lin64(self.w_k_land_mix, l_clean)
            .view(self.n_landmarks, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )
        v_m = (
            _lin64(self.w_v_land_mix, l_clean)
            .view(self.n_landmarks, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )
        mix_mask = (
            l_valid.unsqueeze(0)
            .expand(self.n_landmarks, self.n_landmarks)
            .unsqueeze(0)
            .expand(self.n_heads, -1, -1)
        )
        l_mixed_h = tiled_fp32_fp64_softmax_twosum_attn(
            q_m, k_m, v_m, mix_mask, softcap=self.softcap, block_n=64, return_fp64=True
        )
        l_mixed = l_clean + l_mixed_h.transpose(0, 1).contiguous().view(
            self.n_landmarks, self.d_model
        )
        l_mixed = torch.where(l_valid.unsqueeze(-1), l_mixed, torch.zeros_like(l_mixed))

        # 4. Broadcast (M_total -> N_q) chunked along N_q for tiny peak RAM at N=10,370.
        k_b = (
            _lin64(self.w_k_land_bcast, l_mixed)
            .view(self.n_landmarks, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )
        v_b = (
            _lin64(self.w_v_land_bcast, l_mixed)
            .view(self.n_landmarks, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )

        o_land_h = torch.empty(q_h_query.shape, dtype=torch.float64, device=device)
        q_chunk = 1024
        for q0 in range(0, n_q, q_chunk):
            q1 = min(q0 + q_chunk, n_q)
            b_mask = l_valid.view(1, 1, self.n_landmarks).expand(
                self.n_heads, q1 - q0, self.n_landmarks
            )
            o_land_h[:, q0:q1, :] = tiled_fp32_fp64_softmax_twosum_attn(
                q_h_query[:, q0:q1, :],
                k_b,
                v_b,
                b_mask,
                softcap=self.softcap,
                block_n=64,
                return_fp64=True,
            )
        return o_land_h.transpose(0, 1).contiguous().view(n_q, self.d_model)

    def _select_peer_candidates_for_chunk(
        self,
        q_idx_c: torch.Tensor,
        k_idx_all: torch.Tensor,
        uid_all: torch.Tensor,
        block_centroids: torch.Tensor,
        block_order_perm: torch.Tensor,
        q_self_src_idx: torch.Tensor,
        n_src: int,
        use_dense_scan: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Select Top-``k_peer`` contemporaneous peers from ``n_src`` causal source assets.

        Never materializes an ``[N_src, N_src]`` matrix when ``N_src > dense_threshold``!
        Returns ``(sel_local_idx [Q_c, K_eff], sel_diff_scores [Q_c, K_eff], n_scored)``.
        """
        q_c = q_idx_c.shape[0]
        device = q_idx_c.device
        k_eff = min(self.k_peer, max(0, n_src - 1))
        if k_eff == 0:
            empty_i = torch.full((q_c, 0), -1, dtype=torch.int64, device=device)
            empty_s = torch.zeros((q_c, 0), dtype=torch.float32, device=device)
            return empty_i, empty_s, 0

        q_global = q_self_src_idx

        if use_dense_scan:
            # Exact scan over all N_src causal peers in partition (N_src <= dense_threshold).
            z_all = torch.matmul(q_idx_c, k_idx_all.transpose(0, 1))  # [Q_c, N_src]
            cand_idx = (
                torch.arange(n_src, dtype=torch.int64, device=device)
                .unsqueeze(0)
                .expand(q_c, n_src)
            )
            cand_uid = uid_all.unsqueeze(0).expand(q_c, n_src)
            is_self = cand_idx == q_global.unsqueeze(1)
            rank_s = torch.where(is_self, torch.full_like(z_all, float("-inf")), z_all.detach())
            _, sel_local = _deterministic_topk_uid_tiebreak(rank_s, cand_idx, cand_uid, k_eff)
            # Re-gather differentiable z_idx for selected peers.
            sel_valid = sel_local >= 0
            safe_sel = torch.where(sel_valid, sel_local, torch.zeros_like(sel_local))
            k_sel = k_idx_all[safe_sel]  # [Q_c, K_eff, d_idx]
            z_sel = torch.einsum("qd,qkd->qk", q_idx_c, k_sel)
            z_sel = torch.where(sel_valid, z_sel, torch.zeros_like(z_sel))
            return sel_local, z_sel, q_c * n_src

        # Subquadratic Stage 1: coarse block centroid selection (2-stage flat or radix-8 tree).
        n_blocks = block_centroids.shape[0]
        b_sel = min(self.n_select_blocks, n_blocks)
        n_scored = 0

        if n_src <= 16384 or n_blocks <= 256:
            # 2-stage flat block scan: Q_c * ceil(N_src / 64).
            blk_scores = torch.matmul(
                q_idx_c.detach(), block_centroids.transpose(0, 1)
            )  # [Q_c, B_cs]
            n_scored += q_c * n_blocks
            # Add Aux-Loss-Free balance bias to Stage-1 ranking ONLY!
            n_bal = min(n_blocks, int(self.aux_balance_bias.numel()))
            if n_bal > 0:
                blk_scores[:, :n_bal] = blk_scores[:, :n_bal] + self.aux_balance_bias[
                    :n_bal
                ].detach().unsqueeze(0)
            # Deterministic (score DESC, block_idx ASC) via stable argsort.
            ord_blk = torch.argsort(blk_scores, dim=-1, descending=True, stable=True)
            sel_blocks = ord_blk[:, :b_sel]  # [Q_c, b_sel]
        else:
            # Multilevel radix-8 centroid tree for N > 16,384 (true O(N log N)!) with
            # max-pooled Aux-Loss-Free balance bias up the radix-8 hierarchy (Pass 8B #21).
            leaf_bias = torch.zeros(n_blocks, dtype=torch.float32, device=device)
            n_bal = min(n_blocks, int(self.aux_balance_bias.numel()))
            if n_bal > 0:
                leaf_bias[:n_bal] = self.aux_balance_bias[:n_bal].detach()
            levels: list[torch.Tensor] = [block_centroids]
            bias_levels: list[torch.Tensor] = [leaf_bias]
            cur = block_centroids
            cur_b = leaf_bias
            while cur.shape[0] > 8:
                n_cur = cur.shape[0]
                n_par = (n_cur + 7) // 8
                pad = n_par * 8 - n_cur
                if pad > 0:
                    cur_p = torch.cat(
                        [cur, torch.zeros((pad, self.d_idx), dtype=cur.dtype, device=device)], dim=0
                    )
                    b_p = torch.cat(
                        [
                            cur_b,
                            torch.full((pad,), float("-inf"), dtype=cur_b.dtype, device=device),
                        ],
                        dim=0,
                    )
                else:
                    cur_p = cur
                    b_p = cur_b
                par = cur_p.view(n_par, 8, self.d_idx).sum(dim=1)
                par_n = torch.linalg.vector_norm(par, dim=-1, keepdim=True).clamp(min=1e-12)
                cur = par / par_n
                cur_b = b_p.view(n_par, 8).amax(dim=1)
                levels.append(cur)
                bias_levels.append(cur_b)

            cand_n = (
                torch.arange(levels[-1].shape[0], dtype=torch.int64, device=device)
                .unsqueeze(0)
                .expand(q_c, -1)
            )
            beam = max(b_sel, 8)
            for lvl in range(len(levels) - 1, -1, -1):
                c_lvl = levels[lvl]
                b_lvl = bias_levels[lvl]
                n_lvl = c_lvl.shape[0]
                in_b = (cand_n >= 0) & (cand_n < n_lvl)
                safe_n = torch.where(in_b, cand_n, torch.zeros_like(cand_n))
                c_vec = c_lvl[safe_n]  # [Q_c, M, d_idx]
                sc = torch.einsum("qd,qmd->qm", q_idx_c.detach(), c_vec) + b_lvl[safe_n]
                n_scored += q_c * cand_n.shape[-1]
                sc = torch.where(in_b, sc, torch.full_like(sc, float("-inf")))
                k_keep = min(b_sel if lvl == 0 else beam, cand_n.shape[-1])
                _, kept = _deterministic_topk_uid_tiebreak(sc, cand_n, cand_n, k_keep)
                if lvl > 0:
                    child_n = levels[lvl - 1].shape[0]
                    offs = torch.arange(8, dtype=torch.int64, device=device).view(1, 1, 8)
                    ch = kept.unsqueeze(-1) * 8 + offs
                    ch = torch.where(
                        (kept.unsqueeze(-1) >= 0) & (ch < child_n), ch, torch.full_like(ch, -1)
                    )
                    cand_n = ch.view(q_c, -1)
                else:
                    sel_blocks = kept

        # Stage 2: expand selected coarse blocks -> candidate local indices (<= b_sel * block_size).
        blk = self.block_size
        offs = torch.arange(blk, dtype=torch.int64, device=device).view(1, 1, blk)
        pos_in_order = sel_blocks.unsqueeze(-1) * blk + offs  # [Q_c, b_sel, blk]
        in_b = (sel_blocks.unsqueeze(-1) >= 0) & (pos_in_order < n_src)
        safe_pos = torch.where(in_b, pos_in_order, torch.zeros_like(pos_in_order)).view(q_c, -1)
        in_b_flat = in_b.view(q_c, -1)

        # Map ordered positions back to canonical local indices (asset_uid-sorted).
        cand_local = torch.where(
            in_b_flat, block_order_perm[safe_pos], torch.full_like(safe_pos, -1)
        )
        safe_local = torch.where(cand_local >= 0, cand_local, torch.zeros_like(cand_local))
        cand_uid = torch.where(
            cand_local >= 0, uid_all[safe_local], torch.full_like(cand_local, -1)
        )
        cand_k = k_idx_all[safe_local]  # [Q_c, C_cand, d_idx]

        z_cand = torch.einsum("qd,qcd->qc", q_idx_c.detach(), cand_k.detach())
        n_scored += q_c * cand_local.shape[-1]
        valid_cand = (cand_local >= 0) & (cand_local != q_global.unsqueeze(1))
        rank_s = torch.where(valid_cand, z_cand, torch.full_like(z_cand, float("-inf")))

        _, sel_local = _deterministic_topk_uid_tiebreak(rank_s, cand_local, cand_uid, k_eff)

        # Re-evaluate differentiable z_idx ONLY on the selected K_peer edges!
        sel_valid = sel_local >= 0
        safe_sel = torch.where(sel_valid, sel_local, torch.zeros_like(sel_local))
        k_sel = k_idx_all[safe_sel]  # [Q_c, K_eff, d_idx]
        z_sel = torch.einsum("qd,qkd->qk", q_idx_c, k_sel)
        z_sel = torch.where(sel_valid, z_sel, torch.zeros_like(z_sel))
        return sel_local, z_sel, n_scored

    def _branch_b_peer_attention(
        self,
        x_q: torch.Tensor,
        x_src: torch.Tensor,
        q_h_query: torch.Tensor,
        k_h_src: torch.Tensor,
        v_h_src: torch.Tensor,
        uid_src: torch.Tensor,
        sector_src: torch.Tensor | None,
        q_self_src_idx: torch.Tensor,
        *,
        force_sparse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Branch B1: subquadratic contemporaneous sparse peer attention (separate softmax)."""
        n_q = x_q.shape[0]
        n_src = x_src.shape[0]
        device = x_q.device
        if n_src <= 1 or n_q == 0:
            return (
                torch.zeros(x_q.shape, dtype=torch.float64, device=device),
                torch.full((n_q, 0), -1, dtype=torch.int64, device=device),
                torch.zeros(0, dtype=torch.float64, device=device),
                0,
            )

        # Pass 10B P1-2: Overflow-free FP64 row-max-prescaled L2 normalization (handles x = 2^70+).
        def _safe_idx_norm(lin: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
            raw64 = torch.nn.functional.linear(
                inp.to(torch.float64),
                lin.weight.to(torch.float64),
                lin.bias.to(torch.float64) if lin.bias is not None else None,
            )
            r_scale = torch.amax(raw64.abs(), dim=-1, keepdim=True)
            has_pos = r_scale > 0.0
            u = torch.where(has_pos, raw64 / torch.where(has_pos, r_scale, 1.0), 0.0)
            u_norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
            full_norm = u_norm * r_scale
            normed = torch.where(
                full_norm > 1e-6,
                u / torch.where(u_norm > 0.0, u_norm, 1.0),
                raw64 / 1e-6,
            )
            return normed.to(torch.float32)

        q_idx = _safe_idx_norm(self.w_q_idx, x_q)
        k_idx = _safe_idx_norm(self.w_k_idx, x_src)

        use_dense_scan = (n_src <= self.dense_threshold) and (not force_sparse)

        # Canonical permutation-invariant block grouping: (sector_id ASC, asset_uid ASC).
        if sector_src is not None:
            block_order_perm = torch.argsort(sector_src, stable=True)
        else:
            block_order_perm = torch.arange(n_src, dtype=torch.int64, device=device)

        blk = self.block_size
        n_blocks = (n_src + blk - 1) // blk
        pad = n_blocks * blk - n_src
        k_ordered = k_idx.detach()[block_order_perm].to(torch.float64)
        if pad > 0:
            k_ordered = torch.cat(
                [k_ordered, torch.zeros((pad, self.d_idx), dtype=torch.float64, device=device)],
                dim=0,
            )
        # FP64 normalized centroids per block.
        centroids64 = k_ordered.view(n_blocks, blk, self.d_idx).sum(dim=1)
        c_norm = torch.linalg.vector_norm(centroids64, dim=-1, keepdim=True).clamp(min=1e-12)
        block_centroids = (centroids64 / c_norm).to(torch.float32)

        k_eff = min(self.k_peer, n_src - 1)
        o_peer_h = torch.empty(q_h_query.shape, dtype=torch.float64, device=device)
        all_sel_local = torch.full((n_q, k_eff), -1, dtype=torch.int64, device=device)
        total_scored = 0

        # Chunk along queries for tiny peak RAM even at N = 10,370.
        q_chunk = 1024
        for q0 in range(0, n_q, q_chunk):
            q1 = min(q0 + q_chunk, n_q)
            sel_local, z_sel, n_sc = self._select_peer_candidates_for_chunk(
                q_idx[q0:q1],
                k_idx,
                uid_src,
                block_centroids,
                block_order_perm,
                q_self_src_idx[q0:q1],
                n_src,
                use_dense_scan,
            )
            total_scored += n_sc
            k_sel = int(sel_local.shape[-1])
            all_sel_local[q0:q1, :k_sel] = sel_local.detach()

            sel_valid = sel_local >= 0  # [Q_c, k_sel]
            safe_sel = torch.where(sel_valid, sel_local, torch.zeros_like(sel_local))

            # Differentiable log-sigmoid route injection (live grads to W_q_idx & W_k_idx!).
            route_bias = self.alpha_route * torch.log(
                torch.sigmoid(z_sel / self.tau_idx) + 1e-4
            )  # [Q_c, k_sel]
            route_bias_h = route_bias.unsqueeze(0).expand(self.n_heads, -1, -1)

            # Gather selected fine K, V from causal source pool: [H, Q_c, k_sel, D_h].
            flat_sel = safe_sel.reshape(-1)
            k_g = k_h_src[:, flat_sel, :].view(self.n_heads, q1 - q0, k_sel, self.head_dim)
            v_g = v_h_src[:, flat_sel, :].view(self.n_heads, q1 - q0, k_sel, self.head_dim)
            m_g = sel_valid.unsqueeze(0).expand(self.n_heads, -1, -1)

            o_peer_h[:, q0:q1, :] = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q_h_query[:, q0:q1, :],
                k_g,
                v_g,
                m_g,
                softcap=self.softcap,
                route_bias=route_bias_h,
                block_n=64,
                return_fp64=True,
            )

        # Usage counts per block (diagnostic for Aux-Loss-Free balancing).
        with torch.no_grad():
            inv_perm = torch.empty_like(block_order_perm)
            inv_perm[block_order_perm] = torch.arange(n_src, dtype=torch.int64, device=device)
            valid_e = all_sel_local >= 0
            used_pos = inv_perm[all_sel_local[valid_e]]
            used_blk = used_pos // blk
            usage = torch.zeros(n_blocks, dtype=torch.float64, device=device)
            if used_blk.numel() > 0:
                usage.scatter_add_(
                    0, used_blk, torch.ones(used_blk.numel(), dtype=torch.float64, device=device)
                )

        o_peer = o_peer_h.transpose(0, 1).contiguous().view(n_q, self.d_model)
        return o_peer, all_sel_local, usage, total_scored

    def _branch_b_lead_attention(
        self,
        x_p: torch.Tensor,
        q_h: torch.Tensor,
        uid_q: torch.Tensor,
        dec_ts_p: torch.Tensor,
        lead_bundle: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Branch B2: strictly lagged ``DeltaLag`` leader attention (``j != i``, own softmax)."""
        n_p = x_p.shape[0]
        device = x_p.device
        if lead_bundle is None or int(lead_bundle["states"].shape[0]) == 0:
            return torch.zeros(x_p.shape, dtype=torch.float64, device=device), None

        lead_states = lead_bundle["states"]  # [M_lead, D]
        lead_uids = lead_bundle["asset_uid"]  # [M_lead]
        lead_ts = lead_bundle["avail_ts_ns"]  # [M_lead]
        lead_lags = lead_bundle["lag_slot"]  # [M_lead]
        m_lead = int(lead_states.shape[0])

        # Add explicit lag embedding e_tau in FP64 (Pass 11B P0-4 & P1-1: FLT_MAX-safe).
        lead_h = lead_states.to(torch.float64) + self.lag_embed(lead_lags).to(torch.float64)
        k_lead_h = (
            torch.nn.functional.linear(
                lead_h,
                self.w_k_lead.weight.to(torch.float64),
                self.w_k_lead.bias.to(torch.float64) if self.w_k_lead.bias is not None else None,
            )
            .view(m_lead, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )
        v_lead_h = (
            torch.nn.functional.linear(
                lead_h,
                self.w_v_lead.weight.to(torch.float64),
                self.w_v_lead.bias.to(torch.float64) if self.w_v_lead.bias is not None else None,
            )
            .view(m_lead, self.n_heads, self.head_dim)
            .transpose(0, 1)
        )

        def _safe_lead_norm(lin: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
            raw64 = torch.nn.functional.linear(
                inp.to(torch.float64),
                lin.weight.to(torch.float64),
                lin.bias.to(torch.float64) if lin.bias is not None else None,
            )
            r_scale = torch.amax(raw64.abs(), dim=-1, keepdim=True)
            has_pos = r_scale > 0.0
            u = torch.where(has_pos, raw64 / torch.where(has_pos, r_scale, 1.0), 0.0)
            u_norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
            full_norm = u_norm * r_scale
            normed = torch.where(
                full_norm > 1e-6,
                u / torch.where(u_norm > 0.0, u_norm, 1.0),
                raw64 / 1e-6,
            )
            return normed.to(torch.float32)

        q_l_idx = _safe_lead_norm(self.w_q_lead_idx, x_p)
        k_l_idx = _safe_lead_norm(self.w_k_lead_idx, lead_h)

        k_eff = min(self.k_lead, m_lead)
        o_lead_h = torch.empty(q_h.shape, dtype=torch.float64, device=device)
        all_sel_lead = torch.full((n_p, k_eff), -1, dtype=torch.int64, device=device)
        q_chunk = 512

        # If m_lead is large (> dense_threshold) AND every gathered leader is strictly causal
        # for all queries in this partition (so coarse centroids never mix future leaders into
        # an earlier query's Stage-1 routing), use 2-stage coarse block indexing.
        lead_ts_ok = _valid_clock_mask(lead_ts)
        all_leaders_causal = bool((lead_ts_ok & (lead_ts <= torch.amin(dec_ts_p))).all().item())
        use_coarse_lead = (m_lead > self.dense_threshold) and all_leaders_causal
        if use_coarse_lead:
            blk = self.block_size
            n_lb = (m_lead + blk - 1) // blk
            pad = n_lb * blk - m_lead
            kl64 = k_l_idx.detach().to(torch.float64)
            if pad > 0:
                kl64 = torch.cat(
                    [kl64, torch.zeros((pad, self.d_idx), dtype=torch.float64, device=device)],
                    dim=0,
                )
            lc64 = kl64.view(n_lb, blk, self.d_idx).sum(dim=1)
            lc_norm = torch.linalg.vector_norm(lc64, dim=-1, keepdim=True).clamp(min=1e-12)
            lead_centroids = (lc64 / lc_norm).to(torch.float32)
            # Pass 9B #22: Multilevel radix-8 centroid tree for large lead pools (O(Q log M))!
            lead_levels: list[torch.Tensor] = [lead_centroids]
            if lead_centroids.shape[0] > 256:
                cur_lc = lead_centroids
                while cur_lc.shape[0] > 8:
                    n_cur_l = cur_lc.shape[0]
                    n_par_l = (n_cur_l + 7) // 8
                    pad_l = n_par_l * 8 - n_cur_l
                    cur_lp = (
                        torch.cat(
                            [
                                cur_lc,
                                torch.zeros((pad_l, self.d_idx), dtype=cur_lc.dtype, device=device),
                            ],
                            dim=0,
                        )
                        if pad_l > 0
                        else cur_lc
                    )
                    par_l = cur_lp.view(n_par_l, 8, self.d_idx).sum(dim=1)
                    par_ln = torch.linalg.vector_norm(par_l, dim=-1, keepdim=True).clamp(min=1e-12)
                    cur_lc = par_l / par_ln
                    lead_levels.append(cur_lc)

        for q0 in range(0, n_p, q_chunk):
            q1 = min(q0 + q_chunk, n_p)
            q_c = q1 - q0
            q_uid_c = uid_q[q0:q1].unsqueeze(1)
            if not use_coarse_lead:
                z_all = torch.matmul(q_l_idx[q0:q1].detach(), k_l_idx.detach().transpose(0, 1))
                cand_idx = (
                    torch.arange(m_lead, dtype=torch.int64, device=device)
                    .unsqueeze(0)
                    .expand(q_c, m_lead)
                )
                cand_uid = lead_uids.unsqueeze(0).expand(q_c, m_lead)
                cand_lag = lead_lags.unsqueeze(0).expand(q_c, m_lead)
                # Enforce strict cross-asset leader contract j != i (Pass 8B #23)!
                not_self = lead_uids.unsqueeze(0) != q_uid_c
                causal_ok = (
                    lead_ts_ok.unsqueeze(0)
                    & not_self
                    & (lead_ts.unsqueeze(0) <= dec_ts_p[q0:q1].unsqueeze(1))
                )
                rank_s = torch.where(causal_ok, z_all, torch.full_like(z_all, float("-inf")))
                _, sel_l = _deterministic_topk_uid_tiebreak(
                    rank_s, cand_idx, cand_uid, k_eff, secondary_tie=cand_lag
                )
            else:
                b_sel = min(self.n_select_blocks, lead_centroids.shape[0])
                if len(lead_levels) == 1:
                    b_sc = torch.matmul(q_l_idx[q0:q1].detach(), lead_centroids.transpose(0, 1))
                    sel_b = torch.argsort(b_sc, dim=-1, descending=True, stable=True)[:, :b_sel]
                else:
                    cand_n = (
                        torch.arange(lead_levels[-1].shape[0], dtype=torch.int64, device=device)
                        .unsqueeze(0)
                        .expand(q_c, -1)
                    )
                    beam_l = max(b_sel, 8)
                    for lvl_l in range(len(lead_levels) - 1, -1, -1):
                        c_lvl = lead_levels[lvl_l]
                        n_lvl = c_lvl.shape[0]
                        in_bl = (cand_n >= 0) & (cand_n < n_lvl)
                        safe_nl = torch.where(in_bl, cand_n, torch.zeros_like(cand_n))
                        sc_l = torch.einsum("qd,qmd->qm", q_l_idx[q0:q1].detach(), c_lvl[safe_nl])
                        sc_l = torch.where(in_bl, sc_l, torch.full_like(sc_l, float("-inf")))
                        k_kl = min(b_sel if lvl_l == 0 else beam_l, cand_n.shape[-1])
                        _, kept_l = _deterministic_topk_uid_tiebreak(sc_l, cand_n, cand_n, k_kl)
                        if lvl_l > 0:
                            ch_n = lead_levels[lvl_l - 1].shape[0]
                            o8 = torch.arange(8, dtype=torch.int64, device=device).view(1, 1, 8)
                            ch_l = kept_l.unsqueeze(-1) * 8 + o8
                            ch_l = torch.where(
                                (kept_l.unsqueeze(-1) >= 0) & (ch_l < ch_n),
                                ch_l,
                                torch.full_like(ch_l, -1),
                            )
                            cand_n = ch_l.view(q_c, -1)
                        else:
                            sel_b = kept_l
                offs = torch.arange(self.block_size, dtype=torch.int64, device=device).view(
                    1, 1, self.block_size
                )
                cand_idx = (sel_b.unsqueeze(-1) * self.block_size + offs).view(q_c, -1)
                in_b = cand_idx < m_lead
                safe_c = torch.where(in_b, cand_idx, torch.zeros_like(cand_idx))
                cand_uid = torch.where(in_b, lead_uids[safe_c], torch.full_like(cand_idx, -1))
                cand_lag = torch.where(
                    in_b, lead_lags[safe_c], torch.full_like(cand_idx, self.n_lags)
                )
                not_self = cand_uid != q_uid_c
                causal_ok = (
                    in_b
                    & not_self
                    & lead_ts_ok[safe_c]
                    & (lead_ts[safe_c] <= dec_ts_p[q0:q1].unsqueeze(1))
                )
                z_c = torch.einsum("qd,qcd->qc", q_l_idx[q0:q1].detach(), k_l_idx.detach()[safe_c])
                rank_s = torch.where(causal_ok, z_c, torch.full_like(z_c, float("-inf")))
                _, sel_l = _deterministic_topk_uid_tiebreak(
                    rank_s, cand_idx, cand_uid, k_eff, secondary_tie=cand_lag
                )

            k_sel_l = int(sel_l.shape[-1])
            all_sel_lead[q0:q1, :k_sel_l] = sel_l.detach()
            sel_valid = sel_l >= 0
            safe_sel = torch.where(sel_valid, sel_l, torch.zeros_like(sel_l))
            z_sel = torch.einsum("qd,qkd->qk", q_l_idx[q0:q1], k_l_idx[safe_sel])
            z_sel = torch.where(sel_valid, z_sel, torch.zeros_like(z_sel))
            route_bias = self.alpha_route * torch.log(torch.sigmoid(z_sel / self.tau_idx) + 1e-4)
            rb_h = route_bias.unsqueeze(0).expand(self.n_heads, -1, -1)

            flat_s = safe_sel.reshape(-1)
            k_g = k_lead_h[:, flat_s, :].view(self.n_heads, q_c, k_sel_l, self.head_dim)
            v_g = v_lead_h[:, flat_s, :].view(self.n_heads, q_c, k_sel_l, self.head_dim)
            m_g = sel_valid.unsqueeze(0).expand(self.n_heads, -1, -1)

            o_lead_h[:, q0:q1, :] = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q_h[:, q0:q1, :],
                k_g,
                v_g,
                m_g,
                softcap=self.softcap,
                route_bias=rb_h,
                block_n=64,
                return_fp64=True,
            )

        return o_lead_h.transpose(0, 1).contiguous().view(n_p, self.d_model), all_sel_lead

    def forward(
        self,
        x: torch.Tensor,
        *,
        asset_uid: torch.Tensor,
        market_id: torch.Tensor,
        instrument_type: torch.Tensor,
        asset_mask: torch.Tensor | None = None,
        ts_avail_ns: torch.Tensor | None = None,
        decision_ts_ns: torch.Tensor | int | None = None,
        sector_id: torch.Tensor | None = None,
        liquidity_weight: torch.Tensor | None = None,
        macro_tokens_by_partition: dict[tuple[int, int], torch.Tensor] | None = None,
        macro_avail_ts_by_partition: dict[tuple[int, int], torch.Tensor] | None = None,
        lead_ring: CausalLeadLagRingBuffer | None = None,
        current_session_idx: int = 0,
        enabled: bool | None = None,
        force_sparse: bool = False,
        return_trace: bool = False,
        use_fused_triton_csssa: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, CrossSectionalSSATrace]:
        """Forward pass for ``CS-SSA`` over a cross-sectional panel ``[N, D]``."""
        # Pass 12B P1-1 (#1934): Enforce strict IEEE FP32/FP64 dtypes, FP32 params, and
        # zero mixed-precision context BEFORE the enabled=False short-circuit!
        _assert_ieee_float_tensor(x, "x")
        _assert_no_mixed_precision_context(x.device)
        if liquidity_weight is not None:
            _assert_ieee_float_tensor(liquidity_weight, "liquidity_weight")
        if macro_tokens_by_partition is not None:
            for pk_m, mt_m in macro_tokens_by_partition.items():
                _assert_ieee_float_tensor(mt_m, f"macro_tokens_by_partition[{pk_m}]")
        _assert_strict_fp32_parameters(self)

        is_enabled = self.enabled if enabled is None else bool(enabled)
        if not is_enabled:
            x_g = _attach_strict_fp32_backward_guard(x, "CrossSectionalSSA.forward")
            if return_trace:
                return x_g, CrossSectionalSSATrace(mode="disabled")
            return x_g

        if x.ndim != 2:
            raise ValueError(f"Expected 2D panel [N, D], got shape {tuple(x.shape)}")
        n_total, dim = x.shape
        if dim != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {dim}")
        x = x.to(torch.float32)
        device = x.device
        if n_total == 0:
            x_empty = _attach_strict_fp32_backward_guard(x.clone(), "CrossSectionalSSA.forward")
            if return_trace:
                return x_empty, CrossSectionalSSATrace(mode="active")
            return x_empty
        cur_sess_i = _checked_scalar_clock_int(current_session_idx, "current_session_idx")

        # Pass 11B P1-2: Strict signed-integer validation rejects float/bool/uint UIDs & markets!
        uids = _as_checked_signed_int64_tensor(asset_uid, "asset_uid", device)
        mkts = _as_checked_signed_int64_tensor(market_id, "market_id", device)
        insts = _as_checked_signed_int64_tensor(instrument_type, "instrument_type", device)
        if not (uids.shape == mkts.shape == insts.shape == (n_total,)):
            raise ValueError("asset_uid, market_id, instrument_type must all have shape [N]")

        if asset_mask is None:
            base_valid = uids >= 0
        else:
            base_valid = asset_mask.to(device=device, dtype=torch.bool) & (uids >= 0)

        # P0-10 fail-closed clock pairing: NEVER silently disable causal filtering when
        # only one of (ts_avail_ns, decision_ts_ns) is supplied!
        if (ts_avail_ns is None) != (decision_ts_ns is None):
            raise ValueError(
                "Both ts_avail_ns and decision_ts_ns must be provided together (or both omitted); "
                "supplying only one clock cannot silently disable causal filtering."
            )
        has_clocks = (ts_avail_ns is not None) and (decision_ts_ns is not None)
        if macro_avail_ts_by_partition is not None and not has_clocks:
            raise ValueError(
                "macro_avail_ts_by_partition requires both ts_avail_ns and decision_ts_ns."
            )
        if ts_avail_ns is not None:
            ts_a = _as_checked_signed_int64_tensor(ts_avail_ns, "ts_avail_ns", device)
            if ts_a.shape != (n_total,):
                raise ValueError(f"ts_avail_ns shape {tuple(ts_a.shape)} != ({n_total},)")
        else:
            ts_a = torch.zeros((n_total,), dtype=torch.int64, device=device)

        if decision_ts_ns is None:
            dec_ts = torch.zeros((n_total,), dtype=torch.int64, device=device)
        elif isinstance(decision_ts_ns, torch.Tensor):
            dec_ts = _as_checked_signed_int64_tensor(decision_ts_ns, "decision_ts_ns", device)
            if dec_ts.shape != (n_total,):
                raise ValueError(f"decision_ts_ns shape {tuple(dec_ts.shape)} != ({n_total},)")
        else:
            dec_i = _checked_scalar_clock_int(decision_ts_ns, "decision_ts_ns")
            dec_ts = torch.full((n_total,), dec_i, dtype=torch.int64, device=device)

        # Row-level self-availability guard (P0-10): unavailable OR sentinel INT64_MIN/NaT rows
        # MUST NOT leak their own x[i] through Q, gates, landmarks, peers, or residual output!
        row_avail = (
            (_valid_clock_mask(ts_a) & _valid_clock_mask(dec_ts) & (ts_a <= dec_ts))
            if has_clocks
            else torch.ones((n_total,), dtype=torch.bool, device=device)
        )
        x_res = torch.where(row_avail.unsqueeze(-1), x, torch.zeros_like(x))

        sec_all = (
            _as_checked_signed_int64_tensor(sector_id, "sector_id", device)
            if sector_id is not None
            else None
        )
        liq_all = (
            liquidity_weight.to(device=device, dtype=torch.float32)
            if liquidity_weight is not None
            else None
        )

        # Opt-in K2-CSSSA certified single-pass FM-8 masked kernel (zero .tolist() dict bucketing!)
        eff_fused_cs = (
            self.use_fused_triton_csssa
            if use_fused_triton_csssa is None
            else bool(use_fused_triton_csssa)
        )
        if (
            eff_fused_cs
            and lead_ring is None
            and macro_tokens_by_partition is None
            and not has_clocks
            and not force_sparse
            and not return_trace
            and n_total <= self.dense_threshold
            and self.head_dim <= 256
        ):
            from mars_titan.v15.kernels.triton_v15_ssa_kernels import fused_fm8_csssa_fp32

            capturing = _is_cuda_stream_capturing(device)
            eff_mask = base_valid & row_avail
            x_clean = torch.where(eff_mask.unsqueeze(-1), x, torch.zeros_like(x))
            q_f = self.w_q(x_clean).view(1, n_total, self.n_heads, self.head_dim).transpose(1, 2)
            k_f = self.w_k(x_clean).view(1, n_total, self.n_heads, self.head_dim).transpose(1, 2)
            v_f = self.w_v(x_clean).view(1, n_total, self.n_heads, self.head_dim).transpose(1, 2)
            # Collision-free non-negative dense IDs over full 128-bit (market_id, inst) (#2700 #8)
            fm8_id = _canonical_nonneg_fm8_pair_ids(mkts, insts)
            o_f = fused_fm8_csssa_fp32(
                q_f,
                k_f,
                v_f,
                fm8_id.unsqueeze(0),
                valid_mask=eff_mask.unsqueeze(0),
                temperature=1.0,
                softcap=self.softcap,
                check_finite=not capturing,
                assume_finite_inputs=capturing,
            )
            if isinstance(o_f, tuple):
                o_f = o_f[0]
            o_cat = o_f.transpose(1, 2).contiguous().view(n_total, self.d_model)
            delta_f = torch.where(eff_mask.unsqueeze(-1), self.w_out(o_cat), torch.zeros_like(x))
            return _attach_strict_fp32_backward_guard(
                (x_res.to(torch.float64) + delta_f.to(torch.float64)).to(torch.float32),
                "CrossSectionalSSA.forward",
            )

        # Hard FM-8 pre-summary partitioning by (market_id, instrument_type).
        valid_indices = torch.nonzero(base_valid, as_tuple=False).squeeze(-1)
        if valid_indices.numel() == 0:
            out_empty = _attach_strict_fp32_backward_guard(
                x_res.clone(), "CrossSectionalSSA.forward"
            )
            if return_trace:
                return out_empty, CrossSectionalSSATrace(mode="active")
            return out_empty

        # Group deterministically by sorted unique (market_id, instrument_type) keys.
        # Single batched D2H transfer (1 sync vs N+2 .item() syncs per session; 0-ULP exact).
        v_mkts, v_insts, v_idx_list = (
            torch.stack([mkts[valid_indices], insts[valid_indices], valid_indices], dim=0)
            .cpu()
            .tolist()
        )
        part_buckets: dict[tuple[int, int], list[int]] = {}
        for m_val, inst_val, orig_i in zip(v_mkts, v_insts, v_idx_list, strict=True):
            key = (int(m_val), int(inst_val))
            part_buckets.setdefault(key, []).append(int(orig_i))

        # Scatter disjoint partition outputs in FP64 (autograd-clean via index_copy) before final
        # residual addition -> FP32 (Pass 11B P1-1: prevents premature FP32 saturation!).
        delta_out = torch.zeros(x.shape, dtype=torch.float64, device=device)
        gates_out = (
            torch.zeros((n_total, 3), dtype=torch.float32, device=device) if return_trace else None
        )
        trace = CrossSectionalSSATrace(mode="active")

        for part_key in sorted(part_buckets.keys()):
            raw_idx = torch.tensor(part_buckets[part_key], dtype=torch.int64, device=device)
            # Canonicalize strictly by asset_uid ASC BEFORE any reduction!
            part_uids_raw = uids[raw_idx]
            canon_order = torch.argsort(part_uids_raw, stable=True)
            canon_orig = raw_idx[canon_order]
            uid_p = uids[canon_orig]

            # Fail-closed check: duplicate valid asset_uid in same partition violates §12.2!
            if uid_p.numel() > 1 and bool((uid_p[1:] == uid_p[:-1]).any()):
                raise ValueError(
                    f"Duplicate valid asset_uid detected in partition {part_key}; "
                    "V15 contract requires unique canonical asset_uid per session."
                )

            ts_p = ts_a[canon_orig]
            dec_p = dec_ts[canon_orig]
            q_valid_p = row_avail[canon_orig]
            if not bool(q_valid_p.any()):
                continue

            macro_p = (
                macro_tokens_by_partition.get(part_key)
                if macro_tokens_by_partition is not None
                else None
            )
            macro_ts_p: torch.Tensor | None = None
            if macro_p is not None:
                if macro_p.ndim != 2 or macro_p.shape[1] != self.d_model:
                    raise ValueError(
                        f"macro_tokens_by_partition[{part_key}] must have shape "
                        f"[M_macro, {self.d_model}], got {tuple(macro_p.shape)}"
                    )
                if has_clocks and int(macro_p.shape[0]) > 0:
                    if (
                        macro_avail_ts_by_partition is None
                        or part_key not in macro_avail_ts_by_partition
                    ):
                        raise ValueError(
                            f"macro_avail_ts_by_partition[{part_key}] is required when causal "
                            "clocks are active and macro_tokens_by_partition is non-empty."
                        )
                    macro_ts_p = _as_checked_signed_int64_tensor(
                        macro_avail_ts_by_partition[part_key],
                        f"macro_avail_ts_by_partition[{part_key}]",
                        device,
                    )
                    if macro_ts_p.shape != (macro_p.shape[0],):
                        raise ValueError(
                            f"macro_avail_ts_by_partition[{part_key}] shape "
                            f"{tuple(macro_ts_p.shape)} != ({macro_p.shape[0]},)"
                        )

            # Pass 9B #22 + Pass 11B P0-4 & P1-1: Pre-project Q, K, V ONCE per partition in FP64
            # outside the clock loop (prevents FLT_MAX future rows overflowing w_q/w_k to +-inf
            # -> 0.0 * inf = NaN backward poison AND eliminates intermediate FP32 saturation!).
            n_p_all = int(canon_orig.shape[0])
            x_part = x[canon_orig]
            x_part64 = x_part.to(torch.float64)
            q_h_part = (
                torch.nn.functional.linear(
                    x_part64,
                    self.w_q.weight.to(torch.float64),
                    self.w_q.bias.to(torch.float64) if self.w_q.bias is not None else None,
                )
                .view(n_p_all, self.n_heads, self.head_dim)
                .transpose(0, 1)
            )
            k_h_part = (
                torch.nn.functional.linear(
                    x_part64,
                    self.w_k.weight.to(torch.float64),
                    self.w_k.bias.to(torch.float64) if self.w_k.bias is not None else None,
                )
                .view(n_p_all, self.n_heads, self.head_dim)
                .transpose(0, 1)
            )
            v_h_part = (
                torch.nn.functional.linear(
                    x_part64,
                    self.w_v.weight.to(torch.float64),
                    self.w_v.bias.to(torch.float64) if self.w_v.bias is not None else None,
                )
                .view(n_p_all, self.n_heads, self.head_dim)
                .transpose(0, 1)
            )

            if has_clocks:
                src_ok_p = _valid_clock_mask(ts_p)
                pub_events_set: set[int] = set(ts_p[src_ok_p].tolist())
                if macro_p is not None and macro_ts_p is not None:
                    m_ok_p = _valid_clock_mask(macro_ts_p)
                    pub_events_set.update(macro_ts_p[m_ok_p].tolist())
                if lead_ring is not None:
                    for snap_r in lead_ring._snapshots:
                        r_ok = (
                            (snap_r.market_id == part_key[0])
                            & (snap_r.instrument_type == part_key[1])
                            & _valid_clock_mask(snap_r.avail_ts_ns)
                        )
                        if bool(r_ok.any()):
                            pub_events_set.update(snap_r.avail_ts_ns[r_ok].tolist())
                    for (m_d, it_d, _, _), d_ts_val in lead_ring._delisted_epoch_ts.items():
                        if (m_d, it_d) == part_key:
                            pub_events_set.add(int(d_ts_val))
                    for d_ts_val in lead_ring._global_delisted_epoch_ts.values():
                        pub_events_set.add(int(d_ts_val))
                    for (
                        m_d,
                        it_d,
                        _,
                    ), d_ts_list in lead_ring._part_uid_timestamped_delists.items():
                        if (m_d, it_d) == part_key:
                            pub_events_set.update(int(v) for v in d_ts_list)
                    for d_ts_list in lead_ring._uid_timestamped_delists.values():
                        pub_events_set.update(int(v) for v in d_ts_list)
                pub_events = sorted(pub_events_set)

                # Group valid queries by their causal publication-epoch index (identical source,
                # macro, and lead_ring snapshot pool => bit-identical outputs in O(N log N)!).
                epoch_buckets: dict[int, list[int]] = {}
                valid_q_locs = torch.nonzero(q_valid_p, as_tuple=False).squeeze(-1).tolist()
                dec_p_list = dec_p.tolist()
                for ql in valid_q_locs:
                    ep_idx = bisect.bisect_right(pub_events, int(dec_p_list[ql]))
                    epoch_buckets.setdefault(ep_idx, []).append(int(ql))
                grouped_jobs: list[tuple[int, torch.Tensor]] = []
                for ep_idx in sorted(epoch_buckets.keys()):
                    q_loc_t = torch.tensor(epoch_buckets[ep_idx], dtype=torch.int64, device=device)
                    d_cut_eff = int(torch.amax(dec_p[q_loc_t]).item())
                    grouped_jobs.append((d_cut_eff, q_loc_t))
            else:
                grouped_jobs = [(0, torch.arange(n_p_all, dtype=torch.int64, device=device))]

            clock_groups: list[ClockGroupTrace] = []
            part_scored_total = 0
            part_usage_total = torch.zeros(0, dtype=torch.float64, device=device)

            for d_cut, q_local in grouped_jobs:
                if has_clocks:
                    src_local = torch.nonzero(
                        _valid_clock_mask(ts_p) & (ts_p <= d_cut), as_tuple=False
                    ).squeeze(-1)
                else:
                    src_local = q_local

                if q_local.numel() == 0 or src_local.numel() == 0:
                    continue

                q_orig = canon_orig[q_local]
                src_orig = canon_orig[src_local]
                n_q = q_orig.shape[0]
                n_src = src_orig.shape[0]

                is_full_src = n_src == n_p_all
                x_src = x_part if is_full_src else x_part[src_local]
                uid_src = uid_p if is_full_src else uid_p[src_local]
                sec_src = sec_all[src_orig] if sec_all is not None else None
                liq_src = liq_all[src_orig] if liq_all is not None else None
                k_h_src = k_h_part if is_full_src else k_h_part[:, src_local, :]
                v_h_src = v_h_part if is_full_src else v_h_part[:, src_local, :]

                if macro_p is not None and macro_ts_p is not None:
                    macro_ok = _valid_clock_mask(macro_ts_p) & (macro_ts_p <= d_cut)
                    macro_p_cut = macro_p[macro_ok] if bool(macro_ok.any()) else None
                else:
                    macro_p_cut = macro_p

                if n_q == n_src and bool((q_local == src_local).all()):
                    x_q = x_src
                    q_self_src_idx = torch.arange(n_q, dtype=torch.int64, device=device)
                    q_h_query = q_h_part if is_full_src else q_h_part[:, q_local, :]
                else:
                    x_q = x_part[q_local]
                    q_self_src_idx = torch.searchsorted(src_local, q_local)
                    q_h_query = q_h_part[:, q_local, :]

                # Branch A: Unconditional landmarks built STRICTLY from src & macro <= d_cut.
                o_land = self._branch_a_landmarks(
                    x_src, q_h_query, k_h_src, v_h_src, sec_src, liq_src, macro_p_cut
                )

                # Branch B1: Contemporaneous sparse peers built STRICTLY from src.
                o_peer, sel_peer, blk_usage, n_scored = self._branch_b_peer_attention(
                    x_q,
                    x_src,
                    q_h_query,
                    k_h_src,
                    v_h_src,
                    uid_src,
                    sec_src,
                    q_self_src_idx,
                    force_sparse=force_sparse,
                )
                part_scored_total += n_scored
                # Pass 8B #20: Accumulate block usage across ALL decision clock groups!
                if blk_usage.numel() > 0:
                    if part_usage_total.numel() == 0:
                        part_usage_total = blk_usage.clone()
                    elif blk_usage.numel() == part_usage_total.numel():
                        part_usage_total = part_usage_total + blk_usage
                    else:
                        max_nb = max(int(part_usage_total.numel()), int(blk_usage.numel()))
                        acc_u = torch.zeros(max_nb, dtype=torch.float64, device=device)
                        acc_u[: part_usage_total.numel()] += part_usage_total
                        acc_u[: blk_usage.numel()] += blk_usage
                        part_usage_total = acc_u

                # Branch B2: Strictly lagged leaders cut off at THIS query group's d_cut.
                uid_q = uids[q_orig]
                dec_q = dec_ts[q_orig]
                lead_bundle = None
                if lead_ring is not None:
                    lead_bundle = lead_ring.gather_for_partition(
                        market_id=part_key[0],
                        instrument_type=part_key[1],
                        current_session_idx=cur_sess_i,
                        decision_ts_ns_max=int(torch.amax(dec_q).item()),
                        device=device,
                    )
                o_lead, sel_lead = self._branch_b_lead_attention(
                    x_q, q_h_query, uid_q, dec_q, lead_bundle
                )

                # 3-branch fusion in FP64 (including gate_mlp!) before final residual -> FP32
                # (Pass 11B P0-4 & P1-1: prevents FLT_MAX gate overflow & intermediate FP32 clamp!).
                g_h64 = x_q.to(torch.float64)
                for sub_g in self.gate_mlp:
                    if isinstance(sub_g, nn.Linear):
                        g_h64 = torch.nn.functional.linear(
                            g_h64,
                            sub_g.weight.to(torch.float64),
                            sub_g.bias.to(torch.float64) if sub_g.bias is not None else None,
                        )
                    elif isinstance(sub_g, nn.SiLU):
                        g_h64 = torch.nn.functional.silu(g_h64)
                    else:
                        g_h64 = sub_g(g_h64)
                raw_g64 = torch.sigmoid(g_h64)  # [N_q, 3] FP64
                g_land64 = self.g_land_floor + (1.0 - self.g_land_floor) * raw_g64[:, 0:1]
                g_lead64 = raw_g64[:, 1:2]
                g_peer64 = raw_g64[:, 2:3]

                o_fused64 = g_land64 * o_land + g_lead64 * o_lead + g_peer64 * o_peer
                grp_delta64 = torch.nn.functional.linear(
                    o_fused64,
                    self.w_out.weight.to(torch.float64),
                    self.w_out.bias.to(torch.float64) if self.w_out.bias is not None else None,
                )
                delta_out = delta_out.index_copy(0, q_orig, grp_delta64)

                if return_trace:
                    if gates_out is None:
                        raise RuntimeError("Internal invariant violation: gates_out is None")
                    gates_out[q_orig] = (
                        torch.cat([g_land64, g_lead64, g_peer64], dim=-1).to(torch.float32).detach()
                    )
                    clock_groups.append(
                        ClockGroupTrace(
                            decision_ts_ns=int(d_cut),
                            query_orig_indices=q_orig.detach(),
                            source_orig_indices=src_orig.detach(),
                            peer_indices=sel_peer.detach(),
                            lead_indices=sel_lead.detach() if sel_lead is not None else None,
                            lead_bundle=lead_bundle,
                            n_candidates_scored=n_scored,
                        )
                    )

            if return_trace and clock_groups:
                first_cg = clock_groups[0]
                trace.partitions[part_key] = PartitionTrace(
                    partition_key=part_key,
                    canon_orig_indices=(
                        first_cg.query_orig_indices
                        if len(clock_groups) == 1
                        else canon_orig[q_valid_p].detach()
                    ),
                    peer_indices=first_cg.peer_indices,
                    lead_indices=first_cg.lead_indices,
                    lead_bundle=first_cg.lead_bundle,
                    n_candidates_scored=part_scored_total,
                    clock_groups=clock_groups,
                )
                trace.block_usage_counts[part_key] = part_usage_total.detach()

        h_out = _attach_strict_fp32_backward_guard(
            (x_res.to(torch.float64) + delta_out).to(torch.float32),
            "CrossSectionalSSA.forward",
        )
        if return_trace:
            trace.branch_gates = gates_out
            return h_out, trace
        return h_out


@torch.no_grad()
def cross_sectional_ssa_fp64_reference(
    module: CrossSectionalSSA,
    x: torch.Tensor,
    *,
    asset_uid: torch.Tensor,
    market_id: torch.Tensor,
    instrument_type: torch.Tensor,
    asset_mask: torch.Tensor | None = None,
    ts_avail_ns: torch.Tensor | None = None,
    decision_ts_ns: torch.Tensor | int | None = None,
    sector_id: torch.Tensor | None = None,
    liquidity_weight: torch.Tensor | None = None,
    macro_tokens_by_partition: dict[tuple[int, int], torch.Tensor] | None = None,
    macro_avail_ts_by_partition: dict[tuple[int, int], torch.Tensor] | None = None,
    lead_ring: CausalLeadLagRingBuffer | None = None,
    current_session_idx: int = 0,
    force_sparse: bool = False,
    fixed_trace: CrossSectionalSSATrace | None = None,
) -> torch.Tensor:
    """Exact pure-IEEE-FP64 dense-masked reference for ``CrossSectionalSSA`` parity auditing."""
    _assert_ieee_float_tensor(x, "x")
    _assert_no_mixed_precision_context(x.device)
    if liquidity_weight is not None:
        _assert_ieee_float_tensor(liquidity_weight, "liquidity_weight")
    if macro_tokens_by_partition is not None:
        for pk_m, mt_m in macro_tokens_by_partition.items():
            _assert_ieee_float_tensor(mt_m, f"macro_tokens_by_partition[{pk_m}]")
    _assert_strict_fp32_parameters(module)
    if not module.enabled:
        return x.to(torch.float64).clone()

    if (ts_avail_ns is None) != (decision_ts_ns is None):
        raise ValueError(
            "Both ts_avail_ns and decision_ts_ns must be provided together (or both omitted); "
            "supplying only one clock cannot silently disable causal filtering."
        )
    has_clocks = (ts_avail_ns is not None) and (decision_ts_ns is not None)
    if macro_avail_ts_by_partition is not None and not has_clocks:
        raise ValueError(
            "macro_avail_ts_by_partition requires both ts_avail_ns and decision_ts_ns."
        )

    if fixed_trace is None:
        _, fixed_trace = module.forward(
            x,
            asset_uid=asset_uid,
            market_id=market_id,
            instrument_type=instrument_type,
            asset_mask=asset_mask,
            ts_avail_ns=ts_avail_ns,
            decision_ts_ns=decision_ts_ns,
            sector_id=sector_id,
            liquidity_weight=liquidity_weight,
            macro_tokens_by_partition=macro_tokens_by_partition,
            macro_avail_ts_by_partition=macro_avail_ts_by_partition,
            lead_ring=lead_ring,
            current_session_idx=current_session_idx,
            force_sparse=force_sparse,
            return_trace=True,
        )

    x64 = x.to(torch.float64)
    n_total = x64.shape[0]
    device = x64.device
    # Pass 11B P1-2: Strict signed-integer validation even when fixed_trace is supplied!
    _as_checked_signed_int64_tensor(asset_uid, "asset_uid", device)
    _as_checked_signed_int64_tensor(market_id, "market_id", device)
    _as_checked_signed_int64_tensor(instrument_type, "instrument_type", device)

    if has_clocks:
        ts_a = _as_checked_signed_int64_tensor(
            ts_avail_ns,
            "ts_avail_ns",
            device,  # type: ignore[arg-type]
        )
        if isinstance(decision_ts_ns, torch.Tensor):
            dec_ts = _as_checked_signed_int64_tensor(decision_ts_ns, "decision_ts_ns", device)
        else:
            dec_i = _checked_scalar_clock_int(decision_ts_ns, "decision_ts_ns")
            dec_ts = torch.full((n_total,), dec_i, dtype=torch.int64, device=device)
        row_avail = _valid_clock_mask(ts_a) & _valid_clock_mask(dec_ts) & (ts_a <= dec_ts)
    else:
        row_avail = torch.ones((n_total,), dtype=torch.bool, device=device)
    x64_res = torch.where(row_avail.unsqueeze(-1), x64, torch.zeros_like(x64))

    sec_all = (
        _as_checked_signed_int64_tensor(sector_id, "sector_id", device)
        if sector_id is not None
        else None
    )
    liq_all = (
        liquidity_weight.to(device=device, dtype=torch.float64)
        if liquidity_weight is not None
        else None
    )

    def _lin64(lin: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
        w64 = lin.weight.to(torch.float64)
        b64 = lin.bias.to(torch.float64) if lin.bias is not None else None
        return torch.nn.functional.linear(inp, w64, b64)

    delta_out = torch.zeros_like(x64)

    for part_key, p_trace in fixed_trace.partitions.items():
        macro_p = (
            macro_tokens_by_partition.get(part_key)
            if macro_tokens_by_partition is not None
            else None
        )
        macro_ts_p: torch.Tensor | None = None
        if macro_p is not None and has_clocks and int(macro_p.shape[0]) > 0:
            if macro_avail_ts_by_partition is None or part_key not in macro_avail_ts_by_partition:
                raise ValueError(
                    f"macro_avail_ts_by_partition[{part_key}] is required when causal "
                    "clocks are active and macro_tokens_by_partition is non-empty."
                )
            macro_ts_p = _as_checked_signed_int64_tensor(
                macro_avail_ts_by_partition[part_key],
                f"macro_avail_ts_by_partition[{part_key}]",
                device,
            )
            if macro_ts_p.shape != (macro_p.shape[0],):
                raise ValueError(
                    f"macro_avail_ts_by_partition[{part_key}] shape "
                    f"{tuple(macro_ts_p.shape)} != ({macro_p.shape[0]},)"
                )
        groups = (
            p_trace.clock_groups
            if p_trace.clock_groups
            else [
                ClockGroupTrace(
                    decision_ts_ns=0,
                    query_orig_indices=p_trace.canon_orig_indices,
                    source_orig_indices=p_trace.canon_orig_indices,
                    peer_indices=p_trace.peer_indices,
                    lead_indices=p_trace.lead_indices,
                    lead_bundle=p_trace.lead_bundle,
                    n_candidates_scored=p_trace.n_candidates_scored,
                )
            ]
        )

        for cg in groups:
            q_orig = cg.query_orig_indices
            src_orig = cg.source_orig_indices
            x_q = x64[q_orig]
            x_src = x64[src_orig]
            n_q = x_q.shape[0]
            n_src = x_src.shape[0]
            sec_src = sec_all[src_orig] if sec_all is not None else None
            liq_src = liq_all[src_orig] if liq_all is not None else None

            if macro_p is not None and macro_ts_p is not None:
                macro_ok = _valid_clock_mask(macro_ts_p) & (macro_ts_p <= cg.decision_ts_ns)
                macro_p_cut = macro_p[macro_ok] if bool(macro_ok.any()) else None
            else:
                macro_p_cut = macro_p

            q_h = _lin64(module.w_q, x_q).view(n_q, module.n_heads, module.head_dim).transpose(0, 1)
            k_h = (
                _lin64(module.w_k, x_src)
                .view(n_src, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )
            v_h = (
                _lin64(module.w_v, x_src)
                .view(n_src, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )

            # Branch A in pure FP64 (strictly over causal x_src and macro_p_cut!).
            m_s = module.n_struct_landmarks
            struct_vecs = torch.zeros((m_s, module.d_model), dtype=torch.float64, device=device)
            struct_valid = torch.zeros((m_s,), dtype=torch.bool, device=device)
            mean_eq = torch.sum(x_src, dim=0) / float(n_src)
            struct_vecs[0] = mean_eq
            struct_valid[0] = True
            if m_s >= 2:
                if liq_src is not None:
                    w_l = torch.clamp(liq_src, min=0.0)
                    ws = torch.sum(w_l)
                    struct_vecs[1] = (
                        torch.sum(x_src * w_l.unsqueeze(-1), dim=0) / ws
                        if float(ws.item()) > 0.0
                        else mean_eq
                    )
                else:
                    centered = x_src - mean_eq.unsqueeze(0)
                    struct_vecs[1] = torch.sqrt(torch.mean(centered * centered, dim=0) + 1e-12)
                struct_valid[1] = True
            n_sec_slots = min(11, max(0, m_s - 2))
            if sec_src is not None and n_sec_slots > 0:
                for sid in range(n_sec_slots):
                    sm = sec_src == sid
                    cnt = int(sm.sum().item())
                    if cnt > 0:
                        struct_vecs[2 + sid] = torch.sum(x_src[sm], dim=0) / float(cnt)
                        struct_valid[2 + sid] = True
            m_start = 2 + n_sec_slots
            if macro_p_cut is not None and m_start < m_s:
                nm = min(int(macro_p_cut.shape[0]), m_s - m_start)
                if nm > 0:
                    struct_vecs[m_start : m_start + nm] = macro_p_cut[:nm].to(
                        device=device, dtype=torch.float64
                    )
                    struct_valid[m_start : m_start + nm] = True

            q_learn = (
                _lin64(module.w_q_land_gather, module.learn_landmark_queries.to(torch.float64))
                .view(module.n_learn_landmarks, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )
            g_mask = torch.ones(
                (module.n_heads, module.n_learn_landmarks, n_src), dtype=torch.bool, device=device
            )
            l_learn = (
                dense_masked_attention_fp64_reference(
                    q_learn, k_h, v_h, g_mask, softcap=module.softcap
                )
                .transpose(0, 1)
                .contiguous()
                .view(module.n_learn_landmarks, module.d_model)
            )
            l_all = torch.cat([struct_vecs, l_learn], dim=0)
            l_valid = torch.cat(
                [
                    struct_valid,
                    torch.ones((module.n_learn_landmarks,), dtype=torch.bool, device=device),
                ],
                dim=0,
            )
            l_clean = torch.where(l_valid.unsqueeze(-1), l_all, torch.zeros_like(l_all))
            q_m = (
                _lin64(module.w_q_land_mix, l_clean)
                .view(module.n_landmarks, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )
            k_m = (
                _lin64(module.w_k_land_mix, l_clean)
                .view(module.n_landmarks, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )
            v_m = (
                _lin64(module.w_v_land_mix, l_clean)
                .view(module.n_landmarks, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )
            m_mask = l_valid.view(1, 1, module.n_landmarks).expand(
                module.n_heads, module.n_landmarks, module.n_landmarks
            )
            l_mixed = l_clean + (
                dense_masked_attention_fp64_reference(q_m, k_m, v_m, m_mask, softcap=module.softcap)
                .transpose(0, 1)
                .contiguous()
                .view(module.n_landmarks, module.d_model)
            )
            l_mixed = torch.where(l_valid.unsqueeze(-1), l_mixed, torch.zeros_like(l_mixed))
            k_b = (
                _lin64(module.w_k_land_bcast, l_mixed)
                .view(module.n_landmarks, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )
            v_b = (
                _lin64(module.w_v_land_bcast, l_mixed)
                .view(module.n_landmarks, module.n_heads, module.head_dim)
                .transpose(0, 1)
            )
            b_mask = l_valid.view(1, 1, module.n_landmarks).expand(
                module.n_heads, n_q, module.n_landmarks
            )
            o_land = (
                dense_masked_attention_fp64_reference(q_h, k_b, v_b, b_mask, softcap=module.softcap)
                .transpose(0, 1)
                .contiguous()
                .view(n_q, module.d_model)
            )

            # Branch B1: Peers in pure FP64 on exact fixed neighbor graph inside causal src pool.
            sel_peer = cg.peer_indices
            if sel_peer.shape[1] == 0:
                o_peer = torch.zeros_like(x_q)
            else:
                q_i = _lin64(module.w_q_idx, x_q)
                k_i = _lin64(module.w_k_idx, x_src)
                q_i = q_i / torch.linalg.vector_norm(q_i, dim=-1, keepdim=True).clamp(min=1e-6)
                k_i = k_i / torch.linalg.vector_norm(k_i, dim=-1, keepdim=True).clamp(min=1e-6)
                sv = sel_peer >= 0
                ss = torch.where(sv, sel_peer, torch.zeros_like(sel_peer))
                z_sel = torch.where(
                    sv,
                    torch.einsum("qd,qkd->qk", q_i, k_i[ss]),
                    torch.zeros(sv.shape, dtype=torch.float64, device=device),
                )
                rb = (
                    (module.alpha_route * torch.log(torch.sigmoid(z_sel / module.tau_idx) + 1e-4))
                    .unsqueeze(0)
                    .expand(module.n_heads, -1, -1)
                )
                k_eff = sel_peer.shape[1]
                flat_s = ss.reshape(-1)
                k_g = k_h[:, flat_s, :].view(module.n_heads, n_q, k_eff, module.head_dim)
                v_g = v_h[:, flat_s, :].view(module.n_heads, n_q, k_eff, module.head_dim)
                m_g = sv.unsqueeze(0).expand(module.n_heads, -1, -1)
                o_peer = (
                    gathered_attention_fp64_reference(
                        q_h, k_g, v_g, m_g, softcap=module.softcap, route_bias=rb
                    )
                    .transpose(0, 1)
                    .contiguous()
                    .view(n_q, module.d_model)
                )

            # Branch B2: Lagged leaders in pure FP64 on exact fixed neighbor graph.
            if cg.lead_indices is None or cg.lead_bundle is None:
                o_lead = torch.zeros_like(x_q)
            else:
                lb = cg.lead_bundle
                ls64 = (
                    lb["states"].to(torch.float64)
                    + module.lag_embed.weight.to(torch.float64)[lb["lag_slot"]]
                )
                m_l = ls64.shape[0]
                kl_h = (
                    _lin64(module.w_k_lead, ls64)
                    .view(m_l, module.n_heads, module.head_dim)
                    .transpose(0, 1)
                )
                vl_h = (
                    _lin64(module.w_v_lead, ls64)
                    .view(m_l, module.n_heads, module.head_dim)
                    .transpose(0, 1)
                )
                ql_i = _lin64(module.w_q_lead_idx, x_q)
                kl_i = _lin64(module.w_k_lead_idx, ls64)
                ql_i = ql_i / torch.linalg.vector_norm(ql_i, dim=-1, keepdim=True).clamp(min=1e-6)
                kl_i = kl_i / torch.linalg.vector_norm(kl_i, dim=-1, keepdim=True).clamp(min=1e-6)
                sl = cg.lead_indices
                sv = sl >= 0
                ss = torch.where(sv, sl, torch.zeros_like(sl))
                z_sl = torch.where(
                    sv,
                    torch.einsum("qd,qkd->qk", ql_i, kl_i[ss]),
                    torch.zeros(sv.shape, dtype=torch.float64, device=device),
                )
                rb_l = (
                    (module.alpha_route * torch.log(torch.sigmoid(z_sl / module.tau_idx) + 1e-4))
                    .unsqueeze(0)
                    .expand(module.n_heads, -1, -1)
                )
                k_eff_l = sl.shape[1]
                flat_sl = ss.reshape(-1)
                kg_l = kl_h[:, flat_sl, :].view(module.n_heads, n_q, k_eff_l, module.head_dim)
                vg_l = vl_h[:, flat_sl, :].view(module.n_heads, n_q, k_eff_l, module.head_dim)
                mg_l = sv.unsqueeze(0).expand(module.n_heads, -1, -1)
                o_lead = (
                    gathered_attention_fp64_reference(
                        q_h, kg_l, vg_l, mg_l, softcap=module.softcap, route_bias=rb_l
                    )
                    .transpose(0, 1)
                    .contiguous()
                    .view(n_q, module.d_model)
                )

            # Gates & output projection in FP64.
            g_hid = torch.nn.functional.silu(_lin64(module.gate_mlp[0], x_q))  # type: ignore[arg-type]
            raw_g = torch.sigmoid(_lin64(module.gate_mlp[2], g_hid))  # type: ignore[arg-type]
            g_land = module.g_land_floor + (1.0 - module.g_land_floor) * raw_g[:, 0:1]
            g_lead = raw_g[:, 1:2]
            g_peer = raw_g[:, 2:3]
            o_fused = g_land * o_land + g_lead * o_lead + g_peer * o_peer
            delta_out[q_orig] = _lin64(module.w_out, o_fused)

    return x64_res + delta_out

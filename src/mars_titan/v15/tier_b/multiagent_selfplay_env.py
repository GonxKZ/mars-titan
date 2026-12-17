"""V15 Tier B (Mejora E): 0-Bit C++20 Multi-Agent Mirror, Self-Play League & Differentiable DFL.

Provides three tightly integrated components built read-only on locked Tier A exact math:
1. Bit-exact Python mirror + zero-copy naturally 8-byte aligned `ctypes` bridge over
   `native/src/v15_multiagent_sim.cpp` (compiled strictly into a private UID-scoped `0o700`
   temporary build directory with `lstat`/ELF verification prior to `dlopen`),
   guaranteeing literal 0-bit SHA-256 parity across 5 reactive counterparty populations:
   `POP_MM`, `POP_PREDATOR`, `POP_MOMENTUM`, `POP_MEANREV`, `POP_LIQUIDATOR`.
2. `SelfPlayLeagueManager`: strictly causal Elo + Prioritized Fictitious Self-Play (PFSP)
   matchmaking league pitting `F5` against frozen historical snapshots of `F1`–`F5` and
   adversarial multi-agent market profiles (zero lookahead, isolated PCG64 RNG).
3. `DifferentiableDFLPortfolioLayer`: PyTorch differentiable KKT portfolio projection +
   end-to-end Decision-Focused Loss optimizing net-of-cost/net-of-impact Sharpe +
   Envelope-Theorem smooth Rockafellar-Uryasev CVaR + turnover penalty across `F1`–`F5`.
"""

from __future__ import annotations

import builtins
import collections
import copy
import ctypes as ct
import functools
import hashlib
import inspect
import math
import os
import stat
import struct
import subprocess
import sys
import tempfile
import types
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mars_titan.v15.rl_worlds.exact_math_py import (
    FEMTO_SCALE,
    I64_MAX,
    I64_MIN,
    I128_MAX,
    LN2_Q32,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    RATE_PPB_SCALE,
    TRAD_BIT_BUY_EXEC,
    TRAD_BIT_HALTED,
    TRAD_BIT_SELL_EXEC,
    TRAD_BITS_DEFAULT_OPEN,
    TRAD_BITS_RESERVED_MASK,
    U32_MASK,
    U64_MAX,
    U128_MAX,
    V15_EXEC_HALTED,
    V15_EXEC_NO_ORDER,
    V15_EXEC_OK,
    V15_EXEC_PARTIAL_CAP,
    V15_EXEC_SIDE_FORBIDDEN,
    V15_MARKET_US_EQ,
    V15_SIM_DIV_BY_ZERO,
    V15_SIM_OK,
    CTypesI128Wire,
    checked_add_i64,
    checked_add_i128,
    checked_mul_i128,
    checked_mul_u128,
    checked_sub_i64,
    checked_sub_i128,
    decay_i64_with_exp_neg,
    exp_neg_q32_py,
    i128_to_wire,
    isqrt_muldiv_u256_py,
    mul_div_u128_ppb,
    narrow_i128_to_i64,
    philox4x32_10_raw_py,
    round_ties_even_div_i128,
    round_ties_even_div_u128,
    round_ties_even_shr_i128,
    round_ties_even_shr_u128,
)

__all__ = [
    "DEFAULT_MA_BUILD_DIR",
    "POP_LIQUIDATOR",
    "POP_MASK_ALL",
    "POP_MASK_LIQUIDATOR",
    "POP_MASK_MEANREV",
    "POP_MASK_MM",
    "POP_MASK_MOMENTUM",
    "POP_MASK_PREDATOR",
    "POP_MEANREV",
    "POP_MM",
    "POP_MOMENTUM",
    "POP_PREDATOR",
    "V15_MA_ALLOC_FAILED",
    "V15_MA_ARITH_OVERFLOW",
    "V15_MA_CAUSALITY_VIOLATION",
    "V15_MA_CLOCK_NON_MONOTONIC",
    "V15_MA_COUNTER_EXHAUSTED",
    "V15_MA_DIV_BY_ZERO",
    "V15_MA_INVALID_ARGUMENT",
    "V15_MA_NUM_POPS",
    "V15_MA_OBS_FEATURES",
    "V15_MA_OK",
    "V15_MA_ROLLOUT_MAX_THREADS",
    "CausalMaObservation",
    "DFLOutput",
    "DifferentiableDFLPortfolioLayer",
    "InfeasiblePortfolioProjectionError",
    "LeagueAgentSnapshot",
    "LeagueMatchReceipt",
    "MaAccountStatePy",
    "MaAssetStatePy",
    "MaBarInputPy",
    "MaSoaRolloutResult",
    "MaStepConfigPy",
    "MaStepOutputPy",
    "MaStepReceipt",
    "MultiAgentMarketEnv",
    "SelfPlayLeagueManager",
    "V15MultiAgentNativeBridge",
    "build_v15_multiagent_library",
    "compute_jpc_metric",
    "dual_cvar_regret_weights",
    "enforce_strict_ieee_fp32_ma",
    "philox4x32_10_ma_py",
    "philox_symmetric_jitter_py",
    "sha256_ma_state_digest_py",
    "step_multiagent_py",
]

# ---------------------------------------------------------------------------
# Canonical Constants Matching native/include/v15_multiagent_sim.hpp
# ---------------------------------------------------------------------------
I128_MIN: int = -(1 << 127)
I64_PAD_SENTINEL: int = I64_MIN + 1
V15_MA_NUM_POPS: int = 5
V15_MA_OBS_FEATURES: int = 16
V15_MA_ROLLOUT_MAX_THREADS: int = 4096
_LEGAL_MARKET_IDS: tuple[int, int, int] = (1, 2, 3)
POP_MM: int = 0
POP_PREDATOR: int = 1
POP_MOMENTUM: int = 2
POP_MEANREV: int = 3
POP_LIQUIDATOR: int = 4

POP_MASK_MM: int = 1 << POP_MM
POP_MASK_PREDATOR: int = 1 << POP_PREDATOR
POP_MASK_MOMENTUM: int = 1 << POP_MOMENTUM
POP_MASK_MEANREV: int = 1 << POP_MEANREV
POP_MASK_LIQUIDATOR: int = 1 << POP_LIQUIDATOR
POP_MASK_ALL: int = (
    POP_MASK_MM | POP_MASK_PREDATOR | POP_MASK_MOMENTUM | POP_MASK_MEANREV | POP_MASK_LIQUIDATOR
)

V15_MA_OK: int = 0
V15_MA_INVALID_ARGUMENT: int = 1
V15_MA_ARITH_OVERFLOW: int = 2
V15_MA_DIV_BY_ZERO: int = 3
V15_MA_CLOCK_NON_MONOTONIC: int = 4
V15_MA_CAUSALITY_VIOLATION: int = 5
V15_MA_COUNTER_EXHAUSTED: int = 6
V15_MA_ALLOC_FAILED: int = 7


class InfeasiblePortfolioProjectionError(ValueError):
    """Fail-closed error raised when locked holdings make KKT portfolio constraints infeasible."""


MAX_BREAKOUT_EXCESS_PPB: int = 500_000_000
MIN_TOTAL_ADJ_PPB: int = -990_000_000


def _default_ma_build_dir() -> Path:
    return Path(tempfile.gettempdir()) / f"v15_native_build_uid_{os.getuid()}"


DEFAULT_MA_BUILD_DIR: Path = _default_ma_build_dir()


def _verify_existing_secure_dir(path: Path) -> None:
    """Fail closed if directory is a symlink, wrong UID, or group/world-writable."""
    uid = os.getuid()
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink native build directory: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Native build path is not a directory: {path}")
    if st.st_uid != uid:
        raise PermissionError(
            f"Refusing native build directory not owned by uid={uid}: {path} (uid={st.st_uid})"
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable native build directory: {path} "
            f"(mode={oct(st.st_mode & 0o777)})"
        )


def _ensure_secure_dir(path: Path) -> None:
    """Create private 0o700 directory if absent and verify lstat ownership/mode invariants."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        try:
            parent_st = os.lstat(path.parent)
            if stat.S_ISLNK(parent_st.st_mode):
                raise PermissionError(f"Refusing symlink parent directory: {path.parent}")
        except FileNotFoundError:
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(path, 0o700)
            os.chmod(path, 0o700)
        except FileExistsError:
            pass
    _verify_existing_secure_dir(path)


def _verify_secure_so_file(so_path: Path) -> None:
    """Verify parent dir, lstat/fstat owner+mode, non-symlink, and ELF header before dlopen."""
    uid = os.getuid()
    _verify_existing_secure_dir(so_path.parent)
    st = os.lstat(so_path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink shared library: {so_path}")
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Refusing non-regular shared library: {so_path}")
    if st.st_uid != uid:
        raise PermissionError(
            f"Refusing shared library not owned by uid={uid}: {so_path} (uid={st.st_uid})"
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable shared library: {so_path} "
            f"(mode={oct(st.st_mode & 0o777)})"
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(so_path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_uid != uid or (fst.st_mode & 0o022) != 0:
            raise PermissionError(f"TOCTOU metadata violation on shared library: {so_path}")
        magic = os.read(fd, 4)
        if magic != b"\x7fELF":
            raise PermissionError(
                f"Refusing non-ELF shared library payload before dlopen: {so_path}"
            )
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Pure Integer Helpers Matching native/src/v15_multiagent_sim.cpp Bit-for-Bit
# ---------------------------------------------------------------------------
def _clamp_i64(v: int, lo: int, hi: int) -> int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _mul_div_u128_u64_by_u128(a: int, b: int, den: int) -> tuple[bool, int]:
    if den <= 0:
        return False, 0
    if a == 0 or b == 0:
        return True, 0
    prod = a * b
    q, rem = divmod(prod, den)
    if q > U128_MAX:
        return False, 0
    diff = den - rem
    if rem > diff or (rem == diff and (q & 1) != 0):
        if q >= U128_MAX:
            return False, 0
        q += 1
    return True, q


def _mul_q32_i64_checked(val: int, q32: int) -> tuple[bool, int]:
    scaled = round_ties_even_shr_i128(val * q32, 32)
    return narrow_i128_to_i64(scaled)


def _mul_ppb_i64_checked(val: int, rate_ppb: int) -> tuple[bool, int]:
    ok, scaled = round_ties_even_div_i128(val * rate_ppb, RATE_PPB_SCALE)
    if not ok:
        return False, 0
    return narrow_i128_to_i64(scaled)


def _div_q32_i64_checked(num: int, den: int) -> tuple[bool, int]:
    if den <= 0:
        return False, 0
    if num == 0:
        return True, 0
    neg = num < 0
    unum = abs(num) << 32
    ok, uq = round_ties_even_div_u128(unum, den)
    if not ok:
        return False, 0
    if not neg:
        if uq > I64_MAX:
            return False, 0
        return True, uq
    neg_lim = I64_MAX + 1
    if uq > neg_lim:
        return False, 0
    return True, (I64_MIN if uq == neg_lim else -uq)


def _div_ppb_i64_checked(num: int, den: int) -> tuple[bool, int]:
    if den <= 0:
        return False, 0
    ok, q = round_ties_even_div_i128(num * RATE_PPB_SCALE, den)
    if not ok:
        return False, 0
    return narrow_i128_to_i64(q)


def _ewma_update_i64_checked(prev_val: int, new_val: int, decay_q32: int) -> tuple[bool, int]:
    mult = exp_neg_q32_py(decay_q32)
    one_minus = Q32_ONE - mult
    p1 = round_ties_even_shr_i128(prev_val * mult, 32)
    p2 = round_ties_even_shr_i128(new_val * one_minus, 32)
    ok, total = checked_add_i128(p1, p2)
    if not ok:
        return False, 0
    return narrow_i128_to_i64(total)


def _is_ts_sentinel_i64(ts: int) -> bool:
    return ts == I64_MIN or ts == I64_PAD_SENTINEL


def _philox_symmetric_jitter_unbiased(
    world_seed: int,
    episode_id: int,
    step_idx: int,
    asset_uid: int,
    pop_id: int,
    draw0: tuple[int, int, int, int],
    max_jitter_ppb: int,
) -> tuple[int, int]:
    """Exact 64-bit Lemire rejection sampler matching C++20 `philox_symmetric_jitter_unbiased`."""
    if max_jitter_ppb <= 0:
        return V15_MA_OK, 0
    span = 2 * max_jitter_ppb + 1
    x = ((draw0[1] & U32_MASK) << 32) | (draw0[0] & U32_MASK)
    m = x * span
    lo = m & U64_MAX
    if lo < span:
        thresh = ((1 << 64) - span) % span
        use_hi_half = True
        next_ord = 1
        cur_draw = draw0
        while lo < thresh:
            if use_hi_half:
                x = ((cur_draw[3] & U32_MASK) << 32) | (cur_draw[2] & U32_MASK)
                use_hi_half = False
            else:
                st, cur_draw = philox4x32_10_ma_py(
                    world_seed, episode_id, step_idx, asset_uid, pop_id, next_ord
                )
                if st != V15_MA_OK:
                    return st, 0
                next_ord += 1
                x = ((cur_draw[1] & U32_MASK) << 32) | (cur_draw[0] & U32_MASK)
                use_hi_half = True
            m = x * span
            lo = m & U64_MAX
    idx = m >> 64
    return V15_MA_OK, idx - max_jitter_ppb


def philox_symmetric_jitter_py(
    world_seed: int,
    episode_id: int,
    step_idx: int,
    asset_uid: int,
    pop_id: int,
    max_jitter_ppb: int,
) -> tuple[int, int]:
    """Unbiased deterministic Philox symmetric jitter in `[-max_jitter_ppb, +max_jitter_ppb]`."""
    if max_jitter_ppb < 0 or max_jitter_ppb > RATE_PPB_SCALE:
        return V15_MA_INVALID_ARGUMENT, 0
    st, draw0 = philox4x32_10_ma_py(world_seed, episode_id, step_idx, asset_uid, pop_id, 0)
    if st != V15_MA_OK:
        return st, 0
    return _philox_symmetric_jitter_unbiased(
        world_seed, episode_id, step_idx, asset_uid, pop_id, draw0, max_jitter_ppb
    )


def _philox_symmetric_jitter(word: int, max_jitter_ppb: int) -> int:
    if max_jitter_ppb <= 0:
        return 0
    span = 2 * max_jitter_ppb + 1
    rem = (word & U32_MASK) % span
    return rem - max_jitter_ppb


def _in_int_range(v: int, lo: int, hi: int) -> bool:
    return (
        not isinstance(v, (bool, np.bool_, np.timedelta64, np.datetime64))
        and isinstance(v, int)
        and (lo <= v <= hi)
    )


def _validate_ma_wire_ranges(
    cfg: MaStepConfigPy,
    prev_assets: Sequence[MaAssetStatePy],
    bars: Sequence[MaBarInputPy],
    prev_account: MaAccountStatePy,
) -> bool:
    """Validate all C wire ABI integer bounds before Python math or ctypes packing."""
    i32_min = -(1 << 31)
    i32_max = (1 << 31) - 1
    for v in (
        cfg.step_ts_ns,
        cfg.bar_open_ts_ns,
        cfg.bar_close_ts_ns,
        cfg.mm_toxicity_k_ppb,
        cfg.mm_inv_skew_k_ppb,
        cfg.pred_impact_k_ppb,
        cfg.pred_sqrt_mult_q32,
        cfg.pred_detect_thresh_q32,
        cfg.mom_breakout_thresh_ppb,
        cfg.mom_chase_gain_ppb,
        cfg.mom_crowd_mult_ppb,
        cfg.meanrev_overshoot_thresh_ppb,
        cfg.meanrev_fade_gain_ppb,
        cfg.meanrev_max_rebate_ppb,
        cfg.meanrev_inv_limit_micro,
        cfg.liq_drawdown_trigger_ppb,
        cfg.liq_linear_gain_ppb,
        cfg.liq_quad_gain_ppb,
        cfg.liq_max_cascade_ppb,
        cfg.prng_jitter_ppb,
        prev_account.last_committed_ts_ns,
    ):
        if not _in_int_range(v, I64_MIN, I64_MAX):
            return False
    for v in (
        cfg.rho_ow_step_q32,
        cfg.ow_lambda_q32,
        cfg.ewma_decay_q32,
        cfg.mm_inv_decay_q32,
        prev_account.next_step_idx,
    ):
        if not _in_int_range(v, 0, U64_MAX):
            return False
    for v in (cfg.world_seed, cfg.episode_id, cfg.step_idx, len(prev_assets)):
        if not _in_int_range(v, 0, U32_MASK):
            return False
    if not _in_int_range(prev_account.has_committed_ts, 0, 0xFF):
        return False
    for v in (
        prev_account.cash_femto,
        prev_account.fees_femto,
        prev_account.turnover_femto,
        prev_account.nav_femto,
        prev_account.peak_nav_femto,
        prev_account.realized_slippage_femto,
    ):
        if not _in_int_range(v, I128_MIN, I128_MAX):
            return False
    for a in prev_assets:
        for v in (
            a.asset_uid,
            a.agent_qty_micro,
            a.mm_inventory_micro,
            a.meanrev_inventory_micro,
            a.rolling_ofi_micro,
            a.ewma_order_sign_q32,
            a.last_agent_order_micro,
            a.ewma_autocorr_q32,
            a.anchor_px_i64,
            a.peak_px_i64,
            a.ow_impact_q32,
            a.last_valid_mark_px_i64,
        ):
            if not _in_int_range(v, I64_MIN, I64_MAX):
                return False
        if not (
            _in_int_range(a.same_dir_streak, 0, U32_MASK)
            and _in_int_range(a.last_order_sign, i32_min, i32_max)
            and _in_int_range(a.active_pop_mask, 0, U32_MASK)
            and _in_int_range(a.tradability_bits, 0, 0xFFFF)
            and _in_int_range(a.market_id, 0, 0xFF)
        ):
            return False
    for b in bars:
        flags, t_ts, pc_ts, adv_ts, sig_ts = _bar_clock_wire_fields(b)
        for v in (
            b.prev_close_px_i64,
            b.open_px_i64,
            b.close_px_i64,
            b.adv_micro,
            b.sigma_q32,
            b.base_half_spread_ppb,
            b.commission_ppb,
            b.tape_ofi_micro,
            t_ts,
            pc_ts,
            adv_ts,
            sig_ts,
            b.agent_order_qty_micro,
            b.max_part_qty_micro,
        ):
            if not _in_int_range(v, I64_MIN, I64_MAX):
                return False
        if not (
            _in_int_range(flags, 0, U32_MASK) and _in_int_range(b.bar_tradability_bits, 0, 0xFFFF)
        ):
            return False
    return True


def philox4x32_10_ma_py(
    world_seed: int,
    episode_id: int,
    step_idx: int,
    asset_uid: int,
    pop_id: int,
    draw_ordinal: int = 0,
) -> tuple[int, tuple[int, int, int, int]]:
    """Exact Python mirror of C++20 `philox4x32_10_ma`."""
    if not (
        _in_int_range(world_seed, 0, U32_MASK)
        and _in_int_range(episode_id, 0, U32_MASK)
        and _in_int_range(asset_uid, I64_MIN, I64_MAX)
        and _in_int_range(pop_id, 0, V15_MA_NUM_POPS - 1)
    ):
        return V15_MA_INVALID_ARGUMENT, (0, 0, 0, 0)
    if not _in_int_range(step_idx, 0, 0xFFFFFFFE) or not _in_int_range(draw_ordinal, 0, 0xFFFFFE):
        return V15_MA_COUNTER_EXHAUSTED, (0, 0, 0, 0)
    uid_bits = asset_uid & U64_MAX
    ctr = (
        step_idx & U32_MASK,
        (uid_bits >> 32) & U32_MASK,
        uid_bits & U32_MASK,
        ((pop_id & 0xFF) << 24) | (draw_ordinal & 0xFFFFFF),
    )
    key = (world_seed & U32_MASK, episode_id & U32_MASK)
    return V15_MA_OK, philox4x32_10_raw_py(ctr, key)


# ---------------------------------------------------------------------------
# Pure Python State / Bar / Account / Output / Config Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class MaAssetStatePy:
    asset_uid: int
    agent_qty_micro: int = 0
    mm_inventory_micro: int = 0
    meanrev_inventory_micro: int = 0
    rolling_ofi_micro: int = 0
    ewma_order_sign_q32: int = 0
    last_agent_order_micro: int = 0
    ewma_autocorr_q32: int = 0
    anchor_px_i64: int = 100 * PRICE_TICK_SCALE
    peak_px_i64: int = 100 * PRICE_TICK_SCALE
    ow_impact_q32: int = 0
    last_valid_mark_px_i64: int = 100 * PRICE_TICK_SCALE
    same_dir_streak: int = 0
    last_order_sign: int = 0
    active_pop_mask: int = POP_MASK_ALL
    tradability_bits: int = TRAD_BITS_DEFAULT_OPEN
    market_id: int = V15_MARKET_US_EQ

    def clone(self) -> MaAssetStatePy:
        return MaAssetStatePy(
            asset_uid=self.asset_uid,
            agent_qty_micro=self.agent_qty_micro,
            mm_inventory_micro=self.mm_inventory_micro,
            meanrev_inventory_micro=self.meanrev_inventory_micro,
            rolling_ofi_micro=self.rolling_ofi_micro,
            ewma_order_sign_q32=self.ewma_order_sign_q32,
            last_agent_order_micro=self.last_agent_order_micro,
            ewma_autocorr_q32=self.ewma_autocorr_q32,
            anchor_px_i64=self.anchor_px_i64,
            peak_px_i64=self.peak_px_i64,
            ow_impact_q32=self.ow_impact_q32,
            last_valid_mark_px_i64=self.last_valid_mark_px_i64,
            same_dir_streak=self.same_dir_streak,
            last_order_sign=self.last_order_sign,
            active_pop_mask=self.active_pop_mask,
            tradability_bits=self.tradability_bits,
            market_id=self.market_id,
        )


@dataclass
class MaBarInputPy:
    prev_close_px_i64: int
    open_px_i64: int
    close_px_i64: int
    adv_micro: int
    sigma_q32: int
    base_half_spread_ppb: int = 500_000
    commission_ppb: int = 100_000
    tape_ofi_micro: int = 0
    # P0-B4-2: Explicit availability clocks (None masks field from causal observation;
    # nonzero tape_ofi_micro without explicit tape_avail_ts_ns fails closed!).
    tape_avail_ts_ns: int | None = None
    agent_order_qty_micro: int = 0
    max_part_qty_micro: int = 0
    bar_tradability_bits: int = TRAD_BITS_DEFAULT_OPEN
    prev_close_avail_ts_ns: int | None = None
    adv_avail_ts_ns: int | None = None
    sigma_avail_ts_ns: int | None = None


V15_MA_CLK_TAPE_PRESENT: int = 1 << 0
V15_MA_CLK_PREV_CLOSE_PRESENT: int = 1 << 1
V15_MA_CLK_ADV_PRESENT: int = 1 << 2
V15_MA_CLK_SIGMA_PRESENT: int = 1 << 3
V15_MA_CLK_ALL_PRESENT: int = (
    V15_MA_CLK_TAPE_PRESENT
    | V15_MA_CLK_PREV_CLOSE_PRESENT
    | V15_MA_CLK_ADV_PRESENT
    | V15_MA_CLK_SIGMA_PRESENT
)


def _bar_clock_wire_fields(b: MaBarInputPy) -> tuple[int, int, int, int, int]:
    """Encode explicit presence flags & 4 availability clocks (P0-B4-2: NO INT64_MAX sentinel!)."""
    flags = 0
    t_ts = 0
    pc_ts = 0
    adv_ts = 0
    sig_ts = 0
    if b.tape_avail_ts_ns is not None:
        flags |= V15_MA_CLK_TAPE_PRESENT
        t_ts = b.tape_avail_ts_ns
    if b.prev_close_avail_ts_ns is not None:
        flags |= V15_MA_CLK_PREV_CLOSE_PRESENT
        pc_ts = b.prev_close_avail_ts_ns
    if b.adv_avail_ts_ns is not None:
        flags |= V15_MA_CLK_ADV_PRESENT
        adv_ts = b.adv_avail_ts_ns
    if b.sigma_avail_ts_ns is not None:
        flags |= V15_MA_CLK_SIGMA_PRESENT
        sig_ts = b.sigma_avail_ts_ns
    return flags, t_ts, pc_ts, adv_ts, sig_ts


@dataclass
class MaAccountStatePy:
    cash_femto: int = 10_000_000 * FEMTO_SCALE
    fees_femto: int = 0
    turnover_femto: int = 0
    nav_femto: int = 10_000_000 * FEMTO_SCALE
    peak_nav_femto: int = 10_000_000 * FEMTO_SCALE
    realized_slippage_femto: int = 0
    last_committed_ts_ns: int = 0
    next_step_idx: int = 0
    has_committed_ts: int = 0

    def clone(self) -> MaAccountStatePy:
        return MaAccountStatePy(
            cash_femto=self.cash_femto,
            fees_femto=self.fees_femto,
            turnover_femto=self.turnover_femto,
            nav_femto=self.nav_femto,
            peak_nav_femto=self.peak_nav_femto,
            realized_slippage_femto=self.realized_slippage_femto,
            last_committed_ts_ns=self.last_committed_ts_ns,
            next_step_idx=self.next_step_idx,
            has_committed_ts=self.has_committed_ts,
        )


@dataclass
class MaStepOutputPy:
    exec_qty_micro: int = 0
    exec_px_i64: int = 0
    fee_femto: int = 0
    notional_femto: int = 0
    slippage_femto: int = 0
    mm_spread_ppb: int = 0
    mm_skew_ppb: int = 0
    predator_frontrun_ppb: int = 0
    momentum_crowd_ppb: int = 0
    meanrev_shift_ppb: int = 0
    liquidator_cascade_ppb: int = 0
    ow_impact_ppb: int = 0
    prng_jitter_ppb: int = 0
    predator_detect_q32: int = 0
    effective_drawdown_ppb: int = 0
    exec_reason: int = V15_EXEC_NO_ORDER
    philox_w0: int = 0


@dataclass
class MaStepConfigPy:
    step_ts_ns: int = 1_700_000_000_000_000_000
    bar_open_ts_ns: int = 1_700_000_000_000_000_000
    bar_close_ts_ns: int = 1_700_000_060_000_000_000
    rho_ow_step_q32: int = LN2_Q32 // 2
    ow_lambda_q32: int = Q32_ONE // 4
    ewma_decay_q32: int = LN2_Q32 // 2
    mm_inv_decay_q32: int = LN2_Q32 // 8
    mm_toxicity_k_ppb: int = 8_000_000
    mm_inv_skew_k_ppb: int = 6_000_000
    pred_impact_k_ppb: int = 2_500_000
    pred_sqrt_mult_q32: int = Q32_ONE // 2
    pred_detect_thresh_q32: int = Q32_ONE // 2
    mom_breakout_thresh_ppb: int = 10_000_000
    mom_chase_gain_ppb: int = 150_000_000
    mom_crowd_mult_ppb: int = 500_000_000
    meanrev_overshoot_thresh_ppb: int = 10_000_000
    meanrev_fade_gain_ppb: int = 120_000_000
    meanrev_max_rebate_ppb: int = 3_000_000
    meanrev_inv_limit_micro: int = 20_000 * QTY_MICRO_SCALE
    liq_drawdown_trigger_ppb: int = 50_000_000
    liq_linear_gain_ppb: int = 200_000_000
    liq_quad_gain_ppb: int = 4_000_000_000
    liq_max_cascade_ppb: int = 80_000_000
    prng_jitter_ppb: int = 50_000
    world_seed: int = 1515
    episode_id: int = 7
    step_idx: int = 0


# ---------------------------------------------------------------------------
# Bit-Exact Pure-Python Stepper Mirroring v15_ma_step_multiagent
# ---------------------------------------------------------------------------
def step_multiagent_py(
    cfg: MaStepConfigPy,
    prev_assets: Sequence[MaAssetStatePy],
    bars: Sequence[MaBarInputPy],
    prev_account: MaAccountStatePy,
) -> tuple[int, list[MaAssetStatePy], MaAccountStatePy, list[MaStepOutputPy]]:
    """Exact 0-bit Python mirror of C++20 `v15_ma_step_multiagent` with atomic rollback."""
    n_assets = len(prev_assets)
    if n_assets == 0 or len(bars) != n_assets:
        return (
            V15_MA_INVALID_ARGUMENT,
            [a.clone() for a in prev_assets],
            prev_account.clone(),
            [],
        )

    def _rollback(
        status: int,
    ) -> tuple[int, list[MaAssetStatePy], MaAccountStatePy, list[MaStepOutputPy]]:
        return status, [a.clone() for a in prev_assets], prev_account.clone(), []

    if not _validate_ma_wire_ranges(cfg, prev_assets, bars, prev_account):
        return _rollback(V15_MA_ARITH_OVERFLOW)
    if prev_account.has_committed_ts not in (0, 1):
        return _rollback(V15_MA_INVALID_ARGUMENT)
    if cfg.step_idx != prev_account.next_step_idx:
        return _rollback(V15_MA_CLOCK_NON_MONOTONIC)

    if (
        _is_ts_sentinel_i64(cfg.step_ts_ns)
        or _is_ts_sentinel_i64(cfg.bar_open_ts_ns)
        or _is_ts_sentinel_i64(cfg.bar_close_ts_ns)
        or (
            prev_account.has_committed_ts != 0
            and _is_ts_sentinel_i64(prev_account.last_committed_ts_ns)
        )
    ):
        return _rollback(V15_MA_CLOCK_NON_MONOTONIC)
    if prev_account.has_committed_ts != 0 and cfg.step_ts_ns < prev_account.last_committed_ts_ns:
        return _rollback(V15_MA_CLOCK_NON_MONOTONIC)
    if cfg.bar_open_ts_ns < cfg.step_ts_ns or cfg.bar_close_ts_ns < cfg.bar_open_ts_ns:
        return _rollback(V15_MA_CLOCK_NON_MONOTONIC)

    for param_val in (
        cfg.mm_toxicity_k_ppb,
        cfg.mm_inv_skew_k_ppb,
        cfg.pred_impact_k_ppb,
        cfg.pred_sqrt_mult_q32,
        cfg.pred_detect_thresh_q32,
        cfg.mom_breakout_thresh_ppb,
        cfg.mom_chase_gain_ppb,
        cfg.mom_crowd_mult_ppb,
        cfg.meanrev_overshoot_thresh_ppb,
        cfg.meanrev_fade_gain_ppb,
        cfg.meanrev_max_rebate_ppb,
        cfg.meanrev_inv_limit_micro,
        cfg.liq_drawdown_trigger_ppb,
        cfg.liq_linear_gain_ppb,
        cfg.liq_quad_gain_ppb,
        cfg.liq_max_cascade_ppb,
        cfg.prng_jitter_ppb,
    ):
        if param_val < 0:
            return _rollback(V15_MA_INVALID_ARGUMENT)
    if cfg.prng_jitter_ppb > RATE_PPB_SCALE:
        return _rollback(V15_MA_INVALID_ARGUMENT)

    work_assets = [a.clone() for a in prev_assets]
    work_outputs = [MaStepOutputPy() for _ in range(n_assets)]

    cash_femto = prev_account.cash_femto
    fees_femto = prev_account.fees_femto
    turnover_femto = prev_account.turnover_femto
    slippage_femto_total = prev_account.realized_slippage_femto
    prev_nav_femto = prev_account.nav_femto
    prev_peak_nav_raw = prev_account.peak_nav_femto
    eff_prev_peak_nav = prev_peak_nav_raw if prev_peak_nav_raw > 0 else prev_nav_femto

    acct_dd_ppb = 0
    if eff_prev_peak_nav > 0 and eff_prev_peak_nav > prev_nav_femto:
        ok, dd_diff = checked_sub_i128(eff_prev_peak_nav, prev_nav_femto)
        if not ok:
            return _rollback(V15_MA_ARITH_OVERFLOW)
        ok_d, dd_u = _mul_div_u128_u64_by_u128(dd_diff, RATE_PPB_SCALE, eff_prev_peak_nav)
        if not ok_d or dd_u > I64_MAX:
            return _rollback(V15_MA_ARITH_OVERFLOW)
        acct_dd_ppb = min(dd_u, RATE_PPB_SCALE)

    mtm_femto = 0

    for i in range(n_assets):
        asset = work_assets[i]
        bar = bars[i]
        out = work_outputs[i]
        out.exec_reason = V15_EXEC_NO_ORDER

        clk_flags, t_ts, pc_ts, adv_ts, sig_ts = _bar_clock_wire_fields(bar)
        if (clk_flags & ~V15_MA_CLK_ALL_PRESENT) != 0:
            return _rollback(V15_MA_INVALID_ARGUMENT)
        # P0-B4-2 + S1-P1-15: Explicit provenance rejecting both INT64_MIN and INT64_MIN+1!
        if (clk_flags & V15_MA_CLK_TAPE_PRESENT) != 0:
            if _is_ts_sentinel_i64(t_ts) or t_ts > cfg.bar_open_ts_ns:
                return _rollback(V15_MA_CAUSALITY_VIOLATION)
        elif bar.tape_ofi_micro != 0:
            return _rollback(V15_MA_CAUSALITY_VIOLATION)
        if (
            (clk_flags & V15_MA_CLK_PREV_CLOSE_PRESENT) == 0
            or _is_ts_sentinel_i64(pc_ts)
            or pc_ts > cfg.bar_open_ts_ns
        ):
            return _rollback(V15_MA_CAUSALITY_VIOLATION)
        if (
            (clk_flags & V15_MA_CLK_ADV_PRESENT) == 0
            or _is_ts_sentinel_i64(adv_ts)
            or adv_ts > cfg.bar_open_ts_ns
        ):
            return _rollback(V15_MA_CAUSALITY_VIOLATION)
        if (
            (clk_flags & V15_MA_CLK_SIGMA_PRESENT) == 0
            or _is_ts_sentinel_i64(sig_ts)
            or sig_ts > cfg.bar_open_ts_ns
        ):
            return _rollback(V15_MA_CAUSALITY_VIOLATION)
        if (
            asset.market_id not in _LEGAL_MARKET_IDS
            or (bar.bar_tradability_bits & TRAD_BITS_RESERVED_MASK) != 0
            or (asset.tradability_bits & TRAD_BITS_RESERVED_MASK) != 0
            or (asset.active_pop_mask & ~POP_MASK_ALL) != 0
            or asset.last_order_sign < -1
            or asset.last_order_sign > 1
            or bar.prev_close_px_i64 <= 0
            or bar.adv_micro <= 0
            or bar.sigma_q32 < 0
            or bar.base_half_spread_ppb < 0
            or bar.commission_ppb < 0
        ):
            return _rollback(V15_MA_INVALID_ARGUMENT)
        if bar.agent_order_qty_micro == I64_MIN or asset.ewma_order_sign_q32 == I64_MIN:
            return _rollback(V15_MA_ARITH_OVERFLOW)

        pop_prng: list[tuple[int, int, int, int]] = []
        for pid in range(V15_MA_NUM_POPS):
            pst, words = philox4x32_10_ma_py(
                cfg.world_seed, cfg.episode_id, cfg.step_idx, asset.asset_uid, pid, 0
            )
            if pst != V15_MA_OK:
                return _rollback(pst)
            pop_prng.append(words)
        out.philox_w0 = pop_prng[POP_MM][0]

        asset.ow_impact_q32 = decay_i64_with_exp_neg(asset.ow_impact_q32, cfg.rho_ow_step_q32)
        asset.mm_inventory_micro = decay_i64_with_exp_neg(
            asset.mm_inventory_micro, cfg.mm_inv_decay_q32
        )

        eff_anchor_px = asset.anchor_px_i64 if asset.anchor_px_i64 > 0 else bar.prev_close_px_i64
        eff_peak_px = asset.peak_px_i64 if asset.peak_px_i64 > 0 else bar.prev_close_px_i64

        bits = bar.bar_tradability_bits & 0xFFFF
        asset.tradability_bits = bits

        desired = bar.agent_order_qty_micro
        exec_reason = V15_EXEC_NO_ORDER if desired == 0 else V15_EXEC_OK

        if (bits & TRAD_BIT_HALTED) != 0 or bar.open_px_i64 <= 0:
            if desired != 0:
                exec_reason = V15_EXEC_HALTED
            desired = 0
        elif desired > 0 and (bits & TRAD_BIT_BUY_EXEC) == 0:
            desired = 0
            exec_reason = V15_EXEC_SIDE_FORBIDDEN
        elif desired < 0 and (bits & TRAD_BIT_SELL_EXEC) == 0:
            desired = 0
            exec_reason = V15_EXEC_SIDE_FORBIDDEN
        elif desired != 0 and bar.max_part_qty_micro > 0:
            if abs(desired) > bar.max_part_qty_micro:
                desired = bar.max_part_qty_micro if desired > 0 else -bar.max_part_qty_micro
                exec_reason = V15_EXEC_PARTIAL_CAP

        cur_sign = 1 if desired > 0 else (-1 if desired < 0 else 0)
        abs_exec_u = abs(desired)
        mask = asset.active_pop_mask

        gap_ret_ppb = 0
        if bar.open_px_i64 > 0 and eff_anchor_px > 0:
            ok_sub, px_delta = checked_sub_i64(bar.open_px_i64, eff_anchor_px)
            if not ok_sub:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ok_div, gap_ret_ppb = _div_ppb_i64_checked(px_delta, eff_anchor_px)
            if not ok_div:
                return _rollback(V15_MA_ARITH_OVERFLOW)

        asset_dd_ppb = 0
        if bar.open_px_i64 > 0 and eff_peak_px > bar.open_px_i64:
            ok_sub, dd_px = checked_sub_i64(eff_peak_px, bar.open_px_i64)
            if not ok_sub:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ok_div, asset_dd_ppb = _div_ppb_i64_checked(dd_px, eff_peak_px)
            if not ok_div:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            asset_dd_ppb = min(asset_dd_ppb, RATE_PPB_SCALE)

        eff_dd_ppb = max(asset_dd_ppb, acct_dd_ppb)
        out.effective_drawdown_ppb = eff_dd_ppb

        sigma_sqrt_ppb = 0
        if abs_exec_u > 0 and bar.sigma_q32 > 0:
            sst, sqrt_part_q32 = isqrt_muldiv_u256_py(
                abs_exec_u, 64, bar.adv_micro, round_nearest=False
            )
            if sst != V15_SIM_OK:
                return _rollback(
                    V15_MA_DIV_BY_ZERO if sst == V15_SIM_DIV_BY_ZERO else V15_MA_ARITH_OVERFLOW
                )
            ok_m1, prod_sig = checked_mul_u128(bar.sigma_q32, sqrt_part_q32)
            if not ok_m1:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            s_sp_q32 = round_ties_even_shr_u128(prod_sig, 32)
            ok_m2, prod_ppb = checked_mul_u128(s_sp_q32, RATE_PPB_SCALE)
            if not ok_m2:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            sp_ppb = round_ties_even_shr_u128(prod_ppb, 32)
            if sp_ppb > I64_MAX:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            sigma_sqrt_ppb = sp_ppb

        # Population 0: POP_MM
        mm_spread_ppb = bar.base_half_spread_ppb
        mm_skew_ppb = 0
        total_jitter_ppb = 0
        if (mask & POP_MASK_MM) != 0:
            ofi_sum = asset.rolling_ofi_micro + bar.tape_ofi_micro + desired
            ok_n, ofi_sum_i64 = narrow_i128_to_i64(ofi_sum)
            if not ok_n:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            abs_ofi_i64 = I64_MAX if ofi_sum_i64 == I64_MIN else abs(ofi_sum_i64)
            ok_t, tox_q32 = _div_q32_i64_checked(abs_ofi_i64, bar.adv_micro)
            if not ok_t:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            tox_q32 = min(tox_q32, 4 * Q32_ONE)
            ok_sa, spread_add = _mul_q32_i64_checked(cfg.mm_toxicity_k_ppb, tox_q32)
            if not ok_sa:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ok_sp, mm_spread_ppb = checked_add_i64(bar.base_half_spread_ppb, spread_add)
            if not ok_sp:
                return _rollback(V15_MA_ARITH_OVERFLOW)

            ok_mi, mm_inv_q32 = _div_q32_i64_checked(asset.mm_inventory_micro, bar.adv_micro)
            if not ok_mi:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            mm_inv_q32 = _clamp_i64(mm_inv_q32, -4 * Q32_ONE, 4 * Q32_ONE)
            ok_rs, raw_skew = _mul_q32_i64_checked(cfg.mm_inv_skew_k_ppb, mm_inv_q32)
            if not ok_rs or raw_skew == I64_MIN:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            mm_skew_ppb = -raw_skew
            jst0, j0 = _philox_symmetric_jitter_unbiased(
                cfg.world_seed,
                cfg.episode_id,
                cfg.step_idx,
                asset.asset_uid,
                POP_MM,
                pop_prng[POP_MM],
                cfg.prng_jitter_ppb,
            )
            if jst0 != V15_MA_OK:
                return _rollback(jst0)
            ok_j, total_jitter_ppb = checked_add_i64(total_jitter_ppb, j0)
            if not ok_j:
                return _rollback(V15_MA_ARITH_OVERFLOW)

        # Population 1: POP_PREDATOR
        pred_detect_q32 = 0
        pred_frontrun_ppb = 0
        if (mask & POP_MASK_PREDATOR) != 0 and cur_sign != 0:
            same_dir_cont = (cur_sign == asset.last_order_sign) and (asset.same_dir_streak >= 1)
            signed_prior_dir = (
                asset.ewma_order_sign_q32 if cur_sign > 0 else -asset.ewma_order_sign_q32
            )
            persistent_dir = signed_prior_dir >= cfg.pred_detect_thresh_q32
            if same_dir_cont or persistent_dir:
                dir_comp = _clamp_i64(signed_prior_dir, 0, Q32_ONE)
                streak_raw = min(asset.same_dir_streak, 4) * (Q32_ONE // 4)
                streak_comp = _clamp_i64(streak_raw, 0, Q32_ONE)
                ac_comp = _clamp_i64(asset.ewma_autocorr_q32, 0, Q32_ONE)
                unif_comp = 0
                if same_dir_cont and asset.last_agent_order_micro != 0:
                    a1 = abs_exec_u
                    a0 = abs(asset.last_agent_order_micro)
                    mx = max(a1, a0)
                    diff = abs(a1 - a0)
                    if mx > 0:
                        ok_dq, diff_q32 = round_ties_even_div_u128(diff << 32, mx)
                        if ok_dq and diff_q32 < Q32_ONE:
                            unif_comp = Q32_ONE - diff_q32
                pred_detect_q32 = _clamp_i64(
                    (dir_comp + streak_comp + ac_comp + unif_comp) // 4, 0, Q32_ONE
                )
                ok_bf, base_fr = _mul_q32_i64_checked(cfg.pred_impact_k_ppb, pred_detect_q32)
                ok_md, mult_det_q32 = _mul_q32_i64_checked(cfg.pred_sqrt_mult_q32, pred_detect_q32)
                if not ok_bf or not ok_md:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                ok_sf, sqrt_fr = _mul_q32_i64_checked(sigma_sqrt_ppb, mult_det_q32)
                if not ok_sf:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                ok_mf, mag_fr = checked_add_i64(base_fr, sqrt_fr)
                if not ok_mf:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                pred_frontrun_ppb = mag_fr if cur_sign > 0 else -mag_fr
            jst1, j1 = _philox_symmetric_jitter_unbiased(
                cfg.world_seed,
                cfg.episode_id,
                cfg.step_idx,
                asset.asset_uid,
                POP_PREDATOR,
                pop_prng[POP_PREDATOR],
                cfg.prng_jitter_ppb,
            )
            if jst1 != V15_MA_OK:
                return _rollback(jst1)
            ok_j, total_jitter_ppb = checked_add_i64(total_jitter_ppb, j1)
            if not ok_j:
                return _rollback(V15_MA_ARITH_OVERFLOW)

        # Population 2: POP_MOMENTUM
        mom_crowd_ppb = 0
        if (mask & POP_MASK_MOMENTUM) != 0:
            abs_gap = I64_MAX if gap_ret_ppb == I64_MIN else abs(gap_ret_ppb)
            if abs_gap > cfg.mom_breakout_thresh_ppb:
                mom_dir = 1 if gap_ret_ppb > 0 else -1
                exc_ppb = min(abs_gap - cfg.mom_breakout_thresh_ppb, MAX_BREAKOUT_EXCESS_PPB)
                ok_ch, chase_ppb = _mul_ppb_i64_checked(exc_ppb, cfg.mom_chase_gain_ppb)
                if not ok_ch:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                crowd_add = 0
                if cur_sign == mom_dir and sigma_sqrt_ppb > 0:
                    ok_cr, crowd_add = _mul_ppb_i64_checked(sigma_sqrt_ppb, cfg.mom_crowd_mult_ppb)
                    if not ok_cr:
                        return _rollback(V15_MA_ARITH_OVERFLOW)
                ok_mm, mag_mom = checked_add_i64(chase_ppb, crowd_add)
                if not ok_mm:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                mom_crowd_ppb = mag_mom if mom_dir > 0 else -mag_mom
            jst2, j2 = _philox_symmetric_jitter_unbiased(
                cfg.world_seed,
                cfg.episode_id,
                cfg.step_idx,
                asset.asset_uid,
                POP_MOMENTUM,
                pop_prng[POP_MOMENTUM],
                cfg.prng_jitter_ppb,
            )
            if jst2 != V15_MA_OK:
                return _rollback(jst2)
            ok_j, total_jitter_ppb = checked_add_i64(total_jitter_ppb, j2)
            if not ok_j:
                return _rollback(V15_MA_ARITH_OVERFLOW)

        # Population 3: POP_MEANREV
        meanrev_shift_ppb = 0
        meanrev_inv_delta = 0
        if (mask & POP_MASK_MEANREV) != 0 and cfg.meanrev_inv_limit_micro > 0:
            limit = cfg.meanrev_inv_limit_micro
            abs_gap = I64_MAX if gap_ret_ppb == I64_MIN else abs(gap_ret_ppb)
            if abs_gap > cfg.meanrev_overshoot_thresh_ppb:
                fade_dir = -1 if gap_ret_ppb > 0 else 1
                hr_raw = (
                    (asset.meanrev_inventory_micro + limit)
                    if fade_dir < 0
                    else (limit - asset.meanrev_inventory_micro)
                )
                headroom = 0 if hr_raw <= 0 else min(hr_raw, limit)
                if headroom > 0:
                    ok_cp, cap_q32 = _div_q32_i64_checked(headroom, limit)
                    if not ok_cp:
                        return _rollback(V15_MA_ARITH_OVERFLOW)
                    cap_q32 = _clamp_i64(cap_q32, 0, Q32_ONE)
                    exc_ppb = min(
                        abs_gap - cfg.meanrev_overshoot_thresh_ppb, MAX_BREAKOUT_EXCESS_PPB
                    )
                    ok_rf, raw_fade = _mul_ppb_i64_checked(exc_ppb, cfg.meanrev_fade_gain_ppb)
                    if not ok_rf:
                        return _rollback(V15_MA_ARITH_OVERFLOW)
                    ok_sf, scaled_fade = _mul_q32_i64_checked(raw_fade, cap_q32)
                    if not ok_sf:
                        return _rollback(V15_MA_ARITH_OVERFLOW)
                    scaled_fade = min(scaled_fade, cfg.meanrev_max_rebate_ppb)
                    meanrev_shift_ppb = scaled_fade if fade_dir > 0 else -scaled_fade
                    if cur_sign != 0 and cur_sign == -fade_dir:
                        take = min(abs_exec_u, headroom)
                        meanrev_inv_delta = take if fade_dir > 0 else -take
            jst3, j3 = _philox_symmetric_jitter_unbiased(
                cfg.world_seed,
                cfg.episode_id,
                cfg.step_idx,
                asset.asset_uid,
                POP_MEANREV,
                pop_prng[POP_MEANREV],
                cfg.prng_jitter_ppb,
            )
            if jst3 != V15_MA_OK:
                return _rollback(jst3)
            ok_j, total_jitter_ppb = checked_add_i64(total_jitter_ppb, j3)
            if not ok_j:
                return _rollback(V15_MA_ARITH_OVERFLOW)

        # Population 4: POP_LIQUIDATOR
        liq_cascade_ppb = 0
        liq_spread_add_ppb = 0
        if (mask & POP_MASK_LIQUIDATOR) != 0:
            if eff_dd_ppb > cfg.liq_drawdown_trigger_ppb:
                dd_exc = eff_dd_ppb - cfg.liq_drawdown_trigger_ppb
                ok_lt, lin_term = _mul_ppb_i64_checked(dd_exc, cfg.liq_linear_gain_ppb)
                ok_sq, dd_sq = _mul_ppb_i64_checked(dd_exc, dd_exc)
                if not ok_lt or not ok_sq:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                ok_qt, quad_term = _mul_ppb_i64_checked(dd_sq, cfg.liq_quad_gain_ppb)
                if not ok_qt:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                ok_cm, cascade_mag = checked_add_i64(lin_term, quad_term)
                if not ok_cm:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                cascade_mag = min(cascade_mag, cfg.liq_max_cascade_ppb)
                liq_cascade_ppb = -cascade_mag
                liq_spread_add_ppb = cascade_mag // 2
            jst4, j4 = _philox_symmetric_jitter_unbiased(
                cfg.world_seed,
                cfg.episode_id,
                cfg.step_idx,
                asset.asset_uid,
                POP_LIQUIDATOR,
                pop_prng[POP_LIQUIDATOR],
                cfg.prng_jitter_ppb,
            )
            if jst4 != V15_MA_OK:
                return _rollback(jst4)
            ok_j, total_jitter_ppb = checked_add_i64(total_jitter_ppb, j4)
            if not ok_j:
                return _rollback(V15_MA_ARITH_OVERFLOW)

        # OW Square-Root Impact Update
        if desired != 0 and sigma_sqrt_ppb > 0 and cfg.ow_lambda_q32 > 0:
            ok_ow, ow_u = checked_mul_u128(sigma_sqrt_ppb, cfg.ow_lambda_q32)
            if not ok_ow:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ow_scaled = round_ties_even_shr_u128(ow_u, 32)
            if ow_scaled > I64_MAX:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ow_step_ppb = ow_scaled if cur_sign > 0 else -ow_scaled
            ok_dq, ow_delta_q32 = _div_q32_i64_checked(ow_step_ppb, RATE_PPB_SCALE)
            if not ok_dq:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ok_oa, asset.ow_impact_q32 = checked_add_i64(asset.ow_impact_q32, ow_delta_q32)
            if not ok_oa:
                return _rollback(V15_MA_ARITH_OVERFLOW)

        ok_ot, ow_total_ppb = _mul_q32_i64_checked(RATE_PPB_SCALE, asset.ow_impact_q32)
        if not ok_ot:
            return _rollback(V15_MA_ARITH_OVERFLOW)
        ok_hs, total_half_spread_ppb = checked_add_i64(mm_spread_ppb, liq_spread_add_ppb)
        if not ok_hs:
            return _rollback(V15_MA_ARITH_OVERFLOW)

        out.mm_spread_ppb = total_half_spread_ppb
        out.mm_skew_ppb = mm_skew_ppb
        out.predator_frontrun_ppb = pred_frontrun_ppb
        out.momentum_crowd_ppb = mom_crowd_ppb
        out.meanrev_shift_ppb = meanrev_shift_ppb
        out.liquidator_cascade_ppb = liq_cascade_ppb
        out.ow_impact_ppb = ow_total_ppb
        out.prng_jitter_ppb = total_jitter_ppb
        out.predator_detect_q32 = pred_detect_q32
        out.exec_reason = exec_reason

        if desired != 0:
            signed_shift_128 = (
                mm_skew_ppb
                + pred_frontrun_ppb
                + mom_crowd_ppb
                + meanrev_shift_ppb
                + liq_cascade_ppb
                + ow_total_ppb
                + total_jitter_ppb
            )
            spread_signed_128 = total_half_spread_ppb if cur_sign > 0 else -total_half_spread_ppb
            ok_ta, total_adj_128 = checked_add_i128(signed_shift_128, spread_signed_128)
            if not ok_ta:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            total_adj_128 = max(total_adj_128, MIN_TOTAL_ADJ_PPB)

            ok_pm, px_shift_prod = checked_mul_i128(bar.open_px_i64, total_adj_128)
            if not ok_pm:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ok_pd, px_shift = round_ties_even_div_i128(px_shift_prod, RATE_PPB_SCALE)
            if not ok_pd:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            ok_cp, cand_px = checked_add_i128(bar.open_px_i64, px_shift)
            if not ok_cp or cand_px > I64_MAX:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            exec_px = cand_px if cand_px > 1 else 1

            notional = desired * exec_px
            abs_notional = abs(notional)
            ok_f, fee_u = mul_div_u128_ppb(abs_notional, bar.commission_ppb)
            if not ok_f or fee_u > I128_MAX:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            fee_i = fee_u

            px_diff = exec_px - bar.open_px_i64
            ok_sl, slip_femto = checked_mul_i128(desired, px_diff)
            ok_q, next_agent_qty = checked_add_i64(asset.agent_qty_micro, desired)
            ok_c1, cash_femto = checked_sub_i128(cash_femto, notional)
            ok_c2, cash_femto = checked_sub_i128(cash_femto, fee_i)
            ok_fe, fees_femto = checked_add_i128(fees_femto, fee_i)
            ok_to, turnover_femto = checked_add_i128(turnover_femto, abs_notional)
            ok_st, slippage_femto_total = checked_add_i128(slippage_femto_total, slip_femto)
            if not (ok_sl and ok_q and ok_c1 and ok_c2 and ok_fe and ok_to and ok_st):
                return _rollback(V15_MA_ARITH_OVERFLOW)

            asset.agent_qty_micro = next_agent_qty
            asset.last_valid_mark_px_i64 = exec_px
            out.exec_qty_micro = desired
            out.exec_px_i64 = exec_px
            out.fee_femto = fee_i
            out.notional_femto = notional
            out.slippage_femto = slip_femto

            if (mask & POP_MASK_MEANREV) != 0 and meanrev_inv_delta != 0:
                ok_mr, next_mr = checked_add_i64(asset.meanrev_inventory_micro, meanrev_inv_delta)
                if not ok_mr:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                asset.meanrev_inventory_micro = _clamp_i64(
                    next_mr, -cfg.meanrev_inv_limit_micro, cfg.meanrev_inv_limit_micro
                )
            if (mask & POP_MASK_MM) != 0:
                ok_md1, mm_delta = checked_sub_i64(-desired, meanrev_inv_delta)
                if not ok_md1:
                    return _rollback(V15_MA_ARITH_OVERFLOW)
                ok_md2, asset.mm_inventory_micro = checked_add_i64(
                    asset.mm_inventory_micro, mm_delta
                )
                if not ok_md2:
                    return _rollback(V15_MA_ARITH_OVERFLOW)

        # Post-execution causal state updates for step t+1
        ok_io, inst_ofi = checked_add_i64(bar.tape_ofi_micro, desired)
        if not ok_io:
            return _rollback(V15_MA_ARITH_OVERFLOW)
        ok_ro, asset.rolling_ofi_micro = _ewma_update_i64_checked(
            asset.rolling_ofi_micro, inst_ofi, cfg.ewma_decay_q32
        )
        if not ok_ro:
            return _rollback(V15_MA_ARITH_OVERFLOW)

        cur_sign_q32 = Q32_ONE if cur_sign > 0 else (-Q32_ONE if cur_sign < 0 else 0)
        if cur_sign != 0 and asset.last_order_sign != 0:
            inst_ac_q32 = Q32_ONE if cur_sign == asset.last_order_sign else -Q32_ONE
        else:
            inst_ac_q32 = 0
        ok_es, asset.ewma_order_sign_q32 = _ewma_update_i64_checked(
            asset.ewma_order_sign_q32, cur_sign_q32, cfg.ewma_decay_q32
        )
        ok_ea, asset.ewma_autocorr_q32 = _ewma_update_i64_checked(
            asset.ewma_autocorr_q32, inst_ac_q32, cfg.ewma_decay_q32
        )
        if not ok_es or not ok_ea:
            return _rollback(V15_MA_ARITH_OVERFLOW)

        if cur_sign == 0:
            asset.same_dir_streak = 0
        elif cur_sign == asset.last_order_sign:
            asset.same_dir_streak = (
                1_000_000 if asset.same_dir_streak >= 1_000_000 else asset.same_dir_streak + 1
            )
        else:
            asset.same_dir_streak = 1
        asset.last_order_sign = cur_sign
        asset.last_agent_order_micro = desired

        # End-of-step MTM (ONLY place reading bar.close_px_i64!)
        mark_px = 0
        if bar.close_px_i64 > 0:
            mark_px = bar.close_px_i64
            asset.last_valid_mark_px_i64 = bar.close_px_i64
        elif asset.last_valid_mark_px_i64 > 0:
            mark_px = asset.last_valid_mark_px_i64
        elif asset.agent_qty_micro != 0:
            return _rollback(V15_MA_INVALID_ARGUMENT)

        if mark_px > 0:
            ok_an, asset.anchor_px_i64 = _ewma_update_i64_checked(
                eff_anchor_px, mark_px, cfg.ewma_decay_q32
            )
            if not ok_an:
                return _rollback(V15_MA_ARITH_OVERFLOW)
            asset.peak_px_i64 = max(eff_peak_px, mark_px)
        else:
            asset.anchor_px_i64 = eff_anchor_px
            asset.peak_px_i64 = eff_peak_px

        if asset.agent_qty_micro != 0:
            ok_mtm, mtm_femto = checked_add_i128(mtm_femto, asset.agent_qty_micro * mark_px)
            if not ok_mtm:
                return _rollback(V15_MA_ARITH_OVERFLOW)

    ok_nav, nav_femto = checked_add_i128(cash_femto, mtm_femto)
    if not ok_nav:
        return _rollback(V15_MA_ARITH_OVERFLOW)
    next_peak_nav = max(eff_prev_peak_nav, nav_femto)

    next_account = MaAccountStatePy(
        cash_femto=cash_femto,
        fees_femto=fees_femto,
        turnover_femto=turnover_femto,
        nav_femto=nav_femto,
        peak_nav_femto=next_peak_nav,
        realized_slippage_femto=slippage_femto_total,
        last_committed_ts_ns=cfg.bar_close_ts_ns,
        next_step_idx=cfg.step_idx + 1,
        has_committed_ts=1,
    )
    return V15_MA_OK, work_assets, next_account, work_outputs


def sha256_ma_state_digest_py(
    assets: Sequence[MaAssetStatePy],
    account: MaAccountStatePy | None,
    outputs: Sequence[MaStepOutputPy],
) -> bytes:
    """Bit-identical Python mirror of C++20 `v15_ma_sha256_state_digest`."""
    h = hashlib.sha256()
    h.update(b"V15_MA_DGST1")
    n_assets = len(assets)
    assets_present = 1 if assets is not None else 0
    outputs_present = 1 if (outputs is not None and (len(outputs) > 0 or n_assets == 0)) else 0
    h.update(
        struct.pack(
            "<IBBB",
            n_assets,
            1 if account is not None else 0,
            assets_present,
            outputs_present,
        )
    )

    def _pack_i128(v: int) -> bytes:
        lo, hi = i128_to_wire(v)
        return struct.pack("<Qq", lo, hi)

    if account is not None:
        h.update(_pack_i128(account.cash_femto))
        h.update(_pack_i128(account.fees_femto))
        h.update(_pack_i128(account.turnover_femto))
        h.update(_pack_i128(account.nav_femto))
        h.update(_pack_i128(account.peak_nav_femto))
        h.update(_pack_i128(account.realized_slippage_femto))
        h.update(
            struct.pack(
                "<qQB",
                account.last_committed_ts_ns,
                account.next_step_idx & U64_MAX,
                account.has_committed_ts & 0xFF,
            )
        )

    for i in range(n_assets):
        a = assets[i]
        h.update(
            struct.pack(
                "<12qIiIHB",
                a.asset_uid,
                a.agent_qty_micro,
                a.mm_inventory_micro,
                a.meanrev_inventory_micro,
                a.rolling_ofi_micro,
                a.ewma_order_sign_q32,
                a.last_agent_order_micro,
                a.ewma_autocorr_q32,
                a.anchor_px_i64,
                a.peak_px_i64,
                a.ow_impact_q32,
                a.last_valid_mark_px_i64,
                a.same_dir_streak & U32_MASK,
                a.last_order_sign,
                a.active_pop_mask & U32_MASK,
                a.tradability_bits & 0xFFFF,
                a.market_id & 0xFF,
            )
        )
        if i < len(outputs):
            o = outputs[i]
            h.update(struct.pack("<2q", o.exec_qty_micro, o.exec_px_i64))
            h.update(_pack_i128(o.fee_femto))
            h.update(_pack_i128(o.notional_femto))
            h.update(_pack_i128(o.slippage_femto))
            h.update(
                struct.pack(
                    "<10q2I",
                    o.mm_spread_ppb,
                    o.mm_skew_ppb,
                    o.predator_frontrun_ppb,
                    o.momentum_crowd_ppb,
                    o.meanrev_shift_ppb,
                    o.liquidator_cascade_ppb,
                    o.ow_impact_ppb,
                    o.prng_jitter_ppb,
                    o.predator_detect_q32,
                    o.effective_drawdown_ppb,
                    o.exec_reason & U32_MASK,
                    o.philox_w0 & U32_MASK,
                )
            )
    return h.digest()


# ---------------------------------------------------------------------------
# Naturally 8-Byte Aligned ctypes ABI Structs & Native C++20 Bridge
# ---------------------------------------------------------------------------
class _CTypesMaAssetState(ct.Structure):
    _fields_ = [
        ("asset_uid", ct.c_int64),
        ("agent_qty_micro", ct.c_int64),
        ("mm_inventory_micro", ct.c_int64),
        ("meanrev_inventory_micro", ct.c_int64),
        ("rolling_ofi_micro", ct.c_int64),
        ("ewma_order_sign_q32", ct.c_int64),
        ("last_agent_order_micro", ct.c_int64),
        ("ewma_autocorr_q32", ct.c_int64),
        ("anchor_px_i64", ct.c_int64),
        ("peak_px_i64", ct.c_int64),
        ("ow_impact_q32", ct.c_int64),
        ("last_valid_mark_px_i64", ct.c_int64),
        ("same_dir_streak", ct.c_uint32),
        ("last_order_sign", ct.c_int32),
        ("active_pop_mask", ct.c_uint32),
        ("tradability_bits", ct.c_uint16),
        ("market_id", ct.c_uint8),
        ("reserved0", ct.c_uint8),
    ]


class _CTypesMaBarInput(ct.Structure):
    _fields_ = [
        ("prev_close_px_i64", ct.c_int64),
        ("open_px_i64", ct.c_int64),
        ("close_px_i64", ct.c_int64),
        ("adv_micro", ct.c_int64),
        ("sigma_q32", ct.c_int64),
        ("base_half_spread_ppb", ct.c_int64),
        ("commission_ppb", ct.c_int64),
        ("tape_ofi_micro", ct.c_int64),
        ("tape_avail_ts_ns", ct.c_int64),
        ("prev_close_avail_ts_ns", ct.c_int64),
        ("adv_avail_ts_ns", ct.c_int64),
        ("sigma_avail_ts_ns", ct.c_int64),
        ("agent_order_qty_micro", ct.c_int64),
        ("max_part_qty_micro", ct.c_int64),
        ("clock_presence_flags", ct.c_uint32),
        ("bar_tradability_bits", ct.c_uint16),
        ("reserved", ct.c_uint8 * 10),
    ]


class _CTypesMaAccountState(ct.Structure):
    _fields_ = [
        ("cash_femto", CTypesI128Wire),
        ("fees_femto", CTypesI128Wire),
        ("turnover_femto", CTypesI128Wire),
        ("nav_femto", CTypesI128Wire),
        ("peak_nav_femto", CTypesI128Wire),
        ("realized_slippage_femto", CTypesI128Wire),
        ("last_committed_ts_ns", ct.c_int64),
        ("next_step_idx", ct.c_uint64),
        ("has_committed_ts", ct.c_uint8),
        ("reserved", ct.c_uint8 * 7),
    ]


class _CTypesMaStepOutput(ct.Structure):
    _fields_ = [
        ("exec_qty_micro", ct.c_int64),
        ("exec_px_i64", ct.c_int64),
        ("fee_femto", CTypesI128Wire),
        ("notional_femto", CTypesI128Wire),
        ("slippage_femto", CTypesI128Wire),
        ("mm_spread_ppb", ct.c_int64),
        ("mm_skew_ppb", ct.c_int64),
        ("predator_frontrun_ppb", ct.c_int64),
        ("momentum_crowd_ppb", ct.c_int64),
        ("meanrev_shift_ppb", ct.c_int64),
        ("liquidator_cascade_ppb", ct.c_int64),
        ("ow_impact_ppb", ct.c_int64),
        ("prng_jitter_ppb", ct.c_int64),
        ("predator_detect_q32", ct.c_int64),
        ("effective_drawdown_ppb", ct.c_int64),
        ("exec_reason", ct.c_uint32),
        ("philox_w0", ct.c_uint32),
    ]


class _CTypesMaStepConfig(ct.Structure):
    _fields_ = [
        ("step_ts_ns", ct.c_int64),
        ("bar_open_ts_ns", ct.c_int64),
        ("bar_close_ts_ns", ct.c_int64),
        ("rho_ow_step_q32", ct.c_uint64),
        ("ow_lambda_q32", ct.c_uint64),
        ("ewma_decay_q32", ct.c_uint64),
        ("mm_inv_decay_q32", ct.c_uint64),
        ("mm_toxicity_k_ppb", ct.c_int64),
        ("mm_inv_skew_k_ppb", ct.c_int64),
        ("pred_impact_k_ppb", ct.c_int64),
        ("pred_sqrt_mult_q32", ct.c_int64),
        ("pred_detect_thresh_q32", ct.c_int64),
        ("mom_breakout_thresh_ppb", ct.c_int64),
        ("mom_chase_gain_ppb", ct.c_int64),
        ("mom_crowd_mult_ppb", ct.c_int64),
        ("meanrev_overshoot_thresh_ppb", ct.c_int64),
        ("meanrev_fade_gain_ppb", ct.c_int64),
        ("meanrev_max_rebate_ppb", ct.c_int64),
        ("meanrev_inv_limit_micro", ct.c_int64),
        ("liq_drawdown_trigger_ppb", ct.c_int64),
        ("liq_linear_gain_ppb", ct.c_int64),
        ("liq_quad_gain_ppb", ct.c_int64),
        ("liq_max_cascade_ppb", ct.c_int64),
        ("prng_jitter_ppb", ct.c_int64),
        ("world_seed", ct.c_uint32),
        ("episode_id", ct.c_uint32),
        ("step_idx", ct.c_uint32),
        ("n_assets", ct.c_uint32),
    ]


class _CTypesMaAbiLayout(ct.Structure):
    _fields_ = [
        ("sizeof_asset_state", ct.c_uint64),
        ("alignof_asset_state", ct.c_uint64),
        ("sizeof_bar_input", ct.c_uint64),
        ("alignof_bar_input", ct.c_uint64),
        ("sizeof_account_state", ct.c_uint64),
        ("alignof_account_state", ct.c_uint64),
        ("sizeof_step_output", ct.c_uint64),
        ("alignof_step_output", ct.c_uint64),
        ("sizeof_step_config", ct.c_uint64),
        ("alignof_step_config", ct.c_uint64),
        ("offsetof_asset_active_pop_mask", ct.c_uint64),
        ("offsetof_bar_tape_avail_ts", ct.c_uint64),
        ("offsetof_account_has_committed_ts", ct.c_uint64),
        ("offsetof_output_mm_spread_ppb", ct.c_uint64),
        ("offsetof_output_exec_reason", ct.c_uint64),
        ("offsetof_cfg_world_seed", ct.c_uint64),
    ]


class _CTypesMaRolloutSoATape(ct.Structure):
    _fields_ = [
        ("n_worlds", ct.c_uint32),
        ("n_steps", ct.c_uint32),
        ("n_assets", ct.c_uint32),
        ("num_threads", ct.c_uint32),
        ("shared_clocks", ct.c_uint8),
        ("shared_bars", ct.c_uint8),
        ("per_world_actions", ct.c_uint8),
        ("digest_mode", ct.c_uint8),
        ("emit_obs_fp32", ct.c_uint8),
        ("shared_config", ct.c_uint8),
        ("reserved", ct.c_uint8 * 2),
        ("base_configs", ct.c_void_p),
        ("step_ts_ns", ct.c_void_p),
        ("bar_open_ts_ns", ct.c_void_p),
        ("bar_close_ts_ns", ct.c_void_p),
        ("prev_close_px_i64", ct.c_void_p),
        ("open_px_i64", ct.c_void_p),
        ("close_px_i64", ct.c_void_p),
        ("adv_micro", ct.c_void_p),
        ("sigma_q32", ct.c_void_p),
        ("base_half_spread_ppb", ct.c_void_p),
        ("commission_ppb", ct.c_void_p),
        ("prev_close_avail_ts_ns", ct.c_void_p),
        ("adv_avail_ts_ns", ct.c_void_p),
        ("sigma_avail_ts_ns", ct.c_void_p),
        ("agent_order_qty_micro", ct.c_void_p),
        ("tape_ofi_micro", ct.c_void_p),
        ("tape_avail_ts_ns", ct.c_void_p),
        ("max_part_qty_micro", ct.c_void_p),
        ("clock_presence_flags", ct.c_void_p),
        ("bar_tradability_bits", ct.c_void_p),
        ("io_asset_state", ct.c_void_p),
        ("io_account_state", ct.c_void_p),
        ("out_nav_fp64", ct.c_void_p),
        ("out_net_pnl_fp64", ct.c_void_p),
        ("out_exec_qty_micro", ct.c_void_p),
        ("out_exec_px_i64", ct.c_void_p),
        ("out_obs_fp32", ct.c_void_p),
        ("out_last_outputs", ct.c_void_p),
        ("out_sha256_per_world", ct.c_void_p),
        ("out_world_status", ct.c_void_p),
    ]


class _CTypesMaSoaAbiLayout(ct.Structure):
    _fields_ = [
        ("sizeof_tape", ct.c_uint64),
        ("alignof_tape", ct.c_uint64),
        ("offsetof_base_configs", ct.c_uint64),
        ("offsetof_io_asset_state", ct.c_uint64),
        ("offsetof_out_obs_fp32", ct.c_uint64),
        ("offsetof_out_sha256", ct.c_uint64),
        ("obs_features", ct.c_uint32),
        ("openmp_enabled", ct.c_uint32),
    ]


@dataclass(frozen=True, slots=True)
class MaSoaRolloutResult:
    """Zero-copy batched SoA multi-agent rollout outputs (`0`-bit parity vs step-by-step AoS)."""

    status: int
    world_status: np.ndarray  # int32 [B]
    sha256_per_world: np.ndarray  # uint8 [B, 32]
    nav_fp64: np.ndarray | None  # float64 [B, T]
    net_pnl_fp64: np.ndarray | None  # float64 [B, T]
    exec_qty_micro: np.ndarray | None  # int64 [B, T, N]
    exec_px_i64: np.ndarray | None  # int64 [B, T, N]
    obs_fp32: np.ndarray | None  # float32 [B, T, N, 16] (strict IEEE FP32)
    final_assets_buf: ct.Array[Any]  # _CTypesMaAssetState * (B * N)
    final_accounts_buf: ct.Array[Any]  # _CTypesMaAccountState * B
    last_outputs_buf: ct.Array[Any] | None  # _CTypesMaStepOutput * (B * N)


for _abi_name, _abi_cls, _abi_sz, _abi_al in (
    ("_CTypesMaAssetState", _CTypesMaAssetState, 112, 8),
    ("_CTypesMaBarInput", _CTypesMaBarInput, 128, 8),
    ("_CTypesMaAccountState", _CTypesMaAccountState, 120, 8),
    ("_CTypesMaStepOutput", _CTypesMaStepOutput, 152, 8),
    ("_CTypesMaStepConfig", _CTypesMaStepConfig, 208, 8),
    ("_CTypesMaAbiLayout", _CTypesMaAbiLayout, 128, 8),
    (
        "_CTypesMaRolloutSoATape",
        _CTypesMaRolloutSoATape,
        24 + 30 * ct.sizeof(ct.c_void_p),
        ct.alignment(ct.c_void_p),
    ),
    ("_CTypesMaSoaAbiLayout", _CTypesMaSoaAbiLayout, 56, 8),
):
    if ct.sizeof(_abi_cls) != _abi_sz or ct.alignment(_abi_cls) != _abi_al:
        raise RuntimeError(
            f"C ABI layout mismatch for {_abi_name}: "
            f"got ({ct.sizeof(_abi_cls)}, {ct.alignment(_abi_cls)}), "
            f"expected ({_abi_sz}, {_abi_al})"
        )


def _assert_aligned_ptr(obj: ct._CData, align: int, label: str) -> None:
    addr = ct.addressof(obj)
    if (addr % align) != 0:
        raise RuntimeError(
            f"C ABI alignment violation for {label}: addr=0x{addr:x} not aligned to {align}"
        )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def build_v15_multiagent_library(
    build_dir: Path = DEFAULT_MA_BUILD_DIR,
    *,
    force_rebuild: bool = False,
    sanitize_ubsan: bool = False,
) -> Path:
    """Compile `native/src/v15_multiagent_sim.cpp` strictly in a UID-scoped `0o700` build dir."""
    root = _repo_root()
    inc_dir = root / "native" / "include"
    exact_hdr = inc_dir / "v15_exact_math.hpp"
    ma_hdr = inc_dir / "v15_multiagent_sim.hpp"
    ma_src = root / "native" / "src" / "v15_multiagent_sim.cpp"
    for p in (exact_hdr, ma_hdr, ma_src):
        if not p.exists():
            raise FileNotFoundError(f"Missing V15 multi-agent native source: {p}")

    build_dir = Path(build_dir)
    _ensure_secure_dir(build_dir)
    suffix = "_ubsan" if sanitize_ubsan else ""
    src_hash = hashlib.sha256(
        exact_hdr.read_bytes()
        + ma_hdr.read_bytes()
        + ma_src.read_bytes()
        + (b"ubsan_fpcontract_off_v2" if sanitize_ubsan else b"o3_omp_fpcontract_off_v2")
    ).hexdigest()
    # P2-B4-New2: Content-addressed .so filename eliminates cross-worktree publication races!
    so_path = build_dir / f"libv15_multiagent_sim{suffix}_{src_hash[:16]}.so"
    if not force_rebuild and so_path.exists():
        _verify_secure_so_file(so_path)
        return so_path

    # P2-B4-New2: Per-invocation unique staging filename prevents intra-process thread collisions!
    tmp_so = (
        build_dir
        / f"libv15_multiagent_sim{suffix}_{src_hash[:16]}.{os.getpid()}.{uuid.uuid4().hex}.tmp.so"
    )
    if sanitize_ubsan:
        cmd = [
            "g++",
            "-O1",
            "-g",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-fsanitize=alignment,undefined",
            "-fno-sanitize-recover=all",
            "-fPIC",
            "-shared",
            f"-I{inc_dir}",
            str(ma_src),
            "-o",
            str(tmp_so),
            "-lubsan",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    else:
        cmd_omp = [
            "g++",
            "-O3",
            "-std=c++20",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            f"-I{inc_dir}",
            str(ma_src),
            "-o",
            str(tmp_so),
        ]
        res = subprocess.run(cmd_omp, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            cmd_no_omp = [c for c in cmd_omp if c != "-fopenmp"]
            res = subprocess.run(cmd_no_omp, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"Failed compiling {so_path.name}:\n{res.stderr}\n{res.stdout}")
    os.chmod(tmp_so, 0o700)
    os.replace(tmp_so, so_path)
    _verify_secure_so_file(so_path)
    return so_path


def _py_asset_to_ct(a: MaAssetStatePy) -> _CTypesMaAssetState:
    return _CTypesMaAssetState(
        asset_uid=a.asset_uid,
        agent_qty_micro=a.agent_qty_micro,
        mm_inventory_micro=a.mm_inventory_micro,
        meanrev_inventory_micro=a.meanrev_inventory_micro,
        rolling_ofi_micro=a.rolling_ofi_micro,
        ewma_order_sign_q32=a.ewma_order_sign_q32,
        last_agent_order_micro=a.last_agent_order_micro,
        ewma_autocorr_q32=a.ewma_autocorr_q32,
        anchor_px_i64=a.anchor_px_i64,
        peak_px_i64=a.peak_px_i64,
        ow_impact_q32=a.ow_impact_q32,
        last_valid_mark_px_i64=a.last_valid_mark_px_i64,
        same_dir_streak=a.same_dir_streak & U32_MASK,
        last_order_sign=a.last_order_sign,
        active_pop_mask=a.active_pop_mask & U32_MASK,
        tradability_bits=a.tradability_bits & 0xFFFF,
        market_id=a.market_id & 0xFF,
        reserved0=0,
    )


def _ct_asset_to_py(a: _CTypesMaAssetState) -> MaAssetStatePy:
    return MaAssetStatePy(
        asset_uid=int(a.asset_uid),
        agent_qty_micro=int(a.agent_qty_micro),
        mm_inventory_micro=int(a.mm_inventory_micro),
        meanrev_inventory_micro=int(a.meanrev_inventory_micro),
        rolling_ofi_micro=int(a.rolling_ofi_micro),
        ewma_order_sign_q32=int(a.ewma_order_sign_q32),
        last_agent_order_micro=int(a.last_agent_order_micro),
        ewma_autocorr_q32=int(a.ewma_autocorr_q32),
        anchor_px_i64=int(a.anchor_px_i64),
        peak_px_i64=int(a.peak_px_i64),
        ow_impact_q32=int(a.ow_impact_q32),
        last_valid_mark_px_i64=int(a.last_valid_mark_px_i64),
        same_dir_streak=int(a.same_dir_streak),
        last_order_sign=int(a.last_order_sign),
        active_pop_mask=int(a.active_pop_mask),
        tradability_bits=int(a.tradability_bits),
        market_id=int(a.market_id),
    )


def _py_bar_to_ct(b: MaBarInputPy) -> _CTypesMaBarInput:
    clk_flags, t_ts, pc_ts, adv_ts, sig_ts = _bar_clock_wire_fields(b)
    return _CTypesMaBarInput(
        prev_close_px_i64=b.prev_close_px_i64,
        open_px_i64=b.open_px_i64,
        close_px_i64=b.close_px_i64,
        adv_micro=b.adv_micro,
        sigma_q32=b.sigma_q32,
        base_half_spread_ppb=b.base_half_spread_ppb,
        commission_ppb=b.commission_ppb,
        tape_ofi_micro=b.tape_ofi_micro,
        tape_avail_ts_ns=t_ts,
        prev_close_avail_ts_ns=pc_ts,
        adv_avail_ts_ns=adv_ts,
        sigma_avail_ts_ns=sig_ts,
        agent_order_qty_micro=b.agent_order_qty_micro,
        max_part_qty_micro=b.max_part_qty_micro,
        clock_presence_flags=clk_flags & U32_MASK,
        bar_tradability_bits=b.bar_tradability_bits & 0xFFFF,
    )


def _py_account_to_ct(acc: MaAccountStatePy) -> _CTypesMaAccountState:
    return _CTypesMaAccountState(
        cash_femto=CTypesI128Wire.from_int(acc.cash_femto),
        fees_femto=CTypesI128Wire.from_int(acc.fees_femto),
        turnover_femto=CTypesI128Wire.from_int(acc.turnover_femto),
        nav_femto=CTypesI128Wire.from_int(acc.nav_femto),
        peak_nav_femto=CTypesI128Wire.from_int(acc.peak_nav_femto),
        realized_slippage_femto=CTypesI128Wire.from_int(acc.realized_slippage_femto),
        last_committed_ts_ns=acc.last_committed_ts_ns,
        next_step_idx=acc.next_step_idx & U64_MAX,
        has_committed_ts=acc.has_committed_ts & 0xFF,
    )


def _ct_account_to_py(acc: _CTypesMaAccountState) -> MaAccountStatePy:
    return MaAccountStatePy(
        cash_femto=acc.cash_femto.to_int(),
        fees_femto=acc.fees_femto.to_int(),
        turnover_femto=acc.turnover_femto.to_int(),
        nav_femto=acc.nav_femto.to_int(),
        peak_nav_femto=acc.peak_nav_femto.to_int(),
        realized_slippage_femto=acc.realized_slippage_femto.to_int(),
        last_committed_ts_ns=int(acc.last_committed_ts_ns),
        next_step_idx=int(acc.next_step_idx),
        has_committed_ts=int(acc.has_committed_ts),
    )


def _ct_output_to_py(o: _CTypesMaStepOutput) -> MaStepOutputPy:
    return MaStepOutputPy(
        exec_qty_micro=int(o.exec_qty_micro),
        exec_px_i64=int(o.exec_px_i64),
        fee_femto=o.fee_femto.to_int(),
        notional_femto=o.notional_femto.to_int(),
        slippage_femto=o.slippage_femto.to_int(),
        mm_spread_ppb=int(o.mm_spread_ppb),
        mm_skew_ppb=int(o.mm_skew_ppb),
        predator_frontrun_ppb=int(o.predator_frontrun_ppb),
        momentum_crowd_ppb=int(o.momentum_crowd_ppb),
        meanrev_shift_ppb=int(o.meanrev_shift_ppb),
        liquidator_cascade_ppb=int(o.liquidator_cascade_ppb),
        ow_impact_ppb=int(o.ow_impact_ppb),
        prng_jitter_ppb=int(o.prng_jitter_ppb),
        predator_detect_q32=int(o.predator_detect_q32),
        effective_drawdown_ppb=int(o.effective_drawdown_ppb),
        exec_reason=int(o.exec_reason),
        philox_w0=int(o.philox_w0),
    )


class V15MultiAgentNativeBridge:
    """Zero-copy naturally-aligned ctypes wrapper over `libv15_multiagent_sim.so`."""

    def __init__(
        self,
        so_path: Path | None = None,
        *,
        force_rebuild: bool = False,
        sanitize_ubsan: bool = False,
    ) -> None:
        self.so_path = (
            Path(so_path)
            if so_path is not None
            else build_v15_multiagent_library(
                force_rebuild=force_rebuild, sanitize_ubsan=sanitize_ubsan
            )
        )
        _verify_secure_so_file(self.so_path)
        self.lib = ct.CDLL(str(self.so_path))
        self._bind_signatures()
        self.abi_layout = self.verify_abi_layout()

    def _bind_signatures(self) -> None:
        self.lib.v15_ma_get_abi_layout.argtypes = [ct.POINTER(_CTypesMaAbiLayout)]
        self.lib.v15_ma_get_abi_layout.restype = None

        self.lib.v15_ma_get_soa_abi_layout.argtypes = [ct.POINTER(_CTypesMaSoaAbiLayout)]
        self.lib.v15_ma_get_soa_abi_layout.restype = None

        self.lib.v15_ma_philox4x32_10.argtypes = [
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_int64,
            ct.c_uint8,
            ct.c_uint32,
            ct.POINTER(ct.c_uint32),
        ]
        self.lib.v15_ma_philox4x32_10.restype = ct.c_int32

        self.lib.v15_ma_philox_symmetric_jitter.argtypes = [
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_int64,
            ct.c_uint8,
            ct.c_int64,
            ct.POINTER(ct.c_int64),
        ]
        self.lib.v15_ma_philox_symmetric_jitter.restype = ct.c_int32

        self.lib.v15_ma_step_multiagent.argtypes = [
            ct.POINTER(_CTypesMaStepConfig),
            ct.POINTER(_CTypesMaAssetState),
            ct.POINTER(_CTypesMaBarInput),
            ct.POINTER(_CTypesMaAccountState),
            ct.POINTER(_CTypesMaAssetState),
            ct.POINTER(_CTypesMaAccountState),
            ct.POINTER(_CTypesMaStepOutput),
        ]
        self.lib.v15_ma_step_multiagent.restype = ct.c_int32

        self.lib.v15_ma_rollout_soa_execute.argtypes = [ct.POINTER(_CTypesMaRolloutSoATape)]
        self.lib.v15_ma_rollout_soa_execute.restype = ct.c_int32

        self.lib.v15_ma_sha256_state_digest.argtypes = [
            ct.c_uint32,
            ct.POINTER(_CTypesMaAssetState),
            ct.POINTER(_CTypesMaAccountState),
            ct.POINTER(_CTypesMaStepOutput),
            ct.POINTER(ct.c_uint8),
        ]
        self.lib.v15_ma_sha256_state_digest.restype = None

    def verify_abi_layout(self) -> dict[str, int]:
        """Verify runtime C++20 `sizeof`, `alignof`, and key `offsetof` against Python ctypes."""
        lay = _CTypesMaAbiLayout()
        _assert_aligned_ptr(lay, 8, "_CTypesMaAbiLayout")
        self.lib.v15_ma_get_abi_layout(ct.byref(lay))
        checks = [
            (
                "V15MaAssetState",
                _CTypesMaAssetState,
                lay.sizeof_asset_state,
                lay.alignof_asset_state,
            ),
            ("V15MaBarInput", _CTypesMaBarInput, lay.sizeof_bar_input, lay.alignof_bar_input),
            (
                "V15MaAccountState",
                _CTypesMaAccountState,
                lay.sizeof_account_state,
                lay.alignof_account_state,
            ),
            (
                "V15MaStepOutput",
                _CTypesMaStepOutput,
                lay.sizeof_step_output,
                lay.alignof_step_output,
            ),
            (
                "V15MaStepConfig",
                _CTypesMaStepConfig,
                lay.sizeof_step_config,
                lay.alignof_step_config,
            ),
        ]
        for name, cls, cpp_sz, cpp_al in checks:
            if ct.sizeof(cls) != int(cpp_sz) or ct.alignment(cls) != int(cpp_al):
                raise RuntimeError(
                    f"Multi-agent ABI mismatch for {name}: "
                    f"py=({ct.sizeof(cls)}, {ct.alignment(cls)}) vs cpp=({cpp_sz}, {cpp_al})"
                )
        offset_checks = [
            (
                "active_pop_mask",
                _CTypesMaAssetState.active_pop_mask.offset,
                lay.offsetof_asset_active_pop_mask,
            ),
            (
                "tape_avail_ts_ns",
                _CTypesMaBarInput.tape_avail_ts_ns.offset,
                lay.offsetof_bar_tape_avail_ts,
            ),
            (
                "has_committed_ts",
                _CTypesMaAccountState.has_committed_ts.offset,
                lay.offsetof_account_has_committed_ts,
            ),
            (
                "mm_spread_ppb",
                _CTypesMaStepOutput.mm_spread_ppb.offset,
                lay.offsetof_output_mm_spread_ppb,
            ),
            (
                "exec_reason",
                _CTypesMaStepOutput.exec_reason.offset,
                lay.offsetof_output_exec_reason,
            ),
            ("world_seed", _CTypesMaStepConfig.world_seed.offset, lay.offsetof_cfg_world_seed),
        ]
        for fname, py_off, cpp_off in offset_checks:
            if int(py_off) != int(cpp_off):
                raise RuntimeError(f"ABI offset mismatch for {fname}: py={py_off} vs cpp={cpp_off}")
        slay = _CTypesMaSoaAbiLayout()
        _assert_aligned_ptr(slay, 8, "_CTypesMaSoaAbiLayout")
        self.lib.v15_ma_get_soa_abi_layout(ct.byref(slay))
        if (
            ct.sizeof(_CTypesMaRolloutSoATape) != int(slay.sizeof_tape)
            or ct.alignment(_CTypesMaRolloutSoATape) != int(slay.alignof_tape)
            or int(_CTypesMaRolloutSoATape.base_configs.offset) != int(slay.offsetof_base_configs)
            or int(_CTypesMaRolloutSoATape.io_asset_state.offset)
            != int(slay.offsetof_io_asset_state)
            or int(_CTypesMaRolloutSoATape.out_obs_fp32.offset) != int(slay.offsetof_out_obs_fp32)
            or int(_CTypesMaRolloutSoATape.out_sha256_per_world.offset)
            != int(slay.offsetof_out_sha256)
            or int(slay.obs_features) != V15_MA_OBS_FEATURES
        ):
            raise RuntimeError(
                f"Multi-agent SoA tape ABI mismatch: py=({ct.sizeof(_CTypesMaRolloutSoATape)}, "
                f"{ct.alignment(_CTypesMaRolloutSoATape)}) vs "
                f"cpp=({slay.sizeof_tape}, {slay.alignof_tape})"
            )
        out_dict = {name: int(getattr(lay, name)) for name, _ in _CTypesMaAbiLayout._fields_}
        out_dict["soa_sizeof_tape"] = int(slay.sizeof_tape)
        out_dict["soa_openmp_enabled"] = int(slay.openmp_enabled)
        return out_dict

    @staticmethod
    def pack_configs(configs: Sequence[MaStepConfigPy], n_assets: int) -> ct.Array[Any]:
        """Pack `MaStepConfigPy` sequence once into an aligned contiguous C array."""
        arr_t = _CTypesMaStepConfig * len(configs)
        return arr_t(
            *(
                _CTypesMaStepConfig(
                    step_ts_ns=c.step_ts_ns,
                    bar_open_ts_ns=c.bar_open_ts_ns,
                    bar_close_ts_ns=c.bar_close_ts_ns,
                    rho_ow_step_q32=c.rho_ow_step_q32 & U64_MAX,
                    ow_lambda_q32=c.ow_lambda_q32 & U64_MAX,
                    ewma_decay_q32=c.ewma_decay_q32 & U64_MAX,
                    mm_inv_decay_q32=c.mm_inv_decay_q32 & U64_MAX,
                    mm_toxicity_k_ppb=c.mm_toxicity_k_ppb,
                    mm_inv_skew_k_ppb=c.mm_inv_skew_k_ppb,
                    pred_impact_k_ppb=c.pred_impact_k_ppb,
                    pred_sqrt_mult_q32=c.pred_sqrt_mult_q32,
                    pred_detect_thresh_q32=c.pred_detect_thresh_q32,
                    mom_breakout_thresh_ppb=c.mom_breakout_thresh_ppb,
                    mom_chase_gain_ppb=c.mom_chase_gain_ppb,
                    mom_crowd_mult_ppb=c.mom_crowd_mult_ppb,
                    meanrev_overshoot_thresh_ppb=c.meanrev_overshoot_thresh_ppb,
                    meanrev_fade_gain_ppb=c.meanrev_fade_gain_ppb,
                    meanrev_max_rebate_ppb=c.meanrev_max_rebate_ppb,
                    meanrev_inv_limit_micro=c.meanrev_inv_limit_micro,
                    liq_drawdown_trigger_ppb=c.liq_drawdown_trigger_ppb,
                    liq_linear_gain_ppb=c.liq_linear_gain_ppb,
                    liq_quad_gain_ppb=c.liq_quad_gain_ppb,
                    liq_max_cascade_ppb=c.liq_max_cascade_ppb,
                    prng_jitter_ppb=c.prng_jitter_ppb,
                    world_seed=c.world_seed & U32_MASK,
                    episode_id=c.episode_id & U32_MASK,
                    step_idx=c.step_idx & U32_MASK,
                    n_assets=n_assets & U32_MASK,
                )
                for c in configs
            )
        )

    @staticmethod
    def pack_assets(assets_flat: Sequence[MaAssetStatePy]) -> ct.Array[Any]:
        """Pack `[B * N]` `MaAssetStatePy` sequence once into an aligned contiguous C array."""
        return (_CTypesMaAssetState * len(assets_flat))(*(_py_asset_to_ct(a) for a in assets_flat))

    @staticmethod
    def pack_accounts(accounts: Sequence[MaAccountStatePy]) -> ct.Array[Any]:
        """Pack `[B]` `MaAccountStatePy` sequence once into an aligned contiguous C array."""
        return (_CTypesMaAccountState * len(accounts))(*(_py_account_to_ct(a) for a in accounts))

    def philox_symmetric_jitter(
        self,
        world_seed: int,
        episode_id: int,
        step_idx: int,
        asset_uid: int,
        pop_id: int,
        max_jitter_ppb: int,
    ) -> tuple[int, int]:
        if not (
            _in_int_range(world_seed, 0, U32_MASK)
            and _in_int_range(episode_id, 0, U32_MASK)
            and _in_int_range(step_idx, 0, U32_MASK)
            and _in_int_range(asset_uid, I64_MIN, I64_MAX)
            and _in_int_range(pop_id, 0, 0xFF)
            and _in_int_range(max_jitter_ppb, 0, RATE_PPB_SCALE)
        ):
            return V15_MA_INVALID_ARGUMENT, 0
        out_j = ct.c_int64(0)
        st = int(
            self.lib.v15_ma_philox_symmetric_jitter(
                world_seed, episode_id, step_idx, asset_uid, pop_id, max_jitter_ppb, ct.byref(out_j)
            )
        )
        return st, int(out_j.value)

    def rollout_soa(
        self,
        *,
        n_worlds: int,
        n_steps: int,
        n_assets: int,
        base_configs: ct.Array[Any] | Sequence[MaStepConfigPy],
        io_asset_state: ct.Array[Any] | Sequence[MaAssetStatePy],
        io_account_state: ct.Array[Any] | Sequence[MaAccountStatePy],
        step_ts_ns: np.ndarray,
        bar_open_ts_ns: np.ndarray,
        bar_close_ts_ns: np.ndarray,
        prev_close_px_i64: np.ndarray,
        open_px_i64: np.ndarray,
        close_px_i64: np.ndarray,
        adv_micro: np.ndarray,
        sigma_q32: np.ndarray,
        base_half_spread_ppb: np.ndarray,
        commission_ppb: np.ndarray,
        prev_close_avail_ts_ns: np.ndarray,
        adv_avail_ts_ns: np.ndarray,
        sigma_avail_ts_ns: np.ndarray,
        agent_order_qty_micro: np.ndarray,
        tape_ofi_micro: np.ndarray | None = None,
        tape_avail_ts_ns: np.ndarray | None = None,
        max_part_qty_micro: np.ndarray | None = None,
        clock_presence_flags: np.ndarray | None = None,
        bar_tradability_bits: np.ndarray | None = None,
        shared_clocks: bool = False,
        shared_bars: bool = False,
        per_world_actions: bool = True,
        shared_config: bool = False,
        digest_mode: int = 0,
        emit_obs_fp32: bool = False,
        emit_nav_fp64: bool = False,
        emit_net_pnl_fp64: bool = False,
        emit_exec_qty_micro: bool = False,
        emit_exec_px_i64: bool = False,
        emit_last_outputs: bool = False,
        num_threads: int = 0,
        out_nav_fp64: np.ndarray | None = None,
        out_net_pnl_fp64: np.ndarray | None = None,
        out_exec_qty_micro: np.ndarray | None = None,
        out_exec_px_i64: np.ndarray | None = None,
        out_obs_fp32: np.ndarray | None = None,
        out_last_outputs: ct.Array[Any] | None = None,
        out_sha256_per_world: np.ndarray | None = None,
        out_world_status: np.ndarray | None = None,
    ) -> MaSoaRolloutResult:
        """Execute `B × T × N` multi-agent steps in a single zero-copy C++20/OpenMP call."""
        if not (
            _in_int_range(n_worlds, 1, U32_MASK)
            and _in_int_range(n_steps, 1, U32_MASK)
            and _in_int_range(n_assets, 1, U32_MASK)
            and _in_int_range(num_threads, 0, V15_MA_ROLLOUT_MAX_THREADS)
            and digest_mode in (0, 1)
        ):
            raise ValueError(
                f"Invalid rollout_soa dimensions/options: B={n_worlds}, T={n_steps}, N={n_assets}, "
                f"num_threads={num_threads}, digest_mode={digest_mode}"
            )
        b_i, t_i, n_i = int(n_worlds), int(n_steps), int(n_assets)

        def _req_arr(
            arr: np.ndarray,
            expected_shape: tuple[int, ...],
            expected_dtype: np.dtype[Any],
            name: str,
        ) -> np.ndarray:
            if isinstance(arr, np.ma.MaskedArray) or type(arr) is not np.ndarray:
                raise TypeError(f"{name} must be a strict unmasked numpy.ndarray")
            if arr.dtype != expected_dtype:
                raise TypeError(f"{name} must have dtype {expected_dtype}, got {arr.dtype}")
            if arr.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
            if not arr.flags.c_contiguous or not arr.flags.aligned:
                raise ValueError(f"{name} must be C-contiguous and naturally aligned")
            return arr

        i64_dt = np.dtype(np.int64)
        u32_dt = np.dtype(np.uint32)
        u16_dt = np.dtype(np.uint16)
        f64_dt = np.dtype(np.float64)
        f32_dt = np.dtype(np.float32)

        clk_shape = (t_i,) if shared_clocks else (b_i, t_i)
        bar_shape = (t_i, n_i) if shared_bars else (b_i, t_i, n_i)
        act_shape = (t_i, n_i) if (shared_bars and not per_world_actions) else (b_i, t_i, n_i)

        _req_arr(step_ts_ns, clk_shape, i64_dt, "step_ts_ns")
        _req_arr(bar_open_ts_ns, clk_shape, i64_dt, "bar_open_ts_ns")
        _req_arr(bar_close_ts_ns, clk_shape, i64_dt, "bar_close_ts_ns")
        _req_arr(prev_close_px_i64, bar_shape, i64_dt, "prev_close_px_i64")
        _req_arr(open_px_i64, bar_shape, i64_dt, "open_px_i64")
        _req_arr(close_px_i64, bar_shape, i64_dt, "close_px_i64")
        _req_arr(adv_micro, bar_shape, i64_dt, "adv_micro")
        _req_arr(sigma_q32, bar_shape, i64_dt, "sigma_q32")
        _req_arr(base_half_spread_ppb, bar_shape, i64_dt, "base_half_spread_ppb")
        _req_arr(commission_ppb, bar_shape, i64_dt, "commission_ppb")
        _req_arr(prev_close_avail_ts_ns, bar_shape, i64_dt, "prev_close_avail_ts_ns")
        _req_arr(adv_avail_ts_ns, bar_shape, i64_dt, "adv_avail_ts_ns")
        _req_arr(sigma_avail_ts_ns, bar_shape, i64_dt, "sigma_avail_ts_ns")
        _req_arr(agent_order_qty_micro, act_shape, i64_dt, "agent_order_qty_micro")
        if tape_ofi_micro is not None:
            _req_arr(tape_ofi_micro, bar_shape, i64_dt, "tape_ofi_micro")
        if tape_avail_ts_ns is not None:
            _req_arr(tape_avail_ts_ns, bar_shape, i64_dt, "tape_avail_ts_ns")
        if max_part_qty_micro is not None:
            _req_arr(max_part_qty_micro, bar_shape, i64_dt, "max_part_qty_micro")
        if clock_presence_flags is not None:
            _req_arr(clock_presence_flags, bar_shape, u32_dt, "clock_presence_flags")
        if bar_tradability_bits is not None:
            _req_arr(bar_tradability_bits, bar_shape, u16_dt, "bar_tradability_bits")

        exp_cfgs = 1 if shared_config else b_i
        if isinstance(base_configs, ct.Array) and base_configs._type_ is _CTypesMaStepConfig:
            if len(base_configs) != exp_cfgs:
                raise ValueError(f"base_configs len {len(base_configs)} != {exp_cfgs}")
            c_cfgs = base_configs
        else:
            if len(base_configs) != exp_cfgs:
                raise ValueError(f"base_configs len {len(base_configs)} != {exp_cfgs}")
            c_cfgs = self.pack_configs(base_configs, n_i)

        exp_assets = b_i * n_i
        if isinstance(io_asset_state, ct.Array) and io_asset_state._type_ is _CTypesMaAssetState:
            if len(io_asset_state) != exp_assets:
                raise ValueError(f"io_asset_state len {len(io_asset_state)} != {exp_assets}")
            c_assets = io_asset_state
        else:
            if len(io_asset_state) != exp_assets:
                raise ValueError(f"io_asset_state len {len(io_asset_state)} != {exp_assets}")
            c_assets = self.pack_assets(io_asset_state)

        if (
            isinstance(io_account_state, ct.Array)
            and io_account_state._type_ is _CTypesMaAccountState
        ):
            if len(io_account_state) != b_i:
                raise ValueError(f"io_account_state len {len(io_account_state)} != {b_i}")
            c_accts = io_account_state
        else:
            if len(io_account_state) != b_i:
                raise ValueError(f"io_account_state len {len(io_account_state)} != {b_i}")
            c_accts = self.pack_accounts(io_account_state)

        nav_out = (
            _req_arr(out_nav_fp64, (b_i, t_i), f64_dt, "out_nav_fp64")
            if out_nav_fp64 is not None
            else (np.empty((b_i, t_i), dtype=np.float64) if emit_nav_fp64 else None)
        )
        pnl_out = (
            _req_arr(out_net_pnl_fp64, (b_i, t_i), f64_dt, "out_net_pnl_fp64")
            if out_net_pnl_fp64 is not None
            else (np.empty((b_i, t_i), dtype=np.float64) if emit_net_pnl_fp64 else None)
        )
        eq_out = (
            _req_arr(out_exec_qty_micro, (b_i, t_i, n_i), i64_dt, "out_exec_qty_micro")
            if out_exec_qty_micro is not None
            else (np.empty((b_i, t_i, n_i), dtype=np.int64) if emit_exec_qty_micro else None)
        )
        ep_out = (
            _req_arr(out_exec_px_i64, (b_i, t_i, n_i), i64_dt, "out_exec_px_i64")
            if out_exec_px_i64 is not None
            else (np.empty((b_i, t_i, n_i), dtype=np.int64) if emit_exec_px_i64 else None)
        )
        obs_out = (
            _req_arr(out_obs_fp32, (b_i, t_i, n_i, V15_MA_OBS_FEATURES), f32_dt, "out_obs_fp32")
            if out_obs_fp32 is not None
            else (
                np.empty((b_i, t_i, n_i, V15_MA_OBS_FEATURES), dtype=np.float32)
                if emit_obs_fp32
                else None
            )
        )
        if out_last_outputs is not None:
            if not (
                isinstance(out_last_outputs, ct.Array)
                and out_last_outputs._type_ is _CTypesMaStepOutput
                and len(out_last_outputs) == exp_assets
            ):
                raise ValueError("out_last_outputs must be _CTypesMaStepOutput * (B * N)")
            lo_buf: ct.Array[Any] | None = out_last_outputs
        elif emit_last_outputs:
            lo_buf = (_CTypesMaStepOutput * exp_assets)()
        else:
            lo_buf = None

        sha_out = (
            _req_arr(out_sha256_per_world, (b_i, 32), np.dtype(np.uint8), "out_sha256_per_world")
            if out_sha256_per_world is not None
            else np.empty((b_i, 32), dtype=np.uint8)
        )
        wst_out = (
            _req_arr(out_world_status, (b_i,), np.dtype(np.int32), "out_world_status")
            if out_world_status is not None
            else np.empty((b_i,), dtype=np.int32)
        )

        tape = _CTypesMaRolloutSoATape(
            n_worlds=b_i,
            n_steps=t_i,
            n_assets=n_i,
            num_threads=int(num_threads),
            shared_clocks=1 if shared_clocks else 0,
            shared_bars=1 if shared_bars else 0,
            per_world_actions=1 if per_world_actions else 0,
            digest_mode=int(digest_mode),
            emit_obs_fp32=1 if obs_out is not None else 0,
            shared_config=1 if shared_config else 0,
            base_configs=ct.addressof(c_cfgs),
            step_ts_ns=step_ts_ns.ctypes.data,
            bar_open_ts_ns=bar_open_ts_ns.ctypes.data,
            bar_close_ts_ns=bar_close_ts_ns.ctypes.data,
            prev_close_px_i64=prev_close_px_i64.ctypes.data,
            open_px_i64=open_px_i64.ctypes.data,
            close_px_i64=close_px_i64.ctypes.data,
            adv_micro=adv_micro.ctypes.data,
            sigma_q32=sigma_q32.ctypes.data,
            base_half_spread_ppb=base_half_spread_ppb.ctypes.data,
            commission_ppb=commission_ppb.ctypes.data,
            prev_close_avail_ts_ns=prev_close_avail_ts_ns.ctypes.data,
            adv_avail_ts_ns=adv_avail_ts_ns.ctypes.data,
            sigma_avail_ts_ns=sigma_avail_ts_ns.ctypes.data,
            agent_order_qty_micro=agent_order_qty_micro.ctypes.data,
            tape_ofi_micro=tape_ofi_micro.ctypes.data if tape_ofi_micro is not None else 0,
            tape_avail_ts_ns=tape_avail_ts_ns.ctypes.data if tape_avail_ts_ns is not None else 0,
            max_part_qty_micro=(
                max_part_qty_micro.ctypes.data if max_part_qty_micro is not None else 0
            ),
            clock_presence_flags=(
                clock_presence_flags.ctypes.data if clock_presence_flags is not None else 0
            ),
            bar_tradability_bits=(
                bar_tradability_bits.ctypes.data if bar_tradability_bits is not None else 0
            ),
            io_asset_state=ct.addressof(c_assets),
            io_account_state=ct.addressof(c_accts),
            out_nav_fp64=nav_out.ctypes.data if nav_out is not None else 0,
            out_net_pnl_fp64=pnl_out.ctypes.data if pnl_out is not None else 0,
            out_exec_qty_micro=eq_out.ctypes.data if eq_out is not None else 0,
            out_exec_px_i64=ep_out.ctypes.data if ep_out is not None else 0,
            out_obs_fp32=obs_out.ctypes.data if obs_out is not None else 0,
            out_last_outputs=ct.addressof(lo_buf) if lo_buf is not None else 0,
            out_sha256_per_world=sha_out.ctypes.data,
            out_world_status=wst_out.ctypes.data,
        )
        rc = int(self.lib.v15_ma_rollout_soa_execute(ct.byref(tape)))
        return MaSoaRolloutResult(
            status=rc,
            world_status=wst_out,
            sha256_per_world=sha_out,
            nav_fp64=nav_out,
            net_pnl_fp64=pnl_out,
            exec_qty_micro=eq_out,
            exec_px_i64=ep_out,
            obs_fp32=obs_out,
            final_assets_buf=c_assets,
            final_accounts_buf=c_accts,
            last_outputs_buf=lo_buf,
        )

    def philox4x32_10_ma(
        self,
        world_seed: int,
        episode_id: int,
        step_idx: int,
        asset_uid: int,
        pop_id: int,
        draw_ordinal: int = 0,
    ) -> tuple[int, tuple[int, int, int, int]]:
        if not (
            _in_int_range(world_seed, 0, U32_MASK)
            and _in_int_range(episode_id, 0, U32_MASK)
            and _in_int_range(asset_uid, I64_MIN, I64_MAX)
            and _in_int_range(pop_id, 0, 0xFF)
        ):
            return V15_MA_INVALID_ARGUMENT, (0, 0, 0, 0)
        if not (_in_int_range(step_idx, 0, U32_MASK) and _in_int_range(draw_ordinal, 0, U32_MASK)):
            return V15_MA_COUNTER_EXHAUSTED, (0, 0, 0, 0)
        out = (ct.c_uint32 * 4)()
        st = self.lib.v15_ma_philox4x32_10(
            world_seed,
            episode_id,
            step_idx,
            asset_uid,
            pop_id,
            draw_ordinal,
            out,
        )
        return int(st), (int(out[0]), int(out[1]), int(out[2]), int(out[3]))

    def step_multiagent(
        self,
        cfg: MaStepConfigPy,
        prev_assets: Sequence[MaAssetStatePy],
        bars: Sequence[MaBarInputPy],
        prev_account: MaAccountStatePy,
    ) -> tuple[int, list[MaAssetStatePy], MaAccountStatePy, list[MaStepOutputPy], bytes]:
        n = len(prev_assets)
        if n == 0 or len(bars) != n:
            return (
                V15_MA_INVALID_ARGUMENT,
                [a.clone() for a in prev_assets],
                prev_account.clone(),
                [],
                b"",
            )
        if not _validate_ma_wire_ranges(cfg, prev_assets, bars, prev_account):
            return (
                V15_MA_ARITH_OVERFLOW,
                [a.clone() for a in prev_assets],
                prev_account.clone(),
                [],
                b"",
            )
        c_cfg = _CTypesMaStepConfig(
            step_ts_ns=cfg.step_ts_ns,
            bar_open_ts_ns=cfg.bar_open_ts_ns,
            bar_close_ts_ns=cfg.bar_close_ts_ns,
            rho_ow_step_q32=cfg.rho_ow_step_q32 & U64_MAX,
            ow_lambda_q32=cfg.ow_lambda_q32 & U64_MAX,
            ewma_decay_q32=cfg.ewma_decay_q32 & U64_MAX,
            mm_inv_decay_q32=cfg.mm_inv_decay_q32 & U64_MAX,
            mm_toxicity_k_ppb=cfg.mm_toxicity_k_ppb,
            mm_inv_skew_k_ppb=cfg.mm_inv_skew_k_ppb,
            pred_impact_k_ppb=cfg.pred_impact_k_ppb,
            pred_sqrt_mult_q32=cfg.pred_sqrt_mult_q32,
            pred_detect_thresh_q32=cfg.pred_detect_thresh_q32,
            mom_breakout_thresh_ppb=cfg.mom_breakout_thresh_ppb,
            mom_chase_gain_ppb=cfg.mom_chase_gain_ppb,
            mom_crowd_mult_ppb=cfg.mom_crowd_mult_ppb,
            meanrev_overshoot_thresh_ppb=cfg.meanrev_overshoot_thresh_ppb,
            meanrev_fade_gain_ppb=cfg.meanrev_fade_gain_ppb,
            meanrev_max_rebate_ppb=cfg.meanrev_max_rebate_ppb,
            meanrev_inv_limit_micro=cfg.meanrev_inv_limit_micro,
            liq_drawdown_trigger_ppb=cfg.liq_drawdown_trigger_ppb,
            liq_linear_gain_ppb=cfg.liq_linear_gain_ppb,
            liq_quad_gain_ppb=cfg.liq_quad_gain_ppb,
            liq_max_cascade_ppb=cfg.liq_max_cascade_ppb,
            prng_jitter_ppb=cfg.prng_jitter_ppb,
            world_seed=cfg.world_seed & U32_MASK,
            episode_id=cfg.episode_id & U32_MASK,
            step_idx=cfg.step_idx & U32_MASK,
            n_assets=n & U32_MASK,
        )
        c_prev = (_CTypesMaAssetState * n)(*(_py_asset_to_ct(a) for a in prev_assets))
        c_bars = (_CTypesMaBarInput * n)(*(_py_bar_to_ct(b) for b in bars))
        c_prev_acc = _py_account_to_ct(prev_account)
        c_next = (_CTypesMaAssetState * n)()
        c_next_acc = _CTypesMaAccountState()
        c_outputs = (_CTypesMaStepOutput * n)()

        _assert_aligned_ptr(c_cfg, 8, "_CTypesMaStepConfig")
        _assert_aligned_ptr(c_prev, 8, "_CTypesMaAssetState[prev]")
        _assert_aligned_ptr(c_bars, 8, "_CTypesMaBarInput")
        _assert_aligned_ptr(c_prev_acc, 8, "_CTypesMaAccountState[prev]")
        _assert_aligned_ptr(c_next, 8, "_CTypesMaAssetState[next]")
        _assert_aligned_ptr(c_next_acc, 8, "_CTypesMaAccountState[next]")
        _assert_aligned_ptr(c_outputs, 8, "_CTypesMaStepOutput")

        st = int(
            self.lib.v15_ma_step_multiagent(
                ct.byref(c_cfg),
                c_prev,
                c_bars,
                ct.byref(c_prev_acc),
                c_next,
                ct.byref(c_next_acc),
                c_outputs,
            )
        )
        if st != V15_MA_OK:
            return st, [a.clone() for a in prev_assets], prev_account.clone(), [], b""

        digest_buf = (ct.c_uint8 * 32)()
        self.lib.v15_ma_sha256_state_digest(n, c_next, ct.byref(c_next_acc), c_outputs, digest_buf)
        return (
            st,
            [_ct_asset_to_py(c_next[i]) for i in range(n)],
            _ct_account_to_py(c_next_acc),
            [_ct_output_to_py(c_outputs[i]) for i in range(n)],
            bytes(digest_buf),
        )


# ---------------------------------------------------------------------------
# Multi-Agent Adversarial Market Environment (0-Bit Parity Lockstep)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CausalMaObservation:
    """Strictly causal observation as of `step_ts_ns` (P0-B4-2).

    EVERY incoming bar field (`open_px_i64`, `prev_close_px_i64`, `adv_micro`, `sigma_q32`,
    `tape_ofi_micro`, and fallback `anchor_px_i64`) is exposed ONLY when its explicit
    availability timestamp is `<= step_ts_ns`; otherwise it is masked to `None`!
    """

    step_idx: int
    step_ts_ns: int
    bar_open_ts_ns: int
    open_px_available: bool
    asset_uids: tuple[int, ...]
    open_px_i64: tuple[int | None, ...]
    prev_close_px_i64: tuple[int | None, ...]
    anchor_px_i64: tuple[int | None, ...]
    adv_micro: tuple[int | None, ...]
    sigma_q32: tuple[int | None, ...]
    tape_ofi_micro: tuple[int | None, ...]
    agent_qty_micro: tuple[int, ...]
    mm_inventory_micro: tuple[int, ...]
    same_dir_streak: tuple[int, ...]
    nav_femto: int
    peak_nav_femto: int


@dataclass(frozen=True, slots=True)
class MaStepReceipt:
    """Immutable receipt for one multi-agent adversarial simulation transition."""

    step_idx: int
    status: int
    step_ts_ns: int
    bar_open_ts_ns: int
    bar_close_ts_ns: int
    account: MaAccountStatePy
    outputs: tuple[MaStepOutputPy, ...]
    step_sha256: str


def _validate_ma_semantic_invariants(
    assets: Sequence[MaAssetStatePy],
    account: MaAccountStatePy,
) -> None:
    """P2-B4-New1: Validate semantic asset/account invariants enforced by C++20/Python steppers."""
    if account.has_committed_ts not in (0, 1):
        raise ValueError(
            f"INVALID_ACCOUNT_SEMANTICS: has_committed_ts must be 0 or 1, "
            f"got {account.has_committed_ts!r}"
        )
    if not _in_int_range(account.next_step_idx, 0, 0xFFFFFFFE):
        raise ValueError(
            f"INVALID_ACCOUNT_SEMANTICS: next_step_idx out of range: {account.next_step_idx!r}"
        )
    for idx, a in enumerate(assets):
        if (a.active_pop_mask & ~POP_MASK_ALL) != 0:
            raise ValueError(
                f"INVALID_ASSET_SEMANTICS: assets[{idx}].active_pop_mask={a.active_pop_mask:#x} "
                f"has unsupported population bits outside POP_MASK_ALL ({POP_MASK_ALL:#x})"
            )
        if (a.tradability_bits & TRAD_BITS_RESERVED_MASK) != 0:
            raise ValueError(
                f"INVALID_ASSET_SEMANTICS: assets[{idx}].tradability_bits={a.tradability_bits:#x} "
                "sets reserved bits"
            )
        if a.last_order_sign < -1 or a.last_order_sign > 1:
            raise ValueError(
                f"INVALID_ASSET_SEMANTICS: assets[{idx}].last_order_sign={a.last_order_sign} "
                "must lie in {-1, 0, 1}"
            )
        if a.ewma_order_sign_q32 == I64_MIN:
            raise ValueError(
                f"INVALID_ASSET_SEMANTICS: assets[{idx}].ewma_order_sign_q32 cannot be INT64_MIN"
            )
        if a.anchor_px_i64 < 0 or a.peak_px_i64 < 0 or a.last_valid_mark_px_i64 < 0:
            raise ValueError(
                f"INVALID_ASSET_SEMANTICS: assets[{idx}] price fields must be non-negative"
            )


class MultiAgentMarketEnv:
    """Deterministic multi-agent market environment with `"cpp"`, `"python"`, `"verify_parity"`."""

    def __init__(
        self,
        initial_assets: Sequence[MaAssetStatePy],
        initial_account: MaAccountStatePy,
        *,
        base_config: MaStepConfigPy | None = None,
        backend: Literal["cpp", "python", "verify_parity"] = "verify_parity",
        bridge: V15MultiAgentNativeBridge | None = None,
    ) -> None:
        if not initial_assets:
            raise ValueError("MultiAgentMarketEnv requires at least 1 asset")
        if backend not in ("cpp", "python", "verify_parity"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        if initial_account.next_step_idx < 0 or initial_account.next_step_idx >= 0xFFFFFFFF:
            raise ValueError(
                f"initial_account.next_step_idx out of range: {initial_account.next_step_idx}"
            )
        staged_cfg = replace(base_config) if base_config is not None else MaStepConfigPy()
        staged_assets = [a.clone() for a in initial_assets]
        staged_account = initial_account.clone()
        if not _validate_ma_wire_ranges(staged_cfg, staged_assets, (), staged_account):
            raise ValueError(
                "INVALID_CHECKPOINT_WIRE_RANGE: initial_assets/initial_account/base_config "
                "contain out-of-range integer wire fields"
            )
        _validate_ma_semantic_invariants(staged_assets, staged_account)
        # P1-B4-3: Give every environment its own private config copy & track all used episode IDs!
        self.base_config: MaStepConfigPy = staged_cfg
        self._used_episode_ids: set[int] = {int(self.base_config.episode_id)}
        self.backend = backend
        self.assets: list[MaAssetStatePy] = staged_assets
        self.account: MaAccountStatePy = staged_account
        # P1-B4-3: restore step counter from checkpoint so Philox counters are NEVER reused!
        self.step_idx: int = int(initial_account.next_step_idx)
        self._traj_hasher = hashlib.sha256()
        self.receipts: list[MaStepReceipt] = []
        self._bridge: V15MultiAgentNativeBridge | None = bridge
        if backend in ("cpp", "verify_parity") and self._bridge is None:
            self._bridge = V15MultiAgentNativeBridge()

    def start_new_episode(
        self,
        *,
        new_episode_id: int,
        initial_assets: Sequence[MaAssetStatePy],
        initial_account: MaAccountStatePy,
        allow_replay: bool = False,
    ) -> None:
        """Start a new episode with a fresh Philox stream (atomic validation before commit)."""
        # P2-B4-New1: Validate uint32 ID, non-empty assets, & account BEFORE mutating live state!
        if not _in_int_range(new_episode_id, 0, U32_MASK):
            raise ValueError(
                f"INVALID_EPISODE_ID: new_episode_id must be a uint32 int, got {new_episode_id!r}"
            )
        ep_id = int(new_episode_id)
        if not allow_replay and ep_id in self._used_episode_ids:
            raise ValueError(
                f"EPISODE_ID_REUSE_FORBIDDEN: episode_id={ep_id} was already used on this "
                "environment (pass allow_replay=True only for deliberate deterministic replay)"
            )
        if not initial_assets:
            raise ValueError("initial_assets must be non-empty")
        if initial_account.next_step_idx != 0 or initial_account.has_committed_ts != 0:
            raise ValueError("start_new_episode requires an uncommitted account at next_step_idx=0")
        # P2-B4-New1: Stage & validate BOTH wire ranges AND semantic invariants BEFORE commit!
        staged_cfg = replace(self.base_config, episode_id=ep_id, step_idx=0)
        staged_assets = [a.clone() for a in initial_assets]
        staged_account = initial_account.clone()
        if not _validate_ma_wire_ranges(staged_cfg, staged_assets, (), staged_account):
            raise ValueError(
                "INVALID_CHECKPOINT_WIRE_RANGE: staged initial_assets/initial_account contain "
                "out-of-range integer wire fields"
            )
        _validate_ma_semantic_invariants(staged_assets, staged_account)
        self.base_config = staged_cfg
        self._used_episode_ids.add(ep_id)
        self.assets = staged_assets
        self.account = staged_account
        self.step_idx = 0
        self._traj_hasher = hashlib.sha256()
        self.receipts = []

    def trajectory_sha256_hex(self) -> str:
        return self._traj_hasher.copy().hexdigest()

    def build_causal_observation(
        self,
        bars: Sequence[MaBarInputPy],
        *,
        step_ts_ns: int,
        bar_open_ts_ns: int,
        bar_close_ts_ns: int | None = None,
    ) -> CausalMaObservation:
        """Build strictly causal observation as of `step_ts_ns` (P0-B4-2).

        Validates complete bar clock ordering, monotonicity, and reserved `INT64_MIN` availability
        sentinels BEFORE policy invocation using the exact same rules as both steppers, and exposes
        ONLY fields with explicit valid availability timestamps `<= step_ts_ns`.
        """
        if len(bars) != len(self.assets):
            raise ValueError(f"Expected {len(self.assets)} bars, got {len(bars)}")
        if not _in_int_range(step_ts_ns, I64_MIN + 2, I64_MAX) or not _in_int_range(
            bar_open_ts_ns, I64_MIN + 2, I64_MAX
        ):
            raise ValueError(
                "Clock violation in observation: timestamp is reserved INT64_MIN/INT64_MIN+1 "
                "sentinel or out of int64 wire range"
            )
        if bar_close_ts_ns is not None and not _in_int_range(bar_close_ts_ns, I64_MIN + 2, I64_MAX):
            raise ValueError(
                "Clock violation in observation: bar_close_ts_ns is reserved sentinel or "
                "out of int64 wire range"
            )
        if bar_open_ts_ns < step_ts_ns:
            raise ValueError(
                f"Clock violation in observation: bar_open_ts_ns={bar_open_ts_ns} < "
                f"step_ts_ns={step_ts_ns}"
            )
        if bar_close_ts_ns is not None and bar_close_ts_ns < bar_open_ts_ns:
            raise ValueError(
                f"Clock violation in observation: bar_close_ts_ns={bar_close_ts_ns} < "
                f"bar_open_ts_ns={bar_open_ts_ns}"
            )
        if self.account.has_committed_ts != 0 and step_ts_ns < self.account.last_committed_ts_ns:
            raise ValueError(
                f"Clock violation in observation: step_ts_ns={step_ts_ns} < "
                f"last_committed_ts_ns={self.account.last_committed_ts_ns}"
            )
        for bar in bars:
            for field_name, ts_val in (
                ("tape_avail_ts_ns", bar.tape_avail_ts_ns),
                ("prev_close_avail_ts_ns", bar.prev_close_avail_ts_ns),
                ("adv_avail_ts_ns", bar.adv_avail_ts_ns),
                ("sigma_avail_ts_ns", bar.sigma_avail_ts_ns),
            ):
                if ts_val is not None:
                    if not _in_int_range(ts_val, I64_MIN + 2, I64_MAX):
                        raise ValueError(
                            f"Causal violation in observation: {field_name}={ts_val} is reserved "
                            "INT64_MIN/INT64_MIN+1 sentinel or out of int64 range"
                        )
                    if ts_val > bar_open_ts_ns:
                        raise ValueError(
                            f"Causal violation in observation: {field_name}={ts_val} > "
                            f"bar_open_ts_ns={bar_open_ts_ns}"
                        )
        open_avail = bar_open_ts_ns <= step_ts_ns
        prev_close_obs = tuple(
            b.prev_close_px_i64
            if (b.prev_close_avail_ts_ns is not None and b.prev_close_avail_ts_ns <= step_ts_ns)
            else None
            for b in bars
        )
        anchor_obs = tuple(
            a.anchor_px_i64 if a.anchor_px_i64 > 0 else pc_obs
            for a, pc_obs in zip(self.assets, prev_close_obs, strict=True)
        )
        adv_obs = tuple(
            b.adv_micro
            if (b.adv_avail_ts_ns is not None and b.adv_avail_ts_ns <= step_ts_ns)
            else None
            for b in bars
        )
        sigma_obs = tuple(
            b.sigma_q32
            if (b.sigma_avail_ts_ns is not None and b.sigma_avail_ts_ns <= step_ts_ns)
            else None
            for b in bars
        )
        tape_obs = tuple(
            b.tape_ofi_micro
            if (b.tape_avail_ts_ns is not None and b.tape_avail_ts_ns <= step_ts_ns)
            else None
            for b in bars
        )
        return CausalMaObservation(
            step_idx=self.step_idx,
            step_ts_ns=step_ts_ns,
            bar_open_ts_ns=bar_open_ts_ns,
            open_px_available=open_avail,
            asset_uids=tuple(a.asset_uid for a in self.assets),
            open_px_i64=tuple(b.open_px_i64 if open_avail else None for b in bars),
            prev_close_px_i64=prev_close_obs,
            anchor_px_i64=anchor_obs,
            adv_micro=adv_obs,
            sigma_q32=sigma_obs,
            tape_ofi_micro=tape_obs,
            agent_qty_micro=tuple(a.agent_qty_micro for a in self.assets),
            mm_inventory_micro=tuple(a.mm_inventory_micro for a in self.assets),
            same_dir_streak=tuple(a.same_dir_streak for a in self.assets),
            nav_femto=self.account.nav_femto,
            peak_nav_femto=self.account.peak_nav_femto,
        )

    def step(
        self,
        bars: Sequence[MaBarInputPy],
        *,
        step_ts_ns: int,
        bar_open_ts_ns: int,
        bar_close_ts_ns: int,
    ) -> MaStepReceipt:
        """Advance one step with strict causality, overflow rollback, and optional 0-bit parity."""
        cfg = MaStepConfigPy(
            step_ts_ns=step_ts_ns,
            bar_open_ts_ns=bar_open_ts_ns,
            bar_close_ts_ns=bar_close_ts_ns,
            rho_ow_step_q32=self.base_config.rho_ow_step_q32,
            ow_lambda_q32=self.base_config.ow_lambda_q32,
            ewma_decay_q32=self.base_config.ewma_decay_q32,
            mm_inv_decay_q32=self.base_config.mm_inv_decay_q32,
            mm_toxicity_k_ppb=self.base_config.mm_toxicity_k_ppb,
            mm_inv_skew_k_ppb=self.base_config.mm_inv_skew_k_ppb,
            pred_impact_k_ppb=self.base_config.pred_impact_k_ppb,
            pred_sqrt_mult_q32=self.base_config.pred_sqrt_mult_q32,
            pred_detect_thresh_q32=self.base_config.pred_detect_thresh_q32,
            mom_breakout_thresh_ppb=self.base_config.mom_breakout_thresh_ppb,
            mom_chase_gain_ppb=self.base_config.mom_chase_gain_ppb,
            mom_crowd_mult_ppb=self.base_config.mom_crowd_mult_ppb,
            meanrev_overshoot_thresh_ppb=self.base_config.meanrev_overshoot_thresh_ppb,
            meanrev_fade_gain_ppb=self.base_config.meanrev_fade_gain_ppb,
            meanrev_max_rebate_ppb=self.base_config.meanrev_max_rebate_ppb,
            meanrev_inv_limit_micro=self.base_config.meanrev_inv_limit_micro,
            liq_drawdown_trigger_ppb=self.base_config.liq_drawdown_trigger_ppb,
            liq_linear_gain_ppb=self.base_config.liq_linear_gain_ppb,
            liq_quad_gain_ppb=self.base_config.liq_quad_gain_ppb,
            liq_max_cascade_ppb=self.base_config.liq_max_cascade_ppb,
            prng_jitter_ppb=self.base_config.prng_jitter_ppb,
            world_seed=self.base_config.world_seed,
            episode_id=self.base_config.episode_id,
            step_idx=self.step_idx,
        )

        if self.backend == "python":
            st, next_assets, next_acc, outs = step_multiagent_py(
                cfg, self.assets, bars, self.account
            )
            if st != V15_MA_OK:
                raise RuntimeError(f"MultiAgentMarketEnv python step failed with status {st}")
            step_digest = sha256_ma_state_digest_py(next_assets, next_acc, outs)
        elif self.backend == "cpp":
            if self._bridge is None:
                raise RuntimeError("MultiAgentMarketEnv native C++20 bridge is not initialized")
            st, next_assets, next_acc, outs, step_digest = self._bridge.step_multiagent(
                cfg, self.assets, bars, self.account
            )
            if st != V15_MA_OK:
                raise RuntimeError(f"MultiAgentMarketEnv C++20 step failed with status {st}")
        else:
            if self._bridge is None:
                raise RuntimeError("MultiAgentMarketEnv native C++20 bridge is not initialized")
            st_py, assets_py, acc_py, outs_py = step_multiagent_py(
                cfg, self.assets, bars, self.account
            )
            st_cc, assets_cc, acc_cc, outs_cc, dig_cc = self._bridge.step_multiagent(
                cfg, self.assets, bars, self.account
            )
            if st_py != st_cc:
                raise AssertionError(f"C++20/Python status divergence: cpp={st_cc} vs py={st_py}")
            if st_cc != V15_MA_OK:
                raise RuntimeError(f"MultiAgentMarketEnv parity step failed with status {st_cc}")
            dig_py = sha256_ma_state_digest_py(assets_py, acc_py, outs_py)
            if dig_py != dig_cc:
                raise AssertionError(
                    f"0-bit multi-agent parity violation at step {self.step_idx}: "
                    f"cpp={dig_cc.hex()} vs py={dig_py.hex()}"
                )
            next_assets, next_acc, outs, step_digest = assets_cc, acc_cc, outs_cc, dig_cc

        self.assets = next_assets
        self.account = next_acc
        self._traj_hasher.update(step_digest)
        receipt = MaStepReceipt(
            step_idx=self.step_idx,
            status=V15_MA_OK,
            step_ts_ns=step_ts_ns,
            bar_open_ts_ns=bar_open_ts_ns,
            bar_close_ts_ns=bar_close_ts_ns,
            account=next_acc.clone(),
            outputs=tuple(outs),
            step_sha256=step_digest.hex(),
        )
        self.receipts.append(receipt)
        self.step_idx += 1
        return receipt


# ---------------------------------------------------------------------------
# Self-Play League Manager (Elo + PFSP Matchmaking Across F1-F5 + 5 Pops)
# ---------------------------------------------------------------------------
PolicyFn = Callable[[CausalMaObservation], Sequence[int]]


def _hash_exact_int_bytes(h: Any, val: int) -> None:
    """Hash arbitrary-precision Python `int` via exact binary encoding (no `int_max_str_digits`)."""
    sign_b = b"-" if val < 0 else b"+"
    mag = -val if val < 0 else val
    n_bytes = (mag.bit_length() + 7) // 8
    h.update(b"int:")
    h.update(sign_b)
    h.update(struct.pack("<Q", n_bytes))
    if n_bytes:
        h.update(mag.to_bytes(n_bytes, "big"))
    h.update(b"|")


def _canonical_sort_digest(obj: Any, _depth: int = 0) -> bytes:
    """Deterministic `int_max_str_digits`-safe sort key for unordered sets and mapping keys."""
    kh = hashlib.sha256(b"V15-SORT-KEY")
    _hash_canonical_obj(kh, obj, {}, _depth)
    return kh.digest()


def _hash_code_consts(
    h: Any, consts: tuple[Any, ...], seen: dict[int, int], _depth: int = 0
) -> None:
    """Hash `code.co_consts` recursively without `repr()` (safe on `10**5000` constants)."""
    h.update(f"CONSTS[{len(consts)}]:".encode())
    for c in consts:
        if isinstance(c, types.CodeType):
            h.update(b"CODE:")
            h.update(c.co_code)
            h.update(b"|CNAMES|")
            for nm in c.co_names:
                h.update(nm.encode("utf-8"))
                h.update(b"\x00")
            _hash_code_consts(h, c.co_consts, seen, _depth)
        else:
            _hash_canonical_obj(h, c, seen, _depth)


def _hash_canonical_obj(h: Any, obj: Any, seen: dict[int, int], _depth: int = 0) -> None:
    """Recursively hash Python value, closure cells, numpy/torch tensors, and object attributes."""
    if type(obj) is int:
        _hash_exact_int_bytes(h, obj)
        return
    if obj is None or type(obj) in (bool, float, str, bytes, bytearray, complex):
        h.update(f"{type(obj).__qualname__}:{obj!r}|".encode())
        return
    if isinstance(obj, types.CodeType):
        _hash_code_consts(h, (obj,), seen, _depth)
        return
    if isinstance(obj, (type, types.ModuleType)) or inspect.isfunction(obj):
        _hash_global_binding(h, obj, seen, _depth)
        return
    oid = id(obj)
    if oid in seen:
        h.update(f"<REF:{seen[oid]}>|".encode())
        return
    seen[oid] = len(seen)
    if isinstance(obj, np.ndarray):
        h.update(b"NDARRAY:")
        h.update(str(obj.dtype).encode("utf-8"))
        h.update(str(obj.shape).encode("utf-8"))
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, torch.Tensor):
        t_cpu = obj.detach().cpu().contiguous()
        h.update(b"TENSOR:")
        h.update(str(t_cpu.dtype).encode("utf-8"))
        h.update(str(tuple(t_cpu.shape)).encode("utf-8"))
        h.update(t_cpu.numpy().tobytes())
    elif isinstance(obj, (tuple, list, collections.deque)):
        h.update(f"{type(obj).__name__}[{len(obj)}]:".encode())
        if type(obj) not in (tuple, list, collections.deque):
            _hash_class_metadata(h, type(obj), seen, _depth)
        for item in obj:
            _hash_canonical_obj(h, item, seen, _depth)
        if hasattr(obj, "__dict__"):
            for dk in sorted(vars(obj).keys()):
                h.update(f".{dk}=".encode())
                _hash_canonical_obj(h, vars(obj)[dk], seen, _depth)
        for sname in sorted(set(_expected_copyreg_slotnames(type(obj)))):
            if hasattr(obj, sname):
                h.update(f"@{sname}=".encode())
                _hash_canonical_obj(h, getattr(obj, sname), seen, _depth)
    elif isinstance(obj, (set, frozenset)):
        h.update(f"{type(obj).__name__}[{len(obj)}]:".encode())
        if not _is_true_builtin_type(type(obj)):
            _hash_class_metadata(h, type(obj), seen, _depth)
        for _, item in sorted(
            ((_canonical_sort_digest(x, _depth), x) for x in obj), key=lambda pair: pair[0]
        ):
            _hash_canonical_obj(h, item, seen, _depth)
        if hasattr(obj, "__dict__"):
            for dk in sorted(vars(obj).keys()):
                h.update(f".{dk}=".encode())
                _hash_canonical_obj(h, vars(obj)[dk], seen, _depth)
        for sname in sorted(set(_expected_copyreg_slotnames(type(obj)))):
            if hasattr(obj, sname):
                h.update(f"@{sname}=".encode())
                _hash_canonical_obj(h, getattr(obj, sname), seen, _depth)
    elif isinstance(obj, functools.partial):
        h.update(b"PARTIAL:")
        _hash_global_binding(h, obj.func, seen, _depth)
        h.update(b"|PARGS|")
        _hash_canonical_obj(h, obj.args, seen, _depth)
        h.update(b"|PKW|")
        _hash_canonical_obj(h, obj.keywords, seen, _depth)
    elif isinstance(obj, types.MethodType):
        h.update(b"METHOD:")
        _hash_global_binding(h, obj.__func__, seen, _depth)
        h.update(b"|MSELF|")
        _hash_canonical_obj(h, obj.__self__, seen, _depth)
    elif isinstance(obj, Mapping):
        h.update(f"{type(obj).__name__}[{len(obj)}]:".encode())
        if type(obj) not in (
            dict,
            collections.OrderedDict,
            collections.defaultdict,
            collections.Counter,
            collections.ChainMap,
            types.MappingProxyType,
        ):
            _hash_class_metadata(h, type(obj), seen, _depth)
        if isinstance(obj, collections.defaultdict):
            h.update(b".default_factory=")
            _hash_canonical_obj(h, obj.default_factory, seen, _depth)
        for k in sorted(obj.keys(), key=lambda key_obj: _canonical_sort_digest(key_obj, _depth)):
            _hash_canonical_obj(h, k, seen, _depth)
            h.update(b"=>")
            _hash_canonical_obj(h, obj[k], seen, _depth)
        if hasattr(obj, "__dict__"):
            for dk in sorted(vars(obj).keys()):
                h.update(f".{dk}=".encode())
                _hash_canonical_obj(h, vars(obj)[dk], seen, _depth)
        for sname in sorted(set(_expected_copyreg_slotnames(type(obj)))):
            if hasattr(obj, sname):
                h.update(f"@{sname}=".encode())
                _hash_canonical_obj(h, getattr(obj, sname), seen, _depth)
    else:
        cls_obj = type(obj)
        h.update(f"OBJ:{cls_obj.__module__}.{cls_obj.__qualname__}|".encode())
        if not _is_true_builtin_type(cls_obj):
            _hash_class_metadata(h, cls_obj, seen, _depth)
        if isinstance(obj, int):
            h.update(b"VAL_INT:")
            _hash_exact_int_bytes(h, int(obj))
        elif isinstance(obj, float):
            h.update(f"VAL_FLOAT:{float.__repr__(obj)}|".encode())
        elif isinstance(obj, complex):
            h.update(f"VAL_COMPLEX:{complex.__repr__(obj)}|".encode())
        elif isinstance(obj, str):
            h.update(f"VAL_STR:{str.__repr__(obj)}|".encode())
        elif isinstance(obj, bytes):
            h.update(f"VAL_BYTES:{bytes.__repr__(obj)}|".encode())
        elif isinstance(obj, bytearray):
            h.update(f"VAL_BYTEARRAY:{bytearray.__repr__(obj)}|".encode())
        if hasattr(obj, "__dict__"):
            d = vars(obj)
            for k in sorted(d.keys()):
                h.update(f".{k}=".encode())
                _hash_canonical_obj(h, d[k], seen, _depth)
        # Capture ALL __slots__ (including name-mangled __priv slots) across MRO!
        for sname in sorted(set(_expected_copyreg_slotnames(cls_obj))):
            if hasattr(obj, sname):
                h.update(f"@{sname}=".encode())
                _hash_canonical_obj(h, getattr(obj, sname), seen, _depth)


_SAFE_CLASS_META_DUNDERS: frozenset[str] = frozenset(
    {
        "__module__",
        "__doc__",
        "__qualname__",
        "__annotations__",
        "__dict__",
        "__weakref__",
        "__slots__",
        "__firstlineno__",
        "__static_attributes__",
        "__dataclass_fields__",
        "__dataclass_params__",
        "__match_args__",
        "__orig_bases__",
        "__parameters__",
        "__type_params__",
    }
)

_HASHED_CLASS_META_DUNDERS: tuple[str, ...] = tuple(
    sorted(_SAFE_CLASS_META_DUNDERS - {"__dict__", "__weakref__"})
)

_FORBIDDEN_DYNAMIC_NAMES: frozenset[str] = frozenset(
    {
        "globals",
        "vars",
        "eval",
        "exec",
        "__import__",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "mro",
        "__globals__",
        "__builtins__",
        "__subclasses__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__bases__",
        "__mro__",
        "__base__",
        "__func__",
        "__code__",
        "__closure__",
        "__loader__",
        "__spec__",
        "__wrapped__",
        "__dict__",
        "__traceback__",
        "tb_frame",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "gi_frame",
        "cr_frame",
        "ag_frame",
    }
)


_IMMUTABLE_STDLIB_C_BASES: tuple[type, ...] = (
    collections.deque,
    collections.OrderedDict,
    collections.defaultdict,
)


def _is_true_builtin_type(cls: type) -> bool:
    """Verify `cls` is a genuine CPython builtin type (immune to writable `__module__` spoof)."""
    if cls.__module__ != "builtins":
        return False
    return (cls.__flags__ & (1 << 9)) == 0 or getattr(builtins, cls.__name__, None) is cls


def _is_true_framework_type(cls: type, pkg_name: str) -> bool:
    """Verify `cls` is genuinely owned by package `pkg_name` via module & qualname identity."""
    mod_name = cls.__module__
    if mod_name != pkg_name and not mod_name.startswith(f"{pkg_name}."):
        return False
    if sys.modules.get(pkg_name) is None:
        return False
    mod = sys.modules.get(mod_name)
    if mod is None:
        return False
    obj: Any = mod
    for part in cls.__qualname__.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return False
    return obj is cls


def _is_skipped_framework_base(base: type) -> bool:
    """Return True for genuine immutable builtin/stdlib C bases & verified PyTorch bases."""
    return (
        base is object
        or _is_true_builtin_type(base)
        or base in _IMMUTABLE_STDLIB_C_BASES
        or _is_true_framework_type(base, "torch")
    )


def _hash_class_metadata(h: Any, cls_obj: type, seen: dict[int, int], _depth: int = 0) -> None:
    """Hash ALL class attrs, metadata dunders, metaclass attrs, & MRO callables (O(V+E))."""
    meta_key = -id(cls_obj)
    if meta_key in seen:
        h.update(f"<CLSMETA:{seen[meta_key]}>|".encode())
        return
    seen[meta_key] = len(seen)
    for ak, av in sorted(_class_mutable_data_attrs(cls_obj).items()):
        h.update(f"C:{ak}=".encode())
        _hash_canonical_obj(h, av, seen, _depth)
    for base_c in reversed(cls_obj.__mro__):
        if _is_skipped_framework_base(base_c):
            continue
        b_dict = base_c.__dict__
        for dk in _HASHED_CLASS_META_DUNDERS:
            if dk in b_dict:
                h.update(f"DM:{base_c.__qualname__}.{dk}=".encode())
                _hash_canonical_obj(h, b_dict[dk], seen, _depth)
        if type(base_c) is not type:
            for mak, mav in sorted(_class_mutable_data_attrs(type(base_c)).items()):
                h.update(f"MC:{mak}=".encode())
                _hash_canonical_obj(h, mav, seen, _depth)
    for mk, mv in sorted(_class_mro_callables(cls_obj).items()):
        h.update(f"M:{mk}=".encode())
        _hash_global_binding(h, mv, seen, _depth)


def _collect_all_co_names(code: types.CodeType) -> set[str]:
    """Collect all bytecode `co_names` across `code` and every nested code object."""
    names: set[str] = set()
    stack: list[types.CodeType] = [code]
    while stack:
        c = stack.pop()
        names.update(c.co_names)
        for const in c.co_consts:
            if isinstance(const, types.CodeType):
                stack.append(const)
    return names


def _collect_all_co_consts_strings(code: types.CodeType) -> set[str]:
    """Collect all string literals in `co_consts` across `code` and nested code objects."""
    strings: set[str] = set()
    stack: list[types.CodeType] = [code]
    while stack:
        c = stack.pop()
        for const in c.co_consts:
            if isinstance(const, types.CodeType):
                stack.append(const)
            elif type(const) is str:
                strings.add(const)
    return strings


def _collect_referenced_globals(code: types.CodeType, globs: dict[str, Any]) -> dict[str, Any]:
    """Collect all module-global bindings referenced by `code` (including nested code objects)."""
    names = _collect_all_co_names(code)
    return {k: globs[k] for k in sorted(names) if k in globs and k != "__builtins__"}


def _expected_copyreg_slotnames(cls: type) -> list[str]:
    """Compute Python's exact `copyreg._slotnames(cls)` list without mutating `cls`."""
    names: list[str] = []
    for c in cls.__mro__:
        if "__slots__" not in c.__dict__:
            continue
        slots = c.__dict__["__slots__"]
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                stripped = c.__name__.lstrip("_")
                names.append(f"_{stripped}{name}" if stripped else name)
            else:
                names.append(name)
    return names


_ALLOWED_CLASS_ROUTINES_AND_DESCRIPTORS = (
    types.FunctionType,
    staticmethod,
    classmethod,
    property,
    types.MemberDescriptorType,
    types.GetSetDescriptorType,
    types.WrapperDescriptorType,
    types.MethodDescriptorType,
)


def _class_mutable_data_attrs(cls: type) -> dict[str, Any]:
    """Collect all class data attrs, custom __dunder__ attrs, & custom/cached descriptors."""
    attrs: dict[str, Any] = {}
    for base in reversed(cls.__mro__):
        if _is_skipped_framework_base(base):
            continue
        for k, v in vars(base).items():
            if k == "__match_args__":
                if type(v) is tuple and all(type(x) is str for x in v):
                    continue
                attrs[k] = v
                continue
            if k == "__doc__":
                if v is None or type(v) is str:
                    continue
                attrs[k] = v
                continue
            if k in _SAFE_CLASS_META_DUNDERS or (k == "__hash__" and v is None):
                continue
            if k == "__slotnames__" and type(v) is list and v == _expected_copyreg_slotnames(base):
                continue
            if type(v) in _ALLOWED_CLASS_ROUTINES_AND_DESCRIPTORS:
                continue
            attrs[k] = v
    return attrs


def _class_mro_callables(cls: type) -> dict[str, Any]:
    """Collect ALL exact functions, static/classmethods, & properties across a class MRO."""
    callables: dict[str, Any] = {}
    for base in reversed(cls.__mro__):
        if _is_skipped_framework_base(base):
            continue
        for k, v in vars(base).items():
            tv = type(v)
            if tv is types.FunctionType:
                callables[f"{base.__qualname__}.{k}"] = v
            elif tv in (staticmethod, classmethod):
                callables[f"{base.__qualname__}.{k}"] = v.__func__
            elif tv is property:
                if v.fget is not None:
                    callables[f"{base.__qualname__}.{k}.fget"] = v.fget
                if v.fset is not None:
                    callables[f"{base.__qualname__}.{k}.fset"] = v.fset
                if v.fdel is not None:
                    callables[f"{base.__qualname__}.{k}.fdel"] = v.fdel
    return callables


def _is_user_class_with_methods(obj: Any) -> bool:
    """Return True if `obj` is a non-builtin/numpy/torch instance with Python MRO methods."""
    cls = type(obj)
    if (
        _is_true_builtin_type(cls)
        or cls in _IMMUTABLE_STDLIB_C_BASES
        or _is_true_framework_type(cls, "numpy")
        or _is_true_framework_type(cls, "torch")
        or isinstance(obj, (np.ndarray, torch.Tensor))
    ):
        return False
    return bool(_class_mro_callables(cls))


def _assert_class_clean_for_freeze(cls: type, seen: set[int]) -> None:
    """Validate that a non-builtin class has no custom metaclass, live attrs, or unsafe methods."""
    if _is_true_builtin_type(cls) or cls in _IMMUTABLE_STDLIB_C_BASES:
        return
    cls_key = -id(cls)
    if cls_key in seen:
        return
    seen.add(cls_key)
    for base_c in cls.__mro__:
        if base_c is not object and type(base_c) is not type:
            mc = type(base_c)
            raise TypeError(
                f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: class {cls.__module__}."
                f"{cls.__qualname__} uses custom metaclass "
                f"{mc.__module__}.{mc.__qualname__}; "
                "pass (policy_factory, policy_state_bytes)"
            )
    cls_attrs = _class_mutable_data_attrs(cls)
    if cls_attrs:
        raise TypeError(
            f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: class {cls.__module__}."
            f"{cls.__qualname__} has live class attributes {sorted(cls_attrs)}; "
            "pass (policy_factory, policy_state_bytes)"
        )
    for m_fn in _class_mro_callables(cls).values():
        _assert_no_live_class_or_module_refs(m_fn, seen)


def _assert_no_live_class_or_module_refs(obj: Any, seen: set[int]) -> None:
    """Reject live non-builtin class/module bindings inside frozen snapshot graphs (O(V+E))."""
    if obj is None or type(obj) in (bool, int, float, str, bytes, bytearray, complex):
        return
    if isinstance(obj, types.ModuleType):
        if obj is builtins:
            return
        raise TypeError(
            f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: references live module {obj.__name__!r}; "
            "pass (policy_factory, policy_state_bytes)"
        )
    if isinstance(obj, type):
        if not _is_true_builtin_type(obj):
            raise TypeError(
                f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: references live class "
                f"{obj.__module__}.{obj.__qualname__}; pass (policy_factory, policy_state_bytes)"
            )
        return
    if isinstance(
        obj,
        (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodWrapperType),
    ):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and b_self is not builtins:
            raise TypeError(
                f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: bound C/builtin method {obj!r} "
                "references live mutable receiver; pass (policy_factory, policy_state_bytes)"
            )
        return
    if isinstance(obj, memoryview):
        raise TypeError(
            "FROZEN_POLICY_NOT_RECONSTRUCTIBLE: live memoryview aliases mutable buffer; "
            "pass (policy_factory, policy_state_bytes)"
        )
    if isinstance(
        obj,
        (types.GeneratorType, types.CoroutineType, types.AsyncGeneratorType, types.FrameType),
    ) or hasattr(obj, "__next__"):
        raise TypeError(
            f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: stateful iterator/generator {type(obj).__name__} "
            "cannot be isolated; pass (policy_factory, policy_state_bytes)"
        )
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return
    if hasattr(obj, "cache_info") and hasattr(obj, "cache_clear"):
        raise TypeError(
            "FROZEN_POLICY_NOT_RECONSTRUCTIBLE: stateful cached callable cannot be isolated; "
            "pass (policy_factory, policy_state_bytes)"
        )
    if isinstance(obj, functools.partial):
        _assert_no_live_class_or_module_refs(obj.func, seen)
        _assert_no_live_class_or_module_refs(obj.args, seen)
        _assert_no_live_class_or_module_refs(obj.keywords, seen)
    elif isinstance(obj, types.MethodType):
        _assert_no_live_class_or_module_refs(obj.__func__, seen)
        _assert_no_live_class_or_module_refs(obj.__self__, seen)
    elif inspect.isfunction(obj):
        co_names_all = _collect_all_co_names(obj.__code__)
        co_strs_all = _collect_all_co_consts_strings(obj.__code__)
        bad_dyn = (co_names_all | co_strs_all) & _FORBIDDEN_DYNAMIC_NAMES
        if bad_dyn:
            raise TypeError(
                f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: callable {obj.__qualname__!r} invokes "
                f"dynamic namespace/import builtins {sorted(bad_dyn)}; "
                "pass (policy_factory, policy_state_bytes)"
            )
        for gv in _collect_referenced_globals(obj.__code__, obj.__globals__).values():
            _assert_no_live_class_or_module_refs(gv, seen)
        if obj.__closure__ is not None:
            for cell in obj.__closure__:
                try:
                    cc = cell.cell_contents
                except ValueError:
                    continue
                _assert_no_live_class_or_module_refs(cc, seen)
        if obj.__defaults__ is not None:
            _assert_no_live_class_or_module_refs(obj.__defaults__, seen)
        if obj.__kwdefaults__ is not None:
            _assert_no_live_class_or_module_refs(obj.__kwdefaults__, seen)
    elif type(obj) in (staticmethod, classmethod):
        _assert_no_live_class_or_module_refs(obj.__func__, seen)
    elif type(obj) is property:
        _assert_no_live_class_or_module_refs(obj.fget, seen)
        _assert_no_live_class_or_module_refs(obj.fset, seen)
        _assert_no_live_class_or_module_refs(obj.fdel, seen)
    elif isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if type(obj) not in (tuple, list, set, frozenset, collections.deque):
            _assert_class_clean_for_freeze(type(obj), seen)
        for item in obj:
            _assert_no_live_class_or_module_refs(item, seen)
        if hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                _assert_no_live_class_or_module_refs(v, seen)
        for sname in _expected_copyreg_slotnames(type(obj)):
            if hasattr(obj, sname):
                _assert_no_live_class_or_module_refs(getattr(obj, sname), seen)
    elif isinstance(obj, Mapping):
        if isinstance(obj, types.MappingProxyType):
            raise TypeError(
                "FROZEN_POLICY_NOT_RECONSTRUCTIBLE: live MappingProxyType wraps mutable dict; "
                "pass (policy_factory, policy_state_bytes)"
            )
        if type(obj) not in (
            dict,
            collections.OrderedDict,
            collections.defaultdict,
            collections.Counter,
            collections.ChainMap,
        ):
            _assert_class_clean_for_freeze(type(obj), seen)
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            _assert_no_live_class_or_module_refs(obj.default_factory, seen)
        for k, v in obj.items():
            _assert_no_live_class_or_module_refs(k, seen)
            _assert_no_live_class_or_module_refs(v, seen)
        if hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                _assert_no_live_class_or_module_refs(v, seen)
        for sname in _expected_copyreg_slotnames(type(obj)):
            if hasattr(obj, sname):
                _assert_no_live_class_or_module_refs(getattr(obj, sname), seen)
    else:
        cls = type(obj)
        _assert_class_clean_for_freeze(cls, seen)
        if hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                _assert_no_live_class_or_module_refs(v, seen)
        for sname in _expected_copyreg_slotnames(cls):
            if hasattr(obj, sname):
                _assert_no_live_class_or_module_refs(getattr(obj, sname), seen)


_STDLIB_IMMUTABLE_MOD_ROOTS: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {
        "builtins",
        "numpy",
        "torch",
        "scipy",
        "pandas",
        "pyarrow",
        "pytest",
        "_pytest",
        "pluggy",
        "hypothesis",
        "pydantic",
        "numba",
    }
)
_MAX_GLOBAL_BINDING_DEPTH: int = 12


def _is_verified_framework_module(mod: types.ModuleType) -> bool:
    """Return True only when `mod` is genuinely registered as a stdlib/framework module."""
    mod_name = str(getattr(mod, "__name__", ""))
    if not mod_name or sys.modules.get(mod_name) is not mod:
        return False
    mod_root = mod_name.split(".", 1)[0]
    return mod_name in sys.builtin_module_names or mod_root in _STDLIB_IMMUTABLE_MOD_ROOTS


def _is_verified_framework_type(cls: type) -> bool:
    """Return True only for genuine immutable builtin/stdlib/framework types."""
    if _is_skipped_framework_base(cls):
        return True
    mod_name = str(getattr(cls, "__module__", ""))
    mod_root = mod_name.split(".", 1)[0]
    if mod_name in sys.builtin_module_names or mod_root in _STDLIB_IMMUTABLE_MOD_ROOTS:
        return _is_true_framework_type(cls, mod_root)
    return False


def _is_verified_framework_routine(fn: Any) -> bool:
    """Return True only for genuine unbound stdlib/framework functions or builtins."""
    if isinstance(fn, types.MethodType):
        return False
    if inspect.isfunction(fn):
        globs = fn.__globals__
        gmod_name = str(globs.get("__name__", ""))
        gmod = sys.modules.get(gmod_name)
        if gmod is None or not _is_verified_framework_module(gmod):
            return False
        return vars(gmod) is globs and getattr(gmod, fn.__name__, None) is fn
    if inspect.isbuiltin(fn):
        bself = getattr(fn, "__self__", None)
        return bself is None or (
            isinstance(bself, types.ModuleType) and _is_verified_framework_module(bself)
        )
    return False


def _hash_global_binding(h: Any, val: Any, seen: dict[int, int], _depth: int = 0) -> None:
    if _depth >= _MAX_GLOBAL_BINDING_DEPTH:
        h.update(b"<GDEPTH_LIMIT>|")
        return
    if isinstance(val, (types.ModuleType, type)) or inspect.isroutine(val):
        oid = id(val)
        if oid in seen:
            h.update(f"<GREF:{seen[oid]}>|".encode())
            return
        seen[oid] = len(seen)
    if isinstance(val, types.ModuleType):
        mod_name = str(getattr(val, "__name__", ""))
        is_fw_mod = _is_verified_framework_module(val)
        h.update(f"MOD:{mod_name}|".encode())
        for mk in sorted(vars(val).keys()):
            if mk.startswith("__") and mk.endswith("__"):
                continue
            mv = vars(val)[mk]
            if type(mv) in (bool, int, float, str, bytes, bytearray, complex, type(None)):
                h.update(f"M:{mk}=".encode())
                _hash_canonical_obj(h, mv, seen, _depth)
            elif not is_fw_mod:
                # C1-P1-3 / P1-3: Transitively hash mutable data bindings, non-framework classes
                # (class __dict__ mutable attrs), helper routines (globals/closure/defaults), and
                # non-framework submodules (cycle-safe via `seen` + bounded `_depth`).
                h.update(f"M:{mk}=".encode())
                if isinstance(mv, (types.ModuleType, type)) or inspect.isroutine(mv):
                    _hash_global_binding(h, mv, seen, _depth + 1)
                else:
                    _hash_canonical_obj(h, mv, seen, _depth + 1)
    elif isinstance(val, type):
        h.update(f"TYPE:{val.__module__}.{val.__qualname__}|".encode())
        if not _is_verified_framework_type(val):
            _hash_class_metadata(h, val, seen, _depth + 1)
    elif inspect.isfunction(val):
        if _is_verified_framework_routine(val):
            h.update(f"FW_FN:{val.__module__}.{val.__qualname__}|".encode())
            return
        h.update(b"REF_FN:")
        h.update(val.__code__.co_code)
        _hash_code_consts(h, val.__code__.co_consts, seen, _depth + 1)
        for gk, gv in _collect_referenced_globals(val.__code__, val.__globals__).items():
            h.update(f"G:{gk}=".encode())
            _hash_global_binding(h, gv, seen, _depth + 1)
        if val.__closure__ is not None:
            for cell in val.__closure__:
                h.update(b"|RCELL|")
                try:
                    cc = cell.cell_contents
                except ValueError:
                    h.update(b"EMPTY_CELL")
                    continue
                _hash_canonical_obj(h, cc, seen, _depth + 1)
        if val.__defaults__ is not None:
            _hash_canonical_obj(h, val.__defaults__, seen, _depth + 1)
        if val.__kwdefaults__ is not None:
            _hash_canonical_obj(h, val.__kwdefaults__, seen, _depth + 1)
        fn_dict = getattr(val, "__dict__", None)
        if fn_dict:
            for fk in sorted(fn_dict.keys()):
                h.update(f"|FATTR:{fk}=".encode())
                _hash_canonical_obj(h, fn_dict[fk], seen, _depth + 1)
    elif isinstance(val, types.MethodType):
        h.update(b"REF_METHOD:")
        _hash_global_binding(h, val.__func__, seen, _depth + 1)
        h.update(b"|RMSELF|")
        _hash_canonical_obj(h, val.__self__, seen, _depth + 1)
    elif inspect.isroutine(val):
        r_mod = str(getattr(val, "__module__", ""))
        r_name = str(getattr(val, "__qualname__", getattr(val, "__name__", "")))
        h.update(f"REF_ROUTINE:{r_mod}.{r_name}|".encode())
        bself = getattr(val, "__self__", None)
        if bself is not None and not (
            isinstance(bself, types.ModuleType) and _is_verified_framework_module(bself)
        ):
            h.update(b"|RRSELF|")
            _hash_canonical_obj(h, bself, seen, _depth + 1)
    else:
        _hash_canonical_obj(h, val, seen, _depth + 1)


def _freeze_function_snapshot(fn: types.FunctionType) -> types.FunctionType:
    """Reconstruct an immutable isolated `FunctionType` with snapshotted globals & closures."""
    # P1-B4-4: Reject live non-builtin class or module bindings (cannot be isolated via deepcopy)!
    _assert_no_live_class_or_module_refs(fn, set())
    ref_globs = _collect_referenced_globals(fn.__code__, fn.__globals__)
    snap_globs: dict[str, Any] = {}
    if "__builtins__" in fn.__globals__:
        raw_bi = fn.__globals__["__builtins__"]
        bi_src = raw_bi if isinstance(raw_bi, dict) else vars(raw_bi)
        snap_globs["__builtins__"] = {
            bk: bv for bk, bv in bi_src.items() if bk not in _FORBIDDEN_DYNAMIC_NAMES
        }
    for k, v in ref_globs.items():
        if (isinstance(v, type) and _is_true_builtin_type(v)) or v is builtins:
            snap_globs[k] = v
        else:
            snap_globs[k] = _freeze_callable_wrapper(v)
    snap_closure = None
    if fn.__closure__ is not None:
        cells: list[types.CellType] = []
        for cell in fn.__closure__:
            try:
                cc = cell.cell_contents
            except ValueError:
                cells.append(types.CellType())
                continue
            cells.append(types.CellType(_freeze_callable_wrapper(cc)))
        snap_closure = tuple(cells)
    snap_defaults = (
        _freeze_callable_wrapper(fn.__defaults__) if fn.__defaults__ is not None else None
    )
    snap_kwdefaults = (
        _freeze_callable_wrapper(fn.__kwdefaults__) if fn.__kwdefaults__ is not None else None
    )
    return (
        types.FunctionType(
            fn.__code__,
            snap_globs,
            name=fn.__name__,
            argdefs=snap_defaults,
            closure=snap_closure,
        )
        if snap_kwdefaults is None
        else _set_kwdefaults(
            types.FunctionType(
                fn.__code__,
                snap_globs,
                name=fn.__name__,
                argdefs=snap_defaults,
                closure=snap_closure,
            ),
            snap_kwdefaults,
        )
    )


def _contains_callable_wrapper(obj: Any, seen: set[int]) -> bool:
    """Return True if `obj` contains any function, wrapper, or user-class instance (O(V+E))."""
    if (
        obj is None
        or type(obj) in (bool, int, float, str, bytes, bytearray, complex)
        or type(obj) in (np.ndarray, torch.Tensor)
    ):
        return False
    if inspect.isfunction(obj) or isinstance(obj, (functools.partial, types.MethodType)):
        return True
    if (callable(obj) and not _is_true_builtin_type(type(obj))) or _is_user_class_with_methods(obj):
        return True
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if any(_contains_callable_wrapper(x, seen) for x in obj):
            return True
    elif isinstance(obj, Mapping):
        if (
            isinstance(obj, collections.defaultdict)
            and obj.default_factory is not None
            and _contains_callable_wrapper(obj.default_factory, seen)
        ):
            return True
        if any(
            _contains_callable_wrapper(k, seen) or _contains_callable_wrapper(v, seen)
            for k, v in obj.items()
        ):
            return True
    if hasattr(obj, "__dict__"):
        if any(_contains_callable_wrapper(v, seen) for v in vars(obj).values()):
            return True
    for sname in _expected_copyreg_slotnames(type(obj)):
        if hasattr(obj, sname) and _contains_callable_wrapper(getattr(obj, sname), seen):
            return True
    return False


def _freeze_isolated_callable_instance(inst: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Rebind a frozen user-class instance onto a clean isolated class without live MRO bases."""
    cls = type(inst)
    if (
        _is_true_builtin_type(cls)
        or cls in _IMMUTABLE_STDLIB_C_BASES
        or _is_true_framework_type(cls, "numpy")
        or _is_true_framework_type(cls, "torch")
    ):
        return inst
    if _memo is None:
        _memo = {}
    ns: dict[str, Any] = {}
    has_rebound = False
    for base in reversed(cls.__mro__):
        if _is_skipped_framework_base(base):
            continue
        for dk in ("__match_args__", "__doc__"):
            if dk in base.__dict__:
                ns[dk] = base.__dict__[dk]
        for k, v in vars(base).items():
            tv = type(v)
            if tv is types.FunctionType:
                ns[k] = _freeze_function_snapshot(v)
                has_rebound = True
            elif tv is staticmethod:
                ns[k] = staticmethod(_freeze_callable_wrapper(v.__func__, _memo))
                has_rebound = True
            elif tv is classmethod:
                ns[k] = classmethod(_freeze_callable_wrapper(v.__func__, _memo))
                has_rebound = True
            elif tv is property:
                ns[k] = property(
                    fget=_freeze_callable_wrapper(v.fget, _memo) if v.fget is not None else None,
                    fset=_freeze_callable_wrapper(v.fset, _memo) if v.fset is not None else None,
                    fdel=_freeze_callable_wrapper(v.fdel, _memo) if v.fdel is not None else None,
                )
                has_rebound = True
    if not has_rebound:
        return inst

    # Derive sub_cls from the immutable C/framework base (NEVER from live user `cls`!), so
    # MRO introspection (`__bases__`, `mro()`, `super(type(self), self)`) cannot reach live `cls`!
    c_base: type
    if isinstance(inst, torch.nn.Module):
        c_base = torch.nn.Module
    elif isinstance(inst, tuple):
        c_base = tuple
    elif isinstance(inst, frozenset):
        c_base = frozenset
    elif isinstance(inst, list):
        c_base = list
    elif isinstance(inst, collections.OrderedDict):
        c_base = collections.OrderedDict
    elif isinstance(inst, collections.defaultdict):
        c_base = collections.defaultdict
    elif isinstance(inst, dict):
        c_base = dict
    elif isinstance(inst, set):
        c_base = set
    elif isinstance(inst, collections.deque):
        c_base = collections.deque
    elif isinstance(inst, int):
        c_base = int
    elif isinstance(inst, float):
        c_base = float
    elif isinstance(inst, complex):
        c_base = complex
    elif isinstance(inst, str):
        c_base = str
    elif isinstance(inst, bytes):
        c_base = bytes
    elif isinstance(inst, bytearray):
        c_base = bytearray
    else:
        c_base = object

    slot_names = list(dict.fromkeys(_expected_copyreg_slotnames(cls)))
    has_inst_dict = hasattr(inst, "__dict__")
    if c_base in (tuple, int, str, bytes):
        if not has_inst_dict:
            ns["__slots__"] = ()
    elif slot_names:
        ns["__slots__"] = tuple(dict.fromkeys(slot_names + (["__dict__"] if has_inst_dict else [])))
    elif not has_inst_dict and c_base is not torch.nn.Module:
        ns["__slots__"] = ()

    sub_cls = type(f"_Frozen_{cls.__name__}", (c_base,), ns)

    def _freeze_elem(elem: Any) -> Any:
        return (
            _freeze_callable_wrapper(elem, _memo)
            if _contains_callable_wrapper(elem, set())
            else elem
        )

    if c_base is tuple:
        new_inst: Any = tuple.__new__(sub_cls, (_freeze_elem(x) for x in inst))
    elif c_base is frozenset:
        new_inst = frozenset.__new__(sub_cls, (_freeze_elem(x) for x in inst))
    elif c_base is list:
        new_inst = list.__new__(sub_cls)
        _memo[id(inst)] = new_inst
        list.extend(new_inst, (_freeze_elem(x) for x in inst))
    elif c_base is collections.OrderedDict:
        new_inst = collections.OrderedDict.__new__(sub_cls)
        _memo[id(inst)] = new_inst
        collections.OrderedDict.__init__(
            new_inst, [(_freeze_elem(k), _freeze_elem(v)) for k, v in inst.items()]
        )
    elif c_base is collections.defaultdict:
        new_inst = collections.defaultdict.__new__(sub_cls)
        _memo[id(inst)] = new_inst
        df_iso = _freeze_elem(inst.default_factory) if inst.default_factory is not None else None
        collections.defaultdict.__init__(
            new_inst, df_iso, {(_freeze_elem(k)): _freeze_elem(v) for k, v in inst.items()}
        )
    elif c_base is dict:
        new_inst = dict.__new__(sub_cls)
        _memo[id(inst)] = new_inst
        dict.update(new_inst, [(_freeze_elem(k), _freeze_elem(v)) for k, v in inst.items()])
    elif c_base is set:
        new_inst = set.__new__(sub_cls)
        _memo[id(inst)] = new_inst
        set.update(new_inst, (_freeze_elem(x) for x in inst))
    elif c_base is collections.deque:
        new_inst = collections.deque.__new__(sub_cls)
        _memo[id(inst)] = new_inst
        collections.deque.__init__(new_inst, (_freeze_elem(x) for x in inst), maxlen=inst.maxlen)
    elif c_base is int:
        new_inst = int.__new__(sub_cls, inst)
    elif c_base is float:
        new_inst = float.__new__(sub_cls, inst)
    elif c_base is complex:
        new_inst = complex.__new__(sub_cls, inst.real, inst.imag)
    elif c_base is str:
        new_inst = str.__new__(sub_cls, inst)
    elif c_base is bytes:
        new_inst = bytes.__new__(sub_cls, inst)
    elif c_base is bytearray:
        new_inst = bytearray.__new__(sub_cls)
        _memo[id(inst)] = new_inst
        bytearray.extend(new_inst, inst)
    else:
        new_inst = object.__new__(sub_cls)
        _memo[id(inst)] = new_inst
    _memo[id(inst)] = new_inst
    _memo[id(new_inst)] = new_inst
    if has_inst_dict:
        for k, v in vars(inst).items():
            object.__setattr__(new_inst, k, _freeze_elem(v))
    for sname in slot_names:
        if hasattr(inst, sname):
            object.__setattr__(new_inst, sname, _freeze_elem(getattr(inst, sname)))
    return new_inst


def _freeze_callable_wrapper(obj: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively isolate FunctionType, partial, MethodType, containers & custom callables."""
    if obj is None or type(obj) in (bool, int, float, str, bytes, complex):
        return obj
    if _memo is None:
        _memo = {}
    oid = id(obj)
    if oid in _memo:
        return _memo[oid]
    if inspect.isfunction(obj):
        out_fn = _freeze_function_snapshot(obj)
        _memo[oid] = out_fn
        return out_fn
    if isinstance(obj, functools.partial):
        out_p = functools.partial(
            _freeze_callable_wrapper(obj.func, _memo),
            *(_freeze_callable_wrapper(a, _memo) for a in obj.args),
            **{k: _freeze_callable_wrapper(v, _memo) for k, v in obj.keywords.items()},
        )
        _memo[oid] = out_p
        return out_p
    if isinstance(obj, types.MethodType):
        self_iso = _freeze_callable_wrapper(obj.__self__, _memo)
        if not _is_true_builtin_type(type(self_iso)):
            self_iso = _freeze_isolated_callable_instance(self_iso, _memo)
        out_m = types.MethodType(_freeze_function_snapshot(obj.__func__), self_iso)
        _memo[oid] = out_m
        return out_m
    if type(obj) is tuple:
        out_t = tuple(_freeze_callable_wrapper(x, _memo) for x in obj)
        _memo[oid] = out_t
        return out_t
    if type(obj) is list:
        out_l: list[Any] = []
        _memo[oid] = out_l
        out_l.extend(_freeze_callable_wrapper(x, _memo) for x in obj)
        return out_l
    if type(obj) is dict:
        out_d: dict[Any, Any] = {}
        _memo[oid] = out_d
        for k, v in obj.items():
            out_d[_freeze_callable_wrapper(k, _memo)] = _freeze_callable_wrapper(v, _memo)
        return out_d
    if type(obj) is set:
        out_s = {_freeze_callable_wrapper(x, _memo) for x in obj}
        _memo[oid] = out_s
        return out_s
    if type(obj) is frozenset:
        out_fs = frozenset(_freeze_callable_wrapper(x, _memo) for x in obj)
        _memo[oid] = out_fs
        return out_fs
    # Handle container subclasses (list/dict/set/tuple/frozenset) AND custom callable instances!
    if isinstance(obj, tuple):
        items_t = tuple(_freeze_callable_wrapper(x, _memo) for x in obj)
        out_ts = type(obj)._make(items_t) if hasattr(type(obj), "_make") else type(obj)(items_t)
        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                object.__setattr__(out_ts, k, _freeze_callable_wrapper(v, _memo))
        for sname in _expected_copyreg_slotnames(type(obj)):
            if hasattr(obj, sname):
                object.__setattr__(
                    out_ts, sname, _freeze_callable_wrapper(getattr(obj, sname), _memo)
                )
        if (callable(out_ts) and not _is_true_builtin_type(type(out_ts))) or (
            _is_user_class_with_methods(out_ts)
        ):
            out_ts = _freeze_isolated_callable_instance(out_ts, _memo)
        _memo[oid] = out_ts
        _memo[id(out_ts)] = out_ts
        return out_ts
    if isinstance(obj, frozenset):
        out_fss = type(obj)(_freeze_callable_wrapper(x, _memo) for x in obj)
        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                object.__setattr__(out_fss, k, _freeze_callable_wrapper(v, _memo))
        for sname in _expected_copyreg_slotnames(type(obj)):
            if hasattr(obj, sname):
                object.__setattr__(
                    out_fss, sname, _freeze_callable_wrapper(getattr(obj, sname), _memo)
                )
        if (callable(out_fss) and not _is_true_builtin_type(type(out_fss))) or (
            _is_user_class_with_methods(out_fss)
        ):
            out_fss = _freeze_isolated_callable_instance(out_fss, _memo)
        _memo[oid] = out_fss
        _memo[id(out_fss)] = out_fss
        return out_fss
    cloned = copy.deepcopy(obj)
    _memo[oid] = cloned
    if isinstance(cloned, list):
        for i in range(len(cloned)):
            if _contains_callable_wrapper(cloned[i], set()):
                cloned[i] = _freeze_callable_wrapper(cloned[i], _memo)
    elif isinstance(cloned, collections.deque):
        if any(_contains_callable_wrapper(x, set()) for x in cloned):
            rebuilt_dq = [_freeze_callable_wrapper(x, _memo) for x in cloned]
            cloned.clear()
            cloned.extend(rebuilt_dq)
    elif isinstance(cloned, dict):
        if isinstance(cloned, collections.defaultdict) and cloned.default_factory is not None:
            if _contains_callable_wrapper(cloned.default_factory, set()):
                cloned.default_factory = _freeze_callable_wrapper(cloned.default_factory, _memo)
        if any(
            _contains_callable_wrapper(k, set()) or _contains_callable_wrapper(v, set())
            for k, v in cloned.items()
        ):
            rebuilt_items = [
                (_freeze_callable_wrapper(k, _memo), _freeze_callable_wrapper(v, _memo))
                for k, v in cloned.items()
            ]
            cloned.clear()
            cloned.update(rebuilt_items)
    elif isinstance(cloned, set):
        if any(_contains_callable_wrapper(x, set()) for x in cloned):
            rebuilt_set = [_freeze_callable_wrapper(x, _memo) for x in cloned]
            cloned.clear()
            cloned.update(rebuilt_set)
    if _contains_callable_wrapper(cloned, set()):
        if hasattr(cloned, "__dict__"):
            for k, v in list(vars(cloned).items()):
                if _contains_callable_wrapper(v, set()):
                    object.__setattr__(cloned, k, _freeze_callable_wrapper(v, _memo))
        for sname in _expected_copyreg_slotnames(type(cloned)):
            if hasattr(cloned, sname):
                sv = getattr(cloned, sname)
                if _contains_callable_wrapper(sv, set()):
                    object.__setattr__(cloned, sname, _freeze_callable_wrapper(sv, _memo))
    if (callable(cloned) and not _is_true_builtin_type(type(cloned))) or (
        _is_user_class_with_methods(cloned)
    ):
        isolated = _freeze_isolated_callable_instance(cloned, _memo)
        _memo[oid] = isolated
        _memo[id(isolated)] = isolated
        return isolated
    return cloned


def _set_kwdefaults(fn: types.FunctionType, kwdefaults: dict[str, Any]) -> types.FunctionType:
    fn.__kwdefaults__ = kwdefaults
    return fn


def _compute_policy_state_digest(
    policy_fn: PolicyFn,
    *,
    policy_state_bytes: bytes | None = None,
) -> str:
    """Compute deterministic SHA-256 binding code + ALL live state (globals, closures, attrs).

    P1-B4-4: NEVER bypasses live callable/object state hashing when auxiliary descriptor bytes
    are supplied, recursively hashes callable objects without `__code__`, AND hashes every
    referenced global binding (`co_names -> __globals__`) so mutable module globals are caught!
    """
    h = hashlib.sha256(b"V15-LEAGUE-POLICY-V5")
    seen: dict[int, int] = {}
    code = getattr(policy_fn, "__code__", None)
    if code is not None:
        h.update(b"FN:")
        h.update(code.co_code)
        _hash_code_consts(h, code.co_consts, seen)
        h.update(repr(code.co_varnames).encode("utf-8"))
        h.update(repr(code.co_freevars).encode("utf-8"))
        globs = getattr(policy_fn, "__globals__", None)
        if isinstance(globs, dict):
            for gk, gv in _collect_referenced_globals(code, globs).items():
                h.update(f"|GLOB:{gk}=".encode())
                _hash_global_binding(h, gv, seen)
        defaults = getattr(policy_fn, "__defaults__", None)
        if defaults is not None:
            _hash_canonical_obj(h, defaults, seen)
        kwdefaults = getattr(policy_fn, "__kwdefaults__", None)
        if kwdefaults is not None:
            _hash_canonical_obj(h, kwdefaults, seen)
        closure = getattr(policy_fn, "__closure__", None)
        if closure is not None:
            for cell in closure:
                h.update(b"|CELL|")
                _hash_canonical_obj(h, cell.cell_contents, seen)
        bound_self = getattr(policy_fn, "__self__", None)
        if bound_self is not None:
            h.update(b"|SELF|")
            _hash_canonical_obj(h, bound_self, seen)
    else:
        # Callable object (class instance, partial, nn.Module, etc.)
        h.update(b"CALLABLE_OBJ:")
        call_fn = type(policy_fn).__call__
        call_code = getattr(call_fn, "__code__", None)
        if call_code is not None:
            h.update(call_code.co_code)
            _hash_code_consts(h, call_code.co_consts, seen)
            call_globs = getattr(call_fn, "__globals__", None)
            if isinstance(call_globs, dict):
                for gk, gv in _collect_referenced_globals(call_code, call_globs).items():
                    h.update(f"|CALL_GLOB:{gk}=".encode())
                    _hash_global_binding(h, gv, seen)
        _hash_canonical_obj(h, policy_fn, seen)
    if policy_state_bytes:
        h.update(b"|SERIALIZED_STATE|")
        h.update(policy_state_bytes)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class LeagueAgentSnapshot:
    """Immutable frozen snapshot of a family policy (`F1`–`F5`) in the self-play league."""

    snapshot_id: str
    family_name: str  # "F1" | "F2" | "F3" | "F4" | "F5"
    generation: int
    policy_sha256: str
    frozen: bool
    policy_fn: PolicyFn
    policy_state_bytes: bytes = b""
    policy_factory: Callable[[bytes], PolicyFn] | None = None
    pickled_policy_bytes: bytes = b""
    frozen_exec_fn: PolicyFn | None = None

    def __post_init__(self) -> None:
        if type(self.frozen) is not bool:
            raise TypeError(f"frozen must be strict bool, got {type(self.frozen).__name__}")
        if self.pickled_policy_bytes:
            raise RuntimeError(
                f"UNTRUSTED_PICKLE_FORBIDDEN: snapshot {self.snapshot_id!r} carries "
                "unauthenticated pickled_policy_bytes; pickle.loads is disabled fail-closed "
                "(pass (policy_factory, policy_state_bytes) instead)"
            )


@dataclass(frozen=True, slots=True)
class LeagueMatchReceipt:
    """Strictly causal head-to-head evaluation receipt between learner and opponent snapshot."""

    match_id: int
    learner_id: str
    opponent_id: str
    pop_mask: int
    learner_net_return: float
    opponent_net_return: float
    learner_slippage_femto: int
    opponent_slippage_femto: int
    outcome_score: float  # 1.0 win, 0.5 draw, 0.0 loss
    learner_elo_before: float
    learner_elo_after: float
    opponent_elo_before: float
    opponent_elo_after: float
    learner_traj_sha256: str
    opponent_traj_sha256: str
    evaluation_mode: str = "interacting_shared_market"


def _apportion_shared_fills(
    ql: int,
    qo: int,
    q_mkt_fill: int,
    bar_tradability_bits: int,
    *,
    exec_px_valid: bool = True,
) -> tuple[int, int]:
    """Conservation-exact fill apportionment guaranteeing `fill_l + fill_o == q_mkt_fill`.

    NEW-P1-B4-1: Checks executable price validity (`exec_px_valid`) and per-order side
    admissibility BEFORE any internal crossing so halted/zero-price bars NEVER book fills!
    """
    if (not exec_px_valid) or (bar_tradability_bits & TRAD_BIT_HALTED) != 0:
        return 0, 0

    buy_ok = (bar_tradability_bits & TRAD_BIT_BUY_EXEC) != 0
    sell_ok = (bar_tradability_bits & TRAD_BIT_SELL_EXEC) != 0
    ql_adm = 0 if ((ql > 0 and not buy_ok) or (ql < 0 and not sell_ok)) else ql
    qo_adm = 0 if ((qo > 0 and not buy_ok) or (qo < 0 and not sell_ok)) else qo

    if (ql_adm >= 0 and qo_adm >= 0) or (ql_adm <= 0 and qo_adm <= 0):
        abs_tot = abs(ql_adm) + abs(qo_adm)
        if abs_tot == 0 or q_mkt_fill == 0:
            return 0, 0
        if abs(q_mkt_fill) == abs_tot:
            return ql_adm, qo_adm
        abs_mkt = abs(q_mkt_fill)
        abs_l = (abs_mkt * abs(ql_adm)) // abs_tot
        abs_o = abs_mkt - abs_l
        if q_mkt_fill > 0:
            return abs_l, abs_o
        return -abs_l, -abs_o

    # Opposite signs: both buy_ok and sell_ok are guaranteed True above (both sides admissible!)
    if abs(ql_adm) >= abs(qo_adm):
        fill_o = qo_adm
        fill_l = -qo_adm + q_mkt_fill
        return fill_l, fill_o
    fill_l = ql_adm
    fill_o = -ql_adm + q_mkt_fill
    return fill_l, fill_o


class SelfPlayLeagueManager:
    """Elo + PFSP matchmaking league pitting `F5` against frozen `F1`–`F5` + 5 reactive pops.

    Uses an isolated `np.random.Generator(PCG64(seed))` so global NumPy/PyTorch RNG is never
    mutated, executes `run_causal_match()` in ONE conservation-exact **interacting shared market**
    where aggregate order flow clears once against counterparties and fills apportion identically
    (`fill_l + fill_o == q_mkt_fill`), and keeps `run_independent_tape_benchmark()` completely
    isolated from interacting Elo ratings and PFSP matchmaking!
    """

    def __init__(
        self,
        *,
        initial_elo: float = 1200.0,
        k_factor: float = 32.0,
        pfsp_power: float = 2.0,
        pfsp_eps: float = 0.05,
        draw_tol_return: float = 1e-9,
        seed: int = 2026,
    ) -> None:
        if not math.isfinite(initial_elo):
            raise ValueError(f"initial_elo must be finite, got {initial_elo}")
        if k_factor <= 0.0 or not math.isfinite(k_factor):
            raise ValueError(f"k_factor must be finite and > 0, got {k_factor}")
        if pfsp_power < 0.0 or not math.isfinite(pfsp_power):
            raise ValueError(f"pfsp_power must be finite and >= 0, got {pfsp_power}")
        if pfsp_eps <= 0.0 or not math.isfinite(pfsp_eps):
            raise ValueError(f"pfsp_eps must be finite and > 0, got {pfsp_eps}")
        if draw_tol_return < 0.0 or not math.isfinite(draw_tol_return):
            raise ValueError(f"draw_tol_return must be finite and >= 0, got {draw_tol_return}")

        self.initial_elo = float(initial_elo)
        self.k_factor = float(k_factor)
        self.pfsp_power = float(pfsp_power)
        self.pfsp_eps = float(pfsp_eps)
        self.draw_tol_return = float(draw_tol_return)
        self._rng = np.random.Generator(np.random.PCG64(int(seed)))

        self._snapshots: dict[str, LeagueAgentSnapshot] = {}
        self._elo: dict[str, float] = {}
        self._head_to_head: dict[tuple[str, str], list[float]] = {}
        self.match_history: list[LeagueMatchReceipt] = []
        # NEW-P1-B4-6: Independent benchmarks are tracked strictly separately from Elo / PFSP!
        self.benchmark_history: list[LeagueMatchReceipt] = []
        self._benchmark_head_to_head: dict[tuple[str, str], list[float]] = {}

    def register_agent(
        self,
        snapshot_id: str,
        family_name: str,
        policy_fn: PolicyFn | None = None,
        *,
        generation: int = 0,
        frozen: bool = True,
        descriptor_bytes: bytes | None = None,
        policy_state_bytes: bytes | None = None,
        policy_factory: Callable[[bytes], PolicyFn] | None = None,
    ) -> LeagueAgentSnapshot:
        """Register an active learner (`frozen=False`) or immutable frozen snapshot.

        P1-B4-4: Frozen snapshots bind execution to immutable serialized state whenever
        `policy_factory` + `policy_state_bytes` are supplied (rejecting unbound `policy_state_bytes`
        without a factory), and recursively hash & verify ALL live callable/object attributes
        (`__code__`, closures, `__dict__`, `__slots__`) so mutable state can NEVER escape!
        """
        sid = str(snapshot_id).strip()
        if not sid:
            raise ValueError("snapshot_id must be non-empty")
        if sid in self._snapshots:
            raise ValueError(f"Duplicate snapshot_id: {sid!r}")
        if family_name not in ("F1", "F2", "F3", "F4", "F5"):
            raise ValueError(f"family_name must be one of F1..F5, got {family_name!r}")
        if type(frozen) is not bool:
            raise TypeError(f"frozen must be strict bool, got {type(frozen).__name__}")

        if policy_state_bytes is not None and policy_factory is None:
            raise ValueError(
                "policy_state_bytes requires policy_factory so frozen execution is bound "
                "directly to the hashed serialized bytes"
            )
        state_b = (
            bytes(policy_state_bytes)
            if policy_state_bytes is not None
            else (bytes(descriptor_bytes) if descriptor_bytes is not None else b"")
        )
        if policy_factory is not None:
            if not state_b:
                raise ValueError("policy_factory requires non-empty policy_state_bytes")
            exec_fn = policy_factory(state_b)
            pol_sha = _compute_policy_state_digest(exec_fn, policy_state_bytes=state_b)
            snap = LeagueAgentSnapshot(
                snapshot_id=sid,
                family_name=family_name,
                generation=int(generation),
                policy_sha256=pol_sha,
                frozen=frozen,
                policy_fn=exec_fn,
                policy_state_bytes=state_b,
                policy_factory=policy_factory,
                pickled_policy_bytes=b"",
            )
        else:
            if policy_fn is None:
                raise ValueError(
                    "Either policy_fn or (policy_factory, policy_state_bytes) required"
                )
            pol_sha = _compute_policy_state_digest(
                policy_fn, policy_state_bytes=state_b if state_b else None
            )
            pickled_b = b""
            frozen_exec: PolicyFn | None = None
            if frozen:
                # P1-B4-4: Bind frozen registration strictly to reconstructible immutable state
                # (NO unsupported live-function fallback!)
                if inspect.isfunction(policy_fn):
                    try:
                        frozen_exec = _freeze_function_snapshot(policy_fn)
                    except Exception as exc:
                        raise TypeError(
                            f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: frozen function {sid!r} "
                            "references non-copyable state; pass "
                            "(policy_factory, policy_state_bytes)"
                        ) from exc
                elif isinstance(policy_fn, (functools.partial, types.MethodType)):
                    _assert_no_live_class_or_module_refs(policy_fn, set())
                    try:
                        frozen_exec = _freeze_callable_wrapper(policy_fn)
                    except Exception as exc:
                        raise TypeError(
                            f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: frozen wrapper {sid!r} "
                            "references non-copyable state; pass "
                            "(policy_factory, policy_state_bytes)"
                        ) from exc
                else:
                    # P1-B4-4: Reject opaque C-extension callables (e.g. lru_cache, builtin methods)
                    # and callables referencing live classes/modules or class attrs!
                    call_attr = type(policy_fn).__dict__.get("__call__")
                    if call_attr is None:
                        for base_c in type(policy_fn).__mro__:
                            if "__call__" in base_c.__dict__:
                                call_attr = base_c.__dict__["__call__"]
                                break
                    if not inspect.isfunction(call_attr):
                        raise TypeError(
                            f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: opaque callable {sid!r} "
                            f"({type(policy_fn).__module__}.{type(policy_fn).__qualname__}) "
                            "cannot be isolated; pass (policy_factory, policy_state_bytes)"
                        )
                    _assert_no_live_class_or_module_refs(policy_fn, set())
                    try:
                        frozen_exec = _freeze_callable_wrapper(policy_fn)
                        if frozen_exec is policy_fn:
                            raise TypeError("deepcopy returned same mutable handle")
                    except Exception as exc:
                        raise TypeError(
                            f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: frozen callable {sid!r} "
                            "is not safely deep-copyable; pass "
                            "(policy_factory, policy_state_bytes)"
                        ) from exc
            snap = LeagueAgentSnapshot(
                snapshot_id=sid,
                family_name=family_name,
                generation=int(generation),
                policy_sha256=pol_sha,
                frozen=frozen,
                policy_fn=policy_fn,
                policy_state_bytes=state_b,
                policy_factory=None,
                pickled_policy_bytes=pickled_b,
                frozen_exec_fn=frozen_exec,
            )
        self._snapshots[sid] = snap
        self._elo[sid] = self.initial_elo
        return snap

    @staticmethod
    def _resolve_verified_policy(snap: LeagueAgentSnapshot) -> PolicyFn:
        """Verify frozen snapshot integrity and return an immutable executable policy handle."""
        # C1-P1-3: Fail-closed on pickled_policy_bytes unconditionally (even if frozen=False
        # or policy_factory is provided, or if __post_init__ was bypassed via object.__setattr__).
        if snap.pickled_policy_bytes:
            raise RuntimeError(
                f"UNTRUSTED_PICKLE_FORBIDDEN: snapshot {snap.snapshot_id!r} carries "
                "unauthenticated pickled_policy_bytes; pickle.loads is disabled fail-closed "
                "(pass (policy_factory, policy_state_bytes) instead)"
            )
        if not snap.frozen:
            return snap.policy_fn
        if snap.policy_factory is not None:
            rebuilt = snap.policy_factory(snap.policy_state_bytes)
            cur_sha = _compute_policy_state_digest(
                rebuilt, policy_state_bytes=snap.policy_state_bytes
            )
            if cur_sha != snap.policy_sha256:
                raise RuntimeError(
                    f"Frozen snapshot {snap.snapshot_id!r} mutated after registration: "
                    f"expected {snap.policy_sha256}, got {cur_sha}"
                )
            return rebuilt
        # Always verify live policy handle (including referenced module globals & attributes!)
        cur_sha = _compute_policy_state_digest(
            snap.policy_fn,
            policy_state_bytes=snap.policy_state_bytes if snap.policy_state_bytes else None,
        )
        if cur_sha != snap.policy_sha256:
            raise RuntimeError(
                f"Frozen snapshot {snap.snapshot_id!r} mutated after registration: "
                f"expected {snap.policy_sha256}, got {cur_sha}"
            )
        if snap.frozen_exec_fn is None:
            raise RuntimeError(
                f"FROZEN_POLICY_NOT_RECONSTRUCTIBLE: snapshot {snap.snapshot_id!r} has no "
                "reconstructible immutable execution binding"
            )
        return _freeze_callable_wrapper(snap.frozen_exec_fn)

    def get_elo(self, snapshot_id: str) -> float:
        return self._elo[snapshot_id]

    def win_rate(self, learner_id: str, opponent_id: str) -> float:
        scores = self._head_to_head.get((learner_id, opponent_id))
        if not scores:
            return 0.5  # Uninformative prior before first match
        return float(math.fsum(scores) / float(len(scores)))

    def pfsp_probabilities(self, learner_id: str) -> dict[str, float]:
        """Compute AlphaStar PFSP mixture probabilities over frozen opponents (Vinyals et al. 2019).

        Mixes 70% hard-opponent kernel `f_hard(p) = (1 - p)^q`, 20% variance-matched curriculum
        `f_var(p) = p * (1 - p)`, and 10% uniform historical anchor floor.
        """
        opps = sorted(
            sid for sid, snap in self._snapshots.items() if sid != learner_id and snap.frozen
        )
        if not opps:
            raise ValueError(f"No frozen opponents registered for learner {learner_id!r}")
        n_opp = len(opps)
        win_rates = [self.win_rate(learner_id, oid) for oid in opps]
        hard_raw = [((1.0 - p) + self.pfsp_eps) ** self.pfsp_power for p in win_rates]
        var_raw = [(p * (1.0 - p)) + self.pfsp_eps for p in win_rates]
        hard_sum = math.fsum(hard_raw)
        var_sum = math.fsum(var_raw)
        unif = 1.0 / float(n_opp)
        mixed = [
            0.70 * (h / hard_sum) + 0.20 * (v / var_sum) + 0.10 * unif
            for h, v in zip(hard_raw, var_raw, strict=True)
        ]
        tot = math.fsum(mixed)
        return {oid: m / tot for oid, m in zip(opps, mixed, strict=True)}

    def sample_pfsp_opponent(self, learner_id: str) -> LeagueAgentSnapshot:
        """Sample a frozen opponent via PFSP using isolated deterministic PCG64 RNG."""
        probs = self.pfsp_probabilities(learner_id)
        opps = list(probs.keys())
        p_arr = np.array([probs[k] for k in opps], dtype=np.float64)
        p_arr /= float(np.sum(p_arr))
        idx = int(self._rng.choice(len(opps), p=p_arr))
        return self._snapshots[opps[idx]]

    def _evaluate_policy_causal(
        self,
        policy_fn: PolicyFn,
        initial_assets: Sequence[MaAssetStatePy],
        initial_account: MaAccountStatePy,
        bar_tape: Sequence[tuple[int, int, int, Sequence[MaBarInputPy]]],
        base_config: MaStepConfigPy,
        *,
        pop_mask: int,
        backend: Literal["cpp", "python", "verify_parity"],
        bridge: V15MultiAgentNativeBridge | None,
    ) -> tuple[float, int, str]:
        assets_init = []
        for a in initial_assets:
            ac = a.clone()
            ac.active_pop_mask = pop_mask & POP_MASK_ALL
            assets_init.append(ac)
        env = MultiAgentMarketEnv(
            assets_init,
            initial_account.clone(),
            base_config=base_config,
            backend=backend,
            bridge=bridge,
        )
        init_nav = initial_account.nav_femto
        if init_nav <= 0:
            raise ValueError("initial_account.nav_femto must be > 0 for league evaluation")

        for step_ts, open_ts, close_ts, raw_bars in bar_tape:
            obs = env.build_causal_observation(
                raw_bars,
                step_ts_ns=step_ts,
                bar_open_ts_ns=open_ts,
                bar_close_ts_ns=close_ts,
            )
            orders = policy_fn(obs)
            if len(orders) != len(raw_bars):
                raise ValueError(f"Policy returned {len(orders)} orders for {len(raw_bars)} assets")
            step_bars = [
                replace(b, agent_order_qty_micro=int(q))
                for b, q in zip(raw_bars, orders, strict=True)
            ]
            env.step(
                step_bars,
                step_ts_ns=step_ts,
                bar_open_ts_ns=open_ts,
                bar_close_ts_ns=close_ts,
            )

        net_ret = float(env.account.nav_femto - init_nav) / float(init_nav)
        return net_ret, env.account.realized_slippage_femto, env.trajectory_sha256_hex()

    def _evaluate_interacting_pair_causal(
        self,
        learner_fn: PolicyFn,
        opponent_fn: PolicyFn,
        initial_assets: Sequence[MaAssetStatePy],
        initial_account: MaAccountStatePy,
        bar_tape: Sequence[tuple[int, int, int, Sequence[MaBarInputPy]]],
        base_config: MaStepConfigPy,
        *,
        pop_mask: int,
        backend: Literal["cpp", "python", "verify_parity"],
        bridge: V15MultiAgentNativeBridge | None,
    ) -> tuple[float, int, str, float, int, str]:
        """Run learner & opponent in ONE conservation-exact shared market (P1-B4-4 & NEW-P1-B4-1).

        At each step `t`:
        1. Both policies observe the reconciled shared counterparty state + their own private
           position/NAV strictly as of `step_ts_ns` (P0-B4-2).
        2. Each policy submits its child order `(q_L, q_O)` simultaneously.
        3. The SINGLE shared market clears aggregate order flow `q_agg = q_L + q_O` ONCE against
           bar participation caps and the 5 counterparty populations.
        4. Cleared shared fills apportion conservation-exactly (`fill_L + fill_O == q_mkt_fill`,
           so counterparties absorb the exact net filled volume — NEVER 160 vs 100!).
        5. Private cash/NAV/positions & shared counterparty states are reconciled FIRST, and ONLY
           the post-reconciliation state carried into `t + 1` is hashed into the trajectory digests!
        """
        init_nav = initial_account.nav_femto
        if init_nav <= 0:
            raise ValueError("initial_account.nav_femto must be > 0 for league evaluation")

        def _clone_assets() -> list[MaAssetStatePy]:
            out_a = []
            for a in initial_assets:
                ac = a.clone()
                ac.active_pop_mask = pop_mask & POP_MASK_ALL
                out_a.append(ac)
            return out_a

        env_mkt = MultiAgentMarketEnv(
            _clone_assets(),
            initial_account.clone(),
            base_config=base_config,
            backend=backend,
            bridge=bridge,
        )
        # Private participant trackers sharing exact reconciled market state
        env_l = MultiAgentMarketEnv(
            _clone_assets(),
            initial_account.clone(),
            base_config=base_config,
            backend="python",
        )
        env_o = MultiAgentMarketEnv(
            _clone_assets(),
            initial_account.clone(),
            base_config=base_config,
            backend="python",
        )
        hasher_l = hashlib.sha256()
        hasher_o = hashlib.sha256()

        for step_ts, open_ts, close_ts, raw_bars in bar_tape:
            # P0-B4-2: Enforce non-overlapping bar monotonicity BEFORE any callback observes NAV!
            if (
                env_mkt.account.has_committed_ts != 0
                and step_ts < env_mkt.account.last_committed_ts_ns
            ):
                raise ValueError(
                    f"Clock violation in shared match: step_ts={step_ts} < "
                    f"last_committed_close_ts={env_mkt.account.last_committed_ts_ns}"
                )
            obs_l = env_l.build_causal_observation(
                raw_bars,
                step_ts_ns=step_ts,
                bar_open_ts_ns=open_ts,
                bar_close_ts_ns=close_ts,
            )
            obs_o = env_o.build_causal_observation(
                raw_bars,
                step_ts_ns=step_ts,
                bar_open_ts_ns=open_ts,
                bar_close_ts_ns=close_ts,
            )
            q_l_seq = learner_fn(obs_l)
            q_o_seq = opponent_fn(obs_o)
            if len(q_l_seq) != len(raw_bars) or len(q_o_seq) != len(raw_bars):
                raise ValueError("Policy order length mismatch against bar_tape")

            # NEW-P1-B4-1: Filter EACH child order by bar tradability & price admissibility BEFORE
            # summing for clearing so forbidden sells can NEVER cancel permitted buys!
            bars_agg: list[MaBarInputPy] = []
            ql_list: list[int] = []
            qo_list: list[int] = []
            for b, ql_raw, qo_raw in zip(raw_bars, q_l_seq, q_o_seq, strict=True):
                ql_in = int(ql_raw)
                qo_in = int(qo_raw)
                halted = (b.bar_tradability_bits & TRAD_BIT_HALTED) != 0 or b.open_px_i64 <= 0
                buy_ok = (not halted) and ((b.bar_tradability_bits & TRAD_BIT_BUY_EXEC) != 0)
                sell_ok = (not halted) and ((b.bar_tradability_bits & TRAD_BIT_SELL_EXEC) != 0)
                ql = 0 if ((ql_in > 0 and not buy_ok) or (ql_in < 0 and not sell_ok)) else ql_in
                qo = 0 if ((qo_in > 0 and not buy_ok) or (qo_in < 0 and not sell_ok)) else qo_in
                ok_a, agg_q = checked_add_i64(ql, qo)
                if not ok_a:
                    raise OverflowError("Interacting match order-flow sum overflowed int64")
                ql_list.append(ql)
                qo_list.append(qo)
                bars_agg.append(replace(b, agent_order_qty_micro=agg_q))

            # Clear aggregate flow ONCE in the single shared market!
            mkt_rec = env_mkt.step(
                bars_agg, step_ts_ns=step_ts, bar_open_ts_ns=open_ts, bar_close_ts_ns=close_ts
            )

            # Conservation-exact fill apportionment & private ledger + shared state reconciliation
            outs_l: list[MaStepOutputPy] = []
            outs_o: list[MaStepOutputPy] = []
            mtm_l = 0
            mtm_o = 0

            for idx, b in enumerate(raw_bars):
                sm = env_mkt.assets[idx]
                mo = mkt_rec.outputs[idx]
                ql = ql_list[idx]
                qo = qo_list[idx]
                fill_px = mo.exec_px_i64 if mo.exec_px_i64 > 0 else b.open_px_i64
                fill_l, fill_o = _apportion_shared_fills(
                    ql,
                    qo,
                    mo.exec_qty_micro,
                    b.bar_tradability_bits,
                    exec_px_valid=(fill_px > 0),
                )
                if fill_l + fill_o != mo.exec_qty_micro:
                    raise RuntimeError(
                        "CONSERVATION_VIOLATION: apportioned fills "
                        f"{fill_l} + {fill_o} != exec_qty_micro {mo.exec_qty_micro}"
                    )
                # P1-B4-New6: Carry valid internal execution price as fallback mark when shared
                # net book stayed flat (no close & no prior mark) so internal crosses NEVER book
                # fictitious +/-100% P&L!
                if b.close_px_i64 > 0:
                    mark_px = b.close_px_i64
                elif sm.last_valid_mark_px_i64 > 0:
                    mark_px = sm.last_valid_mark_px_i64
                elif (fill_l != 0 or fill_o != 0) and fill_px > 0:
                    mark_px = fill_px
                else:
                    mark_px = 0

                for p_env, p_fill, p_outs in (
                    (env_l, fill_l, outs_l),
                    (env_o, fill_o, outs_o),
                ):
                    pa = p_env.assets[idx]
                    p_acc = p_env.account
                    # Copy reconciled shared counterparty state into private observation state
                    pa.mm_inventory_micro = sm.mm_inventory_micro
                    pa.meanrev_inventory_micro = sm.meanrev_inventory_micro
                    pa.rolling_ofi_micro = sm.rolling_ofi_micro
                    pa.ow_impact_q32 = sm.ow_impact_q32
                    pa.anchor_px_i64 = sm.anchor_px_i64
                    pa.peak_px_i64 = sm.peak_px_i64
                    if mark_px > 0:
                        pa.last_valid_mark_px_i64 = mark_px
                    elif sm.last_valid_mark_px_i64 > 0:
                        pa.last_valid_mark_px_i64 = sm.last_valid_mark_px_i64

                    p_out = MaStepOutputPy(
                        exec_qty_micro=p_fill,
                        exec_px_i64=fill_px if p_fill != 0 else 0,
                        mm_spread_ppb=mo.mm_spread_ppb,
                        mm_skew_ppb=mo.mm_skew_ppb,
                        predator_frontrun_ppb=mo.predator_frontrun_ppb,
                        momentum_crowd_ppb=mo.momentum_crowd_ppb,
                        meanrev_shift_ppb=mo.meanrev_shift_ppb,
                        liquidator_cascade_ppb=mo.liquidator_cascade_ppb,
                        ow_impact_ppb=mo.ow_impact_ppb,
                        prng_jitter_ppb=mo.prng_jitter_ppb,
                        predator_detect_q32=mo.predator_detect_q32,
                        exec_reason=mo.exec_reason,
                    )
                    if p_fill != 0:
                        notional = p_fill * fill_px
                        abs_not = abs(notional)
                        ok_f, fee_u = mul_div_u128_ppb(abs_not, b.commission_ppb)
                        if not ok_f or fee_u > I128_MAX:
                            raise OverflowError("Participant fee overflow in shared market")
                        slip_i = p_fill * (fill_px - b.open_px_i64)
                        ok_q, new_q = checked_add_i64(pa.agent_qty_micro, p_fill)
                        ok_c1, new_cash = checked_sub_i128(p_acc.cash_femto, notional)
                        ok_c2, new_cash = checked_sub_i128(new_cash, fee_u)
                        ok_fe, new_fees = checked_add_i128(p_acc.fees_femto, fee_u)
                        ok_to, new_to = checked_add_i128(p_acc.turnover_femto, abs_not)
                        ok_sl, new_sl = checked_add_i128(p_acc.realized_slippage_femto, slip_i)
                        if not (ok_q and ok_c1 and ok_c2 and ok_fe and ok_to and ok_sl):
                            raise OverflowError("Participant ledger overflow in shared market")
                        pa.agent_qty_micro = new_q
                        p_acc.cash_femto = new_cash
                        p_acc.fees_femto = new_fees
                        p_acc.turnover_femto = new_to
                        p_acc.realized_slippage_femto = new_sl
                        p_out.fee_femto = fee_u
                        p_out.notional_femto = notional
                        p_out.slippage_femto = slip_i
                        cur_sign = 1 if p_fill > 0 else -1
                        if cur_sign == pa.last_order_sign:
                            pa.same_dir_streak = (
                                1_000_000
                                if pa.same_dir_streak >= 1_000_000
                                else pa.same_dir_streak + 1
                            )
                        else:
                            pa.same_dir_streak = 1
                        pa.last_order_sign = cur_sign
                        pa.last_agent_order_micro = p_fill
                    else:
                        pa.same_dir_streak = 0
                        pa.last_order_sign = 0
                        pa.last_agent_order_micro = 0
                    p_outs.append(p_out)

                mark_l = mark_px if mark_px > 0 else env_l.assets[idx].last_valid_mark_px_i64
                mark_o = mark_px if mark_px > 0 else env_o.assets[idx].last_valid_mark_px_i64
                if env_l.assets[idx].agent_qty_micro != 0 and mark_l <= 0:
                    raise ValueError(
                        "MISSING_VALID_MARK_PRICE: non-zero learner private position lacks "
                        "positive mark price"
                    )
                if env_o.assets[idx].agent_qty_micro != 0 and mark_o <= 0:
                    raise ValueError(
                        "MISSING_VALID_MARK_PRICE: non-zero opponent private position lacks "
                        "positive mark price"
                    )
                mtm_l += env_l.assets[idx].agent_qty_micro * mark_l
                mtm_o += env_o.assets[idx].agent_qty_micro * mark_o

            for p_env, p_mtm, p_outs, p_hasher in (
                (env_l, mtm_l, outs_l, hasher_l),
                (env_o, mtm_o, outs_o, hasher_o),
            ):
                p_acc = p_env.account
                ok_nv, new_nav = checked_add_i128(p_acc.cash_femto, p_mtm)
                if not ok_nv:
                    raise OverflowError("Participant NAV overflow in shared market")
                p_acc.nav_femto = new_nav
                if new_nav > p_acc.peak_nav_femto:
                    p_acc.peak_nav_femto = new_nav
                # P0-B4-2: Stamp close-marked participant NAV strictly at close_ts (NEVER step_ts!)
                p_acc.last_committed_ts_ns = env_mkt.account.last_committed_ts_ns
                p_acc.has_committed_ts = 1
                p_acc.next_step_idx = env_mkt.step_idx
                p_env.step_idx = env_mkt.step_idx
                # NEW-P1-B4-1: Hash ONLY AFTER full reconciliation of shared & private state!
                step_dig = sha256_ma_state_digest_py(p_env.assets, p_acc, p_outs)
                p_hasher.update(step_dig)

        l_ret = float(env_l.account.nav_femto - init_nav) / float(init_nav)
        o_ret = float(env_o.account.nav_femto - init_nav) / float(init_nav)
        return (
            l_ret,
            env_l.account.realized_slippage_femto,
            hasher_l.hexdigest(),
            o_ret,
            env_o.account.realized_slippage_femto,
            hasher_o.hexdigest(),
        )

    def _record_elo_match(
        self,
        *,
        learner_id: str,
        opponent_id: str,
        pop_mask: int,
        l_ret: float,
        o_ret: float,
        l_slip: int,
        o_slip: int,
        l_sha: str,
        o_sha: str,
        evaluation_mode: str,
    ) -> LeagueMatchReceipt:
        diff = l_ret - o_ret
        if abs(diff) <= self.draw_tol_return:
            score = 0.5
        elif diff > 0.0:
            score = 1.0
        else:
            score = 0.0

        elo_l_before = self._elo[learner_id]
        elo_o_before = self._elo[opponent_id]
        exp_l = 1.0 / (1.0 + 10.0 ** ((elo_o_before - elo_l_before) / 400.0))
        delta = self.k_factor * (score - exp_l)
        elo_l_after = elo_l_before + delta
        elo_o_after = elo_o_before - delta

        self._elo[learner_id] = elo_l_after
        self._elo[opponent_id] = elo_o_after
        self._head_to_head.setdefault((learner_id, opponent_id), []).append(score)
        self._head_to_head.setdefault((opponent_id, learner_id), []).append(1.0 - score)

        receipt = LeagueMatchReceipt(
            match_id=len(self.match_history),
            learner_id=learner_id,
            opponent_id=opponent_id,
            pop_mask=pop_mask,
            learner_net_return=l_ret,
            opponent_net_return=o_ret,
            learner_slippage_femto=l_slip,
            opponent_slippage_femto=o_slip,
            outcome_score=score,
            learner_elo_before=elo_l_before,
            learner_elo_after=elo_l_after,
            opponent_elo_before=elo_o_before,
            opponent_elo_after=elo_o_after,
            learner_traj_sha256=l_sha,
            opponent_traj_sha256=o_sha,
            evaluation_mode=evaluation_mode,
        )
        self.match_history.append(receipt)
        return receipt

    def run_causal_match(
        self,
        learner_id: str,
        opponent_id: str,
        *,
        initial_assets: Sequence[MaAssetStatePy],
        initial_account: MaAccountStatePy,
        bar_tape: Sequence[tuple[int, int, int, Sequence[MaBarInputPy]]],
        base_config: MaStepConfigPy | None = None,
        pop_mask: int = POP_MASK_ALL,
        backend: Literal["cpp", "python", "verify_parity"] = "cpp",
        bridge: V15MultiAgentNativeBridge | None = None,
    ) -> LeagueMatchReceipt:
        """Run a genuine interacting shared-market self-play match and update Elo/PFSP stats."""
        if learner_id not in self._snapshots or opponent_id not in self._snapshots:
            raise KeyError("Both learner_id and opponent_id must be registered in league")
        if learner_id == opponent_id:
            raise ValueError("Cannot match an agent against itself")
        learner = self._snapshots[learner_id]
        opponent = self._snapshots[opponent_id]
        learner_fn = self._resolve_verified_policy(learner)
        opponent_fn = self._resolve_verified_policy(opponent)
        cfg = replace(base_config) if base_config is not None else MaStepConfigPy()

        l_ret, l_slip, l_sha, o_ret, o_slip, o_sha = self._evaluate_interacting_pair_causal(
            learner_fn,
            opponent_fn,
            initial_assets,
            initial_account,
            bar_tape,
            cfg,
            pop_mask=pop_mask,
            backend=backend,
            bridge=bridge,
        )
        return self._record_elo_match(
            learner_id=learner_id,
            opponent_id=opponent_id,
            pop_mask=pop_mask,
            l_ret=l_ret,
            o_ret=o_ret,
            l_slip=l_slip,
            o_slip=o_slip,
            l_sha=l_sha,
            o_sha=o_sha,
            evaluation_mode="interacting_shared_market",
        )

    def run_independent_tape_benchmark(
        self,
        learner_id: str,
        opponent_id: str,
        *,
        initial_assets: Sequence[MaAssetStatePy],
        initial_account: MaAccountStatePy,
        bar_tape: Sequence[tuple[int, int, int, Sequence[MaBarInputPy]]],
        base_config: MaStepConfigPy | None = None,
        pop_mask: int = POP_MASK_ALL,
        backend: Literal["cpp", "python", "verify_parity"] = "cpp",
        bridge: V15MultiAgentNativeBridge | None = None,
    ) -> LeagueMatchReceipt:
        """Run non-interacting matched-tape benchmark WITHOUT mutating league Elo or PFSP!"""
        if learner_id not in self._snapshots or opponent_id not in self._snapshots:
            raise KeyError("Both learner_id and opponent_id must be registered in league")
        if learner_id == opponent_id:
            raise ValueError("Cannot match an agent against itself")
        learner = self._snapshots[learner_id]
        opponent = self._snapshots[opponent_id]
        learner_fn = self._resolve_verified_policy(learner)
        opponent_fn = self._resolve_verified_policy(opponent)
        cfg = replace(base_config) if base_config is not None else MaStepConfigPy()

        l_ret, l_slip, l_sha = self._evaluate_policy_causal(
            learner_fn,
            initial_assets,
            initial_account,
            bar_tape,
            cfg,
            pop_mask=pop_mask,
            backend=backend,
            bridge=bridge,
        )
        o_ret, o_slip, o_sha = self._evaluate_policy_causal(
            opponent_fn,
            initial_assets,
            initial_account,
            bar_tape,
            cfg,
            pop_mask=pop_mask,
            backend=backend,
            bridge=bridge,
        )
        diff = l_ret - o_ret
        if abs(diff) <= self.draw_tol_return:
            score = 0.5
        elif diff > 0.0:
            score = 1.0
        else:
            score = 0.0
        # NEW-P1-B4-6: Do NOT mutate self._elo, self._head_to_head, or self.match_history!
        elo_l = self._elo[learner_id]
        elo_o = self._elo[opponent_id]
        self._benchmark_head_to_head.setdefault((learner_id, opponent_id), []).append(score)
        self._benchmark_head_to_head.setdefault((opponent_id, learner_id), []).append(1.0 - score)
        receipt = LeagueMatchReceipt(
            match_id=len(self.benchmark_history),
            learner_id=learner_id,
            opponent_id=opponent_id,
            pop_mask=pop_mask,
            learner_net_return=l_ret,
            opponent_net_return=o_ret,
            learner_slippage_femto=l_slip,
            opponent_slippage_femto=o_slip,
            outcome_score=score,
            learner_elo_before=elo_l,
            learner_elo_after=elo_l,
            opponent_elo_before=elo_o,
            opponent_elo_after=elo_o,
            learner_traj_sha256=l_sha,
            opponent_traj_sha256=o_sha,
            evaluation_mode="independent_tape_benchmark",
        )
        self.benchmark_history.append(receipt)
        return receipt


def compute_jpc_metric(payoff_matrix: np.ndarray, *, eps: float = 1e-12) -> float:
    """Joint-Policy Correlation (Lanctot et al., arXiv:1711.00832): `(D_bar - O_bar) / |D_bar|`.

    Measures overfitting to narrow training co-players (`JPC ~ 0` => strong cross-play
    generalization; high positive `JPC` => policy collapses against unseen counterparties).
    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    mat = np.asarray(payoff_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"payoff_matrix must be square [K, K] with K >= 2, got {mat.shape}")
    if not np.isfinite(mat).all():
        raise ValueError("payoff_matrix contains non-finite values")
    k = mat.shape[0]
    diag_vals = np.diag(mat)
    off_mask = ~np.eye(k, dtype=bool)
    d_bar = float(math.fsum(diag_vals.tolist()) / float(k))
    off_vals = mat[off_mask]
    o_bar = float(math.fsum(off_vals.tolist()) / float(off_vals.size))
    denom = max(abs(d_bar), float(eps))
    return (d_bar - o_bar) / denom


_PURE_IEEE_FLOAT_DTYPES: tuple[torch.dtype, torch.dtype] = (torch.float32, torch.float64)


def _iter_fp32_precision_nodes_ma() -> list[tuple[str, Any]]:
    """Enumerate all 9 PyTorch 2.14+ fp32_precision backend nodes without `hasattr(ContextProp)`."""
    nodes: list[tuple[str, Any]] = []
    backends = getattr(torch, "backends", None)
    if backends is None:
        return nodes
    nodes.append(("backends", backends))
    cuda_be = getattr(backends, "cuda", None)
    if cuda_be is not None:
        nodes.append(("cuda.matmul", getattr(cuda_be, "matmul", None)))
    cudnn_be = getattr(backends, "cudnn", None)
    if cudnn_be is not None:
        nodes.append(("cudnn", cudnn_be))
        nodes.append(("cudnn.conv", getattr(cudnn_be, "conv", None)))
        nodes.append(("cudnn.rnn", getattr(cudnn_be, "rnn", None)))
    mkldnn_be = getattr(backends, "mkldnn", None)
    if mkldnn_be is not None:
        nodes.append(("mkldnn", mkldnn_be))
        nodes.append(("mkldnn.matmul", getattr(mkldnn_be, "matmul", None)))
        nodes.append(("mkldnn.conv", getattr(mkldnn_be, "conv", None)))
        nodes.append(("mkldnn.rnn", getattr(mkldnn_be, "rnn", None)))
    return [(lbl, node) for lbl, node in nodes if node is not None]


def enforce_strict_ieee_fp32_ma() -> dict[str, str]:
    """Explicit opt-in `#1934` setter locking all 9 PyTorch `fp32_precision` knobs to `'ieee'`."""
    applied: dict[str, str] = {}
    for lbl, node in _iter_fp32_precision_nodes_ma():
        try:
            if getattr(node, "fp32_precision", None) is not None:
                node.fp32_precision = "ieee"
                applied[lbl] = str(node.fp32_precision)
        except (AttributeError, RuntimeError):
            pass
    set_mp = getattr(torch, "set_float32_matmul_precision", None)
    if callable(set_mp):
        try:
            set_mp("highest")
        except RuntimeError:
            pass
    if torch.get_default_dtype() not in _PURE_IEEE_FLOAT_DTYPES:
        torch.set_default_dtype(torch.float32)
    return applied


def _assert_strict_ieee_fp32_runtime_ma(
    caller: str,
    *,
    tensors: Sequence[torch.Tensor | None] = (),
    module: nn.Module | None = None,
    require_all_ieee: bool = False,
) -> None:
    """Side-effect-free `#1934` runtime guard rejecting autocast(bf16/fp16) & TF32/BF16 knobs."""
    ac_fn = getattr(torch, "is_autocast_enabled", None)
    check_devs: list[str] = ["cpu", "cuda"]
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type not in check_devs:
            check_devs.append(t.device.type)
    if module is not None:
        for p in module.parameters():
            if p.device.type not in check_devs:
                check_devs.append(p.device.type)
    if callable(ac_fn):
        for dev in check_devs:
            try:
                if bool(ac_fn(dev)):
                    raise RuntimeError(
                        f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                        "[STRICT_FP32_POLICY_VIOLATION]: "
                        f"active torch.amp.autocast({dev!r}) is forbidden"
                    )
            except TypeError:
                if bool(ac_fn()):
                    raise RuntimeError(
                        f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                        "[STRICT_FP32_POLICY_VIOLATION]: active torch.amp.autocast is forbidden"
                    ) from None

    allowed_vals = ("ieee",) if require_all_ieee else ("ieee", "none")
    knob_vals: dict[str, str] = {}
    node_map: dict[str, Any] = {}
    for lbl, node in _iter_fp32_precision_nodes_ma():
        node_map[lbl] = node
        try:
            prec = getattr(node, "fp32_precision", None)
        except RuntimeError as exc:
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                f"[STRICT_FP32_POLICY_VIOLATION]: {lbl}.fp32_precision mixed-API error: {exc}"
            ) from exc
        if prec is not None:
            pl = str(prec).lower()
            knob_vals[lbl] = pl
            if pl not in allowed_vals:
                raise RuntimeError(
                    f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                    f"[STRICT_FP32_POLICY_VIOLATION]: {lbl}.fp32_precision={prec!r} is forbidden"
                )

    try:
        mp_fn = getattr(torch, "get_float32_matmul_precision", None)
        if callable(mp_fn):
            mp_val = mp_fn()
            if mp_val != "highest":
                raise RuntimeError(
                    f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                    "[STRICT_FP32_POLICY_VIOLATION]: "
                    f"float32_matmul_precision={mp_val!r} must be 'highest'"
                )
        matmul_be = node_map.get("cuda.matmul")
        if (
            matmul_be is not None
            and knob_vals.get("cuda.matmul") != "ieee"
            and bool(getattr(matmul_be, "allow_tf32", False))
        ):
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                "[STRICT_FP32_POLICY_VIOLATION]: cuda.matmul.allow_tf32=True is forbidden"
            )
        cudnn_be = node_map.get("cudnn")
        cudnn_new_ieee = (
            knob_vals.get("cudnn.conv") == "ieee" and knob_vals.get("cudnn.rnn") == "ieee"
        )
        if (
            cudnn_be is not None
            and not cudnn_new_ieee
            and bool(getattr(cudnn_be, "allow_tf32", False))
        ):
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                "[STRICT_FP32_POLICY_VIOLATION]: cudnn.allow_tf32=True is forbidden"
            )
        mkldnn_be = node_map.get("mkldnn")
        mkldnn_new_ieee = (
            knob_vals.get("mkldnn.matmul") == "ieee"
            and knob_vals.get("mkldnn.conv") == "ieee"
            and knob_vals.get("mkldnn.rnn") == "ieee"
        )
        if (
            mkldnn_be is not None
            and not mkldnn_new_ieee
            and bool(getattr(mkldnn_be, "allow_tf32", False))
        ):
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                "[STRICT_FP32_POLICY_VIOLATION]: mkldnn.allow_tf32=True is forbidden"
            )
    except RuntimeError as exc:
        if "STRICT_FP32_POLICY_VIOLATION" in str(exc):
            raise
        raise RuntimeError(
            f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
            f"[STRICT_FP32_POLICY_VIOLATION]: legacy/new precision API mismatch: {exc}"
        ) from exc

    default_dt = torch.get_default_dtype()
    if default_dt not in _PURE_IEEE_FLOAT_DTYPES:
        raise RuntimeError(
            f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
            f"[STRICT_FP32_POLICY_VIOLATION]: default dtype={default_dt} must be float32 or float64"
        )

    for idx, t in enumerate(tensors):
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            _assert_pure_fp32_or_fp64(t, f"tensor[{idx}]")


class _StrictFP32BackwardGuardFn(torch.autograd.Function):
    """Identity forward (0.0 ULP); enforces `#1934` strict IEEE FP32/FP64 during `.backward()`."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, caller: str) -> torch.Tensor:
        ctx.caller = caller
        return x

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        _assert_strict_ieee_fp32_runtime_ma(
            f"{ctx.caller}.backward",
            tensors=(grad_out,) if isinstance(grad_out, torch.Tensor) else (),
        )
        return grad_out, None


def _attach_strict_fp32_bwd_guard(x: torch.Tensor, caller: str) -> torch.Tensor:
    if isinstance(x, torch.Tensor) and x.is_floating_point() and x.requires_grad:
        guarded = _StrictFP32BackwardGuardFn.apply(x, caller)
        if not isinstance(guarded, torch.Tensor):
            raise RuntimeError(f"{caller} backward guard returned unexpected type")
        return guarded
    return x


def _assert_pure_fp32_or_fp64(tensor: torch.Tensor, name: str) -> None:
    """Enforce #1934 strict IEEE-754 FP32/FP64 policy on floating-point tensors."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in _PURE_IEEE_FLOAT_DTYPES:
        raise TypeError(
            f"PURE_IEEE_FP32_FP64_REQUIRED: {name} must have floating-point dtype torch.float32 or "
            f"torch.float64, got {tensor.dtype}"
        )


def dual_cvar_regret_weights(
    window_losses: torch.Tensor,
    *,
    alpha: float = 0.25,
    beta: float = 0.5,
) -> torch.Tensor:
    """Entropy-regularized dual CVaR-of-regret minibatch weights (Mandi et al., arXiv:2611.19575).

    Exact $O(B \\log B)$ capped-prefix log-space solver for:
      `max_{q in Delta_B, q <= 1/(alpha*B)} <q, ell> - beta * KL(q || Unif_B)`.
    Guarantees BOTH `sum(q) == 1.0` AND `0 <= q_b <= 1/(alpha*B)` even at extreme `beta -> 0+`!
    """
    _assert_pure_fp32_or_fp64(window_losses, "window_losses")
    if not (0.0 < alpha <= 1.0) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite and in (0, 1], got {alpha}")
    if beta <= 0.0 or not math.isfinite(beta):
        raise ValueError(f"beta must be finite and > 0, got {beta}")
    ell = window_losses.detach().to(dtype=torch.float64).reshape(-1)
    if not torch.isfinite(ell).all():
        raise ValueError("window_losses must contain only finite values")
    b = int(ell.numel())
    if b == 0:
        raise ValueError("window_losses must be non-empty")
    if b == 1 or alpha >= 1.0:
        return torch.full((b,), 1.0 / float(b), device=window_losses.device, dtype=torch.float64)

    cap = min(1.0, 1.0 / (float(alpha) * float(b)))
    order = torch.argsort(ell, descending=True, stable=True)
    ell_s = ell.index_select(0, order)

    # Group equal values so exact ties always receive identical weights!
    vals = ell_s.tolist()
    groups: list[tuple[int, int]] = []
    idx = 0
    while idx < b:
        j = idx + 1
        while j < b and vals[j] == vals[idx]:
            j += 1
        groups.append((idx, j))
        idx = j

    # P1-B4-New2 & NEW-P2-B4-1: Overflow- & underflow-safe scaled loss differences in $O(B)$!
    beta_f = float(beta)
    log_beta = math.log(beta_f)

    def _safe_scaled_neg_diff(lo_val: float, hi_val: float) -> float:
        """Compute `(lo_val - hi_val) / beta <= 0.0` subtract-first with overflow scaling."""
        if lo_val == hi_val:
            return 0.0
        diff = hi_val - lo_val  # Exact when finite (fixes common-offset loss cancellation!)
        if math.isfinite(diff):
            if beta_f >= 1.0:
                return -(diff / beta_f)
            log_ratio = math.log(diff) - log_beta
            if log_ratio > 700.0:
                return -1000.0
            return -math.exp(log_ratio)
        # Overflowing difference (e.g. hi_val=+1e308, lo_val=-1e308): halve before subtracting!
        half_diff = 0.5 * hi_val - 0.5 * lo_val
        if beta_f >= 1.0:
            return -(half_diff / (0.5 * beta_f))
        log_ratio = math.log(half_diff) + math.log(2.0) - log_beta
        if log_ratio > 700.0:
            return -1000.0
        return -math.exp(log_ratio)

    suffix_lse = [0.0] * b
    for k_i in range(b - 2, -1, -1):
        delta = _safe_scaled_neg_diff(vals[k_i + 1], vals[k_i])  # <= 0.0
        shifted_tail = delta + suffix_lse[k_i + 1]
        if shifted_tail <= -745.0:
            suffix_lse[k_i] = 0.0
        elif shifted_tail <= 0.0:
            suffix_lse[k_i] = math.log1p(math.exp(shifted_tail))
        else:
            suffix_lse[k_i] = shifted_tail + math.log1p(math.exp(-shifted_tail))

    q_sorted = torch.zeros(b, device=window_losses.device, dtype=torch.float64)
    k_capped = 0
    for g_idx, (g_start, g_end) in enumerate(groups):
        rem_mass = 1.0 - float(k_capped) * cap
        if rem_mass <= 0.0:
            break
        # Head probability p_free[0] == exp(-suffix_lse[k_capped]) in O(1)!
        max_free = rem_mass * math.exp(-suffix_lse[k_capped])
        if max_free <= cap + 1e-15:
            head_v = vals[k_capped]
            scaled_list = [
                max(-1000.0, _safe_scaled_neg_diff(vals[j], head_v)) for j in range(k_capped, b)
            ]
            scaled = torch.tensor(scaled_list, device=window_losses.device, dtype=torch.float64)
            q_free = rem_mass * torch.exp(scaled - suffix_lse[k_capped])
            q_sorted[k_capped:] = torch.clamp(q_free, max=cap)
            break
        # This top tie-group exceeds cap; cap the entire tie-group if capacity allows!
        g_size = g_end - g_start
        if (k_capped + g_size) * cap < 1.0 - 1e-15:
            q_sorted[g_start:g_end] = cap
            k_capped = g_end
            if g_idx == len(groups) - 1:
                break
        else:
            # Remaining mass splits equally across this tie group (each <= cap!)
            q_sorted[g_start:g_end] = rem_mass / float(g_size)
            break

    q_out = torch.empty_like(q_sorted)
    q_out.scatter_(0, order, q_sorted)
    return q_out


# ---------------------------------------------------------------------------
# Differentiable Decision-Focused Learning (DFL) KKT Portfolio Layer (PyTorch)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DFLOutput:
    """End-to-end differentiable KKT portfolio allocation and DFL loss components."""

    weights: torch.Tensor  # [B, T, N]
    trades: torch.Tensor  # [B, T, N]
    net_returns: torch.Tensor  # [B, T]
    net_sharpe: torch.Tensor  # [B]
    smooth_cvar: torch.Tensor  # [B]
    mean_turnover: torch.Tensor  # [B]
    total_loss: torch.Tensor  # scalar
    max_neutrality_residual: float
    max_box_residual: float
    max_gross_residual: float
    ow_lagged_cost: torch.Tensor | None = None  # [B, T] separately observable u_t^T I_pre(t)


class _EnvelopeSmoothCVaRFn(torch.autograd.Function):
    """Exact overflow/underflow-free Envelope-Theorem smooth CVaR (P1-B4-8, CE-B4-2, CE-B4-3)."""

    @staticmethod
    def _binary_entropy_over_p(p_f: float) -> float:
        """Exact `(-p*log(p) - (1-p)*log(1-p)) / p` without cancellation or subnormal underflow."""
        if p_f < 1e-8:
            # -log1p(-p)/p = 1 + p/2 + p^2/3 + p^3/4
            one_minus_over_p_term = (1.0 - p_f) * (
                1.0 + p_f * (0.5 + p_f * ((1.0 / 3.0) + 0.25 * p_f))
            )
            return -math.log(p_f) + one_minus_over_p_term
        return -math.log(p_f) - ((1.0 - p_f) / p_f) * math.log1p(-p_f)

    @staticmethod
    def _safe_scaled_diff(a: torch.Tensor, b: torch.Tensor, tau_f: float) -> torch.Tensor:
        """Compute `(a - b) / tau_f` without halving subnormal `tau_f` or overflowing `a - b`."""
        if tau_f >= 1e-300:
            return (0.5 * a - 0.5 * b) / (0.5 * tau_f)
        d_raw = a - b
        d_half = 0.5 * a - 0.5 * b
        d_div = d_raw / tau_f
        sat = torch.sign(torch.where(torch.isfinite(d_raw), d_raw, d_half)) * 1e300
        return torch.where(torch.isfinite(d_div), d_div, sat)

    @staticmethod
    def forward(ctx: Any, ell: torch.Tensor, p_tail: float, tau: float) -> torch.Tensor:
        p_f = float(p_tail)
        tau_f = float(tau)
        log_tau = math.log(tau_f)
        log_p = math.log(p_f)
        h_over_p = _EnvelopeSmoothCVaRFn._binary_entropy_over_p(p_f)
        t_len = int(ell.shape[-1])
        ell_det = ell.detach()

        def _const_row_cvar(c_val: torch.Tensor) -> torch.Tensor:
            """Exact `c + tau * H_binary(p) / p` without intermediate overflow."""
            s_c = torch.maximum(c_val.abs(), torch.full_like(c_val, tau_f)).clamp(min=1.0)
            scaled_val = (c_val / s_c + (tau_f / s_c) * h_over_p) * s_c
            need_s = (c_val.abs() > 1e150) | (tau_f > 1e150)
            return torch.where(need_s, scaled_val, c_val + tau_f * h_over_p)

        if t_len == 1:
            cvar = _const_row_cvar(ell_det.squeeze(-1))
            grad_w = torch.ones_like(ell_det)
            ctx.save_for_backward(grad_w)
            return cvar

        # Exact no-epsilon rational rank calculation (eliminates 1e-12 rank merge!)
        p_rat = Fraction(p_f)
        q_rat = (Fraction(1) - p_rat) * t_len
        is_exact_int_split = (q_rat.denominator == 1) and (1 <= q_rat.numerator <= t_len - 1)
        if is_exact_int_split:
            r_int = q_rat.numerator
            k_lo = r_int - 1
            k_hi = r_int
        else:
            r_floor = q_rat.numerator // q_rat.denominator
            k_lo = min(t_len - 1, max(0, r_floor))
            k_hi = k_lo

        # Exact positive margin gaps Delta_lo, Delta_hi computed in Fraction -> exact pad_u!
        delta_lo_rat = Fraction(t_len - k_lo, t_len) - p_rat
        delta_hi_rat = p_rat - Fraction(t_len - 1 - k_hi, t_len)
        min_gap_rat = delta_lo_rat if delta_lo_rat <= delta_hi_rat else delta_hi_rat
        gap_log = abs(math.log(min_gap_rat.numerator) - math.log(min_gap_rat.denominator))
        pad_u = gap_log + math.log(float(max(t_len, 2))) + 45.0
        pad_val = pad_u * tau_f
        log_t = math.log(float(t_len))

        def _logsigmoid_exact(z: torch.Tensor) -> torch.Tensor:
            """Asymptotically exact logsigmoid(z) without underflow down to z = -1e300."""
            z_mid = z.clamp(min=-40.0, max=40.0)
            return torch.where(
                z < -40.0,
                z,
                torch.where(
                    z > 40.0, -torch.exp(-z.clamp(min=40.0, max=740.0)), F.logsigmoid(z_mid)
                ),
            )

        def _log_g_of_z(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ls = _logsigmoid_exact(z)
            return torch.logsumexp(ls, dim=-1, keepdim=True) - log_t, ls

        # P1-2 (Pass 6B): For `p_tail > 0.5`, switch to the exact complementary log-space
        # equation `log(mean(sigmoid(-z))) == log(1 - p_tail)` so `log(T)` NEVER quantizes
        # `logsigmoid(z) ~ -q`, and evaluate CVaR via `m_t = l_t + tau*sp(-z_t)`!
        use_complement = p_f > 0.5
        q_f = 1.0 - p_f
        log_q = math.log1p(-p_f)

        ell_sorted = torch.sort(ell_det, dim=-1).values
        is_const_row = ell_sorted[..., :1] == ell_sorted[..., -1:]
        atom_l = ell_sorted[..., k_lo : k_lo + 1]
        atom_r = ell_sorted[..., k_hi : k_hi + 1]

        # CE-B4-3 (#1772/#1776), P1-B6-5, & P1-B4-8: Strict < / > wide-gap plateau classifier
        # evaluated in exact log-space (zero underflow at 2^-1074 & zero ULP loss at 1-2^-53).
        if is_exact_int_split:
            raw_gap = atom_r - atom_l
            half_gap = 0.5 * atom_r - 0.5 * atom_l
            wide_gap = torch.where(
                torch.isfinite(raw_gap),
                raw_gap > (2.0 * pad_val),
                half_gap > pad_val,
            )
            z_edge_l = _EnvelopeSmoothCVaRFn._safe_scaled_diff(ell_det, atom_l, tau_f) - pad_u
            z_edge_r = _EnvelopeSmoothCVaRFn._safe_scaled_diff(ell_det, atom_r, tau_f) + pad_u
            if use_complement:
                log_h_edge_l, _ = _log_g_of_z(-z_edge_l)
                log_h_edge_r, _ = _log_g_of_z(-z_edge_r)
                near_left = wide_gap & (log_h_edge_l > log_q)
                near_right = wide_gap & (log_h_edge_r < log_q)
            else:
                log_g_edge_l, _ = _log_g_of_z(z_edge_l)
                log_g_edge_r, _ = _log_g_of_z(z_edge_r)
                near_left = wide_gap & (log_g_edge_l < log_p)
                near_right = wide_gap & (log_g_edge_r > log_p)
            on_plateau = wide_gap & (~near_left) & (~near_right)
            anchor = torch.where(near_left, atom_l, atom_r)
        else:
            wide_gap = torch.zeros_like(atom_l, dtype=torch.bool)
            near_left = wide_gap
            near_right = wide_gap
            on_plateau = wide_gap
            anchor = atom_r

        ell_c = ell_det - anchor
        ell_u = _EnvelopeSmoothCVaRFn._safe_scaled_diff(ell_det, anchor, tau_f)

        # Build dimensionless u = (zeta - anchor) / tau bracket around the chosen anchor
        if is_exact_int_split:
            lo_normal = _EnvelopeSmoothCVaRFn._safe_scaled_diff(atom_l, anchor, tau_f) - pad_u
            hi_normal = _EnvelopeSmoothCVaRFn._safe_scaled_diff(atom_r, anchor, tau_f) + pad_u
            u_plat = torch.full_like(anchor, -pad_u)
            lo_u = torch.where(
                on_plateau,
                u_plat,
                torch.where(
                    near_left,
                    torch.zeros_like(anchor),
                    torch.where(near_right, torch.full_like(anchor, -pad_u), lo_normal),
                ),
            )
            hi_u = torch.where(
                on_plateau,
                u_plat,
                torch.where(
                    near_left,
                    torch.full_like(anchor, pad_u),
                    torch.where(near_right, torch.zeros_like(anchor), hi_normal),
                ),
            )
        else:
            lo_u = torch.full_like(anchor, -pad_u)
            hi_u = torch.full_like(anchor, pad_u)

        # P1-B4-8 / P1-2 (Pass 6B) / Phase-2A Zero-Sync rtsafe:
        # Safeguarded log-space bracket + quadratic Newton iterate (`0` host-device syncs!).
        # Maintaining `u_cur` directly avoids one-sided bracket stalling and converges to
        # <= 4.4e-16 residual with ONE `_log_g_of_z` call/iter and ZERO `.item()`/`bool()` syncs:
        # - p <= 0.5: decreasing `log_g(u) == log_p` (exact down to subnormal `p = 2^-1074`)
        # - p >  0.5: increasing `log_h(u) == log_q` (exact up to `p = 1 - 2^-53`)
        u_cur = 0.5 * lo_u + 0.5 * hi_u
        prev_abs_diff = torch.full_like(lo_u, float("inf"))
        log_target_scale = 1.0 + abs(log_q if use_complement else log_p)
        for _ in range(36):
            z_cur = ell_u - u_cur
            if use_complement:
                log_h_cur, ls_neg_cur = _log_g_of_z(-z_cur)
                diff = log_h_cur - log_q
                eq_p = log_h_cur == log_q
                # log_h is strictly increasing in u: diff < 0 => root > u_cur; diff > 0 => < u_cur
                lo_u = torch.where(eq_p, u_cur, torch.where(diff < 0.0, u_cur, lo_u))
                hi_u = torch.where(eq_p, u_cur, torch.where(diff > 0.0, u_cur, hi_u))
                w_sm = torch.softmax(ls_neg_cur, dim=-1)
                sig_pos = torch.sigmoid(z_cur.clamp(min=-700.0, max=700.0))
                df = (w_sm * sig_pos).sum(dim=-1, keepdim=True)
                valid_df = df > 1e-300
                safe_df = torch.where(valid_df, df, torch.ones_like(df))
            else:
                log_g_cur, ls_cur = _log_g_of_z(z_cur)
                diff = log_g_cur - log_p
                eq_p = log_g_cur == log_p
                lo_u = torch.where(eq_p, u_cur, torch.where(diff > 0.0, u_cur, lo_u))
                hi_u = torch.where(eq_p, u_cur, torch.where(diff < 0.0, u_cur, hi_u))
                w_sm = torch.softmax(ls_cur, dim=-1)
                sig_neg = torch.sigmoid(-z_cur.clamp(min=-700.0, max=700.0))
                df = -(w_sm * sig_neg).sum(dim=-1, keepdim=True)
                valid_df = df < -1e-300
                safe_df = torch.where(valid_df, df, torch.full_like(df, -1.0))

            mid_u = 0.5 * lo_u + 0.5 * hi_u
            abs_diff = diff.abs()
            tol_u = 1e-14 * (1.0 + lo_u.abs() + hi_u.abs())
            converged = (
                eq_p
                | (abs_diff <= 1e-14 * log_target_scale)
                | ((hi_u - lo_u) <= tol_u)
                | (mid_u == lo_u)
                | (mid_u == hi_u)
            )
            newton_u = torch.where(valid_df, u_cur - diff / safe_df, mid_u)
            in_bounds = valid_df & (newton_u > lo_u) & (newton_u < hi_u)
            making_progress = (abs_diff < 0.5 * prev_abs_diff) | converged
            use_newton = in_bounds & making_progress
            u_cur = torch.where(use_newton, newton_u, torch.where(converged, u_cur, mid_u))
            prev_abs_diff = torch.where(
                use_newton, abs_diff, torch.full_like(abs_diff, float("inf"))
            )

        u_star = torch.clamp(u_cur, min=lo_u, max=hi_u)
        zeta_c = u_star * tau_f
        z_star = ell_u - u_star
        safe_z_mid = z_star.clamp(min=-40.0, max=40.0)

        if use_complement:
            # P1-2 (Pass 6B): Exact cancellation-free complementary objective for `p_tail > 0.5`:
            #   m_t = l_t + tau*sp(-z_t) [z_t >= 0]  ==  zeta + tau*sp(z_t) [z_t < 0]
            #   CVaR = (mean(m_t) - (1 - p) * zeta) / p
            # Zero -36.74 + 36.74 cancellation as p -> 1- AND zero (-1e308)+(+1e308) cancellation!
            log_sp_neg = torch.where(
                z_star > 40.0,
                -z_star,
                torch.log(F.softplus(-safe_z_mid, threshold=40.0)),
            )
            log_sp_pos = torch.where(
                z_star < -40.0,
                z_star,
                torch.log(F.softplus(safe_z_mid, threshold=40.0)),
            )
            ge0_mask = z_star >= 0.0
            # P1-2 (Pass 7B): Mask by `ge0_mask` so extreme negative non-tail outliers (-1e308)
            # NEVER enter `s_all` / `need_scale` and underflow genuine small tail losses to 0.0!
            ge0_abs_max = torch.where(ge0_mask, ell_det.abs(), torch.zeros_like(ell_det)).amax(
                dim=-1, keepdim=True
            )
            s_all = torch.maximum(
                torch.maximum(ge0_abs_max, anchor.abs()),
                torch.full_like(anchor, max(tau_f, 1.0)),
            )
            tau_scaled = tau_f / s_all
            log_tau_scaled = torch.log(tau_scaled)
            zeta_over_s = (anchor / s_all) + u_star * tau_scaled
            sp_neg_s = torch.exp((log_tau_scaled + log_sp_neg).clamp(max=709.0))
            sp_pos_s = torch.exp((log_tau_scaled + log_sp_pos).clamp(max=709.0))
            ell_ge0_over_s = torch.where(ge0_mask, ell_det / s_all, torch.zeros_like(ell_det))
            m_over_s = torch.where(
                ge0_mask,
                ell_ge0_over_s + sp_neg_s,
                zeta_over_s + sp_pos_s,
            )
            cvar_scaled = (
                (m_over_s.mean(dim=-1) - q_f * zeta_over_s.squeeze(-1)) / p_f
            ) * s_all.squeeze(-1)

            sp_neg_u = torch.exp((log_tau + log_sp_neg).clamp(max=709.0))
            sp_pos_u = torch.exp((log_tau + log_sp_pos).clamp(max=709.0))
            ell_c_ge0 = torch.where(ge0_mask, ell_c, torch.zeros_like(ell_c))
            m_c_u = torch.where(ge0_mask, ell_c_ge0 + sp_neg_u, zeta_c + sp_pos_u)
            cvar_unscaled = (
                anchor.squeeze(-1) + (m_c_u.mean(dim=-1) - q_f * zeta_c.squeeze(-1)) / p_f
            )
            need_scale = (ge0_abs_max > 1e150) | (anchor.abs() > 1e150) | (tau_f > 1e150)
            cvar = torch.where(need_scale.squeeze(-1), cvar_scaled, cvar_unscaled)
        else:
            # Underflow- & overflow-free tail hinge contribution WITHOUT any fixed 709 log clamp!
            # Scaling by `s_all >= max(tail_abs_max, |anchor|, tau_f, 1.0)` bounds
            # `(tau/s_all) * softplus(z_i) / p <= 82 * T` for ALL representable `(ell, p, tau)`!
            log_sp_mid = torch.log(F.softplus(safe_z_mid, threshold=40.0))
            log_sp = torch.where(z_star < -40.0, z_star, log_sp_mid)
            gt40_mask = z_star > 40.0
            tail_abs_max = torch.where(gt40_mask, ell_det.abs(), torch.zeros_like(ell_det)).amax(
                dim=-1, keepdim=True
            )
            s_all = torch.maximum(
                torch.maximum(tail_abs_max, anchor.abs()),
                torch.full_like(anchor, max(tau_f, 1.0)),
            )
            tau_scaled = tau_f / s_all
            log_term_scaled = torch.log(tau_scaled) - log_p + log_sp
            term_le40_scaled = torch.exp(log_term_scaled)
            zeta_over_s = (anchor / s_all) + u_star * tau_scaled
            pos_d_scaled = ((ell_det / s_all) - zeta_over_s).clamp(min=0.0)
            term_gt40_scaled = pos_d_scaled / p_f
            tail_mean_scaled = torch.where(gt40_mask, term_gt40_scaled, term_le40_scaled).mean(
                dim=-1
            )
            need_scale = (tail_abs_max > 1e150) | (anchor.abs() > 1e150) | (tau_f > 1e150)
            cvar_scaled = (zeta_over_s.squeeze(-1) + tail_mean_scaled) * s_all.squeeze(-1)

            log_term_unscaled = log_tau - log_p + log_sp
            term_le40_unscaled = torch.exp(log_term_unscaled.clamp(max=709.7))
            pos_d_unscaled = (ell_c - zeta_c).clamp(min=0.0)
            tail_unscaled = torch.where(gt40_mask, pos_d_unscaled / p_f, term_le40_unscaled)
            cvar_unscaled = anchor.squeeze(-1) + zeta_c.squeeze(-1) + tail_unscaled.mean(dim=-1)
            cvar = torch.where(need_scale.squeeze(-1), cvar_scaled, cvar_unscaled)

        # Exact normalized Envelope-Theorem gradient weights: softmax(logsigmoid(z_star))!
        log_sig = torch.where(
            z_star > 40.0,
            torch.zeros_like(z_star),
            torch.where(z_star < -40.0, z_star, F.logsigmoid(safe_z_mid)),
        )
        grad_w = torch.softmax(log_sig, dim=-1)

        # On a wide-gap exact-integer plateau (on_plateau), zeta cancels identically and
        # F(zeta*) == mean(tail_atoms) computed in max-scaled coords (ZERO overflow on ±1e308!).
        if is_exact_int_split:
            tail_vals = ell_sorted[..., k_hi:]
            t_scale = tail_vals.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            plat_cvar = (tail_vals / t_scale).mean(dim=-1) * t_scale.squeeze(-1)
            cvar = torch.where(on_plateau.squeeze(-1), plat_cvar, cvar)
            is_tail_mask = (ell_det >= atom_r).to(dtype=torch.float64)
            plat_grad = is_tail_mask / is_tail_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            grad_w = torch.where(on_plateau, plat_grad, grad_w)

        # P1-B4-8: Exact closed-form analytical value & uniform gradient on constant rows (0 syncs)!
        const_cvar = _const_row_cvar(ell_sorted[..., 0])
        cvar = torch.where(is_const_row.squeeze(-1), const_cvar, cvar)
        unif_grad = torch.full_like(ell_det, 1.0 / float(t_len))
        grad_w = torch.where(is_const_row, unif_grad, grad_w)

        ctx.save_for_backward(grad_w)
        return cvar

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (grad_w,) = ctx.saved_tensors
        return grad_output.unsqueeze(-1) * grad_w, None, None


def _envelope_smooth_cvar(losses: torch.Tensor, *, p_tail: float, tau: float) -> torch.Tensor:
    """Exact Envelope-Theorem smooth Rockafellar-Uryasev CVaR over last dimension `T`.

    Solves `mean_t(sigmoid((ell_t - zeta) / tau)) = p_tail` to machine precision in dimensionless
    local coordinates with exact rational order-statistic rank splitting, strict `<` / `>` wide-gap
    plateau classification (CE-B4-3), log-space underflow-free tail evaluation (CE-B4-2), and
    exact normalized `softmax(logsigmoid(z*))` Envelope-Theorem backward (P1-B4-8).
    """
    _assert_pure_fp32_or_fp64(losses, "losses")
    if not (0.0 < p_tail < 1.0):
        raise ValueError(f"p_tail must lie in (0, 1), got {p_tail}")
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"tau must be finite and > 0, got {tau}")
    orig_dtype = losses.dtype
    ell = losses.to(dtype=torch.float64)
    cvar = _EnvelopeSmoothCVaRFn.apply(ell, float(p_tail), float(tau))
    return cvar.to(dtype=orig_dtype)


def _solve_piecewise_linear_box_eq_1d(
    z_f: torch.Tensor,
    lo_val: float,
    hi_val: float,
    tgt_scalar: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact $O(m \\log m)$ piecewise-linear Euclidean projection on free coordinates `z_f`.

    P1-B4-6: Solves in centered coordinates around the exact crossing pivot in `z_sorted_desc`
    (immune to `[1e20, 1e20]` AND extreme-spread `[1e308, 1e308, -1e308]`!) and gathers ONLY
    active coordinates before differentiable reconstruction (ZERO `0 * (-inf) = NaN`!).
    """
    m = int(z_f.numel())
    tgt_f = float(tgt_scalar.detach().item())
    with torch.no_grad():
        if m == 1:
            mu_star = z_f[0] - tgt_scalar.detach()
            w_star = torch.clamp(tgt_scalar.detach().reshape(1), min=lo_val, max=hi_val)
            z_anchor = torch.zeros((), device=z_f.device, dtype=torch.float64)
            z_c_det = z_f.detach()
            mu_c_star = mu_star
        else:
            z_det = z_f.detach()
            z_sorted_desc = torch.sort(z_det, descending=True).values

            def _try_anchor(anc: torch.Tensor) -> tuple[float, float, torch.Tensor, torch.Tensor]:
                zc = z_det - anc
                raw_bp = torch.cat([zc - hi_val, zc - lo_val], dim=0)
                fin_bp = raw_bp[torch.isfinite(raw_bp)]
                if int(fin_bp.numel()) == 0:
                    fin_bp = torch.tensor(
                        [-hi_val, -lo_val], device=z_f.device, dtype=torch.float64
                    )
                bpts = torch.sort(fin_bp).values
                s_max = float(torch.clamp(zc - bpts[0], min=lo_val, max=hi_val).sum().item())
                s_min = float(torch.clamp(zc - bpts[-1], min=lo_val, max=hi_val).sum().item())
                return s_min, s_max, zc, bpts

            # Binary search z_sorted_desc for the pivot whose finite breakpoints bracket tgt
            box_w = hi_val - lo_val
            n_hi_est = int(math.floor((tgt_f - float(m) * lo_val) / box_w)) if box_w > 0.0 else 0
            k_anc = min(m - 1, max(0, n_hi_est))
            z_anchor = z_sorted_desc[k_anc]
            s_min_a, s_max_a, z_c_det, bpts = _try_anchor(z_anchor)
            if not (s_min_a - 1e-12 <= tgt_f <= s_max_a + 1e-12):
                p_lo, p_hi = 0, m - 1
                while p_lo <= p_hi:
                    p_mid = (p_lo + p_hi) // 2
                    anc_m = z_sorted_desc[p_mid]
                    smn, smx, zcm, bpm = _try_anchor(anc_m)
                    z_anchor, z_c_det, bpts = anc_m, zcm, bpm
                    if smn - 1e-12 <= tgt_f <= smx + 1e-12:
                        break
                    if tgt_f > smx:
                        p_lo = p_mid + 1
                    else:
                        p_hi = p_mid - 1

            lo_idx = 0
            hi_idx = int(bpts.numel()) - 1
            while hi_idx - lo_idx > 1:
                mid_idx = (lo_idx + hi_idx) // 2
                s_mid = float(
                    torch.clamp(z_c_det - bpts[mid_idx], min=lo_val, max=hi_val).sum().item()
                )
                if s_mid > tgt_f:
                    lo_idx = mid_idx
                else:
                    hi_idx = mid_idx
            b_lo = bpts[lo_idx]
            b_hi = bpts[hi_idx]
            s_lo = float(torch.clamp(z_c_det - b_lo, min=lo_val, max=hi_val).sum().item())
            s_hi = float(torch.clamp(z_c_det - b_hi, min=lo_val, max=hi_val).sum().item())
            if s_lo == s_hi:
                mu_c_star = 0.5 * b_lo + 0.5 * b_hi
            else:
                frac = (s_lo - tgt_f) / (s_lo - s_hi)
                mu_c_star = b_lo + (b_hi - b_lo) * frac
            w_star = torch.clamp(z_c_det - mu_c_star, min=lo_val, max=hi_val)
            mu_star = z_anchor + mu_c_star

            eps64 = float(torch.finfo(torch.float64).eps)
            eq_scale = max(abs(tgt_f), float(m) * max(abs(lo_val), abs(hi_val)), 1e-300)
            eq_err = abs(float(w_star.sum().item()) - tgt_f)
            if not bool(torch.isfinite(w_star).all()) or eq_err > 128.0 * eps64 * eq_scale:
                raise InfeasiblePortfolioProjectionError(
                    f"KKT equality residual failed stationarity check: err={eq_err:.3e}"
                )
        active = ((z_c_det - mu_c_star) > lo_val) & ((z_c_det - mu_c_star) < hi_val)
        act_idx = torch.nonzero(active, as_tuple=False).reshape(-1)
        act_cnt = int(act_idx.numel())

    if m == 1:
        w_diff = tgt_scalar.reshape(1)
        w_exact = w_star + (w_diff - w_diff.detach())
        return w_exact, mu_star

    if act_cnt > 0:
        # P1-B4-6 [P0]: Gather ONLY active finite coordinates BEFORE reduction (ZERO 0*(-inf)=NaN!)
        z_act = z_f.index_select(0, act_idx)
        z_act_c = z_act - z_anchor
        fixed_sum = float(w_star.masked_select(~active).sum().item())
        w_act_diff = z_act_c - z_act_c.mean() + (tgt_scalar - fixed_sum) / float(act_cnt)
        w_proj = w_star.clone()
        w_proj.index_copy_(0, act_idx, w_act_diff)
        w_exact = w_star + (w_proj - w_proj.detach())
    else:
        w_exact = w_star
    return w_exact, mu_star


def _project_joint_kkt_row(
    z_row: torch.Tensor,
    w_prev_row: torch.Tensor,
    t_mask_row: torch.Tensor,
    *,
    market_neutral: bool,
    max_weight: float,
    gross_cap: float,
) -> torch.Tensor:
    """Exact joint Euclidean projection onto `{locked, box, market_neutral, gross_L1}` (FP64).

    Closes P0-B4-3 (excludes locked coords from dual solve), P1-B4-6 (exact joint L1 + neutral
    + box dual via decoupled `alpha_+ >= alpha_-`), and P1-B4-7 (differentiates through locked
    holdings and equality/gross targets!).
    """
    n = int(z_row.numel())
    device = z_row.device
    free_idx = torch.nonzero(t_mask_row, as_tuple=False).reshape(-1)
    lock_idx = torch.nonzero(~t_mask_row, as_tuple=False).reshape(-1)
    n_free = int(free_idx.numel())

    zero_s = torch.zeros((), device=device, dtype=torch.float64)
    if int(lock_idx.numel()) > 0:
        w_lock = w_prev_row.index_select(0, lock_idx)
        locked_sum = w_lock.sum()
        locked_gross = torch.abs(w_lock).sum()
    else:
        w_lock = torch.empty((0,), device=device, dtype=torch.float64)
        locked_sum = zero_s
        locked_gross = zero_s

    eps64 = float(torch.finfo(torch.float64).eps)
    n_sc = max(1.0, math.sqrt(float(max(n, 1))))
    ach_gross = (
        min(float(gross_cap), float(2 * (n // 2)) * float(max_weight))
        if market_neutral
        else min(float(gross_cap), float(n) * float(max_weight))
    )
    inner_tol = 8.0 * eps64 * ach_gross * n_sc
    check_tol = 64.0 * eps64 * ach_gross * n_sc

    rem_gross = float(gross_cap) - locked_gross
    rem_gross_val = float(rem_gross.detach().item())
    if rem_gross_val < -inner_tol:
        raise InfeasiblePortfolioProjectionError(
            f"Locked holdings gross ({float(locked_gross.detach().item()):.6g}) "
            f"exceed gross_cap ({gross_cap:.6g})"
        )
    rem_gross_pos = torch.clamp(rem_gross, min=0.0)
    rem_gross_pos_val = max(0.0, rem_gross_val)

    if n_free == 0:
        if market_neutral and abs(float(locked_sum.detach().item())) > inner_tol:
            raise InfeasiblePortfolioProjectionError(
                f"All assets locked with non-zero net sum ({float(locked_sum.detach().item()):.6g})"
            )
        return w_prev_row

    z_f = z_row.index_select(0, free_idx)
    lo_f = -float(max_weight) if market_neutral else 0.0
    hi_f = float(max_weight)

    if market_neutral:
        tgt = -locked_sum
        tgt_val = float(tgt.detach().item())
        sum_lo = float(n_free) * lo_f
        sum_hi = float(n_free) * hi_f
        if tgt_val < sum_lo - inner_tol or tgt_val > sum_hi + inner_tol:
            raise InfeasiblePortfolioProjectionError(
                f"Neutrality target {tgt_val:.6g} outside free box sum [{sum_lo:.6g}, {sum_hi:.6g}]"
            )
        if abs(tgt_val) > rem_gross_pos_val + inner_tol:
            raise InfeasiblePortfolioProjectionError(
                f"|Neutrality target| ({abs(tgt_val):.6g}) exceeds remaining gross budget "
                f"({rem_gross_pos_val:.6g})"
            )
        if n_free == 1:
            w_f = tgt.reshape(1)
        else:
            # Step 1: exact box + neutrality projection (lambda_gross == 0)
            w_cand, _mu0 = _solve_piecewise_linear_box_eq_1d(z_f, lo_f, hi_f, tgt)
            cand_gross = float(torch.abs(w_cand.detach()).sum().item())
            if cand_gross <= rem_gross_pos_val + inner_tol:
                w_f = w_cand
            else:
                # Step 2: gross cap ACTIVE -> exact decoupled positive/negative KKT duals!
                # alpha_+ >= mu_0 >= alpha_- guarantees disjoint support (w_+ * w_- == 0)!
                p_tgt = torch.clamp(0.5 * (rem_gross_pos + tgt), min=0.0)
                n_tgt = torch.clamp(0.5 * (rem_gross_pos - tgt), min=0.0)
                w_pos, _ap = _solve_piecewise_linear_box_eq_1d(z_f, 0.0, hi_f, p_tgt)
                w_neg, _an = _solve_piecewise_linear_box_eq_1d(-z_f, 0.0, hi_f, n_tgt)
                w_f = w_pos - w_neg
    else:
        w_cand = torch.clamp(z_f, min=0.0, max=hi_f)
        if float(w_cand.detach().sum().item()) <= rem_gross_pos_val + inner_tol:
            w_f = w_cand
        else:
            w_f, _lam = _solve_piecewise_linear_box_eq_1d(z_f, 0.0, hi_f, rem_gross_pos)

    # Scatter free & locked coordinates cleanly (preserving full autograd graph!)
    w_full = torch.zeros((n,), device=device, dtype=torch.float64)
    w_full = w_full.index_put((free_idx,), w_f)
    if int(lock_idx.numel()) > 0:
        w_full = w_full.index_put((lock_idx,), w_lock)

    # Mandatory primal feasibility verification BEFORE returning!
    with torch.no_grad():
        if market_neutral and abs(float(w_full.sum().item())) > check_tol:
            raise InfeasiblePortfolioProjectionError(
                f"Neutrality residual failed primal check: {float(w_full.sum().item()):.3e}"
            )
        if float(torch.abs(w_full).sum().item()) > float(gross_cap) + check_tol:
            g_obs = float(torch.abs(w_full).sum().item())
            raise InfeasiblePortfolioProjectionError(
                f"Gross L1 residual failed primal check: {g_obs:.6g} > {float(gross_cap):.6g}"
            )
    return w_full


class DifferentiableDFLPortfolioLayer(nn.Module):
    """End-to-end differentiable KKT portfolio layer + Decision-Focused Loss for `F1`–`F5`.

    Projects raw alpha predictions onto exact joint `{locked, box, market_neutral, gross_L1}`
    KKT constraints with exact implicit differentiation across both neutrality/gross duals and
    multi-step locked holdings. Supports Single-Zero `w_out_gate` initialization (`0.0` default:
    zero step-0 delta from baseline `prev_weights`, live non-zero step-0 `dL/d(w_out_gate)`) and
    explicit separation of lagged Obizhaeva-Wang pre-trade state vs instantaneous self-impact.
    """

    def __init__(
        self,
        *,
        market_neutral: bool = True,
        max_weight: float = 0.20,
        gross_cap: float = 1.0,
        turnover_smoothing_eps: float = 1e-4,
        sharpe_weight: float = 1.0,
        cvar_weight: float = 0.5,
        turnover_weight: float = 0.1,
        cvar_p_tail: float = 0.05,
        cvar_tau: float = 1e-3,
        sharpe_eps: float = 1e-4,
        risk_aversion: float = 1.0,
        vol_floor: float = 1e-3,
        ow_lambda: float = 0.002,
        ow_decay: float = 0.5,
        ow_self_impact_lambda: float = 0.0,
        use_dual_cvar_regret_weights: bool = False,
        regret_alpha: float = 0.25,
        regret_beta: float = 0.5,
        init_output_gate: float = 0.0,
        project_infeasible_warm_start: bool = False,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        # P2-2 (Pass 7B): Enforce math.isfinite(...) on ALL float hyperparameters fail-closed!
        if (
            (not math.isfinite(max_weight))
            or max_weight <= 0.0
            or (not math.isfinite(gross_cap))
            or gross_cap <= 0.0
        ):
            raise ValueError("max_weight and gross_cap must be finite and > 0")
        if (not math.isfinite(cvar_p_tail)) or not (0.0 < cvar_p_tail < 1.0):
            raise ValueError(f"cvar_p_tail must be finite and in (0, 1), got {cvar_p_tail}")
        if (
            (not math.isfinite(cvar_tau))
            or cvar_tau <= 0.0
            or (not math.isfinite(turnover_smoothing_eps))
            or turnover_smoothing_eps <= 0.0
            or (not math.isfinite(sharpe_eps))
            or sharpe_eps <= 0.0
        ):
            raise ValueError("smoothing epsilons and cvar_tau must be finite and > 0")
        if (
            (not math.isfinite(risk_aversion))
            or risk_aversion <= 0.0
            or (not math.isfinite(vol_floor))
            or vol_floor <= 0.0
        ):
            raise ValueError("risk_aversion and vol_floor must be finite and > 0")
        if (
            (not math.isfinite(sharpe_weight))
            or sharpe_weight < 0.0
            or (not math.isfinite(cvar_weight))
            or cvar_weight < 0.0
            or (not math.isfinite(turnover_weight))
            or turnover_weight < 0.0
        ):
            raise ValueError("sharpe_weight, cvar_weight, and turnover_weight must be finite >= 0")
        if (
            (not math.isfinite(ow_lambda))
            or ow_lambda < 0.0
            or (not math.isfinite(ow_self_impact_lambda))
            or ow_self_impact_lambda < 0.0
            or (not math.isfinite(ow_decay))
            or not (0.0 <= ow_decay <= 1.0)
        ):
            raise ValueError(
                "ow_lambda/ow_self_impact_lambda must be finite >= 0 and ow_decay in [0, 1]"
            )
        if (not math.isfinite(regret_alpha)) or not (0.0 < regret_alpha <= 1.0):
            raise ValueError(f"regret_alpha must be finite and in (0, 1], got {regret_alpha}")
        if (not math.isfinite(regret_beta)) or regret_beta <= 0.0:
            raise ValueError(f"regret_beta must be finite and > 0, got {regret_beta}")
        if not math.isfinite(init_output_gate):
            raise ValueError("init_output_gate must be finite")

        for _bname, _bval in (
            ("market_neutral", market_neutral),
            ("use_dual_cvar_regret_weights", use_dual_cvar_regret_weights),
            ("project_infeasible_warm_start", project_infeasible_warm_start),
            ("enabled", enabled),
        ):
            if type(_bval) is not bool:
                raise TypeError(f"{_bname} must be strict bool, got {type(_bval).__name__}")

        self.market_neutral = market_neutral
        self.max_weight = float(max_weight)
        self.gross_cap = float(gross_cap)
        self.turnover_smoothing_eps = float(turnover_smoothing_eps)
        self.sharpe_weight = float(sharpe_weight)
        self.cvar_weight = float(cvar_weight)
        self.turnover_weight = float(turnover_weight)
        self.cvar_p_tail = float(cvar_p_tail)
        self.cvar_tau = float(cvar_tau)
        self.sharpe_eps = float(sharpe_eps)
        self.risk_aversion = float(risk_aversion)
        self.vol_floor = float(vol_floor)
        self.ow_lambda = float(ow_lambda)
        self.ow_decay = float(ow_decay)
        self.ow_self_impact_lambda = float(ow_self_impact_lambda)
        self.use_dual_cvar_regret_weights = use_dual_cvar_regret_weights
        self.regret_alpha = float(regret_alpha)
        self.regret_beta = float(regret_beta)
        self.project_infeasible_warm_start = project_infeasible_warm_start
        self.enabled = enabled

        # Learnable log-temperature scaling raw family scores into risk-budgeted target positions
        self.log_score_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        # Single-Zero output gate (`W_out = 0` at default init: zero step-0 delta from baseline!)
        self.w_out_gate = nn.Parameter(torch.full((), float(init_output_gate), dtype=torch.float32))

    def _scaled_tolerances(self, dtype: torch.dtype, n_assets: int) -> tuple[float, float, float]:
        """Scale box/gross/neutrality tolerances strictly to achievable row gross & dtype eps."""
        eps = float(torch.finfo(dtype).eps)
        n_scale = max(1.0, math.sqrt(float(max(n_assets, 1))))
        if self.market_neutral:
            achievable_gross = min(self.gross_cap, float(2 * (n_assets // 2)) * self.max_weight)
            box_cap_eff = min(self.max_weight, 0.5 * achievable_gross)
        else:
            achievable_gross = min(self.gross_cap, float(n_assets) * self.max_weight)
            box_cap_eff = min(self.max_weight, achievable_gross)
        box_tol = 8.0 * eps * box_cap_eff
        gross_tol = 8.0 * eps * achievable_gross * n_scale
        neut_tol = 8.0 * eps * achievable_gross * n_scale
        return neut_tol, box_tol, gross_tol

    def _build_disabled_baseline_weights(
        self,
        prev_weights: torch.Tensor | None,
        *,
        b: int,
        t_len: int,
        n_assets: int,
        device: torch.device,
        out_dtype: torch.dtype,
        squeeze_b: bool,
    ) -> torch.Tensor:
        """Shared validated off-switch baseline path rejecting unrepresentable holdings."""
        if prev_weights is None:
            return torch.zeros((b, t_len, n_assets), device=device, dtype=out_dtype)
        _assert_pure_fp32_or_fp64(prev_weights, "prev_weights")
        w_prev_64 = (
            prev_weights.unsqueeze(0) if (squeeze_b and prev_weights.ndim == 1) else prev_weights
        ).to(device=device, dtype=torch.float64)
        if not bool(torch.isfinite(w_prev_64).all()):
            raise ValueError("prev_weights contains non-finite values")
        w_cast = w_prev_64.to(dtype=out_dtype)
        if not bool(torch.isfinite(w_cast).all()):
            raise ValueError(
                f"UNREPRESENTABLE_BASELINE_WEIGHTS: prev_weights overflows dtype {out_dtype}"
            )
        return w_cast.unsqueeze(1).expand(b, t_len, n_assets).clone()

    @staticmethod
    def _solve_box_eq_1d_exact_fraction(
        sc_f: torch.Tensor,
        vol_f: torch.Tensor,
        scale: torch.Tensor,
        risk_aversion: float,
        lo_val: float,
        hi_val: float,
        tgt_scalar: torch.Tensor,
        *,
        sign: float = 1.0,
    ) -> torch.Tensor:
        """P0-2 (P1-B4-New5): Exact Fraction 1D box+equality KKT with gather-before-diff autograd.

        Solves `arg min_{lo <= w <= hi, sum(w) = tgt} ||w - z||^2` where
        `z_i = sign * scale * sc_i / (risk_aversion * vol_i)` in exact rational `Fraction`
        arithmetic (ZERO overflow even for `1e308 / 0.5` or `1e5 / 1e-305`), then gathers
        ONLY strictly active coordinates BEFORE differentiating so saturated `+-inf` terms NEVER
        poison `sc.grad` or `log_score_scale.grad` with `0.0 * (-inf) = NaN`!
        """
        m = int(sc_f.numel())
        device = sc_f.device
        with torch.no_grad():
            tgt_f = float(tgt_scalar.detach().item())
            scale_v = float(scale.detach().item())
            sc_list = sc_f.detach().tolist()
            vol_list = vol_f.detach().tolist()
            ra_q = Fraction(float(risk_aversion))
            sc_scale_q = Fraction(sign) * Fraction(scale_v)
            z_q = [
                sc_scale_q * Fraction(s) / (ra_q * Fraction(v))
                for s, v in zip(sc_list, vol_list, strict=True)
            ]
            lo_q = Fraction(float(lo_val))
            hi_q = Fraction(float(hi_val))
            tgt_q = Fraction(tgt_f)

            if m == 1:
                w_star = torch.tensor(
                    [min(hi_val, max(lo_val, tgt_f))], device=device, dtype=torch.float64
                )
                act_idx_list: list[int] = []
            else:
                bpts = sorted({zq - hi_q for zq in z_q} | {zq - lo_q for zq in z_q})

                def _sum_q(mu_q: Fraction) -> Fraction:
                    tot = Fraction(0)
                    for zq in z_q:
                        v = zq - mu_q
                        if v < lo_q:
                            tot += lo_q
                        elif v > hi_q:
                            tot += hi_q
                        else:
                            tot += v
                    return tot

                if _sum_q(bpts[0]) <= tgt_q:
                    mu_q = bpts[0]
                elif _sum_q(bpts[-1]) >= tgt_q:
                    mu_q = bpts[-1]
                else:
                    lo_i = 0
                    hi_i = len(bpts) - 1
                    while hi_i - lo_i > 1:
                        mid_i = (lo_i + hi_i) // 2
                        if _sum_q(bpts[mid_i]) >= tgt_q:
                            lo_i = mid_i
                        else:
                            hi_i = mid_i
                    b_lo, b_hi = bpts[lo_i], bpts[hi_i]
                    s_lo, s_hi = _sum_q(b_lo), _sum_q(b_hi)
                    if s_lo == s_hi:
                        mu_q = (b_lo + b_hi) / 2
                    else:
                        mu_q = b_lo + (b_hi - b_lo) * (s_lo - tgt_q) / (s_lo - s_hi)

                w_q = [max(lo_q, min(hi_q, zq - mu_q)) for zq in z_q]
                w_star = torch.tensor([float(wq) for wq in w_q], device=device, dtype=torch.float64)
                act_idx_list = [i for i in range(m) if lo_q < (z_q[i] - mu_q) < hi_q]

        zero_anchor = (sc_f - sc_f.detach()).sum() * 0.0 + (scale - scale.detach()) * 0.0
        if vol_f.requires_grad:
            zero_anchor = zero_anchor + (vol_f - vol_f.detach()).sum() * 0.0

        if m == 1:
            w_diff = tgt_scalar.reshape(1)
            return w_star + (w_diff - w_diff.detach()) + zero_anchor

        act_cnt = len(act_idx_list)
        if act_cnt == 0:
            return w_star + zero_anchor

        # Gather ONLY active coordinates BEFORE differentiating (ZERO 0*(-inf)=NaN possible!)
        act_idx = torch.tensor(act_idx_list, device=device, dtype=torch.long)
        sc_act = sc_f.index_select(0, act_idx)
        vol_act = vol_f.index_select(0, act_idx)
        scale_det = scale.detach()
        ir_det_raw = (sign * scale_det) / (float(risk_aversion) * vol_act.detach())
        ir_det = torch.where(torch.isfinite(ir_det_raw), ir_det_raw, torch.sign(ir_det_raw) * 1e300)
        # Exact centered z_diff = z_i - mean_act(z_j) is bounded by (hi - lo), never overflows.
        z_bar_q = sum((z_q[i] for i in act_idx_list), Fraction(0)) / act_cnt
        z_diff_t = torch.tensor(
            [float(z_q[i] - z_bar_q) for i in act_idx_list],
            device=device,
            dtype=torch.float64,
        )
        dsc = sc_act - sc_act.detach()
        d_log_scale = (scale - scale_det) / scale_det
        dz_act = dsc * ir_det + z_diff_t * d_log_scale
        if vol_act.requires_grad:
            dv_bound_q = Fraction(10**300)
            dz_dvol_t = torch.tensor(
                [
                    float(max(-dv_bound_q, min(dv_bound_q, z_q[i] / Fraction(vol_list[i]))))
                    for i in act_idx_list
                ],
                device=device,
                dtype=torch.float64,
            )
            dz_act = dz_act - dz_dvol_t * (vol_act - vol_act.detach())
        w_act_diff = dz_act - dz_act.mean() + (tgt_scalar - tgt_scalar.detach()) / float(act_cnt)
        w_proj = w_star.clone()
        w_proj.index_copy_(0, act_idx, w_star.index_select(0, act_idx) + w_act_diff)
        return w_star + (w_proj - w_proj.detach()) + zero_anchor

    def _project_joint_kkt_row_overflow_safe(
        self,
        sc_row: torch.Tensor,
        vol_row: torch.Tensor,
        scale: torch.Tensor,
        w_prev_row: torch.Tensor,
        t_mask_row: torch.Tensor,
    ) -> torch.Tensor:
        """Overflow-safe exact joint KKT row projection with per-side decoupled exact pivots."""
        n = int(sc_row.numel())
        device = sc_row.device
        free_idx = torch.nonzero(t_mask_row, as_tuple=False).reshape(-1)
        lock_idx = torch.nonzero(~t_mask_row, as_tuple=False).reshape(-1)
        n_free = int(free_idx.numel())
        zero_s = torch.zeros((), device=device, dtype=torch.float64)
        if int(lock_idx.numel()) > 0:
            w_lock = w_prev_row.index_select(0, lock_idx)
            locked_sum = w_lock.sum()
            locked_gross = torch.abs(w_lock).sum()
        else:
            w_lock = torch.empty((0,), device=device, dtype=torch.float64)
            locked_sum = zero_s
            locked_gross = zero_s

        eps64 = float(torch.finfo(torch.float64).eps)
        n_sc = max(1.0, math.sqrt(float(max(n, 1))))
        ach_gross = (
            min(self.gross_cap, float(2 * (n // 2)) * self.max_weight)
            if self.market_neutral
            else min(self.gross_cap, float(n) * self.max_weight)
        )
        inner_tol = 8.0 * eps64 * ach_gross * n_sc
        check_tol = 64.0 * eps64 * ach_gross * n_sc

        rem_gross = self.gross_cap - locked_gross
        rem_gross_val = float(rem_gross.detach().item())
        if rem_gross_val < -inner_tol:
            raise InfeasiblePortfolioProjectionError(
                f"Locked holdings gross ({float(locked_gross.detach().item()):.6g}) "
                f"exceed gross_cap ({self.gross_cap:.6g})"
            )
        rem_gross_pos = torch.clamp(rem_gross, min=0.0)
        rem_gross_pos_val = max(0.0, rem_gross_val)
        row_zero_anchor = (sc_row - sc_row.detach()).sum() * 0.0 + (scale - scale.detach()) * 0.0
        if vol_row.requires_grad:
            row_zero_anchor = row_zero_anchor + (vol_row - vol_row.detach()).sum() * 0.0
        if n_free == 0:
            if self.market_neutral and abs(float(locked_sum.detach().item())) > inner_tol:
                lsum = float(locked_sum.detach().item())
                raise InfeasiblePortfolioProjectionError(
                    f"All assets locked with non-zero net sum ({lsum:.6g})"
                )
            return w_prev_row + row_zero_anchor

        sc_f = sc_row.index_select(0, free_idx)
        vol_f = vol_row.index_select(0, free_idx)
        lo_f = -self.max_weight if self.market_neutral else 0.0
        hi_f = self.max_weight

        if self.market_neutral:
            tgt = -locked_sum
            tgt_val = float(tgt.detach().item())
            if (
                tgt_val < float(n_free) * lo_f - inner_tol
                or tgt_val > float(n_free) * hi_f + inner_tol
            ):
                raise InfeasiblePortfolioProjectionError(
                    f"Neutrality target {tgt_val:.6g} outside free box sum"
                )
            if abs(tgt_val) > rem_gross_pos_val + inner_tol:
                raise InfeasiblePortfolioProjectionError(
                    f"|Neutrality target| ({abs(tgt_val):.6g}) exceeds remaining gross budget"
                )
            if n_free == 1:
                w_f = tgt.reshape(1) + row_zero_anchor
            else:
                w_cand = self._solve_box_eq_1d_exact_fraction(
                    sc_f, vol_f, scale, self.risk_aversion, lo_f, hi_f, tgt, sign=1.0
                )
                if float(torch.abs(w_cand.detach()).sum().item()) <= rem_gross_pos_val + inner_tol:
                    w_f = w_cand
                else:
                    # Separate per-side exact Fraction KKT projections for long & short books!
                    p_tgt = torch.clamp(0.5 * (rem_gross_pos + tgt), min=0.0)
                    n_tgt = torch.clamp(0.5 * (rem_gross_pos - tgt), min=0.0)
                    w_pos = self._solve_box_eq_1d_exact_fraction(
                        sc_f, vol_f, scale, self.risk_aversion, 0.0, hi_f, p_tgt, sign=1.0
                    )
                    w_neg = self._solve_box_eq_1d_exact_fraction(
                        sc_f, vol_f, scale, self.risk_aversion, 0.0, hi_f, n_tgt, sign=-1.0
                    )
                    w_f = w_pos - w_neg
        else:
            with torch.no_grad():
                scale_v = float(scale.detach().item())
                ra_q = Fraction(self.risk_aversion)
                s_q = Fraction(scale_v)
                hi_q = Fraction(hi_f)
                vol_f_list = vol_f.detach().tolist()
                z_q = [
                    s_q * Fraction(s) / (ra_q * Fraction(v))
                    for s, v in zip(sc_f.detach().tolist(), vol_f_list, strict=True)
                ]
                w_unc_q = [max(Fraction(0), min(hi_q, zq)) for zq in z_q]
                unc_sum = float(sum(w_unc_q, Fraction(0)))
            if unc_sum <= rem_gross_pos_val + inner_tol:
                w_star = torch.tensor(
                    [float(wq) for wq in w_unc_q], device=device, dtype=torch.float64
                )
                act_idx_list = [i for i in range(n_free) if Fraction(0) < z_q[i] < hi_q]
                if act_idx_list:
                    act_idx = torch.tensor(act_idx_list, device=device, dtype=torch.long)
                    sc_act = sc_f.index_select(0, act_idx)
                    vol_act = vol_f.index_select(0, act_idx)
                    scale_det = scale.detach()
                    ir_det_raw = scale_det / (self.risk_aversion * vol_act.detach())
                    ir_det = torch.where(
                        torch.isfinite(ir_det_raw), ir_det_raw, torch.sign(ir_det_raw) * 1e300
                    )
                    z_act_vals = torch.tensor(
                        [float(z_q[i]) for i in act_idx_list], device=device, dtype=torch.float64
                    )
                    dz_act = (sc_act - sc_act.detach()) * ir_det + z_act_vals * (
                        (scale - scale_det) / scale_det
                    )
                    if vol_act.requires_grad:
                        dv_bound_q = Fraction(10**300)
                        dz_dvol_t = torch.tensor(
                            [
                                float(
                                    max(
                                        -dv_bound_q,
                                        min(dv_bound_q, z_q[i] / Fraction(vol_f_list[i])),
                                    )
                                )
                                for i in act_idx_list
                            ],
                            device=device,
                            dtype=torch.float64,
                        )
                        dz_act = dz_act - dz_dvol_t * (vol_act - vol_act.detach())
                    w_proj = w_star.clone()
                    w_proj.index_copy_(0, act_idx, w_star.index_select(0, act_idx) + dz_act)
                    w_f = w_star + (w_proj - w_proj.detach()) + row_zero_anchor
                else:
                    w_f = w_star + row_zero_anchor
            else:
                w_f = self._solve_box_eq_1d_exact_fraction(
                    sc_f, vol_f, scale, self.risk_aversion, 0.0, hi_f, rem_gross_pos, sign=1.0
                )

        w_full = torch.zeros((n,), device=device, dtype=torch.float64)
        w_full = w_full.index_put((free_idx,), w_f)
        if int(lock_idx.numel()) > 0:
            w_full = w_full.index_put((lock_idx,), w_lock)
        with torch.no_grad():
            if self.market_neutral and abs(float(w_full.sum().item())) > check_tol:
                raise InfeasiblePortfolioProjectionError(
                    f"Neutrality residual failed primal check: {float(w_full.sum().item()):.3e}"
                )
            if float(torch.abs(w_full).sum().item()) > self.gross_cap + check_tol:
                l1_val = float(torch.abs(w_full).sum().item())
                raise InfeasiblePortfolioProjectionError(
                    f"Gross L1 residual failed primal check: {l1_val:.6g}"
                )
        return w_full

    def _is_row_feasible(
        self,
        w_row: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float64,
    ) -> bool:
        if not bool(torch.isfinite(w_row).all()):
            return False
        neut_tol, box_tol, gross_tol = self._scaled_tolerances(dtype, int(w_row.numel()))
        lo_b = -self.max_weight if self.market_neutral else 0.0
        hi_b = self.max_weight
        if self.market_neutral and abs(float(w_row.sum().item())) > neut_tol:
            return False
        if float((w_row - hi_b).clamp(min=0.0).max().item()) > box_tol:
            return False
        if float((lo_b - w_row).clamp(min=0.0).max().item()) > box_tol:
            return False
        if float(torch.abs(w_row).sum().item()) > self.gross_cap + gross_tol:
            return False
        return True

    def project_weights(
        self,
        scores: torch.Tensor,
        *,
        asset_vol: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
        tradable_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float, float, float]:
        """Project scores `[B, T, N]` onto exact joint KKT constraints with implicit diff."""
        # NEW-P1-1 + W2 P0-1 (#1934): Enforce strict IEEE FP32/FP64 runtime (autocast & TF32 knobs)!
        _assert_strict_ieee_fp32_runtime_ma(
            "DifferentiableDFLPortfolioLayer.project_weights",
            tensors=(scores, asset_vol, prev_weights),
            module=self,
        )
        _assert_pure_fp32_or_fp64(scores, "scores")
        _assert_pure_fp32_or_fp64(self.log_score_scale, "log_score_scale")
        _assert_pure_fp32_or_fp64(self.w_out_gate, "w_out_gate")
        if scores.ndim == 2:
            scores_3d = scores.unsqueeze(0)
            squeeze_b = True
        elif scores.ndim == 3:
            scores_3d = scores
            squeeze_b = False
        else:
            raise ValueError(
                f"scores must have shape [B, T, N] or [T, N], got {tuple(scores.shape)}"
            )

        if not torch.isfinite(scores_3d).all():
            raise ValueError("scores contains non-finite values")
        if prev_weights is not None:
            _assert_pure_fp32_or_fp64(prev_weights, "prev_weights")
        if asset_vol is not None:
            _assert_pure_fp32_or_fp64(asset_vol, "asset_vol")

        b, t_len, n_assets = scores_3d.shape
        device = scores_3d.device
        work_dtype = torch.float64

        w_prev = (
            torch.zeros((b, n_assets), device=device, dtype=work_dtype)
            if prev_weights is None
            else (
                prev_weights.unsqueeze(0)
                if (squeeze_b and prev_weights.ndim == 1)
                else prev_weights
            ).to(device=device, dtype=work_dtype)
        )
        if not torch.isfinite(w_prev).all():
            raise ValueError("prev_weights contains non-finite values")

        if not self.enabled:
            w_base = self._build_disabled_baseline_weights(
                prev_weights,
                b=b,
                t_len=t_len,
                n_assets=n_assets,
                device=device,
                out_dtype=scores_3d.dtype,
                squeeze_b=squeeze_b,
            )
            return (w_base.squeeze(0) if squeeze_b else w_base), 0.0, 0.0, 0.0

        sc = scores_3d.to(dtype=work_dtype)
        if asset_vol is not None:
            v_in = asset_vol.unsqueeze(0) if (squeeze_b and asset_vol.ndim == 2) else asset_vol
            if not torch.isfinite(v_in).all() or bool((v_in < 0.0).any()):
                raise ValueError("asset_vol must be finite and non-negative")
            vol = torch.clamp(v_in.to(device=device, dtype=work_dtype), min=self.vol_floor)
        else:
            vol = torch.ones_like(sc)

        if tradable_mask is not None:
            tm_in = (
                tradable_mask.unsqueeze(0)
                if (squeeze_b and tradable_mask.ndim == 2)
                else tradable_mask
            )
            tradable = tm_in.to(device=device, dtype=torch.bool)
        else:
            tradable = torch.ones((b, t_len, n_assets), device=device, dtype=torch.bool)

        scale = torch.exp(torch.clamp(self.log_score_scale.to(dtype=work_dtype), -6.0, 6.0))
        gate = self.w_out_gate.to(dtype=work_dtype)
        gate_val = float(gate.detach().item())

        # NEW-P0-B4-1: Validate carried warm-start baseline using constraint- & dtype-scaled
        # tolerances BEFORE blending (rejecting 40x violations on tiny limits like 1e-9!).
        with torch.no_grad():
            warm_start_infeasible = [
                not self._is_row_feasible(w_prev[bi].detach(), dtype=scores_3d.dtype)
                for bi in range(b)
            ]
        if any(warm_start_infeasible) and not self.project_infeasible_warm_start:
            if gate_val < 1.0 - 1e-12:
                raise InfeasiblePortfolioProjectionError(
                    "Infeasible warm-start prev_weights violates portfolio constraints with "
                    f"gate={gate_val:.6g} < 1 (set project_infeasible_warm_start=True to project)"
                )

        w_list: list[torch.Tensor] = []
        w_prev_hist: list[torch.Tensor] = []
        for step in range(t_len):
            w_prev_hist.append(w_prev.detach())
            t_mask = tradable[:, step, :]

            rows_out: list[torch.Tensor] = []
            for bi in range(b):
                sc_bi = sc[bi, step, :]
                vol_bi = vol[bi, step, :]
                # P0-2 (Pass 6B): Decide overflow/underflow safety purely under `torch.no_grad()`
                # and NEVER evaluate eager full-tensor `scale / (ra * vol)` so unused extreme rows
                # NEVER poison `log_score_scale.grad` or `vol.grad` via `div_backward`!
                with torch.no_grad():
                    denom_probe = self.risk_aversion * vol_bi.detach()
                    ir_probe = scale.detach() / denom_probe
                    z_probe = sc_bi.detach() * ir_probe
                    use_exact_scaled = (
                        (not bool(torch.isfinite(denom_probe).all()))
                        or bool((denom_probe <= 1e-150).any())
                        or float(denom_probe.max().item()) > 1e150
                        or (not bool(torch.isfinite(ir_probe).all()))
                        or (not bool(torch.isfinite(z_probe).all()))
                        or float(z_probe.abs().max().item()) > 1e150
                        or float(sc_bi.detach().abs().max().item()) > 1e150
                        or float(ir_probe.abs().max().item()) > 1e150
                        or float(vol_bi.detach().min().item()) < 1e-150
                    )
                if use_exact_scaled:
                    w_kkt = self._project_joint_kkt_row_overflow_safe(
                        sc_bi,
                        vol_bi,
                        scale,
                        w_prev[bi],
                        t_mask[bi],
                    )
                else:
                    ir_bi = scale / (self.risk_aversion * vol_bi)
                    w_kkt = _project_joint_kkt_row(
                        sc_bi * ir_bi,
                        w_prev[bi],
                        t_mask[bi],
                        market_neutral=self.market_neutral,
                        max_weight=self.max_weight,
                        gross_cap=self.gross_cap,
                    )
                # NEW-P1-B4-9: `(1 - gate) * w_prev + gate * w_kkt` avoids catastrophic cancellation
                # at `gate == 1.0` when `prev_weights` is large (e.g., `[1e40, -1e40]`)!
                w_blend = (1.0 - gate) * w_prev[bi] + gate * w_kkt
                need_reproj = (
                    gate_val < 0.0
                    or gate_val > 1.0
                    or (step == 0 and warm_start_infeasible[bi])
                    or not self._is_row_feasible(w_blend.detach(), dtype=scores_3d.dtype)
                )
                if need_reproj:
                    w_row = _project_joint_kkt_row(
                        w_blend,
                        w_prev[bi],
                        t_mask[bi],
                        market_neutral=self.market_neutral,
                        max_weight=self.max_weight,
                        gross_cap=self.gross_cap,
                    )
                else:
                    w_row = w_blend
                rows_out.append(w_row)
            w_t = torch.stack(rows_out, dim=0)
            w_list.append(w_t)
            w_prev = w_t

        w_out = torch.stack(w_list, dim=1).to(dtype=scores_3d.dtype)

        # NEW-P0-B4-1 & NEW-P1-B4-7 [P0]: Verify ALL emitted weights are finite FIRST (never let
        # max(0.0, NaN) report 0 residual!) and enforce dtype- & constraint-scaled tolerances!
        if not bool(torch.isfinite(w_out).all()):
            raise InfeasiblePortfolioProjectionError(
                f"NONFINITE_EMITTED_PORTFOLIO_WEIGHTS: emitted {scores_3d.dtype} weights contain "
                "NaN or Inf"
            )
        neut_tol, box_tol, gross_tol = self._scaled_tolerances(scores_3d.dtype, n_assets)
        max_neut_res = 0.0
        max_box_res = 0.0
        max_gross_res = 0.0
        with torch.no_grad():
            w_chk = w_out.to(dtype=torch.float64)
            for step in range(t_len):
                wt_s = w_chk[:, step, :]
                tm_s = tradable[:, step, :]
                wp_s = w_prev_hist[step]
                lo_box = torch.where(
                    tm_s,
                    torch.full_like(wt_s, -self.max_weight if self.market_neutral else 0.0),
                    wp_s,
                )
                hi_box = torch.where(
                    tm_s,
                    torch.full_like(wt_s, self.max_weight),
                    wp_s,
                )
                if self.market_neutral:
                    max_neut_res = max(max_neut_res, float(wt_s.sum(dim=-1).abs().max().item()))
                box_viol = torch.clamp(wt_s - hi_box, min=0.0) + torch.clamp(lo_box - wt_s, min=0.0)
                max_box_res = max(max_box_res, float(box_viol.max().item()))
                g_viol = torch.clamp(torch.abs(wt_s).sum(dim=-1) - self.gross_cap, min=0.0)
                max_gross_res = max(max_gross_res, float(g_viol.max().item()))
            if (
                not (
                    math.isfinite(max_neut_res)
                    and math.isfinite(max_box_res)
                    and math.isfinite(max_gross_res)
                )
                or (self.market_neutral and max_neut_res > neut_tol)
                or max_box_res > box_tol
                or max_gross_res > gross_tol
            ):
                raise InfeasiblePortfolioProjectionError(
                    f"Emitted portfolio ({scores_3d.dtype}) violated constraints: "
                    f"neut={max_neut_res:.3e} (tol={neut_tol:.3e}), "
                    f"box={max_box_res:.3e} (tol={box_tol:.3e}), "
                    f"gross={max_gross_res:.3e} (tol={gross_tol:.3e})"
                )

        w_ret = w_out.squeeze(0) if squeeze_b else w_out
        w_ret = _attach_strict_fp32_bwd_guard(
            w_ret, "DifferentiableDFLPortfolioLayer.project_weights"
        )
        return (
            w_ret,
            max_neut_res,
            max_box_res,
            max_gross_res,
        )

    def forward(
        self,
        scores: torch.Tensor,
        realized_returns: torch.Tensor,
        *,
        linear_cost_rate: torch.Tensor | float = 5e-4,
        impact_kappa: torch.Tensor | float = 5e-3,
        asset_vol: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
        tradable_mask: torch.Tensor | None = None,
    ) -> DFLOutput:
        """Compute KKT-projected weights and differentiable Decision-Focused Loss."""
        _assert_strict_ieee_fp32_runtime_ma(
            "DifferentiableDFLPortfolioLayer.forward",
            tensors=(
                scores,
                realized_returns,
                asset_vol,
                prev_weights,
                linear_cost_rate if isinstance(linear_cost_rate, torch.Tensor) else None,
                impact_kappa if isinstance(impact_kappa, torch.Tensor) else None,
            ),
            module=self,
        )
        _assert_pure_fp32_or_fp64(scores, "scores")
        _assert_pure_fp32_or_fp64(realized_returns, "realized_returns")
        if asset_vol is not None:
            _assert_pure_fp32_or_fp64(asset_vol, "asset_vol")
        if prev_weights is not None:
            _assert_pure_fp32_or_fp64(prev_weights, "prev_weights")
        if isinstance(linear_cost_rate, torch.Tensor):
            _assert_pure_fp32_or_fp64(linear_cost_rate, "linear_cost_rate")
        if isinstance(impact_kappa, torch.Tensor):
            _assert_pure_fp32_or_fp64(impact_kappa, "impact_kappa")
        _assert_pure_fp32_or_fp64(self.log_score_scale, "log_score_scale")
        _assert_pure_fp32_or_fp64(self.w_out_gate, "w_out_gate")
        if scores.ndim == 2:
            sc_3d = scores.unsqueeze(0)
            ret_3d = (
                realized_returns.unsqueeze(0) if realized_returns.ndim == 2 else realized_returns
            )
            av_3d = (
                asset_vol.unsqueeze(0)
                if (asset_vol is not None and asset_vol.ndim == 2)
                else asset_vol
            )
            tm_3d = (
                tradable_mask.unsqueeze(0)
                if (tradable_mask is not None and tradable_mask.ndim == 2)
                else tradable_mask
            )
            pw_2d = (
                prev_weights.unsqueeze(0)
                if (prev_weights is not None and prev_weights.ndim == 1)
                else prev_weights
            )
        elif scores.ndim == 3:
            sc_3d = scores
            ret_3d = realized_returns
            av_3d = asset_vol
            tm_3d = tradable_mask
            pw_2d = prev_weights
        else:
            raise ValueError(f"scores must be 2D or 3D, got shape {tuple(scores.shape)}")

        if ret_3d.shape != sc_3d.shape:
            raise ValueError(
                f"realized_returns shape {tuple(ret_3d.shape)} != scores {tuple(sc_3d.shape)}"
            )
        if not torch.isfinite(ret_3d).all():
            raise ValueError("realized_returns contains non-finite values")
        if not torch.isfinite(sc_3d).all():
            raise ValueError("scores contains non-finite values")

        b, t_len, n_assets = sc_3d.shape
        out_dtype = sc_3d.dtype

        # P1-B4-5 & P1-B4-6/NEW-P1-B4-7 [P0]: Shared validated off-switch baseline path!
        if not self.enabled:
            w_base = self._build_disabled_baseline_weights(
                pw_2d,
                b=b,
                t_len=t_len,
                n_assets=n_assets,
                device=sc_3d.device,
                out_dtype=out_dtype,
                squeeze_b=False,
            )
            return DFLOutput(
                weights=w_base,
                trades=torch.zeros_like(w_base),
                net_returns=torch.zeros((b, t_len), device=sc_3d.device, dtype=out_dtype),
                net_sharpe=torch.zeros((b,), device=sc_3d.device, dtype=out_dtype),
                smooth_cvar=torch.zeros((b,), device=sc_3d.device, dtype=out_dtype),
                mean_turnover=torch.zeros((b,), device=sc_3d.device, dtype=out_dtype),
                total_loss=torch.zeros((), device=sc_3d.device, dtype=out_dtype),
                max_neutrality_residual=0.0,
                max_box_residual=0.0,
                max_gross_residual=0.0,
                ow_lagged_cost=torch.zeros((b, t_len), device=sc_3d.device, dtype=out_dtype),
            )

        w, neut_res, box_res, gross_res = self.project_weights(
            sc_3d,
            asset_vol=av_3d,
            prev_weights=pw_2d,
            tradable_mask=tm_3d,
        )

        # Accumulate portfolio returns and reductions in FP64 (zero cancellation!)
        w64 = w.to(dtype=torch.float64)
        r64 = ret_3d.to(dtype=torch.float64)
        w0 = (
            torch.zeros((b, 1, n_assets), device=w64.device, dtype=torch.float64)
            if pw_2d is None
            else pw_2d.to(device=w64.device, dtype=torch.float64).unsqueeze(1)
        )
        w_shifted = torch.cat([w0, w64[:, :-1, :]], dim=1)
        trades64 = w64 - w_shifted

        eps = float(self.turnover_smoothing_eps)
        smooth_abs_u = torch.sqrt(trades64 * trades64 + eps * eps) - eps
        smooth_pow32_u = torch.pow(trades64 * trades64 + eps * eps, 0.75) - (eps**1.5)

        # P1-B4-New4: Validate finite nonnegative linear & impact friction coefficients!
        c_lin = (
            torch.as_tensor(linear_cost_rate, device=w64.device, dtype=torch.float64)
            if not isinstance(linear_cost_rate, torch.Tensor)
            else linear_cost_rate.to(device=w64.device, dtype=torch.float64)
        )
        kap = (
            torch.as_tensor(impact_kappa, device=w64.device, dtype=torch.float64)
            if not isinstance(impact_kappa, torch.Tensor)
            else impact_kappa.to(device=w64.device, dtype=torch.float64)
        )
        if not bool(torch.isfinite(c_lin).all()) or bool((c_lin < 0.0).any()):
            raise ValueError(
                "NEGATIVE_OR_NONFINITE_FRICTION_COST: linear_cost_rate must be finite and >= 0"
            )
        if not bool(torch.isfinite(kap).all()) or bool((kap < 0.0).any()):
            raise ValueError(
                "NEGATIVE_OR_NONFINITE_FRICTION_COST: impact_kappa must be finite and >= 0"
            )

        gross_ret = (w64 * r64).sum(dim=-1)  # [B, T]
        cost_t = (c_lin * smooth_abs_u + kap * smooth_pow32_u).sum(dim=-1)  # [B, T]

        # P2-B4-5 & NEW-P1-B4-5: Strictly PSD Obizhaeva-Wang (2013) no-dynamic-arbitrage execution
        # cost (sum_t cost_ow(t) = 0.5*lam * sum_{s,t} rho^{|t-s|} u_t^T u_s + self_lam * ||u||^2
        # >= 0 for ALL trade paths, forbidding profitable round trips on a flat market!), while
        # exposing the separately observable lagged pre-trade term `u_t^T I_pre(t)` on `DFLOutput`!
        ow_lagged_t = torch.zeros((b, t_len), device=w64.device, dtype=torch.float64)
        if self.ow_lambda > 0.0 or self.ow_self_impact_lambda > 0.0:
            ow_state = torch.zeros((b, n_assets), device=w64.device, dtype=torch.float64)
            ow_costs: list[torch.Tensor] = []
            ow_lags: list[torch.Tensor] = []
            # Mandatory OW midpoint self-impact 0.5*ow_lambda guarantees PSD kernel rho^{|t-s|}!
            eff_self_lam = 0.5 * self.ow_lambda + self.ow_self_impact_lambda
            for t_idx in range(t_len):
                u_step = trades64[:, t_idx, :]
                ow_pre = self.ow_decay * ow_state
                lag_cost = (u_step * ow_pre).sum(dim=-1)
                ow_lags.append(lag_cost)
                step_ow_cost = lag_cost + eff_self_lam * (u_step * u_step).sum(dim=-1)
                ow_costs.append(step_ow_cost)
                ow_state = ow_pre + self.ow_lambda * u_step
            ow_lagged_t = torch.stack(ow_lags, dim=1)
            cost_t = cost_t + torch.stack(ow_costs, dim=1)

        net_ret = gross_ret - cost_t

        # Numerically stable two-pass centered variance (NEVER E[r^2] - E[r]^2!)
        mean_r = net_ret.mean(dim=-1)  # [B]
        centered = net_ret - mean_r.unsqueeze(-1)
        var_r = (centered * centered).mean(dim=-1)
        std_r = torch.sqrt(var_r + float(self.sharpe_eps) ** 2)
        net_sharpe = mean_r / std_r

        # Exact Envelope-Theorem smooth Rockafellar-Uryasev CVaR on loss = -net_ret
        smooth_cvar = _envelope_smooth_cvar(-net_ret, p_tail=self.cvar_p_tail, tau=self.cvar_tau)
        mean_turn = smooth_abs_u.sum(dim=-1).mean(dim=-1)  # [B]

        per_batch_loss = (
            -self.sharpe_weight * net_sharpe
            + self.cvar_weight * smooth_cvar
            + self.turnover_weight * mean_turn
        )
        if self.use_dual_cvar_regret_weights and b > 1:
            q_w = dual_cvar_regret_weights(
                per_batch_loss, alpha=self.regret_alpha, beta=self.regret_beta
            )
            # Variational primal-dual objective max_q { <q, ell> - beta * KL(q || Unif_B) }:
            # by Danskin's / Envelope Theorem, d/d(ell) equals q_w identically!
            kl_unif = (q_w * torch.log(torch.clamp(q_w * float(b), min=1e-30))).sum()
            total_loss64 = (q_w * per_batch_loss).sum() - float(self.regret_beta) * kl_unif
        else:
            total_loss64 = per_batch_loss.mean()
        out_dtype = sc_3d.dtype
        _bwd_tag = "DifferentiableDFLPortfolioLayer.forward"
        return DFLOutput(
            weights=_attach_strict_fp32_bwd_guard(w, _bwd_tag),
            trades=_attach_strict_fp32_bwd_guard(trades64.to(dtype=out_dtype), _bwd_tag),
            net_returns=_attach_strict_fp32_bwd_guard(net_ret.to(dtype=out_dtype), _bwd_tag),
            net_sharpe=_attach_strict_fp32_bwd_guard(net_sharpe.to(dtype=out_dtype), _bwd_tag),
            smooth_cvar=_attach_strict_fp32_bwd_guard(smooth_cvar.to(dtype=out_dtype), _bwd_tag),
            mean_turnover=_attach_strict_fp32_bwd_guard(mean_turn.to(dtype=out_dtype), _bwd_tag),
            total_loss=_attach_strict_fp32_bwd_guard(total_loss64.to(dtype=out_dtype), _bwd_tag),
            max_neutrality_residual=neut_res,
            max_box_residual=box_res,
            max_gross_residual=gross_res,
            ow_lagged_cost=_attach_strict_fp32_bwd_guard(ow_lagged_t.to(dtype=out_dtype), _bwd_tag),
        )

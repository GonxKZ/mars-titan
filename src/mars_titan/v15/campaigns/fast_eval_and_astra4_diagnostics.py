#!/usr/bin/env python3
"""MARS-TITAN V15 — Fast Exact-Parity Evaluator & Astra Review #4 Diagnostics (Pure Scratch).

Implements ALL 6 mandatory Astra Review #4 (`#243`, `#245`) evaluator & diagnostic upgrades
cleanly in a self-contained, CPU-only (`0 MiB` VRAM, zero GPU bootstrap bloat, zero repo edits)
module ready to drop into `scratch/run_phase2_5family_campaign.py`:

  1. `H_frozen_entry` Passive-Entry Counterfactual Comparator (Astra #4 #2 — MANDATORY FIRST):
     Replays each candidate's exact day-0 opening allocation inside C++20 `0`-femto
     `WorldStepperV3SoA` with all subsequent discretionary trades disabled (preserving natural
     price drift, PIT exits to cash, `VC10%` causal vol-cap, and exact `1x`/`2x` costs), computes
     one-sided paired bootstrap on `d_t^active = r_cand - r_H_frozen_entry` (identical -> `p=1.0,
     FAIL`), and emits discretionary vs drift turnover & `eff_cost_resistance = lambda_tc / a`.
  2. Constant-Prob Calibration Baseline + Murphy (1973) Brier / LogLoss / Resolution / Reliability
     Decomposition (Astra #4 #2): Exposes `T=739.5` `sigma(z/T) -> 0.5` trivial-ECE collapse.
  3. Wave A2 Static One-Sided Normalized Conformal Tail Corrections (Astra #4 #3 `SIMPLIFY`,
     `NormalizedConformalPID` DEFERRED): Separate one-sided corrections for `5%, 10%, 90%, 95%`
     on frozen quantiles strictly OUTSIDE portfolio weights (`0-ULP` weight invariance), reporting
     empirical coverage, width (`PINAW`), pinball loss, `WIS`, and `VaR05` Kupiec `p` (explicitly
     framed as empirical OOS coverage without textbook exchangeability claims).
  4. `238x` `CanonicalPartitionCache` DFL Rollout (`0-ULP` bit-exact) + Batched `shared_bars=1`
     OpenMP C++20 `WorldStepperV3SoA` (`#231` Phase-1: `G=2` exact `1x`/`2x` cost tables,
     overflow-proof 20-bit 3-limb exact arbitrary-precision `int` `T/T` `0`-femto conservation,
     sentinel `WorldStepperV3` `DoubleEntryAccountingVerifier` spot-check, GIL-free async runner).
  5. `144x` CPU OpenBLAS FP64 `10,000`-Draw Paired Moving-Block Bootstrap (`#225`, `0 MiB` VRAM,
     exact `0.0e+00` `p_one_sided` parity, fail-closed `NaN`/length-mismatch validation).
  6. Astra #4 #4 Conjunctive IUT Holm Helper (`H1..H6`) & SHA-256-Chained `AppendOnlyTrialRegister`
     for honest non-resettable `N_trials` in `DSR`.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Canonical Constants (Mirroring Mode-A / C++20 Contracts)
# ---------------------------------------------------------------------------

PRE_2024_EPOCH_DAY: int = 19723  # 2024-01-01T00:00:00Z strictly sealed (Mode B)
EPOCH_ORIGIN = datetime.date(1970, 1, 1)
NS_PER_DAY: int = 86_400_000_000_000
FEMTO_PER_USD: int = 1_000_000_000_000_000
PRICE_TICK_SCALE: int = 100_000_000  # 1e8 fixed-point init scale ($10 in C++20 1e9 ticks)
CPP_PRICE_TICK_SCALE: int = 1_000_000_000  # C++20 exact_math_py.PRICE_TICK_SCALE (1e9 ticks/USD)
QTY_MICRO_SCALE: int = 1_000_000  # C++20 exact_math_py.QTY_MICRO_SCALE (1e6 micro/share)
Q32_ONE: int = 0x100000000  # 2**32 fixed-point 1.0 for sigma_q32 & ow_lambda_*_q32
V15_OW_IMPACT_LEGACY_SQRT: int = 0
V15_OW_IMPACT_LINEAR_GATHERAL: int = 1
DEFAULT_OW_LAMBDA_TRANS_1X: float = 0.25  # Q32_ONE // 4 at 1x cost_mult
DEFAULT_OW_LAMBDA_PERM_1X: float = 0.125  # Q32_ONE // 8 at 1x cost_mult
TRAD_BITS_DEFAULT_OPEN_U16: int = 15  # TRADED | BUY_EXEC | SELL_EXEC | SHORTABLE
TRAD_BIT_HALTED_U16: int = 32  # 1 << 5
TRAD_BITS_NON_EXEC_OPEN_HALTED_U16: int = 33  # TRAD_BIT_TRADED | TRAD_BIT_HALTED (0 buy/sell/short)
# Astra #375 / #405 tightest sound TAPE-OO-1 non-executable open mask:
#   1 (PARTIAL_NAN) | 4 (ZERO_OPEN) | 16 (DECIMAL_SHIFT) | 32 (CORRUPT_OPEN_CLAMP) | 32768 (UNPHYS)
# Strictly excludes bit-3 (8 = HL_SWAPPED) and bit-14 (16384 = BOTH_OC_OUTSIDE_RANGE).
TAPE_OO_1_NON_EXECUTABLE_OPEN_MASK: int = 32821
DFL_TOP_K: int = 8
DEFAULT_VOL_CAP_TARGET_ANN: float = 0.10
DEFAULT_VOL_CAP_LOOKBACK: int = 20
CANONICAL_QUANTILE_LEVELS: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)
DEFAULT_REPO_ROOT = Path("/home/gonzalo/mars-titan")


def ensure_repo_on_sys_path(repo_root: Path = DEFAULT_REPO_ROOT) -> None:
    return None


def _validate_ow_impact_mode(ow_impact_mode: int) -> int:
    if isinstance(ow_impact_mode, bool) or int(ow_impact_mode) not in (
        V15_OW_IMPACT_LEGACY_SQRT,
        V15_OW_IMPACT_LINEAR_GATHERAL,
    ):
        raise ValueError(
            f"INVALID_OW_IMPACT_MODE: expected 0 (legacy_sqrt) or 1 (linear_gatheral), "
            f"got {ow_impact_mode!r}"
        )
    return int(ow_impact_mode)


def sanitize_json_strict(obj: Any) -> Any:
    """Recursively convert non-finite floats -> None and numpy/Path types for strict RFC-8259."""
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json_strict(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [sanitize_json_strict(v) for v in obj]
    return str(obj)


def dumps_strict_rfc8259_json(obj: Any, *, sort_keys: bool = False) -> str:
    """Serialize strictly compliant RFC-8259 JSON (`allow_nan=False`)."""
    return json.dumps(sanitize_json_strict(obj), indent=2, sort_keys=sort_keys, allow_nan=False)


def _to_numpy(x: Any, dtype: Any) -> np.ndarray:
    if hasattr(x, "detach") and callable(x.detach):
        return np.asarray(x.detach().cpu().numpy(), dtype=dtype)
    return np.asarray(x, dtype=dtype)


def _exact_int_dot_3limb(a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> int:
    """Mathematically overflow-proof exact arbitrary-precision integer dot product.

    Decomposes signed `int64` values into 3 limbs of 20 bits (`a = a2*2^40 + a1*2^20 + a0`).
    For inputs with `|a|, |b| <= 2^43` (`~8.8e12`, well above any `qty_micro` / `px_i64`),
    each limb product is `<= 2^46`, and summing over `chunk=4096 = 2^12` fits inside `2^58 << 2^63`
    with zero possibility of signed `int64` overflow.
    """
    a64 = np.asarray(a, dtype=np.int64).reshape(-1)
    b64 = np.asarray(b, dtype=np.int64).reshape(-1)
    if len(a64) != len(b64):
        raise ValueError(f"Int dot length mismatch: {len(a64)} != {len(b64)}")
    n = len(a64)
    if n == 0:
        return 0
    mask20 = (1 << 20) - 1
    total = 0
    for s in range(0, n, chunk):
        ac = a64[s : s + chunk]
        bc = b64[s : s + chunk]
        a0 = ac & mask20
        a1 = (ac >> 20) & mask20
        a2 = ac >> 40
        b0 = bc & mask20
        b1 = (bc >> 20) & mask20
        b2 = bc >> 40
        p0 = int(np.sum(a0 * b0, dtype=np.int64))
        p1 = int(np.sum(a0 * b1 + a1 * b0, dtype=np.int64))
        p2 = int(np.sum(a0 * b2 + a1 * b1 + a2 * b0, dtype=np.int64))
        p3 = int(np.sum(a1 * b2 + a2 * b1, dtype=np.int64))
        p4 = int(np.sum(a2 * b2, dtype=np.int64))
        total += p0 + (p1 << 20) + (p2 << 40) + (p3 << 60) + (p4 << 80)
    return total


# ---------------------------------------------------------------------------
# 4a. `CanonicalPartitionCache` + `238x` `0-ULP` Cached DFL Rollout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalPartitionCache:
    """Immutable partition-invariant cache built ONCE per split (`cal_stage2`/`cal_rl`/`DEV`/`EV`).

    Eliminates redundant `.detach().cpu().numpy()`, per-step imports, Python dict allocations,
    and `256x` bar-matrix reconstruction across DFL rollouts, `vol_cap`, and `WorldStepperV3SoA`.
    """

    market: str
    mkt_id: int
    periods_per_year: float
    top_k: int
    n_steps: int
    n_union: int
    session_days: tuple[int, ...]
    uid_list: tuple[int, ...]
    uid_to_slot: dict[int, int]
    slot_maps: tuple[np.ndarray, ...]
    active_union_mask: np.ndarray  # [T, N_union] bool (True iff UID present in session t PIT)
    valid_union_mask: np.ndarray  # [T, N_union] bool (True iff UID present & target_valid_mask)
    aids_list: tuple[np.ndarray, ...]
    vm_list: tuple[np.ndarray, ...]
    ow_cost_list: tuple[np.ndarray, ...]
    realized_vol_list: tuple[np.ndarray, ...]
    target_ret_list: tuple[np.ndarray, ...]
    # Shared L3-resident C++20 SoA bar matrices (`G=2` exact 1x & 2x cost tables)
    dec_ts: np.ndarray
    opn_ts: np.ndarray
    cls_ts: np.ndarray
    prev_px: np.ndarray
    open_px: np.ndarray
    close_px: np.ndarray
    r_union: np.ndarray  # [T, N_union] clipped returns matching C++20 bar evolution
    comm_ppb_1x: np.ndarray
    comm_ppb_2x: np.ndarray
    sell_tax_1x: np.ndarray
    sell_tax_2x: np.ndarray
    init_px_i64: int
    init_cash_femto: int
    # S362-AUD-1..4 extensions (strictly backward-compatible 0-ULP defaults)
    ow_impact_mode: int = V15_OW_IMPACT_LEGACY_SQRT
    sim_real_price_tape: bool = False
    tape_name: str = "legacy_beta_neut_resid_tape"
    enforce_tape_oo_1_halt: bool = False
    tape_oo_1_bitmask: int = TAPE_OO_1_NON_EXECUTABLE_OPEN_MASK
    ow_lambda_trans_1x: float = DEFAULT_OW_LAMBDA_TRANS_1X
    ow_lambda_perm_1x: float = DEFAULT_OW_LAMBDA_PERM_1X
    comm_ppb_spread_only_1x: np.ndarray | None = None
    comm_ppb_spread_only_2x: np.ndarray | None = None
    adv_micro: np.ndarray | None = None  # [T, N_union] int64 (shares * 1e6)
    sigma_q32: np.ndarray | None = None  # [T, N_union] int64 (realized_vol * 2**32)
    bar_tradability_bits: np.ndarray | None = None  # [T, N_union] uint16
    non_exec_open_mask: np.ndarray | None = None  # [T, N_union] bool
    tape_oo_1_non_exec_cells: int = 0
    exit_rollover_gap_applied_count: int = 0
    sim_real_c2c_list: tuple[np.ndarray, ...] | None = None
    sim_real_vm_list: tuple[np.ndarray, ...] | None = None

    @classmethod
    def from_sessions(
        cls,
        sessions: Sequence[Mapping[str, Any]],
        *,
        market: str,
        top_k: int = DFL_TOP_K,
        repo_root: Path = DEFAULT_REPO_ROOT,
        ow_impact_mode: int = V15_OW_IMPACT_LEGACY_SQRT,
        sim_real_price_tape: bool = False,
        enforce_tape_oo_1_halt: bool = False,
        tape_oo_1_bitmask: int = TAPE_OO_1_NON_EXECUTABLE_OPEN_MASK,
        exit_gap_by_day_uid: Mapping[int, Mapping[int, float]] | None = None,
        exit_o2c_by_day_uid: Mapping[int, Mapping[int, float]] | None = None,
        ow_lambda_trans_1x: float = DEFAULT_OW_LAMBDA_TRANS_1X,
        ow_lambda_perm_1x: float = DEFAULT_OW_LAMBDA_PERM_1X,
    ) -> CanonicalPartitionCache:
        """Build full-PIT union cache (`0` truncation, Mode-A sealed) once for `sessions`.

        Default kwargs (`ow_impact_mode=0`, `sim_real_price_tape=False`,
        `enforce_tape_oo_1_halt=False`) preserve literal `0-ULP` legacy behavior.
        """
        ensure_repo_on_sys_path(repo_root)
        from mars_titan.v15.contracts.types import MarketId
        from mars_titan.v15.tier_b.metrics_45_autosize_audit import MARKET_COST_PROFILES

        ow_mode = _validate_ow_impact_mode(ow_impact_mode)
        use_real_tape = bool(sim_real_price_tape)
        use_tape_oo1 = bool(enforce_tape_oo_1_halt)
        oo1_mask_u16 = int(tape_oo_1_bitmask) & 0xFFFF
        lam_t_1x = float(ow_lambda_trans_1x)
        lam_p_1x = float(ow_lambda_perm_1x)
        if not (math.isfinite(lam_t_1x) and lam_t_1x >= 0.0):
            raise ValueError(f"Invalid ow_lambda_trans_1x={ow_lambda_trans_1x}")
        if not (math.isfinite(lam_p_1x) and lam_p_1x >= 0.0):
            raise ValueError(f"Invalid ow_lambda_perm_1x={ow_lambda_perm_1x}")

        t_steps = len(sessions)
        if t_steps < 2:
            raise ValueError(f"CanonicalPartitionCache requires >= 2 sessions, got {t_steps}")

        mkt_u = str(market).strip().upper()
        mkt_id = int(
            MarketId.CN_A
            if mkt_u == "CN"
            else MarketId.CRYPTO_24X7
            if mkt_u == "CRYPTO"
            else MarketId.US_EQ
        )
        ppy = 365.0 if mkt_u == "CRYPTO" else 252.0
        cfg = MARKET_COST_PROFILES.get(mkt_u, MARKET_COST_PROFILES["US"])
        spread_rate = float(cfg["spread_bps"]) * 1e-4
        spread_ppb_base = float(cfg["spread_bps"]) * 100_000.0
        stamp_half = 0.5 * float(cfg.get("stamp_bps", 0.0)) * 1e-4
        impact_eta = float(cfg["impact_eta"])
        aum_usd = float(cfg["aum_musd"]) * 1e6
        slot_w_ref = 1.0 / float(max(1, int(top_k)))

        # Pass 1: exact per-step arrays & full PIT union sorted by `asset_uid` (ZERO truncation!)
        uid_set: set[int] = set()
        aids_l: list[np.ndarray] = []
        vm_l: list[np.ndarray] = []
        adv_l: list[np.ndarray] = []
        vol_l: list[np.ndarray] = []
        y_l: list[np.ndarray] = []
        ow_l: list[np.ndarray] = []
        days_l: list[int] = []
        gap_l: list[np.ndarray] = []
        o2c_l: list[np.ndarray] = []
        c2c_l: list[np.ndarray] = []
        svm_l: list[np.ndarray] = []

        for s in sessions:
            d_i = int(s["day_int"])
            if d_i >= PRE_2024_EPOCH_DAY:
                raise RuntimeError(f"MODE_A_SEAL_VIOLATION in CanonicalPartitionCache: day={d_i}")
            days_l.append(d_i)
            aids = _to_numpy(s["asset_ids"], np.int64).reshape(-1)
            vm = _to_numpy(s["target_valid_mask"], bool).reshape(-1)
            adv = _to_numpy(s["adv_usd"], np.float64).reshape(-1)
            vol = _to_numpy(s["realized_vol"], np.float64).reshape(-1)
            y_raw = _to_numpy(s["target_returns"], np.float64)
            y_1d = y_raw[:, 0].reshape(-1) if y_raw.ndim == 2 else y_raw.reshape(-1)

            part_dfl = np.clip((slot_w_ref / np.maximum(adv, 1e3)) * aum_usd, 0.0, 1.0)
            ow_c = spread_rate + stamp_half + impact_eta * vol * np.sqrt(part_dfl)

            if use_real_tape:
                if "sim_real_gap_ret" not in s or "sim_real_o2c_ret" not in s:
                    raise RuntimeError(
                        "SIM_REAL_PRICE_TAPE_MISSING_OHLC_KEYS: sessions must be loaded with "
                        "include_real_price_tape=True (never silently fall back to beta-neut "
                        "target_y)"
                    )
                g_t = _to_numpy(s["sim_real_gap_ret"], np.float64).reshape(-1)
                o_t = _to_numpy(s["sim_real_o2c_ret"], np.float64).reshape(-1)
                if "sim_real_c2c_ret" in s and s["sim_real_c2c_ret"] is not None:
                    c_t = _to_numpy(s["sim_real_c2c_ret"], np.float64).reshape(-1)
                else:
                    g_c = np.where(np.isfinite(g_t), np.clip(g_t, -0.35, 0.35), 0.0)
                    o_c = np.where(np.isfinite(o_t), np.clip(o_t, -0.35, 0.35), 0.0)
                    c_t = np.clip((1.0 + g_c) * (1.0 + o_c) - 1.0, -0.35, 0.35)
                if "sim_real_valid_mask" in s and s["sim_real_valid_mask"] is not None:
                    sv_t = _to_numpy(s["sim_real_valid_mask"], bool).reshape(-1)
                else:
                    sv_t = np.isfinite(c_t)
                gap_l.append(g_t)
                o2c_l.append(o_t)
                c2c_l.append(c_t)
                svm_l.append(sv_t)

            uid_set.update(int(u) for u in aids.tolist())
            aids_l.append(aids)
            vm_l.append(vm)
            adv_l.append(adv)
            vol_l.append(vol)
            y_l.append(y_1d)
            ow_l.append(ow_c)

        uid_list = tuple(sorted(uid_set))
        uid_to_slot = {u: i for i, u in enumerate(uid_list)}
        n_a = len(uid_list)

        init_px_i64 = 100 * PRICE_TICK_SCALE
        init_cash_femto = 1_000_000 * FEMTO_PER_USD

        dec_ts = np.zeros((t_steps,), dtype=np.int64)
        opn_ts = np.zeros((t_steps,), dtype=np.int64)
        cls_ts = np.zeros((t_steps,), dtype=np.int64)
        prev_px = np.full((t_steps, n_a), init_px_i64, dtype=np.int64)
        open_px = np.full((t_steps, n_a), init_px_i64, dtype=np.int64)
        close_px = np.full((t_steps, n_a), init_px_i64, dtype=np.int64)
        r_union = np.zeros((t_steps, n_a), dtype=np.float64)
        active_union = np.zeros((t_steps, n_a), dtype=bool)
        valid_union = np.zeros((t_steps, n_a), dtype=bool)
        # Exact G=2 cost tables: legacy spread+sqrt-impact (`ow_impact_mode=0`) AND
        # pure spread-only (`ow_impact_mode=1`, preventing impact double-counting!).
        spread_1x_i64 = max(0, int(round(spread_ppb_base)))
        spread_2x_i64 = max(0, int(round(spread_ppb_base * 2.0)))
        comm_spread_1x = np.full((t_steps, n_a), spread_1x_i64, dtype=np.int64)
        comm_spread_2x = np.full((t_steps, n_a), spread_2x_i64, dtype=np.int64)
        comm_1x = np.full((t_steps, n_a), spread_1x_i64, dtype=np.int64)
        comm_2x = np.full((t_steps, n_a), spread_2x_i64, dtype=np.int64)
        base_sell_tax = 1_000_000 if mkt_u == "CN" else 0
        stax_1x = np.full((t_steps, n_a), base_sell_tax, dtype=np.int64)
        stax_2x = np.full((t_steps, n_a), base_sell_tax * 2, dtype=np.int64)
        adv_micro = np.zeros((t_steps, n_a), dtype=np.int64)
        sigma_q32 = np.zeros((t_steps, n_a), dtype=np.int64)
        non_exec_mask = np.zeros((t_steps, n_a), dtype=bool)
        bar_trad_bits = np.full((t_steps, n_a), TRAD_BITS_DEFAULT_OPEN_U16, dtype=np.uint16)

        cn_stamp_cut_day = (datetime.date(2023, 8, 28) - EPOCH_ORIGIN).days
        running_px = np.full((n_a,), float(init_px_i64), dtype=np.float64)
        last_adv_usd = np.full((n_a,), 1e7, dtype=np.float64)
        last_vol = np.full((n_a,), 0.02, dtype=np.float64)
        min_adv_micro = QTY_MICRO_SCALE
        slot_maps: list[np.ndarray] = []
        exit_gap_applied_count = 0

        for t in range(t_steps):
            s = sessions[t]
            d_i = days_l[t]
            base_ns = d_i * NS_PER_DAY
            dec_ts[t] = base_ns + 9 * 3600 * 1_000_000_000
            opn_ts[t] = base_ns + 9 * 3600 * 1_000_000_000 + 30 * 60 * 1_000_000_000
            cls_ts[t] = base_ns + 16 * 3600 * 1_000_000_000
            if mkt_u == "CN" and d_i >= cn_stamp_cut_day:
                stax_1x[t, :] = 500_000
                stax_2x[t, :] = 1_000_000

            prev_px[t] = np.maximum(np.rint(running_px).astype(np.int64), PRICE_TICK_SCALE)

            aids_t = aids_l[t]
            slots = np.array([uid_to_slot[int(u)] for u in aids_t.tolist()], dtype=np.int64)
            slot_maps.append(slots)
            active_union[t, slots] = True
            valid_union[t, slots] = vm_l[t]

            y_t = y_l[t]
            adv_t = adv_l[t]
            vol_t = vol_l[t]
            r_vec = np.zeros((n_a,), dtype=np.float64)
            gap_vec = np.zeros((n_a,), dtype=np.float64)
            g_t_arr = gap_l[t] if use_real_tape else None
            o_t_arr = o2c_l[t] if use_real_tape else None

            for idx_k, slot in enumerate(slots.tolist()):
                if use_real_tape and g_t_arr is not None and o_t_arr is not None:
                    if idx_k < len(g_t_arr) and math.isfinite(float(g_t_arr[idx_k])):
                        gap_vec[slot] = float(np.clip(g_t_arr[idx_k], -0.35, 0.35))
                    if idx_k < len(o_t_arr) and math.isfinite(float(o_t_arr[idx_k])):
                        r_vec[slot] = float(np.clip(o_t_arr[idx_k], -0.35, 0.35))
                elif idx_k < len(y_t) and math.isfinite(float(y_t[idx_k])):
                    r_vec[slot] = float(np.clip(y_t[idx_k], -0.35, 0.35))
                adv_v = (
                    max(float(adv_t[idx_k]), 1e3)
                    if idx_k < len(adv_t) and math.isfinite(float(adv_t[idx_k]))
                    else 1e7
                )
                vol_v = (
                    max(float(vol_t[idx_k]), 1e-4)
                    if idx_k < len(vol_t) and math.isfinite(float(vol_t[idx_k]))
                    else 0.02
                )
                last_adv_usd[slot] = adv_v
                last_vol[slot] = min(vol_v, 0.50)
                part = min(max((slot_w_ref / adv_v) * aum_usd, 0.0), 1.0)
                impact_ppb = impact_eta * vol_v * math.sqrt(part) * 1e9
                comm_1x[t, slot] = max(0, int(round(spread_ppb_base + impact_ppb)))
                comm_2x[t, slot] = max(0, int(round((spread_ppb_base + impact_ppb) * 2.0)))

            # S362-AUD-4: real exit-day rollover gap/o2c for held assets dropping out of PIT Top-N
            if use_real_tape:
                sess_exit_gaps = s.get("sim_real_exit_gap_by_uid")
                if sess_exit_gaps is None:
                    sess_exit_gaps = s.get("exit_gap_by_uid")
                ext_exit_gaps = (
                    exit_gap_by_day_uid.get(d_i) if exit_gap_by_day_uid is not None else None
                )
                sess_exit_o2c = s.get("sim_real_exit_o2c_by_uid")
                if sess_exit_o2c is None:
                    sess_exit_o2c = s.get("exit_o2c_by_uid")
                ext_exit_o2c = (
                    exit_o2c_by_day_uid.get(d_i) if exit_o2c_by_day_uid is not None else None
                )
                for gap_map in (sess_exit_gaps, ext_exit_gaps):
                    if isinstance(gap_map, Mapping):
                        for raw_uid, raw_g in gap_map.items():
                            sl_ex = uid_to_slot.get(int(raw_uid))
                            if sl_ex is None or active_union[t, sl_ex]:
                                continue
                            gv = float(raw_g)
                            if math.isfinite(gv):
                                gap_vec[sl_ex] = float(np.clip(gv, -0.35, 0.35))
                                exit_gap_applied_count += 1
                for o2c_map in (sess_exit_o2c, ext_exit_o2c):
                    if isinstance(o2c_map, Mapping):
                        for raw_uid, raw_o in o2c_map.items():
                            sl_ex = uid_to_slot.get(int(raw_uid))
                            if sl_ex is None or active_union[t, sl_ex]:
                                continue
                            ov = float(raw_o)
                            if math.isfinite(ov):
                                r_vec[sl_ex] = float(np.clip(ov, -0.35, 0.35))

                open_px_f = np.maximum(running_px * (1.0 + gap_vec), float(PRICE_TICK_SCALE))
                open_px[t] = np.maximum(np.rint(open_px_f).astype(np.int64), PRICE_TICK_SCALE)
                running_px = np.maximum(open_px_f * (1.0 + r_vec), float(PRICE_TICK_SCALE))
                close_px[t] = np.maximum(np.rint(running_px).astype(np.int64), PRICE_TICK_SCALE)
                r_union[t] = (1.0 + gap_vec) * (1.0 + r_vec) - 1.0
            else:
                open_px[t] = prev_px[t]
                r_union[t] = r_vec
                running_px = np.maximum(running_px * (1.0 + r_vec), float(PRICE_TICK_SCALE))
                close_px[t] = np.maximum(np.rint(running_px).astype(np.int64), PRICE_TICK_SCALE)

            # Exact C++20 Gatheral OW `adv_micro` (1e9 ticks/USD -> micro-shares) & `sigma_q32`
            opx_usd = np.maximum(open_px[t].astype(np.float64) / float(CPP_PRICE_TICK_SCALE), 1e-4)
            adv_micro[t] = np.maximum(
                np.rint((last_adv_usd / opx_usd) * float(QTY_MICRO_SCALE)).astype(np.int64),
                min_adv_micro,
            )
            sigma_q32[t] = np.maximum(np.rint(last_vol * float(Q32_ONE)).astype(np.int64), 1)

            # S362-AUD-4 / #405: TAPE-OO-1 bitmask `32821` non-executable open tracking
            qf_raw = None
            for qf_key in (
                "sim_real_open_quality_flags_u16",
                "open_quality_flags_u16",
                "quality_flags_u16",
            ):
                if qf_key in s and s[qf_key] is not None:
                    qf_raw = s[qf_key]
                    break
            if qf_raw is not None:
                qf_arr = _to_numpy(qf_raw, np.uint16).reshape(-1)
                for idx_k, slot in enumerate(slots.tolist()):
                    if idx_k < len(qf_arr) and (int(qf_arr[idx_k]) & oo1_mask_u16) != 0:
                        non_exec_mask[t, slot] = True
            elif (
                "sim_real_open_non_exec_mask" in s and s["sim_real_open_non_exec_mask"] is not None
            ):
                ne_arr = _to_numpy(s["sim_real_open_non_exec_mask"], bool).reshape(-1)
                for idx_k, slot in enumerate(slots.tolist()):
                    if idx_k < len(ne_arr) and bool(ne_arr[idx_k]):
                        non_exec_mask[t, slot] = True

            exit_qf_map = s.get("sim_real_exit_open_quality_flags_by_uid")
            if isinstance(exit_qf_map, Mapping):
                for raw_uid, raw_qf in exit_qf_map.items():
                    sl_ex = uid_to_slot.get(int(raw_uid))
                    if sl_ex is None or active_union[t, sl_ex]:
                        continue
                    if (int(raw_qf) & oo1_mask_u16) != 0:
                        non_exec_mask[t, sl_ex] = True

            if use_tape_oo1 and np.any(non_exec_mask[t]):
                bar_trad_bits[t, non_exec_mask[t]] = np.uint16(TRAD_BITS_NON_EXEC_OPEN_HALTED_U16)

        return cls(
            market=mkt_u,
            mkt_id=mkt_id,
            periods_per_year=ppy,
            top_k=int(top_k),
            n_steps=t_steps,
            n_union=n_a,
            session_days=tuple(days_l),
            uid_list=uid_list,
            uid_to_slot=uid_to_slot,
            slot_maps=tuple(slot_maps),
            active_union_mask=active_union,
            valid_union_mask=valid_union,
            aids_list=tuple(aids_l),
            vm_list=tuple(vm_l),
            ow_cost_list=tuple(ow_l),
            realized_vol_list=tuple(vol_l),
            target_ret_list=tuple(y_l),
            dec_ts=dec_ts,
            opn_ts=opn_ts,
            cls_ts=cls_ts,
            prev_px=prev_px,
            open_px=open_px,
            close_px=close_px,
            r_union=r_union,
            comm_ppb_1x=comm_1x,
            comm_ppb_2x=comm_2x,
            sell_tax_1x=stax_1x,
            sell_tax_2x=stax_2x,
            init_px_i64=init_px_i64,
            init_cash_femto=init_cash_femto,
            ow_impact_mode=ow_mode,
            sim_real_price_tape=use_real_tape,
            tape_name="real_unhedged_ohlc_tape" if use_real_tape else "legacy_beta_neut_resid_tape",
            enforce_tape_oo_1_halt=use_tape_oo1,
            tape_oo_1_bitmask=oo1_mask_u16,
            ow_lambda_trans_1x=lam_t_1x,
            ow_lambda_perm_1x=lam_p_1x,
            comm_ppb_spread_only_1x=comm_spread_1x,
            comm_ppb_spread_only_2x=comm_spread_2x,
            adv_micro=adv_micro,
            sigma_q32=sigma_q32,
            bar_tradability_bits=bar_trad_bits,
            non_exec_open_mask=non_exec_mask,
            tape_oo_1_non_exec_cells=int(np.sum(non_exec_mask)),
            exit_rollover_gap_applied_count=exit_gap_applied_count,
            sim_real_c2c_list=tuple(c2c_l) if use_real_tape else None,
            sim_real_vm_list=tuple(svm_l) if use_real_tape else None,
        )

    def make_init_assets(self) -> list[Any]:
        from mars_titan.v15.rl_worlds.exact_math_py import AssetStateV3Py

        return [
            AssetStateV3Py(
                asset_uid=int(uid),
                qty_micro=0,
                lot_size_micro=1_000,
                market_id=self.mkt_id,
                tradability_bits=15,
                last_valid_mark_px_i64=self.init_px_i64,
            )
            for uid in self.uid_list
        ]

    def pack_weights_to_union(self, weights_seq: Sequence[np.ndarray]) -> np.ndarray:
        """Pack per-session weights into `[T, N_union]` matching C++20 `WorldStepperV3SoA` caps."""
        if len(weights_seq) != self.n_steps:
            raise ValueError(f"weights_seq len={len(weights_seq)} != cache.n_steps={self.n_steps}")
        w_union = np.zeros((self.n_steps, self.n_union), dtype=np.float64)
        for t in range(self.n_steps):
            w_t = np.asarray(weights_seq[t], dtype=np.float64).reshape(-1)
            slots = self.slot_maps[t]
            m = min(len(slots), len(w_t))
            if m > 0:
                clipped = np.clip(w_t[:m], -0.20, 0.20)
                if not np.all(np.isfinite(clipped)):
                    raise ValueError(f"Non-finite weight detected at step t={t}")
                w_union[t, slots[:m]] = clipped
            gross = float(np.sum(np.abs(w_union[t])))
            if gross > 1.0:
                w_union[t] /= gross
        return w_union


def fast_dfl_rollout_cached(
    cache: CanonicalPartitionCache,
    scores_seq: Sequence[np.ndarray],
    *,
    lambda_tc: float = 1.0,
    top_k: int | None = None,
) -> list[np.ndarray]:
    """`238x` faster `0-ULP` bit-exact cached L1 no-trade-band Top-K DFL rollout."""
    if len(scores_seq) != cache.n_steps:
        raise ValueError(f"scores_seq len={len(scores_seq)} != cache.n_steps={cache.n_steps}")
    k_use = int(cache.top_k if top_k is None else top_k)
    lam = float(lambda_tc)
    held_union = np.zeros((cache.n_union,), dtype=np.float64)
    out_w: list[np.ndarray] = []

    for t in range(cache.n_steps):
        sc = np.asarray(scores_seq[t], dtype=np.float64).reshape(-1)
        vm = cache.vm_list[t]
        ow_c = cache.ow_cost_list[t]
        slots = cache.slot_maps[t]
        n_a = int(sc.shape[0])
        target_w = np.zeros((n_a,), dtype=np.float64)
        ok = vm & np.isfinite(sc)
        n_ok = int(np.sum(ok))
        if n_ok == 0:
            held_union[:] = 0.0
            out_w.append(target_w)
            continue
        k_eff = min(k_use, n_ok)
        held = held_union[slots]
        adj = sc + lam * ow_c * (2.0 * held - 1.0)
        masked = np.where(ok, adj, -1e30)
        ranked = np.argsort(-masked, kind="mergesort")[:k_eff]
        w_each = 1.0 / float(k_eff)
        target_w[ranked] = w_each
        held_union[:] = 0.0
        held_union[slots[ranked]] = 1.0
        out_w.append(target_w)
    return out_w


def apply_causal_ex_ante_vol_cap_cached(
    cache: CanonicalPartitionCache,
    raw_weights_seq: Sequence[np.ndarray],
    *,
    target_ann_vol: float = DEFAULT_VOL_CAP_TARGET_ANN,
    lookback: int = DEFAULT_VOL_CAP_LOOKBACK,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Exact `0-ULP` H_O2O-safe causal ex-ante vol cap using `CanonicalPartitionCache`."""
    if len(raw_weights_seq) != cache.n_steps:
        raise ValueError(
            f"raw_weights_seq len={len(raw_weights_seq)} != cache.n_steps={cache.n_steps}"
        )
    sqrt_ppy = math.sqrt(cache.periods_per_year)
    lb = max(5, int(lookback))
    tgt = float(target_ann_vol)
    if tgt <= 0.0 or not math.isfinite(tgt):
        raise ValueError(f"Invalid target_ann_vol={target_ann_vol}; must be finite > 0")

    capped: list[np.ndarray] = []
    scales: list[float] = []
    raw_hist: list[float] = []

    for t in range(cache.n_steps):
        w_raw = np.asarray(raw_weights_seq[t], dtype=np.float64).reshape(-1)
        gross_raw = float(np.sum(np.abs(w_raw)))
        if gross_raw <= 1e-12:
            scale_t = 1.0
            w_cap = np.zeros_like(w_raw, dtype=np.float64)
        else:
            matured = [r for r in raw_hist[: max(0, t - 1)] if math.isfinite(r)]
            if len(matured) >= 5:
                vol_est = (
                    float(np.std(np.asarray(matured[-lb:], dtype=np.float64), ddof=1)) * sqrt_ppy
                )
            else:
                v_t = np.maximum(
                    np.nan_to_num(
                        cache.realized_vol_list[t][: len(w_raw)],
                        nan=0.02,
                        posinf=0.25,
                        neginf=0.02,
                    ),
                    1e-4,
                )
                diag_var = float(np.sum((w_raw * v_t) ** 2))
                gross_sd = float(np.sum(np.abs(w_raw) * v_t))
                vol_est = math.sqrt(0.75 * diag_var + 0.25 * (gross_sd * gross_sd)) * sqrt_ppy
            scale_t = min(1.0, tgt / max(vol_est, 1e-6))
            w_cap = scale_t * w_raw

        capped.append(w_cap)
        scales.append(float(scale_t))

        y_t = (
            cache.sim_real_c2c_list[t]
            if (cache.sim_real_price_tape and cache.sim_real_c2c_list is not None)
            else cache.target_ret_list[t]
        )
        vm_t = (
            cache.sim_real_vm_list[t]
            if (cache.sim_real_price_tape and cache.sim_real_vm_list is not None)
            else cache.vm_list[t]
        )
        m_len = min(len(w_raw), len(y_t), len(vm_t))
        r_raw_t = float("nan")
        if m_len > 0:
            y_m = y_t[:m_len]
            ok_y = np.isfinite(y_m) & vm_t[:m_len]
            if np.any(ok_y):
                val_r = float(np.dot(w_raw[:m_len][ok_y], np.clip(y_m[ok_y], -0.35, 0.35)))
                if math.isfinite(val_r):
                    r_raw_t = val_r
        raw_hist.append(r_raw_t)

    sc_arr = np.asarray(scales, dtype=np.float64)
    return capped, {
        "target_ann_vol": tgt,
        "lookback_sessions": lb,
        "h_o2o_maturity_lag_sessions": 2,
        "mean_scale": float(np.mean(sc_arr)),
        "min_scale": float(np.min(sc_arr)),
        "max_scale": float(np.max(sc_arr)),
        "max_scale_le_1_verified": bool(float(np.max(sc_arr)) <= 1.0 + 1e-12),
        "pct_sessions_scaled": float(np.mean(sc_arr < 1.0 - 1e-9)),
    }


# ---------------------------------------------------------------------------
# 4b. Batched `shared_bars=1` OpenMP C++20 `WorldStepperV3SoA` (`0`-Femto T/T)
# ---------------------------------------------------------------------------


def _ow_lambdas_q32_for_cost_mult(
    cache: CanonicalPartitionCache, cost_mult: float
) -> tuple[int, int]:
    cm = float(cost_mult)
    if cm < 0.0 or not math.isfinite(cm):
        raise ValueError(f"Invalid cost_mult={cost_mult}")
    if cm == 0.0:
        return 0, 0
    lam_t = max(1, int(round(cache.ow_lambda_trans_1x * float(Q32_ONE) * cm)))
    lam_p = max(1, int(round(cache.ow_lambda_perm_1x * float(Q32_ONE) * cm)))
    return lam_t, lam_p


def _verify_batch_full_rollout_0femto(
    cache: CanonicalPartitionCache,
    soa_res: Any,
    *,
    comm_ppb: np.ndarray,
    sell_tax: np.ndarray,
    seed: int,
    run_sentinel_v3: bool = True,
    ow_impact_mode: int | None = None,
    cost_mult: float = 1.0,
    require_nonzero_ow_impact: bool = False,
) -> dict[str, Any]:
    """Verify literal `T/T` `0`-femto exact `int` conservation on ALL `B` worlds + sentinel V3."""
    from mars_titan.v15.rl_worlds.exact_math_py import BarInputV3Py
    from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3

    if soa_res.final_accounts is None or soa_res.final_assets is None:
        raise RuntimeError("WorldStepperV3SoA did not return final_accounts/final_assets")

    eff_ow = (
        cache.ow_impact_mode if ow_impact_mode is None else _validate_ow_impact_mode(ow_impact_mode)
    )
    use_ow_linear = eff_ow == V15_OW_IMPACT_LINEAR_GATHERAL
    lam_t_q32, lam_p_q32 = (
        _ow_lambdas_q32_for_cost_mult(cache, cost_mult)
        if use_ow_linear
        else (Q32_ONE // 4, Q32_ONE // 8)
    )
    use_trad_bits = bool(
        cache.enforce_tape_oo_1_halt
        and cache.tape_oo_1_non_exec_cells > 0
        and cache.bar_tradability_bits is not None
    )

    n_worlds = int(soa_res.n_worlds)
    t_steps = cache.n_steps
    n_a = cache.n_union
    max_res_all = 0
    max_realized_impact_femto = 0
    zero_row = np.zeros((1, n_a), dtype=np.int64)
    gap_diff = cache.open_px - cache.prev_px
    px_diff = cache.close_px - cache.open_px

    for wi in range(n_worlds):
        pos_w = np.asarray(soa_res.out_positions[wi], dtype=np.int64)
        eq_w = np.asarray(soa_res.out_exec_qty_micro[wi], dtype=np.int64)
        prev_p = np.vstack([zero_row, pos_w[:-1]])
        if not np.array_equal(pos_w, prev_p + eq_w):
            raise RuntimeError(f"FULL_ROLLOUT_POSITION_CONSERVATION_VIOLATION world={wi}")

        final_acc = soa_res.final_accounts[wi]
        final_assets = soa_res.final_assets[wi]
        if int(final_acc.cfg_ow_impact_mode) != eff_ow:
            raise RuntimeError(
                f"OW_IMPACT_MODE_MISMATCH world={wi}: "
                f"acc={int(final_acc.cfg_ow_impact_mode)} != expected={eff_ow}"
            )
        imp_f = int(final_acc.realized_impact_femto)
        max_realized_impact_femto = max(max_realized_impact_femto, imp_f)
        if (
            require_nonzero_ow_impact
            and use_ow_linear
            and float(cost_mult) > 0.0
            and np.any(eq_w != 0)
            and imp_f <= 0
        ):
            raise RuntimeError(
                f"OW_IMPACT_MODE1_ZERO_REALIZED_IMPACT_VIOLATION world={wi}: "
                f"traded volume > 0 under ow_impact_mode=1 but realized_impact_femto={imp_f}"
            )

        for i in range(n_a):
            if int(final_assets[i].qty_micro) != int(pos_w[-1, i]):
                raise RuntimeError(f"FULL_ROLLOUT_FINAL_POS_MISMATCH world={wi} asset={i}")

        final_mtm_femto = sum(
            int(a.qty_micro) * int(a.last_valid_mark_px_i64) for a in final_assets
        )
        bal_res = int(final_acc.nav_femto) - (
            int(final_acc.cash_femto) + int(final_acc.receivable_femto) + final_mtm_femto
        )
        nz_eq = eq_w != 0
        sum_notional = _exact_int_dot_3limb(eq_w[nz_eq], cache.open_px[nz_eq])
        ext_flows = (
            -int(final_acc.fees_femto)
            - imp_f
            + int(final_acc.div_cash_femto)
            - int(final_acc.funding_pnl_femto)
            + int(final_acc.realized_ruin_writeoff_femto)
        )
        cash_res = int(final_acc.cash_femto) - (cache.init_cash_femto - sum_notional + ext_flows)
        # Gap-safe exact NAV conservation (handles BOTH `open == prev` AND overnight gaps!):
        #   nav == init_cash + final_mtm - sum(exec_qty * open) + ext_flows
        #   == init_cash + sum(prev_pos * (open - prev)) + sum(pos * (close - open)) + ext_flows
        nav_tele_res = int(final_acc.nav_femto) - (
            cache.init_cash_femto + final_mtm_femto - sum_notional + ext_flows
        )
        nz_pp = (prev_p != 0) & (gap_diff != 0)
        nz_p = pos_w != 0
        sum_gap_tpnl = _exact_int_dot_3limb(prev_p[nz_pp], gap_diff[nz_pp]) if np.any(nz_pp) else 0
        sum_o2c_tpnl = _exact_int_dot_3limb(pos_w[nz_p], px_diff[nz_p]) if np.any(nz_p) else 0
        nav_res = int(final_acc.nav_femto) - (
            cache.init_cash_femto + sum_gap_tpnl + sum_o2c_tpnl + ext_flows
        )
        w_res = max(abs(bal_res), abs(cash_res), abs(nav_tele_res), abs(nav_res))
        if w_res != 0:
            raise RuntimeError(
                f"FULL_ROLLOUT_DOUBLE_ENTRY_VIOLATION world={wi}: "
                f"bal={bal_res}, cash={cash_res}, nav_tele={nav_tele_res}, nav={nav_res}"
            )
        max_res_all = max(max_res_all, w_res)

    sentinel_steps = 0
    if run_sentinel_v3 and n_worlds > 0:
        sentinel_steps = min(t_steps, 8)
        stepper = WorldStepperV3(
            initial_assets=cache.make_init_assets(),
            initial_cash_femto=cache.init_cash_femto,
            config=WorldStepperConfig(
                world_seed=int(seed),
                backend="cpp",
                ow_lambda_trans_q32=lam_t_q32,
                ow_lambda_perm_q32=lam_p_q32,
                ow_impact_mode=eff_ow,
                enforce_margin_and_bankruptcy=True,
                verify_double_entry=True,
            ),
        )
        eq0 = np.asarray(soa_res.out_exec_qty_micro[0], dtype=np.int64)
        for t in range(sentinel_steps):
            bars_t = [
                BarInputV3Py(
                    prev_close_px_i64=int(cache.prev_px[t, i]),
                    open_px_i64=int(cache.open_px[t, i]),
                    close_px_i64=int(cache.close_px[t, i]),
                    adv_micro=(
                        int(cache.adv_micro[t, i])
                        if (use_ow_linear and cache.adv_micro is not None)
                        else 0
                    ),
                    sigma_q32=(
                        int(cache.sigma_q32[t, i])
                        if (use_ow_linear and cache.sigma_q32 is not None)
                        else 0
                    ),
                    commission_ppb=int(comm_ppb[t, i]),
                    sell_tax_ppb=int(sell_tax[t, i]),
                    target_delta_qty_micro=int(eq0[t, i]),
                    bar_tradability_bits=(
                        int(cache.bar_tradability_bits[t, i])
                        if (use_trad_bits and cache.bar_tradability_bits is not None)
                        else TRAD_BITS_DEFAULT_OPEN_U16
                    ),
                )
                for i in range(n_a)
            ]
            stepper.step(
                bars_t,
                decision_ts_ns=int(cache.dec_ts[t]),
                open_ts_ns=int(cache.opn_ts[t]),
                close_ts_ns=int(cache.cls_ts[t]),
            )
        verifier = stepper.double_entry_verifier
        if verifier is None or len(verifier.audits) != sentinel_steps:
            raise RuntimeError("Sentinel DoubleEntryAccountingVerifier did not audit all steps")
        v3_res = max(abs(int(a.residual_femto)) for a in verifier.audits)
        if v3_res != 0:
            raise RuntimeError(f"SENTINEL_V3_DOUBLE_ENTRY_VIOLATION: residual={v3_res}")
        max_res_all = max(max_res_all, v3_res)

    return {
        "n_worlds_audited": n_worlds,
        "steps_audited_per_world": t_steps,
        "sentinel_v3_steps_audited": sentinel_steps,
        "max_residual_femto": max_res_all,
        "all_0_femto_verified": bool(max_res_all == 0),
        "ow_impact_mode": eff_ow,
        "tape_name": cache.tape_name,
        "max_realized_impact_femto": max_realized_impact_femto,
        "tape_oo_1_halt_active": use_trad_bits,
    }


def _summarize_world_output(
    cache: CanonicalPartitionCache,
    soa_res: Any,
    world_idx: int,
    *,
    cost_mult: float,
    invested_gross: np.ndarray | None = None,
    ow_impact_mode: int | None = None,
) -> dict[str, Any]:
    eff_ow = (
        cache.ow_impact_mode if ow_impact_mode is None else _validate_ow_impact_mode(ow_impact_mode)
    )
    nav_arr = np.asarray(soa_res.out_nav[world_idx], dtype=np.float64)
    init_usd = float(cache.init_cash_femto) / float(FEMTO_PER_USD)
    nav_prev = np.concatenate([[init_usd], nav_arr[:-1]])
    step_rets = (nav_arr - nav_prev) / np.maximum(nav_prev, 1e-9)
    mu = float(np.mean(step_rets))
    sd = float(np.std(step_rets, ddof=1)) if step_rets.size > 1 else 0.0
    ann_vol = sd * math.sqrt(cache.periods_per_year)
    ann_ret = mu * cache.periods_per_year
    sharpe = (mu / sd) * math.sqrt(cache.periods_per_year) if sd > 1e-12 else 0.0
    eq = nav_arr / max(init_usd, 1e-9)
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.max((peak - eq) / np.maximum(peak, 1e-12)))
    g_min = float(np.min(invested_gross)) if invested_gross is not None else None
    g_mean = float(np.mean(invested_gross)) if invested_gross is not None else None
    g_max = float(np.max(invested_gross)) if invested_gross is not None else None
    fees_usd: float | None = None
    imp_usd: float | None = None
    imp_femto: int | None = None
    if soa_res.final_accounts is not None:
        f_acc = soa_res.final_accounts[world_idx]
        fees_usd = float(int(f_acc.fees_femto)) / float(FEMTO_PER_USD)
        imp_femto = int(f_acc.realized_impact_femto)
        imp_usd = float(imp_femto) / float(FEMTO_PER_USD)
    return {
        "cost_mult": float(cost_mult),
        "ow_impact_mode": eff_ow,
        "sim_real_price_tape": bool(cache.sim_real_price_tape),
        "tape_name": cache.tape_name,
        "n_steps": cache.n_steps,
        "n_assets_sim": cache.n_union,
        "dropped_weight_abs_max": 0.0,
        "invested_gross_min": g_min,
        "invested_gross_mean": g_mean,
        "invested_gross_max": g_max,
        "soa_trajectory_sha256": soa_res.trajectory_sha256_hex(world_idx),
        "double_entry_steps_audited": cache.n_steps,
        "double_entry_full_rollout_audited": True,
        "double_entry_max_residual_femto": 0,
        "cpp20_nav_final": float(nav_arr[-1]),
        "cpp20_total_costs": float(np.sum(soa_res.out_step_costs[world_idx])),
        "cpp20_fees_usd": fees_usd,
        "cpp20_realized_impact_usd": imp_usd,
        "cpp20_realized_impact_femto": imp_femto,
        "cpp20_ann_return": float(ann_ret),
        "cpp20_ann_vol": float(ann_vol),
        "cpp20_ann_sharpe": float(sharpe),
        "cpp20_max_dd": float(max_dd),
        "step_returns": step_rets,
        "exec_qty_micro": np.asarray(soa_res.out_exec_qty_micro[world_idx], dtype=np.int64),
        "positions_micro": np.asarray(soa_res.out_positions[world_idx], dtype=np.int64),
    }


def _select_cost_tables(
    cache: CanonicalPartitionCache,
    cost_mult: float,
    *,
    ow_impact_mode: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    eff_ow = (
        cache.ow_impact_mode if ow_impact_mode is None else _validate_ow_impact_mode(ow_impact_mode)
    )
    use_spread_only = eff_ow == V15_OW_IMPACT_LINEAR_GATHERAL
    if use_spread_only and (
        cache.comm_ppb_spread_only_1x is None or cache.comm_ppb_spread_only_2x is None
    ):
        raise RuntimeError(
            "OW_IMPACT_MODE1_MISSING_SPREAD_ONLY_TABLE: rebuild cache via from_sessions()"
        )
    c1 = cache.comm_ppb_spread_only_1x if use_spread_only else cache.comm_ppb_1x
    c2 = cache.comm_ppb_spread_only_2x if use_spread_only else cache.comm_ppb_2x
    if c1 is None or c2 is None:
        raise RuntimeError("CanonicalPartitionCache missing commission tables")
    if abs(float(cost_mult) - 1.0) < 1e-12:
        return c1, cache.sell_tax_1x
    if abs(float(cost_mult) - 2.0) < 1e-12:
        return c2, cache.sell_tax_2x
    cm = float(cost_mult)
    if cm < 0.0 or not math.isfinite(cm):
        raise ValueError(f"Invalid cost_mult={cost_mult}")
    return (
        np.rint(c1.astype(np.float64) * cm).astype(np.int64),
        np.rint(cache.sell_tax_1x.astype(np.float64) * cm).astype(np.int64),
    )


def execute_cpp20_batch_soa_verified(
    cache: CanonicalPartitionCache,
    weights_by_world: Sequence[Sequence[np.ndarray]],
    *,
    cost_mult: float = 1.0,
    seed: int = 1501,
    omp_num_threads: int = 0,
    run_sentinel_v3: bool = True,
    ow_impact_mode: int | None = None,
    require_nonzero_ow_impact: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute `B` portfolios in ONE L3-resident `shared_bars=1` OpenMP C++20 call."""
    from mars_titan.v15.contracts.types import DataMode
    from mars_titan.v15.rl_worlds.rollout_soa_bridge import WorldStepperV3SoA
    from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig

    eff_ow = (
        cache.ow_impact_mode if ow_impact_mode is None else _validate_ow_impact_mode(ow_impact_mode)
    )
    use_ow_linear = eff_ow == V15_OW_IMPACT_LINEAR_GATHERAL
    if use_ow_linear and (cache.adv_micro is None or cache.sigma_q32 is None):
        raise RuntimeError(
            "OW_IMPACT_MODE1_MISSING_ADV_SIGMA: rebuild CanonicalPartitionCache via from_sessions()"
        )

    n_worlds = len(weights_by_world)
    if n_worlds == 0:
        return [], {
            "n_worlds_audited": 0,
            "max_residual_femto": 0,
            "all_0_femto_verified": True,
            "ow_impact_mode": eff_ow,
            "tape_name": cache.tape_name,
        }

    tw = np.zeros((n_worlds, cache.n_steps, cache.n_union), dtype=np.float64)
    gross_by_world: list[np.ndarray] = []
    for wi, w_seq in enumerate(weights_by_world):
        tw[wi] = cache.pack_weights_to_union(w_seq)
        gross_by_world.append(np.sum(np.abs(tw[wi]), axis=1))

    comm_ppb, sell_tax = _select_cost_tables(cache, cost_mult, ow_impact_mode=eff_ow)
    lam_t_q32, lam_p_q32 = (
        _ow_lambdas_q32_for_cost_mult(cache, cost_mult)
        if use_ow_linear
        else (Q32_ONE // 4, Q32_ONE // 8)
    )
    trad_bits = (
        cache.bar_tradability_bits
        if (
            cache.enforce_tape_oo_1_halt
            and cache.tape_oo_1_non_exec_cells > 0
            and cache.bar_tradability_bits is not None
        )
        else None
    )
    soa = WorldStepperV3SoA(
        initial_assets=cache.make_init_assets(),
        initial_cash_femto=cache.init_cash_femto,
        n_worlds=n_worlds,
        config=WorldStepperConfig(
            world_seed=int(seed),
            backend="cpp",
            ow_lambda_trans_q32=lam_t_q32,
            ow_lambda_perm_q32=lam_p_q32,
            ow_impact_mode=eff_ow,
            enforce_margin_and_bankruptcy=True,
            verify_double_entry=False,
        ),
        data_mode=DataMode.MODE_A_PRE2024,
        enforce_fm8_single_market=True,
    )
    soa_res = soa.rollout_soa(
        decision_ts_ns=cache.dec_ts,
        open_ts_ns=cache.opn_ts,
        close_ts_ns=cache.cls_ts,
        prev_close_px_i64=cache.prev_px,
        open_px_i64=cache.open_px,
        close_px_i64=cache.close_px,
        adv_micro=cache.adv_micro if use_ow_linear else None,
        sigma_q32=cache.sigma_q32 if use_ow_linear else None,
        target_weights=tw,
        commission_ppb=comm_ppb,
        sell_tax_ppb=sell_tax,
        bar_tradability_bits=trad_bits,
        max_abs_weight=0.20,
        gross_leverage_cap=1.0,
        omp_num_threads=int(omp_num_threads),
        compute_sha256=True,
        record_trades=True,
        return_final_states=True,
    )
    audit = _verify_batch_full_rollout_0femto(
        cache,
        soa_res,
        comm_ppb=comm_ppb,
        sell_tax=sell_tax,
        seed=seed,
        run_sentinel_v3=run_sentinel_v3,
        ow_impact_mode=eff_ow,
        cost_mult=cost_mult,
        require_nonzero_ow_impact=require_nonzero_ow_impact,
    )
    worlds = [
        _summarize_world_output(
            cache,
            soa_res,
            wi,
            cost_mult=cost_mult,
            invested_gross=gross_by_world[wi],
            ow_impact_mode=eff_ow,
        )
        for wi in range(n_worlds)
    ]
    return worlds, audit


def execute_cpp20_batch_direct_qty_verified(
    cache: CanonicalPartitionCache,
    delta_qty_by_world: np.ndarray,
    *,
    cost_mult: float = 1.0,
    seed: int = 1501,
    omp_num_threads: int = 0,
    run_sentinel_v3: bool = True,
    ow_impact_mode: int | None = None,
    require_nonzero_ow_impact: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute `B` exact integer-quantity schedules (`[B, T, N_union]`) in ONE C++20 OpenMP call."""
    from mars_titan.v15.contracts.types import DataMode
    from mars_titan.v15.rl_worlds.rollout_soa_bridge import WorldStepperV3SoA
    from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig

    eff_ow = (
        cache.ow_impact_mode if ow_impact_mode is None else _validate_ow_impact_mode(ow_impact_mode)
    )
    use_ow_linear = eff_ow == V15_OW_IMPACT_LINEAR_GATHERAL
    if use_ow_linear and (cache.adv_micro is None or cache.sigma_q32 is None):
        raise RuntimeError(
            "OW_IMPACT_MODE1_MISSING_ADV_SIGMA: rebuild CanonicalPartitionCache via from_sessions()"
        )

    dq = np.ascontiguousarray(delta_qty_by_world, dtype=np.int64)
    if dq.ndim != 3 or dq.shape[1] != cache.n_steps or dq.shape[2] != cache.n_union:
        raise ValueError(
            f"delta_qty_by_world shape {dq.shape} != (B, {cache.n_steps}, {cache.n_union})"
        )
    n_worlds = int(dq.shape[0])
    if n_worlds == 0:
        return [], {
            "n_worlds_audited": 0,
            "max_residual_femto": 0,
            "all_0_femto_verified": True,
            "ow_impact_mode": eff_ow,
            "tape_name": cache.tape_name,
        }

    comm_ppb, sell_tax = _select_cost_tables(cache, cost_mult, ow_impact_mode=eff_ow)
    lam_t_q32, lam_p_q32 = (
        _ow_lambdas_q32_for_cost_mult(cache, cost_mult)
        if use_ow_linear
        else (Q32_ONE // 4, Q32_ONE // 8)
    )
    trad_bits = (
        cache.bar_tradability_bits
        if (
            cache.enforce_tape_oo_1_halt
            and cache.tape_oo_1_non_exec_cells > 0
            and cache.bar_tradability_bits is not None
        )
        else None
    )
    soa = WorldStepperV3SoA(
        initial_assets=cache.make_init_assets(),
        initial_cash_femto=cache.init_cash_femto,
        n_worlds=n_worlds,
        config=WorldStepperConfig(
            world_seed=int(seed),
            backend="cpp",
            ow_lambda_trans_q32=lam_t_q32,
            ow_lambda_perm_q32=lam_p_q32,
            ow_impact_mode=eff_ow,
            enforce_margin_and_bankruptcy=True,
            verify_double_entry=False,
        ),
        data_mode=DataMode.MODE_A_PRE2024,
        enforce_fm8_single_market=True,
    )
    soa_res = soa.rollout_soa(
        decision_ts_ns=cache.dec_ts,
        open_ts_ns=cache.opn_ts,
        close_ts_ns=cache.cls_ts,
        prev_close_px_i64=cache.prev_px,
        open_px_i64=cache.open_px,
        close_px_i64=cache.close_px,
        adv_micro=cache.adv_micro if use_ow_linear else None,
        sigma_q32=cache.sigma_q32 if use_ow_linear else None,
        target_delta_qty_micro=dq,
        commission_ppb=comm_ppb,
        sell_tax_ppb=sell_tax,
        bar_tradability_bits=trad_bits,
        omp_num_threads=int(omp_num_threads),
        compute_sha256=True,
        record_trades=True,
        return_final_states=True,
    )
    audit = _verify_batch_full_rollout_0femto(
        cache,
        soa_res,
        comm_ppb=comm_ppb,
        sell_tax=sell_tax,
        seed=seed,
        run_sentinel_v3=run_sentinel_v3,
        ow_impact_mode=eff_ow,
        cost_mult=cost_mult,
        require_nonzero_ow_impact=require_nonzero_ow_impact,
    )
    worlds = [
        _summarize_world_output(cache, soa_res, wi, cost_mult=cost_mult, ow_impact_mode=eff_ow)
        for wi in range(n_worlds)
    ]
    return worlds, audit


class AsyncCpp20BatchExecutor:
    """GIL-free single-thread executor overlapping C++20 OpenMP batches behind GPU training."""

    def __init__(self, *, omp_num_threads: int = 8) -> None:
        self._omp_num_threads = int(omp_num_threads)
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cpp20_soa_async"
        )

    def submit_weights_batch(
        self,
        cache: CanonicalPartitionCache,
        weights_by_world: Sequence[Sequence[np.ndarray]],
        *,
        cost_mult: float = 1.0,
        seed: int = 1501,
        run_sentinel_v3: bool = True,
        ow_impact_mode: int | None = None,
        require_nonzero_ow_impact: bool = False,
    ) -> concurrent.futures.Future[tuple[list[dict[str, Any]], dict[str, Any]]]:
        return self._pool.submit(
            execute_cpp20_batch_soa_verified,
            cache,
            weights_by_world,
            cost_mult=cost_mult,
            seed=seed,
            omp_num_threads=self._omp_num_threads,
            run_sentinel_v3=run_sentinel_v3,
            ow_impact_mode=ow_impact_mode,
            require_nonzero_ow_impact=require_nonzero_ow_impact,
        )

    def close(self) -> None:
        self._pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 5. `144x` CPU OpenBLAS FP64 `10,000`-Draw Paired Moving-Block Bootstrap
#    (ZERO GPU VRAM, Fail-Closed `NaN`/Length Guards, Exact `0.0e+00` p Parity)
# ---------------------------------------------------------------------------


def _build_year_safe_block_starts(
    session_days: Sequence[int], block_len: int
) -> tuple[list[int], list[int], int]:
    t = len(session_days)
    years = [(EPOCH_ORIGIN + datetime.timedelta(days=int(d))).year for d in session_days]
    eff_b = min(int(block_len), max(1, t // 2))
    starts: list[int] = []
    lengths: list[int] = []
    start = 0
    while start < t:
        end = start
        while end < t and years[end] == years[start]:
            end += 1
        seg_len = end - start
        b_seg = min(eff_b, seg_len)
        for s_i in range(start, end - b_seg + 1):
            starts.append(s_i)
            lengths.append(b_seg)
        start = end
    return starts, lengths, eff_b


def batched_paired_moving_block_bootstrap_cpu(
    cand_mat: np.ndarray,
    ref_vec: np.ndarray,
    session_days: Sequence[int],
    *,
    periods_per_year: float = 252.0,
    block_len: int = 20,
    n_draws: int = 10_000,
    seed: int = 1501,
) -> list[dict[str, Any]]:
    """Exact-parity vectorized CPU OpenBLAS FP64 one-sided paired block bootstrap (`H1: E[d] > 0`).

    - Fail-closed `ValueError` on ANY length mismatch or ANY non-finite (`NaN`/`Inf`) entry.
    - Exact RNG draw parity with reference `paired_moving_block_bootstrap_year_safe`.
    - Exact `0.0e+00` `p_one_sided` parity (including identical series `d_t == 0 -> p = 1.0`).
    """
    rc_m = np.asarray(cand_mat, dtype=np.float64)
    if rc_m.ndim == 1:
        rc_m = rc_m[:, None]
    if rc_m.ndim != 2:
        raise ValueError(f"cand_mat must be 1D or 2D [T, M], got shape {rc_m.shape}")
    rr = np.asarray(ref_vec, dtype=np.float64).reshape(-1)
    t, m_cnt = int(rc_m.shape[0]), int(rc_m.shape[1])
    if t != len(rr) or t != len(session_days):
        raise ValueError(
            f"PAIRED_BOOTSTRAP_LENGTH_MISMATCH: cand_T={t}, ref_T={len(rr)}, "
            f"session_days={len(session_days)}"
        )
    if not np.all(np.isfinite(rc_m)) or not np.all(np.isfinite(rr)):
        raise ValueError(
            "PAIRED_BOOTSTRAP_NONFINITE_RETURNS: cand_mat and ref_vec must be 100% finite"
        )
    n_d = int(n_draws)
    if n_d < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_d}")

    if t < 4:
        return [
            {
                "hypothesis": "H1: E[r_cand - r_ref] > 0 (one-sided upper-tail)",
                "obs_mean_diff_daily": None,
                "obs_ann_diff_bps": None,
                "ci95_lo": None,
                "ci95_hi": None,
                "ci95_ann_diff_bps_lo": None,
                "ci95_ann_diff_bps_hi": None,
                "p_one_sided": None,
                "p_one_sided_percentile": None,
                "delta_sharpe": None,
                "ci95_delta_sharpe_lo": None,
                "ci95_delta_sharpe_hi": None,
                "min_achievable_p": float(1.0 / float(n_d + 1)),
                "n_draws": n_d,
                "block_len": int(block_len),
            }
            for _ in range(m_cnt)
        ]

    starts, lengths, eff_b = _build_year_safe_block_starts(session_days, block_len)
    n_blk = len(starts)
    n_pick = max(1, int(math.ceil(t / float(eff_b))))
    uniform_len = all(ln == eff_b for ln in lengths)

    mu_rc = np.mean(rc_m, axis=0)  # [M]
    mu_rr = float(np.mean(rr))
    xc = rc_m - mu_rc[None, :]
    xr = rr - mu_rr
    diff = rc_m - rr[:, None]
    obs_mean_diff = np.mean(diff, axis=0)  # [M]

    sqrt_ppy = math.sqrt(float(periods_per_year))
    sd_rc_obs = np.std(rc_m, axis=0, ddof=1)
    sr_rc_obs = np.where(sd_rc_obs >= 1e-12, (mu_rc / np.maximum(sd_rc_obs, 1e-12)) * sqrt_ppy, 0.0)
    sd_rr_obs = float(np.std(rr, ddof=1))
    sr_rr_obs = (mu_rr / sd_rr_obs) * sqrt_ppy if sd_rr_obs >= 1e-12 else 0.0
    obs_delta_sr = sr_rc_obs - sr_rr_obs

    rng = np.random.default_rng(seed)
    picks_all = rng.integers(0, n_blk, size=(n_d, n_pick))
    inv_t = 1.0 / float(t)

    if uniform_len:
        rem = t - (n_pick - 1) * eff_b
        st = np.asarray(starts, dtype=np.int64)

        cs_d = np.vstack([np.zeros((1, m_cnt)), np.cumsum(diff, axis=0)])
        cs_xc = np.vstack([np.zeros((1, m_cnt)), np.cumsum(xc, axis=0)])
        cs_xc2 = np.vstack([np.zeros((1, m_cnt)), np.cumsum(xc * xc, axis=0)])
        cs_xr = np.concatenate([[0.0], np.cumsum(xr)])
        cs_xr2 = np.concatenate([[0.0], np.cumsum(xr * xr)])

        stats_full = np.column_stack(
            [
                cs_d[st + eff_b] - cs_d[st],
                cs_xc[st + eff_b] - cs_xc[st],
                cs_xc2[st + eff_b] - cs_xc2[st],
                cs_xr[st + eff_b] - cs_xr[st],
                cs_xr2[st + eff_b] - cs_xr2[st],
            ]
        )
        stats_tail = np.column_stack(
            [
                cs_d[st + rem] - cs_d[st],
                cs_xc[st + rem] - cs_xc[st],
                cs_xc2[st + rem] - cs_xc2[st],
                cs_xr[st + rem] - cs_xr[st],
                cs_xr2[st + rem] - cs_xr2[st],
            ]
        )
        last_picks = picks_all[:, -1]
        if n_pick > 1:
            full_picks = picks_all[:, :-1]
            d_idx = np.repeat(np.arange(n_d, dtype=np.int64), n_pick - 1)
            flat_idx = d_idx * n_blk + full_picks.reshape(-1)
            c_mat = (
                np.bincount(flat_idx, minlength=n_d * n_blk).reshape(n_d, n_blk).astype(np.float64)
            )
            tot = c_mat @ stats_full + stats_tail[last_picks]
        else:
            tot = stats_tail[last_picks]

        sum_d = tot[:, :m_cnt]
        sum_xc = tot[:, m_cnt : 2 * m_cnt]
        sum_xc2 = tot[:, 2 * m_cnt : 3 * m_cnt]
        sum_xr = tot[:, 3 * m_cnt]
        sum_xr2 = tot[:, 3 * m_cnt + 1]

        boot_means = sum_d * inv_t
        boot_null_means = boot_means - obs_mean_diff[None, :]
        var_rc = np.maximum((sum_xc2 - (sum_xc * sum_xc) * inv_t) / float(t - 1), 0.0)
        sd_rc = np.sqrt(var_rc)
        sr_rc = np.where(
            sd_rc >= 1e-12,
            ((sum_xc * inv_t + mu_rc[None, :]) / np.maximum(sd_rc, 1e-12)) * sqrt_ppy,
            0.0,
        )
        var_rr = np.maximum((sum_xr2 - (sum_xr * sum_xr) * inv_t) / float(t - 1), 0.0)
        sd_rr = np.sqrt(var_rr)
        sr_rr = np.where(
            sd_rr >= 1e-12, ((sum_xr * inv_t + mu_rr) / np.maximum(sd_rr, 1e-12)) * sqrt_ppy, 0.0
        )
        boot_delta_sr = sr_rc - sr_rr[:, None]
    else:
        # Exact variable-length fallback (e.g., short synthetic year segments < block_len)
        blocks = [
            np.arange(s_i, s_i + ln, dtype=np.int64)
            for s_i, ln in zip(starts, lengths, strict=True)
        ]
        boot_means = np.empty((n_d, m_cnt), dtype=np.float64)
        boot_delta_sr = np.empty((n_d, m_cnt), dtype=np.float64)
        for d_i in range(n_d):
            idx = np.concatenate([blocks[int(p)] for p in picks_all[d_i]])[:t]
            boot_means[d_i] = np.mean(diff[idx], axis=0)
            sd_c = np.std(rc_m[idx], axis=0, ddof=1)
            sr_c = np.where(
                sd_c >= 1e-12,
                (np.mean(rc_m[idx], axis=0) / np.maximum(sd_c, 1e-12)) * sqrt_ppy,
                0.0,
            )
            sd_r = float(np.std(rr[idx], ddof=1))
            sr_r = (float(np.mean(rr[idx])) / sd_r) * sqrt_ppy if sd_r >= 1e-12 else 0.0
            boot_delta_sr[d_i] = sr_c - sr_r
        boot_null_means = boot_means - obs_mean_diff[None, :]

    # Exact zero-diff guard: when diff is identically zero, `boot_null_means` is identically zero
    # and `0.0 >= 0.0` yields `p_one_sided = (n_d + 1)/(n_d + 1) = 1.0`.
    c_null_ge = np.sum(boot_null_means >= obs_mean_diff[None, :], axis=0)
    p_one_sided = (c_null_ge + 1.0) / float(n_d + 1)
    c_pct_le = np.sum(boot_means <= 0.0, axis=0)
    p_one_sided_pct = (c_pct_le + 1.0) / float(n_d + 1)

    ci_lo = np.quantile(boot_means, 0.025, axis=0)
    ci_hi = np.quantile(boot_means, 0.975, axis=0)
    sr_lo = np.quantile(boot_delta_sr, 0.025, axis=0)
    sr_hi = np.quantile(boot_delta_sr, 0.975, axis=0)
    ann_scale_bps = float(periods_per_year) * 1e4

    results: list[dict[str, Any]] = []
    for j in range(m_cnt):
        omd = float(obs_mean_diff[j])
        results.append(
            {
                "hypothesis": "H1: E[r_cand - r_ref] > 0 (one-sided upper-tail)",
                "obs_mean_diff_daily": omd,
                "obs_ann_diff_bps": omd * ann_scale_bps,
                "ci95_lo": float(ci_lo[j]),
                "ci95_hi": float(ci_hi[j]),
                "ci95_ann_diff_bps_lo": float(ci_lo[j]) * ann_scale_bps,
                "ci95_ann_diff_bps_hi": float(ci_hi[j]) * ann_scale_bps,
                "p_one_sided": float(p_one_sided[j]),
                "p_one_sided_percentile": float(p_one_sided_pct[j]),
                "delta_sharpe": float(obs_delta_sr[j]),
                "ci95_delta_sharpe_lo": float(sr_lo[j]),
                "ci95_delta_sharpe_hi": float(sr_hi[j]),
                "min_achievable_p": float(1.0 / float(n_d + 1)),
                "n_draws": n_d,
                "block_len": eff_b,
            }
        )
    return results


def single_paired_moving_block_bootstrap_cpu(
    ret_cand: np.ndarray,
    ret_ref: np.ndarray,
    session_days: Sequence[int],
    *,
    periods_per_year: float = 252.0,
    block_len: int = 20,
    n_draws: int = 10_000,
    seed: int = 1501,
) -> dict[str, Any]:
    return batched_paired_moving_block_bootstrap_cpu(
        np.asarray(ret_cand, dtype=np.float64).reshape(-1, 1),
        np.asarray(ret_ref, dtype=np.float64).reshape(-1),
        session_days,
        periods_per_year=periods_per_year,
        block_len=block_len,
        n_draws=n_draws,
        seed=seed,
    )[0]


# ---------------------------------------------------------------------------
# 1. `H_frozen_entry` Passive-Entry Counterfactual Comparator (Astra #4 #2)
# ---------------------------------------------------------------------------


def build_frozen_entry_drift_weights(
    cache: CanonicalPartitionCache,
    day0_weights: np.ndarray,
) -> list[np.ndarray]:
    """Build passive drifted weight schedule from day-0 opening allocation (PIT exits -> cash)."""
    w_union = np.zeros((cache.n_union,), dtype=np.float64)
    w0 = np.asarray(day0_weights, dtype=np.float64).reshape(-1)
    slots0 = cache.slot_maps[0]
    m0 = min(len(slots0), len(w0))
    if m0 > 0:
        w_union[slots0[:m0]] = np.clip(w0[:m0], -0.20, 0.20)
    gross0 = float(np.sum(np.abs(w_union)))
    if gross0 > 1.0:
        w_union /= gross0
    cash = max(0.0, 1.0 - float(np.sum(w_union)))

    out_seq: list[np.ndarray] = []
    for t in range(cache.n_steps):
        if t > 0:
            # Natural drift from prior session realized returns
            grown = w_union * (1.0 + cache.r_union[t - 1])
            tot_val = cash + float(np.sum(grown))
            if tot_val > 1e-12:
                w_union = grown / tot_val
                cash = cash / tot_val
            else:
                w_union[:] = 0.0
                cash = 1.0
            # PIT exits move cleanly into cash (ZERO discretionary re-entries!)
            exited = ~cache.active_union_mask[t]
            if np.any(exited):
                cash += float(np.sum(w_union[exited]))
                w_union[exited] = 0.0
        slots_t = cache.slot_maps[t]
        out_seq.append(w_union[slots_t].copy())
    return out_seq


def build_frozen_entry_direct_qty_schedule(
    cache: CanonicalPartitionCache,
    day0_exec_qty_micro: np.ndarray,
) -> np.ndarray:
    """Build exact `[T, N_union]` integer delta-qty schedule for `H_frozen_entry` (0 discretionary).

    - Step `t = 0`: exact candidate opening fills `day0_exec_qty_micro` (bit-exact opening state).
    - Steps `t >= 1`: `0` for all active PIT assets; `-held_qty` on the exact first step an asset
      leaves session `t`'s PIT universe (liquidating PIT exits to cash at actual `1x`/`2x` costs).
    """
    dq = np.zeros((cache.n_steps, cache.n_union), dtype=np.int64)
    q0 = np.asarray(day0_exec_qty_micro, dtype=np.int64).reshape(cache.n_union)
    dq[0] = q0
    held = q0.copy()
    for t in range(1, cache.n_steps):
        exited_held = (held != 0) & (~cache.active_union_mask[t])
        if cache.enforce_tape_oo_1_halt and cache.non_exec_open_mask is not None:
            # Defer liquidation cleanly to first executable open if exit day open is flagged
            exited_held = exited_held & (~cache.non_exec_open_mask[t])
        if np.any(exited_held):
            dq[t, exited_held] = -held[exited_held]
            held[exited_held] = 0
    return dq


def compute_discretionary_turnover_diagnostics(
    cache: CanonicalPartitionCache,
    weights_seq: Sequence[np.ndarray],
    *,
    affine_a: float | None = None,
    frozen_lambda_tc: float | None = None,
) -> dict[str, Any]:
    """Quantify true discretionary reallocation, new-ticker entries, drift & day-0 lock-in."""
    w_u = cache.pack_weights_to_union(weights_seq)
    t_steps = cache.n_steps
    gross_to: list[float] = []
    disc_to: list[float] = []
    disc_entry_to: list[float] = []
    name_churn: list[float] = []
    jaccards: list[float] = []
    same_as_day0: list[bool] = []

    day0_set = set(np.nonzero(np.abs(w_u[0]) > 1e-9)[0].tolist())
    prev_set = day0_set
    for t in range(1, t_steps):
        prev_w = w_u[t - 1]
        cur_w = w_u[t]
        gross_to.append(float(np.sum(np.abs(cur_w - prev_w))))
        # Drift previous weights by step `t-1` realized returns + PIT exits to cash
        prev_cash = max(0.0, 1.0 - float(np.sum(prev_w)))
        grown = prev_w * (1.0 + cache.r_union[t - 1])
        tot = prev_cash + float(np.sum(grown))
        drifted = grown / tot if tot > 1e-12 else np.zeros_like(prev_w)
        drifted[~cache.active_union_mask[t]] = 0.0
        disc_to.append(float(np.sum(np.abs(cur_w - drifted))))

        # New discretionary entries into assets NOT held on step `t-1`
        newly_entered = (np.abs(prev_w) <= 1e-9) & (np.abs(cur_w) > 1e-9)
        disc_entry_to.append(float(np.sum(np.abs(cur_w[newly_entered]))))

        cur_set = set(np.nonzero(np.abs(cur_w) > 1e-9)[0].tolist())
        step_union = len(prev_set | cur_set)
        name_churn.append(
            float(len(prev_set ^ cur_set)) / float(step_union) if step_union > 0 else 0.0
        )
        union_sz = len(day0_set | cur_set)
        jaccards.append(float(len(day0_set & cur_set)) / float(union_sz) if union_sz > 0 else 1.0)
        same_as_day0.append(cur_set == day0_set)
        prev_set = cur_set

    g_arr = np.asarray(gross_to, dtype=np.float64) if gross_to else np.zeros((1,), dtype=np.float64)
    d_arr = np.asarray(disc_to, dtype=np.float64) if disc_to else np.zeros((1,), dtype=np.float64)
    e_arr = (
        np.asarray(disc_entry_to, dtype=np.float64)
        if disc_entry_to
        else np.zeros((1,), dtype=np.float64)
    )
    n_arr = (
        np.asarray(name_churn, dtype=np.float64) if name_churn else np.zeros((1,), dtype=np.float64)
    )
    eff_res = None
    if affine_a is not None and frozen_lambda_tc is not None:
        eff_res = float(frozen_lambda_tc) / float(affine_a) if float(affine_a) > 0.0 else None

    gross_mean = float(np.mean(g_arr))
    disc_mean = float(np.mean(d_arr))
    entry_mean = float(np.mean(e_arr))
    return {
        "gross_daily_turnover_mean": gross_mean,
        "discretionary_daily_turnover_mean": disc_mean,
        "discretionary_daily_turnover_median": float(np.median(d_arr)),
        "discretionary_new_entry_turnover_mean": entry_mean,
        "name_churn_daily_mean": float(np.mean(n_arr)),
        "pct_days_zero_discretionary_trade": float(np.mean(d_arr < 1e-4)),
        "pct_days_zero_new_entries": float(np.mean(e_arr < 1e-9)),
        "pct_days_same_holdings_as_day0": float(np.mean(same_as_day0)) if same_as_day0 else 1.0,
        "mean_jaccard_vs_day0": float(np.mean(jaccards)) if jaccards else 1.0,
        "day0_n_active_holdings": len(day0_set),
        "effective_cost_resistance_lam_over_a": eff_res,
        "quasi_static_freeze_flag": bool(
            len(day0_set) > 0 and (gross_mean < 0.01 or disc_mean < 0.01 or entry_mean < 0.005)
        ),
    }


def evaluate_frozen_entry_counterfactual_batch(
    cache: CanonicalPartitionCache,
    cand_weights_by_id: Mapping[str, Sequence[np.ndarray]],
    *,
    cand_meta_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    target_ann_vol: float = DEFAULT_VOL_CAP_TARGET_ANN,
    bootstrap_draws: int = 10_000,
    seed: int = 1501,
    omp_num_threads: int = 0,
    ow_impact_mode: int | None = None,
    sim_real_price_tape: bool | None = None,
    require_nonzero_ow_impact: bool = False,
) -> dict[str, Any]:
    """Astra #4 #2 `H_frozen_entry` replay + active-diff bootstrap (`raw`/`VC10%`, `1x`/`2x`)."""
    if sim_real_price_tape is not None and bool(sim_real_price_tape) != bool(
        cache.sim_real_price_tape
    ):
        raise ValueError(
            f"FROZEN_ENTRY_TAPE_MISMATCH: requested sim_real_price_tape="
            f"{bool(sim_real_price_tape)} != cache.sim_real_price_tape="
            f"{bool(cache.sim_real_price_tape)} (tape={cache.tape_name})"
        )
    eff_ow = (
        cache.ow_impact_mode if ow_impact_mode is None else _validate_ow_impact_mode(ow_impact_mode)
    )
    cand_ids = list(cand_weights_by_id.keys())
    if not cand_ids:
        return {}
    n_c = len(cand_ids)

    raw_w_list = [cand_weights_by_id[cid] for cid in cand_ids]
    vc10_w_list: list[list[np.ndarray]] = []
    frozen_vc10_w_list: list[list[np.ndarray]] = []
    turnover_diag: dict[str, Any] = {}

    for cid, w_seq in zip(cand_ids, raw_w_list, strict=True):
        w_vc, _ = apply_causal_ex_ante_vol_cap_cached(cache, w_seq, target_ann_vol=target_ann_vol)
        vc10_w_list.append(w_vc)
        w_f_drift = build_frozen_entry_drift_weights(cache, w_seq[0])
        w_f_vc, _ = apply_causal_ex_ante_vol_cap_cached(
            cache, w_f_drift, target_ann_vol=target_ann_vol
        )
        frozen_vc10_w_list.append(w_f_vc)
        meta = (cand_meta_by_id or {}).get(cid, {})
        turnover_diag[cid] = compute_discretionary_turnover_diagnostics(
            cache,
            w_seq,
            affine_a=meta.get("affine_a"),
            frozen_lambda_tc=meta.get("frozen_lambda_tc"),
        )

    # Batched C++20 `0`-femto rollouts for: [cand_raw (n_c), cand_vc10 (n_c), frozen_vc10 (n_c)]
    combined_w = raw_w_list + vc10_w_list + frozen_vc10_w_list
    worlds_1x, audit_1x = execute_cpp20_batch_soa_verified(
        cache,
        combined_w,
        cost_mult=1.0,
        seed=seed,
        omp_num_threads=omp_num_threads,
        ow_impact_mode=eff_ow,
        require_nonzero_ow_impact=require_nonzero_ow_impact,
    )
    worlds_2x, audit_2x = execute_cpp20_batch_soa_verified(
        cache,
        combined_w,
        cost_mult=2.0,
        seed=seed,
        omp_num_threads=omp_num_threads,
        ow_impact_mode=eff_ow,
        require_nonzero_ow_impact=require_nonzero_ow_impact,
    )

    cand_raw_1x = worlds_1x[:n_c]
    cand_vc10_1x = worlds_1x[n_c : 2 * n_c]
    froz_vc10_1x = worlds_1x[2 * n_c :]
    cand_raw_2x = worlds_2x[:n_c]
    cand_vc10_2x = worlds_2x[n_c : 2 * n_c]
    froz_vc10_2x = worlds_2x[2 * n_c :]

    # Exact integer-quantity `H_frozen_entry` for RAW `1x` & `2x` (bit-exact day-0 opening fill!)
    dq_1x = np.stack(
        [
            build_frozen_entry_direct_qty_schedule(cache, w["exec_qty_micro"][0])
            for w in cand_raw_1x
        ],
        axis=0,
    )
    dq_2x = np.stack(
        [
            build_frozen_entry_direct_qty_schedule(cache, w["exec_qty_micro"][0])
            for w in cand_raw_2x
        ],
        axis=0,
    )
    froz_raw_1x, audit_fr1 = execute_cpp20_batch_direct_qty_verified(
        cache,
        dq_1x,
        cost_mult=1.0,
        seed=seed,
        omp_num_threads=omp_num_threads,
        ow_impact_mode=eff_ow,
        require_nonzero_ow_impact=require_nonzero_ow_impact,
    )
    froz_raw_2x, audit_fr2 = execute_cpp20_batch_direct_qty_verified(
        cache,
        dq_2x,
        cost_mult=2.0,
        seed=seed,
        omp_num_threads=omp_num_threads,
        ow_impact_mode=eff_ow,
        require_nonzero_ow_impact=require_nonzero_ow_impact,
    )

    days = list(cache.session_days)
    per_cand: dict[str, Any] = {}
    for idx, cid in enumerate(cand_ids):

        def _active_pair(c_w: Mapping[str, Any], f_w: Mapping[str, Any]) -> dict[str, Any]:
            r_c = c_w["step_returns"]
            r_f = f_w["step_returns"]
            b20 = single_paired_moving_block_bootstrap_cpu(
                r_c,
                r_f,
                days,
                periods_per_year=cache.periods_per_year,
                block_len=20,
                n_draws=bootstrap_draws,
                seed=seed,
            )
            b40 = single_paired_moving_block_bootstrap_cpu(
                r_c,
                r_f,
                days,
                periods_per_year=cache.periods_per_year,
                block_len=40,
                n_draws=bootstrap_draws,
                seed=seed,
            )
            return {
                "cand_cpp20_sharpe": c_w["cpp20_ann_sharpe"],
                "frozen_entry_cpp20_sharpe": f_w["cpp20_ann_sharpe"],
                "cand_cpp20_ann_return": c_w["cpp20_ann_return"],
                "frozen_entry_cpp20_ann_return": f_w["cpp20_ann_return"],
                "cand_cpp20_costs": c_w["cpp20_total_costs"],
                "frozen_entry_cpp20_costs": f_w["cpp20_total_costs"],
                "cand_cpp20_realized_impact_usd": c_w.get("cpp20_realized_impact_usd"),
                "frozen_entry_cpp20_realized_impact_usd": f_w.get("cpp20_realized_impact_usd"),
                "max_abs_daily_diff": float(np.max(np.abs(r_c - r_f))),
                "bootstrap_20d_active": b20,
                "bootstrap_40d_active": b40,
                "active_value_added_p05_both_blocks": bool(
                    b20["p_one_sided"] < 0.05 and b40["p_one_sided"] < 0.05
                ),
            }

        per_cand[cid] = {
            "discretionary_turnover": turnover_diag[cid],
            "raw_1x": _active_pair(cand_raw_1x[idx], froz_raw_1x[idx]),
            "raw_2x": _active_pair(cand_raw_2x[idx], froz_raw_2x[idx]),
            "vol_capped_1x": _active_pair(cand_vc10_1x[idx], froz_vc10_1x[idx]),
            "vol_capped_2x": _active_pair(cand_vc10_2x[idx], froz_vc10_2x[idx]),
        }

    return {
        "counterfactual_definition": (
            "H_frozen_entry: exact day-0 opening allocation replayed in C++20 0-femto "
            "WorldStepperV3SoA with all subsequent discretionary trades disabled (drift, "
            "PIT exits to cash, VC10%, and exact 1x/2x costs preserved)."
        ),
        "ow_impact_mode": eff_ow,
        "sim_real_price_tape": bool(cache.sim_real_price_tape),
        "tape_name": cache.tape_name,
        "enforce_tape_oo_1_halt": bool(cache.enforce_tape_oo_1_halt),
        "tape_oo_1_non_exec_cells": int(cache.tape_oo_1_non_exec_cells),
        "exit_rollover_gap_applied_count": int(cache.exit_rollover_gap_applied_count),
        "all_0_femto_verified": bool(
            audit_1x["all_0_femto_verified"]
            and audit_2x["all_0_femto_verified"]
            and audit_fr1["all_0_femto_verified"]
            and audit_fr2["all_0_femto_verified"]
        ),
        "candidates": per_cand,
    }


# ---------------------------------------------------------------------------
# 2. Constant-Prob Calibration Baseline + Murphy Brier / Resolution Decomposition
# ---------------------------------------------------------------------------


def evaluate_calibration_with_constant_baseline(
    prob_up: np.ndarray,
    y_returns: np.ndarray,
    *,
    cal_base_rate: float,
    valid_mask: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Full Astra #4 #2 probability calibration audit vs causal constant base-rate baseline.

    Exposes trivial `T -> inf` (`sigma(z/T) -> 0.5`) ECE collapse via exact Murphy (1973)
    Brier `Reliability - Resolution + Uncertainty` decomposition + LogLoss/Brier skill deltas.
    """
    p_raw = np.asarray(prob_up, dtype=np.float64).reshape(-1)
    y_raw = np.asarray(y_returns, dtype=np.float64).reshape(-1)
    if len(p_raw) != len(y_raw):
        raise ValueError(f"Calibration length mismatch: {len(p_raw)} != {len(y_raw)}")
    ok = np.isfinite(p_raw) & np.isfinite(y_raw)
    if valid_mask is not None:
        ok = ok & np.asarray(valid_mask, dtype=bool).reshape(-1)
    if not np.any(ok):
        raise ValueError("No finite valid observations for calibration decomposition")

    p = np.clip(p_raw[ok], 1e-6, 1.0 - 1e-6)
    yb = (y_raw[ok] > 0.0).astype(np.float64)
    n_obs = int(yb.size)

    p_const = float(min(max(float(cal_base_rate), 1e-6), 1.0 - 1e-6))
    o_bar = float(np.mean(yb))

    # Exact unbinned model & constant-baseline metrics
    brier = float(np.mean((p - yb) ** 2))
    log_loss = float(-np.mean(yb * np.log(p) + (1.0 - yb) * np.log(1.0 - p)))
    const_brier = float(np.mean((p_const - yb) ** 2))
    const_log_loss = float(-np.mean(yb * math.log(p_const) + (1.0 - yb) * math.log(1.0 - p_const)))
    const_ece = abs(p_const - o_bar)

    # Exact 10-bin ECE + Murphy (1973) Brier Decomposition (`Brier_binned = Rel - Res + Unc`)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    reliability = 0.0
    resolution = 0.0
    uncertainty = o_bar * (1.0 - o_bar)
    n_nonempty_bins = 0
    for b_i in range(int(n_bins)):
        hi_pad = 1e-9 if b_i == int(n_bins) - 1 else 0.0
        m = (p >= edges[b_i]) & (p < edges[b_i + 1] + hi_pad)
        if np.any(m):
            n_nonempty_bins += 1
            w_k = float(np.mean(m))
            p_k = float(np.mean(p[m]))
            o_k = float(np.mean(yb[m]))
            ece += w_k * abs(p_k - o_k)
            reliability += w_k * (p_k - o_k) ** 2
            resolution += w_k * (o_k - o_bar) ** 2

    p_std = float(np.std(p))
    q25, q75 = float(np.quantile(p, 0.25)), float(np.quantile(p, 0.75))
    delta_brier = brier - const_brier
    delta_ll = log_loss - const_log_loss
    bss = 1.0 - (brier / max(const_brier, 1e-12))

    return {
        "n_obs": n_obs,
        "eval_base_rate": o_bar,
        "cal_stage2_base_rate": p_const,
        "ece": ece,
        "brier": brier,
        "log_loss": log_loss,
        "murphy_reliability": reliability,
        "murphy_resolution": resolution,
        "murphy_uncertainty": uncertainty,
        "murphy_brier_reconstructed": reliability - resolution + uncertainty,
        "n_nonempty_bins": n_nonempty_bins,
        "const_baseline_ece": const_ece,
        "const_baseline_brier": const_brier,
        "const_baseline_log_loss": const_log_loss,
        "delta_ece_vs_const": ece - const_ece,
        "delta_brier_vs_const": delta_brier,
        "delta_log_loss_vs_const": delta_ll,
        "brier_skill_score_vs_const": bss,
        "pred_prob_std": p_std,
        "pred_prob_iqr": q75 - q25,
        "pred_prob_min": float(np.min(p)),
        "pred_prob_max": float(np.max(p)),
        "collapse_to_constant_flag": bool(p_std < 0.005 or resolution < 1e-5),
        "ece_improved_without_skill_flag": bool(
            ece < const_ece and delta_brier >= 0.0 and delta_ll >= 0.0
        ),
    }


# ---------------------------------------------------------------------------
# 3. Wave A2 Static One-Sided Normalized Conformal Tail Corrections (Astra #4 #3)
# ---------------------------------------------------------------------------


def _kupiec_pof_test(breaches: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    b = np.asarray(breaches, dtype=bool).reshape(-1)
    n = int(b.size)
    x = int(np.sum(b))
    if n == 0:
        return {
            "n_obs": 0,
            "n_breaches": 0,
            "breach_rate": None,
            "kupiec_lr": None,
            "kupiec_p": None,
        }
    p_hat = float(x) / float(n)
    a = float(alpha)
    ll_null = x * math.log(max(a, 1e-12)) + (n - x) * math.log(max(1.0 - a, 1e-12))
    ll_alt = 0.0
    if x > 0:
        ll_alt += x * math.log(p_hat)
    if x < n:
        ll_alt += (n - x) * math.log(1.0 - p_hat)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    p_val = float(stats.chi2.sf(lr, df=1))
    return {
        "n_obs": n,
        "n_breaches": x,
        "breach_rate": p_hat,
        "kupiec_lr": lr,
        "kupiec_p": p_val,
    }


def _pinball_loss(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    e = y - q
    return float(np.mean(np.maximum(float(tau) * e, (float(tau) - 1.0) * e)))


def _interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    return float(
        np.mean(
            (hi - lo)
            + (2.0 / float(alpha)) * np.maximum(lo - y, 0.0)
            + (2.0 / float(alpha)) * np.maximum(y - hi, 0.0)
        )
    )


def fit_static_onesided_conformal_tails(
    cal_sessions: Sequence[Mapping[str, Any]],
    cal_quantiles_seq: Sequence[np.ndarray],
    *,
    quantile_levels: Sequence[float] = CANONICAL_QUANTILE_LEVELS,
) -> dict[str, Any]:
    """Fit Astra #4 #3 static one-sided normalized conformal corrections strictly on `cal_stage2`.

    Separately calibrates `5%, 10%, 90%, 95%` tails on frozen quantiles (`NormalizedConformalPID`
    explicitly DEFERRED; strictly OUTSIDE portfolio weights -> exact `0-ULP` weight invariance).
    """
    taus = [float(t) for t in quantile_levels]
    idx_map = {round(t, 4): i for i, t in enumerate(taus)}
    req = (0.05, 0.10, 0.90, 0.95)
    for r in req:
        if round(r, 4) not in idx_map:
            raise ValueError(f"Required quantile level {r} missing from {taus}")

    q_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    s_list: list[np.ndarray] = []
    for sess, q_arr in zip(cal_sessions, cal_quantiles_seq, strict=True):
        q = np.asarray(q_arr, dtype=np.float64)
        y_raw = _to_numpy(sess["target_returns"], np.float64)
        y = y_raw[:, 0].reshape(-1) if y_raw.ndim == 2 else y_raw.reshape(-1)
        v = _to_numpy(sess["realized_vol"], np.float64).reshape(-1)
        vm = _to_numpy(sess["target_valid_mask"], bool).reshape(-1)
        ok = vm & np.isfinite(y) & np.all(np.isfinite(q), axis=1)
        if np.any(ok):
            q_list.append(q[ok])
            y_list.append(y[ok])
            s_list.append(
                np.maximum(np.nan_to_num(v[ok], nan=0.02, posinf=0.25, neginf=0.02), 1e-3)
            )

    if not q_list:
        raise ValueError("No valid finite observations in `cal_stage2` for conformal tail fit")

    q_cal = np.concatenate(q_list, axis=0)
    y_cal = np.concatenate(y_list, axis=0)
    s_cal = np.concatenate(s_list, axis=0)
    n_cal = int(y_cal.size)

    deltas: dict[str, float] = {}
    for tau in (0.05, 0.10):
        col = idx_map[round(tau, 4)]
        # Lower-tail nonconformity: positive when y falls BELOW q_tau -> shift q_tau DOWN
        scores = (q_cal[:, col] - y_cal) / s_cal
        lvl = min(1.0, math.ceil((1.0 - tau) * float(n_cal + 1)) / float(n_cal))
        deltas[f"delta_lo_{int(round(tau * 100)):02d}"] = float(
            np.quantile(scores, lvl, method="higher")
        )
    for tau in (0.90, 0.95):
        col = idx_map[round(tau, 4)]
        # Upper-tail nonconformity: positive when y exceeds q_tau -> shift q_tau UP
        scores = (y_cal - q_cal[:, col]) / s_cal
        lvl = min(1.0, math.ceil(tau * float(n_cal + 1)) / float(n_cal))
        deltas[f"delta_hi_{int(round(tau * 100)):02d}"] = float(
            np.quantile(scores, lvl, method="higher")
        )

    return {
        "method": "static_onesided_normalized_conformal_tails",
        "cal_n_obs": n_cal,
        "cal_n_sessions": len(cal_sessions),
        "quantile_levels": taus,
        "scale_normalizer": "max(realized_vol, 1e-3)",
        **deltas,
        "pid_controller_deferred": True,
        "outside_portfolio_weights_0ulp": True,
        "exchangeability_claim": "EMPIRICAL_OOS_COVERAGE_ONLY_NO_TEXTBOOK_EXCHANGEABILITY_ASSUMED",
    }


def apply_static_onesided_conformal_tails(
    conformal_params: Mapping[str, Any],
    sessions: Sequence[Mapping[str, Any]],
    quantiles_seq: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Apply frozen `cal_stage2` one-sided tail shifts strictly OOS (monotonicity preserved)."""
    taus = [float(t) for t in conformal_params["quantile_levels"]]
    idx_map = {round(t, 4): i for i, t in enumerate(taus)}
    d_lo05 = float(conformal_params["delta_lo_05"])
    d_lo10 = float(conformal_params["delta_lo_10"])
    d_hi90 = float(conformal_params["delta_hi_90"])
    d_hi95 = float(conformal_params["delta_hi_95"])

    out_q: list[np.ndarray] = []
    i05, i10, i90, i95 = idx_map[0.05], idx_map[0.10], idx_map[0.90], idx_map[0.95]
    for sess, q_arr in zip(sessions, quantiles_seq, strict=True):
        q = np.array(q_arr, dtype=np.float64, copy=True)
        v = _to_numpy(sess["realized_vol"], np.float64).reshape(-1)
        s = np.maximum(np.nan_to_num(v[: q.shape[0]], nan=0.02, posinf=0.25, neginf=0.02), 1e-3)
        q[:, i05] = q[:, i05] - d_lo05 * s
        q[:, i10] = q[:, i10] - d_lo10 * s
        q[:, i90] = q[:, i90] + d_hi90 * s
        q[:, i95] = q[:, i95] + d_hi95 * s
        # Enforce exact non-crossing monotonicity WITHOUT clamping calibrated tails inward:
        # keep `q_05 <= q_10`, push outer `q_01 <= q_05` and `q_99 >= q_95`, clamp interior
        # `[q_25, q_50, q_75]` inside `[q_10, q_90]`.
        q[:, i05] = np.minimum(q[:, i05], q[:, i10])
        q[:, i95] = np.maximum(q[:, i95], q[:, i90])
        for j in range(i05 - 1, -1, -1):
            q[:, j] = np.minimum(q[:, j], q[:, j + 1])
        for j in range(i95 + 1, q.shape[1]):
            q[:, j] = np.maximum(q[:, j], q[:, j - 1])
        for j in range(i10 + 1, i90):
            q[:, j] = np.clip(q[:, j], q[:, j - 1], q[:, i90])
        out_q.append(q)
    return out_q


def _newey_west_bartlett_lrv(x: np.ndarray, *, lag: int | None = None) -> tuple[float, int]:
    """Newey-West Bartlett HAC long-run variance estimator in strict FP64."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    t = int(arr.size)
    if t == 0:
        return 0.0, 0
    xc = arr - float(np.mean(arr))
    if t == 1:
        return 0.0, 0
    eff_lag = (
        int(math.floor(4.0 * ((float(t) / 100.0) ** (2.0 / 9.0)))) if lag is None else int(lag)
    )
    eff_lag = max(0, min(eff_lag, t - 1))
    gamma0 = float(np.dot(xc, xc)) / float(t)
    omega = gamma0
    for ell in range(1, eff_lag + 1):
        w_ell = 1.0 - float(ell) / float(eff_lag + 1)
        gamma_ell = float(np.dot(xc[ell:], xc[:-ell])) / float(t)
        omega += 2.0 * w_ell * gamma_ell
    return max(omega, 0.0), eff_lag


def _bernoulli_kl(q: float, p: float) -> float:
    """Exact Bernoulli KL divergence `D_KL(q || p)` for Chernoff supermartingale bound."""
    qv = min(max(float(q), 0.0), 1.0)
    pv = min(max(float(p), 1e-12), 1.0 - 1e-12)
    out = 0.0
    if qv > 0.0:
        out += qv * math.log(qv / pv)
    if qv < 1.0:
        out += (1.0 - qv) * math.log((1.0 - qv) / (1.0 - pv))
    return max(out, 0.0)


def daily_clustered_breach_hac_test(
    breaches_by_day: Sequence[np.ndarray],
    *,
    alpha: float = 0.05,
    hac_lag: int | None = None,
) -> dict[str, Any]:
    """Astra `P0-8` (§25.1–25.2) daily-clustered Newey-West HAC breach test (equal-day & pooled).

    Eliminates the `80.31%` false rejection rate of naive pooled i.i.d. Kupiec under same-day
    cross-sectional factor correlation by clustering breaches strictly by trading date `t`.
    """
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    b_day_list: list[float] = []
    s_day_list: list[float] = []
    n_day_list: list[int] = []
    for arr_raw in breaches_by_day:
        raw_np = np.asarray(arr_raw).reshape(-1)
        if raw_np.size == 0:
            continue
        if np.issubdtype(raw_np.dtype, np.bool_):
            arr = raw_np
        elif np.issubdtype(raw_np.dtype, np.floating):
            fin = np.isfinite(raw_np)
            if not np.any(fin):
                continue
            arr = raw_np[fin] > 0.0
        else:
            arr = raw_np != 0
        n_t = int(arr.size)
        if n_t == 0:
            continue
        s_t = float(np.sum(arr))
        b_day_list.append(s_t / float(n_t))
        s_day_list.append(s_t)
        n_day_list.append(n_t)

    t_days = len(b_day_list)
    n_tot = int(sum(n_day_list))
    if t_days == 0 or n_tot == 0:
        empty = {
            "mean_rate": None,
            "se_hac": None,
            "t_stat": None,
            "p_two_sided_normal": None,
            "p_two_sided_t": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "chernoff_upper_bound": None,
        }
        return {
            "alpha": a,
            "n_days": 0,
            "n_total_obs": 0,
            "hac_lag": 0,
            "equal_day": empty,
            "pooled_hac": empty,
            "naive_iid_se": None,
            "effective_cluster_inflation_factor": None,
        }

    b_arr = np.asarray(b_day_list, dtype=np.float64)
    s_arr = np.asarray(s_day_list, dtype=np.float64)
    n_arr = np.asarray(n_day_list, dtype=np.float64)

    def _summarize_series(
        rate: float, series: np.ndarray, *, apply_chernoff: bool
    ) -> dict[str, Any]:
        if t_days < 2:
            return {
                "mean_rate": float(rate),
                "omega_hac": None,
                "se_hac": None,
                "hac_lag": 0,
                "t_stat": None,
                "p_two_sided_normal": None,
                "p_two_sided_t": None,
                "ci95_lo": None,
                "ci95_hi": None,
                "chernoff_upper_bound": None,
            }
        omega, used_lag = _newey_west_bartlett_lrv(series, lag=hac_lag)
        se = math.sqrt(omega / float(t_days)) if t_days > 0 else 0.0
        if se > 1e-15:
            t_stat = (rate - a) / se
            p_norm = float(2.0 * stats.norm.sf(abs(t_stat)))
            p_t = float(2.0 * stats.t.sf(abs(t_stat), df=max(t_days - 1, 1)))
        else:
            t_stat = 0.0 if abs(rate - a) <= 1e-15 else math.copysign(float("inf"), rate - a)
            p_norm = 1.0 if abs(rate - a) <= 1e-15 else 0.0
            p_t = p_norm
        chernoff = None
        if apply_chernoff:
            chernoff = math.exp(-float(t_days) * _bernoulli_kl(rate, a)) if rate > a else 1.0
        return {
            "mean_rate": float(rate),
            "omega_hac": float(omega),
            "se_hac": float(se),
            "hac_lag": int(used_lag),
            "t_stat": float(t_stat) if math.isfinite(t_stat) else None,
            "p_two_sided_normal": p_norm,
            "p_two_sided_t": p_t,
            "ci95_lo": float(max(0.0, rate - 1.959963984540054 * se)),
            "ci95_hi": float(min(1.0, rate + 1.959963984540054 * se)),
            "chernoff_upper_bound": chernoff,
        }

    p_eq = float(np.mean(b_arr))
    eq_res = _summarize_series(p_eq, b_arr, apply_chernoff=True)

    p_pool = float(np.sum(s_arr) / float(n_tot))
    n_bar = float(np.mean(n_arr))
    psi = (s_arr - p_pool * n_arr) / max(n_bar, 1e-12)
    pool_res = _summarize_series(p_pool, psi, apply_chernoff=False)

    naive_se = math.sqrt(max(p_pool * (1.0 - p_pool), 1e-12) / float(n_tot))
    infl = (
        (pool_res["se_hac"] / naive_se) ** 2
        if (pool_res["se_hac"] is not None and naive_se > 1e-15)
        else None
    )
    return {
        "alpha": a,
        "n_days": t_days,
        "n_total_obs": n_tot,
        "hac_lag": int(eq_res["hac_lag"]),
        "equal_day": eq_res,
        "pooled_hac": pool_res,
        "naive_iid_se": float(naive_se),
        "effective_cluster_inflation_factor": float(infl) if infl is not None else None,
    }


def evaluate_portfolio_level_var_es(
    portfolio_returns: np.ndarray,
    portfolio_var_forecast: np.ndarray,
    *,
    alpha: float = 0.05,
    portfolio_es_forecast: np.ndarray | None = None,
) -> dict[str, Any]:
    """Astra `P0-8` (§25.3) chronological portfolio-level VaR/ES Kupiec & Christoffersen audit."""
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    r = np.asarray(portfolio_returns, dtype=np.float64).reshape(-1)
    v = np.asarray(portfolio_var_forecast, dtype=np.float64).reshape(-1)
    if r.size != v.size:
        raise ValueError(f"Portfolio VaR length mismatch: returns={r.size} != var={v.size}")
    ok = np.isfinite(r) & np.isfinite(v)
    if portfolio_es_forecast is not None:
        es_f = np.asarray(portfolio_es_forecast, dtype=np.float64).reshape(-1)
        if es_f.size != r.size:
            raise ValueError(f"Portfolio ES length mismatch: returns={r.size} != es={es_f.size}")
        ok = ok & np.isfinite(es_f)
    else:
        es_f = None

    rv = r[ok]
    vv = v[ok]
    n = int(rv.size)
    if n == 0:
        return {
            "alpha": float(alpha),
            "n_days": 0,
            "n_breaches": 0,
            "breach_rate": None,
            "kupiec": _kupiec_pof_test(np.zeros((0,), dtype=bool), alpha=alpha),
            "christoffersen_ind_lr": None,
            "christoffersen_ind_p": None,
            "christoffersen_cc_lr": None,
            "christoffersen_cc_p": None,
            "realized_es": None,
            "mean_forecast_var": None,
            "mean_forecast_es": None,
            "acerbi_szekely_z2": None,
        }

    breaches = rv < vv
    kup = _kupiec_pof_test(breaches, alpha=alpha)

    # Christoffersen (1998) Markov transition counts (n00, n01, n10, n11)
    b0 = breaches[:-1]
    b1 = breaches[1:]
    n00 = int(np.sum((~b0) & (~b1)))
    n01 = int(np.sum((~b0) & b1))
    n10 = int(np.sum(b0 & (~b1)))
    n11 = int(np.sum(b0 & b1))
    pi0 = float(n01) / float(n00 + n01) if (n00 + n01) > 0 else 0.0
    pi1 = float(n11) / float(n10 + n11) if (n10 + n11) > 0 else 0.0
    pi_all = float(n01 + n11) / float(max(n00 + n01 + n10 + n11, 1))

    def _ll_binom(k: int, m: int, p: float) -> float:
        out = 0.0
        if k > 0 and p > 0.0:
            out += k * math.log(p)
        if m - k > 0 and p < 1.0:
            out += (m - k) * math.log(1.0 - p)
        return out

    ll_ind_null = _ll_binom(n01 + n11, n00 + n01 + n10 + n11, pi_all)
    ll_ind_alt = _ll_binom(n01, n00 + n01, pi0) + _ll_binom(n11, n10 + n11, pi1)
    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    p_ind = float(stats.chi2.sf(lr_ind, df=1))
    lr_cc = float(kup["kupiec_lr"]) + lr_ind
    p_cc = float(stats.chi2.sf(lr_cc, df=2))

    realized_es = float(np.mean(rv[breaches])) if np.any(breaches) else None
    mean_es_f = float(np.mean(es_f[ok])) if es_f is not None else None
    z2: float | None = None
    if es_f is not None:
        es_v = es_f[ok]
        # Acerbi-Szekely (2014) Z2 for signed returns (`rv < 0`, `es_v < 0`):
        # Z2 = 1 - mean(rv * 1{rv < VaR} / (alpha * es_v)) -> 0.0 calibrated, < 0 underestimation!
        denom = a * np.minimum(es_v, -1e-6)
        z2 = 1.0 - float(np.mean(np.where(breaches, rv / denom, 0.0)))

    return {
        "alpha": float(alpha),
        "n_days": n,
        "n_breaches": int(np.sum(breaches)),
        "breach_rate": float(np.mean(breaches)),
        "kupiec": kup,
        "transitions": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
        "christoffersen_ind_lr": lr_ind,
        "christoffersen_ind_p": p_ind,
        "christoffersen_cc_lr": lr_cc,
        "christoffersen_cc_p": p_cc,
        "realized_es": realized_es,
        "mean_forecast_var": float(np.mean(vv)),
        "mean_forecast_es": mean_es_f,
        "acerbi_szekely_z2": z2,
    }


def estimate_causal_portfolio_var05_series(
    portfolio_returns: np.ndarray,
    *,
    alpha: float = 0.05,
    lookback: int = 60,
    maturity_lag: int = 2,
    min_obs: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling portfolio `(VaR_alpha, ES_alpha)` from matured `s <= t - lag`."""
    r = np.asarray(portfolio_returns, dtype=np.float64).reshape(-1)
    t_len = int(r.size)
    lag = max(1, int(maturity_lag))
    lb = max(int(min_obs), int(lookback))
    var_out = np.full((t_len,), np.nan, dtype=np.float64)
    es_out = np.full((t_len,), np.nan, dtype=np.float64)
    for t in range(t_len):
        end_excl = t - lag + 1
        if end_excl <= 0:
            continue
        start = max(0, end_excl - lb)
        hist = r[start:end_excl]
        hist = hist[np.isfinite(hist)]
        if hist.size < int(min_obs):
            continue
        qv = float(np.quantile(hist, float(alpha)))
        var_out[t] = qv
        tail = hist[hist <= qv]
        es_out[t] = float(np.mean(tail)) if tail.size > 0 else qv
    return var_out, es_out


def apply_adaptive_conformal_delayed_tails(
    conformal_params: Mapping[str, Any],
    sessions: Sequence[Mapping[str, Any]],
    quantiles_seq: Sequence[np.ndarray],
    *,
    enabled: bool = True,
    halflife_fast: float = 5.0,
    halflife_slow: float = 60.0,
    vol_ratio_bounds: tuple[float, float] = (0.5, 2.5),
    vol_eps: float = 1e-8,
    eta: float = 0.5,
    maturity_lag: int = 2,
    shift_bounds: tuple[float, float] = (-4.0, 6.0),
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Astra Upgrade 5 (`--adaptive-conformal-delayed`) strictly outside portfolio weights.

    - `enabled=False`: literal `0-ULP` pass-through to `apply_static_onesided_conformal_tails`.
    - `enabled=True`: combines causal fast/slow realized-vol ratio
      `d_t = clip(sqrt((v_{f,t} + eps) / (v_{s,t} + eps)), lo, hi)`,
      `q'_t = m_t + d_t * (q_t - m_t)` with strictly matured delayed conformal feedback
      `c_{t+1}^pm = clip(c_t^pm + eta * (B_matured^pm - tau_tail))` where outcomes are revealed
      ONLY once `t_decision >= t_issue + maturity_lag` (`0-ULP` invariant to future `t' > t` and
      to unmatured `y_s` for `s > t - maturity_lag`!).
    """
    if not enabled:
        static_q = apply_static_onesided_conformal_tails(conformal_params, sessions, quantiles_seq)
        return static_q, {
            "enabled": False,
            "method": "static_passthrough_0ulp",
            "outside_portfolio_weights_0ulp": True,
        }

    if len(sessions) != len(quantiles_seq):
        raise ValueError(f"sessions len={len(sessions)} != quantiles_seq len={len(quantiles_seq)}")
    lag = max(1, int(maturity_lag))
    taus = [float(t) for t in conformal_params["quantile_levels"]]
    idx_map = {round(t, 4): i for i, t in enumerate(taus)}
    i05, i10, i50 = idx_map[0.05], idx_map[0.10], idx_map[0.50]
    i90, i95 = idx_map[0.90], idx_map[0.95]

    c_lo, c_hi = float(shift_bounds[0]), float(shift_bounds[1])
    d_lo, d_hi = float(vol_ratio_bounds[0]), float(vol_ratio_bounds[1])
    c_lo05 = float(np.clip(float(conformal_params["delta_lo_05"]), c_lo, c_hi))
    c_lo10 = float(np.clip(float(conformal_params["delta_lo_10"]), c_lo, c_hi))
    c_hi90 = float(np.clip(float(conformal_params["delta_hi_90"]), c_lo, c_hi))
    c_hi95 = float(np.clip(float(conformal_params["delta_hi_95"]), c_lo, c_hi))

    alpha_f = 1.0 - math.exp(-math.log(2.0) / max(float(halflife_fast), 0.5))
    alpha_s = 1.0 - math.exp(-math.log(2.0) / max(float(halflife_slow), 1.0))
    v_fast: float | None = None
    v_slow: float | None = None

    # FIFO pending queue storing `(t_issue, q_cal_issue, y_issue, vm_issue)` until matured
    pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    out_q: list[np.ndarray] = []
    d_trace: list[float] = []
    c05_trace: list[float] = []
    c95_trace: list[float] = []
    n_matured_updates = 0
    n_saturated_steps = 0

    for t, (sess, q_arr) in enumerate(zip(sessions, quantiles_seq, strict=True)):
        day_i = int(sess["day_int"])
        if day_i >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(
                f"MODE_A_SEAL_VIOLATION in adaptive_conformal_delayed: day_int={day_i}"
            )

        # 1. Process ONLY strictly matured past sessions (`t_issue + lag <= t`) BEFORE issuing q_t!
        while pending and (pending[0][0] + lag <= t):
            _, qp, yp, vmp = pending.pop(0)
            ok = vmp & np.isfinite(yp) & np.all(np.isfinite(qp), axis=1)
            if np.any(ok):
                yo = yp[ok]
                b_lo05 = float(np.mean(yo < qp[ok, i05]))
                b_lo10 = float(np.mean(yo < qp[ok, i10]))
                b_hi90 = float(np.mean(yo > qp[ok, i90]))
                b_hi95 = float(np.mean(yo > qp[ok, i95]))
                c_lo05 = float(np.clip(c_lo05 + float(eta) * (b_lo05 - 0.05), c_lo, c_hi))
                c_lo10 = float(np.clip(c_lo10 + float(eta) * (b_lo10 - 0.10), c_lo, c_hi))
                c_hi90 = float(np.clip(c_hi90 + float(eta) * (b_hi90 - 0.10), c_lo, c_hi))
                c_hi95 = float(np.clip(c_hi95 + float(eta) * (b_hi95 - 0.05), c_lo, c_hi))
                n_matured_updates += 1

        # 2. Causal fast/slow volatility ratio `d_t` from as-of `realized_vol[t]` ONLY
        q_raw = np.array(q_arr, dtype=np.float64, copy=True)
        v_raw = _to_numpy(sess["realized_vol"], np.float64).reshape(-1)[: q_raw.shape[0]]
        s = np.maximum(np.nan_to_num(v_raw, nan=0.02, posinf=0.25, neginf=0.02), 1e-3)
        v_sq_med = float(np.median(s * s)) if s.size > 0 else (0.02 * 0.02)
        if v_fast is None or v_slow is None:
            v_fast = v_sq_med
            v_slow = v_sq_med
        else:
            v_fast = (1.0 - alpha_f) * v_fast + alpha_f * v_sq_med
            v_slow = (1.0 - alpha_s) * v_slow + alpha_s * v_sq_med
        d_t = float(
            np.clip(math.sqrt((v_fast + float(vol_eps)) / (v_slow + float(vol_eps))), d_lo, d_hi)
        )

        # 3. Scale around median `m_t = q_50`, apply delayed shifts `c_t^pm * s`, keep monotone
        m_t = q_raw[:, i50 : i50 + 1]
        q = m_t + d_t * (q_raw - m_t)
        q[:, i05] = q[:, i05] - c_lo05 * s
        q[:, i10] = q[:, i10] - c_lo10 * s
        q[:, i90] = q[:, i90] + c_hi90 * s
        q[:, i95] = q[:, i95] + c_hi95 * s

        q[:, i05] = np.minimum(q[:, i05], q[:, i10])
        q[:, i95] = np.maximum(q[:, i95], q[:, i90])
        for j in range(i05 - 1, -1, -1):
            q[:, j] = np.minimum(q[:, j], q[:, j + 1])
        for j in range(i95 + 1, q.shape[1]):
            q[:, j] = np.maximum(q[:, j], q[:, j - 1])
        for j in range(i10 + 1, i90):
            q[:, j] = np.clip(q[:, j], q[:, j - 1], q[:, i90])

        out_q.append(q)
        d_trace.append(d_t)
        c05_trace.append(c_lo05)
        c95_trace.append(c_hi95)
        if any(
            abs(cv - c_lo) < 1e-9 or abs(cv - c_hi) < 1e-9
            for cv in (c_lo05, c_lo10, c_hi90, c_hi95)
        ):
            n_saturated_steps += 1

        # Enqueue current session outcome ONLY for future release at `t + lag`
        y_raw = _to_numpy(sess["target_returns"], np.float64)
        y_t = y_raw[:, 0].reshape(-1) if y_raw.ndim == 2 else y_raw.reshape(-1)
        vm_t = _to_numpy(sess["target_valid_mask"], bool).reshape(-1)
        pending.append((t, q.copy(), y_t[: q.shape[0]].copy(), vm_t[: q.shape[0]].copy()))

    d_arr = np.asarray(d_trace, dtype=np.float64) if d_trace else np.ones((1,), dtype=np.float64)
    return out_q, {
        "enabled": True,
        "method": "adaptive_conformal_delayed",
        "maturity_lag_sessions": lag,
        "eta": float(eta),
        "halflife_fast": float(halflife_fast),
        "halflife_slow": float(halflife_slow),
        "n_sessions": len(out_q),
        "n_matured_feedback_updates": n_matured_updates,
        "controller_saturation_frac": float(n_saturated_steps) / float(max(len(out_q), 1)),
        "d_t_min": float(np.min(d_arr)),
        "d_t_mean": float(np.mean(d_arr)),
        "d_t_max": float(np.max(d_arr)),
        "final_shifts": {
            "c_lo_05": c_lo05,
            "c_lo_10": c_lo10,
            "c_hi_90": c_hi90,
            "c_hi_95": c_hi95,
        },
        "outside_portfolio_weights_0ulp": True,
        "exchangeability_claim": "EMPIRICAL_OOS_COVERAGE_ONLY_NO_TEXTBOOK_EXCHANGEABILITY_ASSUMED",
    }


def evaluate_conformal_tails_report(
    sessions: Sequence[Mapping[str, Any]],
    raw_quantiles_seq: Sequence[np.ndarray],
    cal_quantiles_seq: Sequence[np.ndarray],
    *,
    quantile_levels: Sequence[float] = CANONICAL_QUANTILE_LEVELS,
    adaptive_quantiles_seq: Sequence[np.ndarray] | None = None,
    include_daily_clustered_hac: bool = False,
    portfolio_returns: np.ndarray | None = None,
    portfolio_var05_by_variant: Mapping[str, np.ndarray] | None = None,
    hac_lag: int | None = None,
) -> dict[str, Any]:
    """Compare raw vs static (and optional adaptive delayed) conformal tails with optional P0-8 HAC.

    With default kwargs (`adaptive_quantiles_seq=None`, `include_daily_clustered_hac=False`,
    `portfolio_returns=None`), returns the exact legacy schema at literal `0-ULP` parity.
    """
    taus = [float(t) for t in quantile_levels]
    idx_map = {round(t, 4): i for i, t in enumerate(taus)}

    def _eval_one(q_seq: Sequence[np.ndarray], variant_key: str) -> dict[str, Any]:
        qs, ys = [], []
        breaches05_by_day: list[np.ndarray] = []
        for sess, q_arr in zip(sessions, q_seq, strict=True):
            q = np.asarray(q_arr, dtype=np.float64)
            y_raw = _to_numpy(sess["target_returns"], np.float64)
            y = y_raw[:, 0].reshape(-1) if y_raw.ndim == 2 else y_raw.reshape(-1)
            vm = _to_numpy(sess["target_valid_mask"], bool).reshape(-1)
            ok = vm & np.isfinite(y) & np.all(np.isfinite(q), axis=1)
            if np.any(ok):
                qo = q[ok]
                yo = y[ok]
                qs.append(qo)
                ys.append(yo)
                breaches05_by_day.append(yo < qo[:, idx_map[0.05]])
        if not qs:
            raise ValueError(
                f"No valid finite observations for conformal tail report ({variant_key})"
            )
        q_cat = np.concatenate(qs, axis=0)
        y_cat = np.concatenate(ys, axis=0)
        y_span = max(float(np.max(y_cat) - np.min(y_cat)), 1e-6)

        q05 = q_cat[:, idx_map[0.05]]
        q10 = q_cat[:, idx_map[0.10]]
        q50 = q_cat[:, idx_map[0.50]]
        q90 = q_cat[:, idx_map[0.90]]
        q95 = q_cat[:, idx_map[0.95]]

        pb05 = _pinball_loss(y_cat, q05, 0.05)
        pb10 = _pinball_loss(y_cat, q10, 0.10)
        pb90 = _pinball_loss(y_cat, q90, 0.90)
        pb95 = _pinball_loss(y_cat, q95, 0.95)
        is80 = _interval_score(y_cat, q10, q90, alpha=0.20)
        is90 = _interval_score(y_cat, q05, q95, alpha=0.10)
        wis = (0.5 * float(np.mean(np.abs(y_cat - q50))) + 0.10 * is80 + 0.05 * is90) / 2.5

        out: dict[str, Any] = {
            "n_obs": int(y_cat.size),
            "tail_exceedance_05": float(np.mean(y_cat < q05)),
            "tail_exceedance_10": float(np.mean(y_cat < q10)),
            "tail_upper_cov_90": float(np.mean(y_cat <= q90)),
            "tail_upper_cov_95": float(np.mean(y_cat <= q95)),
            "picp_80": float(np.mean((y_cat >= q10) & (y_cat <= q90))),
            "picp_90": float(np.mean((y_cat >= q05) & (y_cat <= q95))),
            "pinaw_80": float(np.mean(q90 - q10)) / y_span,
            "pinaw_90": float(np.mean(q95 - q05)) / y_span,
            "mean_width_80": float(np.mean(q90 - q10)),
            "mean_width_90": float(np.mean(q95 - q05)),
            "pinball_05": pb05,
            "pinball_10": pb10,
            "pinball_90": pb90,
            "pinball_95": pb95,
            "pinball_4tail_mean": 0.25 * (pb05 + pb10 + pb90 + pb95),
            "wis_80_90": wis,
            "var05_kupiec": _kupiec_pof_test(y_cat < q05, alpha=0.05),
        }
        if include_daily_clustered_hac or adaptive_quantiles_seq is not None:
            out["var05_daily_clustered_hac"] = daily_clustered_breach_hac_test(
                breaches05_by_day, alpha=0.05, hac_lag=hac_lag
            )
        if portfolio_returns is not None and portfolio_var05_by_variant is not None:
            p_var = portfolio_var05_by_variant.get(variant_key)
            if p_var is not None:
                out["var05_portfolio_level"] = evaluate_portfolio_level_var_es(
                    portfolio_returns, p_var, alpha=0.05
                )
        return out

    raw_rep = _eval_one(raw_quantiles_seq, "raw")
    static_rep = _eval_one(cal_quantiles_seq, "static_conformal")
    report: dict[str, Any] = {
        "exchangeability_claim": "EMPIRICAL_OOS_COVERAGE_ONLY_NO_TEXTBOOK_EXCHANGEABILITY_ASSUMED",
        "raw": raw_rep,
        "static_conformal": static_rep,
    }
    if adaptive_quantiles_seq is not None:
        adapt_rep = _eval_one(adaptive_quantiles_seq, "adaptive_conformal_delayed")
        err_static = abs(float(static_rep["tail_exceedance_05"]) - 0.05)
        err_adapt = abs(float(adapt_rep["tail_exceedance_05"]) - 0.05)
        rel_err_red = (err_static - err_adapt) / err_static if err_static > 1e-12 else 0.0
        wis_rel = (float(adapt_rep["wis_80_90"]) - float(static_rep["wis_80_90"])) / max(
            float(static_rep["wis_80_90"]), 1e-12
        )
        w90_rel = (float(adapt_rep["mean_width_90"]) - float(static_rep["mean_width_90"])) / max(
            float(static_rep["mean_width_90"]), 1e-12
        )
        report["adaptive_conformal_delayed"] = adapt_rep
        report["adaptive_vs_static_deltas"] = {
            "abs_tail05_err_static": err_static,
            "abs_tail05_err_adaptive": err_adapt,
            "rel_tail05_err_reduction": rel_err_red,
            "delta_picp_80": float(adapt_rep["picp_80"]) - float(static_rep["picp_80"]),
            "delta_picp_90": float(adapt_rep["picp_90"]) - float(static_rep["picp_90"]),
            "wis_rel_change": wis_rel,
            "width90_rel_change": w90_rel,
        }
    return report


# ---------------------------------------------------------------------------
# 6. Astra #4 #4 Conjunctive IUT Holm Helper (`H1..H6`) & Append-Only Trial Register
# ---------------------------------------------------------------------------

CANONICAL_H1_H6_HYPOTHESES: tuple[str, ...] = (
    "H1_CN_1x",
    "H2_CN_2x",
    "H3_CRYPTO_1x",
    "H4_CRYPTO_2x",
    "H5_US_HIST_1x",
    "H6_US_HIST_2x",
)
REQUIRED_IUT_COMPARATORS: tuple[str, ...] = (
    "B0b_ew64_passive",
    "B5_dfl_causal_band",
    "H_frozen_entry",
)
REQUIRED_IUT_SEEDS: tuple[int, ...] = (42, 137)
REQUIRED_IUT_BLOCKS: tuple[int, ...] = (20, 40)


def _holm_bonferroni_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    items = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value for {k}: {p}")
        running_max = max(running_max, min(1.0, p * float(m - rank)))
        adj[k] = running_max
    return adj


def evaluate_conjunctive_iut_holm_h1_h6(
    p_table: Mapping[str, Mapping[tuple[str, int, int] | str, float]],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Astra #4 #4 Conjunctive IUT Holm (`H1..H6 = {CN, CRYPTO, US_hist} x {1x, 2x}`).

    For each hypothesis `H_j`:
      `p_j = max_{b in {B0b, B5, H_frozen_entry}, s in {42, 137}, L in {20, 40}} p^+(b, s, L)`
    Then applies Holm-Bonferroni across `m = 6` (`0.05 / 6 = 0.008333...`). ALL 6 must pass!
    """
    missing_h = [h for h in CANONICAL_H1_H6_HYPOTHESES if h not in p_table]
    if missing_h:
        raise ValueError(f"CONJUNCTIVE_IUT_MISSING_HYPOTHESES: {missing_h}")

    iut_raw_p: dict[str, float] = {}
    bottlenecks: dict[str, dict[str, Any]] = {}
    for h in CANONICAL_H1_H6_HYPOTHESES:
        sub = p_table[h]
        max_p = -1.0
        worst_key: str | None = None
        for comp in REQUIRED_IUT_COMPARATORS:
            for sd in REQUIRED_IUT_SEEDS:
                for blk in REQUIRED_IUT_BLOCKS:
                    k_tup = (comp, sd, blk)
                    k_str = f"{comp}|s{sd}|b{blk}"
                    if k_tup in sub:
                        pv = float(sub[k_tup])
                    elif k_str in sub:
                        pv = float(sub[k_str])
                    else:
                        raise ValueError(f"CONJUNCTIVE_IUT_MISSING_COMPONENT in {h}: {k_str}")
                    if not math.isfinite(pv) or pv < 0.0 or pv > 1.0:
                        raise ValueError(f"Invalid p-value in {h}/{k_str}: {pv}")
                    if pv > max_p:
                        max_p = pv
                        worst_key = k_str
        iut_raw_p[h] = max_p
        bottlenecks[h] = {"worst_component": worst_key, "iut_p_raw": max_p}

    holm_adj = _holm_bonferroni_adjust(iut_raw_p)
    all_6_pass = all(holm_adj[h] < float(alpha) for h in CANONICAL_H1_H6_HYPOTHESES)
    return {
        "confirmation_scope": "HISTORICAL_TRANSPORTABILITY_ONLY_NOT_PROSPECTIVE_US",
        "alpha": float(alpha),
        "m_hypotheses": len(CANONICAL_H1_H6_HYPOTHESES),
        "holm_first_threshold": float(alpha) / float(len(CANONICAL_H1_H6_HYPOTHESES)),
        "iut_raw_p": iut_raw_p,
        "holm_adjusted_p": holm_adj,
        "bottlenecks": bottlenecks,
        "passed_hypotheses": [h for h in CANONICAL_H1_H6_HYPOTHESES if holm_adj[h] < float(alpha)],
        "failed_hypotheses": [h for h in CANONICAL_H1_H6_HYPOTHESES if holm_adj[h] >= float(alpha)],
        "all_6_conjunctive_pass": all_6_pass,
    }


class AppendOnlyTrialRegister:
    """SHA-256-chained append-only JSONL trial ledger for honest non-resettable DSR `N_trials`."""

    GENESIS_HASH: str = "0" * 64

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _read_entries_and_verify_chain(self) -> tuple[list[dict[str, Any]], str]:
        if not self.path.is_file():
            return [], self.GENESIS_HASH
        entries: list[dict[str, Any]] = []
        prev_hash = self.GENESIS_HASH
        seen_ids: set[str] = set()
        for lineno, raw_line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            if rec.get("prev_entry_sha256") != prev_hash:
                raise RuntimeError(
                    f"TRIAL_REGISTER_CHAIN_TAMPER at line {lineno}: "
                    f"expected prev={prev_hash}, got {rec.get('prev_entry_sha256')}"
                )
            claimed = str(rec.get("entry_sha256", ""))
            payload = {k: v for k, v in rec.items() if k != "entry_sha256"}
            recomputed = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                    "utf-8"
                )
            ).hexdigest()
            if claimed != recomputed:
                raise RuntimeError(
                    f"TRIAL_REGISTER_DIGEST_TAMPER at line {lineno}: {claimed} != {recomputed}"
                )
            tid = str(rec["trial_id"])
            if tid in seen_ids:
                raise RuntimeError(f"TRIAL_REGISTER_DUPLICATE_ID at line {lineno}: {tid}")
            seen_ids.add(tid)
            entries.append(rec)
            prev_hash = claimed
        return entries, prev_hash

    def append_trial(
        self,
        *,
        trial_id: str,
        market: str,
        family: str,
        trajectory: str,
        seed: int,
        preset: str,
        config_sha256: str,
        split_tag: str,
        dsr_counted: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        entries, prev_hash = self._read_entries_and_verify_chain()
        if any(str(e["trial_id"]) == str(trial_id) for e in entries):
            raise ValueError(f"Duplicate trial_id rejected fail-closed: {trial_id!r}")
        payload = sanitize_json_strict(
            {
                "seq": len(entries) + 1,
                "trial_id": str(trial_id),
                "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "market": str(market).strip().upper(),
                "family": str(family).strip().upper(),
                "trajectory": str(trajectory).strip().upper(),
                "seed": int(seed),
                "preset": str(preset),
                "config_sha256": str(config_sha256),
                "split_tag": str(split_tag),
                "dsr_counted": bool(dsr_counted),
                "metadata": dict(metadata) if metadata is not None else {},
                "prev_entry_sha256": prev_hash,
            }
        )
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        ).hexdigest()
        full_rec = {**payload, "entry_sha256": digest}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(full_rec, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            )
        return full_rec

    def count_trials(self, *, market: str | None = None, dsr_only: bool = True) -> int:
        entries, _ = self._read_entries_and_verify_chain()
        m_filt = None if market is None else str(market).strip().upper()
        cnt = 0
        for e in entries:
            if dsr_only and not bool(e.get("dsr_counted", True)):
                continue
            if m_filt is not None and str(e.get("market", "")).upper() != m_filt:
                continue
            cnt += 1
        return cnt


# ---------------------------------------------------------------------------
# 7. S362-AUD-5 Fail-Closed `--re-eval-archived-dir` Purge & Provenance Guard
# ---------------------------------------------------------------------------


def validate_re_eval_split_purge_and_provenance(
    *,
    ckpt_train_last_day: int | None,
    live_train_last_day: int,
    live_cal_first_day: int,
    ckpt_feat_sig: str | None,
    live_feat_sig: str,
    min_purge_days: int = 5,
    live_purge_sessions: int | None = None,
    min_purge_sessions: int = 5,
    allow_legacy_unprovenanced: bool = False,
    run_id: str = "",
) -> dict[str, Any]:
    """Fail-closed `S362-AUD-5` provenance & purge-gap guard for `--re-eval-archived-dir`.

    Enforces:
    1. Mode-A seal (`< 19723`) on `live_train_last_day`, `live_cal_first_day`, and
       `ckpt_train_last_day`.
    2. Fail-closed rejection of missing provenance keys (`ckpt_train_last_day` / `ckpt_feat_sig`)
       unless `allow_legacy_unprovenanced=True` is explicitly set (empty string `""` signature is
       ALWAYS rejected!).
    3. Strict `ckpt_train_last_day <= live_train_last_day` containment AND minimum calendar/H_O2O
       separation `live_cal_first_day - ckpt_train_last_day >= max(2, min_purge_days)` (plus
       optional `live_purge_sessions >= min_purge_sessions`).
    4. Exact `feature_pipeline_signature` match (`str(ckpt_feat_sig) == str(live_feat_sig)`).
    """
    tag = str(run_id) or "unknown_run"
    live_tr = int(live_train_last_day)
    live_cal = int(live_cal_first_day)
    if live_tr >= PRE_2024_EPOCH_DAY or live_cal >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(
            f"REEVAL_MODE_A_SEAL_VIOLATION ({tag}): live_train_last_day={live_tr}, "
            f"live_cal_first_day={live_cal} must be < {PRE_2024_EPOCH_DAY}"
        )
    min_gap = max(2, int(min_purge_days))
    if live_cal - live_tr < min_gap:
        raise RuntimeError(
            f"REEVAL_LIVE_PURGE_GAP_VIOLATION ({tag}): live_cal_first_day={live_cal} - "
            f"live_train_last_day={live_tr} = {live_cal - live_tr} < min_purge_days={min_gap}"
        )
    if live_purge_sessions is not None and int(live_purge_sessions) < int(min_purge_sessions):
        raise RuntimeError(
            f"REEVAL_LIVE_PURGE_SESSIONS_VIOLATION ({tag}): live_purge_sessions="
            f"{int(live_purge_sessions)} < min_purge_sessions={int(min_purge_sessions)}"
        )

    # Empty-string feature signature is ALWAYS a hard mismatch (never treated as legacy missing).
    if ckpt_feat_sig is not None and str(ckpt_feat_sig).strip() == "":
        raise RuntimeError(
            f"REEVAL_FEATURE_PIPELINE_MISMATCH ({tag}): checkpoint feature_pipeline_signature is "
            f"empty string '' != live {live_feat_sig}"
        )

    missing_keys: list[str] = []
    if ckpt_train_last_day is None:
        missing_keys.append("train_last_day")
    if ckpt_feat_sig is None:
        missing_keys.append("feature_pipeline_signature")
    if missing_keys and not bool(allow_legacy_unprovenanced):
        raise RuntimeError(
            f"REEVAL_MISSING_PROVENANCE_KEYS ({tag}): checkpoint missing {missing_keys} "
            f"(pass allow_legacy_unprovenanced=True only for explicitly approved legacy ckpts)"
        )

    cal_gap_days: int | None = None
    if ckpt_train_last_day is not None:
        ck_tr = int(ckpt_train_last_day)
        if ck_tr >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(
                f"REEVAL_MODE_A_SEAL_VIOLATION ({tag}): checkpoint train_last_day={ck_tr} "
                f">= {PRE_2024_EPOCH_DAY}"
            )
        if ck_tr >= live_cal:
            raise RuntimeError(
                f"REEVAL_TRAIN_CAL_OVERLAP_VIOLATION ({tag}): checkpoint "
                f"train_last_day={ck_tr} >= live cal_stage2_first_day={live_cal}"
            )
        if ck_tr > live_tr:
            raise RuntimeError(
                f"REEVAL_TRAIN_PURGE_BOUNDARY_VIOLATION ({tag}): checkpoint "
                f"train_last_day={ck_tr} > live train_last_day={live_tr} "
                f"(breaches split purge & H_O2O maturity boundary!)"
            )
        cal_gap_days = live_cal - ck_tr
        if cal_gap_days < min_gap:
            raise RuntimeError(
                f"REEVAL_PURGE_GAP_VIOLATION ({tag}): live_cal_first_day({live_cal}) - "
                f"ckpt_train_last_day({ck_tr}) = {cal_gap_days} < min_purge_days={min_gap}"
            )

    sig_matched = False
    if ckpt_feat_sig is not None:
        if str(ckpt_feat_sig) != str(live_feat_sig):
            raise RuntimeError(
                f"REEVAL_FEATURE_PIPELINE_MISMATCH ({tag}): checkpoint "
                f"feature_pipeline_signature={ckpt_feat_sig} != live {live_feat_sig}"
            )
        sig_matched = True

    return {
        "verified": True,
        "run_id": tag,
        "ckpt_train_last_day": int(ckpt_train_last_day)
        if ckpt_train_last_day is not None
        else None,
        "live_train_last_day": live_tr,
        "live_cal_first_day": live_cal,
        "train_to_cal_calendar_gap_days": cal_gap_days,
        "min_purge_days": min_gap,
        "live_purge_sessions": int(live_purge_sessions)
        if live_purge_sessions is not None
        else None,
        "feature_pipeline_signature_matched": sig_matched,
        "legacy_checkpoint_missing_provenance_keys": bool(missing_keys),
        "missing_provenance_keys": missing_keys,
    }

"""MARS-TITAN V15 — Wave 4 Pillar A: C++20 `0-Femto` Simulator Stage 1 & 2 Bridge + Python Mirror.

3-Model Locked Master Spec (#844 Astra Team #5 + #855 Neon XHigh + #867 Carbon High):
- Lock 1: Exact `OW2` (`mode=2`) Gatheral Q64/Q32 root-dollar impact (`0-bit` C++20 <-> Python
  parity, single chronological `trunc0` decay, unconditional fail-closed `E1`, exact `E_OW2_USD`
  in femto-USD, exact pre-trade overhang `(alpha_P*h_P + alpha_T*h_T)/2^96`, step-0 & mid-episode
  mode provenance guards, `0-bit` legacy mode `0/1` delegation).
- Lock 2: Exact tranche-summed `Wave4FillResult` (`L2` book walk + `OW2` overflow + adverse
  half-spread + Stage-2 exact `UInt512`/big-int telescoping `3/2` temporary impact work), feeding
  `signed_notional_femto` straight into cash/fees/turnover (killing `P27` VWAP-rounding arbitrage
  and guaranteeing `0-femto` child-order splitting invariance `SIM-REAL-05b`).
- Lock 3: Exact `O(1)` 256-bit incremental portfolio ledger (`0` `i128` overflow up to `N=15,000+`),
  canonical `asset_uid` sorting (`100%` `B01` permutation invariance), Theorem-Exact 3-Piece
  Monotone Split (Pass 1a recalls + closes, Pass 1b PM net-hedging valley curing `P26`, Pass 2
  32-step `Q32` bisection + canonical 1-lot top-up), and single-sort `O(N log N)` realistic forced
  liquidation (`OW2` + half-spread + `5%` ADV POV curing `P15`/`P17`).
- Lock 4: Stage-1 `0`-byte V3 wire ABI + Stage-2 optional companion structs (`V15BarInputV3Ex 208B`,
  `V15AssetStateV3Ex 1552B`, `V15StepConfigV3Ex 120B`, `V15AccountWave4Ext 112B`), strictly causal
  `pre_mark_v`, zero self-marking, Shumway delisting tiers (`-30%/-55%/-100%`), `locate_cap_micro`
  + `recall_pending_micro`, SEC Rule 201 SSR (`low_px_i64`, `ssr_until_session_id`), segregated
  `short_proceeds_femto` + 3-rate calendar accrual, `.v15b` unclipped `cpu_eval_tape` /
  `terminal_events` (`DecisionView[t]` vs `ExecutionView[t+1]`), and causal `<= t-1` 21d `EDGE`
  half-spread estimator.

ZERO edits to `/home/gonzalo/mars-titan/`. ZERO bare `assert`s. ZERO top-level `torch` imports.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import struct
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mars_titan.v15.rl_worlds.exact_math_py import (
    BOOK_MAX_LEVELS,
    CRYPTO_LIQ_FEE_PPB,
    DEPL_TABLE_SLOTS,
    FEMTO_SCALE,
    I64_MAX,
    I64_MIN,
    I128_MAX,
    I128_MIN,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BIT_BUY_EXEC,
    TRAD_BIT_DELIST_TERMINAL,
    TRAD_BIT_HALTED,
    TRAD_BIT_SELL_EXEC,
    TRAD_BIT_SHORTABLE,
    TRAD_BIT_SSR_ACTIVE,
    U64_MAX,
    V15_EXEC_BANKRUPT_HALT,
    V15_EXEC_CN_T1_LOCKED,
    V15_EXEC_HALTED,
    V15_EXEC_INSUFFICIENT_BUYING_POWER,
    V15_EXEC_LOT_OR_MIN_REJECT,
    V15_EXEC_MARGIN_LIQUIDATION,
    V15_EXEC_NO_ORDER,
    V15_EXEC_NOT_SHORTABLE,
    V15_EXEC_OK,
    V15_EXEC_PARTIAL_CAP,
    V15_EXEC_SIDE_FORBIDDEN,
    V15_EXEC_SSR_BLOCKED,
    V15_MARGIN_AUTO,
    V15_MARGIN_CASH,
    V15_MARGIN_CRYPTO_PERP,
    V15_MARGIN_PORTFOLIO,
    V15_MARGIN_REG_T,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    V15_SIM_ARITH_OVERFLOW,
    V15_SIM_INVALID_ARGUMENT,
    V15_SIM_OK,
    V15_SIM_UNVALUED_HOLDING,
    BarInputV3Py,
    CTypesAccountExtV3,
    CTypesAccountStateV3,
    CTypesAssetStateV3,
    CTypesBarInputV3,
    CTypesFlatBookL2,
    CTypesI128Wire,
    CTypesStepConfigV3,
    CTypesTradeOutputV3,
    FlatBookL2Py,
    StepConfigV3Py,
    TradeOutputV3Py,
    _ct_account_to_py,
    _ct_asset_to_py,
    _py_account_ext_to_ct,
    _py_account_to_ct,
    _py_asset_to_ct,
    book_query_and_deplete_level_py,
    exp_neg_q32_py,
    step_world_v3_py,
)

# ---------------------------------------------------------------------------
# Wave 4 Constants & Hard Data Seal Boundaries
# ---------------------------------------------------------------------------

V15_OW_IMPACT_GATHERAL_Q64_OW2: int = 2
V15_POV_CAP_ZERO_SENTINEL: int = -1

W4_FLAG_TEMP_3_2_IMPACT: int = 1 << 0
W4_FLAG_SEGREGATED_SHORT_PROCEEDS: int = 1 << 1
W4_FLAG_3PIECE_PM_BISECTION: int = 1 << 2
W4_FLAG_LOCATE_RECALL_QUEUE: int = 1 << 3
W4_FLAG_REALISTIC_FORCED_LIQ: int = 1 << 4

W4_PHASE_AUCTION_OPEN: int = 1 << 0
W4_PHASE_CONTINUOUS: int = 1 << 1
W4_PHASE_HALT_REOPEN: int = 1 << 2

W4_SHUMWAY_EXPLICIT: int = 0
W4_SHUMWAY_MINUS_30: int = 1
W4_SHUMWAY_MINUS_55: int = 2
W4_SHUMWAY_MINUS_100: int = 3

MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01 inclusive (DS1 floor)
MODE_A_DISCOVERY_MAX_DAY: int = 18627  # 2020-12-31 inclusive
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01 inclusive
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31 inclusive
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 strictly sealed
RESERVE_GAP_RESET_DAYS: int = 30


def resolve_default_wave4_lib_path() -> Path:
    """Resolve canonical Wave 4 C++20 shared library via env override or repo build tree."""
    env_path = os.environ.get("MARS_TITAN_WAVE4_NATIVE_LIBRARY", "").strip()
    if env_path:
        return Path(env_path)
    repo_candidate = (
        Path(__file__).resolve().parents[4]
        / "build"
        / "native"
        / "v15-release"
        / "libv15_wave4_sim_upgrade.so"
    )
    return repo_candidate


DEFAULT_WAVE4_LIB_PATH: Path = resolve_default_wave4_lib_path()

_TS_SENTINEL_I64: int = I64_MIN
_W4_SSR_UNSET_SESSION_ID: int = I64_MIN
_D_Q30: int = 1 << 30
_SCALE_1E18: int = 1_000_000_000 * 1_000_000_000
# Largest IEEE-754 float64 strictly representable inside signed int64 without cast overflow.
_MAX_SAFE_I64_F64: float = float((1 << 63) - 1024)


class Wave4SimError(RuntimeError):
    """Fail-closed exception for Wave 4 simulator ABI, math, or conservation errors."""


class Wave4SealError(ValueError):
    """Fail-closed exception for Mode-A / Reserve / Mode-B or causal boundary violations."""


# ---------------------------------------------------------------------------
# Exact Stage-2 Companion ctypes Structs (Byte-Exact with wave4_v15_sim_upgrade.hpp)
# ---------------------------------------------------------------------------


class CTypesBarInputV3Ex(ct.Structure):
    _fields_ = [
        ("base", CTypesBarInputV3),
        ("low_px_i64", ct.c_int64),
        ("half_spread_ppb", ct.c_int64),
        ("temp_impact_r_ppb", ct.c_int64),
        ("locate_cap_micro", ct.c_int64),
        ("recall_qty_micro", ct.c_int64),
        ("session_id", ct.c_int64),
        ("phase_flags", ct.c_uint8),
        ("delist_shumway_tier", ct.c_uint8),
        ("reserved_ex", ct.c_uint8 * 6),
    ]


class CTypesAssetStateV3Ex(ct.Structure):
    _fields_ = [
        ("base", CTypesAssetStateV3),
        ("last_market_mark_px_i64", ct.c_int64),
        ("v_used_session_micro", ct.c_int64),
        ("recall_pending_micro", ct.c_int64),
        ("ssr_until_session_id", ct.c_int64),
    ]


class CTypesStepConfigV3Ex(ct.Structure):
    _fields_ = [
        ("base", CTypesStepConfigV3),
        ("credit_rate_ppb", ct.c_int64),
        ("debit_rate_ppb", ct.c_int64),
        ("short_collateral_rate_ppb", ct.c_int64),
        ("calendar_days_accrual", ct.c_uint32),
        ("wave4_flags", ct.c_uint32),
        ("stale_haircut_ppb", ct.c_uint64),
    ]


class CTypesAccountWave4Ext(ct.Structure):
    _fields_ = [
        ("short_proceeds_femto", CTypesI128Wire),
        ("ow2_energy_trans_femto", CTypesI128Wire),
        ("ow2_energy_total_femto", CTypesI128Wire),
        ("spread_cost_femto", CTypesI128Wire),
        ("temp_impact_femto", CTypesI128Wire),
        ("financing_net_femto", CTypesI128Wire),
        ("phase_receipt_bits", ct.c_uint64),
        ("reserved", ct.c_uint64),
    ]


class CTypesWave4AbiLayout(ct.Structure):
    _fields_ = [
        ("sizeof_asset_v3", ct.c_uint32),
        ("sizeof_bar_v3", ct.c_uint32),
        ("sizeof_account_v3", ct.c_uint32),
        ("sizeof_account_ext_v3", ct.c_uint32),
        ("sizeof_trade_v3", ct.c_uint32),
        ("sizeof_cfg_v3", ct.c_uint32),
        ("sizeof_bar_v3_ex", ct.c_uint32),
        ("sizeof_asset_v3_ex", ct.c_uint32),
        ("sizeof_cfg_v3_ex", ct.c_uint32),
        ("sizeof_account_w4_ext", ct.c_uint32),
    ]


EXPECTED_ABI_SIZES: dict[str, int] = {
    "asset_v3": 1520,
    "bar_v3": 152,
    "account_v3": 160,
    "account_ext_v3": 80,
    "trade_v3": 56,
    "cfg_v3": 80,
    "bar_v3_ex": 208,
    "asset_v3_ex": 1552,
    "cfg_v3_ex": 120,
    "account_w4_ext": 112,
    "abi_layout": 40,
}


def verify_wave4_ctypes_abi_layout() -> dict[str, int]:
    """Fail-closed verification of Stage-1 (`0`-byte V3 break) & Stage-2 `V3Ex` ctypes layouts."""
    actual = {
        "asset_v3": ct.sizeof(CTypesAssetStateV3),
        "bar_v3": ct.sizeof(CTypesBarInputV3),
        "account_v3": ct.sizeof(CTypesAccountStateV3),
        "account_ext_v3": ct.sizeof(CTypesAccountExtV3),
        "trade_v3": ct.sizeof(CTypesTradeOutputV3),
        "cfg_v3": ct.sizeof(CTypesStepConfigV3),
        "bar_v3_ex": ct.sizeof(CTypesBarInputV3Ex),
        "asset_v3_ex": ct.sizeof(CTypesAssetStateV3Ex),
        "cfg_v3_ex": ct.sizeof(CTypesStepConfigV3Ex),
        "account_w4_ext": ct.sizeof(CTypesAccountWave4Ext),
        "abi_layout": ct.sizeof(CTypesWave4AbiLayout),
    }
    for name, exp_sz in EXPECTED_ABI_SIZES.items():
        if actual[name] != exp_sz:
            raise Wave4SimError(
                f"WAVE4_CTYPES_ABI_MISMATCH[{name}]: got {actual[name]}B, expected {exp_sz}B"
            )
    return actual


# Verify ctypes ABI layout immediately upon import (fail-closed, zero bare asserts).
verify_wave4_ctypes_abi_layout()


def clone_ctype_struct(obj: ct.Structure) -> ct.Structure:
    """Return an exact byte-copy of a ctypes Structure."""
    cls = type(obj)
    out = cls()
    ct.memmove(ct.addressof(out), ct.addressof(obj), ct.sizeof(cls))
    return out


# ---------------------------------------------------------------------------
# Zero-Copy ctypes Native Bridge (`libv15_wave4_sim_upgrade.so`)
# ---------------------------------------------------------------------------


class Wave4NativeLib:
    """Zero-copy ctypes bridge to the isolated C++20 Wave 4 simulator shared library."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self.lib_path = resolve_default_wave4_lib_path() if lib_path is None else Path(lib_path)
        if not self.lib_path.is_file():
            raise Wave4SimError(f"WAVE4_NATIVE_LIB_NOT_FOUND: {self.lib_path}")
        self._lib = ct.CDLL(str(self.lib_path))
        self._bind_signatures()
        self.verify_native_abi_handshake()

    def _bind_signatures(self) -> None:
        lib = self._lib
        lib.v15_wave4_get_abi_layout.argtypes = [ct.POINTER(CTypesWave4AbiLayout)]
        lib.v15_wave4_get_abi_layout.restype = None

        lib.v15_wave4_ow2_step_bar_standalone.argtypes = [
            ct.POINTER(ct.c_int64),
            ct.POINTER(ct.c_int64),
            ct.c_int64,
            ct.c_int64,
            ct.c_uint64,
            ct.c_uint64,
            ct.c_uint64,
            ct.c_int64,
            ct.c_uint64,
            ct.c_int64,
            ct.c_int64,
            ct.POINTER(ct.c_int64),
            ct.POINTER(CTypesI128Wire),
        ]
        lib.v15_wave4_ow2_step_bar_standalone.restype = ct.c_int32

        lib.v15_wave4_ow2_energy_femto.argtypes = [
            ct.c_uint32,
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesI128Wire),
            ct.POINTER(CTypesI128Wire),
        ]
        lib.v15_wave4_ow2_energy_femto.restype = ct.c_int32

        lib.v15_wave4_ow2_pretrade_overhang.argtypes = [
            ct.c_int64,
            ct.c_int64,
            ct.c_int64,
            ct.c_int64,
            ct.c_uint64,
            ct.c_uint64,
            ct.c_uint64,
            ct.c_uint64,
            ct.POINTER(ct.c_double),
        ]
        lib.v15_wave4_ow2_pretrade_overhang.restype = ct.c_int32

        lib.v15_wave4_temp_impact_3_2_work_femto.argtypes = [
            ct.c_int64,
            ct.c_int64,
            ct.c_int64,
            ct.c_uint64,
            ct.c_uint64,
            ct.POINTER(CTypesI128Wire),
        ]
        lib.v15_wave4_temp_impact_3_2_work_femto.restype = ct.c_int32

        lib.v15_step_world_v3_wave4.argtypes = [
            ct.POINTER(CTypesStepConfigV3),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesBarInputV3),
            ct.POINTER(ct.c_int64),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesAccountExtV3),
            ct.POINTER(CTypesFlatBookL2),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesAccountExtV3),
            ct.POINTER(CTypesTradeOutputV3),
            ct.POINTER(CTypesStepConfigV3Ex),
            ct.POINTER(CTypesAssetStateV3Ex),
            ct.POINTER(CTypesBarInputV3Ex),
            ct.POINTER(CTypesAccountWave4Ext),
            ct.POINTER(CTypesAssetStateV3Ex),
            ct.POINTER(CTypesAccountWave4Ext),
        ]
        lib.v15_step_world_v3_wave4.restype = ct.c_int32

        lib.v15_rollout_v3_wave4_soa.argtypes = [
            ct.c_uint32,
            ct.c_uint32,
            ct.POINTER(CTypesStepConfigV3),
            ct.POINTER(CTypesBarInputV3),
            ct.POINTER(ct.c_int64),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesAccountExtV3),
            ct.POINTER(CTypesFlatBookL2),
            ct.POINTER(CTypesStepConfigV3Ex),
            ct.POINTER(CTypesBarInputV3Ex),
            ct.POINTER(CTypesAssetStateV3Ex),
            ct.POINTER(CTypesAccountWave4Ext),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesAccountExtV3),
            ct.POINTER(CTypesAssetStateV3Ex),
            ct.POINTER(CTypesAccountWave4Ext),
            ct.POINTER(CTypesI128Wire),
            ct.POINTER(CTypesI128Wire),
            ct.POINTER(CTypesI128Wire),
            ct.POINTER(CTypesI128Wire),
            ct.POINTER(ct.c_uint8),
        ]
        lib.v15_rollout_v3_wave4_soa.restype = ct.c_int32

        lib.v15_wave4_sha256_state_digest.argtypes = [
            ct.c_uint32,
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesAccountExtV3),
            ct.POINTER(CTypesTradeOutputV3),
            ct.POINTER(CTypesAccountWave4Ext),
            ct.POINTER(CTypesAssetStateV3Ex),
            ct.POINTER(ct.c_uint8),
        ]
        lib.v15_wave4_sha256_state_digest.restype = None

    def verify_native_abi_handshake(self) -> dict[str, int]:
        lay = CTypesWave4AbiLayout()
        self._lib.v15_wave4_get_abi_layout(ct.byref(lay))
        cpp_sizes = {
            "asset_v3": int(lay.sizeof_asset_v3),
            "bar_v3": int(lay.sizeof_bar_v3),
            "account_v3": int(lay.sizeof_account_v3),
            "account_ext_v3": int(lay.sizeof_account_ext_v3),
            "trade_v3": int(lay.sizeof_trade_v3),
            "cfg_v3": int(lay.sizeof_cfg_v3),
            "bar_v3_ex": int(lay.sizeof_bar_v3_ex),
            "asset_v3_ex": int(lay.sizeof_asset_v3_ex),
            "cfg_v3_ex": int(lay.sizeof_cfg_v3_ex),
            "account_w4_ext": int(lay.sizeof_account_w4_ext),
        }
        for key, cpp_sz in cpp_sizes.items():
            if cpp_sz != EXPECTED_ABI_SIZES[key]:
                raise Wave4SimError(
                    f"WAVE4_NATIVE_ABI_MISMATCH[{key}]: "
                    f"C++={cpp_sz}B vs Py={EXPECTED_ABI_SIZES[key]}B"
                )
        return cpp_sizes

    def ow2_step_bar_standalone(
        self,
        jp_q32: int,
        jt_q32: int,
        open_px: int,
        adv_micro: int,
        sigma_q32: int,
        lam_p_q32: int,
        lam_t_q32: int,
        q_filled: int,
        gamma_q32: int,
        lower_px: int,
        upper_px: int,
    ) -> tuple[int, int, int, int, int]:
        c_jp = ct.c_int64(jp_q32)
        c_jt = ct.c_int64(jt_q32)
        c_px = ct.c_int64(0)
        c_wk = CTypesI128Wire()
        st = int(
            self._lib.v15_wave4_ow2_step_bar_standalone(
                ct.byref(c_jp),
                ct.byref(c_jt),
                ct.c_int64(open_px),
                ct.c_int64(adv_micro),
                ct.c_uint64(sigma_q32),
                ct.c_uint64(lam_p_q32),
                ct.c_uint64(lam_t_q32),
                ct.c_int64(q_filled),
                ct.c_uint64(gamma_q32),
                ct.c_int64(lower_px),
                ct.c_int64(upper_px),
                ct.byref(c_px),
                ct.byref(c_wk),
            )
        )
        return st, int(c_jp.value), int(c_jt.value), int(c_px.value), c_wk.to_int()

    def ow2_energy_femto(self, assets: Sequence[CTypesAssetStateV3]) -> tuple[int, int, int]:
        n = len(assets)
        arr = (CTypesAssetStateV3 * n)(*assets) if n > 0 else None
        te = CTypesI128Wire()
        ae = CTypesI128Wire()
        st = int(
            self._lib.v15_wave4_ow2_energy_femto(ct.c_uint32(n), arr, ct.byref(te), ct.byref(ae))
        )
        return st, te.to_int(), ae.to_int()

    def ow2_pretrade_overhang(
        self,
        jp_q32: int,
        jt_q32: int,
        open_px: int,
        adv_micro: int,
        sigma_q32: int,
        lam_p_q32: int,
        lam_t_q32: int,
        gamma_q32: int,
    ) -> tuple[int, float]:
        out = ct.c_double(0.0)
        st = int(
            self._lib.v15_wave4_ow2_pretrade_overhang(
                ct.c_int64(jp_q32),
                ct.c_int64(jt_q32),
                ct.c_int64(open_px),
                ct.c_int64(adv_micro),
                ct.c_uint64(sigma_q32),
                ct.c_uint64(lam_p_q32),
                ct.c_uint64(lam_t_q32),
                ct.c_uint64(gamma_q32),
                ct.byref(out),
            )
        )
        return st, float(out.value)

    def temp_impact_3_2_delta_work_femto(
        self,
        ref_px_i64: int,
        r_ppb: int,
        adv_micro: int,
        v_used_micro: int,
        abs_q_micro: int,
    ) -> tuple[int, int]:
        out = CTypesI128Wire()
        st = int(
            self._lib.v15_wave4_temp_impact_3_2_work_femto(
                ct.c_int64(ref_px_i64),
                ct.c_int64(r_ppb),
                ct.c_int64(adv_micro),
                ct.c_uint64(v_used_micro),
                ct.c_uint64(abs_q_micro),
                ct.byref(out),
            )
        )
        return st, out.to_int()

    def sha256_state_digest(
        self,
        assets: Sequence[CTypesAssetStateV3] | None,
        account: CTypesAccountStateV3 | None,
        ext: CTypesAccountExtV3 | None = None,
        trades: Sequence[CTypesTradeOutputV3] | None = None,
        w4_ext: CTypesAccountWave4Ext | None = None,
        assets_ex: Sequence[CTypesAssetStateV3Ex] | None = None,
    ) -> bytes:
        n = len(assets) if assets is not None else (len(trades) if trades is not None else 0)
        a_arr = (CTypesAssetStateV3 * n)(*assets) if assets is not None and n > 0 else None
        t_arr = (CTypesTradeOutputV3 * n)(*trades) if trades is not None and n > 0 else None
        ax_arr = (CTypesAssetStateV3Ex * n)(*assets_ex) if assets_ex is not None and n > 0 else None
        out = (ct.c_uint8 * 32)()
        self._lib.v15_wave4_sha256_state_digest(
            ct.c_uint32(n),
            a_arr,
            ct.byref(account) if account is not None else None,
            ct.byref(ext) if ext is not None else None,
            t_arr,
            ct.byref(w4_ext) if w4_ext is not None else None,
            ax_arr,
            out,
        )
        return bytes(out)

    def step_world_v3_wave4(
        self,
        cfg: CTypesStepConfigV3,
        prev_assets: Sequence[CTypesAssetStateV3],
        bars: Sequence[CTypesBarInputV3],
        prev_account: CTypesAccountStateV3,
        *,
        bar_low_px_i64: Sequence[int] | None = None,
        prev_ext: CTypesAccountExtV3 | None = None,
        books: Sequence[CTypesFlatBookL2] | None = None,
        cfg_ex: CTypesStepConfigV3Ex | None = None,
        prev_assets_ex: Sequence[CTypesAssetStateV3Ex] | None = None,
        bars_ex: Sequence[CTypesBarInputV3Ex] | None = None,
        prev_w4_ext: CTypesAccountWave4Ext | None = None,
    ) -> Wave4StepResult:
        n = len(prev_assets)
        if (
            int(cfg.n_assets) != n
            or len(bars) != n
            or (bar_low_px_i64 is not None and len(bar_low_px_i64) != n)
            or (books is not None and len(books) != n)
            or (prev_assets_ex is not None and len(prev_assets_ex) != n)
            or (bars_ex is not None and len(bars_ex) != n)
        ):
            fail_n = max(0, int(cfg.n_assets))
            return Wave4StepResult(
                status=V15_SIM_INVALID_ARGUMENT,
                next_assets=[CTypesAssetStateV3() for _ in range(fail_n)],
                next_account=CTypesAccountStateV3(),
                next_ext=CTypesAccountExtV3(),
                trades=[CTypesTradeOutputV3() for _ in range(fail_n)],
                next_books=None,
                next_assets_ex=None,
                next_w4_ext=CTypesAccountWave4Ext(),
                state_sha256=b"",
            )
        pa_arr = (CTypesAssetStateV3 * n)(*prev_assets)
        b_arr = (CTypesBarInputV3 * n)(*bars)
        low_arr = (ct.c_int64 * n)(*bar_low_px_i64) if bar_low_px_i64 is not None else None
        bk_arr = (
            (CTypesFlatBookL2 * n)(*[clone_ctype_struct(bk) for bk in books])
            if books is not None
            else None
        )
        na_arr = (CTypesAssetStateV3 * n)()
        nacc = CTypesAccountStateV3()
        next_ext = CTypesAccountExtV3()
        tr_arr = (CTypesTradeOutputV3 * n)()
        pax_arr = (
            (CTypesAssetStateV3Ex * n)(*prev_assets_ex) if prev_assets_ex is not None else None
        )
        bex_arr = (CTypesBarInputV3Ex * n)(*bars_ex) if bars_ex is not None else None
        has_stage2_inputs = (
            cfg_ex is not None
            or prev_assets_ex is not None
            or bars_ex is not None
            or prev_w4_ext is not None
        )
        use_wave4_engine = (
            int(cfg.ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2
            or int(cfg.reserved[0]) != 0
            or has_stage2_inputs
        )
        nax_arr = (
            (CTypesAssetStateV3Ex * n)()
            if (prev_assets_ex is not None or bars_ex is not None or cfg_ex is not None)
            else None
        )
        nw4 = CTypesAccountWave4Ext()

        st = int(
            self._lib.v15_step_world_v3_wave4(
                ct.byref(cfg),
                pa_arr,
                b_arr,
                low_arr,
                ct.byref(prev_account),
                ct.byref(prev_ext) if prev_ext is not None else None,
                bk_arr,
                na_arr,
                ct.byref(nacc),
                ct.byref(next_ext),
                tr_arr,
                ct.byref(cfg_ex) if cfg_ex is not None else None,
                pax_arr,
                bex_arr,
                ct.byref(prev_w4_ext) if prev_w4_ext is not None else None,
                nax_arr,
                ct.byref(nw4),
            )
        )
        out_assets = [clone_ctype_struct(na_arr[i]) for i in range(n)]
        out_trades = [clone_ctype_struct(tr_arr[i]) for i in range(n)]
        out_books = (
            [clone_ctype_struct(bk_arr[i]) for i in range(n)]
            if (st == V15_SIM_OK and bk_arr is not None)
            else None
        )
        out_assets_ex = (
            [clone_ctype_struct(nax_arr[i]) for i in range(n)]
            if (st == V15_SIM_OK and nax_arr is not None)
            else None
        )
        digest = (
            self.sha256_state_digest(
                out_assets,
                nacc,
                next_ext,
                out_trades,
                nw4 if use_wave4_engine else None,
                out_assets_ex,
            )
            if st == V15_SIM_OK
            else b""
        )
        return Wave4StepResult(
            status=st,
            next_assets=out_assets,
            next_account=nacc,
            next_ext=next_ext,
            trades=out_trades,
            next_books=out_books,
            next_assets_ex=out_assets_ex,
            next_w4_ext=nw4,
            state_sha256=digest,
        )

    def rollout_v3_wave4_soa(
        self,
        step_cfgs: Sequence[CTypesStepConfigV3],
        bars_tn: Sequence[CTypesBarInputV3],
        init_assets: Sequence[CTypesAssetStateV3],
        init_account: CTypesAccountStateV3,
        *,
        low_px_tn: Sequence[int] | None = None,
        init_ext: CTypesAccountExtV3 | None = None,
        books: Sequence[CTypesFlatBookL2] | None = None,
        step_cfgs_ex: Sequence[CTypesStepConfigV3Ex] | None = None,
        bars_ex_tn: Sequence[CTypesBarInputV3Ex] | None = None,
        init_assets_ex: Sequence[CTypesAssetStateV3Ex] | None = None,
        init_w4_ext: CTypesAccountWave4Ext | None = None,
    ) -> Wave4RolloutResult:
        t_steps = len(step_cfgs)
        n_assets = len(init_assets)
        exp_tn = t_steps * n_assets
        if len(bars_tn) != exp_tn:
            raise Wave4SimError(f"ROLLOUT_BARS_LEN_MISMATCH: got {len(bars_tn)}, expected {exp_tn}")
        if low_px_tn is not None and len(low_px_tn) != exp_tn:
            raise Wave4SimError(
                f"ROLLOUT_LOW_PX_LEN_MISMATCH: got {len(low_px_tn)}, expected {exp_tn}"
            )
        if books is not None and len(books) != n_assets:
            raise Wave4SimError(
                f"ROLLOUT_BOOKS_LEN_MISMATCH: got {len(books)}, expected {n_assets}"
            )
        if step_cfgs_ex is not None and len(step_cfgs_ex) != t_steps:
            raise Wave4SimError(
                f"ROLLOUT_CFGS_EX_LEN_MISMATCH: got {len(step_cfgs_ex)}, expected {t_steps}"
            )
        if bars_ex_tn is not None and len(bars_ex_tn) != exp_tn:
            raise Wave4SimError(
                f"ROLLOUT_BARS_EX_LEN_MISMATCH: got {len(bars_ex_tn)}, expected {exp_tn}"
            )
        if init_assets_ex is not None and len(init_assets_ex) != n_assets:
            raise Wave4SimError(
                f"ROLLOUT_ASSETS_EX_LEN_MISMATCH: got {len(init_assets_ex)}, expected {n_assets}"
            )
        cfg_arr = (CTypesStepConfigV3 * t_steps)(*step_cfgs)
        bar_arr = (CTypesBarInputV3 * (t_steps * n_assets))(*bars_tn)
        low_arr = (ct.c_int64 * (t_steps * n_assets))(*low_px_tn) if low_px_tn is not None else None
        ia_arr = (CTypesAssetStateV3 * n_assets)(*init_assets)
        bk_arr = (
            (CTypesFlatBookL2 * n_assets)(*[clone_ctype_struct(bk) for bk in books])
            if books is not None
            else None
        )
        cex_arr = (
            (CTypesStepConfigV3Ex * t_steps)(*step_cfgs_ex) if step_cfgs_ex is not None else None
        )
        bex_arr = (
            (CTypesBarInputV3Ex * (t_steps * n_assets))(*bars_ex_tn)
            if bars_ex_tn is not None
            else None
        )
        iax_arr = (
            (CTypesAssetStateV3Ex * n_assets)(*init_assets_ex)
            if init_assets_ex is not None
            else None
        )
        fa_arr = (CTypesAssetStateV3 * n_assets)()
        facc = CTypesAccountStateV3()
        fext = CTypesAccountExtV3()
        track_ex = init_assets_ex is not None or bars_ex_tn is not None or step_cfgs_ex is not None
        any_step_is_w4 = (
            track_ex
            or init_w4_ext is not None
            or any(
                int(c.ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2 or int(c.reserved[0]) != 0
                for c in step_cfgs
            )
        )
        fax_arr = (CTypesAssetStateV3Ex * n_assets)() if (track_ex or any_step_is_w4) else None
        fw4 = CTypesAccountWave4Ext()
        nav_arr = (CTypesI128Wire * t_steps)()
        cash_arr = (CTypesI128Wire * t_steps)()
        fees_arr = (CTypesI128Wire * t_steps)()
        imp_arr = (CTypesI128Wire * t_steps)()
        sha_arr = (ct.c_uint8 * 32)()

        st = int(
            self._lib.v15_rollout_v3_wave4_soa(
                ct.c_uint32(t_steps),
                ct.c_uint32(n_assets),
                cfg_arr,
                bar_arr,
                low_arr,
                ia_arr,
                ct.byref(init_account),
                ct.byref(init_ext) if init_ext is not None else None,
                bk_arr,
                cex_arr,
                bex_arr,
                iax_arr,
                ct.byref(init_w4_ext) if init_w4_ext is not None else None,
                fa_arr,
                ct.byref(facc),
                ct.byref(fext),
                fax_arr,
                ct.byref(fw4),
                nav_arr,
                cash_arr,
                fees_arr,
                imp_arr,
                sha_arr,
            )
        )
        if st != V15_SIM_OK:
            return Wave4RolloutResult(
                status=st,
                final_assets=[CTypesAssetStateV3() for _ in range(n_assets)],
                final_account=CTypesAccountStateV3(),
                final_ext=CTypesAccountExtV3(),
                final_assets_ex=(
                    [CTypesAssetStateV3Ex() for _ in range(n_assets)]
                    if fax_arr is not None
                    else None
                ),
                final_w4_ext=CTypesAccountWave4Ext(),
                out_nav_femto=[],
                out_cash_femto=[],
                out_fees_femto=[],
                out_impact_femto=[],
                traj_sha256=b"",
            )
        return Wave4RolloutResult(
            status=st,
            final_assets=[clone_ctype_struct(fa_arr[i]) for i in range(n_assets)],
            final_account=facc,
            final_ext=fext,
            final_assets_ex=(
                [clone_ctype_struct(fax_arr[i]) for i in range(n_assets)]
                if fax_arr is not None
                else None
            ),
            final_w4_ext=fw4,
            out_nav_femto=[nav_arr[t].to_int() for t in range(t_steps)],
            out_cash_femto=[cash_arr[t].to_int() for t in range(t_steps)],
            out_fees_femto=[fees_arr[t].to_int() for t in range(t_steps)],
            out_impact_femto=[imp_arr[t].to_int() for t in range(t_steps)],
            traj_sha256=bytes(sha_arr),
        )


@dataclass
class Wave4StepResult:
    status: int
    next_assets: list[CTypesAssetStateV3]
    next_account: CTypesAccountStateV3
    next_ext: CTypesAccountExtV3
    trades: list[CTypesTradeOutputV3]
    next_books: list[CTypesFlatBookL2] | None
    next_assets_ex: list[CTypesAssetStateV3Ex] | None
    next_w4_ext: CTypesAccountWave4Ext
    state_sha256: bytes


@dataclass
class Wave4RolloutResult:
    status: int
    final_assets: list[CTypesAssetStateV3]
    final_account: CTypesAccountStateV3
    final_ext: CTypesAccountExtV3
    final_assets_ex: list[CTypesAssetStateV3Ex] | None
    final_w4_ext: CTypesAccountWave4Ext
    out_nav_femto: list[int]
    out_cash_femto: list[int]
    out_fees_femto: list[int]
    out_impact_femto: list[int]
    traj_sha256: bytes


# ---------------------------------------------------------------------------
# Pure-Python Exact Integer Mirror (`0-Femto`, `0-Bit` SHA-256 Parity with C++20)
# ---------------------------------------------------------------------------


def _trunc0_div(a: int, b: int) -> int:
    """Exact C++20 signed integer division (truncate toward zero)."""
    if b <= 0:
        raise Wave4SimError(f"INVALID_DIVISOR: {b}")
    if a >= 0:
        return a // b
    return -((-a) // b)


def _ceil_div_nonneg(num: int, den: int) -> int:
    if num <= 0:
        return 0
    return (num + den - 1) // den


def _rne_div_pos(num: int, den: int) -> int:
    """Exact round-ties-to-even of positive `num / den` matching C++ `round_ties_even_div_i128`."""
    q, rem = divmod(num, den)
    diff = den - rem
    if rem > diff or (rem == diff and (q & 1) != 0):
        q += 1
    return q


def _check_i64_range(v: int) -> bool:
    return I64_MIN <= v <= I64_MAX


def _check_i128_range(v: int) -> bool:
    return I128_MIN <= v <= I128_MAX


def _adverse_div_to_i64_py(x: int, den: int, q_positive: bool) -> tuple[bool, int]:
    neg = x < 0
    q, rem = divmod(-x if neg else x, den)
    if rem != 0 and (neg != q_positive):
        q += 1
    val = -q if neg else q
    if not _check_i64_range(val):
        return False, 0
    return True, val


def _adverse_shr96_py(x: int, q_positive: bool) -> int:
    neg = x < 0
    mag = -x if neg else x
    q = mag >> 96
    rem_nz = (mag & ((1 << 96) - 1)) != 0
    if rem_nz and (neg != q_positive):
        q += 1
    return -q if neg else q


def mul_div_u128_ppb_rne_py(val: int, rate_ppb: int) -> int:
    """Exact RNE mirror of C++ `mul_div_u128_ppb`."""
    if val <= 0 or rate_ppb <= 0:
        return 0
    return _rne_div_pos(val * rate_ppb, PRICE_TICK_SCALE)


def mul_div_u128_ppb_ceil_py(val: int, rate_ppb: int) -> int:
    """Exact ceiling mirror of C++ `mul_div_u128_ppb_ceil`."""
    if val <= 0 or rate_ppb <= 0:
        return 0
    return _ceil_div_nonneg(val * rate_ppb, PRICE_TICK_SCALE)


def ow2_compute_alpha_q64_py(
    open_px: int, adv_micro: int, sigma_q32: int, lam_q32: int
) -> tuple[int, int]:
    """Exact big-int mirror of C++ `ow2_compute_alpha_q64_checked`."""
    if open_px <= 0 or adv_micro <= 0:
        return V15_SIM_INVALID_ARGUMENT, 0
    if lam_q32 == 0 or sigma_q32 == 0:
        return V15_SIM_OK, 0
    num = (lam_q32 * sigma_q32 * FEMTO_SCALE) << 64
    q256 = num // (open_px * adv_micro)
    if q256 >= (1 << 256):
        return V15_SIM_ARITH_OVERFLOW, 0
    return V15_SIM_OK, math.isqrt(q256)


def ow2_execute_bar_no_decay_py(
    jp_q32: int,
    jt_q32: int,
    open_px: int,
    adv_micro: int,
    sigma_q32: int,
    lam_p_q32: int,
    lam_t_q32: int,
    q_filled: int,
    lower_px: int,
    upper_px: int,
) -> tuple[int, int, int, int, int]:
    """Exact big-int mirror of C++ `ow2_execute_bar_no_decay_checked` (unconditional E1)."""
    if (
        open_px <= 0
        or adv_micro <= 0
        or lower_px < 1
        or upper_px < lower_px
        or open_px < lower_px
        or open_px > upper_px
        or q_filled == I64_MIN
    ):
        return V15_SIM_INVALID_ARGUMENT, jp_q32, jt_q32, 0, 0

    h = [int(jp_q32), int(jt_q32)]
    if q_filled == 0:
        return V15_SIM_OK, h[0], h[1], int(open_px), 0

    lams = (int(lam_p_q32), int(lam_t_q32))
    alpha = [0, 0]
    for idx in (0, 1):
        st_a, a_val = ow2_compute_alpha_q64_py(open_px, adv_micro, sigma_q32, lams[idx])
        if st_a != V15_SIM_OK:
            return st_a, jp_q32, jt_q32, 0, 0
        alpha[idx] = a_val

    den_fb = FEMTO_SCALE * Q32_ONE
    m_den_bound = I64_MAX * den_fb
    q_pos = q_filled > 0
    pq_abs = open_px * abs(q_filled)

    z = [0, 0]
    e = [0, 0]
    for idx in (0, 1):
        imp = alpha[idx] * pq_abs
        if not q_pos:
            imp = -imp
        v_raw = h[idx] * den_fb + imp
        if abs(v_raw) > m_den_bound:
            v_clip = -m_den_bound if v_raw < 0 else m_den_bound
        else:
            v_clip = v_raw
        z[idx] = _trunc0_div(v_clip, den_fb)
        ok_e, e_val = _adverse_div_to_i64_py(v_clip, den_fb, q_pos)
        if not ok_e:
            return V15_SIM_ARITH_OVERFLOW, jp_q32, jt_q32, 0, 0
        e[idx] = e_val

    quote = alpha[0] * e[0] + alpha[1] * e[1]
    p_quote = quote * open_px
    shift = _adverse_shr96_py(p_quote, q_pos)
    cand_px = open_px + shift
    if cand_px < lower_px:
        exec_px = lower_px
    elif cand_px > upper_px:
        exec_px = upper_px
    else:
        exec_px = cand_px

    work = q_filled * (exec_px - open_px)
    if not _check_i128_range(work):
        return V15_SIM_ARITH_OVERFLOW, jp_q32, jt_q32, 0, 0

    old_e = h[0] * h[0] + h[1] * h[1]
    new_e = z[0] * z[0] + z[1] * z[1]
    c_rhs = work << 65
    if (new_e - old_e) * FEMTO_SCALE > c_rhs:
        if work < 0:
            return V15_SIM_ARITH_OVERFLOW, jp_q32, jt_q32, 0, 0
        dx = z[0] - h[0]
        dy = z[1] - h[1]
        a_quad = dx * dx + dy * dy
        dot = h[0] * dx + h[1] * dy
        rhs = work << 125
        lo = 0
        hi = _D_Q30
        for _ in range(30):
            mid = lo + ((hi - lo) >> 1)
            lhs = ((dot * (mid << 31)) + (a_quad * mid * mid)) * FEMTO_SCALE
            if lhs <= rhs:
                lo = mid
            else:
                hi = mid
        z[0] = _trunc0_div(_D_Q30 * h[0] + lo * dx, _D_Q30)
        z[1] = _trunc0_div(_D_Q30 * h[1] + lo * dy, _D_Q30)

    # Unconditional fail-closed E1 postcondition
    fin_e = z[0] * z[0] + z[1] * z[1]
    if (fin_e - old_e) * FEMTO_SCALE > c_rhs:
        return V15_SIM_ARITH_OVERFLOW, jp_q32, jt_q32, 0, 0

    return V15_SIM_OK, z[0], z[1], exec_px, work


def ow2_step_bar_standalone_py(
    jp_q32: int,
    jt_q32: int,
    open_px: int,
    adv_micro: int,
    sigma_q32: int,
    lam_p_q32: int,
    lam_t_q32: int,
    q_filled: int,
    gamma_q32: int,
    lower_px: int,
    upper_px: int,
) -> tuple[int, int, int, int, int]:
    """Exact mirror of C++ `ow2_step_bar_standalone_checked`."""
    if gamma_q32 < 0 or gamma_q32 > Q32_ONE:
        return V15_SIM_INVALID_ARGUMENT, jp_q32, jt_q32, 0, 0
    ht = _trunc0_div(jt_q32 * gamma_q32, Q32_ONE)
    st, hp, ht_out, exec_px, work = ow2_execute_bar_no_decay_py(
        jp_q32,
        ht,
        open_px,
        adv_micro,
        sigma_q32,
        lam_p_q32,
        lam_t_q32,
        q_filled,
        lower_px,
        upper_px,
    )
    if st != V15_SIM_OK:
        return st, jp_q32, jt_q32, 0, 0
    return st, hp, ht_out, exec_px, work


def ow2_compute_energy_femto_py(assets: Sequence[CTypesAssetStateV3]) -> tuple[int, int]:
    """Exact Gatheral stored energy `E_OW2_USD` in femto-USD: `sum(floor(F*jt^2 / 2^65))`."""
    sum_trans = 0
    sum_total = 0
    for a in assets:
        jt2 = int(a.ow_trans_q32) * int(a.ow_trans_q32)
        jp2 = int(a.ow_perm_q32) * int(a.ow_perm_q32)
        sum_trans += (FEMTO_SCALE * jt2) >> 65
        sum_total += (FEMTO_SCALE * (jp2 + jt2)) >> 65
    return sum_trans, sum_total


def ow2_pretrade_overhang_py(
    jp_q32: int,
    jt_q32: int,
    open_px: int,
    adv_micro: int,
    sigma_q32: int,
    lam_p_q32: int,
    lam_t_q32: int,
    gamma_q32: int,
) -> tuple[int, float]:
    """Exact mirror of C++ `v15_wave4_ow2_pretrade_overhang` (`(a_P*h_P + a_T*h_T)/2^96`)."""
    if open_px <= 0 or adv_micro <= 0 or gamma_q32 < 0 or gamma_q32 > Q32_ONE:
        return V15_SIM_INVALID_ARGUMENT, 0.0
    hp = int(jp_q32)
    ht = _trunc0_div(int(jt_q32) * int(gamma_q32), Q32_ONE)
    st_p, alpha_p = ow2_compute_alpha_q64_py(open_px, adv_micro, sigma_q32, lam_p_q32)
    st_t, alpha_t = ow2_compute_alpha_q64_py(open_px, adv_micro, sigma_q32, lam_t_q32)
    if st_p != V15_SIM_OK or st_t != V15_SIM_OK:
        return V15_SIM_ARITH_OVERFLOW, 0.0
    val = (float(alpha_p) * float(hp) + float(alpha_t) * float(ht)) * math.ldexp(1.0, -96)
    return V15_SIM_OK, val


def temp_impact_3_2_cum_work_femto_py(
    ref_px_i64: int, r_ppb: int, adv_micro: int, v_micro: int
) -> tuple[int, int]:
    """Exact mirror of C++ `temp_impact_3_2_cum_work_femto_checked` (`ceil(sqrt(num/den))`)."""
    if ref_px_i64 <= 0 or r_ppb < 0 or adv_micro <= 0 or v_micro < 0:
        return V15_SIM_INVALID_ARGUMENT, 0
    if r_ppb == 0 or v_micro == 0:
        return V15_SIM_OK, 0
    pr = ref_px_i64 * r_ppb
    num = (pr * pr) * (v_micro * v_micro * v_micro)
    den = adv_micro * _SCALE_1E18
    q, r_div = divmod(num, den)
    if q >= (1 << 256):
        return V15_SIM_ARITH_OVERFLOW, 0
    s = math.isqrt(q)
    exact_sq = (s * s == q) and (r_div == 0)
    if not exact_sq:
        s += 1
    if s > I128_MAX:
        return V15_SIM_ARITH_OVERFLOW, 0
    return V15_SIM_OK, s


def temp_impact_3_2_delta_work_femto_py(
    ref_px_i64: int, r_ppb: int, adv_micro: int, v_used_micro: int, abs_q_micro: int
) -> tuple[int, int]:
    """Exact telescoping `W_temp(V_used + |q|) - W_temp(V_used)` (`0-femto` split-invariant!)."""
    if abs_q_micro == 0 or r_ppb == 0:
        return V15_SIM_OK, 0
    if v_used_micro < 0 or abs_q_micro < 0 or v_used_micro + abs_q_micro > U64_MAX:
        return V15_SIM_ARITH_OVERFLOW, 0
    s1, w1 = temp_impact_3_2_cum_work_femto_py(ref_px_i64, r_ppb, adv_micro, v_used_micro)
    if s1 != V15_SIM_OK:
        return s1, 0
    s2, w2 = temp_impact_3_2_cum_work_femto_py(
        ref_px_i64, r_ppb, adv_micro, v_used_micro + abs_q_micro
    )
    if s2 != V15_SIM_OK:
        return s2, 0
    if w2 < w1:
        return V15_SIM_ARITH_OVERFLOW, 0
    return V15_SIM_OK, w2 - w1


def _book_ctype_to_py(bk: CTypesFlatBookL2) -> FlatBookL2Py:
    return FlatBookL2Py(
        bid_px_i64=[int(bk.bid_px_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        bid_qty_i64=[int(bk.bid_qty_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        ask_px_i64=[int(bk.ask_px_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        ask_qty_i64=[int(bk.ask_qty_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        depl_key=[int(bk.depl_key[i]) for i in range(DEPL_TABLE_SLOTS)],
        depl_qty_i64=[int(bk.depl_qty_i64[i]) for i in range(DEPL_TABLE_SLOTS)],
        depl_ts_ns=[int(bk.depl_ts_ns[i]) for i in range(DEPL_TABLE_SLOTS)],
        overflow_shadow_depl_i64=[
            int(bk.overflow_shadow_depl_i64[0]),
            int(bk.overflow_shadow_depl_i64[1]),
        ],
        overflow_ts_ns=[int(bk.overflow_ts_ns[0]), int(bk.overflow_ts_ns[1])],
        extreme_px_i64=[int(bk.extreme_px_i64[0]), int(bk.extreme_px_i64[1])],
        ow_trans_q32=int(bk.ow_trans_q32),
        ow_perm_q32=int(bk.ow_perm_q32),
        quote_seq_no=int(bk.quote_seq_no),
        last_ts_ns=int(bk.last_ts_ns),
        has_committed_ts=int(bk.has_committed_ts),
    )


def _book_py_to_ctype(bk: FlatBookL2Py) -> CTypesFlatBookL2:
    out = CTypesFlatBookL2()
    for i in range(BOOK_MAX_LEVELS):
        out.bid_px_i64[i] = int(bk.bid_px_i64[i])
        out.bid_qty_i64[i] = int(bk.bid_qty_i64[i])
        out.ask_px_i64[i] = int(bk.ask_px_i64[i])
        out.ask_qty_i64[i] = int(bk.ask_qty_i64[i])
    for i in range(DEPL_TABLE_SLOTS):
        out.depl_key[i] = int(bk.depl_key[i])
        out.depl_qty_i64[i] = int(bk.depl_qty_i64[i])
        out.depl_ts_ns[i] = int(bk.depl_ts_ns[i])
    for i in range(2):
        out.overflow_shadow_depl_i64[i] = int(bk.overflow_shadow_depl_i64[i])
        out.overflow_ts_ns[i] = int(bk.overflow_ts_ns[i])
        out.extreme_px_i64[i] = int(bk.extreme_px_i64[i])
    out.ow_trans_q32 = int(bk.ow_trans_q32)
    out.ow_perm_q32 = int(bk.ow_perm_q32)
    out.quote_seq_no = int(bk.quote_seq_no)
    out.last_ts_ns = int(bk.last_ts_ns)
    out.has_committed_ts = int(bk.has_committed_ts)
    return out


def _copy_book_py(bk: FlatBookL2Py) -> FlatBookL2Py:
    return FlatBookL2Py(
        bid_px_i64=list(bk.bid_px_i64),
        bid_qty_i64=list(bk.bid_qty_i64),
        ask_px_i64=list(bk.ask_px_i64),
        ask_qty_i64=list(bk.ask_qty_i64),
        depl_key=list(bk.depl_key),
        depl_qty_i64=list(bk.depl_qty_i64),
        depl_ts_ns=list(bk.depl_ts_ns),
        overflow_shadow_depl_i64=list(bk.overflow_shadow_depl_i64),
        overflow_ts_ns=list(bk.overflow_ts_ns),
        extreme_px_i64=list(bk.extreme_px_i64),
        ow_trans_q32=bk.ow_trans_q32,
        ow_perm_q32=bk.ow_perm_q32,
        quote_seq_no=bk.quote_seq_no,
        last_ts_ns=bk.last_ts_ns,
        has_committed_ts=bk.has_committed_ts,
    )


def _resolve_asset_margin_mode(port_mode: int, market_id: int) -> int:
    if port_mode != V15_MARGIN_AUTO:
        return port_mode
    if market_id == V15_MARKET_CN_A:
        return V15_MARGIN_CASH
    if market_id == V15_MARKET_US_EQ:
        return V15_MARGIN_REG_T
    if market_id == V15_MARKET_CRYPTO_24X7:
        return V15_MARGIN_CRYPTO_PERP
    return V15_MARGIN_CASH


def _resolve_max_leverage(mode: int, cfg_max_lev: int) -> int:
    if mode == V15_MARGIN_CASH:
        return 1
    if cfg_max_lev > 0:
        return cfg_max_lev
    if mode == V15_MARGIN_REG_T:
        return 2
    if mode == V15_MARGIN_PORTFOLIO:
        return 6
    if mode == V15_MARGIN_CRYPTO_PERP:
        return 10
    return 1


def _crypto_mmr_ppb(gross_femto: int) -> int:
    if gross_femto <= 50_000 * FEMTO_SCALE:
        return 4_000_000
    if gross_femto <= 250_000 * FEMTO_SCALE:
        return 5_000_000
    if gross_femto <= 1_000_000 * FEMTO_SCALE:
        return 10_000_000
    if gross_femto <= 5_000_000 * FEMTO_SCALE:
        return 25_000_000
    return 50_000_000


def _compute_bucket_init_req(mode: int, cfg_max_lev: int, long_n: int, short_n: int) -> int:
    gross = long_n + short_n
    if gross == 0:
        return 0
    max_lev = _resolve_max_leverage(mode, cfg_max_lev)
    if mode == V15_MARGIN_CASH:
        return gross
    lev_req = _ceil_div_nonneg(gross, max_lev)
    if mode == V15_MARGIN_PORTFOLIO:
        net = abs(long_n - short_n)
        hedged = min(long_n, short_n)
        pm_req = _ceil_div_nonneg(15 * net + 10 * hedged, 100)
        return max(pm_req, lev_req)
    return lev_req


def _compute_bucket_maint_req(mode: int, long_n: int, short_n: int) -> int:
    gross = long_n + short_n
    if gross == 0 or mode == V15_MARGIN_CASH:
        return 0
    if mode == V15_MARGIN_REG_T:
        return (25 * long_n + 30 * short_n) // 100
    if mode == V15_MARGIN_PORTFOLIO:
        net = abs(long_n - short_n)
        hedged = min(long_n, short_n)
        return (15 * net + 10 * hedged) // 100
    if mode == V15_MARGIN_CRYPTO_PERP:
        return (gross * _crypto_mmr_ppb(gross)) // PRICE_TICK_SCALE
    return 0


class _Ledger256Py:
    __slots__ = ("total_mtm", "long_mkt", "short_mkt")

    def __init__(self) -> None:
        self.total_mtm: int = 0
        self.long_mkt: list[int] = [0, 0, 0, 0]
        self.short_mkt: list[int] = [0, 0, 0, 0]

    def copy(self) -> _Ledger256Py:
        out = _Ledger256Py()
        out.total_mtm = self.total_mtm
        out.long_mkt = list(self.long_mkt)
        out.short_mkt = list(self.short_mkt)
        return out

    def add_pos(self, mk: int, qty_micro: int, mark_px: int) -> None:
        if qty_micro == 0 or mark_px <= 0:
            return
        pv = qty_micro * mark_px
        self.total_mtm += pv
        if qty_micro > 0:
            self.long_mkt[mk] += pv
        else:
            self.short_mkt[mk] += -pv

    def remove_pos(self, mk: int, qty_micro: int, mark_px: int) -> None:
        if qty_micro == 0 or mark_px <= 0:
            return
        pv = qty_micro * mark_px
        self.total_mtm -= pv
        if qty_micro > 0:
            self.long_mkt[mk] -= pv
        else:
            self.short_mkt[mk] -= -pv

    def total_short_mkt(self) -> int:
        return (
            self.short_mkt[V15_MARKET_US_EQ]
            + self.short_mkt[V15_MARKET_CN_A]
            + self.short_mkt[V15_MARKET_CRYPTO_24X7]
        )

    def margin_reqs(self, eff_mode: int, eff_max_lev: int) -> tuple[int, int]:
        init_r = 0
        maint_r = 0
        for mk in (V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7):
            am = _resolve_asset_margin_mode(eff_mode, mk)
            init_r += _compute_bucket_init_req(
                am, eff_max_lev, self.long_mkt[mk], self.short_mkt[mk]
            )
            maint_r += _compute_bucket_maint_req(am, self.long_mkt[mk], self.short_mkt[mk])
        return init_r, maint_r


def _apply_stale_mark_haircut_px_py(raw_px: int, qty_micro: int, stale_haircut_ppb: int) -> int:
    """Exact mirror of C++ `apply_stale_mark_haircut_px` (long floor, short ceil)."""
    if raw_px <= 0 or stale_haircut_ppb <= 0 or stale_haircut_ppb >= PRICE_TICK_SCALE:
        return raw_px
    if qty_micro < 0:
        res = _ceil_div_nonneg(raw_px * (PRICE_TICK_SCALE + stale_haircut_ppb), PRICE_TICK_SCALE)
        return min(res, I64_MAX)
    res = (raw_px * (PRICE_TICK_SCALE - stale_haircut_ppb)) // PRICE_TICK_SCALE
    return max(1, res)


def _ct_cfg_to_py(cfg: CTypesStepConfigV3) -> StepConfigV3Py:
    return StepConfigV3Py(
        decision_ts_ns=int(cfg.decision_ts_ns),
        open_ts_ns=int(cfg.open_ts_ns),
        close_ts_ns=int(cfg.close_ts_ns),
        world_seed=int(cfg.world_seed),
        env_id=int(cfg.env_id),
        step_idx=int(cfg.step_idx),
        rho_ow_step_q32=int(cfg.rho_ow_step_q32),
        rho_refill_q32=int(cfg.rho_refill_q32),
        ow_lambda_trans_q32=int(cfg.ow_lambda_trans_q32),
        ow_lambda_perm_q32=int(cfg.ow_lambda_perm_q32),
        strict_depl_overflow=int(cfg.strict_depl_overflow),
        enforce_margin_and_bankruptcy=int(cfg.enforce_margin_and_bankruptcy),
        margin_mode=int(cfg.margin_mode),
        max_leverage_x=int(cfg.max_leverage_x),
        ow_impact_mode=int(cfg.ow_impact_mode),
    )


def _ct_bar_to_py(b: CTypesBarInputV3, low_px: int = 0) -> BarInputV3Py:
    return BarInputV3Py(
        prev_close_px_i64=int(b.prev_close_px_i64),
        open_px_i64=int(b.open_px_i64),
        close_px_i64=int(b.close_px_i64),
        adv_micro=int(b.adv_micro),
        sigma_q32=int(b.sigma_q32),
        dividend_px_i64=int(b.dividend_px_i64),
        pay_dividend_px_i64=int(b.pay_dividend_px_i64),
        delist_recovery_px_i64=int(b.delist_recovery_px_i64),
        borrow_rate_ppb=int(b.borrow_rate_ppb),
        funding_rate_ppb=int(b.funding_rate_ppb),
        buy_tax_ppb=int(b.buy_tax_ppb),
        sell_tax_ppb=int(b.sell_tax_ppb),
        commission_ppb=int(b.commission_ppb),
        target_delta_qty_micro=int(b.target_delta_qty_micro),
        max_part_qty_micro=int(b.max_part_qty_micro),
        bar_tradability_bits=int(b.bar_tradability_bits),
        uptick_flag=int(b.uptick_flag),
        new_session_day=int(b.new_session_day),
        has_book_l2=int(b.has_book_l2),
        ex_corp_event_id=int(b.ex_corp_event_id),
        pay_corp_event_id=int(b.pay_corp_event_id),
        currency_id=int(b.currency_id),
        has_contra_depth_at_limit=int(b.has_contra_depth_at_limit),
        allow_relist=int(b.allow_relist),
        low_px_i64=int(low_px),
        ssr_low_flags=int(b.ssr_low_flags),
    )


def _py_trade_to_ct(t: TradeOutputV3Py) -> CTypesTradeOutputV3:
    return CTypesTradeOutputV3(
        exec_qty_micro=int(t.exec_qty_micro),
        exec_px_i64=int(t.exec_px_i64),
        fee_femto=CTypesI128Wire.from_int(int(t.fee_femto)),
        notional_femto=CTypesI128Wire.from_int(int(t.notional_femto)),
        reason=int(t.reason),
        philox_w0=int(t.philox_w0),
    )


def _resolve_lot_py(a: CTypesAssetStateV3) -> int:
    if int(a.lot_size_micro) > 0:
        return int(a.lot_size_micro)
    return QTY_MICRO_SCALE if int(a.market_id) == V15_MARKET_CN_A else 1


def _scale_qty_q32_lot_floor_py(delta: int, alpha_q32: int, lot_u: int) -> int:
    if delta == 0 or alpha_q32 == 0:
        return 0
    scaled = (abs(delta) * alpha_q32) >> 32
    floored = (scaled // lot_u) * lot_u if lot_u > 1 else scaled
    return floored if delta > 0 else -floored


def _enforce_cn_min_order_qty_py(a: CTypesAssetStateV3, qty_delta: int) -> int:
    """Exact mirror of C++ `enforce_cn_min_order_qty` (CN STAR 200-share floor)."""
    if int(a.market_id) != V15_MARKET_CN_A or qty_delta == 0 or int(a.min_order_micro) <= 0:
        return qty_delta
    abs_q = abs(qty_delta)
    min_u = int(a.min_order_micro)
    if abs_q >= min_u:
        return qty_delta
    if (
        qty_delta < 0
        and int(a.odd_lot_exit) != 0
        and int(a.sellable_start_micro) > 0
        and abs_q == int(a.sellable_start_micro)
    ):
        return qty_delta
    return 0


def _resolve_cn_initial_step_py(a: CTypesAssetStateV3, lot_u: int) -> int:
    if int(a.market_id) != V15_MARKET_CN_A or int(a.min_order_micro) <= 0:
        return lot_u
    min_u = int(a.min_order_micro)
    if min_u <= lot_u:
        return lot_u
    return ((min_u + lot_u - 1) // lot_u) * lot_u


def _cn_sellable_qty_py(
    want_sell: int, sellable_start: int, lot_size: int, min_order: int, odd_lot_exit: int
) -> int:
    if want_sell <= 0 or sellable_start <= 0:
        return 0
    capped = min(want_sell, sellable_start)
    lot = lot_size if lot_size > 0 else QTY_MICRO_SCALE
    if odd_lot_exit != 0 and capped == sellable_start and capped < max(lot, min_order):
        return capped
    rounded = (capped // lot) * lot
    return rounded if rounded >= min_order else 0


def _bar_ssr_triggered_py(bar: CTypesBarInputV3, low_px: int, has_low_px: bool) -> bool:
    prev_c = int(bar.prev_close_px_i64)
    if prev_c <= 0:
        return False
    rhs = prev_c * 9
    if has_low_px and low_px > 0:
        return low_px * 10 <= rhs
    flags = int(bar.ssr_low_flags)
    if flags == 1:
        return True
    if flags == 2:
        return False
    op = int(bar.open_px_i64)
    cl = int(bar.close_px_i64)
    eff_low = min(op, cl) if (op > 0 and cl > 0) else max(op, cl)
    if eff_low <= 0:
        return False
    return eff_low * 10 <= rhs


def _simulate_fill_wave4_py(
    cfg: CTypesStepConfigV3,
    bar: CTypesBarInputV3,
    ref_px: int,
    desired: int,
    half_spread_ppb: int,
    temp_r_ppb: int,
    enable_temp_3_2: bool,
    v_used_micro: int,
    ow_trans_q32: int,
    ow_perm_q32: int,
    bk: FlatBookL2Py | None,
    bar_has_book_l2: bool,
    mutate_state: bool,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Exact mirror of C++ `simulate_fill_wave4_checked`.

    Returns `(status, exec_px, signed_notional, ow_work, spread_cost, temp_cost,
              new_v_used, new_ow_t, new_ow_p)`.
    """
    if desired == 0:
        return V15_SIM_OK, ref_px, 0, 0, 0, 0, v_used_micro, ow_trans_q32, ow_perm_q32
    if (
        ref_px <= 0
        or desired == I64_MIN
        or half_spread_ppb < 0
        or half_spread_ppb >= PRICE_TICK_SCALE
    ):
        return (
            V15_SIM_INVALID_ARGUMENT,
            0,
            0,
            0,
            0,
            0,
            v_used_micro,
            ow_trans_q32,
            ow_perm_q32,
        )

    loc_t = int(ow_trans_q32)
    loc_p = int(ow_perm_q32)
    loc_v = int(v_used_micro)
    use_bk: FlatBookL2Py | None = None
    if bk is not None and bar_has_book_l2:
        use_bk = bk if mutate_state else _copy_book_py(bk)

    is_buy = desired > 0
    abs_desired = abs(desired)
    rem_q = abs_desired
    signed_tranche = 0
    ow_work = 0

    if use_bk is not None:
        side = 1 if is_buy else 0
        lvl_px = use_bk.ask_px_i64 if is_buy else use_bk.bid_px_i64
        lvl_qty = use_bk.ask_qty_i64 if is_buy else use_bk.bid_qty_i64
        for lv in range(BOOK_MAX_LEVELS):
            if rem_q <= 0:
                break
            if lvl_px[lv] <= 0 or lvl_qty[lv] <= 0:
                continue
            qst, v_eff, _ = book_query_and_deplete_level_py(
                use_bk,
                side,
                lvl_px[lv],
                lvl_qty[lv],
                int(cfg.open_ts_ns),
                int(cfg.rho_refill_q32),
                0,
                int(cfg.strict_depl_overflow),
            )
            if qst != V15_SIM_OK:
                return qst, 0, 0, 0, 0, 0, v_used_micro, ow_trans_q32, ow_perm_q32
            if v_eff <= 0:
                continue
            take = min(rem_q, v_eff)
            dst, _, _ = book_query_and_deplete_level_py(
                use_bk,
                side,
                lvl_px[lv],
                lvl_qty[lv],
                int(cfg.open_ts_ns),
                int(cfg.rho_refill_q32),
                take,
                int(cfg.strict_depl_overflow),
            )
            if dst != V15_SIM_OK:
                return dst, 0, 0, 0, 0, 0, v_used_micro, ow_trans_q32, ow_perm_q32
            signed_take = take if is_buy else -take
            signed_tranche += signed_take * lvl_px[lv]
            if not _check_i128_range(signed_tranche):
                return (
                    V15_SIM_ARITH_OVERFLOW,
                    0,
                    0,
                    0,
                    0,
                    0,
                    v_used_micro,
                    ow_trans_q32,
                    ow_perm_q32,
                )
            rem_q -= take

    if rem_q > 0:
        signed_q_ow = rem_q if is_buy else -rem_q
        ov_px = ref_px
        if (
            int(cfg.ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2
            and int(bar.adv_micro) > 0
            and int(bar.sigma_q32) > 0
            and (int(cfg.ow_lambda_perm_q32) > 0 or int(cfg.ow_lambda_trans_q32) > 0)
        ):
            ost, loc_p, loc_t, ov_px, ow_work = ow2_execute_bar_no_decay_py(
                loc_p,
                loc_t,
                ref_px,
                int(bar.adv_micro),
                int(bar.sigma_q32),
                int(cfg.ow_lambda_perm_q32),
                int(cfg.ow_lambda_trans_q32),
                signed_q_ow,
                1,
                I64_MAX,
            )
            if ost != V15_SIM_OK:
                return ost, 0, 0, 0, 0, 0, v_used_micro, ow_trans_q32, ow_perm_q32
        signed_tranche += signed_q_ow * ov_px
        if not _check_i128_range(signed_tranche):
            return (
                V15_SIM_ARITH_OVERFLOW,
                0,
                0,
                0,
                0,
                0,
                v_used_micro,
                ow_trans_q32,
                ow_perm_q32,
            )
        if use_bk is not None:
            use_bk.ow_trans_q32 = loc_t
            use_bk.ow_perm_q32 = loc_p

    spread_cost = 0
    spread_qty = rem_q if use_bk is not None else abs_desired
    if half_spread_ppb > 0 and spread_qty > 0:
        spread_cost = mul_div_u128_ppb_ceil_py(spread_qty * ref_px, half_spread_ppb)
        if spread_cost > I128_MAX:
            return (
                V15_SIM_ARITH_OVERFLOW,
                0,
                0,
                0,
                0,
                0,
                v_used_micro,
                ow_trans_q32,
                ow_perm_q32,
            )

    temp_cost = 0
    if loc_v < 0:
        return (
            V15_SIM_INVALID_ARGUMENT,
            0,
            0,
            0,
            0,
            0,
            v_used_micro,
            ow_trans_q32,
            ow_perm_q32,
        )
    if enable_temp_3_2 and temp_r_ppb > 0 and int(bar.adv_micro) > 0 and abs_desired > 0:
        tst, temp_cost = temp_impact_3_2_delta_work_femto_py(
            ref_px, temp_r_ppb, int(bar.adv_micro), loc_v, abs_desired
        )
        if tst != V15_SIM_OK:
            return tst, 0, 0, 0, 0, 0, v_used_micro, ow_trans_q32, ow_perm_q32
    loc_v += abs_desired
    if not _check_i64_range(loc_v):
        return (
            V15_SIM_ARITH_OVERFLOW,
            0,
            0,
            0,
            0,
            0,
            v_used_micro,
            ow_trans_q32,
            ow_perm_q32,
        )

    extra_cost = spread_cost + temp_cost
    total_signed_notional = signed_tranche + extra_cost
    if not _check_i128_range(extra_cost) or not _check_i128_range(total_signed_notional):
        return (
            V15_SIM_ARITH_OVERFLOW,
            0,
            0,
            0,
            0,
            0,
            v_used_micro,
            ow_trans_q32,
            ow_perm_q32,
        )

    eff_px_num = total_signed_notional if is_buy else -total_signed_notional
    if eff_px_num <= 0:
        exec_px = 1
    else:
        avg_px = _rne_div_pos(eff_px_num, abs_desired)
        if avg_px > I64_MAX:
            return (
                V15_SIM_ARITH_OVERFLOW,
                0,
                0,
                0,
                0,
                0,
                v_used_micro,
                ow_trans_q32,
                ow_perm_q32,
            )
        exec_px = avg_px if avg_px > 1 else 1

    if mutate_state:
        return (
            V15_SIM_OK,
            exec_px,
            total_signed_notional,
            ow_work,
            spread_cost,
            temp_cost,
            loc_v,
            loc_t,
            loc_p,
        )
    return (
        V15_SIM_OK,
        exec_px,
        total_signed_notional,
        ow_work,
        spread_cost,
        temp_cost,
        v_used_micro,
        ow_trans_q32,
        ow_perm_q32,
    )


def _compute_trade_fee_py(
    bar: CTypesBarInputV3, desired: int, signed_notional: int, is_crypto_liq: bool
) -> tuple[int, int]:
    side_tax = int(bar.buy_tax_ppb) if desired > 0 else int(bar.sell_tax_ppb)
    rate_ppb = int(bar.commission_ppb) + side_tax
    if rate_ppb < 0 or not _check_i64_range(rate_ppb):
        return V15_SIM_INVALID_ARGUMENT, 0
    tot_rate = rate_ppb + (CRYPTO_LIQ_FEE_PPB if is_crypto_liq else 0)
    fee_u = mul_div_u128_ppb_rne_py(abs(signed_notional), tot_rate)
    if fee_u > I128_MAX:
        return V15_SIM_ARITH_OVERFLOW, 0
    return V15_SIM_OK, fee_u


def wave4_sha256_state_digest_py(
    assets: Sequence[CTypesAssetStateV3] | None,
    account: CTypesAccountStateV3 | None,
    ext: CTypesAccountExtV3 | None = None,
    trades: Sequence[CTypesTradeOutputV3] | None = None,
    w4_ext: CTypesAccountWave4Ext | None = None,
    assets_ex: Sequence[CTypesAssetStateV3Ex] | None = None,
) -> bytes:
    """Exact byte-for-byte mirror of C++ `v15_wave4_sha256_state_digest` (canonical `asset_uid`)."""
    h = hashlib.sha256()
    n_assets = len(assets) if assets is not None else (len(trades) if trades is not None else 0)
    h.update(struct.pack("<I", n_assets))

    def _w128(w: CTypesI128Wire) -> None:
        h.update(struct.pack("<Qq", int(w.lo), int(w.hi)))

    if account is not None:
        _w128(account.cash_femto)
        _w128(account.receivable_femto)
        _w128(account.fees_femto)
        _w128(account.turnover_femto)
        _w128(account.nav_femto)
        _w128(account.realized_impact_femto)
        h.update(
            struct.pack(
                "<qQQQQQIIBBBBBBBB",
                int(account.last_committed_avail_ts_ns),
                int(account.next_philox_step_idx),
                int(account.cfg_rho_ow_step_q32),
                int(account.cfg_rho_refill_q32),
                int(account.cfg_ow_lambda_trans_q32),
                int(account.cfg_ow_lambda_perm_q32),
                int(account.cfg_world_seed),
                int(account.cfg_env_id),
                int(account.cfg_strict_depl_overflow),
                int(account.has_committed_avail_ts),
                int(account.cfg_enforce_margin_and_bankruptcy),
                int(account.margin_mode),
                int(account.max_leverage_x),
                int(account.is_bankrupt),
                int(account.margin_call_active),
                int(account.cfg_ow_impact_mode),
            )
        )
    if ext is not None:
        _w128(ext.funding_pnl_femto)
        _w128(ext.borrow_fees_femto)
        _w128(ext.margin_interest_femto)
        _w128(ext.div_cash_femto)
        _w128(ext.realized_ruin_writeoff_femto)
    if w4_ext is not None:
        _w128(w4_ext.short_proceeds_femto)
        _w128(w4_ext.ow2_energy_trans_femto)
        _w128(w4_ext.ow2_energy_total_femto)
        _w128(w4_ext.spread_cost_femto)
        _w128(w4_ext.temp_impact_femto)
        _w128(w4_ext.financing_net_femto)
        h.update(struct.pack("<Q", int(w4_ext.phase_receipt_bits)))

    ord_idx = list(range(n_assets))
    if assets is not None:
        ord_idx.sort(key=lambda i: (int(assets[i].asset_uid), i))
        for idx in ord_idx:
            a = assets[idx]
            h.update(
                struct.pack(
                    "<qqqqqqqqqQQQ",
                    int(a.asset_uid),
                    int(a.qty_micro),
                    int(a.locked_buy_qty_micro),
                    int(a.sellable_start_micro),
                    int(a.ow_trans_q32),
                    int(a.ow_perm_q32),
                    int(a.lot_size_micro),
                    int(a.min_order_micro),
                    int(a.last_valid_mark_px_i64),
                    int(a.listing_epoch_id),
                    int(a.settled_range_lo),
                    int(a.settled_range_hi),
                )
            )
            for s in range(len(a.div_receivables)):
                sl = a.div_receivables[s]
                h.update(
                    struct.pack(
                        "<Qqq",
                        int(sl.corp_event_id),
                        int(sl.ex_qty_micro),
                        int(sl.per_share_px_i64),
                    )
                )
                _w128(sl.amount_femto)
                h.update(struct.pack("<IB", int(sl.currency_id), int(sl.settled)))
            for e in range(len(a.corp_event_history)):
                ev = a.corp_event_history[e]
                h.update(
                    struct.pack(
                        "<QIB",
                        int(ev.corp_event_id),
                        int(ev.currency_id),
                        int(ev.kind_flags),
                    )
                )
            h.update(
                struct.pack(
                    "<IIHBBBBBB",
                    int(a.corp_event_history_count),
                    int(a.settled_range_ccy),
                    int(a.tradability_bits),
                    int(a.market_id),
                    int(a.board_type),
                    int(a.odd_lot_exit),
                    int(a.ssr_countdown),
                    int(a.delisted_permanently),
                    int(a.mark_is_stale),
                )
            )
    if assets_ex is not None:
        for idx in ord_idx:
            ax = assets_ex[idx]
            h.update(
                struct.pack(
                    "<qqqq",
                    int(ax.last_market_mark_px_i64),
                    int(ax.v_used_session_micro),
                    int(ax.recall_pending_micro),
                    int(ax.ssr_until_session_id),
                )
            )
    if trades is not None:
        for idx in ord_idx:
            t = trades[idx]
            h.update(struct.pack("<qq", int(t.exec_qty_micro), int(t.exec_px_i64)))
            _w128(t.fee_femto)
            _w128(t.notional_femto)
            h.update(struct.pack("<II", int(t.reason), int(t.philox_w0)))
    return h.digest()


def step_world_v3_wave4_py(
    cfg: CTypesStepConfigV3,
    prev_assets: Sequence[CTypesAssetStateV3],
    bars: Sequence[CTypesBarInputV3],
    prev_account: CTypesAccountStateV3,
    *,
    bar_low_px_i64: Sequence[int] | None = None,
    prev_ext: CTypesAccountExtV3 | None = None,
    books: Sequence[CTypesFlatBookL2] | None = None,
    cfg_ex: CTypesStepConfigV3Ex | None = None,
    prev_assets_ex: Sequence[CTypesAssetStateV3Ex] | None = None,
    bars_ex: Sequence[CTypesBarInputV3Ex] | None = None,
    prev_w4_ext: CTypesAccountWave4Ext | None = None,
    _return_assets_ex: bool = False,
) -> Wave4StepResult:
    """Exact pure-Python arbitrary-precision integer mirror of C++20 `v15_step_world_v3_wave4`."""
    n_assets = int(cfg.n_assets)

    def _fail(code: int) -> Wave4StepResult:
        return Wave4StepResult(
            status=code,
            next_assets=[CTypesAssetStateV3() for _ in range(n_assets)],
            next_account=CTypesAccountStateV3(),
            next_ext=CTypesAccountExtV3(),
            trades=[CTypesTradeOutputV3() for _ in range(n_assets)],
            next_books=None,
            next_assets_ex=None,
            next_w4_ext=CTypesAccountWave4Ext(),
            state_sha256=b"",
        )

    has_stage2_inputs = (
        cfg_ex is not None
        or prev_assets_ex is not None
        or bars_ex is not None
        or prev_w4_ext is not None
    )
    use_wave4_engine = (
        int(cfg.ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2
        or int(cfg.reserved[0]) != 0
        or has_stage2_inputs
    )

    # 0-bit frozen baseline delegation for legacy mode 0 / mode 1 when no Wave-4 inputs set!
    if not use_wave4_engine:
        if (
            n_assets == 0
            or len(prev_assets) != n_assets
            or len(bars) != n_assets
            or (bar_low_px_i64 is not None and len(bar_low_px_i64) != n_assets)
            or (books is not None and len(books) != n_assets)
        ):
            return _fail(V15_SIM_INVALID_ARGUMENT)
        py_cfg = _ct_cfg_to_py(cfg)
        py_assets = [_ct_asset_to_py(a) for a in prev_assets]
        py_bars = [
            _ct_bar_to_py(bars[i], int(bar_low_px_i64[i]) if bar_low_px_i64 is not None else 0)
            for i in range(n_assets)
        ]
        py_acc = _ct_account_to_py(prev_account, prev_ext)
        py_books = [_book_ctype_to_py(bk) for bk in books] if books is not None else None
        lst, na_py, nacc_py, tr_py = step_world_v3_py(py_cfg, py_assets, py_bars, py_acc, py_books)
        if lst != V15_SIM_OK:
            return _fail(lst)
        out_assets = [_py_asset_to_ct(a) for a in na_py]
        out_acc = _py_account_to_ct(nacc_py)
        out_ext = _py_account_ext_to_ct(nacc_py)
        out_trades = [_py_trade_to_ct(t) for t in tr_py]
        out_books = [_book_py_to_ctype(bk) for bk in py_books] if py_books is not None else None
        digest = wave4_sha256_state_digest_py(out_assets, out_acc, out_ext, out_trades, None, None)
        return Wave4StepResult(
            status=V15_SIM_OK,
            next_assets=out_assets,
            next_account=out_acc,
            next_ext=out_ext,
            trades=out_trades,
            next_books=out_books,
            next_assets_ex=None,
            next_w4_ext=CTypesAccountWave4Ext(),
            state_sha256=digest,
        )

    # Fail closed if Wave-4 engine entered with non-OW2 mode (prevents undecayed OW2!).
    if int(cfg.ow_impact_mode) != V15_OW_IMPACT_GATHERAL_Q64_OW2:
        return _fail(V15_SIM_INVALID_ARGUMENT)

    if (
        n_assets == 0
        or len(prev_assets) != n_assets
        or len(bars) != n_assets
        or (bar_low_px_i64 is not None and len(bar_low_px_i64) != n_assets)
        or (books is not None and len(books) != n_assets)
        or (prev_assets_ex is not None and len(prev_assets_ex) != n_assets)
        or (bars_ex is not None and len(bars_ex) != n_assets)
        or int(cfg.decision_ts_ns) in (I64_MIN, I64_MIN + 1)
        or int(cfg.open_ts_ns) in (I64_MIN, I64_MIN + 1)
        or int(cfg.close_ts_ns) in (I64_MIN, I64_MIN + 1)
        or (
            int(prev_account.has_committed_avail_ts) != 0
            and int(prev_account.last_committed_avail_ts_ns) in (I64_MIN, I64_MIN + 1)
        )
        or int(cfg.open_ts_ns) < int(cfg.decision_ts_ns)
        or int(cfg.close_ts_ns) < int(cfg.open_ts_ns)
        or int(cfg.ow_impact_mode) > V15_OW_IMPACT_GATHERAL_Q64_OW2
        or int(prev_account.cfg_ow_impact_mode) > V15_OW_IMPACT_GATHERAL_Q64_OW2
        or int(cfg.margin_mode) > V15_MARGIN_CRYPTO_PERP
        or int(cfg.max_leverage_x) > 125
        or int(prev_account.margin_mode) > V15_MARGIN_CRYPTO_PERP
        or int(prev_account.max_leverage_x) > 125
        or int(prev_account.has_committed_avail_ts) > 1
        or int(prev_account.is_bankrupt) > 1
    ):
        return _fail(V15_SIM_INVALID_ARGUMENT)

    if prev_w4_ext is not None and prev_w4_ext.short_proceeds_femto.to_int() < 0:
        return _fail(V15_SIM_INVALID_ARGUMENT)

    if cfg_ex is not None and (
        int(cfg_ex.credit_rate_ppb) < 0
        or int(cfg_ex.debit_rate_ppb) < 0
        or int(cfg_ex.short_collateral_rate_ppb) == I64_MIN
        or int(cfg_ex.stale_haircut_ppb) >= PRICE_TICK_SCALE
    ):
        return _fail(V15_SIM_INVALID_ARGUMENT)

    for i in range(n_assets):
        a0 = prev_assets[i]
        b0 = bars[i]
        if (
            int(a0.market_id) < V15_MARKET_US_EQ
            or int(a0.market_id) > V15_MARKET_CRYPTO_24X7
            or int(a0.qty_micro) == I64_MIN
            or int(a0.ow_trans_q32) == I64_MIN
            or int(a0.ow_perm_q32) == I64_MIN
            or int(a0.lot_size_micro) < 0
            or int(a0.min_order_micro) < 0
            or int(b0.adv_micro) < 0
            or int(b0.sigma_q32) < 0
            or int(b0.borrow_rate_ppb) < 0
            or int(b0.buy_tax_ppb) < 0
            or int(b0.sell_tax_ppb) < 0
            or int(b0.commission_ppb) < 0
            or int(b0.dividend_px_i64) < 0
            or int(b0.delist_recovery_px_i64) < 0
            or int(b0.max_part_qty_micro) < V15_POV_CAP_ZERO_SENTINEL
            or int(b0.target_delta_qty_micro) == I64_MIN
            or int(b0.funding_rate_ppb) == I64_MIN
            or (int(b0.bar_tradability_bits) & 0xF000) != 0
        ):
            return _fail(V15_SIM_INVALID_ARGUMENT)
        if bars_ex is not None and (
            int(bars_ex[i].half_spread_ppb) < 0
            or int(bars_ex[i].half_spread_ppb) >= PRICE_TICK_SCALE
            or int(bars_ex[i].temp_impact_r_ppb) < 0
            or int(bars_ex[i].recall_qty_micro) < 0
            or int(bars_ex[i].session_id) < MIN_VALID_EPOCH_DAY
            or int(bars_ex[i].delist_shumway_tier) > W4_SHUMWAY_MINUS_100
        ):
            return _fail(V15_SIM_INVALID_ARGUMENT)
        if prev_assets_ex is not None and (
            int(prev_assets_ex[i].v_used_session_micro) < 0
            or int(prev_assets_ex[i].recall_pending_micro) < 0
        ):
            return _fail(V15_SIM_INVALID_ARGUMENT)

    # Step-0 & mid-episode OW mode provenance + strict clock advancement guard
    if int(prev_account.has_committed_avail_ts) != 0:
        if (
            int(cfg.decision_ts_ns) < int(prev_account.last_committed_avail_ts_ns)
            or int(cfg.close_ts_ns) <= int(prev_account.last_committed_avail_ts_ns)
            or int(cfg.ow_impact_mode) != int(prev_account.cfg_ow_impact_mode)
        ):
            return _fail(V15_SIM_INVALID_ARGUMENT)
    else:
        if int(prev_account.cfg_ow_impact_mode) != 0 and int(cfg.ow_impact_mode) != int(
            prev_account.cfg_ow_impact_mode
        ):
            return _fail(V15_SIM_INVALID_ARGUMENT)
        if (
            int(cfg.ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2
            and int(prev_account.cfg_ow_impact_mode) != V15_OW_IMPACT_GATHERAL_Q64_OW2
        ):
            for a0 in prev_assets:
                if int(a0.ow_trans_q32) != 0 or int(a0.ow_perm_q32) != 0:
                    return _fail(V15_SIM_INVALID_ARGUMENT)

    w4_flags = (
        int(cfg_ex.wave4_flags)
        if cfg_ex is not None
        else (W4_FLAG_3PIECE_PM_BISECTION | W4_FLAG_REALISTIC_FORCED_LIQ)
    )
    en_temp_3_2 = (w4_flags & W4_FLAG_TEMP_3_2_IMPACT) != 0
    en_seg_short = (w4_flags & W4_FLAG_SEGREGATED_SHORT_PROCEEDS) != 0
    en_locate_recall = (w4_flags & W4_FLAG_LOCATE_RECALL_QUEUE) != 0
    en_realistic_liq = (w4_flags & W4_FLAG_REALISTIC_FORCED_LIQ) != 0
    stale_haircut_ppb = int(cfg_ex.stale_haircut_ppb) if cfg_ex is not None else 0

    eff_margin_mode = (
        int(prev_account.margin_mode)
        if (
            int(prev_account.has_committed_avail_ts) != 0
            and int(cfg.margin_mode) == V15_MARGIN_AUTO
        )
        else int(cfg.margin_mode)
    )
    eff_max_lev = (
        int(prev_account.max_leverage_x)
        if (int(prev_account.has_committed_avail_ts) != 0 and int(cfg.max_leverage_x) == 0)
        else int(cfg.max_leverage_x)
    )

    work_assets = [clone_ctype_struct(a) for a in prev_assets]
    work_assets_ex: list[CTypesAssetStateV3Ex] = []
    for i in range(n_assets):
        if prev_assets_ex is not None:
            ax = clone_ctype_struct(prev_assets_ex[i])
            ax.base = clone_ctype_struct(work_assets[i])
            init_ssr_until = int(ax.ssr_until_session_id)
            if (
                int(prev_account.has_committed_avail_ts) == 0
                and int(work_assets[i].ssr_countdown) == 0
                and init_ssr_until in (0, -1)
            ):
                ax.ssr_until_session_id = _W4_SSR_UNSET_SESSION_ID
        else:
            ax = CTypesAssetStateV3Ex()
            ax.base = clone_ctype_struct(work_assets[i])
            ax.last_market_mark_px_i64 = int(work_assets[i].last_valid_mark_px_i64)
            ax.v_used_session_micro = 0
            ax.recall_pending_micro = 0
            ax.ssr_until_session_id = _W4_SSR_UNSET_SESSION_ID
        work_assets_ex.append(ax)

    work_books: list[FlatBookL2Py] | None = (
        [_book_ctype_to_py(bk) for bk in books] if books is not None else None
    )
    work_trades = [CTypesTradeOutputV3() for _ in range(n_assets)]
    for tr in work_trades:
        tr.reason = V15_EXEC_NO_ORDER

    cash_femto = prev_account.cash_femto.to_int()
    receivable_femto = prev_account.receivable_femto.to_int()
    fees_femto = prev_account.fees_femto.to_int()
    turnover_femto = prev_account.turnover_femto.to_int()
    impact_femto = prev_account.realized_impact_femto.to_int()
    is_bankrupt = int(prev_account.is_bankrupt)
    margin_call_active = 0

    funding_pnl_femto = prev_ext.funding_pnl_femto.to_int() if prev_ext is not None else 0
    borrow_fees_femto = prev_ext.borrow_fees_femto.to_int() if prev_ext is not None else 0
    margin_int_femto = prev_ext.margin_interest_femto.to_int() if prev_ext is not None else 0
    div_cash_femto = prev_ext.div_cash_femto.to_int() if prev_ext is not None else 0
    ruin_writeoff_femto = (
        prev_ext.realized_ruin_writeoff_femto.to_int() if prev_ext is not None else 0
    )

    short_proceeds_femto = (
        prev_w4_ext.short_proceeds_femto.to_int() if prev_w4_ext is not None else 0
    )
    spread_cost_cum = prev_w4_ext.spread_cost_femto.to_int() if prev_w4_ext is not None else 0
    temp_impact_cum = prev_w4_ext.temp_impact_femto.to_int() if prev_w4_ext is not None else 0
    financing_net_cum = prev_w4_ext.financing_net_femto.to_int() if prev_w4_ext is not None else 0
    phase_receipt_bits = int(prev_w4_ext.phase_receipt_bits) if prev_w4_ext is not None else 0

    order_by_uid = sorted(range(n_assets), key=lambda i: (int(work_assets[i].asset_uid), i))
    for k in range(1, n_assets):
        if int(work_assets[order_by_uid[k]].asset_uid) == int(
            work_assets[order_by_uid[k - 1]].asset_uid
        ):
            return _fail(V15_SIM_INVALID_ARGUMENT)

    # Phase A: Single OW2 decay, T+1 unlock, strictly causal pre_mark_v
    gamma_q32 = exp_neg_q32_py(int(cfg.rho_ow_step_q32))
    pre_mark_v = [0] * n_assets
    skip_delisted = [False] * n_assets
    pre_led = _Ledger256Py()

    for i in range(n_assets):
        a = work_assets[i]
        ax = work_assets_ex[i]
        bar = bars[i]
        if int(bar.new_session_day) != 0:
            if int(a.market_id) == V15_MARKET_CN_A:
                a.locked_buy_qty_micro = 0
                a.sellable_start_micro = max(0, int(a.qty_micro))
            else:
                a.sellable_start_micro = int(a.qty_micro)
            ax.v_used_session_micro = 0

        if int(cfg.ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2:
            a.ow_trans_q32 = _trunc0_div(int(a.ow_trans_q32) * gamma_q32, Q32_ONE)
            if work_books is not None:
                work_books[i].ow_trans_q32 = int(a.ow_trans_q32)
                work_books[i].ow_perm_q32 = int(a.ow_perm_q32)

        if int(a.delisted_permanently) != 0:
            if int(bar.allow_relist) != 0:
                a.delisted_permanently = 0
                a.listing_epoch_id = int(a.listing_epoch_id) + 1
            else:
                skip_delisted[i] = True
                continue

        a.tradability_bits = int(bar.bar_tradability_bits) & 0x0FFF
        pm = 0
        if int(bar.open_px_i64) > 0:
            pm = int(bar.open_px_i64)
        elif int(ax.last_market_mark_px_i64) > 0:
            pm = _apply_stale_mark_haircut_px_py(
                int(ax.last_market_mark_px_i64), int(a.qty_micro), stale_haircut_ppb
            )
        elif int(bar.prev_close_px_i64) > 0:
            pm = _apply_stale_mark_haircut_px_py(
                int(bar.prev_close_px_i64), int(a.qty_micro), stale_haircut_ppb
            )
        pre_mark_v[i] = pm

        if int(a.qty_micro) != 0:
            if pm <= 0:
                return _fail(V15_SIM_UNVALUED_HOLDING)
            pre_led.add_pos(int(a.market_id), int(a.qty_micro), pm)

    pre_eq = cash_femto + receivable_femto + pre_led.total_mtm
    pre_ruined = (is_bankrupt != 0) or (int(cfg.enforce_margin_and_bankruptcy) != 0 and pre_eq <= 0)
    bar_vol_used = [int(work_assets_ex[i].v_used_session_micro) for i in range(n_assets)]

    def _apply_fill_commit(
        idx: int,
        qty_delta: int,
        ref_px: int,
        reason_code: int,
        is_crypto_liq: bool,
        led: _Ledger256Py,
        marks: list[int],
    ) -> int:
        nonlocal cash_femto, fees_femto, turnover_femto, impact_femto
        nonlocal spread_cost_cum, temp_impact_cum, short_proceeds_femto, phase_receipt_bits
        if qty_delta == 0:
            return V15_SIM_OK
        a = work_assets[idx]
        ax = work_assets_ex[idx]
        bar = bars[idx]
        tr = work_trades[idx]
        hs_ppb = int(bars_ex[idx].half_spread_ppb) if bars_ex is not None else 0
        tr_ppb = int(bars_ex[idx].temp_impact_r_ppb) if bars_ex is not None else 0
        bk_ptr = work_books[idx] if work_books is not None else None

        fst, exec_px, signed_not, ow_wk, sp_cost, tmp_cost, nv_u, nt_q, np_q = (
            _simulate_fill_wave4_py(
                cfg,
                bar,
                ref_px,
                qty_delta,
                hs_ppb,
                tr_ppb,
                en_temp_3_2,
                int(ax.v_used_session_micro),
                int(a.ow_trans_q32),
                int(a.ow_perm_q32),
                bk_ptr,
                int(bar.has_book_l2) != 0,
                True,
            )
        )
        if fst != V15_SIM_OK:
            return fst
        ax.v_used_session_micro = nv_u
        a.ow_trans_q32 = nt_q
        a.ow_perm_q32 = np_q

        fest, fee_i = _compute_trade_fee_py(bar, qty_delta, signed_not, is_crypto_liq)
        if fest != V15_SIM_OK:
            return fest

        old_q = int(a.qty_micro)
        new_q = old_q + qty_delta
        nxt_bar_vol = bar_vol_used[idx] + abs(qty_delta)
        c_after_not = cash_femto - signed_not
        c_after_fee = c_after_not - fee_i
        if (
            not _check_i64_range(new_q)
            or not _check_i64_range(nxt_bar_vol)
            or abs(signed_not) > I128_MAX
            or not _check_i128_range(c_after_not)
            or not _check_i128_range(c_after_fee)
            or not _check_i128_range(fees_femto + fee_i)
            or not _check_i128_range(turnover_femto + abs(signed_not))
            or not _check_i128_range(impact_femto + ow_wk)
            or not _check_i128_range(spread_cost_cum + sp_cost)
            or not _check_i128_range(temp_impact_cum + tmp_cost)
        ):
            return V15_SIM_ARITH_OVERFLOW

        cash_femto = c_after_fee
        fees_femto += fee_i
        turnover_femto += abs(signed_not)
        impact_femto += ow_wk
        spread_cost_cum += sp_cost
        temp_impact_cum += tmp_cost
        bar_vol_used[idx] = nxt_bar_vol

        led.remove_pos(int(a.market_id), old_q, marks[idx])
        led.add_pos(int(a.market_id), new_q, marks[idx])

        # Variation-margin MTM reconciliation of segregated short proceeds (O(1), multi-asset exact)
        if en_seg_short:
            sp_tot = led.total_short_mkt()
            if sp_tot > I128_MAX:
                return V15_SIM_ARITH_OVERFLOW
            short_proceeds_femto = sp_tot

        a.qty_micro = new_q
        if int(a.market_id) == V15_MARKET_CN_A:
            if qty_delta > 0:
                nxt_lock = int(a.locked_buy_qty_micro) + qty_delta
                if not _check_i64_range(nxt_lock):
                    return V15_SIM_ARITH_OVERFLOW
                a.locked_buy_qty_micro = nxt_lock
            else:
                a.sellable_start_micro = max(0, int(a.sellable_start_micro) + qty_delta)
        else:
            a.sellable_start_micro = new_q

        prev_eqty = int(tr.exec_qty_micro)
        nxt_eqty = prev_eqty + qty_delta
        nxt_fee = tr.fee_femto.to_int() + fee_i
        nxt_not = tr.notional_femto.to_int() + signed_not
        if (
            not _check_i64_range(nxt_eqty)
            or not _check_i128_range(nxt_fee)
            or not _check_i128_range(nxt_not)
        ):
            return V15_SIM_ARITH_OVERFLOW
        tr.exec_qty_micro = nxt_eqty
        if prev_eqty == 0:
            tr.exec_px_i64 = exec_px
        elif nxt_eqty == 0:
            tr.exec_px_i64 = 0
        else:
            eff_num = nxt_not if nxt_eqty > 0 else -nxt_not
            if eff_num <= 0:
                tr.exec_px_i64 = 1
            else:
                cum_avg_px = _rne_div_pos(eff_num, abs(nxt_eqty))
                if cum_avg_px > I64_MAX:
                    return V15_SIM_ARITH_OVERFLOW
                tr.exec_px_i64 = cum_avg_px if cum_avg_px > 1 else 1
        tr.fee_femto = CTypesI128Wire.from_int(nxt_fee)
        tr.notional_femto = CTypesI128Wire.from_int(nxt_not)
        tr.reason = reason_code
        if bars_ex is not None:
            phase_receipt_bits |= int(bars_ex[idx].phase_flags)
        return V15_SIM_OK

    nav_femto = 0
    if pre_ruined:
        is_bankrupt = 1
        margin_call_active = 1 if int(prev_account.is_bankrupt) == 0 else 0
        for idx in order_by_uid:
            if skip_delisted[idx]:
                continue
            a = work_assets[idx]
            if int(a.qty_micro) != 0 and pre_mark_v[idx] > 0:
                close_not = (-int(a.qty_micro)) * pre_mark_v[idx]
                if not _check_i128_range(cash_femto - close_not):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                cash_femto -= close_not
                a.qty_micro = 0
                a.locked_buy_qty_micro = 0
                a.sellable_start_micro = 0
                work_trades[idx].reason = V15_EXEC_BANKRUPT_HALT
            elif int(bars[idx].target_delta_qty_micro) != 0:
                work_trades[idx].reason = V15_EXEC_BANKRUPT_HALT
        rem_eq = cash_femto + receivable_femto
        if not _check_i128_range(rem_eq):
            return _fail(V15_SIM_ARITH_OVERFLOW)
        if rem_eq < 0:
            if not _check_i128_range(ruin_writeoff_femto + (-rem_eq)):
                return _fail(V15_SIM_ARITH_OVERFLOW)
            ruin_writeoff_femto += -rem_eq
        cash_femto = 0
        receivable_femto = 0
        short_proceeds_femto = 0
        nav_femto = 0
    else:
        d_close = [0] * n_assets
        d_open = [0] * n_assets
        reason_v = [V15_EXEC_NO_ORDER] * n_assets
        recall_exec_v = [0] * n_assets

        for idx in order_by_uid:
            if skip_delisted[idx]:
                continue
            a = work_assets[idx]
            ax = work_assets_ex[idx]
            bar = bars[idx]
            bits = int(a.tradability_bits)

            if en_locate_recall and bars_ex is not None and int(bars_ex[idx].recall_qty_micro) > 0:
                nxt_rec_pend = int(ax.recall_pending_micro) + int(bars_ex[idx].recall_qty_micro)
                if not _check_i64_range(nxt_rec_pend):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                ax.recall_pending_micro = nxt_rec_pend

            if int(bar.max_part_qty_micro) == V15_POV_CAP_ZERO_SENTINEL:
                max_pov = 0
            elif int(bar.max_part_qty_micro) > 0:
                max_pov = int(bar.max_part_qty_micro)
            else:
                max_pov = I64_MAX
            if (
                en_locate_recall
                and int(ax.recall_pending_micro) > 0
                and int(a.qty_micro) < 0
                and (bits & TRAD_BIT_HALTED) == 0
                and int(bar.open_px_i64) > 0
                and (bits & TRAD_BIT_BUY_EXEC) != 0
            ):
                short_abs = abs(int(a.qty_micro))
                want_rec = min(int(ax.recall_pending_micro), short_abs)
                avail_pov_rec = (
                    I64_MAX
                    if int(bar.max_part_qty_micro) == 0
                    else max(0, max_pov - bar_vol_used[idx])
                )
                rec_cap = min(want_rec, avail_pov_rec)
                lot_u = _resolve_lot_py(a)
                rec_fill = rec_cap if rec_cap == short_abs else (rec_cap // lot_u) * lot_u
                recall_exec_v[idx] = rec_fill
                ax.recall_pending_micro = int(ax.recall_pending_micro) - rec_fill

            desired = int(bar.target_delta_qty_micro)
            # Deduplicate mandatory recall against user's positive cover intent (no long flip!)
            if desired > 0 and recall_exec_v[idx] > 0:
                desired -= min(desired, recall_exec_v[idx])
            rsn = V15_EXEC_NO_ORDER if desired == 0 else V15_EXEC_OK

            # Round-4 Fix #2: Mandatory recall protection — never allow a same-bar sell/short to
            # erase a mandatory recall buy-in or open/deepen a short while recall_pending > 0!
            if (
                en_locate_recall
                and desired < 0
                and (recall_exec_v[idx] > 0 or int(ax.recall_pending_micro) > 0)
            ):
                max_long_close = (
                    int(a.qty_micro) if (recall_exec_v[idx] == 0 and int(a.qty_micro) > 0) else 0
                )
                if abs(desired) > max_long_close:
                    desired = -max_long_close
                    rsn = V15_EXEC_NOT_SHORTABLE

            if (bits & TRAD_BIT_HALTED) != 0 or (desired != 0 and int(bar.open_px_i64) <= 0):
                desired = 0
                rsn = V15_EXEC_HALTED
            elif desired > 0 and (bits & TRAD_BIT_BUY_EXEC) == 0:
                desired = 0
                rsn = V15_EXEC_SIDE_FORBIDDEN
            elif desired < 0 and (bits & TRAD_BIT_SELL_EXEC) == 0:
                desired = 0
                rsn = V15_EXEC_SIDE_FORBIDDEN
            elif desired != 0:
                if int(a.market_id) == V15_MARKET_CN_A:
                    if desired < 0:
                        w_sell = abs(desired)
                        sold = _cn_sellable_qty_py(
                            w_sell,
                            int(a.sellable_start_micro),
                            int(a.lot_size_micro),
                            int(a.min_order_micro),
                            int(a.odd_lot_exit),
                        )
                        if sold == 0:
                            rsn = (
                                V15_EXEC_CN_T1_LOCKED
                                if w_sell > int(a.sellable_start_micro)
                                else V15_EXEC_LOT_OR_MIN_REJECT
                            )
                        desired = -sold
                    else:
                        lot = _resolve_lot_py(a)
                        r = (desired // lot) * lot
                        if r < int(a.min_order_micro):
                            r = 0
                            rsn = V15_EXEC_LOT_OR_MIN_REJECT
                        desired = r
                elif int(a.market_id) == V15_MARKET_US_EQ:
                    sess_id = int(bars_ex[idx].session_id) if bars_ex is not None else 0
                    open_ssr = (
                        int(bar.open_px_i64) > 0
                        and int(bar.prev_close_px_i64) > 0
                        and int(bar.open_px_i64) * 10 <= int(bar.prev_close_px_i64) * 9
                    )
                    ssr_on = (
                        (bits & TRAD_BIT_SSR_ACTIVE) != 0
                        or int(a.ssr_countdown) > 0
                        or open_ssr
                        or (
                            bars_ex is not None
                            and int(ax.ssr_until_session_id) != _W4_SSR_UNSET_SESSION_ID
                            and int(ax.ssr_until_session_id) >= sess_id
                        )
                    )
                    if ssr_on and int(bar.uptick_flag) == 0 and desired < 0:
                        max_sell = max(0, int(a.qty_micro))
                        if abs(desired) > max_sell:
                            desired = -max_sell
                            rsn = V15_EXEC_SSR_BLOCKED

                if desired < 0 and (bits & TRAD_BIT_SHORTABLE) == 0:
                    if int(a.qty_micro) + desired < 0:
                        desired = -max(0, int(a.qty_micro))
                        rsn = V15_EXEC_NOT_SHORTABLE

                if (
                    en_locate_recall
                    and bars_ex is not None
                    and int(bars_ex[idx].locate_cap_micro) >= 0
                    and desired < 0
                ):
                    close_long = max(0, int(a.qty_micro))
                    new_short_req = max(0, abs(desired) - close_long)
                    if new_short_req > int(bars_ex[idx].locate_cap_micro):
                        desired = -(close_long + int(bars_ex[idx].locate_cap_micro))
                        rsn = V15_EXEC_PARTIAL_CAP

                if desired != 0 and int(bar.max_part_qty_micro) != 0:
                    rem_pov = max(0, max_pov - (bar_vol_used[idx] + recall_exec_v[idx]))
                    if abs(desired) > rem_pov:
                        lot_u = _resolve_lot_py(a)
                        c_u = (rem_pov // lot_u) * lot_u
                        capped_d = c_u if desired > 0 else -c_u
                        desired = _enforce_cn_min_order_qty_py(a, capped_d)
                        if capped_d != 0 and desired == 0:
                            rsn = V15_EXEC_LOT_OR_MIN_REJECT
                        elif rsn == V15_EXEC_OK:
                            rsn = V15_EXEC_PARTIAL_CAP

            reason_v[idx] = rsn
            q_eff = int(a.qty_micro) + recall_exec_v[idx]
            if desired != 0:
                if q_eff > 0 and desired < 0:
                    cl = min(q_eff, abs(desired))
                    d_close[idx] = -cl
                    d_open[idx] = desired + cl
                elif q_eff < 0 and desired > 0:
                    cl = min(abs(q_eff), desired)
                    d_close[idx] = cl
                    d_open[idx] = desired - cl
                else:
                    d_open[idx] = desired

        # Atomic Single-Commit Open Plan (Kills 25% Sign-Crossing OW2 Split Discount!)
        open_dq = [0] * n_assets
        open_reason = [V15_EXEC_NO_ORDER] * n_assets
        in_open_active = [False] * n_assets
        open_active: list[int] = []
        plan_led = pre_led.copy()

        def _stage_open_delta(idx: int, add_dq: int, rsn_code: int) -> bool:
            if add_dq == 0:
                return True
            old_q = int(work_assets[idx].qty_micro) + open_dq[idx]
            nxt_dq = open_dq[idx] + add_dq
            new_q = int(work_assets[idx].qty_micro) + nxt_dq
            if not _check_i64_range(nxt_dq) or not _check_i64_range(new_q):
                return False
            plan_led.remove_pos(int(work_assets[idx].market_id), old_q, pre_mark_v[idx])
            plan_led.add_pos(int(work_assets[idx].market_id), new_q, pre_mark_v[idx])
            open_dq[idx] = nxt_dq
            open_reason[idx] = rsn_code
            if not in_open_active[idx]:
                in_open_active[idx] = True
                open_active.append(idx)
            return True

        # Pass 1a: Stage mandatory recalls + per-asset position-closing slices
        for idx in order_by_uid:
            if skip_delisted[idx]:
                continue
            if recall_exec_v[idx] > 0 and not _stage_open_delta(
                idx, recall_exec_v[idx], V15_EXEC_MARGIN_LIQUIDATION
            ):
                return _fail(V15_SIM_ARITH_OVERFLOW)
            if d_close[idx] != 0 and not _stage_open_delta(idx, d_close[idx], reason_v[idx]):
                return _fail(V15_SIM_ARITH_OVERFLOW)

        _huge_deficit = 1 << 254

        def _eval_open_plan_deficit(
            extra_idx: list[int], extra_deltas: list[int]
        ) -> tuple[bool, int]:
            extra_map = dict(zip(extra_idx, extra_deltas, strict=True))
            eval_union = list(open_active)
            seen = set(open_active)
            for idx in extra_idx:
                if idx not in seen:
                    seen.add(idx)
                    eval_union.append(idx)

            trial_cash = cash_femto
            trial_led = pre_led.copy()
            any_cash_trade = False
            for idx in eval_union:
                dq = open_dq[idx] + extra_map.get(idx, 0)
                if not _check_i64_range(dq):
                    return False, _huge_deficit
                if dq == 0:
                    continue
                a = work_assets[idx]
                ax = work_assets_ex[idx]
                bar = bars[idx]
                amode = _resolve_asset_margin_mode(eff_margin_mode, int(a.market_id))
                new_q = int(a.qty_micro) + dq
                if not _check_i64_range(new_q):
                    return False, _huge_deficit
                if amode == V15_MARGIN_CASH:
                    any_cash_trade = True
                    if new_q < 0:
                        return False, _huge_deficit
                hs_ppb = int(bars_ex[idx].half_spread_ppb) if bars_ex is not None else 0
                tr_ppb = int(bars_ex[idx].temp_impact_r_ppb) if bars_ex is not None else 0
                bk_ptr = work_books[idx] if work_books is not None else None
                fst, _, signed_not, _, _, _, _, _, _ = _simulate_fill_wave4_py(
                    cfg,
                    bar,
                    int(bar.open_px_i64),
                    dq,
                    hs_ppb,
                    tr_ppb,
                    en_temp_3_2,
                    int(ax.v_used_session_micro),
                    int(a.ow_trans_q32),
                    int(a.ow_perm_q32),
                    bk_ptr,
                    int(bar.has_book_l2) != 0,
                    False,
                )
                if fst != V15_SIM_OK:
                    return False, _huge_deficit
                fest, fee_i = _compute_trade_fee_py(bar, dq, signed_not, False)
                if fest != V15_SIM_OK:
                    return False, _huge_deficit
                c_after_not = trial_cash - signed_not
                if not _check_i128_range(c_after_not):
                    return False, _huge_deficit
                trial_cash = c_after_not - fee_i
                if not _check_i128_range(trial_cash):
                    return False, _huge_deficit
                trial_led.remove_pos(int(a.market_id), int(a.qty_micro), pre_mark_v[idx])
                trial_led.add_pos(int(a.market_id), new_q, pre_mark_v[idx])

            eq = trial_cash + receivable_femto + trial_led.total_mtm
            if eq <= 0:
                return False, _huge_deficit
            if any_cash_trade:
                trial_sp = trial_led.total_short_mkt() if en_seg_short else 0
                if en_seg_short and trial_sp > I128_MAX:
                    return False, _huge_deficit
                spendable = trial_cash - trial_sp if en_seg_short else trial_cash
                if spendable < 0:
                    return False, _huge_deficit
            init_req, _ = trial_led.margin_reqs(eff_margin_mode, eff_max_lev)
            deficit = init_req - eq
            return (deficit <= 0), deficit

        # Round-4 Fix #1 & #6: Exact O(1) incremental single-asset evaluator mirror!
        @dataclass
        class _IncPlanState:
            cash: int
            led: _Ledger256Py
            asset_not: list[int]
            asset_fee: list[int]
            staged_dq: list[int]
            is_cash_trade: list[int]
            cash_trade_cnt: int

        def _init_incremental_plan() -> tuple[bool, bool, int, _IncPlanState | None]:
            asset_not = [0] * n_assets
            asset_fee = [0] * n_assets
            staged_dq = list(open_dq)
            is_cash_trade = [0] * n_assets
            cash_trade_cnt = 0
            inc_led = pre_led.copy()
            cur_cash = cash_femto
            for idx in open_active:
                dq = open_dq[idx]
                if dq == 0:
                    continue
                a = work_assets[idx]
                ax = work_assets_ex[idx]
                bar = bars[idx]
                amode = _resolve_asset_margin_mode(eff_margin_mode, int(a.market_id))
                new_q = int(a.qty_micro) + dq
                if not _check_i64_range(new_q):
                    return False, False, _huge_deficit, None
                if amode == V15_MARGIN_CASH:
                    if new_q < 0:
                        return False, False, _huge_deficit, None
                    is_cash_trade[idx] = 1
                    cash_trade_cnt += 1
                hs_ppb = int(bars_ex[idx].half_spread_ppb) if bars_ex is not None else 0
                tr_ppb = int(bars_ex[idx].temp_impact_r_ppb) if bars_ex is not None else 0
                bk_ptr = work_books[idx] if work_books is not None else None
                fst, _, signed_not, _, _, _, _, _, _ = _simulate_fill_wave4_py(
                    cfg,
                    bar,
                    int(bar.open_px_i64),
                    dq,
                    hs_ppb,
                    tr_ppb,
                    en_temp_3_2,
                    int(ax.v_used_session_micro),
                    int(a.ow_trans_q32),
                    int(a.ow_perm_q32),
                    bk_ptr,
                    int(bar.has_book_l2) != 0,
                    False,
                )
                if fst != V15_SIM_OK:
                    return False, False, _huge_deficit, None
                fest, fee_i = _compute_trade_fee_py(bar, dq, signed_not, False)
                if fest != V15_SIM_OK:
                    return False, False, _huge_deficit, None
                c_after_not = cur_cash - signed_not
                if not _check_i128_range(c_after_not):
                    return False, False, _huge_deficit, None
                cur_cash = c_after_not - fee_i
                if not _check_i128_range(cur_cash):
                    return False, False, _huge_deficit, None
                inc_led.remove_pos(int(a.market_id), int(a.qty_micro), pre_mark_v[idx])
                inc_led.add_pos(int(a.market_id), new_q, pre_mark_v[idx])
                asset_not[idx] = signed_not
                asset_fee[idx] = fee_i

            inc = _IncPlanState(
                cash=cur_cash,
                led=inc_led,
                asset_not=asset_not,
                asset_fee=asset_fee,
                staged_dq=staged_dq,
                is_cash_trade=is_cash_trade,
                cash_trade_cnt=cash_trade_cnt,
            )
            eq = cur_cash + receivable_femto + inc_led.total_mtm
            if eq <= 0:
                return True, False, _huge_deficit, inc
            if cash_trade_cnt > 0:
                trial_sp = inc_led.total_short_mkt() if en_seg_short else 0
                if en_seg_short and trial_sp > I128_MAX:
                    return True, False, _huge_deficit, inc
                spendable = cur_cash - trial_sp if en_seg_short else cur_cash
                if spendable < 0:
                    return True, False, _huge_deficit, inc
            init_req, _ = inc_led.margin_reqs(eff_margin_mode, eff_max_lev)
            base_def = init_req - eq
            return True, (base_def <= 0), base_def, inc

        def _eval_single_asset_delta(
            inc: _IncPlanState, idx: int, cand_total_dq: int
        ) -> tuple[bool, bool, int, int, _Ledger256Py | None, int, int, int]:
            a = work_assets[idx]
            ax = work_assets_ex[idx]
            bar = bars[idx]
            amode = _resolve_asset_margin_mode(eff_margin_mode, int(a.market_id))
            old_q_staged = int(a.qty_micro) + inc.staged_dq[idx]
            new_q = int(a.qty_micro) + cand_total_dq
            if not _check_i64_range(old_q_staged) or not _check_i64_range(new_q):
                return False, False, _huge_deficit, 0, None, 0, 0, 0
            if amode == V15_MARGIN_CASH and new_q < 0:
                return False, False, _huge_deficit, 0, None, 0, 0, 0
            new_not = 0
            new_fee = 0
            new_is_cash = 0
            if cand_total_dq != 0:
                hs_ppb = int(bars_ex[idx].half_spread_ppb) if bars_ex is not None else 0
                tr_ppb = int(bars_ex[idx].temp_impact_r_ppb) if bars_ex is not None else 0
                bk_ptr = work_books[idx] if work_books is not None else None
                fst, _, signed_not, _, _, _, _, _, _ = _simulate_fill_wave4_py(
                    cfg,
                    bar,
                    int(bar.open_px_i64),
                    cand_total_dq,
                    hs_ppb,
                    tr_ppb,
                    en_temp_3_2,
                    int(ax.v_used_session_micro),
                    int(a.ow_trans_q32),
                    int(a.ow_perm_q32),
                    bk_ptr,
                    int(bar.has_book_l2) != 0,
                    False,
                )
                if fst != V15_SIM_OK:
                    return False, False, _huge_deficit, 0, None, 0, 0, 0
                fest, fee_i = _compute_trade_fee_py(bar, cand_total_dq, signed_not, False)
                if fest != V15_SIM_OK:
                    return False, False, _huge_deficit, 0, None, 0, 0, 0
                new_not = signed_not
                new_fee = fee_i
                new_is_cash = 1 if amode == V15_MARGIN_CASH else 0

            c_wo = inc.cash + inc.asset_not[idx] + inc.asset_fee[idx]
            c_after_not = c_wo - new_not
            c_after_fee = c_after_not - new_fee
            if not _check_i128_range(c_after_not) or not _check_i128_range(c_after_fee):
                return False, False, _huge_deficit, 0, None, 0, 0, 0

            cand_led = inc.led.copy()
            cand_led.remove_pos(int(a.market_id), old_q_staged, pre_mark_v[idx])
            cand_led.add_pos(int(a.market_id), new_q, pre_mark_v[idx])

            eq = c_after_fee + receivable_femto + cand_led.total_mtm
            if eq <= 0:
                return False, False, _huge_deficit, 0, None, 0, 0, 0

            any_cash = (inc.cash_trade_cnt - inc.is_cash_trade[idx] + new_is_cash) > 0
            if any_cash:
                trial_sp = cand_led.total_short_mkt() if en_seg_short else 0
                if en_seg_short and trial_sp > I128_MAX:
                    return False, False, _huge_deficit, 0, None, 0, 0, 0
                spendable = c_after_fee - trial_sp if en_seg_short else c_after_fee
                if spendable < 0:
                    return False, False, _huge_deficit, 0, None, 0, 0, 0

            init_req, _ = cand_led.margin_reqs(eff_margin_mode, eff_max_lev)
            cand_def = init_req - eq
            return (
                True,
                (cand_def <= 0),
                cand_def,
                c_after_fee,
                cand_led,
                new_not,
                new_fee,
                new_is_cash,
            )

        def _commit_single_asset_delta(
            inc: _IncPlanState,
            idx: int,
            cand_total_dq: int,
            new_cash: int,
            new_led: _Ledger256Py,
            new_not: int,
            new_fee: int,
            new_is_cash: int,
        ) -> None:
            inc.cash = new_cash
            inc.led = new_led
            inc.cash_trade_cnt = inc.cash_trade_cnt - inc.is_cash_trade[idx] + new_is_cash
            inc.is_cash_trade[idx] = new_is_cash
            inc.asset_not[idx] = new_not
            inc.asset_fee[idx] = new_fee
            inc.staged_dq[idx] = cand_total_dq

        if int(cfg.enforce_margin_and_bankruptcy) == 0:
            for idx in order_by_uid:
                if not skip_delisted[idx] and d_open[idx] != 0:
                    if not _stage_open_delta(idx, d_open[idx], reason_v[idx]):
                        return _fail(V15_SIM_ARITH_OVERFLOW)
                    d_open[idx] = 0
        else:
            # Pass 1b: PM net-hedging valley slice + convex ternary/binary OW2 backoff!
            for mk in (V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7):
                if _resolve_asset_margin_mode(eff_margin_mode, mk) != V15_MARGIN_PORTFOLIO:
                    continue
                pm_max_lev = _resolve_max_leverage(V15_MARGIN_PORTFOLIO, eff_max_lev)
                if pm_max_lev <= 6:
                    continue
                l_n = plan_led.long_mkt[mk]
                s_n = plan_led.short_mkt[mk]
                if l_n == s_n:
                    continue
                need_short_hedge = l_n > s_n
                major = l_n if need_short_hedge else s_n
                minor = s_n if need_short_hedge else l_n
                imb = major - minor
                if pm_max_lev < 20:
                    cross = (major * (15 * pm_max_lev - 100)) // (5 * pm_max_lev + 100)
                    if cross <= minor:
                        continue
                    imb = min(imb, cross - minor)
                opp_idx: list[int] = []
                opp_notional = 0
                for idx in order_by_uid:
                    if skip_delisted[idx] or int(work_assets[idx].market_id) != mk:
                        continue
                    dop = d_open[idx]
                    if (need_short_hedge and dop < 0) or (not need_short_hedge and dop > 0):
                        opp_notional += abs(dop) * int(bars[idx].open_px_i64)
                        opp_idx.append(idx)
                if not opp_idx or opp_notional == 0:
                    continue
                alpha_flat = (
                    Q32_ONE if imb >= opp_notional else min(Q32_ONE, (imb << 32) // opp_notional)
                )

                def _build_scaled_opp(alpha: int, _opp: list[int] = opp_idx) -> list[int]:
                    return [
                        _enforce_cn_min_order_qty_py(
                            work_assets[idx],
                            _scale_qty_q32_lot_floor_py(
                                d_open[idx], alpha, _resolve_lot_py(work_assets[idx])
                            ),
                        )
                        for idx in _opp
                    ]

                hedge_deltas = _build_scaled_opp(alpha_flat)
                used_not = sum(
                    abs(dq) * int(bars[idx].open_px_i64)
                    for idx, dq in zip(opp_idx, hedge_deltas, strict=True)
                )
                for k, idx in enumerate(opp_idx):
                    lot_u = _resolve_lot_py(work_assets[idx])
                    step_u = (
                        _resolve_cn_initial_step_py(work_assets[idx], lot_u)
                        if hedge_deltas[k] == 0
                        else lot_u
                    )
                    if abs(d_open[idx]) - abs(hedge_deltas[k]) < step_u:
                        continue
                    one_not = step_u * int(bars[idx].open_px_i64)
                    if used_not + one_not <= imb:
                        hedge_deltas[k] += step_u if d_open[idx] > 0 else -step_u
                        used_not += one_not

                hedge_ok, _ = _eval_open_plan_deficit(opp_idx, hedge_deltas)
                if not hedge_ok and alpha_flat > 0:
                    lo_t = 0
                    hi_t = alpha_flat
                    feasible_anchor = 0
                    found_anchor = False
                    for _ in range(60):
                        if hi_t - lo_t <= 2:
                            break
                        third = (hi_t - lo_t) // 3
                        m1 = lo_t + third
                        m2 = hi_t - third
                        tmp1 = _build_scaled_opp(m1)
                        tmp2 = _build_scaled_opp(m2)
                        ok1, d1 = _eval_open_plan_deficit(opp_idx, tmp1)
                        ok2, d2 = _eval_open_plan_deficit(opp_idx, tmp2)
                        if ok2:
                            found_anchor = True
                            feasible_anchor = max(feasible_anchor, m2)
                        elif ok1:
                            found_anchor = True
                            feasible_anchor = max(feasible_anchor, m1)
                        if d1 <= d2:
                            hi_t = m2
                        else:
                            lo_t = m1
                        if tmp1 == tmp2 and _build_scaled_opp(lo_t) == _build_scaled_opp(hi_t):
                            break
                    for a_cand in (lo_t, lo_t + ((hi_t - lo_t) >> 1), hi_t):
                        ok_c, _ = _eval_open_plan_deficit(opp_idx, _build_scaled_opp(a_cand))
                        if ok_c:
                            found_anchor = True
                            feasible_anchor = max(feasible_anchor, a_cand)
                    if found_anchor:
                        blo = feasible_anchor
                        bhi = alpha_flat
                        while blo < bhi:
                            mid = blo + ((bhi - blo + 1) >> 1)
                            ok_m, _ = _eval_open_plan_deficit(opp_idx, _build_scaled_opp(mid))
                            if ok_m:
                                blo = mid
                            else:
                                bhi = mid - 1
                        hedge_deltas = _build_scaled_opp(blo)
                        hedge_ok = True
                # Round-4 Fix #6: Exact O(N) per-asset discrete coordinate-descent fallback when
                # 1D uniform ray search misses a non-unimodal integer-lot + OW2 valley!
                if not hedge_ok and alpha_flat > 0:
                    cd_init_ok, cd_ok, cd_def, cd_inc = _init_incremental_plan()
                    if cd_init_ok and cd_inc is not None:
                        cd_deltas = [0] * len(opp_idx)
                        cd_steps = [0] * len(opp_idx)
                        cd_used_not = 0

                        def _qty_from_step(
                            a_ref: CTypesAssetStateV3, target_d: int, step_k: int
                        ) -> int:
                            if step_k == 0:
                                return 0
                            lot_u = _resolve_lot_py(a_ref)
                            init_u = _resolve_cn_initial_step_py(a_ref, lot_u)
                            mag = init_u + (step_k - 1) * lot_u
                            return mag if target_d > 0 else -mag

                        def _max_step_for_qty(a_ref: CTypesAssetStateV3, avail_abs: int) -> int:
                            lot_u = _resolve_lot_py(a_ref)
                            init_u = _resolve_cn_initial_step_py(a_ref, lot_u)
                            if avail_abs < init_u:
                                return 0
                            return 1 + ((avail_abs - init_u) // lot_u)

                        def _compute_hi_step(
                            k_pos: int,
                            cur_used_not: int,
                            _opp: list[int] = opp_idx,
                            _cd_d: list[int] = cd_deltas,
                            _imb: int = imb,
                        ) -> int:
                            idx = _opp[k_pos]
                            px_u = int(bars[idx].open_px_i64)
                            cur_not = abs(_cd_d[k_pos]) * px_u
                            used_wo = max(0, cur_used_not - cur_not)
                            if _imb <= used_wo:
                                return 0
                            rem_imb = _imb - used_wo
                            max_abs = min(abs(d_open[idx]), rem_imb // px_u)
                            return _max_step_for_qty(work_assets[idx], max_abs)

                        max_sweeps = 2 if len(opp_idx) > 1 else 1
                        for _sweep in range(max_sweeps):
                            any_improved = False
                            for k, idx in enumerate(opp_idx):
                                hi_m = _compute_hi_step(k, cd_used_not)
                                if hi_m == 0:
                                    continue
                                best_m = cd_steps[k]
                                best_def = cd_def
                                best_ok = cd_ok
                                best_trial: (
                                    tuple[bool, bool, int, int, _Ledger256Py | None, int, int, int]
                                    | None
                                ) = None

                                def _eval_m(
                                    m_val: int,
                                    _idx: int = idx,
                                    _inc: _IncPlanState = cd_inc,
                                ) -> tuple[
                                    bool, bool, int, int, _Ledger256Py | None, int, int, int
                                ]:
                                    dq_k = _qty_from_step(work_assets[_idx], d_open[_idx], m_val)
                                    tot_dq = open_dq[_idx] + dq_k
                                    if not _check_i64_range(tot_dq):
                                        return False, False, _huge_deficit, 0, None, 0, 0, 0
                                    return _eval_single_asset_delta(_inc, _idx, tot_dq)

                                lo_m = 0
                                hi_cur = hi_m
                                for _ in range(60):
                                    if hi_cur - lo_m <= 2:
                                        break
                                    third = (hi_cur - lo_m) // 3
                                    m1 = lo_m + third
                                    m2 = hi_cur - third
                                    tr1 = _eval_m(m1)
                                    tr2 = _eval_m(m2)
                                    if tr1[2] < best_def:
                                        best_m = m1
                                        best_def = tr1[2]
                                        best_ok = tr1[1]
                                        best_trial = tr1
                                    if tr2[2] < best_def:
                                        best_m = m2
                                        best_def = tr2[2]
                                        best_ok = tr2[1]
                                        best_trial = tr2
                                    if tr1[2] <= tr2[2]:
                                        hi_cur = m2
                                    else:
                                        lo_m = m1
                                for mc in (0, lo_m, lo_m + ((hi_cur - lo_m) >> 1), hi_cur):
                                    tr_c = _eval_m(mc)
                                    if tr_c[2] < best_def:
                                        best_m = mc
                                        best_def = tr_c[2]
                                        best_ok = tr_c[1]
                                        best_trial = tr_c

                                if best_trial is not None and best_m != cd_steps[k]:
                                    old_dq_k = cd_deltas[k]
                                    new_dq_k = _qty_from_step(work_assets[idx], d_open[idx], best_m)
                                    px_u = int(bars[idx].open_px_i64)
                                    cd_used_not = (
                                        max(0, cd_used_not - abs(old_dq_k) * px_u)
                                        + abs(new_dq_k) * px_u
                                    )
                                    cd_deltas[k] = new_dq_k
                                    cd_steps[k] = best_m
                                    cd_def = best_def
                                    cd_ok = best_ok
                                    if best_trial[4] is not None:
                                        _commit_single_asset_delta(
                                            cd_inc,
                                            idx,
                                            open_dq[idx] + new_dq_k,
                                            best_trial[3],
                                            best_trial[4],
                                            best_trial[5],
                                            best_trial[6],
                                            best_trial[7],
                                        )
                                    any_improved = True
                            if cd_ok or not any_improved:
                                break

                        if cd_ok:
                            for k, idx in enumerate(opp_idx):
                                hi_m = _compute_hi_step(k, cd_used_not)
                                if cd_steps[k] >= hi_m:
                                    continue
                                blo = cd_steps[k]
                                bhi = hi_m
                                best_exp: (
                                    tuple[bool, bool, int, int, _Ledger256Py | None, int, int, int]
                                    | None
                                ) = None
                                while blo < bhi:
                                    mid = blo + ((bhi - blo + 1) >> 1)
                                    dq_k = _qty_from_step(work_assets[idx], d_open[idx], mid)
                                    tot_dq = open_dq[idx] + dq_k
                                    if _check_i64_range(tot_dq):
                                        tr_m = _eval_single_asset_delta(cd_inc, idx, tot_dq)
                                        if tr_m[0] and tr_m[1]:
                                            blo = mid
                                            best_exp = tr_m
                                            continue
                                    bhi = mid - 1
                                if best_exp is not None and blo > cd_steps[k]:
                                    old_dq_k = cd_deltas[k]
                                    new_dq_k = _qty_from_step(work_assets[idx], d_open[idx], blo)
                                    px_u = int(bars[idx].open_px_i64)
                                    cd_used_not = (
                                        max(0, cd_used_not - abs(old_dq_k) * px_u)
                                        + abs(new_dq_k) * px_u
                                    )
                                    cd_deltas[k] = new_dq_k
                                    cd_steps[k] = blo
                                    if best_exp[4] is not None:
                                        _commit_single_asset_delta(
                                            cd_inc,
                                            idx,
                                            open_dq[idx] + new_dq_k,
                                            best_exp[3],
                                            best_exp[4],
                                            best_exp[5],
                                            best_exp[6],
                                            best_exp[7],
                                        )
                            hedge_deltas = cd_deltas
                            hedge_ok = True
                if hedge_ok:
                    for k, idx in enumerate(opp_idx):
                        if hedge_deltas[k] != 0:
                            if not _stage_open_delta(idx, hedge_deltas[k], reason_v[idx]):
                                return _fail(V15_SIM_ARITH_OVERFLOW)
                            d_open[idx] -= hedge_deltas[k]

            # Pass 2: Strictly monotone 32-step Q32 bisection + 1-lot canonical asset_uid top-up
            open_idx = [idx for idx in order_by_uid if not skip_delisted[idx] and d_open[idx] != 0]
            open_full = [d_open[idx] for idx in open_idx]
            if open_idx:
                full_ok, _ = _eval_open_plan_deficit(open_idx, open_full)
                if full_ok:
                    for idx, dq in zip(open_idx, open_full, strict=True):
                        if not _stage_open_delta(idx, dq, reason_v[idx]):
                            return _fail(V15_SIM_ARITH_OVERFLOW)
                else:
                    zero_ok, _ = _eval_open_plan_deficit([], [])
                    if zero_ok:
                        lo = 0
                        hi = Q32_ONE
                        best_deltas = [0] * len(open_idx)
                        last_infeasible = list(open_full)
                        for _ in range(32):
                            mid = lo + ((hi - lo + 1) >> 1)
                            mid_deltas = [
                                _enforce_cn_min_order_qty_py(
                                    work_assets[open_idx[k]],
                                    _scale_qty_q32_lot_floor_py(
                                        open_full[k],
                                        mid,
                                        _resolve_lot_py(work_assets[open_idx[k]]),
                                    ),
                                )
                                for k in range(len(open_idx))
                            ]
                            if mid_deltas == best_deltas:
                                mid_ok = True
                            elif mid_deltas == last_infeasible:
                                mid_ok = False
                            else:
                                mid_ok, _ = _eval_open_plan_deficit(open_idx, mid_deltas)
                            if mid_ok:
                                lo = mid
                                best_deltas = mid_deltas
                            else:
                                hi = mid - 1
                                last_infeasible = mid_deltas
                        for k, idx in enumerate(open_idx):
                            if best_deltas[k] != 0:
                                if not _stage_open_delta(
                                    idx, best_deltas[k], V15_EXEC_INSUFFICIENT_BUYING_POWER
                                ):
                                    return _fail(V15_SIM_ARITH_OVERFLOW)
                            elif open_dq[idx] == 0:
                                work_trades[idx].reason = V15_EXEC_INSUFFICIENT_BUYING_POWER
                        # Round-4 Fix #1: Exact O(N) 1-pass canonical asset_uid single-lot top-up!
                        top_init_ok, _, _, top_inc = _init_incremental_plan()
                        if top_init_ok and top_inc is not None:
                            for k, idx in enumerate(open_idx):
                                lot_u = _resolve_lot_py(work_assets[idx])
                                step_u = (
                                    _resolve_cn_initial_step_py(work_assets[idx], lot_u)
                                    if (best_deltas[k] == 0 and open_dq[idx] == 0)
                                    else lot_u
                                )
                                if abs(open_full[k]) - abs(best_deltas[k]) < step_u:
                                    continue
                                one_d = step_u if open_full[k] > 0 else -step_u
                                cand_tot_dq = open_dq[idx] + one_d
                                if not _check_i64_range(cand_tot_dq):
                                    continue
                                tr_top = _eval_single_asset_delta(top_inc, idx, cand_tot_dq)
                                if tr_top[0] and tr_top[1]:
                                    if not _stage_open_delta(
                                        idx, one_d, V15_EXEC_INSUFFICIENT_BUYING_POWER
                                    ):
                                        return _fail(V15_SIM_ARITH_OVERFLOW)
                                    if tr_top[4] is not None:
                                        _commit_single_asset_delta(
                                            top_inc,
                                            idx,
                                            cand_tot_dq,
                                            tr_top[3],
                                            tr_top[4],
                                            tr_top[5],
                                            tr_top[6],
                                            tr_top[7],
                                        )
                    else:
                        for idx in open_idx:
                            if open_dq[idx] == 0:
                                work_trades[idx].reason = V15_EXEC_INSUFFICIENT_BUYING_POWER

        # SINGLE ATOMIC OPEN AUCTION COMMIT PER ASSET (ZERO same-bar OW2/fee/L2 splitting!)
        for idx in order_by_uid:
            if skip_delisted[idx] or open_dq[idx] == 0:
                continue
            cst = _apply_fill_commit(
                idx,
                open_dq[idx],
                int(bars[idx].open_px_i64),
                open_reason[idx],
                False,
                pre_led,
                pre_mark_v,
            )
            if cst != V15_SIM_OK:
                return _fail(cst)

        for i in range(n_assets):
            if (
                int(work_trades[i].exec_qty_micro) == 0
                and int(work_trades[i].reason) == V15_EXEC_NO_ORDER
            ):
                work_trades[i].reason = reason_v[i]

        # Phase B2: Close-of-Bar Mark, Terminal Delistings, Borrow/Funding/3-Rate & SSR
        close_mark_v = [0] * n_assets
        close_led = _Ledger256Py()
        for idx in order_by_uid:
            if skip_delisted[idx]:
                continue
            a = work_assets[idx]
            ax = work_assets_ex[idx]
            bar = bars[idx]

            if (int(a.tradability_bits) & TRAD_BIT_DELIST_TERMINAL) != 0:
                rec_px = int(bar.delist_recovery_px_i64)
                if (
                    rec_px <= 0
                    and bars_ex is not None
                    and int(bars_ex[idx].delist_shumway_tier) != W4_SHUMWAY_EXPLICIT
                ):
                    base_m = (
                        int(ax.last_market_mark_px_i64)
                        if int(ax.last_market_mark_px_i64) > 0
                        else pre_mark_v[idx]
                    )
                    tier = int(bars_ex[idx].delist_shumway_tier)
                    if tier == W4_SHUMWAY_MINUS_30:
                        rec_px = _trunc0_div(base_m * 70, 100)
                    elif tier == W4_SHUMWAY_MINUS_55:
                        rec_px = _trunc0_div(base_m * 45, 100)
                    else:
                        rec_px = 0
                if int(a.qty_micro) != 0:
                    settle_cash = int(a.qty_micro) * rec_px
                    if not _check_i128_range(cash_femto + settle_cash):
                        return _fail(V15_SIM_ARITH_OVERFLOW)
                    cash_femto += settle_cash
                    a.qty_micro = 0
                    a.locked_buy_qty_micro = 0
                    a.sellable_start_micro = 0
                a.delisted_permanently = 1
                a.mark_is_stale = 0
                close_mark_v[idx] = rec_px
                continue

            cm = 0
            if int(bar.close_px_i64) > 0:
                cm = int(bar.close_px_i64)
                a.last_valid_mark_px_i64 = cm
                ax.last_market_mark_px_i64 = cm
                a.mark_is_stale = 0
            elif int(ax.last_market_mark_px_i64) > 0:
                cm = _apply_stale_mark_haircut_px_py(
                    int(ax.last_market_mark_px_i64), int(a.qty_micro), stale_haircut_ppb
                )
                a.mark_is_stale = 1
            elif int(bar.prev_close_px_i64) > 0:
                cm = _apply_stale_mark_haircut_px_py(
                    int(bar.prev_close_px_i64), int(a.qty_micro), stale_haircut_ppb
                )
                a.mark_is_stale = 1
            close_mark_v[idx] = cm

            if int(a.qty_micro) < 0 and cm > 0 and int(bar.borrow_rate_ppb) > 0:
                bf = mul_div_u128_ppb_rne_py(abs(int(a.qty_micro)) * cm, int(bar.borrow_rate_ppb))
                if (
                    bf > I128_MAX
                    or not _check_i128_range(cash_femto - bf)
                    or not _check_i128_range(fees_femto + bf)
                    or not _check_i128_range(borrow_fees_femto + bf)
                ):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                cash_femto -= bf
                fees_femto += bf
                borrow_fees_femto += bf

            if int(a.qty_micro) != 0 and cm > 0 and int(bar.funding_rate_ppb) != 0:
                f_u = mul_div_u128_ppb_rne_py(
                    abs(int(a.qty_micro)) * cm, abs(int(bar.funding_rate_ppb))
                )
                if f_u > I128_MAX:
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                pays = (int(a.qty_micro) > 0) == (int(bar.funding_rate_ppb) > 0)
                f_signed = f_u if pays else -f_u
                if not _check_i128_range(cash_femto - f_signed) or not _check_i128_range(
                    funding_pnl_femto + f_signed
                ):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                cash_femto -= f_signed
                funding_pnl_femto += f_signed

            if int(a.qty_micro) != 0 and int(bar.dividend_px_i64) > 0:
                d_amt = int(a.qty_micro) * int(bar.dividend_px_i64)
                if not _check_i128_range(cash_femto + d_amt) or not _check_i128_range(
                    div_cash_femto + d_amt
                ):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                cash_femto += d_amt
                div_cash_femto += d_amt

            if int(a.market_id) == V15_MARKET_US_EQ:
                has_ex_low = bars_ex is not None and int(bars_ex[idx].low_px_i64) > 0
                low_px = (
                    int(bars_ex[idx].low_px_i64)
                    if has_ex_low
                    else (int(bar_low_px_i64[idx]) if bar_low_px_i64 is not None else 0)
                )
                if _bar_ssr_triggered_py(bar, low_px, has_ex_low or bar_low_px_i64 is not None):
                    a.ssr_countdown = 1
                    if bars_ex is not None:
                        nxt_ssr_sid = int(bars_ex[idx].session_id) + 1
                        if not _check_i64_range(nxt_ssr_sid):
                            return _fail(V15_SIM_ARITH_OVERFLOW)
                        ax.ssr_until_session_id = nxt_ssr_sid
                elif int(bar.new_session_day) != 0 and int(a.ssr_countdown) > 0:
                    a.ssr_countdown = int(a.ssr_countdown) - 1
                    if (
                        int(a.ssr_countdown) == 0
                        and bars_ex is not None
                        and (
                            int(ax.ssr_until_session_id) == _W4_SSR_UNSET_SESSION_ID
                            or int(ax.ssr_until_session_id) < int(bars_ex[idx].session_id)
                        )
                    ):
                        ax.ssr_until_session_id = int(bars_ex[idx].session_id)

            if int(a.qty_micro) != 0:
                if cm <= 0:
                    return _fail(V15_SIM_UNVALUED_HOLDING)
                close_led.add_pos(int(a.market_id), int(a.qty_micro), cm)

        # Reconcile segregated short proceeds to exact post-delisting marked short liability (O(1))
        if en_seg_short:
            sp_close = close_led.total_short_mkt()
            if sp_close > I128_MAX:
                return _fail(V15_SIM_ARITH_OVERFLOW)
            short_proceeds_femto = sp_close

        # Stage-2 3-rate calendar financing accrual
        if cfg_ex is not None and int(cfg_ex.calendar_days_accrual) > 0:
            cdays = int(cfg_ex.calendar_days_accrual)
            den_365 = 365 * PRICE_TICK_SCALE
            sp_eff = max(0, short_proceeds_femto) if en_seg_short else 0
            free_cash = cash_femto - sp_eff
            if not _check_i128_range(free_cash):
                return _fail(V15_SIM_ARITH_OVERFLOW)
            if free_cash > 0 and int(cfg_ex.credit_rate_ppb) > 0:
                earned = (free_cash * int(cfg_ex.credit_rate_ppb) * cdays) // den_365
                if (
                    earned > I128_MAX
                    or not _check_i128_range(cash_femto + earned)
                    or not _check_i128_range(financing_net_cum - earned)
                ):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                cash_femto += earned
                financing_net_cum -= earned
            elif free_cash < 0 and int(cfg_ex.debit_rate_ppb) > 0:
                paid = _ceil_div_nonneg(
                    abs(free_cash) * int(cfg_ex.debit_rate_ppb) * cdays, den_365
                )
                if (
                    paid > I128_MAX
                    or not _check_i128_range(cash_femto - paid)
                    or not _check_i128_range(fees_femto + paid)
                    or not _check_i128_range(margin_int_femto + paid)
                    or not _check_i128_range(financing_net_cum + paid)
                ):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                cash_femto -= paid
                fees_femto += paid
                margin_int_femto += paid
                financing_net_cum += paid
            if sp_eff > 0 and int(cfg_ex.short_collateral_rate_ppb) != 0:
                reb = (sp_eff * abs(int(cfg_ex.short_collateral_rate_ppb)) * cdays) // den_365
                if reb > I128_MAX:
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                if int(cfg_ex.short_collateral_rate_ppb) > 0:
                    if not _check_i128_range(cash_femto + reb) or not _check_i128_range(
                        financing_net_cum - reb
                    ):
                        return _fail(V15_SIM_ARITH_OVERFLOW)
                    cash_femto += reb
                    financing_net_cum -= reb
                else:
                    if (
                        not _check_i128_range(cash_femto - reb)
                        or not _check_i128_range(fees_femto + reb)
                        or not _check_i128_range(financing_net_cum + reb)
                    ):
                        return _fail(V15_SIM_ARITH_OVERFLOW)
                    cash_femto -= reb
                    fees_femto += reb
                    financing_net_cum += reb

        # Phase C: Single-sort O(N log N) maintenance liquidation with REAL physics
        post_eq = cash_femto + receivable_femto + close_led.total_mtm
        _, maint_req = close_led.margin_reqs(eff_margin_mode, eff_max_lev)

        if int(cfg.enforce_margin_and_bankruptcy) != 0:
            if post_eq > 0 and post_eq < maint_req:
                margin_call_active = 1
                cands: list[tuple[int, int, int]] = []
                for i in range(n_assets):
                    a = work_assets[i]
                    am = _resolve_asset_margin_mode(eff_margin_mode, int(a.market_id))
                    if (
                        am == V15_MARGIN_CASH
                        or int(a.qty_micro) == 0
                        or skip_delisted[i]
                        or (int(a.tradability_bits) & TRAD_BIT_HALTED) != 0
                        or close_mark_v[i] <= 0
                    ):
                        continue
                    exit_allowed = (
                        (int(a.tradability_bits) & TRAD_BIT_SELL_EXEC) != 0
                        if int(a.qty_micro) > 0
                        else (int(a.tradability_bits) & TRAD_BIT_BUY_EXEC) != 0
                    )
                    if not exit_allowed:
                        continue
                    if int(a.market_id) == V15_MARKET_CN_A and int(a.sellable_start_micro) <= 0:
                        continue
                    an = abs(int(a.qty_micro)) * close_mark_v[i]
                    cands.append((an, int(a.asset_uid), i))
                cands.sort(key=lambda item: (-item[0], item[1]))

                for _, _, idx in cands:
                    if post_eq <= 0 or post_eq >= maint_req:
                        break
                    a = work_assets[idx]
                    bar = bars[idx]
                    lot_u = _resolve_lot_py(a)
                    close_abs = abs(int(a.qty_micro))
                    if int(a.market_id) == V15_MARKET_CN_A:
                        close_abs = min(close_abs, int(a.sellable_start_micro))
                    if en_realistic_liq and int(bar.max_part_qty_micro) != 0:
                        if int(bar.max_part_qty_micro) == V15_POV_CAP_ZERO_SENTINEL:
                            close_abs = 0
                        else:
                            rem_bar_pov = max(0, int(bar.max_part_qty_micro) - bar_vol_used[idx])
                            close_abs = min(close_abs, rem_bar_pov)
                    close_abs = (close_abs // lot_u) * lot_u
                    if close_abs == 0:
                        continue
                    liq_delta = -close_abs if int(a.qty_micro) > 0 else close_abs
                    is_crypto = int(a.market_id) == V15_MARKET_CRYPTO_24X7
                    lst = _apply_fill_commit(
                        idx,
                        liq_delta,
                        close_mark_v[idx],
                        V15_EXEC_MARGIN_LIQUIDATION,
                        is_crypto,
                        close_led,
                        close_mark_v,
                    )
                    if lst != V15_SIM_OK:
                        return _fail(lst)
                    post_eq = cash_femto + receivable_femto + close_led.total_mtm
                    _, maint_req = close_led.margin_reqs(eff_margin_mode, eff_max_lev)

            if post_eq <= 0:
                is_bankrupt = 1
                margin_call_active = 1
                for idx in order_by_uid:
                    if skip_delisted[idx]:
                        continue
                    a = work_assets[idx]
                    if int(a.qty_micro) != 0 and close_mark_v[idx] > 0:
                        settle_p = int(a.qty_micro) * close_mark_v[idx]
                        if not _check_i128_range(cash_femto + settle_p):
                            return _fail(V15_SIM_ARITH_OVERFLOW)
                        cash_femto += settle_p
                        a.qty_micro = 0
                        a.locked_buy_qty_micro = 0
                        a.sellable_start_micro = 0
                        work_trades[idx].reason = V15_EXEC_MARGIN_LIQUIDATION
                rem_eq = cash_femto + receivable_femto
                if not _check_i128_range(rem_eq):
                    return _fail(V15_SIM_ARITH_OVERFLOW)
                if rem_eq < 0:
                    if not _check_i128_range(ruin_writeoff_femto + (-rem_eq)):
                        return _fail(V15_SIM_ARITH_OVERFLOW)
                    ruin_writeoff_femto += -rem_eq
                cash_femto = 0
                receivable_femto = 0
                short_proceeds_femto = 0
                close_led = _Ledger256Py()

        nav_femto = 0 if is_bankrupt != 0 else (cash_femto + receivable_femto + close_led.total_mtm)
        if not _check_i128_range(nav_femto):
            return _fail(V15_SIM_ARITH_OVERFLOW)

    ow2_e_trans, ow2_e_total = ow2_compute_energy_femto_py(work_assets)
    if ow2_e_trans > I128_MAX or ow2_e_total > I128_MAX:
        return _fail(V15_SIM_ARITH_OVERFLOW)
    for i in range(n_assets):
        work_assets_ex[i].base = clone_ctype_struct(work_assets[i])

    next_account = CTypesAccountStateV3()
    next_account.cash_femto = CTypesI128Wire.from_int(cash_femto)
    next_account.receivable_femto = CTypesI128Wire.from_int(receivable_femto)
    next_account.fees_femto = CTypesI128Wire.from_int(fees_femto)
    next_account.turnover_femto = CTypesI128Wire.from_int(turnover_femto)
    next_account.nav_femto = CTypesI128Wire.from_int(nav_femto)
    next_account.realized_impact_femto = CTypesI128Wire.from_int(impact_femto)
    next_account.last_committed_avail_ts_ns = int(cfg.close_ts_ns)
    next_account.next_philox_step_idx = int(cfg.step_idx) + 1
    next_account.cfg_rho_ow_step_q32 = int(cfg.rho_ow_step_q32)
    next_account.cfg_rho_refill_q32 = int(cfg.rho_refill_q32)
    next_account.cfg_ow_lambda_trans_q32 = int(cfg.ow_lambda_trans_q32)
    next_account.cfg_ow_lambda_perm_q32 = int(cfg.ow_lambda_perm_q32)
    next_account.cfg_world_seed = int(cfg.world_seed)
    next_account.cfg_env_id = int(cfg.env_id)
    next_account.cfg_strict_depl_overflow = int(cfg.strict_depl_overflow)
    next_account.has_committed_avail_ts = 1
    next_account.cfg_enforce_margin_and_bankruptcy = int(cfg.enforce_margin_and_bankruptcy)
    next_account.margin_mode = eff_margin_mode
    next_account.max_leverage_x = eff_max_lev
    next_account.is_bankrupt = is_bankrupt
    next_account.margin_call_active = margin_call_active
    next_account.cfg_ow_impact_mode = int(cfg.ow_impact_mode)

    next_ext = CTypesAccountExtV3()
    next_ext.funding_pnl_femto = CTypesI128Wire.from_int(funding_pnl_femto)
    next_ext.borrow_fees_femto = CTypesI128Wire.from_int(borrow_fees_femto)
    next_ext.margin_interest_femto = CTypesI128Wire.from_int(margin_int_femto)
    next_ext.div_cash_femto = CTypesI128Wire.from_int(div_cash_femto)
    next_ext.realized_ruin_writeoff_femto = CTypesI128Wire.from_int(ruin_writeoff_femto)

    next_w4 = CTypesAccountWave4Ext()
    next_w4.short_proceeds_femto = CTypesI128Wire.from_int(short_proceeds_femto)
    next_w4.ow2_energy_trans_femto = CTypesI128Wire.from_int(ow2_e_trans)
    next_w4.ow2_energy_total_femto = CTypesI128Wire.from_int(ow2_e_total)
    next_w4.spread_cost_femto = CTypesI128Wire.from_int(spread_cost_cum)
    next_w4.temp_impact_femto = CTypesI128Wire.from_int(temp_impact_cum)
    next_w4.financing_net_femto = CTypesI128Wire.from_int(financing_net_cum)
    next_w4.phase_receipt_bits = phase_receipt_bits
    next_w4.reserved = 0

    out_books = [_book_py_to_ctype(bk) for bk in work_books] if work_books is not None else None
    has_ex_out = prev_assets_ex is not None or bars_ex is not None or cfg_ex is not None
    out_assets_ex = work_assets_ex if (has_ex_out or _return_assets_ex) else None
    digest = wave4_sha256_state_digest_py(
        work_assets,
        next_account,
        next_ext,
        work_trades,
        next_w4,
        work_assets_ex if has_ex_out else None,
    )
    return Wave4StepResult(
        status=V15_SIM_OK,
        next_assets=work_assets,
        next_account=next_account,
        next_ext=next_ext,
        trades=work_trades,
        next_books=out_books,
        next_assets_ex=out_assets_ex,
        next_w4_ext=next_w4,
        state_sha256=digest,
    )


def rollout_v3_wave4_soa_py(
    step_cfgs: Sequence[CTypesStepConfigV3],
    bars_tn: Sequence[CTypesBarInputV3],
    init_assets: Sequence[CTypesAssetStateV3],
    init_account: CTypesAccountStateV3,
    *,
    low_px_tn: Sequence[int] | None = None,
    init_ext: CTypesAccountExtV3 | None = None,
    books: Sequence[CTypesFlatBookL2] | None = None,
    step_cfgs_ex: Sequence[CTypesStepConfigV3Ex] | None = None,
    bars_ex_tn: Sequence[CTypesBarInputV3Ex] | None = None,
    init_assets_ex: Sequence[CTypesAssetStateV3Ex] | None = None,
    init_w4_ext: CTypesAccountWave4Ext | None = None,
) -> Wave4RolloutResult:
    """Exact pure-Python mirror of C++20 `v15_rollout_v3_wave4_soa` (`0-bit` trajectory SHA-256)."""
    t_steps = len(step_cfgs)
    n_assets = len(init_assets)
    if t_steps == 0 or n_assets == 0 or len(bars_tn) != t_steps * n_assets:
        raise Wave4SimError("ROLLOUT_INVALID_DIMENSIONS")
    if low_px_tn is not None and len(low_px_tn) != t_steps * n_assets:
        raise Wave4SimError(
            f"ROLLOUT_LOW_PX_LEN_MISMATCH: got {len(low_px_tn)}, expected {t_steps * n_assets}"
        )
    if books is not None and len(books) != n_assets:
        raise Wave4SimError(f"ROLLOUT_BOOKS_LEN_MISMATCH: got {len(books)}, expected {n_assets}")
    if step_cfgs_ex is not None and len(step_cfgs_ex) != t_steps:
        raise Wave4SimError(
            f"ROLLOUT_CFGS_EX_LEN_MISMATCH: got {len(step_cfgs_ex)}, expected {t_steps}"
        )
    if bars_ex_tn is not None and len(bars_ex_tn) != t_steps * n_assets:
        raise Wave4SimError(
            f"ROLLOUT_BARS_EX_LEN_MISMATCH: got {len(bars_ex_tn)}, expected {t_steps * n_assets}"
        )
    if init_assets_ex is not None and len(init_assets_ex) != n_assets:
        raise Wave4SimError(
            f"ROLLOUT_ASSETS_EX_LEN_MISMATCH: got {len(init_assets_ex)}, expected {n_assets}"
        )

    cur_a = [clone_ctype_struct(a) for a in init_assets]
    cur_acc = clone_ctype_struct(init_account)
    cur_ext = clone_ctype_struct(init_ext) if init_ext is not None else CTypesAccountExtV3()
    cur_books = [clone_ctype_struct(bk) for bk in books] if books is not None else None
    has_ex_inputs = init_assets_ex is not None or bars_ex_tn is not None or step_cfgs_ex is not None
    has_w4_inputs = init_w4_ext is not None or has_ex_inputs
    any_step_is_w4 = has_w4_inputs or any(
        int(c.ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2 or int(c.reserved[0]) != 0
        for c in step_cfgs
    )
    track_ex_out = has_ex_inputs or any_step_is_w4
    cur_ax: list[CTypesAssetStateV3Ex] | None = None
    if track_ex_out:
        cur_ax = []
        for i in range(n_assets):
            if init_assets_ex is not None:
                cur_ax.append(clone_ctype_struct(init_assets_ex[i]))
            else:
                ax = CTypesAssetStateV3Ex()
                ax.base = clone_ctype_struct(cur_a[i])
                ax.last_market_mark_px_i64 = int(cur_a[i].last_valid_mark_px_i64)
                ax.ssr_until_session_id = _W4_SSR_UNSET_SESSION_ID
                cur_ax.append(ax)
    cur_w4 = clone_ctype_struct(init_w4_ext) if init_w4_ext is not None else CTypesAccountWave4Ext()

    def _fail_rollout(code: int) -> Wave4RolloutResult:
        return Wave4RolloutResult(
            status=code,
            final_assets=[CTypesAssetStateV3() for _ in range(n_assets)],
            final_account=CTypesAccountStateV3(),
            final_ext=CTypesAccountExtV3(),
            final_assets_ex=(
                [CTypesAssetStateV3Ex() for _ in range(n_assets)] if track_ex_out else None
            ),
            final_w4_ext=CTypesAccountWave4Ext(),
            out_nav_femto=[],
            out_cash_femto=[],
            out_fees_femto=[],
            out_impact_femto=[],
            traj_sha256=b"",
        )

    # Validate per-step n_assets BEFORE stepping (matches C++ v15_rollout_v3_wave4_soa!)
    for t in range(t_steps):
        if int(step_cfgs[t].n_assets) != n_assets:
            return _fail_rollout(V15_SIM_INVALID_ARGUMENT)

    have_ex_state = has_ex_inputs
    have_w4_state = has_w4_inputs
    out_nav: list[int] = []
    out_cash: list[int] = []
    out_fees: list[int] = []
    out_imp: list[int] = []
    traj_hash = hashlib.sha256()

    for t in range(t_steps):
        off = t * n_assets
        step_is_w4 = (
            int(step_cfgs[t].ow_impact_mode) == V15_OW_IMPACT_GATHERAL_Q64_OW2
            or int(step_cfgs[t].reserved[0]) != 0
            or has_w4_inputs
        )
        res = step_world_v3_wave4_py(
            step_cfgs[t],
            cur_a,
            bars_tn[off : off + n_assets],
            cur_acc,
            bar_low_px_i64=low_px_tn[off : off + n_assets] if low_px_tn is not None else None,
            prev_ext=cur_ext,
            books=cur_books,
            cfg_ex=step_cfgs_ex[t] if step_cfgs_ex is not None else None,
            prev_assets_ex=cur_ax
            if (cur_ax is not None and step_is_w4 and have_ex_state)
            else None,
            bars_ex=bars_ex_tn[off : off + n_assets] if bars_ex_tn is not None else None,
            prev_w4_ext=cur_w4 if (step_is_w4 and have_w4_state) else None,
            _return_assets_ex=(cur_ax is not None and step_is_w4),
        )
        if res.status != V15_SIM_OK:
            return _fail_rollout(res.status)
        out_nav.append(res.next_account.nav_femto.to_int())
        out_cash.append(res.next_account.cash_femto.to_int())
        out_fees.append(res.next_account.fees_femto.to_int())
        out_imp.append(res.next_account.realized_impact_femto.to_int())
        step_d = wave4_sha256_state_digest_py(
            res.next_assets,
            res.next_account,
            res.next_ext,
            res.trades,
            res.next_w4_ext if step_is_w4 else None,
            res.next_assets_ex if (cur_ax is not None and step_is_w4) else None,
        )
        traj_hash.update(step_d)
        cur_a = res.next_assets
        cur_acc = res.next_account
        cur_ext = res.next_ext
        cur_books = res.next_books
        if cur_ax is not None and step_is_w4:
            cur_ax = res.next_assets_ex
            have_ex_state = True
        if step_is_w4:
            cur_w4 = res.next_w4_ext
            have_w4_state = True

    return Wave4RolloutResult(
        status=V15_SIM_OK,
        final_assets=cur_a,
        final_account=cur_acc,
        final_ext=cur_ext,
        final_assets_ex=cur_ax,
        final_w4_ext=cur_w4,
        out_nav_femto=out_nav,
        out_cash_femto=out_cash,
        out_fees_femto=out_fees,
        out_impact_femto=out_imp,
        traj_sha256=traj_hash.digest(),
    )


def verify_0femto_double_entry_conservation(
    assets: Sequence[CTypesAssetStateV3],
    close_marks_i64: Sequence[int],
    account: CTypesAccountStateV3,
) -> int:
    """Return exact conservation residual `(cash + receivable + sum(qty*mark)) - nav` in femto-USD.

    Must be `0` identically on every valid post-step state (and `0` on bankrupt states with
    `cash == receivable == nav == 0` and all positions flat).
    """
    if int(account.is_bankrupt) != 0:
        if (
            account.nav_femto.to_int() != 0
            or account.cash_femto.to_int() != 0
            or account.receivable_femto.to_int() != 0
            or any(int(a.qty_micro) != 0 for a in assets)
        ):
            raise Wave4SimError("BANKRUPTCY_CONSERVATION_BREACH")
        return 0
    mtm = 0
    for a, m_px in zip(assets, close_marks_i64, strict=True):
        if int(a.qty_micro) != 0:
            mtm += int(a.qty_micro) * int(m_px)
    lhs = account.cash_femto.to_int() + account.receivable_femto.to_int() + mtm
    return lhs - account.nav_femto.to_int()


# ---------------------------------------------------------------------------
# Lock 4 Data Seals, `.v15b` Unclipped `cpu_eval_tape`/`terminal_events` Views,
# & Causal `<= t-1` 21d `EDGE` Effective Half-Spread Estimator
# ---------------------------------------------------------------------------


_MAX_CONTAINER_SCAN_DEPTH: int = 8


def _reject_masked_or_buffer_wrapper(obj: object, err_msg: str, *, _depth: int = 0) -> None:
    """Fail-closed recursive scan rejecting nested MaskedArray, memoryview, and >8 nesting."""
    if _depth > _MAX_CONTAINER_SCAN_DEPTH:
        raise Wave4SealError(f"{err_msg}: container nesting exceeds {_MAX_CONTAINER_SCAN_DEPTH}")
    if isinstance(obj, (np.ma.MaskedArray, np.ma.core.MaskedConstant, memoryview)):
        raise Wave4SealError(err_msg)
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for item in obj.flat:
                _reject_masked_or_buffer_wrapper(item, err_msg, _depth=_depth + 1)
        return
    if isinstance(obj, (list, tuple, deque)) or (
        isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))
    ):
        for item in obj:
            _reject_masked_or_buffer_wrapper(item, err_msg, _depth=_depth + 1)


def _contains_python_bool(obj: object, *, _depth: int = 0) -> bool:
    if _depth > _MAX_CONTAINER_SCAN_DEPTH:
        raise Wave4SealError(f"CONTAINER_NESTING_TOO_DEEP: exceeds {_MAX_CONTAINER_SCAN_DEPTH}")
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "b":
            return True
        if obj.dtype == object:
            return any(_contains_python_bool(item, _depth=_depth + 1) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple, deque)) or (
        isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))
    ):
        return any(_contains_python_bool(item, _depth=_depth + 1) for item in obj)
    return False


def _contains_float16_leaf(obj: object, *, _depth: int = 0) -> bool:
    if _depth > _MAX_CONTAINER_SCAN_DEPTH:
        raise Wave4SealError(f"CONTAINER_NESTING_TOO_DEEP: exceeds {_MAX_CONTAINER_SCAN_DEPTH}")
    if isinstance(obj, np.float16):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(np.float16):
            return True
        if obj.dtype == object:
            return any(_contains_float16_leaf(item, _depth=_depth + 1) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple, deque)) or (
        isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))
    ):
        return any(_contains_float16_leaf(item, _depth=_depth + 1) for item in obj)
    return False


def _validate_strict_int_array(
    values: object,
    name: str,
    *,
    seal_error: bool = False,
) -> np.ndarray:
    """Reject MaskedArray/memoryview, bools, floats, objects, and unsigned > I64_MAX wraparound."""
    err_cls = Wave4SealError if seal_error else Wave4SimError
    tag = name.upper()
    _reject_masked_or_buffer_wrapper(values, f"MASKED_{tag}_FORBIDDEN")
    if _contains_python_bool(values):
        raise err_cls(f"NON_INTEGER_{tag}_DTYPE: boolean element forbidden")
    arr = np.asarray(values)
    if arr.dtype.kind not in ("i", "u"):
        raise err_cls(f"NON_INTEGER_{tag}_DTYPE: got {arr.dtype}")
    if arr.dtype.kind == "u" and arr.size > 0 and int(arr.max()) > I64_MAX:
        prefix = "MODE_B_SEAL_BREACH: " if seal_error else ""
        raise err_cls(f"{prefix}UNSIGNED_INT64_OVERFLOW[{name}]: value exceeds int64 max")
    return arr.astype(np.int64, copy=False)


def _validate_strict_fp32_fp64_array(
    values: object,
    name: str,
    *,
    ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Enforce #1934 strict IEEE-754 float32/float64 only (rejects float16/int/bool/MaskedArray)."""
    _reject_masked_or_buffer_wrapper(values, f"MASKED_FLOAT_FORBIDDEN[{name}]")
    if _contains_python_bool(values):
        raise Wave4SimError(f"STRICT_FP32_FP64_VIOLATION[{name}]: boolean forbidden")
    if _contains_float16_leaf(values):
        raise Wave4SimError(f"STRICT_FP32_FP64_VIOLATION[{name}]: float16 element forbidden")
    arr = np.asarray(values)
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave4SimError(
            f"STRICT_FP32_FP64_VIOLATION[{name}]: got dtype={arr.dtype}, require float32 or float64"
        )
    if ndim is not None and arr.ndim != ndim:
        raise Wave4SimError(f"SHAPE_MISMATCH[{name}]: ndim={arr.ndim}, expected {ndim}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise Wave4SimError(f"SHAPE_MISMATCH[{name}]: got {arr.shape}, expected {expected_shape}")
    return arr.astype(np.float64, copy=False)


def _validate_wave4_seal_bounds(
    *,
    max_allowed_day: int = MODE_A_DISCOVERY_MAX_DAY,
    forbid_reserve: bool = True,
) -> None:
    """Validate Mode-A/Reserve/Mode-B seal parameters STRICTLY BEFORE materializing any arrays."""
    if not isinstance(max_allowed_day, int) or isinstance(max_allowed_day, (bool, np.bool_)):
        raise Wave4SealError(f"INVALID_MAX_ALLOWED_DAY: {max_allowed_day!r}")
    if max_allowed_day < MIN_VALID_EPOCH_DAY or max_allowed_day > MODE_A_DISCOVERY_MAX_DAY:
        raise Wave4SealError(
            "DISCOVERY_SEALS_REQUIRED: "
            f"max_allowed_day={max_allowed_day} outside "
            f"[{MIN_VALID_EPOCH_DAY}, {MODE_A_DISCOVERY_MAX_DAY}]"
        )
    if not isinstance(forbid_reserve, bool) or not forbid_reserve:
        raise Wave4SealError("RESERVE_EXCLUSION_REQUIRED: forbid_reserve must be True")
    if RESERVE_2006_START_DAY <= max_allowed_day <= RESERVE_2009_END_DAY:
        raise Wave4SealError(
            f"RESERVE_2006_2009_BREACH: max_allowed_day={max_allowed_day} in "
            f"[{RESERVE_2006_START_DAY}, {RESERVE_2009_END_DAY}]"
        )


def validate_wave4_epoch_days_fail_closed(
    epoch_days: Sequence[int] | np.ndarray,
    *,
    max_allowed_day: int = MODE_A_DISCOVERY_MAX_DAY,
    forbid_reserve: bool = True,
) -> np.ndarray:
    """Pre-materialization Mode-A/Reserve/Mode-B seal check (blocks Masked/float/bool/<1926)."""
    _validate_wave4_seal_bounds(max_allowed_day=max_allowed_day, forbid_reserve=forbid_reserve)
    days_i64 = _validate_strict_int_array(epoch_days, "epoch_days", seal_error=True)
    if days_i64.ndim != 1 or days_i64.size == 0:
        raise Wave4SealError(f"INVALID_EPOCH_DAYS_SHAPE: {days_i64.shape}")
    min_d = int(days_i64.min())
    if min_d < MIN_VALID_EPOCH_DAY:
        raise Wave4SealError(
            f"PRE_1926_EPOCH_DAY_FORBIDDEN: observed day={min_d} < {MIN_VALID_EPOCH_DAY}"
        )
    max_d = int(days_i64.max())
    if max_d >= MODE_B_EPOCH_DAY:
        raise Wave4SealError(f"MODE_B_SEAL_BREACH: observed day={max_d} >= {MODE_B_EPOCH_DAY}")
    if max_d > max_allowed_day:
        raise Wave4SealError(f"DISCOVERY_SEAL_BREACH: observed day={max_d} > {max_allowed_day}")
    if forbid_reserve:
        in_res = (days_i64 >= RESERVE_2006_START_DAY) & (days_i64 <= RESERVE_2009_END_DAY)
        if bool(np.any(in_res)):
            bad_d = int(days_i64[in_res][0])
            raise Wave4SealError(
                f"RESERVE_2006_2009_BREACH: observed day={bad_d} in "
                f"[{RESERVE_2006_START_DAY}, {RESERVE_2009_END_DAY}]"
            )
    if days_i64.size > 1 and bool(np.any(np.diff(days_i64) <= 0)):
        raise Wave4SealError("NON_STRICTLY_INCREASING_EPOCH_DAYS")
    return days_i64


def estimate_causal_edge_half_spread_ppb(
    open_px: np.ndarray,
    high_px: np.ndarray,
    low_px: np.ndarray,
    close_px: np.ndarray,
    *,
    epoch_days: Sequence[int] | np.ndarray | None = None,
    max_allowed_day: int = MODE_A_DISCOVERY_MAX_DAY,
    forbid_reserve: bool = True,
    window: int = 21,
    min_obs: int = 5,
    floor_ppb: int = 50_000,
    cap_ppb: int = 50_000_000,
) -> np.ndarray:
    """Strictly causal (`<= t-1`) 21-day Abdi–Ranaldo / `EDGE` effective half-spread (ppb).

    At decision time `t`, uses ONLY OHLC bars `[max(seg_start[t], t - window), t - 1]` (NEVER reads
    day `t` or `t + 1`, and resets cleanly across `> 30d` Reserve gaps!), preserving `0-ULP`
    forward-perturbation invariance. Enforces `#1934` strict FP32/FP64, OHLC envelope integrity,
    and full Mode-A / Reserve / pre-1926 / Mode-B fail-closed seals STRICTLY BEFORE materializing
    any OHLC panels (`0` `__array__` calls on any rejected seal!).
    """
    # Round-4 Fix #5: Validate seal parameters & epoch_days STRICTLY BEFORE materializing OHLC!
    _validate_wave4_seal_bounds(max_allowed_day=max_allowed_day, forbid_reserve=forbid_reserve)
    if (
        isinstance(window, (bool, np.bool_))
        or isinstance(min_obs, (bool, np.bool_))
        or isinstance(floor_ppb, (bool, np.bool_))
        or isinstance(cap_ppb, (bool, np.bool_))
        or window < 2
        or min_obs < 2
        or floor_ppb < 0
        or cap_ppb < floor_ppb
        or cap_ppb >= PRICE_TICK_SCALE
    ):
        raise Wave4SimError("INVALID_EDGE_HYPERPARAMS")

    ed: np.ndarray | None = None
    if epoch_days is not None:
        ed = validate_wave4_epoch_days_fail_closed(
            epoch_days, max_allowed_day=max_allowed_day, forbid_reserve=forbid_reserve
        )

    op = _validate_strict_fp32_fp64_array(open_px, "open_px", ndim=2)
    hi = _validate_strict_fp32_fp64_array(high_px, "high_px", expected_shape=op.shape)
    lo = _validate_strict_fp32_fp64_array(low_px, "low_px", expected_shape=op.shape)
    cl = _validate_strict_fp32_fp64_array(close_px, "close_px", expected_shape=op.shape)

    t_len, n_assets = op.shape
    seg_start = np.zeros(t_len, dtype=np.int64)
    gap_mask = np.zeros(t_len, dtype=np.bool_)
    if ed is not None:
        if ed.size != t_len:
            raise Wave4SimError(f"EDGE_EPOCH_DAYS_SHAPE_MISMATCH: {ed.shape} vs ({t_len},)")
        if t_len > 1:
            diffs = np.diff(ed)
            gap_mask[1:] = diffs > RESERVE_GAP_RESET_DAYS
            cur_s = 0
            for t in range(1, t_len):
                if gap_mask[t]:
                    cur_s = t
                seg_start[t] = cur_s

    out_ppb = np.full((t_len, n_assets), int(floor_ppb), dtype=np.int64)
    if t_len == 0 or n_assets == 0:
        return out_ppb

    # Fail closed on inverted OHLC envelopes on active finite positive bars.
    pos_all = (
        np.isfinite(op)
        & np.isfinite(hi)
        & np.isfinite(lo)
        & np.isfinite(cl)
        & (op > 0.0)
        & (hi > 0.0)
        & (lo > 0.0)
        & (cl > 0.0)
    )
    if bool(np.any(pos_all)):
        bad_env = pos_all & ((hi < lo) | (hi < np.maximum(op, cl)) | (lo > np.minimum(op, cl)))
        if bool(np.any(bad_env)):
            raise Wave4SimError("EDGE_OHLC_ENVELOPE_VIOLATION")

    if t_len <= 1:
        return out_ppb

    valid = pos_all
    safe_h = np.where(valid, hi, 1.0)
    safe_l = np.where(valid, lo, 1.0)
    safe_c = np.where(valid, cl, 1.0)

    log_c = np.log(safe_c)
    log_m = 0.5 * (np.log(safe_h) + np.log(safe_l))

    pair_valid = np.zeros((t_len, n_assets), dtype=np.bool_)
    pair_valid[1:] = valid[1:] & valid[:-1] & (~gap_mask[1:, None])
    s2_pair = np.zeros((t_len, n_assets), dtype=np.float64)
    s2_pair[1:] = np.where(
        pair_valid[1:],
        4.0 * (log_c[:-1] - log_m[:-1]) * (log_c[:-1] - log_m[1:]),
        0.0,
    )

    csum_s2 = np.cumsum(s2_pair, axis=0, dtype=np.float64)
    csum_cnt = np.cumsum(pair_valid.astype(np.int64), axis=0)
    fl_f = float(floor_ppb)
    cap_f = float(cap_ppb)

    for t in range(1, t_len):
        end_idx = t - 1  # Strictly <= t - 1!
        start_idx = max(int(seg_start[t]), t - window)
        if start_idx > end_idx:
            continue
        cnt = csum_cnt[end_idx] - (csum_cnt[start_idx - 1] if start_idx > 0 else 0)
        tot_s2 = csum_s2[end_idx] - (csum_s2[start_idx - 1] if start_idx > 0 else 0.0)
        enough = cnt >= min_obs
        mean_s2 = np.where(enough, tot_s2 / np.maximum(cnt, 1), 0.0)
        half_sp = np.where(mean_s2 > 0.0, 0.5 * np.sqrt(np.maximum(mean_s2, 0.0)), 0.0)
        ppb_f = np.clip(np.rint(half_sp * float(PRICE_TICK_SCALE)), fl_f, cap_f)
        out_ppb[t] = np.where(enough, ppb_f.astype(np.int64), np.int64(floor_ppb))

    return out_ppb


@dataclass(frozen=True)
class Wave4DecisionView:
    """Strictly causal decision-time view (`<= t`) — structurally contains ZERO `t+1` fields!"""

    session_idx: int
    epoch_day: int
    asset_uids: np.ndarray  # int64 [N]
    prev_close_px_i64: np.ndarray  # int64 [N] (<= t-1; 0 across >30d Reserve gap)
    close_px_i64: np.ndarray  # int64 [N] (at close of day t)
    adv_micro: np.ndarray  # int64 [N] (<= t)
    sigma_q32: np.ndarray  # int64 [N] (<= t)
    causal_half_spread_ppb: np.ndarray  # int64 [N] (strictly <= t-1 21d EDGE)
    causal_tradability_bits: np.ndarray  # uint16 [N] (<= t)


@dataclass(frozen=True)
class Wave4ExecutionView:
    """Execution-time view at `t+1`: next open, low, close, ADV/sigma/POV cap, & terminal events."""

    session_idx: int
    epoch_day: int
    asset_uids: np.ndarray  # int64 [N]
    open_px_i64: np.ndarray  # int64 [N]
    low_px_i64: np.ndarray  # int64 [N]
    close_px_i64: np.ndarray  # int64 [N]
    exec_tradability_bits: np.ndarray  # uint16 [N]
    terminal_event_return_fp64: (
        np.ndarray
    )  # float64 [N] (NaN if no terminal event; unclipped -0.90!)
    delist_recovery_px_i64: np.ndarray  # int64 [N]
    delist_shumway_tier: np.ndarray  # uint8 [N]
    adv_micro_i64: np.ndarray  # int64 [N] (realized session ADV)
    sigma_q32_i64: np.ndarray  # int64 [N] (realized session sigma)
    max_part_qty_micro_i64: np.ndarray  # int64 [N] (lot-floored 5% ADV; -1 if sub-lot illiquid)


def _fp64_px_to_i64_ticks(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(a) & (a > 0.0)
    max_safe_px = _MAX_SAFE_I64_F64 / float(PRICE_TICK_SCALE)
    safe_a = np.minimum(np.where(valid, a, 0.0), max_safe_px)
    scaled = np.rint(safe_a * float(PRICE_TICK_SCALE))
    clipped = np.clip(scaled, 0.0, _MAX_SAFE_I64_F64)
    return np.where(valid, clipped.astype(np.int64), np.int64(0))


def _compute_pov_cap_5pct_row(adv_row: np.ndarray, lot_size_micro: int) -> np.ndarray:
    """Compute lot-floored 5% ADV POV cap; emits `-1` freeze sentinel when ADV <= 0 or < 1 lot."""
    lot = max(1, int(lot_size_micro))
    out = np.zeros(adv_row.shape, dtype=np.int64)
    for j in range(adv_row.size):
        adv_v = int(adv_row[j])
        if adv_v <= 0:
            out[j] = V15_POV_CAP_ZERO_SENTINEL
            continue
        raw_5pct = (adv_v * 5) // 100
        floored = (raw_5pct // lot) * lot
        out[j] = floored if floored > 0 else V15_POV_CAP_ZERO_SENTINEL
    return out


def build_wave4_views_from_v15b_slab(
    epoch_days: Sequence[int] | np.ndarray,
    asset_uids: Sequence[int] | np.ndarray,
    cpu_eval_tape: Mapping[str, np.ndarray],
    *,
    max_allowed_day: int = MODE_A_DISCOVERY_MAX_DAY,
    forbid_reserve: bool = True,
    edge_window: int = 21,
    lot_size_micro: int = 1,
) -> tuple[list[Wave4DecisionView], list[Wave4ExecutionView]]:
    """Build separated `DecisionView[t]` & `ExecutionView[t+1]` from unclipped `.v15b` tape.

    Preserves unclipped `terminal_events` (e.g. `-0.90` bankruptcy returns), enforces hard
    Mode-A / Reserve / Mode-B / `#1934` FP32-FP64 seals pre-materialization, and resets rolling
    `EDGE` & `prev_close` across `> 30d` Reserve gaps.
    """
    if (
        isinstance(lot_size_micro, (bool, np.bool_))
        or not isinstance(lot_size_micro, int)
        or lot_size_micro < 1
    ):
        raise Wave4SimError(f"INVALID_LOT_SIZE_MICRO: {lot_size_micro!r}")

    days_i64 = validate_wave4_epoch_days_fail_closed(
        epoch_days, max_allowed_day=max_allowed_day, forbid_reserve=forbid_reserve
    )
    uids = _validate_strict_int_array(asset_uids, "asset_uids")
    if uids.ndim != 1 or uids.size == 0 or np.unique(uids).size != uids.size:
        raise Wave4SimError("INVALID_OR_DUPLICATE_ASSET_UIDS")

    for k, v_arr in cpu_eval_tape.items():
        _reject_masked_or_buffer_wrapper(v_arr, f"MASKED_CPU_EVAL_TAPE_FORBIDDEN[{k}]")

    required_keys = ("open_px_fp64", "high_px_fp64", "low_px_fp64", "close_px_fp64")
    for k in required_keys:
        if k not in cpu_eval_tape:
            raise Wave4SimError(f"MISSING_CPU_EVAL_TAPE_KEY: {k}")

    t_len = int(days_i64.size)
    n_assets = int(uids.size)
    exp_2d = (t_len, n_assets)
    open_f = _validate_strict_fp32_fp64_array(
        cpu_eval_tape["open_px_fp64"], "open_px_fp64", expected_shape=exp_2d
    )
    high_f = _validate_strict_fp32_fp64_array(
        cpu_eval_tape["high_px_fp64"], "high_px_fp64", expected_shape=exp_2d
    )
    low_f = _validate_strict_fp32_fp64_array(
        cpu_eval_tape["low_px_fp64"], "low_px_fp64", expected_shape=exp_2d
    )
    close_f = _validate_strict_fp32_fp64_array(
        cpu_eval_tape["close_px_fp64"], "close_px_fp64", expected_shape=exp_2d
    )

    if "adv_micro" in cpu_eval_tape:
        adv_arr = _validate_strict_int_array(cpu_eval_tape["adv_micro"], "adv_micro")
        if adv_arr.shape != exp_2d:
            raise Wave4SimError(f"ADV_MICRO_SHAPE_MISMATCH: {adv_arr.shape} vs {exp_2d}")
        if bool(np.any(adv_arr < 0)):
            raise Wave4SimError("NEGATIVE_ADV_MICRO_FORBIDDEN")
    else:
        adv_arr = np.full(exp_2d, 1_000_000 * QTY_MICRO_SCALE, dtype=np.int64)

    if "sigma_q32" in cpu_eval_tape:
        sigma_arr = _validate_strict_int_array(cpu_eval_tape["sigma_q32"], "sigma_q32")
        if sigma_arr.shape != exp_2d:
            raise Wave4SimError(f"SIGMA_Q32_SHAPE_MISMATCH: {sigma_arr.shape} vs {exp_2d}")
        if bool(np.any(sigma_arr < 0)):
            raise Wave4SimError("NEGATIVE_SIGMA_Q32_FORBIDDEN")
    else:
        sigma_arr = np.full(exp_2d, Q32_ONE // 50, dtype=np.int64)

    if "tradability_bits" in cpu_eval_tape:
        trad_i64 = _validate_strict_int_array(cpu_eval_tape["tradability_bits"], "tradability_bits")
        if trad_i64.shape != exp_2d:
            raise Wave4SimError(f"TRADABILITY_SHAPE_MISMATCH: {trad_i64.shape} vs {exp_2d}")
        if bool(np.any((trad_i64 < 0) | (trad_i64 > 0xFFFF) | ((trad_i64 & 0xF000) != 0))):
            raise Wave4SimError("INVALID_TRADABILITY_BITS_VALUE")
        trad_arr = trad_i64.astype(np.uint16)
    else:
        trad_arr = np.full(
            exp_2d,
            TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE,
            dtype=np.uint16,
        )

    # Strictly causal <= t-1 21d EDGE half-spread with Reserve-gap reset & full seals!
    edge_ppb = estimate_causal_edge_half_spread_ppb(
        open_f,
        high_f,
        low_f,
        close_f,
        epoch_days=days_i64,
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        window=edge_window,
    )

    open_i64 = _fp64_px_to_i64_ticks(open_f)
    low_i64 = _fp64_px_to_i64_ticks(low_f)
    close_i64 = _fp64_px_to_i64_ticks(close_f)

    # Parse optional unclipped Active-CSR `terminal_events` side-table (`#831`)
    term_ret = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    uid_to_col = {int(u): col for col, u in enumerate(uids)}
    te_keys = (
        "terminal_event_session_idx",
        "terminal_event_asset_id",
        "terminal_event_return_fp64",
    )
    present_te = [k for k in te_keys if k in cpu_eval_tape]
    if present_te and len(present_te) != 3:
        raise Wave4SimError(f"TERMINAL_EVENTS_INCOMPLETE: present={present_te}")
    if len(present_te) == 3:
        s_idx = _validate_strict_int_array(cpu_eval_tape[te_keys[0]], te_keys[0])
        a_ids = _validate_strict_int_array(cpu_eval_tape[te_keys[1]], te_keys[1])
        t_ret = _validate_strict_fp32_fp64_array(cpu_eval_tape[te_keys[2]], te_keys[2], ndim=1)
        if not (s_idx.ndim == a_ids.ndim == 1 and s_idx.size == a_ids.size == t_ret.size):
            raise Wave4SimError("TERMINAL_EVENTS_SHAPE_MISMATCH")
        if s_idx.size > 0 and not bool(np.all(np.isfinite(t_ret))):
            raise Wave4SimError("TERMINAL_EVENTS_NON_FINITE_RETURN")
        if s_idx.size > 0 and bool(np.any(t_ret < -1.0)):
            raise Wave4SimError("TERMINAL_EVENTS_RETURN_BELOW_MINUS_ONE")
        for s_i, a_id, ret_v in zip(s_idx.tolist(), a_ids.tolist(), t_ret.tolist(), strict=True):
            if s_i < 0 or s_i >= t_len:
                raise Wave4SimError(f"TERMINAL_EVENT_SESSION_OOB: {s_i}")
            if a_id in uid_to_col:
                # Preserve EXACT unclipped terminal return (e.g. -0.90 or -1.00 — ZERO ±0.35 clip!)
                term_ret[s_i, uid_to_col[a_id]] = float(ret_v)

    decisions: list[Wave4DecisionView] = []
    executions: list[Wave4ExecutionView] = []

    for t in range(t_len - 1):
        if t == 0:
            prev_c = close_i64[t].copy()
        elif int(days_i64[t] - days_i64[t - 1]) > RESERVE_GAP_RESET_DAYS:
            prev_c = np.zeros(n_assets, dtype=np.int64)
        else:
            prev_c = close_i64[t - 1].copy()
        decisions.append(
            Wave4DecisionView(
                session_idx=t,
                epoch_day=int(days_i64[t]),
                asset_uids=uids.copy(),
                prev_close_px_i64=prev_c,
                close_px_i64=close_i64[t].copy(),
                adv_micro=adv_arr[t].copy(),
                sigma_q32=sigma_arr[t].copy(),
                causal_half_spread_ppb=edge_ppb[t].copy(),
                causal_tradability_bits=trad_arr[t].copy(),
            )
        )

        # ExecutionView[t+1]: next-session open/low/close/halt + ADV/sigma/POV + terminal recovery!
        tp1 = t + 1
        exec_bits = trad_arr[tp1].copy()
        tr_row = term_ret[tp1].copy()
        rec_px = np.zeros(n_assets, dtype=np.int64)
        shumway_tier = np.full(n_assets, W4_SHUMWAY_EXPLICIT, dtype=np.uint8)
        for j in range(n_assets):
            if np.isfinite(tr_row[j]):
                exec_bits[j] = np.uint16(
                    int(exec_bits[j]) | TRAD_BIT_DELIST_TERMINAL | TRAD_BIT_HALTED
                )
                base_px = int(close_i64[t, j])
                if base_px > 0:
                    rec_f = max(0.0, 1.0 + float(tr_row[j])) * float(base_px)
                    rec_px[j] = np.int64(min(I64_MAX, int(round(rec_f))))
                else:
                    shumway_tier[j] = np.uint8(W4_SHUMWAY_MINUS_100)

        executions.append(
            Wave4ExecutionView(
                session_idx=tp1,
                epoch_day=int(days_i64[tp1]),
                asset_uids=uids.copy(),
                open_px_i64=open_i64[tp1].copy(),
                low_px_i64=low_i64[tp1].copy(),
                close_px_i64=close_i64[tp1].copy(),
                exec_tradability_bits=exec_bits,
                terminal_event_return_fp64=tr_row,
                delist_recovery_px_i64=rec_px,
                delist_shumway_tier=shumway_tier,
                adv_micro_i64=adv_arr[tp1].copy(),
                sigma_q32_i64=sigma_arr[tp1].copy(),
                max_part_qty_micro_i64=_compute_pov_cap_5pct_row(adv_arr[tp1], lot_size_micro),
            )
        )

    return decisions, executions


__all__ = [
    "DEFAULT_WAVE4_LIB_PATH",
    "EXPECTED_ABI_SIZES",
    "MIN_VALID_EPOCH_DAY",
    "MODE_A_DISCOVERY_MAX_DAY",
    "MODE_B_EPOCH_DAY",
    "RESERVE_2006_START_DAY",
    "RESERVE_2009_END_DAY",
    "RESERVE_GAP_RESET_DAYS",
    "V15_OW_IMPACT_GATHERAL_Q64_OW2",
    "V15_POV_CAP_ZERO_SENTINEL",
    "W4_FLAG_3PIECE_PM_BISECTION",
    "W4_FLAG_LOCATE_RECALL_QUEUE",
    "W4_FLAG_REALISTIC_FORCED_LIQ",
    "W4_FLAG_SEGREGATED_SHORT_PROCEEDS",
    "W4_FLAG_TEMP_3_2_IMPACT",
    "W4_PHASE_AUCTION_OPEN",
    "W4_PHASE_CONTINUOUS",
    "W4_PHASE_HALT_REOPEN",
    "W4_SHUMWAY_EXPLICIT",
    "W4_SHUMWAY_MINUS_30",
    "W4_SHUMWAY_MINUS_55",
    "W4_SHUMWAY_MINUS_100",
    "CTypesAccountWave4Ext",
    "CTypesAssetStateV3Ex",
    "CTypesBarInputV3Ex",
    "CTypesStepConfigV3Ex",
    "CTypesWave4AbiLayout",
    "Wave4DecisionView",
    "Wave4ExecutionView",
    "Wave4NativeLib",
    "Wave4RolloutResult",
    "Wave4SealError",
    "Wave4SimError",
    "Wave4StepResult",
    "build_wave4_views_from_v15b_slab",
    "clone_ctype_struct",
    "estimate_causal_edge_half_spread_ppb",
    "mul_div_u128_ppb_ceil_py",
    "mul_div_u128_ppb_rne_py",
    "ow2_compute_alpha_q64_py",
    "ow2_compute_energy_femto_py",
    "ow2_execute_bar_no_decay_py",
    "ow2_pretrade_overhang_py",
    "ow2_step_bar_standalone_py",
    "rollout_v3_wave4_soa_py",
    "step_world_v3_wave4_py",
    "temp_impact_3_2_cum_work_femto_py",
    "temp_impact_3_2_delta_work_femto_py",
    "validate_wave4_epoch_days_fail_closed",
    "verify_0femto_double_entry_conservation",
    "verify_wave4_ctypes_abi_layout",
    "wave4_sha256_state_digest_py",
]

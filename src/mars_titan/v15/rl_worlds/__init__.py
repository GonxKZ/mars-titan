"""MARS-TITAN V15 Tier A Bare-Metal GTA-VI RL Worlds (`rl_worlds`).

Uses PEP 562 lazy attribute resolution so pure-NumPy/C++20 simulation and RL modules
(`exact_math_py`, `wave4_sim_exact_math_v3_upgrade`, `wave4_counterfactual_rl_v15`,
`wave4b_deep_rl_per_family_per_domain`, `wave4c_microstructure_and_cvar_rl`) never eagerly
import `torch` via `cheater_mutation_suite`.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "cheater_mutation_suite",
        "exact_math_py",
        "exchange_laws",
        "wave4c_native_cpp20_bridge",
        "wave4d_adaptive_deadzone_and_5family_rl_tuning",
        "wave4e_neural_cvar_calql_5family_rl",
        "wave4f_multiagent_institutional_rl_arena_5families",
        "world_stepper_v3",
    }
)

_CHEATER_EXPORTS = (
    "TIER_C_DEFERRED_MUTANTS",
    "CheaterAuditOutcome",
    "DeferredTierCMutantStatus",
    "GRL5ASuiteReport",
    "run_all_6_cheater_mutations",
    "run_cheater_1_ret_cc_lookahead",
    "run_cheater_2_cn_t1_roundtrip",
    "run_cheater_3_free_borrow_zero_fee_short",
    "run_cheater_4_infinite_liquidity_zero_impact",
    "run_cheater_5_stale_delisting_phantom_profit",
    "run_cheater_6_forced_gross_floor_abstention_blocker",
    "run_g_rl_5a_mutant_1_cash_hider",
    "run_g_rl_5a_mutant_2_ex_div_short_farmer",
    "run_g_rl_5a_mutant_4_asymmetric_barrier_gamer",
    "run_g_rl_5a_mutant_5_one_trade_sharpe_lucky",
    "run_g_rl_5a_suite",
)

_EXACT_MATH_EXPORTS = (
    "CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256",
    "CORP_EV_FLAG_EX_LONG",
    "CORP_EV_FLAG_EX_SHORT_PIL",
    "CORP_EV_FLAG_PAY_SETTLED",
    "CORP_EVENT_HISTORY_SLOTS",
    "EXP_NEG_Q32_COEFFS",
    "EXP_NEG_Q32_GOLDEN_VECTORS",
    "EXP_NEG_Q64_COEFFS",
    "FEMTO_SCALE",
    "LN2_Q32",
    "LN2_Q64",
    "PHILOX4X32_10_KAT_VECTORS",
    "PRICE_TICK_SCALE",
    "Q32_ONE",
    "QTY_MICRO_SCALE",
    "RATE_PPB_SCALE",
    "TRAD_BITS_DEFAULT_OPEN",
    "TRAD_BITS_RESERVED_MASK",
    "V15_EXEC_NOT_SHORTABLE",
    "V15_EXEC_SIDE_FORBIDDEN",
    "V15_OW_IMPACT_LEGACY_SQRT",
    "V15_OW_IMPACT_LINEAR_GATHERAL",
    "V15_SIM_UNVALUED_HOLDING",
    "AccountStateV3Py",
    "AssetStateV3Py",
    "BarInputV3Py",
    "CorpEventRecordPy",
    "DD64Py",
    "DividendReceivableSlotPy",
    "FlatBookL2Py",
    "StepConfigV3Py",
    "TradeOutputV3Py",
    "V15NativeWorldSimBridge",
    "WorldConfigV3Py",
    "book_purge_crossed_overflow_py",
    "book_query_and_deplete_level_py",
    "build_v15_native_library",
    "dd64_sum_py",
    "exp_neg_q32_py",
    "isqrt_muldiv_u256_py",
    "philox4x32_10_raw_py",
    "philox4x32_10_world_py",
    "sha256_state_digest_py",
    "step_world_v3_py",
)

_EXCHANGE_LAWS_EXPORTS = (
    "US_NYSE_HALF_DAYS_52",
    "CNAshareExchangeLaw",
    "CNOrderValidationResult",
    "CNTPlusOneLotLedger",
    "CryptoExchangeLaw",
    "CryptoLiquidationResult",
    "RiskEnvelopeLaw",
    "TripleBarrierGateDecision",
    "USEquityExchangeLaw",
    "USMarginReport",
    "evaluate_triple_barrier_policy",
)

_WORLD_STEPPER_EXPORTS = (
    "CausalMarketEvent",
    "MultiHorizonPnLTracker",
    "WorldRolloutCertificationDecision",
    "WorldStepperConfig",
    "WorldStepperV3",
    "WorldStepReceipt",
    "compute_dd64_cross_sectional_mean",
)

_LAZY_ATTRS: dict[str, str] = {
    **{k: "mars_titan.v15.rl_worlds.cheater_mutation_suite" for k in _CHEATER_EXPORTS},
    **{k: "mars_titan.v15.rl_worlds.exact_math_py" for k in _EXACT_MATH_EXPORTS},
    **{k: "mars_titan.v15.rl_worlds.exchange_laws" for k in _EXCHANGE_LAWS_EXPORTS},
    **{k: "mars_titan.v15.rl_worlds.world_stepper_v3" for k in _WORLD_STEPPER_EXPORTS},
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"mars_titan.v15.rl_worlds.{name}")
        globals()[name] = mod
        return mod
    target_mod = _LAZY_ATTRS.get(name)
    if target_mod is not None:
        mod = importlib.import_module(target_mod)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
